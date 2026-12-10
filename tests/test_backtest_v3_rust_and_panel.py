"""Rust ABI v3（pending_sells 顺延卖出、1:1 代码迁移、原生顺序正交化）与低内存向量化缓冲区信号面板单元测试。"""

from __future__ import annotations

from array import array
from datetime import date, datetime, time, timedelta
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import polars as pl

from backtest.data_feed import load_history_panel
from backtest.engine import build_enriched_factor_panel, reconcile_orders_with_ledger
from backtest.polars_kernel import (
    DEFAULT_BUFFERED_PANEL_PARAMS,
    BufferedSignalItem,
    build_buffered_panel_signals,
    build_buffered_signal_panel,
    run_buffered_rebalance_kernel,
)
from backtest.rust_bridge import (
    ABI_VERSION,
    PENDING_SELL_RETRY_NOTE,
    KernelCorpActionSpec,
    KernelMarketData,
    KernelOrderSpec,
    KernelSignalSpec,
    KernelSymbolMigrationSpec,
    RebalanceRules,
    build_rust_kernel,
    is_rust_available,
    run_orders_kernel,
    run_rebalance_kernel,
    sequential_orthogonalize,
    to_micro,
)
from core.config import Settings
from core.market import SHANGHAI
from factors.preprocess import preprocess_cross_section, sequential_orthogonalize_maps
from ledger.account import FeeConfig


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _make_settings(root: Path) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return Settings(root=root, config={}, _credentials={})


def _make_weekdays(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _build_csr_market(
    dates: list[str],
    symbols: list[str],
    day_bars: list[list[tuple[int, float, float, float, float, float, int]]],
    *,
    day_is_trading: list[int] | None = None,
) -> KernelMarketData:
    offsets = array("I", [0])
    b_sym = array("I")
    b_exec = array("q")
    b_high = array("q")
    b_close = array("q")
    b_lu = array("q")
    b_ld = array("q")
    b_susp = bytearray()
    for bars in day_bars:
        for s_i, ex, hi, cl, lu, ld, su in sorted(bars, key=lambda x: x[0]):
            b_sym.append(s_i)
            b_exec.append(to_micro(ex))
            b_high.append(to_micro(hi))
            b_close.append(to_micro(cl))
            b_lu.append(to_micro(lu))
            b_ld.append(to_micro(ld))
            b_susp.append(su)
        offsets.append(len(b_sym))
    flags = bytearray(day_is_trading if day_is_trading is not None else [1] * len(dates))
    return KernelMarketData(
        dates=dates,
        symbols=symbols,
        day_is_trading=flags,
        day_bar_offsets=offsets,
        bar_sym_idx=b_sym,
        bar_exec_price_micro=b_exec,
        bar_high_price_micro=b_high,
        bar_close_price_micro=b_close,
        bar_limit_up_micro=b_lu,
        bar_limit_down_micro=b_ld,
        bar_suspended=b_susp,
    )


def _write_synthetic_history(
    root: Path,
    daily_rows: list[dict],
    adj_rows: list[dict] | None = None,
) -> None:
    hist_dir = root / "data" / "history"
    daily_dir = hist_dir / "daily_k"
    daily_dir.mkdir(parents=True, exist_ok=True)

    by_year: dict[int, list[dict]] = {}
    for row in daily_rows:
        yr = datetime.fromtimestamp(int(row["date_ms"]) / 1000.0, tz=SHANGHAI).year
        by_year.setdefault(yr, []).append(row)
    for yr, rows in by_year.items():
        pl.DataFrame(rows).sort(["thscode", "date_ms"]).write_parquet(daily_dir / f"year={yr}.parquet")

    adj_schema = {
        "thscode": pl.String,
        "ex_date_ms": pl.Int64,
        "dividend_per_share": pl.Float64,
        "per_share_bonus": pl.Float64,
        "allotment_ratio": pl.Float64,
        "allotment_price": pl.Float64,
    }
    pl.DataFrame(adj_rows or [], schema=adj_schema).write_parquet(hist_dir / "adjustment_events.parquet")


class TestRustAbiV3PendingSells(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

    def test_abi_v3_available_and_import_isolation(self) -> None:
        self.assertGreaterEqual(ABI_VERSION, 3)
        self.assertTrue(is_rust_available())
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest, backtest.rust_bridge, backtest.polars_kernel, "
                    "factors, factors.preprocess; "
                    "assert 'polars' not in sys.modules, 'polars leaked at import time'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_buffered_pending_sells_limit_down_suspension_bonus_no_dup_no_rebuy(self) -> None:
        # 5 trading days covering:
        # - d0: buy 600001.SH (sym 0) & 600002.SH (sym 1)
        # - d1: flat day (day_max_pos=0) + stop_loss=-8%:
        #       sym 0 hits -10% LIMIT DOWN -> rejected once (hard stop), sets pending_sell,
        #             and MUST NOT emit duplicate flat-day sell rejection on d1!
        #       sym 1 is SUSPENDED -> flat-day sell rejected (SUSPENDED), sets pending_sell!
        # - d2: non-rebalance day:
        #       sym 0 opens normally -> pending_sell auto-fills (note="跌停/停牌顺延卖出")!
        #       sym 1 is STILL SUSPENDED AND receives 10-for-2 bonus shares (per_share_bonus=0.2)
        #             + 0.5 CNY cash dividend -> pending_sell retries with (orig + bonus) shares -> rejected SUSPENDED!
        # - d3: rebalance day (day_max_pos=2) where sym 1 is ranked #1 in signals AND resumes trading!
        #       sym 1 pending_sell auto-fills ALL (orig + bonus) shares on d3 open ->
        #             marks exited_today so sym 1 MUST NOT be rebought on d3 despite rank #1!
        #       sym 0 (exited on d2) CAN be bought on d3 rank #2!
        # - d4: EOD mark-to-market verification
        dates = ["2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07"]
        symbols = ["600001.SH", "600002.SH"]
        day_bars = [
            # d0: buy both at 10.00 and 20.00
            [
                (0, 10.00, 10.20, 10.00, 11.00, 9.00, 0),
                (1, 20.00, 20.40, 20.00, 22.00, 18.00, 0),
            ],
            # d1: sym 0 limit down at 9.00 (-10% <= -8% stop loss AND flat day); sym 1 suspended
            [
                (0, 9.00, 9.20, 9.00, 11.00, 9.00, 0),
                (1, 20.00, 20.00, 20.00, 22.00, 18.00, 1),
            ],
            # d2: sym 0 opens at 9.25 (not limit down -> pending sell fills!); sym 1 still suspended + bonus CA
            [
                (0, 9.25, 9.50, 9.40, 9.90, 8.10, 0),
                (1, 16.25, 16.25, 16.25, 17.88, 14.63, 1),
            ],
            # d3: sym 1 resumes at 16.50 -> pending sell sells ALL (orig + bonus) shares, NO same-day rebuy!
            [
                (0, 9.50, 9.70, 9.60, 10.34, 8.46, 0),
                (1, 16.50, 16.80, 16.60, 17.88, 14.63, 0),
            ],
            # d4: quiet day
            [
                (0, 9.70, 9.90, 9.80, 10.56, 8.64, 0),
                (1, 16.70, 17.00, 16.80, 18.26, 14.94, 0),
            ],
        ]
        market = _build_csr_market(dates, symbols, day_bars)
        corp_actions = [
            KernelCorpActionSpec(
                day_idx=2,
                sym_idx=1,
                dividend_per_share=0.5,
                per_share_bonus=0.2,
                ref_price=(20.0 - 0.5) / 1.2,
                prev_close=20.0,
            )
        ]
        signals = [
            BufferedSignalItem(day_idx=0, sym_idx=0, rank=1, industry="银行", target_weight_pct=40.0),
            BufferedSignalItem(day_idx=0, sym_idx=1, rank=2, industry="医药", target_weight_pct=40.0),
            # d3: sym 1 is rank #1, sym 0 is rank #2
            BufferedSignalItem(day_idx=3, sym_idx=1, rank=1, industry="医药", target_weight_pct=40.0),
            BufferedSignalItem(day_idx=3, sym_idx=0, rank=2, industry="银行", target_weight_pct=40.0),
        ]
        rebal_caps = {0: 2, 1: 0, 3: 2}
        fees = FeeConfig(commission_rate_bps=1.0, min_commission_cents=500, stamp_tax_sell_bps=5.0, slippage_bps=10.0)
        initial_cash = 10_000_000  # 100,000 CNY

        out_rust = run_buffered_rebalance_kernel(
            market,
            signals,
            rebal_caps,
            buffer_size=5,
            max_per_industry=2,
            stop_loss_pct=-8.0,
            initial_cash_cents=initial_cash,
            fees=fees,
            corp_actions=corp_actions,
            carry_pending_sells=True,
            backend="rust",
        )
        out_py = run_buffered_rebalance_kernel(
            market,
            signals,
            rebal_caps,
            buffer_size=5,
            max_per_industry=2,
            stop_loss_pct=-8.0,
            initial_cash_cents=initial_cash,
            fees=fees,
            corp_actions=corp_actions,
            carry_pending_sells=True,
            backend="python",
        )
        self.assertEqual(out_rust.backend, "rust_cdylib")
        self.assertEqual(out_py.backend, "python")
        self.assertEqual(out_rust.nav_points, out_py.nav_points)
        self.assertEqual(out_rust.trades, out_py.trades)

        # d0 buys: sym 0 = 4000 shares (40% of 100k @ 10), sym 1 = 1900 shares (40% of ~99,955 post-fee equity @ 20)
        d0_buys = [t for t in out_rust.trades if t.trading_day == "2026-08-03"]
        self.assertEqual([(t.symbol, t.filled_shares) for t in d0_buys], [("600001.SH", 4000), ("600002.SH", 1900)])

        # d1: sym 0 MUST have ONLY 1 rejected sell (hard stop, NO duplicate flat-day sell!)
        d1_s0 = [t for t in out_rust.trades if t.trading_day == "2026-08-04" and t.symbol == "600001.SH"]
        self.assertEqual(len(d1_s0), 1)
        self.assertEqual(d1_s0[0].reject_code, "LIMIT_DOWN_NO_SELL")
        self.assertEqual(d1_s0[0].note, "硬止损退出")

        # d1: sym 1 suspended -> 1 rejected flat-day sell
        d1_s1 = [t for t in out_rust.trades if t.trading_day == "2026-08-04" and t.symbol == "600002.SH"]
        self.assertEqual(len(d1_s1), 1)
        self.assertEqual(d1_s1[0].reject_code, "SUSPENDED_OR_NO_PRICE")

        # d2: sym 0 auto-sold via pending retry; sym 1 retried with 2280 shares (1900 + 380 bonus) -> still suspended
        d2_trades = [t for t in out_rust.trades if t.trading_day == "2026-08-05"]
        self.assertEqual(len(d2_trades), 2)
        self.assertEqual(d2_trades[0].symbol, "600001.SH")
        self.assertEqual(d2_trades[0].filled_shares, 4000)
        self.assertIsNone(d2_trades[0].reject_code)
        self.assertEqual(d2_trades[0].note, PENDING_SELL_RETRY_NOTE)
        self.assertEqual(d2_trades[1].symbol, "600002.SH")
        self.assertEqual(d2_trades[1].requested_shares, 2280)
        self.assertEqual(d2_trades[1].reject_code, "SUSPENDED_OR_NO_PRICE")
        self.assertEqual(d2_trades[1].note, PENDING_SELL_RETRY_NOTE)

        # d3: sym 1 auto-sells ALL 2280 shares (orig + bonus) AND is NOT rebought on d3!
        #     sym 0 IS bought on d3 rank #2!
        d3_trades = [t for t in out_rust.trades if t.trading_day == "2026-08-06"]
        self.assertEqual(len(d3_trades), 2)
        self.assertEqual(d3_trades[0].symbol, "600002.SH")
        self.assertEqual(d3_trades[0].side, "sell")
        self.assertEqual(d3_trades[0].filled_shares, 2280)
        self.assertEqual(d3_trades[0].note, PENDING_SELL_RETRY_NOTE)
        self.assertEqual(d3_trades[1].symbol, "600001.SH")
        self.assertEqual(d3_trades[1].side, "buy")
        self.assertGreater(d3_trades[1].filled_shares, 0)

        # Reconcile all emitted orders with ledger/account.py for exact 0-cent parity!
        sym_to_idx = {s: i for i, s in enumerate(symbols)}
        day_to_idx = {d: i for i, d in enumerate(dates)}
        replay = [
            KernelOrderSpec(
                day_idx=day_to_idx[t.trading_day],
                sym_idx=sym_to_idx[t.symbol],
                side=t.side,
                shares=t.requested_shares,
            )
            for t in out_rust.trades
        ]
        rec = reconcile_orders_with_ledger(
            market,
            replay,
            initial_cash_cents=initial_cash,
            fees=fees,
            corp_actions=corp_actions,
            backend="rust",
        )
        self.assertTrue(rec["ok"], msg=str(rec["mismatches"]))
        self.assertEqual(rec["max_nav_diff_cents"], 0)
        self.assertEqual(rec["max_cash_diff_cents"], 0)
        self.assertEqual(rec["max_trade_diff_cents"], 0)

    def test_rebalance_kernel_pending_sells_rust_python_ledger_parity(self) -> None:
        dates = ["2026-08-10", "2026-08-11", "2026-08-12"]
        symbols = ["600001.SH", "600002.SH"]
        day_bars = [
            [
                (0, 10.00, 10.20, 10.00, 11.00, 9.00, 0),
                (1, 15.00, 15.20, 15.00, 16.50, 13.50, 0),
            ],
            # d1: rotate out sym 0, but sym 0 is limit down!
            [
                (0, 9.00, 9.10, 9.00, 11.00, 9.00, 0),
                (1, 15.20, 15.50, 15.30, 16.50, 13.50, 0),
            ],
            # d2: sym 0 opens at 9.30 -> auto-sold via pending retry, and NOT rebought despite signal!
            [
                (0, 9.30, 9.50, 9.40, 9.90, 8.10, 0),
                (1, 15.50, 15.80, 15.60, 16.83, 13.77, 0),
            ],
        ]
        market = _build_csr_market(dates, symbols, day_bars)
        signals = [
            KernelSignalSpec(day_idx=0, sym_idx=0, target_weight_pct=50.0),
            KernelSignalSpec(day_idx=1, sym_idx=1, target_weight_pct=40.0),
            KernelSignalSpec(day_idx=2, sym_idx=0, target_weight_pct=50.0),
        ]
        rules_on = RebalanceRules(max_positions=2, sell_not_in_target=True, carry_pending_sells=True)
        rules_off = RebalanceRules(max_positions=2, sell_not_in_target=True, carry_pending_sells=False)
        fees = FeeConfig()
        cash = 10_000_000

        out_r = run_rebalance_kernel(market, signals, rules_on, initial_cash_cents=cash, fees=fees, backend="rust")
        out_p = run_rebalance_kernel(market, signals, rules_on, initial_cash_cents=cash, fees=fees, backend="python")
        self.assertEqual(out_r.backend, "rust_cdylib")
        self.assertEqual(out_p.backend, "python")
        self.assertEqual(out_r.nav_points, out_p.nav_points)
        self.assertEqual(out_r.trades, out_p.trades)

        d2_s0 = [t for t in out_r.trades if t.trading_day == "2026-08-12" and t.symbol == "600001.SH"]
        self.assertEqual(len(d2_s0), 1)
        self.assertEqual(d2_s0[0].side, "sell")
        self.assertEqual(d2_s0[0].filled_shares, 5000)
        self.assertEqual(d2_s0[0].note, PENDING_SELL_RETRY_NOTE)

        # Legacy mode (carry_pending_sells=False) keeps sym 0 held on d2 (only sym 1 rotates out)
        out_off = run_rebalance_kernel(market, signals, rules_off, initial_cash_cents=cash, fees=fees, backend="rust")
        d2_off_s0 = [t for t in out_off.trades if t.trading_day == "2026-08-12" and t.symbol == "600001.SH"]
        self.assertEqual(d2_off_s0, [])
        self.assertEqual(out_off.nav_points[-1].positions_count, 1)
        self.assertEqual(out_r.nav_points[-1].positions_count, 0)

        # Ledger 0-cent parity check
        sym_to_idx = {s: i for i, s in enumerate(symbols)}
        day_to_idx = {d: i for i, d in enumerate(dates)}
        replay = [
            KernelOrderSpec(
                day_idx=day_to_idx[t.trading_day],
                sym_idx=sym_to_idx[t.symbol],
                side=t.side,
                shares=t.requested_shares,
            )
            for t in out_r.trades
        ]
        rec = reconcile_orders_with_ledger(market, replay, initial_cash_cents=cash, fees=fees, backend="rust")
        self.assertTrue(rec["ok"], msg=str(rec["mismatches"]))
        self.assertEqual(rec["max_nav_diff_cents"], 0)


class TestRustAbiV3SymbolMigrations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

    def test_orders_kernel_migration_zero_fee_zero_nav_jump(self) -> None:
        # Hold 300114.SZ (sym 0) across 2025-02-17 -> migrates 1:1 to 302132.SZ (sym 1)
        # Also test corp action on 302132.SZ on the migration day (runs AFTER migration!)
        dates = ["2025-02-14", "2025-02-17", "2025-02-18"]
        symbols = ["300114.SZ", "302132.SZ"]
        day_bars = [
            [(0, 60.00, 62.00, 61.00, 72.00, 48.00, 0)],
            [(1, 61.00, 61.50, 61.00, 73.20, 48.80, 0)],
            [(1, 63.00, 64.00, 63.50, 73.20, 48.80, 0)],
        ]
        market = _build_csr_market(dates, symbols, day_bars)
        migrations = [KernelSymbolMigrationSpec(day_idx=1, old_sym_idx=0, new_sym_idx=1)]
        orders = [
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=1000),
            # Selling old symbol on migration day must be rejected NO_POSITION; selling new symbol succeeds!
            KernelOrderSpec(day_idx=1, sym_idx=0, side="sell", shares=1000),
            KernelOrderSpec(day_idx=2, sym_idx=1, side="sell", shares=1000),
        ]
        fees = FeeConfig(commission_rate_bps=1.0, min_commission_cents=500, stamp_tax_sell_bps=5.0, slippage_bps=10.0)
        cash = 10_000_000

        out_r = run_orders_kernel(
            market, orders, initial_cash_cents=cash, fees=fees, symbol_migrations=migrations, backend="rust"
        )
        out_p = run_orders_kernel(
            market, orders, initial_cash_cents=cash, fees=fees, symbol_migrations=migrations, backend="python"
        )
        self.assertEqual(out_r.backend, "rust_cdylib")
        self.assertEqual(out_p.backend, "python")
        self.assertEqual(out_r.nav_points, out_p.nav_points)
        self.assertEqual(out_r.trades, out_p.trades)

        # Zero fee, zero cash change, zero NAV jump across migration day (d0 close=61.00, d1 close=61.00)
        self.assertEqual(out_r.nav_points[0].cash_cents, out_r.nav_points[1].cash_cents)
        self.assertEqual(out_r.nav_points[0].market_value_cents, out_r.nav_points[1].market_value_cents)
        self.assertEqual(out_r.nav_points[0].equity_cents, out_r.nav_points[1].equity_cents)
        self.assertEqual(out_r.nav_points[1].positions_count, 1)
        self.assertEqual(out_r.nav_points[1].missing_price_count, 0)
        self.assertEqual(out_r.trades[1].reject_code, "SUSPENDED_OR_NO_PRICE")
        self.assertIsNone(out_r.trades[2].reject_code)
        self.assertEqual(out_r.trades[2].filled_shares, 1000)
        self.assertEqual(out_r.nav_points[2].positions_count, 0)

    def test_buffered_and_rebalance_migration_carries_peak_and_pending_sell(self) -> None:
        # Scenario A (buffered): buy 300114.SZ on d0 @ 50.0 -> surges to high 60.0 (+20% peak) on d1 ->
        # migrates to 302132.SZ on d2 -> drops to 55.0 (-8.33% from carried peak 60.0) on d2 ->
        # trailing stop (activate +10%, drawdown 5%) MUST trigger on 302132.SZ on d2!
        dates = ["2025-02-13", "2025-02-14", "2025-02-17"]
        symbols = ["300114.SZ", "302132.SZ"]
        day_bars = [
            [(0, 50.00, 50.50, 50.00, 60.00, 40.00, 0)],
            [(0, 52.00, 60.00, 59.00, 60.00, 40.00, 0)],
            [(1, 55.00, 56.00, 55.50, 70.80, 47.20, 0)],
        ]
        market = _build_csr_market(dates, symbols, day_bars)
        migrations = [KernelSymbolMigrationSpec(day_idx=2, old_sym_idx=0, new_sym_idx=1)]
        buf_sigs = [BufferedSignalItem(day_idx=0, sym_idx=0, rank=1, industry="国防军工", target_weight_pct=50.0)]

        out_r = run_buffered_rebalance_kernel(
            market,
            buf_sigs,
            {0: 2},
            buffer_size=5,
            max_per_industry=2,
            trailing_activate_pct=10.0,
            trailing_drawdown_pct=5.0,
            initial_cash_cents=10_000_000,
            fees=FeeConfig(),
            carry_pending_sells=True,
            symbol_migrations=migrations,
            backend="rust",
        )
        out_p = run_buffered_rebalance_kernel(
            market,
            buf_sigs,
            {0: 2},
            buffer_size=5,
            max_per_industry=2,
            trailing_activate_pct=10.0,
            trailing_drawdown_pct=5.0,
            initial_cash_cents=10_000_000,
            fees=FeeConfig(),
            carry_pending_sells=True,
            symbol_migrations=migrations,
            backend="python",
        )
        self.assertEqual(out_r.nav_points, out_p.nav_points)
        self.assertEqual(out_r.trades, out_p.trades)
        self.assertEqual(len(out_r.trades), 2)
        self.assertEqual(out_r.trades[0].symbol, "300114.SZ")
        self.assertEqual(out_r.trades[0].side, "buy")
        self.assertEqual(out_r.trades[1].symbol, "302132.SZ")
        self.assertEqual(out_r.trades[1].side, "sell")
        self.assertEqual(out_r.trades[1].note, "移动止盈退出")
        self.assertEqual(out_r.trades[1].filled_shares, out_r.trades[0].filled_shares)

        # Scenario B (rebalance): 300114.SZ is suspended on d1 when rotated out -> pending sell carried ->
        # migrates to 302132.SZ on d2 -> pending sell auto-executes on 302132.SZ on d2!
        day_bars_b = [
            [(0, 50.00, 50.50, 50.00, 60.00, 40.00, 0), (1, 50.00, 50.00, 50.00, 60.00, 40.00, 1)],
            [(0, 50.00, 50.00, 50.00, 60.00, 40.00, 1)],  # 300114.SZ suspended on d1
            [(1, 51.00, 52.00, 51.50, 60.00, 40.00, 0)],  # 302132.SZ active on d2
        ]
        mkt_b = _build_csr_market(dates, symbols, day_bars_b)
        rebal_sigs = [
            KernelSignalSpec(day_idx=0, sym_idx=0, target_weight_pct=50.0),
            # d1 signals do not include sym 0 -> triggers sell_not_in_target on suspended sym 0!
            KernelSignalSpec(day_idx=1, sym_idx=1, target_weight_pct=50.0),
        ]
        rules = RebalanceRules(max_positions=2, sell_not_in_target=True, carry_pending_sells=True)
        r_b = run_rebalance_kernel(
            mkt_b, rebal_sigs, rules, initial_cash_cents=10_000_000, fees=FeeConfig(), symbol_migrations=migrations, backend="rust"
        )
        p_b = run_rebalance_kernel(
            mkt_b, rebal_sigs, rules, initial_cash_cents=10_000_000, fees=FeeConfig(), symbol_migrations=migrations, backend="python"
        )
        self.assertEqual(r_b.nav_points, p_b.nav_points)
        self.assertEqual(r_b.trades, p_b.trades)
        d2_sells = [t for t in r_b.trades if t.trading_day == "2025-02-17" and t.side == "sell"]
        self.assertEqual(len(d2_sells), 1)
        self.assertEqual(d2_sells[0].symbol, "302132.SZ")
        self.assertEqual(d2_sells[0].filled_shares, 1000)
        self.assertEqual(d2_sells[0].note, PENDING_SELL_RETRY_NOTE)
        self.assertEqual(r_b.nav_points[-1].positions_count, 0)


class TestSequentialOrthogonalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

    def test_rust_vs_python_parity_orthogonality_and_collinearity(self) -> None:
        rng = random.Random(20261201)
        n = 500
        f0 = [rng.gauss(10.0, 2.5) for _ in range(n)]
        f1 = [0.8 * f0[i] + rng.gauss(-3.0, 1.2) for i in range(n)]
        # Exact linear combination of intercept + f0 + f1 -> MUST be flagged collinear!
        f2_collinear = [2.5 * f0[i] - 1.5 * f1[i] + 7.25 for i in range(n)]
        # Constant column -> MUST be flagged collinear with intercept!
        f3_const = [42.0] * n
        # Independent column after collinear columns -> MUST still orthogonalize cleanly against f0, f1!
        f4_indep = [0.3 * f0[i] - 0.6 * f1[i] + rng.gauss(0.0, 3.0) for i in range(n)]

        matrix = [[f0[i], f1[i], f2_collinear[i], f3_const[i], f4_indep[i]] for i in range(n)]

        orth_r, diag_r, back_r = sequential_orthogonalize(matrix, tolerance=1e-10, backend="rust")
        orth_p, diag_p, back_p = sequential_orthogonalize(matrix, tolerance=1e-10, backend="python")
        self.assertEqual(back_r, "rust_cdylib")
        self.assertEqual(back_p, "python")

        max_diff = max(abs(orth_r[i][j] - orth_p[i][j]) for i in range(n) for j in range(5))
        self.assertLess(max_diff, 1e-12)
        for j in range(5):
            self.assertEqual(diag_r[j]["is_collinear"], diag_p[j]["is_collinear"])
            self.assertAlmostEqual(diag_r[j]["variance_retained"], diag_p[j]["variance_retained"], places=12)
            self.assertAlmostEqual(diag_r[j]["r_squared"], diag_p[j]["r_squared"], places=12)
            self.assertAlmostEqual(diag_r[j]["variance_retained"] + diag_r[j]["r_squared"], 1.0, places=12)

        # Collinearity assertions
        self.assertFalse(diag_r[0]["is_collinear"])
        self.assertAlmostEqual(diag_r[0]["variance_retained"], 1.0, places=12)
        self.assertAlmostEqual(diag_r[0]["r_squared"], 0.0, places=12)
        self.assertFalse(diag_r[1]["is_collinear"])
        self.assertTrue(0.0 < diag_r[1]["variance_retained"] < 1.0)
        self.assertTrue(diag_r[2]["is_collinear"])
        self.assertTrue(diag_r[3]["is_collinear"])
        self.assertFalse(diag_r[4]["is_collinear"])
        self.assertTrue(all(orth_r[i][2] == 0.0 and orth_r[i][3] == 0.0 for i in range(n)))

        # Zero mean and strict pairwise orthogonality across all output columns
        cols = [[orth_r[i][j] for i in range(n)] for j in range(5)]
        for j in range(5):
            self.assertAlmostEqual(sum(cols[j]) / n, 0.0, places=11)
        for j in range(5):
            for k in range(j + 1, 5):
                dot = sum(cols[j][i] * cols[k][i] for i in range(n))
                self.assertAlmostEqual(dot, 0.0, places=10)

        # Input validation edge cases
        self.assertEqual(sequential_orthogonalize([], backend="rust"), ([], [], "rust_cdylib"))
        self.assertEqual(sequential_orthogonalize([[], []], backend="rust"), ([[], []], [], "rust_cdylib"))
        with self.assertRaises(ValueError):
            sequential_orthogonalize([[1.0, 2.0], [3.0]], backend="rust")
        with self.assertRaises(ValueError):
            sequential_orthogonalize([[1.0, float("nan")], [2.0, 3.0]], backend="rust")
        with self.assertRaises(ValueError):
            sequential_orthogonalize([[1.0], [2.0]], tolerance=-1e-5, backend="rust")

    def test_preprocess_maps_zero_null_fill_and_pure_stdlib_isolation(self) -> None:
        f_a = {"S1": 1.0, "S2": 2.0, "S3": 4.0, "S4": 8.0, "S5": 16.0, "S_MISS_B": 5.0, "S_NAN": float("nan")}
        f_b = {"S1": 2.0, "S2": 5.0, "S3": 7.0, "S4": 15.0, "S5": 35.0, "S_MISS_B": None, "S_NAN": 1.0, "S_ONLY_B": 9.0}
        f_c = {k: (3.0 * f_a[k] - f_b[k] + 1.0) for k in ("S1", "S2", "S3", "S4", "S5")}

        maps_py, diags_py = sequential_orthogonalize_maps(
            [("f_a", f_a), ("f_b", f_b), ("f_c", f_c)], use_rust=False
        )
        maps_ru, diags_ru = sequential_orthogonalize_maps(
            [("f_a", f_a), ("f_b", f_b), ("f_c", f_c)], use_rust=True
        )
        expected_syms = {"S1", "S2", "S3", "S4", "S5"}
        for name in ("f_a", "f_b", "f_c"):
            self.assertEqual(set(maps_py[name].keys()), expected_syms)
            self.assertEqual(set(maps_ru[name].keys()), expected_syms)
            # Missing / NaN / single-factor symbols MUST NOT appear (zero silent zero-fill)
            for bad in ("S_MISS_B", "S_NAN", "S_ONLY_B"):
                self.assertNotIn(bad, maps_py[name])
            for sym in expected_syms:
                self.assertAlmostEqual(maps_py[name][sym], maps_ru[name][sym], places=12)
        self.assertTrue(diags_py[2]["is_collinear"])
        self.assertTrue(diags_ru[2]["is_collinear"])
        self.assertEqual(diags_py[0]["sample_count"], 5)

        # Pure-stdlib default (use_rust=False) must NOT import polars or backtest
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "from factors.preprocess import sequential_orthogonalize_maps; "
                    "out, d = sequential_orthogonalize_maps([('a', {'S1': 1.0, 'S2': 2.0, 'S3': 4.0}), "
                    "('b', {'S1': 2.0, 'S2': 5.0, 'S3': 7.0})]); "
                    "assert 'polars' not in sys.modules and 'backtest' not in sys.modules; "
                    "assert len(out['a']) == 3 and not d[1]['is_collinear']"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestLowRamBufferedSignalPanelAndVectorizedSignals(unittest.TestCase):
    def _build_synthetic_panel(self, tmp_dir: Path):
        days = _make_weekdays(date(2025, 1, 2), 85)
        syms = [f"6000{i:02d}.SH" for i in range(1, 25)] + ["830001.BJ"]
        inds = ["银行", "电子", "医药", "食品饮料"]
        rng = random.Random(12345)

        daily_rows: list[dict] = []
        dm_rows: list[dict] = []
        for d_i, d in enumerate(days):
            td = d.isoformat()
            for s_i, sym in enumerate(syms):
                is_susp = (s_i == 5 and d_i in (65, 66))
                if is_susp:
                    daily_rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": None,
                            "high_price": None,
                            "low_price": None,
                            "close_price": None,
                            "volume": 0.0,
                            "turnover": 0.0,
                        }
                    )
                else:
                    px = round(8.0 + s_i * 1.1 + d_i * 0.05 + rng.uniform(-0.3, 0.3), 2)
                    vol = 200_000.0 + s_i * 15_000.0 + d_i * 500.0
                    daily_rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": round(px * 0.995, 2),
                            "high_price": round(px * 1.02, 2),
                            "low_price": round(px * 0.98, 2),
                            "close_price": px,
                            "volume": vol,
                            "turnover": vol * px,
                        }
                    )
                to_v: float | None = round(0.8 + (s_i % 7) * 0.35 + rng.uniform(0.0, 0.25), 4)
                if s_i == 6 and d_i == 62:
                    to_v = 0.0  # breaks 20-day consecutive turnover
                mv_v = float((s_i + 2) * 3e9 + d_i * 1e7)
                dm_rows.append(
                    {
                        "symbol": sym,
                        "trade_date": td,
                        "turnover_rate": to_v,
                        "volume_ratio": 1.0,
                        "pe_ttm": 15.0,
                        "pb": 1.5,
                        "total_mv": mv_v,
                        "float_mv": mv_v * 0.8,
                    }
                )
        # Inject a duplicate daily_metrics row on a signal day to verify keep="last" parity
        dm_rows.append(
            {
                "symbol": syms[7],
                "trade_date": days[65].isoformat(),
                "turnover_rate": 0.0,  # overwrites earlier positive turnover -> must become missing!
                "volume_ratio": 1.0,
                "pe_ttm": 15.0,
                "pb": 1.5,
                "total_mv": float(9 * 3e9 + 65 * 1e7),
                "float_mv": float(9 * 2.4e9),
            }
        )

        st_rows = [
            {
                "symbol": syms[2],
                "name": "*ST样本",
                "start_date": days[60].isoformat(),
                "end_date": days[75].isoformat(),
                "is_st": True,
                "is_delisting_period": False,
                "is_risk_warning": True,
            }
        ]
        sw_rows = []
        for s_i, sym in enumerate(syms):
            if s_i == 3:
                continue  # missing industry -> must be excluded when neutralize_industry=True
            sw_rows.append(
                {
                    "symbol": sym,
                    "industry_code": f"8019{1 + (s_i % len(inds)):02d}.SI",
                    "industry_name": inds[s_i % len(inds)],
                    "in_date": "2021-07-30",
                    "out_date": None,
                }
            )

        fin_rows = []
        for s_i, sym in enumerate(syms):
            # Include one extreme outlier EP on sym 0 to exercise 3xMAD winsorization!
            profit = 8e9 if s_i == 0 else float((s_i + 1) * 1.2e8 * (1 if s_i != 4 else -1))
            fin_rows.append(
                {
                    "symbol": sym,
                    "report_period": "2024-09-30",
                    "ann_date": "2024-10-30",
                    "public_date": "2024-10-30",
                    "effective_date": "2024-10-31",
                    "ttm_effective_date": "2024-10-31",
                    "deducted_profit_ttm": profit,
                    "net_profit_attr_p_ttm": profit * 1.05,
                    "revenue_ttm": 5e9,
                    "ocf_ttm": profit * 1.2,
                    "equity_attr_p": 3e9,
                    "roe_ttm": 12.0 + s_i * 0.5,
                    "revenue_yoy": 10.0,
                    "debt_to_assets": 40.0,
                    "earnings_cash_content_ttm": 1.2,
                }
            )

        settings = _make_settings(tmp_dir)
        _write_synthetic_history(settings.root, daily_rows)
        aux_dir = settings.path("data") / "history" / "aux"
        (aux_dir / "daily_metrics").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(dm_rows).write_parquet(aux_dir / "daily_metrics" / "year=2025.parquet")
        pl.DataFrame(st_rows).write_parquet(aux_dir / "stock_st.parquet")
        pl.DataFrame(sw_rows).write_parquet(aux_dir / "sw_industry.parquet")
        pl.DataFrame(fin_rows).write_parquet(aux_dir / "financial_events.parquet")
        pl.DataFrame(
            {"trade_date": [d.isoformat() for d in days], "is_open": [1] * len(days)}
        ).write_parquet(aux_dir / "trade_cal.parquet")

        panel = load_history_panel(
            settings,
            start_date=days[60].isoformat(),
            end_date=days[-1].isoformat(),
            warmup_calendar_days=140,
            load_aux=("daily_metrics", "financial_ttm"),
        )
        return panel, days, syms

    def _ref_signals_pure_python(self, enriched_df: pl.DataFrame, trading_days: list[str], sig_dates: list[str], params: dict):
        cfg = {**DEFAULT_BUFFERED_PANEL_PARAMS, **params}
        td_pos = {d: i for i, d in enumerate(trading_days)}
        sig_to_exec = [(sd, trading_days[td_pos[sd] + 1]) for sd in sig_dates if sd in td_pos and td_pos[sd] < len(trading_days) - 1]
        out_by_day: dict[str, list[tuple[int, str, float, float, float]]] = {}
        for sd, _ed in sig_to_exec:
            day_df = enriched_df.filter(pl.col("trade_date") == sd)
            raw_ep, raw_to, inds, tmvs = {}, {}, {}, {}
            for r in day_df.iter_rows(named=True):
                if r["suspended"] or not r["close"] or r["close"] <= 0:
                    continue
                if cfg.get("exclude_bj", True) and str(r["symbol"]).endswith(".BJ"):
                    continue
                if cfg.get("exclude_st", True) and (r.get("is_st") or r.get("is_delisting_period") or r.get("is_risk_warning")):
                    continue
                if r.get("deducted_ep_ttm") is None or r.get("turnover_mean_20d") is None or r["turnover_mean_20d"] <= 0 or r.get("total_mv") is None or r["total_mv"] <= 0:
                    continue
                if float(cfg.get("min_amount_mean_20d") or 0.0) > 0:
                    if r.get("amount_mean_20d") is None or r["amount_mean_20d"] < float(cfg["min_amount_mean_20d"]):
                        continue
                if cfg.get("min_ma60_bias") is not None:
                    if r.get("ma60_bias") is None or r["ma60_bias"] < float(cfg["min_ma60_bias"]):
                        continue
                if cfg.get("max_ma60_bias") is not None:
                    if r.get("ma60_bias") is None or r["ma60_bias"] > float(cfg["max_ma60_bias"]):
                        continue
                sym = str(r["symbol"])
                raw_ep[sym] = float(r["deducted_ep_ttm"])
                raw_to[sym] = -float(r["turnover_mean_20d"])
                inds[sym] = str(r["sw_industry_name"]).strip() if r.get("sw_industry_name") else None
                tmvs[sym] = float(r["total_mv"])
            z_ep = preprocess_cross_section(
                raw_ep,
                industries=inds,
                total_mv=tmvs,
                winsorize_mad_n=cfg.get("winsorize_mad_n"),
                mad_scale=float(cfg.get("mad_scale", 1.4826)),
                neutralize_industry=bool(cfg.get("neutralize_industry", True)),
                neutralize_size=bool(cfg.get("neutralize_size", True)),
            )
            z_to = preprocess_cross_section(
                raw_to,
                industries=inds,
                total_mv=tmvs,
                winsorize_mad_n=cfg.get("winsorize_mad_n"),
                mad_scale=float(cfg.get("mad_scale", 1.4826)),
                neutralize_industry=bool(cfg.get("neutralize_industry", True)),
                neutralize_size=bool(cfg.get("neutralize_size", True)),
            )
            common = set(z_ep) & set(z_to)
            w_ep = float(cfg.get("ep_weight", 0.5))
            w_to = float(cfg.get("low_turnover_weight", 0.5))
            ranked = sorted(
                [(round(w_ep * z_ep[s] + w_to * z_to[s], 8), s, round(z_ep[s], 6), round(z_to[s], 6)) for s in common],
                key=lambda x: (-x[0], x[1]),
            )
            out_by_day[sd] = [(rk, s, sc, ze, zt) for rk, (sc, s, ze, zt) in enumerate(ranked[: int(cfg.get("buffer_size", 30))], start=1)]
        return out_by_day

    def test_low_ram_panel_and_vectorized_signals_exact_parity_plus_cooldowns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            panel, days, syms = self._build_synthetic_panel(Path(tmp))
            sig_dates = [days[60].isoformat(), days[65].isoformat(), days[75].isoformat(), days[82].isoformat()]

            full_enriched = build_enriched_factor_panel(panel)

            # 1. Default params (minimal columns, zero unnecessary bar rolling)
            fast_panel = build_buffered_signal_panel(panel, sig_dates, params={})
            self.assertNotIn("amount_mean_20d", fast_panel.columns)
            self.assertNotIn("ma60_bias", fast_panel.columns)
            self.assertEqual(set(fast_panel["trade_date"].unique().to_list()), set(sig_dates))

            sigs_fast, caps_fast = build_buffered_panel_signals(
                fast_panel, panel.trading_days, params={}, signal_dates=sig_dates
            )
            sigs_full, caps_full = build_buffered_panel_signals(
                full_enriched, panel.trading_days, params={}, signal_dates=sig_dates
            )
            self.assertEqual(caps_fast, caps_full)
            self.assertEqual(sigs_fast.to_dicts(), sigs_full.to_dicts())

            # Compare vectorized Polars signals vs pure-Python preprocess_cross_section reference (<= 1e-9)
            ref_by_day = self._ref_signals_pure_python(full_enriched, panel.trading_days, sig_dates, {})
            for sd in sig_dates:
                got_rows = sigs_fast.filter(pl.col("signal_date") == sd).to_dicts()
                ref_rows = ref_by_day[sd]
                self.assertEqual(len(got_rows), len(ref_rows), msg=f"row count mismatch on {sd}")
                for g, (rk, sym, sc, ze, zt) in zip(got_rows, ref_rows):
                    self.assertEqual(g["rank"], rk)
                    self.assertEqual(g["symbol"], sym)
                    self.assertLessEqual(abs(g["score"] - sc), 1e-9)
                    self.assertLessEqual(abs(g["z_ep"] - ze), 1e-6)
                    self.assertLessEqual(abs(g["z_neg_to"] - zt), 1e-6)

            # Duplicate daily_metrics zero-turnover override on syms[7] at days[65] must exclude syms[7] on days[65]
            d65_syms = set(sigs_fast.filter(pl.col("signal_date") == days[65].isoformat())["symbol"].to_list())
            self.assertNotIn(syms[7], d65_syms)

            # 2. Optional rolling filters enabled (min_amount_mean_20d & min_ma60_bias) + neutralize_size=False
            roll_params = {
                "min_amount_mean_20d": 1_000_000.0,
                "min_ma60_bias": -10.0,
                "max_ma60_bias": 30.0,
                "neutralize_industry": True,
                "neutralize_size": False,
            }
            fast_roll = build_buffered_signal_panel(panel, sig_dates, params=roll_params)
            self.assertIn("amount_mean_20d", fast_roll.columns)
            self.assertIn("ma60_bias", fast_roll.columns)
            sigs_roll, _ = build_buffered_panel_signals(
                fast_roll, panel.trading_days, params=roll_params, signal_dates=sig_dates
            )
            ref_roll = self._ref_signals_pure_python(full_enriched, panel.trading_days, sig_dates, roll_params)
            for sd in sig_dates:
                got_rows = sigs_roll.filter(pl.col("signal_date") == sd).to_dicts()
                ref_rows = ref_roll[sd]
                self.assertEqual([g["symbol"] for g in got_rows], [r[1] for r in ref_rows])
                for g, r in zip(got_rows, ref_rows):
                    self.assertLessEqual(abs(g["score"] - r[2]), 1e-9)

            # 3. Strict PIT restatement_cooldowns_df exclusion (inclusive [start, end], overlapping intervals!)
            target_sym = sigs_fast.filter(pl.col("signal_date") == days[65].isoformat())["symbol"][0]
            cooldowns_df = pl.DataFrame(
                [
                    {
                        "symbol": target_sym,
                        "cooldown_start": days[65].isoformat(),
                        "cooldown_end": days[75].isoformat(),
                    },
                    # Overlapping shorter interval on same symbol (must not duplicate rows!)
                    {
                        "symbol": target_sym,
                        "cooldown_start": days[64].isoformat(),
                        "cooldown_end": days[70].isoformat(),
                    },
                ]
            )
            sigs_cd, _ = build_buffered_panel_signals(
                fast_panel,
                panel.trading_days,
                params={},
                signal_dates=sig_dates,
                restatement_cooldowns_df=cooldowns_df,
            )
            # Before cooldown_start (days[60]) and after cooldown_end (days[82]): target_sym STILL present
            # During [days[65], days[75]]: target_sym MUST be excluded!
            for sd, should_be_excluded in (
                (days[60].isoformat(), False),
                (days[65].isoformat(), True),
                (days[75].isoformat(), True),
                (days[82].isoformat(), False),
            ):
                day_syms = sigs_cd.filter(pl.col("signal_date") == sd)["symbol"].to_list()
                self.assertEqual(len(day_syms), len(set(day_syms)), msg="duplicate symbols after cooldown anti-join")
                if should_be_excluded:
                    self.assertNotIn(target_sym, day_syms, msg=f"{target_sym} should be excluded on {sd}")
                else:
                    self.assertIn(target_sym, day_syms, msg=f"{target_sym} should remain eligible on {sd}")


if __name__ == "__main__":
    unittest.main()
