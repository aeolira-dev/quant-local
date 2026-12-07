"""Rust C-ABI v2 核（科创板 200 股规则、原生缓冲区调仓核）、零拷贝打包与 Polars 公开因子预计算单元测试。"""

from __future__ import annotations

from array import array
from datetime import date, datetime, time, timedelta
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from backtest.data_feed import PITMemoryFetcher, load_history_panel
from backtest.engine import reconcile_orders_with_ledger
from backtest.polars_kernel import (
    PRECOMPUTABLE_PUBLIC_FACTORS,
    BufferedSignalItem,
    _series_to_c_array,
    build_kernel_market_data,
    precompute_public_factors_panel,
    run_buffered_rebalance_kernel,
)
from backtest.rust_bridge import (
    ABI_VERSION,
    KernelCorpActionSpec,
    KernelMarketData,
    KernelOrderSpec,
    KernelSignalSpec,
    RebalanceRules,
    build_rust_kernel,
    is_rust_available,
    run_orders_kernel,
    run_rebalance_kernel,
    to_micro,
)
from core.config import Settings
from core.market import SHANGHAI
from factors import compute_factors, discover_factors
from ledger.account import FeeConfig, compute_target_buy_shares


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


class TestStarBoardKernelParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

    def test_abi_v2_and_zero_top_level_polars_import(self) -> None:
        self.assertGreaterEqual(ABI_VERSION, 2)
        self.assertTrue(is_rust_available())
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest, backtest.rust_bridge, backtest.polars_kernel; "
                    "assert 'polars' not in sys.modules, 'polars leaked into sys.modules'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_market_data_sym_is_star_auto_derived_and_validated(self) -> None:
        mkt = _build_csr_market(
            ["2026-06-08"],
            ["600000.SH", "688981.SH", "689009.SH", "300750.SZ", "000001.SZ"],
            [[(0, 10.0, 10.2, 10.1, 11.0, 9.0, 0)]],
        )
        self.assertEqual(list(mkt.sym_is_star), [0, 1, 1, 0, 0])
        self.assertFalse(mkt.is_star(0))
        self.assertTrue(mkt.is_star(1))
        self.assertTrue(mkt.is_star(2))
        self.assertFalse(mkt.is_star(3))
        self.assertFalse(mkt.is_star(99))

        with self.assertRaises(ValueError):
            KernelMarketData(
                dates=["2026-06-08"],
                symbols=["600000.SH", "688981.SH"],
                day_is_trading=bytearray([1]),
                day_bar_offsets=array("I", [0, 0]),
                bar_sym_idx=array("I"),
                bar_exec_price_micro=array("q"),
                bar_high_price_micro=array("q"),
                bar_close_price_micro=array("q"),
                bar_limit_up_micro=array("q"),
                bar_limit_down_micro=array("q"),
                bar_suspended=bytearray(),
                sym_is_star=bytearray([0]),
            )

    def test_star_board_orders_three_way_zero_cent_parity(self) -> None:
        dates = ["2026-06-08", "2026-06-09", "2026-06-10", "2026-06-11"]
        symbols = ["688981.SH", "600000.SH", "688001.SH"]
        day_bars = [
            # d0: buy tests
            [
                (0, 50.25, 51.00, 50.50, 60.00, 40.00, 0),
                (1, 10.10, 10.30, 10.20, 11.11, 9.09, 0),
                (2, 32.40, 33.00, 32.80, 38.88, 25.92, 0),
            ],
            # d1: partial sell tests + STAR corp action on 688001.SH
            [
                (0, 52.17, 53.00, 52.00, 60.60, 40.40, 0),
                (1, 10.50, 10.60, 10.55, 11.22, 9.18, 0),
                (2, 29.00, 29.80, 29.50, 35.00, 23.00, 0),
            ],
            # d2: odd-lot full liquidation tests
            [
                (0, 51.80, 52.50, 52.10, 62.40, 41.60, 0),
                (1, 10.40, 10.60, 10.45, 11.61, 9.50, 0),
                (2, 29.75, 30.20, 30.00, 35.40, 23.60, 0),
            ],
            # d3: empty position sell tests
            [
                (0, 52.00, 52.50, 52.10, 62.52, 41.68, 0),
                (1, 10.60, 10.70, 10.65, 11.50, 9.41, 0),
                (2, 30.10, 30.50, 30.20, 36.00, 24.00, 0),
            ],
        ]
        market = _build_csr_market(dates, symbols, day_bars)
        corp_actions = [
            KernelCorpActionSpec(
                day_idx=1,
                sym_idx=2,
                dividend_per_share=0.5,
                per_share_bonus=0.1,
                ref_price=(32.80 - 0.5) / 1.1,
                prev_close=32.80,
            )
        ]
        orders = [
            # d0: STAR buy < 200 rejected; >= 200 by 1 share accepted; mainboard non-100 rejected
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=100),  # INVALID_LOT_SIZE
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=199),  # INVALID_LOT_SIZE
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=253),  # filled
            KernelOrderSpec(day_idx=0, sym_idx=1, side="buy", shares=253),  # INVALID_LOT_SIZE (mainboard)
            KernelOrderSpec(day_idx=0, sym_idx=1, side="buy", shares=300),  # filled
            KernelOrderSpec(day_idx=0, sym_idx=2, side="buy", shares=215),  # filled (+10% bonus on d1 -> 236 + 0.5 frac cash)
            # d1: STAR partial sell < 200 rejected; >= 200 by 1 share accepted; mainboard partial sell 150 rejected
            KernelOrderSpec(day_idx=1, sym_idx=0, side="sell", shares=150),  # INVALID_LOT_SIZE
            KernelOrderSpec(day_idx=1, sym_idx=0, side="sell", shares=201),  # filled (leaves 52 odd-lot)
            KernelOrderSpec(day_idx=1, sym_idx=1, side="sell", shares=150),  # INVALID_LOT_SIZE
            KernelOrderSpec(day_idx=1, sym_idx=1, side="sell", shares=100),  # filled (leaves 200)
            # d2: full liquidation of remaining 52 STAR odd-lot shares & 236 post-bonus STAR shares & 200 mainboard
            KernelOrderSpec(day_idx=2, sym_idx=0, side="sell", shares=52),   # filled (full liquidation)
            KernelOrderSpec(day_idx=2, sym_idx=2, side="sell", shares=236),  # filled (full liquidation)
            KernelOrderSpec(day_idx=2, sym_idx=1, side="sell", shares=200),  # filled
            # d3: selling with zero position (STAR < 200 -> lot_size; STAR >= 200 -> no_position)
            KernelOrderSpec(day_idx=3, sym_idx=0, side="sell", shares=100),  # INVALID_LOT_SIZE
            KernelOrderSpec(day_idx=3, sym_idx=0, side="sell", shares=200),  # NO_POSITION
        ]
        fees = FeeConfig(commission_rate_bps=1.0, min_commission_cents=500, stamp_tax_sell_bps=5.0, slippage_bps=10.0)
        initial_cash = 50_000_000

        out_rust = run_orders_kernel(
            market, orders, initial_cash_cents=initial_cash, fees=fees, corp_actions=corp_actions, backend="rust"
        )
        out_py = run_orders_kernel(
            market, orders, initial_cash_cents=initial_cash, fees=fees, corp_actions=corp_actions, backend="python"
        )
        self.assertEqual(out_rust.backend, "rust_cdylib")
        self.assertEqual(out_py.backend, "python")
        self.assertEqual(out_rust.nav_points, out_py.nav_points)
        self.assertEqual(out_rust.trades, out_py.trades)

        expected_codes = [
            "INVALID_LOT_SIZE",
            "INVALID_LOT_SIZE",
            None,
            "INVALID_LOT_SIZE",
            None,
            None,
            "INVALID_LOT_SIZE",
            None,
            "INVALID_LOT_SIZE",
            None,
            None,
            None,
            None,
            "INVALID_LOT_SIZE",
            "NO_POSITION",
        ]
        self.assertEqual([t.reject_code for t in out_rust.trades], expected_codes)
        self.assertEqual(out_rust.trades[2].filled_shares, 253)
        self.assertEqual(out_rust.trades[7].filled_shares, 201)
        self.assertEqual(out_rust.trades[10].filled_shares, 52)
        self.assertEqual(out_rust.trades[11].filled_shares, 236)

        rec_rust = reconcile_orders_with_ledger(
            market, orders, initial_cash_cents=initial_cash, fees=fees, corp_actions=corp_actions, kernel_output=out_rust
        )
        rec_py = reconcile_orders_with_ledger(
            market, orders, initial_cash_cents=initial_cash, fees=fees, corp_actions=corp_actions, kernel_output=out_py
        )
        self.assertTrue(rec_rust["ok"], msg=str(rec_rust["mismatches"]))
        self.assertTrue(rec_py["ok"], msg=str(rec_py["mismatches"]))
        self.assertEqual(rec_rust["max_nav_diff_cents"], 0)
        self.assertEqual(rec_rust["max_cash_diff_cents"], 0)
        self.assertEqual(rec_rust["max_trade_diff_cents"], 0)

    def test_star_board_rebalance_sizing_rust_python_ledger_parity(self) -> None:
        # 100,000 yuan * 10% = 10,000 yuan:
        # - 688981.SH @ 45.00 -> 222 shares (STAR 1-share increment >= 200)
        # - 688002.SH @ 60.00 -> 166 < 200 -> skipped (0 shares)
        # - 600000.SH @ 45.00 -> 200 shares (mainboard 100-share lot)
        # - 688003.SH suspended -> emits REJECT_SUSPENDED with requested_shares=200
        dates = ["2026-06-08", "2026-06-09"]
        symbols = ["688981.SH", "688002.SH", "600000.SH", "688003.SH"]
        day_bars = [
            [
                (0, 45.00, 46.00, 45.50, 54.00, 36.00, 0),
                (1, 60.00, 61.00, 60.50, 72.00, 48.00, 0),
                (2, 45.00, 46.00, 45.20, 49.50, 40.50, 0),
                (3, 30.00, 30.00, 30.00, 36.00, 24.00, 1),  # suspended
            ],
            [
                (0, 46.20, 47.00, 46.50, 54.60, 36.40, 0),
                (1, 61.00, 62.00, 61.50, 72.60, 48.40, 0),
                (2, 45.80, 46.20, 46.00, 49.72, 40.68, 0),
                (3, 30.00, 30.00, 30.00, 36.00, 24.00, 0),
            ],
        ]
        market = _build_csr_market(dates, symbols, day_bars)
        signals = [
            KernelSignalSpec(day_idx=0, sym_idx=0, target_weight_pct=10.0),
            KernelSignalSpec(day_idx=0, sym_idx=1, target_weight_pct=10.0),
            KernelSignalSpec(day_idx=0, sym_idx=2, target_weight_pct=10.0),
            KernelSignalSpec(day_idx=0, sym_idx=3, target_weight_pct=10.0),
        ]
        rules = RebalanceRules(max_positions=4, sell_not_in_target=False)
        initial_cash = 10_000_000
        fees = FeeConfig()

        out_rust = run_rebalance_kernel(
            market, signals, rules, initial_cash_cents=initial_cash, fees=fees, backend="rust"
        )
        out_py = run_rebalance_kernel(
            market, signals, rules, initial_cash_cents=initial_cash, fees=fees, backend="python"
        )
        self.assertEqual(out_rust.backend, "rust_cdylib")
        self.assertEqual(out_py.backend, "python")
        self.assertEqual(out_rust.nav_points, out_py.nav_points)
        self.assertEqual(out_rust.trades, out_py.trades)

        # Verify exact STAR sizing vs ledger.account.compute_target_buy_shares
        self.assertEqual(len(out_rust.trades), 3)
        self.assertEqual(out_rust.trades[0].symbol, "688981.SH")
        self.assertEqual(
            out_rust.trades[0].filled_shares,
            compute_target_buy_shares(initial_cash, 10.0, 45.0, symbol="688981.SH"),
        )
        self.assertEqual(out_rust.trades[0].filled_shares, 222)
        self.assertEqual(out_rust.trades[1].symbol, "600000.SH")
        self.assertEqual(out_rust.trades[1].filled_shares, 200)
        self.assertEqual(out_rust.trades[2].symbol, "688003.SH")
        self.assertEqual(out_rust.trades[2].reject_code, "SUSPENDED_OR_NO_PRICE")
        self.assertEqual(out_rust.trades[2].requested_shares, 200)

        # Replay filled trades through ledger for 0-cent check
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
            if t.is_filled
        ]
        rec = reconcile_orders_with_ledger(
            market, replay, initial_cash_cents=initial_cash, fees=fees, backend="rust"
        )
        self.assertTrue(rec["ok"], msg=str(rec["mismatches"]))
        self.assertEqual(rec["max_nav_diff_cents"], 0)
        self.assertEqual(rec["max_trade_diff_cents"], 0)


class TestBufferedRebalanceRustParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

    def test_buffered_rebalance_full_feature_rust_vs_python_and_ledger_zero_cent_parity(self) -> None:
        # 8 days covering:
        # - d0: rebalance (max_pos=3, buffer=5, max_per_ind=2); buy 688981.SH (STAR 200+1 sizing),
        #       600001.SH (bank), 600002.SH (bank); skip 600003.SH (3rd bank), skip 600004.SH (gain > +4%),
        #       skip 600005.SH (gain < -3%), skip 600006.SH (limit up)
        # - d1: non-trading day
        # - d2: corp action on 688981.SH + hard stop-loss on 600002.SH (-9% <= -8%) + peak surge on 600001.SH (+14%)
        # - d3: trailing stop on 600001.SH (drawdown -6% <= -5% from +14% peak)
        # - d4: rebalance (max_pos=3); buffer keep + buffer exit + industry cap exit + limit-down blocked sell
        # - d5: non-rebalance day
        # - d6: dynamic max_positions=0 flat day -> liquidates all sellable positions
        # - d7: rebalance again after flat day with fresh buys
        dates = [
            "2026-07-01",
            "2026-07-02",
            "2026-07-03",
            "2026-07-06",
            "2026-07-07",
            "2026-07-08",
            "2026-07-09",
            "2026-07-10",
        ]
        symbols = [
            "688981.SH",  # 0: STAR, tech
            "600001.SH",  # 1: bank
            "600002.SH",  # 2: bank
            "600003.SH",  # 3: bank (industry capped on d0)
            "600004.SH",  # 4: food (over max_confirm_gain on d0)
            "600005.SH",  # 5: food (below min_confirm_gain on d0)
            "600006.SH",  # 6: tech (limit up on d0)
            "600007.SH",  # 7: pharma
        ]
        day_is_trading = [1, 0, 1, 1, 1, 1, 1, 1]
        day_bars = [
            # d0
            [
                (0, 42.15, 42.80, 42.40, 50.00, 34.00, 0),
                (1, 10.10, 10.30, 10.20, 11.00, 9.00, 0),
                (2, 12.00, 12.20, 12.10, 13.20, 10.80, 0),
                (3, 15.00, 15.20, 15.10, 16.50, 13.50, 0),
                (4, 21.00, 21.20, 21.10, 22.00, 18.00, 0),  # prev_close 20.0 -> +5% > +4%
                (5, 19.20, 19.50, 19.30, 22.00, 18.00, 0),  # prev_close 20.0 -> -4% < -3%
                (6, 11.00, 11.00, 11.00, 11.00, 9.00, 0),   # limit up
                (7, 18.10, 18.40, 18.20, 19.80, 16.20, 0),
            ],
            # d1: non-trading
            [],
            # d2: 688981 ex-div/bonus; 600001 surges to 11.60 (+14.8% peak); 600002 crashes to 10.80 (-10% hard stop)
            [
                (0, 38.00, 38.60, 38.20, 45.00, 31.00, 0),
                (1, 11.40, 11.65, 11.55, 11.80, 9.18, 0),
                (2, 10.80, 11.00, 10.85, 13.31, 10.70, 0),  # not limit down, triggers -8% hard stop
                (3, 15.10, 15.30, 15.20, 16.61, 13.59, 0),
                (4, 21.20, 21.40, 21.30, 23.21, 18.99, 0),
                (5, 19.40, 19.60, 19.50, 21.23, 17.37, 0),
                (6, 11.20, 11.40, 11.30, 12.10, 9.90, 0),
                (7, 18.20, 18.50, 18.30, 20.02, 16.38, 0),
            ],
            # d3: 600001 drops to 10.95 (-6.0% from peak 11.65 -> triggers trailing stop!)
            [
                (0, 38.50, 39.00, 38.80, 45.84, 30.56, 0),
                (1, 10.95, 11.10, 10.98, 12.71, 10.40, 0),
                (2, 10.90, 11.00, 10.95, 11.94, 9.77, 0),
                (3, 15.20, 15.40, 15.30, 16.72, 13.68, 0),
                (4, 21.30, 21.50, 21.40, 23.43, 19.17, 0),
                (5, 19.50, 19.70, 19.60, 21.45, 17.55, 0),
                (6, 11.30, 11.50, 11.40, 12.43, 10.17, 0),
                (7, 18.40, 18.60, 18.50, 20.13, 16.47, 0),
            ],
            # d4: rebalance; 688981 kept in buffer rank 4; buy 600003 & 600007
            [
                (0, 39.00, 39.50, 39.20, 46.56, 31.04, 0),
                (1, 11.00, 11.20, 11.10, 12.08, 9.88, 0),
                (2, 11.00, 11.20, 11.10, 12.05, 9.86, 0),
                (3, 15.35, 15.50, 15.40, 16.83, 13.77, 0),
                (4, 21.50, 21.70, 21.60, 23.54, 19.26, 0),
                (5, 19.65, 19.80, 19.70, 21.56, 17.64, 0),
                (6, 11.45, 11.60, 11.50, 12.54, 10.26, 0),
                (7, 18.60, 18.90, 18.80, 20.35, 16.65, 0),
            ],
            # d5: non-rebalance day
            [
                (0, 39.30, 39.80, 39.60, 47.04, 31.36, 0),
                (3, 15.45, 15.60, 15.50, 16.94, 13.86, 0),
                (7, 18.85, 19.10, 19.00, 20.68, 16.92, 0),
            ],
            # d6: flat day (day_max_pos=0); 600007 is limit-down so sell rejected and stays held!
            [
                (0, 39.80, 40.20, 40.00, 47.52, 31.68, 0),
                (3, 15.60, 15.80, 15.70, 17.05, 13.95, 0),
                (7, 17.10, 17.50, 17.10, 20.90, 17.10, 0),  # limit down!
            ],
            # d7: rebalance (max_pos=3); 600007 drops out of buffer -> sold; buys new rank 1 & 2
            [
                (0, 40.20, 40.60, 40.40, 48.00, 32.00, 0),
                (1, 11.20, 11.40, 11.30, 12.21, 9.99, 0),
                (4, 21.80, 22.00, 21.90, 23.76, 19.44, 0),
                (7, 17.40, 17.80, 17.60, 18.81, 15.39, 0),
            ],
        ]
        market = _build_csr_market(dates, symbols, day_bars, day_is_trading=day_is_trading)
        corp_actions = [
            KernelCorpActionSpec(
                day_idx=2,
                sym_idx=0,
                dividend_per_share=0.4,
                per_share_bonus=0.1,
                ref_price=(42.40 - 0.4) / 1.1,
                prev_close=42.40,
            )
        ]
        prev_close_map = {
            (0, 0): 42.00,
            (0, 1): 10.00,
            (0, 2): 12.00,
            (0, 3): 15.00,
            (0, 4): 20.00,  # +5.0% -> filtered out
            (0, 5): 20.00,  # -4.0% -> filtered out
            (0, 6): 10.00,  # limit up -> filtered out
            (0, 7): 18.00,
            (4, 0): 38.80,
            (4, 3): 15.30,
            (4, 4): 21.40,
            (4, 7): 18.50,
            (7, 0): 40.00,
            (7, 1): 11.10,
            (7, 4): 21.60,
        }
        signals = [
            # d0 signals (deliberately unsorted order to verify rank sorting parity)
            # rank 1..3 filtered by confirm gain / limit up; rank 4 (sym 0), 5 (sym 1), 6 (sym 2) bought!
            BufferedSignalItem(day_idx=0, sym_idx=7, rank=8, industry="医药", target_weight_pct=25.0, ref_close=18.0),
            BufferedSignalItem(day_idx=0, sym_idx=4, rank=1, industry="食品", target_weight_pct=25.0, ref_close=20.0),
            BufferedSignalItem(day_idx=0, sym_idx=5, rank=2, industry="食品", target_weight_pct=25.0, ref_close=20.0),
            BufferedSignalItem(day_idx=0, sym_idx=6, rank=3, industry="电子", target_weight_pct=25.0, ref_close=10.0),
            BufferedSignalItem(day_idx=0, sym_idx=0, rank=4, industry="电子", target_weight_pct=25.0, ref_close=42.0),
            BufferedSignalItem(day_idx=0, sym_idx=1, rank=5, industry="银行", target_weight_pct=25.0, ref_close=10.0),
            BufferedSignalItem(day_idx=0, sym_idx=2, rank=6, industry="银行", target_weight_pct=25.0, ref_close=12.0),
            BufferedSignalItem(day_idx=0, sym_idx=3, rank=7, industry="银行", target_weight_pct=25.0, ref_close=15.0),
            # d4 signals: 688981 still in buffer (rank 4 -> keep); buy 600003 (rank 1) & 600007 (rank 2)
            BufferedSignalItem(day_idx=4, sym_idx=3, rank=1, industry="银行", target_weight_pct=25.0, ref_close=15.3),
            BufferedSignalItem(day_idx=4, sym_idx=7, rank=2, industry="医药", target_weight_pct=25.0, ref_close=18.5),
            BufferedSignalItem(day_idx=4, sym_idx=4, rank=3, industry="食品", target_weight_pct=25.0, ref_close=21.4),
            BufferedSignalItem(day_idx=4, sym_idx=0, rank=4, industry="电子", target_weight_pct=25.0, ref_close=38.8),
            # d7 signals: 600007 dropped out -> sold; buy 688981 & 600001 & 600004
            BufferedSignalItem(day_idx=7, sym_idx=0, rank=1, industry="电子", target_weight_pct=25.0, ref_close=40.0),
            BufferedSignalItem(day_idx=7, sym_idx=1, rank=2, industry="银行", target_weight_pct=25.0, ref_close=11.1),
            BufferedSignalItem(day_idx=7, sym_idx=4, rank=3, industry="食品", target_weight_pct=25.0, ref_close=21.6),
        ]
        rebal_caps = {0: 3, 4: 3, 6: 0, 7: 3}
        fees = FeeConfig(commission_rate_bps=1.0, min_commission_cents=500, stamp_tax_sell_bps=5.0, slippage_bps=10.0)
        initial_cash = 10_000_000

        out_rust = run_buffered_rebalance_kernel(
            market,
            signals,
            rebal_caps,
            buffer_size=8,
            max_per_industry=2,
            min_confirm_gain_pct=-3.0,
            max_confirm_gain_pct=4.0,
            stop_loss_pct=-8.0,
            trailing_activate_pct=10.0,
            trailing_drawdown_pct=5.0,
            prev_close_by_day_sym=prev_close_map,
            initial_cash_cents=initial_cash,
            fees=fees,
            corp_actions=corp_actions,
            backend="rust",
        )
        out_py = run_buffered_rebalance_kernel(
            market,
            signals,
            rebal_caps,
            buffer_size=8,
            max_per_industry=2,
            min_confirm_gain_pct=-3.0,
            max_confirm_gain_pct=4.0,
            stop_loss_pct=-8.0,
            trailing_activate_pct=10.0,
            trailing_drawdown_pct=5.0,
            prev_close_by_day_sym=prev_close_map,
            initial_cash_cents=initial_cash,
            fees=fees,
            corp_actions=corp_actions,
            backend="python",
        )

        self.assertEqual(out_rust.backend, "rust_cdylib")
        self.assertEqual(out_py.backend, "python")
        self.assertEqual(out_rust.nav_points, out_py.nav_points)
        self.assertEqual(out_rust.trades, out_py.trades)

        # Verify key behavioral milestones actually executed!
        notes = [t.note for t in out_rust.trades]
        self.assertIn("硬止损退出", notes)
        self.assertIn("移动止盈退出", notes)
        self.assertIn("择时空仓清仓退出", notes)
        self.assertIn("跌出前 8 名缓冲区退出", notes)
        # Verify STAR stock bought non-multiple-of-100 shares on d0 (25% of 100k @ 42.15 -> floor(25000/42.15) = 593)
        star_buys_d0 = [t for t in out_rust.trades if t.trading_day == "2026-07-01" and t.symbol == "688981.SH"]
        self.assertEqual(len(star_buys_d0), 1)
        self.assertEqual(star_buys_d0[0].filled_shares, 593)
        # Verify limit-down sell on d6 for 600007.SH was rejected in both hard-stop and flat-day steps
        ld_sells = [t for t in out_rust.trades if t.trading_day == "2026-07-09" and t.symbol == "600007.SH"]
        self.assertEqual([t.note for t in ld_sells], ["硬止损退出", "择时空仓清仓退出"])
        self.assertTrue(all(t.reject_code == "LIMIT_DOWN_NO_SELL" for t in ld_sells))

        # Reconcile all emitted orders against ledger/account.py with 0-cent error!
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
        self.assertEqual(
            [p.equity_cents for p in out_rust.nav_points],
            [
                p.equity_cents
                for p in run_orders_kernel(
                    market, replay, initial_cash_cents=initial_cash, fees=fees, corp_actions=corp_actions, backend="rust"
                ).nav_points
            ],
        )

    def test_buffered_rebalance_industry_cap_exit_and_large_buffer_resize(self) -> None:
        # 1) Test industry-cap trimming exit when existing holdings in same industry exceed max_per_industry
        # 2) Also test > 300 orders to trigger Rust output buffer auto-expansion
        n_days = 160
        days = _make_weekdays(date(2025, 1, 2), n_days)
        dates = [d.isoformat() for d in days]
        symbols = ["600001.SH", "600002.SH", "600003.SH", "600004.SH"]
        day_bars = [
            [(s, 10.0 + 0.01 * d + s, 10.2 + 0.01 * d + s, 10.0 + 0.01 * d + s, 20.0, 5.0, 0) for s in range(4)]
            for d in range(n_days)
        ]
        market = _build_csr_market(dates, symbols, day_bars)

        signals: list[BufferedSignalItem] = []
        caps: dict[int, int] = {}
        # d0: buy 0,1,2 initially with different industries; d1: reclassify 0,1,2 all to "银行" with max_per_ind=1 -> trims 2 of them!
        caps[0] = 3
        signals.extend(
            [
                BufferedSignalItem(0, 0, 1, "电子", 25.0),
                BufferedSignalItem(0, 1, 2, "医药", 25.0),
                BufferedSignalItem(0, 2, 3, "食品", 25.0),
            ]
        )
        caps[1] = 3
        signals.extend(
            [
                BufferedSignalItem(1, 0, 1, "银行", 25.0),
                BufferedSignalItem(1, 1, 2, "银行", 25.0),
                BufferedSignalItem(1, 2, 3, "银行", 25.0),
                BufferedSignalItem(1, 3, 4, "电子", 25.0),
            ]
        )
        # Rotate every day from d2..d159 so > 300 orders are emitted (tests cap resize in Rust bridge!)
        for d in range(2, n_days):
            caps[d] = 2
            a = d % 4
            b = (d + 1) % 4
            signals.append(BufferedSignalItem(d, a, 1, "电子", 40.0))
            signals.append(BufferedSignalItem(d, b, 2, "医药", 40.0))

        out_rust = run_buffered_rebalance_kernel(
            market, signals, caps, buffer_size=4, max_per_industry=1, initial_cash_cents=10_000_000, backend="rust"
        )
        out_py = run_buffered_rebalance_kernel(
            market, signals, caps, buffer_size=4, max_per_industry=1, initial_cash_cents=10_000_000, backend="python"
        )
        self.assertEqual(out_rust.backend, "rust_cdylib")
        self.assertEqual(out_py.backend, "python")
        self.assertGreater(len(out_rust.trades), 300)
        self.assertIn("超出单行业上限 1 只退出", [t.note for t in out_rust.trades])
        self.assertEqual(out_rust.nav_points, out_py.nav_points)
        self.assertEqual(out_rust.trades, out_py.trades)

    def test_buffered_rebalance_callbacks_and_backend_fallback(self) -> None:
        market = _build_csr_market(
            ["2026-07-01", "2026-07-02"],
            ["600000.SH"],
            [
                [(0, 10.0, 10.2, 10.0, 11.0, 9.0, 0)],
                [(0, 10.5, 10.8, 10.6, 11.0, 9.0, 0)],
            ],
        )
        signals = [BufferedSignalItem(0, 0, 1, "银行", 50.0)]
        caps = {0: 1}

        # With extra_exit_predicate: auto falls back cleanly to python, rust raises ValueError
        pred = lambda d, s, px, cost: "自定义退出" if d == 1 else None
        out_cb = run_buffered_rebalance_kernel(
            market, signals, caps, extra_exit_predicate=pred, backend="auto"
        )
        self.assertEqual(out_cb.backend, "python")
        self.assertEqual([t.note for t in out_cb.trades], ["缓冲区第1名买入", "自定义退出"])

        with self.assertRaises(ValueError):
            run_buffered_rebalance_kernel(
                market, signals, caps, extra_exit_predicate=pred, backend="rust"
            )

        with self.assertRaises(ValueError):
            run_buffered_rebalance_kernel(
                market, signals, caps, sym_industry_lookup=lambda d, s: "银行", backend="rust"
            )

        # Simulate missing Rust DLL: auto -> python, rust -> RuntimeError
        with patch("backtest.rust_bridge.load_rust_library", return_value=None):
            out_fb = run_buffered_rebalance_kernel(market, signals, caps, backend="auto")
            self.assertEqual(out_fb.backend, "python")
            with self.assertRaises(RuntimeError):
                run_buffered_rebalance_kernel(market, signals, caps, backend="rust")

        # Zero trading days parity
        empty_mkt = _build_csr_market([], ["600000.SH"], [])
        z_rust = run_buffered_rebalance_kernel(empty_mkt, [], {}, backend="rust")
        z_py = run_buffered_rebalance_kernel(empty_mkt, [], {}, backend="python")
        self.assertEqual(z_rust.backend, "rust_cdylib")
        self.assertEqual(z_py.backend, "python")
        self.assertEqual(z_rust.nav_points, [])
        self.assertEqual(z_rust.trades, [])


class TestZeroCopyKernelMarketPacking(unittest.TestCase):
    def test_series_to_c_array_edge_cases(self) -> None:
        # Empty
        self.assertEqual(_series_to_c_array(pl.Series([], dtype=pl.Int64), "q", 8), array("q"))
        self.assertEqual(_series_to_c_array(pl.Series([], dtype=pl.UInt32), "I", 4), array("I"))
        self.assertEqual(_series_to_c_array(pl.Series([], dtype=pl.UInt8), "B", 1), bytearray())

        # Sliced (non-zero Arrow offset)
        s_i64 = pl.Series("x", [-100, 0, 123456789012, 42, -999999999999, 77], dtype=pl.Int64).slice(2, 3)
        a_i64 = _series_to_c_array(s_i64, "q", 8)
        self.assertIsInstance(a_i64, array)
        self.assertEqual(a_i64.typecode, "q")
        self.assertEqual(list(a_i64), [123456789012, 42, -999999999999])

        # Multi-chunk (unrechunked concat)
        c1 = pl.Series("u", [1, 2, 3], dtype=pl.UInt32)
        c2 = pl.Series("u", [100, 200, 300, 400], dtype=pl.UInt32).slice(1, 2)
        c_multi = pl.concat([c1, c2], rechunk=False)
        self.assertGreater(c_multi.n_chunks(), 1)
        a_u32 = _series_to_c_array(c_multi, "I", 4)
        self.assertIsInstance(a_u32, array)
        self.assertEqual(a_u32.typecode, "I")
        self.assertEqual(list(a_u32), [1, 2, 3, 200, 300])

        # UInt8 bytearray with slice + multi-chunk
        b1 = pl.Series("b", [0, 1, 0, 1], dtype=pl.UInt8).slice(1, 3)
        b2 = pl.Series("b", [1, 0, 255], dtype=pl.UInt8)
        b_multi = pl.concat([b1, b2], rechunk=False)
        ba = _series_to_c_array(b_multi, "B", 1)
        self.assertIsInstance(ba, bytearray)
        self.assertEqual(list(ba), [1, 0, 1, 1, 0, 255])

        # Large 100k series exact parity
        big = pl.int_range(0, 100_000, eager=True).cast(pl.Int64) * 1_000_000
        a_big = _series_to_c_array(big, "q", 8)
        self.assertEqual(len(a_big), 100_000)
        self.assertEqual(a_big[0], 0)
        self.assertEqual(a_big[12345], 12345 * 1_000_000)
        self.assertEqual(a_big[-1], 99_999 * 1_000_000)

    def test_build_kernel_market_data_types_and_values(self) -> None:
        days = _make_weekdays(date(2026, 3, 2), 5)
        rows = []
        for i, d in enumerate(days):
            for sym, px in (("600000.SH", 10.0 + i * 0.25), ("688981.SH", 50.0 + i * 0.5)):
                rows.append(
                    {
                        "thscode": sym,
                        "date_ms": _ms(d),
                        "open_price": round(px - 0.05, 2),
                        "high_price": round(px + 0.30, 2),
                        "low_price": round(px - 0.20, 2),
                        "close_price": round(px, 2),
                        "volume": 200_000.0,
                        "turnover": 200_000.0 * px,
                    }
                )
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_synthetic_history(settings.root, rows)
            panel = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[-1].isoformat(),
                warmup_calendar_days=10,
            )
            mkt, _, d_map, s_map = build_kernel_market_data(panel, execution_price_mode="open")
            self.assertIsInstance(mkt.day_bar_offsets, array)
            self.assertEqual(mkt.day_bar_offsets.typecode, "I")
            self.assertIsInstance(mkt.bar_sym_idx, array)
            self.assertEqual(mkt.bar_sym_idx.typecode, "I")
            for attr in (
                "bar_exec_price_micro",
                "bar_high_price_micro",
                "bar_close_price_micro",
                "bar_limit_up_micro",
                "bar_limit_down_micro",
            ):
                arr = getattr(mkt, attr)
                self.assertIsInstance(arr, array)
                self.assertEqual(arr.typecode, "q")
            self.assertIsInstance(mkt.bar_suspended, bytearray)
            self.assertIsInstance(mkt.sym_is_star, bytearray)
            self.assertEqual(mkt.sym_is_star[s_map["600000.SH"]], 0)
            self.assertEqual(mkt.sym_is_star[s_map["688981.SH"]], 1)

            b_idx = mkt.get_bar_idx(d_map[days[2].isoformat()], s_map["688981.SH"])
            self.assertGreaterEqual(b_idx, 0)
            self.assertEqual(mkt.bar_exec_price_micro[b_idx], to_micro(50.95))
            self.assertEqual(mkt.bar_close_price_micro[b_idx], to_micro(51.00))


class TestPrecomputePublicFactorsPanelParity(unittest.TestCase):
    def test_precomputable_factor_units_match_registry(self) -> None:
        reg = discover_factors()
        self.assertEqual(len(PRECOMPUTABLE_PUBLIC_FACTORS), 17)
        for fid, unit in PRECOMPUTABLE_PUBLIC_FACTORS.items():
            spec = reg.require(fid)
            self.assertEqual(spec.visibility, "public")
            self.assertEqual(spec.version, "1.0.0")
            self.assertEqual(spec.unit, unit, msg=f"unit mismatch for {fid}")

    def test_all_17_factors_exact_parity_vs_compute_factors(self) -> None:
        days = _make_weekdays(date(2025, 1, 2), 75)
        syms = [
            "600000.SH",  # clean + split on d40 + financial revision + normal turnover
            "688981.SH",  # STAR board + suspended on d62 + negative deducted profit
            "000001.SZ",  # suspended on d55..d57 + zero/missing turnover on d55 + pb<=0 on d65
            "000002.SZ",  # late old report_period correction + ttm_effective_date delayed
            "300750.SZ",  # unannounced financial report (ann_date == trade_date)
        ]

        daily_rows: list[dict] = []
        dm_rows: list[dict] = []
        for i, d in enumerate(days):
            td = d.isoformat()
            for si, sym in enumerate(syms):
                is_susp = (sym == "688981.SH" and i == 62) or (sym == "000001.SZ" and i in (55, 56, 57))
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
                    base = 10.0 + si * 4.5
                    px = base * (1.0 + 0.006 * i + (0.018 if (i + si) % 3 == 0 else -0.011))
                    daily_rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": round(px * 0.995, 2),
                            "high_price": round(px * 1.025, 2),
                            "low_price": round(px * 0.980, 2),
                            "close_price": round(px, 2),
                            "volume": 120_000.0 + i * 1_800.0 + si * 5_000.0,
                            "turnover": 1_500_000.0 + i * 30_000.0 + si * 100_000.0,
                        }
                    )

                # daily_metrics: intentionally include suspended day pb/total_mv, missing/zero turnover, negative pb
                to_val: float | None = round(1.5 + 0.03 * i + 0.2 * si, 4)
                pb_val: float | None = round(1.2 + 0.15 * si + 0.005 * i, 4)
                mv_val: float | None = float((si + 1) * 5e9 + i * 1e7)
                if sym == "000001.SZ" and i == 55:
                    to_val = 0.0  # breaks 20-day consecutive turnover
                if sym == "000001.SZ" and i == 65:
                    pb_val = -0.5  # negative PB -> missing book_to_market
                if sym == "300750.SZ" and i == 66:
                    mv_val = None  # missing total_mv -> missing log_market_cap & deducted_ep_ttm
                if sym == "688981.SH" and i == 62:
                    to_val = None  # suspended day missing turnover, but pb & total_mv still exist!

                dm_rows.append(
                    {
                        "symbol": sym,
                        "trade_date": td,
                        "turnover_rate": to_val,
                        "volume_ratio": 1.1,
                        "pe_ttm": 15.0,
                        "pb": pb_val,
                        "total_mv": mv_val,
                        "float_mv": mv_val * 0.8 if mv_val is not None else None,
                    }
                )

        adj_rows = [
            {
                "thscode": "600000.SH",
                "ex_date_ms": _ms(days[40]),
                "dividend_per_share": 0.6,
                "per_share_bonus": 0.2,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            }
        ]

        d60 = days[60].isoformat()
        d64 = days[64].isoformat()
        d65 = days[65].isoformat()
        d68 = days[68].isoformat()
        fin_ev_rows = [
            # 600000.SH: Q3 2024 available early, then 2024 annual announced on d64 -> effective d65
            {
                "symbol": "600000.SH",
                "report_period": "2024-09-30",
                "ann_date": "2024-10-30",
                "public_date": "2024-10-30",
                "effective_date": "2024-10-31",
                "ttm_effective_date": "2024-10-31",
                "deducted_profit_ttm": 6.5e8,
                "net_profit_attr_p_ttm": 7.0e8,
                "revenue_ttm": 1.2e10,
                "ocf_ttm": 8.4e8,
                "equity_attr_p": 4.5e9,
                "roe_ttm": 15.555556,
                "revenue_yoy": 12.345678,
                "debt_to_assets": 42.123456,
                "earnings_cash_content_ttm": 1.2,
            },
            {
                "symbol": "600000.SH",
                "report_period": "2024-12-31",
                "ann_date": d64,
                "public_date": d64,
                "effective_date": d65,
                "ttm_effective_date": d65,
                "deducted_profit_ttm": 8.2e8,
                "net_profit_attr_p_ttm": 8.5e8,
                "revenue_ttm": 1.4e10,
                "ocf_ttm": 9.8e8,
                "equity_attr_p": 4.9e9,
                "roe_ttm": 17.346939,
                "revenue_yoy": 16.5,
                "debt_to_assets": 40.5,
                "earnings_cash_content_ttm": 1.152941,
            },
            # 688981.SH: negative deducted profit (valid negative deducted_ep_ttm!), None cash content
            {
                "symbol": "688981.SH",
                "report_period": "2024-09-30",
                "ann_date": "2024-10-28",
                "public_date": "2024-10-28",
                "effective_date": "2024-10-29",
                "ttm_effective_date": "2024-10-29",
                "deducted_profit_ttm": -2.5e8,
                "net_profit_attr_p_ttm": -2.0e8,
                "revenue_ttm": 3.0e9,
                "ocf_ttm": 1.0e8,
                "equity_attr_p": 4.0e9,
                "roe_ttm": -5.0,
                "revenue_yoy": -8.25,
                "debt_to_assets": 25.0,
                "earnings_cash_content_ttm": None,
            },
            # 000002.SZ: Q3 report with delayed ttm_effective_date (d68), plus late correction of older Q2 on d64
            {
                "symbol": "000002.SZ",
                "report_period": "2024-09-30",
                "ann_date": "2024-10-25",
                "public_date": "2024-10-25",
                "effective_date": "2024-10-26",
                "ttm_effective_date": d68,
                "deducted_profit_ttm": 4.0e8,
                "net_profit_attr_p_ttm": 4.2e8,
                "revenue_ttm": 8.0e9,
                "ocf_ttm": 5.0e8,
                "equity_attr_p": 3.5e9,
                "roe_ttm": 12.0,
                "revenue_yoy": 5.5,
                "debt_to_assets": 55.25,
                "earnings_cash_content_ttm": 1.190476,
            },
            {
                "symbol": "000002.SZ",
                "report_period": "2024-06-30",  # older report period corrected later -> must NOT regress!
                "ann_date": d64,
                "public_date": d64,
                "effective_date": d65,
                "ttm_effective_date": d65,
                "deducted_profit_ttm": 9.9e8,
                "net_profit_attr_p_ttm": 9.9e8,
                "revenue_ttm": 9.9e9,
                "ocf_ttm": 9.9e8,
                "equity_attr_p": 9.9e9,
                "roe_ttm": 99.0,
                "revenue_yoy": 99.0,
                "debt_to_assets": 99.0,
                "earnings_cash_content_ttm": 9.9,
            },
            # 300750.SZ: announced ON d65 -> NOT available on d65, available from d66 onward!
            {
                "symbol": "300750.SZ",
                "report_period": "2024-12-31",
                "ann_date": d65,
                "public_date": d65,
                "effective_date": days[66].isoformat(),
                "ttm_effective_date": days[66].isoformat(),
                "deducted_profit_ttm": 1.2e9,
                "net_profit_attr_p_ttm": 1.3e9,
                "revenue_ttm": 2.0e10,
                "ocf_ttm": 1.5e9,
                "equity_attr_p": 8.0e9,
                "roe_ttm": 16.25,
                "revenue_yoy": 22.0,
                "debt_to_assets": 38.0,
                "earnings_cash_content_ttm": 1.153846,
            },
        ]

        all_17 = list(PRECOMPUTABLE_PUBLIC_FACTORS.keys())
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_synthetic_history(settings.root, daily_rows, adj_rows)
            aux_dir = settings.path("data") / "history" / "aux"
            (aux_dir / "daily_metrics").mkdir(parents=True, exist_ok=True)
            pl.DataFrame(dm_rows).write_parquet(aux_dir / "daily_metrics" / "year=2025.parquet")
            pl.DataFrame(fin_ev_rows).write_parquet(aux_dir / "financial_events.parquet")
            pl.DataFrame(
                {"trade_date": [d.isoformat() for d in days], "is_open": [1] * len(days)}
            ).write_parquet(aux_dir / "trade_cal.parquet")

            panel = load_history_panel(
                settings,
                start_date=d60,
                end_date=days[-1].isoformat(),
                warmup_calendar_days=140,
                load_aux=("daily_metrics", "financial_ttm"),
            )
            test_days = [days[i].isoformat() for i in (60, 62, 64, 65, 66, 68, 74)]
            precomp = precompute_public_factors_panel(
                panel,
                [*all_17, "moneyflow_net_inflow_rate", "nonexistent_factor"],
                test_days,
            )

            fetcher = PITMemoryFetcher(panel, execution_price_mode="close", strict_future_error=True)
            f_reg = discover_factors(settings)
            universe = [*syms, "600999.SH"]  # include symbol absent from panel

            for td in test_days:
                self.assertIn(td, precomp)
                # Unsupported factors must NOT appear in precomp
                self.assertNotIn("moneyflow_net_inflow_rate", precomp[td])
                self.assertNotIn("nonexistent_factor", precomp[td])

                fetcher.set_clock(td, "draft")
                ref = compute_factors(all_17, universe, td, registry=f_reg, fetcher=fetcher)
                for fid in all_17:
                    self.assertIn(fid, precomp[td])
                    pre_map = precomp[td][fid]
                    for sym in universe:
                        ref_v = ref.values[fid][sym].value
                        if ref_v is None:
                            self.assertNotIn(
                                sym,
                                pre_map,
                                msg=f"Expected missing for {td} {fid} {sym}, got {pre_map.get(sym)}",
                            )
                        else:
                            self.assertIn(
                                sym,
                                pre_map,
                                msg=f"Expected value {ref_v} for {td} {fid} {sym}, but omitted",
                            )
                            self.assertTrue(math.isfinite(pre_map[sym]))
                            self.assertAlmostEqual(
                                pre_map[sym],
                                ref_v,
                                places=12,
                                msg=f"Mismatch for {td} {fid} {sym}: pre={pre_map[sym]} vs ref={ref_v}",
                            )

            # Spot-check PIT boundaries explicitly
            # 1) 300750.SZ announced on d65 -> NOT in d65, present on d66 (roe_ttm)
            self.assertNotIn("300750.SZ", precomp[d65]["roe_ttm"])
            self.assertAlmostEqual(precomp[days[66].isoformat()]["roe_ttm"]["300750.SZ"], 16.25, places=12)
            # 2) 000002.SZ delayed ttm_effective_date=d68: debt_to_assets available before d68, roe_ttm only from d68;
            #    late old Q2 correction on d64 MUST NOT overwrite Q3 (debt_to_assets stays 55.25, not 99.0!)
            self.assertAlmostEqual(precomp[d65]["debt_to_assets"]["000002.SZ"], 55.25, places=12)
            self.assertNotIn("000002.SZ", precomp[d65]["roe_ttm"])
            self.assertAlmostEqual(precomp[d68]["roe_ttm"]["000002.SZ"], 12.0, places=12)
            # 3) 688981.SH suspended on d62: daily bar factors absent, but book_to_market / log_market_cap / deducted_ep_ttm STILL present!
            self.assertNotIn("688981.SH", precomp[days[62].isoformat()]["ret_5d"])
            self.assertIn("688981.SH", precomp[days[62].isoformat()]["book_to_market"])
            self.assertLess(precomp[days[62].isoformat()]["deducted_ep_ttm"]["688981.SH"], 0.0)

            # 4) When daily financial_ttm table overrides financial_events, 5 financial factors must be omitted
            panel.aux_tables["financial_ttm"] = pl.DataFrame(
                [{"symbol": "600000.SH", "trade_date": d65, "ann_date": d64, "roe_ttm": 20.0}]
            )
            precomp_override = precompute_public_factors_panel(panel, all_17, [d65])
            for fin_fid in (
                "deducted_ep_ttm",
                "roe_ttm",
                "earnings_cash_content_ttm",
                "revenue_growth_ttm",
                "debt_to_assets",
            ):
                self.assertNotIn(fin_fid, precomp_override[d65])
            # Non-financial factors still precomputed
            self.assertIn("ret_5d", precomp_override[d65])
            self.assertIn("turnover_mean_20d", precomp_override[d65])

            # 5) When daily_metrics is absent, daily_metrics factors and deducted_ep_ttm are omitted cleanly
            panel.aux_tables.pop("financial_ttm")
            panel.aux_tables.pop("daily_metrics")
            precomp_no_dm = precompute_public_factors_panel(panel, all_17, [d65])
            for fid_need_dm in ("turnover_mean_20d", "book_to_market", "log_market_cap", "deducted_ep_ttm"):
                self.assertNotIn(fid_need_dm, precomp_no_dm[d65])
            self.assertIn("roe_ttm", precomp_no_dm[d65])
            self.assertIn("ret_20d", precomp_no_dm[d65])


if __name__ == "__main__":
    unittest.main()
