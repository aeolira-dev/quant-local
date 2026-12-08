"""平级 backtest/ 历史回测引擎、Polars 面板、Rust C-ABI 加速核与账本对账离线测试。"""

from __future__ import annotations

from array import array
from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from backtest import (
    SURVIVORSHIP_BIAS_WARNING,
    BacktestMetrics,
    BacktestNavPoint,
    BacktestResult,
    BacktestTradeRecord,
    BenchmarkComparison,
    CorporateActionEvent,
    FutureDataLeakError,
    KernelCorpActionSpec,
    KernelMarketData,
    KernelOrderSpec,
    PITMemoryFetcher,
    RebalanceRules,
    apply_corporate_action,
    backfill_aux_datasets,
    backfill_by_date_dataset,
    backfill_stock_list_full,
    backfill_trade_cal,
    build_kernel_market_data,
    build_momentum_liquid_signals,
    build_rust_kernel,
    compute_backtest_metrics,
    compute_benchmark_comparisons,
    compute_global_backward_adjusted_bars,
    compute_price_volume_panel,
    is_rust_available,
    list_backtest_results,
    load_backtest_result,
    load_history_panel,
    reconcile_orders_with_ledger,
    run_orders_kernel,
    run_panel_backtest,
    run_strategy_backtest,
    save_backtest_result,
)
from backtest.rust_bridge import to_micro
from core.config import Settings
from core.market import SHANGHAI
from core.models import DataResult
from data.adjust import apply_events
from ledger.account import (
    AccountState,
    FeeConfig,
    PositionState,
    compute_snapshot,
    rollover_day,
)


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
    *,
    last_good_names: dict[str, str] | None = None,
) -> None:
    hist_dir = root / "data" / "history"
    daily_dir = hist_dir / "daily_k"
    daily_dir.mkdir(parents=True, exist_ok=True)

    by_year: dict[int, list[dict]] = {}
    for row in daily_rows:
        d_ms = int(row["date_ms"])
        yr = datetime.fromtimestamp(d_ms / 1000.0, tz=SHANGHAI).year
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

    if last_good_names:
        lg_dir = root / "data" / "last_good"
        lg_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "records": [{"symbol": sym, "name": name} for sym, name in sorted(last_good_names.items())]
        }
        (lg_dir / "market_snapshot.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class TestBacktestIsolationAndRustAvailability(unittest.TestCase):
    def test_import_backtest_does_not_load_polars(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, backtest; assert 'polars' not in sys.modules, 'polars leaked into sys.modules'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_rust_kernel_built_and_explicit_python_fallback(self) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)
        self.assertTrue(is_rust_available(), "Rust cdylib 编译后应能通过 ctypes 加载并校验 ABI")

        mkt = KernelMarketData(
            dates=["2026-01-05"],
            symbols=["600000.SH"],
            day_is_trading=bytearray([1]),
            day_bar_offsets=array("I", [0, 1]),
            bar_sym_idx=array("I", [0]),
            bar_exec_price_micro=array("q", [to_micro(10.0)]),
            bar_high_price_micro=array("q", [to_micro(10.2)]),
            bar_close_price_micro=array("q", [to_micro(10.1)]),
            bar_limit_up_micro=array("q", [to_micro(11.0)]),
            bar_limit_down_micro=array("q", [to_micro(9.0)]),
            bar_suspended=bytearray([0]),
        )
        orders = [KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=100)]

        out_rust = run_orders_kernel(mkt, orders, initial_cash_cents=1_000_000, fees=FeeConfig(), backend="rust")
        self.assertEqual(out_rust.backend, "rust_cdylib")

        out_py = run_orders_kernel(mkt, orders, initial_cash_cents=1_000_000, fees=FeeConfig(), backend="python")
        self.assertEqual(out_py.backend, "python")

        # 模拟未编译 DLL 场景：auto 显式回退 python，rust 显式抛错绝不伪造
        with patch("backtest.rust_bridge.load_rust_library", return_value=None):
            out_fb = run_orders_kernel(mkt, orders, initial_cash_cents=1_000_000, fees=FeeConfig(), backend="auto")
            self.assertEqual(out_fb.backend, "python")
            with self.assertRaises(RuntimeError):
                run_orders_kernel(mkt, orders, initial_cash_cents=1_000_000, fees=FeeConfig(), backend="rust")

    def test_zero_trading_days_rust_python_parity(self) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

        empty_mkt = KernelMarketData(
            dates=[],
            symbols=["600000.SH"],
            day_is_trading=bytearray(),
            day_bar_offsets=array("I", [0]),
            bar_sym_idx=array("I"),
            bar_exec_price_micro=array("q"),
            bar_high_price_micro=array("q"),
            bar_close_price_micro=array("q"),
            bar_limit_up_micro=array("q"),
            bar_limit_down_micro=array("q"),
            bar_suspended=bytearray(),
        )
        orders = [
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=100),
            KernelOrderSpec(day_idx=0, sym_idx=99, side="buy", shares=100),
        ]
        ord_rust = run_orders_kernel(empty_mkt, orders, initial_cash_cents=1_000_000, fees=FeeConfig(), backend="rust")
        ord_py = run_orders_kernel(empty_mkt, orders, initial_cash_cents=1_000_000, fees=FeeConfig(), backend="python")
        self.assertEqual(ord_rust.backend, "rust_cdylib")
        self.assertEqual(ord_py.backend, "python")
        self.assertEqual(ord_rust.nav_points, [])
        self.assertEqual(ord_rust.nav_points, ord_py.nav_points)
        self.assertEqual(ord_rust.trades, ord_py.trades)
        self.assertEqual([t.reject_code for t in ord_rust.trades], ["NON_TRADING_DAY", "UNKNOWN_SYMBOL"])

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_synthetic_history(
                settings.root,
                [
                    {
                        "thscode": "600000.SH",
                        "date_ms": _ms(date(2026, 11, 27)),
                        "open_price": 10.0,
                        "high_price": 10.2,
                        "low_price": 9.9,
                        "close_price": 10.1,
                        "volume": 100_000.0,
                        "turnover": 1_000_000.0,
                    }
                ],
            )
            # 周末/节假日零交易日窗口：rust / python / auto 行为完全一致
            res_rust = run_panel_backtest(
                settings,
                start_date="2026-11-28",
                end_date="2026-11-29",
                initial_cash_cents=1_000_000,
                backend="rust",
            )
            res_py = run_panel_backtest(
                settings,
                start_date="2026-11-28",
                end_date="2026-11-29",
                initial_cash_cents=1_000_000,
                backend="python",
            )
            res_auto = run_panel_backtest(
                settings,
                start_date="2026-11-28",
                end_date="2026-11-29",
                initial_cash_cents=1_000_000,
                backend="auto",
            )
            self.assertEqual(res_rust.backend, "rust_cdylib")
            self.assertEqual(res_py.backend, "python")
            self.assertEqual(res_auto.backend, "rust_cdylib")
            self.assertEqual(res_rust.metrics.trading_days, 0)
            self.assertEqual(res_rust.metrics, res_py.metrics)
            self.assertEqual(res_rust.metrics, res_auto.metrics)
            self.assertEqual(res_rust.nav_series, [])
            self.assertEqual(res_rust.trades, [])


class TestCorporateActionsConservation(unittest.TestCase):
    def _base_state(self, shares: int = 1000, price_yuan: float = 10.0, cash_cents: int = 500_000) -> AccountState:
        cost = int(round(shares * price_yuan * 100))
        return AccountState(
            account_id="bt_ca_test",
            strategy_id="ca_test",
            strategy_version="1.0.0",
            initial_cash_cents=cash_cents + cost,
            cash_cents=cash_cents,
            realized_pnl_cents=0,
            fees=FeeConfig(),
            last_trading_day="2026-06-11",
            positions={
                "600000.SH": PositionState(
                    symbol="600000.SH",
                    total_shares=shares,
                    sellable_shares=shares,
                    locked_today_shares=0,
                    cost_basis_cents=cost,
                    first_buy_day="2026-06-01",
                    last_buy_day="2026-06-01",
                )
            },
            order_seq=1,
        )

    def test_cash_dividend_bonus_allotment_strict_nav_conservation(self) -> None:
        scenarios = [
            # 纯现金分红
            ("cash_div", CorporateActionEvent("600000.SH", "2026-06-12", dividend_per_share=0.5), 1000, 10.0),
            # 纯送转股
            ("pure_bonus", CorporateActionEvent("600000.SH", "2026-06-12", per_share_bonus=0.5), 1000, 12.0),
            # 现金分红 + 送转股 + 配股组合
            (
                "combo_all",
                CorporateActionEvent(
                    "600000.SH",
                    "2026-06-12",
                    dividend_per_share=0.3,
                    per_share_bonus=0.2,
                    allotment_ratio=0.3,
                    allotment_price=5.0,
                ),
                1000,
                10.0,
            ),
            # 含碎股送转（100 * 0.125 = 12.5 股 -> 12 股 + 0.5 股折现）
            ("fractional_bonus", CorporateActionEvent("600000.SH", "2026-06-12", per_share_bonus=0.125), 100, 10.0),
        ]
        for label, ev, shares, prev_close in scenarios:
            with self.subTest(label=label):
                st0 = self._base_state(shares=shares, price_yuan=prev_close, cash_cents=500_000)
                snap_before = compute_snapshot(st0, "2026-06-11", {"600000.SH": prev_close})

                st_rolled = rollover_day(st0, "2026-06-12")
                ref_px = ev.ex_rights_ref_price(prev_close)
                assert ref_px is not None

                st1, settlement, new_peak = apply_corporate_action(
                    st_rolled,
                    ev,
                    prev_close=prev_close,
                    peak_price=prev_close * 1.2,
                )
                self.assertIsNotNone(settlement)
                snap_after = compute_snapshot(st1, "2026-06-12", {"600000.SH": ref_px})

                # 跨除权日无交易持仓净值严格守恒（0 分误差）
                self.assertEqual(snap_after.equity_cents, snap_before.equity_cents)
                # 最高价按同等复权比例换算，保持峰值涨幅 +20% 不变
                assert new_peak is not None
                self.assertAlmostEqual(new_peak / ref_px, 1.2, places=5)

    def test_dividend_exceeding_cost_basis_preserves_accounting_identity(self) -> None:
        st0 = self._base_state(shares=100, price_yuan=1.0, cash_cents=100_000)
        ev = CorporateActionEvent("600000.SH", "2026-06-12", dividend_per_share=1.5)
        st1, settlement, _ = apply_corporate_action(rollover_day(st0, "2026-06-12"), ev, prev_close=2.0)
        assert settlement is not None
        self.assertEqual(st1.positions["600000.SH"].cost_basis_cents, 0)
        self.assertEqual(st1.realized_pnl_cents, 5_000)
        snap = compute_snapshot(st1, "2026-06-12", {"600000.SH": 0.5})
        self.assertEqual(snap.realized_pnl_cents + snap.unrealized_pnl_cents, snap.equity_cents - st1.initial_cash_cents)


class TestGlobalBackwardAdjustAndSurvivorship(unittest.TestCase):
    def test_global_backward_adjust_matches_apply_events_and_has_no_lookahead(self) -> None:
        days = _make_weekdays(date(2025, 1, 2), 10)
        # 构造跨除权日（含第 4 天停牌缺行，除权日落在停牌日，应在复牌第 5 天生效）
        bars_raw = []
        for idx, d in enumerate(days):
            if idx == 3:
                continue  # 停牌缺日线
            close_px = 10.0 if idx < 3 else 7.9167 + (idx - 4) * 0.2
            bars_raw.append(
                {
                    "thscode": "600000.SH",
                    "date_ms": _ms(d),
                    "open_price": close_px,
                    "high_price": close_px + 0.1,
                    "low_price": close_px - 0.1,
                    "close_price": close_px,
                    "volume": 100_000.0,
                    "turnover": close_px * 100_000.0,
                }
            )
        adj_base = [
            # 早于首根 K 线的历史事件（应跳过）
            {
                "thscode": "600000.SH",
                "ex_date_ms": _ms(date(2024, 6, 1)),
                "dividend_per_share": 0.5,
                "per_share_bonus": 0.0,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            },
            # 落在停牌日的分红+送股事件（应在复牌日 idx=4 生效）
            {
                "thscode": "600000.SH",
                "ex_date_ms": _ms(days[3]),
                "dividend_per_share": 0.5,
                "per_share_bonus": 0.2,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            },
        ]
        # 追加未来日期巨额拆股事件，验证过去日期的全局后复权因子完全不变（绝非前复权！）
        adj_with_future = adj_base + [
            {
                "thscode": "600000.SH",
                "ex_date_ms": _ms(days[8]),
                "dividend_per_share": 0.0,
                "per_share_bonus": 1.0,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            }
        ]

        df_bars = pl.DataFrame(bars_raw)
        b_base, ev_base = compute_global_backward_adjusted_bars(df_bars, pl.DataFrame(adj_base))
        b_fut, _ = compute_global_backward_adjusted_bars(df_bars, pl.DataFrame(adj_with_future))

        # 对比 data/adjust.py::apply_events
        std_bars = [
            {
                "symbol": "600000.SH",
                "trade_date": datetime.fromtimestamp(r["date_ms"] / 1000.0, tz=SHANGHAI).date().isoformat(),
                "close": r["close_price"],
            }
            for r in bars_raw
        ]
        std_ev = [
            {
                "ex_date": datetime.fromtimestamp(e["ex_date_ms"] / 1000.0, tz=SHANGHAI).date().isoformat(),
                "dividend_per_share": e["dividend_per_share"],
                "per_share_bonus": e["per_share_bonus"],
                "allotment_ratio": e["allotment_ratio"],
                "allotment_price": e["allotment_price"],
            }
            for e in adj_base
        ]
        ref_bars, _ = apply_events(std_bars, std_ev)
        for pol_row, ref_row in zip(b_base.iter_rows(named=True), ref_bars):
            self.assertAlmostEqual(pol_row["adj_factor"], ref_row["adj_factor"], places=8)
            if ref_row["prev_close"] is not None:
                self.assertAlmostEqual(pol_row["prev_close"], ref_row["prev_close"], places=8)

        # 验证未来拆股绝不改变过去日期的 adj_factor（全局后复权严格因果）
        cutoff = days[7].isoformat()
        past_base = b_base.filter(pl.col("trade_date") <= cutoff)["adj_factor"].to_list()
        past_fut = b_fut.filter(pl.col("trade_date") <= cutoff)["adj_factor"].to_list()
        self.assertEqual(past_base, past_fut)
        self.assertEqual(ev_base["effective_trade_date"][0], days[4].isoformat())

    def test_survivorship_bias_warning_and_pit_delisted_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            days = _make_weekdays(date(2025, 1, 2), 10)
            rows = []
            for d in days:
                for sym in ("600000.SH", "000001.SZ"):
                    rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": 10.0,
                            "high_price": 10.2,
                            "low_price": 9.8,
                            "close_price": 10.0,
                            "volume": 100_000.0,
                            "turnover": 1_000_000.0,
                        }
                    )
            _write_synthetic_history(settings.root, rows)

            # 无 stock_list_full 且 0 退市股 -> 必须显著告警幸存者偏差，并报缺失 aux Gap
            panel = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[-1].isoformat(),
                load_aux=("daily_metrics",),
            )
            self.assertFalse(panel.coverage.has_delisted_stocks)
            self.assertEqual(panel.coverage.delisted_symbol_count, 0)
            self.assertIn(SURVIVORSHIP_BIAS_WARNING, panel.coverage.coverage_warnings)
            self.assertIn(SURVIVORSHIP_BIAS_WARNING, panel.coverage.disclaimers)
            self.assertIn("daily_metrics", panel.coverage.aux_datasets_missing)
            self.assertTrue(any(g.code == "NO_DATA" and "daily_metrics" in g.message for g in panel.coverage.gaps))

            # 补齐含退市股的 stock_list_full 后自动识别退市股并按 list_date/delist_date 做 PIT 切片
            aux_dir = settings.path("data") / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "symbol": "600000.SH",
                        "name": "浦发银行",
                        "industry": "银行",
                        "list_date": "1999-11-10",
                        "delist_date": None,
                        "list_status": "L",
                    },
                    {
                        "symbol": "000001.SZ",
                        "name": "测试退市股",
                        "industry": "其他",
                        "list_date": "2010-01-01",
                        "delist_date": days[5].isoformat(),
                        "list_status": "D",
                    },
                ]
            ).write_parquet(aux_dir / "stock_list_full.parquet")

            panel_with_d = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[-1].isoformat(),
            )
            self.assertTrue(panel_with_d.coverage.has_delisted_stocks)
            self.assertEqual(panel_with_d.coverage.delisted_symbol_count, 1)
            self.assertNotIn(SURVIVORSHIP_BIAS_WARNING, panel_with_d.coverage.coverage_warnings)

            pit = PITMemoryFetcher(panel_with_d, execution_price_mode="open")
            pit.set_clock(days[4].isoformat(), "draft")
            syms_before_delist = {r["symbol"] for r in pit("stock_list").records}
            self.assertIn("000001.SZ", syms_before_delist)

            pit.set_clock(days[7].isoformat(), "draft")
            syms_after_delist = {r["symbol"] for r in pit("stock_list").records}
            self.assertNotIn("000001.SZ", syms_after_delist)


class TestFourWayZeroCentReconciliation(unittest.TestCase):
    def test_orders_rust_python_ledger_zero_cent_parity_and_rejection_order(self) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

        # 6 天含 1 个非交易日、涨停/跌停、停牌、除权分红送转、整手、T+1、限价、资金不足、最小佣金与比例佣金
        dates = [
            "2026-06-08",  # d0: 正常买入（小单触发 5 元最低佣金；大单触发万一比例佣金）+ 同日 T+1 拒卖 + 限价/资金不足/非整手/涨停拒买
            "2026-06-09",  # d1: 非交易日（拒单 NON_TRADING_DAY）
            "2026-06-10",  # d2: 600000.SH 除权分红 0.5 + 送转 0.2；000001.SZ 停牌（缺收盘价按成本估值）
            "2026-06-11",  # d3: 600000.SH 部分卖出 + 000001.SZ 跌停拒卖
            "2026-06-12",  # d4: 全部清仓（含 600000.SH 送转后的零股清仓）
        ]
        symbols = ["600000.SH", "000001.SZ", "300750.SZ"]
        day_is_trading = bytearray([1, 0, 1, 1, 1])

        # CSR bars per day (sym_idx sorted within each day)
        day_bars: list[list[tuple[int, float, float, float, float, float, int]]] = [
            # d0: (sym_idx, exec, high, close, limit_up, limit_down, suspended)
            [
                (0, 10.35, 10.50, 10.00, 11.00, 9.00, 0),
                (1, 12.17, 12.30, 12.20, 13.40, 10.96, 0),
                (2, 22.00, 22.00, 22.00, 22.00, 18.00, 0),  # 涨停！
            ],
            # d1: 非交易日无 bar
            [],
            # d2: 600000 除权参考价 (10-0.5)/1.2 = 7.916667 -> 7.92; 000001 停牌无 bar
            [
                (0, 7.92, 8.10, 8.05, 8.71, 7.13, 0),
                (2, 21.50, 21.80, 21.60, 24.20, 19.80, 0),
            ],
            # d3: 000001 跌停！
            [
                (0, 8.33, 8.40, 8.30, 8.86, 7.25, 0),
                (1, 10.98, 11.20, 10.98, 13.42, 10.98, 0),  # 跌停
            ],
            # d4: 正常清仓（含 sym 2 正常报价供测试 NO_POSITION）
            [
                (0, 8.47, 8.60, 8.50, 9.13, 7.47, 0),
                (1, 11.45, 11.60, 11.50, 12.08, 9.88, 0),
                (2, 21.80, 22.00, 21.90, 24.00, 19.60, 0),
            ],
        ]

        offsets = array("I", [0])
        b_sym = array("I")
        b_exec = array("q")
        b_high = array("q")
        b_close = array("q")
        b_lu = array("q")
        b_ld = array("q")
        b_susp = bytearray()
        for bars in day_bars:
            for s_i, ex, hi, cl, lu, ld, su in bars:
                b_sym.append(s_i)
                b_exec.append(to_micro(ex))
                b_high.append(to_micro(hi))
                b_close.append(to_micro(cl))
                b_lu.append(to_micro(lu))
                b_ld.append(to_micro(ld))
                b_susp.append(su)
            offsets.append(len(b_sym))

        market = KernelMarketData(
            dates=dates,
            symbols=symbols,
            day_is_trading=day_is_trading,
            day_bar_offsets=offsets,
            bar_sym_idx=b_sym,
            bar_exec_price_micro=b_exec,
            bar_high_price_micro=b_high,
            bar_close_price_micro=b_close,
            bar_limit_up_micro=b_lu,
            bar_limit_down_micro=b_ld,
            bar_suspended=b_susp,
        )

        corp_actions = [
            KernelCorpActionSpec(
                day_idx=2,
                sym_idx=0,
                dividend_per_share=0.5,
                per_share_bonus=0.2,
                ref_price=9.5 / 1.2,
                prev_close=10.0,
            )
        ]

        orders = [
            # 冻结拒单序校验：
            KernelOrderSpec(day_idx=0, sym_idx=99, side="buy", shares=150),  # UNKNOWN_SYMBOL > LOT_SIZE
            KernelOrderSpec(day_idx=1, sym_idx=0, side="buy", shares=150),  # NON_TRADING_DAY > SUSPENDED/LOT_SIZE
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=150),  # INVALID_LOT_SIZE
            KernelOrderSpec(day_idx=0, sym_idx=2, side="buy", shares=100, max_price=20.0),  # LIMIT_UP > MAX_PRICE
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=100, max_price=10.20),  # ABOVE_MAX_PRICE
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=1_000_000),  # INSUFFICIENT_CASH
            # 有效买入：600000 1000 股（小单触发 500 分最低佣金），000001 6000 股（大单 > 5万 触发比例佣金）
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=1000),
            KernelOrderSpec(day_idx=0, sym_idx=1, side="buy", shares=6000),
            # 同日卖出受 T+1 限制
            KernelOrderSpec(day_idx=0, sym_idx=0, side="sell", shares=1000),  # T1_LOCKED
            # d2: 000001 停牌拒卖
            KernelOrderSpec(day_idx=2, sym_idx=1, side="sell", shares=1000),  # SUSPENDED_OR_NO_PRICE
            # d3: 600000 已送转变为 1200 股，部分卖 500 股（余 700 股），再测非整手部分卖拒单；000001 跌停拒卖
            KernelOrderSpec(day_idx=3, sym_idx=0, side="sell", shares=550),  # INVALID_LOT_SIZE
            KernelOrderSpec(day_idx=3, sym_idx=0, side="sell", shares=500),  # 成交
            KernelOrderSpec(day_idx=3, sym_idx=1, side="sell", shares=1000),  # LIMIT_DOWN_NO_SELL
            # d4: 全部清仓
            KernelOrderSpec(day_idx=4, sym_idx=0, side="sell", shares=700),  # 成交
            KernelOrderSpec(day_idx=4, sym_idx=1, side="sell", shares=6000),  # 成交
            KernelOrderSpec(day_idx=4, sym_idx=2, side="sell", shares=100),  # NO_POSITION
        ]

        fees = FeeConfig(
            commission_rate_bps=1.0,
            min_commission_cents=500,
            stamp_tax_sell_bps=5.0,
            slippage_bps=10.0,
        )
        initial_cash = 10_000_000  # 10 万元

        out_rust = run_orders_kernel(
            market, orders, initial_cash_cents=initial_cash, fees=fees, corp_actions=corp_actions, backend="rust"
        )
        out_py = run_orders_kernel(
            market, orders, initial_cash_cents=initial_cash, fees=fees, corp_actions=corp_actions, backend="python"
        )
        self.assertEqual(out_rust.backend, "rust_cdylib")
        self.assertEqual(out_py.backend, "python")

        # 1) Rust 与 Python 核逐日净值、现金与逐笔成交流水 0 分误差完全一致
        self.assertEqual(out_rust.nav_points, out_py.nav_points)
        self.assertEqual(out_rust.trades, out_py.trades)

        # 2) 验证冻结拒单序精准命中
        expected_rejects = {
            0: "UNKNOWN_SYMBOL",
            1: "NON_TRADING_DAY",
            2: "INVALID_LOT_SIZE",
            3: "LIMIT_UP_NO_BUY",
            4: "ABOVE_MAX_PRICE",
            5: "INSUFFICIENT_CASH",
            8: "T1_LOCKED",
            9: "SUSPENDED_OR_NO_PRICE",
            10: "INVALID_LOT_SIZE",
            12: "LIMIT_DOWN_NO_SELL",
            15: "NO_POSITION",
        }
        for idx, code in expected_rejects.items():
            self.assertEqual(out_rust.trades[idx].reject_code, code, f"order {idx} 拒单码不符")

        # 3) Rust 核 & Python 核分别与 ledger/account.py 逐笔对账 0 分误差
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

    def test_polars_panel_rebalance_four_way_zero_cent_parity(self) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            days = _make_weekdays(date(2025, 1, 2), 45)
            rows = []
            for idx, d in enumerate(days):
                # 600000 稳健上涨满足动量；000001 先涨后跌触发止损或轮动；300750 低成交额被过滤
                p0 = round(10.0 * (1.0 + 0.006 * idx), 2)
                p1 = round(12.0 * (1.0 + 0.008 * min(idx, 30) - 0.015 * max(0, idx - 30)), 2)
                p2 = round(8.0 * (1.0 + 0.005 * idx), 2)
                for sym, px, amt in (
                    ("600000.SH", p0, 200_000_000.0),
                    ("000001.SZ", p1, 250_000_000.0),
                    ("300750.SZ", p2, 10_000_000.0),
                ):
                    rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": px,
                            "high_price": round(px * 1.02, 2),
                            "low_price": round(px * 0.99, 2),
                            "close_price": px,
                            "volume": round(amt / px, 0),
                            "turnover": amt,
                        }
                    )
            _write_synthetic_history(
                settings.root,
                rows,
                last_good_names={"600000.SH": "浦发银行", "000001.SZ": "平安银行", "300750.SZ": "宁德时代"},
            )

            panel = load_history_panel(
                settings,
                start_date=days[22].isoformat(),
                end_date=days[-1].isoformat(),
                warmup_calendar_days=60,
            )
            res_rust = run_panel_backtest(
                settings,
                panel=panel,
                start_date=days[22].isoformat(),
                end_date=days[-1].isoformat(),
                initial_cash_cents=10_000_000,
                backend="rust",
                rebalance_every_n_days=2,
            )
            res_py = run_panel_backtest(
                settings,
                panel=panel,
                start_date=days[22].isoformat(),
                end_date=days[-1].isoformat(),
                initial_cash_cents=10_000_000,
                backend="python",
                rebalance_every_n_days=2,
            )
            self.assertEqual(res_rust.backend, "rust_cdylib")
            self.assertEqual(res_py.backend, "python")
            self.assertGreater(res_rust.metrics.filled_orders_count, 0)
            # Polars -> Rust vs Polars -> Python 0 分一致
            self.assertEqual(res_rust.nav_series, res_py.nav_series)
            self.assertEqual(res_rust.trades, res_py.trades)

            # 再将调仓核实际产出的订单流喂回 ledger/account.py 做四方 0 分对账
            active_syms = sorted({tr.symbol for tr in res_rust.trades})
            mkt, ca_specs, d_map, s_map = build_kernel_market_data(
                panel, execution_price_mode="open", active_symbols=active_syms
            )
            replay_orders = [
                KernelOrderSpec(
                    day_idx=d_map[tr.trading_day],
                    sym_idx=s_map[tr.symbol],
                    side=tr.side,
                    shares=tr.requested_shares,
                    max_price=None,
                )
                for tr in res_rust.trades
                if tr.is_filled
            ]
            reconcile = reconcile_orders_with_ledger(
                mkt,
                replay_orders,
                initial_cash_cents=10_000_000,
                fees=FeeConfig.from_dict(res_rust.fees),
                corp_actions=ca_specs,
                backend="rust",
            )
            self.assertTrue(reconcile["ok"], msg=str(reconcile["mismatches"]))
            self.assertEqual(reconcile["max_nav_diff_cents"], 0)
            self.assertEqual(reconcile["max_cash_diff_cents"], 0)
            self.assertEqual(reconcile["max_trade_diff_cents"], 0)
            # 最终权益与 panel rebalance 完全 0 分一致
            out_replay = run_orders_kernel(
                mkt,
                replay_orders,
                initial_cash_cents=10_000_000,
                fees=FeeConfig.from_dict(res_rust.fees),
                corp_actions=ca_specs,
                backend="rust",
            )
            self.assertEqual(
                [p.equity_cents for p in out_replay.nav_points],
                [p.equity_cents for p in res_rust.nav_series],
            )


class TestFutureDataLeakInterception(unittest.TestCase):
    def test_pit_fetcher_blocks_future_queries_intraday_close_and_unannounced_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            days = _make_weekdays(date(2025, 3, 3), 6)
            rows = [
                {
                    "thscode": "600000.SH",
                    "date_ms": _ms(d),
                    "open_price": 10.0 + i,
                    "high_price": 10.5 + i,
                    "low_price": 9.8 + i,
                    "close_price": 10.4 + i,
                    "volume": 100_000.0,
                    "turnover": 1_000_000.0,
                }
                for i, d in enumerate(days)
            ]
            _write_synthetic_history(settings.root, rows)

            # 构造同日财务 PIT 辅助表：一条公告日 >= 当日（应拦截），一条公告日 < 当日（应放行）
            aux_fin_dir = settings.path("data") / "history" / "aux" / "financial_ttm"
            aux_fin_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "symbol": "600000.SH",
                        "trade_date": days[2].isoformat(),
                        "ann_date": days[2].isoformat(),  # 当日才公告，PIT 必须拦截！
                        "roe_ttm": 99.0,
                    },
                    {
                        "symbol": "600000.SH",
                        "trade_date": days[3].isoformat(),
                        "ann_date": days[2].isoformat(),  # 前日公告，次日可用！
                        "roe_ttm": 15.0,
                    },
                ]
            ).write_parquet(aux_fin_dir / "year=2025.parquet")

            panel = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[-1].isoformat(),
                load_aux=("financial_ttm",),
            )
            pit = PITMemoryFetcher(panel, execution_price_mode="open", strict_future_error=True)
            pit.set_clock(days[2].isoformat(), "draft")

            # 1. 请求未来日期必须抛出 FutureDataLeakError
            with self.assertRaises(FutureDataLeakError):
                pit("daily_bars", trade_date=days[3].isoformat())
            with self.assertRaises(FutureDataLeakError):
                pit("daily_bars", symbol="600000.SH", start=days[0].isoformat(), end=days[4].isoformat())
            # 2. draft 阶段严禁读 realtime_quote
            with self.assertRaises(FutureDataLeakError):
                pit("realtime_quote", symbols=["600000.SH"])
            # 3. 公告日 == 当日被严格 PIT 拦截，次日才可见
            res_fin_d2 = pit("financial_ttm", trade_date=days[2].isoformat())
            self.assertEqual(res_fin_d2.records, [])
            pit.set_clock(days[3].isoformat(), "draft")
            res_fin_d3 = pit("financial_ttm", trade_date=days[3].isoformat())
            self.assertEqual(len(res_fin_d3.records), 1)
            self.assertEqual(res_fin_d3.records[0]["roe_ttm"], 15.0)

            # 4. open 模式 confirm 阶段绝不泄露当日 future high/low/close
            pit.set_clock(days[2].isoformat(), "confirm")
            qt = pit("realtime_quote", symbols=["600000.SH"]).records[0]
            self.assertEqual(qt["last"], 12.0)  # days[2] open = 10 + 2
            self.assertEqual(qt["high"], 12.0)  # 严禁暴露 12.5
            bars_confirm = pit("daily_bars", symbol="600000.SH", start=days[0].isoformat(), end=days[2].isoformat()).records
            self.assertTrue(all(b["trade_date"] < days[2].isoformat() for b in bars_confirm))

            # 5. Polars 信号严格延迟至下一交易日执行（exec_date > signal_date）
            factor_df = compute_price_volume_panel(panel.bars_df)
            sigs = build_momentum_liquid_signals(
                factor_df,
                panel.trading_days,
                params={"min_amount_mean_20d": 0.0, "min_ret_20d": -100.0, "max_ret_20d": 100.0},
            )
            for row in sigs.iter_rows(named=True):
                self.assertGreater(row["exec_date"], row["signal_date"])


class TestStrategyReuseHighestPriceAndDegradation(unittest.TestCase):
    def test_strategy_reuse_demo_and_highest_price_passthrough_and_auction_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            days = _make_weekdays(date(2025, 1, 2), 36)
            rows = []
            # 600000 前 25 天温和上涨 -> 触发买入，第 27 天冲高 +20%（高点 15.6），第 29 天回撤至 13.8（仍高于成本但回撤 > 8%）
            for idx, d in enumerate(days):
                if idx <= 25:
                    px = round(10.0 * (1.0 + 0.006 * idx), 2)
                    hi = round(px * 1.01, 2)
                elif idx == 26:
                    px = 12.00
                    hi = 12.20
                elif idx == 27:
                    px = 14.50
                    hi = 15.60  # 创持仓新高，透传至 highest_price
                elif idx == 28:
                    px = 14.20
                    hi = 14.40
                else:
                    px = 13.50  # 较 15.60 回撤 -13.46%，高于成本，仅依赖 highest_price 才能触发移动止盈！
                    hi = 13.70
                rows.append(
                    {
                        "thscode": "600000.SH",
                        "date_ms": _ms(d),
                        "open_price": px,
                        "high_price": hi,
                        "low_price": round(px * 0.99, 2),
                        "close_price": px,
                        "volume": 20_000_000.0,
                        "turnover": 250_000_000.0,
                    }
                )
            _write_synthetic_history(settings.root, rows, last_good_names={"600000.SH": "浦发银行"})

            # 1) 跑公开策略 demo_momentum_liquid 并验证落盘隔离（写 data/backtests/，不碰 runs/ 与 accounts/）
            res_demo = run_strategy_backtest(
                settings,
                "demo_momentum_liquid",
                start_date=days[22].isoformat(),
                end_date=days[-1].isoformat(),
                initial_cash_cents=10_000_000,
                save=True,
            )
            self.assertEqual(res_demo.mode, "strategy_reuse")
            self.assertEqual(res_demo.backend, "python")
            self.assertGreaterEqual(res_demo.metrics.buy_count, 1)
            self.assertFalse(res_demo.has_delisted_stocks)
            self.assertIn(SURVIVORSHIP_BIAS_WARNING, res_demo.disclaimers)
            self.assertTrue(any("日线近似撮合口径" in w for w in res_demo.coverage_warnings))
            # 绝不污染 runs/ 和 accounts/
            self.assertEqual(list(settings.path("runs").iterdir()), [])
            self.assertEqual(list(settings.path("accounts").iterdir()), [])
            # 归档往返校验
            loaded = load_backtest_result(settings, res_demo.backtest_id)
            self.assertEqual(loaded.metrics.final_equity_cents, res_demo.metrics.final_equity_cents)
            self.assertEqual(len(list_backtest_results(settings)), 1)

            # 2) 写一个仅凭 PositionInput.highest_price 触发移动止盈的私人测试策略，验证 peak_price 透传
            strat_code = '''
from core.market import now_shanghai
from core.models import CandidateItem, CheckEvidence, ExitAdvice, PlanResult

META = {
    "id": "test_peak_trail",
    "name": "最高价透传测试策略",
    "version": "1.0.0",
    "visibility": "private",
    "schedule": {"draft": "post_close", "confirm": "pre_open_auction"},
    "factors": (),
    "datasets": ("stock_list", "daily_bars", "realtime_quote"),
    "uses_ai_evidence": False,
    "params": {"max_positions": 1, "single_weight_pct": 50.0, "drawdown_pct": 8.0},
    "description": "测试 highest_price 透传",
}

def screen_post_close(ctx, params):
    chk = CheckEvidence(name="ok", status="passed", actual=1.0, threshold=">0", unit="", reason="ok")
    cands = [
        CandidateItem(
            symbol="600000.SH", name="浦发银行", action="consider", score=1.0,
            summary="buy", checks=(chk,), target_weight_pct=50.0
        )
    ]
    return PlanResult(
        strategy_id=ctx.strategy_id, strategy_name=META["name"], strategy_version=ctx.strategy_version,
        strategy_sha256=ctx.strategy_sha256, stage="draft", as_of_date=ctx.as_of_date,
        generated_at=now_shanghai(), params=dict(params), universe_count=1,
        candidates=cands, rejected_summary=[], data_sources=ctx.data_sources(),
    )

def confirm_before_trade(ctx, draft_plan, params):
    return PlanResult(
        strategy_id=ctx.strategy_id, strategy_name=META["name"], strategy_version=ctx.strategy_version,
        strategy_sha256=ctx.strategy_sha256, stage="confirm", as_of_date=ctx.as_of_date,
        generated_at=now_shanghai(), params=dict(params), universe_count=len(draft_plan.candidates),
        candidates=list(draft_plan.candidates), rejected_summary=[], data_sources=ctx.data_sources(),
        source_draft_date=draft_plan.as_of_date,
    )

def check_exit(ctx, positions, params):
    out = []
    for pos in positions:
        q = ctx.quote(pos.symbol)
        px = float(q["last"]) if q and q.get("last") else None
        if px is None or pos.highest_price is None:
            out.append(ExitAdvice(symbol=pos.symbol, name=pos.name, action="hold", reason="no_peak", current_price=px, return_pct=0.0, checks=()))
            continue
        dd = (px / pos.highest_price - 1.0) * 100.0
        if pos.entry_date < ctx.as_of_date and dd <= -float(params["drawdown_pct"]):
            out.append(ExitAdvice(symbol=pos.symbol, name=pos.name, action="exit", reason=f"peak={pos.highest_price:.2f},dd={dd:.2f}%", current_price=px, return_pct=0.0, checks=()))
        else:
            out.append(ExitAdvice(symbol=pos.symbol, name=pos.name, action="hold", reason=f"peak={pos.highest_price:.2f}", current_price=px, return_pct=0.0, checks=()))
    return out
'''
            (settings.path("strategies") / "test_peak_trail.py").write_text(strat_code, encoding="utf-8")
            res_peak = run_strategy_backtest(
                settings,
                "test_peak_trail",
                start_date=days[24].isoformat(),
                end_date=days[31].isoformat(),
                initial_cash_cents=10_000_000,
            )
            sell_trades = [t for t in res_peak.trades if t.side == "sell" and t.is_filled]
            self.assertGreaterEqual(len(sell_trades), 1, "应透传 highest_price=15.60 并在回撤时触发退出")
            self.assertIn("peak=15.60", sell_trades[0].note)

            # 2b) close 撮合模式买入当日不把买前早盘高点传作 highest_price（仅计 close），且默认继承策略参数的 restatement_cooldown
            strat_close_peak = '''
from core.market import now_shanghai
from core.models import CandidateItem, CheckEvidence, ExitAdvice, PlanResult

META = {
    "id": "test_close_peak_guard",
    "name": "尾盘买入峰值防早盘污染测试",
    "version": "1.0.0",
    "visibility": "private",
    "schedule": {"draft": "post_close", "confirm": "pre_close_1450"},
    "factors": (),
    "datasets": ("stock_list", "daily_bars", "realtime_quote"),
    "uses_ai_evidence": False,
    "params": {"max_positions": 1, "single_weight_pct": 50.0, "financial_restatement_cooldown_days": 180},
    "description": "验证 close 买入当日不把盘中冲高计入 highest_price",
}

def screen_post_close(ctx, params):
    chk = CheckEvidence(name="ok", status="passed", actual=1.0, threshold=">0", unit="", reason="ok")
    return PlanResult(
        strategy_id=ctx.strategy_id, strategy_name=META["name"], strategy_version=ctx.strategy_version,
        strategy_sha256=ctx.strategy_sha256, stage="draft", as_of_date=ctx.as_of_date,
        generated_at=now_shanghai(), params=dict(params), universe_count=1,
        candidates=[CandidateItem(symbol="600000.SH", name="浦发银行", action="consider", score=1.0, summary="buy", checks=(chk,), target_weight_pct=50.0)],
        rejected_summary=[], data_sources=ctx.data_sources(),
    )

def confirm_before_trade(ctx, draft_plan, params):
    return PlanResult(
        strategy_id=ctx.strategy_id, strategy_name=META["name"], strategy_version=ctx.strategy_version,
        strategy_sha256=ctx.strategy_sha256, stage="confirm", as_of_date=ctx.as_of_date,
        generated_at=now_shanghai(), params=dict(params), universe_count=len(draft_plan.candidates),
        candidates=list(draft_plan.candidates), rejected_summary=[], data_sources=ctx.data_sources(),
        source_draft_date=draft_plan.as_of_date,
    )

def check_exit(ctx, positions, params):
    out = []
    for pos in positions:
        q = ctx.quote(pos.symbol)
        px = float(q["last"]) if q and q.get("last") else None
        if px is None or pos.highest_price is None:
            out.append(ExitAdvice(symbol=pos.symbol, name=pos.name, action="hold", reason="no_peak", current_price=px, return_pct=0.0, checks=()))
            continue
        dd = (px / pos.highest_price - 1.0) * 100.0
        if pos.entry_date < ctx.as_of_date and dd <= -5.0:
            out.append(ExitAdvice(symbol=pos.symbol, name=pos.name, action="exit", reason=f"peak={pos.highest_price:.2f},dd={dd:.2f}%", current_price=px, return_pct=0.0, checks=()))
        else:
            out.append(ExitAdvice(symbol=pos.symbol, name=pos.name, action="hold", reason=f"peak={pos.highest_price:.2f}", current_price=px, return_pct=0.0, checks=()))
    return out
'''
            (settings.path("strategies") / "test_close_peak_guard.py").write_text(strat_close_peak, encoding="utf-8")
            with tempfile.TemporaryDirectory() as tmp2:
                s2 = _make_settings(Path(tmp2))
                (s2.path("strategies") / "test_close_peak_guard.py").write_text(strat_close_peak, encoding="utf-8")
                close_rows = []
                for idx, d in enumerate(days[:28]):
                    if idx == 25:
                        # 买入当天早盘高点 13.00，尾盘回落至 11.50 买入；次日 11.40（相对 11.50 仅 -0.87%，不应触发 -5% 移动止盈）
                        px, hi = 11.50, 13.00
                    elif idx == 26:
                        px, hi = 11.40, 11.45
                    elif idx == 27:
                        px, hi = 11.35, 11.40
                    else:
                        px = round(10.0 * (1.0 + 0.005 * idx), 2)
                        hi = round(px * 1.01, 2)
                    close_rows.append(
                        {
                            "thscode": "600000.SH",
                            "date_ms": _ms(d),
                            "open_price": px,
                            "high_price": hi,
                            "low_price": round(px * 0.99, 2),
                            "close_price": px,
                            "volume": 20_000_000.0,
                            "turnover": 250_000_000.0,
                        }
                    )
                _write_synthetic_history(s2.root, close_rows, last_good_names={"600000.SH": "浦发银行"})
                res_close_guard = run_strategy_backtest(
                    s2,
                    "test_close_peak_guard",
                    start_date=days[24].isoformat(),
                    end_date=days[27].isoformat(),
                    initial_cash_cents=10_000_000,
                )
                self.assertEqual([t for t in res_close_guard.trades if t.side == "sell"], [])
                from backtest.engine import _resolve_restatement_cooldown_days
                self.assertEqual(_resolve_restatement_cooldown_days(None, {"financial_restatement_cooldown_days": 180}), 180)
                self.assertEqual(_resolve_restatement_cooldown_days(0, {"financial_restatement_cooldown_days": 180}), 0)

            # 3) 强依赖 09:26 集合竞价的策略（concept_first_to_second）：必须显式声明降级 Gap，绝不伪造竞价
            res_auc = run_strategy_backtest(
                settings,
                "concept_first_to_second",
                start_date=days[24].isoformat(),
                end_date=days[27].isoformat(),
                initial_cash_cents=10_000_000,
            )
            self.assertTrue(any("09:26 集合竞价" in w for w in res_auc.coverage_warnings))
            self.assertTrue(any("09:26 集合竞价" in d for d in res_auc.disclaimers))
            self.assertTrue(any(g.code == "CAPABILITY_UNAVAILABLE" and "集合竞价" in g.message for g in res_auc.gaps))


class TestOfflineAuxBackfillAndMetrics(unittest.TestCase):
    def test_incremental_mock_backfill_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            days = _make_weekdays(date(2025, 4, 1), 4)
            daily_rows = [
                {
                    "thscode": sym,
                    "date_ms": _ms(d),
                    "open_price": 10.0,
                    "high_price": 10.5,
                    "low_price": 9.8,
                    "close_price": 10.2,
                    "volume": 500_000.0,
                    "turnover": 5_000_000.0,
                }
                for d in days
                for sym in ("600000.SH", "000001.SZ")
            ]
            _write_synthetic_history(settings.root, daily_rows)

            calls: list[tuple[str, dict]] = []

            def mock_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                calls.append((dataset, dict(kwargs)))
                now_dt = datetime(2025, 4, 10, 16, 0, tzinfo=SHANGHAI)
                if dataset == "stock_list_full":
                    st = kwargs.get("list_status")
                    if st == "L":
                        recs = [{"symbol": "600000.SH", "name": "浦发银行", "industry": "银行", "list_date": "1999-11-10", "delist_date": None, "list_status": "L"}]
                    elif st == "D":
                        recs = [{"symbol": "000001.SZ", "name": "退市样本", "industry": "其他", "list_date": "2010-01-01", "delist_date": days[-1].isoformat(), "list_status": "D"}]
                    else:
                        recs = []
                    return DataResult(dataset=dataset, source="mock", endpoint="mock", requested_at=now_dt, records=recs)
                if dataset == "trade_calendar":
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="mock",
                        requested_at=now_dt,
                        records=[{"trade_date": d.isoformat()} for d in days],
                    )
                if dataset == "daily_metrics":
                    td = kwargs["trade_date"]
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="mock",
                        requested_at=now_dt,
                        records=[
                            {"symbol": "600000.SH", "trade_date": td, "pe_ttm": 6.5, "pb": 0.6, "float_mv": 1e11},
                            {"symbol": "000001.SZ", "trade_date": td, "pe_ttm": 8.0, "pb": 0.8, "float_mv": 5e10},
                        ],
                    )
                if dataset == "price_limits":
                    td = kwargs["trade_date"]
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="mock",
                        requested_at=now_dt,
                        records=[
                            {"symbol": "600000.SH", "trade_date": td, "prev_close": 10.0, "limit_up": 11.0, "limit_down": 9.0},
                            {"symbol": "000001.SZ", "trade_date": td, "prev_close": 10.0, "limit_up": 11.0, "limit_down": 9.0},
                        ],
                    )
                return DataResult(dataset=dataset, source="mock", endpoint="mock", requested_at=now_dt, records=[])

            first = backfill_aux_datasets(
                settings,
                ["stock_list_full", "trade_cal", "daily_metrics", "price_limits"],
                days[0].isoformat(),
                days[-1].isoformat(),
                fetcher=mock_fetcher,
            )
            self.assertEqual(first["stock_list_full"]["delisted_count"], 1)
            self.assertEqual(first["trade_cal"]["rows"], len(days))
            self.assertEqual(first["daily_metrics"]["fetched_days"], len(days))
            self.assertEqual(first["price_limits"]["fetched_days"], len(days))

            # 增量重跑：已覆盖交易日必须全部跳过（0 次新请求）
            calls.clear()
            second = backfill_by_date_dataset(
                settings,
                "daily_metrics",
                [d.isoformat() for d in days],
                fetcher=mock_fetcher,
                overwrite=False,
            )
            self.assertEqual(second["fetched_days"], 0)
            self.assertEqual(second["skipped_days"], len(days))
            self.assertEqual(calls, [])

            # 重新加载面板确认全部辅助表被自动识别
            panel = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[-1].isoformat(),
                load_aux=("daily_metrics", "price_limits"),
            )
            self.assertTrue(panel.coverage.has_delisted_stocks)
            self.assertEqual(panel.coverage.calendar_source, "aux_trade_cal")
            self.assertEqual(panel.coverage.price_limits_source, "aux_price_limits")
            self.assertIn("daily_metrics", panel.aux_tables)
            self.assertEqual(list(settings.path("runs").iterdir()), [])
            self.assertEqual(list(settings.path("accounts").iterdir()), [])

    def test_metrics_hand_calculation_and_json_roundtrip(self) -> None:
        nav = [
            BacktestNavPoint("2026-01-05", 500_000, 500_000, 1_000_000, 0, 0, 0.0, 1),
            BacktestNavPoint("2026-01-06", 500_000, 700_000, 1_200_000, 0, 200_000, 20.0, 1),
            BacktestNavPoint("2026-01-07", 500_000, 460_000, 960_000, 0, -40_000, -4.0, 1),  # DD = 20% from 1.2M
            BacktestNavPoint("2026-01-08", 1_100_000, 0, 1_100_000, 100_000, 0, 10.0, 0),
        ]
        trades = [
            BacktestTradeRecord("2026-01-05", "600000.SH", "buy", 1000, 1000, 10.0, 100_100, 100, 500, 0, -100_600, 0),
            BacktestTradeRecord("2026-01-06", "600000.SH", "sell", 500, 500, 12.0, 59_940, 60, 500, 30, 59_410, 9_110),
            BacktestTradeRecord("2026-01-08", "600000.SH", "sell", 500, 500, 9.0, 44_955, 45, 500, 22, 44_433, -5_867),
        ]
        m = compute_backtest_metrics(1_000_000, nav, trades)
        self.assertAlmostEqual(m.risk_free_rate_annual, 0.02, places=6)
        self.assertAlmostEqual(m.total_return_pct, 10.0, places=4)
        self.assertAlmostEqual(m.max_drawdown_pct, 20.0, places=4)
        self.assertEqual(m.max_drawdown_start, "2026-01-06")
        self.assertEqual(m.max_drawdown_end, "2026-01-07")
        self.assertAlmostEqual(m.win_rate_pct or 0.0, 50.0, places=4)
        self.assertAlmostEqual(m.profit_loss_ratio or 0.0, round(9110 / 5867, 4), places=4)
        self.assertEqual(m.total_commission_cents, 1500)
        self.assertEqual(m.total_stamp_tax_cents, 52)
        self.assertEqual(m.total_slippage_cents, 205)
        self.assertEqual(m.total_fees_cents, 1757)
        self.assertAlmostEqual(m.bilateral_annualized_turnover_pct, round(m.annualized_turnover_pct * 2.0, 4), places=2)
        daily_rets = [0.0, 0.2, -0.2, 1_100_000 / 960_000 - 1.0]
        mean_r = sum(daily_rets) / 4.0
        std_r = (sum((r - mean_r) ** 2 for r in daily_rets) / 3.0) ** 0.5
        rf_daily = (1.02 ** (1.0 / 252.0)) - 1.0
        expected_sharpe = round(((mean_r - rf_daily) / std_r) * (252.0 ** 0.5), 4)
        self.assertAlmostEqual(m.sharpe_ratio or 0.0, expected_sharpe, places=4)
        m_rf0 = compute_backtest_metrics(1_000_000, nav, trades, risk_free_rate_annual=0.0)
        self.assertGreater(m_rf0.sharpe_ratio or 0.0, m.sharpe_ratio or 0.0)
        self.assertIsNotNone(m.calmar_ratio)

        # 验证旧版缺失新增字段 JSON 的向后兼容还原
        legacy_dict = m.to_dict()
        legacy_dict.pop("bilateral_annualized_turnover_pct", None)
        legacy_dict.pop("risk_free_rate_annual", None)
        legacy_m = BacktestMetrics.from_dict(legacy_dict)
        self.assertAlmostEqual(legacy_m.bilateral_annualized_turnover_pct, round(m.annualized_turnover_pct * 2.0, 4), places=4)
        self.assertEqual(legacy_m.risk_free_rate_annual, 0.0)

        res = BacktestResult(
            backtest_id="bt_test_rt",
            mode="panel_vectorized",
            backend="rust_cdylib",
            strategy_id="demo",
            strategy_version="1.0.0",
            start_date="2026-01-05",
            end_date="2026-01-08",
            execution_price_mode="open",
            generated_at=datetime(2026, 1, 8, 16, 0, tzinfo=SHANGHAI),
            initial_cash_cents=1_000_000,
            fees=FeeConfig().to_dict(),
            params={},
            universe_count=1,
            has_delisted_stocks=False,
            delisted_symbol_count=0,
            metrics=m,
            nav_series=nav,
            trades=trades,
        )
        rt = BacktestResult.from_dict(json.loads(json.dumps(res.to_dict())))
        self.assertEqual(rt.metrics, res.metrics)
        self.assertEqual(rt.nav_series, res.nav_series)
        self.assertEqual(rt.trades, res.trades)

    def test_pit_concept_backfill_and_causal_snapshot_lookup(self) -> None:
        days = _make_weekdays(date(2026, 5, 4), 12)
        daily_rows = [
            {
                "thscode": sym,
                "date_ms": _ms(d),
                "open_price": 10.0,
                "high_price": 10.5,
                "low_price": 9.8,
                "close_price": 10.2,
                "volume": 100_000.0,
                "turnover": 1_000_000.0,
            }
            for sym in ("600000.SH", "300001.SZ")
            for d in days
        ]
        now_dt = datetime(2026, 5, 20, 15, 0, tzinfo=SHANGHAI)
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_synthetic_history(settings.root, daily_rows)

            def mock_fetcher(dataset: str, st: Settings | None = None, **kwargs: object) -> DataResult:
                if dataset == "concept_list":
                    td = str(kwargs["trade_date"])
                    recs = [{"board_code": "BK1001.DC", "board_name": "概念甲", "board_type": "concept", "taxonomy": "dc"}]
                    if td >= days[10].isoformat():
                        recs.append({"board_code": "BK1002.DC", "board_name": "新概念乙", "board_type": "concept", "taxonomy": "dc"})
                    return DataResult(dataset=dataset, source="mock", endpoint="dc_index", requested_at=now_dt, records=recs)
                if dataset == "board_index_bars":
                    if kwargs.get("symbol") == "000300.SH":
                        return DataResult(
                            dataset=dataset,
                            source="mock",
                            endpoint="fuyao",
                            requested_at=now_dt,
                            records=[{"board_code": "000300.SH", "trade_date": d.isoformat(), "close": 4000.0 + i * 10.0} for i, d in enumerate(days)],
                        )
                    td = str(kwargs["trade_date"])
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="dc_daily",
                        requested_at=now_dt,
                        records=[{"board_code": "BK1001.DC", "trade_date": td, "close": 1000.0, "pct_change": 1.5}],
                    )
                if dataset == "concept_members":
                    td = str(kwargs["trade_date"])
                    # 第一期快照只有 600000.SH，第 11 日第二期快照新增 300001.SZ 与 BK1002.DC
                    recs = [{"board_code": "BK1001.DC", "symbol": "600000.SH", "name": "浦发", "board_type": "concept", "taxonomy": "dc"}]
                    if td >= days[10].isoformat():
                        recs.append({"board_code": "BK1002.DC", "symbol": "300001.SZ", "name": "特锐德", "board_type": "concept", "taxonomy": "dc"})
                    return DataResult(dataset=dataset, source="mock", endpoint="dc_member", requested_at=now_dt, records=recs)
                return DataResult(dataset=dataset, source="mock", endpoint="mock", requested_at=now_dt, records=[])

            res = backfill_aux_datasets(
                settings,
                ["concept_list", "board_index_bars", "concept_members"],
                days[0].isoformat(),
                days[-1].isoformat(),
                fetcher=mock_fetcher,
                member_snapshot_every_n_days=10,
                benchmark_indices=("000300.SH",),
            )
            self.assertEqual(res["concept_list"]["fetched_days"], 12)
            self.assertEqual(res["board_index_bars"]["benchmarks_fetched"], ["000300.SH"])
            self.assertEqual(res["concept_members"]["snapshot_days"], 2)

            panel = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[-1].isoformat(),
                load_aux=("concept_list", "board_index_bars", "concept_members"),
            )
            pit = PITMemoryFetcher(panel, execution_price_mode="open", strict_future_error=True)

            # 在第 6 日（早于第 11 日第二次快照）：只能看到第 1 日快照（BK1001），严禁泄露 BK1002
            pit.set_clock(days[5].isoformat(), "draft")
            m_early = pit("concept_members", board_code="BK1001.DC")
            self.assertEqual([r["symbol"] for r in m_early.records], ["600000.SH"])
            m_future_board = pit("concept_members", board_code="BK1002.DC")
            self.assertEqual(m_future_board.records, [])
            m_by_sym = pit("concept_members", symbols=["600000.SH", "300001.SZ"], board_type="concept")
            self.assertEqual([(r["board_code"], r["symbol"]) for r in m_by_sym.records], [("BK1001.DC", "600000.SH")])

            # 在开盘 confirm 阶段：000300.SH 不得泄露当日收盘价（仅暴露至前一日）
            pit.set_clock(days[5].isoformat(), "confirm")
            idx_open = pit("board_index_bars", symbol="000300.SH", start=days[0].isoformat(), end=days[5].isoformat())
            self.assertEqual(idx_open.records[-1]["trade_date"], days[4].isoformat())

            # 到第 12 日（晚于第 11 日快照）：可以看到 BK1002 与 300001.SZ
            pit.set_clock(days[11].isoformat(), "draft")
            m_late = pit("concept_members", board_code="BK1002.DC")
            self.assertEqual([r["symbol"] for r in m_late.records], ["300001.SZ"])


class TestDynamicMaxPositionsAndForwardSimCap(unittest.TestCase):
    def test_plan_result_max_positions_roundtrip_and_resolution_priority(self) -> None:
        from core.models import PlanResult, resolve_plan_max_positions

        now_dt = datetime(2026, 6, 1, 14, 50, tzinfo=SHANGHAI)
        # 1. PlanResult 序列化与旧 JSON 缺失字段向后兼容
        p_explicit_zero = PlanResult(
            strategy_id="demo",
            strategy_name="demo",
            strategy_version="1.0.0",
            strategy_sha256=None,
            stage="confirm",
            as_of_date="2026-06-01",
            generated_at=now_dt,
            params={"full_max_positions": 5},
            universe_count=0,
            candidates=[],
            rejected_summary=[],
            data_sources={},
            max_positions=0,
        )
        d_zero = p_explicit_zero.to_dict()
        self.assertEqual(d_zero["max_positions"], 0)
        restored_zero = PlanResult.from_dict(d_zero)
        self.assertEqual(restored_zero.max_positions, 0)
        # 显式 0 档位必须优先生效，不能被 full_max_positions=5 覆盖
        self.assertEqual(resolve_plan_max_positions(restored_zero, {"max_positions": 5, "full_max_positions": 5}), 0)

        # 旧归档不含 max_positions 键时向后兼容为 None
        d_legacy = dict(d_zero)
        d_legacy.pop("max_positions")
        restored_legacy = PlanResult.from_dict(d_legacy)
        self.assertIsNone(restored_legacy.max_positions)
        self.assertEqual(resolve_plan_max_positions(restored_legacy, {"full_max_positions": 5, "max_picks": 3}), 5)
        self.assertEqual(resolve_plan_max_positions(restored_legacy, {"max_picks": 4}), 4)
        self.assertEqual(resolve_plan_max_positions(restored_legacy, {"max_positions": 2, "full_max_positions": 5}), 2)
        self.assertIsNone(resolve_plan_max_positions(restored_legacy, {}))

    def test_strategy_backtest_dynamic_full_half_flat_tiers_zero_insufficient_cash(self) -> None:
        from core.models import CandidateItem, PlanResult
        from strategies.registry import StrategyRegistry, validate_strategy

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            days = _make_weekdays(date(2025, 3, 3), 10)
            syms = ["600001.SH", "600002.SH", "600003.SH", "600004.SH", "600005.SH", "600006.SH"]
            rows = []
            for d in days:
                for s in syms:
                    rows.append(
                        {
                            "thscode": s,
                            "date_ms": _ms(d),
                            "open_price": 10.0,
                            "high_price": 10.2,
                            "low_price": 9.8,
                            "close_price": 10.0,
                            "volume": 1_000_000.0,
                            "turnover": 10_000_000.0,
                        }
                    )
            _write_synthetic_history(settings.root, rows, last_good_names={s: f"标的{s[:6]}" for s in syms})

            # 档位按日切换：d1,d2 -> half(2), d3 -> half(2)（验证连续半档日不突破2只）,
            # d4 -> flat(0), d5 -> full(4), d6 -> flat(0)
            tier_by_day = {
                days[1].isoformat(): ("half", 2, 20.0),
                days[2].isoformat(): ("half", 2, 20.0),
                days[3].isoformat(): ("half", 2, 20.0),
                days[4].isoformat(): ("flat", 0, 20.0),
                days[5].isoformat(): ("full", 4, 20.0),
                days[6].isoformat(): ("full", 4, 20.0),
                days[7].isoformat(): ("flat", 0, 20.0),
            }

            def screen_post_close(ctx, params):
                cands = [
                    CandidateItem(
                        symbol=s,
                        name=s,
                        action="consider",
                        score=100.0 - i,
                        summary="候选",
                        checks=(),
                        target_weight_pct=20.0,
                    )
                    for i, s in enumerate(syms)
                ]
                return PlanResult(
                    strategy_id=ctx.strategy_id,
                    strategy_name="dynamic_tier_test",
                    strategy_version=ctx.strategy_version,
                    strategy_sha256=None,
                    stage="draft",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2025, 3, 3, 15, 0, tzinfo=SHANGHAI),
                    params=dict(params),
                    universe_count=len(syms),
                    candidates=cands,
                    rejected_summary=[],
                    data_sources=ctx.data_sources(),
                )

            def confirm_before_trade(ctx, draft_plan, params):
                _, cap, w = tier_by_day.get(ctx.as_of_date, ("half", 2, 20.0))
                # 故意每天轮换不同候选为 consider（模拟连续半档日新标的不断出现）
                idx_off = days.index(date.fromisoformat(ctx.as_of_date))
                rotated = draft_plan.candidates[idx_off % len(syms) :] + draft_plan.candidates[: idx_off % len(syms)]
                cands = [
                    CandidateItem(
                        symbol=c.symbol,
                        name=c.name,
                        action="consider" if i < cap else "watch",
                        score=c.score,
                        summary="复核",
                        checks=(),
                        target_weight_pct=w,
                    )
                    for i, c in enumerate(rotated)
                ]
                return PlanResult(
                    strategy_id=ctx.strategy_id,
                    strategy_name="dynamic_tier_test",
                    strategy_version=ctx.strategy_version,
                    strategy_sha256=None,
                    stage="confirm",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2025, 3, 3, 14, 50, tzinfo=SHANGHAI),
                    params=dict(params),
                    universe_count=len(cands),
                    candidates=cands,
                    rejected_summary=[],
                    data_sources=ctx.data_sources(),
                    source_draft_date=draft_plan.as_of_date,
                    max_positions=cap,
                )

            meta = {
                "id": "dynamic_tier_test",
                "name": "动态档位上限测试",
                "version": "1.0.0",
                "visibility": "public",
                "schedule": {"draft": "post_close", "confirm": "pre_close_1450"},
                "factors": (),
                "datasets": ("stock_list", "daily_bars", "realtime_quote"),
                "uses_ai_evidence": False,
                "params": {
                    "full_max_positions": 4,
                    "half_max_positions": 2,
                },
                "description": "测试动态满档/半档/空仓上限",
            }
            reg = StrategyRegistry()
            reg.register(
                validate_strategy(
                    meta,
                    screen_post_close=screen_post_close,
                    confirm_before_trade=confirm_before_trade,
                )
            )

            res = run_strategy_backtest(
                settings,
                "dynamic_tier_test",
                start_date=days[0].isoformat(),
                end_date=days[7].isoformat(),
                initial_cash_cents=10_000_000,
                strategy_registry=reg,
            )
            nav_by_day = {p.trading_day: p for p in res.nav_series}
            # 连续半档日（d1, d2, d3）持仓数严格 <= 2，绝不因新候选突破半档上限
            for di in (1, 2, 3):
                self.assertLessEqual(nav_by_day[days[di].isoformat()].positions_count, 2)
            self.assertEqual(nav_by_day[days[3].isoformat()].positions_count, 2)
            # flat 日（d4）不得新增任何买单
            self.assertEqual([t for t in res.trades if t.trading_day == days[4].isoformat() and t.side == "buy"], [])
            # full 日（d5, d6）最多扩容到 4 只，不超 4 只
            self.assertEqual(nav_by_day[days[5].isoformat()].positions_count, 4)
            self.assertEqual(nav_by_day[days[6].isoformat()].positions_count, 4)
            # flat 日（d7）不得新增任何买单
            self.assertEqual([t for t in res.trades if t.trading_day == days[7].isoformat() and t.side == "buy"], [])
            # 全程零 INSUFFICIENT_CASH 拒单
            insuff = [t for t in res.trades if t.reject_code == "INSUFFICIENT_CASH"]
            self.assertEqual(insuff, [])

    def test_apply_sim_run_enforces_max_positions_cap(self) -> None:
        from ledger.account import BuyIntent, MarketQuote, apply_sim_run, init_account

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            init_account(settings, "cap_sim", "1.0.0", initial_cash_cents=10_000_000, trading_day="2026-06-01")
            quotes = {
                s: MarketQuote(price=10.0, limit_up=11.0, limit_down=9.0)
                for s in ("600001.SH", "600002.SH", "600003.SH", "600004.SH")
            }
            # 半档上限 2 只，即使传入 3 个买入意向也只能成交 2 只，其余记入 skipped_buys
            out1 = apply_sim_run(
                settings,
                "cap_sim",
                "1.0.0",
                run_id="run_half_1",
                trading_day="2026-06-02",
                exit_intents=[],
                buy_intents=[
                    BuyIntent("600001.SH", 20.0),
                    BuyIntent("600002.SH", 20.0),
                    BuyIntent("600003.SH", 20.0),
                ],
                quotes_by_symbol=quotes,
                max_positions=2,
            )
            self.assertEqual(len(out1.state.positions), 2)
            self.assertEqual(len(out1.skipped_buys), 1)
            self.assertEqual(out1.skipped_buys[0]["symbol"], "600003.SH")

            # 次日仍为半档 2 只且已满，新候选应全部被上限拦截
            out2 = apply_sim_run(
                settings,
                "cap_sim",
                "1.0.0",
                run_id="run_half_2",
                trading_day="2026-06-03",
                exit_intents=[],
                buy_intents=[BuyIntent("600004.SH", 20.0)],
                quotes_by_symbol=quotes,
                max_positions=2,
            )
            self.assertEqual(len(out2.state.positions), 2)
            self.assertEqual(len(out2.skipped_buys), 1)
            self.assertEqual(out2.skipped_buys[0]["symbol"], "600004.SH")

            # 空仓档位 max_positions=0 时，即使传入未持仓买单也不成交
            out3 = apply_sim_run(
                settings,
                "cap_sim",
                "1.0.0",
                run_id="run_flat_3",
                trading_day="2026-06-04",
                exit_intents=[],
                buy_intents=[BuyIntent("600004.SH", 20.0)],
                quotes_by_symbol=quotes,
                max_positions=0,
            )
            self.assertEqual(len(out3.state.positions), 2)
            self.assertEqual(len(out3.skipped_buys), 1)


class TestPITEventTablesAndLegacyMigration(unittest.TestCase):
    def test_pit_financial_events_stock_st_and_sw_industry_parity(self) -> None:
        from backtest.polars_kernel import (
            join_pit_financial_events,
            join_pit_stock_st,
            join_pit_sw_industry,
        )

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            # 覆盖 2014-02-20/21（SW2014 切换）与 2021-07-29/30（SW2021 切换）
            sample_dates = [
                date(2014, 2, 20),
                date(2014, 2, 21),
                date(2021, 7, 29),
                date(2021, 7, 30),
                date(2021, 8, 2),
                date(2021, 8, 3),
            ]
            rows = []
            for d in sample_dates:
                rows.append(
                    {
                        "thscode": "000001.SZ",
                        "date_ms": _ms(d),
                        "open_price": 10.0,
                        "high_price": 10.2,
                        "low_price": 9.8,
                        "close_price": 10.0,
                        "volume": 100_000.0,
                        "turnover": 1_000_000.0,
                    }
                )
            _write_synthetic_history(settings.root, rows)
            aux_dir = settings.path("data") / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)

            # 1. PIT stock_st: 2014-02-20 非ST，2021-07-29..2021-07-30 ST，2021-08-02 起摘帽
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "name": "平安银行",
                        "start_date": "2012-08-02",
                        "end_date": "2021-07-28",
                        "ann_date": "2012-08-02",
                        "change_reason": "其他",
                        "is_st": False,
                        "is_delisting_period": False,
                        "is_risk_warning": False,
                    },
                    {
                        "symbol": "000001.SZ",
                        "name": "ST平安",
                        "start_date": "2021-07-29",
                        "end_date": "2021-07-30",
                        "ann_date": "2021-07-29",
                        "change_reason": "ST",
                        "is_st": True,
                        "is_delisting_period": False,
                        "is_risk_warning": True,
                    },
                    {
                        "symbol": "000001.SZ",
                        "name": "平安银行",
                        "start_date": "2021-08-02",
                        "end_date": None,
                        "ann_date": "2021-08-02",
                        "change_reason": "撤销ST",
                        "is_st": False,
                        "is_delisting_period": False,
                        "is_risk_warning": False,
                    },
                ]
            ).write_parquet(aux_dir / "stock_st.parquet")

            # 2. PIT sw_industry: 验证 SW2014(2014-02-21) 与 SW2021(2021-07-30) 版本门禁及 out_date 含当日
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "industry_code": "801190.SI",
                        "industry_name": "金融服务",
                        "in_date": "1991-04-03",
                        "out_date": "2014-02-20",
                    },
                    {
                        "symbol": "000001.SZ",
                        "industry_code": "801780.SI",
                        "industry_name": "银行",
                        "in_date": "2014-02-20",  # 故意早填 1 天测试 2014-02-21 版本门禁！
                        "out_date": "2021-12-10",
                    },
                    {
                        "symbol": "000001.SZ",
                        "industry_code": "801970.SI",
                        "industry_name": "环保",
                        "in_date": "2021-07-29",  # 故意早填 1 天测试 2021-07-30 版本门禁！
                        "out_date": None,
                    },
                ]
            ).write_parquet(aux_dir / "sw_industry.parquet")

            # 3. 事件型 financial_events: 测试 ann_date<td、ttm_effective_date 守卫、迟到旧期不覆盖新期
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2021-03-31",
                        "ann_date": "2021-07-29",
                        "public_date": "2021-07-29",
                        "effective_date": "2021-07-30",
                        "ttm_effective_date": "2021-08-02",  # TTM 比基本面晚 1 个交易日就绪
                        "deducted_profit_ttm": 10_000_000.0,
                        "net_profit_attr_p_ttm": 12_000_000.0,
                        "revenue_ttm": 50_000_000.0,
                        "ocf_ttm": 15_000_000.0,
                        "equity_attr_p": 100_000_000.0,
                        "roe_ttm": 12.0,
                        "revenue_yoy": 10.5,
                        "debt_to_assets": 85.0,
                        "earnings_cash_content_ttm": 1.25,
                    },
                    # 2021-08-03 迟到的 2020-12-31 更正，绝不能倒退覆盖已生效的 2021-03-31
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2020-12-31",
                        "ann_date": "2021-08-02",
                        "public_date": "2021-08-02",
                        "effective_date": "2021-08-03",
                        "ttm_effective_date": "2021-08-03",
                        "deducted_profit_ttm": 1_000_000.0,
                        "net_profit_attr_p_ttm": 1_000_000.0,
                        "revenue_ttm": 5_000_000.0,
                        "ocf_ttm": 1_000_000.0,
                        "equity_attr_p": 90_000_000.0,
                        "roe_ttm": 1.11,
                        "revenue_yoy": -5.0,
                        "debt_to_assets": 80.0,
                        "earnings_cash_content_ttm": 1.0,
                    },
                ]
            ).write_parquet(aux_dir / "financial_events.parquet")

            panel = load_history_panel(
                settings,
                start_date="2014-02-20",
                end_date="2021-08-03",
                warmup_calendar_days=0,
                load_aux=("financial_ttm",),
            )
            # financial_ttm 请求被 financial_events 满足，不报缺失
            self.assertNotIn("financial_ttm", panel.coverage.aux_datasets_missing)

            # 检验 _attach_price_limits 在 2021-07-29 (ST) 用 5% 涨停 10.50，在 2021-08-02 (非ST) 用 10% 涨停 11.00
            lu_by_day = {
                r["trade_date"]: r["limit_up"]
                for r in panel.bars_df.select(["trade_date", "limit_up"]).iter_rows(named=True)
            }
            self.assertAlmostEqual(lu_by_day["2021-07-29"], 10.50, places=2)
            self.assertAlmostEqual(lu_by_day["2021-08-02"], 11.00, places=2)

            pit = PITMemoryFetcher(panel, execution_price_mode="close", strict_future_error=True)

            # 验证 SW 版本门禁与 ST 历史名称
            pit.set_clock("2014-02-20", "draft")
            self.assertEqual(pit.get_pit_sw_industry("000001.SZ")["industry_code"], "801190.SI")
            self.assertEqual(pit.get_pit_stock_st("000001.SZ")["name"], "平安银行")
            self.assertFalse(pit.get_pit_stock_st("000001.SZ")["is_st"])

            pit.set_clock("2014-02-21", "draft")
            self.assertEqual(pit.get_pit_sw_industry("000001.SZ")["industry_code"], "801780.SI")

            pit.set_clock("2021-07-29", "draft")
            self.assertEqual(pit.get_pit_sw_industry("000001.SZ")["industry_code"], "801780.SI")
            self.assertEqual(pit.get_pit_stock_st("000001.SZ")["name"], "ST平安")
            self.assertTrue(pit.get_pit_stock_st("000001.SZ")["is_st"])
            # 2021-07-29 当日公告，严禁当日可见
            self.assertEqual(pit("financial_ttm", trade_date="2021-07-29").records, [])

            pit.set_clock("2021-07-30", "draft")
            self.assertEqual(pit.get_pit_sw_industry("000001.SZ")["industry_code"], "801970.SI")
            # 2021-07-30 公告已生效，但 ttm_effective_date=2021-08-02 未到 -> TTM 列必须为 None，存量 equity/d2a 可见
            fin_0730 = pit("financial_ttm", trade_date="2021-07-30").records
            self.assertEqual(len(fin_0730), 1)
            self.assertEqual(fin_0730[0]["equity_attr_p"], 100_000_000.0)
            self.assertIsNone(fin_0730[0]["deducted_profit_ttm"])
            self.assertIsNone(fin_0730[0]["roe_ttm"])
            self.assertIsNone(fin_0730[0]["pead_profit_accel"])
            self.assertIsNone(fin_0730[0]["pead_rev_accel"])

            pit.set_clock("2021-08-02", "draft")
            self.assertFalse(pit.get_pit_stock_st("000001.SZ")["is_st"])
            fin_0802 = pit("financial_ttm", trade_date="2021-08-02").records
            self.assertEqual(fin_0802[0]["deducted_profit_ttm"], 10_000_000.0)
            self.assertEqual(fin_0802[0]["roe_ttm"], 12.0)

            # 2021-08-03 迟到 2020-12-31 更正绝不覆盖 2021-03-31
            pit.set_clock("2021-08-03", "draft")
            fin_0803 = pit("financial_ttm", trade_date="2021-08-03").records
            self.assertEqual(fin_0803[0]["report_period"], "2021-03-31")
            self.assertEqual(fin_0803[0]["roe_ttm"], 12.0)

            # 校验 Polars join_asof 三件套与 PITMemoryFetcher 逐日 100% 一致
            p_df = panel.bars_df.with_columns(pl.lit(100_000_000.0).alias("total_mv"))
            p_df = join_pit_stock_st(p_df, panel.aux_tables["stock_st"])
            p_df = join_pit_sw_industry(p_df, panel.aux_tables["sw_industry"])
            p_df = join_pit_financial_events(p_df, panel.aux_tables["financial_events"])
            by_d = {r["trade_date"]: r for r in p_df.iter_rows(named=True)}

            self.assertEqual(by_d["2014-02-20"]["sw_industry_code"], "801190.SI")
            self.assertEqual(by_d["2014-02-21"]["sw_industry_code"], "801780.SI")
            self.assertEqual(by_d["2021-07-29"]["sw_industry_code"], "801780.SI")
            self.assertEqual(by_d["2021-07-30"]["sw_industry_code"], "801970.SI")
            self.assertTrue(by_d["2021-07-29"]["is_st"])
            self.assertFalse(by_d["2021-08-02"]["is_st"])
            self.assertIsNone(by_d["2021-07-29"]["equity_attr_p"])
            self.assertEqual(by_d["2021-07-30"]["equity_attr_p"], 100_000_000.0)
            self.assertIsNone(by_d["2021-07-30"]["deducted_ep_ttm"])
            self.assertAlmostEqual(by_d["2021-08-02"]["deducted_ep_ttm"], 10.0, places=6)
            self.assertEqual(by_d["2021-08-03"]["report_period"], "2021-03-31")

    def test_pit_financial_events_pead_acceleration(self) -> None:
        import polars as pl
        from backtest.data_feed import PITMemoryFetcher, load_history_panel

        with tempfile.TemporaryDirectory() as tmp:
            priv_root = Path(tmp) / "private_ws"
            settings = _make_settings(priv_root)
            days = ["2021-04-01", "2021-07-29", "2021-07-30", "2021-08-02"]
            _write_synthetic_history(
                priv_root,
                [
                    {
                        "thscode": "000001.SZ",
                        "date_ms": _ms(date.fromisoformat(d)),
                        "open_price": 10.0,
                        "high_price": 10.2,
                        "low_price": 9.9,
                        "close_price": 10.1,
                        "volume": 500_000.0,
                        "turnover": 5_000_000.0,
                    }
                    for d in days
                ],
            )
            aux_dir = priv_root / "data" / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2020-12-31",
                        "ann_date": "2021-03-31",
                        "public_date": "2021-03-31",
                        "effective_date": "2021-04-01",
                        "ttm_effective_date": "2021-04-01",
                        "deducted_profit_ttm": 8_000_000.0,
                        "net_profit_attr_p_ttm": 9_000_000.0,
                        "revenue_ttm": 45_000_000.0,
                        "ocf_ttm": 11_000_000.0,
                        "equity_attr_p": 95_000_000.0,
                        "roe_ttm": 9.5,
                        "revenue_yoy": 5.0,
                        "debt_to_assets": 75.0,
                        "earnings_cash_content_ttm": 1.2,
                    },
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2021-03-31",
                        "ann_date": "2021-07-29",
                        "public_date": "2021-07-29",
                        "effective_date": "2021-07-30",
                        "ttm_effective_date": "2021-08-02",
                        "deducted_profit_ttm": 10_000_000.0,
                        "net_profit_attr_p_ttm": 12_000_000.0,
                        "revenue_ttm": 50_000_000.0,
                        "ocf_ttm": 15_000_000.0,
                        "equity_attr_p": 100_000_000.0,
                        "roe_ttm": 12.0,
                        "revenue_yoy": 10.5,
                        "debt_to_assets": 70.0,
                        "earnings_cash_content_ttm": 1.25,
                    },
                ]
            ).write_parquet(aux_dir / "financial_events.parquet")
            panel = load_history_panel(
                settings,
                start_date="2021-04-01",
                end_date="2021-08-02",
                warmup_calendar_days=0,
                load_aux=("financial_ttm",),
            )
            pit = PITMemoryFetcher(panel, execution_price_mode="close", strict_future_error=True)

            pit.set_clock("2021-07-29", "draft")
            r_prev = pit("financial_ttm", trade_date="2021-07-29").records[0]
            self.assertEqual(r_prev["report_period"], "2020-12-31")
            self.assertIsNone(r_prev["prev_report_period"])
            self.assertIsNone(r_prev["prev_roe_ttm"])
            self.assertIsNone(r_prev["prev_earnings_cash_content_ttm"])
            self.assertIsNone(r_prev["pead_profit_accel"])

            pit.set_clock("2021-07-30", "draft")
            r_masked = pit("financial_ttm", trade_date="2021-07-30").records[0]
            self.assertIsNone(r_masked["prev_report_period"])
            self.assertIsNone(r_masked["prev_roe_ttm"])
            self.assertIsNone(r_masked["prev_earnings_cash_content_ttm"])
            self.assertIsNone(r_masked["pead_profit_accel"])
            self.assertIsNone(r_masked["pead_rev_accel"])

            pit.set_clock("2021-08-02", "draft")
            r_ok = pit("financial_ttm", trade_date="2021-08-02").records[0]
            self.assertEqual(r_ok["prev_report_period"], "2020-12-31")
            self.assertAlmostEqual(r_ok["prev_roe_ttm"], 9.5, places=9)
            self.assertAlmostEqual(r_ok["prev_earnings_cash_content_ttm"], 1.2, places=9)
            self.assertAlmostEqual(r_ok["pead_profit_accel"], 25.0)
            self.assertAlmostEqual(r_ok["pead_rev_accel"], 5.5)

    def test_pit_financial_events_prev_roe_cash_causal_and_unclipped(self) -> None:
        import polars as pl
        from backtest.data_feed import PITMemoryFetcher, compute_pead_accel_columns, load_history_panel
        from backtest.polars_kernel import join_pit_financial_events

        # 1) 空表防御：不报错且补齐全部无偏跨期与历史兼容列
        empty_in = pl.DataFrame(
            schema={
                "symbol": pl.String,
                "report_period": pl.String,
                "effective_date": pl.String,
                "ttm_effective_date": pl.String,
                "deducted_profit_ttm": pl.Float64,
                "revenue_yoy": pl.Float64,
                "roe_ttm": pl.Float64,
                "earnings_cash_content_ttm": pl.Float64,
            }
        )
        empty_out = compute_pead_accel_columns(empty_in)
        self.assertEqual(empty_out.height, 0)
        for col in ("prev_report_period", "prev_deducted_profit_ttm", "prev_revenue_yoy", "prev_roe_ttm", "prev_earnings_cash_content_ttm"):
            self.assertIn(col, empty_out.columns)

        # 2) 多场景端到端 PITMemoryFetcher vs join_pit_financial_events 对账
        with tempfile.TemporaryDirectory() as tmp:
            priv_root = Path(tmp) / "private_ws"
            settings = _make_settings(priv_root)
            days = ["2021-04-01", "2021-04-28", "2021-05-06", "2021-08-25", "2021-08-30"]
            _write_synthetic_history(
                priv_root,
                [
                    {
                        "thscode": sym,
                        "date_ms": _ms(date.fromisoformat(d)),
                        "open_price": 10.0,
                        "high_price": 10.2,
                        "low_price": 9.9,
                        "close_price": 10.1,
                        "volume": 500_000.0,
                        "turnover": 5_000_000.0,
                    }
                    for sym in ("000001.SZ", "000002.SZ")
                    for d in days
                ],
            )
            aux_dir = priv_root / "data" / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    # 000001.SZ: 2020-12-31 极端 ROE(950.1234%) 与极端负现金含量(-12.3456)，绝不截尾
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2020-12-31",
                        "ann_date": "2021-03-31",
                        "public_date": "2021-03-31",
                        "effective_date": "2021-04-01",
                        "ttm_effective_date": "2021-04-01",
                        "deducted_profit_ttm": 5_000_000.0,
                        "net_profit_attr_p_ttm": 6_000_000.0,
                        "revenue_ttm": 30_000_000.0,
                        "ocf_ttm": -74_073_600.0,
                        "equity_attr_p": 631_497.0,
                        "roe_ttm": 950.1234,
                        "revenue_yoy": 12.0,
                        "debt_to_assets": 50.0,
                        "earnings_cash_content_ttm": -12.3456,
                    },
                    # 000001.SZ: 2021-03-31 首次公告（04-28生效，04-28解锁）
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2021-03-31",
                        "ann_date": "2021-04-27",
                        "public_date": "2021-04-27",
                        "effective_date": "2021-04-28",
                        "ttm_effective_date": "2021-04-28",
                        "deducted_profit_ttm": 7_000_000.0,
                        "net_profit_attr_p_ttm": 8_000_000.0,
                        "revenue_ttm": 35_000_000.0,
                        "ocf_ttm": 10_000_000.0,
                        "equity_attr_p": 50_000_000.0,
                        "roe_ttm": 16.0,
                        "revenue_yoy": 18.0,
                        "debt_to_assets": 48.0,
                        "earnings_cash_content_ttm": 1.25,
                    },
                    # 000001.SZ: 2021-03-31 同报告期二次更正（05-06生效），严禁同报告期自比，prev_* 仍指向 2020-12-31
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2021-03-31",
                        "ann_date": "2021-05-05",
                        "public_date": "2021-05-05",
                        "effective_date": "2021-05-06",
                        "ttm_effective_date": "2021-05-06",
                        "deducted_profit_ttm": 7_500_000.0,
                        "net_profit_attr_p_ttm": 8_500_000.0,
                        "revenue_ttm": 36_000_000.0,
                        "ocf_ttm": 11_000_000.0,
                        "equity_attr_p": 50_000_000.0,
                        "roe_ttm": 17.0,
                        "revenue_yoy": 19.0,
                        "debt_to_assets": 47.0,
                        "earnings_cash_content_ttm": 1.2941,
                    },
                    # 000001.SZ: 2021-06-30 延迟解锁（08-25生效，08-30解锁 TTM），08-25 必须遮蔽 prev_*，08-30 指向更正后的 2021-03-31
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2021-06-30",
                        "ann_date": "2021-08-24",
                        "public_date": "2021-08-24",
                        "effective_date": "2021-08-25",
                        "ttm_effective_date": "2021-08-30",
                        "deducted_profit_ttm": 9_000_000.0,
                        "net_profit_attr_p_ttm": 10_000_000.0,
                        "revenue_ttm": 40_000_000.0,
                        "ocf_ttm": 14_000_000.0,
                        "equity_attr_p": 55_000_000.0,
                        "roe_ttm": 18.1818,
                        "revenue_yoy": 24.0,
                        "debt_to_assets": 45.0,
                        "earnings_cash_content_ttm": 1.4,
                    },
                    # 000002.SZ: 上期 ttm_effective_date (2021-08-30) 晚于当期 (2021-08-25) -> ref_unlock > cur_unlock 必须阻断
                    {
                        "symbol": "000002.SZ",
                        "report_period": "2020-12-31",
                        "ann_date": "2021-03-31",
                        "public_date": "2021-03-31",
                        "effective_date": "2021-04-01",
                        "ttm_effective_date": "2021-08-30",
                        "deducted_profit_ttm": 5_000_000.0,
                        "net_profit_attr_p_ttm": 5_000_000.0,
                        "revenue_ttm": 20_000_000.0,
                        "ocf_ttm": 6_000_000.0,
                        "equity_attr_p": 40_000_000.0,
                        "roe_ttm": 12.5,
                        "revenue_yoy": 5.0,
                        "debt_to_assets": 55.0,
                        "earnings_cash_content_ttm": 1.2,
                    },
                    {
                        "symbol": "000002.SZ",
                        "report_period": "2021-06-30",
                        "ann_date": "2021-08-24",
                        "public_date": "2021-08-24",
                        "effective_date": "2021-08-25",
                        "ttm_effective_date": "2021-08-25",
                        "deducted_profit_ttm": 6_000_000.0,
                        "net_profit_attr_p_ttm": 6_000_000.0,
                        "revenue_ttm": 22_000_000.0,
                        "ocf_ttm": 7_200_000.0,
                        "equity_attr_p": 42_000_000.0,
                        "roe_ttm": 14.2857,
                        "revenue_yoy": 10.0,
                        "debt_to_assets": 54.0,
                        "earnings_cash_content_ttm": 1.2,
                    },
                ]
            ).write_parquet(aux_dir / "financial_events.parquet")

            panel = load_history_panel(
                settings,
                start_date="2021-04-01",
                end_date="2021-08-30",
                warmup_calendar_days=0,
                load_aux=("financial_ttm",),
            )
            pit = PITMemoryFetcher(panel, execution_price_mode="close", strict_future_error=True)
            joined = join_pit_financial_events(
                panel.bars_df.with_columns(pl.lit(1e8).alias("total_mv")),
                panel.aux_tables["financial_events"],
            )
            j_map = {(r["symbol"], r["trade_date"]): r for r in joined.iter_rows(named=True)}

            # 同报告期更正日 05-06：仍指向 2020-12-31 的无截尾极端值
            j_0506 = j_map[("000001.SZ", "2021-05-06")]
            self.assertEqual(j_0506["prev_report_period"], "2020-12-31")
            self.assertAlmostEqual(j_0506["prev_roe_ttm"], 950.1234, places=9)
            self.assertAlmostEqual(j_0506["prev_earnings_cash_content_ttm"], -12.3456, places=9)

            # 08-25 尚未到 ttm_effective_date=08-30 -> 全部 prev_* 遮蔽为 None
            j_0825 = j_map[("000001.SZ", "2021-08-25")]
            self.assertIsNone(j_0825["prev_report_period"])
            self.assertIsNone(j_0825["prev_roe_ttm"])
            self.assertIsNone(j_0825["prev_earnings_cash_content_ttm"])

            # 08-30 解锁后指向更正后的 2021-03-31
            j_0830 = j_map[("000001.SZ", "2021-08-30")]
            self.assertEqual(j_0830["prev_report_period"], "2021-03-31")
            self.assertAlmostEqual(j_0830["prev_roe_ttm"], 17.0, places=9)
            self.assertAlmostEqual(j_0830["prev_earnings_cash_content_ttm"], 1.2941, places=9)

            # 000002.SZ 在 08-25 与 08-30 因 ref_unlock(08-30) > cur_unlock(08-25) 全部 prev_* 保持 None
            for td_chk in ("2021-08-25", "2021-08-30"):
                j2 = j_map[("000002.SZ", td_chk)]
                self.assertIsNone(j2["prev_report_period"])
                self.assertIsNone(j2["prev_roe_ttm"])
                self.assertIsNone(j2["prev_earnings_cash_content_ttm"])

            # 全日期逐股核对 PITMemoryFetcher 与 join_pit_financial_events 零偏差
            check_cols = (
                "report_period",
                "prev_report_period",
                "deducted_profit_ttm",
                "prev_deducted_profit_ttm",
                "revenue_yoy",
                "prev_revenue_yoy",
                "roe_ttm",
                "prev_roe_ttm",
                "earnings_cash_content_ttm",
                "prev_earnings_cash_content_ttm",
                "pead_profit_accel",
                "pead_rev_accel",
            )
            for td_chk in days:
                pit.set_clock(td_chk, "draft")
                pit_by_sym = {r["symbol"]: r for r in pit("financial_ttm", trade_date=td_chk).records}
                for sym in ("000001.SZ", "000002.SZ"):
                    pr = pit_by_sym[sym]
                    jr = j_map[(sym, td_chk)]
                    for col in check_cols:
                        if pr[col] is None:
                            self.assertIsNone(jr[col], msg=f"{sym}@{td_chk}.{col} 遮蔽不一致")
                        elif isinstance(pr[col], str):
                            self.assertEqual(jr[col], pr[col], msg=f"{sym}@{td_chk}.{col} 不一致")
                        else:
                            self.assertLess(abs(float(jr[col]) - float(pr[col])), 1e-9, msg=f"{sym}@{td_chk}.{col} 偏差超限")

    def test_legacy_migration_calibration_and_idempotency(self) -> None:
        from backtest.migrate_legacy import migrate_all_legacy_data

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_dir = root / "legacy_data"
            priv_root = root / "private_ws"
            settings = _make_settings(priv_root)

            # 预置现库扶摇活跃股 2016-11-25 之后数据与高精度 2025 daily_metrics
            _write_synthetic_history(
                priv_root,
                [
                    {
                        "thscode": "000001.SZ",
                        "date_ms": _ms(date(2016, 11, 25)),
                        "open_price": 9.5,
                        "high_price": 9.6,
                        "low_price": 9.4,
                        "close_price": 9.55,
                        "volume": 500_000.0,
                        "turnover": 4_775_000.0,
                    },
                    {
                        "thscode": "000001.SZ",
                        "date_ms": _ms(date(2025, 1, 2)),
                        "open_price": 11.73,
                        "high_price": 11.77,
                        "low_price": 11.39,
                        "close_price": 11.43,
                        "volume": 1000.0,
                        "turnover": 11430.0,
                    },
                ],
                adj_rows=[
                    {
                        "thscode": "000001.SZ",
                        "ex_date_ms": _ms(date(2016, 6, 16)),
                        "dividend_per_share": 0.153,
                        "per_share_bonus": 0.2,
                        "allotment_ratio": 0.0,
                        "allotment_price": 0.0,
                    }
                ],
            )
            aux_dm = priv_root / "data" / "history" / "aux" / "daily_metrics"
            aux_dm.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "trade_date": "2025-01-02",
                        "turnover_rate": 0.9377,  # 4 位高精度现库行，必须保留！
                        "volume_ratio": 1.38,
                        "pe_ttm": 5.0,
                        "pb": 0.5,
                        "total_mv": 2.2e11,
                        "float_mv": 2.2e11,
                        "total_share": 1.9e10,
                        "float_share": 1.9e10,
                    }
                ]
            ).write_parquet(aux_dm / "year=2025.parquet")

            # 构造只读旧库样例
            (old_dir / "daily_master").mkdir(parents=True)
            pl.DataFrame(
                [
                    {
                        "ts_code": "000001.SZ",
                        "trade_date": "20140102",
                        "open": 12.12,
                        "high": 12.3,
                        "low": 12.0,
                        "close": 12.2,
                        "volume": 100000.0,
                        "amount": 1220000.0,
                        "is_suspended": False,
                    },
                    {
                        "ts_code": "000004.SZ",
                        "trade_date": "20140102",
                        "open": 10.0,
                        "high": 10.2,
                        "low": 9.9,
                        "close": 10.1,
                        "volume": 50000.0,
                        "amount": 505000.0,
                        "is_suspended": False,
                    },
                ]
            ).write_parquet(old_dir / "daily_master" / "2014.parquet")
            pl.DataFrame(
                [
                    {
                        "ts_code": "000001.SZ",
                        "trade_date": "20161124",
                        "open": 9.4,
                        "high": 9.5,
                        "low": 9.3,
                        "close": 9.45,
                        "volume": 100000.0,
                        "amount": 945000.0,
                        "is_suspended": False,
                    },
                    # 20161125 活跃股已有扶摇数据（9.55），旧库不同值（99.9）严禁覆盖！
                    {
                        "ts_code": "000001.SZ",
                        "trade_date": "20161125",
                        "open": 99.9,
                        "high": 99.9,
                        "low": 99.9,
                        "close": 99.9,
                        "volume": 100000.0,
                        "amount": 9990000.0,
                        "is_suspended": False,
                    },
                    # 退市股 000004.SZ 应被补入
                    {
                        "ts_code": "000004.SZ",
                        "trade_date": "20161125",
                        "open": 20.0,
                        "high": 20.5,
                        "low": 19.8,
                        "close": 20.2,
                        "volume": 50000.0,
                        "amount": 1010000.0,
                        "is_suspended": False,
                    },
                ]
            ).write_parquet(old_dir / "daily_master" / "2016.parquet")

            (old_dir / "corporate_actions" / "dividend").mkdir(parents=True)
            pl.DataFrame(
                [
                    {
                        "ts_code": "000004.SZ",
                        "div_proc": "实施",
                        "ex_date": date(2016, 6, 15),
                        "cash_div_tax": 0.2,
                        "stk_div": 0.5,
                    },
                    {
                        "ts_code": "000001.SZ",
                        "div_proc": "实施",
                        "ex_date": date(2016, 6, 16),
                        "cash_div_tax": 0.99,
                        "stk_div": 0.0,
                    },
                ]
            ).write_parquet(old_dir / "corporate_actions" / "dividend" / "2016.parquet")

            (old_dir / "daily_basic").mkdir(parents=True)
            pl.DataFrame(
                [
                    {
                        "ts_code": "000001.SZ",
                        "trade_date": "20250102",
                        "turnover_rate": 0.94,  # 2 位精度旧库，不应覆盖 0.9377
                        "volume_ratio": 1.38,
                        "pe_ttm": 5.0,
                        "pb": 0.5,
                        "total_mv": 2.2e11,
                        "circ_mv": 2.2e11,
                        "total_share": 1.9e10,
                        "float_share": 1.9e10,
                    },
                    {
                        "ts_code": "000004.SZ",
                        "trade_date": "20250102",
                        "turnover_rate": 2.5,
                        "volume_ratio": 1.1,
                        "pe_ttm": 15.0,
                        "pb": 1.2,
                        "total_mv": 1e10,
                        "circ_mv": 8e9,
                        "total_share": 1e9,
                        "float_share": 8e8,
                    },
                ]
            ).write_parquet(old_dir / "daily_basic" / "2025.parquet")

            # 旧库财报事件：测试 ROE TTM 重算、revenue_yoy ×100、d2a 兜底与 cash_content
            (old_dir / "financial" / "raw" / "fina_indicator").mkdir(parents=True)
            pl.DataFrame(
                [
                    {
                        "ts_code": "000001.SZ",
                        "end_date": "20240331",
                        "ann_date": "20240420",
                        "f_ann_date": "20240420",
                        "public_date": "20240420",
                        "effective_date": "20240422",
                        "ttm_effective_date": "20240422",
                        "profit_dedt_ttm": 400.0,
                        "net_profit_ttm": 400.0,
                        "revenue_ttm": 1000.0,
                        "cfo_ttm": 500.0,
                        "equity": 2000.0,
                        "total_assets": 10000.0,
                        "total_liab": 8000.0,
                        "revenue_growth_ttm": 0.1234,
                        "roe": 5.0,  # 单季错误口径，必须被重算替换！
                    },
                    {
                        "ts_code": "000001.SZ",
                        "end_date": "20250331",
                        "ann_date": "20250419",
                        "f_ann_date": "20250419",
                        "public_date": "20250419",
                        "effective_date": "20250421",
                        "ttm_effective_date": "20250421",
                        "profit_dedt_ttm": 600.0,
                        "net_profit_ttm": 600.0,
                        "revenue_ttm": 1200.0,
                        "cfo_ttm": 750.0,
                        "equity": 4000.0,  # 与上年同期 2000 平均 = 3000 -> roe_ttm = 600/3000*100 = 20.0%
                        "total_assets": None,  # 缺失资产负债，应回退 fina_indicator.debt_to_assets=62.5
                        "total_liab": None,
                        "revenue_growth_ttm": -0.105,  # -> -10.5%
                        "roe": 2.8,
                    },
                ]
            ).write_parquet(old_dir / "financial" / "financial_events.parquet")
            pl.DataFrame(
                [
                    {
                        "ts_code": "000001.SZ",
                        "ann_date": "20250419",
                        "end_date": "20250331",
                        "debt_to_assets": 62.5,
                        "update_flag": "1",
                    }
                ]
            ).write_parquet(old_dir / "financial" / "raw" / "fina_indicator" / "2025.parquet")

            (old_dir / "stock_basic").mkdir(parents=True)
            pl.DataFrame(
                [
                    {"ts_code": "000001.SZ", "name": "平安银行", "industry": "银行", "list_date": "19910403", "delist_date": None, "list_status": "L"},
                    {"ts_code": "000004.SZ", "name": "国华退", "industry": "软件", "list_date": "19901201", "delist_date": "20260714", "list_status": "D"},
                ]
            ).write_parquet(old_dir / "stock_basic" / "stock_basic.parquet")
            (old_dir / "stock_st").mkdir(parents=True)
            pl.DataFrame(
                [
                    {"ts_code": "000004.SZ", "name": "国华网安", "start_date": "20140101", "end_date": None, "ann_date": "20140101", "change_reason": "其他", "is_st": False, "is_delisting_period": False, "is_risk_warning": False}
                ]
            ).write_parquet(old_dir / "stock_st" / "st_history.parquet")
            (old_dir / "industry").mkdir(parents=True)
            pl.DataFrame(
                [{"ts_code": "000001.SZ", "industry_code": "801780.SI", "industry_name": "银行", "in_date": "20140221", "out_date": None}]
            ).write_parquet(old_dir / "industry" / "sw_member.parquet")
            (old_dir / "calendar").mkdir(parents=True)
            pl.DataFrame(
                [{"exchange": "SSE", "cal_date": "20140102", "is_open": 1, "pretrade_date": "20131231"}]
            ).write_parquet(old_dir / "calendar" / "trade_cal.parquet")
            (old_dir / "index").mkdir(parents=True)
            pl.DataFrame(
                [
                    {
                        "ts_code": "000300.SH",
                        "trade_date": "20140102",
                        "open": 2320.0,
                        "high": 2330.0,
                        "low": 2310.0,
                        "close": 2322.0,
                        "pre_close": 2330.0,
                        "pct_chg": -0.34,
                        "vol": 1e9,
                        "amount": 1e10,
                    }
                ]
            ).write_parquet(old_dir / "index" / "index_daily.parquet")

            res1 = migrate_all_legacy_data(old_dir, settings, include_tushare_2026_supplement=False)
            res2 = migrate_all_legacy_data(old_dir, settings, include_tushare_2026_supplement=False)
            # 幂等：第二次运行不重复新增日线与指标行
            self.assertEqual(res2["daily_k"]["total_added"], 0)
            self.assertEqual(res2["daily_metrics"]["total_added"], 0)
            self.assertEqual(res1["daily_k"]["rows"], res2["daily_k"]["rows"])

            # 验证 2016-11-25 扶摇活跃股未被旧库 99.9 覆盖，且退市股 000004.SZ 成功补入
            dk16 = pl.read_parquet(priv_root / "data" / "history" / "daily_k" / "year=2016.parquet")
            p_01 = dk16.filter((pl.col("thscode") == "000001.SZ") & (pl.col("date_ms") == _ms(date(2016, 11, 25))))
            self.assertAlmostEqual(float(p_01["close_price"][0]), 9.55, places=6)
            self.assertEqual(dk16.filter(pl.col("thscode") == "000004.SZ").height, 1)

            # 验证 2025 daily_metrics 保留 4 位高精度 0.9377 且补入 000004.SZ
            dm25 = pl.read_parquet(aux_dm / "year=2025.parquet")
            to_01 = dm25.filter(pl.col("symbol") == "000001.SZ")["turnover_rate"][0]
            self.assertAlmostEqual(float(to_01), 0.9377, places=4)
            self.assertEqual(dm25.filter(pl.col("symbol") == "000004.SZ").height, 1)

            # 验证 delisted_adjustment_events 仅含退市股 000004.SZ，不含扶摇已有 000001.SZ
            del_adj = pl.read_parquet(priv_root / "data" / "history" / "delisted_adjustment_events.parquet")
            self.assertEqual(del_adj["thscode"].to_list(), ["000004.SZ"])

            # 验证财报三项口径校准
            fe_out = pl.read_parquet(priv_root / "data" / "history" / "aux" / "financial_events.parquet")
            r25 = fe_out.filter(pl.col("report_period") == "2025-03-31").to_dicts()[0]
            self.assertAlmostEqual(r25["roe_ttm"], 20.0, places=4)
            self.assertAlmostEqual(r25["revenue_yoy"], -10.5, places=4)
            self.assertAlmostEqual(r25["debt_to_assets"], 62.5, places=4)
            self.assertAlmostEqual(r25["earnings_cash_content_ttm"], 1.25, places=4)


class TestBufferedTopNRebalanceAndZeroCentParity(unittest.TestCase):
    def test_buffered_rebalance_keep_spillover_industry_cap_and_strategy_panel_parity(self) -> None:
        from backtest.engine import build_enriched_factor_panel, run_buffered_panel_backtest
        from core.models import CandidateItem, CheckEvidence, PlanResult
        from entry.workspace import execute_apply_confirm_sim
        from factors.preprocess import preprocess_cross_section
        from ledger.store import archive_plan
        from strategies.registry import StrategyRegistry, validate_strategy

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            # 构造 26 个交易日、12 只跨 3 个行业的股票，测试：
            # - 20 日连续换手均值（含 1 只停牌缺数）
            # - 3×MAD + 申万行业/市值 OLS 中性化 + Z-Score
            # - max_positions=4, buffer_size=6, max_per_industry=2
            # - 留存仍在 Top 6 的旧持仓、卖出跌出 Top 6 的持仓、优先从 1..4 补位、因单行业<=2顺延至 5..6 watch 补位
            days = _make_weekdays(date(2025, 1, 2), 26)
            syms = [f"6000{i:02d}.SH" for i in range(1, 13)]
            ind_by_sym = {
                syms[0]: ("801780.SI", "银行"),
                syms[1]: ("801780.SI", "银行"),
                syms[2]: ("801780.SI", "银行"),
                syms[3]: ("801780.SI", "银行"),
                syms[4]: ("801080.SI", "电子"),
                syms[5]: ("801080.SI", "电子"),
                syms[6]: ("801080.SI", "电子"),
                syms[7]: ("801080.SI", "电子"),
                syms[8]: ("801120.SI", "食品饮料"),
                syms[9]: ("801120.SI", "食品饮料"),
                syms[10]: ("801120.SI", "食品饮料"),
                syms[11]: ("801120.SI", "食品饮料"),
            }

            daily_rows = []
            dm_rows = []
            for di, d in enumerate(days):
                td = d.isoformat()
                for si, s in enumerate(syms):
                    px = round(10.0 + si * 0.5 + di * 0.02, 2)
                    daily_rows.append(
                        {
                            "thscode": s,
                            "date_ms": _ms(d),
                            "open_price": px,
                            "high_price": round(px * 1.01, 2),
                            "low_price": round(px * 0.99, 2),
                            "close_price": px,
                            "volume": 500_000.0,
                            "turnover": 500_000.0 * px,
                        }
                    )
                    # 第 22 日后故意反转换手率分布，制造持仓跌出缓冲区与跨行业顺延
                    if di < 22:
                        to_v = 1.0 + si * 0.4
                    else:
                        to_v = 6.0 - si * 0.4
                    dm_rows.append(
                        {
                            "symbol": s,
                            "trade_date": td,
                            "turnover_rate": round(max(0.2, to_v), 4),
                            "volume_ratio": 1.0,
                            "pe_ttm": 10.0,
                            "pb": 1.5,
                            "total_mv": float((si + 1) * 1e10),
                            "float_mv": float((si + 1) * 8e9),
                            "total_share": 1e9,
                            "float_share": 8e8,
                        }
                    )
            _write_synthetic_history(settings.root, daily_rows)

            aux_dir = settings.path("data") / "history" / "aux"
            (aux_dir / "daily_metrics").mkdir(parents=True, exist_ok=True)
            pl.DataFrame(dm_rows).write_parquet(aux_dir / "daily_metrics" / "year=2025.parquet")
            pl.DataFrame(
                [
                    {
                        "symbol": s,
                        "name": f"标的{i}",
                        "industry": ind_by_sym[s][1],
                        "list_date": "2010-01-01",
                        "delist_date": None,
                        "list_status": "L",
                    }
                    for i, s in enumerate(syms)
                ]
            ).write_parquet(aux_dir / "stock_list_full.parquet")
            pl.DataFrame(
                [
                    {
                        "symbol": s,
                        "name": f"标的{i}",
                        "start_date": "2010-01-01",
                        "end_date": None,
                        "ann_date": "2010-01-01",
                        "change_reason": "其他",
                        "is_st": False,
                        "is_delisting_period": False,
                        "is_risk_warning": False,
                    }
                    for i, s in enumerate(syms)
                ]
            ).write_parquet(aux_dir / "stock_st.parquet")
            pl.DataFrame(
                [
                    {
                        "symbol": s,
                        "industry_code": ind_by_sym[s][0],
                        "industry_name": ind_by_sym[s][1],
                        "in_date": "2021-07-30",
                        "out_date": None,
                    }
                    for s in syms
                ]
            ).write_parquet(aux_dir / "sw_industry.parquet")
            pl.DataFrame(
                [
                    {
                        "symbol": s,
                        "report_period": "2024-09-30",
                        "ann_date": "2024-10-30",
                        "public_date": "2024-10-30",
                        "effective_date": "2024-10-31",
                        "ttm_effective_date": "2024-10-31",
                        "deducted_profit_ttm": float((13 - i) * 5e8),
                        "net_profit_attr_p_ttm": float((13 - i) * 5e8),
                        "revenue_ttm": 1e10,
                        "ocf_ttm": float((13 - i) * 6e8),
                        "equity_attr_p": 5e9,
                        "roe_ttm": 15.0,
                        "revenue_yoy": 10.0,
                        "debt_to_assets": 40.0,
                        "earnings_cash_content_ttm": 1.2,
                    }
                    for i, s in enumerate(syms)
                ]
            ).write_parquet(aux_dir / "financial_events.parquet")
            pl.DataFrame({"trade_date": [d.isoformat() for d in days], "is_open": [1] * len(days)}).write_parquet(
                aux_dir / "trade_cal.parquet"
            )

            # 定义同口径 buffered_top_n 策略用于 strategy_reuse 与 panel_buffered 0 分对账
            def screen_post_close(ctx, params):
                ep_map = ctx.factor_map("deducted_ep_ttm")
                to_map = ctx.factor_map("turnover_mean_20d")
                sw_map = ctx.sw_industry_map()
                raw_ep = {}
                raw_neg_to = {}
                tmvs = {}
                for sym in syms:
                    f_ep = ep_map.get(sym)
                    f_to = to_map.get(sym)
                    dm = ctx.metrics(sym)
                    if f_ep and f_ep.value is not None and f_to and f_to.value is not None and dm and dm.get("total_mv"):
                        raw_ep[sym] = f_ep.value
                        raw_neg_to[sym] = -f_to.value
                        tmvs[sym] = float(dm["total_mv"])
                z_ep = preprocess_cross_section(raw_ep, industries=sw_map, total_mv=tmvs)
                z_to = preprocess_cross_section(raw_neg_to, industries=sw_map, total_mv=tmvs)
                common = set(z_ep) & set(z_to)
                ranked = sorted(
                    [(round(0.5 * z_ep[s] + 0.5 * z_to[s], 8), s) for s in common],
                    key=lambda x: (-x[0], x[1]),
                )
                buf_n = int(params["buffer_size"])
                top_n = int(params["max_positions"])
                cands = []
                for rk, (sc, s) in enumerate(ranked[:buf_n], start=1):
                    cands.append(
                        CandidateItem(
                            symbol=s,
                            name=ctx.stock_name(s),
                            action="consider" if rk <= top_n else "watch",
                            score=sc,
                            summary=f"排名#{rk}",
                            checks=(CheckEvidence("综合得分", "passed", sc, f"Top {buf_n}", "", "达标"),),
                            target_weight_pct=float(params["single_weight_pct"]),
                            rank=rk,
                            industry=sw_map.get(s),
                        )
                    )
                return PlanResult(
                    strategy_id=ctx.strategy_id,
                    strategy_name="buf_parity_test",
                    strategy_version=ctx.strategy_version,
                    strategy_sha256=None,
                    stage="draft",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2025, 2, 1, 15, 0, tzinfo=SHANGHAI),
                    params=dict(params),
                    universe_count=len(syms),
                    candidates=cands,
                    rejected_summary=[],
                    data_sources=ctx.data_sources(),
                    rebalance_mode="buffered_top_n",
                    max_positions=top_n,
                    buffer_size=buf_n,
                    max_per_industry=int(params["max_per_industry"]),
                )

            def confirm_before_trade(ctx, draft_plan, params):
                return PlanResult(
                    strategy_id=ctx.strategy_id,
                    strategy_name="buf_parity_test",
                    strategy_version=ctx.strategy_version,
                    strategy_sha256=None,
                    stage="confirm",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2025, 2, 1, 14, 50, tzinfo=SHANGHAI),
                    params=dict(params),
                    universe_count=len(draft_plan.candidates),
                    candidates=list(draft_plan.candidates),
                    rejected_summary=[],
                    data_sources=ctx.data_sources(),
                    source_draft_date=draft_plan.as_of_date,
                    rebalance_mode="buffered_top_n",
                    max_positions=int(params["max_positions"]),
                    buffer_size=int(params["buffer_size"]),
                    max_per_industry=int(params["max_per_industry"]),
                )

            meta = {
                "id": "buf_parity_test",
                "name": "缓冲区调仓对账测试",
                "version": "1.0.0",
                "visibility": "public",
                "rebalance_mode": "buffered_top_n",
                "schedule": {"draft": "post_close", "confirm": "pre_close_1450"},
                "factors": ("deducted_ep_ttm", "turnover_mean_20d"),
                "datasets": ("stock_list", "daily_bars", "daily_metrics", "financial_ttm", "sw_industry", "realtime_quote"),
                "uses_ai_evidence": False,
                "params": {
                    "max_positions": 4,
                    "buffer_size": 6,
                    "max_per_industry": 2,
                    "single_weight_pct": 20.0,
                },
                "description": "测试 strategy_reuse 与 panel_buffered 0 分对账",
            }
            s_reg = StrategyRegistry()
            s_reg.register(
                validate_strategy(
                    meta,
                    screen_post_close=screen_post_close,
                    confirm_before_trade=confirm_before_trade,
                )
            )

            panel = load_history_panel(
                settings,
                start_date=days[19].isoformat(),
                end_date=days[-1].isoformat(),
                warmup_calendar_days=60,
                load_aux=("daily_metrics", "financial_ttm"),
            )

            res_reuse = run_strategy_backtest(
                settings,
                "buf_parity_test",
                start_date=days[19].isoformat(),
                end_date=days[-1].isoformat(),
                initial_cash_cents=10_000_000,
                execution_price_mode="close",
                rebalance_every_n_days=2,
                strategy_registry=s_reg,
                panel=panel,
            )
            enriched = build_enriched_factor_panel(panel)
            res_panel = run_buffered_panel_backtest(
                settings,
                panel=panel,
                enriched_panel_df=enriched,
                start_date=days[19].isoformat(),
                end_date=days[-1].isoformat(),
                initial_cash_cents=10_000_000,
                execution_price_mode="close",
                rebalance_every_n_days=2,
                params={
                    "max_positions": 4,
                    "buffer_size": 6,
                    "max_per_industry": 2,
                    "single_weight_pct": 20.0,
                },
            )

            self.assertGreater(res_reuse.metrics.filled_orders_count, 0)
            # 1) 逐日现金/市值/权益 0 分完全一致！
            self.assertEqual(
                [(p.trading_day, p.cash_cents, p.market_value_cents, p.equity_cents, p.positions_count) for p in res_reuse.nav_series],
                [(p.trading_day, p.cash_cents, p.market_value_cents, p.equity_cents, p.positions_count) for p in res_panel.nav_series],
            )
            # 2) 逐笔成交代码、方向、股数与净现金流 0 分完全一致！
            self.assertEqual(
                [(t.trading_day, t.symbol, t.side, t.filled_shares, t.net_cash_delta_cents) for t in res_reuse.trades],
                [(t.trading_day, t.symbol, t.side, t.filled_shares, t.net_cash_delta_cents) for t in res_panel.trades],
            )

            # 3) 验证实盘前向模拟链路（entry/workspace.py）执行同样缓冲区留存、单行业上限与 11-30 watch 顺延补位
            p_day1 = PlanResult(
                strategy_id="buf_parity_test",
                strategy_name="buf_parity_test",
                strategy_version="1.0.0",
                strategy_sha256=None,
                stage="confirm",
                as_of_date="2025-02-10",
                generated_at=datetime(2025, 2, 10, 14, 50, tzinfo=SHANGHAI),
                params=meta["params"],
                universe_count=6,
                candidates=[
                    # 前 4 名中有 3 只银行（触发单行业 <= 2 上限），第 4 名 600005.SH 电子，第 5 名 watch 600009.SH 食品饮料应顺延补位！
                    CandidateItem("600001.SH", "A1", "consider", 3.0, "r1", (), target_weight_pct=20.0, rank=1, industry="银行"),
                    CandidateItem("600002.SH", "A2", "consider", 2.9, "r2", (), target_weight_pct=20.0, rank=2, industry="银行"),
                    CandidateItem("600003.SH", "A3", "consider", 2.8, "r3", (), target_weight_pct=20.0, rank=3, industry="银行"),
                    CandidateItem("600005.SH", "E1", "consider", 2.7, "r4", (), target_weight_pct=20.0, rank=4, industry="电子"),
                    CandidateItem("600009.SH", "F1", "watch", 2.6, "r5", (), target_weight_pct=20.0, rank=5, industry="食品饮料"),
                    CandidateItem("600006.SH", "E2", "watch", 2.5, "r6", (), target_weight_pct=20.0, rank=6, industry="电子"),
                ],
                rejected_summary=[],
                data_sources={},
                rebalance_mode="buffered_top_n",
                max_positions=4,
                buffer_size=6,
                max_per_industry=2,
            )
            r1 = archive_plan(settings, p_day1)

            def mock_rt_fetch(dataset, _st, **kw):
                if dataset == "realtime_quote":
                    return DataResult(
                        dataset="realtime_quote",
                        source="mock",
                        endpoint="rt",
                        requested_at=datetime(2025, 2, 10, 14, 50, tzinfo=SHANGHAI),
                        records=[
                            {"symbol": s, "last": 10.0, "prev_close": 10.0, "limit_up": 11.0, "limit_down": 9.0}
                            for s in kw.get("symbols", [])
                        ],
                    )
                return DataResult(dataset=dataset, source="mock", endpoint="mock", requested_at=datetime(2025, 2, 10, 14, 50, tzinfo=SHANGHAI), records=[])

            sim1 = execute_apply_confirm_sim(settings, r1.run_id, strategy_registry=s_reg, fetcher=mock_rt_fetch)
            bought_1 = [e["symbol"] for e in sim1["events"] if e["event_type"] == "order_filled" and e["side"] == "buy"]
            # 600003.SH 被银行单行业上限 2 拦截，第 5 名 watch 600009.SH 顺延补位，总计 4 只！
            self.assertEqual(bought_1, ["600001.SH", "600002.SH", "600005.SH", "600009.SH"])

            # 次日：600001.SH 仍在缓冲池第 6 名（保留不卖！），600002.SH 跌出缓冲池（卖出！），新第 1 名 600006.SH 补位
            p_day2 = PlanResult(
                strategy_id="buf_parity_test",
                strategy_name="buf_parity_test",
                strategy_version="1.0.0",
                strategy_sha256=None,
                stage="confirm",
                as_of_date="2025-02-11",
                generated_at=datetime(2025, 2, 11, 14, 50, tzinfo=SHANGHAI),
                params=meta["params"],
                universe_count=6,
                candidates=[
                    CandidateItem("600006.SH", "E2", "consider", 3.1, "r1", (), target_weight_pct=20.0, rank=1, industry="电子"),
                    CandidateItem("600005.SH", "E1", "consider", 2.9, "r2", (), target_weight_pct=20.0, rank=2, industry="电子"),
                    CandidateItem("600009.SH", "F1", "consider", 2.8, "r3", (), target_weight_pct=20.0, rank=3, industry="食品饮料"),
                    CandidateItem("600010.SH", "F2", "consider", 2.7, "r4", (), target_weight_pct=20.0, rank=4, industry="食品饮料"),
                    CandidateItem("600001.SH", "A1", "watch", 2.5, "r5", (), target_weight_pct=20.0, rank=5, industry="银行"),
                    CandidateItem("600011.SH", "F3", "watch", 2.4, "r6", (), target_weight_pct=20.0, rank=6, industry="食品饮料"),
                ],
                rejected_summary=[],
                data_sources={},
                rebalance_mode="buffered_top_n",
                max_positions=4,
                buffer_size=6,
                max_per_industry=2,
            )
            r2 = archive_plan(settings, p_day2)
            sim2 = execute_apply_confirm_sim(settings, r2.run_id, strategy_registry=s_reg, fetcher=mock_rt_fetch)
            sold_2 = [e["symbol"] for e in sim2["events"] if e["event_type"] == "order_filled" and e["side"] == "sell"]
            bought_2 = [e["symbol"] for e in sim2["events"] if e["event_type"] == "order_filled" and e["side"] == "buy"]
            self.assertEqual(sold_2, ["600002.SH"])
            self.assertEqual(bought_2, ["600006.SH"])


class TestBenchmarkComparison(unittest.TestCase):
    def test_compute_benchmark_comparisons_and_missing_honesty(self) -> None:
        nav = [
            BacktestNavPoint("2026-01-05", 1_000_000, 0, 1_000_000, 0, 0, 0.0, 0),
            BacktestNavPoint("2026-01-06", 1_100_000, 0, 1_100_000, 100_000, 0, 10.0, 0),
            BacktestNavPoint("2026-01-07", 1_150_000, 0, 1_150_000, 150_000, 0, 15.0, 0),
        ]
        strat_m = compute_backtest_metrics(1_000_000, nav, [])
        bars_map = {
            "000300.SH": [
                {"trade_date": "2026-01-02", "close": 4000.0},
                {"trade_date": "2026-01-05", "close": 4200.0},
                {"trade_date": "2026-01-06", "close": 3990.0},
                {"trade_date": "2026-01-07", "close": 4400.0},
            ],
            "000688.SH": [
                {"trade_date": "2026-01-06", "close": 1000.0},
                {"trade_date": "2026-01-07", "close": 1020.0},
            ],
        }
        res = compute_benchmark_comparisons(
            ["2026-01-05", "2026-01-06", "2026-01-07"],
            strat_m,
            bars_map,
            benchmarks=(("000300.SH", "沪深300"), ("000852.SH", "中证1000"), ("000688.SH", "科创50")),
        )
        self.assertEqual(len(res), 3)
        hs300, zz1000, kc50 = res
        self.assertIsNone(hs300.missing_reason)
        self.assertEqual(hs300.base_close, 4000.0)
        self.assertEqual(hs300.end_close, 4400.0)
        self.assertEqual(hs300.total_return_pct, 10.0)
        self.assertEqual(hs300.max_drawdown_pct, 5.0)
        self.assertEqual(hs300.excess_return_pct, 5.0)
        self.assertIsNotNone(hs300.sharpe_ratio)

        self.assertIsNotNone(zz1000.missing_reason)
        self.assertIsNone(zz1000.total_return_pct)
        self.assertIsNone(zz1000.excess_return_pct)

        self.assertIsNotNone(kc50.missing_reason)
        self.assertIn("未覆盖回测起始日", kc50.missing_reason or "")
        self.assertIsNone(kc50.total_return_pct)

    def test_engine_attaches_benchmarks_and_legacy_roundtrip(self) -> None:
        days = _make_weekdays(date(2026, 1, 5), 5)
        daily_rows = [
            {
                "thscode": "600000.SH",
                "date_ms": _ms(d),
                "open_price": 10.0 + i * 0.2,
                "high_price": 10.5 + i * 0.2,
                "low_price": 9.8 + i * 0.2,
                "close_price": 10.2 + i * 0.2,
                "volume": 100_000.0,
                "turnover": 1_000_000.0,
            }
            for i, d in enumerate(days)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_synthetic_history(settings.root, daily_rows, last_good_names={"600000.SH": "浦发银行"})
            bb_dir = settings.root / "data" / "history" / "aux" / "board_index_bars"
            bb_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "board_code": code,
                        "trade_date": d.isoformat(),
                        "open": base + i * 10.0,
                        "close": base + (i + 1) * 10.0,
                        "prev_close": base + i * 10.0,
                    }
                    for code, base in (
                        ("000300.SH", 4000.0),
                        ("000852.SH", 5000.0),
                        ("000688.SH", 1000.0),
                        ("H00300.CSI", 6000.0),
                        ("H00852.CSI", 7500.0),
                    )
                    for i, d in enumerate(days)
                ]
            ).write_parquet(bb_dir / "year=2026.parquet")

            res = run_panel_backtest(
                settings,
                start_date=days[1].isoformat(),
                end_date=days[-1].isoformat(),
                orders=[],
                strategy_id="bench_smoke",
                save=True,
            )
            self.assertEqual(
                [b.board_code for b in res.benchmarks],
                ["000300.SH", "000852.SH", "000688.SH", "H00300.CSI", "H00852.CSI"],
            )
            self.assertTrue(all(b.missing_reason is None for b in res.benchmarks))
            self.assertLess(res.benchmarks[0].excess_return_pct or 0.0, 0.0)

            loaded = load_backtest_result(settings, res.backtest_id)
            self.assertEqual(loaded.benchmarks, res.benchmarks)
            listed = list_backtest_results(settings)
            self.assertEqual(len(listed[0]["benchmarks"]), 5)

            # 旧归档缺 benchmarks 字段向后兼容
            raw_dict = res.to_dict()
            raw_dict.pop("benchmarks", None)
            legacy_res = BacktestResult.from_dict(raw_dict)
            self.assertEqual(legacy_res.benchmarks, [])

    def test_precomputed_daily_factors_and_readonly_views_exact_parity(self) -> None:
        from backtest.engine import _build_daily_factor_float_cache, _wrap_day_precomputed_factors
        from factors import compute_factors, discover_factors

        days = _make_weekdays(date(2026, 1, 5), 75)
        daily_rows: list[dict] = []
        for sym, base, skip_idx in (("600000.SH", 10.0, 62), ("000001.SZ", 15.0, -1)):
            for i, d in enumerate(days):
                if i == skip_idx:
                    # 插入停牌/缺数交易日验证两套路径停牌与缺数语义一致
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
                    continue
                px = base * (1.0 + 0.008 * i + (0.02 if i % 3 == 0 else -0.01))
                daily_rows.append(
                    {
                        "thscode": sym,
                        "date_ms": _ms(d),
                        "open_price": round(px * 0.995, 2),
                        "high_price": round(px * 1.02, 2),
                        "low_price": round(px * 0.985, 2),
                        "close_price": round(px, 2),
                        "volume": 100_000.0 + i * 1500.0,
                        "turnover": 1_000_000.0 + i * 25_000.0,
                    }
                )
        adj_rows = [
            {
                "thscode": "600000.SH",
                "ex_date_ms": _ms(days[40]),
                "dividend_per_share": 0.5,
                "per_share_bonus": 0.2,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            }
        ]
        fids = (
            "ret_5d",
            "ret_20d",
            "amount_mean_20d",
            "ma10_bias",
            "ma20_bias",
            "ma60_bias",
            "volatility_20d",
            "pullback_high_10d",
            "volume_ratio_5d",
        )
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_synthetic_history(
                settings.root,
                daily_rows,
                adj_rows,
                last_good_names={"600000.SH": "浦发银行", "000001.SZ": "平安银行"},
            )
            panel = load_history_panel(
                settings,
                start_date=days[60].isoformat(),
                end_date=days[-1].isoformat(),
                warmup_calendar_days=140,
            )
            fetcher = PITMemoryFetcher(panel, execution_price_mode="close", strict_future_error=True)
            f_reg = discover_factors(settings)
            total_warmup = f_reg.warmup_days(fids)
            test_days = [d.isoformat() for d in days[60:]]
            pre_floats = _build_daily_factor_float_cache(fetcher, test_days, fids, total_warmup)

            for td in test_days:
                fetcher.set_clock(td, "draft")
                fetcher.readonly_backtest_views = False
                res_slow = compute_factors(fids, ["600000.SH", "000001.SZ", "600999.SH"], td, registry=f_reg, fetcher=fetcher)
                fetcher.readonly_backtest_views = True
                pre_wrapped = _wrap_day_precomputed_factors(td, pre_floats.get(td))
                res_fast = compute_factors(
                    fids,
                    ["600000.SH", "000001.SZ", "600999.SH"],
                    td,
                    registry=f_reg,
                    fetcher=fetcher,
                    precomputed_factors=pre_wrapped,
                )
                for fid in fids:
                    for sym in ("600000.SH", "000001.SZ", "600999.SH"):
                        v_s = res_slow.values[fid][sym].value
                        v_f = res_fast.values[fid][sym].value
                        if v_s is None or v_f is None:
                            self.assertIsNone(v_s, msg=f"{td} {fid} {sym}")
                            self.assertIsNone(v_f, msg=f"{td} {fid} {sym}")
                        else:
                            self.assertAlmostEqual(v_s, v_f, places=12, msg=f"{td} {fid} {sym}")


if __name__ == "__main__":
    unittest.main()
