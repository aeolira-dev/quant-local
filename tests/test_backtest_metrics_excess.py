"""BenchmarkComparison 超额风险归因指标、首日锚定修复与引擎接线单元测试。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from backtest import (
    BacktestNavPoint,
    BacktestResult,
    BenchmarkComparison,
    compute_backtest_metrics,
    compute_benchmark_comparisons,
    load_backtest_result,
    list_backtest_results,
    run_buffered_panel_backtest,
    run_panel_backtest,
    run_strategy_backtest,
)
from backtest.metrics import (
    PRICE_INDEX_RETURN_BASIS_NOTE,
    TOTAL_RETURN_INDEX_RETURN_BASIS_NOTE,
    TRADING_DAYS_PER_YEAR,
)
from core.config import Settings, load_settings
from core.market import SHANGHAI
from entry.cli import _print_backtest_summary
from entry.workspace import init_workspace


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _weekdays(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _build_engine_workspace(ws: Path, *, n_days: int = 45) -> tuple[Settings, list[date]]:
    """构造含日线、辅助表与基准指数日线的合成测试工作区。"""
    init_workspace(ws)
    settings = load_settings(ws)
    days = _weekdays(date(2025, 1, 2), n_days)

    symbols = [
        ("600001.SH", "浦发样例", "801780.SI", "银行", 10.0, 0.009),
        ("600002.SH", "招商样例", "801780.SI", "银行", 12.0, 0.007),
        ("000001.SZ", "平安样例", "801080.SI", "电子", 15.0, 0.011),
        ("000002.SZ", "万科样例", "801080.SI", "电子", 8.0, 0.006),
        ("600005.SH", "医药样例", "801150.SI", "医药生物", 20.0, 0.008),
        ("600006.SH", "消费样例", "801150.SI", "医药生物", 18.0, 0.005),
    ]

    daily_rows: list[dict] = []
    dm_rows: list[dict] = []
    for sym_idx, (sym, _name, _ind_code, _ind, base_px, drift) in enumerate(symbols):
        for i, d in enumerate(days):
            osc = 1.0 + 0.012 * math.sin((i + sym_idx) * 0.7)
            px = round(base_px * (1.0 + drift * i) * osc, 2)
            daily_rows.append(
                {
                    "thscode": sym,
                    "date_ms": _ms(d),
                    "open_price": round(px * 0.997, 2),
                    "high_price": round(px * 1.018, 2),
                    "low_price": round(px * 0.988, 2),
                    "close_price": px,
                    "volume": 20_000_000.0,
                    "turnover": 260_000_000.0,
                }
            )
            dm_rows.append(
                {
                    "symbol": sym,
                    "trade_date": d.isoformat(),
                    "turnover_rate": 0.9 + sym_idx * 0.3 + (i % 3) * 0.05,
                    "volume_ratio": 1.0,
                    "pe_ttm": 10.0 + sym_idx,
                    "pb": 1.5,
                    "total_mv": float((sym_idx + 1) * 1.2e10),
                    "float_mv": float((sym_idx + 1) * 1.0e10),
                }
            )

    hist_dir = ws / "data" / "history"
    daily_dir = hist_dir / "daily_k"
    daily_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(daily_rows).sort(["thscode", "date_ms"]).write_parquet(daily_dir / "year=2025.parquet")

    adj_schema = {
        "thscode": pl.String,
        "ex_date_ms": pl.Int64,
        "dividend_per_share": pl.Float64,
        "per_share_bonus": pl.Float64,
        "allotment_ratio": pl.Float64,
        "allotment_price": pl.Float64,
    }
    pl.DataFrame([], schema=adj_schema).write_parquet(hist_dir / "adjustment_events.parquet")

    lg_dir = ws / "data" / "last_good"
    lg_dir.mkdir(parents=True, exist_ok=True)
    (lg_dir / "market_snapshot.json").write_text(
        json.dumps(
            {"records": [{"symbol": s, "name": n} for s, n, *_ in symbols]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    aux_root = hist_dir / "aux"
    aux_root.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [
            {
                "symbol": s,
                "name": n,
                "industry": ind,
                "list_date": "2015-01-01",
                "delist_date": None,
                "list_status": "L",
            }
            for s, n, _ic, ind, *_ in symbols
        ]
    ).write_parquet(aux_root / "stock_list_full.parquet")
    pl.DataFrame(
        [
            {
                "symbol": s,
                "name": n,
                "start_date": "2015-01-01",
                "end_date": None,
                "ann_date": "2015-01-01",
                "change_reason": "其他",
                "is_st": False,
                "is_delisting_period": False,
                "is_risk_warning": False,
            }
            for s, n, *_ in symbols
        ]
    ).write_parquet(aux_root / "stock_st.parquet")
    pl.DataFrame([{"trade_date": d.isoformat(), "is_open": 1} for d in days]).write_parquet(
        aux_root / "trade_cal.parquet"
    )

    dm_dir = aux_root / "daily_metrics"
    dm_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(dm_rows).write_parquet(dm_dir / "year=2025.parquet")

    pl.DataFrame(
        [
            {
                "symbol": s,
                "report_period": "2024-09-30",
                "ann_date": "2024-10-30",
                "public_date": "2024-10-30",
                "effective_date": "2024-10-31",
                "ttm_effective_date": "2024-10-31",
                "deducted_profit_ttm": float((10 - idx) * 6e8),
                "net_profit_attr_p_ttm": float((10 - idx) * 6.5e8),
                "revenue_ttm": 30_000_000_000.0,
                "ocf_ttm": float((10 - idx) * 7e8),
                "roe_ttm": 15.0 + idx,
                "earnings_cash_content_ttm": 1.1,
                "revenue_growth_ttm": 12.0,
                "debt_to_assets": 40.0,
            }
            for idx, (s, *_) in enumerate(symbols)
        ]
    ).write_parquet(aux_root / "financial_events.parquet")

    pl.DataFrame(
        [
            {
                "symbol": s,
                "industry_code": ind_code,
                "industry_name": ind,
                "in_date": "2021-07-30",
                "out_date": None,
            }
            for s, _n, ind_code, ind, *_ in symbols
        ]
    ).write_parquet(aux_root / "sw_industry.parquet")

    # 基准指数日线（带真实波动，确保 TE > 0 且 IR 可计算）
    bb_dir = aux_root / "board_index_bars"
    bb_dir.mkdir(parents=True, exist_ok=True)
    bench_rows: list[dict] = []
    for code, base in (
        ("000300.SH", 4000.0),
        ("000852.SH", 5500.0),
        ("000688.SH", 1000.0),
        ("H00300.CSI", 6000.0),
        ("H00852.CSI", 7500.0),
    ):
        prev_c = base
        for i, d in enumerate(days):
            daily_chg = 0.002 + 0.015 * math.sin(i * 0.9) - 0.008 * math.cos(i * 0.4)
            close_v = round(prev_c * (1.0 + daily_chg), 4)
            bench_rows.append(
                {
                    "board_code": code,
                    "trade_date": d.isoformat(),
                    "open": round(prev_c * 1.001, 4),
                    "close": close_v,
                    "prev_close": prev_c,
                }
            )
            prev_c = close_v
    pl.DataFrame(bench_rows).write_parquet(bb_dir / "year=2025.parquet")

    return settings, days


class TestBenchmarkExcessMetrics(unittest.TestCase):
    def test_hand_calculated_excess_metrics_exact(self) -> None:
        days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
        initial_cash = 1_000_000
        # 策略日收益率依次为 +5%, +10%, 0%, -10%, +5%
        equities = [1_050_000, 1_155_000, 1_155_000, 1_039_500, 1_091_475]
        nav = [
            BacktestNavPoint(
                trading_day=d,
                cash_cents=eq,
                market_value_cents=0,
                equity_cents=eq,
                realized_pnl_cents=eq - initial_cash,
                unrealized_pnl_cents=0,
                total_return_pct=(eq / initial_cash - 1.0) * 100.0,
            )
            for d, eq in zip(days, equities)
        ]
        strat_m = compute_backtest_metrics(initial_cash, nav, [])

        # 基准日收益率依次为 +2%, +2%, +5%, 0%, +2%
        bars_map = {
            "000300.SH": [
                {"trade_date": "2026-01-02", "close": 1000.0},
                {"trade_date": "2026-01-05", "close": 1020.0},
                {"trade_date": "2026-01-06", "close": 1040.4},
                {"trade_date": "2026-01-07", "close": 1092.42},
                {"trade_date": "2026-01-08", "close": 1092.42},
                {"trade_date": "2026-01-09", "close": 1114.2684},
            ]
        }

        res = compute_benchmark_comparisons(
            days,
            strat_m,
            bars_map,
            benchmarks=(("000300.SH", "沪深300"),),
            nav_series=nav,
        )
        self.assertEqual(len(res), 1)
        b = res[0]

        # 超额日收益 r_ex = [+0.03, +0.08, -0.05, -0.10, +0.03]
        # mean = -0.002, sample var = 0.02068 / 4 = 0.00517
        expected_std = math.sqrt(0.00517)
        expected_te = round(expected_std * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0, 4)
        expected_ir = round((-0.002 / expected_std) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)

        self.assertIsNone(b.missing_reason)
        self.assertEqual(b.aligned_days, 5)
        self.assertEqual(b.tracking_error_pct, expected_te)
        self.assertEqual(b.information_ratio, expected_ir)
        # 超额净值峰值在 2026-01-06 (1.1124)，谷值在 2026-01-08 (1.1124 * 0.95 * 0.90) -> 回撤 14.5%
        self.assertEqual(b.excess_max_drawdown_pct, 14.5)
        self.assertEqual(b.excess_max_drawdown_start, "2026-01-06")
        self.assertEqual(b.excess_max_drawdown_end, "2026-01-08")
        # 5 天中有 3 天 r_ex > 0 -> 60.0%
        self.assertEqual(b.excess_win_rate_pct, 60.0)
        self.assertTrue(b.is_price_index)
        self.assertEqual(b.return_basis_note, PRICE_INDEX_RETURN_BASIS_NOTE)

    def test_excess_edge_cases_no_nav_zero_te_single_day_and_wealth_floor(self) -> None:
        days = ["2026-01-05", "2026-01-06", "2026-01-07"]
        initial_cash = 1_000_000
        nav = [
            BacktestNavPoint("2026-01-05", 1_020_000, 0, 1_020_000, 0, 0, 2.0),
            BacktestNavPoint("2026-01-06", 1_040_400, 0, 1_040_400, 0, 0, 4.04),
            BacktestNavPoint("2026-01-07", 1_061_208, 0, 1_061_208, 0, 0, 6.1208),
        ]
        strat_m = compute_backtest_metrics(initial_cash, nav, [])
        bars_map = {
            "000300.SH": [
                {"trade_date": "2026-01-02", "close": 1000.0},
                {"trade_date": "2026-01-05", "close": 1020.0},
                {"trade_date": "2026-01-06", "close": 1040.4},
                {"trade_date": "2026-01-07", "close": 1061.208},
            ]
        }

        # 1) 旧调用方未传 nav_series -> 保持向后兼容，超额风险指标严格为 None
        legacy_out = compute_benchmark_comparisons(
            days,
            strat_m,
            bars_map,
            benchmarks=(("000300.SH", "沪深300"),),
        )[0]
        self.assertEqual(legacy_out.aligned_days, 0)
        self.assertIsNone(legacy_out.tracking_error_pct)
        self.assertIsNone(legacy_out.information_ratio)
        self.assertIsNone(legacy_out.excess_max_drawdown_pct)
        self.assertIsNone(legacy_out.excess_max_drawdown_start)
        self.assertIsNone(legacy_out.excess_max_drawdown_end)
        self.assertIsNone(legacy_out.excess_win_rate_pct)

        # 2) 与基准完全贴合（std == 0）-> TE=0.0, IR=None, 超额回撤=0.0, start/end=None
        zero_te_out = compute_benchmark_comparisons(
            days,
            strat_m,
            bars_map,
            benchmarks=(("000300.SH", "沪深300"),),
            nav_series=nav,
        )[0]
        self.assertEqual(zero_te_out.aligned_days, 3)
        self.assertEqual(zero_te_out.tracking_error_pct, 0.0)
        self.assertIsNone(zero_te_out.information_ratio)
        self.assertEqual(zero_te_out.excess_max_drawdown_pct, 0.0)
        self.assertIsNone(zero_te_out.excess_max_drawdown_start)
        self.assertIsNone(zero_te_out.excess_max_drawdown_end)
        self.assertEqual(zero_te_out.excess_win_rate_pct, 0.0)

        # 3) 仅 1 天对齐 -> TE/IR 为 None，胜率与回撤可算
        one_day_out = compute_benchmark_comparisons(
            days,
            strat_m,
            bars_map,
            benchmarks=(("000300.SH", "沪深300"),),
            nav_series=[BacktestNavPoint("2026-01-05", 1_050_000, 0, 1_050_000, 0, 0, 5.0)],
            initial_cash_cents=initial_cash,
        )[0]
        self.assertEqual(one_day_out.aligned_days, 1)
        self.assertIsNone(one_day_out.tracking_error_pct)
        self.assertIsNone(one_day_out.information_ratio)
        self.assertEqual(one_day_out.excess_win_rate_pct, 100.0)
        self.assertEqual(one_day_out.excess_max_drawdown_pct, 0.0)

        # 4) 极端负超额（r_ex <= -1.0）-> 超额净值下限锁在 0.0，回撤 100.0%，次日不反弹复活
        crash_nav = [
            BacktestNavPoint("2026-01-05", 400_000, 0, 400_000, 0, 0, -60.0),
            BacktestNavPoint("2026-01-06", 600_000, 0, 600_000, 0, 0, -40.0),
        ]
        crash_m = compute_backtest_metrics(initial_cash, crash_nav, [])
        crash_bars = {
            "000300.SH": [
                {"trade_date": "2026-01-02", "close": 100.0},
                {"trade_date": "2026-01-05", "close": 160.0},  # r_bench = +0.60, r_strat = -0.60 -> r_ex = -1.20
                {"trade_date": "2026-01-06", "close": 160.0},  # r_bench = 0.0, r_strat = +0.50 -> r_ex = +0.50
            ]
        }
        crash_out = compute_benchmark_comparisons(
            ["2026-01-05", "2026-01-06"],
            crash_m,
            crash_bars,
            benchmarks=(("000300.SH", "沪深300"),),
            nav_series=crash_nav,
        )[0]
        self.assertEqual(crash_out.aligned_days, 2)
        self.assertEqual(crash_out.excess_max_drawdown_pct, 100.0)
        self.assertEqual(crash_out.excess_max_drawdown_start, "2026-01-05")
        self.assertEqual(crash_out.excess_max_drawdown_end, "2026-01-05")

    def test_base_close_first_close_fallback_skips_artificial_day0_zero_return(self) -> None:
        days = ["2026-01-05", "2026-01-06", "2026-01-07"]
        initial_cash = 1_000_000
        # 策略日收益率：day0=+50%（应被对齐剔除），day1=+12%，day2=-5%
        nav = [
            BacktestNavPoint("2026-01-05", 1_500_000, 0, 1_500_000, 0, 0, 50.0),
            BacktestNavPoint("2026-01-06", 1_680_000, 0, 1_680_000, 0, 0, 68.0),
            BacktestNavPoint("2026-01-07", 1_596_000, 0, 1_596_000, 0, 0, 59.6),
        ]
        strat_m = compute_backtest_metrics(initial_cash, nav, [], risk_free_rate_annual=0.02)

        # 无 prior_dates、无 prev_close、无 open -> base_close = first_close (1000.0)
        # 有效基准日收益仅 day1=+10%, day2=-10%
        bars_no_anchor = {
            "000300.SH": [
                {"trade_date": "2026-01-05", "close": 1000.0},
                {"trade_date": "2026-01-06", "close": 1100.0},
                {"trade_date": "2026-01-07", "close": 990.0},
            ]
        }
        b = compute_benchmark_comparisons(
            days,
            strat_m,
            bars_no_anchor,
            benchmarks=(("000300.SH", "沪深300"),),
            nav_series=nav,
        )[0]

        # 年化分母必须为 effective_return_days = 2（而非 3）
        expected_ann_ret = round(((990.0 / 1000.0) ** (TRADING_DAYS_PER_YEAR / 2) - 1.0) * 100.0, 4)
        # daily_rets = [+0.10, -0.10] -> mean=0.0, var=0.02, std=sqrt(0.02)
        expected_std_b = math.sqrt(0.02)
        expected_vol = round(expected_std_b * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0, 4)
        rf_daily = (1.0 + 0.02) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
        expected_sharpe = round(((0.0 - rf_daily) / expected_std_b) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)

        self.assertEqual(b.trading_days, 3)
        self.assertEqual(b.base_close, 1000.0)
        self.assertEqual(b.total_return_pct, -1.0)
        self.assertEqual(b.annualized_return_pct, expected_ann_ret)
        self.assertEqual(b.annualized_volatility_pct, expected_vol)
        self.assertEqual(b.sharpe_ratio, expected_sharpe)

        # 超额对齐必须跳过 day0（+50% 绝不能混入）-> 仅对齐 day1 (+2%) 与 day2 (+5%)
        self.assertEqual(b.aligned_days, 2)
        mean_ex = (0.02 + 0.05) / 2.0
        std_ex = math.sqrt(((0.02 - mean_ex) ** 2 + (0.05 - mean_ex) ** 2) / 1.0)
        self.assertEqual(b.tracking_error_pct, round(std_ex * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0, 4))
        self.assertEqual(b.information_ratio, round((mean_ex / std_ex) * math.sqrt(TRADING_DAYS_PER_YEAR), 4))
        self.assertEqual(b.excess_win_rate_pct, 100.0)
        self.assertEqual(b.excess_max_drawdown_pct, 0.0)

        # 单日窗口且无锚定时，effective_return_days == 0 -> 不除零，ann_ret == 0.0，aligned_days == 0
        one_day_b = compute_benchmark_comparisons(
            ["2026-01-05"],
            compute_backtest_metrics(initial_cash, nav[:1], []),
            {"000300.SH": [{"trade_date": "2026-01-05", "close": 1000.0}]},
            benchmarks=(("000300.SH", "沪深300"),),
            nav_series=nav[:1],
        )[0]
        self.assertEqual(one_day_b.total_return_pct, 0.0)
        self.assertEqual(one_day_b.annualized_return_pct, 0.0)
        self.assertEqual(one_day_b.aligned_days, 0)
        self.assertIsNone(one_day_b.tracking_error_pct)
        self.assertIsNone(one_day_b.information_ratio)
        self.assertIsNone(one_day_b.excess_max_drawdown_pct)
        self.assertIsNone(one_day_b.excess_win_rate_pct)

        # 当 first_open 或 first_prev_close 可用时，保留全窗口 3 天锚定行为
        bars_with_open = {
            "000300.SH": [
                {"trade_date": "2026-01-05", "open": 980.0, "close": 1000.0},
                {"trade_date": "2026-01-06", "close": 1100.0},
                {"trade_date": "2026-01-07", "close": 990.0},
            ]
        }
        anchored = compute_benchmark_comparisons(
            days,
            strat_m,
            bars_with_open,
            benchmarks=(("000300.SH", "沪深300"),),
            nav_series=nav,
        )[0]
        self.assertEqual(anchored.base_close, 980.0)
        self.assertEqual(anchored.aligned_days, 3)
        self.assertEqual(
            anchored.annualized_return_pct,
            round(((990.0 / 980.0) ** (TRADING_DAYS_PER_YEAR / 3) - 1.0) * 100.0, 4),
        )

    def test_price_index_vs_total_return_index_annotation(self) -> None:
        days = ["2026-01-05", "2026-01-06"]
        nav = [
            BacktestNavPoint("2026-01-05", 1_010_000, 0, 1_010_000, 0, 0, 1.0),
            BacktestNavPoint("2026-01-06", 1_030_000, 0, 1_030_000, 0, 0, 3.0),
        ]
        strat_m = compute_backtest_metrics(1_000_000, nav, [])
        sample_bars = [
            {"trade_date": "2026-01-02", "close": 100.0},
            {"trade_date": "2026-01-05", "close": 101.0},
            {"trade_date": "2026-01-06", "close": 102.0},
        ]
        specs = (
            ("000300.SH", "沪深300"),
            ("000852.SH", "中证1000"),
            ("000688.SH", "科创50"),
            ("000905.SH", "中证500"),
            ("801080.SI", "Electronics"),
            ("H00300.CSI", "沪深300"),
            ("000300.SH", "沪深300全收益"),
            ("000905.SH", "CSI500 TR"),
            ("000852.SH", "中证1000TR"),
        )
        bars_map = {code: sample_bars for code, _ in specs}
        res = compute_benchmark_comparisons(days, strat_m, bars_map, benchmarks=specs, nav_series=nav)

        # 前 5 个均为价格指数（包括含 "tr" 子串的普通英文词 Electronics）
        for item in res[:5]:
            self.assertTrue(item.is_price_index, msg=f"{item.board_code} {item.name}")
            self.assertEqual(item.return_basis_note, PRICE_INDEX_RETURN_BASIS_NOTE)
        # 后 4 个均为全收益指数
        for item in res[5:]:
            self.assertFalse(item.is_price_index, msg=f"{item.board_code} {item.name}")
            self.assertEqual(item.return_basis_note, TOTAL_RETURN_INDEX_RETURN_BASIS_NOTE)

    def test_benchmark_comparison_dict_roundtrip_and_legacy_compat(self) -> None:
        # 1) 完整新字段往返
        full = BenchmarkComparison(
            board_code="H00300.CSI",
            name="沪深300全收益",
            start_date="2026-01-05",
            end_date="2026-01-09",
            trading_days=5,
            base_close=4000.0,
            end_close=4200.0,
            total_return_pct=5.0,
            annualized_return_pct=1160.0,
            max_drawdown_pct=2.0,
            annualized_volatility_pct=15.0,
            sharpe_ratio=2.5,
            excess_return_pct=3.0,
            excess_annualized_return_pct=200.0,
            missing_reason=None,
            aligned_days=5,
            tracking_error_pct=12.3456,
            information_ratio=1.789,
            excess_max_drawdown_pct=4.5,
            excess_max_drawdown_start="2026-01-06",
            excess_max_drawdown_end="2026-01-08",
            excess_win_rate_pct=60.0,
            is_price_index=False,
            return_basis_note=None,
        )
        restored = BenchmarkComparison.from_dict(full.to_dict())
        self.assertEqual(restored, full)
        self.assertFalse(restored.is_price_index)

        # 2) 旧版 JSON 归档（不含新增 9 个字段）兼容加载
        legacy_dict = {
            "board_code": "000300.SH",
            "name": "沪深300",
            "start_date": "2026-01-05",
            "end_date": "2026-01-09",
            "trading_days": 5,
            "base_close": 4000.0,
            "end_close": 4100.0,
            "total_return_pct": 2.5,
            "annualized_return_pct": 247.0,
            "max_drawdown_pct": 1.2,
            "annualized_volatility_pct": 12.0,
            "sharpe_ratio": 1.5,
            "excess_return_pct": 1.0,
            "excess_annualized_return_pct": 50.0,
            "missing_reason": None,
        }
        legacy_obj = BenchmarkComparison.from_dict(legacy_dict)
        self.assertEqual(legacy_obj.board_code, "000300.SH")
        self.assertEqual(legacy_obj.aligned_days, 0)
        self.assertIsNone(legacy_obj.tracking_error_pct)
        self.assertIsNone(legacy_obj.information_ratio)
        self.assertIsNone(legacy_obj.excess_max_drawdown_pct)
        self.assertIsNone(legacy_obj.excess_max_drawdown_start)
        self.assertIsNone(legacy_obj.excess_max_drawdown_end)
        self.assertIsNone(legacy_obj.excess_win_rate_pct)
        self.assertTrue(legacy_obj.is_price_index)
        self.assertIsNone(legacy_obj.return_basis_note)

    def test_all_three_engines_populate_excess_metrics_and_archive_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, days = _build_engine_workspace(Path(tmp) / "ws", n_days=45)
            start_iso = days[25].isoformat()
            end_iso = days[-1].isoformat()

            # 1) run_strategy_backtest
            res_strat = run_strategy_backtest(
                settings,
                "demo_momentum_liquid",
                start_iso,
                end_iso,
                rebalance_every_n_days=5,
                save=True,
            )
            # 2) run_panel_backtest
            res_panel = run_panel_backtest(
                settings,
                start_date=start_iso,
                end_date=end_iso,
                backend="python",
                rebalance_every_n_days=5,
            )
            # 3) run_buffered_panel_backtest
            res_buf = run_buffered_panel_backtest(
                settings,
                start_date=start_iso,
                end_date=end_iso,
                backend="python",
                rebalance_every_n_days=5,
                params={"top_n": 3, "buffer_size": 5, "max_per_industry": 2, "min_market_cap_yi": 1.0},
            )

            expected_days = len(days) - 25
            for label, res in (
                ("strategy", res_strat),
                ("panel", res_panel),
                ("buffered", res_buf),
            ):
                self.assertEqual(len(res.benchmarks), 5, msg=label)
                for b in res.benchmarks:
                    self.assertIsNone(b.missing_reason, msg=f"{label}:{b.board_code}")
                    self.assertEqual(b.aligned_days, expected_days, msg=f"{label}:{b.board_code}")
                    self.assertIsNotNone(b.tracking_error_pct, msg=f"{label}:{b.board_code}")
                    self.assertGreater(b.tracking_error_pct or 0.0, 0.0, msg=f"{label}:{b.board_code}")
                    self.assertIsNotNone(b.information_ratio, msg=f"{label}:{b.board_code}")
                    self.assertIsNotNone(b.excess_max_drawdown_pct, msg=f"{label}:{b.board_code}")
                    self.assertIsNotNone(b.excess_win_rate_pct, msg=f"{label}:{b.board_code}")
                    if b.board_code.endswith(".CSI"):
                        self.assertFalse(b.is_price_index, msg=f"{label}:{b.board_code}")
                        self.assertEqual(
                            b.return_basis_note,
                            TOTAL_RETURN_INDEX_RETURN_BASIS_NOTE,
                            msg=f"{label}:{b.board_code}",
                        )
                    else:
                        self.assertTrue(b.is_price_index, msg=f"{label}:{b.board_code}")
                        self.assertEqual(
                            b.return_basis_note,
                            PRICE_INDEX_RETURN_BASIS_NOTE,
                            msg=f"{label}:{b.board_code}",
                        )

            # 归档往返与 list_backtest_results
            loaded = load_backtest_result(settings, res_strat.backtest_id)
            self.assertEqual(loaded.benchmarks, res_strat.benchmarks)
            listed = list_backtest_results(settings)
            self.assertEqual(len(listed), 1)
            self.assertEqual(
                listed[0]["benchmarks"][0]["information_ratio"],
                res_strat.benchmarks[0].information_ratio,
            )
            self.assertEqual(
                listed[0]["benchmarks"][0]["excess_max_drawdown_pct"],
                res_strat.benchmarks[0].excess_max_drawdown_pct,
            )

            # 旧归档兼容：剥离 benchmarks 中的新字段后 BacktestResult.from_dict 仍可加载
            legacy_payload = res_strat.to_dict()
            for b_dict in legacy_payload["benchmarks"]:
                for new_key in (
                    "aligned_days",
                    "tracking_error_pct",
                    "information_ratio",
                    "excess_max_drawdown_pct",
                    "excess_max_drawdown_start",
                    "excess_max_drawdown_end",
                    "excess_win_rate_pct",
                    "is_price_index",
                    "return_basis_note",
                ):
                    b_dict.pop(new_key, None)
            loaded_legacy = BacktestResult.from_dict(legacy_payload)
            self.assertEqual(len(loaded_legacy.benchmarks), 5)
            self.assertIsNone(loaded_legacy.benchmarks[0].information_ratio)
            self.assertEqual(loaded_legacy.benchmarks[0].aligned_days, 0)

    def test_cli_summary_prints_ir_and_excess_mdd_when_present(self) -> None:
        base_payload = {
            "backtest_id": "bt_test_1",
            "mode": "panel_vectorized",
            "backend": "python",
            "start_date": "2026-01-05",
            "end_date": "2026-01-09",
            "metrics": {
                "total_return_pct": 8.0,
                "annualized_return_pct": 120.0,
                "max_drawdown_pct": 2.5,
                "sharpe_ratio": 2.1,
                "risk_free_rate_annual": 0.02,
                "annualized_turnover_pct": 50.0,
                "bilateral_annualized_turnover_pct": 100.0,
                "total_fees_cents": 1234,
            },
            "trades_count": 2,
            "corporate_actions_count": 0,
            "benchmarks": [
                {
                    "board_code": "000300.SH",
                    "name": "沪深300",
                    "total_return_pct": 3.0,
                    "annualized_return_pct": 40.0,
                    "max_drawdown_pct": 1.5,
                    "sharpe_ratio": 1.2,
                    "excess_return_pct": 5.0,
                    "excess_annualized_return_pct": 80.0,
                    "information_ratio": 1.65,
                    "excess_max_drawdown_pct": 3.25,
                    "missing_reason": None,
                },
                {
                    "board_code": "000852.SH",
                    "name": "中证1000",
                    "total_return_pct": 2.0,
                    "annualized_return_pct": 30.0,
                    "max_drawdown_pct": 2.0,
                    "sharpe_ratio": 1.0,
                    "excess_return_pct": 6.0,
                    "excess_annualized_return_pct": 90.0,
                    "missing_reason": None,
                },
            ],
            "coverage_warnings": [],
        }
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            _print_backtest_summary(base_payload)
        out = buf.getvalue()
        self.assertIn("IR 1.65", out)
        self.assertIn("超额回撤 3.25%", out)
        # 无 IR/超额回撤字段的旧条目不报错也不伪造 0
        lines = [ln for ln in out.splitlines() if "中证1000" in ln]
        self.assertEqual(len(lines), 1)
        self.assertNotIn("IR ", lines[0])
        self.assertNotIn("超额回撤", lines[0])

    def test_zero_top_level_polars_and_pandas_import_isolation(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest.metrics, backtest.engine, entry.cli; "
                    "assert 'polars' not in sys.modules, 'polars leaked'; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestRiskSubMetricsMathAndEdges(unittest.TestCase):
    """手算验证索提诺、卡玛、超额卡玛、绝对/超额最长水下天数、日超额盈亏比与月度超额胜率及边界。"""

    def test_sortino_calmar_and_underwater_math_and_edge_cases(self) -> None:
        from backtest.metrics import BacktestMetrics, DEFAULT_RISK_FREE_RATE_ANNUAL

        initial_cash = 1_000_000
        # 1) 混合涨跌 + 含未修复水下段（day0 +5%, day1 -10%, day2 +2%, day3 +1%, day4 +1%）
        #    净值序列：1050000 -> 945000 (uw=1) -> 963900 (uw=2) -> 973539 (uw=3) -> 983274 (uw=4，截至期末未修复)
        days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
        equities = [1_050_000, 945_000, 963_900, 973_539, 983_274]
        nav = [
            BacktestNavPoint(d, eq, 0, eq, 0, 0, (eq / initial_cash - 1.0) * 100.0)
            for d, eq in zip(days, equities)
        ]
        m = compute_backtest_metrics(initial_cash, nav, [])

        rets = [
            1_050_000 / 1_000_000 - 1.0,
            945_000 / 1_050_000 - 1.0,
            963_900 / 945_000 - 1.0,
            973_539 / 963_900 - 1.0,
            983_274 / 973_539 - 1.0,
        ]
        rf_daily = (1.0 + DEFAULT_RISK_FREE_RATE_ANNUAL) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
        mean_r = sum(rets) / len(rets)
        ds_std = math.sqrt(sum(min(0.0, r - rf_daily) ** 2 for r in rets) / len(rets))
        expected_sortino = round(((mean_r - rf_daily) / ds_std) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)

        self.assertEqual(m.sortino_ratio, expected_sortino)
        self.assertEqual(m.max_underwater_days, 4)
        self.assertEqual(m.max_drawdown_pct, 10.0)
        self.assertEqual(m.max_drawdown_start, "2026-01-05")
        self.assertEqual(m.max_drawdown_end, "2026-01-06")
        self.assertAlmostEqual(
            float(m.calmar_ratio),
            round(m.annualized_return_pct / m.max_drawdown_pct, 4),
            places=4,
        )

        # 2) 先修复一段（2天水下），后一段更长（4天未修复）-> 取最大值 4
        days_rec = [
            "2026-01-05",
            "2026-01-06",
            "2026-01-07",
            "2026-01-08",
            "2026-01-09",
            "2026-01-12",
            "2026-01-13",
            "2026-01-14",
        ]
        eq_rec = [1_100_000, 1_050_000, 1_080_000, 1_120_000, 1_100_000, 1_090_000, 1_110_000, 1_115_000]
        nav_rec = [
            BacktestNavPoint(d, eq, 0, eq, 0, 0, (eq / initial_cash - 1.0) * 100.0)
            for d, eq in zip(days_rec, eq_rec)
        ]
        m_rec = compute_backtest_metrics(initial_cash, nav_rec, [])
        self.assertEqual(m_rec.max_underwater_days, 4)

        # 3) 每日净值严格上涨（零回撤、零下行波动）-> sortino_ratio=None, calmar_ratio=None, max_underwater_days=0
        eq_up = [1_020_000, 1_040_400, 1_061_208, 1_082_432]
        nav_up = [
            BacktestNavPoint(d, eq, 0, eq, 0, 0, (eq / initial_cash - 1.0) * 100.0)
            for d, eq in zip(days[:4], eq_up)
        ]
        m_up = compute_backtest_metrics(initial_cash, nav_up, [])
        self.assertIsNone(m_up.sortino_ratio)
        self.assertIsNone(m_up.calmar_ratio)
        self.assertEqual(m_up.max_drawdown_pct, 0.0)
        self.assertEqual(m_up.max_underwater_days, 0)

        # 4) 旧版 BacktestMetrics JSON 缺失 sortino_ratio / max_underwater_days -> 安全反序列化为 None
        legacy_m = m.to_dict()
        legacy_m.pop("sortino_ratio", None)
        legacy_m.pop("max_underwater_days", None)
        restored = BacktestMetrics.from_dict(legacy_m)
        self.assertIsNone(restored.sortino_ratio)
        self.assertIsNone(restored.max_underwater_days)

    def test_excess_calmar_underwater_pl_ratio_and_monthly_win_rate_exact(self) -> None:
        initial_cash = 1_000_000
        # 跨越 3 个自然月（2026-01 赢、2026-02 输、2026-03 赢）-> 月度超额胜率 = 2/3 = 66.6667%
        days = [
            "2026-01-15",  # strat +5%, bench +1% -> r_ex = +4% (peak wealth = 1.04)
            "2026-01-16",  # strat +2%, bench +1% -> r_ex = +1% (peak wealth = 1.0504)
            "2026-02-10",  # strat -4%, bench +2% -> r_ex = -6% (uw=1)
            "2026-02-11",  # strat -2%, bench +1% -> r_ex = -3% (uw=2)
            "2026-03-09",  # strat +3%, bench +1% -> r_ex = +2% (uw=3，仍未创新高)
            "2026-03-10",  # strat +4%, bench +1% -> r_ex = +3% (uw=4，截至期末仍未创新高)
        ]
        strat_rets = [0.05, 0.02, -0.04, -0.02, 0.03, 0.04]
        bench_rets = [0.01, 0.01, 0.02, 0.01, 0.01, 0.01]

        nav: list[BacktestNavPoint] = []
        eq_f = float(initial_cash)
        for d, r in zip(days, strat_rets):
            eq_f *= 1.0 + r
            eq_i = int(round(eq_f))
            nav.append(BacktestNavPoint(d, eq_i, 0, eq_i, 0, 0, (eq_i / initial_cash - 1.0) * 100.0))
        strat_m = compute_backtest_metrics(initial_cash, nav, [])

        bars: list[dict] = [{"trade_date": "2026-01-14", "close": 1000.0}]
        px = 1000.0
        for d, r in zip(days, bench_rets):
            px *= 1.0 + r
            bars.append({"trade_date": d, "close": px})

        b = compute_benchmark_comparisons(
            days,
            strat_m,
            {"H00852.CSI": bars},
            benchmarks=(("H00852.CSI", "中证1000全收益"),),
            nav_series=nav,
        )[0]

        # 月度超额胜率：2026-01 正、2026-02 负、2026-03 正 -> 2/3 = 66.6667%
        self.assertEqual(b.monthly_excess_win_rate_pct, round(2 / 3 * 100.0, 4))
        # 日超额盈亏比：wins=[+0.04,+0.01,+0.02,+0.03] mean=0.025；losses=[-0.06,-0.03] abs_mean=0.045
        self.assertAlmostEqual(float(b.excess_profit_loss_ratio), round(0.025 / 0.045, 4), places=2)
        # 超额净值 1.04 -> 1.0504 后连跌/未创新高 4 天 -> excess_max_underwater_days = 4
        self.assertEqual(b.excess_max_underwater_days, 4)
        # 超额卡玛 = excess_annualized_return_pct / excess_max_drawdown_pct
        self.assertIsNotNone(b.excess_calmar_ratio)
        self.assertAlmostEqual(
            float(b.excess_calmar_ratio),
            round(b.excess_annualized_return_pct / float(b.excess_max_drawdown_pct), 4),
            places=4,
        )

        # 边界 1：零超额回撤（全正超额）-> excess_calmar_ratio=None, excess_profit_loss_ratio=None, underwater=0, monthly=100%
        bars_flat = [{"trade_date": "2026-01-14", "close": 1000.0}] + [
            {"trade_date": d, "close": 1000.0} for d in days[:2]
        ]
        nav_pos = nav[:2]
        m_pos = compute_backtest_metrics(initial_cash, nav_pos, [])
        b_pos = compute_benchmark_comparisons(
            days[:2],
            m_pos,
            {"H00852.CSI": bars_flat},
            benchmarks=(("H00852.CSI", "中证1000全收益"),),
            nav_series=nav_pos,
        )[0]
        self.assertEqual(b_pos.excess_max_drawdown_pct, 0.0)
        self.assertIsNone(b_pos.excess_calmar_ratio)
        self.assertIsNone(b_pos.excess_profit_loss_ratio)
        self.assertEqual(b_pos.excess_max_underwater_days, 0)
        self.assertEqual(b_pos.monthly_excess_win_rate_pct, 100.0)

        # 边界 2：旧版 BenchmarkComparison JSON 缺失 4 个新超额字段 -> 安全反序列化为 None
        legacy_b = b.to_dict()
        for k in (
            "excess_calmar_ratio",
            "excess_max_underwater_days",
            "excess_profit_loss_ratio",
            "monthly_excess_win_rate_pct",
        ):
            legacy_b.pop(k, None)
        restored_b = BenchmarkComparison.from_dict(legacy_b)
        self.assertIsNone(restored_b.excess_calmar_ratio)
        self.assertIsNone(restored_b.excess_max_underwater_days)
        self.assertIsNone(restored_b.excess_profit_loss_ratio)
        self.assertIsNone(restored_b.monthly_excess_win_rate_pct)

    def test_max_drawdown_recovery_days_and_legacy_list_derivation_and_family_meta(self) -> None:
        """验证最大回撤修复交易日数（已修复 / 截至期末未修复 / 零回撤）及旧档案零重算推导与家族元数据透传。"""
        import json
        import tempfile
        from pathlib import Path
        from backtest.metrics import (
            BacktestMetrics,
            BacktestResult,
            list_backtest_results,
            save_backtest_result,
        )
        from core.config import load_settings
        from entry.workspace import init_workspace
        from ledger import FeeConfig

        initial_cash = 1_000_000

        # 1) 已修复场景：peak day0=1050000 -> trough day1=945000 (-10%) -> day2=980000 -> day3=1040000 -> day4=1060000(首次>=1050000)
        #    修复耗时 = 4 - 1 = 3 个交易日
        days_rec = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
        eq_rec = [1_050_000, 945_000, 980_000, 1_040_000, 1_060_000]
        nav_rec = [
            BacktestNavPoint(d, eq, 0, eq, 0, 0, (eq / initial_cash - 1.0) * 100.0)
            for d, eq in zip(days_rec, eq_rec)
        ]
        m_rec = compute_backtest_metrics(initial_cash, nav_rec, [])
        self.assertEqual(m_rec.max_drawdown_pct, 10.0)
        self.assertEqual(m_rec.max_drawdown_start, "2026-01-05")
        self.assertEqual(m_rec.max_drawdown_end, "2026-01-06")
        self.assertEqual(m_rec.max_drawdown_recovery_days, 3)
        self.assertEqual(m_rec.max_underwater_days, 3)
        self.assertEqual(BacktestMetrics.from_dict(m_rec.to_dict()).max_drawdown_recovery_days, 3)

        # 2) 截至期末未修复场景 -> 返回 None（严禁静默填零）
        eq_unrec = [1_050_000, 945_000, 960_000, 980_000, 1_000_000]
        nav_unrec = [
            BacktestNavPoint(d, eq, 0, eq, 0, 0, (eq / initial_cash - 1.0) * 100.0)
            for d, eq in zip(days_rec, eq_unrec)
        ]
        m_unrec = compute_backtest_metrics(initial_cash, nav_unrec, [])
        self.assertEqual(m_unrec.max_drawdown_pct, 10.0)
        self.assertIsNone(m_unrec.max_drawdown_recovery_days)
        self.assertEqual(m_unrec.max_underwater_days, 4)
        self.assertIsNone(BacktestMetrics.from_dict(m_unrec.to_dict()).max_drawdown_recovery_days)

        # 3) 零回撤（单调上涨）-> max_drawdown_recovery_days = 0
        eq_up = [1_010_000, 1_020_000, 1_030_000]
        nav_up = [
            BacktestNavPoint(d, eq, 0, eq, 0, 0, (eq / initial_cash - 1.0) * 100.0)
            for d, eq in zip(days_rec[:3], eq_up)
        ]
        m_up = compute_backtest_metrics(initial_cash, nav_up, [])
        self.assertEqual(m_up.max_drawdown_pct, 0.0)
        self.assertEqual(m_up.max_drawdown_recovery_days, 0)

        # 4) 旧版 metrics 字典缺少 max_drawdown_recovery_days 安全反序列化为 None；
        #    list_backtest_results 对旧 bt_*.json 零重算从 nav_series 推导修复天数并透传新版家族字段
        legacy_m = m_rec.to_dict()
        legacy_m.pop("max_drawdown_recovery_days", None)
        self.assertIsNone(BacktestMetrics.from_dict(legacy_m).max_drawdown_recovery_days)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_mdd_rec"
            init_workspace(root)
            settings = load_settings(root)

            # 新版含 family_* 的 bt_*.json
            bt_new = BacktestResult(
                backtest_id="bt_fam_new_01",
                mode="panel_vectorized",
                backend="python",
                strategy_id="strat_core_v1",
                strategy_version="1.0.0",
                strategy_name="演示核心策略",
                strategy_category="multifactor",
                execution_price_mode="open",
                start_date=days_rec[0],
                end_date=days_rec[-1],
                generated_at=datetime(2026, 1, 10, 10, 0, tzinfo=SHANGHAI),
                universe_count=100,
                has_delisted_stocks=False,
                delisted_symbol_count=0,
                initial_cash_cents=initial_cash,
                fees={"commission_rate_bps": 1.0, "min_commission_cents": 500, "stamp_tax_rate_bps": 5.0, "slippage_bps": 10.0},
                params={"top_n": 15},
                metrics=m_rec,
                nav_series=nav_rec,
                trades=[],
                benchmarks=[],
                family_id="demo_family",
                family_name="演示多因子母策略",
                family_desc="等权合成演示母策略",
                variant_label="核心·15股进攻",
                is_extension=True,
                variant_order=1,
            )
            save_backtest_result(settings, bt_new)

            # 旧版不含 max_drawdown_recovery_days / family_* 的 bt_*.json（含已修复与未修复各一份）
            for bid, nav_pts in (("bt_legacy_recovered", nav_rec), ("bt_legacy_unrecovered", nav_unrec)):
                legacy_doc = {
                    "backtest_id": bid,
                    "mode": "panel_vectorized",
                    "backend": "python",
                    "strategy_id": f"legacy_{bid}",
                    "start_date": days_rec[0],
                    "end_date": days_rec[-1],
                    "initial_cash_cents": initial_cash,
                    "fees": {"slippage_bps": 10.0},
                    "metrics": {
                        "trading_days": len(nav_pts),
                        "total_return_pct": nav_pts[-1].total_return_pct,
                        "annualized_return_pct": 12.0,
                        "max_drawdown_pct": 10.0,
                        "sharpe_ratio": 1.1,
                    },
                    "nav_series": [p.to_dict() for p in nav_pts],
                    "generated_at": "2026-01-10T10:00:00+08:00",
                }
                (root / "data" / "backtests" / f"{bid}.json").write_text(
                    json.dumps(legacy_doc, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            listed = {item["backtest_id"]: item for item in list_backtest_results(settings)}
            self.assertEqual(listed["bt_fam_new_01"]["family_id"], "demo_family")
            self.assertEqual(listed["bt_fam_new_01"]["family_name"], "演示多因子母策略")
            self.assertEqual(listed["bt_fam_new_01"]["variant_label"], "核心·15股进攻")
            self.assertEqual(listed["bt_fam_new_01"]["variant_order"], 1)
            self.assertIs(listed["bt_fam_new_01"]["is_extension"], True)
            self.assertEqual(listed["bt_fam_new_01"]["max_drawdown_recovery_days"], 3)

            # 旧档案零重算从 nav_series 推导出修复天数与最长水下天数，且缺失 is_extension 保持 None 供策略 META 回退
            self.assertEqual(listed["bt_legacy_recovered"]["max_drawdown_recovery_days"], 3)
            self.assertEqual(listed["bt_legacy_recovered"]["max_underwater_days"], 3)
            self.assertIsNone(listed["bt_legacy_recovered"]["is_extension"])
            self.assertIsNone(listed["bt_legacy_unrecovered"]["max_drawdown_recovery_days"])
            self.assertEqual(listed["bt_legacy_unrecovered"]["max_underwater_days"], 4)

    def test_list_backtest_results_summary_cache_hit_disk_reload_and_invalidation(self) -> None:
        """验证 list_backtest_results 按 (name, size, mtime_ns) 校验的内存+落盘轻量缓存命中与新增/修改/删除/损坏失效。"""
        import os
        from unittest.mock import patch

        from backtest import clear_backtest_summary_cache
        from backtest.metrics import (
            BacktestNavPoint,
            BacktestResult,
            _summary_index_path,
            backtests_dir,
            compute_backtest_metrics,
            list_backtest_results,
            save_backtest_result,
        )
        from core.config import load_settings
        from entry.workspace import init_workspace

        def _make_doc(bid: str, ann_ret: float, gen_at: str) -> dict:
            return {
                "backtest_id": bid,
                "mode": "panel_vectorized",
                "backend": "python",
                "strategy_id": f"strat_{bid}",
                "strategy_version": "1.0.0",
                "strategy_name": f"策略 {bid}",
                "start_date": "2025-01-02",
                "end_date": "2025-01-10",
                "initial_cash_cents": 100_000_000,
                "fees": {"slippage_bps": 10.0},
                "metrics": {
                    "trading_days": 5,
                    "total_return_pct": ann_ret / 10.0,
                    "annualized_return_pct": ann_ret,
                    "max_drawdown_pct": 4.2,
                    "max_drawdown_start": "2025-01-03",
                    "max_drawdown_end": "2025-01-06",
                    "max_drawdown_recovery_days": 2,
                    "max_underwater_days": 2,
                    "sharpe_ratio": 1.35,
                },
                "benchmarks": [{"board_code": "H00852.CSI", "name": "中证1000全收益", "excess_annualized_return_pct": 5.0}],
                "generated_at": gen_at,
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_bt_cache"
            init_workspace(root)
            settings = load_settings(root)
            bt_root = backtests_dir(settings)
            bt_root.mkdir(parents=True, exist_ok=True)
            clear_backtest_summary_cache()

            p1 = bt_root / "bt_cache_01.json"
            p2 = bt_root / "bt_cache_02.json"
            p1.write_text(json.dumps(_make_doc("bt_cache_01", 12.5, "2026-01-01T16:00:00+08:00")), encoding="utf-8")
            p2.write_text(json.dumps(_make_doc("bt_cache_02", 18.0, "2026-01-02T16:00:00+08:00")), encoding="utf-8")

            # 1) 首次扫描解析两份回测并落盘轻量索引至 _cache/summary_index.json（不污染 data/backtests/*.json）
            first = list_backtest_results(settings)
            self.assertEqual([x["backtest_id"] for x in first], ["bt_cache_02", "bt_cache_01"])
            self.assertEqual(sorted(p.name for p in bt_root.glob("*.json")), ["bt_cache_01.json", "bt_cache_02.json"])
            idx_path = _summary_index_path(bt_root)
            self.assertTrue(idx_path.is_file())

            # 2) 二次读取命中内存缓存：零回测 JSON 解析且防御外部原地修改污染缓存
            first[0]["annualized_return_pct"] = -999.0
            first[0]["benchmarks"].append({"board_code": "EVIL"})
            real_loads = json.loads
            with patch("backtest.metrics.json.loads", side_effect=real_loads) as spy_loads:
                second = list_backtest_results(settings)
                self.assertEqual(spy_loads.call_count, 0)
            self.assertEqual(second[0]["annualized_return_pct"], 18.0)
            self.assertEqual(len(second[0]["benchmarks"]), 1)

            # 3) 清空进程内存缓存模拟新进程启动：直接命中落盘索引，零 bt_*.json 文件读取
            clear_backtest_summary_cache()
            read_targets: list[str] = []
            orig_read_text = Path.read_text

            def _tracking_read(self_p: Path, *args, **kwargs):
                read_targets.append(self_p.name)
                return orig_read_text(self_p, *args, **kwargs)

            with patch.object(Path, "read_text", _tracking_read):
                from_disk = list_backtest_results(settings)
            self.assertEqual([x["backtest_id"] for x in from_disk], ["bt_cache_02", "bt_cache_01"])
            self.assertEqual(read_targets, ["summary_index.json"])

            # 4) 原地修改单份回测文件（内容与 mtime_ns 变化）：仅增量重读该文件，严禁返回过期值
            p1.write_text(json.dumps(_make_doc("bt_cache_01", 33.3, "2026-01-03T16:00:00+08:00")), encoding="utf-8")
            st1 = p1.stat()
            os.utime(p1, ns=(st1.st_atime_ns, st1.st_mtime_ns + 5_000_000))
            read_targets.clear()
            with patch.object(Path, "read_text", _tracking_read):
                after_mod = {x["backtest_id"]: x for x in list_backtest_results(settings)}
            self.assertEqual(after_mod["bt_cache_01"]["annualized_return_pct"], 33.3)
            self.assertEqual(after_mod["bt_cache_02"]["annualized_return_pct"], 18.0)
            self.assertEqual(read_targets, ["bt_cache_01.json"])

            # 5) 通过 save_backtest_result 新增回测：立即可见且不重读旧文件
            nav_pts = [
                BacktestNavPoint("2025-01-02", 100_000_000, 100_000_000, 0, 0.0, 0.0, 0.0, 0),
                BacktestNavPoint("2025-01-03", 105_000_000, 105_000_000, 0, 5.0, 5.0, 0.0, 0),
            ]
            bt_obj = BacktestResult(
                backtest_id="bt_cache_03",
                mode="panel_vectorized",
                backend="python",
                strategy_id="strat_bt_cache_03",
                strategy_version="1.0.0",
                strategy_name="新增缓存策略",
                execution_price_mode="open",
                start_date="2025-01-02",
                end_date="2025-01-03",
                generated_at=datetime(2026, 1, 5, 16, 0, tzinfo=SHANGHAI),
                universe_count=10,
                has_delisted_stocks=False,
                delisted_symbol_count=0,
                initial_cash_cents=100_000_000,
                fees={"slippage_bps": 10.0},
                params={},
                metrics=compute_backtest_metrics(100_000_000, nav_pts, []),
                nav_series=nav_pts,
                trades=[],
                benchmarks=[],
            )
            save_backtest_result(settings, bt_obj)
            read_targets.clear()
            with patch.object(Path, "read_text", _tracking_read):
                after_add = [x["backtest_id"] for x in list_backtest_results(settings)]
            self.assertEqual(after_add, ["bt_cache_03", "bt_cache_02", "bt_cache_01"])
            self.assertEqual(read_targets, [])

            # 6) 删除文件立即生效；损坏文件被跳过且不返回陈旧缓存
            p2.unlink()
            p1.write_text("{broken json", encoding="utf-8")
            st1_bad = p1.stat()
            os.utime(p1, ns=(st1_bad.st_atime_ns, st1_bad.st_mtime_ns + 5_000_000))
            after_del_corrupt = [x["backtest_id"] for x in list_backtest_results(settings)]
            self.assertEqual(after_del_corrupt, ["bt_cache_03"])

            clear_backtest_summary_cache()
            self.assertEqual([x["backtest_id"] for x in list_backtest_results(settings)], ["bt_cache_03"])


if __name__ == "__main__":
    unittest.main()
