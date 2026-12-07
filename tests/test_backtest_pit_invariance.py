"""端到端物理截断 PIT 不变性、ST 涨跌停非回退、半厘舍入一致与 stock_st 默认起点测试。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import polars as pl

from backtest.backfill import backfill_stock_st
from backtest.data_feed import (
    FutureDataLeakError,
    PITMemoryFetcher,
    _attach_price_limits,
    estimate_price_limits,
    load_history_panel,
)
from backtest.engine import run_buffered_panel_backtest, run_strategy_backtest
from core.config import Settings
from core.market import SHANGHAI
from core.models import CandidateItem, CheckEvidence, DataResult, PlanResult
from factors import compute_factors, discover_factors
from factors.preprocess import preprocess_cross_section
from strategies.registry import StrategyRegistry, validate_strategy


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


def _write_daily_and_adj(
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


class TestTopLevelPolarsIsolation(unittest.TestCase):
    def test_import_backtest_datafeed_backfill_zero_polars_and_pandas(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest, backtest.data_feed, backtest.backfill; "
                    "assert 'polars' not in sys.modules, 'polars leaked at top-level import'; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked at top-level import'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestPriceLimitsPitStAndRoundingParity(unittest.TestCase):
    def test_attach_price_limits_pit_st_never_falls_back_to_static_st_symbols(self) -> None:
        bars_df = pl.DataFrame(
            [
                # 600001.SH: 历史未戴帽日 -> 戴帽 ST 日 -> 区间结束后的空白日
                {"symbol": "600001.SH", "trade_date": "2025-01-15", "prev_close": 10.0},
                {"symbol": "600001.SH", "trade_date": "2025-02-05", "prev_close": 10.0},
                {"symbol": "600001.SH", "trade_date": "2025-02-15", "prev_close": 10.0},
                # 600002.SH: 不在 stock_st 中但最新静态名带 ST
                {"symbol": "600002.SH", "trade_date": "2025-01-15", "prev_close": 10.0},
                # 600003.SH: 未来才开始有 ST 记录（当前日期早于首条 start_date）
                {"symbol": "600003.SH", "trade_date": "2025-01-15", "prev_close": 10.0},
                # 300001.SZ: 2020-08-24 创业板注册制前 ST 5% / 非 ST 10%，之后统一 20%
                {"symbol": "300001.SZ", "trade_date": "2020-08-21", "prev_close": 10.0},
                {"symbol": "300001.SZ", "trade_date": "2020-08-24", "prev_close": 10.0},
                # 科创板 20%、北交所 30%
                {"symbol": "688001.SH", "trade_date": "2025-01-15", "prev_close": 10.0},
                {"symbol": "920001.BJ", "trade_date": "2025-01-15", "prev_close": 10.0},
            ]
        )
        pit_st_df = pl.DataFrame(
            [
                {
                    "symbol": "600001.SH",
                    "start_date": "2025-02-01",
                    "end_date": "2025-02-10",
                    "is_st": True,
                },
                {
                    "symbol": "600003.SH",
                    "start_date": "2025-03-01",
                    "end_date": None,
                    "is_st": True,
                },
                {
                    "symbol": "300001.SZ",
                    "start_date": "2020-08-01",
                    "end_date": "2020-09-01",
                    "is_st": True,
                },
            ],
            schema={
                "symbol": pl.String,
                "start_date": pl.String,
                "end_date": pl.String,
                "is_st": pl.Boolean,
            },
        )
        static_st = {"600001.SH", "600002.SH", "600003.SH", "300001.SZ"}

        # 存在 PIT stock_st 表时，未匹配日期一律按 False（非 ST），绝不回退 static_st
        out_pit, src_pit = _attach_price_limits(bars_df, None, static_st, aux_stock_st_df=pit_st_df)
        self.assertEqual(src_pit, "inferred_from_prev_close")
        self.assertNotIn("_eff_is_st", out_pit.columns)
        by_key = {(r["symbol"], r["trade_date"]): (r["limit_up"], r["limit_down"]) for r in out_pit.iter_rows(named=True)}

        self.assertEqual(by_key[("600001.SH", "2025-01-15")], (11.00, 9.00))
        self.assertEqual(by_key[("600001.SH", "2025-02-05")], (10.50, 9.50))
        self.assertEqual(by_key[("600001.SH", "2025-02-15")], (11.00, 9.00))
        self.assertEqual(by_key[("600002.SH", "2025-01-15")], (11.00, 9.00))
        self.assertEqual(by_key[("600003.SH", "2025-01-15")], (11.00, 9.00))
        self.assertEqual(by_key[("300001.SZ", "2020-08-21")], (10.50, 9.50))
        self.assertEqual(by_key[("300001.SZ", "2020-08-24")], (12.00, 8.00))
        self.assertEqual(by_key[("688001.SH", "2025-01-15")], (12.00, 8.00))
        self.assertEqual(by_key[("920001.BJ", "2025-01-15")], (13.00, 7.00))

        # 无 PIT stock_st 表时才回退 static_st
        out_fb, src_fb = _attach_price_limits(bars_df, None, static_st, aux_stock_st_df=None)
        self.assertEqual(src_fb, "inferred_from_prev_close")
        fb_key = {(r["symbol"], r["trade_date"]): (r["limit_up"], r["limit_down"]) for r in out_fb.iter_rows(named=True)}
        self.assertEqual(fb_key[("600001.SH", "2025-01-15")], (10.50, 9.50))
        self.assertEqual(fb_key[("600002.SH", "2025-01-15")], (10.50, 9.50))
        self.assertEqual(fb_key[("600003.SH", "2025-01-15")], (10.50, 9.50))

    def test_load_history_panel_static_st_fallback_warning_and_pit_consistency(self) -> None:
        days = _make_weekdays(date(2025, 1, 2), 5)
        daily_rows = [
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
            for sym in ("600001.SH", "600002.SH")
            for d in days
        ]
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_daily_and_adj(settings.root, daily_rows)
            aux_dir = settings.path("data") / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "symbol": "600001.SH",
                        "name": "正常甲",
                        "industry": "银行",
                        "list_date": "2010-01-01",
                        "delist_date": None,
                        "list_status": "L",
                    },
                    {
                        "symbol": "600002.SH",
                        "name": "*ST乙",
                        "industry": "电子",
                        "list_date": "2010-01-01",
                        "delist_date": None,
                        "list_status": "L",
                    },
                ],
                schema={
                    "symbol": pl.String,
                    "name": pl.String,
                    "industry": pl.String,
                    "list_date": pl.String,
                    "delist_date": pl.String,
                    "list_status": pl.String,
                },
            ).write_parquet(aux_dir / "stock_list_full.parquet")

            # 无 aux/stock_st 且无 aux/price_limits 且 st_syms 非空 -> 回退静态名并追加明确中文告警
            panel_no_st = load_history_panel(settings, start_date=days[0], end_date=days[-1])
            self.assertEqual(panel_no_st.coverage.price_limits_source, "inferred_from_prev_close")
            self.assertTrue(
                any("stock_st" in w and "静态" in w and "5%" in w for w in panel_no_st.coverage.coverage_warnings),
                msg=str(panel_no_st.coverage.coverage_warnings),
            )
            lu_no_st = panel_no_st.bars_df.filter(
                (pl.col("symbol") == "600002.SH") & (pl.col("trade_date") == days[1].isoformat())
            )["limit_up"][0]
            self.assertEqual(lu_no_st, 10.50)

            # 写入 aux/stock_st（即使仅含 600001.SH 或 600002.SH 的未来 ST 行）
            pl.DataFrame(
                [
                    {
                        "symbol": "600001.SH",
                        "name": "正常甲",
                        "start_date": "2010-01-01",
                        "end_date": None,
                        "ann_date": "2010-01-01",
                        "change_reason": "其他",
                        "is_st": False,
                        "is_delisting_period": False,
                        "is_risk_warning": False,
                    }
                ],
                schema={
                    "symbol": pl.String,
                    "name": pl.String,
                    "start_date": pl.String,
                    "end_date": pl.String,
                    "ann_date": pl.String,
                    "change_reason": pl.String,
                    "is_st": pl.Boolean,
                    "is_delisting_period": pl.Boolean,
                    "is_risk_warning": pl.Boolean,
                },
            ).write_parquet(aux_dir / "stock_st.parquet")

            # 全量与按单股 symbols=["600002.SH"] 加载均不回退静态 ST，且不报静态 ST 回退告警
            for sym_arg in (None, ["600002.SH"]):
                panel_with_st = load_history_panel(settings, start_date=days[0], end_date=days[-1], symbols=sym_arg)
                lu_val = panel_with_st.bars_df.filter(
                    (pl.col("symbol") == "600002.SH") & (pl.col("trade_date") == days[1].isoformat())
                )["limit_up"][0]
                self.assertEqual(lu_val, 11.00, msg=f"symbols={sym_arg}")
                self.assertFalse(
                    any("stock_st" in w and "静态" in w for w in panel_with_st.coverage.coverage_warnings),
                    msg=str(panel_with_st.coverage.coverage_warnings),
                )

    def test_attach_price_limits_zero_cent_parity_with_estimate_price_limits(self) -> None:
        # 1) 重点半厘边界价位 + 非法 prev_close 守卫（绝不静默填零）
        edge_prices = [10.05, 10.15, 10.35, 10.55, 3.35, 10.10, 0.01, 0.05, 19.95, 99.95, 2627.88]
        # 2) 广覆盖 0.01..500.00（前 50 元逐分 5,000 点 + 50.05..500.00 全量 0.05 步长 9,000 点，覆盖全部半厘边界）
        sweep_prices = [round(i / 100.0, 2) for i in range(1, 5001)] + [
            round(i / 100.0, 2) for i in range(5005, 50001, 5)
        ]
        all_prices = sorted(set(edge_prices + sweep_prices))

        # 覆盖四档比例：5% (ST)、10% (主板非ST)、20% (科创板/创业板)、30% (北交所)
        board_specs = [
            ("600001.SH", "ST样本", "2025-01-15", True),   # 5%
            ("600002.SH", "主板样本", "2025-01-15", False), # 10%
            ("688001.SH", "科创样本", "2025-01-15", False), # 20%
            ("920001.BJ", "北交样本", "2025-01-15", False), # 30%
        ]
        st_df = pl.DataFrame(
            [
                {
                    "symbol": "600001.SH",
                    "start_date": "2020-01-01",
                    "end_date": None,
                    "is_st": True,
                }
            ],
            schema={"symbol": pl.String, "start_date": pl.String, "end_date": pl.String, "is_st": pl.Boolean},
        )

        rows = [
            {"symbol": sym, "trade_date": td, "prev_close": px}
            for sym, _, td, _ in board_specs
            for px in all_prices
        ]
        # 附加异常 prev_close 校验保持 null
        invalid_pcs = [None, 0.0, -5.0, float("nan"), float("inf")]
        for idx, bad_px in enumerate(invalid_pcs):
            rows.append({"symbol": "600002.SH", "trade_date": f"2025-02-{idx + 1:02d}", "prev_close": bad_px})

        bars_df = pl.DataFrame(rows)
        out_df, _ = _attach_price_limits(bars_df, None, set(), aux_stock_st_df=st_df)

        # 验证异常 prev_close 全为 None
        invalid_out = out_df.filter(pl.col("trade_date").str.starts_with("2025-02-"))
        self.assertEqual(invalid_out.height, len(invalid_pcs))
        self.assertEqual(invalid_out["limit_up"].null_count(), len(invalid_pcs))
        self.assertEqual(invalid_out["limit_down"].null_count(), len(invalid_pcs))

        # 验证所有 4 个板块 x 14,000+ 价位（总计 >56,000 组涨跌停价）与 estimate_price_limits 零分误差完全一致
        name_by_sym = {sym: nm for sym, nm, _, _ in board_specs}
        valid_out = out_df.filter(pl.col("trade_date") == "2025-01-15")
        checked = 0
        for sym, td, pc, lu, ld in valid_out.select(
            ["symbol", "trade_date", "prev_close", "limit_up", "limit_down"]
        ).iter_rows():
            ref_lu, ref_ld = estimate_price_limits(sym, pc, td, name=name_by_sym[sym])
            self.assertEqual(lu, ref_lu, msg=f"limit_up mismatch: sym={sym} pc={pc} got={lu} expected={ref_lu}")
            self.assertEqual(ld, ref_ld, msg=f"limit_down mismatch: sym={sym} pc={pc} got={ld} expected={ref_ld}")
            checked += 1
        self.assertGreater(checked, 50_000)

        # 显式核对已知 IEEE-754 浮点半厘陷阱样本（10% 主板、5% ST、30% 北交所）
        main_10_map = {
            pc: (lu, ld)
            for pc, lu, ld in valid_out.filter(pl.col("symbol") == "600002.SH")
            .select(["prev_close", "limit_up", "limit_down"])
            .iter_rows()
        }
        self.assertEqual(main_10_map[10.05], (11.06, 9.05))
        self.assertEqual(main_10_map[10.15], (11.17, 9.14))
        self.assertEqual(main_10_map[10.35], (11.39, 9.32))
        self.assertEqual(main_10_map[10.55], (11.61, 9.50))
        self.assertEqual(main_10_map[3.35], (3.69, 3.02))

        st_5_map = {
            pc: (lu, ld)
            for pc, lu, ld in valid_out.filter(pl.col("symbol") == "600001.SH")
            .select(["prev_close", "limit_up", "limit_down"])
            .iter_rows()
        }
        self.assertEqual(st_5_map[10.10], (10.61, 9.60))
        self.assertEqual(st_5_map[10.30], (10.82, 9.79))

        bj_30_map = {
            pc: (lu, ld)
            for pc, lu, ld in valid_out.filter(pl.col("symbol") == "920001.BJ")
            .select(["prev_close", "limit_up", "limit_down"])
            .iter_rows()
        }
        self.assertEqual(bj_30_map[10.05], (13.07, 7.04))


class TestBackfillStockStDefaultStart(unittest.TestCase):
    def test_fresh_workspace_defaults_to_1990_01_01_and_incremental_uses_max_minus_30d(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            calls: list[dict[str, str]] = []

            def fake_fetcher(ds: str, _st: Settings, **kwargs) -> DataResult:
                self.assertEqual(ds, "namechange")
                calls.append({"start": str(kwargs["start"]), "end": str(kwargs["end"])})
                now_dt = datetime(2026, 12, 3, 16, 0, tzinfo=SHANGHAI)
                if len(calls) == 1:
                    return DataResult(
                        dataset="namechange",
                        source="tushare",
                        endpoint="namechange",
                        requested_at=now_dt,
                        records=[
                            {
                                "ts_code": "600000.SH",
                                "name": "浦发银行",
                                "start_date": "19991110",
                                "end_date": None,
                                "ann_date": "19991110",
                                "change_reason": "其他",
                            },
                            {
                                "ts_code": "600000.SH",
                                "name": "*ST浦发测试",
                                "start_date": "20240601",
                                "end_date": None,
                                "ann_date": "20240531",
                                "change_reason": "ST",
                            },
                        ],
                    )
                return DataResult(
                    dataset="namechange",
                    source="tushare",
                    endpoint="namechange",
                    requested_at=now_dt,
                    records=[],
                )

            # 1) 全新工作区（无已有 stock_st.parquet 且未传 start_date）默认起点必须为 1990-01-01
            summary1 = backfill_stock_st(settings, end_date="2026-12-31", fetcher=fake_fetcher)
            self.assertEqual(calls[0]["start"], "1990-01-01")
            self.assertEqual(summary1["rows"], 2)

            st_df = pl.read_parquet(settings.path("data") / "history" / "aux" / "stock_st.parquet").sort("start_date")
            rows = st_df.to_dicts()
            self.assertEqual(rows[0]["start_date"], "1999-11-10")
            self.assertEqual(rows[0]["end_date"], "2024-05-31")
            self.assertFalse(rows[0]["is_st"])
            self.assertEqual(rows[1]["start_date"], "2024-06-01")
            self.assertTrue(rows[1]["is_st"])

            # 2) 已有 stock_st.parquet 时增量回填沿用 max_existing_start - 30 天
            backfill_stock_st(settings, end_date="2026-12-31", fetcher=fake_fetcher)
            self.assertEqual(calls[1]["start"], "2024-05-02")


class TestEndToEndPhysicalTruncationPITInvariance(unittest.TestCase):
    """Qlib tests/test_pit.py 风格端到端物理截断与未来变异 PIT 不变性验证。"""

    def _build_three_workspaces(
        self,
        base_dir: Path,
    ) -> tuple[Settings, Settings, Settings, list[date], int, int, list[str]]:
        days = _make_weekdays(date(2025, 1, 2), 45)
        start_idx = 20
        cut_idx = 32
        t_cut = days[cut_idx].isoformat()

        # 12 只在 <= T_cut 活跃的标的 + 1 只仅在 > T_cut 上市的新股 600099.SH
        active_syms = [
            "600001.SH",  # <= T_cut 正常；> T_cut 戴帽 *ST（C 中同时篡改静态名与退市日）+ 未来大幅拆股
            "600002.SH",  # <= T_cut 有预热期内分红送转（days[24]）+ 未来除权（days[36]）
            "600003.SH",  # <= T_cut 存在 ann_date <= T_cut < f_ann_date 延迟披露财报 + 未来重述
            "600004.SH",  # <= T_cut 窗口内存在重述（days[26] 公告）用于验证冷却期 PIT 生效
            "600005.SH",
            "600006.SH",
            "600007.SH",
            "600008.SH",
            "600009.SH",
            "600010.SH",  # 正常 -> ST (days[25..29]) -> 退市整理期 (days[30..31]) -> 退市 (days[31])
            "600011.SH",  # > T_cut 行业变更（SW 切换）
            "600012.SH",  # days[28] 停牌一天，验证停牌缺数一致性
        ]
        future_ipo_sym = "600099.SH"

        ind_map = {
            "600001.SH": ("801780.SI", "银行"),
            "600002.SH": ("801780.SI", "银行"),
            "600003.SH": ("801780.SI", "银行"),
            "600004.SH": ("801780.SI", "银行"),
            "600005.SH": ("801080.SI", "电子"),
            "600006.SH": ("801080.SI", "电子"),
            "600007.SH": ("801080.SI", "电子"),
            "600008.SH": ("801080.SI", "电子"),
            "600009.SH": ("801120.SI", "食品饮料"),
            "600010.SH": ("801120.SI", "食品饮料"),
            "600011.SH": ("801120.SI", "食品饮料"),
            "600012.SH": ("801120.SI", "食品饮料"),
            future_ipo_sym: ("801080.SI", "电子"),
        }

        def _populate(mode: str) -> Settings:
            assert mode in ("full", "truncated", "mutated_future")
            ws_settings = _make_settings(base_dir / mode)
            daily_rows: list[dict] = []
            dm_rows: list[dict] = []

            day_range = range(cut_idx + 1) if mode == "truncated" else range(len(days))
            for di in day_range:
                d = days[di]
                td = d.isoformat()
                is_future = di > cut_idx
                for si, sym in enumerate(active_syms):
                    # 600010.SH 在 days[31] 后退市无行情
                    if sym == "600010.SH" and di > 31:
                        continue
                    # 600012.SH 在 days[28] 停牌
                    if sym == "600012.SH" and di == 28:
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

                    # 构造有区分度的趋势与波段，确保策略与缓冲调仓在 <= T_cut 真实发生多笔买卖
                    slope = 0.0085 if si % 3 == 0 else (0.0055 if si % 3 == 1 else 0.0035)
                    wave = 0.015 if (di + si) % 4 == 0 else -0.005
                    px = round((10.0 + si * 0.75) * (1.0 + slope * di + wave), 2)
                    # 600002.SH 在 days[24] 除权（10送2派0.5），不复权价按除权比例下调
                    if sym == "600002.SH" and di >= 24:
                        px = round(px / 1.2, 2)
                    vol = 1_500_000.0 + si * 120_000.0 + di * 5_000.0
                    if mode == "mutated_future" and is_future:
                        px = round(px * (10.0 if si % 2 == 0 else 0.1), 2)
                        vol = vol * 100.0
                    op = round(max(0.5, px * 0.996), 2)
                    hi = round(max(op, px) * 1.018, 2)
                    lo = round(min(op, px) * 0.985, 2)
                    daily_rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": op,
                            "high_price": hi,
                            "low_price": lo,
                            "close_price": px,
                            "volume": vol,
                            "turnover": round(px * vol, 2),
                        }
                    )

                    # 第 25 天后反转部分标的换手率排名，触发缓冲区内持仓调出与补位
                    if di < 25:
                        to_v = 1.0 + si * 0.45
                    else:
                        to_v = 6.5 - si * 0.45
                    tmv = float((si + 2) * 1e10)
                    pb_v = round(1.2 + si * 0.15, 4)
                    if mode == "mutated_future" and is_future:
                        to_v = 50.0 + si * 5.0
                        tmv = tmv * 50.0
                        pb_v = 99.0
                    dm_rows.append(
                        {
                            "symbol": sym,
                            "trade_date": td,
                            "turnover_rate": round(max(0.25, to_v), 4),
                            "volume_ratio": 1.1,
                            "pe_ttm": 12.0 + si,
                            "pb": pb_v,
                            "total_mv": tmv,
                            "float_mv": tmv * 0.8,
                            "total_share": 1e9,
                            "float_share": 8e8,
                        }
                    )

                # 未来新股 600099.SH 仅在 > T_cut 出现
                if is_future and mode != "truncated":
                    f_px = 88.0 if mode == "mutated_future" else 18.0
                    daily_rows.append(
                        {
                            "thscode": future_ipo_sym,
                            "date_ms": _ms(d),
                            "open_price": f_px,
                            "high_price": round(f_px * 1.05, 2),
                            "low_price": round(f_px * 0.95, 2),
                            "close_price": f_px,
                            "volume": 2_000_000.0,
                            "turnover": round(f_px * 2_000_000.0, 2),
                        }
                    )
                    dm_rows.append(
                        {
                            "symbol": future_ipo_sym,
                            "trade_date": td,
                            "turnover_rate": 3.0,
                            "volume_ratio": 1.0,
                            "pe_ttm": 20.0,
                            "pb": 2.0,
                            "total_mv": 2e10,
                            "float_mv": 1e10,
                            "total_share": 1e9,
                            "float_share": 5e8,
                        }
                    )

            # 除权事件：days[24] 位于 <= T_cut；days[36] 位于 > T_cut（mutated_future 中极度放大）
            adj_rows: list[dict] = [
                {
                    "thscode": "600002.SH",
                    "ex_date_ms": _ms(days[24]),
                    "dividend_per_share": 0.50,
                    "per_share_bonus": 0.20,
                    "allotment_ratio": 0.0,
                    "allotment_price": 0.0,
                }
            ]
            if mode != "truncated":
                adj_rows.append(
                    {
                        "thscode": "600001.SH",
                        "ex_date_ms": _ms(days[36]),
                        "dividend_per_share": 5.0 if mode == "mutated_future" else 0.8,
                        "per_share_bonus": 5.0 if mode == "mutated_future" else 0.5,
                        "allotment_ratio": 0.0,
                        "allotment_price": 0.0,
                    }
                )
                adj_rows.append(
                    {
                        "thscode": "600002.SH",
                        "ex_date_ms": _ms(days[38]),
                        "dividend_per_share": 2.5 if mode == "mutated_future" else 0.3,
                        "per_share_bonus": 2.0 if mode == "mutated_future" else 0.1,
                        "allotment_ratio": 0.0,
                        "allotment_price": 0.0,
                    }
                )

            _write_daily_and_adj(ws_settings.root, daily_rows, adj_rows)
            aux_dir = ws_settings.path("data") / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            (aux_dir / "daily_metrics").mkdir(parents=True, exist_ok=True)
            pl.DataFrame(dm_rows).write_parquet(aux_dir / "daily_metrics" / "year=2025.parquet")

            cal_days = [days[i].isoformat() for i in day_range]
            pl.DataFrame(
                {"trade_date": cal_days, "is_open": [1] * len(cal_days)},
                schema={"trade_date": pl.String, "is_open": pl.Int8},
            ).write_parquet(aux_dir / "trade_cal.parquet")

            # stock_list_full：含退市股 600010.SH；mutated_future 中 600001.SH 静态名改为 *ST 并标为未来退市
            sl_rows: list[dict] = []
            for i, sym in enumerate(active_syms):
                nm = f"标的{i + 1:02d}"
                delist_d: str | None = None
                status = "L"
                if sym == "600010.SH":
                    nm = "退市标的10"
                    delist_d = days[31].isoformat()
                    status = "D"
                elif sym == "600001.SH" and mode != "truncated":
                    nm = "*ST未来巨变" if mode == "mutated_future" else "*ST标的01"
                    if mode == "mutated_future":
                        delist_d = days[42].isoformat()
                        status = "D"
                sl_rows.append(
                    {
                        "symbol": sym,
                        "name": nm,
                        "industry": ind_map[sym][1],
                        "list_date": "2010-01-01",
                        "delist_date": delist_d,
                        "list_status": status,
                    }
                )
            if mode != "truncated":
                sl_rows.append(
                    {
                        "symbol": future_ipo_sym,
                        "name": "未来次新",
                        "industry": "电子",
                        "list_date": days[35].isoformat(),
                        "delist_date": None,
                        "list_status": "L",
                    }
                )
            pl.DataFrame(
                sl_rows,
                schema={
                    "symbol": pl.String,
                    "name": pl.String,
                    "industry": pl.String,
                    "list_date": pl.String,
                    "delist_date": pl.String,
                    "list_status": pl.String,
                },
            ).write_parquet(aux_dir / "stock_list_full.parquet")

            # aux/stock_st：覆盖 600010.SH 正常->ST->退市整理期，以及 600001.SH 在 > T_cut 戴帽
            st_rows: list[dict] = []
            for i, sym in enumerate(active_syms):
                if sym == "600010.SH":
                    st_rows.extend(
                        [
                            {
                                "symbol": sym,
                                "name": "标的10",
                                "start_date": "2010-01-01",
                                "end_date": (days[25] - timedelta(days=1)).isoformat(),
                                "ann_date": "2010-01-01",
                                "change_reason": "其他",
                                "is_st": False,
                                "is_delisting_period": False,
                                "is_risk_warning": False,
                            },
                            {
                                "symbol": sym,
                                "name": "*ST标的10",
                                "start_date": days[25].isoformat(),
                                "end_date": (days[30] - timedelta(days=1)).isoformat(),
                                "ann_date": days[24].isoformat(),
                                "change_reason": "ST",
                                "is_st": True,
                                "is_delisting_period": False,
                                "is_risk_warning": True,
                            },
                            {
                                "symbol": sym,
                                "name": "退市标的10",
                                "start_date": days[30].isoformat(),
                                "end_date": days[31].isoformat(),
                                "ann_date": days[29].isoformat(),
                                "change_reason": "退市整理期",
                                "is_st": False,
                                "is_delisting_period": True,
                                "is_risk_warning": True,
                            },
                        ]
                    )
                elif sym == "600001.SH":
                    if mode == "truncated":
                        st_rows.append(
                            {
                                "symbol": sym,
                                "name": "标的01",
                                "start_date": "2010-01-01",
                                "end_date": None,
                                "ann_date": "2010-01-01",
                                "change_reason": "其他",
                                "is_st": False,
                                "is_delisting_period": False,
                                "is_risk_warning": False,
                            }
                        )
                    else:
                        st_rows.extend(
                            [
                                {
                                    "symbol": sym,
                                    "name": "标的01",
                                    "start_date": "2010-01-01",
                                    "end_date": (days[36] - timedelta(days=1)).isoformat(),
                                    "ann_date": "2010-01-01",
                                    "change_reason": "其他",
                                    "is_st": False,
                                    "is_delisting_period": False,
                                    "is_risk_warning": False,
                                },
                                {
                                    "symbol": sym,
                                    "name": "*ST未来巨变" if mode == "mutated_future" else "*ST标的01",
                                    "start_date": days[36].isoformat(),
                                    "end_date": None,
                                    "ann_date": days[35].isoformat(),
                                    "change_reason": "ST",
                                    "is_st": True,
                                    "is_delisting_period": False,
                                    "is_risk_warning": True,
                                },
                            ]
                        )
                else:
                    st_rows.append(
                        {
                            "symbol": sym,
                            "name": f"标的{i + 1:02d}",
                            "start_date": "2010-01-01",
                            "end_date": None,
                            "ann_date": "2010-01-01",
                            "change_reason": "其他",
                            "is_st": False,
                            "is_delisting_period": False,
                            "is_risk_warning": False,
                        }
                    )
            if mode == "mutated_future":
                # 未来新增另一只标的在 > T_cut 戴帽
                st_rows.append(
                    {
                        "symbol": "600005.SH",
                        "name": "*ST突变05",
                        "start_date": days[35].isoformat(),
                        "end_date": None,
                        "ann_date": days[34].isoformat(),
                        "change_reason": "ST",
                        "is_st": True,
                        "is_delisting_period": False,
                        "is_risk_warning": True,
                    }
                )
            pl.DataFrame(
                st_rows,
                schema={
                    "symbol": pl.String,
                    "name": pl.String,
                    "start_date": pl.String,
                    "end_date": pl.String,
                    "ann_date": pl.String,
                    "change_reason": pl.String,
                    "is_st": pl.Boolean,
                    "is_delisting_period": pl.Boolean,
                    "is_risk_warning": pl.Boolean,
                },
            ).write_parquet(aux_dir / "stock_st.parquet")

            # aux/sw_industry：600011.SH 在 > T_cut 变更行业
            sw_rows: list[dict] = []
            for sym in active_syms:
                code, ind_nm = ind_map[sym]
                if sym == "600011.SH" and mode != "truncated":
                    sw_rows.extend(
                        [
                            {
                                "symbol": sym,
                                "industry_code": code,
                                "industry_name": ind_nm,
                                "in_date": "2021-07-30",
                                "out_date": (days[37] - timedelta(days=1)).isoformat(),
                            },
                            {
                                "symbol": sym,
                                "industry_code": "801970.SI",
                                "industry_name": "环保",
                                "in_date": days[37].isoformat(),
                                "out_date": None,
                            },
                        ]
                    )
                else:
                    sw_rows.append(
                        {
                            "symbol": sym,
                            "industry_code": code,
                            "industry_name": ind_nm,
                            "in_date": "2021-07-30",
                            "out_date": None,
                        }
                    )
            pl.DataFrame(
                sw_rows,
                schema={
                    "symbol": pl.String,
                    "industry_code": pl.String,
                    "industry_name": pl.String,
                    "in_date": pl.String,
                    "out_date": pl.String,
                },
            ).write_parquet(aux_dir / "sw_industry.parquet")

            # aux/financial_events：含 ann_date / f_ann_date / public_date、窗口内重述与未来重述
            fe_rows: list[dict] = []
            for i, sym in enumerate(active_syms):
                base_prof = float((14 - i) * 4e8)
                fe_rows.append(
                    {
                        "symbol": sym,
                        "report_period": "2024-09-30",
                        "ann_date": "2024-10-25",
                        "f_ann_date": "2024-10-28",
                        "public_date": "2024-10-28",
                        "effective_date": "2024-10-29",
                        "ttm_effective_date": "2024-10-29",
                        "deducted_profit_ttm": base_prof,
                        "net_profit_attr_p_ttm": base_prof * 1.05,
                        "revenue_ttm": 1.2e10 + i * 5e8,
                        "ocf_ttm": base_prof * 1.15,
                        "equity_attr_p": 6e9 + i * 2e8,
                        "roe_ttm": round(12.0 + (12 - i) * 0.6, 2),
                        "revenue_yoy": round(8.0 + i * 0.5, 2),
                        "debt_to_assets": round(40.0 + i, 2),
                        "earnings_cash_content_ttm": 1.15,
                    }
                )
            # 窗口内（<= T_cut）对 600004.SH 的真实重述（公告日 days[26] -> 生效日 days[27]）
            fe_rows.append(
                {
                    "symbol": "600004.SH",
                    "report_period": "2024-09-30",
                    "ann_date": days[26].isoformat(),
                    "f_ann_date": days[26].isoformat(),
                    "public_date": days[26].isoformat(),
                    "effective_date": days[27].isoformat(),
                    "ttm_effective_date": days[27].isoformat(),
                    "deducted_profit_ttm": 3.0e9,
                    "net_profit_attr_p_ttm": 3.1e9,
                    "revenue_ttm": 1.35e10,
                    "ocf_ttm": 3.2e9,
                    "equity_attr_p": 6.6e9,
                    "roe_ttm": 11.5,
                    "revenue_yoy": 9.5,
                    "debt_to_assets": 43.0,
                    "earnings_cash_content_ttm": 1.05,
                }
            )
            if mode != "truncated":
                # 600003.SH：ann_date <= T_cut 但 f_ann_date/public_date > T_cut -> 在 <= T_cut 严禁可见
                fe_rows.append(
                    {
                        "symbol": "600003.SH",
                        "report_period": "2024-12-31",
                        "ann_date": days[26].isoformat(),
                        "f_ann_date": days[35].isoformat(),
                        "public_date": days[35].isoformat(),
                        "effective_date": days[36].isoformat(),
                        "ttm_effective_date": days[36].isoformat(),
                        "deducted_profit_ttm": 9.9e10 if mode == "mutated_future" else 6.0e9,
                        "net_profit_attr_p_ttm": 9.9e10 if mode == "mutated_future" else 6.2e9,
                        "revenue_ttm": 8.0e10,
                        "ocf_ttm": 8.0e9,
                        "equity_attr_p": 2.0e10,
                        "roe_ttm": 88.0 if mode == "mutated_future" else 22.0,
                        "revenue_yoy": 95.0 if mode == "mutated_future" else 25.0,
                        "debt_to_assets": 20.0,
                        "earnings_cash_content_ttm": 1.3,
                    }
                )
                # 600001.SH / 600002.SH：> T_cut 发生的未来财报重述，严禁反向污染 <= T_cut 指标或冷却期
                for r_sym in ("600001.SH", "600002.SH"):
                    fe_rows.append(
                        {
                            "symbol": r_sym,
                            "report_period": "2024-09-30",
                            "ann_date": days[36].isoformat(),
                            "f_ann_date": days[36].isoformat(),
                            "public_date": days[36].isoformat(),
                            "effective_date": days[37].isoformat(),
                            "ttm_effective_date": days[37].isoformat(),
                            "deducted_profit_ttm": 1.0e11 if mode == "mutated_future" else 2.5e9,
                            "net_profit_attr_p_ttm": 1.0e11 if mode == "mutated_future" else 2.6e9,
                            "revenue_ttm": 5.0e10,
                            "ocf_ttm": 5.0e9,
                            "equity_attr_p": 1.0e10,
                            "roe_ttm": 99.0 if mode == "mutated_future" else 18.0,
                            "revenue_yoy": 150.0 if mode == "mutated_future" else 15.0,
                            "debt_to_assets": 15.0,
                            "earnings_cash_content_ttm": 1.4,
                        }
                    )

            fe_schema = {
                "symbol": pl.String,
                "report_period": pl.String,
                "ann_date": pl.String,
                "f_ann_date": pl.String,
                "public_date": pl.String,
                "effective_date": pl.String,
                "ttm_effective_date": pl.String,
                "deducted_profit_ttm": pl.Float64,
                "net_profit_attr_p_ttm": pl.Float64,
                "revenue_ttm": pl.Float64,
                "ocf_ttm": pl.Float64,
                "equity_attr_p": pl.Float64,
                "roe_ttm": pl.Float64,
                "revenue_yoy": pl.Float64,
                "debt_to_assets": pl.Float64,
                "earnings_cash_content_ttm": pl.Float64,
            }
            pl.DataFrame(fe_rows, schema=fe_schema).write_parquet(aux_dir / "financial_events.parquet")
            return ws_settings

        ws_full = _populate("full")
        ws_trunc = _populate("truncated")
        ws_mut = _populate("mutated_future")
        return ws_full, ws_trunc, ws_mut, days, start_idx, cut_idx, active_syms

    def _make_pit_strategy_registry(self) -> StrategyRegistry:
        def screen_post_close(ctx, params):
            ep_map = ctx.factor_map("deducted_ep_ttm")
            to_map = ctx.factor_map("turnover_mean_20d")
            ret_map = ctx.factor_map("ret_20d")
            sw_map = ctx.sw_industry_map()
            raw_ep: dict[str, float] = {}
            raw_neg_to: dict[str, float] = {}
            tmvs: dict[str, float] = {}
            for rec in ctx.stock_list():
                sym = str(rec["symbol"])
                if rec.get("is_st") or rec.get("is_delisting_period") or rec.get("is_risk_warning"):
                    continue
                nm = str(rec.get("name") or "")
                if "ST" in nm.upper() or "退" in nm:
                    continue
                f_ep = ep_map.get(sym)
                f_to = to_map.get(sym)
                f_ret = ret_map.get(sym)
                dm = ctx.metrics(sym)
                if (
                    f_ep is not None
                    and f_ep.value is not None
                    and f_to is not None
                    and f_to.value is not None
                    and f_ret is not None
                    and f_ret.value is not None
                    and dm is not None
                    and dm.get("total_mv")
                ):
                    raw_ep[sym] = float(f_ep.value)
                    raw_neg_to[sym] = -float(f_to.value)
                    tmvs[sym] = float(dm["total_mv"])

            z_ep = preprocess_cross_section(raw_ep, industries=sw_map, total_mv=tmvs)
            z_to = preprocess_cross_section(raw_neg_to, industries=sw_map, total_mv=tmvs)
            common = set(z_ep) & set(z_to)
            ranked = sorted(
                [(round(0.5 * z_ep[s] + 0.5 * z_to[s], 8), s) for s in common],
                key=lambda x: (-x[0], x[1]),
            )
            top_n = int(params["max_positions"])
            buf_n = int(params["buffer_size"])
            cands = [
                CandidateItem(
                    symbol=sym,
                    name=ctx.stock_name(sym),
                    action="consider" if rk <= top_n else "watch",
                    score=sc,
                    summary=f"PIT排名#{rk}",
                    checks=(CheckEvidence("综合得分", "passed", sc, f"Top {buf_n}", "", "达标"),),
                    target_weight_pct=float(params["single_weight_pct"]),
                    rank=rk,
                    industry=sw_map.get(sym),
                )
                for rk, (sc, sym) in enumerate(ranked[:buf_n], start=1)
            ]
            return PlanResult(
                strategy_id=ctx.strategy_id,
                strategy_name="pit_invariance_strat",
                strategy_version=ctx.strategy_version,
                strategy_sha256=None,
                stage="draft",
                as_of_date=ctx.as_of_date,
                generated_at=datetime(2025, 2, 1, 15, 0, tzinfo=SHANGHAI),
                params=dict(params),
                universe_count=len(common),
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
                strategy_name="pit_invariance_strat",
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
            "id": "pit_invariance_strat",
            "name": "PIT 截断不变性验证策略",
            "version": "1.0.0",
            "visibility": "public",
            "rebalance_mode": "buffered_top_n",
            "schedule": {"draft": "post_close", "confirm": "pre_close_1450"},
            "factors": ("ret_20d", "deducted_ep_ttm", "turnover_mean_20d"),
            "datasets": ("stock_list", "daily_bars", "daily_metrics", "financial_ttm", "sw_industry", "realtime_quote"),
            "uses_ai_evidence": False,
            "params": {
                "max_positions": 4,
                "buffer_size": 6,
                "max_per_industry": 2,
                "single_weight_pct": 20.0,
            },
            "description": "验证全量、物理截断与未来变异三组历史库在 <= T_cut 上逐笔 0 分一致",
        }
        reg = StrategyRegistry()
        reg.register(
            validate_strategy(
                meta,
                screen_post_close=screen_post_close,
                confirm_before_trade=confirm_before_trade,
            )
        )
        return reg

    def _assert_bars_equal(self, df_a: pl.DataFrame, df_b: pl.DataFrame, label: str) -> None:
        self.assertEqual(df_a.columns, df_b.columns, msg=label)
        self.assertEqual(df_a.height, df_b.height, msg=label)
        float_cols = {"open", "high", "low", "close", "prev_close", "volume", "amount", "adj_factor", "adj_close", "pct_change", "limit_up", "limit_down"}
        for idx, (ra, rb) in enumerate(zip(df_a.iter_rows(named=True), df_b.iter_rows(named=True))):
            for col in df_a.columns:
                va, vb = ra[col], rb[col]
                if va is None or vb is None:
                    self.assertIsNone(va, msg=f"{label} row={idx} col={col}")
                    self.assertIsNone(vb, msg=f"{label} row={idx} col={col}")
                elif col in float_cols:
                    self.assertAlmostEqual(va, vb, places=12, msg=f"{label} row={idx} col={col}")
                else:
                    self.assertEqual(va, vb, msg=f"{label} row={idx} col={col}")

    def test_full_vs_truncated_vs_mutated_future_end_to_end_pit_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_full, ws_trunc, ws_mut, days, start_idx, cut_idx, active_syms = self._build_three_workspaces(Path(tmp))
            t_start = days[start_idx].isoformat()
            t_cut = days[cut_idx].isoformat()
            t_end = days[-1].isoformat()
            t_next = days[cut_idx + 1].isoformat()
            aux_req = ("daily_metrics", "financial_ttm")

            # 1) load_history_panel(end_date=T_cut) 在 A(full) / B(truncated) / C(mutated_future) 逐行逐列一致
            panel_a = load_history_panel(ws_full, start_date=t_start, end_date=t_cut, warmup_calendar_days=60, load_aux=aux_req)
            panel_b = load_history_panel(ws_trunc, start_date=t_start, end_date=t_cut, warmup_calendar_days=60, load_aux=aux_req)
            panel_c = load_history_panel(ws_mut, start_date=t_start, end_date=t_cut, warmup_calendar_days=60, load_aux=aux_req)
            # 二次加载验证命中派生缓存后仍完全一致
            panel_a_warm = load_history_panel(ws_full, start_date=t_start, end_date=t_cut, warmup_calendar_days=60, load_aux=aux_req)
            panel_c_warm = load_history_panel(ws_mut, start_date=t_start, end_date=t_cut, warmup_calendar_days=60, load_aux=aux_req)

            for lbl, p_other in (
                ("full_cold_vs_trunc", panel_a),
                ("mut_cold_vs_trunc", panel_c),
                ("full_warm_vs_trunc", panel_a_warm),
                ("mut_warm_vs_trunc", panel_c_warm),
            ):
                self._assert_bars_equal(p_other.bars_df, panel_b.bars_df, lbl)
                self.assertEqual(p_other.events_df.to_dicts(), panel_b.events_df.to_dicts(), msg=lbl)
                self.assertEqual(p_other.trading_days, panel_b.trading_days, msg=lbl)
                self.assertEqual(p_other.all_loaded_days, panel_b.all_loaded_days, msg=lbl)
                self.assertNotIn("600099.SH", set(p_other.bars_df["symbol"].unique().to_list()))

            # 确认 600010.SH 在 ST 期 (days[25..29]) 涨跌停按 5% 估算，此前正常日按 10%
            st_row_pre = panel_c.bars_df.filter(
                (pl.col("symbol") == "600010.SH") & (pl.col("trade_date") == days[24].isoformat())
            ).to_dicts()[0]
            st_row_in = panel_c.bars_df.filter(
                (pl.col("symbol") == "600010.SH") & (pl.col("trade_date") == days[26].isoformat())
            ).to_dicts()[0]
            self.assertEqual(
                (st_row_pre["limit_up"], st_row_pre["limit_down"]),
                estimate_price_limits("600010.SH", st_row_pre["prev_close"], days[24].isoformat(), name="标的10"),
            )
            self.assertEqual(
                (st_row_in["limit_up"], st_row_in["limit_down"]),
                estimate_price_limits("600010.SH", st_row_in["prev_close"], days[26].isoformat(), name="*ST标的10"),
            )
            # 确认 600001.SH 在 <= T_cut 尽管 C 中未来变为 *ST 且静态名被篡改，仍保持 10% 涨跌停
            s1_cut = panel_c.bars_df.filter(
                (pl.col("symbol") == "600001.SH") & (pl.col("trade_date") == t_cut)
            ).to_dicts()[0]
            self.assertEqual(
                (s1_cut["limit_up"], s1_cut["limit_down"]),
                estimate_price_limits("600001.SH", s1_cut["prev_close"], t_cut, name="标的01"),
            )

            # 2) PITMemoryFetcher 在内存包含全区间 [T_start..T_end] 时，时钟定格在 T_cut 必须与物理截断 B 完全一致
            panel_a_full_horizon = load_history_panel(ws_full, start_date=t_start, end_date=t_end, warmup_calendar_days=60, load_aux=aux_req)
            panel_c_full_horizon = load_history_panel(ws_mut, start_date=t_start, end_date=t_end, warmup_calendar_days=60, load_aux=aux_req)

            pit_a = PITMemoryFetcher(panel_a_full_horizon, execution_price_mode="close", strict_future_error=True)
            pit_b = PITMemoryFetcher(panel_b, execution_price_mode="close", strict_future_error=True)
            pit_c = PITMemoryFetcher(panel_c_full_horizon, execution_price_mode="close", strict_future_error=True)

            for pit in (pit_a, pit_b, pit_c):
                pit.set_clock(t_cut, "draft")

            # 严禁读取未来交易日
            with self.assertRaises(FutureDataLeakError):
                pit_c.get_bar(t_next, "600001.SH")
            with self.assertRaises(FutureDataLeakError):
                pit_c("daily_metrics", trade_date=t_next)
            with self.assertRaises(FutureDataLeakError):
                pit_c("financial_ttm", trade_date=t_next)

            sl_b = pit_b("stock_list").records
            self.assertNotIn("600099.SH", {r["symbol"] for r in sl_b})
            self.assertNotIn("600010.SH", {r["symbol"] for r in sl_b})  # 已在 days[31] < T_cut 退市
            dm_b = pit_b("daily_metrics", trade_date=t_cut).records
            fin_b = pit_b("financial_ttm", trade_date=t_cut).records
            pl_b = sorted(pit_b("price_limits", trade_date=t_cut).records, key=lambda r: r["symbol"])
            bars_day_b = pit_b("daily_bars", trade_date=t_cut).records
            grp_b, _ = pit_b.grouped_bars_readonly(active_syms, days[0].isoformat(), t_cut)

            # 600003.SH 的延迟 f_ann_date 2024-12-31 财报在 T_cut 不可见（仍为 2024-09-30）
            fin_b_by_sym = {r["symbol"]: r for r in fin_b}
            self.assertEqual(fin_b_by_sym["600003.SH"]["report_period"], "2024-09-30")
            # 600004.SH 在 T_cut 处于窗口内重述冷却期；600001.SH/600002.SH 的未来重述绝不触发 T_cut 冷却期
            self.assertTrue(pit_b.is_in_financial_restatement_cooldown("600004.SH", t_cut, cooldown_days=180))
            self.assertFalse(pit_b.is_in_financial_restatement_cooldown("600001.SH", t_cut, cooldown_days=180))
            self.assertFalse(pit_b.is_in_financial_restatement_cooldown("600002.SH", t_cut, cooldown_days=180))

            for lbl, pit_x in (("full_horizon", pit_a), ("mut_horizon", pit_c)):
                self.assertEqual(pit_x("stock_list").records, sl_b, msg=lbl)
                self.assertEqual(pit_x("daily_metrics", trade_date=t_cut).records, dm_b, msg=lbl)
                self.assertEqual(pit_x("financial_ttm", trade_date=t_cut).records, fin_b, msg=lbl)
                self.assertEqual(
                    sorted(pit_x("price_limits", trade_date=t_cut).records, key=lambda r: r["symbol"]),
                    pl_b,
                    msg=lbl,
                )
                self.assertEqual(pit_x("daily_bars", trade_date=t_cut).records, bars_day_b, msg=lbl)
                grp_x, _ = pit_x.grouped_bars_readonly(active_syms, days[0].isoformat(), t_cut)
                self.assertEqual(grp_x, grp_b, msg=lbl)
                for sym in active_syms:
                    self.assertEqual(pit_x.get_bar(t_cut, sym), pit_b.get_bar(t_cut, sym), msg=f"{lbl} {sym}")
                    self.assertEqual(
                        pit_x.is_in_financial_restatement_cooldown(sym, t_cut, cooldown_days=180),
                        pit_b.is_in_financial_restatement_cooldown(sym, t_cut, cooldown_days=180),
                        msg=f"{lbl} cd {sym}",
                    )
                    st_x = pit_x.get_pit_stock_st(sym, t_cut)
                    st_b = pit_b.get_pit_stock_st(sym, t_cut)
                    if st_b is None:
                        self.assertIsNone(st_x, msg=f"{lbl} st {sym}")
                    else:
                        assert st_x is not None
                        for k in ("symbol", "trade_date", "name", "is_st", "is_delisting_period", "is_risk_warning"):
                            self.assertEqual(st_x[k], st_b[k], msg=f"{lbl} st {sym}.{k}")
                    sw_x = pit_x.get_pit_sw_industry(sym, t_cut)
                    sw_b = pit_b.get_pit_sw_industry(sym, t_cut)
                    if sw_b is None:
                        self.assertIsNone(sw_x, msg=f"{lbl} sw {sym}")
                    else:
                        assert sw_x is not None
                        for k in ("symbol", "trade_date", "industry_code", "industry_name"):
                            self.assertEqual(sw_x[k], sw_b[k], msg=f"{lbl} sw {sym}.{k}")

            # 3) factors 计算在 T_cut 上三组完全一致（涵盖量价、daily_metrics、PIT 财报三大类公开因子）
            f_reg = discover_factors(ws_trunc)
            factor_ids = (
                "ret_5d",
                "ret_20d",
                "amount_mean_20d",
                "ma20_bias",
                "volatility_20d",
                "turnover_mean_20d",
                "log_market_cap",
                "book_to_market",
                "deducted_ep_ttm",
                "roe_ttm",
                "revenue_growth_ttm",
                "debt_to_assets",
            )
            f_res_a = compute_factors(factor_ids, active_syms, t_cut, registry=f_reg, fetcher=pit_a)
            f_res_b = compute_factors(factor_ids, active_syms, t_cut, registry=f_reg, fetcher=pit_b)
            f_res_c = compute_factors(factor_ids, active_syms, t_cut, registry=f_reg, fetcher=pit_c)
            for fid in factor_ids:
                for sym in active_syms:
                    fb = f_res_b.values[fid][sym]
                    for lbl, f_other in (("full", f_res_a), ("mut", f_res_c)):
                        fx = f_other.values[fid][sym]
                        if fb.value is None:
                            self.assertIsNone(fx.value, msg=f"{lbl} {fid} {sym}")
                        else:
                            self.assertIsNotNone(fx.value, msg=f"{lbl} {fid} {sym}")
                            self.assertAlmostEqual(fx.value, fb.value, places=12, msg=f"{lbl} {fid} {sym}")

            # 4) run_strategy_backtest 在 [T_start..T_cut] 上逐日净值与逐笔成交 0 分完全一致
            def _nav_sig(res) -> list[tuple]:
                return [
                    (
                        p.trading_day,
                        p.cash_cents,
                        p.market_value_cents,
                        p.equity_cents,
                        p.realized_pnl_cents,
                        p.unrealized_pnl_cents,
                        p.positions_count,
                        p.corp_actions_applied,
                        p.dividend_cash_cents,
                    )
                    for p in res.nav_series
                ]

            def _trade_sig(res) -> list[tuple]:
                return [
                    (
                        t.trading_day,
                        t.symbol,
                        t.side,
                        t.requested_shares,
                        t.filled_shares,
                        t.raw_price,
                        t.gross_cents,
                        t.slippage_cents,
                        t.commission_cents,
                        t.stamp_tax_cents,
                        t.net_cash_delta_cents,
                        t.realized_pnl_delta_cents,
                        t.reject_code,
                    )
                    for t in res.trades
                ]

            # 校验 open 撮合模式下 confirm 阶段三组同样严格隔离当日收盘并一致
            pit_open_b = PITMemoryFetcher(panel_b, execution_price_mode="open", strict_future_error=True)
            pit_open_c = PITMemoryFetcher(panel_c_full_horizon, execution_price_mode="open", strict_future_error=True)
            pit_open_b.set_clock(t_cut, "confirm")
            pit_open_c.set_clock(t_cut, "confirm")
            rt_b = pit_open_b("realtime_quote", symbols=["600001.SH", "600002.SH"]).records
            rt_c = pit_open_c("realtime_quote", symbols=["600001.SH", "600002.SH"]).records
            self.assertEqual(rt_c, rt_b)
            for rec in rt_c:
                self.assertEqual(rec["last"], rec["open"])
                self.assertEqual(rec["high"], rec["open"])
                self.assertEqual(rec["low"], rec["open"])
                self.assertIsNone(rec["volume"])
                self.assertIsNone(rec["amount"])

            s_reg = self._make_pit_strategy_registry()
            strat_kw = dict(
                start_date=t_start,
                end_date=t_cut,
                initial_cash_cents=10_000_000,
                execution_price_mode="close",
                rebalance_every_n_days=3,
                financial_restatement_cooldown_days=180,
                strategy_registry=s_reg,
            )
            sb_a = run_strategy_backtest(ws_full, "pit_invariance_strat", **strat_kw)
            sb_b = run_strategy_backtest(ws_trunc, "pit_invariance_strat", **strat_kw)
            sb_c = run_strategy_backtest(ws_mut, "pit_invariance_strat", **strat_kw)
            # 同时验证直接传入全视野 [T_start..T_end] 面板并限定 end_date=T_cut 仍 0 分一致
            sb_c_full_panel = run_strategy_backtest(
                ws_mut, "pit_invariance_strat", panel=panel_c_full_horizon, **strat_kw
            )

            self.assertGreater(sb_b.metrics.filled_orders_count, 0)
            self.assertTrue(any(t.side == "buy" and t.filled_shares > 0 for t in sb_b.trades))
            self.assertTrue(any(t.side == "sell" and t.filled_shares > 0 for t in sb_b.trades))
            self.assertTrue(any(p.corp_actions_applied > 0 for p in sb_b.nav_series))
            nav_b_sig = _nav_sig(sb_b)
            trades_b_sig = _trade_sig(sb_b)
            for lbl, sb_x in (("full", sb_a), ("mut", sb_c), ("mut_full_panel", sb_c_full_panel)):
                self.assertEqual(_nav_sig(sb_x), nav_b_sig, msg=f"strategy nav {lbl}")
                self.assertEqual(_trade_sig(sb_x), trades_b_sig, msg=f"strategy trades {lbl}")

            # 5) run_buffered_panel_backtest 在 [T_start..T_cut] 上逐日净值与逐笔成交 0 分完全一致
            buf_params = {
                "max_positions": 4,
                "buffer_size": 6,
                "max_per_industry": 2,
                "single_weight_pct": 20.0,
            }
            buf_kw = dict(
                start_date=t_start,
                end_date=t_cut,
                initial_cash_cents=10_000_000,
                execution_price_mode="close",
                rebalance_every_n_days=3,
                financial_restatement_cooldown_days=180,
                params=buf_params,
            )
            bp_a = run_buffered_panel_backtest(ws_full, **buf_kw)
            bp_b = run_buffered_panel_backtest(ws_trunc, **buf_kw)
            bp_c = run_buffered_panel_backtest(ws_mut, **buf_kw)
            bp_c_full_panel = run_buffered_panel_backtest(ws_mut, panel=panel_c_full_horizon, **buf_kw)

            self.assertGreater(bp_b.metrics.filled_orders_count, 0)
            bp_nav_b = _nav_sig(bp_b)
            bp_trades_b = _trade_sig(bp_b)
            self.assertEqual(bp_nav_b, nav_b_sig)
            self.assertEqual(bp_trades_b, trades_b_sig)
            for lbl, bp_x in (("full", bp_a), ("mut", bp_c), ("mut_full_panel", bp_c_full_panel)):
                self.assertEqual(_nav_sig(bp_x), bp_nav_b, msg=f"buffered nav {lbl}")
                self.assertEqual(_trade_sig(bp_x), bp_trades_b, msg=f"buffered trades {lbl}")

    def test_financial_events_f_ann_date_without_public_date_is_strictly_pit_gated(self) -> None:
        days = _make_weekdays(date(2025, 3, 3), 10)
        daily_rows = [
            {
                "thscode": "600001.SH",
                "date_ms": _ms(d),
                "open_price": 10.0,
                "high_price": 10.2,
                "low_price": 9.8,
                "close_price": 10.0,
                "volume": 100_000.0,
                "turnover": 1_000_000.0,
            }
            for d in days
        ]
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_daily_and_adj(settings.root, daily_rows)
            aux_dir = settings.path("data") / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "symbol": "600001.SH",
                        "report_period": "2024-09-30",
                        "ann_date": "2024-10-25",
                        "f_ann_date": "2024-10-25",
                        "public_date": None,
                        "effective_date": None,
                        "ttm_effective_date": "2024-10-26",
                        "deducted_profit_ttm": 1e8,
                        "equity_attr_p": 1e9,
                        "roe_ttm": 10.0,
                    },
                    # ann_date 早于 T_cut (days[4])，但 f_ann_date 晚于 T_cut (days[7]) 且 public_date 为空
                    {
                        "symbol": "600001.SH",
                        "report_period": "2024-12-31",
                        "ann_date": days[2].isoformat(),
                        "f_ann_date": days[7].isoformat(),
                        "public_date": None,
                        "effective_date": None,
                        "ttm_effective_date": days[8].isoformat(),
                        "deducted_profit_ttm": 9e9,
                        "equity_attr_p": 9e9,
                        "roe_ttm": 90.0,
                    },
                ],
                schema={
                    "symbol": pl.String,
                    "report_period": pl.String,
                    "ann_date": pl.String,
                    "f_ann_date": pl.String,
                    "public_date": pl.String,
                    "effective_date": pl.String,
                    "ttm_effective_date": pl.String,
                    "deducted_profit_ttm": pl.Float64,
                    "equity_attr_p": pl.Float64,
                    "roe_ttm": pl.Float64,
                },
            ).write_parquet(aux_dir / "financial_events.parquet")

            panel_cut = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[4].isoformat(),
                load_aux=("financial_ttm",),
            )
            self.assertEqual(panel_cut.aux_tables["financial_events"].height, 1)

            panel_all = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[-1].isoformat(),
                load_aux=("financial_ttm",),
            )
            pit = PITMemoryFetcher(panel_all, execution_price_mode="close", strict_future_error=True)
            pit.set_clock(days[4].isoformat(), "draft")
            rec_cut = pit("financial_ttm", trade_date=days[4].isoformat()).records
            self.assertEqual(len(rec_cut), 1)
            self.assertEqual(rec_cut[0]["report_period"], "2024-09-30")
            self.assertEqual(rec_cut[0]["roe_ttm"], 10.0)

            pit.set_clock(days[8].isoformat(), "draft")
            rec_after = pit("financial_ttm", trade_date=days[8].isoformat()).records
            self.assertEqual(len(rec_after), 1)
            self.assertEqual(rec_after[0]["report_period"], "2024-12-31")
            self.assertEqual(rec_after[0]["roe_ttm"], 90.0)


if __name__ == "__main__":
    unittest.main()
