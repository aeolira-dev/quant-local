"""backtest/data_feed.py 与 backtest/backfill.py 性能优化、派生缓存、列式 PIT 与分批落盘测试。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from backtest.backfill import (
    backfill_aux_datasets,
    backfill_board_index_bars_dc,
    backfill_by_date_dataset,
    backfill_concept_list_dc,
    backfill_concept_members_dc,
)
from backtest.data_feed import (
    FutureDataLeakError,
    PITMemoryFetcher,
    compute_global_backward_adjusted_bars,
    load_history_panel,
    resolve_pit_sw_industry,
)
from core.config import Settings
from core.market import SHANGHAI
from core.models import DataResult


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


def _write_history(
    root: Path,
    daily_rows: list[dict],
    adj_rows: list[dict] | None = None,
    delisted_adj_rows: list[dict] | None = None,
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
    if delisted_adj_rows is not None:
        pl.DataFrame(delisted_adj_rows, schema=adj_schema).write_parquet(
            hist_dir / "delisted_adjustment_events.parquet"
        )


class TestTopLevelPolarsIsolation(unittest.TestCase):
    def test_import_backtest_datafeed_backfill_zero_polars(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest, backtest.data_feed, backtest.backfill; "
                    "assert 'polars' not in sys.modules, 'polars leaked at top-level import'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestDerivedCacheHitInvalidationAndParity(unittest.TestCase):
    def _build_multi_year_rows(self) -> tuple[list[dict], list[dict], list[dict]]:
        days_2020 = _make_weekdays(date(2020, 6, 1), 15)
        days_2021 = _make_weekdays(date(2021, 5, 10), 15)
        days_2024 = _make_weekdays(date(2024, 12, 16), 10)
        days_2025 = _make_weekdays(date(2025, 1, 2), 20)
        rows: list[dict] = []
        # 600000.SH 跨越 2020/2021/2024/2025；000004.SZ 退市股仅活跃在 2020/2021
        for d in days_2020 + days_2021 + days_2024 + days_2025:
            px = 10.0 + (d.year - 2020) * 0.5 + d.day * 0.01
            rows.append(
                {
                    "thscode": "600000.SH",
                    "date_ms": _ms(d),
                    "open_price": round(px, 2),
                    "high_price": round(px * 1.02, 2),
                    "low_price": round(px * 0.98, 2),
                    "close_price": round(px * 1.01, 2),
                    "volume": 200_000.0,
                    "turnover": round(px * 200_000.0, 2),
                }
            )
        for d in days_2020 + days_2021:
            px = 8.0 + d.day * 0.02
            rows.append(
                {
                    "thscode": "000004.SZ",
                    "date_ms": _ms(d),
                    "open_price": round(px, 2),
                    "high_price": round(px * 1.02, 2),
                    "low_price": round(px * 0.98, 2),
                    "close_price": round(px, 2),
                    "volume": 100_000.0,
                    "turnover": round(px * 100_000.0, 2),
                }
            )
        adj_rows = [
            {
                "thscode": "600000.SH",
                "ex_date_ms": _ms(days_2020[5]),
                "dividend_per_share": 0.4,
                "per_share_bonus": 0.2,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            },
            {
                "thscode": "600000.SH",
                "ex_date_ms": _ms(days_2025[5]),
                "dividend_per_share": 0.5,
                "per_share_bonus": 0.0,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            },
        ]
        delisted_adj_rows = [
            {
                "thscode": "000004.SZ",
                "ex_date_ms": _ms(days_2021[3]),
                "dividend_per_share": 0.2,
                "per_share_bonus": 0.1,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            }
        ]
        return rows, adj_rows, delisted_adj_rows

    def test_derived_cache_hit_skips_old_years_and_matches_uncached_bit_exact(self) -> None:
        rows, adj_rows, del_adj_rows = self._build_multi_year_rows()
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_history(settings.root, rows, adj_rows, del_adj_rows)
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
                        "symbol": "000004.SZ",
                        "name": "退市样本",
                        "industry": "软件",
                        "list_date": "1991-01-01",
                        "delist_date": "2022-01-01",
                        "list_status": "D",
                    },
                ]
            ).write_parquet(aux_dir / "stock_list_full.parquet")

            # 首次加载：构建 _derived/adjusted_daily 缓存
            panel_cold = load_history_panel(
                settings,
                start_date="2025-01-06",
                end_date="2025-01-29",
                warmup_calendar_days=25,
            )
            cache_dir = settings.path("data") / "history" / "_derived" / "adjusted_daily"
            self.assertTrue((cache_dir / "meta.json").is_file())
            self.assertTrue((cache_dir / "mapped_events.parquet").is_file())
            for yr in (2020, 2021, 2024, 2025):
                self.assertTrue((cache_dir / f"year={yr}.parquet").is_file())

            # 基准对照：直接调用 compute_global_backward_adjusted_bars 核对后复权因子逐行一致
            ref_bars, ref_ev = compute_global_backward_adjusted_bars(
                pl.DataFrame(rows), pl.DataFrame(adj_rows + del_adj_rows)
            )
            ref_win = ref_bars.filter(
                (pl.col("trade_date") >= "2024-12-12") & (pl.col("trade_date") <= "2025-01-29")
            ).sort(["symbol", "trade_date"])

            # 二次加载（命中缓存）：验证仅扫描 2024..2025，绝不扫描 2020/2021！
            scanned_sources: list[str] = []
            orig_scan = pl.scan_parquet

            def spy_scan(source, *args, **kwargs):
                if isinstance(source, (list, tuple)):
                    scanned_sources.extend(str(s) for s in source)
                else:
                    scanned_sources.append(str(source))
                return orig_scan(source, *args, **kwargs)

            with patch("polars.scan_parquet", side_effect=spy_scan):
                panel_warm = load_history_panel(
                    settings,
                    start_date="2025-01-06",
                    end_date="2025-01-29",
                    warmup_calendar_days=25,
                )

            self.assertTrue(any("year=2025.parquet" in s for s in scanned_sources))
            self.assertFalse(any("year=2020.parquet" in s for s in scanned_sources), msg=str(scanned_sources))
            self.assertFalse(any("year=2021.parquet" in s for s in scanned_sources), msg=str(scanned_sources))
            self.assertFalse(any("daily_k" in s for s in scanned_sources), msg=str(scanned_sources))

            # 1) 缓存命中 vs 冷加载逐列逐行 bit-exact 一致，且与未缓存复权基准一致
            self.assertEqual(panel_warm.bars_df.to_dicts(), panel_cold.bars_df.to_dicts())
            self.assertEqual(panel_warm.events_df.to_dicts(), panel_cold.events_df.to_dicts())
            self.assertEqual(panel_warm.trading_days, panel_cold.trading_days)
            self.assertEqual(panel_warm.all_loaded_days, panel_cold.all_loaded_days)
            self.assertEqual(panel_warm.coverage, panel_cold.coverage)
            self.assertTrue(panel_warm.coverage.has_delisted_stocks)
            self.assertEqual(panel_warm.coverage.delisted_symbol_count, 1)
            self.assertEqual(panel_warm.coverage.total_symbols, 2)
            self.assertEqual(panel_warm.coverage.min_date, "2020-06-01")
            self.assertEqual(panel_warm.coverage.max_date, "2025-01-29")

            # 与直接 compute_global_backward_adjusted_bars 核对后复权值
            for r_warm, r_ref in zip(
                panel_warm.bars_df.select(["symbol", "trade_date", "adj_factor", "adj_close", "prev_close"]).iter_rows(named=True),
                ref_win.select(["symbol", "trade_date", "adj_factor", "adj_close", "prev_close"]).iter_rows(named=True),
            ):
                self.assertEqual(r_warm["symbol"], r_ref["symbol"])
                self.assertEqual(r_warm["trade_date"], r_ref["trade_date"])
                self.assertAlmostEqual(r_warm["adj_factor"], r_ref["adj_factor"], places=12)
                self.assertAlmostEqual(r_warm["adj_close"], r_ref["adj_close"], places=12)
                self.assertAlmostEqual(r_warm["prev_close"], r_ref["prev_close"], places=12)

            # 2) 历史截断 end_date="2021-05-20" 缓存命中与冷计算覆盖报告完全一致（不泄露 2025 max_date）
            panel_hist_hit = load_history_panel(
                settings,
                start_date="2021-05-10",
                end_date="2021-05-20",
                warmup_calendar_days=10,
            )
            self.assertEqual(panel_hist_hit.coverage.max_date, "2021-05-20")
            self.assertEqual(panel_hist_hit.coverage.delisted_symbol_count, 1)
            self.assertEqual(panel_hist_hit.events_df.height, 1)
            self.assertEqual(panel_hist_hit.events_df["symbol"][0], "000004.SZ")

            # 3) 指纹失效：修改 adjustment_events.parquet（增大分红）必须触发自动重建
            adj_path = settings.path("data") / "history" / "adjustment_events.parquet"
            adj_mod = list(adj_rows)
            adj_mod[1] = dict(adj_mod[1], dividend_per_share=2.0)
            pl.DataFrame(adj_mod).write_parquet(adj_path)
            st_now = adj_path.stat()
            os.utime(adj_path, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 5_000_000))

            panel_rebuilt = load_history_panel(
                settings,
                start_date="2025-01-06",
                end_date="2025-01-29",
                warmup_calendar_days=25,
            )
            old_last_af = panel_warm.bars_df["adj_factor"][-1]
            new_last_af = panel_rebuilt.bars_df["adj_factor"][-1]
            self.assertGreater(new_last_af, old_last_af)

            # 4) 指纹失效：修改 delisted_adjustment_events.parquet 同样触发重建
            del_path = settings.path("data") / "history" / "delisted_adjustment_events.parquet"
            del_mod = [dict(del_adj_rows[0], per_share_bonus=0.5)]
            pl.DataFrame(del_mod).write_parquet(del_path)
            st_del = del_path.stat()
            os.utime(del_path, ns=(st_del.st_atime_ns, st_del.st_mtime_ns + 5_000_000))
            panel_del_rebuilt = load_history_panel(
                settings,
                start_date="2021-05-10",
                end_date="2021-05-20",
                warmup_calendar_days=10,
            )
            self.assertAlmostEqual(float(panel_del_rebuilt.events_df["per_share_bonus"][0]), 0.5, places=6)

    def test_derived_cache_readonly_fallback_and_disappearance_heuristic_parity(self) -> None:
        # 构造 90 个交易日：600000 持续活跃，000004 在第 15 天后彻底消失（无 stock_list_full 测试启发式退市检测）
        days = _make_weekdays(date(2024, 11, 1), 90)
        rows = []
        for idx, d in enumerate(days):
            rows.append(
                {
                    "thscode": "600000.SH",
                    "date_ms": _ms(d),
                    "open_price": 10.0,
                    "high_price": 10.2,
                    "low_price": 9.8,
                    "close_price": 10.1,
                    "volume": 100_000.0,
                    "turnover": 1_000_000.0,
                }
            )
            if idx < 15:
                rows.append(
                    {
                        "thscode": "000004.SZ",
                        "date_ms": _ms(d),
                        "open_price": 5.0,
                        "high_price": 5.1,
                        "low_price": 4.9,
                        "close_price": 5.0,
                        "volume": 50_000.0,
                        "turnover": 250_000.0,
                    }
                )
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_history(settings.root, rows)

            # 模拟只读磁盘：写入缓存抛 PermissionError 时必须无崩溃优雅退回内存计算
            with patch("backtest.data_feed._atomic_write_parquet", side_effect=PermissionError("read-only disk")):
                panel_ro = load_history_panel(
                    settings,
                    start_date=days[65].isoformat(),
                    end_date=days[-1].isoformat(),
                    warmup_calendar_days=20,
                )
            self.assertTrue(panel_ro.coverage.has_delisted_stocks)
            self.assertEqual(panel_ro.coverage.delisted_symbol_count, 1)
            self.assertFalse((settings.path("data") / "history" / "_derived" / "adjusted_daily" / "meta.json").is_file())

            # 允许落盘构建缓存后再命中缓存，确认启发式退市计数与只读内存路径完全一致
            _ = load_history_panel(
                settings,
                start_date=days[65].isoformat(),
                end_date=days[-1].isoformat(),
                warmup_calendar_days=20,
            )
            panel_hit = load_history_panel(
                settings,
                start_date=days[65].isoformat(),
                end_date=days[-1].isoformat(),
                warmup_calendar_days=20,
            )
            self.assertEqual(panel_hit.coverage, panel_ro.coverage)
            self.assertEqual(panel_hit.bars_df.to_dicts(), panel_ro.bars_df.to_dicts())

    def test_lazy_read_aux_diagonal_relaxed_and_predicate_pushdown(self) -> None:
        days_24 = _make_weekdays(date(2024, 12, 20), 4)
        days_25 = _make_weekdays(date(2025, 1, 2), 4)
        all_days = days_24 + days_25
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
            for sym in ("600000.SH", "000001.SZ")
            for d in all_days
        ]
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_history(settings.root, daily_rows)
            mf_dir = settings.path("data") / "history" / "aux" / "stock_moneyflow"
            mf_dir.mkdir(parents=True, exist_ok=True)
            # 2024 文件使用 Int64 且缺 extra_col；2025 文件使用 Float64 且多 extra_col -> 检验 diagonal_relaxed
            pl.DataFrame(
                [
                    {"symbol": sym, "trade_date": d.isoformat(), "net_mf_amount": 1000}
                    for sym in ("600000.SH", "000001.SZ")
                    for d in days_24
                ]
            ).write_parquet(mf_dir / "year=2024.parquet")
            pl.DataFrame(
                [
                    {"symbol": sym, "trade_date": d.isoformat(), "net_mf_amount": 1500.5, "extra_col": 1.0}
                    for sym in ("600000.SH", "000001.SZ")
                    for d in days_25
                ]
            ).write_parquet(mf_dir / "year=2025.parquet")

            panel = load_history_panel(
                settings,
                start_date=days_25[0].isoformat(),
                end_date=days_25[2].isoformat(),
                warmup_calendar_days=15,
                symbols=["600000.SH"],
                load_aux=("stock_moneyflow",),
            )
            mf_df = panel.aux_tables["stock_moneyflow"]
            self.assertEqual(set(mf_df["symbol"].unique().to_list()), {"600000.SH"})
            self.assertTrue(all(d <= days_25[2].isoformat() for d in mf_df["trade_date"].to_list()))
            self.assertIn("extra_col", mf_df.columns)
            self.assertGreater(mf_df.height, 4)


class TestColumnarPITMemoryFetcherAndCaching(unittest.TestCase):
    def test_columnar_zero_eager_expansion_grouped_bars_and_pit_guards(self) -> None:
        days = _make_weekdays(date(2025, 2, 3), 25)
        # 220 只标的，同时覆盖小集合 (<=200) 与大截面 (>200 滑动窗口) grouped_bars_readonly 路径
        syms = [f"60{i:04d}.SH" for i in range(1, 221)]
        daily_rows = []
        mf_rows = []
        pl_rows = []
        for di, d in enumerate(days):
            td = d.isoformat()
            for si, sym in enumerate(syms):
                is_susp = (si == 0 and di == 10)
                px = round(10.0 + si * 0.05 + di * 0.1, 2)
                daily_rows.append(
                    {
                        "thscode": sym,
                        "date_ms": _ms(d),
                        "open_price": None if is_susp else px,
                        "high_price": None if is_susp else round(px * 1.03, 2),
                        "low_price": None if is_susp else round(px * 0.97, 2),
                        "close_price": None if is_susp else round(px * 1.01, 2),
                        "volume": 0.0 if is_susp else 100_000.0,
                        "turnover": 0.0 if is_susp else round(px * 100_000.0, 2),
                    }
                )
                if si < 5:
                    mf_rows.append(
                        {"symbol": sym, "trade_date": td, "net_mf_amount": float(di * 100 + si)}
                    )
                    pl_rows.append(
                        {
                            "symbol": sym,
                            "trade_date": td,
                            "prev_close": px,
                            "limit_up": round(px * 1.1, 2),
                            "limit_down": round(px * 0.9, 2),
                        }
                    )

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_history(settings.root, daily_rows)
            aux_dir = settings.path("data") / "history" / "aux"
            (aux_dir / "stock_moneyflow").mkdir(parents=True, exist_ok=True)
            (aux_dir / "price_limits").mkdir(parents=True, exist_ok=True)
            (aux_dir / "board_index_bars").mkdir(parents=True, exist_ok=True)

            pl.DataFrame(mf_rows).write_parquet(aux_dir / "stock_moneyflow" / "year=2025.parquet")
            pl.DataFrame(pl_rows).write_parquet(aux_dir / "price_limits" / "year=2025.parquet")
            pl.DataFrame(
                [
                    {
                        "board_code": bc,
                        "trade_date": d.isoformat(),
                        "open": 1000.0 + di,
                        "close": 1005.0 + di,
                    }
                    for bc in ("000300.SH", "BK1001.DC")
                    for di, d in enumerate(days)
                ]
            ).write_parquet(aux_dir / "board_index_bars" / "year=2025.parquet")
            pl.DataFrame(
                [
                    {
                        "symbol": sym,
                        "name": f"股票{i}",
                        "industry": "银行",
                        "list_date": "2010-01-01",
                        "delist_date": None,
                        "list_status": "L",
                    }
                    for i, sym in enumerate(syms)
                ]
            ).write_parquet(aux_dir / "stock_list_full.parquet")
            pl.DataFrame(
                [
                    {
                        "symbol": sym,
                        "industry_code": "801970.SI",
                        "industry_name": "环保",
                        "in_date": "2021-07-30",
                        "out_date": None,
                    }
                    for sym in syms
                ]
            ).write_parquet(aux_dir / "sw_industry.parquet")

            panel = load_history_panel(
                settings,
                start_date=days[5].isoformat(),
                end_date=days[-1].isoformat(),
                warmup_calendar_days=30,
                load_aux=("stock_moneyflow", "price_limits", "board_index_bars"),
            )
            pit = PITMemoryFetcher(panel, execution_price_mode="open", strict_future_error=True)

            # 1) 初始化零全表 Python dict 物化
            self.assertEqual(len(pit._day_bar_cache), 0)
            self.assertEqual(len(pit._day_active_bars_cache), 0)
            self.assertEqual(len(pit._single_bar_cache), 0)
            self.assertEqual(len(pit._sym_active_cache), 0)
            self.assertEqual(len(pit._bb_code_cache), 0)
            self.assertEqual(len(pit._aux_columnar["stock_moneyflow"]._day_cache), 0)
            self.assertEqual(len(pit._pl_table._day_cache), 0)

            # 2) 单条 get_bar（含停牌 bar 返回 suspended=True）与未来日期严格拦截
            pit.set_clock(days[10].isoformat(), "draft")
            b_susp = pit.get_bar(days[10].isoformat(), syms[0])
            self.assertIsNotNone(b_susp)
            assert b_susp is not None
            self.assertTrue(b_susp["suspended"])
            self.assertIsNone(b_susp["close"])

            b_act = pit.get_bar(days[10].isoformat(), syms[1])
            self.assertIsNotNone(b_act)
            assert b_act is not None
            self.assertFalse(b_act["suspended"])
            self.assertAlmostEqual(b_act["open"], 11.05, places=6)

            with self.assertRaises(FutureDataLeakError):
                pit.get_bar(days[11].isoformat(), syms[1])
            with self.assertRaises(FutureDataLeakError):
                pit("stock_moneyflow", trade_date=days[11].isoformat())
            with self.assertRaises(FutureDataLeakError):
                pit("board_index_bars", trade_date=days[11].isoformat())

            # 3) open 模式 confirm 隐藏当日 high/low/close 且 volume/amount 保持 None（绝不填零）
            pit.set_clock(days[10].isoformat(), "confirm")
            qt = pit("realtime_quote", symbols=[syms[1]]).records[0]
            self.assertEqual(qt["last"], qt["open"])
            self.assertEqual(qt["high"], qt["open"])
            self.assertEqual(qt["low"], qt["open"])
            self.assertIsNone(qt["volume"])
            self.assertIsNone(qt["amount"])
            # confirm 阶段 daily_bars / board_index_bars 仅暴露至前一日
            g_conf, _ = pit.grouped_bars_readonly(syms[:3], days[0].isoformat(), days[10].isoformat())
            self.assertEqual(g_conf[syms[1]][-1]["trade_date"], days[9].isoformat())
            bb_conf = pit("board_index_bars", symbol="000300.SH", start=days[0].isoformat(), end=days[10].isoformat())
            self.assertEqual(bb_conf.records[-1]["trade_date"], days[9].isoformat())
            self.assertEqual(pit("board_index_bars", trade_date=days[10].isoformat()).records, [])

            # 4) grouped_bars_readonly 大截面滑动窗口 (>200 标的) vs 小集合 (<=200 标的) 与防别名一致性
            pit.set_clock(days[15].isoformat(), "draft")
            g_big_1, _ = pit.grouped_bars_readonly(syms, days[5].isoformat(), days[15].isoformat())
            # 向前推进 1 天触发增量滑动窗口
            pit.set_clock(days[16].isoformat(), "draft")
            g_big_2, _ = pit.grouped_bars_readonly(syms, days[6].isoformat(), days[16].isoformat())
            # 确认 g_big_1 未被 g_big_2 滑动更新原地污染！
            self.assertEqual(g_big_1[syms[1]][0]["trade_date"], days[5].isoformat())
            self.assertEqual(g_big_1[syms[1]][-1]["trade_date"], days[15].isoformat())
            self.assertEqual(g_big_2[syms[1]][0]["trade_date"], days[6].isoformat())
            self.assertEqual(g_big_2[syms[1]][-1]["trade_date"], days[16].isoformat())
            # 停牌日 days[10] 在 syms[0] 的非停牌切片中必须被跳过
            self.assertNotIn(days[10].isoformat(), [b["trade_date"] for b in g_big_1[syms[0]]])
            # 对比小集合路径与大截面路径逐条一致
            g_small_2, _ = pit.grouped_bars_readonly(syms[:10], days[6].isoformat(), days[16].isoformat())
            for s in syms[:10]:
                self.assertEqual(g_small_2[s], g_big_2[s])

            # 5) 惰性向后兼容视图 _sym_active_dates / _sym_active_bars / _bar_by_day_sym
            self.assertEqual(len(pit._sym_active_bars), 220)
            self.assertNotIn(days[10].isoformat(), pit._sym_active_dates[syms[0]])
            self.assertTrue(pit._bar_by_day_sym[days[10].isoformat()][syms[0]]["suspended"])

            # 6) 列式重型辅表查询（stock_moneyflow / price_limits / board_index_bars）
            mf_day = pit("stock_moneyflow", trade_date=days[16].isoformat())
            self.assertEqual(len(mf_day.records), 5)
            mf_rng = pit("stock_moneyflow", symbol=syms[0], start=days[10].isoformat(), end=days[12].isoformat())
            self.assertEqual([r["trade_date"] for r in mf_rng.records], [d.isoformat() for d in days[10:13]])
            pl_day = pit("price_limits", trade_date=days[16].isoformat())
            self.assertEqual(len(pl_day.records), 5)
            bb_day = pit("board_index_bars", trade_date=days[16].isoformat())
            self.assertEqual({r["board_code"] for r in bb_day.records}, {"000300.SH", "BK1001.DC"})

            # 7) 同一日调用 stock_list + sw_industry 仅解析一次 resolve_pit_sw_industry（LRU 缓存验证）
            sw_calls = 0

            def counting_resolve(entries, td):
                nonlocal sw_calls
                sw_calls += 1
                return resolve_pit_sw_industry(entries, td)

            with patch("backtest.data_feed.resolve_pit_sw_industry", side_effect=counting_resolve):
                pit.set_clock(days[16].isoformat(), "draft")
                sl_res = pit("stock_list")
                self.assertEqual(len(sl_res.records), 220)
                self.assertEqual(sw_calls, 220)

                # 同日再查 sw_industry 和 stock_list：必须 100% 命中缓存（0 次额外调用）
                sw_res = pit("sw_industry", trade_date=days[16].isoformat())
                self.assertEqual(len(sw_res.records), 220)
                sl_res_2 = pit("stock_list")
                self.assertEqual(len(sl_res_2.records), 220)
                self.assertEqual(sw_calls, 220)

                # 连续推进 > 16 天验证缓存有界（<= 16 天）
                for d in days[5:24]:
                    pit.set_clock(d.isoformat(), "draft")
                    pit("stock_list")
                self.assertLessEqual(len(pit._sw_day_cache), 16)
                self.assertLessEqual(len(pit._stock_list_day_cache), 16)

    def test_vectorized_financial_events_index_pit_edge_cases(self) -> None:
        days = _make_weekdays(date(2025, 4, 1), 10)
        daily_rows = [
            {
                "thscode": "600000.SH",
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
            _write_history(settings.root, daily_rows)
            aux_dir = settings.path("data") / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    # 1) 正常一季报，effective_date 误填等于 ann_date -> 必须自动推迟至次日 (days[2])
                    {
                        "symbol": "600000",  # 非标准代码，验证自动规范化为 600000.SH
                        "report_period": "2025-03-31",
                        "ann_date": days[1].isoformat(),
                        "public_date": days[1].isoformat(),
                        "effective_date": days[1].isoformat(),
                        "ttm_effective_date": days[3].isoformat(),
                        "deducted_profit_ttm": 100.0,
                        "equity_attr_p": 500.0,
                        "roe_ttm": 20.0,
                        "debt_to_assets": 55.0,
                    },
                    # 2) 迟到旧报告期 2024-12-31 更正，绝不能倒退覆盖 2025-03-31
                    {
                        "symbol": "600000.SH",
                        "report_period": "2024-12-31",
                        "ann_date": days[3].isoformat(),
                        "public_date": days[3].isoformat(),
                        "effective_date": days[4].isoformat(),
                        "ttm_effective_date": days[4].isoformat(),
                        "deducted_profit_ttm": 1.0,
                        "equity_attr_p": 10.0,
                        "roe_ttm": 1.0,
                        "debt_to_assets": 99.0,
                    },
                    # 3) 同日同有效日更正 2025-03-31：保留后者最新值
                    {
                        "symbol": "600000.SH",
                        "report_period": "2025-03-31",
                        "ann_date": days[1].isoformat(),
                        "public_date": days[1].isoformat(),
                        "effective_date": days[2].isoformat(),
                        "ttm_effective_date": days[3].isoformat(),
                        "deducted_profit_ttm": 120.0,
                        "equity_attr_p": 600.0,
                        "roe_ttm": 22.0,
                        "debt_to_assets": 50.0,
                    },
                ]
            ).write_parquet(aux_dir / "financial_events.parquet")

            panel = load_history_panel(
                settings,
                start_date=days[0].isoformat(),
                end_date=days[-1].isoformat(),
                load_aux=("financial_ttm",),
            )
            pit = PITMemoryFetcher(panel, execution_price_mode="close", strict_future_error=True)

            # 公告日当日 days[1] 不可见
            pit.set_clock(days[1].isoformat(), "draft")
            self.assertEqual(pit("financial_ttm", trade_date=days[1].isoformat()).records, [])

            # 次日 days[2] 可见存量指标（且取同日更正后最新值 600.0），但 TTM 未到 ttm_effective_date 保持 None
            pit.set_clock(days[2].isoformat(), "draft")
            r2 = pit("financial_ttm", trade_date=days[2].isoformat()).records[0]
            self.assertEqual(r2["equity_attr_p"], 600.0)
            self.assertIsNone(r2["deducted_profit_ttm"])
            self.assertIsNone(r2["roe_ttm"])

            # days[3] TTM 就绪
            pit.set_clock(days[3].isoformat(), "draft")
            r3 = pit("financial_ttm", trade_date=days[3].isoformat()).records[0]
            self.assertEqual(r3["deducted_profit_ttm"], 120.0)
            self.assertEqual(r3["roe_ttm"], 22.0)

            # days[4] 迟到的 2024-12-31 更正绝不覆盖 2025-03-31
            pit.set_clock(days[4].isoformat(), "draft")
            r4 = pit("financial_ttm", trade_date=days[4].isoformat()).records[0]
            self.assertEqual(r4["report_period"], "2025-03-31")
            self.assertEqual(r4["roe_ttm"], 22.0)

            # 时钟回退至 days[2] 与单标的过滤仍保持严格 PIT 零前视
            pit.set_clock(days[2].isoformat(), "draft")
            r2_back = pit("financial_ttm", trade_date=days[2].isoformat(), symbol="600000.SH").records[0]
            self.assertEqual(r2_back["equity_attr_p"], 600.0)
            self.assertIsNone(r2_back["roe_ttm"])
            self.assertEqual(r2_back["trade_date"], days[2].isoformat())


class TestBackfillIncrementalFlushAndProgress(unittest.TestCase):
    def test_backfill_by_date_flushes_per_batch_and_survives_interruption(self) -> None:
        days = [d.isoformat() for d in _make_weekdays(date(2025, 3, 3), 8)]
        now_dt = datetime(2025, 3, 20, 16, 0, tzinfo=SHANGHAI)

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            part_path = settings.path("data") / "history" / "aux" / "daily_metrics" / "year=2025.parquet"
            mid_run_disk_dates: list[set[str]] = []
            progress_events: list[dict] = []

            def interrupting_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                td = str(kwargs["trade_date"])
                if td == days[3]:
                    # 在抓取第 4 天前，第 1..3 天应已被 flush_every_n_days=3 原子落盘！
                    self.assertTrue(part_path.is_file(), "前 3 天批次应已原子落盘")
                    on_disk = set(pl.read_parquet(part_path)["trade_date"].unique().to_list())
                    mid_run_disk_dates.append(on_disk)
                if td == days[4]:
                    raise RuntimeError("simulated mid-run interruption")
                return DataResult(
                    dataset=dataset,
                    source="mock",
                    endpoint="mock",
                    requested_at=now_dt,
                    records=[{"symbol": "600000.SH", "trade_date": td, "pe_ttm": 8.0, "pb": 0.9}],
                )

            with self.assertRaises(RuntimeError):
                backfill_by_date_dataset(
                    settings,
                    "daily_metrics",
                    days,
                    fetcher=interrupting_fetcher,
                    flush_every_n_days=3,
                    progress_callback=progress_events.append,
                )

            # 第 1 批（days[0..2]）在中断前已安全落盘
            self.assertEqual(mid_run_disk_dates, [set(days[:3])])
            saved_after_crash = set(pl.read_parquet(part_path)["trade_date"].unique().to_list())
            self.assertEqual(saved_after_crash, set(days[:3]))
            self.assertTrue(any(ev["flushed"] and ev["phase"] == "flush" for ev in progress_events))

            # 断点续传重跑：已落盘的 3 天自动跳过（0 次重复请求），仅拉取剩余 5 天
            resumed_calls: list[str] = []
            resumed_events: list[dict] = []

            def resume_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                td = str(kwargs["trade_date"])
                resumed_calls.append(td)
                return DataResult(
                    dataset=dataset,
                    source="mock",
                    endpoint="mock",
                    requested_at=now_dt,
                    records=[{"symbol": "600000.SH", "trade_date": td, "pe_ttm": 8.0, "pb": 0.9}],
                )

            summary = backfill_by_date_dataset(
                settings,
                "daily_metrics",
                days,
                fetcher=resume_fetcher,
                overwrite=False,
                flush_every_n_days=2,
                progress_callback=resumed_events.append,
            )
            self.assertEqual(resumed_calls, days[3:])
            self.assertEqual(summary["skipped_days"], 3)
            self.assertEqual(summary["fetched_days"], 5)
            self.assertEqual(summary["total_rows"], 8)
            self.assertEqual(summary["files"], [str(part_path)])
            self.assertEqual(resumed_events[-1]["phase"], "done")
            self.assertEqual(resumed_events[-1]["day_index"], 8)
            self.assertEqual(resumed_events[-1]["total_days"], 8)

    def test_backfill_concept_board_members_and_aux_datasets_batch_flush_and_callbacks(self) -> None:
        days = [d.isoformat() for d in _make_weekdays(date(2025, 5, 5), 6)]
        now_dt = datetime(2025, 5, 20, 16, 0, tzinfo=SHANGHAI)

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            events: list[dict] = []

            def mock_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                if dataset == "concept_list":
                    td = str(kwargs["trade_date"])
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="dc_index",
                        requested_at=now_dt,
                        records=[{"board_code": "BK1001.DC", "board_name": "概念甲", "board_type": "concept", "taxonomy": "dc"}],
                    )
                if dataset == "board_index_bars":
                    if kwargs.get("symbol") == "000300.SH":
                        return DataResult(
                            dataset=dataset,
                            source="mock",
                            endpoint="fuyao",
                            requested_at=now_dt,
                            records=[{"board_code": "000300.SH", "trade_date": d, "close": 4000.0 + i} for i, d in enumerate(days)],
                        )
                    td = str(kwargs["trade_date"])
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="dc_daily",
                        requested_at=now_dt,
                        records=[{"board_code": "BK1001.DC", "trade_date": td, "close": 1000.0}],
                    )
                if dataset == "concept_members":
                    td = str(kwargs["trade_date"])
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="dc_member",
                        requested_at=now_dt,
                        records=[{"board_code": "BK1001.DC", "symbol": "600000.SH", "name": "浦发", "board_type": "concept"}],
                    )
                if dataset == "trade_calendar":
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="cal",
                        requested_at=now_dt,
                        records=[{"trade_date": d} for d in days],
                    )
                return DataResult(dataset=dataset, source="mock", endpoint="mock", requested_at=now_dt, records=[])

            res = backfill_aux_datasets(
                settings,
                ["trade_cal", "concept_list", "board_index_bars", "concept_members"],
                days[0],
                days[-1],
                fetcher=mock_fetcher,
                member_snapshot_every_n_days=2,
                benchmark_indices=("000300.SH",),
                progress_callback=events.append,
                flush_every_n_days=2,
            )

            self.assertEqual(res["concept_list"]["fetched_days"], 6)
            self.assertEqual(res["concept_list"]["total_rows"], 6)
            self.assertEqual(res["board_index_bars"]["fetched_days"], 6)
            self.assertEqual(res["board_index_bars"]["benchmarks_fetched"], ["000300.SH"])
            self.assertEqual(res["board_index_bars"]["total_rows"], 12)
            self.assertEqual(res["concept_members"]["fetched_days"], 3)
            self.assertEqual(res["concept_members"]["total_rows"], 3)

            # 确认各数据集均收到进度回调及分批 flush 事件与最终 done 事件
            by_ds = {}
            for ev in events:
                by_ds.setdefault(ev["dataset"], []).append(ev)
            for ds in ("trade_cal", "concept_list", "board_index_bars", "concept_members"):
                self.assertIn(ds, by_ds)
                self.assertEqual(by_ds[ds][-1]["phase"], "done")
            for ds in ("concept_list", "board_index_bars", "concept_members"):
                self.assertTrue(any(ev["flushed"] for ev in by_ds[ds]), msg=f"{ds} 未触发分批落盘回调")


if __name__ == "__main__":
    unittest.main()
