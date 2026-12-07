"""data.history 本地 Parquet 历史库与复权计算离线测试。"""

from __future__ import annotations

from datetime import date, datetime, time
import json
from pathlib import Path
import tempfile
import unittest

import polars as pl

from core.config import Settings
from core.market import SHANGHAI
from data.history import fetch_daily_bars, is_ready, manifest, update_history
from data.http import SourceError


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _make_settings(root: Path) -> Settings:
    (root / "data").mkdir(parents=True, exist_ok=True)
    return Settings(root=root, config={}, _credentials={})


def _write_daily_k_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)


def _write_adj_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = {
        "thscode": pl.String,
        "ex_date_ms": pl.Int64,
        "dividend_per_share": pl.Float64,
        "per_share_bonus": pl.Float64,
        "allotment_ratio": pl.Float64,
        "allotment_price": pl.Float64,
    }
    pl.DataFrame(rows, schema=schema).write_parquet(path)


class HistoryStoreTests(unittest.TestCase):
    def test_full_build_incremental_merge_and_gap_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            self.assertFalse(is_ready(settings))
            self.assertIsNone(manifest(settings))

            src_dir = Path(tmp) / "src_dumps"
            full_rows = [
                {
                    "thscode": "600000.SH",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(date(2025, 12, 31)),
                    "open_price": 9.8,
                    "high_price": 10.1,
                    "low_price": 9.7,
                    "close_price": 10.0,
                    "volume": 1000.0,
                    "turnover": 10000.0,
                },
                {
                    "thscode": "600000.SH",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(date(2026, 6, 11)),
                    "open_price": 9.9,
                    "high_price": 10.1,
                    "low_price": 9.8,
                    "close_price": 10.0,
                    "volume": 2000.0,
                    "turnover": 20000.0,
                },
            ]
            adj_rows = [
                {
                    "thscode": "600000.SH",
                    "ex_date_ms": _ms(date(2026, 6, 12)),
                    "dividend_per_share": 0.5,
                    "per_share_bonus": 0.2,
                    "allotment_ratio": 0.0,
                    "allotment_price": 0.0,
                }
            ]
            _write_daily_k_parquet(src_dir / "full.parquet", full_rows)
            _write_adj_parquet(src_dir / "adj.parquet", adj_rows)

            def fake_dl_full(kind: str, dest: Path) -> int:
                mapping = {"daily-k": src_dir / "full.parquet", "adjustment-factors": src_dir / "adj.parquet"}
                data = mapping[kind].read_bytes()
                dest.write_bytes(data)
                return len(data)

            summary = update_history(
                settings,
                download=fake_dl_full,
                now=datetime(2026, 6, 11, 16, 0, tzinfo=SHANGHAI),
            )
            self.assertEqual(summary["mode"], "full")
            self.assertEqual(summary["rows"], 2)
            self.assertEqual(summary["symbols"], 1)
            self.assertEqual(summary["min_date"], "2025-12-31")
            self.assertEqual(summary["max_date"], "2026-06-11")
            self.assertTrue(is_ready(settings))
            self.assertTrue((settings.path("data") / "history" / "daily_k" / "year=2025.parquet").is_file())
            self.assertTrue((settings.path("data") / "history" / "daily_k" / "year=2026.parquet").is_file())
            self.assertEqual(list((settings.path("data") / "history" / "_downloads").iterdir()), [])

            # Incremental: overlaps 2026-06-11 (changed close 10.0 -> 10.0, unchanged) + 2026-06-12 (new) + 2025-12-31 (changed volume)
            inc_rows = [
                {
                    "thscode": "600000.SH",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(date(2026, 6, 11)),
                    "open_price": 9.9,
                    "high_price": 10.1,
                    "low_price": 9.8,
                    "close_price": 10.0,
                    "volume": 2500.0,  # changed!
                    "turnover": 20000.0,
                },
                {
                    "thscode": "600000.SH",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(date(2026, 6, 12)),
                    "open_price": 8.0,
                    "high_price": 8.2,
                    "low_price": 7.8,
                    "close_price": 8.0,
                    "volume": 3000.0,
                    "turnover": 24000.0,
                },
            ]
            _write_daily_k_parquet(src_dir / "inc.parquet", inc_rows)

            def fake_dl_inc(kind: str, dest: Path) -> int:
                mapping = {"daily-k-10d": src_dir / "inc.parquet", "adjustment-factors": src_dir / "adj.parquet"}
                data = mapping[kind].read_bytes()
                dest.write_bytes(data)
                return len(data)

            inc_summary = update_history(
                settings,
                download=fake_dl_inc,
                now=datetime(2026, 6, 12, 16, 0, tzinfo=SHANGHAI),
            )
            self.assertEqual(inc_summary["mode"], "incremental")
            self.assertEqual(inc_summary["rows"], 3)
            self.assertEqual(inc_summary["replaced_rows"], 1)
            self.assertEqual(inc_summary["changed_rows"], 1)
            self.assertEqual(inc_summary["max_date"], "2026-06-12")

            # Verify hand calculation and all 3 fetch shapes
            res_sym = fetch_daily_bars({"symbol": "600000.SH", "start": "2026-06-11", "end": "2026-06-12"}, settings)
            self.assertEqual(res_sym.status, "ok")
            self.assertEqual(len(res_sym.records), 2)
            expected_ref = 9.5 / 1.2
            expected_r = 10.0 / expected_ref
            self.assertAlmostEqual(res_sym.records[1]["prev_close"], expected_ref, places=6)
            self.assertAlmostEqual(res_sym.records[1]["adj_factor"], expected_r, places=6)
            self.assertEqual(
                res_sym.records[1]["pct_change"],
                round(((8.0 * expected_r) / 10.0 - 1.0) * 100.0, 4),
            )

            res_syms = fetch_daily_bars(
                {"symbols": ["600000.SH", "000001.SZ"], "start": "2026-06-12", "end": "2026-06-15"},
                settings,
            )
            self.assertEqual(len(res_syms.records), 1)
            gap_codes = {(g.code, g.symbol) for g in res_syms.gaps}
            self.assertIn(("HISTORY_COVERAGE", None), gap_codes)
            self.assertIn(("NO_DATA", "000001.SZ"), gap_codes)

            res_date = fetch_daily_bars({"trade_date": "2026-06-12"}, settings)
            self.assertEqual(len(res_date.records), 1)
            self.assertAlmostEqual(res_date.records[0]["prev_close"], expected_ref, places=6)

            # Gap between manifest max_date (2026-06-12) and inc_min_date (2026-06-20) triggers full rebuild
            gap_inc_rows = [
                {
                    **inc_rows[1],
                    "date_ms": _ms(date(2026, 6, 20)),
                }
            ]
            _write_daily_k_parquet(src_dir / "gap_inc.parquet", gap_inc_rows)
            _write_daily_k_parquet(src_dir / "full2.parquet", full_rows + gap_inc_rows)

            def fake_dl_gap(kind: str, dest: Path) -> int:
                mapping = {
                    "daily-k-10d": src_dir / "gap_inc.parquet",
                    "daily-k": src_dir / "full2.parquet",
                    "adjustment-factors": src_dir / "adj.parquet",
                }
                data = mapping[kind].read_bytes()
                dest.write_bytes(data)
                return len(data)

            gap_summary = update_history(settings, download=fake_dl_gap)
            self.assertEqual(gap_summary["mode"], "full")
            self.assertEqual(gap_summary["max_date"], "2026-06-20")

    def test_validation_failures_preserve_existing_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            src_dir = Path(tmp) / "src"
            valid_row = {
                "thscode": "600000.SH",
                "currency": "CNY",
                "interval": "1d",
                "adjusted": "none",
                "date_ms": _ms(date(2026, 6, 11)),
                "open_price": 10.0,
                "high_price": 10.2,
                "low_price": 9.9,
                "close_price": 10.0,
                "volume": 1000.0,
                "turnover": 10000.0,
            }
            _write_daily_k_parquet(src_dir / "valid.parquet", [valid_row])
            _write_adj_parquet(src_dir / "adj.parquet", [])

            update_history(
                settings,
                download=lambda k, d: d.write_bytes((src_dir / ("valid.parquet" if k == "daily-k" else "adj.parquet")).read_bytes()),
            )
            before_manifest = manifest(settings)

            # 1) adjusted != none, 2) duplicate keys, 3) missing column
            bad_cases = [
                [{**valid_row, "adjusted": "forward"}],
                [valid_row, valid_row],
            ]
            for bad_rows in bad_cases:
                _write_daily_k_parquet(src_dir / "bad.parquet", bad_rows)
                with self.assertRaises(SourceError) as ctx:
                    update_history(
                        settings,
                        download=lambda k, d: d.write_bytes((src_dir / ("bad.parquet" if k == "daily-k-10d" else "adj.parquet")).read_bytes()),
                    )
                self.assertEqual(ctx.exception.code, "SOURCE_RESPONSE")
                self.assertEqual(manifest(settings), before_manifest)

            pl.DataFrame([{"thscode": "600000.SH", "date_ms": valid_row["date_ms"]}]).write_parquet(src_dir / "missing_cols.parquet")
            with self.assertRaises(SourceError) as ctx:
                update_history(
                    settings,
                    download=lambda k, d: d.write_bytes((src_dir / ("missing_cols.parquet" if k == "daily-k-10d" else "adj.parquet")).read_bytes()),
                )
            self.assertEqual(ctx.exception.code, "SOURCE_RESPONSE")
            self.assertEqual(manifest(settings), before_manifest)

    def test_delisted_adjustment_events_preserved_and_merged_deduped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            src_dir = Path(tmp) / "src"
            d1, d2 = date(2025, 6, 10), date(2025, 6, 11)
            full_rows = [
                {
                    "thscode": "600000.SH",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(d1),
                    "open_price": 10.0,
                    "high_price": 10.0,
                    "low_price": 10.0,
                    "close_price": 10.0,
                    "volume": 1000.0,
                    "turnover": 10000.0,
                },
                {
                    "thscode": "600000.SH",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(d2),
                    "open_price": 9.5,
                    "high_price": 9.5,
                    "low_price": 9.5,
                    "close_price": 9.5,
                    "volume": 1000.0,
                    "turnover": 9500.0,
                },
                {
                    "thscode": "000004.SZ",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(d1),
                    "open_price": 20.0,
                    "high_price": 20.0,
                    "low_price": 20.0,
                    "close_price": 20.0,
                    "volume": 1000.0,
                    "turnover": 20000.0,
                },
                {
                    "thscode": "000004.SZ",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(d2),
                    "open_price": 10.0,
                    "high_price": 10.0,
                    "low_price": 10.0,
                    "close_price": 10.0,
                    "volume": 1000.0,
                    "turnover": 10000.0,
                },
            ]
            official_adj = [
                {
                    "thscode": "600000.SH",
                    "ex_date_ms": _ms(d2),
                    "dividend_per_share": 0.5,
                    "per_share_bonus": 0.0,
                    "allotment_ratio": 0.0,
                    "allotment_price": 0.0,
                }
            ]
            _write_daily_k_parquet(src_dir / "full.parquet", full_rows)
            _write_adj_parquet(src_dir / "adj.parquet", official_adj)

            hist_dir = settings.path("data") / "history"
            delisted_path = hist_dir / "delisted_adjustment_events.parquet"
            # 含一条退市股事件 + 一条与主表同键的重复事件（主表应优先）
            _write_adj_parquet(
                delisted_path,
                [
                    {
                        "thscode": "000004.SZ",
                        "ex_date_ms": _ms(d2),
                        "dividend_per_share": 0.0,
                        "per_share_bonus": 1.0,
                        "allotment_ratio": 0.0,
                        "allotment_price": 0.0,
                    },
                    {
                        "thscode": "600000.SH",
                        "ex_date_ms": _ms(d2),
                        "dividend_per_share": 9.9,
                        "per_share_bonus": 0.0,
                        "allotment_ratio": 0.0,
                        "allotment_price": 0.0,
                    },
                ],
            )
            before_bytes = delisted_path.read_bytes()

            update_history(
                settings,
                download=lambda k, d: d.write_bytes((src_dir / ("full.parquet" if k == "daily-k" else "adj.parquet")).read_bytes()),
            )
            # update_history 不得修改或删除 delisted_adjustment_events.parquet
            self.assertTrue(delisted_path.is_file())
            self.assertEqual(delisted_path.read_bytes(), before_bytes)

            # 退市股应用补充除权（1送1 -> prev_close=10.0, adj_factor=2.0）
            res_del = fetch_daily_bars({"symbol": "000004.SZ", "start": "2025-06-10", "end": "2025-06-11"}, settings)
            self.assertEqual(len(res_del.records), 2)
            self.assertAlmostEqual(res_del.records[1]["prev_close"], 10.0, places=6)
            self.assertAlmostEqual(res_del.records[1]["adj_factor"], 2.0, places=6)

            # 同键冲突时以官方主表（0.5 分红 -> prev_close=9.5）优先，不被补充表 9.9 覆盖
            res_off = fetch_daily_bars({"symbol": "600000.SH", "start": "2025-06-10", "end": "2025-06-11"}, settings)
            self.assertAlmostEqual(res_off.records[1]["prev_close"], 9.5, places=6)

    def test_same_day_distinct_adjustment_events_aggregated_without_dup_inflation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            src_dir = Path(tmp) / "src"
            d1, d2 = date(2024, 6, 26), date(2024, 6, 27)
            full_rows = [
                {
                    "thscode": "603883.SH",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(d1),
                    "open_price": 26.7,
                    "high_price": 26.8,
                    "low_price": 26.4,
                    "close_price": 26.56,
                    "volume": 1000.0,
                    "turnover": 26560.0,
                },
                {
                    "thscode": "603883.SH",
                    "currency": "CNY",
                    "interval": "1d",
                    "adjusted": "none",
                    "date_ms": _ms(d2),
                    "open_price": 19.8,
                    "high_price": 19.9,
                    "low_price": 19.1,
                    "close_price": 19.20,
                    "volume": 2000.0,
                    "turnover": 39000.0,
                },
            ]
            # 同日两条不同事件（0.16 分红 + 0.50 分红 0.30 送转）外加一条完全重复行，应合并为 (div=0.66, bonus=0.30)
            adj_rows = [
                {
                    "thscode": "603883.SH",
                    "ex_date_ms": _ms(d2),
                    "dividend_per_share": 0.16,
                    "per_share_bonus": 0.0,
                    "allotment_ratio": 0.0,
                    "allotment_price": 0.0,
                },
                {
                    "thscode": "603883.SH",
                    "ex_date_ms": _ms(d2),
                    "dividend_per_share": 0.16,
                    "per_share_bonus": 0.0,
                    "allotment_ratio": 0.0,
                    "allotment_price": 0.0,
                },
                {
                    "thscode": "603883.SH",
                    "ex_date_ms": _ms(d2),
                    "dividend_per_share": 0.50,
                    "per_share_bonus": 0.30,
                    "allotment_ratio": 0.0,
                    "allotment_price": 0.0,
                },
            ]
            _write_daily_k_parquet(src_dir / "full.parquet", full_rows)
            _write_adj_parquet(src_dir / "adj.parquet", adj_rows)
            update_history(
                settings,
                download=lambda k, d: d.write_bytes((src_dir / ("full.parquet" if k == "daily-k" else "adj.parquet")).read_bytes()),
            )
            res = fetch_daily_bars({"symbol": "603883.SH", "start": "2024-06-26", "end": "2024-06-27"}, settings)
            expected_ref = (26.56 - 0.66) / 1.30
            expected_pct = round((19.20 / expected_ref - 1.0) * 100.0, 4)
            self.assertAlmostEqual(res.records[1]["prev_close"], expected_ref, places=6)
            self.assertAlmostEqual(res.records[1]["pct_change"], expected_pct, places=4)


if __name__ == "__main__":
    unittest.main()
