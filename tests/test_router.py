"""多源路由、健康度持久化降级、快照缓存与 doctor 离线测试。"""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.config import ConfigError, Settings
from core.market import SHANGHAI
from core.models import DataResult, Gap
from data import DATASETS, DEFAULT_ORDER, doctor, fetch
from data.router import _PROBE_SPECS
from data.health import (
    claim_recovery_probe,
    cooldown_for_failures,
    health_file_path,
    health_key,
    is_cooling,
    load_health,
    order as order_by_health,
    record_failure,
    record_success,
    retry_after_seconds,
    save_health,
)
from data.http import SourceError


def _make_settings(
    root: Path,
    *,
    config: dict | None = None,
    creds: dict[str, str] | None = None,
) -> Settings:
    (root / "data").mkdir(parents=True, exist_ok=True)
    return Settings(root=root, config=config or {}, _credentials=creds or {})


def _make_result(dataset: str, source: str, records: list[dict], *, as_of: datetime | None = None) -> DataResult:
    return DataResult(
        dataset=dataset,
        source=source,
        endpoint="/mock",
        requested_at=datetime(2026, 11, 26, 15, 0, tzinfo=SHANGHAI),
        received_at=datetime(2026, 11, 26, 15, 0, 1, tzinfo=SHANGHAI),
        as_of=as_of,
        records=records,
    )


class RouterAndHealthTests(unittest.TestCase):
    def test_skips_missing_credential_and_records_gap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={})
            with patch(
                "data.sina.fetch_market_snapshot",
                return_value=_make_result("market_snapshot", "sina", [{"symbol": "600000.SH", "last": 10.7}]),
            ) as sina_mock:
                res = fetch("market_snapshot", settings)

            sina_mock.assert_called_once()
            self.assertEqual(res.source, "sina")
            self.assertEqual(res.status, "partial")
            self.assertEqual(res.attempts[0].source, "fuyao")
            self.assertEqual(res.attempts[0].error_code, "MISSING_CREDENTIAL")
            self.assertIn("FUYAO_API_KEY", res.attempts[0].skipped_reason or "")
            self.assertTrue(any(g.code == "MISSING_CREDENTIAL" and g.source == "fuyao" for g in res.gaps))

    def test_fallback_on_source_error_updates_health_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk"})
            with (
                patch("data.fuyao.fetch_market_snapshot", side_effect=SourceError("TIMEOUT", "timed out")),
                patch(
                    "data.sina.fetch_market_snapshot",
                    return_value=_make_result("market_snapshot", "sina", [{"symbol": "600000.SH", "last": 10.7}]),
                ),
            ):
                res = fetch("market_snapshot", settings)

            self.assertEqual(res.source, "sina")
            self.assertEqual(
                [(a.source, a.ok, a.error_code) for a in res.attempts],
                [("fuyao", False, "TIMEOUT"), ("sina", True, None)],
            )
            health_map, notes = load_health(health_file_path(settings))
            self.assertEqual(notes, [])
            self.assertEqual(health_map["fuyao.market_snapshot"]["consecutive_failures"], 1)
            self.assertIn("TIMEOUT: timed out", health_map["fuyao.market_snapshot"]["last_error"])
            self.assertEqual(health_map["sina.market_snapshot"]["consecutive_failures"], 0)
            self.assertIsNotNone(health_map["sina.market_snapshot"]["last_success_at"])

    def test_required_fields_bypasses_fuyao_without_health_penalty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk"})
            with (
                patch("data.fuyao.fetch_market_snapshot") as fy_mock,
                patch(
                    "data.sina.fetch_market_snapshot",
                    return_value=_make_result("market_snapshot", "sina", [{"symbol": "600000.SH", "name": "浦发银行"}]),
                ),
            ):
                res = fetch("market_snapshot", settings, required_fields=("name", "turnover_rate"))

            fy_mock.assert_not_called()
            self.assertEqual(res.source, "sina")
            self.assertEqual(res.attempts[0].error_code, "FIELD_NOT_PROVIDED")
            health_map, _ = load_health(health_file_path(settings))
            self.assertNotIn("fuyao.market_snapshot", health_map)

    def test_health_preserves_order_and_ignores_legacy_cooldown_after_failures(self) -> None:
        now = datetime(2026, 11, 26, 15, 0, tzinfo=SHANGHAI)
        health = {
            "fuyao.market_snapshot": {
                "consecutive_failures": 5,
                "last_failure_at": (now - timedelta(minutes=10)).isoformat(),
                "cooldown_until": (now + timedelta(hours=36)).isoformat(),
            }
        }
        self.assertFalse(is_cooling(health["fuyao.market_snapshot"], now))
        self.assertEqual(order_by_health(["fuyao", "sina"], "market_snapshot", health, now), ["fuyao", "sina"])
        self.assertEqual(retry_after_seconds(["fuyao", "sina"], "market_snapshot", health, now), 0.0)

    def test_all_sources_failed_returns_error_with_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk", "TUSHARE_TOKEN": "tk"})
            with (
                patch("data.fuyao.fetch_daily_bars", side_effect=SourceError("RATE_LIMITED", "429")),
                patch("data.tushare.fetch_daily_bars", side_effect=SourceError("SOURCE_UNAVAILABLE", "down")),
                patch("data.tencent.fetch_daily_bars", side_effect=SourceError("TIMEOUT", "timeout")),
                patch("data.baostock.is_baostock_installed", return_value=False),
            ):
                res = fetch("daily_bars", settings, symbol="600000.SH", start="2026-11-20", end="2026-11-25")

            self.assertEqual(res.status, "error")
            self.assertIsNone(res.source)
            self.assertEqual(res.records, [])
            self.assertEqual(
                [g.code for g in res.gaps],
                ["NO_DATA", "RATE_LIMITED", "SOURCE_UNAVAILABLE", "TIMEOUT", "CAPABILITY_UNAVAILABLE"],
            )

    def test_market_snapshot_saves_and_falls_back_to_stale_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk"})
            as_of = datetime(2026, 11, 26, 14, 0, tzinfo=SHANGHAI)
            with patch(
                "data.fuyao.fetch_market_snapshot",
                return_value=_make_result("market_snapshot", "fuyao", [{"symbol": "600000.SH", "last": 10.7}], as_of=as_of),
            ):
                live = fetch("market_snapshot", settings)
            self.assertEqual(live.status, "ok")

            now_later = datetime(2026, 11, 26, 16, 30, tzinfo=SHANGHAI)
            with (
                patch("data.router.now_shanghai", return_value=now_later),
                patch("data.fuyao.fetch_market_snapshot", side_effect=SourceError("TIMEOUT", "timeout")),
                patch("data.sina.fetch_market_snapshot", side_effect=SourceError("SOURCE_UNAVAILABLE", "down")),
            ):
                fallback = fetch("market_snapshot", settings)

            self.assertTrue(fallback.stale)
            self.assertEqual(fallback.status, "partial")
            self.assertEqual(fallback.records, [{"symbol": "600000.SH", "last": 10.7}])
            stale_gaps = [g for g in fallback.gaps if g.code == "STALE_FALLBACK"]
            self.assertEqual(len(stale_gaps), 1)
            self.assertIn("2.5 小时", stale_gaps[0].message)

    def test_by_date_skips_tencent_with_capability_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"TUSHARE_TOKEN": "tk"})
            with (
                patch("data.tushare.fetch_daily_bars", side_effect=SourceError("SOURCE_UNAVAILABLE", "down")),
                patch("data.tencent.fetch_daily_bars") as tc_mock,
                patch("data.baostock.is_baostock_installed", return_value=True),
                patch("data.baostock.fetch_daily_bars") as bs_mock,
            ):
                res = fetch("daily_bars", settings, trade_date="2026-11-25")

            tc_mock.assert_not_called()
            bs_mock.assert_not_called()
            self.assertEqual(res.status, "error")
            self.assertEqual(
                [(a.source, a.error_code) for a in res.attempts],
                [
                    ("local_history", "NO_DATA"),
                    ("fuyao", "MISSING_CREDENTIAL"),
                    ("tushare", "SOURCE_UNAVAILABLE"),
                    ("tencent", "CAPABILITY_UNAVAILABLE"),
                    ("baostock", "CAPABILITY_UNAVAILABLE"),
                ],
            )
            health_map, _ = load_health(health_file_path(settings))
            self.assertNotIn("tencent.daily_bars", health_map)
            self.assertNotIn("baostock.daily_bars", health_map)
            self.assertNotIn("local_history.daily_bars", health_map)

    def test_config_override_and_invalid_source_raises_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(
                Path(tmp),
                config={"data": {"sources": {"market_snapshot": ["sina", "fuyao"]}}},
                creds={"FUYAO_API_KEY": "fk"},
            )
            with (
                patch("data.fuyao.fetch_market_snapshot") as fy_mock,
                patch(
                    "data.sina.fetch_market_snapshot",
                    return_value=_make_result("market_snapshot", "sina", [{"symbol": "600000.SH"}]),
                ),
            ):
                res = fetch("market_snapshot", settings)
            fy_mock.assert_not_called()
            self.assertEqual(res.source, "sina")

            bad_unknown = _make_settings(Path(tmp), config={"data": {"sources": {"market_snapshot": ["unknown_vendor"]}}})
            with self.assertRaises(ConfigError):
                fetch("market_snapshot", bad_unknown)

            bad_unsupported = _make_settings(Path(tmp), config={"data": {"sources": {"daily_metrics": ["sina"]}}})
            with self.assertRaises(ConfigError):
                fetch("daily_metrics", bad_unsupported, trade_date="2026-11-25")

    def test_doctor_pending_usable_and_probe_one_day_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            no_key = _make_settings(Path(tmp), creds={})
            with patch("data.baostock.is_baostock_installed", return_value=False):
                doc_no_key = doctor(no_key, probe=False)
            self.assertIsNone(doc_no_key["history"])
            by_id = {row["id"]: row for row in doc_no_key["datasets"]}
            self.assertEqual(len(by_id), 28)
            self.assertEqual(len(by_id), len(DATASETS))
            self.assertFalse(by_id["daily_metrics"]["usable"])
            self.assertEqual(by_id["daily_metrics"]["pending"], [{"source": "tushare", "reason": "缺少 TUSHARE_TOKEN"}])
            self.assertIn("缺少 TUSHARE_TOKEN", by_id["daily_metrics"]["display"])
            self.assertTrue(by_id["market_snapshot"]["usable"])
            self.assertEqual(by_id["market_snapshot"]["effective"], "sina")
            self.assertEqual(by_id["market_snapshot"]["display"], "全市场快照 ← sina")
            self.assertIn(
                {"source": "local_history", "reason": "本地历史库未初始化"},
                by_id["daily_bars"]["pending"],
            )
            self.assertTrue(
                any(
                    p["source"] == "baostock" and "CAPABILITY_UNAVAILABLE" in p["reason"]
                    for p in by_id["daily_bars"]["pending"]
                )
            )
            self.assertTrue(
                any(
                    p["source"] == "baostock" and "CAPABILITY_UNAVAILABLE" in p["reason"]
                    for p in by_id["trade_calendar"]["pending"]
                )
            )
            for ds_name in ("dragon_tiger", "margin_trading", "northbound_flow", "southbound_flow", "block_trades"):
                self.assertTrue(by_id[ds_name]["usable"])
                self.assertEqual(by_id[ds_name]["effective"], "eastmoney")
            self.assertEqual(by_id["southbound_flow"]["candidates"], ["eastmoney"])
            self.assertEqual(by_id["southbound_flow"]["pending"], [])

            with_keys = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk", "TUSHARE_TOKEN": "tk"})

            def fake_ts_daily_bars(params, cred):
                if params.get("trade_date") == "2026-11-26":
                    return DataResult(
                        dataset="daily_bars", source="tushare", endpoint="daily",
                        requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                        records=[], gaps=[Gap(code="NO_DATA", message="not ready", source="tushare")],
                    )
                return _make_result("daily_bars", "tushare", [{"symbol": "600000.SH"}])

            def fake_ts_metrics(params, cred):
                if params.get("trade_date") == "2026-11-26":
                    return DataResult(
                        dataset="daily_metrics", source="tushare", endpoint="daily_basic",
                        requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                        records=[], gaps=[Gap(code="NO_DATA", message="not ready", source="tushare")],
                    )
                return _make_result("daily_metrics", "tushare", [{"symbol": "600000.SH"}])

            def fake_dt_with_fallback(src: str):
                def _fn(params, _c=None):
                    if params.get("trade_date") == "2026-11-26":
                        return DataResult(
                            dataset="dragon_tiger", source=src, endpoint="dt",
                            requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                            records=[], gaps=[Gap(code="NO_DATA", message="not ready", source=src)],
                        )
                    return _make_result("dragon_tiger", src, [{"symbol": "600519.SH", "trade_date": "2026-11-25"}])
                return _fn

            patches = [
                patch("data.history.is_ready", return_value=True),
                patch("data.history.is_board_index_bars_ready", return_value=True),
                patch("data.history.manifest", return_value={"version": 1, "daily_k": {"max_date": "2026-11-25"}, "adjustment": {}}),
                patch("data.baostock.is_baostock_installed", return_value=True),
                patch(
                    "data.history.fetch_daily_bars",
                    side_effect=lambda p, _s: (
                        DataResult(
                            dataset="daily_bars", source="local_history", endpoint="local_history/daily_k",
                            requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                            records=[], gaps=[Gap(code="HISTORY_COVERAGE", message="not covered", source="local_history")],
                        )
                        if p.get("trade_date") == "2026-11-26"
                        else _make_result("daily_bars", "local_history", [{"symbol": "600000.SH"}])
                    ),
                ),
                patch(
                    "data.history.fetch_board_index_bars",
                    return_value=_make_result("board_index_bars", "local_history", [{"board_code": "000300.SH"}]),
                ),
                patch("data.router.now_shanghai", return_value=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI)),
                patch("data.fuyao.fetch_trade_calendar", return_value=_make_result("trade_calendar", "fuyao", [{"trade_date": "2026-11-25"}, {"trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_trade_calendar", return_value=_make_result("trade_calendar", "tushare", [{"trade_date": "2026-11-25"}, {"trade_date": "2026-11-26"}])),
                patch("data.tencent.fetch_trade_calendar", return_value=_make_result("trade_calendar", "tencent", [{"trade_date": "2026-11-25"}, {"trade_date": "2026-11-26"}])),
                patch("data.baostock.fetch_trade_calendar", return_value=_make_result("trade_calendar", "baostock", [{"trade_date": "2026-11-25"}, {"trade_date": "2026-11-26"}])),
                patch("data.fuyao.fetch_market_snapshot", return_value=_make_result("market_snapshot", "fuyao", [{"symbol": "600000.SH"}])),
                patch("data.sina.fetch_market_snapshot", return_value=_make_result("market_snapshot", "sina", [{"symbol": "600000.SH"}])),
                patch("data.fuyao.fetch_realtime_quote", return_value=_make_result("realtime_quote", "fuyao", [{"symbol": "600000.SH"}])),
                patch("data.tencent.fetch_realtime_quote", return_value=_make_result("realtime_quote", "tencent", [{"symbol": "600000.SH"}])),
                patch("data.fuyao.fetch_daily_bars", return_value=_make_result("daily_bars", "fuyao", [{"symbol": "600000.SH"}])),
                patch("data.tushare.fetch_daily_bars", side_effect=fake_ts_daily_bars),
                patch("data.tencent.fetch_daily_bars", return_value=_make_result("daily_bars", "tencent", [{"symbol": "600000.SH"}])),
                patch("data.baostock.fetch_daily_bars", return_value=_make_result("daily_bars", "baostock", [{"symbol": "600000.SH"}])),
                patch("data.tushare.fetch_daily_metrics", side_effect=fake_ts_metrics),
                patch("data.fuyao.fetch_stock_list", return_value=_make_result("stock_list", "fuyao", [{"symbol": "600000.SH"}])),
                patch("data.tushare.fetch_stock_list", return_value=_make_result("stock_list", "tushare", [{"symbol": "600000.SH"}])),
                patch("data.sina.fetch_stock_list", return_value=_make_result("stock_list", "sina", [{"symbol": "600000.SH"}])),
                patch("data.fuyao.fetch_concept_list", return_value=_make_result("concept_list", "fuyao", [{"board_code": "886042.TI"}])),
                patch("data.tushare.fetch_concept_list", return_value=_make_result("concept_list", "tushare", [{"board_code": "886042.TI"}])),
                patch("data.fuyao.fetch_concept_members", return_value=_make_result("concept_members", "fuyao", [{"board_code": "886042.TI", "symbol": "600519.SH"}])),
                patch("data.tushare.fetch_concept_members", return_value=_make_result("concept_members", "tushare", [{"board_code": "886042.TI", "symbol": "600519.SH"}])),
                patch("data.fuyao.fetch_board_index_snapshot", return_value=_make_result("board_index_snapshot", "fuyao", [{"board_code": "886042.TI"}])),
                patch("data.tencent.fetch_board_index_snapshot", return_value=_make_result("board_index_snapshot", "tencent", [{"board_code": "000300.SH"}])),
                patch("data.fuyao.fetch_board_index_bars", return_value=_make_result("board_index_bars", "fuyao", [{"board_code": "886042.TI"}])),
                patch(
                    "data.tushare.fetch_board_index_bars",
                    side_effect=lambda p, _c: (
                        DataResult(
                            dataset="board_index_bars", source="tushare", endpoint="ths_daily",
                            requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                            records=[],
                            gaps=[
                                Gap(code="FIELD_NOT_PROVIDED", message="no amount", source="tushare", field="amount"),
                                Gap(code="NO_DATA", message="not ready", source="tushare"),
                            ],
                        )
                        if p.get("trade_date") == "2026-11-26"
                        else _make_result("board_index_bars", "tushare", [{"board_code": "886042.TI"}])
                    ),
                ),
                patch("data.fuyao.fetch_limit_pool", return_value=_make_result("limit_pool", "fuyao", [{"symbol": "600000.SH"}])),
                patch(
                    "data.tushare.fetch_limit_pool",
                    side_effect=lambda p, _c: (
                        DataResult(
                            dataset="limit_pool", source="tushare", endpoint="limit_list_d",
                            requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                            records=[],
                            gaps=[
                                Gap(code="FIELD_NOT_PROVIDED", message="no reason", source="tushare", field="limit_reason"),
                                Gap(code="NO_DATA", message="not ready", source="tushare"),
                            ],
                        )
                        if p.get("trade_date") == "2026-11-26"
                        else _make_result("limit_pool", "tushare", [{"symbol": "600000.SH"}])
                    ),
                ),
                patch("data.fuyao.fetch_limit_stats", return_value=_make_result("limit_stats", "fuyao", [{"trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_price_limits", return_value=_make_result("price_limits", "tushare", [{"symbol": "600000.SH"}])),
                patch("data.fuyao.fetch_auction_snapshot", return_value=_make_result("auction_snapshot", "fuyao", [{"symbol": "600000.SH"}])),
                patch("data.tushare.fetch_auction_snapshot", return_value=_make_result("auction_snapshot", "tushare", [{"symbol": "600000.SH"}])),
                patch("data.tencent.fetch_auction_snapshot", return_value=_make_result("auction_snapshot", "tencent", [{"symbol": "600000.SH"}])),
                patch("data.tushare.fetch_stock_moneyflow", return_value=_make_result("stock_moneyflow", "tushare", [{"symbol": "600000.SH"}])),
                patch("data.tushare.fetch_board_moneyflow", return_value=_make_result("board_moneyflow", "tushare", [{"board_code": "BK1650.DC"}])),
                patch("data.tushare.fetch_financial_ttm", return_value=_make_result("financial_ttm", "tushare", [{"symbol": "600519.SH", "trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_shareholder_count", return_value=_make_result("shareholder_count", "tushare", [{"symbol": "600519.SH", "trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_top10_holders", return_value=_make_result("top10_holders", "tushare", [{"symbol": "600519.SH", "trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_holder_trade", return_value=_make_result("holder_trade", "tushare", [{"symbol": "000001.SZ", "trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_equity_pledge", return_value=_make_result("equity_pledge", "tushare", [{"symbol": "000001.SZ", "trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_share_float", return_value=_make_result("share_float", "tushare", [{"symbol": "301568.SZ", "trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_sw_industry", return_value=_make_result("sw_industry", "tushare", [{"symbol": "600519.SH", "trade_date": "2026-11-26", "industry_code": "801120.SI", "industry_name": "食品饮料"}])),
                patch("data.tushare.fetch_dragon_tiger", side_effect=fake_dt_with_fallback("tushare")),
                patch("data.eastmoney.fetch_dragon_tiger", side_effect=fake_dt_with_fallback("eastmoney")),
                patch("data.tushare.fetch_margin_trading", return_value=_make_result("margin_trading", "tushare", [{"symbol": "600519.SH", "trade_date": "2026-11-26"}])),
                patch("data.eastmoney.fetch_margin_trading", return_value=_make_result("margin_trading", "eastmoney", [{"symbol": "600519.SH", "trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_northbound_flow", return_value=_make_result("northbound_flow", "tushare", [{"trade_date": "2026-11-26"}])),
                patch("data.eastmoney.fetch_northbound_flow", return_value=_make_result("northbound_flow", "eastmoney", [{"trade_date": "2026-11-26"}])),
                patch("data.eastmoney.fetch_southbound_flow", return_value=_make_result("southbound_flow", "eastmoney", [{"trade_date": "2026-11-26"}])),
                patch("data.tushare.fetch_block_trades", return_value=_make_result("block_trades", "tushare", [{"symbol": "600519.SH", "trade_date": "2026-11-26"}])),
                patch("data.eastmoney.fetch_block_trades", return_value=_make_result("block_trades", "eastmoney", [{"symbol": "600519.SH", "trade_date": "2026-11-26"}])),
            ]
            with ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                probed = doctor(with_keys, probe=True)

            probed_by_id = {row["id"]: row for row in probed["datasets"]}
            self.assertEqual(len(probed_by_id), 28)
            for ds_id, ds_row in probed_by_id.items():
                self.assertTrue(ds_row["probes"], msg=f"dataset {ds_id} missing probes")
                self.assertTrue(all(pr["ok"] for pr in ds_row["probes"]), msg=f"dataset {ds_id} probe failed: {ds_row['probes']}")

            dm_probe = probed_by_id["daily_metrics"]["probes"][0]
            self.assertTrue(dm_probe["ok"])
            self.assertEqual(dm_probe["probe_date"], "2026-11-25")
            self.assertEqual(dm_probe["fallback_from"], "2026-11-26")

            db_by_date_lh = [p for p in probed_by_id["daily_bars"]["probes"] if p["source"] == "local_history" and p["shape"] == "by_date"][0]
            self.assertTrue(db_by_date_lh["ok"])
            self.assertEqual(db_by_date_lh["probe_date"], "2026-11-25")
            self.assertEqual(db_by_date_lh["fallback_from"], "2026-11-26")

            db_by_date = [p for p in probed_by_id["daily_bars"]["probes"] if p["shape"] == "by_date"][0]
            self.assertTrue(db_by_date["ok"])
            self.assertEqual(db_by_date["probe_date"], "2026-11-25")

            bib_ts = [p for p in probed_by_id["board_index_bars"]["probes"] if p["source"] == "tushare"][0]
            self.assertTrue(bib_ts["ok"])
            self.assertEqual(bib_ts["probe_date"], "2026-11-25")
            self.assertEqual(bib_ts["fallback_from"], "2026-11-26")

            lp_ts = [p for p in probed_by_id["limit_pool"]["probes"] if p["source"] == "tushare"][0]
            self.assertTrue(lp_ts["ok"])
            self.assertEqual(lp_ts["probe_date"], "2026-11-25")
            self.assertEqual(lp_ts["fallback_from"], "2026-11-26")

            dt_probes = {p["source"]: p for p in probed_by_id["dragon_tiger"]["probes"]}
            self.assertEqual(set(dt_probes.keys()), {"tushare", "eastmoney"})
            self.assertEqual(dt_probes["eastmoney"]["probe_date"], "2026-11-25")
            self.assertEqual(dt_probes["eastmoney"]["fallback_from"], "2026-11-26")

            sb_probes = probed_by_id["southbound_flow"]["probes"]
            self.assertEqual([p["source"] for p in sb_probes], ["eastmoney"])

            tc_probes = {p["source"]: p for p in probed_by_id["trade_calendar"]["probes"]}
            self.assertEqual(set(tc_probes.keys()), {"fuyao", "tushare", "tencent", "baostock"})

    def test_corrupt_health_file_does_not_block_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk"})
            h_path = health_file_path(settings)
            h_path.write_text("{corrupt json!!!", encoding="utf-8")

            with patch(
                "data.fuyao.fetch_market_snapshot",
                return_value=_make_result("market_snapshot", "fuyao", [{"symbol": "600000.SH"}]),
            ):
                res = fetch("market_snapshot", settings)

            self.assertEqual(res.status, "ok")
            self.assertTrue(any("健康记录损坏" in n for n in res.notes))
            repaired = json.loads(h_path.read_text(encoding="utf-8"))
            self.assertEqual(repaired["version"], 1)

    def test_local_history_routing_and_by_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk"})
            with (
                patch("data.history.is_ready", return_value=False),
                patch(
                    "data.fuyao.fetch_daily_bars",
                    return_value=_make_result("daily_bars", "fuyao", [{"symbol": "600000.SH"}]),
                ) as fy_mock,
            ):
                res = fetch(
                    "daily_bars",
                    settings,
                    symbols=["600000.SH", "000001.SZ"],
                    start="2026-11-20",
                    end="2026-11-25",
                )

            fy_mock.assert_called_once()
            self.assertEqual(res.source, "fuyao")
            self.assertEqual(res.attempts[0].source, "local_history")
            self.assertEqual(res.attempts[0].error_code, "NO_DATA")

            with (
                patch("data.history.is_ready", return_value=True),
                patch(
                    "data.history.fetch_daily_bars",
                    return_value=_make_result("daily_bars", "local_history", [{"symbol": "600000.SH"}]),
                ) as lh_mock,
                patch("data.fuyao.fetch_daily_bars") as fy_mock2,
            ):
                res2 = fetch(
                    "daily_bars",
                    settings,
                    symbols=["600000.SH", "000001.SZ"],
                    start="2026-11-20",
                    end="2026-11-25",
                )

            lh_mock.assert_called_once()
            fy_mock2.assert_not_called()
            self.assertEqual(res2.source, "local_history")

            with self.assertRaises(ValueError):
                fetch("daily_bars", settings, trade_date="2026-11-25", symbols=["600000.SH"])

    def test_stock_list_supplements_missing_fields_from_tushare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(
                Path(tmp), creds={"FUYAO_API_KEY": "fk", "TUSHARE_TOKEN": "tk"}
            )
            fuyao_res = DataResult(
                dataset="stock_list",
                source="fuyao",
                endpoint="/api/meta/tickers/list",
                requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                records=[
                    {"symbol": "600000.SH", "name": "浦发银行", "industry": None, "list_date": None}
                ],
                gaps=[
                    Gap(code="FIELD_NOT_PROVIDED", message="missing industry", source="fuyao", field="industry"),
                    Gap(code="FIELD_NOT_PROVIDED", message="missing list_date", source="fuyao", field="list_date"),
                ],
            )
            ts_res = DataResult(
                dataset="stock_list",
                source="tushare",
                endpoint="stock_basic",
                requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                records=[
                    {"symbol": "600000.SH", "name": "浦发银行", "industry": "银行", "list_date": "1999-11-10"}
                ],
            )
            with (
                patch("data.fuyao.fetch_stock_list", return_value=fuyao_res),
                patch("data.tushare.fetch_stock_list", return_value=ts_res),
            ):
                res = fetch("stock_list", settings)

            self.assertEqual(res.source, "fuyao+tushare")
            self.assertEqual(res.records[0]["industry"], "银行")
            self.assertEqual(res.records[0]["list_date"], "1999-11-10")
            self.assertEqual(res.gaps, [])
            self.assertTrue(any("tushare" in n for n in res.notes))

    def test_fetch_market_context_combines_breadth_and_indices(self) -> None:
        from data.router import fetch_market_context

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk"})
            snap = DataResult(
                dataset="market_snapshot",
                source="fuyao",
                endpoint="/api/a-share/prices/snapshot",
                requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                as_of=datetime(2026, 11, 26, 15, 0, tzinfo=SHANGHAI),
                records=[
                    {"symbol": "600000.SH", "pct_change": 2.0, "amount": 100.0},
                    {"symbol": "000001.SZ", "pct_change": -1.0, "amount": 200.0},
                    {"symbol": "300001.SZ", "pct_change": 0.0, "amount": 50.0},
                ],
            )
            idx_rows = [
                {"symbol": "000001.SH", "name": "上证指数", "last": 3300.0, "change_pct": 0.5}
            ]
            with (
                patch("data.router.fetch", return_value=snap),
                patch("data.fuyao.fetch_index_snapshot", return_value=(idx_rows, snap.as_of, [])),
            ):
                ctx = fetch_market_context(settings)

            self.assertIsNotNone(ctx)
            self.assertEqual(ctx["advancing"], 1)
            self.assertEqual(ctx["declining"], 1)
            self.assertEqual(ctx["flat"], 1)
            self.assertEqual(ctx["total_amount_cny"], 350.0)
            self.assertEqual(ctx["source"], "fuyao")
            self.assertEqual(ctx["indices"], idx_rows)

    def test_new_datasets_routing_capability_skips_and_health_demotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk", "TUSHARE_TOKEN": "tk"})

            # 1. concept_list taxonomy=dc skips fuyao with CAPABILITY_UNAVAILABLE and zero health penalty
            with (
                patch("data.fuyao.fetch_concept_list") as fy_cl,
                patch(
                    "data.tushare.fetch_concept_list",
                    return_value=_make_result("concept_list", "tushare", [{"board_code": "BK1794.DC"}]),
                ) as ts_cl,
            ):
                res_dc = fetch("concept_list", settings, taxonomy="dc", trade_date="2026-11-26")
            fy_cl.assert_not_called()
            ts_cl.assert_called_once()
            self.assertEqual(res_dc.source, "tushare")
            self.assertEqual(res_dc.attempts[0].error_code, "CAPABILITY_UNAVAILABLE")
            health_map, _ = load_health(health_file_path(settings))
            self.assertNotIn("fuyao.concept_list", health_map)

            # 2. board_index_bars >5y HISTORY_COVERAGE falls back to tushare without penalizing fuyao health
            with (
                patch(
                    "data.fuyao.fetch_board_index_bars",
                    side_effect=SourceError("HISTORY_COVERAGE", "beyond 5 years"),
                ),
                patch(
                    "data.tushare.fetch_board_index_bars",
                    return_value=_make_result("board_index_bars", "tushare", [{"board_code": "886042.TI"}]),
                ),
            ):
                res_5y = fetch("board_index_bars", settings, symbol="886042.TI", start="2019-01-01", end="2026-11-26")
            self.assertEqual(res_5y.source, "tushare")
            self.assertEqual(res_5y.attempts[0].error_code, "HISTORY_COVERAGE")
            health_map, _ = load_health(health_file_path(settings))
            self.assertNotIn("fuyao.board_index_bars", health_map)

            # 3. limit_pool required_fields=("float_mv",) bypasses fuyao cleanly to tushare
            with (
                patch("data.fuyao.fetch_limit_pool") as fy_lp,
                patch(
                    "data.tushare.fetch_limit_pool",
                    return_value=_make_result("limit_pool", "tushare", [{"symbol": "000158.SZ", "float_mv": 2e10}]),
                ),
            ):
                res_lp = fetch("limit_pool", settings, trade_date="2026-11-26", required_fields=("float_mv",))
            fy_lp.assert_not_called()
            self.assertEqual(res_lp.source, "tushare")
            self.assertEqual(res_lp.attempts[0].error_code, "FIELD_NOT_PROVIDED")

            # 4. limit_pool RATE_LIMITED falls back to tushare and records failure stats WITHOUT 36h cooldown blocking
            for _ in range(2):
                with (
                    patch("data.fuyao.fetch_limit_pool", side_effect=SourceError("RATE_LIMITED", "429")),
                    patch(
                        "data.tushare.fetch_limit_pool",
                        return_value=_make_result("limit_pool", "tushare", [{"symbol": "000158.SZ"}]),
                    ),
                ):
                    res_rl = fetch("limit_pool", settings, trade_date="2026-11-26")
                self.assertEqual(res_rl.source, "tushare")

            health_map, _ = load_health(health_file_path(settings))
            self.assertEqual(health_map["fuyao.limit_pool"]["consecutive_failures"], 2)
            self.assertIsNone(health_map["fuyao.limit_pool"]["cooldown_until"])
            # Third call STILL attempts fuyao immediately (no 36h lockout) and recovers when fuyao succeeds
            with (
                patch(
                    "data.fuyao.fetch_limit_pool",
                    return_value=_make_result("limit_pool", "fuyao", [{"symbol": "000158.SZ"}]),
                ) as fy_lp3,
                patch("data.tushare.fetch_limit_pool") as ts_lp3,
            ):
                res_recovered = fetch("limit_pool", settings, trade_date="2026-11-26")
            fy_lp3.assert_called_once()
            ts_lp3.assert_not_called()
            self.assertEqual(res_recovered.source, "fuyao")
            health_after, _ = load_health(health_file_path(settings))
            self.assertEqual(health_after["fuyao.limit_pool"]["consecutive_failures"], 0)

            # 5. Parameter validation rejects invalid board codes / mixed .DC + .TI / missing trade_date on DC
            with self.assertRaises(ValueError):
                fetch("board_index_snapshot", settings, symbols=["INVALID"])
            with self.assertRaises(ValueError):
                fetch("board_index_bars", settings, symbols=["886042.TI", "BK0425.DC"], start="2026-11-20", end="2026-11-26")
            with self.assertRaises(ValueError):
                fetch("concept_members", settings, board_code="BK1184.DC")  # missing trade_date for DC

    def test_financial_ttm_daily_cache_hit_skips_repeat_upstream_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"TUSHARE_TOKEN": "tk"})
            fin_rec = {
                "symbol": "600519.SH",
                "trade_date": "2026-11-26",
                "report_period": "2026-09-30",
                "ann_date": "2026-10-31",
                "deducted_profit_ttm": 8.0e10,
                "roe_ttm": 30.0,
            }
            with patch(
                "data.tushare.fetch_financial_ttm",
                return_value=_make_result("financial_ttm", "tushare", [fin_rec]),
            ) as mock_fin:
                first = fetch("financial_ttm", settings, trade_date="2026-11-26")
                second = fetch("financial_ttm", settings, trade_date="2026-11-26")

            mock_fin.assert_called_once()
            self.assertEqual(first.source, "tushare")
            self.assertEqual(second.records, [fin_rec])
            self.assertTrue(any("本地财报 PIT 缓存" in n for n in second.notes))

    def test_daily_metrics_and_sw_industry_disk_cache_and_tushare_adapter(self) -> None:
        from data.tushare import fetch_sw_industry

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"TUSHARE_TOKEN": "tk"})

            # 1. daily_metrics 按日缓存命中 cache/daily_metrics/YYYY-MM-DD.json
            dm_rec = {"symbol": "600519.SH", "trade_date": "2026-11-26", "turnover_rate": 0.45, "total_mv": 2e12}
            with patch(
                "data.tushare.fetch_daily_metrics",
                return_value=_make_result("daily_metrics", "tushare", [dm_rec]),
            ) as mock_dm:
                r1 = fetch("daily_metrics", settings, trade_date="2026-11-26")
                r2 = fetch("daily_metrics", settings, trade_date="2026-11-26")
            mock_dm.assert_called_once()
            self.assertEqual(r1.records, [dm_rec])
            self.assertEqual(r2.records, [dm_rec])
            self.assertTrue((settings.path("data") / "cache" / "daily_metrics" / "2026-11-26.json").is_file())

            # 2. sw_industry Tushare 适配器 + 按日缓存命中 cache/sw_industry/YYYY-MM-DD.json
            def fake_http(_url, *, body=None, **_kw):
                req_json = json.loads(body.decode("utf-8"))
                api = req_json["api_name"]
                if api == "index_classify":
                    payload = {
                        "code": 0,
                        "data": {
                            "fields": ["index_code", "industry_name", "level", "src"],
                            "items": [["801120.SI", "食品饮料", "L1", "SW2021"], ["801780.SI", "银行", "L1", "SW2021"]],
                            "has_more": False,
                        },
                    }
                elif api == "index_member_all":
                    payload = {
                        "code": 0,
                        "data": {
                            "fields": ["l1_code", "l1_name", "ts_code", "in_date", "out_date", "is_new"],
                            "items": [
                                ["801120.SI", "食品饮料", "600519.SH", "20210730", None, "Y"],
                                ["801780.SI", "银行", "000001.SZ", "20210730", None, "Y"],
                            ],
                            "has_more": False,
                        },
                    }
                else:
                    raise AssertionError(f"unexpected api: {api}")
                return json.dumps(payload).encode("utf-8"), datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)

            sw_direct = fetch_sw_industry({"trade_date": "2026-11-26"}, "tk", http=fake_http)
            self.assertEqual(len(sw_direct.records), 2)
            self.assertEqual(sw_direct.records[0]["industry_name"], "银行")
            self.assertEqual(sw_direct.records[1]["industry_name"], "食品饮料")

            with patch("data.tushare.fetch_sw_industry", return_value=sw_direct) as mock_sw:
                s1 = fetch("sw_industry", settings, trade_date="2026-11-26")
                s2 = fetch("sw_industry", settings, trade_date="2026-11-26")
            mock_sw.assert_called_once()
            self.assertEqual(len(s1.records), 2)
            self.assertEqual(len(s2.records), 2)
            self.assertTrue((settings.path("data") / "cache" / "sw_industry" / "2026-11-26.json").is_file())

    def test_auction_snapshot_fallback_supplementation_yday_ratio_and_persistence(self) -> None:
        from data.http import fetch as http_fetch, request_log_scope

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_fk = "SECRET_FUYAO_TOKEN_12345"
            secret_tk = "SECRET_TUSHARE_TOKEN_67890"
            settings = _make_settings(root, creds={"FUYAO_API_KEY": secret_fk, "TUSHARE_TOKEN": secret_tk})
            auc_as_of = datetime(2026, 12, 1, 9, 26, 58, tzinfo=SHANGHAI)

            # 1) 主源扶摇：300607 完整；688535 缺成交额/量/占昨量；603236 处于 final 但空价格
            fy_res = DataResult(
                dataset="auction_snapshot",
                source="fuyao",
                endpoint="/api/a-share/auction/snapshot",
                requested_at=auc_as_of,
                received_at=auc_as_of,
                as_of=auc_as_of,
                units={"auction_price": "CNY/share", "auction_yesterday_ratio_pct": "%"},
                records=[
                    {
                        "symbol": "300607.SZ",
                        "name": "拓斯达",
                        "auction_price": 34.80,
                        "auction_pct": 4.8825,
                        "auction_volume": 2_711_600.0,
                        "auction_amount": 94_363_680.0,
                        "auction_unmatched": -777.0,
                        "auction_turnover_pct": 0.7856,
                        "auction_yesterday_ratio_pct": 5.4996,
                        "prev_close": 33.18,
                        "data_status": "final",
                    },
                    {
                        "symbol": "688535.SH",
                        "name": "华海诚科",
                        "auction_price": 101.00,
                        "auction_pct": 7.4240,
                        "auction_volume": None,
                        "auction_amount": None,
                        "auction_unmatched": -3275.0,
                        "auction_turnover_pct": 0.4178,
                        "auction_yesterday_ratio_pct": None,
                        "prev_close": 94.02,
                        "data_status": "final",
                    },
                    {
                        "symbol": "603236.SH",
                        "name": "移远通信",
                        "auction_price": None,
                        "auction_pct": None,
                        "auction_volume": None,
                        "auction_amount": None,
                        "auction_unmatched": None,
                        "auction_turnover_pct": None,
                        "auction_yesterday_ratio_pct": None,
                        "prev_close": 94.22,
                        "data_status": "final",
                    },
                ],
                gaps=[Gap(code="NO_DATA", message="缺价", source="fuyao", symbol="603236.SH")],
            )
            ts_sup = DataResult(
                dataset="auction_snapshot",
                source="tushare",
                endpoint="stk_auction",
                requested_at=auc_as_of,
                received_at=auc_as_of,
                as_of=datetime(2026, 12, 1, 9, 25, 0, tzinfo=SHANGHAI),
                units={"auction_volume": "shares", "auction_amount": "CNY"},
                records=[
                    {
                        "symbol": "688535.SH",
                        "auction_price": 101.22,
                        "auction_volume": 653_664.0,
                        "auction_amount": 66_163_870.0,
                        "auction_turnover_pct": 0.4604,
                        "prev_close": 94.02,
                        "auction_phase": "final",
                        "data_status": "final",
                    },
                    {
                        "symbol": "603236.SH",
                        "auction_price": 97.00,
                        "auction_volume": 577_400.0,
                        "auction_amount": 56_007_800.0,
                        "auction_turnover_pct": 0.1421,
                        "prev_close": 94.22,
                        "auction_phase": "final",
                        "data_status": "final",
                    },
                ],
                gaps=[Gap(code="FIELD_NOT_PROVIDED", message="no yday", source="tushare", field="auction_yesterday_ratio_pct")],
            )
            lh_bars = _make_result(
                "daily_bars",
                "local_history",
                [
                    {"symbol": "688535.SH", "trade_date": "2026-11-30", "volume": 10_000_000.0},
                    {"symbol": "603236.SH", "trade_date": "2026-11-30", "volume": 20_000_000.0},
                ],
            )

            with (
                patch("data.router.now_shanghai", return_value=auc_as_of),
                patch("data.http.now_shanghai", return_value=auc_as_of),
                patch("data.fuyao.fetch_auction_snapshot", return_value=fy_res),
                patch("data.tushare.fetch_auction_snapshot", return_value=ts_sup) as ts_mock,
                patch("data.tencent.fetch_auction_snapshot") as tc_mock,
                patch("data.router._prev_trading_day", return_value="2026-11-30"),
                patch("data.history.is_ready", return_value=True),
                patch("data.history.fetch_daily_bars", return_value=lh_bars),
            ):
                res = fetch("auction_snapshot", settings, symbols=["300607.SZ", "688535.SH", "603236.SH"])

            self.assertEqual(res.source, "fuyao+tushare")
            ts_mock.assert_called_once()
            self.assertEqual(ts_mock.call_args[0][0]["symbols"], ["688535.SH", "603236.SH"])
            tc_mock.assert_not_called()
            by_sym = {r["symbol"]: r for r in res.records}
            # 300607 保留扶摇原值
            self.assertEqual(by_sym["300607.SZ"]["auction_yesterday_ratio_pct"], 5.4996)
            # 688535 保留扶摇价 101.00，同时由 tushare 补额量、由前一日成交量补占昨量
            self.assertEqual(by_sym["688535.SH"]["auction_price"], 101.00)
            self.assertEqual(by_sym["688535.SH"]["auction_amount"], 66_163_870.0)
            self.assertAlmostEqual(by_sym["688535.SH"]["auction_yesterday_ratio_pct"], 6.5366, places=4)
            # 603236 由 tushare 补齐竞价价与昨收后恢复 ready，原 NO_DATA 缺口被清除
            self.assertEqual(by_sym["603236.SH"]["auction_price"], 97.00)
            self.assertAlmostEqual(by_sym["603236.SH"]["auction_pct"], round((97.0 / 94.22 - 1.0) * 100.0, 4), places=4)
            self.assertAlmostEqual(by_sym["603236.SH"]["auction_yesterday_ratio_pct"], 2.8870, places=4)
            self.assertFalse(any(g.code == "NO_DATA" and g.symbol == "603236.SH" for g in res.gaps))

            # 2) 验证竞价快照实时落盘 & 请求日志落盘
            snap_file = settings.path("data") / "auction_snapshots" / "2026-12-01.jsonl"
            req_log_file = settings.path("data") / "logs" / "requests_2026-12-01.jsonl"
            self.assertTrue(snap_file.is_file())
            self.assertTrue(req_log_file.is_file())
            snap_lines = [json.loads(line) for line in snap_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(snap_lines), 1)
            self.assertEqual(snap_lines[0]["result"]["source"], "fuyao+tushare")
            self.assertEqual(len(snap_lines[0]["result"]["attempts"]), 2)
            req_lines = [json.loads(line) for line in req_log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(any(item.get("event") == "dataset_fetch" and item.get("dataset") == "auction_snapshot" for item in req_lines))

            # 3) 验证全部主备失败回退至腾讯 + HTTP 请求脱敏日志绝不泄露凭据
            tc_res = _make_result(
                "auction_snapshot",
                "tencent",
                [
                    {
                        "symbol": "300607.SZ",
                        "name": "拓斯达",
                        "auction_price": 34.80,
                        "auction_pct": 4.88,
                        "auction_volume": 2_711_600.0,
                        "auction_amount": 94_363_680.0,
                        "auction_turnover_pct": 0.7856,
                        "auction_yesterday_ratio_pct": None,
                        "prev_close": 33.18,
                        "data_status": "final",
                    }
                ],
                as_of=auc_as_of,
            )
            with (
                patch("data.router.now_shanghai", return_value=auc_as_of),
                patch("data.http.now_shanghai", return_value=auc_as_of),
                patch("data.fuyao.fetch_auction_snapshot", side_effect=SourceError("TIMEOUT", "timeout")),
                patch("data.tushare.fetch_auction_snapshot", side_effect=SourceError("ACCESS_DENIED", "no perm")),
                patch("data.tencent.fetch_auction_snapshot", return_value=tc_res),
                patch("data.router._prev_trading_day", return_value="2026-11-30"),
                patch("data.history.is_ready", return_value=True),
                patch("data.history.fetch_daily_bars", return_value=_make_result("daily_bars", "local_history", [{"symbol": "300607.SZ", "trade_date": "2026-11-30", "volume": 50_000_000.0}])),
            ):
                res_tc = fetch("auction_snapshot", settings, symbols=["300607.SZ"])
            self.assertEqual(res_tc.source, "tencent")
            self.assertAlmostEqual(res_tc.records[0]["auction_yesterday_ratio_pct"], 5.4232, places=4)

            # 验证 HTTP 脱敏日志记录（token / api_key 不落盘）
            class _FakeResp:
                status = 200
                def __init__(self, data: bytes) -> None:
                    self._data = data
                def read(self) -> bytes:
                    return self._data
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    return False

            with (
                patch("data.http.now_shanghai", return_value=auc_as_of),
                request_log_scope(settings.path("data") / "logs"),
            ):
                http_fetch(
                    f"https://api.tushare.pro?token={secret_tk}&stage=final",
                    method="POST",
                    headers={"X-api-key": secret_fk},
                    body=json.dumps({"api_name": "stk_auction", "token": secret_tk, "params": {"trade_date": "20261201"}}).encode(),
                    opener=lambda req, timeout=15: _FakeResp(b'{"code":0}'),
                )
            log_text = req_log_file.read_text(encoding="utf-8")
            self.assertNotIn(secret_fk, log_text)
            self.assertNotIn(secret_tk, log_text)
            self.assertIn('"event": "http"', log_text)
            self.assertIn('"api_name": "stk_auction"', log_text)

    def test_health_no_cooldown_blocking_and_legacy_cooldown_ignored(self) -> None:
        for n in (0, 1, 2, 3, 4, 5, 6, 100):
            self.assertEqual(cooldown_for_failures(n), timedelta(0))

        t0 = datetime(2026, 11, 26, 10, 0, tzinfo=SHANGHAI)
        health: dict[str, dict] = {}
        e1 = record_failure(health, "fuyao", "market_snapshot", 0.5, "TIMEOUT", "first", now=t0)
        self.assertEqual(e1["consecutive_failures"], 1)
        self.assertIsNone(e1["cooldown_until"])
        self.assertFalse(is_cooling(e1, t0))

        e2 = record_failure(health, "fuyao", "market_snapshot", 0.5, "SOURCE_UNAVAILABLE", "code=5003", now=t0)
        self.assertEqual(e2["consecutive_failures"], 2)
        self.assertIsNone(e2["cooldown_until"])
        self.assertFalse(is_cooling(e2, t0 + timedelta(minutes=1)))

        e3 = record_failure(health, "fuyao", "market_snapshot", 0.5, "SOURCE_UNAVAILABLE", "third", now=t0 + timedelta(minutes=2))
        self.assertEqual(e3["consecutive_failures"], 3)
        self.assertIsNone(e3["cooldown_until"])
        self.assertFalse(is_cooling(e3, t0 + timedelta(minutes=3)))
        self.assertEqual(
            order_by_health(["fuyao", "sina"], "market_snapshot", health, t0 + timedelta(minutes=3)),
            ["fuyao", "sina"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            h_path = Path(tmp) / "source_health.json"
            notes = save_health(h_path, {health_key("fuyao", "market_snapshot"): e3})
            self.assertEqual(notes, [])
            loaded, load_notes = load_health(h_path)
            self.assertEqual(load_notes, [])
            self.assertEqual(loaded["fuyao.market_snapshot"]["consecutive_failures"], 3)
            self.assertIn("SOURCE_UNAVAILABLE: third", loaded["fuyao.market_snapshot"]["last_error"])
            self.assertIsNone(loaded["fuyao.market_snapshot"]["cooldown_until"])
            self.assertFalse(is_cooling(loaded["fuyao.market_snapshot"], t0 + timedelta(minutes=3)))

            # Legacy source_health.json with residual future cooldown_until / probe_until is tolerated and ignored
            future_iso = (t0 + timedelta(hours=36)).isoformat()
            legacy_payload = {
                "version": 1,
                "sources": {
                    "fuyao.board_index_bars": {
                        "consecutive_failures": 4,
                        "last_failure_at": t0.isoformat(),
                        "last_error": "SOURCE_UNAVAILABLE: code=5003",
                        "cooldown_until": future_iso,
                        "probe_until": future_iso,
                    }
                },
            }
            self.assertFalse(is_cooling(legacy_payload["sources"]["fuyao.board_index_bars"], t0 + timedelta(minutes=1)))
            h_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
            legacy_loaded, legacy_notes = load_health(h_path)
            self.assertEqual(legacy_notes, [])
            self.assertEqual(legacy_loaded["fuyao.board_index_bars"]["consecutive_failures"], 4)
            self.assertIn("5003", legacy_loaded["fuyao.board_index_bars"]["last_error"])
            self.assertIsNone(legacy_loaded["fuyao.board_index_bars"]["cooldown_until"])
            self.assertIsNone(legacy_loaded["fuyao.board_index_bars"]["probe_until"])
            self.assertFalse(is_cooling(legacy_loaded["fuyao.board_index_bars"], t0 + timedelta(minutes=1)))

    def test_health_no_probe_lockout_and_success_resets_failure_stats(self) -> None:
        t0 = datetime(2026, 11, 20, 9, 0, tzinfo=SHANGHAI)
        health: dict[str, dict] = {}
        record_success(health, "c", "daily_bars", 0.1, now=t0 - timedelta(hours=2))
        for src in ("a", "b", "c"):
            record_failure(health, src, "daily_bars", 1.0, "TIMEOUT", "down 1", now=t0)
            record_failure(health, src, "daily_bars", 1.0, "TIMEOUT", "down 2", now=t0)

        t_mid = t0 + timedelta(minutes=5)
        self.assertIsNone(claim_recovery_probe(["a", "c", "b"], "daily_bars", health, now=t_mid))
        self.assertEqual(retry_after_seconds(["a", "c", "b"], "daily_bars", health, now=t_mid), 0.0)
        self.assertEqual(
            order_by_health(["a", "c", "b", "fallback"], "daily_bars", health, now=t_mid),
            ["a", "c", "b", "fallback"],
        )

        # When "b" succeeds, its failure stats and last_error clear while stats on other sources stay intact
        record_success(health, "b", "daily_bars", 0.15, now=t_mid + timedelta(seconds=5))
        self.assertEqual(health["b.daily_bars"]["consecutive_failures"], 0)
        self.assertIsNone(health["b.daily_bars"]["last_error"])
        self.assertIsNone(health["b.daily_bars"]["cooldown_until"])
        self.assertIsNone(health["b.daily_bars"]["probe_until"])
        self.assertEqual(health["a.daily_bars"]["consecutive_failures"], 2)

    def test_new_five_datasets_routing_required_fields_and_credential_fallback(self) -> None:
        self.assertEqual(set(DEFAULT_ORDER.keys()), set(DATASETS.keys()))
        self.assertEqual(set(_PROBE_SPECS.keys()), set(DATASETS.keys()))
        self.assertEqual(len(DATASETS), 28)
        self.assertEqual(DEFAULT_ORDER["trade_calendar"], ("fuyao", "tushare", "tencent", "baostock"))
        self.assertEqual(DEFAULT_ORDER["daily_bars"], ("local_history", "fuyao", "tushare", "tencent", "baostock"))
        self.assertEqual(DEFAULT_ORDER["board_index_bars"], ("fuyao", "tushare", "local_history"))
        self.assertEqual(DEFAULT_ORDER["board_index_snapshot"], ("fuyao", "tencent"))
        self.assertEqual(DEFAULT_ORDER["southbound_flow"], ("eastmoney",))

        with tempfile.TemporaryDirectory() as tmp:
            no_key = _make_settings(Path(tmp), creds={})
            with_ts = _make_settings(Path(tmp), creds={"TUSHARE_TOKEN": "tk"})

            # 1. dragon_tiger without TUSHARE_TOKEN skips tushare cleanly -> eastmoney
            with (
                patch("data.tushare.fetch_dragon_tiger") as ts_dt,
                patch(
                    "data.eastmoney.fetch_dragon_tiger",
                    return_value=_make_result("dragon_tiger", "eastmoney", [{"symbol": "300843.SZ", "trade_date": "2026-11-30"}]),
                ) as em_dt,
            ):
                dt_res = fetch("dragon_tiger", no_key, trade_date="2026-11-30", include_seats=False)
            ts_dt.assert_not_called()
            em_dt.assert_called_once()
            self.assertEqual(dt_res.source, "eastmoney")
            self.assertEqual(dt_res.attempts[0].error_code, "MISSING_CREDENTIAL")
            health_map, _ = load_health(health_file_path(no_key))
            self.assertNotIn("tushare.dragon_tiger", health_map)

            # 2. margin_trading required_fields=("financing_mv_ratio_pct",) bypasses tushare -> eastmoney without health penalty
            with (
                patch("data.tushare.fetch_margin_trading") as ts_mt,
                patch(
                    "data.eastmoney.fetch_margin_trading",
                    return_value=_make_result("margin_trading", "eastmoney", [{"symbol": "600519.SH", "financing_mv_ratio_pct": 0.85}]),
                ) as em_mt,
            ):
                mt_res = fetch(
                    "margin_trading",
                    with_ts,
                    symbol="600519.SH",
                    start="2026-11-26",
                    end="2026-11-30",
                    required_fields=("financing_mv_ratio_pct",),
                )
            ts_mt.assert_not_called()
            em_mt.assert_called_once()
            self.assertEqual(mt_res.source, "eastmoney")
            self.assertEqual(mt_res.attempts[0].error_code, "FIELD_NOT_PROVIDED")

            # 3. northbound_flow required_fields=("sh_buy_amount",) bypasses tushare -> eastmoney
            with (
                patch("data.tushare.fetch_northbound_flow") as ts_nb,
                patch(
                    "data.eastmoney.fetch_northbound_flow",
                    return_value=_make_result("northbound_flow", "eastmoney", [{"trade_date": "2024-08-16", "sh_buy_amount": 5e10}]),
                ) as em_nb,
            ):
                nb_res = fetch(
                    "northbound_flow",
                    with_ts,
                    trade_date="2024-08-16",
                    required_fields=("sh_buy_amount",),
                )
            ts_nb.assert_not_called()
            em_nb.assert_called_once()
            self.assertEqual(nb_res.source, "eastmoney")
            self.assertEqual(nb_res.attempts[0].error_code, "FIELD_NOT_PROVIDED")

            # 4. block_trades required_fields=("premium_pct",) bypasses tushare -> eastmoney
            with (
                patch("data.tushare.fetch_block_trades") as ts_bt,
                patch(
                    "data.eastmoney.fetch_block_trades",
                    return_value=_make_result("block_trades", "eastmoney", [{"symbol": "301328.SZ", "premium_pct": -9.77}]),
                ) as em_bt,
            ):
                bt_res = fetch(
                    "block_trades",
                    with_ts,
                    trade_date="2026-11-30",
                    required_fields=("premium_pct",),
                )
            ts_bt.assert_not_called()
            em_bt.assert_called_once()
            self.assertEqual(bt_res.source, "eastmoney")
            self.assertEqual(bt_res.attempts[0].error_code, "FIELD_NOT_PROVIDED")

            # 5. southbound_flow routes strictly to eastmoney even with TUSHARE_TOKEN and rejects tushare override
            with (
                patch("data.tushare.fetch_northbound_flow") as ts_sb_never,
                patch(
                    "data.eastmoney.fetch_southbound_flow",
                    return_value=_make_result("southbound_flow", "eastmoney", [{"trade_date": "2026-11-30", "total_net_buy": 5.2e9}]),
                ) as em_sb,
            ):
                sb_res = fetch("southbound_flow", with_ts, start="2026-11-26", end="2026-11-30")
            ts_sb_never.assert_not_called()
            em_sb.assert_called_once()
            self.assertEqual(sb_res.source, "eastmoney")
            self.assertEqual([a.source for a in sb_res.attempts], ["eastmoney"])

            bad_sb = _make_settings(Path(tmp), config={"data": {"sources": {"southbound_flow": ["tushare"]}}})
            with self.assertRaises(ConfigError):
                fetch("southbound_flow", bad_sb, trade_date="2026-11-30")

            # 6. Validation errors on new datasets
            with self.assertRaises(ValueError):
                fetch("dragon_tiger", with_ts, trade_date="2026-11-30", start="2026-11-01")
            with self.assertRaises(ValueError):
                fetch("northbound_flow", with_ts, symbol="600519.SH", trade_date="2026-11-30")
            with self.assertRaises(ValueError):
                fetch("southbound_flow", with_ts, trade_date="2026-11-30", start="2026-11-01")

    def test_router_no_cooldown_blocking_ignores_legacy_cooldown_and_keeps_health_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"TUSHARE_TOKEN": "tk"})
            t0 = datetime(2026, 11, 20, 16, 0, tzinfo=SHANGHAI)

            # 1) Fail both tushare & eastmoney twice on dragon_tiger -> stats recorded, NO cooldown blocking
            for i in range(2):
                with (
                    patch("data.router.now_shanghai", return_value=t0 + timedelta(minutes=i)),
                    patch("data.tushare.fetch_dragon_tiger", side_effect=SourceError("TIMEOUT", "ts down")),
                    patch("data.eastmoney.fetch_dragon_tiger", side_effect=SourceError("SOURCE_UNAVAILABLE", "em down")),
                ):
                    r_fail = fetch("dragon_tiger", settings, trade_date="2026-11-20")
                self.assertEqual(r_fail.status, "error")

            h1, _ = load_health(health_file_path(settings))
            self.assertEqual(h1["tushare.dragon_tiger"]["consecutive_failures"], 2)
            self.assertEqual(h1["eastmoney.dragon_tiger"]["consecutive_failures"], 2)
            self.assertIsNone(h1["tushare.dragon_tiger"]["cooldown_until"])
            self.assertIsNone(h1["eastmoney.dragon_tiger"]["cooldown_until"])

            # 2) Immediately after (t0 + 3m): BOTH sources are STILL attempted (no 36h skip); doctor retry_after_seconds == 0.0
            t_next = t0 + timedelta(minutes=3)
            with (
                patch("data.router.now_shanghai", return_value=t_next),
                patch("data.tushare.fetch_dragon_tiger", side_effect=SourceError("TIMEOUT", "still down")) as ts_3,
                patch(
                    "data.eastmoney.fetch_dragon_tiger",
                    return_value=_make_result("dragon_tiger", "eastmoney", [{"symbol": "300843.SZ", "trade_date": "2026-11-20"}]),
                ) as em_3,
            ):
                r_rec = fetch("dragon_tiger", settings, trade_date="2026-11-20")
                doc = doctor(settings, probe=False)
            ts_3.assert_called_once()
            em_3.assert_called_once()
            self.assertEqual(r_rec.source, "eastmoney")
            self.assertEqual(r_rec.status, "partial")
            dt_doc = {r["id"]: r for r in doc["datasets"]}["dragon_tiger"]
            self.assertEqual(dt_doc["retry_after_seconds"], 0.0)
            h2, _ = load_health(health_file_path(settings))
            self.assertEqual(h2["tushare.dragon_tiger"]["consecutive_failures"], 3)
            self.assertEqual(h2["eastmoney.dragon_tiger"]["consecutive_failures"], 0)
            self.assertIsNotNone(h2["eastmoney.dragon_tiger"]["last_success_at"])

            # 3) Residual future cooldown_until in source_health.json does NOT block fuyao
            h_path = health_file_path(settings)
            h_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "sources": {
                            "fuyao.board_index_bars": {
                                "consecutive_failures": 5,
                                "last_failure_at": t0.isoformat(),
                                "last_error": "SOURCE_UNAVAILABLE: code=5003",
                                "cooldown_until": (t0 + timedelta(hours=36)).isoformat(),
                                "probe_until": (t0 + timedelta(minutes=15)).isoformat(),
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            settings_fy = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk", "TUSHARE_TOKEN": "tk"})
            with (
                patch("data.router.now_shanghai", return_value=t0 + timedelta(minutes=5)),
                patch(
                    "data.fuyao.fetch_board_index_bars",
                    return_value=_make_result("board_index_bars", "fuyao", [{"board_code": "000300.SH", "trade_date": "2026-11-20", "close": 4000.0}]),
                ) as fy_ok,
                patch("data.tushare.fetch_board_index_bars") as ts_unused,
            ):
                r_fy = fetch("board_index_bars", settings_fy, symbol="000300.SH", start="2026-11-10", end="2026-11-20")
            fy_ok.assert_called_once()
            ts_unused.assert_not_called()
            self.assertEqual(r_fy.source, "fuyao")
            h3, _ = load_health(health_file_path(settings_fy))
            self.assertEqual(h3["fuyao.board_index_bars"]["consecutive_failures"], 0)
            self.assertIsNone(h3["fuyao.board_index_bars"]["cooldown_until"])

            # 4) Capability/coverage errors still do NOT increment consecutive_failures
            with (
                patch("data.router.now_shanghai", return_value=t0 + timedelta(minutes=10)),
                patch("data.fuyao.fetch_board_index_bars", side_effect=SourceError("HISTORY_COVERAGE", ">5y")),
                patch("data.tushare.fetch_board_index_bars", return_value=_make_result("board_index_bars", "tushare", [{"board_code": "886042.TI"}])),
            ):
                r_cap = fetch("board_index_bars", settings_fy, symbol="886042.TI", start="2019-01-01", end="2026-11-20")
            self.assertEqual(r_cap.source, "tushare")
            h4, _ = load_health(health_file_path(settings_fy))
            self.assertEqual(h4["fuyao.board_index_bars"]["consecutive_failures"], 0)

    def test_board_index_bars_broad_index_fallback_to_tushare_and_local_history(self) -> None:
        import polars as pl
        from data import tushare as ts_mod

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk", "TUSHARE_TOKEN": "tk"})

            # 1) fuyao fails (code=5003) on 000300.SH -> falls back to real tushare.fetch_board_index_bars (index_daily)
            ts_payloads: list[dict] = []

            def fake_ts_http(url: str, **kw):
                payload = json.loads(kw["body"].decode("utf-8"))
                ts_payloads.append(payload)
                resp = {
                    "code": 0,
                    "msg": "",
                    "data": {
                        "fields": ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"],
                        "items": [
                            ["000300.SH", "20261125", 3980.0, 4010.0, 3970.0, 4000.0, 3975.0, 0.6289, 150000000.0, 380000000.0],
                            ["000300.SH", "20261126", 4002.0, 4025.0, 3995.0, 4020.0, 4000.0, 0.5, 160000000.0, 400000000.0],
                        ],
                    },
                }
                return json.dumps(resp).encode("utf-8"), datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI)

            orig_ts_bars = ts_mod.fetch_board_index_bars
            with (
                patch("data.fuyao.fetch_board_index_bars", side_effect=SourceError("SOURCE_UNAVAILABLE", "code=5003")),
                patch("data.tushare.fetch_board_index_bars", side_effect=lambda p, c: orig_ts_bars(p, c, http=fake_ts_http)),
            ):
                res_ts = fetch("board_index_bars", settings, symbol="000300.SH", start="2026-11-20", end="2026-11-26")

            self.assertEqual(res_ts.source, "tushare")
            self.assertEqual(res_ts.endpoint, "index_daily")
            self.assertEqual(ts_payloads[0]["api_name"], "index_daily")
            self.assertEqual(len(res_ts.records), 2)
            self.assertEqual(res_ts.records[-1]["close"], 4020.0)
            self.assertEqual(res_ts.records[-1]["amount"], 400_000_000_000.0)

            # 2) Both fuyao and tushare fail -> falls back to local_history (history/aux/board_index_bars)
            aux_dir = settings.path("data") / "history" / "aux" / "board_index_bars"
            aux_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "board_code": "000300.SH",
                        "trade_date": "2026-11-25",
                        "open": 3980.0,
                        "high": 4010.0,
                        "low": 3970.0,
                        "close": 4000.0,
                        "prev_close": 3975.0,
                        "volume": 15_000_000_000.0,
                        "amount": 380_000_000_000.0,
                        "pct_change": 0.6289,
                        "turnover_rate": None,
                    },
                    {
                        "board_code": "000300.SH",
                        "trade_date": "2026-11-26",
                        "open": 4002.0,
                        "high": 4025.0,
                        "low": 3995.0,
                        "close": 4020.0,
                        "prev_close": 4000.0,
                        "volume": 16_000_000_000.0,
                        "amount": 400_000_000_000.0,
                        "pct_change": 0.5,
                        "turnover_rate": None,
                    },
                ]
            ).write_parquet(aux_dir / "year=2026.parquet")

            with (
                patch("data.fuyao.fetch_board_index_bars", side_effect=SourceError("SOURCE_UNAVAILABLE", "code=5003")),
                patch("data.tushare.fetch_board_index_bars", side_effect=SourceError("TIMEOUT", "ts down")),
            ):
                res_lh = fetch("board_index_bars", settings, symbol="000300.SH", start="2026-11-20", end="2026-11-26")

            self.assertEqual(res_lh.source, "local_history")
            self.assertEqual(res_lh.endpoint, "local_history/aux/board_index_bars")
            self.assertEqual(len(res_lh.records), 2)
            self.assertEqual(res_lh.records[-1]["close"], 4020.0)
            self.assertEqual(
                [(a.source, a.ok) for a in res_lh.attempts],
                [("fuyao", False), ("tushare", False), ("local_history", True)],
            )

    def test_board_index_snapshot_fallback_to_tencent_and_ti_guard(self) -> None:
        from data import tencent as tc_mod

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk"})

            arr = [""] * 45
            arr[1] = "沪深300"
            arr[2] = "000300"
            arr[3] = "3994.82"
            arr[4] = "4005.79"
            arr[5] = "3994.77"
            arr[6] = "137128953"
            arr[30] = "20261207141500"
            arr[32] = "-0.27"
            arr[33] = "4007.48"
            arr[34] = "3968.62"
            arr[37] = "34619990"
            qt_body = f'v_sh000300="{"~".join(arr)}";'.encode("gb18030")
            orig_tc_snap = tc_mod.fetch_board_index_snapshot

            def fake_tc_http(url: str, **kw):
                return qt_body, datetime(2026, 12, 7, 14, 15, 1, tzinfo=SHANGHAI)

            # 1) 000300.SH: fuyao fails -> falls back to real tencent.fetch_board_index_snapshot
            with (
                patch("data.fuyao.fetch_board_index_snapshot", side_effect=SourceError("SOURCE_UNAVAILABLE", "code=5003")),
                patch("data.tencent.fetch_board_index_snapshot", side_effect=lambda p, c: orig_tc_snap(p, c, http=fake_tc_http)),
            ):
                res_sh = fetch("board_index_snapshot", settings, symbols=["000300.SH"])

            self.assertEqual(res_sh.source, "tencent")
            self.assertEqual(res_sh.status, "partial")
            self.assertEqual(len(res_sh.records), 1)
            self.assertEqual(res_sh.records[0]["board_code"], "000300.SH")
            self.assertEqual(res_sh.records[0]["last"], 3994.82)
            self.assertEqual(res_sh.units["last"], "points")

            # 2) 886042.TI: fuyao fails -> tencent raises CAPABILITY_UNAVAILABLE (no HTTP call, no health penalty)
            tc_http_called = False

            def never_http(url: str, **kw):
                nonlocal tc_http_called
                tc_http_called = True
                return b"", datetime.now(SHANGHAI)

            with (
                patch("data.fuyao.fetch_board_index_snapshot", side_effect=SourceError("SOURCE_UNAVAILABLE", "code=5003")),
                patch("data.tencent.fetch_board_index_snapshot", side_effect=lambda p, c: orig_tc_snap(p, c, http=never_http)),
            ):
                res_ti = fetch("board_index_snapshot", settings, symbols=["886042.TI"])

            self.assertFalse(tc_http_called)
            self.assertEqual(res_ti.status, "error")
            self.assertIsNone(res_ti.source)
            self.assertEqual(
                [(a.source, a.error_code) for a in res_ti.attempts],
                [("fuyao", "SOURCE_UNAVAILABLE"), ("tencent", "CAPABILITY_UNAVAILABLE")],
            )
            h_map, _ = load_health(health_file_path(settings))
            self.assertEqual(h_map["tencent.board_index_snapshot"]["consecutive_failures"], 0)
            self.assertIsNone(h_map["tencent.board_index_snapshot"]["last_failure_at"])

    def test_baostock_optional_unavailable_fallback_and_doctor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(
                Path(tmp),
                config={"data": {"sources": {"daily_bars": ["baostock", "tencent"], "trade_calendar": ["baostock", "tencent"]}}},
            )

            # 1) Missing optional package via is_baostock_installed() == False -> skips cleanly without health penalty
            with ExitStack() as stack:
                for p in (
                    patch("data.baostock.is_baostock_installed", return_value=False),
                    patch("data.tencent.fetch_daily_bars", return_value=_make_result("daily_bars", "tencent", [{"symbol": "600000.SH"}])),
                    patch("data.tencent.fetch_trade_calendar", return_value=_make_result("trade_calendar", "tencent", [{"trade_date": "2026-11-26"}])),
                    patch("data.tencent.fetch_realtime_quote", return_value=_make_result("realtime_quote", "tencent", [{"symbol": "600000.SH"}])),
                    patch("data.tencent.fetch_board_index_snapshot", return_value=_make_result("board_index_snapshot", "tencent", [{"board_code": "000300.SH"}])),
                    patch("data.tencent.fetch_auction_snapshot", return_value=_make_result("auction_snapshot", "tencent", [{"symbol": "600000.SH"}])),
                    patch("data.sina.fetch_market_snapshot", return_value=_make_result("market_snapshot", "sina", [{"symbol": "600000.SH"}])),
                    patch("data.sina.fetch_stock_list", return_value=_make_result("stock_list", "sina", [{"symbol": "600000.SH"}])),
                    patch("data.eastmoney.fetch_dragon_tiger", return_value=_make_result("dragon_tiger", "eastmoney", [{"symbol": "600000.SH"}])),
                    patch("data.eastmoney.fetch_margin_trading", return_value=_make_result("margin_trading", "eastmoney", [{"symbol": "600000.SH"}])),
                    patch("data.eastmoney.fetch_northbound_flow", return_value=_make_result("northbound_flow", "eastmoney", [{"trade_date": "2026-11-26"}])),
                    patch("data.eastmoney.fetch_southbound_flow", return_value=_make_result("southbound_flow", "eastmoney", [{"trade_date": "2026-11-26"}])),
                    patch("data.eastmoney.fetch_block_trades", return_value=_make_result("block_trades", "eastmoney", [{"symbol": "600000.SH"}])),
                ):
                    stack.enter_context(p)
                res_bars = fetch("daily_bars", settings, symbol="600000.SH", start="2026-11-20", end="2026-11-26")
                doc_off = doctor(settings, probe=False)
                doc_on = doctor(settings, probe=True)

            self.assertEqual(res_bars.source, "tencent")
            self.assertEqual(res_bars.attempts[0].source, "baostock")
            self.assertEqual(res_bars.attempts[0].error_code, "CAPABILITY_UNAVAILABLE")
            h_map, _ = load_health(health_file_path(settings))
            self.assertNotIn("baostock.daily_bars", h_map)
            for doc in (doc_off, doc_on):
                by_id = {r["id"]: r for r in doc["datasets"]}
                self.assertEqual(by_id["daily_bars"]["effective"], "tencent")
                self.assertTrue(any(p["source"] == "baostock" and "CAPABILITY_UNAVAILABLE" in p["reason"] for p in by_id["daily_bars"]["pending"]))
                self.assertTrue(any(p["source"] == "baostock" and "CAPABILITY_UNAVAILABLE" in p["reason"] for p in by_id["trade_calendar"]["pending"]))

            # 2) Even if is_baostock_installed() returns True yet baostock fails import inside adapter, fallback still reports CAPABILITY_UNAVAILABLE cleanly
            with (
                patch("data.baostock.is_baostock_installed", return_value=True),
                patch.dict("sys.modules", {"baostock": None}),
                patch("data.tencent.fetch_daily_bars", return_value=_make_result("daily_bars", "tencent", [{"symbol": "600000.SH"}])),
            ):
                res_imp = fetch("daily_bars", settings, symbol="600000.SH", start="2026-11-20", end="2026-11-26")
            self.assertEqual(res_imp.source, "tencent")
            self.assertEqual(res_imp.attempts[0].error_code, "CAPABILITY_UNAVAILABLE")
            h_map2, _ = load_health(health_file_path(settings))
            self.assertNotIn("baostock.daily_bars", h_map2)

            # 3) When baostock IS available and tencent fails, daily_bars & trade_calendar fall back to baostock
            settings_tb = _make_settings(
                Path(tmp),
                config={"data": {"sources": {"daily_bars": ["tencent", "baostock"], "trade_calendar": ["tencent", "baostock"]}}},
            )
            with (
                patch("data.baostock.is_baostock_installed", return_value=True),
                patch("data.tencent.fetch_daily_bars", side_effect=SourceError("TIMEOUT", "down")),
                patch("data.baostock.fetch_daily_bars", return_value=_make_result("daily_bars", "baostock", [{"symbol": "600000.SH", "trade_date": "2026-11-26"}])),
                patch("data.tencent.fetch_trade_calendar", side_effect=SourceError("TIMEOUT", "down")),
                patch("data.baostock.fetch_trade_calendar", return_value=_make_result("trade_calendar", "baostock", [{"trade_date": "2026-11-26"}])),
            ):
                res_ok = fetch("daily_bars", settings_tb, symbol="600000.SH", start="2026-11-20", end="2026-11-26")
                res_cal_ok = fetch("trade_calendar", settings_tb, start="2026-11-20", end="2026-11-26")
            self.assertEqual(res_ok.source, "baostock")
            self.assertEqual(res_ok.status, "partial")
            self.assertEqual([g.code for g in res_ok.gaps], ["TIMEOUT"])
            self.assertEqual(res_cal_ok.source, "baostock")
            self.assertEqual(res_cal_ok.status, "partial")

    def test_bypassed_field_not_provided_omitted_when_fallback_satisfies_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"FUYAO_API_KEY": "fk"})
            tc_res = DataResult(
                dataset="realtime_quote",
                source="tencent",
                endpoint="https://qt.gtimg.cn/q=",
                requested_at=datetime(2026, 12, 2, 9, 27, tzinfo=SHANGHAI),
                records=[{"symbol": "600392.SH", "last": 15.71, "prev_close": 15.51, "limit_up": 17.06, "limit_down": 13.96}],
                gaps=[Gap(code="FIELD_NOT_PROVIDED", message="盘口量未核实", source="tencent", field="bid1_volume")],
            )
            with (
                patch("data.fuyao.fetch_realtime_quote") as fy_mock,
                patch("data.tencent.fetch_realtime_quote", return_value=tc_res),
            ):
                res = fetch(
                    "realtime_quote",
                    settings,
                    required_fields=("last", "prev_close", "limit_up", "limit_down"),
                    symbols=["600392.SH"],
                )
            fy_mock.assert_not_called()
            self.assertEqual(res.source, "tencent")
            self.assertEqual(res.attempts[0].source, "fuyao")
            self.assertEqual(res.attempts[0].error_code, "FIELD_NOT_PROVIDED")
            self.assertFalse(any(g.source == "fuyao" and g.code == "FIELD_NOT_PROVIDED" for g in res.gaps))
            self.assertEqual([(g.source, g.field) for g in res.gaps], [("tencent", "bid1_volume")])

            # When no source covers required_fields, all bypassed FIELD_NOT_PROVIDED gaps remain visible
            with (
                patch("data.fuyao.fetch_realtime_quote") as fy_mock2,
                patch("data.tencent.fetch_realtime_quote") as tc_mock2,
            ):
                res_err = fetch(
                    "realtime_quote",
                    settings,
                    required_fields=("bid1_volume",),
                    symbols=["600392.SH"],
                )
            fy_mock2.assert_not_called()
            tc_mock2.assert_not_called()
            self.assertEqual(res_err.status, "error")
            self.assertEqual(
                [(g.source, g.code) for g in res_err.gaps],
                [("fuyao", "FIELD_NOT_PROVIDED"), ("tencent", "FIELD_NOT_PROVIDED")],
            )

    def test_fetch_market_context_ttl_cache_workspace_isolation_and_fast_fallback(self) -> None:
        from data.router import clear_market_context_cache, fetch_market_context

        clear_market_context_cache()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ws_a = Path(tmp) / "ws_a"
                ws_b = Path(tmp) / "ws_b"
                settings_a = _make_settings(ws_a, creds={"FUYAO_API_KEY": "fk"})
                settings_b = _make_settings(ws_b, creds={"FUYAO_API_KEY": "fk"})

                snap_ok = DataResult(
                    dataset="market_snapshot",
                    source="fuyao",
                    endpoint="/api/a-share/prices/snapshot",
                    requested_at=datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI),
                    as_of=datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI),
                    records=[
                        {"symbol": "600000.SH", "pct_change": 1.2, "amount": 1000.0},
                        {"symbol": "000001.SZ", "pct_change": -0.5, "amount": 500.0},
                    ],
                )
                idx_rows = [
                    {"symbol": "000001.SH", "name": "上证指数", "last": 3300.0, "change_pct": 0.4}
                ]

                # 1) 同工作区 60 秒内连续调用仅拉取 1 次，且返回深拷贝防调用方污染缓存
                with (
                    patch("data.fuyao.fetch_market_snapshot", return_value=snap_ok) as fy_snap,
                    patch("data.fuyao.fetch_index_snapshot", return_value=(idx_rows, snap_ok.as_of, [])) as fy_idx,
                    patch("data.sina.fetch_market_snapshot") as sina_snap,
                ):
                    c1 = fetch_market_context(settings_a, allow_slow_fallback=False)
                    self.assertIsNotNone(c1)
                    assert c1 is not None
                    c1["advancing"] = 999
                    c1["indices"][0]["last"] = -1.0

                    c2 = fetch_market_context(settings_a, allow_slow_fallback=False)
                    self.assertIsNotNone(c2)
                    assert c2 is not None
                    self.assertEqual(c2["advancing"], 1)
                    self.assertEqual(c2["declining"], 1)
                    self.assertEqual(c2["indices"][0]["last"], 3300.0)
                    self.assertEqual(fy_snap.call_count, 1)
                    self.assertEqual(fy_idx.call_count, 1)
                    sina_snap.assert_not_called()

                    # 2) 不同工作区缓存严格隔离
                    c_b = fetch_market_context(settings_b, allow_slow_fallback=False)
                    self.assertIsNotNone(c_b)
                    self.assertEqual(fy_snap.call_count, 2)
                    self.assertEqual(fy_idx.call_count, 2)

                # 3) allow_slow_fallback=False 且主源扶摇超时时：绝不回退新浪分页，也不回退陈旧 last_good，快速降级返回仅有指数
                clear_market_context_cache()
                last_good = settings_a.path("data") / "last_good" / "market_snapshot.json"
                last_good.parent.mkdir(parents=True, exist_ok=True)
                last_good.write_text(json.dumps(snap_ok.to_dict(), ensure_ascii=False), encoding="utf-8")

                with (
                    patch("data.fuyao.fetch_market_snapshot", side_effect=SourceError("TIMEOUT", "fuyao timeout")) as fy_snap_to,
                    patch("data.sina.fetch_market_snapshot") as sina_snap_no,
                    patch("data.fuyao.fetch_index_snapshot", return_value=(idx_rows, snap_ok.as_of, [])) as fy_idx_ok,
                ):
                    degraded = fetch_market_context(settings_a, allow_slow_fallback=False)
                    self.assertIsNotNone(degraded)
                    assert degraded is not None
                    self.assertNotIn("advancing", degraded)
                    self.assertEqual(degraded["indices"], idx_rows)
                    self.assertEqual(degraded["source"], "fuyao")
                    self.assertEqual(fy_snap_to.call_count, 1)
                    self.assertEqual(fy_idx_ok.call_count, 1)
                    sina_snap_no.assert_not_called()

                    # 同工作区在 TTL 内再次调用直接复用降级结果，不重复触发超时风暴
                    degraded2 = fetch_market_context(settings_a, allow_slow_fallback=False)
                    self.assertEqual(degraded2, degraded)
                    self.assertEqual(fy_snap_to.call_count, 1)

                # 4) 指数快照也失败时快速降级返回 None，且仍不回退新浪
                clear_market_context_cache()
                with (
                    patch("data.fuyao.fetch_market_snapshot", side_effect=SourceError("TIMEOUT", "fuyao timeout")),
                    patch("data.fuyao.fetch_index_snapshot", side_effect=SourceError("TIMEOUT", "index timeout")),
                    patch("data.sina.fetch_market_snapshot") as sina_snap_none,
                ):
                    none_ctx = fetch_market_context(settings_a, allow_slow_fallback=False)
                    self.assertIsNone(none_ctx)
                    sina_snap_none.assert_not_called()

                # 5) 默认 allow_slow_fallback=True 保持向后兼容，允许回退新浪
                clear_market_context_cache()
                sina_ok = DataResult(
                    dataset="market_snapshot",
                    source="sina",
                    endpoint="/sina",
                    requested_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                    received_at=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
                    records=[{"symbol": "600000.SH", "pct_change": 2.5, "amount": 800.0}],
                )
                with (
                    patch("data.fuyao.fetch_market_snapshot", side_effect=SourceError("TIMEOUT", "fuyao timeout")),
                    patch("data.fuyao.fetch_index_snapshot", side_effect=SourceError("TIMEOUT", "index timeout")),
                    patch("data.sina.fetch_market_snapshot", return_value=sina_ok) as sina_snap_fb,
                ):
                    fb_ctx = fetch_market_context(settings_a, allow_slow_fallback=True)
                    self.assertIsNotNone(fb_ctx)
                    assert fb_ctx is not None
                    self.assertEqual(fb_ctx["advancing"], 1)
                    self.assertEqual(fb_ctx["source"], "sina")
                    self.assertEqual(sina_snap_fb.call_count, 1)
        finally:
            clear_market_context_cache()


if __name__ == "__main__":
    unittest.main()
