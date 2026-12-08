"""四个数据源适配器离线单元测试（全假 http，不联网）。"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from core.market import SHANGHAI
from data import fuyao, sina, tencent, tushare
from data.http import SourceError


def _ts_response(fields: list[str], items: list[list], *, has_more: bool = False) -> bytes:
    return json.dumps(
        {
            "code": 0,
            "msg": "",
            "data": {"fields": fields, "items": items, "has_more": has_more},
        }
    ).encode("utf-8")


class FuyaoAdapterTests(unittest.TestCase):
    def test_market_snapshot_units_gaps_and_truncation(self) -> None:
        payload = {
            "code": 0,
            "message": "ok",
            "data": {
                "timestamp": 1795676400000,
                "total": 3,
                "item": [
                    {
                        "thscode": "600000.SH",
                        "last_price": 10.72,
                        "prev_price": 10.67,
                        "open_price": 0,
                        "high_price": 10.72,
                        "low_price": 10.53,
                        "volume": 52604103,
                        "turnover": 560353210,
                        "price_change_ratio_pct": 0.47,
                    }
                ],
            },
        }

        def fake_http(url, **kwargs):
            return json.dumps(payload).encode("utf-8"), datetime(2026, 11, 26, 15, 1, tzinfo=SHANGHAI)

        res = fuyao.fetch_market_snapshot({}, "fake_key", http=fake_http)
        self.assertEqual(res.source, "fuyao")
        self.assertEqual(res.status, "partial")
        self.assertIsNotNone(res.as_of)
        row = res.records[0]
        self.assertEqual(row["symbol"], "600000.SH")
        self.assertIsNone(row["open"])
        self.assertEqual(row["volume"], 52604103.0)
        self.assertEqual(row["amount"], 560353210.0)
        gap_pairs = {(g.code, g.field) for g in res.gaps}
        self.assertIn(("FIELD_NOT_PROVIDED", "name"), gap_pairs)
        self.assertIn(("FIELD_NOT_PROVIDED", "turnover_rate"), gap_pairs)
        self.assertIn(("FIELD_NOT_PROVIDED", "total_mv"), gap_pairs)
        self.assertIn(("FIELD_NOT_PROVIDED", "float_mv"), gap_pairs)
        self.assertIn(("POSSIBLY_TRUNCATED", None), gap_pairs)

    def test_realtime_quote_missing_symbol_and_calendar_and_errors(self) -> None:
        quote_payload = {
            "code": 0,
            "data": {
                "timestamp": 1795676400000,
                "item": [
                    {
                        "thscode": "600000.SH",
                        "last_price": 10.72,
                        "prev_price": 10.67,
                        "open_price": 10.68,
                        "high_price": 10.72,
                        "low_price": 10.53,
                        "volume": 100,
                        "turnover": 1072,
                        "price_change_ratio_pct": 0.47,
                    }
                ],
            },
        }
        res = fuyao.fetch_realtime_quote(
            {"symbols": ["600000.SH", "000001.SZ"]},
            "fake_key",
            http=lambda url, **kw: (json.dumps(quote_payload).encode("utf-8"), datetime.now(SHANGHAI)),
        )
        self.assertTrue(any(g.code == "NO_DATA" and g.symbol == "000001.SZ" for g in res.gaps))

        cal_payload = {
            "code": 0,
            "data": {"timestamp": 1795676400000, "item": [{"date": "20261125", "date_ms": 1795536000000}]},
        }
        cal = fuyao.fetch_trade_calendar(
            {"start": "2026-11-24", "end": "2026-11-26"},
            "fake_key",
            http=lambda url, **kw: (json.dumps(cal_payload).encode("utf-8"), datetime.now(SHANGHAI)),
        )
        self.assertEqual(cal.status, "ok")
        self.assertEqual(cal.records, [{"trade_date": "2026-11-25"}])

        for code, expected in [
            (2001, "ACCESS_DENIED"),
            (4001, "RATE_LIMITED"),
            (429, "RATE_LIMITED"),
            (1002, "INVALID_REQUEST"),
            (5002, "SOURCE_UNAVAILABLE"),
        ]:
            with self.subTest(code=code):
                with self.assertRaises(SourceError) as ctx:
                    fuyao.fetch_market_snapshot(
                        {},
                        "fake_key",
                        http=lambda url, **kw: (json.dumps({"code": code, "message": "err"}).encode(), datetime.now(SHANGHAI)),
                    )
                self.assertEqual(ctx.exception.code, expected)

    def test_stock_list_pagination_filtering_and_gaps(self) -> None:
        page1 = [
            {"thscode": "600000.SH", "name": "浦发银行", "list_date": None, "end_date": None}
        ] * 10000
        page2 = [
            {"thscode": "000001.SZ", "name": "平安银行", "list_date": None, "end_date": None},
            {"thscode": "900901.SH", "name": "上电B股", "list_date": None, "end_date": None},
            {"thscode": "600001.SH", "name": "退市股", "list_date": None, "end_date": "2020-01-01"},
        ]
        pages = [
            json.dumps({"code": 0, "data": {"timestamp": 1795676400000, "item": page1}}).encode(),
            json.dumps({"code": 0, "data": {"timestamp": 1795676400000, "item": page2}}).encode(),
        ]
        seen_urls: list[str] = []

        def fake_http(url, **kw):
            seen_urls.append(url)
            return pages.pop(0), datetime(2026, 11, 26, 15, 30, tzinfo=SHANGHAI)

        with patch("data.fuyao.now_shanghai", return_value=datetime(2026, 11, 26, 15, 30, tzinfo=SHANGHAI)):
            res = fuyao.fetch_stock_list({}, "fake_key", http=fake_http)

        self.assertEqual(len(seen_urls), 2)
        self.assertEqual(len(res.records), 10001)
        self.assertEqual(res.status, "partial")
        self.assertEqual({g.field for g in res.gaps}, {"industry", "list_date"})
        self.assertTrue(any("非 A 股代码 1 条" in n and "已退市 1 条" in n for n in res.notes))

    def test_daily_bars_batching_corporate_actions_and_intraday_exclusion(self) -> None:
        syms = [f"6000{i:02d}.SH" for i in range(11)] + ["000001.SZ"]
        batch_calls: list[str] = []
        action_calls: list[str] = []

        dt_11 = int(datetime(2026, 6, 11, 0, 0, tzinfo=SHANGHAI).timestamp() * 1000)
        dt_12 = int(datetime(2026, 6, 12, 0, 0, tzinfo=SHANGHAI).timestamp() * 1000)
        dt_today = int(datetime(2026, 11, 26, 0, 0, tzinfo=SHANGHAI).timestamp() * 1000)

        def fake_http(url, **kw):
            now_dt = datetime(2026, 11, 26, 10, 0, tzinfo=SHANGHAI)
            if "/prices/historical-batch" in url:
                batch_calls.append(url)
                self.assertIn("adjust=none", url)
                if len(batch_calls) == 1:
                    groups = [
                        {
                            "thscode": "600000.SH",
                            "timestamp": dt_12,
                            "item": [
                                {"date_ms": dt_11, "open_price": 10.0, "high_price": 10.2, "low_price": 9.9, "close_price": 10.0, "volume": 1000, "turnover": 10000},
                                {"date_ms": dt_12, "open_price": 8.0, "high_price": 8.1, "low_price": 7.9, "close_price": 8.0, "volume": 2000, "turnover": 16000},
                                {"date_ms": dt_today, "open_price": 9.0, "high_price": 9.1, "low_price": 8.9, "close_price": 9.0, "volume": 500, "turnover": 4500},
                            ],
                        }
                    ]
                    for i in range(1, 10):
                        groups.append({"thscode": f"6000{i:02d}.SH", "timestamp": None, "item": []})
                else:
                    groups = [
                        {"thscode": "600010.SH", "timestamp": dt_12, "item": [{"date_ms": dt_11, "open_price": 5.0, "high_price": 5.1, "low_price": 4.9, "close_price": 5.0, "volume": 100, "turnover": 500}]},
                        {"thscode": "000001.SZ", "timestamp": None, "item": []},
                    ]
                return json.dumps({"code": 0, "data": {"interval": "1d", "adjust": "none", "item": groups}}).encode(), now_dt

            action_calls.append(url)
            if "thscode=600000.SH" in url:
                events = [{"ex_date_ms": dt_12, "dividend_per_share": 0.5, "per_share_bonus": 0.2}]
                return json.dumps({"code": 0, "data": {"item": events}}).encode(), now_dt
            return json.dumps({"code": 3002, "message": "No adjustment events for thscode=600010.SH"}).encode(), now_dt

        with patch("data.fuyao.now_shanghai", return_value=datetime(2026, 11, 26, 10, 0, tzinfo=SHANGHAI)):
            res = fuyao.fetch_daily_bars(
                {"symbols": syms, "start": "2026-06-01", "end": "2026-11-26"},
                "fake_key",
                http=fake_http,
            )

        self.assertEqual(len(batch_calls), 2)
        self.assertEqual(len(action_calls), 2)
        bars_600 = [r for r in res.records if r["symbol"] == "600000.SH"]
        self.assertEqual([r["trade_date"] for r in bars_600], ["2026-06-11", "2026-06-12"])
        expected_ref = 9.5 / 1.2
        self.assertAlmostEqual(bars_600[1]["prev_close"], expected_ref, places=6)
        self.assertAlmostEqual(bars_600[1]["adj_factor"], 10.0 / expected_ref, places=6)
        self.assertEqual(len([g for g in res.gaps if g.code == "NO_DATA"]), 10)
        self.assertTrue(any("当日尚未收盘，已排除当日盘中 K 线" in n for n in res.notes))

        with self.assertRaises(ValueError):
            fuyao.fetch_daily_bars({"symbol": "600000.SH", "start": "2010-01-01", "end": "2026-11-26"}, "fake_key")

        url = fuyao.dump_download_url(
            "daily-k-10d",
            "fake_key",
            http=lambda u, **kw: (json.dumps({"code": 0, "data": {"presigned_url": "https://s3/file"}}).encode(), datetime.now(SHANGHAI)),
        )
        self.assertEqual(url, "https://s3/file")
        with self.assertRaises(ValueError):
            fuyao.dump_download_url("bad-kind", "fake_key")

    def test_concept_list_members_and_error_2004(self) -> None:
        cat_payload = {
            "code": 0,
            "data": {
                "timestamp": 1795746895366,
                "item": [
                    {"thscode": "885431.TI", "name": "新能源汽车"},
                    {"thscode": "886042.TI", "name": "白酒概念"},
                ],
            },
        }
        seen_urls: list[str] = []

        def fake_cat(url, **kw):
            seen_urls.append(url)
            return json.dumps(cat_payload).encode(), datetime(2026, 11, 27, 10, 0, tzinfo=SHANGHAI)

        res_cat = fuyao.fetch_concept_list({"board_type": "concept"}, "fake_key", http=fake_cat)
        self.assertIn("tag=cn_concept", seen_urls[0])
        self.assertEqual(res_cat.status, "partial")
        self.assertEqual(len(res_cat.records), 2)
        self.assertEqual(res_cat.records[0]["board_code"], "885431.TI")
        self.assertEqual({g.field for g in res_cat.gaps}, {"member_count", "list_date"})

        # code=2004 client-only maps to ACCESS_DENIED
        with self.assertRaises(SourceError) as ctx2004:
            fuyao.fetch_concept_list(
                {},
                "fake_key",
                http=lambda u, **kw: (json.dumps({"code": 2004, "message": "client only"}).encode(), datetime.now(SHANGHAI)),
            )
        self.assertEqual(ctx2004.exception.code, "ACCESS_DENIED")

        # by_concept filters non-A-share symbols
        mem_payload = {
            "code": 0,
            "data": {
                "timestamp": 1795746896167,
                "item": [
                    {"thscode": "600519.SH", "ticker": "600519", "name": "贵州茅台"},
                    {"thscode": "900901.SH", "ticker": "900901", "name": "B股"},
                ],
            },
        }
        res_mem = fuyao.fetch_concept_members(
            {"board_code": "886042.TI"},
            "fake_key",
            http=lambda u, **kw: (json.dumps(mem_payload).encode(), datetime.now(SHANGHAI)),
        )
        self.assertEqual(len(res_mem.records), 1)
        self.assertEqual(res_mem.records[0]["symbol"], "600519.SH")
        self.assertTrue(any("非 A 股代码 1 条" in n for n in res_mem.notes))

        # by_symbols batches >100 into 2 requests and emits NO_DATA for empty index_list
        syms = [f"600{i:03d}.SH" for i in range(101)]
        rev_urls: list[str] = []

        def fake_rev(url, **kw):
            rev_urls.append(url)
            if len(rev_urls) == 1:
                items = [
                    {
                        "thscode": "600000.SH",
                        "index_list": [{"thscode": "885525.TI", "name": "白酒概念", "type": "cn_concept"}],
                    }
                ] + [{"thscode": f"600{i:03d}.SH", "index_list": []} for i in range(1, 100)]
            else:
                items = [
                    {
                        "thscode": "600100.SH",
                        "index_list": [{"thscode": "885431.TI", "name": "新能源汽车", "type": "cn_concept"}],
                    }
                ]
            return json.dumps({"code": 0, "data": {"item": items}}).encode(), datetime.now(SHANGHAI)

        res_rev = fuyao.fetch_concept_members(
            {"symbols": syms, "board_type": "concept"},
            "fake_key",
            http=fake_rev,
        )
        self.assertEqual(len(rev_urls), 2)
        self.assertIn("type=cn_concept", rev_urls[0])
        self.assertEqual(len(res_rev.records), 2)
        self.assertEqual(res_rev.records[0]["board_type"], "concept")
        self.assertEqual(len([g for g in res_rev.gaps if g.code == "NO_DATA"]), 99)

    def test_board_index_snapshot_and_bars_units_intraday_and_5y_guard(self) -> None:
        # >200 codes split into 2 batches; units are points/shares/CNY/%
        codes = [f"885{i:03d}.TI" for i in range(205)]
        snap_calls: list[str] = []

        def fake_snap(url, **kw):
            snap_calls.append(url)
            if len(snap_calls) == 1:
                items = [
                    {
                        "thscode": "885000.TI",
                        "last_price": 1814.333,
                        "prev_price": 1729.643,
                        "open_price": 1740.203,
                        "high_price": 1814.645,
                        "low_price": 1739.842,
                        "volume": 2126465800,
                        "turnover": 88423814000,
                        "price_change_ratio_pct": None,
                    }
                ]
            else:
                items = [
                    {
                        "thscode": "885200.TI",
                        "last_price": 1000.0,
                        "prev_price": 1000.0,
                        "open_price": 0,
                        "high_price": 1010.0,
                        "low_price": 990.0,
                        "volume": 100000,
                        "turnover": 5000000,
                        "price_change_ratio_pct": 0.0,
                    }
                ]
            return json.dumps({"code": 0, "data": {"timestamp": 1795746896000, "item": items}}).encode(), datetime.now(SHANGHAI)

        res_snap = fuyao.fetch_board_index_snapshot({"symbols": codes}, "fake_key", http=fake_snap)
        self.assertEqual(len(snap_calls), 2)
        self.assertEqual(res_snap.units["last"], "points")
        self.assertEqual(res_snap.units["volume"], "shares")
        self.assertEqual(res_snap.units["amount"], "CNY")
        self.assertAlmostEqual(res_snap.records[0]["pct_change"], (1814.333 / 1729.643 - 1.0) * 100.0, places=3)
        self.assertIsNone(res_snap.records[1]["open"])
        self.assertEqual(len([g for g in res_snap.gaps if g.code == "NO_DATA"]), 203)

        # Single board historical + intraday exclusion + rolling 5y check
        dt_25 = int(datetime(2026, 11, 25, 0, 0, tzinfo=SHANGHAI).timestamp() * 1000)
        dt_26 = int(datetime(2026, 11, 26, 0, 0, tzinfo=SHANGHAI).timestamp() * 1000)
        dt_27 = int(datetime(2026, 11, 27, 0, 0, tzinfo=SHANGHAI).timestamp() * 1000)
        hist_payload = {
            "code": 0,
            "data": {
                "timestamp": dt_27,
                "item": [
                    {"date_ms": dt_25, "open_price": 1700.0, "high_price": 1730.0, "low_price": 1690.0, "close_price": 1725.0, "volume": 3000000000, "turnover": 120000000000},
                    {"date_ms": dt_26, "open_price": 1726.0, "high_price": 1776.0, "low_price": 1700.0, "close_price": 1759.5, "volume": 4178247100, "turnover": 172037530000},
                    {"date_ms": dt_27, "open_price": 1760.0, "high_price": 1810.0, "low_price": 1755.0, "close_price": 1804.0, "volume": 2000000000, "turnover": 85000000000},
                ],
            },
        }
        with patch("data.fuyao.now_shanghai", return_value=datetime(2026, 11, 27, 10, 30, tzinfo=SHANGHAI)):
            res_bars = fuyao.fetch_board_index_bars(
                {"symbol": "886042.TI", "start": "2026-11-25", "end": "2026-11-27"},
                "fake_key",
                http=lambda u, **kw: (json.dumps(hist_payload).encode(), datetime(2026, 11, 27, 10, 30, tzinfo=SHANGHAI)),
            )
            self.assertEqual([r["trade_date"] for r in res_bars.records], ["2026-11-25", "2026-11-26"])
            self.assertEqual(res_bars.units["close"], "points")
            self.assertIsNone(res_bars.records[0]["prev_close"])
            self.assertEqual(res_bars.records[1]["prev_close"], 1725.0)
            self.assertAlmostEqual(res_bars.records[1]["pct_change"], 2.0, places=4)
            self.assertEqual(res_bars.records[1]["volume"], 4178247100.0)
            self.assertTrue(any("已排除当日盘中 K 线" in n for n in res_bars.notes))

            with self.assertRaises(SourceError) as ctx_5y:
                fuyao.fetch_board_index_bars(
                    {"symbol": "886042.TI", "start": "2020-01-01", "end": "2026-11-26"},
                    "fake_key",
                )
            self.assertEqual(ctx_5y.exception.code, "HISTORY_COVERAGE")

        # Batch >10 uses historical-batch in 2 calls
        batch_codes = [f"885{i:03d}.TI" for i in range(11)]
        hb_calls: list[str] = []

        def fake_hb(url, **kw):
            hb_calls.append(url)
            self.assertIn("/prices/historical-batch", url)
            if len(hb_calls) == 1:
                groups = [{"thscode": "885000.TI", "timestamp": dt_26, "item": [{"date_ms": dt_26, "open_price": 100.0, "high_price": 105.0, "low_price": 99.0, "close_price": 104.0, "volume": 1000, "turnover": 50000}]}]
            else:
                groups = [{"thscode": "885010.TI", "timestamp": None, "item": []}]
            return json.dumps({"code": 0, "data": {"interval": "1d", "adjust": None, "item": groups}}).encode(), datetime(2026, 11, 27, 16, 0, tzinfo=SHANGHAI)

        with patch("data.fuyao.now_shanghai", return_value=datetime(2026, 11, 27, 16, 0, tzinfo=SHANGHAI)):
            res_hb = fuyao.fetch_board_index_bars(
                {"symbols": batch_codes, "start": "2026-11-25", "end": "2026-11-26"},
                "fake_key",
                http=fake_hb,
            )
        self.assertEqual(len(hb_calls), 2)
        self.assertEqual(len(res_hb.records), 1)
        self.assertEqual(len([g for g in res_hb.gaps if g.code == "NO_DATA"]), 10)

    def test_limit_pool_pagination_limit_stats_and_auction_units(self) -> None:
        # Multi-page limit-up-pool with truncation check
        p1 = {
            "code": 0,
            "data": {
                "timestamp": 1795676400000,
                "pagination": {"total": 3, "pages": 2, "size": 200, "page": 1},
                "item": [
                    {
                        "thscode": "605058.SH",
                        "name": "澳弘电子",
                        "is_st": False,
                        "is_new": False,
                        "last_price": 42.48,
                        "price_change_ratio_pct": 9.9948,
                        "limit_up_time": "10:12",
                        "limit_up_reason": "AI算力PCB",
                        "continue_day_text": "首板",
                        "continue_day_cnt": 1,
                        "seal_money": 79781688,
                        "max_seal_money": 426711600.0,
                        "open_times": 0,
                    }
                ],
            },
        }
        p2 = {
            "code": 0,
            "data": {
                "timestamp": 1795676400000,
                "pagination": {"total": 3, "pages": 2, "size": 200, "page": 2},
                "item": [
                    {
                        "thscode": "603324.SH",
                        "name": "盛剑科技",
                        "is_st": False,
                        "is_new": False,
                        "last_price": 35.5,
                        "price_change_ratio_pct": 10.0093,
                        "limit_up_time": "14:56",
                        "limit_up_reason": "光刻胶",
                        "continue_day_text": "2连板",
                        "continue_day_cnt": 2,
                        "seal_money": 3783022,
                        "max_seal_money": 3783022.0,
                        "open_times": None,
                    }
                ],
            },
        }
        pages = [json.dumps(p1).encode(), json.dumps(p2).encode()]
        pool_urls: list[str] = []

        def fake_pool(url, **kw):
            pool_urls.append(url)
            return pages.pop(0), datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI)

        res_pool = fuyao.fetch_limit_pool({"trade_date": "2026-11-26", "pool_type": "limit_up"}, "fake_key", http=fake_pool)
        self.assertEqual(len(pool_urls), 2)
        self.assertIn("date_ms=", pool_urls[0])
        self.assertIn("size=200", pool_urls[0])
        self.assertEqual(len(res_pool.records), 2)
        self.assertEqual(res_pool.records[0]["first_limit_time"], "10:12")
        self.assertEqual(res_pool.records[0]["seal_amount"], 79781688.0)
        self.assertEqual(res_pool.records[0]["limit_times"], 1)
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res_pool.gaps))

        # limit_stats converts decimal ratios x100 to %
        stats_payload = {
            "code": 0,
            "data": {
                "timestamp": 1795746897708,
                "trade_date": "2026-11-26",
                "seal_rate": 0.6915,
                "open_stock_count": 29,
                "limit_up_stock_count": 65,
                "touched_limit_up_stock_count": 94,
                "page_boards": [
                    {"board_level": "one", "stock_count": 51, "promotion_rate": None},
                    {"board_level": "two", "stock_count": 10, "promotion_rate": 0.25},
                    {"board_level": "three", "stock_count": 3, "promotion_rate": 0.30},
                    {"board_level": "four", "stock_count": 0, "promotion_rate": 0},
                    {"board_level": "five_plus", "stock_count": 1, "promotion_rate": 0.50},
                ],
                "exact_boards": [
                    {"board_num": 5, "stock_count": 1},
                    {"board_num": 2, "stock_count": 10},
                ],
            },
        }
        res_stats = fuyao.fetch_limit_stats(
            {"trade_date": "2026-11-26"},
            "fake_key",
            http=lambda u, **kw: (json.dumps(stats_payload).encode(), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_stats.status, "ok")
        sr = res_stats.records[0]
        self.assertAlmostEqual(sr["seal_rate_pct"], 69.15, places=4)
        self.assertAlmostEqual(sr["two_board_promo_pct"], 25.0, places=4)
        self.assertEqual(sr["max_board_height"], 5)
        self.assertEqual(res_stats.units["seal_rate_pct"], "%")

        # auction_snapshot converts auction_volume & auction_unmatched x100 (lots -> shares) and flags not_ready
        auc_payload = {
            "code": 0,
            "data": {
                "timestamp": 1795746897851,
                "auction_phase": "final",
                "data_status": "not_ready",
                "total": 1,
                "item": [
                    {
                        "thscode": "688981.SH",
                        "name": "中芯国际",
                        "auction_price": 117.5,
                        "auction_pct": 1.25,
                        "auction_volume": 2808.81,
                        "auction_amount": 33003518.0,
                        "auction_unmatched": -305.6,
                        "auction_turnover_pct": 0.14,
                        "auction_yesterday_ratio_pct": 4.82,
                        "auction_volume_ratio": 1.35,
                        "pre_close_price": 116.05,
                        "open_price": 117.5,
                        "last_price": 117.5,
                        "float_market_cap": 233069000000,
                    }
                ],
            },
        }
        res_auc = fuyao.fetch_auction_snapshot(
            {"symbols": ["688981.SH", "000001.SZ"], "stage": "final", "max_wait_sec": 0},
            "fake_key",
            http=lambda u, **kw: (json.dumps(auc_payload).encode(), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_auc.status, "partial")
        ar = res_auc.records[0]
        self.assertEqual(ar["auction_volume"], 280881.0)
        self.assertEqual(ar["auction_unmatched"], -30560.0)
        self.assertEqual(ar["auction_amount"], 33003518.0)
        self.assertEqual(res_auc.units["auction_volume"], "shares")
        self.assertEqual(res_auc.units["auction_unmatched"], "shares")
        self.assertTrue(any(g.code == "NO_DATA" and "not_ready" in g.message for g in res_auc.gaps))
        self.assertTrue(any(g.code == "NO_DATA" and g.symbol == "000001.SZ" for g in res_auc.gaps))

    def test_fuyao_auction_polling_and_placeholder_cleanup(self) -> None:
        calls: list[str] = []
        sleeps: list[float] = []
        responses = [
            {
                "code": 0,
                "data": {
                    "timestamp": 1796088390000,
                    "auction_phase": "final",
                    "data_status": "not_ready",
                    "item": [
                        {
                            "thscode": "002792.SZ",
                            "name": "通宇通讯",
                            "auction_price": None,
                            "pre_close_price": 24.81,
                        }
                    ],
                },
            },
            {
                "code": 0,
                "data": {
                    "timestamp": 1796088393000,
                    "auction_phase": "final",
                    "data_status": "final",
                    "item": [
                        {
                            "thscode": "002792.SZ",
                            "name": "通宇通讯",
                            "auction_price": 24.82,
                            "auction_pct": 0.04,
                            "auction_volume": 3686,
                            "auction_amount": 9148652.0,
                            "auction_volume_ratio": 0.0,
                            "pre_close_price": 24.81,
                        },
                        {
                            "thscode": "688535.SH",
                            "name": "华海诚科",
                            "auction_price": 0.0,
                            "auction_amount": 0.0,
                            "auction_turnover_pct": 0.42,
                            "pre_close_price": 94.02,
                        },
                    ],
                },
            },
            {
                "code": 0,
                "data": {
                    "timestamp": 1796088396000,
                    "auction_phase": "final",
                    "data_status": "final",
                    "item": [
                        {
                            "thscode": "688535.SH",
                            "name": "华海诚科",
                            "auction_price": 101.0,
                            "auction_pct": 7.42,
                            "auction_amount": 0.0,
                            "auction_turnover_pct": 0.42,
                            "auction_volume_ratio": 0.0,
                            "pre_close_price": 94.02,
                        }
                    ],
                },
            },
        ]

        def fake_http(url, **kw):
            calls.append(url)
            return json.dumps(responses.pop(0)).encode(), datetime(2026, 12, 1, 9, 26, 36, tzinfo=SHANGHAI)

        res = fuyao.fetch_auction_snapshot(
            {"symbols": ["002792.SZ", "688535.SH"], "stage": "final", "poll_interval_sec": 3.0, "max_wait_sec": 15.0},
            "fake_key",
            http=fake_http,
            sleep_fn=sleeps.append,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [3.0, 3.0])
        # 第 3 次只重拉仍缺价的 688535.SH，不再重复查已就绪的 002792.SZ
        self.assertNotIn("002792.SZ", calls[2])
        self.assertIn("688535.SH", calls[2])
        by_sym = {r["symbol"]: r for r in res.records}
        self.assertEqual(by_sym["002792.SZ"]["auction_price"], 24.82)
        self.assertIsNone(by_sym["002792.SZ"]["auction_volume_ratio"])
        self.assertEqual(by_sym["688535.SH"]["auction_price"], 101.0)
        self.assertIsNone(by_sym["688535.SH"]["auction_amount"])
        self.assertEqual(res.gaps, [])
        self.assertTrue(any("轮询重试 2 次" in n for n in res.notes))

        # 超过轮询上限仍缺少有效价格时如实报 NO_DATA
        empty_sleeps: list[float] = []
        always_empty = {
            "code": 0,
            "data": {
                "timestamp": 1796088396000,
                "auction_phase": "final",
                "data_status": "final",
                "item": [{"thscode": "688535.SH", "auction_price": 0, "pre_close_price": 94.02}],
            },
        }
        res_timeout = fuyao.fetch_auction_snapshot(
            {"symbols": ["688535.SH"], "stage": "final", "poll_interval_sec": 3.0, "max_wait_sec": 6.0},
            "fake_key",
            http=lambda u, **kw: (json.dumps(always_empty).encode(), datetime.now(SHANGHAI)),
            sleep_fn=empty_sleeps.append,
        )
        self.assertEqual(empty_sleeps, [3.0, 3.0])
        self.assertTrue(any(g.code == "NO_DATA" and g.symbol == "688535.SH" for g in res_timeout.gaps))


class TushareAdapterTests(unittest.TestCase):
    def test_daily_bars_units_adj_merge_and_missing_adj(self) -> None:
        responses = [
            _ts_response(
                ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"],
                [
                    ["600000.SH", "20261125", 10.74, 10.79, 10.52, 10.67, 0.0, -0.65, 717580.61, 765432.1],
                    ["000001.SZ", "20261125", 12.29, 12.47, 12.13, 12.40, 12.30, 0.813, 1667966.6, 2057867.05],
                ],
            ),
            _ts_response(
                ["ts_code", "trade_date", "adj_factor"],
                [["600000.SH", "20261125", 14.5]],
            ),
        ]

        def fake_http(url, *, body=None, **kwargs):
            return responses.pop(0), datetime(2026, 11, 26, 15, 0, tzinfo=SHANGHAI)

        res = tushare.fetch_daily_bars({"trade_date": "2026-11-25"}, "tok", http=fake_http)
        self.assertEqual(res.status, "partial")
        self.assertEqual(len(res.records), 2)
        r0, r1 = res.records
        self.assertIsNone(r0["prev_close"])
        self.assertEqual(r0["volume"], 71758061.0)
        self.assertEqual(r0["amount"], 765432100.0)
        self.assertEqual(r0["adj_factor"], 14.5)
        self.assertIsNone(r1["adj_factor"])
        self.assertTrue(any(g.code == "NO_DATA" and g.field == "adj_factor" for g in res.gaps))

    def test_empty_daily_and_daily_basic_return_no_data_error_status(self) -> None:
        empty_daily = _ts_response(
            ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"],
            [],
        )
        res = tushare.fetch_daily_bars(
            {"trade_date": "2026-11-26"},
            "tok",
            http=lambda url, **kw: (empty_daily, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res.status, "error")
        self.assertEqual(res.records, [])
        self.assertEqual(res.gaps[0].code, "NO_DATA")

        empty_basic = _ts_response(
            ["ts_code", "trade_date", "turnover_rate", "volume_ratio", "pe_ttm", "pb", "total_mv", "circ_mv", "total_share", "float_share"],
            [],
        )
        res_m = tushare.fetch_daily_metrics(
            {"trade_date": "2026-11-26"},
            "tok",
            http=lambda url, **kw: (empty_basic, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_m.status, "error")
        self.assertEqual(res_m.gaps[0].code, "NO_DATA")

    def test_daily_metrics_units_and_error_mapping(self) -> None:
        basic = _ts_response(
            ["ts_code", "trade_date", "turnover_rate", "volume_ratio", "pe_ttm", "pb", "total_mv", "circ_mv", "total_share", "float_share"],
            [["000001.SZ", "20261125", 0.86, 0.91, 5.53, 0.50, 24063338.5, 24063049.3, 1940591.8, 1940568.5]],
        )
        res = tushare.fetch_daily_metrics(
            {"trade_date": "2026-11-25"},
            "tok",
            http=lambda url, **kw: (basic, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res.status, "ok")
        r = res.records[0]
        self.assertEqual(r["total_mv"], 240633385000.0)
        self.assertEqual(r["float_mv"], 240630493000.0)
        self.assertEqual(r["total_share"], 19405918000.0)
        self.assertEqual(r["float_share"], 19405685000.0)

        for code, msg, expected in [
            (-1, "抱歉，您没有访问该接口的权限", "ACCESS_DENIED"),
            (-1, "每分钟最多访问该接口5次", "RATE_LIMITED"),
            (-1, "无效参数 trade_date", "INVALID_REQUEST"),
        ]:
            with self.subTest(msg=msg):
                err_body = json.dumps({"code": code, "msg": msg, "data": None}).encode()
                with self.assertRaises(SourceError) as ctx:
                    tushare.fetch_stock_list(
                        {},
                        "tok",
                        http=lambda url, **kw: (err_body, datetime.now(SHANGHAI)),
                    )
                self.assertEqual(ctx.exception.code, expected)

    def test_concepts_and_board_index_bars_units_and_dc_support(self) -> None:
        # ths_index
        ths_idx_resp = _ts_response(
            ["ts_code", "name", "count", "exchange", "list_date", "type"],
            [["886042.TI", "白酒概念", 45, "A", "20200102", "N"]],
        )
        res_cl = tushare.fetch_concept_list(
            {"board_type": "concept"},
            "tok",
            http=lambda u, **kw: (ths_idx_resp, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_cl.status, "ok")
        self.assertEqual(res_cl.records[0]["member_count"], 45)
        self.assertEqual(res_cl.records[0]["list_date"], "2020-01-02")

        # dc_index
        dc_idx_resp = _ts_response(
            ["ts_code", "trade_date", "name", "idx_type"],
            [["BK1794.DC", "20261126", "智算中心", "概念板块"]],
        )
        res_dc = tushare.fetch_concept_list(
            {"taxonomy": "dc", "board_type": "concept", "trade_date": "2026-11-26"},
            "tok",
            http=lambda u, **kw: (dc_idx_resp, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_dc.records[0]["taxonomy"], "dc")
        self.assertEqual({g.field for g in res_dc.gaps}, {"member_count", "list_date"})

        # ths_member by_symbols with board_type enrichment via ths_index
        mem_resps = [
            _ts_response(["ts_code", "name", "type"], [["885525.TI", "白酒概念", "N"]]),
            _ts_response(
                ["ts_code", "con_code", "con_name"],
                [
                    ["885525.TI", "600519.SH", "贵州茅台"],
                    ["881273.TI", "600519.SH", "贵州茅台"],  # industry filtered out
                ],
            ),
        ]
        res_mem = tushare.fetch_concept_members(
            {"symbols": ["600519.SH"], "board_type": "concept"},
            "tok",
            http=lambda u, **kw: (mem_resps.pop(0), datetime.now(SHANGHAI)),
        )
        self.assertEqual(len(res_mem.records), 1)
        self.assertEqual(res_mem.records[0]["board_code"], "885525.TI")
        self.assertEqual(res_mem.records[0]["board_name"], "白酒概念")

        # ths_daily: vol x100 -> shares, total_mv/float_mv x1 -> CNY, points override, missing amount gap
        ths_daily_resp = _ts_response(
            ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_change", "vol", "turnover_rate", "total_mv", "float_mv"],
            [["886042.TI", "20261126", 1756.539, 1776.94, 1699.507, 1729.643, 1725.687, 0.2292, 41782471.0, 3.3777, 9161432702012.45, 5114722506019.18]],
        )
        res_td = tushare.fetch_board_index_bars(
            {"trade_date": "2026-11-26"},
            "tok",
            http=lambda u, **kw: (ths_daily_resp, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_td.units["close"], "points")
        self.assertEqual(res_td.records[0]["volume"], 4178247100.0)
        self.assertEqual(res_td.records[0]["total_mv"], 9161432702012.45)
        self.assertEqual({g.field for g in res_td.gaps}, {"amount"})

        # dc_daily: vol x100 -> shares, amount x1 -> CNY
        dc_daily_resp = _ts_response(
            ["ts_code", "trade_date", "open", "high", "low", "close", "pct_change", "vol", "amount", "turnover_rate"],
            [["BK0425.DC", "20261126", 20003.45, 20160.16, 19606.59, 19812.57, -0.26, 20160786.0, 10518660668.0, 0.83]],
        )
        res_dd = tushare.fetch_board_index_bars(
            {"trade_date": "2026-11-26", "taxonomy": "dc", "board_type": "concept"},
            "tok",
            http=lambda u, **kw: (dc_daily_resp, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_dd.records[0]["volume"], 2016078600.0)
        self.assertEqual(res_dd.records[0]["amount"], 10518660668.0)

        # Broad-based indices (.SH / .SZ / .CSI) route to index_daily: vol x100 -> shares, amount x1000 -> CNY, pct_chg -> pct_change
        idx_payloads: list[dict] = []
        idx_resps = [
            _ts_response(
                ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"],
                [["000300.SH", "20261126", 3980.5, 4012.3, 3960.1, 4005.79, 3990.0, 0.3957, 203372759.0, 530201972.3]],
            ),
            _ts_response(
                ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"],
                [["399001.SZ", "20261126", 10600.0, 10740.0, 10520.0, 10701.06, 10650.0, 0.4794, 484901996.0, 708371570.0]],
            ),
            _ts_response(
                ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"],
                [["H00300.CSI", "20261126", None, None, None, 6035.34, 6011.55, 0.3957, None, None]],
            ),
        ]

        def fake_idx_http(url: str, **kw):
            idx_payloads.append(json.loads(kw["body"].decode("utf-8")))
            return idx_resps.pop(0), datetime.now(SHANGHAI)

        res_broad = tushare.fetch_board_index_bars(
            {"symbols": ["000300.SH", "399001.SZ", "H00300.CSI"], "start": "2026-11-20", "end": "2026-11-26"},
            "tok",
            http=fake_idx_http,
        )
        self.assertEqual(res_broad.endpoint, "index_daily")
        self.assertEqual([p["api_name"] for p in idx_payloads], ["index_daily", "index_daily", "index_daily"])
        self.assertEqual(res_broad.units["close"], "points")
        self.assertEqual(res_broad.units["amount"], "CNY")
        self.assertEqual({g.field for g in res_broad.gaps}, {"turnover_rate", "total_mv", "float_mv"})
        by_code = {r["board_code"]: r for r in res_broad.records}
        self.assertEqual(by_code["000300.SH"]["close"], 4005.79)
        self.assertEqual(by_code["000300.SH"]["prev_close"], 3990.0)
        self.assertEqual(by_code["000300.SH"]["pct_change"], 0.3957)
        self.assertEqual(by_code["000300.SH"]["volume"], 20337275900.0)
        self.assertEqual(by_code["000300.SH"]["amount"], 530201972300.0)
        self.assertEqual(by_code["399001.SZ"]["close"], 10701.06)
        self.assertIsNone(by_code["H00300.CSI"]["open"])
        self.assertEqual(by_code["H00300.CSI"]["close"], 6035.34)

        # Mixed .TI + .SH or unsupported .BJ rejected with CAPABILITY_UNAVAILABLE
        for bad_params in (
            {"symbols": ["886042.TI", "000300.SH"], "start": "2026-11-20", "end": "2026-11-26"},
            {"symbol": "899050.BJ", "start": "2026-11-20", "end": "2026-11-26"},
        ):
            with self.assertRaises(SourceError) as ctx_bad:
                tushare.fetch_board_index_bars(bad_params, "tok")
            self.assertEqual(ctx_bad.exception.code, "CAPABILITY_UNAVAILABLE")

    def test_limit_list_stk_limit_and_moneyflow_pagination_and_units(self) -> None:
        # limit_list_d clock time 5-digit normalization and CNY units
        ll_resp = _ts_response(
            [
                "trade_date", "ts_code", "industry", "name", "close", "pct_chg", "amount",
                "limit_amount", "float_mv", "total_mv", "turnover_ratio", "fd_amount",
                "first_time", "last_time", "open_times", "up_stat", "limit_times", "limit",
            ],
            [
                [
                    "20261126", "000158.SZ", "IT服务Ⅱ", "常山北明", 13.88, 9.98, 1308900624.0,
                    None, 22078133792.6, 22188800073.6, 6.06, 280313914.0,
                    "94127", "100439", 1, "1/1", 1, "U",
                ],
                [
                    "20261126", "000506.SZ", "贵金属", "招金黄金", 12.50, 8.41, 1082606960.0,
                    None, 11608837012.5, 11612722000.0, 9.41, None,
                    "103530", None, 4, "0/0", None, "Z",
                ],
            ],
        )
        res_ll = tushare.fetch_limit_pool(
            {"trade_date": "2026-11-26"},
            "tok",
            http=lambda u, **kw: (ll_resp, datetime.now(SHANGHAI)),
        )
        self.assertEqual(len(res_ll.records), 2)
        self.assertEqual(res_ll.records[0]["pool_type"], "limit_up")
        self.assertEqual(res_ll.records[0]["first_limit_time"], "09:41:27")
        self.assertEqual(res_ll.records[0]["last_limit_time"], "10:04:39")
        self.assertEqual(res_ll.records[0]["seal_amount"], 280313914.0)
        self.assertEqual(res_ll.records[1]["pool_type"], "limit_break")
        self.assertTrue(any("不包含 ST" in n for n in res_ll.notes))

        # stk_limit filters B-shares
        sl_resp = _ts_response(
            ["trade_date", "ts_code", "pre_close", "up_limit", "down_limit"],
            [
                ["20261126", "000001.SZ", 12.40, 13.64, 11.16],
                ["20261126", "200011.SZ", 5.00, 5.50, 4.50],
            ],
        )
        res_sl = tushare.fetch_price_limits(
            {"trade_date": "2026-11-26"},
            "tok",
            http=lambda u, **kw: (sl_resp, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_sl.status, "ok")
        self.assertEqual(len(res_sl.records), 1)
        self.assertEqual(res_sl.records[0]["limit_up"], 13.64)
        self.assertTrue(any("非 A 股代码 1 条" in n for n in res_sl.notes))

        # moneyflow_dc multi-page pagination (>6000 rows without false truncation) + 万元 x10000 -> CNY + B-share filter
        mf_fields = [
            "trade_date", "ts_code", "name", "pct_change", "close",
            "net_amount", "net_amount_rate",
            "buy_elg_amount", "buy_elg_amount_rate",
            "buy_lg_amount", "buy_lg_amount_rate",
            "buy_md_amount", "buy_md_amount_rate",
            "buy_sm_amount", "buy_sm_amount_rate",
        ]
        page1_rows = [["20261126", "600000.SH", "浦发银行", 0.47, 10.72, 2409.63, 4.3, 3392.18, 6.05, -982.55, -1.75, 1926.82, 3.44, -4336.45, -7.74]] * 3000
        page2_rows = [["20261126", "000001.SZ", "平安银行", 0.81, 12.40, -100.5, -0.5, -50.0, -0.25, -50.5, -0.25, 20.0, 0.1, 80.5, 0.4]] * 3000
        page3_rows = [
            ["20261126", "300308.SZ", "中际旭创", 5.18, 430.18, 169047.42, 8.58, 120026.09, 6.09, 49021.34, 2.49, -168900.99, -8.57, -146.43, -0.01],
            ["20261126", "200725.SZ", "京东方B", 0.0, 2.50, 10.0, 1.0, 10.0, 1.0, 0.0, 0.0, -5.0, -0.5, -5.0, -0.5],
        ]
        mf_pages = [
            _ts_response(mf_fields, page1_rows, has_more=True),
            _ts_response(mf_fields, page2_rows, has_more=True),
            _ts_response(mf_fields, page3_rows, has_more=False),
        ]
        offsets_seen: list[int] = []

        def fake_mf_http(url, *, body=None, **kw):
            req_obj = json.loads(body.decode("utf-8"))
            offsets_seen.append(req_obj["params"]["offset"])
            return mf_pages.pop(0), datetime.now(SHANGHAI)

        res_mf = tushare.fetch_stock_moneyflow({"trade_date": "2026-11-26"}, "tok", http=fake_mf_http)
        self.assertEqual(offsets_seen, [0, 3000, 6000])
        self.assertEqual(res_mf.status, "ok")  # NO false POSSIBLY_TRUNCATED!
        self.assertEqual(len(res_mf.records), 6001)
        self.assertEqual(res_mf.records[0]["net_inflow"], 24096300.0)
        self.assertEqual(res_mf.records[0]["elg_net_inflow"], 33921800.0)
        self.assertEqual(res_mf.records[-1]["net_inflow"], 1690474200.0)
        self.assertEqual(res_mf.units["net_inflow"], "CNY")
        self.assertTrue(any("非 A 股代码 1 条" in n for n in res_mf.notes))

        # moneyflow_ind_dc: 原值即为元 (x1, NOT x10000!) and close unit is points
        ind_fields = [
            "trade_date", "content_type", "ts_code", "name", "pct_change", "close",
            "net_amount", "net_amount_rate",
            "buy_elg_amount", "buy_elg_amount_rate",
            "buy_lg_amount", "buy_lg_amount_rate",
            "buy_md_amount", "buy_md_amount_rate",
            "buy_sm_amount", "buy_sm_amount_rate", "rank",
        ]
        ind_resp = _ts_response(
            ind_fields,
            [["20261126", "概念", "BK1650.DC", "通信技术", 0.37, 734.3, 7916653568.0, 3.11, 6057191424.0, 2.38, 1859462144.0, 0.73, -4236058624.0, -1.66, -3680594944.0, -1.45, 1]],
        )
        res_ind = tushare.fetch_board_moneyflow(
            {"trade_date": "2026-11-26", "board_type": "concept"},
            "tok",
            http=lambda u, **kw: (ind_resp, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_ind.status, "ok")
        self.assertEqual(res_ind.units["close"], "points")
        self.assertEqual(res_ind.units["net_inflow"], "CNY")
        self.assertEqual(res_ind.records[0]["board_type"], "concept")
        self.assertEqual(res_ind.records[0]["net_inflow"], 7916653568.0)
        self.assertEqual(res_ind.records[0]["rank"], 1)

    def test_tushare_pagination_max_pages_truncation_and_field_parsers(self) -> None:
        from data.fields import normalize_board_code, parse_clock_time, parse_int, units_for

        # Field helper checks
        self.assertEqual(normalize_board_code(" 886042.ti "), "886042.TI")
        self.assertEqual(normalize_board_code("bk1184.dc"), "BK1184.DC")
        self.assertEqual(normalize_board_code("000001.SH"), "000001.SH")
        for bad in ("", "886042", "886042.TI,886041.TI", "BAD!CODE.TI"):
            with self.assertRaises(ValueError):
                normalize_board_code(bad)

        self.assertEqual(parse_int("42"), 42)
        self.assertEqual(parse_int(5.0), 5)
        self.assertIsNone(parse_int(""))
        with self.assertRaises(SourceError):
            parse_int(True)
        with self.assertRaises(SourceError):
            parse_int(1.5)

        self.assertEqual(parse_clock_time("94127"), "09:41:27")
        self.assertEqual(parse_clock_time("100439"), "10:04:39")
        self.assertEqual(parse_clock_time("9:35"), "09:35")
        self.assertIsNone(parse_clock_time(None))
        with self.assertRaises(SourceError):
            parse_clock_time("25:00")

        self.assertEqual(units_for(("close", "volume"))["close"], "CNY/share")
        self.assertEqual(units_for(("close", "volume"), dataset="board_index_bars")["close"], "points")

        # Pagination hitting max_pages marks POSSIBLY_TRUNCATED
        always_more = _ts_response(["trade_date", "ts_code", "pre_close", "up_limit", "down_limit"], [["20261126", "000001.SZ", 12.4, 13.64, 11.16]], has_more=True)
        with patch.object(tushare, "_MAX_PAGES", 2):
            res_trunc = tushare.fetch_price_limits(
                {"trade_date": "2026-11-26"},
                "tok",
                http=lambda u, **kw: (always_more, datetime.now(SHANGHAI)),
            )
        self.assertEqual(len(res_trunc.records), 2)
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res_trunc.gaps))

    def test_tushare_financial_ttm_pit_and_update_flag_merge(self) -> None:
        # 600519.SH: Q3 2026 disclosed 2026-10-31 (< 2026-11-26) -> TTM = Q3_2026 + FY_2025 - Q3_2025
        # 000001.SZ: Q3 2026 disclosed ON 2026-11-26 (== trade_date!) -> MUST be rejected (strict PIT), falls back to H1 2026!
        # 000002.SZ: missing prior-year Q3 -> TTM must be None (never zero-fill!)
        def fake_http(url: str, **kw):
            payload = json.loads(kw["body"].decode("utf-8"))
            api = payload["api_name"]
            period = payload["params"]["period"]
            if api == "fina_indicator_vip":
                data_by_p = {
                    "20260930": [
                        ["600519.SH", "20261030", "20260930", 60.0, 12.0, 2.0, "0"],
                        ["600519.SH", "20261031", "20260930", 65.0, None, 2.5, "1"],  # update_flag=1 overrides profit_dedt & or_yoy, keeps debt_to_assets=12.0
                        ["000001.SZ", "20261126", "20260930", 999.0, 90.0, 99.0, "0"],  # SAME-DAY disclosure -> MUST NOT LEAK!
                        ["000002.SZ", "20261025", "20260930", 30.0, 50.0, 5.0, "0"],
                    ],
                    "20260630": [
                        ["000001.SZ", "20260820", "20260630", 20.0, 88.0, 1.0, "0"],
                    ],
                    "20251231": [
                        ["600519.SH", "20260401", "20251231", 100.0, 11.0, 10.0, "0"],
                        ["000001.SZ", "20260315", "20251231", 50.0, 89.0, 2.0, "0"],
                        ["000002.SZ", "20260320", "20251231", 40.0, 55.0, 3.0, "0"],
                    ],
                    "20250930": [
                        ["600519.SH", "20251030", "20250930", 55.0, 11.5, 8.0, "0"],
                    ],
                    "20250630": [
                        ["000001.SZ", "20250818", "20250630", 15.0, 89.5, 1.5, "0"],
                    ],
                }
                cols = ["ts_code", "ann_date", "end_date", "profit_dedt", "debt_to_assets", "or_yoy", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            if api == "income_vip":
                data_by_p = {
                    "20260930": [
                        ["600519.SH", "20261031", "20261031", "20260930", "1", 70.0, 130.0, "0"],
                        ["600519.SH", "20261031", "20261031", "20260930", "6", 9999.0, 9999.0, "0"],  # non-consolidated must be skipped
                    ],
                    "20251231": [
                        ["600519.SH", "20260401", "20260401", "20251231", "1", 100.0, 200.0, "0"],
                    ],
                    "20250930": [
                        ["600519.SH", "20251030", "20251030", "20250930", "1", 60.0, 120.0, "0"],
                    ],
                }
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_income_attr_p", "revenue", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            if api == "cashflow_vip":
                data_by_p = {
                    "20260930": [["600519.SH", "20261031", "20261031", "20260930", "1", 80.0, "0"]],
                    "20251231": [["600519.SH", "20260401", "20260401", "20251231", "1", 110.0, "0"]],
                    "20250930": [["600519.SH", "20251030", "20251030", "20250930", "1", 70.0, "0"]],
                }
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_cashflow_act", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            if api == "balancesheet_vip":
                data_by_p = {
                    "20260930": [["600519.SH", "20261031", "20261031", "20260930", "1", 550.0, 600.0, 72.0, "0"]],
                    "20250930": [["600519.SH", "20251030", "20251030", "20250930", "1", 450.0, 500.0, 60.0, "0"]],
                }
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "total_hldr_eqy_exc_min_int", "total_assets", "total_liab", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            raise AssertionError(f"unexpected api {api}")

        res = tushare.fetch_financial_ttm({"trade_date": "2026-11-26"}, "tok", http=fake_http)
        self.assertEqual(res.status, "ok")
        by_sym = {r["symbol"]: r for r in res.records}

        # 600519.SH: profit_dedt TTM = 65 + 100 - 55 = 110; np_ttm = 70 + 100 - 60 = 110; ocf_ttm = 80 + 110 - 70 = 120
        # avg_eq = (550 + 450)/2 = 500 => roe_ttm = 110 / 500 * 100 = 22.0%; cash_content = 120 / 110
        mt = by_sym["600519.SH"]
        self.assertEqual(mt["report_period"], "2026-09-30")
        self.assertEqual(mt["ann_date"], "2026-10-31")
        self.assertAlmostEqual(mt["deducted_profit_ttm"], 110.0)
        self.assertAlmostEqual(mt["net_profit_attr_p_ttm"], 110.0)
        self.assertAlmostEqual(mt["ocf_ttm"], 120.0)
        self.assertAlmostEqual(mt["roe_ttm"], 22.0)
        self.assertAlmostEqual(mt["earnings_cash_content_ttm"], round(120.0 / 110.0, 4))
        self.assertAlmostEqual(mt["debt_to_assets"], 12.0)  # preserved from flag=0 when flag=1 was None
        self.assertAlmostEqual(mt["revenue_yoy"], 2.5)      # overridden by flag=1
        self.assertEqual(mt["restatement_ann_date"], "2026-10-31")  # profit_dedt 60.0 -> 65.0 across ann dates

        # 000001.SZ: same-day Q3 rejected; uses H1 2026 => 20 + 50 - 15 = 55.0
        pa = by_sym["000001.SZ"]
        self.assertEqual(pa["report_period"], "2026-06-30")
        self.assertEqual(pa["ann_date"], "2026-08-20")
        self.assertIsNone(pa["restatement_ann_date"])
        self.assertAlmostEqual(pa["deducted_profit_ttm"], 55.0)

        # 000002.SZ: missing prior-year Q3 => deducted_profit_ttm must be None (no zero-fill)
        wk = by_sym["000002.SZ"]
        self.assertEqual(wk["report_period"], "2026-09-30")
        self.assertIsNone(wk["deducted_profit_ttm"])
        self.assertIsNone(wk["pead_profit_accel"])
        # 600519.SH: prev_p = 2025-12-31 (revenue_yoy=10.0), latest_p = 2026-09-30 (revenue_yoy=2.5) -> rev_accel = -7.5
        self.assertEqual(mt["prev_report_period"], "2025-12-31")
        self.assertAlmostEqual(mt["prev_revenue_yoy"], 10.0)
        self.assertAlmostEqual(mt["pead_rev_accel"], -7.5)
        # Near-zero prior deducted profit (100.0 <= 1e5) must keep pead_profit_accel as None
        self.assertIsNone(mt["pead_profit_accel"])

    def test_tushare_financial_ttm_pead_acceleration_real_scale(self) -> None:
        # 600000.SH: Q3 2026 TTM deducted_profit = 12M (or_yoy=15%), H1 2026 TTM deducted_profit = 10M (or_yoy=10%)
        def fake_http(url: str, **kw):
            payload = json.loads(kw["body"].decode("utf-8"))
            api = payload["api_name"]
            period = payload["params"]["period"]
            if api == "fina_indicator_vip":
                data_by_p = {
                    "20260930": [["600000.SH", "20261030", "20260930", 8_000_000.0, 40.0, 15.0, "0"]],
                    "20260630": [["600000.SH", "20260825", "20260630", 6_000_000.0, 41.0, 10.0, "0"]],
                    "20251231": [["600000.SH", "20260401", "20251231", 10_000_000.0, 42.0, 8.0, "0"]],
                    "20250930": [["600000.SH", "20251030", "20250930", 6_000_000.0, 43.0, 7.0, "0"]],
                    "20250630": [["600000.SH", "20250820", "20250630", 6_000_000.0, 44.0, 6.0, "0"]],
                }
                cols = ["ts_code", "ann_date", "end_date", "profit_dedt", "debt_to_assets", "or_yoy", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            if api == "income_vip":
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_income_attr_p", "revenue", "update_flag"]
                return _ts_response(cols, []), datetime.now(SHANGHAI)
            if api == "cashflow_vip":
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_cashflow_act", "update_flag"]
                return _ts_response(cols, []), datetime.now(SHANGHAI)
            if api == "balancesheet_vip":
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "total_hldr_eqy_exc_min_int", "total_assets", "total_liab", "update_flag"]
                return _ts_response(cols, []), datetime.now(SHANGHAI)
            raise AssertionError(f"unexpected api {api}")

        res = tushare.fetch_financial_ttm({"trade_date": "2026-11-26"}, "tok", http=fake_http)
        self.assertEqual(res.status, "ok")
        rec = res.records[0]
        self.assertEqual(rec["report_period"], "2026-09-30")
        self.assertEqual(rec["prev_report_period"], "2026-06-30")
        self.assertAlmostEqual(rec["deducted_profit_ttm"], 12_000_000.0)
        self.assertAlmostEqual(rec["prev_deducted_profit_ttm"], 10_000_000.0)
        self.assertAlmostEqual(rec["pead_profit_accel"], 20.0)
        self.assertAlmostEqual(rec["pead_rev_accel"], 5.0)
        self.assertIsNone(rec["prev_roe_ttm"])
        self.assertIsNone(rec["prev_earnings_cash_content_ttm"])

    def test_tushare_financial_ttm_prev_roe_cash_pit_unclipped_and_parity(self) -> None:
        import polars as pl
        from backtest.polars_kernel import join_pit_financial_events
        from data.fields import DATASETS, UNITS

        self.assertEqual(UNITS["prev_roe_ttm"], "%")
        self.assertEqual(UNITS["prev_earnings_cash_content_ttm"], "ratio")
        self.assertIn("prev_roe_ttm", DATASETS["financial_ttm"]["fields"])
        self.assertIn("prev_earnings_cash_content_ttm", DATASETS["financial_ttm"]["fields"])

        # 600001.SH: 双期齐全，上期 2026-06-30 故意设超高 ROE(850%) 与负现金含量(-4.5) 验证绝不截尾，并与 polars_kernel 零偏差对齐
        # 600002.SH: 首期无上期 -> prev_* 全为 None
        # 600003.SH: 当期缺去年同期 -> cur_unlock 缺失 -> prev_* 全为 None
        # 600004.SH: 上期 2026-06-30 存在晚于当期公告日的更正 (ref_unlock > cur_unlock) -> 严格因果阻断，prev_* 全为 None
        # 600005.SH: 上期净利润为负 -> prev_roe_ttm 为负值(-20.0%)，prev_earnings_cash_content_ttm 保持 None 绝不填零
        def fake_http(url: str, **kw):
            payload = json.loads(kw["body"].decode("utf-8"))
            api = payload["api_name"]
            period = payload["params"]["period"]
            if api == "fina_indicator_vip":
                data_by_p = {
                    "20260930": [
                        ["600001.SH", "20261030", "20260930", 12_000_000.0, 40.0, 25.0, "0"],
                        ["600002.SH", "20261030", "20260930", 5_000_000.0, 30.0, 12.0, "0"],
                        ["600003.SH", "20261030", "20260930", 9_000_000.0, 35.0, 18.0, "0"],
                        ["600004.SH", "20261020", "20260930", 11_000_000.0, 32.0, 14.0, "0"],
                        ["600005.SH", "20261030", "20260930", 4_000_000.0, 45.0, 8.0, "0"],
                    ],
                    "20260630": [
                        ["600001.SH", "20260825", "20260630", 10_000_000.0, 41.0, 15.0, "0"],
                        ["600003.SH", "20260825", "20260630", 8_000_000.0, 36.0, 10.0, "0"],
                        ["600004.SH", "20260820", "20260630", 9_000_000.0, 33.0, 9.0, "0"],
                        ["600004.SH", "20261028", "20260630", 9_500_000.0, 33.0, 9.5, "1"],
                        ["600005.SH", "20260825", "20260630", -2_000_000.0, 46.0, -5.0, "0"],
                    ],
                    "20251231": [
                        ["600001.SH", "20260401", "20251231", 10_000_000.0, 42.0, 10.0, "0"],
                        ["600002.SH", "20260401", "20251231", 4_000_000.0, 31.0, 5.0, "0"],
                        ["600003.SH", "20260401", "20251231", 7_000_000.0, 37.0, 8.0, "0"],
                        ["600004.SH", "20260401", "20251231", 8_000_000.0, 34.0, 7.0, "0"],
                        ["600005.SH", "20260401", "20251231", -1_000_000.0, 47.0, -2.0, "0"],
                    ],
                    "20250930": [
                        ["600001.SH", "20251030", "20250930", 8_000_000.0, 42.0, 9.0, "0"],
                        ["600002.SH", "20251030", "20250930", 3_000_000.0, 31.0, 4.0, "0"],
                        ["600004.SH", "20251030", "20250930", 7_000_000.0, 34.0, 6.0, "0"],
                        ["600005.SH", "20251030", "20250930", -1_000_000.0, 47.0, -3.0, "0"],
                    ],
                    "20250630": [
                        ["600001.SH", "20250820", "20250630", 10_000_000.0, 43.0, 8.0, "0"],
                        ["600003.SH", "20250820", "20250630", 7_000_000.0, 38.0, 7.0, "0"],
                        ["600004.SH", "20250820", "20250630", 8_000_000.0, 35.0, 5.0, "0"],
                        ["600005.SH", "20250820", "20250630", -1_000_000.0, 48.0, -4.0, "0"],
                    ],
                }
                # 600002.SH 删除 2025-12-31 使其 2026-09-30 仅有年报型首期场景，这里改用 2025-12-31 作为 600002 唯一已公开期
                if period == "20260930":
                    data_by_p[period] = [r for r in data_by_p[period] if r[0] != "600002.SH"]
                if period == "20250930":
                    data_by_p[period] = [r for r in data_by_p[period] if r[0] != "600002.SH"]
                cols = ["ts_code", "ann_date", "end_date", "profit_dedt", "debt_to_assets", "or_yoy", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            if api == "income_vip":
                # 600001.SH: Q3 np_ttm = 10M + 17M - 7M = 20M; H1 np_ttm = 8.5M + 17M - 8.5M = 17M
                # 600005.SH: Q3 np_ttm = 4M + (-2M) - (-1M) = 3M; H1 np_ttm = -2M + (-2M) - (-2M) = -2M
                data_by_p = {
                    "20260930": [
                        ["600001.SH", "20261030", "20261030", "20260930", "1", 10_000_000.0, 100_000_000.0, "0"],
                        ["600004.SH", "20261020", "20261020", "20260930", "1", 11_000_000.0, 90_000_000.0, "0"],
                        ["600005.SH", "20261030", "20261030", "20260930", "1", 4_000_000.0, 50_000_000.0, "0"],
                    ],
                    "20260630": [
                        ["600001.SH", "20260825", "20260825", "20260630", "1", 8_500_000.0, 70_000_000.0, "0"],
                        ["600004.SH", "20260820", "20260820", "20260630", "1", 9_000_000.0, 60_000_000.0, "0"],
                        ["600005.SH", "20260825", "20260825", "20260630", "1", -2_000_000.0, 30_000_000.0, "0"],
                    ],
                    "20251231": [
                        ["600001.SH", "20260401", "20260401", "20251231", "1", 17_000_000.0, 120_000_000.0, "0"],
                        ["600002.SH", "20260401", "20260401", "20251231", "1", 4_000_000.0, 40_000_000.0, "0"],
                        ["600004.SH", "20260401", "20260401", "20251231", "1", 8_000_000.0, 80_000_000.0, "0"],
                        ["600005.SH", "20260401", "20260401", "20251231", "1", -2_000_000.0, 60_000_000.0, "0"],
                    ],
                    "20250930": [
                        ["600001.SH", "20251030", "20251030", "20250930", "1", 7_000_000.0, 80_000_000.0, "0"],
                        ["600004.SH", "20251030", "20251030", "20250930", "1", 7_000_000.0, 70_000_000.0, "0"],
                        ["600005.SH", "20251030", "20251030", "20250930", "1", -1_000_000.0, 45_000_000.0, "0"],
                    ],
                    "20250630": [
                        ["600001.SH", "20250820", "20250820", "20250630", "1", 8_500_000.0, 60_000_000.0, "0"],
                        ["600004.SH", "20250820", "20250820", "20250630", "1", 8_000_000.0, 50_000_000.0, "0"],
                        ["600005.SH", "20250820", "20250820", "20250630", "1", -2_000_000.0, 30_000_000.0, "0"],
                    ],
                }
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_income_attr_p", "revenue", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            if api == "cashflow_vip":
                # 600001.SH: Q3 ocf_ttm = 30M + 20M - 20M = 30M -> cash_content = 30M / 20M = 1.5
                # 600001.SH: H1 ocf_ttm = -76.5M + 20M - 20M = -76.5M -> prev_cash_content = -76.5M / 17M = -4.5 (极端负值，绝不截尾)
                data_by_p = {
                    "20260930": [
                        ["600001.SH", "20261030", "20261030", "20260930", "1", 30_000_000.0, "0"],
                        ["600004.SH", "20261020", "20261020", "20260930", "1", 12_000_000.0, "0"],
                        ["600005.SH", "20261030", "20261030", "20260930", "1", 6_000_000.0, "0"],
                    ],
                    "20260630": [
                        ["600001.SH", "20260825", "20260825", "20260630", "1", -76_500_000.0, "0"],
                        ["600004.SH", "20260820", "20260820", "20260630", "1", 10_000_000.0, "0"],
                        ["600005.SH", "20260825", "20260825", "20260630", "1", 5_000_000.0, "0"],
                    ],
                    "20251231": [
                        ["600001.SH", "20260401", "20260401", "20251231", "1", 20_000_000.0, "0"],
                        ["600002.SH", "20260401", "20260401", "20251231", "1", 5_000_000.0, "0"],
                        ["600004.SH", "20260401", "20260401", "20251231", "1", 9_000_000.0, "0"],
                        ["600005.SH", "20260401", "20260401", "20251231", "1", 4_000_000.0, "0"],
                    ],
                    "20250930": [
                        ["600001.SH", "20251030", "20251030", "20250930", "1", 20_000_000.0, "0"],
                        ["600004.SH", "20251030", "20251030", "20250930", "1", 8_000_000.0, "0"],
                        ["600005.SH", "20251030", "20251030", "20250930", "1", 4_000_000.0, "0"],
                    ],
                    "20250630": [
                        ["600001.SH", "20250820", "20250820", "20250630", "1", 20_000_000.0, "0"],
                        ["600004.SH", "20250820", "20250820", "20250630", "1", 9_000_000.0, "0"],
                        ["600005.SH", "20250820", "20250820", "20250630", "1", 4_000_000.0, "0"],
                    ],
                }
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_cashflow_act", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            if api == "balancesheet_vip":
                # 600001.SH: Q3 avg_eq = (110M+90M)/2 = 100M -> roe = 20%; H1 avg_eq = (2.2M+1.8M)/2 = 2.0M -> prev_roe = 17M/2M*100 = 850.0% (极端高值，绝不截尾)
                # 600005.SH: H1 avg_eq = (10M+10M)/2 = 10M -> prev_roe = -2M/10M*100 = -20.0%
                data_by_p = {
                    "20260930": [
                        ["600001.SH", "20261030", "20261030", "20260930", "1", 110_000_000.0, 200_000_000.0, 80_000_000.0, "0"],
                        ["600004.SH", "20261020", "20261020", "20260930", "1", 100_000_000.0, 150_000_000.0, 50_000_000.0, "0"],
                        ["600005.SH", "20261030", "20261030", "20260930", "1", 12_000_000.0, 30_000_000.0, 13_500_000.0, "0"],
                    ],
                    "20260630": [
                        ["600001.SH", "20260825", "20260825", "20260630", "1", 2_200_000.0, 10_000_000.0, 4_100_000.0, "0"],
                        ["600004.SH", "20260820", "20260820", "20260630", "1", 90_000_000.0, 140_000_000.0, 46_000_000.0, "0"],
                        ["600005.SH", "20260825", "20260825", "20260630", "1", 10_000_000.0, 25_000_000.0, 11_500_000.0, "0"],
                    ],
                    "20251231": [
                        ["600001.SH", "20260401", "20260401", "20251231", "1", 80_000_000.0, 180_000_000.0, 75_000_000.0, "0"],
                        ["600002.SH", "20260401", "20260401", "20251231", "1", 40_000_000.0, 80_000_000.0, 25_000_000.0, "0"],
                    ],
                    "20250930": [
                        ["600001.SH", "20251030", "20251030", "20250930", "1", 90_000_000.0, 170_000_000.0, 71_000_000.0, "0"],
                        ["600004.SH", "20251030", "20251030", "20250930", "1", 80_000_000.0, 130_000_000.0, 44_000_000.0, "0"],
                        ["600005.SH", "20251030", "20251030", "20250930", "1", 8_000_000.0, 22_000_000.0, 10_000_000.0, "0"],
                    ],
                    "20250630": [
                        ["600001.SH", "20250820", "20250820", "20250630", "1", 1_800_000.0, 9_000_000.0, 3_800_000.0, "0"],
                        ["600004.SH", "20250820", "20250820", "20250630", "1", 70_000_000.0, 120_000_000.0, 42_000_000.0, "0"],
                        ["600005.SH", "20250820", "20250820", "20250630", "1", 10_000_000.0, 24_000_000.0, 11_000_000.0, "0"],
                    ],
                }
                cols = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "total_hldr_eqy_exc_min_int", "total_assets", "total_liab", "update_flag"]
                return _ts_response(cols, data_by_p.get(period, [])), datetime.now(SHANGHAI)
            raise AssertionError(f"unexpected api {api}")

        res = tushare.fetch_financial_ttm({"trade_date": "2026-11-26"}, "tok", http=fake_http)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.units["prev_roe_ttm"], "%")
        self.assertEqual(res.units["prev_earnings_cash_content_ttm"], "ratio")
        by_sym = {r["symbol"]: r for r in res.records}

        # 1) 600001.SH: 无截尾精确值校验
        s1 = by_sym["600001.SH"]
        self.assertEqual(s1["report_period"], "2026-09-30")
        self.assertEqual(s1["prev_report_period"], "2026-06-30")
        self.assertAlmostEqual(s1["roe_ttm"], 20.0, places=9)
        self.assertAlmostEqual(s1["prev_roe_ttm"], 850.0, places=9)
        self.assertAlmostEqual(s1["earnings_cash_content_ttm"], 1.5, places=9)
        self.assertAlmostEqual(s1["prev_earnings_cash_content_ttm"], -4.5, places=9)
        self.assertAlmostEqual(s1["deducted_profit_ttm"], 14_000_000.0, places=9)
        self.assertAlmostEqual(s1["pead_profit_accel"], 40.0, places=9)
        self.assertAlmostEqual(s1["pead_rev_accel"], 10.0, places=9)

        # 2) 600002.SH: 首期无上期 -> 全为 None
        s2 = by_sym["600002.SH"]
        self.assertEqual(s2["report_period"], "2025-12-31")
        for col in ("prev_report_period", "prev_deducted_profit_ttm", "prev_revenue_yoy", "prev_roe_ttm", "prev_earnings_cash_content_ttm"):
            self.assertIsNone(s2[col], msg=f"首期 {col} 必须保持 None")

        # 3) 600003.SH: 当期基期缺失 -> cur_unlock 无效 -> prev_* 全为 None
        s3 = by_sym["600003.SH"]
        self.assertEqual(s3["report_period"], "2026-09-30")
        self.assertIsNone(s3["deducted_profit_ttm"])
        for col in ("prev_report_period", "prev_deducted_profit_ttm", "prev_revenue_yoy", "prev_roe_ttm", "prev_earnings_cash_content_ttm"):
            self.assertIsNone(s3[col], msg=f"当期基期缺失时 {col} 必须保持 None")

        # 4) 600004.SH: ref_unlock (2026-10-28) > cur_unlock (2026-10-20) -> 因果阻断
        s4 = by_sym["600004.SH"]
        for col in ("prev_report_period", "prev_deducted_profit_ttm", "prev_revenue_yoy", "prev_roe_ttm", "prev_earnings_cash_content_ttm", "pead_profit_accel", "pead_rev_accel"):
            self.assertIsNone(s4[col], msg=f"ref_unlock > cur_unlock 时 {col} 必须保持 None")

        # 5) 600005.SH: 上期盈利为负 -> prev_roe_ttm=-20.0%，prev_earnings_cash_content_ttm=None 绝不填零
        s5 = by_sym["600005.SH"]
        self.assertEqual(s5["prev_report_period"], "2026-06-30")
        self.assertAlmostEqual(s5["prev_roe_ttm"], -20.0, places=9)
        self.assertIsNone(s5["prev_earnings_cash_content_ttm"])

        # 6) 跨路径一致性校验：同口径事件流送入 join_pit_financial_events，与实盘 fetch_financial_ttm 误差 < 1e-9
        ev_df = pl.DataFrame(
            [
                {
                    "symbol": "600001.SH",
                    "report_period": "2026-06-30",
                    "ann_date": "2026-08-25",
                    "public_date": "2026-08-25",
                    "effective_date": "2026-08-26",
                    "ttm_effective_date": "2026-08-26",
                    "deducted_profit_ttm": 10_000_000.0,
                    "net_profit_attr_p_ttm": 17_000_000.0,
                    "revenue_ttm": 130_000_000.0,
                    "ocf_ttm": -76_500_000.0,
                    "equity_attr_p": 2_200_000.0,
                    "roe_ttm": 850.0,
                    "revenue_yoy": 15.0,
                    "debt_to_assets": 41.0,
                    "earnings_cash_content_ttm": -4.5,
                },
                {
                    "symbol": "600001.SH",
                    "report_period": "2026-09-30",
                    "ann_date": "2026-10-30",
                    "public_date": "2026-10-30",
                    "effective_date": "2026-10-31",
                    "ttm_effective_date": "2026-10-31",
                    "deducted_profit_ttm": 14_000_000.0,
                    "net_profit_attr_p_ttm": 20_000_000.0,
                    "revenue_ttm": 140_000_000.0,
                    "ocf_ttm": 30_000_000.0,
                    "equity_attr_p": 110_000_000.0,
                    "roe_ttm": 20.0,
                    "revenue_yoy": 25.0,
                    "debt_to_assets": 40.0,
                    "earnings_cash_content_ttm": 1.5,
                },
                {
                    "symbol": "600005.SH",
                    "report_period": "2026-06-30",
                    "ann_date": "2026-08-25",
                    "public_date": "2026-08-25",
                    "effective_date": "2026-08-26",
                    "ttm_effective_date": "2026-08-26",
                    "deducted_profit_ttm": -2_000_000.0,
                    "net_profit_attr_p_ttm": -2_000_000.0,
                    "revenue_ttm": 60_000_000.0,
                    "ocf_ttm": 5_000_000.0,
                    "equity_attr_p": 10_000_000.0,
                    "roe_ttm": -20.0,
                    "revenue_yoy": -5.0,
                    "debt_to_assets": 46.0,
                    "earnings_cash_content_ttm": None,
                },
                {
                    "symbol": "600005.SH",
                    "report_period": "2026-09-30",
                    "ann_date": "2026-10-30",
                    "public_date": "2026-10-30",
                    "effective_date": "2026-10-31",
                    "ttm_effective_date": "2026-10-31",
                    "deducted_profit_ttm": 4_000_000.0,
                    "net_profit_attr_p_ttm": 3_000_000.0,
                    "revenue_ttm": 65_000_000.0,
                    "ocf_ttm": 6_000_000.0,
                    "equity_attr_p": 12_000_000.0,
                    "roe_ttm": 30.0,
                    "revenue_yoy": 8.0,
                    "debt_to_assets": 45.0,
                    "earnings_cash_content_ttm": 2.0,
                },
            ]
        )
        panel_df = pl.DataFrame(
            [
                {"symbol": "600001.SH", "trade_date": "2026-11-26", "total_mv": 1e9},
                {"symbol": "600005.SH", "trade_date": "2026-11-26", "total_mv": 1e9},
            ]
        )
        joined = join_pit_financial_events(panel_df, ev_df)
        j_by_sym = {r["symbol"]: r for r in joined.iter_rows(named=True)}
        for sym in ("600001.SH", "600005.SH"):
            live_r = by_sym[sym]
            off_r = j_by_sym[sym]
            self.assertEqual(off_r["prev_report_period"], live_r["prev_report_period"])
            for col in (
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
            ):
                if live_r[col] is None:
                    self.assertIsNone(off_r[col], msg=f"{sym}.{col} 缺数遮蔽不一致")
                else:
                    self.assertLess(abs(float(off_r[col]) - float(live_r[col])), 1e-9, msg=f"{sym}.{col} 数值偏差超限")

    def test_tushare_auction_snapshot_units_and_gaps(self) -> None:
        payload = _ts_response(
            ["ts_code", "trade_date", "vol", "price", "amount", "pre_close", "turnover_rate", "volume_ratio", "float_share"],
            [
                ["688535.SH", "20261201", 653664, 101.22, 66163870.0, 94.02, 0.4604, 7.08, 14196.8],
                ["300607.SZ", "20261201", 2711600, 34.8, 94363680.0, 33.18, 0.7856, 7.74, 34517.8],
            ],
        )
        res = tushare.fetch_auction_snapshot(
            {"symbols": ["688535.SH", "300607.SZ", "600000.SH"], "trade_date": "2026-12-01"},
            "tok",
            http=lambda url, **kw: (payload, datetime(2026, 12, 1, 9, 26, 58, tzinfo=SHANGHAI)),
        )
        self.assertEqual(res.source, "tushare")
        self.assertEqual(res.status, "partial")
        by_sym = {r["symbol"]: r for r in res.records}
        self.assertEqual(by_sym["688535.SH"]["auction_volume"], 653664.0)
        self.assertEqual(by_sym["688535.SH"]["auction_amount"], 66163870.0)
        self.assertAlmostEqual(by_sym["688535.SH"]["auction_pct"], round((101.22 / 94.02 - 1.0) * 100.0, 4), places=4)
        self.assertEqual(by_sym["300607.SZ"]["data_status"], "final")
        self.assertTrue(any(g.code == "NO_DATA" and g.symbol == "600000.SH" for g in res.gaps))
        self.assertTrue(any(g.code == "FIELD_NOT_PROVIDED" and g.field == "auction_unmatched" for g in res.gaps))

    def test_tushare_dragon_tiger_by_date_by_symbol_seats_dedup_and_fallbacks(self) -> None:
        self.assertEqual(tushare.PROVIDES["dragon_tiger"]["shapes"], ("by_date", "by_symbol"))

        # 1) by_date default (include_seats=False): pagination + non-A filter + no zero-fill + no seat gaps
        tl_cols = [
            "trade_date", "ts_code", "name", "close", "pct_change", "turnover_rate",
            "amount", "l_sell", "l_buy", "l_amount", "net_amount", "net_rate",
            "amount_rate", "float_values", "reason",
        ]
        p1 = _ts_response(
            tl_cols,
            [
                [
                    "20261126", "000530.SZ", "冰山冷热", 16.17, 10.0, 29.2,
                    2730110090.0, 270227344.46, 524899413.55, 795126758.01,
                    254672069.09, 9.33, 29.12, 10138587443.25, "日涨幅偏离值达到7%的前5只证券",
                ],
                [
                    "20261126", "900901.SH", "上电B股", 0.5, 5.0, 1.0,
                    1000000.0, 100000.0, 200000.0, 300000.0, 100000.0, 10.0, 30.0, 50000000.0, "test",
                ],
            ],
            has_more=True,
        )
        p2 = _ts_response(
            tl_cols,
            [
                [
                    "20261126", "600519.SH", "贵州茅台", 0.0, None, None,
                    None, None, None, None, None, None, None, None, "日振幅值达到15%的前五只证券",
                ],
            ],
            has_more=False,
        )
        by_date_calls: list[dict] = []

        def fake_by_date_http(url, *, body=None, **kw):
            req = json.loads(body.decode("utf-8"))
            by_date_calls.append(req)
            self.assertEqual(req["api_name"], "top_list")
            return (p1 if req["params"]["offset"] == 0 else p2), datetime.now(SHANGHAI)

        res_date = tushare.fetch_dragon_tiger({"trade_date": "2026-11-26"}, "tok", http=fake_by_date_http)
        self.assertEqual(len(by_date_calls), 2)
        self.assertEqual(res_date.status, "ok")
        self.assertEqual(res_date.endpoint, "top_list")
        self.assertEqual(len(res_date.records), 2)
        self.assertEqual(res_date.units["billboard_buy_amount"], "CNY")
        self.assertEqual(res_date.units["close"], "CNY/share")
        self.assertEqual(res_date.units["billboard_net_ratio_pct"], "%")
        self.assertEqual(res_date.units["seat_count"], "count")
        r0, r1 = res_date.records
        self.assertEqual(r0["symbol"], "000530.SZ")
        self.assertEqual(r0["trade_date"], "2026-11-26")
        self.assertEqual(r0["billboard_buy_amount"], 524899413.55)
        self.assertEqual(r0["billboard_sell_amount"], 270227344.46)
        self.assertEqual(r0["billboard_net_amount"], 254672069.09)
        self.assertEqual(r0["float_mv"], 10138587443.25)
        self.assertIsNone(r0["seats"])
        self.assertIsNone(r0["seat_count"])
        self.assertIsNone(r0["inst_net_amount"])
        self.assertIsNone(r1["close"])
        self.assertIsNone(r1["billboard_buy_amount"])
        self.assertTrue(any("非 A 股代码 1 条" in n for n in res_date.notes))

        # 2) by_symbol (include_seats=True default): multi-reason join + dual-listed inst dedup + zero-inst -> 0.0
        ti_cols = ["trade_date", "ts_code", "exalter", "side", "buy", "buy_rate", "sell", "sell_rate", "net_buy", "reason"]
        tl_sym = _ts_response(
            tl_cols,
            [
                [
                    "20261126", "000530.SZ", "冰山冷热", 16.17, 10.0, 29.2,
                    2730110090.0, 270227344.46, 524899413.55, 795126758.01,
                    254672069.09, 9.33, 29.12, 10138587443.25, "原因A",
                ],
                [
                    "20261126", "000530.SZ", "冰山冷热", 16.17, 10.0, 29.2,
                    6030102561.0, 593492136.84, 712220397.29, 1305712534.13,
                    118728260.45, 1.97, 21.65, 10138587443.25, "原因B",
                ],
            ],
        )
        ti_sym = _ts_response(
            ti_cols,
            [
                # 原因A: 机构专用双边上榜同笔(73.83M/43.14M/30.69M) + 另一机构 + 沪股通专用(非机构) + 营业部卖出
                ["20261126", "000530.SZ", "沪股通专用", "0", 120000000.0, 4.40, 10000000.0, 0.37, 110000000.0, "原因A"],
                ["20261126", "000530.SZ", "机构专用", "0", 73830000.0, 2.70, 43140000.0, 1.58, 30690000.0, "原因A"],
                ["20261126", "000530.SZ", "机构专用", "0", 150000000.0, 5.49, 20000000.0, 0.73, 130000000.0, "原因A"],
                ["20261126", "000530.SZ", "机构专用", "1", 73830000.0, 2.70, 43140000.0, 1.58, 30690000.0, "原因A"],
                ["20261126", "000530.SZ", "华泰营业部", "1", 5000000.0, 0.18, 90000000.0, 3.30, -85000000.0, "原因A"],
                # 原因B: 非空席位但零机构 -> inst_* 必须为 0.0
                ["20261126", "000530.SZ", "深股通专用", "0", 80000000.0, 1.33, 10000000.0, 0.17, 70000000.0, "原因B"],
                ["20261126", "000530.SZ", "国信营业部", "1", 0.0, 0.0, 50000000.0, 0.83, -50000000.0, "原因B"],
            ],
        )

        def fake_sym_http(url, *, body=None, **kw):
            req = json.loads(body.decode("utf-8"))
            if req["api_name"] == "top_list":
                return tl_sym, datetime.now(SHANGHAI)
            if req["api_name"] == "top_inst":
                return ti_sym, datetime.now(SHANGHAI)
            raise AssertionError(f"unexpected api {req['api_name']}")

        res_sym = tushare.fetch_dragon_tiger(
            {"trade_date": "2026-11-26", "symbol": "000530.SZ"},
            "tok",
            http=fake_sym_http,
        )
        self.assertEqual(res_sym.status, "ok")
        self.assertEqual(res_sym.endpoint, "top_list+top_inst")
        self.assertEqual(len(res_sym.records), 2)
        ra, rb = res_sym.records
        # 原因A: 5 rows in seats (3 buy ranked 1..3 desc by buy_amount, 2 sell ranked 1..2 desc by sell_amount)
        self.assertEqual(len(ra["seats"]), 5)
        self.assertEqual([(s["side"], s["rank"], s["seat_name"]) for s in ra["seats"]], [
            ("buy", 1, "机构专用"),
            ("buy", 2, "沪股通专用"),
            ("buy", 3, "机构专用"),
            ("sell", 1, "华泰营业部"),
            ("sell", 2, "机构专用"),
        ])
        self.assertEqual(ra["seats"][0]["buy_ratio_pct"], 5.49)
        self.assertFalse(ra["seats"][1]["is_institution"])
        self.assertEqual(ra["seat_count"], 4)  # dual-listed 机构专用 deduplicated
        self.assertEqual(ra["inst_seat_count"], 2)
        self.assertEqual(ra["inst_buy_amount"], 223830000.0)
        self.assertEqual(ra["inst_sell_amount"], 63140000.0)
        self.assertEqual(ra["inst_net_amount"], 160690000.0)
        # 原因B: 2 non-inst seats -> inst_* == 0.0
        self.assertEqual(rb["seat_count"], 2)
        self.assertEqual(rb["inst_seat_count"], 0)
        self.assertEqual(rb["inst_buy_amount"], 0.0)
        self.assertEqual(rb["inst_sell_amount"], 0.0)
        self.assertEqual(rb["inst_net_amount"], 0.0)

        # 3) Empty top_inst for an appearance -> seats=[], seat_count=None, inst_*=None + NO_DATA gap
        res_no_seats = tushare.fetch_dragon_tiger(
            {"trade_date": "2026-11-26", "symbol": "000530.SZ"},
            "tok",
            http=lambda u, *, body=None, **kw: (
                (tl_sym if json.loads(body.decode())["api_name"] == "top_list" else _ts_response(ti_cols, [])),
                datetime.now(SHANGHAI),
            ),
        )
        self.assertEqual(res_no_seats.status, "partial")
        self.assertEqual(res_no_seats.records[0]["seats"], [])
        self.assertIsNone(res_no_seats.records[0]["seat_count"])
        self.assertIsNone(res_no_seats.records[0]["inst_net_amount"])
        self.assertTrue(any(g.code == "NO_DATA" and g.symbol == "000530.SZ" for g in res_no_seats.gaps))

        # 4) top_inst ACCESS_DENIED fallback keeps top_list rows with seats=None & ACCESS_DENIED gap
        def fake_inst_denied(url, *, body=None, **kw):
            if json.loads(body.decode())["api_name"] == "top_list":
                return tl_sym, datetime.now(SHANGHAI)
            return json.dumps({"code": 2002, "msg": "抱歉，您没有5000积分权限"}).encode(), datetime.now(SHANGHAI)

        res_denied = tushare.fetch_dragon_tiger(
            {"trade_date": "2026-11-26", "symbol": "000530.SZ"},
            "tok",
            http=fake_inst_denied,
        )
        self.assertEqual(res_denied.status, "partial")
        self.assertEqual(len(res_denied.records), 2)
        self.assertIsNone(res_denied.records[0]["seats"])
        self.assertIsNone(res_denied.records[0]["inst_net_amount"])
        self.assertTrue(any(g.code == "ACCESS_DENIED" and g.field == "seats" for g in res_denied.gaps))

        # 5) top_list primary failure still raises SourceError
        with self.assertRaises(SourceError) as ctx_err:
            tushare.fetch_dragon_tiger(
                {"trade_date": "2026-11-26"},
                "tok",
                http=lambda u, **kw: (json.dumps({"code": -1, "msg": "每分钟最多访问该接口5次"}).encode(), datetime.now(SHANGHAI)),
            )
        self.assertEqual(ctx_err.exception.code, "RATE_LIMITED")

        # 6) Empty top_list skips top_inst and returns NO_DATA + error status; all-None inst sell stays None
        empty_calls: list[str] = []
        res_empty = tushare.fetch_dragon_tiger(
            {"trade_date": "2026-11-26", "symbol": "000530.SZ"},
            "tok",
            http=lambda u, *, body=None, **kw: (
                empty_calls.append(json.loads(body.decode())["api_name"]) or _ts_response(tl_cols, []),
                datetime.now(SHANGHAI),
            ),
        )
        self.assertEqual(empty_calls, ["top_list"])
        self.assertEqual(res_empty.status, "error")
        self.assertEqual(res_empty.gaps[0].code, "NO_DATA")

        tl_one = _ts_response(
            tl_cols,
            [["20261126", "000530.SZ", "冰山冷热", 16.17, 10.0, 29.2, 2e9, 1e8, 2e8, 3e8, 1e8, 5.0, 15.0, 1e10, "前五只"]],
        )
        ti_none_sell = _ts_response(
            ti_cols,
            [["20261126", "000530.SZ", "机构专用", "0", 50000000.0, 2.5, None, None, 50000000.0, "前5只"]],
        )
        res_none_sell = tushare.fetch_dragon_tiger(
            {"trade_date": "2026-11-26", "include_seats": True},
            "tok",
            http=lambda u, *, body=None, **kw: (
                (tl_one if json.loads(body.decode())["api_name"] == "top_list" else ti_none_sell),
                datetime.now(SHANGHAI),
            ),
        )
        self.assertEqual(res_none_sell.records[0]["inst_seat_count"], 1)
        self.assertEqual(res_none_sell.records[0]["inst_buy_amount"], 50000000.0)
        self.assertIsNone(res_none_sell.records[0]["inst_sell_amount"])

        # 7) Direct calls reject unsupported start/end range params and non-bool include_seats
        for bad_params in (
            {"trade_date": "2026-11-26", "start": "2026-11-25"},
            {"trade_date": "2026-11-26", "end": "2026-11-26"},
            {"trade_date": "2026-11-26", "include_seats": "yes"},
        ):
            with self.subTest(bad_params=bad_params):
                with self.assertRaises(ValueError):
                    tushare.fetch_dragon_tiger(bad_params, "tok")

    def test_tushare_margin_trading_units_pagination_etf_filter_and_missing_fields(self) -> None:
        self.assertEqual(tushare.PROVIDES["margin_trading"]["shapes"], ("by_date", "by_symbol"))

        cols = ["trade_date", "ts_code", "name", "rzye", "rqye", "rzmre", "rqyl", "rzche", "rqchl", "rqmcl", "rzrqye"]
        p1 = _ts_response(
            cols,
            [
                ["20261126", "510050.SH", "50ETF", 1.4e9, 9.5e7, 3.1e7, 3.3e7, 4.2e7, 3.1e6, 2.8e6, 1.5e9],
                ["20261126", "000001.SZ", "平安银行", 3814230735.0, 245310280.0, 140751049.0, 19703637.0, 157477340.0, 67800.0, 168800.0, 4059541015.0],
            ],
            has_more=True,
        )
        p2 = _ts_response(
            cols,
            [
                ["20261126", "600519.SH", None, 1000000000.0, 5000000.0, 20000000.0, 3000.0, None, 1000.0, 500.0, 1005000000.0],
            ],
            has_more=False,
        )
        offsets: list[int] = []

        def fake_http(url, *, body=None, **kw):
            req = json.loads(body.decode("utf-8"))
            self.assertEqual(req["api_name"], "margin_detail")
            offsets.append(req["params"]["offset"])
            return (p1 if req["params"]["offset"] == 0 else p2), datetime.now(SHANGHAI)

        res = tushare.fetch_margin_trading({"trade_date": "2026-11-26"}, "tok", http=fake_http)
        self.assertEqual(offsets, [0, 2])
        self.assertEqual(res.status, "partial")
        self.assertEqual(len(res.records), 2)
        self.assertEqual(res.units["financing_balance"], "CNY")
        self.assertEqual(res.units["short_volume"], "shares")
        r0, r1 = res.records
        self.assertEqual(r0["symbol"], "000001.SZ")
        self.assertEqual(r0["financing_balance"], 3814230735.0)
        self.assertEqual(r0["financing_net_buy"], -16726291.0)
        self.assertEqual(r0["short_volume"], 19703637.0)
        self.assertEqual(r0["short_sell_volume"], 168800.0)
        self.assertEqual(r0["short_repay_volume"], 67800.0)
        self.assertEqual(r0["margin_total_balance"], 4059541015.0)
        self.assertIsNone(r0["financing_mv_ratio_pct"])
        # Missing rzche -> financing_net_buy must stay None (no zero-fill)
        self.assertIsNone(r1["name"])
        self.assertIsNone(r1["financing_repay"])
        self.assertIsNone(r1["financing_net_buy"])
        self.assertTrue(any(g.code == "FIELD_NOT_PROVIDED" and g.field == "financing_mv_ratio_pct" for g in res.gaps))
        self.assertTrue(any("非 A 股代码 1 条" in n for n in res.notes))

        # by_symbol empty -> NO_DATA
        res_empty = tushare.fetch_margin_trading(
            {"symbol": "600519.SH", "start": "2026-11-01", "end": "2026-11-26"},
            "tok",
            http=lambda u, **kw: (_ts_response(cols, []), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_empty.status, "error")
        self.assertTrue(any(g.code == "NO_DATA" for g in res_empty.gaps))

        with self.assertRaises(ValueError):
            tushare.fetch_margin_trading({"trade_date": "2026-11-26", "symbol": "000001.SZ"}, "tok")

    def test_tushare_northbound_flow_cutover_units_pagination_and_southbound_exclusion(self) -> None:
        self.assertNotIn("southbound_flow", tushare.PROVIDES)
        self.assertEqual(tushare.PROVIDES["northbound_flow"]["shapes"], ("range", "by_date"))

        cols = ["trade_date", "hgt", "sgt", "north_money"]
        p1 = _ts_response(
            cols,
            [
                ["20240819", "46129.34", "41981.21", "88110.55"],
                ["20240816", "-2568.22", "-4206.77", "-6774.99"],
            ],
            has_more=True,
        )
        p2 = _ts_response(
            cols,
            [
                ["20240820", "46749.56", None, None],  # missing SZ channel -> total_turnover must stay None
            ],
            has_more=False,
        )
        calls: list[dict] = []

        def fake_nb_http(url, *, body=None, **kw):
            req = json.loads(body.decode("utf-8"))
            calls.append(req)
            self.assertEqual(req["api_name"], "moneyflow_hsgt")
            return (p1 if req["params"]["offset"] == 0 else p2), datetime.now(SHANGHAI)

        res = tushare.fetch_northbound_flow(
            {"start": "2024-08-16", "end": "2024-08-20"},
            "tok",
            http=fake_nb_http,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "partial")
        self.assertEqual(res.units["sh_net_buy"], "CNY")
        self.assertEqual(res.units["total_turnover"], "CNY")
        self.assertEqual([r["trade_date"] for r in res.records], ["2024-08-16", "2024-08-19", "2024-08-20"])

        pre, cutover, partial_day = res.records
        self.assertEqual(pre["disclosure_era"], "net_buy")
        self.assertEqual(pre["sh_net_buy"], -2568220000.0)
        self.assertEqual(pre["sz_net_buy"], -4206770000.0)
        self.assertEqual(pre["total_net_buy"], -6774990000.0)
        self.assertIsNone(pre["sh_turnover"])
        self.assertIsNone(pre["sz_turnover"])
        self.assertIsNone(pre["total_turnover"])
        self.assertIsNone(pre["sh_buy_amount"])

        self.assertEqual(cutover["disclosure_era"], "turnover")
        self.assertIsNone(cutover["sh_net_buy"])
        self.assertIsNone(cutover["sz_net_buy"])
        self.assertIsNone(cutover["total_net_buy"])
        self.assertEqual(cutover["sh_turnover"], 46129340000.0)
        self.assertEqual(cutover["sz_turnover"], 41981210000.0)
        self.assertEqual(cutover["total_turnover"], 88110550000.0)

        self.assertEqual(partial_day["disclosure_era"], "turnover")
        self.assertEqual(partial_day["sh_turnover"], 46749560000.0)
        self.assertIsNone(partial_day["sz_turnover"])
        self.assertIsNone(partial_day["total_turnover"])

        gap_fields = {(g.code, g.field) for g in res.gaps}
        for fname in ("sh_buy_amount", "sh_sell_amount", "sz_buy_amount", "sz_sell_amount"):
            self.assertIn(("FIELD_NOT_PROVIDED", fname), gap_fields)
        self.assertTrue(any(g.code == "NO_DATA" and "2024-08-20" in g.message for g in res.gaps))

        # by_date shape (cutover & pre-cutover partial channel guard)
        res_day = tushare.fetch_northbound_flow(
            {"trade_date": "2024-08-19"},
            "tok",
            http=lambda u, **kw: (_ts_response(cols, [["20240819", 46129.34, 41981.21, 88110.55]]), datetime.now(SHANGHAI)),
        )
        self.assertEqual(len(res_day.records), 1)
        self.assertEqual(res_day.records[0]["disclosure_era"], "turnover")
        self.assertIsNone(res_day.records[0]["total_net_buy"])

        res_pre_partial = tushare.fetch_northbound_flow(
            {"trade_date": "2024-08-16"},
            "tok",
            http=lambda u, **kw: (_ts_response(cols, [["20240816", -2568.22, None, -2568.22]]), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_pre_partial.records[0]["sh_net_buy"], -2568220000.0)
        self.assertIsNone(res_pre_partial.records[0]["sz_net_buy"])
        self.assertIsNone(res_pre_partial.records[0]["total_net_buy"])
        self.assertTrue(any(g.code == "NO_DATA" and "2024-08-16" in g.message for g in res_pre_partial.gaps))

        with self.assertRaises(ValueError):
            tushare.fetch_northbound_flow({"start": "2024-08-20", "end": "2024-08-19"}, "tok")

    def test_tushare_block_trades_units_pagination_and_missing_fields(self) -> None:
        self.assertEqual(tushare.PROVIDES["block_trades"]["shapes"], ("by_date", "by_symbol"))

        cols = ["ts_code", "trade_date", "price", "vol", "amount", "buyer", "seller"]
        p1 = _ts_response(
            cols,
            [
                ["600436.SH", "20181227", 86.95, 9.49, 825.16, "买方席位A", "卖方席位B"],
                ["900901.SH", "20181227", 1.23, 10.0, 12.3, "B股买方", "B股卖方"],
            ],
            has_more=True,
        )
        p2 = _ts_response(
            cols,
            [
                ["000933.SZ", "20181227", 0.0, None, 211.7, "  ", "机构专用"],
            ],
            has_more=False,
        )
        res = tushare.fetch_block_trades(
            {"trade_date": "2018-12-27"},
            "tok",
            http=lambda u, *, body=None, **kw: ((p1 if json.loads(body.decode())["params"]["offset"] == 0 else p2), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res.status, "partial")
        self.assertEqual(len(res.records), 2)
        self.assertEqual(res.units["deal_price"], "CNY/share")
        self.assertEqual(res.units["volume"], "shares")
        self.assertEqual(res.units["amount"], "CNY")
        r0, r1 = res.records
        self.assertEqual(r0["symbol"], "600436.SH")
        self.assertEqual(r0["trade_date"], "2018-12-27")
        self.assertEqual(r0["deal_price"], 86.95)
        self.assertEqual(r0["volume"], 94900.0)
        self.assertEqual(r0["amount"], 8251600.0)
        self.assertEqual(r0["buyer_seat"], "买方席位A")
        self.assertEqual(r0["seller_seat"], "卖方席位B")
        self.assertIsNone(r0["name"])
        self.assertIsNone(r0["close"])
        self.assertIsNone(r0["premium_pct"])

        self.assertIsNone(r1["deal_price"])
        self.assertIsNone(r1["volume"])
        self.assertEqual(r1["amount"], 2117000.0)
        self.assertIsNone(r1["buyer_seat"])
        self.assertEqual(r1["seller_seat"], "机构专用")

        self.assertEqual({g.field for g in res.gaps if g.code == "FIELD_NOT_PROVIDED"}, {"name", "close", "premium_pct"})
        self.assertTrue(any("非 A 股代码 1 条" in n for n in res.notes))

        # by_symbol error mapping check
        with self.assertRaises(SourceError) as ctx_err:
            tushare.fetch_block_trades(
                {"symbol": "600436.SH", "start": "2026-11-01", "end": "2026-11-26"},
                "tok",
                http=lambda u, **kw: (json.dumps({"code": 2002, "msg": "权限不足"}).encode(), datetime.now(SHANGHAI)),
            )
        self.assertEqual(ctx_err.exception.code, "ACCESS_DENIED")

        # Pure stdlib import guarantee (zero third-party runtime imports, isolated subprocess)
        repo_root = str(Path(__file__).resolve().parents[1])
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    f"sys.path.insert(0, {repo_root!r}); "
                    "import data.tushare; "
                    "bad = [p for p in ('polars', 'pandas', 'requests', 'tushare') if p in sys.modules]; "
                    "assert not bad, bad"
                ),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TencentAdapterTests(unittest.TestCase):
    def test_realtime_quote_board_volume_multipliers_and_depth_gaps(self) -> None:
        def make_parts(code: str, name: str, vol: str, amt_wan: str, fmv_yi: str, tmv_yi: str) -> str:
            arr = [""] * 50
            arr[1] = name
            arr[2] = code
            arr[3] = "10.72"
            arr[4] = "10.67"
            arr[5] = "10.68"
            arr[6] = vol
            arr[9] = "0.00"
            arr[10] = "0"
            arr[19] = "10.73"
            arr[20] = "5"
            arr[30] = "20261126150136"
            arr[32] = "0.47"
            arr[33] = "10.75"
            arr[34] = "10.53"
            arr[37] = amt_wan
            arr[38] = "0.16"
            arr[44] = fmv_yi
            arr[45] = tmv_yi
            arr[47] = "11.74"
            arr[48] = "9.60"
            return "~".join(arr)

        body = (
            f'v_sh600000="{make_parts("600000", "浦发银行", "526041", "56035", "3570.39", "3570.39")}";'
            f'v_sh688981="{make_parts("688981", "中芯国际", "50576220", "595315", "2330.69", "9975.24")}";'
            f'v_sz000001="bad_short";'
        ).encode("gb18030")

        res = tencent.fetch_realtime_quote(
            {"symbols": ["600000.SH", "688981.SH", "000001.SZ", "300750.SZ"]},
            http=lambda url, **kw: (body, datetime.now(SHANGHAI)),
        )
        self.assertEqual(res.status, "partial")
        by_sym = {r["symbol"]: r for r in res.records}
        self.assertEqual(by_sym["600000.SH"]["volume"], 52604100.0)
        self.assertEqual(by_sym["688981.SH"]["volume"], 50576220.0)
        self.assertEqual(by_sym["600000.SH"]["amount"], 560350000.0)
        self.assertEqual(by_sym["688981.SH"]["float_mv"], 233069000000.0)
        self.assertEqual(by_sym["688981.SH"]["total_mv"], 997524000000.0)
        self.assertIsNone(by_sym["600000.SH"]["bid1"])
        self.assertEqual(by_sym["600000.SH"]["ask1"], 10.73)
        self.assertIsNone(by_sym["600000.SH"]["bid1_volume"])
        self.assertIsNone(by_sym["600000.SH"]["ask1_volume"])

        gap_set = {(g.code, g.field, g.symbol) for g in res.gaps}
        self.assertIn(("FIELD_NOT_PROVIDED", "bid1_volume", None), gap_set)
        self.assertIn(("FIELD_NOT_PROVIDED", "ask1_volume", None), gap_set)
        self.assertIn(("SOURCE_RESPONSE", None, "000001.SZ"), gap_set)
        self.assertIn(("NO_DATA", None, "300750.SZ"), gap_set)

    def test_daily_bars_star_vs_main_and_bj_gaps(self) -> None:
        sh_bars = {
            "code": 0,
            "data": {
                "sh600000": {
                    "day": [
                        ["2026-11-25", "10.74", "10.67", "10.79", "10.52", "717581"],
                        ["2026-11-26", "10.68", "10.72", "10.72", "10.53", "526041"],
                    ]
                }
            },
        }
        res_main = tencent.fetch_daily_bars(
            {"symbol": "600000.SH", "start": "2026-11-25", "end": "2026-11-26"},
            http=lambda url, **kw: (json.dumps(sh_bars).encode(), datetime.now(SHANGHAI)),
        )
        self.assertIsNone(res_main.records[0]["prev_close"])
        self.assertEqual(res_main.records[0]["volume"], 71758100.0)
        self.assertEqual(res_main.records[1]["prev_close"], 10.67)
        self.assertEqual(res_main.records[1]["volume"], 52604100.0)
        self.assertEqual({g.field for g in res_main.gaps}, {"amount", "adj_factor"})

        star_bars = {
            "code": 0,
            "data": {"sh688981": {"day": [["2026-11-25", "123.92", "122.00", "125.75", "120.00", "58100170"]]}},
        }
        res_star = tencent.fetch_daily_bars(
            {"symbol": "688981.SH", "start": "2026-11-25", "end": "2026-11-25"},
            http=lambda url, **kw: (json.dumps(star_bars).encode(), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_star.records[0]["volume"], 58100170.0)

        bj_empty = {"code": 0, "data": {"bj830799": {"day": []}}}
        res_bj0 = tencent.fetch_daily_bars(
            {"symbol": "830799.BJ", "start": "2026-11-20", "end": "2026-11-26"},
            http=lambda url, **kw: (json.dumps(bj_empty).encode(), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_bj0.status, "error")
        self.assertIn("NO_DATA", {g.code for g in res_bj0.gaps})

        bj_one = {"code": 0, "data": {"bj920000": {"day": [["2026-11-26", "9.12", "8.98", "9.34", "8.87", "4177"]]}}}
        res_bj1 = tencent.fetch_daily_bars(
            {"symbol": "920000.BJ", "start": "2026-11-20", "end": "2026-11-26"},
            http=lambda url, **kw: (json.dumps(bj_one).encode(), datetime.now(SHANGHAI)),
        )
        self.assertIn("POSSIBLY_TRUNCATED", {g.code for g in res_bj1.gaps})

        idx_cal = {"code": 0, "data": {"sh000001": {"day": [["2026-11-26", "3490", "3476", "3497", "3455", "454062"]]}}}
        res_cal = tencent.fetch_trade_calendar(
            {"start": "2026-11-25", "end": "2026-11-30"},
            http=lambda url, **kw: (json.dumps(idx_cal).encode(), datetime.now(SHANGHAI)),
        )
        self.assertIn("CALENDAR_COVERAGE", {g.code for g in res_cal.gaps})

    def test_clamp_future_end_date_and_exclude_intraday_bar(self) -> None:
        seen_urls: list[str] = []
        cal_payload = {
            "code": 0,
            "data": {
                "sh000001": {
                    "day": [
                        ["2026-11-25", "3480", "3490", "3495", "3470", "400000"],
                        ["2026-11-26", "3490", "3476", "3497", "3455", "454062"],
                    ]
                }
            },
        }

        def fake_cal_http(url, **kw):
            seen_urls.append(url)
            return json.dumps(cal_payload).encode(), datetime(2026, 11, 26, 15, 30, tzinfo=SHANGHAI)

        with patch("data.tencent.now_shanghai", return_value=datetime(2026, 11, 26, 15, 30, tzinfo=SHANGHAI)):
            cal = tencent.fetch_trade_calendar(
                {"start": "2026-11-20", "end": "2026-11-30"},
                http=fake_cal_http,
            )

        self.assertEqual(len(seen_urls), 1)
        self.assertIn("sh000001,day,2026-11-20,2026-11-26,500,", seen_urls[0])
        self.assertEqual(cal.records, [{"trade_date": "2026-11-25"}, {"trade_date": "2026-11-26"}])
        self.assertIn("CALENDAR_COVERAGE", {g.code for g in cal.gaps})

        intraday_bars = {
            "code": 0,
            "data": {
                "sh600000": {
                    "day": [
                        ["2026-11-25", "10.74", "10.67", "10.79", "10.52", "717581"],
                        ["2026-11-26", "10.68", "10.72", "10.72", "10.53", "200000"],
                    ]
                }
            },
        }
        with patch("data.tencent.now_shanghai", return_value=datetime(2026, 11, 26, 10, 0, tzinfo=SHANGHAI)):
            bars = tencent.fetch_daily_bars(
                {"symbol": "600000.SH", "start": "2026-11-25", "end": "2026-11-26"},
                http=lambda url, **kw: (json.dumps(intraday_bars).encode(), datetime(2026, 11, 26, 10, 0, tzinfo=SHANGHAI)),
            )

        self.assertEqual([r["trade_date"] for r in bars.records], ["2026-11-25"])
        self.assertTrue(any("当日尚未收盘，已排除当日盘中 K 线" in n for n in bars.notes))

    def test_tencent_auction_snapshot_window_and_post_open_guard(self) -> None:
        def make_qt_body(obs_stamp: str, open_px: str, last_px: str, vol: str, amt_wan: str) -> bytes:
            arr = [""] * 50
            arr[1] = "华海诚科"
            arr[2] = "688535"
            arr[3] = last_px
            arr[4] = "94.02"
            arr[5] = open_px
            arr[6] = vol
            arr[19] = last_px
            arr[30] = obs_stamp
            arr[32] = "7.66"
            arr[33] = open_px
            arr[34] = open_px
            arr[37] = amt_wan
            arr[38] = "0.46"
            arr[44] = "146.20"
            arr[45] = "146.20"
            arr[47] = "112.82"
            arr[48] = "75.22"
            return f'v_sh688535="{"~".join(arr)}";'.encode("gb18030")

        # 1) 09:25~09:30 纯集合竞价窗口：保留竞价价、股数成交量与成交额
        with patch("data.tencent.now_shanghai", return_value=datetime(2026, 12, 1, 9, 26, 50, tzinfo=SHANGHAI)):
            res_auc = tencent.fetch_auction_snapshot(
                {"symbols": ["688535.SH"], "stage": "final"},
                http=lambda u, **kw: (
                    make_qt_body("20261201092500", "101.22", "101.22", "653664", "6616.39"),
                    datetime(2026, 12, 1, 9, 26, 50, tzinfo=SHANGHAI),
                ),
            )
        r_auc = res_auc.records[0]
        self.assertEqual(r_auc["auction_price"], 101.22)
        self.assertEqual(r_auc["auction_volume"], 653664.0)
        self.assertEqual(r_auc["auction_amount"], 66163900.0)
        self.assertEqual(r_auc["data_status"], "final")

        # 2) 09:30 后连续竞价已开启：保留开盘竞价价，但屏蔽累计成交量额防污染
        with patch("data.tencent.now_shanghai", return_value=datetime(2026, 12, 1, 9, 35, 0, tzinfo=SHANGHAI)):
            res_post = tencent.fetch_auction_snapshot(
                {"symbols": ["688535.SH"], "stage": "final"},
                http=lambda u, **kw: (
                    make_qt_body("20261201093500", "101.22", "102.50", "8376567", "85340"),
                    datetime(2026, 12, 1, 9, 35, 0, tzinfo=SHANGHAI),
                ),
            )
        r_post = res_post.records[0]
        self.assertEqual(r_post["auction_price"], 101.22)
        self.assertIsNone(r_post["auction_volume"])
        self.assertIsNone(r_post["auction_amount"])
        self.assertTrue(any("连续竞价开盘" in n for n in res_post.notes))

        # 3) 09:20 盘前未开盘：标为 not_ready
        with patch("data.tencent.now_shanghai", return_value=datetime(2026, 12, 1, 9, 20, 0, tzinfo=SHANGHAI)):
            res_pre = tencent.fetch_auction_snapshot(
                {"symbols": ["688535.SH"], "stage": "final"},
                http=lambda u, **kw: (
                    make_qt_body("20261201092000", "0.00", "94.02", "0", "0"),
                    datetime(2026, 12, 1, 9, 20, 0, tzinfo=SHANGHAI),
                ),
            )
        self.assertEqual(res_pre.records[0]["data_status"], "not_ready")
        self.assertIsNone(res_pre.records[0]["auction_price"])

    def test_board_index_snapshot_sh_sz_and_ti_dc_rejection(self) -> None:
        def make_idx_parts(code: str, name: str, last: str, prev: str, op: str, high: str, low: str, vol_hand: str, amt_wan: str, pct: str) -> str:
            arr = [""] * 45
            arr[1] = name
            arr[2] = code
            arr[3] = last
            arr[4] = prev
            arr[5] = op
            arr[6] = vol_hand
            arr[30] = "20261207141500"
            arr[32] = pct
            arr[33] = high
            arr[34] = low
            arr[37] = amt_wan
            return "~".join(arr)

        seen_urls: list[str] = []
        body = (
            f'v_sh000300="{make_idx_parts("000300", "沪深300", "3994.82", "4005.79", "3994.77", "4007.48", "3968.62", "137128953", "34619990", "-0.27")}";'
            f'v_sz399001="{make_idx_parts("399001", "深证成指", "10642.94", "10701.06", "10605.19", "10741.21", "10517.69", "484901996", "70837157", "")}";'
        ).encode("gb18030")

        def fake_http(url: str, **kw):
            seen_urls.append(url)
            return body, datetime(2026, 12, 7, 14, 15, 1, tzinfo=SHANGHAI)

        res = tencent.fetch_board_index_snapshot(
            {"symbols": ["000300.SH", "399001.SZ"]},
            http=fake_http,
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.source, "tencent")
        self.assertEqual(seen_urls, ["https://qt.gtimg.cn/q=sh000300,sz399001"])
        self.assertEqual(res.units["last"], "points")
        self.assertEqual(res.units["prev_close"], "points")
        self.assertEqual(res.as_of, datetime(2026, 12, 7, 14, 15, 0, tzinfo=SHANGHAI))
        by_code = {r["board_code"]: r for r in res.records}
        self.assertEqual(by_code["000300.SH"]["last"], 3994.82)
        self.assertEqual(by_code["000300.SH"]["prev_close"], 4005.79)
        self.assertEqual(by_code["000300.SH"]["volume"], 13712895300.0)
        self.assertEqual(by_code["000300.SH"]["amount"], 346199900000.0)
        self.assertEqual(by_code["000300.SH"]["pct_change"], -0.27)
        # Empty pct field falls back to (last / prev_close - 1) * 100
        self.assertEqual(by_code["399001.SZ"]["pct_change"], round((10642.94 / 10701.06 - 1.0) * 100.0, 4))

        # .TI / .DC / .CSI codes explicitly raise CAPABILITY_UNAVAILABLE without making HTTP calls
        called_on_bad = False

        def never_http(url: str, **kw):
            nonlocal called_on_bad
            called_on_bad = True
            return b"", datetime.now(SHANGHAI)

        for unsupported in (["886042.TI"], ["BK0425.DC"], ["000300.SH", "886042.TI"], ["H00300.CSI"]):
            with self.assertRaises(SourceError) as ctx_un:
                tencent.fetch_board_index_snapshot({"symbols": unsupported}, http=never_http)
            self.assertEqual(ctx_un.exception.code, "CAPABILITY_UNAVAILABLE")
        self.assertFalse(called_on_bad)


class SinaAdapterTests(unittest.TestCase):
    def test_market_snapshot_pagination_units_and_stock_list(self) -> None:
        page1 = [
            {
                "symbol": "bj920000",
                "name": "安徽凤凰",
                "trade": "8.980",
                "settlement": "9.100",
                "open": "9.120",
                "high": "9.340",
                "low": "8.870",
                "volume": 417676,
                "amount": 3798844,
                "changepercent": -1.319,
                "turnoverratio": 0.72521,
                "mktcap": 82328.64,
                "nmc": 51719.34,
                "ticktime": "15:01:28",
            }
        ] * 80
        page2 = [
            {
                "symbol": "sh600000",
                "name": "浦发银行",
                "trade": "0.000",
                "settlement": "10.670",
                "open": "10.680",
                "high": "10.720",
                "low": "10.530",
                "volume": 52604103,
                "amount": 560353213,
                "changepercent": 0.469,
                "turnoverratio": 0.16,
                "mktcap": 35703858.65,
                "nmc": 35703858.65,
                "ticktime": "15:01:36",
            }
        ]
        pages = [json.dumps(page1).encode(), json.dumps(page2).encode()]

        res = sina.fetch_market_snapshot(
            {},
            http=lambda url, **kw: (pages.pop(0), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res.status, "ok")
        self.assertIsNone(res.as_of)
        self.assertEqual(len(res.records), 81)
        last_rec = res.records[-1]
        self.assertEqual(last_rec["symbol"], "600000.SH")
        self.assertIsNone(last_rec["last"])
        self.assertEqual(last_rec["volume"], 52604103.0)
        self.assertEqual(last_rec["amount"], 560353213.0)
        self.assertEqual(last_rec["total_mv"], 357038586500.0)
        self.assertEqual(last_rec["source_time_label"], "15:01:36")

        list_pages = [json.dumps(page2).encode()]
        res_list = sina.fetch_stock_list(
            {},
            http=lambda url, **kw: (list_pages.pop(0), datetime.now(SHANGHAI)),
        )
        self.assertEqual(res_list.status, "partial")
        self.assertEqual({g.field for g in res_list.gaps}, {"industry", "list_date"})


if __name__ == "__main__":
    unittest.main()
