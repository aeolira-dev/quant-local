"""股东数据源（5 个严格 PIT 数据集）、5 个股东公共因子与上下文防未来函数离线单测。"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from core.config import Settings
from core.market import SHANGHAI
from core.models import DataResult, ExitAdvice, Gap, PlanResult, PositionInput
from data import DATASETS, doctor, fetch, tushare
from factors import compute_factors, discover_factors
from report.html_renderer import DATASET_LABELS, FIELD_LABELS
from strategies.registry import StrategyRegistry, validate_strategy
from strategies.runner import run_check_exit, run_post_close


def _ts_response(
    fields: list[str],
    items: list[list],
    *,
    code: int = 0,
    msg: str = "",
    has_more: bool | None = False,
) -> bytes:
    payload: dict = {"code": code, "msg": msg, "data": {"fields": fields, "items": items}}
    if has_more is not None:
        payload["data"]["has_more"] = has_more
    return json.dumps(payload).encode("utf-8")


def _make_settings(root: Path, *, creds: dict[str, str] | None = None) -> Settings:
    (root / "data").mkdir(parents=True, exist_ok=True)
    return Settings(root=root, config={}, _credentials=creds or {})


class ShareholderTushareAdapterTests(unittest.TestCase):
    def test_shareholder_count_pit_dedup_null_and_truncation(self) -> None:
        cols = ["ts_code", "ann_date", "end_date", "holder_num"]
        seen_reqs: list[dict] = []

        def fake_http(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            seen_reqs.append(req)
            self.assertEqual(req["api_name"], "stk_holdernumber")
            self.assertLessEqual(req["params"]["limit"], 5500)
            return (
                _ts_response(
                    cols,
                    [
                        # 600519.SH: 两期有效，同 end_date 修订覆盖，且有当日未来公告被拦截
                        ["600519.SH", "20260820", "20260630", 100000],
                        ["600519.SH", "20261015", "20260930", 92000],
                        ["600519.SH", "20261028", "20260930", 90000],  # 最新修订版
                        ["600519.SH", "20261126", "20261120", 80000],  # ann_date == trade_date 须拦截
                        ["600519.SH", "20261127", "20261120", 70000],  # ann_date > trade_date 须拦截
                        # 001246.SZ: 最新期 holder_num=None 必须保持 None 禁填 0
                        ["001246.SZ", "20260825", "20260630", 25000],
                        ["001246.SZ", "20261020", "20260930", None],
                        # 000001.SZ: 上期为 0 -> 环比必须为 None（防除零）
                        ["000001.SZ", "20260815", "20260630", 0],
                        ["000001.SZ", "20261018", "20260930", 40000],
                        # 仅一期记录 -> prev=None, change_pct=None
                        ["300750.SZ", "20261025", "20260930", 180000],
                        # 非 A 股应被过滤
                        ["900901.SH", "20261025", "20260930", 5000],
                    ],
                ),
                datetime.now(SHANGHAI),
            )

        res = tushare.fetch_shareholder_count({"trade_date": "2026-11-26"}, "tok", http=fake_http)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.endpoint, "stk_holdernumber")
        self.assertEqual(res.units["holder_num"], "count")
        self.assertEqual(res.units["prev_holder_num"], "count")
        self.assertEqual(res.units["holder_num_change_pct"], "%")
        # 日期分片须完整覆盖 [2025-10-22, 2026-11-25]
        self.assertGreater(len(seen_reqs), 1)
        self.assertEqual(seen_reqs[0]["params"]["start_date"], "20251022")
        self.assertEqual(seen_reqs[-1]["params"]["end_date"], "20261125")

        by_sym = {r["symbol"]: r for r in res.records}
        self.assertNotIn("900901.SH", by_sym)

        mt = by_sym["600519.SH"]
        self.assertEqual(mt["end_date"], "2026-09-30")
        self.assertEqual(mt["ann_date"], "2026-10-28")
        self.assertEqual(mt["holder_num"], 90000)
        self.assertEqual(mt["prev_end_date"], "2026-06-30")
        self.assertEqual(mt["prev_holder_num"], 100000)
        self.assertAlmostEqual(mt["holder_num_change_pct"], -10.0, places=4)

        null_rec = by_sym["001246.SZ"]
        self.assertIsNone(null_rec["holder_num"])
        self.assertEqual(null_rec["prev_holder_num"], 25000)
        self.assertIsNone(null_rec["holder_num_change_pct"])

        zero_prev = by_sym["000001.SZ"]
        self.assertEqual(zero_prev["holder_num"], 40000)
        self.assertEqual(zero_prev["prev_holder_num"], 0)
        self.assertIsNone(zero_prev["holder_num_change_pct"])

        single = by_sym["300750.SZ"]
        self.assertIsNone(single["prev_holder_num"])
        self.assertIsNone(single["holder_num_change_pct"])

        # 分页触发上限记 POSSIBLY_TRUNCATED
        always_more = _ts_response(cols, [["600519.SH", "20261028", "20260930", 90000]], has_more=True)
        with patch.object(tushare, "_MAX_PAGES", 2):
            trunc_res = tushare.fetch_shareholder_count(
                {"trade_date": "2026-11-26", "symbol": "600519.SH"},
                "tok",
                http=lambda u, **kw: (always_more, datetime.now(SHANGHAI)),
            )
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in trunc_res.gaps))

    def test_top10_holders_scopes_pit_version_dedup_and_units(self) -> None:
        cols = [
            "ts_code", "ann_date", "end_date", "holder_name",
            "hold_amount", "hold_ratio", "hold_float_ratio", "hold_change", "holder_type",
        ]
        seen_apis: list[str] = []

        def fake_http(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            seen_apis.append(req["api_name"])
            self.assertLessEqual(req["params"]["limit"], 6000)
            period = req["params"].get("period")
            if period == "20260930":
                items = [
                    # 同 (symbol, end_date) 旧版 ann_date=20261020 与修订版 20261028 -> 仅取 20261028 防双算
                    ["301568.SZ", "20261020", "20260930", "老股东A", 9999999, 9.9, 25.0, 0, "私募"],
                    ["301568.SZ", "20261028", "20260930", "股东甲", 5000000, 5.0, 20.0, 1000000, "基金"],
                    ["301568.SZ", "20261028", "20260930", "股东乙", 3000000, 3.0, 12.5, None, "自然人"],
                    # 当日公告必须拦截
                    ["301568.SZ", "20261126", "20260930", "未来泄露股东", 8000000, 8.0, 50.0, 0, "机构"],
                ]
            elif period == "20260630":
                items = [
                    ["301568.SZ", "20260825", "20260630", "股东甲", 4000000, 4.0, 16.0, 500000, "基金"],
                    ["301568.SZ", "20260825", "20260630", "股东丙", 2500000, 2.5, 11.5, -200000, "自然人"],
                ]
            else:
                items = []
            return _ts_response(cols, items), datetime.now(SHANGHAI)

        res_float = tushare.fetch_top10_holders({"trade_date": "2026-11-26"}, "tok", http=fake_http)
        self.assertEqual(res_float.status, "ok")
        self.assertEqual(res_float.endpoint, "top10_floatholders")
        self.assertTrue(all(a == "top10_floatholders" for a in seen_apis))
        self.assertEqual(res_float.units["top10_hold_shares"], "shares")
        self.assertEqual(res_float.units["top10_float_ratio"], "%")
        self.assertEqual(res_float.units["holder_record_count"], "count")

        rec = res_float.records[0]
        self.assertEqual(rec["symbol"], "301568.SZ")
        self.assertEqual(rec["scope"], "float")
        self.assertEqual(rec["end_date"], "2026-09-30")
        self.assertEqual(rec["ann_date"], "2026-10-28")
        # 20.0 + 12.5 = 32.5; 上期 16.0 + 11.5 = 27.5; 变动 = +5.0
        self.assertAlmostEqual(rec["top10_float_ratio"], 32.5, places=4)
        self.assertAlmostEqual(rec["top10_hold_ratio"], 8.0, places=4)
        self.assertAlmostEqual(rec["prev_top10_float_ratio"], 27.5, places=4)
        self.assertAlmostEqual(rec["top10_float_ratio_change"], 5.0, places=4)
        # 原值股 ×1，不乘 10000
        self.assertAlmostEqual(rec["top10_hold_shares"], 8000000.0, places=2)
        self.assertAlmostEqual(rec["top10_hold_change_shares"], 1000000.0, places=2)
        self.assertEqual(rec["holder_record_count"], 2)

        # scope="all" 走 top10_holders，且支持限售股东 hold_float_ratio=None
        seen_all: list[str] = []

        def fake_all_http(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            seen_all.append(req["api_name"])
            return (
                _ts_response(
                    cols,
                    [
                        ["301568.SZ", "20261028", "20260930", "控股股东(限售)", 50000000, 50.0, None, None, "法人"],
                        ["301568.SZ", "20261028", "20260930", "流通股东", 5000000, 5.0, 20.0, 100000, "基金"],
                    ],
                ),
                datetime.now(SHANGHAI),
            )

        res_all = tushare.fetch_top10_holders(
            {"trade_date": "2026-11-26", "symbol": "301568.SZ", "scope": "all"},
            "tok",
            http=fake_all_http,
        )
        self.assertEqual(res_all.endpoint, "top10_holders")
        self.assertEqual(seen_all, ["top10_holders"])
        r_all = res_all.records[0]
        self.assertEqual(r_all["scope"], "all")
        self.assertAlmostEqual(r_all["top10_hold_ratio"], 55.0, places=4)
        self.assertAlmostEqual(r_all["top10_float_ratio"], 20.0, places=4)
        self.assertAlmostEqual(r_all["top10_hold_shares"], 55000000.0, places=2)
        self.assertIsNone(r_all["top10_float_ratio_change"])

        with self.assertRaises(ValueError):
            tushare.fetch_top10_holders({"trade_date": "2026-11-26", "scope": "invalid"}, "tok")

    def test_holder_trade_strict_ann_date_window_signed_sum_and_missing(self) -> None:
        cols = [
            "ts_code", "ann_date", "holder_name", "holder_type", "in_de",
            "change_vol", "change_ratio", "after_share", "after_ratio", "avg_price", "total_share",
        ]
        seen_fields: list[str] = []
        seen_ranges: list[tuple[str, str]] = []

        def fake_http(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            self.assertEqual(req["api_name"], "stk_holdertrade")
            self.assertLessEqual(req["params"]["limit"], 3000)
            seen_fields.append(req["fields"])
            seen_ranges.append((req["params"]["start_date"], req["params"]["end_date"]))
            return (
                _ts_response(
                    cols,
                    [
                        # 301378.SZ: 1 笔增持 + 2 笔减持；另有 1 笔窗口外与 1 笔当日公告均须拦截
                        ["301378.SZ", "20260910", "大股东A", "C", "IN", 500000, 1.25, 10000000, 10.0, 20.0, 10000000],
                        ["301378.SZ", "20261020", "机构专用", "C", "DE", 800000, 2.00, 9200000, 9.2, 22.0, 9200000],
                        ["301378.SZ", "20261115", "高管B", "G", "DE", 200000, 0.50, 1000000, 1.0, None, 1000000],
                        ["301378.SZ", "20260827", "超90天旧记录", "C", "IN", 999999, 9.99, 1, 1, 1, 1],
                        ["301378.SZ", "20261126", "当日未来公告", "C", "IN", 999999, 9.99, 1, 1, 1, 1],
                        # 000001.SZ: 含 change_ratio=None -> net_trade_ratio_pct 必须为 None，禁止静默填 0
                        ["000001.SZ", "20261101", "股东C", "C", "IN", 100000, 0.2, 1000000, 1.0, 10.0, 1000000],
                        ["000001.SZ", "20261110", "股东D", "C", "DE", 50000, None, 950000, 0.9, 10.0, 950000],
                    ],
                ),
                datetime.now(SHANGHAI),
            )

        res = tushare.fetch_holder_trade({"trade_date": "2026-11-26"}, "tok", http=fake_http)
        self.assertEqual(res.status, "ok")
        # 2026-11-26 回看 90 日窗口：[2026-08-28, 2026-11-25]
        self.assertEqual(seen_ranges[0][0], "20260828")
        self.assertEqual(seen_ranges[-1][1], "20261125")
        self.assertNotIn("begin_date", seen_fields[0])
        self.assertNotIn("close_date", seen_fields[0])
        self.assertEqual(res.units["net_trade_shares"], "shares")
        self.assertEqual(res.units["net_trade_ratio_pct"], "%")

        by_sym = {r["symbol"]: r for r in res.records}
        r1 = by_sym["301378.SZ"]
        # +500,000 - 800,000 - 200,000 = -500,000 shares (×1)
        # +1.25 - 2.00 - 0.50 = -1.25%
        self.assertAlmostEqual(r1["net_trade_shares"], -500000.0, places=2)
        self.assertAlmostEqual(r1["net_trade_ratio_pct"], -1.25, places=4)
        self.assertEqual(r1["increase_count"], 1)
        self.assertEqual(r1["decrease_count"], 2)
        self.assertEqual(r1["event_count"], 3)
        self.assertEqual(r1["latest_ann_date"], "2026-11-15")
        self.assertEqual(r1["ann_date"], "2026-11-15")

        r2 = by_sym["000001.SZ"]
        self.assertAlmostEqual(r2["net_trade_shares"], 50000.0, places=2)
        self.assertIsNone(r2["net_trade_ratio_pct"])

    def test_equity_pledge_lag_guard_wan_to_shares_and_no_pledge_detail(self) -> None:
        # 源码红线：tushare.py 严禁调用 pledge_detail
        tushare_src = Path(tushare.__file__).read_text(encoding="utf-8")
        self.assertNotIn('"pledge_detail"', tushare_src)
        self.assertNotIn("'pledge_detail'", tushare_src)

        cols = [
            "ts_code", "end_date", "pledge_count", "unrest_pledge",
            "rest_pledge", "total_share", "pledge_ratio",
        ]

        # 2026-11-24（周二）：2026-11-20（周五）+ 4 = 2026-11-24，不满足 < trade_date，必须拦掉并回落到 2026-11-13
        seen_end_dates_tue: list[str] = []

        def fake_http_tue(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            self.assertEqual(req["api_name"], "pledge_stat")
            self.assertLessEqual(req["params"]["limit"], 3000)
            ed = req["params"].get("end_date")
            seen_end_dates_tue.append(ed)
            if ed == "20261113":
                # 刻意混入一条未生效的 20261120 记录验证本地滞后护栏也会二次拦截
                return (
                    _ts_response(
                        cols,
                        [
                            ["000001.SZ", "20261113", 12, 120.5, 30.25, 10000.0, 1.5075],
                            ["000002.SZ", "20261120", 8, 500.0, 0.0, 10000.0, 5.0],
                        ],
                    ),
                    datetime.now(SHANGHAI),
                )
            return _ts_response(cols, []), datetime.now(SHANGHAI)

        res_tue = tushare.fetch_equity_pledge({"trade_date": "2026-11-24"}, "tok", http=fake_http_tue)
        self.assertEqual(res_tue.status, "ok")
        self.assertEqual(seen_end_dates_tue, ["20261113"])
        self.assertEqual(len(res_tue.records), 1)
        r_tue = res_tue.records[0]
        self.assertEqual(r_tue["symbol"], "000001.SZ")
        self.assertEqual(r_tue["end_date"], "2026-11-13")
        self.assertEqual(r_tue["effective_date"], "2026-11-18")
        # 万股 × 10,000 -> 股
        self.assertAlmostEqual(r_tue["unrest_pledge"], 1205000.0, places=2)
        self.assertAlmostEqual(r_tue["rest_pledge"], 302500.0, places=2)
        self.assertAlmostEqual(r_tue["total_share"], 100000000.0, places=2)
        self.assertAlmostEqual(r_tue["pledge_ratio"], 1.5075, places=4)
        self.assertEqual(r_tue["pledge_count"], 12)
        self.assertEqual(res_tue.units["unrest_pledge"], "shares")
        self.assertEqual(res_tue.units["pledge_ratio"], "%")
        self.assertEqual(res_tue.units["pledge_count"], "count")

        # 2026-11-25（周三）：2026-11-20 + 4 = 2026-11-24 < 2026-11-25，正式生效（effective_date=2026-11-25）
        seen_end_dates_wed: list[str] = []

        def fake_http_wed(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            ed = req["params"].get("end_date")
            seen_end_dates_wed.append(ed)
            if ed == "20261120":
                return (
                    _ts_response(cols, [["000002.SZ", "20261120", 8, 500.0, 100.0, 10000.0, 6.0]]),
                    datetime.now(SHANGHAI),
                )
            return _ts_response(cols, []), datetime.now(SHANGHAI)

        res_wed = tushare.fetch_equity_pledge({"trade_date": "2026-11-25"}, "tok", http=fake_http_wed)
        self.assertEqual(res_wed.status, "ok")
        self.assertEqual(seen_end_dates_wed, ["20261120"])
        self.assertEqual(res_wed.records[0]["effective_date"], "2026-11-25")
        self.assertAlmostEqual(res_wed.records[0]["unrest_pledge"], 5000000.0, places=2)

        # by_symbol 必须先锚定全市场最新已生效周报日，绝不返回已全部解押的陈旧历史记录（如 2024-04-30）
        def stale_by_symbol_http(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            p = req["params"]
            if "ts_code" not in p:
                # 全市场 limit=1 锚定探测：20261120 有效
                self.assertEqual(p.get("limit"), 1)
                if p.get("end_date") == "20261120":
                    return _ts_response(["ts_code", "end_date"], [["000001.SZ", "20261120"]]), datetime.now(SHANGHAI)
                return _ts_response(["ts_code", "end_date"], []), datetime.now(SHANGHAI)
            # 000002.SZ 在 20261120 无质押（即使曾有 20240430 旧记录，按 end_date=20261120 查询返回空）
            self.assertEqual(p.get("end_date"), "20261120")
            if p.get("ts_code") == "000001.SZ":
                return (
                    _ts_response(cols, [["000001.SZ", "20261120", 4, 80.0, 20.0, 5000.0, 2.0]]),
                    datetime.now(SHANGHAI),
                )
            return _ts_response(cols, []), datetime.now(SHANGHAI)

        res_zero_sym = tushare.fetch_equity_pledge(
            {"trade_date": "2026-11-26", "symbol": "000002.SZ"},
            "tok",
            http=stale_by_symbol_http,
        )
        self.assertEqual(res_zero_sym.records, [])
        self.assertEqual(res_zero_sym.status, "error")
        self.assertTrue(any(g.code == "NO_DATA" and "2026-11-20" in g.message for g in res_zero_sym.gaps))

        res_active_sym = tushare.fetch_equity_pledge(
            {"trade_date": "2026-11-26", "symbol": "000001.SZ"},
            "tok",
            http=stale_by_symbol_http,
        )
        self.assertEqual(res_active_sym.status, "ok")
        self.assertEqual(res_active_sym.records[0]["end_date"], "2026-11-20")
        self.assertAlmostEqual(res_active_sym.records[0]["pledge_ratio"], 2.0, places=4)

    def test_share_float_pit_window_dedup_reannouncement_and_units(self) -> None:
        cols = ["ts_code", "ann_date", "float_date", "float_share", "float_ratio", "holder_name", "share_type"]
        seen_ranges: list[tuple[str, str]] = []

        def fake_http(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            self.assertEqual(req["api_name"], "share_float")
            self.assertLessEqual(req["params"]["limit"], 6000)
            seen_ranges.append((req["params"]["start_date"], req["params"]["end_date"]))
            return (
                _ts_response(
                    cols,
                    [
                        # 301568.SZ 同一批解禁：首发日(20231127)与解禁前公告(20261125)重发相同 2 位股东 -> 必须去重不翻倍！
                        ["301568.SZ", "20231127", "20261130", 8000000, 30.0, "控股股东甲", "首发原始股"],
                        ["301568.SZ", "20231127", "20261130", 4345678, 19.0983, "股东乙", "首发原始股"],
                        ["301568.SZ", "20261125", "20261130", 8000000, 30.0, "控股股东甲", "首发原始股"],
                        ["301568.SZ", "20261125", "20261130", 4345678, 19.0983, "股东乙", "首发原始股"],
                        # 同一解禁日但不同 share_type 的另一批次 -> 应正常保留并累加
                        ["301568.SZ", "20261120", "20270224", 2654322, 1.5, "机构丙", "定向增发机构配售股份"],
                        # 同日公告 -> PIT 拦截
                        ["301568.SZ", "20261126", "20261215", 90000000, 45.0, "未来公告", "限售"],
                        # 已过期解禁（< trade_date）与超 90 日窗口解禁（> 2027-02-24）均须拦截
                        ["301568.SZ", "20250601", "20261125", 5000000, 2.5, "昨日已解禁", "限售"],
                        ["301568.SZ", "20250601", "20270225", 5000000, 2.5, "第91天", "限售"],
                        # 688001.SH: float_ratio 缺失 -> upcoming_float_ratio_pct 必须为 None
                        ["688001.SH", "20260101", "20261201", 1000000, None, "股东丙", "限售"],
                    ],
                ),
                datetime.now(SHANGHAI),
            )

        res = tushare.fetch_share_float({"trade_date": "2026-11-26"}, "tok", http=fake_http)
        self.assertEqual(res.status, "ok")
        # 2026-11-26 + 90 天 = 2027-02-24，多片连续覆盖无缺口
        self.assertGreater(len(seen_ranges), 1)
        self.assertEqual(seen_ranges[0][0], "20261126")
        self.assertEqual(seen_ranges[-1][1], "20270224")
        self.assertEqual(res.units["upcoming_float_shares"], "shares")
        self.assertEqual(res.units["upcoming_float_ratio_pct"], "%")

        by_sym = {r["symbol"]: r for r in res.records}
        r1 = by_sym["301568.SZ"]
        # 去重后：8,000,000 + 4,345,678 + 2,654,322 = 15,000,000 股（绝不翻倍也不乘 10000！）
        # 占比：30.0 + 19.0983 + 1.5 = 50.5983%（绝不是 99.6966%！）
        self.assertAlmostEqual(r1["upcoming_float_shares"], 15000000.0, places=2)
        self.assertAlmostEqual(r1["upcoming_float_ratio_pct"], 50.5983, places=4)
        self.assertEqual(r1["next_float_date"], "2026-11-30")
        self.assertEqual(r1["unlock_event_count"], 3)
        self.assertEqual(r1["latest_ann_date"], "2026-11-25")
        self.assertEqual(r1["ann_date"], "2026-11-25")

        r2 = by_sym["688001.SH"]
        self.assertAlmostEqual(r2["upcoming_float_shares"], 1000000.0, places=2)
        self.assertIsNone(r2["upcoming_float_ratio_pct"])

    def test_date_chunk_adaptive_bisection_avoids_large_offset_drop(self) -> None:
        # 模拟单日数据在粗分片下触及 page_size 上限触发自动二分，确保全部请求 offset=0 且零漏行
        cols = ["ts_code", "ann_date", "end_date", "holder_num"]
        all_rows = [
            ["000001.SZ", "20261110", "20261031", 450000],
            ["000002.SZ", "20261111", "20261031", 320000],
            ["000001.SZ", "20261114", "20261110", 405000],
            ["000002.SZ", "20261115", "20261110", 300000],
        ]
        seen_offsets: list[int] = []
        seen_spans: list[tuple[str, str]] = []

        def bisect_http(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            p = req["params"]
            seen_offsets.append(p["offset"])
            seen_spans.append((p["start_date"], p["end_date"]))
            matched = [r for r in all_rows if p["start_date"] <= r[1] <= p["end_date"]]
            limit = p["limit"]
            page = matched[p["offset"] : p["offset"] + limit]
            has_more = (p["offset"] + len(page)) < len(matched)
            return _ts_response(cols, page, has_more=has_more), datetime.now(SHANGHAI)

        with (
            patch.object(tushare, "_SHAREHOLDER_COUNT_PAGE_SIZE", 2),
            patch.object(tushare, "_SHAREHOLDER_COUNT_CHUNK_DAYS", 10),
        ):
            res = tushare.fetch_shareholder_count(
                {"trade_date": "2026-11-20", "lookback_days": 10},
                "tok",
                http=bisect_http,
            )

        self.assertEqual(res.status, "ok")
        self.assertEqual(seen_offsets, [0] * len(seen_offsets))  # 全程零大 offset 翻页
        self.assertGreater(len(seen_spans), 1)  # 已触发自动二分
        by_sym = {r["symbol"]: r for r in res.records}
        self.assertEqual(by_sym["000001.SZ"]["holder_num"], 405000)
        self.assertEqual(by_sym["000001.SZ"]["prev_holder_num"], 450000)
        self.assertAlmostEqual(by_sym["000001.SZ"]["holder_num_change_pct"], -10.0, places=4)
        self.assertEqual(by_sym["000002.SZ"]["holder_num"], 300000)
        self.assertEqual(by_sym["000002.SZ"]["prev_holder_num"], 320000)

    def test_pagination_truncation_and_by_symbol_across_shareholder_datasets(self) -> None:
        # 1. top10_holders 分页截断
        t10_cols = [
            "ts_code", "ann_date", "end_date", "holder_name",
            "hold_amount", "hold_ratio", "hold_float_ratio", "hold_change", "holder_type",
        ]
        t10_more = _ts_response(
            t10_cols,
            [["600519.SH", "20261028", "20260930", "股东甲", 1000, 1.0, 1.0, 0, "机构"]],
            has_more=True,
        )
        with patch.object(tushare, "_MAX_PAGES", 2):
            res_t10 = tushare.fetch_top10_holders(
                {"trade_date": "2026-11-26", "symbol": "600519.SH"},
                "tok",
                http=lambda u, **kw: (t10_more, datetime.now(SHANGHAI)),
            )
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res_t10.gaps))

        # 2. holder_trade 分页截断 + by_symbol
        ht_cols = [
            "ts_code", "ann_date", "holder_name", "holder_type", "in_de",
            "change_vol", "change_ratio", "after_share", "after_ratio", "avg_price", "total_share",
        ]
        ht_more = _ts_response(
            ht_cols,
            [["301378.SZ", "20261110", "大股东", "C", "IN", 10000, 0.1, 100000, 1.0, 10.0, 100000]],
            has_more=True,
        )
        with patch.object(tushare, "_MAX_PAGES", 2):
            res_ht = tushare.fetch_holder_trade(
                {"trade_date": "2026-11-26", "symbol": "301378.SZ", "window_days": 30},
                "tok",
                http=lambda u, **kw: (ht_more, datetime.now(SHANGHAI)),
            )
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res_ht.gaps))
        self.assertEqual(res_ht.records[0]["window_days"], 30)

        # 3. equity_pledge 节假日周五无数据时自动回退至前一工作日/上周五 + by_symbol 分页截断
        ep_cols = [
            "ts_code", "end_date", "pledge_count", "unrest_pledge",
            "rest_pledge", "total_share", "pledge_ratio",
        ]
        tried_dates: list[str] = []

        def holiday_http(url: str, **kw):
            req = json.loads(kw["body"].decode("utf-8"))
            ed = req["params"].get("end_date")
            tried_dates.append(ed)
            if ed == "20261119":  # 周五 11-20 节假日无数据，周四 11-19 有数据
                return _ts_response(ep_cols, [["000001.SZ", "20261119", 3, 50.0, 10.0, 1000.0, 6.0]]), datetime.now(SHANGHAI)
            return _ts_response(ep_cols, []), datetime.now(SHANGHAI)

        res_hol = tushare.fetch_equity_pledge({"trade_date": "2026-11-26"}, "tok", http=holiday_http)
        self.assertEqual(res_hol.status, "ok")
        self.assertEqual(tried_dates, ["20261120", "20261119"])
        self.assertEqual(res_hol.records[0]["end_date"], "2026-11-19")
        self.assertEqual(res_hol.records[0]["effective_date"], "2026-11-24")

        ep_more = _ts_response(ep_cols, [["000001.SZ", "20261120", 3, 50.0, 10.0, 1000.0, 6.0]], has_more=True)
        with patch.object(tushare, "_MAX_PAGES", 2):
            res_ep_trunc = tushare.fetch_equity_pledge(
                {"trade_date": "2026-11-26", "symbol": "000001.SZ"},
                "tok",
                http=lambda u, **kw: (ep_more, datetime.now(SHANGHAI)),
            )
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res_ep_trunc.gaps))

        # 4. share_float 分页截断 + by_symbol
        sf_cols = ["ts_code", "ann_date", "float_date", "float_share", "float_ratio", "holder_name", "share_type"]
        sf_more = _ts_response(
            sf_cols,
            [["301568.SZ", "20261001", "20261210", 500000, 1.0, "股东", "限售"]],
            has_more=True,
        )
        with patch.object(tushare, "_MAX_PAGES", 2):
            res_sf = tushare.fetch_share_float(
                {"trade_date": "2026-11-26", "symbol": "301568.SZ", "window_days": 60},
                "tok",
                http=lambda u, **kw: (sf_more, datetime.now(SHANGHAI)),
            )
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res_sf.gaps))
        self.assertEqual(res_sf.records[0]["window_days"], 60)


class ShareholderRouterCacheTests(unittest.TestCase):
    def test_router_daily_cache_scope_isolation_truncation_skip_and_doctor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp), creds={"TUSHARE_TOKEN": "tk"})

            # 1. 默认 by_date 写入 <private>/data/cache/<dataset>/<trade_date>.json 并命中缓存
            sc_rec = {
                "symbol": "600519.SH",
                "trade_date": "2026-11-26",
                "end_date": "2026-09-30",
                "ann_date": "2026-10-28",
                "holder_num": 90000,
                "prev_end_date": "2026-06-30",
                "prev_holder_num": 100000,
                "holder_num_change_pct": -10.0,
            }
            sc_res = DataResult(
                dataset="shareholder_count",
                source="tushare",
                endpoint="stk_holdernumber",
                requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                records=[sc_rec],
            )
            with patch("data.tushare.fetch_shareholder_count", return_value=sc_res) as mock_sc:
                first = fetch("shareholder_count", settings, trade_date="2026-11-26")
                second = fetch("shareholder_count", settings, trade_date="2026-11-26")

            mock_sc.assert_called_once()
            self.assertEqual(first.records, [sc_rec])
            self.assertEqual(second.records, [sc_rec])
            cache_file = settings.path("data") / "cache" / "shareholder_count" / "2026-11-26.json"
            self.assertTrue(cache_file.is_file())
            self.assertTrue(any("缓存" in n for n in second.notes))

            # 2. top10_holders scope="float" 与 scope="all" 缓存物理隔离不串台
            t10_float = DataResult(
                dataset="top10_holders",
                source="tushare",
                endpoint="top10_floatholders",
                requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                records=[{"symbol": "600519.SH", "trade_date": "2026-11-26", "scope": "float", "top10_float_ratio": 75.0}],
            )
            t10_all = DataResult(
                dataset="top10_holders",
                source="tushare",
                endpoint="top10_holders",
                requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                records=[{"symbol": "600519.SH", "trade_date": "2026-11-26", "scope": "all", "top10_float_ratio": 70.0}],
            )
            with patch(
                "data.tushare.fetch_top10_holders",
                side_effect=lambda p, _c: t10_all if p.get("scope") == "all" else t10_float,
            ) as mock_t10:
                rf = fetch("top10_holders", settings, trade_date="2026-11-26")
                ra = fetch("top10_holders", settings, trade_date="2026-11-26", scope="all")
                rf2 = fetch("top10_holders", settings, trade_date="2026-11-26", scope="float")
                ra2 = fetch("top10_holders", settings, trade_date="2026-11-26", scope="all")
            self.assertEqual(mock_t10.call_count, 2)
            self.assertEqual(rf2.records[0]["top10_float_ratio"], 75.0)
            self.assertEqual(ra2.records[0]["top10_float_ratio"], 70.0)
            self.assertEqual(rf.records[0]["scope"], "float")
            self.assertEqual(ra.records[0]["scope"], "all")

            # 3. POSSIBLY_TRUNCATED 结果绝不落盘缓存
            trunc_ht = DataResult(
                dataset="holder_trade",
                source="tushare",
                endpoint="stk_holdertrade",
                requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                records=[{"symbol": "000001.SZ", "trade_date": "2026-11-26", "net_trade_ratio_pct": -0.5}],
                gaps=[Gap(code="POSSIBLY_TRUNCATED", message="truncated", source="tushare")],
            )
            with patch("data.tushare.fetch_holder_trade", return_value=trunc_ht) as mock_ht:
                fetch("holder_trade", settings, trade_date="2026-11-26")
                fetch("holder_trade", settings, trade_date="2026-11-26")
            self.assertEqual(mock_ht.call_count, 2)
            self.assertFalse((settings.path("data") / "cache" / "holder_trade" / "2026-11-26.json").exists())

            # 4. doctor 能力矩阵完整包含 5 个新数据集
            doc = doctor(settings, probe=False)
            by_id = {row["id"]: row for row in doc["datasets"]}
            for ds in ("shareholder_count", "top10_holders", "holder_trade", "equity_pledge", "share_float"):
                self.assertIn(ds, DATASETS)
                self.assertIn(ds, by_id)
                self.assertTrue(by_id[ds]["usable"])
                self.assertEqual(by_id[ds]["effective"], "tushare")


class ShareholderFactorsAndContextTests(unittest.TestCase):
    def test_five_public_factors_hand_calc_pit_blocking_and_zero_event_rules(self) -> None:
        as_of = "2026-11-26"
        now_dt = datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)
        universe = ["600519.SH", "000001.SZ", "301568.SZ"]

        def ok_fetcher(dataset: str, settings, **kw):
            if dataset == "shareholder_count":
                return DataResult(
                    dataset=dataset,
                    source="tushare",
                    endpoint="stk_holdernumber",
                    requested_at=now_dt,
                    records=[
                        {
                            "symbol": "600519.SH",
                            "trade_date": as_of,
                            "end_date": "2026-09-30",
                            "prev_end_date": "2026-06-30",
                            "ann_date": "2026-10-28",
                            "holder_num": 90000,
                            "prev_holder_num": 100000,
                            "holder_num_change_pct": -10.0,
                        },
                        {
                            # 当日公告须被 FactorEngine PIT 拦截
                            "symbol": "000001.SZ",
                            "trade_date": as_of,
                            "end_date": "2026-11-20",
                            "ann_date": as_of,
                            "holder_num": 50000,
                            "prev_holder_num": 60000,
                            "holder_num_change_pct": -16.6667,
                        },
                        {
                            # holder_num=None 须返回 None + missing_reason
                            "symbol": "301568.SZ",
                            "trade_date": as_of,
                            "end_date": "2026-09-30",
                            "ann_date": "2026-10-25",
                            "holder_num": None,
                            "prev_holder_num": 20000,
                            "holder_num_change_pct": None,
                        },
                    ],
                )
            if dataset == "top10_holders":
                return DataResult(
                    dataset=dataset,
                    source="tushare",
                    endpoint="top10_floatholders",
                    requested_at=now_dt,
                    records=[
                        {
                            "symbol": "600519.SH",
                            "trade_date": as_of,
                            "scope": "float",
                            "end_date": "2026-09-30",
                            "ann_date": "2026-10-28",
                            "top10_float_ratio": 74.5,
                            "top10_hold_ratio": 74.5,
                            "top10_float_ratio_change": 1.2,
                            "top10_hold_shares": 935000000.0,
                            "holder_record_count": 10,
                        },
                        {
                            "symbol": "000001.SZ",
                            "trade_date": as_of,
                            "scope": "float",
                            "end_date": "2026-09-30",
                            "ann_date": as_of,  # 当日公告须拦截
                            "top10_float_ratio": 60.0,
                        },
                    ],
                )
            if dataset == "holder_trade":
                return DataResult(
                    dataset=dataset,
                    source="tushare",
                    endpoint="stk_holdertrade",
                    requested_at=now_dt,
                    records=[
                        {
                            "symbol": "301568.SZ",
                            "trade_date": as_of,
                            "window_days": 90,
                            "ann_date": "2026-11-10",
                            "latest_ann_date": "2026-11-10",
                            "net_trade_shares": -500000.0,
                            "net_trade_ratio_pct": -1.25,
                            "increase_count": 1,
                            "decrease_count": 2,
                            "event_count": 3,
                        },
                        {
                            # 当日公告须拦截，且绝不能伪装成 0.0 无事件！
                            "symbol": "000001.SZ",
                            "trade_date": as_of,
                            "window_days": 90,
                            "ann_date": as_of,
                            "latest_ann_date": as_of,
                            "net_trade_shares": -9000000.0,
                            "net_trade_ratio_pct": -3.5,
                            "increase_count": 0,
                            "decrease_count": 1,
                            "event_count": 1,
                        },
                    ],
                )
            if dataset == "equity_pledge":
                return DataResult(
                    dataset=dataset,
                    source="tushare",
                    endpoint="pledge_stat",
                    requested_at=now_dt,
                    records=[
                        {
                            "symbol": "301568.SZ",
                            "trade_date": as_of,
                            "end_date": "2026-11-20",
                            "effective_date": "2026-11-25",
                            "pledge_count": 5,
                            "unrest_pledge": 2000000.0,
                            "rest_pledge": 0.0,
                            "total_share": 100000000.0,
                            "pledge_ratio": 2.0,
                        },
                        {
                            # effective_date 晚于 as_of -> 须拦截，且绝不能伪装成 0.0 零质押！
                            "symbol": "000001.SZ",
                            "trade_date": as_of,
                            "end_date": "2026-11-22",
                            "effective_date": "2026-11-27",
                            "pledge_count": 20,
                            "pledge_ratio": 45.0,
                        },
                    ],
                )
            if dataset == "share_float":
                return DataResult(
                    dataset=dataset,
                    source="tushare",
                    endpoint="share_float",
                    requested_at=now_dt,
                    records=[
                        {
                            "symbol": "301568.SZ",
                            "trade_date": as_of,
                            "window_days": 90,
                            "ann_date": "2026-11-20",
                            "latest_ann_date": "2026-11-20",
                            "next_float_date": "2026-12-10",
                            "upcoming_float_shares": 15000000.0,
                            "upcoming_float_ratio_pct": 8.0,
                            "unlock_event_count": 2,
                        },
                        {
                            # 当日公告须拦截，绝不能伪装成 0.0 无解禁！
                            "symbol": "000001.SZ",
                            "trade_date": as_of,
                            "window_days": 90,
                            "ann_date": as_of,
                            "latest_ann_date": as_of,
                            "next_float_date": "2026-12-01",
                            "upcoming_float_shares": 50000000.0,
                            "upcoming_float_ratio_pct": 25.0,
                            "unlock_event_count": 1,
                        },
                    ],
                )
            raise AssertionError(f"unexpected {dataset}")

        res = compute_factors(
            [
                "holder_num_change_pct",
                "top10_float_ratio",
                "holder_net_trade_ratio_90d",
                "equity_pledge_ratio",
                "upcoming_float_unlock_ratio_90d",
            ],
            universe,
            as_of,
            fetcher=ok_fetcher,
        )

        # 1. 正常手算值
        self.assertAlmostEqual(res.values["holder_num_change_pct"]["600519.SH"].value, -10.0, places=6)
        self.assertAlmostEqual(res.values["top10_float_ratio"]["600519.SH"].value, 74.5, places=6)
        self.assertAlmostEqual(res.values["holder_net_trade_ratio_90d"]["301568.SZ"].value, -1.25, places=6)
        self.assertAlmostEqual(res.values["equity_pledge_ratio"]["301568.SZ"].value, 2.0, places=6)
        self.assertAlmostEqual(res.values["upcoming_float_unlock_ratio_90d"]["301568.SZ"].value, 8.0, places=6)

        # 2. 全市场截面 status=="ok" 且无截断时，未上榜在市股 600519.SH 返回 0.0 并带明确 details
        ht_zero = res.values["holder_net_trade_ratio_90d"]["600519.SH"]
        self.assertEqual(ht_zero.value, 0.0)
        self.assertEqual(ht_zero.details["event_count"], 0)

        ep_zero = res.values["equity_pledge_ratio"]["600519.SH"]
        self.assertEqual(ep_zero.value, 0.0)
        self.assertIs(ep_zero.details["unreported_as_zero_pledge"], True)

        sf_zero = res.values["upcoming_float_unlock_ratio_90d"]["600519.SH"]
        self.assertEqual(sf_zero.value, 0.0)
        self.assertEqual(sf_zero.details["unlock_event_count"], 0)

        # 3. 未来公告/未生效记录一律被 PIT 拦截为 None + missing_reason（绝不泄露也绝不填 0.0）
        for fid in (
            "holder_num_change_pct",
            "top10_float_ratio",
            "holder_net_trade_ratio_90d",
            "equity_pledge_ratio",
            "upcoming_float_unlock_ratio_90d",
        ):
            fv = res.values[fid]["000001.SZ"]
            self.assertIsNone(fv.value, msg=f"{fid} should block PIT leak for 000001.SZ")
            self.assertTrue(bool(fv.missing_reason))

        # 4. holder_num=None 必须返回 None + missing_reason
        self.assertIsNone(res.values["holder_num_change_pct"]["301568.SZ"].value)
        self.assertIn("为空", res.values["holder_num_change_pct"]["301568.SZ"].missing_reason or "")

    def test_zero_event_factors_return_none_on_error_or_truncation(self) -> None:
        as_of = "2026-11-26"
        now_dt = datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)

        # 情况 A：上游报错空记录 (status="error") -> 一律返回 None，绝不填 0.0
        def err_fetcher(dataset: str, settings, **kw):
            return DataResult(
                dataset=dataset,
                source=None,
                endpoint=None,
                requested_at=now_dt,
                records=[],
                gaps=[Gap(code="SOURCE_UNAVAILABLE", message="upstream down", source="tushare")],
            )

        res_err = compute_factors(
            ["holder_net_trade_ratio_90d", "equity_pledge_ratio", "upcoming_float_unlock_ratio_90d"],
            ["600519.SH"],
            as_of,
            fetcher=err_fetcher,
        )
        for fid in ("holder_net_trade_ratio_90d", "equity_pledge_ratio", "upcoming_float_unlock_ratio_90d"):
            fv = res_err.values[fid]["600519.SH"]
            self.assertIsNone(fv.value, msg=f"{fid} must be None on error")
            self.assertTrue(bool(fv.missing_reason))

        # 情况 B：分页截断 (POSSIBLY_TRUNCATED -> status="partial") -> 5 个股东因子均应显式返回 None，绝不填 0.0 或返回残缺聚合
        def trunc_fetcher(dataset: str, settings, **kw):
            if dataset == "shareholder_count":
                rec = {
                    "symbol": "301568.SZ", "trade_date": as_of, "end_date": "2026-09-30",
                    "ann_date": "2026-10-28", "holder_num": 90000, "prev_holder_num": 100000,
                    "holder_num_change_pct": -10.0,
                }
            elif dataset == "top10_holders":
                rec = {
                    "symbol": "301568.SZ", "trade_date": as_of, "scope": "float",
                    "end_date": "2026-09-30", "ann_date": "2026-10-28", "top10_float_ratio": 55.0,
                }
            elif dataset == "holder_trade":
                rec = {
                    "symbol": "301568.SZ", "trade_date": as_of, "ann_date": "2026-11-10",
                    "latest_ann_date": "2026-11-10", "net_trade_ratio_pct": -1.0, "event_count": 1,
                }
            elif dataset == "equity_pledge":
                rec = {
                    "symbol": "301568.SZ", "trade_date": as_of, "end_date": "2026-11-20",
                    "effective_date": "2026-11-25", "pledge_ratio": 5.0,
                }
            else:
                rec = {
                    "symbol": "301568.SZ", "trade_date": as_of, "ann_date": "2026-11-10",
                    "latest_ann_date": "2026-11-10", "upcoming_float_ratio_pct": 4.0, "unlock_event_count": 1,
                }
            return DataResult(
                dataset=dataset,
                source="tushare",
                endpoint="mock",
                requested_at=now_dt,
                records=[rec],
                gaps=[Gap(code="POSSIBLY_TRUNCATED", message="hit page cap", source="tushare")],
            )

        res_trunc = compute_factors(
            [
                "holder_num_change_pct",
                "top10_float_ratio",
                "holder_net_trade_ratio_90d",
                "equity_pledge_ratio",
                "upcoming_float_unlock_ratio_90d",
            ],
            ["600519.SH", "301568.SZ"],
            as_of,
            fetcher=trunc_fetcher,
        )
        for fid in ("holder_net_trade_ratio_90d", "equity_pledge_ratio", "upcoming_float_unlock_ratio_90d"):
            fv_unlisted = res_trunc.values[fid]["600519.SH"]
            self.assertIsNone(fv_unlisted.value, msg=f"{fid} must not return 0.0 when truncated")
            self.assertIn("截断", fv_unlisted.missing_reason or "")
        # 多期/聚合类截断时，即使命中标的也应标记 None（无法确认修订或聚合完整）
        for fid in (
            "holder_num_change_pct",
            "top10_float_ratio",
            "holder_net_trade_ratio_90d",
            "upcoming_float_unlock_ratio_90d",
        ):
            fv_hit = res_trunc.values[fid]["301568.SZ"]
            self.assertIsNone(fv_hit.value, msg=f"{fid} must be None on POSSIBLY_TRUNCATED")
            self.assertIn("截断", fv_hit.missing_reason or "")

    def test_strategy_context_post_close_and_exit_pit_readonly(self) -> None:
        as_of = "2026-11-26"
        now_dt = datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)
        seen_fetches: list[str] = []
        observed: dict[str, dict] = {}

        def screen(ctx, params):
            sc = ctx.shareholder_count("600519.SH")
            if sc is not None:
                sc["holder_num"] = -999  # 校验只读副本隔离
            observed["draft"] = {
                "sc_ok": ctx.shareholder_count("600519.SH"),
                "sc_leak": ctx.shareholder_count("000001.SZ"),
                "t10_ok": ctx.top10_holders("600519.SH"),
                "ht_ok": ctx.holder_trade("600519.SH"),
                "ep_ok": ctx.equity_pledge("600519.SH"),
                "ep_leak": ctx.equity_pledge("000001.SZ"),
                "sf_ok": ctx.share_float("600519.SH"),
                "sf_leak": ctx.share_float("000001.SZ"),
                "f_ep": ctx.factor("equity_pledge_ratio", "600519.SH"),
            }
            return PlanResult(
                strategy_id="test_sh_strat",
                strategy_name="测试股东策略",
                strategy_version="1.0.0",
                strategy_sha256=None,
                stage="draft",
                as_of_date=ctx.as_of_date,
                generated_at=now_dt,
                params=dict(params),
                universe_count=2,
                candidates=[],
                rejected_summary=[],
                data_sources=ctx.data_sources(),
            )

        def check_exit(ctx, positions, params):
            observed["exit"] = {
                "ep_ok": ctx.equity_pledge("600519.SH"),
                "ep_leak": ctx.equity_pledge("000001.SZ"),
                "sf_ok": ctx.share_float("600519.SH"),
                "ht_ok": ctx.holder_trade("600519.SH"),
            }
            return [
                ExitAdvice(
                    symbol=p.symbol,
                    name=p.name,
                    action="hold",
                    reason="测试通过",
                    current_price=10.0,
                    return_pct=0.0,
                    checks=(),
                )
                for p in positions
            ]

        spec = validate_strategy(
            {
                "id": "test_sh_strat",
                "name": "测试股东策略",
                "version": "1.0.0",
                "visibility": "public",
                "schedule": {"draft": "post_close", "confirm": "none"},
                "factors": ("equity_pledge_ratio",),
                "datasets": (
                    "shareholder_count",
                    "top10_holders",
                    "holder_trade",
                    "equity_pledge",
                    "share_float",
                ),
                "exit_datasets": (
                    "holder_trade",
                    "equity_pledge",
                    "share_float",
                ),
                "uses_ai_evidence": False,
                "params": {},
                "description": "test shareholder context",
            },
            screen_post_close=screen,
            check_exit=check_exit,
        )
        sreg = StrategyRegistry()
        sreg.register(spec)

        def fake_fetcher(dataset: str, settings, **kw):
            seen_fetches.append(dataset)
            payloads = {
                "shareholder_count": [
                    {"symbol": "600519.SH", "trade_date": as_of, "ann_date": "2026-10-28", "holder_num": 90000},
                    {"symbol": "000001.SZ", "trade_date": as_of, "ann_date": as_of, "holder_num": 12345},
                ],
                "top10_holders": [
                    {"symbol": "600519.SH", "trade_date": as_of, "ann_date": "2026-10-28", "top10_float_ratio": 75.0},
                ],
                "holder_trade": [
                    {"symbol": "600519.SH", "trade_date": as_of, "ann_date": "2026-11-10", "latest_ann_date": "2026-11-10", "net_trade_ratio_pct": 0.5},
                ],
                "equity_pledge": [
                    {"symbol": "600519.SH", "trade_date": as_of, "end_date": "2026-11-20", "effective_date": "2026-11-25", "pledge_ratio": 1.2},
                    {"symbol": "000001.SZ", "trade_date": as_of, "end_date": "2026-11-22", "effective_date": "2026-11-27", "pledge_ratio": 30.0},
                ],
                "share_float": [
                    {"symbol": "600519.SH", "trade_date": as_of, "ann_date": "2026-11-01", "latest_ann_date": "2026-11-01", "upcoming_float_ratio_pct": 0.8},
                    {"symbol": "000001.SZ", "trade_date": as_of, "ann_date": as_of, "latest_ann_date": as_of, "upcoming_float_ratio_pct": 20.0},
                ],
            }
            return DataResult(
                dataset=dataset,
                source="tushare",
                endpoint="mock",
                requested_at=now_dt,
                records=payloads[dataset],
            )

        plan = run_post_close(
            "test_sh_strat",
            as_of,
            universe=["600519.SH", "000001.SZ"],
            strategy_registry=sreg,
            factor_registry=discover_factors(),
            fetcher=fake_fetcher,
        )
        self.assertEqual(plan.stage, "draft")
        # equity_pledge 被因子引擎拉取后在 run_post_close 复用，不应重复请求
        self.assertEqual(seen_fetches.count("equity_pledge"), 1)
        self.assertEqual(observed["draft"]["sc_ok"]["holder_num"], 90000)
        self.assertIsNone(observed["draft"]["sc_leak"])
        self.assertEqual(observed["draft"]["t10_ok"]["top10_float_ratio"], 75.0)
        self.assertEqual(observed["draft"]["ht_ok"]["net_trade_ratio_pct"], 0.5)
        self.assertEqual(observed["draft"]["ep_ok"]["pledge_ratio"], 1.2)
        self.assertIsNone(observed["draft"]["ep_leak"])
        self.assertEqual(observed["draft"]["sf_ok"]["upcoming_float_ratio_pct"], 0.8)
        self.assertIsNone(observed["draft"]["sf_leak"])
        self.assertAlmostEqual(observed["draft"]["f_ep"].value, 1.2, places=6)

        # check_exit 仅按显式 exit_datasets 按需预拉并具备只读 PIT 过滤
        seen_fetches.clear()
        advices = run_check_exit(
            "test_sh_strat",
            [
                PositionInput(symbol="600519.SH", entry_date="2026-11-20", entry_price=1500.0, shares=100),
                PositionInput(symbol="000001.SZ", entry_date="2026-11-20", entry_price=12.0, shares=100),
            ],
            as_of,
            strategy_registry=sreg,
            fetcher=fake_fetcher,
        )
        self.assertEqual(len(advices), 2)
        self.assertEqual(set(seen_fetches), {"holder_trade", "equity_pledge", "share_float"})
        self.assertEqual(observed["exit"]["ep_ok"]["pledge_ratio"], 1.2)
        self.assertIsNone(observed["exit"]["ep_leak"])
        self.assertEqual(observed["exit"]["sf_ok"]["upcoming_float_ratio_pct"], 0.8)
        self.assertEqual(observed["exit"]["ht_ok"]["net_trade_ratio_pct"], 0.5)

    def test_html_labels_and_zero_polars_import_isolation(self) -> None:
        for ds in ("shareholder_count", "top10_holders", "holder_trade", "equity_pledge", "share_float"):
            self.assertIn(ds, DATASET_LABELS)
        for fid in (
            "holder_num_change_pct",
            "top10_float_ratio",
            "holder_net_trade_ratio_90d",
            "equity_pledge_ratio",
            "upcoming_float_unlock_ratio_90d",
            "effective_date",
            "upcoming_float_shares",
        ):
            self.assertIn(fid, FIELD_LABELS)

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, data, factors, strategies, report, entry; "
                "assert 'polars' not in sys.modules, 'polars unexpectedly imported'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
