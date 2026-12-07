"""东方财富数据中心适配器离线单元测试（全 mock data.http.fetch，不联网）。"""

from __future__ import annotations

from datetime import datetime
import json
import subprocess
import sys
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from core.market import SHANGHAI
from core.models import DataResult
from data import eastmoney
import data.fields as data_fields
from data.http import SourceError

_FIXED_RECEIVED = datetime(2026, 12, 1, 15, 30, tzinfo=SHANGHAI)

_CONTRACT_UNITS: dict[str, str] = {
    "reason": "text",
    "billboard_buy_amount": "CNY",
    "billboard_sell_amount": "CNY",
    "billboard_net_amount": "CNY",
    "billboard_amount": "CNY",
    "billboard_net_ratio_pct": "%",
    "billboard_amount_ratio_pct": "%",
    "seat_count": "count",
    "inst_seat_count": "count",
    "inst_buy_amount": "CNY",
    "inst_sell_amount": "CNY",
    "inst_net_amount": "CNY",
    "seats": "records",
    "financing_balance": "CNY",
    "financing_buy": "CNY",
    "financing_repay": "CNY",
    "financing_net_buy": "CNY",
    "short_balance": "CNY",
    "short_volume": "shares",
    "short_sell_volume": "shares",
    "short_repay_volume": "shares",
    "margin_total_balance": "CNY",
    "financing_mv_ratio_pct": "%",
    "disclosure_era": "text",
    "sh_net_buy": "CNY",
    "sz_net_buy": "CNY",
    "total_net_buy": "CNY",
    "sh_buy_amount": "CNY",
    "sh_sell_amount": "CNY",
    "sz_buy_amount": "CNY",
    "sz_sell_amount": "CNY",
    "sh_turnover": "CNY",
    "sz_turnover": "CNY",
    "total_turnover": "CNY",
    "deal_price": "CNY/share",
    "premium_pct": "%",
    "buyer_seat": "text",
    "seller_seat": "text",
}

_CONTRACT_DATASETS: dict[str, dict] = {
    "dragon_tiger": {
        "label": "龙虎榜与营业部席位",
        "fields": tuple(sorted(eastmoney.PROVIDES["dragon_tiger"]["fields"])),
        "shapes": ("by_date", "by_symbol"),
    },
    "margin_trading": {
        "label": "融资融券明细",
        "fields": tuple(sorted(eastmoney.PROVIDES["margin_trading"]["fields"])),
        "shapes": ("by_date", "by_symbol"),
    },
    "northbound_flow": {
        "label": "北向资金",
        "fields": tuple(sorted(eastmoney.PROVIDES["northbound_flow"]["fields"])),
        "shapes": ("range", "by_date"),
    },
    "southbound_flow": {
        "label": "港股通南向资金",
        "fields": tuple(sorted(eastmoney.PROVIDES["southbound_flow"]["fields"])),
        "shapes": ("range", "by_date"),
        "unit_overrides": {
            "sh_net_buy": "HKD",
            "sz_net_buy": "HKD",
            "total_net_buy": "HKD",
            "sh_buy_amount": "HKD",
            "sh_sell_amount": "HKD",
            "sz_buy_amount": "HKD",
            "sz_sell_amount": "HKD",
            "sh_turnover": "HKD",
            "sz_turnover": "HKD",
            "total_turnover": "HKD",
        },
    },
    "block_trades": {
        "label": "大宗交易",
        "fields": tuple(sorted(eastmoney.PROVIDES["block_trades"]["fields"])),
        "shapes": ("by_date", "by_symbol"),
    },
}

_ADDED_UNITS: list[str] = []
_ADDED_DATASETS: list[str] = []


def setUpModule() -> None:
    # Share worktree isolation: if data/fields.py is not yet merged, register frozen contract entries temporarily.
    for key, unit in _CONTRACT_UNITS.items():
        if key not in data_fields.UNITS:
            data_fields.UNITS[key] = unit
            _ADDED_UNITS.append(key)
    for key, spec in _CONTRACT_DATASETS.items():
        if key not in data_fields.DATASETS:
            data_fields.DATASETS[key] = spec
            _ADDED_DATASETS.append(key)


def tearDownModule() -> None:
    for key in _ADDED_UNITS:
        data_fields.UNITS.pop(key, None)
    for key in _ADDED_DATASETS:
        data_fields.DATASETS.pop(key, None)


def _em_ok(rows: list[dict], *, pages: int | None = 1, count: int | None = None) -> bytes:
    result: dict = {"data": rows}
    if pages is not None:
        result["pages"] = pages
    if count is not None:
        result["count"] = count
    return json.dumps({"success": True, "code": 0, "message": "ok", "result": result}).encode("utf-8")


def _em_err(code: int | None, message: str) -> bytes:
    return json.dumps(
        {"success": False, "code": code, "message": message, "result": None}
    ).encode("utf-8")


def _query_params(url: str) -> dict[str, str]:
    parsed = urlsplit(url)
    return {k: vals[0] for k, vals in parse_qs(parsed.query).items()}


class EastmoneyAdapterTests(unittest.TestCase):
    def test_contract_and_pure_stdlib_isolation(self) -> None:
        self.assertEqual(eastmoney.NAME, "eastmoney")
        self.assertIsNone(eastmoney.CREDENTIAL)
        self.assertEqual(
            set(eastmoney.PROVIDES),
            {
                "dragon_tiger",
                "margin_trading",
                "northbound_flow",
                "southbound_flow",
                "block_trades",
            },
        )
        for dataset in eastmoney.PROVIDES:
            self.assertTrue(callable(getattr(eastmoney, f"fetch_{dataset}", None)))

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, data.eastmoney; "
                    "bad = [m for m in ('requests','pandas','polars','numpy','httpx','aiohttp','urllib3') if m in sys.modules]; "
                    "assert not bad, f'unexpected third-party imports: {bad}'"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)

    def test_datacenter_9201_empty_vs_9501_rejection_and_pagination(self) -> None:
        # 1) code=9201 & "返回数据为空" -> valid empty NO_DATA (does not raise)
        with patch("data.http.fetch", return_value=(_em_err(9201, "返回数据为空"), _FIXED_RECEIVED)) as mock_fetch:
            res_empty = eastmoney.fetch_block_trades({"trade_date": "2026-11-28"})
        mock_fetch.assert_called_once()
        req_url = mock_fetch.call_args.args[0]
        self.assertTrue(req_url.startswith("https://datacenter-web.eastmoney.com/"))
        self.assertNotIn("push2", req_url)
        self.assertEqual(res_empty.status, "error")
        self.assertEqual(res_empty.records, [])
        self.assertEqual([g.code for g in res_empty.gaps], ["NO_DATA"])

        # 2) code=None & "返回数据为空" -> valid empty NO_DATA
        with patch("data.http.fetch", return_value=(_em_err(None, "返回数据为空"), _FIXED_RECEIVED)):
            res_empty_none = eastmoney.fetch_dragon_tiger({"trade_date": "2026-11-28"})
        self.assertEqual(res_empty_none.status, "error")
        self.assertEqual([g.code for g in res_empty_none.gaps], ["NO_DATA"])

        # 3) code=9501 rejection (even if message says 返回数据为空!) -> SourceError("SOURCE_RESPONSE")
        for code, msg in [(9501, "报表配置不存在"), (9501, "返回数据为空"), (9999, "非法请求")]:
            with self.subTest(code=code, msg=msg):
                with patch("data.http.fetch", return_value=(_em_err(code, msg), _FIXED_RECEIVED)):
                    with self.assertRaises(SourceError) as ctx:
                        eastmoney.fetch_margin_trading({"trade_date": "2026-11-28"})
                self.assertEqual(ctx.exception.code, "SOURCE_RESPONSE")

        # 4) Pagination stops cleanly on exact max_pages == total_pages, flags POSSIBLY_TRUNCATED when more remain
        def fake_trunc_fetch(url: str, **kwargs):
            q = _query_params(url)
            page = int(q["pageNumber"])
            rows = [
                {
                    "TRADE_DATE": "2026-11-30 00:00:00",
                    "SECUCODE": f"600{page:03d}.SH",
                    "SECURITY_CODE": f"600{page:03d}",
                    "SECURITY_NAME_ABBR": "测试",
                    "DEAL_PRICE": 10.0,
                    "CLOSE_PRICE": 10.0,
                    "PREMIUM_RATIO": 0.0,
                    "DEAL_VOLUME": 100000,
                    "DEAL_AMT": 1000000,
                    "BUYER_NAME": "A",
                    "SELLER_NAME": "B",
                }
            ]
            return _em_ok(rows, pages=35), _FIXED_RECEIVED

        with (
            patch.object(eastmoney, "_MAX_PAGES", 2),
            patch("data.http.fetch", side_effect=fake_trunc_fetch),
        ):
            res_trunc = eastmoney.fetch_block_trades({"trade_date": "2026-11-30"})
        self.assertEqual(len(res_trunc.records), 2)
        self.assertEqual(res_trunc.status, "partial")
        self.assertIn("POSSIBLY_TRUNCATED", [g.code for g in res_trunc.gaps])

        # Exact max_pages == total_pages must NOT flag POSSIBLY_TRUNCATED
        def fake_exact_fetch(url: str, **kwargs):
            q = _query_params(url)
            page = int(q["pageNumber"])
            rows = [
                {
                    "TRADE_DATE": "2026-11-30 00:00:00",
                    "SECUCODE": f"600{page:03d}.SH",
                    "SECURITY_CODE": f"600{page:03d}",
                    "SECURITY_NAME_ABBR": "测试",
                    "DEAL_PRICE": 10.0,
                    "CLOSE_PRICE": 10.0,
                    "PREMIUM_RATIO": 0.0,
                    "DEAL_VOLUME": 100000,
                    "DEAL_AMT": 1000000,
                    "BUYER_NAME": "A",
                    "SELLER_NAME": "B",
                }
            ]
            return _em_ok(rows, pages=2), _FIXED_RECEIVED

        with (
            patch.object(eastmoney, "_MAX_PAGES", 2),
            patch("data.http.fetch", side_effect=fake_exact_fetch),
        ):
            res_exact = eastmoney.fetch_block_trades({"trade_date": "2026-11-30"})
        self.assertEqual(len(res_exact.records), 2)
        self.assertEqual(res_exact.status, "ok")
        self.assertEqual(res_exact.gaps, [])

    def test_dragon_tiger_by_date_and_by_symbol_with_seat_dedup(self) -> None:
        appear_rows = [
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "300843.SZ",
                "SECURITY_CODE": "300843",
                "SECURITY_NAME_ABBR": "胜蓝股份",
                "EXPLANATION": "连续三个交易日内，涨幅偏离值累计达到30%的证券",
                "CLOSE_PRICE": 109.87,
                "CHANGE_RATE": 19.9978,
                "TURNOVERRATE": 8.4255,
                "ACCUM_AMOUNT": 2689525722,
                "BILLBOARD_BUY_AMT": 736905902.87,
                "BILLBOARD_SELL_AMT": 500807363.31,
                "BILLBOARD_NET_AMT": 236098539.56,
                "BILLBOARD_DEAL_AMT": 1237713266.18,
                "DEAL_NET_RATIO": 8.778445,
                "DEAL_AMOUNT_RATIO": 46.019759,
                "FREE_MARKET_CAP": 18541419815.61,
                "TRADE_ID": 100454302,
            },
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "900925.SH",
                "SECURITY_CODE": "900925",
                "SECURITY_NAME_ABBR": "机电B股",
                "EXPLANATION": "涨幅偏离",
                "CLOSE_PRICE": 1.0,
                "CHANGE_RATE": 10.0,
                "TURNOVERRATE": 1.0,
                "ACCUM_AMOUNT": 1000,
                "BILLBOARD_BUY_AMT": 100,
                "BILLBOARD_SELL_AMT": 50,
                "BILLBOARD_NET_AMT": 50,
                "BILLBOARD_DEAL_AMT": 150,
                "DEAL_NET_RATIO": 5.0,
                "DEAL_AMOUNT_RATIO": 15.0,
                "FREE_MARKET_CAP": 10000,
                "TRADE_ID": 999,
            },
        ]

        # 1) by_date (default include_seats=False) -> only appearance query, seat fields None, no FIELD_NOT_PROVIDED gaps
        with patch("data.http.fetch", return_value=(_em_ok(appear_rows), _FIXED_RECEIVED)) as mock_fetch:
            res_date = eastmoney.fetch_dragon_tiger({"trade_date": "2026-11-30"})
        mock_fetch.assert_called_once()
        self.assertEqual(res_date.status, "ok")
        self.assertEqual(len(res_date.records), 1)
        rec_d = res_date.records[0]
        self.assertEqual(rec_d["symbol"], "300843.SZ")
        self.assertEqual(rec_d["billboard_buy_amount"], 736905902.87)
        self.assertEqual(rec_d["billboard_net_ratio_pct"], 8.778445)
        self.assertIsNone(rec_d["seats"])
        self.assertIsNone(rec_d["seat_count"])
        self.assertIsNone(rec_d["inst_seat_count"])
        self.assertIsNone(rec_d["inst_buy_amount"])
        self.assertEqual(res_date.gaps, [])
        self.assertTrue(any("过滤非 A 股代码 1 条" in n for n in res_date.notes))
        self.assertEqual(res_date.units["billboard_buy_amount"], "CNY")
        self.assertEqual(res_date.units["billboard_net_ratio_pct"], "%")

        # 2) by_symbol (default include_seats=True) with dual-listed 机构专用 + 深股通专用 + multi-reason TRADE_IDs
        multi_appear = [
            appear_rows[0],
            {
                **appear_rows[0],
                "EXPLANATION": "日换手率达到20%",
                "TRADE_ID": 100454999,
            },
        ]
        buy_seats = [
            # Intentionally unsorted by BUY to verify Python-side ranking 1..N
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "300843.SZ",
                "SECURITY_CODE": "300843",
                "OPERATEDEPT_NAME": "机构专用",
                "EXPLANATION": appear_rows[0]["EXPLANATION"],
                "BUY": 70000000.0,
                "SELL": 40000000.0,
                "NET": 30000000.0,
                "TOTAL_BUYRIO": 0.025,
                "TOTAL_SELLRIO": 0.015,
                "TRADE_ID": "100454302",
            },
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "300843.SZ",
                "SECURITY_CODE": "300843",
                "OPERATEDEPT_NAME": "深股通专用",
                "EXPLANATION": appear_rows[0]["EXPLANATION"],
                "BUY": 400000000.0,
                "SELL": 260000000.0,
                "NET": 140000000.0,
                "TOTAL_BUYRIO": 0.15,
                "TOTAL_SELLRIO": 0.095,
                "TRADE_ID": "100454302",
            },
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "300843.SZ",
                "SECURITY_CODE": "300843",
                "OPERATEDEPT_NAME": "中信北京总部",
                "EXPLANATION": "日换手率达到20%",
                "BUY": 50000000.0,
                "SELL": None,
                "NET": 50000000.0,
                "TOTAL_BUYRIO": 0.02,
                "TOTAL_SELLRIO": None,
                "TRADE_ID": "100454999",
            },
        ]
        sell_seats = [
            # Exact duplicate of buy-side 机构专用 (same seat, buy, sell, net) + pure sell 机构专用
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "300843.SZ",
                "SECURITY_CODE": "300843",
                "OPERATEDEPT_NAME": "机构专用",
                "EXPLANATION": appear_rows[0]["EXPLANATION"],
                "BUY": 70000000.0,
                "SELL": 40000000.0,
                "NET": 30000000.0,
                "TOTAL_BUYRIO": 0.025,
                "TOTAL_SELLRIO": 0.015,
                "TRADE_ID": "100454302",
            },
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "300843.SZ",
                "SECURITY_CODE": "300843",
                "OPERATEDEPT_NAME": "机构专用",
                "EXPLANATION": appear_rows[0]["EXPLANATION"],
                "BUY": 0.0,
                "SELL": 50000000.0,
                "NET": -50000000.0,
                "TOTAL_BUYRIO": 0.0,
                "TOTAL_SELLRIO": 0.018,
                "TRADE_ID": "100454302",
            },
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "300843.SZ",
                "SECURITY_CODE": "300843",
                "OPERATEDEPT_NAME": "深股通专用",
                "EXPLANATION": appear_rows[0]["EXPLANATION"],
                "BUY": 400000000.0,
                "SELL": 260000000.0,
                "NET": 140000000.0,
                "TOTAL_BUYRIO": 0.15,
                "TOTAL_SELLRIO": 0.095,
                "TRADE_ID": "100454302",
            },
        ]

        def fake_dt_http(url: str, **kwargs):
            q = _query_params(url)
            rep = q["reportName"]
            if rep == "RPT_DAILYBILLBOARD_DETAILS":
                return _em_ok(multi_appear), _FIXED_RECEIVED
            if rep == "RPT_BILLBOARD_DAILYDETAILSBUY":
                return _em_ok(buy_seats), _FIXED_RECEIVED
            if rep == "RPT_BILLBOARD_DAILYDETAILSSELL":
                return _em_ok(sell_seats), _FIXED_RECEIVED
            raise AssertionError(f"unexpected report: {rep}")

        with patch("data.http.fetch", side_effect=fake_dt_http):
            res_sym = eastmoney.fetch_dragon_tiger({"trade_date": "2026-11-30", "symbol": "300843.SZ"})

        self.assertEqual(res_sym.status, "ok")
        self.assertEqual(len(res_sym.records), 2)

        r_inst = res_sym.records[0]
        # 2 buy + 3 sell rows kept in seats, ordered buy 1..2 then sell 1..3
        self.assertEqual(
            [(s["side"], s["rank"], s["seat_name"], s["is_institution"]) for s in r_inst["seats"]],
            [
                ("buy", 1, "深股通专用", False),
                ("buy", 2, "机构专用", True),
                ("sell", 1, "深股通专用", False),
                ("sell", 2, "机构专用", True),
                ("sell", 3, "机构专用", True),
            ],
        )
        self.assertAlmostEqual(r_inst["seats"][1]["buy_ratio_pct"], 2.5)
        self.assertAlmostEqual(r_inst["seats"][1]["sell_ratio_pct"], 1.5)
        # Deduplicated: 深股通专用 + 2 distinct 机构专用 = 3 unique seats, 2 unique inst seats
        self.assertEqual(r_inst["seat_count"], 3)
        self.assertEqual(r_inst["inst_seat_count"], 2)
        self.assertEqual(r_inst["inst_buy_amount"], 70000000.0)
        self.assertEqual(r_inst["inst_sell_amount"], 90000000.0)
        self.assertEqual(r_inst["inst_net_amount"], -20000000.0)

        # Second reason has 1 non-institution seat -> inst_seat_count=0 and 0.0 (observed zero, not None)
        r_no_inst = res_sym.records[1]
        self.assertEqual(r_no_inst["seat_count"], 1)
        self.assertEqual(r_no_inst["inst_seat_count"], 0)
        self.assertEqual(r_no_inst["inst_buy_amount"], 0.0)
        self.assertEqual(r_no_inst["inst_sell_amount"], 0.0)
        self.assertEqual(r_no_inst["inst_net_amount"], 0.0)
        self.assertIsNone(r_no_inst["seats"][0]["sell_amount"])

        # 3) Seat fetch error degrades gracefully with partial status + inst_*=None
        def fake_dt_seat_fail(url: str, **kwargs):
            q = _query_params(url)
            if q["reportName"] == "RPT_DAILYBILLBOARD_DETAILS":
                return _em_ok([appear_rows[0]]), _FIXED_RECEIVED
            raise SourceError("TIMEOUT", "seat timeout")

        with patch("data.http.fetch", side_effect=fake_dt_seat_fail):
            res_partial = eastmoney.fetch_dragon_tiger({"trade_date": "2026-11-30", "symbol": "300843.SZ"})
        self.assertEqual(res_partial.status, "partial")
        self.assertEqual(res_partial.gaps[0].code, "TIMEOUT")
        self.assertIsNone(res_partial.records[0]["seats"])
        self.assertIsNone(res_partial.records[0]["inst_seat_count"])

        # 4) Seat empty returns seats=[], seat_count=None, inst_*=None + NO_DATA gap
        def fake_dt_seat_empty(url: str, **kwargs):
            q = _query_params(url)
            if q["reportName"] == "RPT_DAILYBILLBOARD_DETAILS":
                return _em_ok([appear_rows[0]]), _FIXED_RECEIVED
            return _em_err(9201, "返回数据为空"), _FIXED_RECEIVED

        with patch("data.http.fetch", side_effect=fake_dt_seat_empty):
            res_no_seats = eastmoney.fetch_dragon_tiger({"trade_date": "2026-11-30", "symbol": "300843.SZ"})
        self.assertEqual(res_no_seats.status, "partial")
        self.assertEqual(res_no_seats.records[0]["seats"], [])
        self.assertIsNone(res_no_seats.records[0]["seat_count"])
        self.assertIsNone(res_no_seats.records[0]["inst_seat_count"])
        self.assertIsNone(res_no_seats.records[0]["inst_buy_amount"])

        with self.assertRaises(ValueError):
            eastmoney.fetch_dragon_tiger({"trade_date": "2026-11-30", "start": "2026-11-01"})
        with self.assertRaises(ValueError):
            eastmoney.fetch_dragon_tiger({"trade_date": "2026-11-30", "include_seats": "yes"})

    def test_margin_trading_by_date_pagination_and_by_symbol(self) -> None:
        page1_rows = [
            {
                "DATE": "2026-11-27 00:00:00",
                "SCODE": "510300",
                "SECUCODE": "510300.SH",
                "SECNAME": "沪深300ETF",
                "RZYE": 1000,
            },
            {
                "DATE": "2026-11-27 00:00:00",
                "SCODE": "600519",
                "SECUCODE": "600519.SH",
                "SECNAME": "贵州茅台",
                "RZYE": 14116948443,
                "RZMRE": 371825580,
                "RZCHE": 488372853,
                "RZJME": -116547273,
                "RQYE": 339158126,
                "RQYL": 230350,
                "RQMCL": 4300,
                "RQCHL": 10900,
                "RZRQYE": 14456106569,
                "RZYEZB": 0.7669878,
            },
        ]
        page2_rows = [
            {
                "DATE": "2026-11-27 00:00:00",
                "SCODE": "000001",
                "SECUCODE": "000001.SZ",
                "SECNAME": "平安银行",
                "RZYE": 5000000000,
                "RZMRE": 120000000,
                "RZCHE": 100000000,
                "RZJME": None,
                "RQYE": None,
                "RQYL": 0,
                "RQMCL": None,
                "RQCHL": None,
                "RZRQYE": 5000000000,
                "RZYEZB": 2.15,
            }
        ]

        def fake_margin_date(url: str, **kwargs):
            q = _query_params(url)
            self.assertEqual(q["reportName"], "RPTA_WEB_RZRQ_GGMX")
            self.assertEqual(q["filter"], "(DATE='2026-11-27')")
            if q["pageNumber"] == "1":
                return _em_ok(page1_rows, pages=2), _FIXED_RECEIVED
            return _em_ok(page2_rows, pages=2), _FIXED_RECEIVED

        with patch("data.http.fetch", side_effect=fake_margin_date):
            res_date = eastmoney.fetch_margin_trading({"trade_date": "2026-11-27"})

        self.assertEqual(res_date.status, "ok")
        self.assertEqual([r["symbol"] for r in res_date.records], ["000001.SZ", "600519.SH"])
        self.assertTrue(any("过滤非 A 股代码 1 条" in n for n in res_date.notes))
        sz_row, sh_row = res_date.records
        self.assertEqual(sz_row["financing_net_buy"], 20000000.0)
        self.assertIsNone(sz_row["short_balance"])
        self.assertEqual(sh_row["short_volume"], 230350.0)
        self.assertEqual(sh_row["financing_mv_ratio_pct"], 0.7669878)
        self.assertEqual(res_date.units["financing_balance"], "CNY")
        self.assertEqual(res_date.units["short_volume"], "shares")
        self.assertEqual(res_date.units["financing_mv_ratio_pct"], "%")

        # by_symbol
        def fake_margin_sym(url: str, **kwargs):
            q = _query_params(url)
            self.assertEqual(q["filter"], '(SCODE="600519")(DATE>=\'2026-11-26\')(DATE<=\'2026-11-27\')')
            return _em_ok([page1_rows[1]], pages=1), _FIXED_RECEIVED

        with patch("data.http.fetch", side_effect=fake_margin_sym):
            res_sym = eastmoney.fetch_margin_trading(
                {"symbol": "600519.SH", "start": "2026-11-26", "end": "2026-11-27"}
            )
        self.assertEqual(res_sym.status, "ok")
        self.assertEqual(len(res_sym.records), 1)
        roundtrip = DataResult.from_dict(res_sym.to_dict())
        self.assertEqual(roundtrip.records, res_sym.records)

        with self.assertRaises(ValueError):
            eastmoney.fetch_margin_trading({"trade_date": "2026-11-27", "symbol": "600519.SH"})
        with self.assertRaises(ValueError):
            eastmoney.fetch_margin_trading({"symbol": "600519.SH", "start": "2026-11-28", "end": "2026-11-27"})

    def test_northbound_flow_2024_08_19_cutover_and_missing_channel(self) -> None:
        sh_rows = [
            {
                "MUTUAL_TYPE": "001",
                "TRADE_DATE": "2024-08-16 00:00:00",
                "NET_DEAL_AMT": -2568.22,
                "BUY_AMT": 22080.14,
                "SELL_AMT": 24648.36,
                "DEAL_AMT": 46728.5,
            },
            {
                "MUTUAL_TYPE": "001",
                "TRADE_DATE": "2024-08-19 00:00:00",
                # Deliberately inject rogue non-null net values post-cutover to prove hard cutover guard
                "NET_DEAL_AMT": 123.0,
                "BUY_AMT": 100.0,
                "SELL_AMT": 200.0,
                "DEAL_AMT": 46129.34,
            },
            {
                "MUTUAL_TYPE": "001",
                "TRADE_DATE": "2024-08-20 00:00:00",
                "NET_DEAL_AMT": None,
                "BUY_AMT": None,
                "SELL_AMT": None,
                "DEAL_AMT": 46749.56,
            },
        ]
        sz_rows = [
            {
                "MUTUAL_TYPE": "003",
                "TRADE_DATE": "2024-08-16 00:00:00",
                "NET_DEAL_AMT": -4206.77,
                "BUY_AMT": 20561.17,
                "SELL_AMT": 24767.94,
                "DEAL_AMT": 45329.11,
            },
            {
                "MUTUAL_TYPE": "003",
                "TRADE_DATE": "2024-08-19 00:00:00",
                "NET_DEAL_AMT": None,
                "BUY_AMT": None,
                "SELL_AMT": None,
                "DEAL_AMT": 41981.21,
            },
            # 2024-08-20 deliberately missing on SZ to verify no zero-fill on total_turnover
        ]

        def fake_nb_http(url: str, **kwargs):
            q = _query_params(url)
            if 'MUTUAL_TYPE="001"' in q["filter"]:
                return _em_ok(sh_rows, pages=1), _FIXED_RECEIVED
            return _em_ok(sz_rows, pages=1), _FIXED_RECEIVED

        with patch("data.http.fetch", side_effect=fake_nb_http):
            res = eastmoney.fetch_northbound_flow({"start": "2024-08-16", "end": "2024-08-20"})

        self.assertEqual(res.status, "partial")
        self.assertEqual([g.code for g in res.gaps], ["NO_DATA"])
        self.assertEqual(res.units["total_net_buy"], "CNY")
        self.assertEqual(res.units["total_turnover"], "CNY")
        self.assertEqual(len(res.records), 3)

        pre, cutover, partial_day = res.records
        self.assertEqual(pre["trade_date"], "2024-08-16")
        self.assertEqual(pre["disclosure_era"], "net_buy")
        self.assertEqual(pre["sh_net_buy"], -2568220000.0)
        self.assertEqual(pre["sz_net_buy"], -4206770000.0)
        self.assertEqual(pre["total_net_buy"], -6774990000.0)
        self.assertEqual(pre["sh_buy_amount"], 22080140000.0)
        self.assertEqual(pre["sh_sell_amount"], 24648360000.0)
        self.assertEqual(pre["total_turnover"], 92057610000.0)

        self.assertEqual(cutover["trade_date"], "2024-08-19")
        self.assertEqual(cutover["disclosure_era"], "turnover")
        for key in (
            "sh_net_buy",
            "sz_net_buy",
            "total_net_buy",
            "sh_buy_amount",
            "sh_sell_amount",
            "sz_buy_amount",
            "sz_sell_amount",
        ):
            self.assertIsNone(cutover[key])
        self.assertEqual(cutover["sh_turnover"], 46129340000.0)
        self.assertEqual(cutover["sz_turnover"], 41981210000.0)
        self.assertEqual(cutover["total_turnover"], 88110550000.0)

        # Missing SZ on 2024-08-20 keeps total_turnover=None rather than zero-filling SZ
        self.assertEqual(partial_day["sh_turnover"], 46749560000.0)
        self.assertIsNone(partial_day["sz_turnover"])
        self.assertIsNone(partial_day["total_turnover"])

    def test_southbound_flow_hkd_units_range_and_by_date(self) -> None:
        def fake_sb_http(url: str, **kwargs):
            q = _query_params(url)
            if 'MUTUAL_TYPE="002"' in q["filter"]:
                return (
                    _em_ok(
                        [
                            {
                                "MUTUAL_TYPE": "002",
                                "TRADE_DATE": "2026-11-30 00:00:00",
                                "NET_DEAL_AMT": 1827.54,
                                "BUY_AMT": 36891.14,
                                "SELL_AMT": 35063.60,
                                "DEAL_AMT": 71954.74,
                            }
                        ]
                    ),
                    _FIXED_RECEIVED,
                )
            return (
                _em_ok(
                    [
                        {
                            "MUTUAL_TYPE": "004",
                            "TRADE_DATE": "2026-11-30 00:00:00",
                            "NET_DEAL_AMT": 3468.89,
                            "BUY_AMT": 22404.06,
                            "SELL_AMT": 18935.17,
                            "DEAL_AMT": 41339.23,
                        }
                    ]
                ),
                _FIXED_RECEIVED,
            )

        with patch("data.http.fetch", side_effect=fake_sb_http):
            res = eastmoney.fetch_southbound_flow({"trade_date": "2026-11-30"})

        self.assertEqual(res.status, "ok")
        rec = res.records[0]
        self.assertEqual(rec["trade_date"], "2026-11-30")
        self.assertEqual(rec["sh_net_buy"], 1827540000.0)
        self.assertEqual(rec["sz_net_buy"], 3468890000.0)
        self.assertEqual(rec["total_net_buy"], 5296430000.0)
        self.assertEqual(rec["total_turnover"], 113293970000.0)
        for field in (
            "sh_net_buy",
            "sz_net_buy",
            "total_net_buy",
            "sh_buy_amount",
            "sh_sell_amount",
            "sz_buy_amount",
            "sz_sell_amount",
            "sh_turnover",
            "sz_turnover",
            "total_turnover",
        ):
            self.assertEqual(res.units[field], "HKD")

        with self.assertRaises(ValueError):
            eastmoney.fetch_southbound_flow({"trade_date": "2026-11-30", "start": "2026-11-01"})

    def test_block_trades_by_date_and_by_symbol(self) -> None:
        rows = [
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "123088.SZ",
                "SECURITY_CODE": "123088",
                "SECURITY_NAME_ABBR": "威唐转债",
                "DEAL_PRICE": 120.0,
                "CLOSE_PRICE": 120.0,
                "PREMIUM_RATIO": 0.0,
                "DEAL_VOLUME": 10000,
                "DEAL_AMT": 1200000,
                "BUYER_NAME": "A",
                "SELLER_NAME": "B",
            },
            {
                # Cross-exchange prefix collision: SH bond 009908.SH must NOT fall back to bare 009908 -> 009908.SZ
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "009908.SH",
                "SECURITY_CODE": "009908",
                "SECURITY_NAME_ABBR": "国债样本",
                "DEAL_PRICE": 100.0,
                "CLOSE_PRICE": 100.0,
                "PREMIUM_RATIO": 0.0,
                "DEAL_VOLUME": 10000,
                "DEAL_AMT": 1000000,
                "BUYER_NAME": "A",
                "SELLER_NAME": "B",
            },
            {
                "TRADE_DATE": "2026-11-30 00:00:00",
                "SECUCODE": "301328.SZ",
                "SECURITY_CODE": "301328",
                "SECURITY_NAME_ABBR": "维峰电子",
                "DEAL_PRICE": 35.0,
                "CLOSE_PRICE": 38.79,
                "PREMIUM_RATIO": -0.097705594225,
                "DEAL_VOLUME": 140000,
                "DEAL_AMT": 4900000,
                "BUYER_NAME": "招商证券南京",
                "SELLER_NAME": "-",
            },
        ]

        with patch("data.http.fetch", return_value=(_em_ok(rows), _FIXED_RECEIVED)):
            res_date = eastmoney.fetch_block_trades({"trade_date": "2026-11-30"})

        self.assertEqual(res_date.status, "ok")
        self.assertEqual(len(res_date.records), 1)
        self.assertTrue(any("过滤非 A 股代码 2 条" in n for n in res_date.notes))
        self.assertIsNone(eastmoney._parse_em_symbol({"SECUCODE": "000300.SH", "SECURITY_CODE": "000300"}, code_keys=("SECUCODE", "SECURITY_CODE")))
        self.assertEqual(eastmoney._parse_em_symbol({"SECUCODE": None, "SECURITY_CODE": "600519"}, code_keys=("SECUCODE", "SECURITY_CODE")), "600519.SH")
        rec = res_date.records[0]
        self.assertEqual(rec["symbol"], "301328.SZ")
        self.assertEqual(rec["deal_price"], 35.0)
        self.assertEqual(rec["close"], 38.79)
        self.assertAlmostEqual(rec["premium_pct"], -9.7705594225)
        self.assertEqual(rec["volume"], 140000.0)
        self.assertEqual(rec["amount"], 4900000.0)
        self.assertEqual(rec["buyer_seat"], "招商证券南京")
        self.assertIsNone(rec["seller_seat"])
        self.assertEqual(res_date.units["deal_price"], "CNY/share")
        self.assertEqual(res_date.units["premium_pct"], "%")
        self.assertEqual(res_date.units["volume"], "shares")
        self.assertEqual(res_date.units["amount"], "CNY")

        def fake_bt_sym(url: str, **kwargs):
            q = _query_params(url)
            self.assertEqual(
                q["filter"],
                '(SECURITY_CODE="301328")(TRADE_DATE>=\'2026-11-01\')(TRADE_DATE<=\'2026-11-30\')',
            )
            return _em_ok([rows[-1]]), _FIXED_RECEIVED

        with patch("data.http.fetch", side_effect=fake_bt_sym):
            res_sym = eastmoney.fetch_block_trades(
                {"symbol": "301328.SZ", "start": "2026-11-01", "end": "2026-11-30"}
            )
        self.assertEqual(res_sym.status, "ok")
        self.assertEqual(len(res_sym.records), 1)


if __name__ == "__main__":
    unittest.main()
