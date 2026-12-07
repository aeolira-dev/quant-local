"""BaoStock 适配器离线单元测试（全假 SDK/Socket，不联网，不强依赖 baostock/pandas）。"""

from __future__ import annotations

from datetime import datetime
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from core.market import SHANGHAI
from data import baostock as bs_adapter
from data.http import SourceError


class _FakeResultSet:
    """模拟 BaoStock ResultData 游标（支持多页 next() 与错误码模拟）。"""

    def __init__(
        self,
        fields: list[str],
        pages: list[list[list[str]]],
        *,
        error_code: str = "0",
        error_msg: str = "success",
        next_hook: callable | None = None,
    ) -> None:
        self.fields = list(fields)
        self._pages = [list(page) for page in pages]
        self.error_code = error_code
        self.error_msg = error_msg
        self._page_idx = 0
        self._row_idx = 0
        self._current_row: list[str] | None = None
        self._next_hook = next_hook

    def next(self) -> bool:
        if self.error_code != "0":
            return False
        if not self._pages:
            return False
        if self._row_idx < len(self._pages[self._page_idx]):
            self._current_row = self._pages[self._page_idx][self._row_idx]
            self._row_idx += 1
            return True
        if self._next_hook is not None:
            self._next_hook(self)
            if self.error_code != "0":
                return False
        if self._page_idx + 1 < len(self._pages):
            self._page_idx += 1
            self._row_idx = 0
            if self._row_idx < len(self._pages[self._page_idx]):
                self._current_row = self._pages[self._page_idx][self._row_idx]
                self._row_idx += 1
                return True
        return False

    def get_row_data(self) -> list[str]:
        assert self._current_row is not None
        return list(self._current_row)


def _make_fake_bs(
    *,
    k_handler=None,
    cal_handler=None,
    login_code: str = "0",
    login_msg: str = "success",
    with_internals: bool = False,
):
    calls: dict[str, list] = {"login": [], "logout": [], "k": [], "cal": []}
    context = SimpleNamespace(default_socket=None)
    cons = SimpleNamespace(
        BAOSTOCK_SERVER_IP="public-api.baostock.com",
        BAOSTOCK_VIP_SERVER_IP="vip-api.baostock.com",
        BAOSTOCK_SERVER_PORT=10030,
        MESSAGE_HEADER_LENGTH=21,
        MESSAGE_SPLIT="\1",
        COMPRESSED_MESSAGE_TYPE_TUPLE=("96", "99", "9B", "9D"),
    )

    class _FakeSocketUtil:
        def connect(self, api_key: str = "0") -> None:
            context.default_socket = object()

    def _default_send_msg(msg: str) -> str:
        return "ok"

    socketutil = SimpleNamespace(SocketUtil=_FakeSocketUtil, send_msg=_default_send_msg)

    def login():
        calls["login"].append(True)
        if with_internals:
            socketutil.SocketUtil().connect("0")
            context.user_id = "anonymous"
        return SimpleNamespace(error_code=login_code, error_msg=login_msg)

    def logout():
        calls["logout"].append(True)
        return SimpleNamespace(error_code="0", error_msg="success")

    def query_history_k_data_plus(
        code: str,
        fields: str,
        start_date: str | None = None,
        end_date: str | None = None,
        frequency: str = "d",
        adjustflag: str = "3",
    ):
        calls["k"].append(
            {
                "code": code,
                "fields": fields,
                "start_date": start_date,
                "end_date": end_date,
                "frequency": frequency,
                "adjustflag": adjustflag,
            }
        )
        if k_handler is None:
            return _FakeResultSet([], [])
        return k_handler(code, fields, start_date, end_date, frequency, adjustflag)

    def query_trade_dates(start_date: str | None = None, end_date: str | None = None):
        calls["cal"].append({"start_date": start_date, "end_date": end_date})
        if cal_handler is None:
            return _FakeResultSet(["calendar_date", "is_trading_day"], [])
        return cal_handler(start_date, end_date)

    bs = SimpleNamespace(
        login=login,
        logout=logout,
        query_history_k_data_plus=query_history_k_data_plus,
        query_trade_dates=query_trade_dates,
        calls=calls,
    )
    if with_internals:
        bs.util = SimpleNamespace(socketutil=socketutil)
        bs.common = SimpleNamespace(context=context, contants=cons)
    return bs


class _FakeSocket:
    """模拟 TCP Socket，用于验证超时、EOF 防死循环及 zlib 解压。"""

    def __init__(self, recv_chunks: list[bytes | BaseException]) -> None:
        self._chunks = list(recv_chunks)
        self.sent: list[bytes] = []
        self.timeouts: list[float | None] = []
        self.closed = False
        self.recv_calls = 0

    def gettimeout(self) -> float | None:
        return self.timeouts[-1] if self.timeouts else None

    def settimeout(self, value: float | None) -> None:
        self.timeouts.append(value)

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def recv(self, bufsize: int) -> bytes:
        del bufsize
        self.recv_calls += 1
        if not self._chunks:
            return b""
        nxt = self._chunks.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def close(self) -> None:
        self.closed = True


class BaoStockIsolationAndMissingTests(unittest.TestCase):
    def test_import_data_and_baostock_stay_pure_stdlib(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, data, data.baostock; "
                    "assert 'baostock' not in sys.modules, 'baostock leaked on import'; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked on import'; "
                    "assert 'numpy' not in sys.modules, 'numpy leaked on import'; "
                    "assert 'polars' not in sys.modules, 'polars leaked on import'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(bs_adapter.NAME, "baostock")
        self.assertIsNone(bs_adapter.CREDENTIAL)
        self.assertEqual(bs_adapter.PROVIDES["daily_bars"]["shapes"], ("by_symbol", "by_symbols"))
        self.assertEqual(bs_adapter.PROVIDES["trade_calendar"]["shapes"], ("range",))
        self.assertNotIn("adj_factor", bs_adapter.PROVIDES["daily_bars"]["fields"])

    def test_missing_baostock_returns_capability_unavailable_without_crashing(self) -> None:
        with patch.dict(sys.modules, {"baostock": None}):
            res_bars = bs_adapter.fetch_daily_bars(
                {"symbol": "600000.SH", "start": "2026-11-24", "end": "2026-11-26"}
            )
            res_cal = bs_adapter.fetch_trade_calendar(
                {"start": "2026-11-24", "end": "2026-11-26"}
            )

        self.assertEqual(res_bars.status, "error")
        self.assertEqual(res_bars.source, "baostock")
        self.assertEqual(res_bars.records, [])
        self.assertEqual([g.code for g in res_bars.gaps], ["CAPABILITY_UNAVAILABLE"])
        self.assertEqual(res_cal.status, "error")
        self.assertEqual(res_cal.records, [])
        self.assertEqual([g.code for g in res_cal.gaps], ["CAPABILITY_UNAVAILABLE"])

        def _missing_loader(_name: str):
            raise ModuleNotFoundError("No module named 'baostock'")

        res_dispatch = bs_adapter.fetch(
            "daily_bars",
            {"symbols": ["600000.SH"], "start": "2026-11-24", "end": "2026-11-26"},
            module_loader=_missing_loader,
        )
        self.assertEqual(res_dispatch.status, "error")
        self.assertEqual(res_dispatch.gaps[0].code, "CAPABILITY_UNAVAILABLE")

        with self.assertRaises(SourceError) as ctx_ds:
            bs_adapter.fetch("daily_metrics", {"trade_date": "2026-11-26"})
        self.assertEqual(ctx_ds.exception.code, "CAPABILITY_UNAVAILABLE")

        with self.assertRaises(SourceError) as ctx_by_date:
            bs_adapter.fetch_daily_bars({"trade_date": "2026-11-26"})
        self.assertEqual(ctx_by_date.exception.code, "CAPABILITY_UNAVAILABLE")

        with self.assertRaises(ValueError):
            bs_adapter.fetch_daily_bars(
                {"symbol": "600000.SH", "start": "2026-11-26", "end": "2026-11-24"}
            )
        with self.assertRaises(ValueError):
            bs_adapter.fetch_daily_bars(
                {"symbol": "600000.SH", "start": "2026-11-24", "end": "2026-11-26", "timeout": -1}
            )


class BaoStockNormalizationTests(unittest.TestCase):
    def test_daily_bars_by_symbol_units_exdiv_missing_and_intraday_exclusion(self) -> None:
        fields = [
            "date",
            "code",
            "open",
            "high",
            "low",
            "close",
            "preclose",
            "volume",
            "amount",
            "tradestatus",
            "pctChg",
        ]
        # 故意分两页返回，且含未收盘当日盘中 K 线及缺失字段
        page1 = [
            [
                "2026-11-25",
                "sh.600000",
                "10.7400",
                "10.7900",
                "10.5200",
                "10.6700",
                "10.6900",
                "71758061",
                "761740929.5100",
                "1",
                "-0.187100",
            ]
        ]
        page2 = [
            [
                "2026-11-26",
                "sh.600000",
                "10.6800",
                "10.7200",
                "10.5300",
                "10.7200",
                "0.0000",
                "52604103",
                "",
                "1",
                "",
            ],
            [
                "2026-11-27",
                "sh.600000",
                "10.7500",
                "10.8000",
                "10.7000",
                "10.7800",
                "10.7200",
                "10000000",
                "107500000.0000",
                "1",
                "0.559700",
            ],
        ]
        fake_bs = _make_fake_bs(
            k_handler=lambda *args: _FakeResultSet(fields, [page1, page2]),
        )

        with patch("data.baostock.now_shanghai", return_value=datetime(2026, 11, 27, 10, 30, tzinfo=SHANGHAI)):
            res = bs_adapter.fetch_daily_bars(
                {"symbol": "600000.SH", "start": "2026-11-25", "end": "2026-11-27"},
                module_loader=lambda _n: fake_bs,
            )

        self.assertEqual(len(fake_bs.calls["login"]), 1)
        self.assertEqual(len(fake_bs.calls["logout"]), 1)
        self.assertEqual(fake_bs.calls["k"][0]["code"], "sh.600000")
        self.assertEqual(fake_bs.calls["k"][0]["adjustflag"], "3")
        self.assertEqual(fake_bs.calls["k"][0]["frequency"], "d")

        self.assertEqual(res.status, "partial")
        self.assertEqual(res.units["volume"], "shares")
        self.assertEqual(res.units["amount"], "CNY")
        self.assertEqual(res.units["close"], "CNY/share")
        self.assertEqual(res.units["pct_change"], "%")
        self.assertEqual([r["trade_date"] for r in res.records], ["2026-11-25", "2026-11-26"])

        r0, r1 = res.records
        self.assertEqual(r0["volume"], 71758061.0)
        self.assertEqual(r0["amount"], 761740929.51)
        self.assertEqual(r0["prev_close"], 10.69)
        self.assertEqual(r0["pct_change"], -0.1871)
        self.assertIsNone(r0["adj_factor"])

        # 缺失字段或 <=0 的价格占位绝不填零
        self.assertIsNone(r1["prev_close"])
        self.assertIsNone(r1["amount"])
        self.assertIsNone(r1["pct_change"])
        self.assertIsNone(r1["adj_factor"])

        self.assertTrue(any(g.code == "FIELD_NOT_PROVIDED" and g.field == "adj_factor" for g in res.gaps))
        self.assertTrue(any("已排除当日盘中 K 线" in n for n in res.notes))

    def test_daily_bars_fallback_prev_close_and_pct_when_columns_omitted(self) -> None:
        fields = ["date", "open", "high", "low", "close", "volume", "amount"]
        rows = [
            ["2026-11-25", "10.00", "10.20", "9.90", "10.00", "100000", "1000000"],
            ["2026-11-26", "10.10", "10.60", "10.00", "10.50", "200000", "2060000"],
        ]
        fake_bs = _make_fake_bs(k_handler=lambda *args: _FakeResultSet(fields, [rows]))
        with patch("data.baostock.now_shanghai", return_value=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)):
            res = bs_adapter.fetch_daily_bars(
                {"symbol": "000001.SZ", "start": "2026-11-25", "end": "2026-11-26"},
                module_loader=lambda _n: fake_bs,
            )

        self.assertEqual(len(res.records), 2)
        self.assertIsNone(res.records[0]["prev_close"])
        self.assertIsNone(res.records[0]["pct_change"])
        self.assertEqual(res.records[1]["prev_close"], 10.0)
        self.assertEqual(res.records[1]["pct_change"], 5.0)

    def test_daily_bars_by_symbols_bj_and_suspended_zero_volume(self) -> None:
        fields = [
            "date",
            "code",
            "open",
            "high",
            "low",
            "close",
            "preclose",
            "volume",
            "amount",
            "tradestatus",
            "pctChg",
        ]

        def k_handler(code, *_args):
            if code == "sh.688981":
                return _FakeResultSet(
                    fields,
                    [
                        [
                            [
                                "2026-11-25",
                                "sh.688981",
                                "123.9200",
                                "125.7500",
                                "120.0000",
                                "122.0000",
                                "126.5100",
                                "58100170",
                                "7131056113.6600",
                                "1",
                                "-3.564900",
                            ],
                            # 停牌日：BaoStock 平铺前收盘 122.0，volume/amount/pctChg 为空且 tradestatus="0"
                            [
                                "2026-11-26",
                                "sh.688981",
                                "122.0000",
                                "122.0000",
                                "122.0000",
                                "122.0000",
                                "122.0000",
                                "",
                                "",
                                "0",
                                "",
                            ],
                        ]
                    ],
                )
            if code == "sz.000001":
                # 零成交量但未标注停牌，且成交额缺失、价格为 0 占位
                return _FakeResultSet(
                    fields,
                    [
                        [
                            ["2026-11-25", "sz.000001", "0", "0", "0", "0", "12.30", "0", "", "1", ""],
                        ]
                    ],
                )
            if code == "sh.601989":
                # 全期停牌
                return _FakeResultSet(
                    fields,
                    [
                        [
                            ["2026-11-25", "sh.601989", "5.10", "5.10", "5.10", "5.10", "5.10", "", "", "0", ""],
                        ]
                    ],
                )
            return _FakeResultSet(fields, [])

        fake_bs = _make_fake_bs(k_handler=k_handler)
        with patch("data.baostock.now_shanghai", return_value=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)):
            res = bs_adapter.fetch_daily_bars(
                {
                    "symbols": ["688981.SH", "000001.SZ", "601989.SH", "830799.BJ"],
                    "start": "2026-11-25",
                    "end": "2026-11-26",
                },
                module_loader=lambda _n: fake_bs,
            )

        # 单次登录会话拉取全部 SH/SZ，北交所代码不发往服务端
        self.assertEqual(len(fake_bs.calls["login"]), 1)
        self.assertEqual([c["code"] for c in fake_bs.calls["k"]], ["sh.688981", "sz.000001", "sh.601989"])

        by_sym_dates = [(r["symbol"], r["trade_date"]) for r in res.records]
        self.assertEqual(by_sym_dates, [("688981.SH", "2026-11-25"), ("000001.SZ", "2026-11-25")])

        star_bar, zero_vol_bar = res.records
        self.assertEqual(star_bar["volume"], 58100170.0)
        self.assertIsNone(zero_vol_bar["open"])
        self.assertIsNone(zero_vol_bar["close"])
        self.assertEqual(zero_vol_bar["prev_close"], 12.3)
        self.assertEqual(zero_vol_bar["volume"], 0.0)
        self.assertIsNone(zero_vol_bar["amount"])
        self.assertIsNone(zero_vol_bar["pct_change"])

        gap_pairs = {(g.code, g.symbol) for g in res.gaps}
        self.assertIn(("CAPABILITY_UNAVAILABLE", "830799.BJ"), gap_pairs)
        self.assertIn(("NO_DATA", "601989.SH"), gap_pairs)
        self.assertTrue(any("已过滤停牌日线记录 2 条" in n for n in res.notes))

        # 纯北交所代码直接返回 CAPABILITY_UNAVAILABLE，不触发 login
        fake_bs_bj = _make_fake_bs()
        res_bj = bs_adapter.fetch_daily_bars(
            {"symbol": "830799.BJ", "start": "2026-11-25", "end": "2026-11-26"},
            module_loader=lambda _n: fake_bs_bj,
        )
        self.assertEqual(res_bj.status, "error")
        self.assertEqual(res_bj.gaps[0].code, "CAPABILITY_UNAVAILABLE")
        self.assertEqual(fake_bs_bj.calls["login"], [])

        # 多股批量中单个标的参数/品种报错时，不影响其余正常标的返回
        def k_partial_err(code, *_args):
            if code == "sh.600000":
                return _FakeResultSet(
                    fields,
                    [[["2026-11-25", "sh.600000", "10.0", "10.2", "9.9", "10.1", "10.0", "1000", "10050", "1", "1.0"]]],
                )
            return _FakeResultSet([], [], error_code="10004011", error_msg="invalid code")

        fake_bs_partial = _make_fake_bs(k_handler=k_partial_err)
        with patch("data.baostock.now_shanghai", return_value=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)):
            res_partial = bs_adapter.fetch_daily_bars(
                {"symbols": ["600000.SH", "000999.SZ"], "start": "2026-11-25", "end": "2026-11-25"},
                module_loader=lambda _n: fake_bs_partial,
            )
        self.assertEqual(len(res_partial.records), 1)
        self.assertEqual(res_partial.records[0]["symbol"], "600000.SH")
        self.assertTrue(any(g.code == "INVALID_REQUEST" and g.symbol == "000999.SZ" for g in res_partial.gaps))

    def test_trade_calendar_open_days_coverage_and_validation(self) -> None:
        fake_bs = _make_fake_bs(
            cal_handler=lambda *_args: _FakeResultSet(
                ["calendar_date", "is_trading_day"],
                [
                    [
                        ["2026-11-27", "1"],
                        ["2026-11-28", "0"],
                        ["2026-11-29", "0"],
                        ["2026-11-30", "1"],
                    ]
                ],
            )
        )
        res = bs_adapter.fetch_trade_calendar(
            {"start": "2026-11-27", "end": "2026-12-05"},
            module_loader=lambda _n: fake_bs,
        )
        self.assertEqual(res.status, "partial")
        self.assertEqual(res.records, [{"trade_date": "2026-11-27"}, {"trade_date": "2026-11-30"}])
        self.assertEqual([g.code for g in res.gaps], ["CALENDAR_COVERAGE"])

        # 非法 is_trading_day 必须抛 SOURCE_RESPONSE
        fake_bad = _make_fake_bs(
            cal_handler=lambda *_args: _FakeResultSet(
                ["calendar_date", "is_trading_day"],
                [[["2026-11-27", "X"]]],
            )
        )
        with self.assertRaises(SourceError) as ctx:
            bs_adapter.fetch_trade_calendar(
                {"start": "2026-11-27", "end": "2026-11-27"},
                module_loader=lambda _n: fake_bad,
            )
        self.assertEqual(ctx.exception.code, "SOURCE_RESPONSE")


class BaoStockSafetyGuardTests(unittest.TestCase):
    def test_bounded_send_msg_stops_on_eof_timeout_and_decompresses(self) -> None:
        cons = SimpleNamespace(
            MESSAGE_HEADER_LENGTH=21,
            MESSAGE_SPLIT="\1",
            COMPRESSED_MESSAGE_TYPE_TUPLE=("96", "99", "9B", "9D"),
        )

        # 1) 对端关闭连接（recv 返回 b""）：立即中止并关闭清理 socket，绝不死循环空转
        eof_sock = _FakeSocket([b"00\1" + b"00", b""])
        ctx_eof = SimpleNamespace(default_socket=eof_sock)
        err_eof: list[tuple[str, str]] = []
        out_eof = bs_adapter._bounded_send_msg("query", 5.0, ctx_eof, cons, err_eof)
        self.assertIsNone(out_eof)
        self.assertEqual(eof_sock.recv_calls, 2)
        self.assertTrue(eof_sock.closed)
        self.assertIsNone(ctx_eof.default_socket)
        self.assertEqual(err_eof[0][0], "SOURCE_UNAVAILABLE")

        # 2) 读取超时：映射为 TIMEOUT 并清理残损 socket
        to_sock = _FakeSocket([TimeoutError("timed out")])
        ctx_to = SimpleNamespace(default_socket=to_sock)
        err_to: list[tuple[str, str]] = []
        out_to = bs_adapter._bounded_send_msg("query", 2.0, ctx_to, cons, err_to)
        self.assertIsNone(out_to)
        self.assertTrue(to_sock.closed)
        self.assertIsNone(ctx_to.default_socket)
        self.assertEqual(err_to[0][0], "TIMEOUT")

        # 3) 压缩消息（type="96"）正常解压且恢复原 socket timeout
        body = b"0\1success\1query_history_k_data_plus"
        compressed = zlib.compress(body)
        # 构造正好 21 字节定长报文头：00001\196\1<10位长度>\1\1
        header = f"00001\196\1{len(compressed):010d}\1\1".encode("utf-8")
        self.assertEqual(len(header), 21)
        ok_sock = _FakeSocket([header + compressed[:4], compressed[4:] + b"<![CDATA[]]>\n"])
        ok_sock.settimeout(99.0)
        ctx_ok = SimpleNamespace(default_socket=ok_sock)
        err_ok: list[tuple[str, str]] = []
        out_ok = bs_adapter._bounded_send_msg("query", 5.0, ctx_ok, cons, err_ok)
        self.assertEqual(out_ok, header.decode("utf-8") + body.decode("utf-8"))
        self.assertEqual(err_ok, [])
        self.assertFalse(ok_sock.closed)
        self.assertEqual(ok_sock.timeouts[-1], 99.0)

    def test_connect_timeout_and_mid_pagination_error_propagation(self) -> None:
        fake_bs = _make_fake_bs(with_internals=True)
        orig_send = fake_bs.util.socketutil.send_msg
        orig_connect = fake_bs.util.socketutil.SocketUtil.connect

        # 1) 连接超时 -> SourceError("TIMEOUT") 且完整恢复 SDK 原始方法
        with patch("data.baostock.socket.create_connection", side_effect=TimeoutError("connect timed out")):
            with self.assertRaises(SourceError) as ctx_conn:
                bs_adapter.fetch_trade_calendar(
                    {"start": "2026-11-25", "end": "2026-11-26"},
                    timeout=1.5,
                    module_loader=lambda _n: fake_bs,
                )
        self.assertEqual(ctx_conn.exception.code, "TIMEOUT")
        self.assertIs(fake_bs.util.socketutil.send_msg, orig_send)
        self.assertIs(fake_bs.util.socketutil.SocketUtil.connect, orig_connect)
        self.assertIsNone(fake_bs.common.context.default_socket)

        # 2) 连接拒绝 -> SourceError("SOURCE_UNAVAILABLE") 且测试 VIP 路由地址
        with patch("data.baostock.socket.create_connection", side_effect=OSError("connection refused")) as conn_mock:
            err_ref: list[tuple[str, str]] = []
            ctx_vip = SimpleNamespace(default_socket=None)
            bs_adapter._connect_with_timeout(2.0, "bs-vip-key", ctx_vip, fake_bs.common.contants, err_ref)
            self.assertEqual(conn_mock.call_args.args[0], ("vip-api.baostock.com", 10030))
            self.assertEqual(err_ref[0][0], "SOURCE_UNAVAILABLE")
            self.assertIsNone(ctx_vip.default_socket)

        # 3) 登录成功但翻页第 2 页断开（ResultData.next() 保持 error_code="0" 返回 False）
        #    验证能通过共享传输错误状态捕获并抛出 TIMEOUT，且仍执行 logout 清理
        fields = ["calendar_date", "is_trading_day"]
        timeout_sock = _FakeSocket([TimeoutError("recv hang")])
        fake_bs2 = _make_fake_bs(with_internals=True)

        def _fake_login():
            fake_bs2.calls["login"].append(True)
            fake_bs2.common.context.default_socket = timeout_sock
            fake_bs2.common.context.user_id = "anonymous"
            return SimpleNamespace(error_code="0", error_msg="success")

        fake_bs2.login = _fake_login

        def _mid_disconnect(_rs_obj) -> None:
            res = fake_bs2.util.socketutil.send_msg("page2")
            self.assertIsNone(res)

        fake_bs2.query_trade_dates = lambda **_kw: _FakeResultSet(
            fields,
            [[["2026-11-25", "1"]], [["2026-11-26", "1"]]],
            next_hook=_mid_disconnect,
        )

        with self.assertRaises(SourceError) as ctx_mid:
            bs_adapter.fetch_trade_calendar(
                {"start": "2026-11-25", "end": "2026-11-26"},
                timeout=1.0,
                module_loader=lambda _n: fake_bs2,
            )
        self.assertEqual(ctx_mid.exception.code, "TIMEOUT")
        self.assertEqual(len(fake_bs2.calls["logout"]), 1)
        self.assertTrue(timeout_sock.closed)
        self.assertIsNone(fake_bs2.common.context.default_socket)

        # 4) 会话锁被占用且等待超时 -> SourceError("TIMEOUT")
        self.assertTrue(bs_adapter._SESSION_LOCK.acquire(timeout=1.0))
        try:
            with self.assertRaises(SourceError) as ctx_lock:
                bs_adapter.fetch_trade_calendar(
                    {"start": "2026-11-25", "end": "2026-11-25"},
                    timeout=0.02,
                    module_loader=lambda _n: fake_bs,
                )
            self.assertEqual(ctx_lock.exception.code, "TIMEOUT")
        finally:
            bs_adapter._SESSION_LOCK.release()

    def test_error_code_mapping_and_session_serialization_lock(self) -> None:
        for bs_code, expected in [
            ("10002008", "TIMEOUT"),
            ("10002002", "SOURCE_UNAVAILABLE"),
            ("10001005", "RATE_LIMITED"),
            ("10001006", "ACCESS_DENIED"),
            ("10004011", "INVALID_REQUEST"),
            ("10004015", "CAPABILITY_UNAVAILABLE"),
        ]:
            with self.subTest(bs_code=bs_code):
                bad_bs = _make_fake_bs(
                    k_handler=lambda *_args, c=bs_code: _FakeResultSet([], [], error_code=c, error_msg="err")
                )
                with self.assertRaises(SourceError) as ctx:
                    bs_adapter.fetch_daily_bars(
                        {"symbol": "600000.SH", "start": "2026-11-25", "end": "2026-11-25"},
                        module_loader=lambda _n: bad_bs,
                    )
                self.assertEqual(ctx.exception.code, expected)
                self.assertEqual(len(bad_bs.calls["logout"]), 1)

        # 并发双线程验证全局会话串行锁（任意时刻最多 1 个活跃会话）
        state_lock = threading.Lock()
        active_sessions = 0
        max_concurrent = 0
        shared_ctx = SimpleNamespace(default_socket=None)
        shared_cons = SimpleNamespace(
            BAOSTOCK_SERVER_IP="public-api.baostock.com",
            BAOSTOCK_VIP_SERVER_IP="vip-api.baostock.com",
            BAOSTOCK_SERVER_PORT=10030,
            MESSAGE_HEADER_LENGTH=21,
            MESSAGE_SPLIT="\1",
            COMPRESSED_MESSAGE_TYPE_TUPLE=("96",),
        )

        class _DummyUtil:
            def connect(self, api_key: str = "0") -> None:
                pass

        shared_su = SimpleNamespace(SocketUtil=_DummyUtil, send_msg=lambda _m: "ok")

        def _serial_login():
            nonlocal active_sessions, max_concurrent
            with state_lock:
                active_sessions += 1
                max_concurrent = max(max_concurrent, active_sessions)
            time.sleep(0.03)
            shared_ctx.user_id = "anonymous"
            return SimpleNamespace(error_code="0", error_msg="success")

        def _serial_logout():
            nonlocal active_sessions
            time.sleep(0.01)
            with state_lock:
                active_sessions -= 1
            return SimpleNamespace(error_code="0", error_msg="success")

        concurrent_bs = SimpleNamespace(
            login=_serial_login,
            logout=_serial_logout,
            query_trade_dates=lambda **_kw: _FakeResultSet(
                ["calendar_date", "is_trading_day"], [[["2026-11-25", "1"]]]
            ),
            util=SimpleNamespace(socketutil=shared_su),
            common=SimpleNamespace(context=shared_ctx, contants=shared_cons),
        )

        results: list = []
        errors: list[BaseException] = []

        def _worker():
            try:
                results.append(
                    bs_adapter.fetch_trade_calendar(
                        {"start": "2026-11-25", "end": "2026-11-25"},
                        module_loader=lambda _n: concurrent_bs,
                    )
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(max_concurrent, 1)
        self.assertEqual(active_sessions, 0)
        self.assertFalse(hasattr(shared_ctx, "user_id"))

    def test_login_logout_stdout_is_suppressed(self) -> None:
        from contextlib import redirect_stdout
        import io

        noisy_bs = _make_fake_bs(
            cal_handler=lambda *_args: _FakeResultSet(
                ["calendar_date", "is_trading_day"], [[["2026-11-25", "1"]]]
            ),
        )
        orig_login = noisy_bs.login
        orig_logout = noisy_bs.logout

        def _noisy_login():
            print("login success!")
            return orig_login()

        def _noisy_logout():
            print("logout success!")
            return orig_logout()

        noisy_bs.login = _noisy_login
        noisy_bs.logout = _noisy_logout

        captured = io.StringIO()
        with redirect_stdout(captured):
            res = bs_adapter.fetch_trade_calendar(
                {"start": "2026-11-25", "end": "2026-11-25"},
                module_loader=lambda _n: noisy_bs,
            )
        self.assertEqual(res.status, "ok")
        self.assertEqual(captured.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
