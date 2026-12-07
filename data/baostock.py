"""BaoStock 免费 TCP 行情与交易日历适配器（仅函数内惰性导入 baostock）。"""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import importlib
import importlib.util
import io
import math
import os
import socket
import threading
import time as time_mod
from datetime import datetime, time
from types import ModuleType
from typing import Any, Callable, Iterator
import zlib

from core.market import normalize_symbol, now_shanghai, split_symbol
from core.models import DataResult, Gap
from data.fields import (
    missing_field_gaps,
    parse_iso_date,
    parse_number,
    parse_price,
    units_for,
)
from data.http import SourceError

NAME = "baostock"
CREDENTIAL = None

_TIMEOUT_ENV = "QUANT_BAOSTOCK_TIMEOUT"
_DEFAULT_TIMEOUT_SEC = 30.0
_DAILY_QUERY_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,tradestatus,pctChg"
_RECV_CHUNK_BYTES = 8192
_MESSAGE_END_MARKER = b"<![CDATA[]]>\n"

# BaoStock SDK 将 default_socket 与 user_id 保存在进程级全局模块上下文中，
# 即使跨实例也必须串行化整个 login -> query -> logout 会话。
_SESSION_LOCK = threading.Lock()

_DAILY_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "amount",
        "pct_change",
    }
)
_CALENDAR_FIELDS = frozenset({"trade_date"})

PROVIDES: dict[str, dict[str, Any]] = {
    "trade_calendar": {
        "shapes": ("range",),
        "fields": _CALENDAR_FIELDS,
    },
    "daily_bars": {
        "shapes": ("by_symbol", "by_symbols"),
        "fields": _DAILY_FIELDS,
    },
}

_TIMEOUT_ERROR_CODES = frozenset({"10002003", "10002006", "10002008"})
_UNAVAILABLE_ERROR_CODES = frozenset(
    {"10002001", "10002002", "10002004", "10002005", "10002007", "10005001"}
)
_RATE_LIMIT_ERROR_CODES = frozenset({"10001005"})
_ACCESS_DENIED_ERROR_CODES = frozenset(
    {"10001001", "10001002", "10001003", "10001004", "10001006", "10001007", "10001011", "10001012"}
)
_CAPABILITY_ERROR_CODES = frozenset({"10004015"})
_INVALID_REQUEST_ERROR_CODES = frozenset(
    {
        "10004005",
        "10004006",
        "10004007",
        "10004008",
        "10004009",
        "10004010",
        "10004011",
        "10004012",
        "10004013",
        "10004014",
        "10004016",
        "10004017",
        "10004018",
    }
)


def is_baostock_installed() -> bool:
    """仅探测 baostock 是否已安装，绝不导入 baostock 模块。"""
    return importlib.util.find_spec("baostock") is not None


def _resolve_timeout(params: dict[str, Any], timeout: float | None) -> float:
    raw = timeout if timeout is not None else params.get("timeout")
    if raw is not None:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or float(raw) <= 0:
            raise ValueError(f"timeout 必须是正有限数值，收到: {raw!r}")
        return float(raw)
    env_raw = os.getenv(_TIMEOUT_ENV)
    if env_raw:
        try:
            env_val = float(env_raw)
        except ValueError:
            env_val = 0.0
        if math.isfinite(env_val) and env_val > 0:
            return env_val
    return _DEFAULT_TIMEOUT_SEC


def _load_baostock(module_loader: Callable[[str], Any] | None = None) -> Any | None:
    loader = module_loader or importlib.import_module
    try:
        return loader("baostock")
    except (ModuleNotFoundError, ImportError):
        return None


def _unavailable_result(dataset: str, endpoint: str, requested_at: datetime, fields: frozenset[str]) -> DataResult:
    return DataResult(
        dataset=dataset,
        source=NAME,
        endpoint=endpoint,
        requested_at=requested_at,
        received_at=None,
        as_of=None,
        units=units_for(fields),
        records=[],
        gaps=[
            Gap(
                code="CAPABILITY_UNAVAILABLE",
                message="未安装可选依赖 baostock，请使用 uv sync --extra baostock 或 pip install baostock>=0.8.8 后重试",
                source=NAME,
            )
        ],
    )


def _map_baostock_error(error_code: Any, error_msg: Any, *, stage: str) -> SourceError:
    code_str = str(error_code or "").strip()
    msg_str = str(error_msg or "").strip()
    detail = f" ({msg_str})" if msg_str else ""

    if code_str in _TIMEOUT_ERROR_CODES:
        return SourceError("TIMEOUT", f"BaoStock {stage} 超时 code={code_str}{detail}")
    if code_str in _UNAVAILABLE_ERROR_CODES:
        return SourceError("SOURCE_UNAVAILABLE", f"BaoStock {stage} 网络或服务不可用 code={code_str}{detail}")
    if code_str in _RATE_LIMIT_ERROR_CODES:
        return SourceError("RATE_LIMITED", f"BaoStock {stage} 会话数受限 code={code_str}{detail}")
    if code_str in _ACCESS_DENIED_ERROR_CODES:
        return SourceError("ACCESS_DENIED", f"BaoStock {stage} 鉴权或权限不足 code={code_str}{detail}")
    if code_str in _CAPABILITY_ERROR_CODES:
        return SourceError("CAPABILITY_UNAVAILABLE", f"BaoStock {stage} 不支持该证券品种 code={code_str}{detail}")
    if code_str in _INVALID_REQUEST_ERROR_CODES:
        return SourceError("INVALID_REQUEST", f"BaoStock {stage} 参数错误 code={code_str}{detail}")

    lower = msg_str.lower()
    if "timeout" in lower or "超时" in msg_str:
        return SourceError("TIMEOUT", f"BaoStock {stage} 超时 code={code_str}{detail}")
    if "上限" in msg_str or "rate" in lower or "limit" in lower:
        return SourceError("RATE_LIMITED", f"BaoStock {stage} 限流 code={code_str}{detail}")
    if "权限" in msg_str or "denied" in lower or "unauthorized" in lower:
        return SourceError("ACCESS_DENIED", f"BaoStock {stage} 鉴权失败 code={code_str}{detail}")
    if "断开" in msg_str or "连接" in msg_str or "network" in lower or "socket" in lower:
        return SourceError("SOURCE_UNAVAILABLE", f"BaoStock {stage} 连接异常 code={code_str}{detail}")
    return SourceError("SOURCE_RESPONSE", f"BaoStock {stage} 返回错误 code={code_str}{detail}")


def _resolve_sdk_internals(bs: Any) -> tuple[Any, Any, Any] | None:
    util = getattr(bs, "util", None)
    common = getattr(bs, "common", None)
    socketutil = getattr(util, "socketutil", None) if util is not None else None
    context = getattr(common, "context", None) if common is not None else None
    cons = getattr(common, "contants", None) if common is not None else None
    if socketutil is not None and context is not None and cons is not None:
        return socketutil, context, cons
    if isinstance(bs, ModuleType) and getattr(bs, "__path__", None) is not None:
        try:
            return (
                importlib.import_module("baostock.util.socketutil"),
                importlib.import_module("baostock.common.context"),
                importlib.import_module("baostock.common.contants"),
            )
        except (ModuleNotFoundError, ImportError, AttributeError):
            return None
    return None


def _close_quietly(sock: Any) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _bounded_send_msg(
    msg: str,
    timeout: float,
    context: Any,
    cons: Any,
    transport_error: list[tuple[str, str]],
) -> str | None:
    """带全消息截止时间、EOF 断连检测与残包清理的 BaoStock 收发实现。"""
    sock = getattr(context, "default_socket", None)
    if sock is None:
        if not transport_error:
            transport_error.append(("SOURCE_UNAVAILABLE", "BaoStock 未建立有效 TCP 连接"))
        return None

    previous_timeout: float | None = None
    has_gettimeout = hasattr(sock, "gettimeout")
    if has_gettimeout:
        try:
            previous_timeout = sock.gettimeout()
        except OSError:
            previous_timeout = None

    deadline = time_mod.monotonic() + timeout
    received = bytearray()
    completed = False
    try:
        sock.settimeout(timeout)
        sock.sendall((msg + "\n").encode("utf-8"))
        while True:
            remaining = deadline - time_mod.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"BaoStock 读取超时（>{timeout:.1f}s）")
            sock.settimeout(remaining)
            chunk = sock.recv(_RECV_CHUNK_BYTES)
            if not chunk:
                # 必须显式拦截 recv()==b""，防止原版 SDK 在对端断开时死循环空转 CPU
                raise ConnectionError("BaoStock 服务端在响应结束前关闭连接")
            received += chunk
            if received.endswith(_MESSAGE_END_MARKER):
                break

        header_len = int(getattr(cons, "MESSAGE_HEADER_LENGTH", 21))
        split_tok = str(getattr(cons, "MESSAGE_SPLIT", "\1"))
        compressed_types = tuple(getattr(cons, "COMPRESSED_MESSAGE_TYPE_TUPLE", ("96", "99", "9B", "9D")))
        if len(received) < header_len:
            raise ValueError("BaoStock 响应头长度不足")

        raw_bytes = bytes(received)
        head_str = raw_bytes[:header_len].decode("utf-8")
        head_parts = head_str.split(split_tok)
        if len(head_parts) >= 3 and head_parts[1] in compressed_types:
            body_len = int(head_parts[2])
            if header_len + body_len > len(raw_bytes):
                raise ValueError("BaoStock 压缩响应体长度越界")
            body_str = zlib.decompress(raw_bytes[header_len : header_len + body_len]).decode("utf-8")
            completed = True
            return head_str + body_str
        decoded = raw_bytes.decode("utf-8")
        completed = True
        return decoded
    except TimeoutError as exc:
        if not transport_error:
            transport_error.append(("TIMEOUT", str(exc) or f"BaoStock 请求超时（>{timeout:.1f}s）"))
        return None
    except (ConnectionError, OSError) as exc:
        if not transport_error:
            transport_error.append(("SOURCE_UNAVAILABLE", f"BaoStock 传输失败: {exc}"))
        return None
    except (zlib.error, UnicodeDecodeError, ValueError, IndexError) as exc:
        if not transport_error:
            transport_error.append(("SOURCE_RESPONSE", f"BaoStock 报文解码失败: {exc}"))
        return None
    finally:
        if completed:
            if has_gettimeout:
                try:
                    sock.settimeout(previous_timeout)
                except OSError:
                    pass
        else:
            _close_quietly(sock)
            if getattr(context, "default_socket", None) is sock:
                context.default_socket = None


def _connect_with_timeout(
    timeout: float,
    api_key: str,
    context: Any,
    cons: Any,
    transport_error: list[tuple[str, str]],
) -> None:
    vip_host = getattr(cons, "BAOSTOCK_VIP_SERVER_IP", "vip-api.baostock.com")
    pub_host = getattr(cons, "BAOSTOCK_SERVER_IP", "public-api.baostock.com")
    port = int(getattr(cons, "BAOSTOCK_SERVER_PORT", 10030))
    host = vip_host if isinstance(api_key, str) and api_key.startswith("bs-") else pub_host

    sock: Any = None
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
    except TimeoutError:
        if not transport_error:
            transport_error.append(("TIMEOUT", f"BaoStock 连接超时（>{timeout:.1f}s）"))
        sock = None
    except OSError as exc:
        if not transport_error:
            transport_error.append(("SOURCE_UNAVAILABLE", f"BaoStock 连接失败: {exc}"))
        sock = None
    setattr(context, "default_socket", sock)


@contextmanager
def _baostock_session(bs: Any, timeout: float) -> Iterator[list[tuple[str, str]]]:
    """串行化 BaoStock 全局会话并安装连接/读写超时护栏，确保异常时彻底清理连接与状态。"""
    if not _SESSION_LOCK.acquire(timeout=timeout):
        raise SourceError("TIMEOUT", f"等待 BaoStock 会话锁超时（>{timeout:.1f}s）")

    transport_error: list[tuple[str, str]] = []
    internals = _resolve_sdk_internals(bs)
    orig_send_msg: Any = None
    socket_util_cls: Any = None
    orig_connect: Any = None
    has_orig_connect = False
    prev_socket: Any = None
    had_user_id = False
    prev_user_id: Any = None
    context: Any = None
    socketutil: Any = None

    if internals is not None:
        socketutil, context, cons = internals
        orig_send_msg = getattr(socketutil, "send_msg", None)
        socket_util_cls = getattr(socketutil, "SocketUtil", None)
        if socket_util_cls is not None and hasattr(socket_util_cls, "connect"):
            orig_connect = socket_util_cls.connect
            has_orig_connect = True
        prev_socket = getattr(context, "default_socket", None)
        had_user_id = hasattr(context, "user_id")
        prev_user_id = getattr(context, "user_id", None)
        setattr(context, "default_socket", None)

        socketutil.send_msg = lambda msg: _bounded_send_msg(msg, timeout, context, cons, transport_error)
        if has_orig_connect:
            socket_util_cls.connect = lambda _util, api_key="0": _connect_with_timeout(
                timeout, api_key, context, cons, transport_error
            )

    logged_in = False
    try:
        with redirect_stdout(io.StringIO()):
            lg = bs.login()
        if lg is None:
            if transport_error:
                raise SourceError(transport_error[0][0], transport_error[0][1])
            raise SourceError("SOURCE_RESPONSE", "BaoStock login 返回空对象")
        if str(getattr(lg, "error_code", "")) != "0":
            if transport_error:
                raise SourceError(transport_error[0][0], transport_error[0][1])
            raise _map_baostock_error(getattr(lg, "error_code", ""), getattr(lg, "error_msg", ""), stage="login")
        logged_in = True
        yield transport_error
    finally:
        try:
            if logged_in:
                try:
                    with redirect_stdout(io.StringIO()):
                        bs.logout()
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if internals is not None and context is not None and socketutil is not None:
                cur_sock = getattr(context, "default_socket", None)
                if cur_sock is not None and cur_sock is not prev_socket:
                    _close_quietly(cur_sock)
                setattr(context, "default_socket", prev_socket)
                if had_user_id:
                    setattr(context, "user_id", prev_user_id)
                elif hasattr(context, "user_id"):
                    try:
                        delattr(context, "user_id")
                    except AttributeError:
                        setattr(context, "user_id", None)
                if orig_send_msg is not None:
                    socketutil.send_msg = orig_send_msg
                if has_orig_connect and socket_util_cls is not None:
                    socket_util_cls.connect = orig_connect
            _SESSION_LOCK.release()


def _collect_result_rows(rs: Any, transport_error: list[tuple[str, str]], *, stage: str) -> tuple[list[str], list[list[Any]]]:
    if rs is None:
        if transport_error:
            raise SourceError(transport_error[0][0], transport_error[0][1])
        raise SourceError("SOURCE_RESPONSE", f"BaoStock {stage} 返回空结果集")

    if str(getattr(rs, "error_code", "")) != "0":
        if transport_error:
            raise SourceError(transport_error[0][0], transport_error[0][1])
        raise _map_baostock_error(getattr(rs, "error_code", ""), getattr(rs, "error_msg", ""), stage=stage)

    raw_fields = getattr(rs, "fields", None)
    if not isinstance(raw_fields, (list, tuple)) or not raw_fields:
        # 空结果集在 BaoStock 中可能返回 fields=[] 且无数据行；仅当后续有数据行才要求字段头非空
        fields: list[str] = []
    else:
        fields = [str(col).strip() for col in raw_fields]

    rows: list[list[Any]] = []
    while str(getattr(rs, "error_code", "")) == "0" and rs.next():
        row = rs.get_row_data()
        if not isinstance(row, (list, tuple)):
            raise SourceError("SOURCE_RESPONSE", f"BaoStock {stage} 返回行结构无效")
        if not fields:
            raise SourceError("SOURCE_RESPONSE", f"BaoStock {stage} 缺少字段列表 fields")
        if len(row) != len(fields):
            raise SourceError(
                "SOURCE_RESPONSE",
                f"BaoStock {stage} 行列数不匹配（fields={len(fields)}, row={len(row)}）",
            )
        rows.append(list(row))

    # ResultData.next() 翻页网络失败时可能保持 error_code=='0' 直接返回 False，必须二次检查
    if transport_error:
        raise SourceError(transport_error[0][0], transport_error[0][1])
    if str(getattr(rs, "error_code", "")) != "0":
        raise _map_baostock_error(getattr(rs, "error_code", ""), getattr(rs, "error_msg", ""), stage=stage)
    return fields, rows


def _to_baostock_code(symbol: str) -> str | None:
    code, exchange = split_symbol(symbol)
    if exchange not in ("SH", "SZ"):
        return None
    return f"{exchange.lower()}.{code}"


def _normalize_k_rows(
    symbol: str,
    fields: list[str],
    rows: list[list[Any]],
    *,
    start_iso: str,
    end_iso: str,
    exclude_today: bool,
    today_iso: str,
) -> tuple[list[dict[str, Any]], int, bool]:
    parsed_items: list[tuple[str, dict[str, Any]]] = []
    suspended_skipped = 0
    excluded_today = False

    for raw_row in rows:
        row = dict(zip(fields, raw_row))
        raw_date = row.get("date") if "date" in row else row.get("trade_date")
        try:
            bar_date = parse_iso_date(str(raw_date or "").strip(), "trade_date").isoformat()
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"BaoStock 日线日期无效: {raw_date!r}") from exc

        if exclude_today and bar_date == today_iso:
            excluded_today = True
            continue
        if not (start_iso <= bar_date <= end_iso):
            continue

        raw_status = row.get("tradestatus")
        if raw_status is not None and str(raw_status).strip() == "0":
            # 停牌日 BaoStock 会把前收盘平铺进 OHLC 且成交量额为空；过滤掉避免冒充真实成交日
            suspended_skipped += 1
            continue

        parsed_items.append((bar_date, row))

    parsed_items.sort(key=lambda item: item[0])

    records: list[dict[str, Any]] = []
    last_close: float | None = None
    has_preclose_col = "preclose" in fields
    has_pct_col = "pctChg" in fields

    for bar_date, row in parsed_items:
        open_px = parse_price(row.get("open"))
        high_px = parse_price(row.get("high"))
        low_px = parse_price(row.get("low"))
        close_px = parse_price(row.get("close"))
        volume_val = parse_number(row.get("volume"))
        amount_val = parse_number(row.get("amount"))
        if volume_val is not None and volume_val > 0 and amount_val is not None and amount_val <= 0:
            amount_val = None

        if has_preclose_col:
            prev_close = parse_price(row.get("preclose"))
        else:
            prev_close = last_close

        if has_pct_col:
            pct_change = parse_number(row.get("pctChg"))
        elif close_px is not None and prev_close is not None and prev_close > 0:
            pct_change = round((close_px / prev_close - 1.0) * 100.0, 4)
        else:
            pct_change = None

        records.append(
            {
                "symbol": symbol,
                "trade_date": bar_date,
                "open": open_px,
                "high": high_px,
                "low": low_px,
                "close": close_px,
                "prev_close": prev_close,
                "volume": volume_val,
                "amount": amount_val,
                "pct_change": pct_change,
                "adj_factor": None,
            }
        )
        if close_px is not None:
            last_close = close_px

    return records, suspended_skipped, excluded_today


def fetch_daily_bars(
    params: dict[str, Any],
    credential: str | None = None,
    *,
    timeout: float | None = None,
    module_loader: Callable[[str], Any] | None = None,
) -> DataResult:
    """获取 BaoStock 不复权日线行情（adjustflag='3'，支持单股与多股批量查询）。"""
    del credential
    if params.get("trade_date") is not None:
        raise SourceError("CAPABILITY_UNAVAILABLE", "BaoStock 日线仅支持按单只或多只标的查询，不支持按交易日取全市场")

    raw_symbols = params.get("symbols")
    raw_symbol = params.get("symbol")
    if raw_symbols is not None and raw_symbol is not None:
        raise ValueError("daily_bars 不能同时指定 symbol 和 symbols")
    if raw_symbols is not None:
        if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
            raise ValueError("symbols 必须是非空列表")
        symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))
    elif raw_symbol is not None:
        symbols = [normalize_symbol(raw_symbol)]
    else:
        raise ValueError("daily_bars 需要指定 symbol 或 symbols")

    start_d = parse_iso_date(params.get("start"), "start")
    end_d = parse_iso_date(params.get("end"), "end")
    if start_d > end_d:
        raise ValueError("start 不能晚于 end")
    eff_timeout = _resolve_timeout(params, timeout)

    requested_at = now_shanghai()
    bs = _load_baostock(module_loader)
    if bs is None:
        return _unavailable_result("daily_bars", "query_history_k_data_plus", requested_at, _DAILY_FIELDS)

    start_iso = start_d.isoformat()
    end_iso = end_d.isoformat()
    exclude_today = requested_at.time() < time(15, 0)
    today_iso = requested_at.date().isoformat()

    supported_pairs: list[tuple[str, str]] = []
    unsupported_gaps: list[Gap] = []
    for sym in symbols:
        bs_code = _to_baostock_code(sym)
        if bs_code is None:
            unsupported_gaps.append(
                Gap(
                    code="CAPABILITY_UNAVAILABLE",
                    message=f"BaoStock 暂不支持北交所代码: {sym}",
                    source=NAME,
                    symbol=sym,
                )
            )
        else:
            supported_pairs.append((sym, bs_code))

    if not supported_pairs:
        return DataResult(
            dataset="daily_bars",
            source=NAME,
            endpoint="query_history_k_data_plus",
            requested_at=requested_at,
            received_at=None,
            as_of=None,
            units=units_for(_DAILY_FIELDS),
            records=[],
            gaps=unsupported_gaps,
        )

    records: list[dict[str, Any]] = []
    gaps: list[Gap] = missing_field_gaps(
        "daily_bars",
        _DAILY_FIELDS,
        NAME,
        custom_messages={"adj_factor": "BaoStock 不复权日线（adjustflag='3'）未提供逐日复权因子"},
    )
    gaps.extend(unsupported_gaps)

    suspended_total = 0
    excluded_today_any = False

    with _baostock_session(bs, eff_timeout) as transport_error:
        multi_symbol = len(supported_pairs) > 1
        for sym, bs_code in supported_pairs:
            rs = bs.query_history_k_data_plus(
                bs_code,
                _DAILY_QUERY_FIELDS,
                start_date=start_iso,
                end_date=end_iso,
                frequency="d",
                adjustflag="3",
            )
            try:
                fields, rows = _collect_result_rows(rs, transport_error, stage="query_history_k_data_plus")
            except SourceError as exc:
                if multi_symbol and exc.code in ("INVALID_REQUEST", "CAPABILITY_UNAVAILABLE"):
                    gaps.append(Gap(code=exc.code, message=exc.message, source=NAME, symbol=sym))
                    continue
                raise
            sym_records, susp_cnt, excl_today = _normalize_k_rows(
                sym,
                fields,
                rows,
                start_iso=start_iso,
                end_iso=end_iso,
                exclude_today=exclude_today,
                today_iso=today_iso,
            )
            suspended_total += susp_cnt
            excluded_today_any = excluded_today_any or excl_today
            if not sym_records:
                gaps.append(
                    Gap(
                        code="NO_DATA",
                        message="查询区间内 BaoStock 未返回有效日线数据（可能全期停牌或未上市）",
                        source=NAME,
                        symbol=sym,
                    )
                )
                continue
            records.extend(sym_records)

    received_at = now_shanghai()
    notes = [
        "BaoStock 日线（adjustflag='3'）成交量原值即为股（×1），成交额为元（×1）",
        "prev_close 取自 BaoStock 交易所参考前收（含除权除息参考价），未提供逐日 adj_factor",
    ]
    if suspended_total > 0:
        notes.append(f"已过滤停牌日线记录 {suspended_total} 条（tradestatus=0）")
    if excluded_today_any:
        notes.append("当日尚未收盘，已排除当日盘中 K 线")

    return DataResult(
        dataset="daily_bars",
        source=NAME,
        endpoint="query_history_k_data_plus",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_DAILY_FIELDS),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_trade_calendar(
    params: dict[str, Any],
    credential: str | None = None,
    *,
    timeout: float | None = None,
    module_loader: Callable[[str], Any] | None = None,
) -> DataResult:
    """获取 BaoStock 交易日历（仅返回开市日）。"""
    del credential
    start_d = parse_iso_date(params.get("start"), "start")
    end_d = parse_iso_date(params.get("end"), "end")
    if start_d > end_d:
        raise ValueError("start 不能晚于 end")
    eff_timeout = _resolve_timeout(params, timeout)

    requested_at = now_shanghai()
    bs = _load_baostock(module_loader)
    if bs is None:
        return _unavailable_result("trade_calendar", "query_trade_dates", requested_at, _CALENDAR_FIELDS)

    start_iso = start_d.isoformat()
    end_iso = end_d.isoformat()
    with _baostock_session(bs, eff_timeout) as transport_error:
        rs = bs.query_trade_dates(start_date=start_iso, end_date=end_iso)
        fields, rows = _collect_result_rows(rs, transport_error, stage="query_trade_dates")

    received_at = now_shanghai()
    dates: set[str] = set()
    max_seen_date: str | None = None

    for raw_row in rows:
        row = dict(zip(fields, raw_row))
        raw_day = row.get("calendar_date") if "calendar_date" in row else row.get("trade_date")
        try:
            day_iso = parse_iso_date(str(raw_day or "").strip(), "calendar_date").isoformat()
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"BaoStock 交易日历日期无效: {raw_day!r}") from exc

        is_open = row.get("is_trading_day")
        if is_open not in ("0", "1", 0, 1):
            raise SourceError("SOURCE_RESPONSE", f"BaoStock is_trading_day 值无效: {is_open!r}")

        if max_seen_date is None or day_iso > max_seen_date:
            max_seen_date = day_iso
        if is_open in ("1", 1) and start_iso <= day_iso <= end_iso:
            dates.add(day_iso)

    records = [{"trade_date": d} for d in sorted(dates)]
    gaps: list[Gap] = []
    if not records:
        gaps.append(Gap(code="NO_DATA", message="查询区间内 BaoStock 未返回开市日", source=NAME))
    if max_seen_date is None or end_iso > max_seen_date:
        gaps.append(
            Gap(
                code="CALENDAR_COVERAGE",
                message="BaoStock 交易日历未覆盖至请求结束日期",
                source=NAME,
            )
        )

    return DataResult(
        dataset="trade_calendar",
        source=NAME,
        endpoint="query_trade_dates",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_CALENDAR_FIELDS),
        records=records,
        gaps=gaps,
    )


def fetch(
    dataset: str,
    params: dict[str, Any],
    credential: str | None = None,
    *,
    timeout: float | None = None,
    module_loader: Callable[[str], Any] | None = None,
) -> DataResult:
    """按数据集名称分发至 BaoStock 标准化拉取入口。"""
    if dataset == "daily_bars":
        return fetch_daily_bars(params, credential, timeout=timeout, module_loader=module_loader)
    if dataset == "trade_calendar":
        return fetch_trade_calendar(params, credential, timeout=timeout, module_loader=module_loader)
    raise SourceError("CAPABILITY_UNAVAILABLE", f"BaoStock 暂不支持数据集: {dataset!r}")
