"""东方财富数据中心公开接口适配器（免 Key，纯标准库，仅使用 datacenter-web.eastmoney.com）。"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Callable
from urllib.parse import urlencode

from core.market import normalize_symbol, now_shanghai, split_symbol
from core.models import DataResult, Gap
from data.fields import (
    parse_int,
    parse_iso_date,
    parse_number,
    parse_price,
    units_for,
)
import data.http as _data_http
from data.http import SourceError, decode_json

NAME = "eastmoney"
CREDENTIAL = None

_DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_REFERER = "https://data.eastmoney.com/"
_MIN_INTERVAL_SEC = 0.2
_PAGE_SIZE = 500
_MAX_PAGES = 30

_DRAGON_TIGER_APPEAR_REPORT = "RPT_DAILYBILLBOARD_DETAILS"
_DRAGON_TIGER_BUY_REPORT = "RPT_BILLBOARD_DAILYDETAILSBUY"
_DRAGON_TIGER_SELL_REPORT = "RPT_BILLBOARD_DAILYDETAILSSELL"
_MARGIN_TRADING_REPORT = "RPTA_WEB_RZRQ_GGMX"
_MUTUAL_DEAL_REPORT = "RPT_MUTUAL_DEAL_HISTORY"
_BLOCK_TRADE_REPORT = "RPT_DATA_BLOCKTRADE"

_NORTHBOUND_TURNOVER_CUTOVER = "2024-08-19"
_NORTHBOUND_CHANNELS = ("001", "003")
_SOUTHBOUND_CHANNELS = ("002", "004")
_MILLION_MULTIPLIER = 1_000_000
_INSTITUTION_SEAT_NAME = "机构专用"

_DRAGON_TIGER_BASE_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "trade_date",
        "reason",
        "close",
        "pct_change",
        "turnover_rate",
        "amount",
        "billboard_buy_amount",
        "billboard_sell_amount",
        "billboard_net_amount",
        "billboard_amount",
        "billboard_net_ratio_pct",
        "billboard_amount_ratio_pct",
        "float_mv",
    }
)
_DRAGON_TIGER_SEAT_FIELDS = frozenset(
    {
        "seat_count",
        "inst_seat_count",
        "inst_buy_amount",
        "inst_sell_amount",
        "inst_net_amount",
        "seats",
    }
)
_DRAGON_TIGER_FIELDS = _DRAGON_TIGER_BASE_FIELDS | _DRAGON_TIGER_SEAT_FIELDS

_MARGIN_TRADING_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "trade_date",
        "financing_balance",
        "financing_buy",
        "financing_repay",
        "financing_net_buy",
        "short_balance",
        "short_volume",
        "short_sell_volume",
        "short_repay_volume",
        "margin_total_balance",
        "financing_mv_ratio_pct",
    }
)

_NORTHBOUND_FLOW_FIELDS = frozenset(
    {
        "trade_date",
        "disclosure_era",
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
    }
)

_SOUTHBOUND_FLOW_FIELDS = frozenset(
    {
        "trade_date",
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
    }
)

_BLOCK_TRADES_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "trade_date",
        "deal_price",
        "close",
        "premium_pct",
        "volume",
        "amount",
        "buyer_seat",
        "seller_seat",
    }
)

PROVIDES: dict[str, dict[str, Any]] = {
    "dragon_tiger": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _DRAGON_TIGER_FIELDS,
    },
    "margin_trading": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _MARGIN_TRADING_FIELDS,
    },
    "northbound_flow": {
        "shapes": ("range", "by_date"),
        "fields": _NORTHBOUND_FLOW_FIELDS,
    },
    "southbound_flow": {
        "shapes": ("range", "by_date"),
        "fields": _SOUTHBOUND_FLOW_FIELDS,
    },
    "block_trades": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _BLOCK_TRADES_FIELDS,
    },
}


def _clean_text(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text or text in ("-", "--"):
        return None
    return text


def _parse_em_date(value: Any) -> str | None:
    text = _clean_text(value)
    if text is None:
        return None
    head = text[:10]
    try:
        return parse_iso_date(head, "trade_date").isoformat()
    except ValueError as exc:
        raise SourceError("SOURCE_RESPONSE", f"东方财富日期格式无效: {value!r}") from exc


def _parse_em_number(value: Any, *, multiplier: int | float | str = 1) -> float | None:
    if isinstance(value, str) and value.strip() in ("", "-", "--"):
        return None
    return parse_number(value, multiplier=multiplier)


def _parse_em_price(value: Any) -> float | None:
    if isinstance(value, str) and value.strip() in ("", "-", "--"):
        return None
    return parse_price(value)


def _sum_optional_numbers(values: list[float | None]) -> float | None:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return None
    total = sum((Decimal(str(v)) for v in non_null), Decimal("0"))
    return float(total)


def _sum_pair(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(Decimal(str(left)) + Decimal(str(right)))


def _diff_pair(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(Decimal(str(left)) - Decimal(str(right)))


def _parse_em_symbol(row: dict[str, Any], *, code_keys: tuple[str, ...]) -> str | None:
    """将东方财富 SECUCODE / SECURITY_CODE / SCODE 标准化为 A 股代码；非 A 股返回 None。"""
    for key in code_keys:
        cleaned = _clean_text(row.get(key))
        if cleaned is None:
            continue
        try:
            return normalize_symbol(cleaned)
        except ValueError:
            # 首个非空代码（如带交易所后缀的 SECUCODE="009908.SH"）非 A 股时直接过滤，
            # 禁止回退到无后缀的裸代码，防止沪市国债/指数前缀与深市 A 股冲突误判。
            return None
    raise SourceError("SOURCE_RESPONSE", "东方财富返回行缺少证券代码")


def _parse_bool_param(value: Any, name: str, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} 必须是布尔值，收到: {value!r}")


def _is_empty_response(payload: dict[str, Any]) -> bool:
    if payload.get("success") is not False:
        return False
    code = payload.get("code")
    msg = str(payload.get("message") or "").strip()
    return msg == "返回数据为空" and code in (9201, None)


def _check_datacenter_payload(payload: Any, report_name: str) -> tuple[list[dict[str, Any]], int | None]:
    if not isinstance(payload, dict):
        raise SourceError("SOURCE_RESPONSE", f"东方财富 {report_name} 返回体不是 JSON 对象")
    if payload.get("success") is False:
        if _is_empty_response(payload):
            return [], 0
        code = payload.get("code")
        msg = str(payload.get("message") or "").strip() or "请求被拒绝"
        detail = f"code={code} message={msg}" if code is not None else msg
        raise SourceError("SOURCE_RESPONSE", f"东方财富 {report_name} 拒绝请求: {detail}")

    result = payload.get("result")
    if result is None:
        return [], 0
    if not isinstance(result, dict):
        raise SourceError("SOURCE_RESPONSE", f"东方财富 {report_name} result 结构无效")

    raw_data = result.get("data")
    if raw_data is None:
        return [], parse_int(result.get("pages"))
    if not isinstance(raw_data, list) or not all(isinstance(item, dict) for item in raw_data):
        raise SourceError("SOURCE_RESPONSE", f"东方财富 {report_name} data 不是字典列表")

    total_pages = parse_int(result.get("pages")) if result.get("pages") is not None else None
    return raw_data, total_pages


def _fetch_report(
    report_name: str,
    *,
    filter_expr: str,
    sort_columns: str,
    sort_types: str,
    columns: str = "ALL",
    page_size: int | None = None,
    max_pages: int | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
) -> tuple[list[dict[str, Any]], bool, datetime]:
    """按页拉取东方财富数据中心报表，准确区分 9201 空结果与 9501 等拒绝错误。"""
    http_fn = _data_http.fetch if http is None else http
    eff_page_size = _PAGE_SIZE if page_size is None else page_size
    limit_pages = _MAX_PAGES if max_pages is None else max_pages
    all_rows: list[dict[str, Any]] = []
    truncated = False
    latest_received: datetime | None = None

    for page in range(1, limit_pages + 1):
        query = urlencode(
            {
                "reportName": report_name,
                "columns": columns,
                "filter": filter_expr,
                "sortColumns": sort_columns,
                "sortTypes": sort_types,
                "pageNumber": str(page),
                "pageSize": str(eff_page_size),
                "source": "WEB",
                "client": "WEB",
            }
        )
        raw, received_at = http_fn(
            f"{_DATACENTER_URL}?{query}",
            headers={"Accept": "application/json", "Referer": _REFERER},
            min_interval=_MIN_INTERVAL_SEC,
        )
        latest_received = received_at
        payload = decode_json(raw)
        rows, total_pages = _check_datacenter_payload(payload, report_name)
        if not rows:
            break
        all_rows.extend(rows)
        if total_pages is not None:
            if page >= total_pages:
                break
        elif len(rows) < eff_page_size:
            break
        if page == limit_pages:
            truncated = True
            break

    assert latest_received is not None
    return all_rows, truncated, latest_received


def _validate_date_or_symbol_range(
    dataset: str,
    params: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    has_by_date = params.get("trade_date") is not None
    has_by_symbol = any(params.get(k) is not None for k in ("symbol", "start", "end"))
    if has_by_date == has_by_symbol:
        raise ValueError(f"{dataset} 须二选一指定 trade_date 或 symbol+start+end")
    if has_by_date:
        td = parse_iso_date(params["trade_date"], "trade_date")
        return "by_date", {"trade_date": td}
    symbol = normalize_symbol(params.get("symbol"))
    start_d = parse_iso_date(params.get("start"), "start")
    end_d = parse_iso_date(params.get("end"), "end")
    if start_d > end_d:
        raise ValueError("start 不能晚于 end")
    return "by_symbol", {"symbol": symbol, "start": start_d, "end": end_d}


def _validate_date_or_range(
    dataset: str,
    params: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    has_by_date = params.get("trade_date") is not None
    has_range = any(params.get(k) is not None for k in ("start", "end"))
    if has_by_date == has_range:
        raise ValueError(f"{dataset} 须二选一指定 trade_date 或 start+end")
    if has_by_date:
        td = parse_iso_date(params["trade_date"], "trade_date")
        return "by_date", {"trade_date": td}
    start_d = parse_iso_date(params.get("start"), "start")
    end_d = parse_iso_date(params.get("end"), "end")
    if start_d > end_d:
        raise ValueError("start 不能晚于 end")
    return "range", {"start": start_d, "end": end_d}


def _build_seat_side(rows: list[dict[str, Any]], side: str) -> list[dict[str, Any]]:
    parsed: list[tuple[float, int, dict[str, Any]]] = []
    sort_field = "buy_amount" if side == "buy" else "sell_amount"
    for idx, row in enumerate(rows):
        seat_name = _clean_text(row.get("OPERATEDEPT_NAME"))
        buy_amt = _parse_em_number(row.get("BUY"))
        sell_amt = _parse_em_number(row.get("SELL"))
        net_amt = _parse_em_number(row.get("NET"))
        buy_ratio = _parse_em_number(row.get("TOTAL_BUYRIO"), multiplier=100)
        sell_ratio = _parse_em_number(row.get("TOTAL_SELLRIO"), multiplier=100)
        item = {
            "seat_name": seat_name,
            "side": side,
            "rank": None,
            "buy_amount": buy_amt,
            "sell_amount": sell_amt,
            "net_amount": net_amt,
            "buy_ratio_pct": buy_ratio,
            "sell_ratio_pct": sell_ratio,
            "is_institution": seat_name == _INSTITUTION_SEAT_NAME,
        }
        sort_val = item[sort_field]
        sort_key = -(sort_val if sort_val is not None else float("-inf"))
        parsed.append((sort_key, idx, item))
    parsed.sort(key=lambda entry: (entry[0], entry[1]))
    ordered: list[dict[str, Any]] = []
    for rank, (_, _, item) in enumerate(parsed, start=1):
        item["rank"] = rank
        ordered.append(item)
    return ordered


def _summarize_seats(
    buy_rows: list[dict[str, Any]],
    sell_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    buy_seats = _build_seat_side(buy_rows, "buy")
    sell_seats = _build_seat_side(sell_rows, "sell")
    seats = buy_seats + sell_seats

    if not seats:
        return {
            "seats": [],
            "seat_count": None,
            "inst_seat_count": None,
            "inst_buy_amount": None,
            "inst_sell_amount": None,
            "inst_net_amount": None,
        }

    # 同一上榜原因下，同时进入买入前五与卖出前五的席位会分别出现在买卖两张表；
    # 汇总席位数与机构买卖净额时按四元组去重，避免双边重复计数。
    unique_seats: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for seat in seats:
        dedup_key = (
            seat["seat_name"],
            seat["buy_amount"],
            seat["sell_amount"],
            seat["net_amount"],
        )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        unique_seats.append(seat)

    inst_seats = [s for s in unique_seats if s["is_institution"]]
    inst_count = len(inst_seats)
    if inst_count == 0:
        inst_buy: float | None = 0.0
        inst_sell: float | None = 0.0
        inst_net: float | None = 0.0
    else:
        inst_buy = _sum_optional_numbers([s["buy_amount"] for s in inst_seats])
        inst_sell = _sum_optional_numbers([s["sell_amount"] for s in inst_seats])
        inst_net = _sum_optional_numbers([s["net_amount"] for s in inst_seats])

    return {
        "seats": seats,
        "seat_count": len(unique_seats),
        "inst_seat_count": inst_count,
        "inst_buy_amount": inst_buy,
        "inst_sell_amount": inst_sell,
        "inst_net_amount": inst_net,
    }


def _seat_group_key(row: dict[str, Any], sym: str) -> tuple[str, str]:
    raw_tid = row.get("TRADE_ID")
    tid_text = _clean_text(str(raw_tid)) if raw_tid is not None else None
    if tid_text is not None:
        return sym, f"tid:{tid_text}"
    reason = _clean_text(row.get("EXPLANATION")) or ""
    return sym, f"reason:{reason}"


def _group_seat_rows(
    rows: list[dict[str, Any]],
    *,
    td_iso: str,
    target_sym: str | None,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        sym = _parse_em_symbol(row, code_keys=("SECUCODE", "SECURITY_CODE"))
        if sym is None:
            continue
        if target_sym is not None and sym != target_sym:
            continue
        row_date = _parse_em_date(row.get("TRADE_DATE"))
        if row_date is not None and row_date != td_iso:
            continue
        grouped.setdefault(_seat_group_key(row, sym), []).append(row)
    return grouped


def fetch_dragon_tiger(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
) -> DataResult:
    """获取东方财富龙虎榜每日明细及可选买卖前五营业部席位。"""
    del credential
    if params.get("start") is not None or params.get("end") is not None:
        raise ValueError("dragon_tiger 仅支持 trade_date 或 trade_date+symbol，不支持 start/end")
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None
    include_seats = _parse_bool_param(
        params.get("include_seats"),
        "include_seats",
        default=target_sym is not None,
    )

    requested_at = now_shanghai()
    base_filter = f"(TRADE_DATE='{td_iso}')"
    if target_sym is not None:
        code, _ = split_symbol(target_sym)
        base_filter += f'(SECURITY_CODE="{code}")'

    appear_rows, appear_trunc, latest_received = _fetch_report(
        _DRAGON_TIGER_APPEAR_REPORT,
        filter_expr=base_filter,
        sort_columns="BILLBOARD_NET_AMT",
        sort_types="-1",
        columns=(
            "TRADE_DATE,SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,EXPLANATION,"
            "CLOSE_PRICE,CHANGE_RATE,TURNOVERRATE,ACCUM_AMOUNT,BILLBOARD_BUY_AMT,"
            "BILLBOARD_SELL_AMT,BILLBOARD_NET_AMT,BILLBOARD_DEAL_AMT,"
            "DEAL_NET_RATIO,DEAL_AMOUNT_RATIO,FREE_MARKET_CAP,TRADE_ID"
        ),
        http=http,
    )

    parsed_appearances: list[tuple[tuple[str, str], str | None, dict[str, Any]]] = []
    filtered_non_a = 0
    for row in appear_rows:
        sym = _parse_em_symbol(row, code_keys=("SECUCODE", "SECURITY_CODE"))
        if sym is None:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        row_date = _parse_em_date(row.get("TRADE_DATE"))
        if row_date != td_iso:
            continue
        reason = _clean_text(row.get("EXPLANATION"))
        record: dict[str, Any] = {
            "symbol": sym,
            "name": _clean_text(row.get("SECURITY_NAME_ABBR")),
            "trade_date": row_date,
            "reason": reason,
            "close": _parse_em_price(row.get("CLOSE_PRICE")),
            "pct_change": _parse_em_number(row.get("CHANGE_RATE")),
            "turnover_rate": _parse_em_number(row.get("TURNOVERRATE")),
            "amount": _parse_em_number(row.get("ACCUM_AMOUNT")),
            "billboard_buy_amount": _parse_em_number(row.get("BILLBOARD_BUY_AMT")),
            "billboard_sell_amount": _parse_em_number(row.get("BILLBOARD_SELL_AMT")),
            "billboard_net_amount": _parse_em_number(row.get("BILLBOARD_NET_AMT")),
            "billboard_amount": _parse_em_number(row.get("BILLBOARD_DEAL_AMT")),
            "billboard_net_ratio_pct": _parse_em_number(row.get("DEAL_NET_RATIO")),
            "billboard_amount_ratio_pct": _parse_em_number(row.get("DEAL_AMOUNT_RATIO")),
            "float_mv": _parse_em_number(row.get("FREE_MARKET_CAP")),
            "seat_count": None,
            "inst_seat_count": None,
            "inst_buy_amount": None,
            "inst_sell_amount": None,
            "inst_net_amount": None,
            "seats": None,
        }
        parsed_appearances.append((_seat_group_key(row, sym), reason, record))

    gaps: list[Gap] = []
    seat_trunc = False
    endpoint = _DRAGON_TIGER_APPEAR_REPORT
    seat_cols = (
        "TRADE_DATE,SECUCODE,SECURITY_CODE,OPERATEDEPT_NAME,EXPLANATION,"
        "BUY,SELL,NET,TOTAL_BUYRIO,TOTAL_SELLRIO,TRADE_ID"
    )

    if include_seats and parsed_appearances:
        endpoint = (
            f"{_DRAGON_TIGER_APPEAR_REPORT}+{_DRAGON_TIGER_BUY_REPORT}+{_DRAGON_TIGER_SELL_REPORT}"
        )
        try:
            buy_rows, buy_trunc, buy_rec_at = _fetch_report(
                _DRAGON_TIGER_BUY_REPORT,
                filter_expr=base_filter,
                sort_columns="BUY",
                sort_types="-1",
                columns=seat_cols,
                http=http,
            )
            sell_rows, sell_trunc, sell_rec_at = _fetch_report(
                _DRAGON_TIGER_SELL_REPORT,
                filter_expr=base_filter,
                sort_columns="SELL",
                sort_types="-1",
                columns=seat_cols,
                http=http,
            )
            latest_received = max(latest_received, buy_rec_at, sell_rec_at)
            seat_trunc = buy_trunc or sell_trunc
        except SourceError as exc:
            gaps.append(
                Gap(
                    code=exc.code,
                    message=f"东方财富龙虎榜营业部席位查询失败: {exc.message}",
                    source=NAME,
                    symbol=target_sym,
                )
            )
        else:
            buy_grouped = _group_seat_rows(buy_rows, td_iso=td_iso, target_sym=target_sym)
            sell_grouped = _group_seat_rows(sell_rows, td_iso=td_iso, target_sym=target_sym)
            for key, reason, record in parsed_appearances:
                sym = str(record["symbol"])
                b_rows = buy_grouped.get(key)
                s_rows = sell_grouped.get(key)
                if b_rows is None and s_rows is None and key[1].startswith("tid:"):
                    fallback_key = (sym, f"reason:{reason or ''}")
                    b_rows = buy_grouped.get(fallback_key)
                    s_rows = sell_grouped.get(fallback_key)
                    if b_rows is None and s_rows is None:
                        b_rows = buy_grouped.get((sym, "reason:"))
                        s_rows = sell_grouped.get((sym, "reason:"))
                summary = _summarize_seats(b_rows or [], s_rows or [])
                record.update(summary)
                if not summary["seats"]:
                    gaps.append(
                        Gap(
                            code="NO_DATA",
                            message=f"东方财富未返回 {sym} ({td_iso}) 龙虎榜营业部席位明细",
                            source=NAME,
                            symbol=sym,
                        )
                    )

    records = [item[2] for item in parsed_appearances]
    if appear_trunc or seat_trunc:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="东方财富龙虎榜分页达到最大页数上限，结果可能被截断",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"东方财富未返回 {td_iso} 龙虎榜数据",
                source=NAME,
                symbol=target_sym,
            )
        )

    notes: list[str] = []
    if include_seats:
        notes.append(
            "龙虎榜席位汇总按 (seat_name, buy_amount, sell_amount, net_amount) 去重，"
            "避免同席位同时出现在买卖前五时重复计入机构买卖净额"
        )
    if filtered_non_a:
        notes.append(f"东方财富龙虎榜已过滤非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="dragon_tiger",
        source=NAME,
        endpoint=endpoint,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=None,
        units=units_for(_DRAGON_TIGER_FIELDS, dataset="dragon_tiger"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_margin_trading(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
) -> DataResult:
    """获取东方财富个股融资融券每日明细（RPTA_WEB_RZRQ_GGMX）。"""
    del credential
    shape, parsed = _validate_date_or_symbol_range("margin_trading", params)
    requested_at = now_shanghai()

    if shape == "by_date":
        td_iso = parsed["trade_date"].isoformat()
        target_sym: str | None = None
        filter_expr = f"(DATE='{td_iso}')"
        sort_columns = "SCODE"
        sort_types = "1"
    else:
        target_sym = parsed["symbol"]
        start_iso = parsed["start"].isoformat()
        end_iso = parsed["end"].isoformat()
        code, _ = split_symbol(target_sym)
        filter_expr = f'(SCODE="{code}")(DATE>=\'{start_iso}\')(DATE<=\'{end_iso}\')'
        sort_columns = "DATE"
        sort_types = "1"

    rows, truncated, received_at = _fetch_report(
        _MARGIN_TRADING_REPORT,
        filter_expr=filter_expr,
        sort_columns=sort_columns,
        sort_types=sort_types,
        columns=(
            "DATE,SCODE,SECUCODE,SECNAME,RZYE,RZMRE,RZCHE,RZJME,"
            "RQYE,RQYL,RQMCL,RQCHL,RZRQYE,RZYEZB"
        ),
        http=http,
    )

    records: list[dict[str, Any]] = []
    filtered_non_a = 0
    for row in rows:
        sym = _parse_em_symbol(row, code_keys=("SECUCODE", "SCODE"))
        if sym is None:
            filtered_non_a += 1
            continue
        row_date = _parse_em_date(row.get("DATE"))
        if row_date is None:
            continue
        if shape == "by_date":
            if row_date != td_iso:
                continue
        else:
            if sym != target_sym or not (start_iso <= row_date <= end_iso):
                continue

        f_buy = _parse_em_number(row.get("RZMRE"))
        f_repay = _parse_em_number(row.get("RZCHE"))
        f_net = _parse_em_number(row.get("RZJME"))
        if f_net is None:
            f_net = _diff_pair(f_buy, f_repay)

        records.append(
            {
                "symbol": sym,
                "name": _clean_text(row.get("SECNAME")),
                "trade_date": row_date,
                "financing_balance": _parse_em_number(row.get("RZYE")),
                "financing_buy": f_buy,
                "financing_repay": f_repay,
                "financing_net_buy": f_net,
                "short_balance": _parse_em_number(row.get("RQYE")),
                "short_volume": _parse_em_number(row.get("RQYL")),
                "short_sell_volume": _parse_em_number(row.get("RQMCL")),
                "short_repay_volume": _parse_em_number(row.get("RQCHL")),
                "margin_total_balance": _parse_em_number(row.get("RZRQYE")),
                "financing_mv_ratio_pct": _parse_em_number(row.get("RZYEZB")),
            }
        )

    records.sort(key=lambda r: (str(r["trade_date"]), str(r["symbol"])))

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="东方财富融资融券分页达到最大页数上限，结果可能被截断",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="东方财富未返回融资融券明细数据",
                source=NAME,
                symbol=target_sym,
            )
        )

    notes = [f"东方财富融资融券已过滤非 A 股代码 {filtered_non_a} 条"] if filtered_non_a else []
    return DataResult(
        dataset="margin_trading",
        source=NAME,
        endpoint=_MARGIN_TRADING_REPORT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_MARGIN_TRADING_FIELDS, dataset="margin_trading"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def _fetch_mutual_channels(
    channels: tuple[str, str],
    *,
    shape: str,
    parsed: dict[str, Any],
    http: Callable[..., tuple[bytes, datetime]] | None,
) -> tuple[dict[str, dict[str, dict[str, Any]]], bool, datetime]:
    if shape == "by_date":
        td_iso = parsed["trade_date"].isoformat()
        date_filter = f"(TRADE_DATE='{td_iso}')"
        start_iso, end_iso = td_iso, td_iso
    else:
        start_iso = parsed["start"].isoformat()
        end_iso = parsed["end"].isoformat()
        date_filter = f"(TRADE_DATE>='{start_iso}')(TRADE_DATE<='{end_iso}')"

    by_date: dict[str, dict[str, dict[str, Any]]] = {}
    any_truncated = False
    latest_received: datetime | None = None
    sh_code, sz_code = channels

    for side_key, mutual_type in (("sh", sh_code), ("sz", sz_code)):
        rows, trunc, rec_at = _fetch_report(
            _MUTUAL_DEAL_REPORT,
            filter_expr=f'(MUTUAL_TYPE="{mutual_type}"){date_filter}',
            sort_columns="TRADE_DATE",
            sort_types="1",
            columns="MUTUAL_TYPE,TRADE_DATE,NET_DEAL_AMT,BUY_AMT,SELL_AMT,DEAL_AMT",
            http=http,
        )
        latest_received = rec_at if latest_received is None else max(latest_received, rec_at)
        if trunc:
            any_truncated = True
        for row in rows:
            row_date = _parse_em_date(row.get("TRADE_DATE"))
            if row_date is None or not (start_iso <= row_date <= end_iso):
                continue
            by_date.setdefault(row_date, {})[side_key] = row

    assert latest_received is not None
    return by_date, any_truncated, latest_received


def _parse_mutual_channel_values(
    sh_row: dict[str, Any] | None,
    sz_row: dict[str, Any] | None,
    *,
    include_net_buy: bool,
) -> tuple[dict[str, float | None], bool]:
    """解析单个交易日沪/深双边通道的成交额与可选净买入/买卖额（原值百万换算 ×1,000,000）。"""
    sh_turnover = (
        _parse_em_number(sh_row.get("DEAL_AMT"), multiplier=_MILLION_MULTIPLIER)
        if sh_row is not None
        else None
    )
    sz_turnover = (
        _parse_em_number(sz_row.get("DEAL_AMT"), multiplier=_MILLION_MULTIPLIER)
        if sz_row is not None
        else None
    )
    total_turnover = _sum_pair(sh_turnover, sz_turnover)

    if include_net_buy:
        sh_net = (
            _parse_em_number(sh_row.get("NET_DEAL_AMT"), multiplier=_MILLION_MULTIPLIER)
            if sh_row is not None
            else None
        )
        sz_net = (
            _parse_em_number(sz_row.get("NET_DEAL_AMT"), multiplier=_MILLION_MULTIPLIER)
            if sz_row is not None
            else None
        )
        total_net = _sum_pair(sh_net, sz_net)
        sh_buy = (
            _parse_em_number(sh_row.get("BUY_AMT"), multiplier=_MILLION_MULTIPLIER)
            if sh_row is not None
            else None
        )
        sh_sell = (
            _parse_em_number(sh_row.get("SELL_AMT"), multiplier=_MILLION_MULTIPLIER)
            if sh_row is not None
            else None
        )
        sz_buy = (
            _parse_em_number(sz_row.get("BUY_AMT"), multiplier=_MILLION_MULTIPLIER)
            if sz_row is not None
            else None
        )
        sz_sell = (
            _parse_em_number(sz_row.get("SELL_AMT"), multiplier=_MILLION_MULTIPLIER)
            if sz_row is not None
            else None
        )
    else:
        sh_net = sz_net = total_net = None
        sh_buy = sh_sell = sz_buy = sz_sell = None

    partial = (
        (sh_row is None) != (sz_row is None)
        or (sh_turnover is None) != (sz_turnover is None)
        or (include_net_buy and (sh_net is None) != (sz_net is None))
    )
    values = {
        "sh_net_buy": sh_net,
        "sz_net_buy": sz_net,
        "total_net_buy": total_net,
        "sh_buy_amount": sh_buy,
        "sh_sell_amount": sh_sell,
        "sz_buy_amount": sz_buy,
        "sz_sell_amount": sz_sell,
        "sh_turnover": sh_turnover,
        "sz_turnover": sz_turnover,
        "total_turnover": total_turnover,
    }
    return values, partial


def fetch_northbound_flow(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
) -> DataResult:
    """获取东方财富沪深股通北向资金（严格执行 2024-08-19 披露制度切换口径）。"""
    del credential
    shape, parsed = _validate_date_or_range("northbound_flow", params)
    requested_at = now_shanghai()

    by_date, truncated, received_at = _fetch_mutual_channels(
        _NORTHBOUND_CHANNELS,
        shape=shape,
        parsed=parsed,
        http=http,
    )

    records: list[dict[str, Any]] = []
    partial_channel_dates: list[str] = []
    for td_iso in sorted(by_date):
        entry = by_date[td_iso]
        era = "net_buy" if td_iso < _NORTHBOUND_TURNOVER_CUTOVER else "turnover"
        values, partial = _parse_mutual_channel_values(
            entry.get("sh"),
            entry.get("sz"),
            include_net_buy=(era == "net_buy"),
        )
        if partial:
            partial_channel_dates.append(td_iso)
        records.append({"trade_date": td_iso, "disclosure_era": era, **values})

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="东方财富北向资金分页达到最大页数上限，结果可能被截断",
                source=NAME,
            )
        )
    if partial_channel_dates:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=(
                    f"北向资金存在单边渠道缺失日期（{', '.join(partial_channel_dates[:5])}），"
                    "对应合计字段保持 None"
                ),
                source=NAME,
            )
        )
    if not records:
        gaps.append(Gap(code="NO_DATA", message="东方财富未返回北向资金数据", source=NAME))

    notes = [
        f"港交所自 {_NORTHBOUND_TURNOVER_CUTOVER} 起停止披露北向每日净买入，"
        "该日及之后净买入/买卖额字段严格保持 None，成交总额仅取自 DEAL_AMT"
    ]
    return DataResult(
        dataset="northbound_flow",
        source=NAME,
        endpoint=_MUTUAL_DEAL_REPORT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_NORTHBOUND_FLOW_FIELDS, dataset="northbound_flow"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_southbound_flow(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
) -> DataResult:
    """获取东方财富港股通南向资金每日净买入与成交额（原生百万港元转 HKD）。"""
    del credential
    shape, parsed = _validate_date_or_range("southbound_flow", params)
    requested_at = now_shanghai()

    by_date, truncated, received_at = _fetch_mutual_channels(
        _SOUTHBOUND_CHANNELS,
        shape=shape,
        parsed=parsed,
        http=http,
    )

    records: list[dict[str, Any]] = []
    partial_channel_dates: list[str] = []
    for td_iso in sorted(by_date):
        entry = by_date[td_iso]
        values, partial = _parse_mutual_channel_values(
            entry.get("sh"),
            entry.get("sz"),
            include_net_buy=True,
        )
        if partial:
            partial_channel_dates.append(td_iso)
        records.append({"trade_date": td_iso, **values})

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="东方财富南向资金分页达到最大页数上限，结果可能被截断",
                source=NAME,
            )
        )
    if partial_channel_dates:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=(
                    f"南向资金存在单边渠道缺失日期（{', '.join(partial_channel_dates[:5])}），"
                    "对应合计字段保持 None"
                ),
                source=NAME,
            )
        )
    if not records:
        gaps.append(Gap(code="NO_DATA", message="东方财富未返回南向资金数据", source=NAME))

    notes = ["南向港股通资金口径为港元（HKD），由东方财富百万港元原值 ×1,000,000 换算，不做汇率折算"]
    return DataResult(
        dataset="southbound_flow",
        source=NAME,
        endpoint=_MUTUAL_DEAL_REPORT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_SOUTHBOUND_FLOW_FIELDS, dataset="southbound_flow"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_block_trades(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
) -> DataResult:
    """获取东方财富 A 股大宗交易明细（RPT_DATA_BLOCKTRADE，过滤可转债/基金）。"""
    del credential
    shape, parsed = _validate_date_or_symbol_range("block_trades", params)
    requested_at = now_shanghai()

    if shape == "by_date":
        td_iso = parsed["trade_date"].isoformat()
        target_sym: str | None = None
        filter_expr = f"(TRADE_DATE='{td_iso}')"
        sort_columns = "DEAL_AMT"
        sort_types = "-1"
    else:
        target_sym = parsed["symbol"]
        start_iso = parsed["start"].isoformat()
        end_iso = parsed["end"].isoformat()
        code, _ = split_symbol(target_sym)
        filter_expr = f'(SECURITY_CODE="{code}")(TRADE_DATE>=\'{start_iso}\')(TRADE_DATE<=\'{end_iso}\')'
        sort_columns = "TRADE_DATE,DEAL_AMT"
        sort_types = "-1,-1"

    rows, truncated, received_at = _fetch_report(
        _BLOCK_TRADE_REPORT,
        filter_expr=filter_expr,
        sort_columns=sort_columns,
        sort_types=sort_types,
        columns=(
            "TRADE_DATE,SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,"
            "DEAL_PRICE,CLOSE_PRICE,PREMIUM_RATIO,DEAL_VOLUME,DEAL_AMT,"
            "BUYER_NAME,SELLER_NAME"
        ),
        http=http,
    )

    records: list[dict[str, Any]] = []
    filtered_non_a = 0
    for row in rows:
        sym = _parse_em_symbol(row, code_keys=("SECUCODE", "SECURITY_CODE"))
        if sym is None:
            filtered_non_a += 1
            continue
        row_date = _parse_em_date(row.get("TRADE_DATE"))
        if row_date is None:
            continue
        if shape == "by_date":
            if row_date != td_iso:
                continue
        else:
            if sym != target_sym or not (start_iso <= row_date <= end_iso):
                continue

        records.append(
            {
                "symbol": sym,
                "name": _clean_text(row.get("SECURITY_NAME_ABBR")),
                "trade_date": row_date,
                "deal_price": _parse_em_price(row.get("DEAL_PRICE")),
                "close": _parse_em_price(row.get("CLOSE_PRICE")),
                "premium_pct": _parse_em_number(row.get("PREMIUM_RATIO"), multiplier=100),
                "volume": _parse_em_number(row.get("DEAL_VOLUME")),
                "amount": _parse_em_number(row.get("DEAL_AMT")),
                "buyer_seat": _clean_text(row.get("BUYER_NAME")),
                "seller_seat": _clean_text(row.get("SELLER_NAME")),
            }
        )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="东方财富大宗交易分页达到最大页数上限，结果可能被截断",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="东方财富未返回大宗交易明细数据",
                source=NAME,
                symbol=target_sym,
            )
        )

    notes = [f"东方财富大宗交易已过滤非 A 股代码 {filtered_non_a} 条"] if filtered_non_a else []
    return DataResult(
        dataset="block_trades",
        source=NAME,
        endpoint=_BLOCK_TRADE_REPORT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_BLOCK_TRADES_FIELDS, dataset="block_trades"),
        records=records,
        gaps=gaps,
        notes=notes,
    )
