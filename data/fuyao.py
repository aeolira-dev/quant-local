"""同花顺扶摇数据源适配器。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import time as time_mod
from typing import Any, Callable
from urllib.parse import urlencode

from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import DataResult, Gap
from data.adjust import apply_events
from data.fields import (
    AUCTION_STAGES,
    BOARD_TYPES,
    LIMIT_POOL_TYPES,
    missing_field_gaps,
    normalize_board_code,
    parse_clock_time,
    parse_compact_date,
    parse_int,
    parse_iso_date,
    parse_number,
    parse_price,
    units_for,
)
from data.http import SourceError, decode_json, fetch, resolve_service_endpoint

NAME = "fuyao"
CREDENTIAL = "FUYAO_API_KEY"

_DEFAULT_BASE_URL = "https://fuyao.aicubes.cn"
_BASE_URL = _DEFAULT_BASE_URL
_SNAPSHOT_ENDPOINT = "/api/a-share/prices/snapshot"
_INDEX_SNAPSHOT_ENDPOINT = "/api/a-share-index/prices/snapshot"
_INDEX_HIST_ENDPOINT = "/api/a-share-index/prices/historical"
_INDEX_HIST_BATCH_ENDPOINT = "/api/a-share-index/prices/historical-batch"
_THS_INDEX_LIST_ENDPOINT = "/api/a-share-index/catalog/ths-index-list"
_THS_STOCK_LIST_ENDPOINT = "/api/a-share-index/constituents/ths-stock-list"
_THS_INDEX_BY_STOCK_ENDPOINT = "/api/a-share-index/constituents/ths-index-list-by-stock"
_LIMIT_UP_POOL_ENDPOINT = "/api/a-share/special-data/limit-up-pool"
_LIMIT_DOWN_POOL_ENDPOINT = "/api/a-share/special-data/limit-down-pool"
_LIMIT_BREAK_POOL_ENDPOINT = "/api/a-share/special-data/limit-break-pool"
_LIMIT_UP_STATS_ENDPOINT = "/api/a-share/special-data/limit-up-statistics"
_AUCTION_SNAPSHOT_ENDPOINT = "/api/a-share/auction/snapshot"
_CALENDAR_ENDPOINT = "/api/a-share/calendar/trading-days"
_TICKERS_LIST_ENDPOINT = "/api/meta/tickers/list"
_HIST_BATCH_ENDPOINT = "/api/a-share/prices/historical-batch"
_CORP_ACTIONS_ENDPOINT = "/api/a-share/corporate-actions/adjustment-factors"
_DUMP_URL_TEMPLATE = "/api/dump/market-dumps/{kind}/download-url"
_DUMP_KINDS = ("daily-k", "daily-k-10d", "adjustment-factors")

_QUOTE_BATCH_SIZE = 100
_HIST_BATCH_SIZE = 10
_MEMBER_BATCH_SIZE = 100
_INDEX_SNAPSHOT_BATCH_SIZE = 200
_INDEX_HIST_BATCH_SIZE = 10
_LIMIT_POOL_PAGE_SIZE = 200
_LIMIT_POOL_MAX_PAGES = 30
_AUCTION_BATCH_SIZE = 100
_TICKERS_PAGE_LIMIT = 10000
_MIN_INTERVAL_SEC = 0.06

_BOARD_TYPE_TO_TAG: dict[str, str] = {
    "concept": "cn_concept",
    "industry": "industry",
    "region": "region",
    "feature": "tszs",
}
_TAG_TO_BOARD_TYPE: dict[str, str] = {v: k for k, v in _BOARD_TYPE_TO_TAG.items()}

_QUOTE_FIELDS = frozenset(
    {"symbol", "last", "prev_close", "open", "high", "low", "volume", "amount", "pct_change"}
)
_STOCK_LIST_FIELDS = frozenset({"symbol", "name"})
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
        "adj_factor",
    }
)
_CONCEPT_LIST_FIELDS = frozenset({"board_code", "board_name", "board_type", "taxonomy"})
_CONCEPT_MEMBERS_BY_CONCEPT_FIELDS = frozenset({"board_code", "taxonomy", "symbol", "name"})
_CONCEPT_MEMBERS_BY_SYMBOLS_FIELDS = frozenset(
    {"board_code", "board_name", "board_type", "taxonomy", "symbol"}
)
_CONCEPT_MEMBERS_PROVIDES_FIELDS = (
    _CONCEPT_MEMBERS_BY_CONCEPT_FIELDS | _CONCEPT_MEMBERS_BY_SYMBOLS_FIELDS
)
_BOARD_INDEX_SNAPSHOT_FIELDS = frozenset(
    {"board_code", "last", "prev_close", "open", "high", "low", "volume", "amount", "pct_change"}
)
_BOARD_INDEX_BARS_FIELDS = frozenset(
    {
        "board_code",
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
_LIMIT_UP_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "trade_date",
        "pool_type",
        "close",
        "pct_change",
        "seal_amount",
        "max_seal_amount",
        "first_limit_time",
        "open_times",
        "limit_times",
        "limit_stat_text",
        "limit_reason",
        "is_st",
        "is_new",
    }
)
_LIMIT_DOWN_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "trade_date",
        "pool_type",
        "close",
        "pct_change",
        "turnover_rate",
        "first_limit_time",
        "last_limit_time",
    }
)
_LIMIT_BREAK_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "trade_date",
        "pool_type",
        "close",
        "pct_change",
        "amount",
        "turnover_rate",
        "first_limit_time",
        "last_limit_time",
        "open_times",
    }
)
_LIMIT_POOL_ALL_FIELDS = _LIMIT_UP_FIELDS | _LIMIT_DOWN_FIELDS | _LIMIT_BREAK_FIELDS
_LIMIT_STATS_FIELDS = frozenset(
    {
        "trade_date",
        "seal_rate_pct",
        "limit_up_count",
        "limit_break_count",
        "touched_limit_up_count",
        "one_board_count",
        "two_board_count",
        "three_board_count",
        "four_board_count",
        "five_plus_board_count",
        "two_board_promo_pct",
        "three_board_promo_pct",
        "four_board_promo_pct",
        "five_plus_promo_pct",
        "max_board_height",
    }
)
_AUCTION_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "auction_price",
        "auction_pct",
        "auction_volume",
        "auction_amount",
        "auction_unmatched",
        "auction_turnover_pct",
        "auction_yesterday_ratio_pct",
        "auction_volume_ratio",
        "prev_close",
        "open",
        "last",
        "float_mv",
        "auction_phase",
        "data_status",
    }
)

PROVIDES: dict[str, dict[str, Any]] = {
    "trade_calendar": {
        "shapes": ("range",),
        "fields": frozenset({"trade_date"}),
    },
    "market_snapshot": {
        "shapes": ("all",),
        "fields": _QUOTE_FIELDS,
    },
    "realtime_quote": {
        "shapes": ("by_symbols",),
        "fields": _QUOTE_FIELDS,
    },
    "stock_list": {
        "shapes": ("all",),
        "fields": _STOCK_LIST_FIELDS,
    },
    "daily_bars": {
        "shapes": ("by_symbol", "by_symbols"),
        "fields": _DAILY_FIELDS,
    },
    "concept_list": {
        "shapes": ("all",),
        "fields": _CONCEPT_LIST_FIELDS,
    },
    "concept_members": {
        "shapes": ("by_concept", "by_symbols"),
        "fields": _CONCEPT_MEMBERS_PROVIDES_FIELDS,
    },
    "board_index_snapshot": {
        "shapes": ("by_symbols",),
        "fields": _BOARD_INDEX_SNAPSHOT_FIELDS,
    },
    "board_index_bars": {
        "shapes": ("by_symbol", "by_symbols"),
        "fields": _BOARD_INDEX_BARS_FIELDS,
    },
    "limit_pool": {
        "shapes": ("by_date",),
        "fields": _LIMIT_POOL_ALL_FIELDS,
    },
    "limit_stats": {
        "shapes": ("by_date",),
        "fields": _LIMIT_STATS_FIELDS,
    },
    "auction_snapshot": {
        "shapes": ("by_symbols",),
        "fields": _AUCTION_FIELDS,
    },
}


def _require_credential(credential: str | None) -> str:
    if not credential or not credential.strip():
        raise SourceError("MISSING_CREDENTIAL", f"缺少扶摇凭据 {CREDENTIAL}")
    return credential.strip()


def _map_fuyao_error(code: int, message: str | None) -> SourceError:
    detail = f" ({message})" if message else ""
    if code in (2001, 2003, 2004):
        return SourceError("ACCESS_DENIED", f"扶摇鉴权或权限错误 code={code}{detail}")
    if code in (4001, 429):
        return SourceError("RATE_LIMITED", f"扶摇请求限流 code={code}{detail}")
    if code in (1001, 1002, 1003, 1004, 3001, 3004):
        return SourceError("INVALID_REQUEST", f"扶摇请求参数错误 code={code}{detail}")
    if code in (3002, 5001, 5002, 5003):
        return SourceError("SOURCE_UNAVAILABLE", f"扶摇服务暂不可用 code={code}{detail}")
    return SourceError("SOURCE_RESPONSE", f"扶摇返回未知错误 code={code}{detail}")


def _parse_timestamp_ms(value: Any) -> datetime | None:
    if value is None:
        return None
    if type(value) is not int:
        raise SourceError("SOURCE_RESPONSE", f"扶摇时间戳格式无效: {value!r}")
    try:
        return datetime.fromtimestamp(value / 1000.0, tz=SHANGHAI)
    except (OverflowError, OSError, ValueError) as exc:
        raise SourceError("SOURCE_RESPONSE", f"扶摇时间戳越界: {value!r}") from exc


def _call_fuyao_raw(
    endpoint: str,
    query: dict[str, Any] | None,
    credential: str,
    http: Callable[..., tuple[bytes, datetime]],
    *,
    min_interval: float = 0.0,
) -> tuple[dict[str, Any], datetime]:
    qs = f"?{urlencode(query)}" if query else ""
    base_url = resolve_service_endpoint("fuyao", "FUYAO_BASE_URL", _BASE_URL, _DEFAULT_BASE_URL)
    url = f"{base_url}{endpoint}{qs}"
    raw, received_at = http(
        url,
        headers={"X-api-key": credential, "Accept": "application/json"},
        min_interval=min_interval,
    )
    payload = decode_json(raw)
    if not isinstance(payload, dict) or type(payload.get("code")) is not int:
        raise SourceError("SOURCE_RESPONSE", "扶摇返回体结构无效")
    if payload["code"] != 0:
        raise _map_fuyao_error(payload["code"], payload.get("message"))
    data = payload.get("data")
    if not isinstance(data, dict):
        raise SourceError("SOURCE_RESPONSE", "扶摇 data 结构无效")
    return data, received_at


def _call_fuyao(
    endpoint: str,
    query: dict[str, Any],
    credential: str,
    http: Callable[..., tuple[bytes, datetime]],
    *,
    min_interval: float = 0.0,
) -> tuple[dict[str, Any], datetime]:
    data, received_at = _call_fuyao_raw(
        endpoint, query, credential, http, min_interval=min_interval
    )
    if not isinstance(data.get("item"), list):
        raise SourceError("SOURCE_RESPONSE", "扶摇 data.item 结构无效")
    return data, received_at


def _row_to_quote_record(dataset: str, row: dict[str, Any]) -> dict[str, Any]:
    raw_code = row.get("thscode")
    if not isinstance(raw_code, str) or not raw_code.strip():
        raise SourceError("SOURCE_RESPONSE", "扶摇行情行缺少 thscode")
    try:
        symbol = normalize_symbol(raw_code)
    except ValueError as exc:
        raise SourceError("SOURCE_RESPONSE", f"扶摇 thscode 无法识别: {raw_code!r}") from exc

    record: dict[str, Any] = {
        "symbol": symbol,
        "name": None,
        "last": parse_price(row.get("last_price")),
        "prev_close": parse_price(row.get("prev_price")),
        "open": parse_price(row.get("open_price")),
        "high": parse_price(row.get("high_price")),
        "low": parse_price(row.get("low_price")),
        "volume": parse_number(row.get("volume")),
        "amount": parse_number(row.get("turnover")),
        "pct_change": parse_number(row.get("price_change_ratio_pct")),
        "turnover_rate": None,
        "total_mv": None,
        "float_mv": None,
    }
    if dataset == "realtime_quote":
        record.update(
            {
                "limit_up": None,
                "limit_down": None,
                "bid1": None,
                "bid1_volume": None,
                "ask1": None,
                "ask1_volume": None,
                "observed_at": None,
            }
        )
    return record


def fetch_market_snapshot(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取全市场最新快照（limit=6000 单请求）。"""
    del params
    key = _require_credential(credential)
    requested_at = now_shanghai()
    data, received_at = _call_fuyao(_SNAPSHOT_ENDPOINT, {"limit": 6000}, key, http)

    total = data.get("total")
    if type(total) is not int or total < 0:
        raise SourceError("SOURCE_RESPONSE", f"扶摇快照 total 字段无效: {total!r}")

    as_of = _parse_timestamp_ms(data.get("timestamp"))
    records: list[dict[str, Any]] = []
    for row in data["item"]:
        if not isinstance(row, dict):
            raise SourceError("SOURCE_RESPONSE", "扶摇快照行不是对象")
        records.append(_row_to_quote_record("market_snapshot", row))

    gaps = missing_field_gaps("market_snapshot", _QUOTE_FIELDS, NAME)
    if total > len(records):
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message=f"扶摇快照声明总数 {total}，实际返回 {len(records)} 条",
                source=NAME,
            )
        )
    if not records:
        gaps.append(Gap(code="NO_DATA", message="扶摇未返回快照记录", source=NAME))

    return DataResult(
        dataset="market_snapshot",
        source=NAME,
        endpoint=_SNAPSHOT_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=as_of,
        units=units_for(_QUOTE_FIELDS),
        records=records,
        gaps=gaps,
    )


def fetch_realtime_quote(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """按标的代码分批（每批最多 100 只）获取扶摇实时快照。"""
    raw_symbols = params.get("symbols")
    if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
        raise ValueError("realtime_quote 需要非空的 symbols 列表")
    symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))

    key = _require_credential(credential)
    requested_at = now_shanghai()
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None

    for offset in range(0, len(symbols), _QUOTE_BATCH_SIZE):
        batch = symbols[offset : offset + _QUOTE_BATCH_SIZE]
        data, received_at = _call_fuyao(
            _SNAPSHOT_ENDPOINT,
            {"thscodes": ",".join(batch)},
            key,
            http,
        )
        latest_received = received_at
        batch_as_of = _parse_timestamp_ms(data.get("timestamp"))
        if batch_as_of is not None and (latest_as_of is None or batch_as_of > latest_as_of):
            latest_as_of = batch_as_of
        for row in data["item"]:
            if not isinstance(row, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇报价行不是对象")
            rec = _row_to_quote_record("realtime_quote", row)
            seen.add(rec["symbol"])
            records.append(rec)

    gaps = missing_field_gaps("realtime_quote", _QUOTE_FIELDS, NAME)
    for sym in symbols:
        if sym not in seen:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="扶摇未返回该标的实时报价",
                    source=NAME,
                    symbol=sym,
                )
            )

    return DataResult(
        dataset="realtime_quote",
        source=NAME,
        endpoint=_SNAPSHOT_ENDPOINT,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_QUOTE_FIELDS),
        records=records,
        gaps=gaps,
    )


def fetch_trade_calendar(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取扶摇 A 股交易日历（仅开市日）。"""
    start_date = parse_iso_date(params.get("start"), "start")
    end_date = parse_iso_date(params.get("end"), "end")
    if start_date > end_date:
        raise ValueError("start 不能晚于 end")

    key = _require_credential(credential)
    requested_at = now_shanghai()
    data, received_at = _call_fuyao(
        _CALENDAR_ENDPOINT,
        {
            "start_date": start_date.strftime("%Y%m%d"),
            "end_date": end_date.strftime("%Y%m%d"),
        },
        key,
        http,
    )

    as_of = _parse_timestamp_ms(data.get("timestamp"))
    dates: set[str] = set()
    for row in data["item"]:
        if not isinstance(row, dict):
            raise SourceError("SOURCE_RESPONSE", "扶摇日历行不是对象")
        iso_day = parse_compact_date(row.get("date"))
        if start_date.isoformat() <= iso_day <= end_date.isoformat():
            dates.add(iso_day)

    records = [{"trade_date": d} for d in sorted(dates)]
    gaps: list[Gap] = []
    if not records:
        gaps.append(Gap(code="NO_DATA", message="查询区间内扶摇未返回交易日", source=NAME))

    return DataResult(
        dataset="trade_calendar",
        source=NAME,
        endpoint=_CALENDAR_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=as_of,
        units=units_for(("trade_date",)),
        records=records,
        gaps=gaps,
    )


def fetch_stock_list(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """分页获取扶摇在市 A 股列表（不含行业与上市日）。"""
    del params
    key = _require_credential(credential)
    requested_at = now_shanghai()
    today_iso = requested_at.date().isoformat()

    offset = 0
    records: list[dict[str, Any]] = []
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None
    filtered_non_a = 0
    filtered_delisted = 0

    while True:
        data, received_at = _call_fuyao(
            _TICKERS_LIST_ENDPOINT,
            {"asset_type": "a-share", "limit": _TICKERS_PAGE_LIMIT, "offset": offset},
            key,
            http,
            min_interval=_MIN_INTERVAL_SEC,
        )
        latest_received = received_at
        page_as_of = _parse_timestamp_ms(data.get("timestamp"))
        if page_as_of is not None:
            latest_as_of = page_as_of
        items = data["item"]

        for row in items:
            if not isinstance(row, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇代码表行不是对象")
            raw_code = str(row.get("thscode") or "").strip()
            try:
                sym = normalize_symbol(raw_code)
            except ValueError:
                filtered_non_a += 1
                continue
            end_raw = row.get("end_date")
            if isinstance(end_raw, str) and end_raw.strip():
                end_iso = parse_iso_date(end_raw, "end_date").isoformat()
                if end_iso <= today_iso:
                    filtered_delisted += 1
                    continue
            name_raw = row.get("name")
            records.append(
                {
                    "symbol": sym,
                    "name": (
                        str(name_raw).strip()
                        if isinstance(name_raw, str) and name_raw.strip()
                        else None
                    ),
                    "industry": None,
                    "list_date": None,
                }
            )

        if len(items) < _TICKERS_PAGE_LIMIT:
            break
        offset += _TICKERS_PAGE_LIMIT

    gaps = missing_field_gaps("stock_list", _STOCK_LIST_FIELDS, NAME)
    if not records:
        gaps.append(Gap(code="NO_DATA", message="扶摇未返回在市 A 股列表", source=NAME))

    notes: list[str] = []
    if filtered_non_a or filtered_delisted:
        notes.append(
            f"扶摇标的列表已过滤：非 A 股代码 {filtered_non_a} 条，已退市 {filtered_delisted} 条"
        )

    return DataResult(
        dataset="stock_list",
        source=NAME,
        endpoint=_TICKERS_LIST_ENDPOINT,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_STOCK_LIST_FIELDS),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_daily_bars(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取扶摇未复权日线并用除权事件流推算相对后复权因子。"""
    if "trade_date" in params and params.get("trade_date") is not None:
        raise SourceError("CAPABILITY_UNAVAILABLE", "扶摇 REST 日线不支持按交易日取全市场")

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
    if (end_d - start_d) > timedelta(days=3653):
        raise ValueError("扶摇历史 K 线查询跨度不能超过 10 年")

    key = _require_credential(credential)
    requested_at = now_shanghai()
    exclude_today = requested_at.time() < time(15, 0)
    today_iso = requested_at.date().isoformat()
    start_ms = int(datetime.combine(start_d, time.min, SHANGHAI).timestamp() * 1000)
    end_ms = int(datetime.combine(end_d, time.max, SHANGHAI).timestamp() * 1000)

    bars_by_sym: dict[str, list[dict[str, Any]]] = {}
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None
    excluded_today = False

    for offset in range(0, len(symbols), _HIST_BATCH_SIZE):
        batch = symbols[offset : offset + _HIST_BATCH_SIZE]
        data, received_at = _call_fuyao(
            _HIST_BATCH_ENDPOINT,
            {
                "thscodes": ",".join(batch),
                "interval": "1d",
                "start": start_ms,
                "end": end_ms,
                "adjust": "none",
            },
            key,
            http,
            min_interval=_MIN_INTERVAL_SEC,
        )
        latest_received = received_at
        for group in data["item"]:
            if not isinstance(group, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇批量日线分组不是对象")
            raw_code = str(group.get("thscode") or "")
            try:
                sym = normalize_symbol(raw_code)
            except ValueError:
                continue
            grp_ts = _parse_timestamp_ms(group.get("timestamp"))
            if grp_ts is not None and (latest_as_of is None or grp_ts > latest_as_of):
                latest_as_of = grp_ts
            raw_items = group.get("item")
            if not isinstance(raw_items, list):
                raise SourceError("SOURCE_RESPONSE", f"扶摇批量日线 {sym} item 结构无效")
            sym_bars: list[dict[str, Any]] = []
            for row in raw_items:
                if not isinstance(row, dict):
                    raise SourceError("SOURCE_RESPONSE", "扶摇日线记录不是对象")
                dt = _parse_timestamp_ms(row.get("date_ms"))
                if dt is None:
                    raise SourceError("SOURCE_RESPONSE", "扶摇日线记录缺少 date_ms")
                day_iso = dt.date().isoformat()
                if exclude_today and day_iso == today_iso:
                    excluded_today = True
                    continue
                if not (start_d.isoformat() <= day_iso <= end_d.isoformat()):
                    continue
                sym_bars.append(
                    {
                        "symbol": sym,
                        "trade_date": day_iso,
                        "open": parse_price(row.get("open_price")),
                        "high": parse_price(row.get("high_price")),
                        "low": parse_price(row.get("low_price")),
                        "close": parse_price(row.get("close_price")),
                        "volume": parse_number(row.get("volume")),
                        "amount": parse_number(row.get("turnover")),
                    }
                )
            if sym_bars:
                bars_by_sym[sym] = sym_bars

    records: list[dict[str, Any]] = []
    gaps: list[Gap] = []
    skipped_total = 0

    for sym in symbols:
        sym_bars = bars_by_sym.get(sym)
        if not sym_bars:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="扶摇未返回该标的区间日线数据",
                    source=NAME,
                    symbol=sym,
                )
            )
            continue

        try:
            ev_data, ev_received = _call_fuyao(
                _CORP_ACTIONS_ENDPOINT,
                {
                    "thscode": sym,
                    "from": start_d.isoformat(),
                    "to": end_d.isoformat(),
                },
                key,
                http,
                min_interval=_MIN_INTERVAL_SEC,
            )
            ev_items = ev_data["item"]
        except SourceError as exc:
            if exc.code == "SOURCE_UNAVAILABLE" and "code=3002" in exc.message and "no adjustment events" in exc.message.lower():
                ev_items = []
                ev_received = now_shanghai()
            else:
                raise
        latest_received = ev_received
        events: list[dict[str, Any]] = []
        for ev in ev_items:
            if not isinstance(ev, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇除权事件记录不是对象")
            ex_dt = _parse_timestamp_ms(ev.get("ex_date_ms"))
            if ex_dt is None:
                raise SourceError("SOURCE_RESPONSE", "扶摇除权事件缺少 ex_date_ms")
            events.append(
                {
                    "ex_date": ex_dt.date().isoformat(),
                    "dividend_per_share": parse_number(ev.get("dividend_per_share")) or 0.0,
                    "per_share_bonus": parse_number(ev.get("per_share_bonus")) or 0.0,
                    "allotment_ratio": parse_number(ev.get("allotment_ratio")) or 0.0,
                    "allotment_price": parse_number(ev.get("allotment_price")) or 0.0,
                }
            )

        adjusted_bars, skipped = apply_events(sym_bars, events)
        skipped_total += skipped
        records.extend(adjusted_bars)

    notes = ["扶摇 REST 日线每只股票额外请求一次除权事件，全市场批量请优先使用本地历史库"]
    if excluded_today:
        notes.append("当日尚未收盘，已排除当日盘中 K 线")
    if skipped_total:
        notes.append(f"有 {skipped_total} 条除权事件因缺少前置收盘价已跳过")

    return DataResult(
        dataset="daily_bars",
        source=NAME,
        endpoint=_HIST_BATCH_ENDPOINT,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_DAILY_FIELDS),
        records=records,
        gaps=gaps,
        notes=notes,
    )


DEFAULT_INDEX_NAMES: dict[str, str] = {
    "000001.SH": "上证指数",
    "399001.SZ": "深证成指",
    "399006.SZ": "创业板指",
    "000300.SH": "沪深300",
}


def fetch_index_snapshot(
    index_names: dict[str, str] | None = None,
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> tuple[list[dict[str, Any]], datetime | None, list[Gap]]:
    """获取主要市场指数最新点位与涨跌幅快照。"""
    names = dict(index_names or DEFAULT_INDEX_NAMES)
    key = _require_credential(credential)
    codes = list(names)
    data, _ = _call_fuyao(_INDEX_SNAPSHOT_ENDPOINT, {"thscodes": ",".join(codes)}, key, http)
    as_of = _parse_timestamp_ms(data.get("timestamp"))
    gaps: list[Gap] = []
    by_code: dict[str, dict[str, Any]] = {}

    for row in data["item"]:
        if not isinstance(row, dict):
            continue
        code = str(row.get("thscode") or "").strip()
        if code not in names or code in by_code:
            continue
        last = parse_price(row.get("last_price"))
        pct = parse_number(row.get("price_change_ratio_pct"))
        prev = parse_price(row.get("prev_price"))
        if pct is None and last is not None and prev is not None and prev > 0:
            pct = (last / prev - 1.0) * 100.0
        by_code[code] = {
            "symbol": code,
            "name": names[code],
            "last": last,
            "change_pct": pct,
        }

    for code, label in names.items():
        if code not in by_code:
            gaps.append(Gap(code="NO_DATA", message=f"扶摇未返回指数 {code}（{label}）行情", source=NAME, symbol=code))

    ordered = [by_code[c] for c in codes if c in by_code]
    return ordered, as_of, gaps


def dump_download_url(
    kind: str,
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> str:
    """获取扶摇全市场 Parquet 导出短时预签名下载链接。"""
    if kind not in _DUMP_KINDS:
        raise ValueError(f"未知扶摇整库导出类型: {kind!r}")
    key = _require_credential(credential)
    endpoint = _DUMP_URL_TEMPLATE.format(kind=kind)
    data, _ = _call_fuyao_raw(endpoint, None, key, http)
    url = data.get("presigned_url")
    if not isinstance(url, str) or not url.strip():
        raise SourceError("SOURCE_RESPONSE", "扶摇下载链接接口未返回 presigned_url")
    return url.strip()


def _clean_text(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return None


def _parse_optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise SourceError("SOURCE_RESPONSE", f"预期布尔类型，收到: {value!r}")


def _rolling_five_years_ago(today: date) -> date:
    try:
        return today.replace(year=today.year - 5)
    except ValueError:
        return date(today.year - 5, 2, 28)


def fetch_concept_list(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取扶摇同花顺概念/行业/地域/特色板块目录（单 tag 全量无分页）。"""
    taxonomy = str(params.get("taxonomy") or "ths").strip().lower()
    if taxonomy != "ths":
        raise SourceError("CAPABILITY_UNAVAILABLE", f"扶摇板块目录不支持分类体系 {taxonomy!r}")
    board_type = str(params.get("board_type") or "concept").strip().lower()
    if board_type not in _BOARD_TYPE_TO_TAG:
        raise ValueError(f"board_type 必须是 {BOARD_TYPES} 之一，收到: {board_type!r}")
    tag = _BOARD_TYPE_TO_TAG[board_type]

    key = _require_credential(credential)
    requested_at = now_shanghai()
    data, received_at = _call_fuyao(_THS_INDEX_LIST_ENDPOINT, {"tag": tag}, key, http)
    as_of = _parse_timestamp_ms(data.get("timestamp"))

    records: list[dict[str, Any]] = []
    for row in data["item"]:
        if not isinstance(row, dict):
            raise SourceError("SOURCE_RESPONSE", "扶摇板块目录行不是对象")
        raw_code = row.get("thscode")
        try:
            code = normalize_board_code(raw_code)
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"扶摇板块代码无效: {raw_code!r}") from exc
        records.append(
            {
                "board_code": code,
                "board_name": _clean_text(row.get("name")),
                "board_type": board_type,
                "taxonomy": "ths",
                "member_count": None,
                "list_date": None,
            }
        )

    gaps = missing_field_gaps("concept_list", _CONCEPT_LIST_FIELDS, NAME)
    if not records:
        gaps.append(Gap(code="NO_DATA", message=f"扶摇未返回 {board_type} 板块目录", source=NAME))

    return DataResult(
        dataset="concept_list",
        source=NAME,
        endpoint=_THS_INDEX_LIST_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=as_of,
        units=units_for(_CONCEPT_LIST_FIELDS, dataset="concept_list"),
        records=records,
        gaps=gaps,
    )


def fetch_concept_members(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取同花顺板块成分股（by_concept）或个股反查所属板块（by_symbols，每批最多 100 只）。"""
    taxonomy = str(params.get("taxonomy") or "ths").strip().lower()
    if taxonomy != "ths":
        raise SourceError("CAPABILITY_UNAVAILABLE", f"扶摇板块成分不支持分类体系 {taxonomy!r}")

    raw_board = params.get("board_code")
    raw_symbols = params.get("symbols")
    if (raw_board is None) == (raw_symbols is None):
        raise ValueError("concept_members 须二选一指定 board_code 或 symbols")

    key = _require_credential(credential)
    requested_at = now_shanghai()

    if raw_board is not None:
        board_code = normalize_board_code(raw_board)
        if board_code.endswith(".DC"):
            raise SourceError("CAPABILITY_UNAVAILABLE", f"扶摇不支持东财板块代码 {board_code}")
        data, received_at = _call_fuyao(
            _THS_STOCK_LIST_ENDPOINT,
            {"thscode": board_code},
            key,
            http,
        )
        as_of = _parse_timestamp_ms(data.get("timestamp"))
        records: list[dict[str, Any]] = []
        filtered_non_a = 0
        for row in data["item"]:
            if not isinstance(row, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇板块成分行不是对象")
            raw_sym = str(row.get("thscode") or "").strip()
            try:
                sym = normalize_symbol(raw_sym)
            except ValueError:
                filtered_non_a += 1
                continue
            records.append(
                {
                    "board_code": board_code,
                    "board_name": None,
                    "board_type": None,
                    "taxonomy": "ths",
                    "symbol": sym,
                    "name": _clean_text(row.get("name")),
                    "trade_date": None,
                }
            )

        gaps = missing_field_gaps("concept_members", _CONCEPT_MEMBERS_BY_CONCEPT_FIELDS, NAME)
        if not records:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message=f"扶摇未返回板块 {board_code} 的有效 A 股成分",
                    source=NAME,
                    symbol=board_code,
                )
            )
        notes = [f"扶摇板块成分已过滤非 A 股代码 {filtered_non_a} 条"] if filtered_non_a else []
        return DataResult(
            dataset="concept_members",
            source=NAME,
            endpoint=_THS_STOCK_LIST_ENDPOINT,
            requested_at=requested_at,
            received_at=received_at,
            as_of=as_of,
            units=units_for(_CONCEPT_MEMBERS_BY_CONCEPT_FIELDS, dataset="concept_members"),
            records=records,
            gaps=gaps,
            notes=notes,
        )

    if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
        raise ValueError("concept_members 的 symbols 必须是非空列表")
    symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))

    raw_btype = params.get("board_type")
    tag_param: str | None = None
    if raw_btype is not None:
        btype = str(raw_btype).strip().lower()
        if btype not in _BOARD_TYPE_TO_TAG:
            raise ValueError(f"board_type 必须是 {BOARD_TYPES} 之一，收到: {raw_btype!r}")
        tag_param = _BOARD_TYPE_TO_TAG[btype]

    records = []
    seen_with_match: set[str] = set()
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None

    for offset in range(0, len(symbols), _MEMBER_BATCH_SIZE):
        batch = symbols[offset : offset + _MEMBER_BATCH_SIZE]
        query: dict[str, Any] = {"thscode": ",".join(batch)}
        if tag_param is not None:
            query["type"] = tag_param
        data, received_at = _call_fuyao(
            _THS_INDEX_BY_STOCK_ENDPOINT,
            query,
            key,
            http,
            min_interval=_MIN_INTERVAL_SEC,
        )
        latest_received = received_at
        batch_as_of = _parse_timestamp_ms(data.get("timestamp"))
        if batch_as_of is not None and (latest_as_of is None or batch_as_of > latest_as_of):
            latest_as_of = batch_as_of
        for group in data["item"]:
            if not isinstance(group, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇个股反查分组不是对象")
            raw_sym = str(group.get("thscode") or "").strip()
            try:
                sym = normalize_symbol(raw_sym)
            except ValueError as exc:
                raise SourceError("SOURCE_RESPONSE", f"扶摇个股反查代码无效: {raw_sym!r}") from exc
            idx_list = group.get("index_list")
            if not isinstance(idx_list, list):
                raise SourceError("SOURCE_RESPONSE", f"扶摇个股反查 {sym} 缺少 index_list 数组")
            if idx_list:
                seen_with_match.add(sym)
            for idx_item in idx_list:
                if not isinstance(idx_item, dict):
                    raise SourceError("SOURCE_RESPONSE", "扶摇个股反查板块项不是对象")
                raw_bc = idx_item.get("thscode")
                try:
                    bc = normalize_board_code(raw_bc)
                except ValueError as exc:
                    raise SourceError("SOURCE_RESPONSE", f"扶摇板块代码无效: {raw_bc!r}") from exc
                raw_t = str(idx_item.get("type") or "").strip()
                mapped_type = _TAG_TO_BOARD_TYPE.get(raw_t, raw_t or None)
                records.append(
                    {
                        "board_code": bc,
                        "board_name": _clean_text(idx_item.get("name")),
                        "board_type": mapped_type,
                        "taxonomy": "ths",
                        "symbol": sym,
                        "name": None,
                        "trade_date": None,
                    }
                )

    gaps = missing_field_gaps("concept_members", _CONCEPT_MEMBERS_BY_SYMBOLS_FIELDS, NAME)
    for sym in symbols:
        if sym not in seen_with_match:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="扶摇未返回该标的所属板块映射",
                    source=NAME,
                    symbol=sym,
                )
            )

    return DataResult(
        dataset="concept_members",
        source=NAME,
        endpoint=_THS_INDEX_BY_STOCK_ENDPOINT,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_CONCEPT_MEMBERS_BY_SYMBOLS_FIELDS, dataset="concept_members"),
        records=records,
        gaps=gaps,
    )


def fetch_board_index_snapshot(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """按指数/板块代码分批（每批最多 200 个）获取扶摇指数实时快照。"""
    raw_symbols = params.get("symbols")
    if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
        raise ValueError("board_index_snapshot 需要非空的 symbols 列表")
    codes = list(dict.fromkeys(normalize_board_code(s) for s in raw_symbols))
    if any(c.endswith(".DC") for c in codes):
        raise SourceError("CAPABILITY_UNAVAILABLE", "扶摇指数快照不支持东财 .DC 板块代码")
    if any(c.endswith(".CSI") for c in codes):
        raise SourceError("CAPABILITY_UNAVAILABLE", "扶摇指数快照不支持中证 .CSI 指数代码")

    key = _require_credential(credential)
    requested_at = now_shanghai()
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None

    for offset in range(0, len(codes), _INDEX_SNAPSHOT_BATCH_SIZE):
        batch = codes[offset : offset + _INDEX_SNAPSHOT_BATCH_SIZE]
        data, received_at = _call_fuyao(
            _INDEX_SNAPSHOT_ENDPOINT,
            {"thscodes": ",".join(batch)},
            key,
            http,
            min_interval=_MIN_INTERVAL_SEC,
        )
        latest_received = received_at
        batch_as_of = _parse_timestamp_ms(data.get("timestamp"))
        if batch_as_of is not None and (latest_as_of is None or batch_as_of > latest_as_of):
            latest_as_of = batch_as_of
        for row in data["item"]:
            if not isinstance(row, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇指数快照行不是对象")
            raw_code = row.get("thscode")
            try:
                bc = normalize_board_code(raw_code)
            except ValueError as exc:
                raise SourceError("SOURCE_RESPONSE", f"扶摇指数代码无效: {raw_code!r}") from exc
            last_px = parse_price(row.get("last_price"))
            prev_px = parse_price(row.get("prev_price"))
            pct = parse_number(row.get("price_change_ratio_pct"))
            if pct is None and last_px is not None and prev_px is not None and prev_px > 0:
                pct = round((last_px / prev_px - 1.0) * 100.0, 4)
            seen.add(bc)
            records.append(
                {
                    "board_code": bc,
                    "last": last_px,
                    "prev_close": prev_px,
                    "open": parse_price(row.get("open_price")),
                    "high": parse_price(row.get("high_price")),
                    "low": parse_price(row.get("low_price")),
                    "volume": parse_number(row.get("volume")),
                    "amount": parse_number(row.get("turnover")),
                    "pct_change": pct,
                }
            )

    gaps: list[Gap] = []
    for bc in codes:
        if bc not in seen:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="扶摇未返回该指数/板块快照",
                    source=NAME,
                    symbol=bc,
                )
            )

    return DataResult(
        dataset="board_index_snapshot",
        source=NAME,
        endpoint=_INDEX_SNAPSHOT_ENDPOINT,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_BOARD_INDEX_SNAPSHOT_FIELDS, dataset="board_index_snapshot"),
        records=records,
        gaps=gaps,
    )


def fetch_board_index_bars(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取扶摇指数/板块历史日线（近 5 年滚动窗口，盘中自动排除当日未收盘 K 线）。"""
    if params.get("trade_date") is not None:
        raise SourceError("CAPABILITY_UNAVAILABLE", "扶摇指数日线不支持按交易日取全市场")
    taxonomy = str(params.get("taxonomy") or "ths").strip().lower()
    if taxonomy != "ths":
        raise SourceError("CAPABILITY_UNAVAILABLE", f"扶摇指数日线不支持分类体系 {taxonomy!r}")

    raw_symbols = params.get("symbols")
    raw_symbol = params.get("symbol")
    if raw_symbols is not None and raw_symbol is not None:
        raise ValueError("board_index_bars 不能同时指定 symbol 和 symbols")
    if raw_symbols is not None:
        if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
            raise ValueError("symbols 必须是非空列表")
        codes = list(dict.fromkeys(normalize_board_code(s) for s in raw_symbols))
    elif raw_symbol is not None:
        codes = [normalize_board_code(raw_symbol)]
    else:
        raise ValueError("board_index_bars 需要指定 symbol 或 symbols")

    if any(c.endswith(".DC") for c in codes):
        raise SourceError("CAPABILITY_UNAVAILABLE", "扶摇指数日线不支持东财 .DC 板块代码")
    if any(c.endswith(".CSI") for c in codes):
        raise SourceError("CAPABILITY_UNAVAILABLE", "扶摇指数日线不支持中证 .CSI 指数代码")

    start_d = parse_iso_date(params.get("start"), "start")
    end_d = parse_iso_date(params.get("end"), "end")
    if start_d > end_d:
        raise ValueError("start 不能晚于 end")

    key = _require_credential(credential)
    requested_at = now_shanghai()
    min_allowed = _rolling_five_years_ago(requested_at.date())
    if start_d < min_allowed:
        raise SourceError(
            "HISTORY_COVERAGE",
            f"扶摇指数历史日线仅支持近 5 年滚动窗口（最早 {min_allowed.isoformat()}），请求起始日 {start_d.isoformat()} 超出范围",
        )

    exclude_today = requested_at.time() < time(15, 0)
    today_iso = requested_at.date().isoformat()
    start_ms = int(datetime.combine(start_d, time.min, SHANGHAI).timestamp() * 1000)
    end_ms = int(datetime.combine(end_d, time.max, SHANGHAI).timestamp() * 1000)

    bars_by_code: dict[str, list[dict[str, Any]]] = {}
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None
    excluded_today = False

    def _parse_bar_items(bc: str, raw_items: Any) -> list[dict[str, Any]]:
        nonlocal excluded_today
        if not isinstance(raw_items, list):
            raise SourceError("SOURCE_RESPONSE", f"扶摇指数日线 {bc} item 结构无效")
        parsed: list[dict[str, Any]] = []
        for row in raw_items:
            if not isinstance(row, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇指数日线记录不是对象")
            dt = _parse_timestamp_ms(row.get("date_ms"))
            if dt is None:
                raise SourceError("SOURCE_RESPONSE", "扶摇指数日线记录缺少 date_ms")
            day_iso = dt.date().isoformat()
            if exclude_today and day_iso == today_iso:
                excluded_today = True
                continue
            if not (start_d.isoformat() <= day_iso <= end_d.isoformat()):
                continue
            parsed.append(
                {
                    "board_code": bc,
                    "trade_date": day_iso,
                    "open": parse_price(row.get("open_price")),
                    "high": parse_price(row.get("high_price")),
                    "low": parse_price(row.get("low_price")),
                    "close": parse_price(row.get("close_price")),
                    "volume": parse_number(row.get("volume")),
                    "amount": parse_number(row.get("turnover")),
                }
            )
        parsed.sort(key=lambda item: item["trade_date"])
        prev_close: float | None = None
        for bar in parsed:
            close_px = bar["close"]
            bar["prev_close"] = prev_close
            if close_px is not None and prev_close is not None and prev_close > 0:
                bar["pct_change"] = round((close_px / prev_close - 1.0) * 100.0, 4)
            else:
                bar["pct_change"] = None
            bar["turnover_rate"] = None
            bar["total_mv"] = None
            bar["float_mv"] = None
            if close_px is not None:
                prev_close = close_px
        return parsed

    if len(codes) == 1:
        endpoint = _INDEX_HIST_ENDPOINT
        bc = codes[0]
        data, received_at = _call_fuyao(
            _INDEX_HIST_ENDPOINT,
            {"thscode": bc, "interval": "1d", "start": start_ms, "end": end_ms},
            key,
            http,
            min_interval=_MIN_INTERVAL_SEC,
        )
        latest_received = received_at
        latest_as_of = _parse_timestamp_ms(data.get("timestamp"))
        parsed_bars = _parse_bar_items(bc, data["item"])
        if parsed_bars:
            bars_by_code[bc] = parsed_bars
    else:
        endpoint = _INDEX_HIST_BATCH_ENDPOINT
        for offset in range(0, len(codes), _INDEX_HIST_BATCH_SIZE):
            batch = codes[offset : offset + _INDEX_HIST_BATCH_SIZE]
            data, received_at = _call_fuyao(
                _INDEX_HIST_BATCH_ENDPOINT,
                {
                    "thscodes": ",".join(batch),
                    "interval": "1d",
                    "start": start_ms,
                    "end": end_ms,
                },
                key,
                http,
                min_interval=_MIN_INTERVAL_SEC,
            )
            latest_received = received_at
            for group in data["item"]:
                if not isinstance(group, dict):
                    raise SourceError("SOURCE_RESPONSE", "扶摇批量指数日线分组不是对象")
                raw_code = str(group.get("thscode") or "").strip()
                try:
                    bc = normalize_board_code(raw_code)
                except ValueError:
                    continue
                grp_ts = _parse_timestamp_ms(group.get("timestamp"))
                if grp_ts is not None and (latest_as_of is None or grp_ts > latest_as_of):
                    latest_as_of = grp_ts
                parsed_bars = _parse_bar_items(bc, group.get("item"))
                if parsed_bars:
                    bars_by_code[bc] = parsed_bars

    records: list[dict[str, Any]] = []
    gaps = missing_field_gaps("board_index_bars", _BOARD_INDEX_BARS_FIELDS, NAME)
    for bc in codes:
        bc_bars = bars_by_code.get(bc)
        if not bc_bars:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="扶摇未返回该指数/板块区间日线数据",
                    source=NAME,
                    symbol=bc,
                )
            )
            continue
        records.extend(bc_bars)

    notes: list[str] = []
    if excluded_today:
        notes.append("当日尚未收盘，已排除当日盘中 K 线")

    return DataResult(
        dataset="board_index_bars",
        source=NAME,
        endpoint=endpoint,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_BOARD_INDEX_BARS_FIELDS, dataset="board_index_bars"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def _empty_limit_pool_row(symbol: str, name: str | None, trade_date: str, pool_type: str) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "name": name,
        "trade_date": trade_date,
        "pool_type": pool_type,
        "close": None,
        "pct_change": None,
        "amount": None,
        "turnover_rate": None,
        "seal_amount": None,
        "max_seal_amount": None,
        "first_limit_time": None,
        "last_limit_time": None,
        "open_times": None,
        "limit_times": None,
        "limit_stat_text": None,
        "limit_reason": None,
        "is_st": None,
        "is_new": None,
        "industry": None,
        "total_mv": None,
        "float_mv": None,
    }


def fetch_limit_pool(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取扶摇涨停/跌停/炸板特色股票池（自动分页，size=200，按 date_ms 查询）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    pool_type = str(params.get("pool_type") or "all").strip().lower()
    if pool_type not in LIMIT_POOL_TYPES:
        raise ValueError(f"pool_type 必须是 {LIMIT_POOL_TYPES} 之一，收到: {pool_type!r}")

    key = _require_credential(credential)
    requested_at = now_shanghai()
    td_iso = td.isoformat()
    date_ms = int(datetime.combine(td, time.min, SHANGHAI).timestamp() * 1000)

    pool_specs: list[tuple[str, str, frozenset[str]]] = [
        ("limit_up", _LIMIT_UP_POOL_ENDPOINT, _LIMIT_UP_FIELDS),
        ("limit_down", _LIMIT_DOWN_POOL_ENDPOINT, _LIMIT_DOWN_FIELDS),
        ("limit_break", _LIMIT_BREAK_POOL_ENDPOINT, _LIMIT_BREAK_FIELDS),
    ]
    if pool_type != "all":
        pool_specs = [spec for spec in pool_specs if spec[0] == pool_type]

    records: list[dict[str, Any]] = []
    gaps: list[Gap] = []
    provided_fields: set[str] = set()
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None
    filtered_non_a = 0

    for ptype, ep, p_fields in pool_specs:
        provided_fields |= p_fields
        page = 1
        fetched_count = 0
        pool_filtered_non_a = 0
        declared_total: int | None = None
        while page <= _LIMIT_POOL_MAX_PAGES:
            data, received_at = _call_fuyao(
                ep,
                {"date_ms": date_ms, "page": page, "size": _LIMIT_POOL_PAGE_SIZE},
                key,
                http,
                min_interval=_MIN_INTERVAL_SEC,
            )
            latest_received = received_at
            page_as_of = _parse_timestamp_ms(data.get("timestamp"))
            if page_as_of is not None and (latest_as_of is None or page_as_of > latest_as_of):
                latest_as_of = page_as_of

            items = data["item"]
            pag = data.get("pagination")
            pages = 1
            if isinstance(pag, dict):
                raw_total = pag.get("total")
                raw_pages = pag.get("pages")
                if isinstance(raw_total, int) and not isinstance(raw_total, bool):
                    declared_total = raw_total
                if isinstance(raw_pages, int) and not isinstance(raw_pages, bool):
                    pages = raw_pages

            for row in items:
                if not isinstance(row, dict):
                    raise SourceError("SOURCE_RESPONSE", f"扶摇 {ptype} 池记录不是对象")
                raw_code = str(row.get("thscode") or "").strip()
                try:
                    sym = normalize_symbol(raw_code)
                except ValueError:
                    pool_filtered_non_a += 1
                    continue
                rec = _empty_limit_pool_row(sym, _clean_text(row.get("name")), td_iso, ptype)
                rec["close"] = parse_price(row.get("last_price"))
                rec["pct_change"] = parse_number(row.get("price_change_ratio_pct"))
                if ptype == "limit_up":
                    rec["seal_amount"] = parse_number(row.get("seal_money"))
                    rec["max_seal_amount"] = parse_number(row.get("max_seal_money"))
                    rec["first_limit_time"] = parse_clock_time(row.get("limit_up_time"))
                    rec["open_times"] = parse_int(row.get("open_times"))
                    rec["limit_times"] = parse_int(row.get("continue_day_cnt"))
                    rec["limit_stat_text"] = _clean_text(row.get("continue_day_text"))
                    rec["limit_reason"] = _clean_text(row.get("limit_up_reason"))
                    rec["is_st"] = _parse_optional_bool(row.get("is_st"))
                    rec["is_new"] = _parse_optional_bool(row.get("is_new"))
                elif ptype == "limit_down":
                    rec["turnover_rate"] = parse_number(row.get("turnover_ratio_pct"))
                    rec["first_limit_time"] = parse_clock_time(row.get("first_limit_time"))
                    rec["last_limit_time"] = parse_clock_time(row.get("last_limit_time"))
                else:
                    rec["amount"] = parse_number(row.get("turnover"))
                    rec["turnover_rate"] = parse_number(row.get("turnover_ratio_pct"))
                    rec["first_limit_time"] = parse_clock_time(row.get("first_seal_time"))
                    rec["last_limit_time"] = parse_clock_time(row.get("last_seal_time"))
                    rec["open_times"] = parse_int(row.get("open_times"))
                records.append(rec)
                fetched_count += 1

            if page >= pages or not items:
                break
            page += 1

        filtered_non_a += pool_filtered_non_a
        if declared_total is not None and declared_total > fetched_count + pool_filtered_non_a:
            gaps.append(
                Gap(
                    code="POSSIBLY_TRUNCATED",
                    message=f"扶摇 {ptype} 池声明总数 {declared_total}，实际获取 {fetched_count} 条",
                    source=NAME,
                )
            )

    gaps = missing_field_gaps("limit_pool", provided_fields, NAME) + gaps
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"扶摇在 {td_iso} 未返回 {pool_type} 涨跌停/炸板记录",
                source=NAME,
            )
        )

    notes = [f"扶摇涨跌停池已过滤非 A 股代码 {filtered_non_a} 条"] if filtered_non_a else []
    endpoint = pool_specs[0][1] if len(pool_specs) == 1 else "/api/a-share/special-data/limit-*-pool"
    return DataResult(
        dataset="limit_pool",
        source=NAME,
        endpoint=endpoint,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(provided_fields, dataset="limit_pool"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_limit_stats(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取扶摇每日涨停市场强度与连板晋级统计（比例统一 ×100 标准化为 %）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    key = _require_credential(credential)
    requested_at = now_shanghai()

    data, received_at = _call_fuyao_raw(
        _LIMIT_UP_STATS_ENDPOINT,
        {"date": td.isoformat()},
        key,
        http,
    )
    as_of = _parse_timestamp_ms(data.get("timestamp"))
    raw_td = data.get("trade_date")
    trade_date_iso = parse_iso_date(raw_td, "trade_date").isoformat() if raw_td else td.isoformat()

    page_boards_raw = data.get("page_boards")
    if page_boards_raw is not None and not isinstance(page_boards_raw, list):
        raise SourceError("SOURCE_RESPONSE", "扶摇涨停统计 page_boards 结构无效")
    board_counts: dict[str, int | None] = {}
    board_promos: dict[str, float | None] = {}
    for item in page_boards_raw or []:
        if not isinstance(item, dict):
            raise SourceError("SOURCE_RESPONSE", "扶摇涨停统计 page_boards 元素不是对象")
        level = str(item.get("board_level") or "").strip().lower()
        if not level:
            continue
        board_counts[level] = parse_int(item.get("stock_count"))
        board_promos[level] = parse_number(item.get("promotion_rate"), multiplier=100)

    exact_raw = data.get("exact_boards")
    if exact_raw is not None and not isinstance(exact_raw, list):
        raise SourceError("SOURCE_RESPONSE", "扶摇涨停统计 exact_boards 结构无效")
    exact_boards: list[dict[str, int]] = []
    for item in exact_raw or []:
        if not isinstance(item, dict):
            raise SourceError("SOURCE_RESPONSE", "扶摇涨停统计 exact_boards 元素不是对象")
        bnum = parse_int(item.get("board_num"))
        cnt = parse_int(item.get("stock_count"))
        if bnum is not None and cnt is not None:
            exact_boards.append({"board_num": bnum, "stock_count": cnt})
    exact_boards.sort(key=lambda x: x["board_num"], reverse=True)

    active_heights = [e["board_num"] for e in exact_boards if e["stock_count"] > 0]
    one_cnt = board_counts.get("one")
    if active_heights:
        max_height: int | None = max(active_heights)
    elif one_cnt is not None and one_cnt > 0:
        max_height = 1
    elif one_cnt == 0:
        max_height = 0
    else:
        max_height = None

    record: dict[str, Any] = {
        "trade_date": trade_date_iso,
        "seal_rate_pct": parse_number(data.get("seal_rate"), multiplier=100),
        "limit_up_count": parse_int(data.get("limit_up_stock_count")),
        "limit_break_count": parse_int(data.get("open_stock_count")),
        "touched_limit_up_count": parse_int(data.get("touched_limit_up_stock_count")),
        "one_board_count": one_cnt,
        "two_board_count": board_counts.get("two"),
        "three_board_count": board_counts.get("three"),
        "four_board_count": board_counts.get("four"),
        "five_plus_board_count": board_counts.get("five_plus"),
        "two_board_promo_pct": board_promos.get("two"),
        "three_board_promo_pct": board_promos.get("three"),
        "four_board_promo_pct": board_promos.get("four"),
        "five_plus_promo_pct": board_promos.get("five_plus"),
        "max_board_height": max_height,
        "exact_boards": exact_boards,
    }

    return DataResult(
        dataset="limit_stats",
        source=NAME,
        endpoint=_LIMIT_UP_STATS_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=as_of,
        units=units_for(_LIMIT_STATS_FIELDS, dataset="limit_stats"),
        records=[record],
        gaps=[],
    )


_AUCTION_POLL_INTERVAL_SEC = 3.0
_AUCTION_POLL_MAX_WAIT_SEC = 15.0


def _parse_auction_row(
    row: dict[str, Any],
    auction_phase: str | None,
    data_status: str | None,
) -> dict[str, Any]:
    raw_code = str(row.get("thscode") or "").strip()
    try:
        sym = normalize_symbol(raw_code)
    except ValueError as exc:
        raise SourceError("SOURCE_RESPONSE", f"扶摇竞价 thscode 无效: {raw_code!r}") from exc

    auc_vol = parse_number(row.get("auction_volume"), multiplier=100)
    auc_amt = parse_number(row.get("auction_amount"))
    auc_to = parse_number(row.get("auction_turnover_pct"))
    auc_vr = parse_number(row.get("auction_volume_ratio"))
    # 扶摇对部分沪市/科创板股票在有成交量或换手时仍返回 auction_amount=0.0、auction_volume_ratio=0.0 占位，清洗为 None 供备用源补缺
    if auc_amt is not None and auc_amt <= 0 and (
        auc_vol is None or auc_vol > 0 or (auc_to is not None and auc_to > 0)
    ):
        auc_amt = None
    if auc_vr is not None and auc_vr <= 0:
        auc_vr = None

    return {
        "symbol": sym,
        "name": _clean_text(row.get("name")),
        "auction_price": parse_price(row.get("auction_price")),
        "auction_pct": parse_number(row.get("auction_pct")),
        "auction_volume": auc_vol,
        "auction_amount": auc_amt,
        "auction_unmatched": parse_number(row.get("auction_unmatched"), multiplier=100),
        "auction_turnover_pct": auc_to,
        "auction_yesterday_ratio_pct": parse_number(row.get("auction_yesterday_ratio_pct")),
        "auction_volume_ratio": auc_vr,
        "prev_close": parse_price(row.get("pre_close_price")),
        "open": parse_price(row.get("open_price")),
        "last": parse_price(row.get("last_price")),
        "float_mv": parse_number(row.get("float_market_cap")),
        "auction_phase": auction_phase,
        "data_status": data_status,
    }


def _is_auction_record_ready(rec: dict[str, Any]) -> bool:
    status = str(rec.get("data_status") or "").strip().lower()
    return (
        status != "not_ready"
        and rec.get("auction_price") is not None
        and rec.get("prev_close") is not None
    )


def _fetch_auction_batch(
    symbols: list[str],
    stage: str,
    key: str,
    http: Callable[..., tuple[bytes, datetime]],
) -> tuple[dict[str, dict[str, Any]], datetime | None, datetime | None]:
    by_sym: dict[str, dict[str, Any]] = {}
    latest_received: datetime | None = None
    latest_as_of: datetime | None = None
    for offset in range(0, len(symbols), _AUCTION_BATCH_SIZE):
        batch = symbols[offset : offset + _AUCTION_BATCH_SIZE]
        data, received_at = _call_fuyao(
            _AUCTION_SNAPSHOT_ENDPOINT,
            {"thscodes": ",".join(batch), "stage": stage},
            key,
            http,
            min_interval=_MIN_INTERVAL_SEC,
        )
        latest_received = received_at
        batch_as_of = _parse_timestamp_ms(data.get("timestamp"))
        if batch_as_of is not None and (latest_as_of is None or batch_as_of > latest_as_of):
            latest_as_of = batch_as_of
        auction_phase = _clean_text(data.get("auction_phase"))
        data_status = _clean_text(data.get("data_status"))
        for row in data["item"]:
            if not isinstance(row, dict):
                raise SourceError("SOURCE_RESPONSE", "扶摇竞价快照行不是对象")
            rec = _parse_auction_row(row, auction_phase, data_status)
            by_sym[rec["symbol"]] = rec
    return by_sym, latest_received, latest_as_of


def fetch_auction_snapshot(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
    *,
    sleep_fn: Callable[[float], None] = time_mod.sleep,
) -> DataResult:
    """获取扶摇集合竞价快照（每批最多 100 只；支持未就绪/空价格短间隔轮询重试；手数 ×100 转为股）。"""
    raw_symbols = params.get("symbols")
    if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
        raise ValueError("auction_snapshot 需要非空的 symbols 列表")
    symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))
    stage = str(params.get("stage") or "final").strip().lower()
    if stage not in AUCTION_STAGES:
        raise ValueError(f"stage 必须是 {AUCTION_STAGES} 之一，收到: {stage!r}")

    poll_interval = max(0.0, float(params.get("poll_interval_sec", _AUCTION_POLL_INTERVAL_SEC)))
    max_wait = max(0.0, float(params.get("max_wait_sec", _AUCTION_POLL_MAX_WAIT_SEC)))

    key = _require_credential(credential)
    requested_at = now_shanghai()
    poll_start = time_mod.monotonic()

    records_by_sym, latest_received, latest_as_of = _fetch_auction_batch(symbols, stage, key, http)
    pending = [s for s in symbols if s not in records_by_sym or not _is_auction_record_ready(records_by_sym[s])]

    poll_rounds = 0
    max_rounds = max(1, int(max_wait // poll_interval)) if (max_wait > 0 and poll_interval > 0) else (5 if max_wait > 0 else 0)
    while pending and max_wait > 0 and poll_rounds < max_rounds:
        elapsed = time_mod.monotonic() - poll_start
        if elapsed >= max_wait:
            break
        wait_s = min(poll_interval, max(0.0, max_wait - elapsed))
        if wait_s > 0:
            sleep_fn(wait_s)
        poll_rounds += 1
        retry_map, retry_rec, retry_as_of = _fetch_auction_batch(pending, stage, key, http)
        if retry_rec is not None:
            latest_received = retry_rec
        if retry_as_of is not None and (latest_as_of is None or retry_as_of > latest_as_of):
            latest_as_of = retry_as_of
        for sym, rec in retry_map.items():
            prev = records_by_sym.get(sym)
            if prev is None or _is_auction_record_ready(rec) or not _is_auction_record_ready(prev):
                records_by_sym[sym] = rec
        pending = [s for s in symbols if s not in records_by_sym or not _is_auction_record_ready(records_by_sym[s])]

    records = [records_by_sym[s] for s in symbols if s in records_by_sym]
    gaps: list[Gap] = []
    if any(str(r.get("data_status") or "").lower() == "not_ready" for r in records):
        gaps.append(
            Gap(
                code="NO_DATA",
                message="扶摇集合竞价数据状态为 not_ready（尚未就绪）",
                source=NAME,
            )
        )
    for sym in symbols:
        rec = records_by_sym.get(sym)
        if rec is None:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="扶摇未返回该标的集合竞价快照",
                    source=NAME,
                    symbol=sym,
                )
            )
        elif not _is_auction_record_ready(rec) and str(rec.get("data_status") or "").lower() != "not_ready":
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="扶摇集合竞价快照缺少有效竞价价或昨收价",
                    source=NAME,
                    symbol=sym,
                )
            )

    notes: list[str] = []
    if poll_rounds > 0:
        ready_count = len(symbols) - len(pending)
        notes.append(f"扶摇集合竞价轮询重试 {poll_rounds} 次（{ready_count}/{len(symbols)} 只价格就绪）")

    return DataResult(
        dataset="auction_snapshot",
        source=NAME,
        endpoint=_AUCTION_SNAPSHOT_ENDPOINT,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=latest_as_of,
        units=units_for(_AUCTION_FIELDS, dataset="auction_snapshot"),
        records=records,
        gaps=gaps,
        notes=notes,
    )
