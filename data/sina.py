"""新浪财经全市场行情与基础列表适配器（免 Key，支持沪深京）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable
from urllib.parse import urlencode

from core.market import normalize_symbol, now_shanghai
from core.models import DataResult, Gap
from data.fields import (
    missing_field_gaps,
    parse_number,
    parse_price,
    units_for,
)
from data.http import SourceError, decode_json, fetch

NAME = "sina"
CREDENTIAL = None

_ENDPOINT = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData"
_REFERER = "https://vip.stock.finance.sina.com.cn/mkt/"
_PAGE_SIZE = 80
_MIN_INTERVAL_SEC = 0.2

_SNAPSHOT_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "last",
        "prev_close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "pct_change",
        "turnover_rate",
        "total_mv",
        "float_mv",
    }
)
_STOCK_LIST_FIELDS = frozenset({"symbol", "name"})

PROVIDES: dict[str, dict[str, Any]] = {
    "market_snapshot": {
        "shapes": ("all",),
        "fields": _SNAPSHOT_FIELDS,
    },
    "stock_list": {
        "shapes": ("all",),
        "fields": _STOCK_LIST_FIELDS,
    },
}


def _fetch_hs_a_rows(
    http: Callable[..., tuple[bytes, datetime]],
) -> tuple[list[dict[str, Any]], datetime | None]:
    rows_all: list[dict[str, Any]] = []
    last_received: datetime | None = None
    page = 1
    while True:
        query = urlencode(
            {
                "page": page,
                "num": _PAGE_SIZE,
                "sort": "symbol",
                "asc": 1,
                "node": "hs_a",
                "symbol": "",
                "_s_r_a": "page",
            }
        )
        raw, received_at = http(
            f"{_ENDPOINT}?{query}",
            headers={"Referer": _REFERER},
            min_interval=_MIN_INTERVAL_SEC,
        )
        last_received = received_at
        payload = decode_json(raw)
        if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
            raise SourceError("SOURCE_RESPONSE", "新浪 hs_a 返回格式不是字典列表")
        if not payload:
            break
        rows_all.extend(payload)
        if len(payload) < _PAGE_SIZE:
            break
        page += 1
    return rows_all, last_received


def _parse_symbol(row: dict[str, Any]) -> str:
    raw = row.get("symbol")
    if not isinstance(raw, str) or not raw.strip():
        raise SourceError("SOURCE_RESPONSE", "新浪行缺少 symbol")
    try:
        return normalize_symbol(raw)
    except ValueError as exc:
        raise SourceError("SOURCE_RESPONSE", f"新浪 symbol 无法识别: {raw!r}") from exc


def fetch_market_snapshot(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """分页拉取新浪 hs_a 沪深京全市场快照。"""
    del params, credential
    requested_at = now_shanghai()
    raw_rows, received_at = _fetch_hs_a_rows(http)

    records: list[dict[str, Any]] = []
    for row in raw_rows:
        sym = _parse_symbol(row)
        raw_name = row.get("name")
        raw_tick = row.get("ticktime")
        records.append(
            {
                "symbol": sym,
                "name": str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None,
                "last": parse_price(row.get("trade")),
                "prev_close": parse_price(row.get("settlement")),
                "open": parse_price(row.get("open")),
                "high": parse_price(row.get("high")),
                "low": parse_price(row.get("low")),
                "volume": parse_number(row.get("volume")),
                "amount": parse_number(row.get("amount")),
                "pct_change": parse_number(row.get("changepercent")),
                "turnover_rate": parse_number(row.get("turnoverratio")),
                "total_mv": parse_number(row.get("mktcap"), multiplier=10000),
                "float_mv": parse_number(row.get("nmc"), multiplier=10000),
                "source_time_label": (
                    str(raw_tick).strip() if isinstance(raw_tick, str) and raw_tick.strip() else None
                ),
            }
        )

    gaps: list[Gap] = []
    if not records:
        gaps.append(Gap(code="NO_DATA", message="新浪未返回全市场快照", source=NAME))

    units = units_for(_SNAPSHOT_FIELDS)
    units["source_time_label"] = "text"

    return DataResult(
        dataset="market_snapshot",
        source=NAME,
        endpoint=_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units,
        records=records,
        gaps=gaps,
        notes=["新浪仅提供不含日期的时刻（ticktime），已保留为 source_time_label。"],
    )


def fetch_stock_list(
    params: dict[str, Any],
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """复用新浪 hs_a 分页提取股票代码与中文名（不含行业和上市日）。"""
    del params, credential
    requested_at = now_shanghai()
    raw_rows, received_at = _fetch_hs_a_rows(http)

    records: list[dict[str, Any]] = []
    for row in raw_rows:
        sym = _parse_symbol(row)
        raw_name = row.get("name")
        records.append(
            {
                "symbol": sym,
                "name": str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None,
                "industry": None,
                "list_date": None,
            }
        )

    gaps = missing_field_gaps("stock_list", _STOCK_LIST_FIELDS, NAME)
    if not records:
        gaps.append(Gap(code="NO_DATA", message="新浪未返回股票列表", source=NAME))

    return DataResult(
        dataset="stock_list",
        source=NAME,
        endpoint=_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_STOCK_LIST_FIELDS),
        records=records,
        gaps=gaps,
    )
