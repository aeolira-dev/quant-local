"""Tushare Pro 数据源适配器。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import json
import math
from typing import Any, Callable

from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import DataResult, Gap
from data.fields import (
    AUCTION_STAGES,
    BOARD_TYPES,
    DRAGON_TIGER_SIDES,
    LIMIT_POOL_TYPES,
    NORTHBOUND_TURNOVER_CUTOVER,
    TAXONOMIES,
    TOP10_SCOPES,
    clean_text,
    missing_field_gaps,
    normalize_board_code,
    northbound_disclosure_era,
    parse_clock_time,
    parse_compact_date,
    parse_int,
    parse_iso_date,
    parse_number,
    parse_price,
    parse_trade_date,
    units_for,
)
from data.http import SourceError, decode_json, fetch, resolve_service_endpoint

NAME = "tushare"
CREDENTIAL = "TUSHARE_TOKEN"

_DEFAULT_URL = "https://api.tushare.pro"
_URL = _DEFAULT_URL
_ROW_LIMIT = 6000
_DEFAULT_PAGE_SIZE = 2000
_LARGE_PAGE_SIZE = 3000
_SHAREHOLDER_COUNT_PAGE_SIZE = 5500
_TOP10_PAGE_SIZE = 6000
_HOLDER_TRADE_PAGE_SIZE = 3000
_PLEDGE_STAT_PAGE_SIZE = 3000
_SHARE_FLOAT_PAGE_SIZE = 6000
_SHAREHOLDER_COUNT_CHUNK_DAYS = 20
_HOLDER_TRADE_CHUNK_DAYS = 30
_SHARE_FLOAT_CHUNK_DAYS = 7
_DEFAULT_SHAREHOLDER_LOOKBACK_DAYS = 400
_DEFAULT_HOLDER_TRADE_WINDOW_DAYS = 90
_DEFAULT_SHARE_FLOAT_WINDOW_DAYS = 90
_PLEDGE_LAG_DAYS = 4
_MAX_PAGES = 20
_PAGE_MIN_INTERVAL_SEC = 0.05

_THS_BOARD_TYPE_TO_CODE: dict[str, str] = {
    "concept": "N",
    "industry": "I",
    "region": "R",
    "feature": "S",
}
_THS_CODE_TO_BOARD_TYPE: dict[str, str] = {v: k for k, v in _THS_BOARD_TYPE_TO_CODE.items()}

_DC_BOARD_TYPE_TO_IDX: dict[str, str] = {
    "concept": "概念板块",
    "industry": "行业板块",
    "region": "地域板块",
}
_DC_IDX_TO_BOARD_TYPE: dict[str, str] = {v: k for k, v in _DC_BOARD_TYPE_TO_IDX.items()}

_DC_MF_TYPE_TO_CN: dict[str, str] = {
    "concept": "概念",
    "industry": "行业",
    "region": "地域",
}
_DC_CN_TO_MF_TYPE: dict[str, str] = {v: k for k, v in _DC_MF_TYPE_TO_CN.items()}

_LIMIT_POOL_TO_TS: dict[str, str] = {
    "limit_up": "U",
    "limit_down": "D",
    "limit_break": "Z",
}
_TS_TO_LIMIT_POOL: dict[str, str] = {v: k for k, v in _LIMIT_POOL_TO_TS.items()}

_RATE_LIMIT_TERMS = (
    "每分钟",
    "每小时",
    "每秒",
    "每天最多",
    "频率超限",
    "频次超限",
    "次/分钟",
    "次/小时",
    "访问频率",
    "访问次数",
    "限流",
    "rate limit",
    "per minute",
    "too many requests",
)
_ACCESS_DENIED_TERMS = ("token", "权限", "积分", "permission", "unauthorized", "forbidden")
_INVALID_REQUEST_TERMS = ("参数", "parameter", "invalid argument")

_CONCEPT_LIST_THS_FIELDS = frozenset(
    {"board_code", "board_name", "board_type", "taxonomy", "member_count", "list_date"}
)
_CONCEPT_LIST_DC_FIELDS = frozenset({"board_code", "board_name", "board_type", "taxonomy"})
_CONCEPT_MEMBERS_THS_FIELDS = frozenset({"board_code", "taxonomy", "symbol", "name"})
_CONCEPT_MEMBERS_THS_ENRICHED_FIELDS = frozenset(
    {"board_code", "board_name", "board_type", "taxonomy", "symbol", "name"}
)
_CONCEPT_MEMBERS_DC_FIELDS = frozenset({"board_code", "taxonomy", "symbol", "name", "trade_date"})
_THS_DAILY_FIELDS = frozenset(
    {
        "board_code",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "pct_change",
        "turnover_rate",
        "total_mv",
        "float_mv",
    }
)
_DC_DAILY_FIELDS = frozenset(
    {
        "board_code",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "pct_change",
        "turnover_rate",
    }
)
_INDEX_DAILY_FIELDS = frozenset(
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
_BROAD_INDEX_SUFFIXES = (".SH", ".SZ", ".CSI")
_LIMIT_POOL_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "trade_date",
        "pool_type",
        "close",
        "pct_change",
        "amount",
        "turnover_rate",
        "seal_amount",
        "first_limit_time",
        "last_limit_time",
        "open_times",
        "limit_times",
        "limit_stat_text",
        "industry",
        "total_mv",
        "float_mv",
    }
)
_PRICE_LIMITS_FIELDS = frozenset({"symbol", "trade_date", "prev_close", "limit_up", "limit_down"})
_STOCK_MONEYFLOW_FIELDS = frozenset(
    {
        "symbol",
        "name",
        "trade_date",
        "close",
        "pct_change",
        "net_inflow",
        "net_inflow_rate",
        "elg_net_inflow",
        "elg_net_inflow_rate",
        "lg_net_inflow",
        "lg_net_inflow_rate",
        "md_net_inflow",
        "md_net_inflow_rate",
        "sm_net_inflow",
        "sm_net_inflow_rate",
    }
)
_BOARD_MONEYFLOW_FIELDS = frozenset(
    {
        "board_code",
        "board_name",
        "board_type",
        "taxonomy",
        "trade_date",
        "close",
        "pct_change",
        "net_inflow",
        "net_inflow_rate",
        "elg_net_inflow",
        "elg_net_inflow_rate",
        "lg_net_inflow",
        "lg_net_inflow_rate",
        "md_net_inflow",
        "md_net_inflow_rate",
        "sm_net_inflow",
        "sm_net_inflow_rate",
        "rank",
    }
)
_FINANCIAL_TTM_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "report_period",
        "prev_report_period",
        "ann_date",
        "restatement_ann_date",
        "deducted_profit_ttm",
        "prev_deducted_profit_ttm",
        "net_profit_attr_p_ttm",
        "revenue_ttm",
        "ocf_ttm",
        "equity_attr_p",
        "roe_ttm",
        "prev_roe_ttm",
        "revenue_yoy",
        "prev_revenue_yoy",
        "debt_to_assets",
        "earnings_cash_content_ttm",
        "prev_earnings_cash_content_ttm",
        # 历史向后兼容衍生字段（数据层不再新增带截尾阈值的衍生因子列）
        "pead_profit_accel",
        "pead_rev_accel",
    }
)
_SHAREHOLDER_COUNT_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "end_date",
        "ann_date",
        "holder_num",
        "prev_end_date",
        "prev_holder_num",
        "holder_num_change_pct",
    }
)
_TOP10_HOLDERS_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "scope",
        "end_date",
        "ann_date",
        "top10_float_ratio",
        "top10_hold_ratio",
        "prev_end_date",
        "prev_top10_float_ratio",
        "top10_float_ratio_change",
        "top10_hold_shares",
        "top10_hold_change_shares",
        "holder_record_count",
    }
)
_HOLDER_TRADE_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "window_days",
        "ann_date",
        "latest_ann_date",
        "net_trade_shares",
        "net_trade_ratio_pct",
        "increase_count",
        "decrease_count",
        "event_count",
    }
)
_EQUITY_PLEDGE_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "end_date",
        "effective_date",
        "pledge_count",
        "unrest_pledge",
        "rest_pledge",
        "total_share",
        "pledge_ratio",
    }
)
_SHARE_FLOAT_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "window_days",
        "ann_date",
        "latest_ann_date",
        "next_float_date",
        "upcoming_float_shares",
        "upcoming_float_ratio_pct",
        "unlock_event_count",
    }
)
_SW_INDUSTRY_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "industry_code",
        "industry_name",
        "in_date",
        "out_date",
    }
)
_AUCTION_SNAPSHOT_FIELDS = frozenset(
    {
        "symbol",
        "auction_price",
        "auction_pct",
        "auction_volume",
        "auction_amount",
        "auction_turnover_pct",
        "auction_volume_ratio",
        "prev_close",
        "auction_phase",
        "data_status",
    }
)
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
    }
)
_NORTHBOUND_FLOW_FIELDS = frozenset(
    {
        "trade_date",
        "disclosure_era",
        "sh_net_buy",
        "sz_net_buy",
        "total_net_buy",
        "sh_turnover",
        "sz_turnover",
        "total_turnover",
    }
)
_BLOCK_TRADES_FIELDS = frozenset(
    {
        "symbol",
        "trade_date",
        "deal_price",
        "volume",
        "amount",
        "buyer_seat",
        "seller_seat",
    }
)
_AUCTION_BATCH_SIZE = 100
_NORTHBOUND_MULTIPLIER = 1_000_000
_DRAGON_TIGER_SIDE_MAP: dict[str, str] = {
    "0": DRAGON_TIGER_SIDES[0],
    "1": DRAGON_TIGER_SIDES[1],
}

# Tushare moneyflow_hsgt 的 ggt_ss/ggt_sz/south_money 已切换为港股通累计净买入存量而非当日净流量，
# 为避免存量误标为流量，southbound_flow 故意不注册进 PROVIDES，路由交由 Eastmoney 承担。
PROVIDES: dict[str, dict[str, Any]] = {
    "trade_calendar": {
        "shapes": ("range",),
        "fields": frozenset({"trade_date"}),
    },
    "daily_bars": {
        "shapes": ("by_date", "by_symbol"),
        "fields": frozenset(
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
        ),
    },
    "daily_metrics": {
        "shapes": ("by_date",),
        "fields": frozenset(
            {
                "symbol",
                "trade_date",
                "turnover_rate",
                "volume_ratio",
                "pe_ttm",
                "pb",
                "total_mv",
                "float_mv",
                "total_share",
                "float_share",
            }
        ),
    },
    "stock_list": {
        "shapes": ("all",),
        "fields": frozenset({"symbol", "name", "industry", "list_date"}),
    },
    "concept_list": {
        "shapes": ("all", "dc_by_date"),
        "fields": _CONCEPT_LIST_THS_FIELDS,
    },
    "concept_members": {
        "shapes": ("by_concept", "by_symbols", "dc_by_concept", "dc_by_symbols"),
        "fields": _CONCEPT_MEMBERS_THS_ENRICHED_FIELDS | _CONCEPT_MEMBERS_DC_FIELDS,
    },
    "board_index_bars": {
        "shapes": ("by_symbol", "by_symbols", "by_date", "dc_by_symbol", "dc_by_symbols", "dc_by_date"),
        "fields": _THS_DAILY_FIELDS | _DC_DAILY_FIELDS | _INDEX_DAILY_FIELDS,
    },
    "limit_pool": {
        "shapes": ("by_date",),
        "fields": _LIMIT_POOL_FIELDS,
    },
    "price_limits": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _PRICE_LIMITS_FIELDS,
    },
    "auction_snapshot": {
        "shapes": ("by_symbols",),
        "fields": _AUCTION_SNAPSHOT_FIELDS,
    },
    "stock_moneyflow": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _STOCK_MONEYFLOW_FIELDS,
    },
    "board_moneyflow": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _BOARD_MONEYFLOW_FIELDS,
    },
    "financial_ttm": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _FINANCIAL_TTM_FIELDS,
    },
    "shareholder_count": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _SHAREHOLDER_COUNT_FIELDS,
    },
    "top10_holders": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _TOP10_HOLDERS_FIELDS,
    },
    "holder_trade": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _HOLDER_TRADE_FIELDS,
    },
    "equity_pledge": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _EQUITY_PLEDGE_FIELDS,
    },
    "share_float": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _SHARE_FLOAT_FIELDS,
    },
    "sw_industry": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _SW_INDUSTRY_FIELDS,
    },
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
    "block_trades": {
        "shapes": ("by_date", "by_symbol"),
        "fields": _BLOCK_TRADES_FIELDS,
    },
}


def _require_credential(credential: str | None) -> str:
    if not credential or not credential.strip():
        raise SourceError("MISSING_CREDENTIAL", f"缺少 Tushare 凭据 {CREDENTIAL}")
    return credential.strip()


def _map_tushare_error(code: int, raw_msg: Any) -> SourceError:
    text = str(raw_msg or "")
    lower = text.lower()
    if any(term in lower for term in _RATE_LIMIT_TERMS):
        return SourceError("RATE_LIMITED", f"Tushare 请求限流: {text}")
    if code in (2002, 40203) or any(term in lower for term in _ACCESS_DENIED_TERMS):
        return SourceError("ACCESS_DENIED", f"Tushare 鉴权或权限不足: {text}")
    if any(term in lower for term in _INVALID_REQUEST_TERMS):
        return SourceError("INVALID_REQUEST", f"Tushare 请求参数无效: {text}")
    return SourceError("SOURCE_RESPONSE", f"Tushare 返回错误 code={code}: {text}")


def _call_tushare_once(
    api_name: str,
    api_params: dict[str, Any],
    fields: str,
    token: str,
    http: Callable[..., tuple[bytes, datetime]],
    *,
    min_interval: float = 0.0,
) -> tuple[list[dict[str, Any]], bool | None, datetime]:
    body = json.dumps(
        {
            "api_name": api_name,
            "token": token,
            "params": api_params,
            "fields": fields,
        }
    ).encode("utf-8")
    kwargs: dict[str, Any] = {
        "method": "POST",
        "headers": {"Content-Type": "application/json", "Accept": "application/json"},
        "body": body,
    }
    if min_interval > 0:
        kwargs["min_interval"] = min_interval
    api_url = resolve_service_endpoint("tushare", "TUSHARE_API_URL", _URL, _DEFAULT_URL)
    raw, received_at = http(api_url, **kwargs)
    payload = decode_json(raw)
    if not isinstance(payload, dict) or type(payload.get("code")) is not int:
        raise SourceError("SOURCE_RESPONSE", "Tushare 返回体结构无效")
    if payload["code"] != 0:
        raise _map_tushare_error(payload["code"], payload.get("msg"))

    data = payload.get("data")
    if not isinstance(data, dict):
        raise SourceError("SOURCE_RESPONSE", "Tushare data 字段无效")
    cols = data.get("fields")
    items = data.get("items")
    if (
        not isinstance(cols, list)
        or not all(isinstance(c, str) for c in cols)
        or len(cols) != len(set(cols))
        or not isinstance(items, list)
    ):
        raise SourceError("SOURCE_RESPONSE", "Tushare fields/items 结构无效")

    rows: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, list) or len(item) != len(cols):
            raise SourceError("SOURCE_RESPONSE", "Tushare 数据行列数不匹配")
        rows.append(dict(zip(cols, item)))

    raw_has_more = data.get("has_more")
    has_more = raw_has_more if isinstance(raw_has_more, bool) else None
    return rows, has_more, received_at


def _call_tushare(
    api_name: str,
    api_params: dict[str, Any],
    fields: str,
    token: str,
    http: Callable[..., tuple[bytes, datetime]],
) -> tuple[list[dict[str, Any]], bool, datetime]:
    rows, has_more, received_at = _call_tushare_once(api_name, api_params, fields, token, http)
    truncated = bool(has_more is True or len(rows) >= _ROW_LIMIT)
    return rows, truncated, received_at


def _call_tushare_paginated(
    api_name: str,
    api_params: dict[str, Any],
    fields: str,
    token: str,
    http: Callable[..., tuple[bytes, datetime]],
    *,
    page_size: int = _DEFAULT_PAGE_SIZE,
    max_pages: int | None = None,
) -> tuple[list[dict[str, Any]], bool, datetime]:
    """按 limit/offset 分页拉取 Tushare 全量记录，避免单次行数上限误截断。"""
    limit_pages = _MAX_PAGES if max_pages is None else max_pages
    all_rows: list[dict[str, Any]] = []
    offset = 0
    truncated = False
    latest_received: datetime | None = None

    for page_idx in range(limit_pages):
        paged_params = {**api_params, "limit": page_size, "offset": offset}
        rows, has_more, received_at = _call_tushare_once(
            api_name,
            paged_params,
            fields,
            token,
            http,
            min_interval=_PAGE_MIN_INTERVAL_SEC if page_idx > 0 else 0.0,
        )
        latest_received = received_at
        all_rows.extend(rows)
        if not rows:
            break
        if has_more is False:
            break
        if has_more is None and len(rows) < page_size:
            break
        if page_idx == limit_pages - 1:
            truncated = True
            break
        offset += len(rows)

    assert latest_received is not None
    return all_rows, truncated, latest_received


def fetch_trade_calendar(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取上交所（兼北交所参考口径）交易日历，仅返回开市日。"""
    start_date = parse_iso_date(params.get("start"), "start")
    end_date = parse_iso_date(params.get("end"), "end")
    if start_date > end_date:
        raise ValueError("start 不能晚于 end")

    token = _require_credential(credential)
    requested_at = now_shanghai()
    rows, truncated, received_at = _call_tushare(
        "trade_cal",
        {
            "exchange": "SSE",
            "start_date": start_date.strftime("%Y%m%d"),
            "end_date": end_date.strftime("%Y%m%d"),
        },
        "exchange,cal_date,is_open",
        token,
        http,
    )

    dates: set[str] = set()
    for row in rows:
        is_open = row.get("is_open")
        if is_open not in (0, 1, "0", "1"):
            raise SourceError("SOURCE_RESPONSE", f"Tushare is_open 值无效: {is_open!r}")
        if is_open in (1, "1"):
            iso_day = parse_compact_date(row.get("cal_date"))
            if start_date.isoformat() <= iso_day <= end_date.isoformat():
                dates.add(iso_day)

    records = [{"trade_date": d} for d in sorted(dates)]
    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(code="POSSIBLY_TRUNCATED", message="Tushare 交易日历返回行数达到单次上限", source=NAME)
        )
    if not records:
        gaps.append(Gap(code="NO_DATA", message="查询区间内 Tushare 未返回开市日", source=NAME))

    return DataResult(
        dataset="trade_calendar",
        source=NAME,
        endpoint="trade_cal",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(("trade_date",)),
        records=records,
        gaps=gaps,
        notes=["按 Tushare 文档，北交所交易日历参考沪深交易所，本次查询使用上交所日历（SSE）。"],
    )


def fetch_daily_bars(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取未复权日线行情并合并同源复权因子。"""
    has_by_date = "trade_date" in params and params.get("trade_date") is not None
    has_by_symbol = any(params.get(k) is not None for k in ("symbol", "start", "end"))
    if has_by_date == has_by_symbol:
        raise ValueError("daily_bars 须二选一指定 trade_date（全市场）或 symbol+start+end（单股）")

    if has_by_date:
        td = parse_iso_date(params["trade_date"], "trade_date")
        api_params = {"trade_date": td.strftime("%Y%m%d")}
    else:
        symbol = normalize_symbol(params.get("symbol"))
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        api_params = {
            "ts_code": symbol,
            "start_date": start_d.strftime("%Y%m%d"),
            "end_date": end_d.strftime("%Y%m%d"),
        }

    token = _require_credential(credential)
    requested_at = now_shanghai()

    daily_rows, daily_trunc, received_at = _call_tushare(
        "daily",
        api_params,
        "ts_code,trade_date,open,high,low,close,pre_close,pct_chg,vol,amount",
        token,
        http,
    )

    gaps: list[Gap] = []
    if daily_trunc:
        gaps.append(
            Gap(code="POSSIBLY_TRUNCATED", message="Tushare daily 返回可能因单次上限截断", source=NAME)
        )

    if not daily_rows:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="Tushare 未返回该交易日数据（当日数据通常收盘后数小时内入库）",
                source=NAME,
            )
        )
        return DataResult(
            dataset="daily_bars",
            source=NAME,
            endpoint="daily+adj_factor",
            requested_at=requested_at,
            received_at=received_at,
            as_of=None,
            units=units_for(PROVIDES["daily_bars"]["fields"]),
            records=[],
            gaps=gaps,
        )

    adj_rows, adj_trunc, adj_received_at = _call_tushare(
        "adj_factor",
        api_params,
        "ts_code,trade_date,adj_factor",
        token,
        http,
    )
    if adj_trunc:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="Tushare adj_factor 返回可能因单次上限截断",
                source=NAME,
                field="adj_factor",
            )
        )

    adj_map: dict[tuple[str, str], float | None] = {}
    for row in adj_rows:
        try:
            adj_sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            continue
        adj_day = parse_compact_date(row.get("trade_date"))
        adj_map[(adj_sym, adj_day)] = parse_number(row.get("adj_factor"))

    records: list[dict[str, Any]] = []
    missing_adj = False
    for row in daily_rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"Tushare daily 代码异常: {row.get('ts_code')!r}") from exc
        trade_day = parse_compact_date(row.get("trade_date"))
        adj_val = adj_map.get((sym, trade_day))
        if adj_val is None:
            missing_adj = True
        records.append(
            {
                "symbol": sym,
                "trade_date": trade_day,
                "open": parse_price(row.get("open")),
                "high": parse_price(row.get("high")),
                "low": parse_price(row.get("low")),
                "close": parse_price(row.get("close")),
                "prev_close": parse_price(row.get("pre_close")),
                "volume": parse_number(row.get("vol"), multiplier=100),
                "amount": parse_number(row.get("amount"), multiplier=1000),
                "pct_change": parse_number(row.get("pct_chg")),
                "adj_factor": adj_val,
            }
        )

    if missing_adj:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="部分或全部记录缺少 Tushare 复权因子",
                source=NAME,
                field="adj_factor",
            )
        )

    return DataResult(
        dataset="daily_bars",
        source=NAME,
        endpoint="daily+adj_factor",
        requested_at=requested_at,
        received_at=adj_received_at,
        as_of=None,
        units=units_for(PROVIDES["daily_bars"]["fields"]),
        records=records,
        gaps=gaps,
    )


def fetch_daily_metrics(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取全市场单日估值与市值指标（daily_basic）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    token = _require_credential(credential)
    requested_at = now_shanghai()

    rows, truncated, received_at = _call_tushare(
        "daily_basic",
        {"trade_date": td.strftime("%Y%m%d")},
        "ts_code,trade_date,turnover_rate,volume_ratio,pe_ttm,pb,total_mv,circ_mv,total_share,float_share",
        token,
        http,
    )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(code="POSSIBLY_TRUNCATED", message="Tushare daily_basic 返回可能被截断", source=NAME)
        )

    if not rows:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="Tushare 未返回该交易日数据（当日数据通常收盘后数小时内入库）",
                source=NAME,
            )
        )
        return DataResult(
            dataset="daily_metrics",
            source=NAME,
            endpoint="daily_basic",
            requested_at=requested_at,
            received_at=received_at,
            as_of=None,
            units=units_for(PROVIDES["daily_metrics"]["fields"]),
            records=[],
            gaps=gaps,
        )

    records: list[dict[str, Any]] = []
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"Tushare daily_basic 代码异常: {row.get('ts_code')!r}") from exc
        records.append(
            {
                "symbol": sym,
                "trade_date": parse_compact_date(row.get("trade_date")),
                "turnover_rate": parse_number(row.get("turnover_rate")),
                "volume_ratio": parse_number(row.get("volume_ratio")),
                "pe_ttm": parse_number(row.get("pe_ttm")),
                "pb": parse_number(row.get("pb")),
                "total_mv": parse_number(row.get("total_mv"), multiplier=10000),
                "float_mv": parse_number(row.get("circ_mv"), multiplier=10000),
                "total_share": parse_number(row.get("total_share"), multiplier=10000),
                "float_share": parse_number(row.get("float_share"), multiplier=10000),
            }
        )

    return DataResult(
        dataset="daily_metrics",
        source=NAME,
        endpoint="daily_basic",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(PROVIDES["daily_metrics"]["fields"]),
        records=records,
        gaps=gaps,
    )


def fetch_stock_list(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取当前在市 A 股列表及行业、上市日。"""
    del params
    token = _require_credential(credential)
    requested_at = now_shanghai()

    rows, truncated, received_at = _call_tushare(
        "stock_basic",
        {"list_status": "L"},
        "ts_code,name,industry,list_date",
        token,
        http,
    )

    records: list[dict[str, Any]] = []
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"Tushare stock_basic 代码异常: {row.get('ts_code')!r}") from exc
        name_raw = row.get("name")
        ind_raw = row.get("industry")
        records.append(
            {
                "symbol": sym,
                "name": str(name_raw).strip() if isinstance(name_raw, str) and name_raw.strip() else None,
                "industry": str(ind_raw).strip() if isinstance(ind_raw, str) and ind_raw.strip() else None,
                "list_date": parse_compact_date(row.get("list_date"), optional=True),
            }
        )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(code="POSSIBLY_TRUNCATED", message="Tushare stock_basic 返回可能被截断", source=NAME)
        )
    if not records:
        gaps.append(Gap(code="NO_DATA", message="Tushare 未返回上市股票列表", source=NAME))

    return DataResult(
        dataset="stock_list",
        source=NAME,
        endpoint="stock_basic",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(PROVIDES["stock_list"]["fields"]),
        records=records,
        gaps=gaps,
    )


def _clean_text(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return None


def fetch_concept_list(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 同花顺板块目录（ths_index）或东财板块目录（dc_index，需 trade_date）。"""
    taxonomy = str(params.get("taxonomy") or "ths").strip().lower()
    if taxonomy not in TAXONOMIES:
        raise ValueError(f"taxonomy 必须是 {TAXONOMIES} 之一，收到: {taxonomy!r}")
    board_type = str(params.get("board_type") or "concept").strip().lower()
    if board_type not in BOARD_TYPES:
        raise ValueError(f"board_type 必须是 {BOARD_TYPES} 之一，收到: {board_type!r}")

    token = _require_credential(credential)
    requested_at = now_shanghai()

    if taxonomy == "ths":
        ts_type = _THS_BOARD_TYPE_TO_CODE[board_type]
        rows, truncated, received_at = _call_tushare_paginated(
            "ths_index",
            {"exchange": "A", "type": ts_type},
            "ts_code,name,count,exchange,list_date,type",
            token,
            http,
            page_size=_DEFAULT_PAGE_SIZE,
        )
        records: list[dict[str, Any]] = []
        for row in rows:
            try:
                bc = normalize_board_code(row.get("ts_code"))
            except ValueError as exc:
                raise SourceError("SOURCE_RESPONSE", f"Tushare ths_index 代码异常: {row.get('ts_code')!r}") from exc
            raw_type = str(row.get("type") or "").strip()
            records.append(
                {
                    "board_code": bc,
                    "board_name": _clean_text(row.get("name")),
                    "board_type": _THS_CODE_TO_BOARD_TYPE.get(raw_type, board_type),
                    "taxonomy": "ths",
                    "member_count": parse_int(row.get("count")),
                    "list_date": parse_compact_date(row.get("list_date"), optional=True),
                }
            )
        gaps: list[Gap] = []
        if truncated:
            gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare ths_index 返回可能被截断", source=NAME))
        if not records:
            gaps.append(Gap(code="NO_DATA", message=f"Tushare ths_index 未返回 {board_type} 板块", source=NAME))
        return DataResult(
            dataset="concept_list",
            source=NAME,
            endpoint="ths_index",
            requested_at=requested_at,
            received_at=received_at,
            as_of=None,
            units=units_for(_CONCEPT_LIST_THS_FIELDS, dataset="concept_list"),
            records=records,
            gaps=gaps,
        )

    if board_type not in _DC_BOARD_TYPE_TO_IDX:
        raise SourceError("CAPABILITY_UNAVAILABLE", f"Tushare dc_index 不支持板块类型 {board_type!r}")
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    rows, truncated, received_at = _call_tushare_paginated(
        "dc_index",
        {"trade_date": td.strftime("%Y%m%d"), "idx_type": _DC_BOARD_TYPE_TO_IDX[board_type]},
        "ts_code,trade_date,name,idx_type",
        token,
        http,
        page_size=_DEFAULT_PAGE_SIZE,
    )
    records = []
    for row in rows:
        try:
            bc = normalize_board_code(row.get("ts_code"))
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"Tushare dc_index 代码异常: {row.get('ts_code')!r}") from exc
        raw_it = str(row.get("idx_type") or "").strip()
        records.append(
            {
                "board_code": bc,
                "board_name": _clean_text(row.get("name")),
                "board_type": _DC_IDX_TO_BOARD_TYPE.get(raw_it, board_type),
                "taxonomy": "dc",
                "member_count": None,
                "list_date": None,
            }
        )
    gaps = missing_field_gaps("concept_list", _CONCEPT_LIST_DC_FIELDS, NAME)
    if truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare dc_index 返回可能被截断", source=NAME))
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare dc_index 在 {td.isoformat()} 未返回 {board_type} 板块",
                source=NAME,
            )
        )
    return DataResult(
        dataset="concept_list",
        source=NAME,
        endpoint="dc_index",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_CONCEPT_LIST_DC_FIELDS, dataset="concept_list"),
        records=records,
        gaps=gaps,
    )


def fetch_concept_members(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 同花顺（ths_member）或东财（dc_member）板块成分与个股反查映射。"""
    raw_board = params.get("board_code")
    raw_symbols = params.get("symbols")
    if (raw_board is None) == (raw_symbols is None):
        raise ValueError("concept_members 须二选一指定 board_code 或 symbols")

    raw_tax = params.get("taxonomy")
    if raw_board is not None:
        board_code = normalize_board_code(raw_board)
        inferred_tax = "dc" if board_code.endswith(".DC") else "ths"
        taxonomy = str(raw_tax).strip().lower() if raw_tax is not None else inferred_tax
        if taxonomy != inferred_tax:
            raise ValueError(f"板块代码 {board_code} 与 taxonomy={taxonomy!r} 不匹配")
    else:
        board_code = None
        taxonomy = str(raw_tax or "ths").strip().lower()
        if taxonomy not in TAXONOMIES:
            raise ValueError(f"taxonomy 必须是 {TAXONOMIES} 之一，收到: {taxonomy!r}")

    token = _require_credential(credential)
    requested_at = now_shanghai()
    filtered_non_a = 0
    gaps: list[Gap] = []

    if taxonomy == "ths":
        if board_code is not None:
            if not board_code.endswith(".TI"):
                raise SourceError("CAPABILITY_UNAVAILABLE", f"Tushare ths_member 仅支持同花顺板块 (.TI): {board_code}")
            rows, truncated, received_at = _call_tushare_paginated(
                "ths_member",
                {"ts_code": board_code},
                "ts_code,con_code,con_name",
                token,
                http,
                page_size=_DEFAULT_PAGE_SIZE,
            )
            records: list[dict[str, Any]] = []
            for row in rows:
                try:
                    sym = normalize_symbol(str(row.get("con_code") or ""))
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
                        "name": _clean_text(row.get("con_name")),
                        "trade_date": None,
                    }
                )
            gaps = missing_field_gaps("concept_members", _CONCEPT_MEMBERS_THS_FIELDS, NAME)
            if truncated:
                gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare ths_member 返回可能被截断", source=NAME))
            if not records:
                gaps.append(
                    Gap(code="NO_DATA", message=f"Tushare ths_member 未返回板块 {board_code} 成分", source=NAME, symbol=board_code)
                )
            notes = [f"Tushare ths_member 已过滤非 A 股代码 {filtered_non_a} 条"] if filtered_non_a else []
            return DataResult(
                dataset="concept_members",
                source=NAME,
                endpoint="ths_member",
                requested_at=requested_at,
                received_at=received_at,
                as_of=None,
                units=units_for(_CONCEPT_MEMBERS_THS_FIELDS, dataset="concept_members"),
                records=records,
                gaps=gaps,
                notes=notes,
            )

        if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
            raise ValueError("concept_members 的 symbols 必须是非空列表")
        symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))
        raw_btype = params.get("board_type")
        allowed_boards: dict[str, tuple[str | None, str]] | None = None
        if raw_btype is not None:
            btype = str(raw_btype).strip().lower()
            if btype not in _THS_BOARD_TYPE_TO_CODE:
                raise ValueError(f"board_type 必须是 {BOARD_TYPES} 之一，收到: {raw_btype!r}")
            idx_rows, _, _ = _call_tushare_paginated(
                "ths_index",
                {"exchange": "A", "type": _THS_BOARD_TYPE_TO_CODE[btype]},
                "ts_code,name,type",
                token,
                http,
                page_size=_DEFAULT_PAGE_SIZE,
            )
            allowed_boards = {}
            for ir in idx_rows:
                try:
                    ibc = normalize_board_code(ir.get("ts_code"))
                except ValueError:
                    continue
                allowed_boards[ibc] = (_clean_text(ir.get("name")), btype)

        records = []
        latest_received: datetime | None = None
        any_truncated = False
        for sym in symbols:
            rows, trunc, received_at = _call_tushare_paginated(
                "ths_member",
                {"con_code": sym},
                "ts_code,con_code,con_name",
                token,
                http,
                page_size=_DEFAULT_PAGE_SIZE,
            )
            latest_received = received_at
            any_truncated = any_truncated or trunc
            matched_for_sym = 0
            for row in rows:
                try:
                    bc = normalize_board_code(row.get("ts_code"))
                except ValueError:
                    continue
                if allowed_boards is not None:
                    if bc not in allowed_boards:
                        continue
                    bname, btype_val = allowed_boards[bc]
                else:
                    bname, btype_val = None, None
                matched_for_sym += 1
                records.append(
                    {
                        "board_code": bc,
                        "board_name": bname,
                        "board_type": btype_val,
                        "taxonomy": "ths",
                        "symbol": sym,
                        "name": _clean_text(row.get("con_name")),
                        "trade_date": None,
                    }
                )
            if matched_for_sym == 0:
                gaps.append(Gap(code="NO_DATA", message="Tushare ths_member 未返回该标的所属板块", source=NAME, symbol=sym))

        provided = _CONCEPT_MEMBERS_THS_ENRICHED_FIELDS if allowed_boards is not None else _CONCEPT_MEMBERS_THS_FIELDS
        gaps = missing_field_gaps("concept_members", provided, NAME) + gaps
        if any_truncated:
            gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare ths_member 返回可能被截断", source=NAME))
        return DataResult(
            dataset="concept_members",
            source=NAME,
            endpoint="ths_member" if allowed_boards is None else "ths_member+ths_index",
            requested_at=requested_at,
            received_at=latest_received,
            as_of=None,
            units=units_for(provided, dataset="concept_members"),
            records=records,
            gaps=gaps,
        )

    # DC taxonomy: requires trade_date for PIT consistency
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_compact = td.strftime("%Y%m%d")
    records = []
    latest_received = None
    any_truncated = False

    if board_code is not None:
        rows, any_truncated, latest_received = _call_tushare_paginated(
            "dc_member",
            {"trade_date": td_compact, "ts_code": board_code},
            "trade_date,ts_code,con_code,name",
            token,
            http,
            page_size=_DEFAULT_PAGE_SIZE,
        )
        for row in rows:
            try:
                sym = normalize_symbol(str(row.get("con_code") or ""))
            except ValueError:
                filtered_non_a += 1
                continue
            records.append(
                {
                    "board_code": board_code,
                    "board_name": None,
                    "board_type": None,
                    "taxonomy": "dc",
                    "symbol": sym,
                    "name": _clean_text(row.get("name")),
                    "trade_date": parse_compact_date(row.get("trade_date")),
                }
            )
        if not records:
            gaps.append(
                Gap(code="NO_DATA", message=f"Tushare dc_member 在 {td.isoformat()} 未返回 {board_code} 成分", source=NAME, symbol=board_code)
            )
    else:
        if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
            raise ValueError("concept_members 的 symbols 必须是非空列表")
        symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))
        for sym in symbols:
            rows, trunc, received_at = _call_tushare_paginated(
                "dc_member",
                {"trade_date": td_compact, "con_code": sym},
                "trade_date,ts_code,con_code,name",
                token,
                http,
                page_size=_DEFAULT_PAGE_SIZE,
            )
            latest_received = received_at
            any_truncated = any_truncated or trunc
            matched_for_sym = 0
            for row in rows:
                try:
                    bc = normalize_board_code(row.get("ts_code"))
                except ValueError:
                    continue
                matched_for_sym += 1
                records.append(
                    {
                        "board_code": bc,
                        "board_name": None,
                        "board_type": None,
                        "taxonomy": "dc",
                        "symbol": sym,
                        "name": _clean_text(row.get("name")),
                        "trade_date": parse_compact_date(row.get("trade_date")),
                    }
                )
            if matched_for_sym == 0:
                gaps.append(
                    Gap(code="NO_DATA", message=f"Tushare dc_member 在 {td.isoformat()} 未返回该标的所属板块", source=NAME, symbol=sym)
                )

    gaps = missing_field_gaps("concept_members", _CONCEPT_MEMBERS_DC_FIELDS, NAME) + gaps
    if any_truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare dc_member 返回可能被截断", source=NAME))
    notes = [f"Tushare dc_member 已过滤非 A 股代码 {filtered_non_a} 条"] if filtered_non_a else []
    return DataResult(
        dataset="concept_members",
        source=NAME,
        endpoint="dc_member",
        requested_at=requested_at,
        received_at=latest_received,
        as_of=None,
        units=units_for(_CONCEPT_MEMBERS_DC_FIELDS, dataset="concept_members"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_board_index_bars(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 板块/宽基指数日线（ths_daily / dc_daily / index_daily；成交量 ×100 换算为股，index_daily 成交额 ×1000 换算为元）。"""
    has_by_date = params.get("trade_date") is not None
    raw_symbol = params.get("symbol")
    raw_symbols = params.get("symbols")
    if has_by_date and (raw_symbol is not None or raw_symbols is not None or params.get("start") is not None or params.get("end") is not None):
        raise ValueError("board_index_bars 不能同时指定 trade_date 和 symbol/symbols")
    if raw_symbol is not None and raw_symbols is not None:
        raise ValueError("board_index_bars 不能同时指定 symbol 和 symbols")
    if not has_by_date and raw_symbol is None and raw_symbols is None:
        raise ValueError("board_index_bars 须指定 trade_date 或 symbol/symbols+start+end")

    codes: list[str] = []
    is_broad = False
    if not has_by_date:
        if raw_symbol is not None:
            codes = [normalize_board_code(raw_symbol)]
        else:
            if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
                raise ValueError("symbols 必须是非空列表")
            codes = list(dict.fromkeys(normalize_board_code(s) for s in raw_symbols))
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        is_dc = all(c.endswith(".DC") for c in codes)
        any_dc = any(c.endswith(".DC") for c in codes)
        if any_dc and not is_dc:
            raise ValueError("board_index_bars 不能混用 .DC 与非 .DC 板块代码")
        taxonomy = str(params.get("taxonomy") or ("dc" if is_dc else "ths")).strip().lower()
        if is_dc and taxonomy != "dc":
            raise ValueError("东财 .DC 代码必须使用 taxonomy='dc'")
        if not is_dc and taxonomy == "dc":
            raise ValueError("taxonomy='dc' 仅支持 .DC 板块代码")
        if taxonomy == "ths":
            if all(c.endswith(_BROAD_INDEX_SUFFIXES) for c in codes):
                is_broad = True
            elif not all(c.endswith(".TI") for c in codes):
                raise SourceError(
                    "CAPABILITY_UNAVAILABLE",
                    "Tushare board_index_bars 仅支持同花顺板块(.TI)、东财板块(.DC)或宽基指数(.SH/.SZ/.CSI)，不支持混用或其他后缀",
                )
    else:
        td = parse_iso_date(params["trade_date"], "trade_date")
        taxonomy = str(params.get("taxonomy") or "ths").strip().lower()
        if taxonomy not in TAXONOMIES:
            raise ValueError(f"taxonomy 必须是 {TAXONOMIES} 之一，收到: {taxonomy!r}")

    token = _require_credential(credential)
    requested_at = now_shanghai()
    is_ths = taxonomy == "ths" and not is_broad
    if is_broad:
        api_name = "index_daily"
        fields_str = "ts_code,trade_date,open,high,low,close,pre_close,pct_chg,vol,amount"
        provided = _INDEX_DAILY_FIELDS
    elif is_ths:
        api_name = "ths_daily"
        fields_str = "ts_code,trade_date,open,high,low,close,pre_close,pct_change,vol,turnover_rate,total_mv,float_mv"
        provided = _THS_DAILY_FIELDS
    else:
        api_name = "dc_daily"
        fields_str = "ts_code,trade_date,open,high,low,close,pct_change,vol,amount,turnover_rate"
        provided = _DC_DAILY_FIELDS

    raw_rows: list[dict[str, Any]] = []
    any_truncated = False
    latest_received: datetime | None = None
    gaps: list[Gap] = missing_field_gaps("board_index_bars", provided, NAME)

    if has_by_date:
        api_params: dict[str, Any] = {"trade_date": td.strftime("%Y%m%d")}
        if not is_ths and params.get("board_type") is not None:
            btype = str(params["board_type"]).strip().lower()
            if btype not in _DC_BOARD_TYPE_TO_IDX:
                raise SourceError("CAPABILITY_UNAVAILABLE", f"Tushare dc_daily 不支持板块类型 {btype!r}")
            api_params["idx_type"] = _DC_BOARD_TYPE_TO_IDX[btype]
        raw_rows, any_truncated, latest_received = _call_tushare_paginated(
            api_name,
            api_params,
            fields_str,
            token,
            http,
            page_size=_DEFAULT_PAGE_SIZE,
        )
    else:
        for bc in codes:
            rows, trunc, received_at = _call_tushare_paginated(
                api_name,
                {
                    "ts_code": bc,
                    "start_date": start_d.strftime("%Y%m%d"),
                    "end_date": end_d.strftime("%Y%m%d"),
                },
                fields_str,
                token,
                http,
                page_size=_DEFAULT_PAGE_SIZE,
            )
            latest_received = received_at
            any_truncated = any_truncated or trunc
            if not rows:
                gaps.append(
                    Gap(code="NO_DATA", message=f"Tushare {api_name} 未返回该指数/板块区间日线", source=NAME, symbol=bc)
                )
            raw_rows.extend(rows)

    records: list[dict[str, Any]] = []
    for row in raw_rows:
        try:
            bc = normalize_board_code(row.get("ts_code"))
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"Tushare {api_name} 代码异常: {row.get('ts_code')!r}") from exc
        if is_broad:
            prev_close_val = parse_price(row.get("pre_close"))
            amount_val = parse_number(row.get("amount"), multiplier=1000)
            pct_val = parse_number(row.get("pct_chg"))
            turnover_val = None
            total_mv_val = None
            float_mv_val = None
        elif is_ths:
            prev_close_val = parse_price(row.get("pre_close"))
            amount_val = None
            pct_val = parse_number(row.get("pct_change"))
            turnover_val = parse_number(row.get("turnover_rate"))
            total_mv_val = parse_number(row.get("total_mv"))
            float_mv_val = parse_number(row.get("float_mv"))
        else:
            prev_close_val = None
            amount_val = parse_number(row.get("amount"))
            pct_val = parse_number(row.get("pct_change"))
            turnover_val = parse_number(row.get("turnover_rate"))
            total_mv_val = None
            float_mv_val = None
        records.append(
            {
                "board_code": bc,
                "trade_date": parse_compact_date(row.get("trade_date")),
                "open": parse_price(row.get("open")),
                "high": parse_price(row.get("high")),
                "low": parse_price(row.get("low")),
                "close": parse_price(row.get("close")),
                "prev_close": prev_close_val,
                "volume": parse_number(row.get("vol"), multiplier=100),
                "amount": amount_val,
                "pct_change": pct_val,
                "turnover_rate": turnover_val,
                "total_mv": total_mv_val,
                "float_mv": float_mv_val,
            }
        )
    records.sort(key=lambda item: (item["board_code"], item["trade_date"]))

    if any_truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message=f"Tushare {api_name} 返回可能被截断", source=NAME))
    if has_by_date and not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare {api_name} 在 {td.isoformat()} 未返回数据（当日数据通常盘后入库）",
                source=NAME,
            )
        )

    return DataResult(
        dataset="board_index_bars",
        source=NAME,
        endpoint=api_name,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=None,
        units=units_for(provided, dataset="board_index_bars"),
        records=records,
        gaps=gaps,
    )


def fetch_limit_pool(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 盘后涨跌停与炸板池（limit_list_d，不含 ST 股；金额与市值均为元）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    pool_type = str(params.get("pool_type") or "all").strip().lower()
    if pool_type not in LIMIT_POOL_TYPES:
        raise ValueError(f"pool_type 必须是 {LIMIT_POOL_TYPES} 之一，收到: {pool_type!r}")

    token = _require_credential(credential)
    requested_at = now_shanghai()
    api_params: dict[str, Any] = {"trade_date": td.strftime("%Y%m%d")}
    if pool_type != "all":
        api_params["limit_type"] = _LIMIT_POOL_TO_TS[pool_type]

    rows, truncated, received_at = _call_tushare_paginated(
        "limit_list_d",
        api_params,
        "trade_date,ts_code,industry,name,close,pct_chg,amount,limit_amount,float_mv,total_mv,turnover_ratio,fd_amount,first_time,last_time,open_times,up_stat,limit_times,limit",
        token,
        http,
        page_size=_DEFAULT_PAGE_SIZE,
    )

    records: list[dict[str, Any]] = []
    filtered_non_a = 0
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        raw_lim = str(row.get("limit") or "").strip().upper()
        mapped_pool = _TS_TO_LIMIT_POOL.get(raw_lim)
        if mapped_pool is None:
            raise SourceError("SOURCE_RESPONSE", f"Tushare limit_list_d 未知 limit 类型: {raw_lim!r}")
        records.append(
            {
                "symbol": sym,
                "name": _clean_text(row.get("name")),
                "trade_date": parse_compact_date(row.get("trade_date")),
                "pool_type": mapped_pool,
                "close": parse_price(row.get("close")),
                "pct_change": parse_number(row.get("pct_chg")),
                "amount": parse_number(row.get("amount")),
                "turnover_rate": parse_number(row.get("turnover_ratio")),
                "seal_amount": parse_number(row.get("fd_amount")),
                "max_seal_amount": None,
                "first_limit_time": parse_clock_time(row.get("first_time")),
                "last_limit_time": parse_clock_time(row.get("last_time")),
                "open_times": parse_int(row.get("open_times")),
                "limit_times": parse_int(row.get("limit_times")),
                "limit_stat_text": _clean_text(row.get("up_stat")),
                "limit_reason": None,
                "is_st": None,
                "is_new": None,
                "industry": _clean_text(row.get("industry")),
                "total_mv": parse_number(row.get("total_mv")),
                "float_mv": parse_number(row.get("float_mv")),
            }
        )

    gaps = missing_field_gaps("limit_pool", _LIMIT_POOL_FIELDS, NAME)
    if truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare limit_list_d 返回可能被截断", source=NAME))
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare limit_list_d 在 {td.isoformat()} 未返回 {pool_type} 记录",
                source=NAME,
            )
        )
    notes = ["Tushare limit_list_d 不包含 ST 股票"]
    if filtered_non_a:
        notes.append(f"Tushare limit_list_d 已过滤非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="limit_pool",
        source=NAME,
        endpoint="limit_list_d",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_LIMIT_POOL_FIELDS, dataset="limit_pool"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_price_limits(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 每日涨跌停价格（stk_limit，分页拉取并过滤 B 股等非 A 股代码）。"""
    has_by_date = params.get("trade_date") is not None
    has_by_symbol = any(params.get(k) is not None for k in ("symbol", "start", "end"))
    if has_by_date == has_by_symbol:
        raise ValueError("price_limits 须二选一指定 trade_date（全市场）或 symbol+start+end（单股）")

    if has_by_date:
        td = parse_iso_date(params["trade_date"], "trade_date")
        api_params: dict[str, Any] = {"trade_date": td.strftime("%Y%m%d")}
    else:
        symbol = normalize_symbol(params.get("symbol"))
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        api_params = {
            "ts_code": symbol,
            "start_date": start_d.strftime("%Y%m%d"),
            "end_date": end_d.strftime("%Y%m%d"),
        }

    token = _require_credential(credential)
    requested_at = now_shanghai()
    rows, truncated, received_at = _call_tushare_paginated(
        "stk_limit",
        api_params,
        "trade_date,ts_code,pre_close,up_limit,down_limit",
        token,
        http,
        page_size=_LARGE_PAGE_SIZE,
    )

    records: list[dict[str, Any]] = []
    filtered_non_a = 0
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        records.append(
            {
                "symbol": sym,
                "trade_date": parse_compact_date(row.get("trade_date")),
                "prev_close": parse_price(row.get("pre_close")),
                "limit_up": parse_price(row.get("up_limit")),
                "limit_down": parse_price(row.get("down_limit")),
            }
        )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare stk_limit 返回可能被截断", source=NAME))
    if not records:
        gaps.append(Gap(code="NO_DATA", message="Tushare stk_limit 未返回有效涨跌停价记录", source=NAME))
    notes = [f"Tushare stk_limit 已过滤非 A 股代码 {filtered_non_a} 条"] if filtered_non_a else []

    return DataResult(
        dataset="price_limits",
        source=NAME,
        endpoint="stk_limit",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_PRICE_LIMITS_FIELDS, dataset="price_limits"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_stock_moneyflow(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 东财个股资金流（moneyflow_dc；分页拉取，原值万元统一 ×10000 换算为元）。"""
    has_by_date = params.get("trade_date") is not None
    has_by_symbol = any(params.get(k) is not None for k in ("symbol", "start", "end"))
    if has_by_date == has_by_symbol:
        raise ValueError("stock_moneyflow 须二选一指定 trade_date（全市场）或 symbol+start+end（单股）")

    if has_by_date:
        td = parse_iso_date(params["trade_date"], "trade_date")
        api_params: dict[str, Any] = {"trade_date": td.strftime("%Y%m%d")}
    else:
        symbol = normalize_symbol(params.get("symbol"))
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        api_params = {
            "ts_code": symbol,
            "start_date": start_d.strftime("%Y%m%d"),
            "end_date": end_d.strftime("%Y%m%d"),
        }

    token = _require_credential(credential)
    requested_at = now_shanghai()
    rows, truncated, received_at = _call_tushare_paginated(
        "moneyflow_dc",
        api_params,
        "trade_date,ts_code,name,pct_change,close,net_amount,net_amount_rate,buy_elg_amount,buy_elg_amount_rate,buy_lg_amount,buy_lg_amount_rate,buy_md_amount,buy_md_amount_rate,buy_sm_amount,buy_sm_amount_rate",
        token,
        http,
        page_size=_LARGE_PAGE_SIZE,
    )

    records: list[dict[str, Any]] = []
    filtered_non_a = 0
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        records.append(
            {
                "symbol": sym,
                "name": _clean_text(row.get("name")),
                "trade_date": parse_compact_date(row.get("trade_date")),
                "close": parse_price(row.get("close")),
                "pct_change": parse_number(row.get("pct_change")),
                "net_inflow": parse_number(row.get("net_amount"), multiplier=10000),
                "net_inflow_rate": parse_number(row.get("net_amount_rate")),
                "elg_net_inflow": parse_number(row.get("buy_elg_amount"), multiplier=10000),
                "elg_net_inflow_rate": parse_number(row.get("buy_elg_amount_rate")),
                "lg_net_inflow": parse_number(row.get("buy_lg_amount"), multiplier=10000),
                "lg_net_inflow_rate": parse_number(row.get("buy_lg_amount_rate")),
                "md_net_inflow": parse_number(row.get("buy_md_amount"), multiplier=10000),
                "md_net_inflow_rate": parse_number(row.get("buy_md_amount_rate")),
                "sm_net_inflow": parse_number(row.get("buy_sm_amount"), multiplier=10000),
                "sm_net_inflow_rate": parse_number(row.get("buy_sm_amount_rate")),
            }
        )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare moneyflow_dc 返回可能被截断", source=NAME))
    if not records:
        gaps.append(Gap(code="NO_DATA", message="Tushare moneyflow_dc 未返回有效个股资金流记录", source=NAME))
    notes = [f"Tushare moneyflow_dc 已过滤非 A 股代码 {filtered_non_a} 条"] if filtered_non_a else []

    return DataResult(
        dataset="stock_moneyflow",
        source=NAME,
        endpoint="moneyflow_dc",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_STOCK_MONEYFLOW_FIELDS, dataset="stock_moneyflow"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_board_moneyflow(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 东财板块资金流（moneyflow_ind_dc；原值即为元，不乘 10000）。"""
    has_by_date = params.get("trade_date") is not None
    has_by_symbol = any(params.get(k) is not None for k in ("symbol", "start", "end"))
    if has_by_date == has_by_symbol:
        raise ValueError("board_moneyflow 须二选一指定 trade_date（全板块）或 symbol+start+end（单板块）")

    if has_by_date:
        td = parse_iso_date(params["trade_date"], "trade_date")
        api_params: dict[str, Any] = {"trade_date": td.strftime("%Y%m%d")}
        raw_btype = params.get("board_type")
        if raw_btype is not None:
            btype = str(raw_btype).strip().lower()
            if btype not in _DC_MF_TYPE_TO_CN:
                raise SourceError("CAPABILITY_UNAVAILABLE", f"Tushare moneyflow_ind_dc 不支持板块类型 {btype!r}")
            api_params["content_type"] = _DC_MF_TYPE_TO_CN[btype]
    else:
        board_code = normalize_board_code(params.get("symbol"))
        if not board_code.endswith(".DC"):
            raise SourceError("CAPABILITY_UNAVAILABLE", f"Tushare moneyflow_ind_dc 仅支持东财 .DC 板块代码: {board_code}")
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        api_params = {
            "ts_code": board_code,
            "start_date": start_d.strftime("%Y%m%d"),
            "end_date": end_d.strftime("%Y%m%d"),
        }

    token = _require_credential(credential)
    requested_at = now_shanghai()
    rows, truncated, received_at = _call_tushare_paginated(
        "moneyflow_ind_dc",
        api_params,
        "trade_date,content_type,ts_code,name,pct_change,close,net_amount,net_amount_rate,buy_elg_amount,buy_elg_amount_rate,buy_lg_amount,buy_lg_amount_rate,buy_md_amount,buy_md_amount_rate,buy_sm_amount,buy_sm_amount_rate,rank",
        token,
        http,
        page_size=_DEFAULT_PAGE_SIZE,
    )

    records: list[dict[str, Any]] = []
    for row in rows:
        try:
            bc = normalize_board_code(row.get("ts_code"))
        except ValueError as exc:
            raise SourceError("SOURCE_RESPONSE", f"Tushare moneyflow_ind_dc 代码异常: {row.get('ts_code')!r}") from exc
        raw_ct = str(row.get("content_type") or "").strip()
        records.append(
            {
                "board_code": bc,
                "board_name": _clean_text(row.get("name")),
                "board_type": _DC_CN_TO_MF_TYPE.get(raw_ct, raw_ct or None),
                "taxonomy": "dc",
                "trade_date": parse_compact_date(row.get("trade_date")),
                "close": parse_price(row.get("close")),
                "pct_change": parse_number(row.get("pct_change")),
                "net_inflow": parse_number(row.get("net_amount")),
                "net_inflow_rate": parse_number(row.get("net_amount_rate")),
                "elg_net_inflow": parse_number(row.get("buy_elg_amount")),
                "elg_net_inflow_rate": parse_number(row.get("buy_elg_amount_rate")),
                "lg_net_inflow": parse_number(row.get("buy_lg_amount")),
                "lg_net_inflow_rate": parse_number(row.get("buy_lg_amount_rate")),
                "md_net_inflow": parse_number(row.get("buy_md_amount")),
                "md_net_inflow_rate": parse_number(row.get("buy_md_amount_rate")),
                "sm_net_inflow": parse_number(row.get("buy_sm_amount")),
                "sm_net_inflow_rate": parse_number(row.get("buy_sm_amount_rate")),
                "rank": parse_int(row.get("rank")),
            }
        )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare moneyflow_ind_dc 返回可能被截断", source=NAME))
    if not records:
        gaps.append(Gap(code="NO_DATA", message="Tushare moneyflow_ind_dc 未返回有效板块资金流记录", source=NAME))

    return DataResult(
        dataset="board_moneyflow",
        source=NAME,
        endpoint="moneyflow_ind_dc",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_BOARD_MONEYFLOW_FIELDS, dataset="board_moneyflow"),
        records=records,
        gaps=gaps,
    )


def _financial_periods_for(trade_day: Any) -> list[str]:
    """返回指定交易日计算 PIT TTM 及上期环比加速所需的最小季度报告期集合（YYYYMMDD 降序）。"""
    y = trade_day.year
    m = trade_day.month
    if m <= 4:
        raw = [
            f"{y}0331",
            f"{y - 1}1231",
            f"{y - 1}0930",
            f"{y - 1}0630",
            f"{y - 1}0331",
            f"{y - 2}1231",
            f"{y - 2}0930",
            f"{y - 2}0630",
        ]
    elif m <= 8:
        raw = [
            f"{y}0630",
            f"{y}0331",
            f"{y - 1}1231",
            f"{y - 1}0930",
            f"{y - 1}0630",
            f"{y - 1}0331",
            f"{y - 2}1231",
            f"{y - 2}0930",
        ]
    else:
        raw = [
            f"{y}0930",
            f"{y}0630",
            f"{y}0331",
            f"{y - 1}1231",
            f"{y - 1}0930",
            f"{y - 1}0630",
            f"{y - 1}0331",
        ]
    cutoff = trade_day.strftime("%Y%m%d")
    return [p for p in raw if p <= cutoff]


def _resolve_rev_yoy(
    fi_p: dict[str, dict[str, Any]],
    inc_p: dict[str, dict[str, Any]],
    period: str,
    *,
    max_ann: str | None = None,
) -> float | None:
    """提取单期营收同比增速（优先 fina_indicator.or_yoy，缺失时回退合并利润表同比计算）。"""
    fi_cur = fi_p.get(period)
    rev_yoy: float | None = fi_cur.get("or_yoy") if fi_cur else None
    if rev_yoy is not None:
        return float(rev_yoy)
    year = int(period[:4])
    prev_same_p = f"{year - 1}{period[4:]}"
    inc_cur = inc_p.get(period)
    inc_prev = inc_p.get(prev_same_p)
    if (
        inc_cur is not None
        and inc_prev is not None
        and (max_ann is None or str(inc_prev["_ann_date"]) <= max_ann)
        and inc_cur.get("revenue") is not None
        and inc_prev.get("revenue") is not None
        and float(inc_prev["revenue"]) > 0
    ):
        return round((float(inc_cur["revenue"]) / float(inc_prev["revenue"]) - 1.0) * 100.0, 4)
    return None


def _effective_ann_date(row: dict[str, Any]) -> str | None:
    """提取实际可用公告日 max(ann_date, f_ann_date)，解析失败或缺失返回 None。"""
    dates: list[str] = []
    for key in ("f_ann_date", "ann_date"):
        raw = row.get(key)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        try:
            iso = parse_compact_date(raw, optional=True)
        except SourceError:
            continue
        if iso:
            dates.append(iso)
    return max(dates) if dates else None


def _merge_pit_period_rows(
    raw_rows: list[dict[str, Any]],
    *,
    trade_date_iso: str,
    numeric_fields: tuple[str, ...],
    require_consolidated: bool = False,
) -> tuple[dict[str, dict[str, dict[str, Any]]], int]:
    """按严格 PIT（eff_ann < trade_date）过滤并合并同报告期 update_flag 0/1 记录。"""
    staged: dict[tuple[str, str], dict[str, tuple[str, dict[str, float | None]]]] = {}
    filtered_non_a = 0

    for row in raw_rows:
        if require_consolidated:
            rt = str(row.get("report_type") or "").strip()
            if rt and rt != "1":
                continue
        raw_code = str(row.get("ts_code") or "").strip()
        try:
            sym = normalize_symbol(raw_code)
        except ValueError:
            filtered_non_a += 1
            continue
        try:
            end_iso = parse_compact_date(row.get("end_date"), optional=True)
        except SourceError:
            continue
        if not end_iso or end_iso > trade_date_iso:
            continue
        eff_ann = _effective_ann_date(row)
        # 硬约束：财报按公开后次交易日可用，严格要求公告日早于当前交易日
        if not eff_ann or eff_ann >= trade_date_iso:
            continue

        flag = "1" if str(row.get("update_flag") or "0").strip() == "1" else "0"
        vals: dict[str, float | None] = {}
        for fld in numeric_fields:
            vals[fld] = parse_number(row.get(fld))

        key = (sym, end_iso)
        slot = staged.setdefault(key, {})
        existing = slot.get(flag)
        if existing is None or eff_ann >= existing[0]:
            slot[flag] = (eff_ann, vals)

    merged: dict[str, dict[str, dict[str, Any]]] = {}
    restatement_fields = frozenset(
        {"profit_dedt", "n_income_attr_p", "revenue", "n_cashflow_act", "total_hldr_eqy_exc_min_int"}
    )
    for (sym, end_iso), by_flag in staged.items():
        ann_dates: list[str] = []
        combined: dict[str, Any] = {fld: None for fld in numeric_fields}
        for flag in ("0", "1"):
            entry = by_flag.get(flag)
            if entry is None:
                continue
            ann_dates.append(entry[0])
            for fld in numeric_fields:
                if entry[1][fld] is not None:
                    combined[fld] = entry[1][fld]
        combined["_ann_date"] = max(ann_dates)
        restatement_ann: str | None = None
        if "0" in by_flag and "1" in by_flag:
            ann0, vals0 = by_flag["0"]
            ann1, vals1 = by_flag["1"]
            if ann1 > ann0:
                for fld in numeric_fields:
                    if fld not in restatement_fields:
                        continue
                    v0, v1 = vals0.get(fld), vals1.get(fld)
                    if v0 is None or v1 is None:
                        continue
                    if abs(v1 - v0) / max(abs(v0), 1.0) > 1e-6:
                        restatement_ann = ann1
                        break
        combined["_restatement_ann_date"] = restatement_ann
        merged.setdefault(sym, {})[end_iso] = combined
    return merged, filtered_non_a


def _compute_ttm_flow(
    sym_periods: dict[str, dict[str, Any]],
    latest_period: str,
    field: str,
) -> tuple[float | None, str | None]:
    """按年报直取、年内季报 `本期 + 上年年报 - 上年同期` 拼装 TTM；任一组件缺失返回 None。"""
    cur = sym_periods.get(latest_period)
    if cur is None or cur.get(field) is None:
        return None, None
    cur_val = float(cur[field])
    cur_ann = str(cur["_ann_date"])
    if latest_period.endswith("-12-31"):
        return cur_val, cur_ann

    year = int(latest_period[:4])
    prev_annual_key = f"{year - 1}-12-31"
    prev_same_key = f"{year - 1}{latest_period[4:]}"
    prev_ann_row = sym_periods.get(prev_annual_key)
    prev_same_row = sym_periods.get(prev_same_key)
    if (
        prev_ann_row is None
        or prev_same_row is None
        or prev_ann_row.get(field) is None
        or prev_same_row.get(field) is None
    ):
        return None, None

    ttm_val = cur_val + float(prev_ann_row[field]) - float(prev_same_row[field])
    latest_ann = max(cur_ann, str(prev_ann_row["_ann_date"]), str(prev_same_row["_ann_date"]))
    return ttm_val, latest_ann


def _compute_period_pit_ttm_state(
    fi_p: dict[str, dict[str, Any]],
    inc_p: dict[str, dict[str, Any]],
    cf_p: dict[str, dict[str, Any]],
    bs_p: dict[str, dict[str, Any]],
    period: str,
) -> dict[str, Any]:
    """计算单期严格 PIT TTM 原始指标与解锁公告日（绝不填零、绝不截尾）。"""
    year = int(period[:4])
    prev_same_p = f"{year - 1}{period[4:]}"

    ded_ttm, ded_ann = _compute_ttm_flow(fi_p, period, "profit_dedt")
    np_ttm, np_ann = _compute_ttm_flow(inc_p, period, "n_income_attr_p")
    rev_ttm, rev_ann = _compute_ttm_flow(inc_p, period, "revenue")
    ocf_ttm, ocf_ann = _compute_ttm_flow(cf_p, period, "n_cashflow_act")

    fi_cur = fi_p.get(period)
    inc_cur = inc_p.get(period)
    cf_cur = cf_p.get(period)
    bs_cur = bs_p.get(period)
    bs_prev = bs_p.get(prev_same_p)

    own_anns = [str(r["_ann_date"]) for r in (fi_cur, inc_cur, cf_cur, bs_cur) if r is not None]
    pub_ann = max(own_anns) if own_anns else None
    ttm_anns = [a for a in (ded_ann, np_ann, rev_ann, ocf_ann) if a]
    unlock_ann = (
        max([*ttm_anns, pub_ann])
        if (ttm_anns and pub_ann is not None)
        else (max(ttm_anns) if ttm_anns else None)
    )

    eq_now = bs_cur.get("total_hldr_eqy_exc_min_int") if bs_cur else None
    eq_prev = (
        bs_prev.get("total_hldr_eqy_exc_min_int")
        if (
            bs_prev is not None
            and (unlock_ann is None or str(bs_prev["_ann_date"]) <= unlock_ann)
        )
        else None
    )
    eq_ann = str(bs_cur["_ann_date"]) if bs_cur else None

    roe_ttm: float | None = None
    if np_ttm is not None and eq_now is not None and eq_now > 0:
        avg_eq = (eq_now + eq_prev) / 2.0 if (eq_prev is not None and eq_prev > 0) else eq_now
        roe_ttm = round((np_ttm / avg_eq) * 100.0, 4)

    cash_content: float | None = None
    if ocf_ttm is not None and np_ttm is not None and np_ttm > 0:
        cash_content = round(ocf_ttm / np_ttm, 4)

    rev_yoy = _resolve_rev_yoy(fi_p, inc_p, period, max_ann=unlock_ann)
    return {
        "ded_ttm": ded_ttm,
        "ded_ann": ded_ann,
        "np_ttm": np_ttm,
        "np_ann": np_ann,
        "rev_ttm": rev_ttm,
        "rev_ann": rev_ann,
        "ocf_ttm": ocf_ttm,
        "ocf_ann": ocf_ann,
        "eq_now": eq_now,
        "eq_ann": eq_ann,
        "roe_ttm": roe_ttm,
        "cash_content": cash_content,
        "rev_yoy": rev_yoy,
        "unlock_ann": unlock_ann,
    }


def fetch_financial_ttm(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取严格 PIT（公告日 < 交易日）的财报 TTM 质量与估值底表（Tushare VIP 接口）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None

    token = _require_credential(credential)
    requested_at = now_shanghai()
    periods = _financial_periods_for(td)
    if not periods:
        return DataResult(
            dataset="financial_ttm",
            source=NAME,
            endpoint="fina_indicator_vip+income_vip+cashflow_vip+balancesheet_vip",
            requested_at=requested_at,
            received_at=None,
            as_of=None,
            units=units_for(_FINANCIAL_TTM_FIELDS, dataset="financial_ttm"),
            records=[],
            gaps=[Gap(code="NO_DATA", message=f"未推导出 {td_iso} 可用财报报告期", source=NAME)],
        )

    fi_rows: list[dict[str, Any]] = []
    inc_rows: list[dict[str, Any]] = []
    cf_rows: list[dict[str, Any]] = []
    bs_rows: list[dict[str, Any]] = []
    latest_received: datetime | None = None
    any_truncated = False

    api_specs = (
        ("fina_indicator_vip", "ts_code,ann_date,end_date,profit_dedt,debt_to_assets,or_yoy,update_flag", fi_rows, False),
        ("income_vip", "ts_code,ann_date,f_ann_date,end_date,report_type,n_income_attr_p,revenue,update_flag", inc_rows, True),
        ("cashflow_vip", "ts_code,ann_date,f_ann_date,end_date,report_type,n_cashflow_act,update_flag", cf_rows, True),
        ("balancesheet_vip", "ts_code,ann_date,f_ann_date,end_date,report_type,total_hldr_eqy_exc_min_int,total_assets,total_liab,update_flag", bs_rows, True),
    )

    for period in periods:
        base_q: dict[str, Any] = {"period": period}
        if target_sym is not None:
            base_q["ts_code"] = target_sym
        for api_name, fields_str, bucket, has_rt in api_specs:
            q = {**base_q, "report_type": "1"} if has_rt else dict(base_q)
            rows, trunc, rec_at = _call_tushare_paginated(
                api_name,
                q,
                fields_str,
                token,
                http,
                page_size=_LARGE_PAGE_SIZE,
            )
            latest_received = rec_at
            any_truncated = any_truncated or trunc
            bucket.extend(rows)

    fi_map, f1 = _merge_pit_period_rows(
        fi_rows,
        trade_date_iso=td_iso,
        numeric_fields=("profit_dedt", "debt_to_assets", "or_yoy"),
        require_consolidated=False,
    )
    inc_map, f2 = _merge_pit_period_rows(
        inc_rows,
        trade_date_iso=td_iso,
        numeric_fields=("n_income_attr_p", "revenue"),
        require_consolidated=True,
    )
    cf_map, f3 = _merge_pit_period_rows(
        cf_rows,
        trade_date_iso=td_iso,
        numeric_fields=("n_cashflow_act",),
        require_consolidated=True,
    )
    bs_map, f4 = _merge_pit_period_rows(
        bs_rows,
        trade_date_iso=td_iso,
        numeric_fields=("total_hldr_eqy_exc_min_int", "total_assets", "total_liab"),
        require_consolidated=True,
    )

    all_syms = sorted(set(fi_map) | set(inc_map) | set(cf_map) | set(bs_map))
    if target_sym is not None:
        all_syms = [s for s in all_syms if s == target_sym]

    records: list[dict[str, Any]] = []
    for sym in all_syms:
        fi_p = fi_map.get(sym, {})
        inc_p = inc_map.get(sym, {})
        cf_p = cf_map.get(sym, {})
        bs_p = bs_map.get(sym, {})
        candidate_periods = sorted(set(fi_p) | set(inc_p) | set(cf_p) | set(bs_p))
        if not candidate_periods:
            continue
        latest_p = candidate_periods[-1]
        cur_state = _compute_period_pit_ttm_state(fi_p, inc_p, cf_p, bs_p, latest_p)
        ded_ttm = cur_state["ded_ttm"]
        ded_ann = cur_state["ded_ann"]
        np_ttm = cur_state["np_ttm"]
        np_ann = cur_state["np_ann"]
        rev_ttm = cur_state["rev_ttm"]
        rev_ann = cur_state["rev_ann"]
        ocf_ttm = cur_state["ocf_ttm"]
        ocf_ann = cur_state["ocf_ann"]
        eq_now = cur_state["eq_now"]
        eq_ann = cur_state["eq_ann"]
        roe_ttm = cur_state["roe_ttm"]
        cash_content = cur_state["cash_content"]
        rev_yoy = cur_state["rev_yoy"]
        cur_unlock: str | None = cur_state["unlock_ann"]

        fi_cur = fi_p.get(latest_p)
        bs_cur = bs_p.get(latest_p)

        # 严格 PIT 跨期原始字段：仅在 cur_unlock 与 ref_unlock 均有效、
        # report_period > prev_report_period 且 ref_unlock <= cur_unlock 时填充；
        # 缺期、首期或基期缺失一律保持 None，绝不填零、绝不截尾。
        prev_p: str | None = None
        prev_ded_ttm: float | None = None
        prev_rev_yoy: float | None = None
        prev_roe_ttm: float | None = None
        prev_cash_content: float | None = None
        if cur_unlock:
            for cand_prev in reversed(candidate_periods[:-1]):
                if not (latest_p > cand_prev):
                    continue
                cand_state = _compute_period_pit_ttm_state(fi_p, inc_p, cf_p, bs_p, cand_prev)
                ref_unlock: str | None = cand_state["unlock_ann"]
                if not ref_unlock:
                    continue
                if ref_unlock <= cur_unlock:
                    prev_p = cand_prev
                    prev_ded_ttm = cand_state["ded_ttm"]
                    prev_rev_yoy = cand_state["rev_yoy"]
                    prev_roe_ttm = cand_state["roe_ttm"]
                    prev_cash_content = cand_state["cash_content"]
                break

        # 历史向后兼容衍生字段（含截尾阈值；数据层禁止再新增因子级公式，新 PEAD 因子请在因子层编写）
        pead_profit_accel: float | None = None
        if ded_ttm is not None and prev_ded_ttm is not None and abs(float(prev_ded_ttm)) > 1e5:
            raw_pa = (float(ded_ttm) - float(prev_ded_ttm)) / abs(float(prev_ded_ttm)) * 100.0
            if math.isfinite(raw_pa):
                pead_profit_accel = round(max(-200.0, min(500.0, raw_pa)), 4)

        pead_rev_accel: float | None = None
        if rev_yoy is not None and prev_rev_yoy is not None:
            raw_ra = float(rev_yoy) - float(prev_rev_yoy)
            if math.isfinite(raw_ra):
                pead_rev_accel = round(max(-200.0, min(200.0, raw_ra)), 4)

        d2a: float | None = fi_cur.get("debt_to_assets") if fi_cur else None
        if d2a is None and bs_cur is not None:
            ta = bs_cur.get("total_assets")
            tl = bs_cur.get("total_liab")
            if ta is not None and tl is not None and float(ta) > 0:
                d2a = round((float(tl) / float(ta)) * 100.0, 4)

        ann_candidates = [
            a
            for a in (
                ded_ann,
                np_ann,
                rev_ann,
                ocf_ann,
                eq_ann,
                str(fi_cur["_ann_date"]) if fi_cur else None,
            )
            if a
        ]
        if not ann_candidates:
            continue

        restatement_candidates = [
            str(r["_restatement_ann_date"])
            for p_map in (fi_p, inc_p, cf_p, bs_p)
            for r in p_map.values()
            if r.get("_restatement_ann_date")
        ]
        restatement_ann_date = max(restatement_candidates) if restatement_candidates else None

        records.append(
            {
                "symbol": sym,
                "trade_date": td_iso,
                "report_period": latest_p,
                "prev_report_period": prev_p,
                "ann_date": max(ann_candidates),
                "restatement_ann_date": restatement_ann_date,
                "deducted_profit_ttm": round(ded_ttm, 2) if ded_ttm is not None else None,
                "prev_deducted_profit_ttm": round(prev_ded_ttm, 2) if prev_ded_ttm is not None else None,
                "net_profit_attr_p_ttm": round(np_ttm, 2) if np_ttm is not None else None,
                "revenue_ttm": round(rev_ttm, 2) if rev_ttm is not None else None,
                "ocf_ttm": round(ocf_ttm, 2) if ocf_ttm is not None else None,
                "equity_attr_p": round(eq_now, 2) if eq_now is not None else None,
                "roe_ttm": roe_ttm,
                "prev_roe_ttm": prev_roe_ttm,
                "revenue_yoy": round(float(rev_yoy), 4) if rev_yoy is not None else None,
                "prev_revenue_yoy": round(float(prev_rev_yoy), 4) if prev_rev_yoy is not None else None,
                "pead_profit_accel": pead_profit_accel,
                "pead_rev_accel": pead_rev_accel,
                "debt_to_assets": round(float(d2a), 4) if d2a is not None else None,
                "earnings_cash_content_ttm": cash_content,
                "prev_earnings_cash_content_ttm": prev_cash_content,
            }
        )

    gaps: list[Gap] = []
    if any_truncated:
        gaps.append(
            Gap(code="POSSIBLY_TRUNCATED", message="Tushare VIP 财报分页可能触发最大页数上限", source=NAME)
        )
    if not records:
        gaps.append(
            Gap(code="NO_DATA", message=f"Tushare 未返回 {td_iso} 可用 PIT 财报 TTM 记录", source=NAME)
        )
    notes = [
        f"财报 PIT 口径：严格过滤公告日 < {td_iso}（次交易日起可用），合并同报告期 update_flag 0/1 记录并拼装 TTM；覆盖报告期 {', '.join(periods)}"
    ]
    total_filtered = f1 + f2 + f3 + f4
    if total_filtered:
        notes.append(f"财报接口已过滤非 A 股代码 {total_filtered} 条")

    return DataResult(
        dataset="financial_ttm",
        source=NAME,
        endpoint="fina_indicator_vip+income_vip+cashflow_vip+balancesheet_vip",
        requested_at=requested_at,
        received_at=latest_received,
        as_of=None,
        units=units_for(_FINANCIAL_TTM_FIELDS, dataset="financial_ttm"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def _parse_positive_int_param(raw: Any, name: str, default: int) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f"{name} 必须是 >= 1 的整数，收到: {raw!r}")
    return raw


def _top10_periods_for(trade_day: date) -> list[str]:
    """返回指定交易日获取最新及上期前十大股东所需的季度报告期（YYYYMMDD 降序）。"""
    y = trade_day.year
    m = trade_day.month
    if m <= 4:
        raw = [f"{y}0331", f"{y - 1}1231", f"{y - 1}0930", f"{y - 1}0630"]
    elif m <= 8:
        raw = [f"{y}0630", f"{y}0331", f"{y - 1}1231", f"{y - 1}0930"]
    else:
        raw = [f"{y}0930", f"{y}0630", f"{y}0331", f"{y - 1}1231"]
    cutoff = trade_day.strftime("%Y%m%d")
    return [p for p in raw if p <= cutoff]


def _pledge_candidate_end_dates(trade_day: date) -> list[date]:
    """返回严格满足 end_date + 4 自然日 < trade_date 的中登周报候选统计日（优先最近周五）。"""
    max_eligible = trade_day - timedelta(days=_PLEDGE_LAG_DAYS + 1)
    days_since_fri = (max_eligible.weekday() - 4) % 7
    last_fri = max_eligible - timedelta(days=days_since_fri)
    offsets = (0, 1, 2, 7, 8, 14, 21)
    candidates: list[date] = []
    seen: set[date] = set()
    for off in offsets:
        cand = last_fri - timedelta(days=off)
        if cand <= max_eligible and cand not in seen:
            seen.add(cand)
            candidates.append(cand)
    return candidates


def _date_chunks(start_d: date, end_d: date, chunk_days: int) -> list[tuple[date, date]]:
    """将闭区间 [start_d, end_d] 切分为互不重叠、无缺口的连续日期子区间。"""
    chunks: list[tuple[date, date]] = []
    cur = start_d
    step = timedelta(days=max(1, chunk_days) - 1)
    while cur <= end_d:
        chunk_end = min(cur + step, end_d)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


def _filter_rows_by_chunk_date(
    rows: list[dict[str, Any]],
    date_field: str,
    c_start_compact: str,
    c_end_compact: str,
) -> list[dict[str, Any]]:
    """仅保留目标日期字段落入当前分片闭区间 [c_start_compact, c_end_compact] 的记录，防分片重复计数。"""
    kept: list[dict[str, Any]] = []
    for r in rows:
        raw_d = str(r.get(date_field) or "").strip()
        if len(raw_d) == 8 and raw_d.isdigit() and c_start_compact <= raw_d <= c_end_compact:
            kept.append(r)
    return kept


def _call_tushare_date_chunks(
    api_name: str,
    base_params: dict[str, Any],
    start_d: date,
    end_d: date,
    fields: str,
    token: str,
    http: Callable[..., tuple[bytes, datetime]],
    *,
    date_field: str,
    chunk_days: int,
    page_size: int,
    max_pages: int | None = None,
) -> tuple[list[dict[str, Any]], bool, datetime]:
    """按日期分片拉取 Tushare 全市场区间数据；单分片触及单页上限时优先二分日期，消除大 offset 漏行与 20 页截断。"""
    limit_pages = _MAX_PAGES if max_pages is None else max_pages
    all_rows: list[dict[str, Any]] = []
    any_truncated = False
    latest_received: datetime | None = None
    first_call = True

    stack: list[tuple[date, date]] = list(reversed(_date_chunks(start_d, end_d, chunk_days)))
    while stack:
        c_start, c_end = stack.pop()
        c_start_str = c_start.strftime("%Y%m%d")
        c_end_str = c_end.strftime("%Y%m%d")
        chunk_params = {
            **base_params,
            "start_date": c_start_str,
            "end_date": c_end_str,
        }
        rows, has_more, rec_at = _call_tushare_once(
            api_name,
            {**chunk_params, "limit": page_size, "offset": 0},
            fields,
            token,
            http,
            min_interval=0.0 if first_call else _PAGE_MIN_INTERVAL_SEC,
        )
        first_call = False
        latest_received = rec_at

        need_more = bool(rows) and (
            has_more is True or (has_more is None and len(rows) >= page_size)
        )
        if not need_more:
            all_rows.extend(_filter_rows_by_chunk_date(rows, date_field, c_start_str, c_end_str))
            continue

        # 整页命中且日期区间可继续拆分 -> 二分日期消除大 offset 排序漂移
        if c_start < c_end and len(rows) >= page_size:
            mid = c_start + timedelta(days=(c_end - c_start).days // 2)
            stack.append((mid + timedelta(days=1), c_end))
            stack.append((c_start, mid))
            continue

        # 单日超限或上游返回行数小于 page_size 但仍 has_more -> 原地 offset 续拉
        all_rows.extend(_filter_rows_by_chunk_date(rows, date_field, c_start_str, c_end_str))
        if limit_pages <= 1:
            any_truncated = True
            continue
        offset = len(rows)
        for page_idx in range(1, limit_pages):
            p_rows, p_more, rec_at = _call_tushare_once(
                api_name,
                {**chunk_params, "limit": page_size, "offset": offset},
                fields,
                token,
                http,
                min_interval=_PAGE_MIN_INTERVAL_SEC,
            )
            latest_received = rec_at
            all_rows.extend(_filter_rows_by_chunk_date(p_rows, date_field, c_start_str, c_end_str))
            if not p_rows:
                break
            if p_more is False:
                break
            if p_more is None and len(p_rows) < page_size:
                break
            if page_idx == limit_pages - 1:
                any_truncated = True
                break
            offset += len(p_rows)

    assert latest_received is not None
    return all_rows, any_truncated, latest_received


def _resolve_latest_pledge_end_date(
    td: date,
    token: str,
    http: Callable[..., tuple[bytes, datetime]],
) -> tuple[date | None, datetime | None]:
    """用 limit=1 探测全市场最新已生效的中登周报统计日（满足 end_date + 4 自然日 < trade_date）。"""
    latest_received: datetime | None = None
    for idx, cand_d in enumerate(_pledge_candidate_end_dates(td)):
        rows, _has_more, rec_at = _call_tushare_once(
            "pledge_stat",
            {"end_date": cand_d.strftime("%Y%m%d"), "limit": 1, "offset": 0},
            "ts_code,end_date",
            token,
            http,
            min_interval=_PAGE_MIN_INTERVAL_SEC if idx > 0 else 0.0,
        )
        latest_received = rec_at
        for r in rows:
            try:
                e_iso = parse_compact_date(r.get("end_date"), optional=True)
            except SourceError:
                continue
            if e_iso and (date.fromisoformat(e_iso) + timedelta(days=_PLEDGE_LAG_DAYS) < td):
                return date.fromisoformat(e_iso), latest_received
    return None, latest_received


def fetch_shareholder_count(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取严格 PIT（ann_date < trade_date）的股东户数及环比变化率（stk_holdernumber）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None
    lookback_days = _parse_positive_int_param(
        params.get("lookback_days"), "lookback_days", _DEFAULT_SHAREHOLDER_LOOKBACK_DAYS
    )

    token = _require_credential(credential)
    requested_at = now_shanghai()
    ann_end = td - timedelta(days=1)
    ann_start = td - timedelta(days=lookback_days)
    fields_str = "ts_code,ann_date,end_date,holder_num"

    if target_sym is not None:
        api_params: dict[str, Any] = {
            "ts_code": target_sym,
            "end_date": ann_end.strftime("%Y%m%d"),
        }
        if params.get("lookback_days") is not None:
            api_params["start_date"] = ann_start.strftime("%Y%m%d")
        rows, truncated, received_at = _call_tushare_paginated(
            "stk_holdernumber",
            api_params,
            fields_str,
            token,
            http,
            page_size=_SHAREHOLDER_COUNT_PAGE_SIZE,
        )
    else:
        rows, truncated, received_at = _call_tushare_date_chunks(
            "stk_holdernumber",
            {},
            ann_start,
            ann_end,
            fields_str,
            token,
            http,
            date_field="ann_date",
            chunk_days=_SHAREHOLDER_COUNT_CHUNK_DAYS,
            page_size=_SHAREHOLDER_COUNT_PAGE_SIZE,
        )

    staged: dict[str, dict[str, tuple[str, int | None]]] = {}
    filtered_non_a = 0
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        try:
            ann_iso = parse_compact_date(row.get("ann_date"), optional=True)
            end_iso = parse_compact_date(row.get("end_date"), optional=True)
        except SourceError:
            continue
        if not ann_iso or not end_iso or ann_iso >= td_iso:
            continue

        holder_num = parse_int(row.get("holder_num"))
        by_end = staged.setdefault(sym, {})
        existing = by_end.get(end_iso)
        if existing is None or ann_iso > existing[0]:
            by_end[end_iso] = (ann_iso, holder_num)
        elif ann_iso == existing[0] and holder_num is not None:
            by_end[end_iso] = (ann_iso, holder_num)

    records: list[dict[str, Any]] = []
    for sym in sorted(staged):
        periods = sorted(
            ((end_iso, ann_iso, num) for end_iso, (ann_iso, num) in staged[sym].items()),
            key=lambda item: (item[0], item[1]),
        )
        if not periods:
            continue
        latest_end, latest_ann, latest_num = periods[-1]
        if len(periods) >= 2:
            prev_end, prev_ann, prev_num = periods[-2]
            eff_ann = max(latest_ann, prev_ann)
        else:
            prev_end = None
            prev_num = None
            eff_ann = latest_ann

        change_pct: float | None = None
        if latest_num is not None and prev_num is not None and prev_num > 0:
            change_pct = round(((latest_num - prev_num) / prev_num) * 100.0, 4)

        records.append(
            {
                "symbol": sym,
                "trade_date": td_iso,
                "end_date": latest_end,
                "ann_date": eff_ann,
                "holder_num": latest_num,
                "prev_end_date": prev_end,
                "prev_holder_num": prev_num,
                "holder_num_change_pct": change_pct,
            }
        )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="Tushare stk_holdernumber 分页可能触发最大页数上限截断",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare stk_holdernumber 未返回 {td_iso} 可用 PIT 股东户数记录",
                source=NAME,
            )
        )
    notes = [
        f"股东户数 PIT 口径：严格过滤 ann_date < {td_iso}，按 (symbol, end_date) 去重取最新已公告行，null 保持 None 禁填 0"
    ]
    if filtered_non_a:
        notes.append(f"Tushare stk_holdernumber 已过滤非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="shareholder_count",
        source=NAME,
        endpoint="stk_holdernumber",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_SHAREHOLDER_COUNT_FIELDS, dataset="shareholder_count"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_top10_holders(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取严格 PIT（ann_date < trade_date）的前十大流通/总股东聚合指标。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None
    scope = str(params.get("scope") or "float").strip().lower()
    if scope not in TOP10_SCOPES:
        raise ValueError(f"scope 必须是 {TOP10_SCOPES} 之一，收到: {scope!r}")

    api_name = "top10_floatholders" if scope == "float" else "top10_holders"
    fields_str = (
        "ts_code,ann_date,end_date,holder_name,hold_amount,hold_ratio,"
        "hold_float_ratio,hold_change,holder_type"
    )
    token = _require_credential(credential)
    requested_at = now_shanghai()

    raw_rows: list[dict[str, Any]] = []
    any_truncated = False
    latest_received: datetime | None = None
    queried_periods: list[str] = []

    if target_sym is not None:
        rows, trunc, rec_at = _call_tushare_paginated(
            api_name,
            {"ts_code": target_sym},
            fields_str,
            token,
            http,
            page_size=_TOP10_PAGE_SIZE,
        )
        raw_rows.extend(rows)
        any_truncated = trunc
        latest_received = rec_at
    else:
        queried_periods = _top10_periods_for(td)
        for period in queried_periods:
            rows, trunc, rec_at = _call_tushare_paginated(
                api_name,
                {"period": period},
                fields_str,
                token,
                http,
                page_size=_TOP10_PAGE_SIZE,
            )
            raw_rows.extend(rows)
            any_truncated = any_truncated or trunc
            latest_received = rec_at

    # 按 (symbol, end_date) -> ann_date 分桶，后续仅取最新已公告版本防重复累计
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    filtered_non_a = 0
    for row in raw_rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        try:
            ann_iso = parse_compact_date(row.get("ann_date"), optional=True)
            end_iso = parse_compact_date(row.get("end_date"), optional=True)
        except SourceError:
            continue
        if not ann_iso or not end_iso or ann_iso >= td_iso:
            continue

        item = {
            "holder_name": _clean_text(row.get("holder_name")),
            "hold_amount": parse_number(row.get("hold_amount")),
            "hold_change": parse_number(row.get("hold_change")),
            "hold_ratio": parse_number(row.get("hold_ratio")),
            "hold_float_ratio": parse_number(row.get("hold_float_ratio")),
        }
        grouped.setdefault((sym, end_iso), {}).setdefault(ann_iso, []).append(item)

    per_symbol: dict[str, list[dict[str, Any]]] = {}
    for (sym, end_iso), by_ann in grouped.items():
        latest_ann = max(by_ann.keys())
        version_rows = by_ann[latest_ann]

        deduped: list[dict[str, Any]] = []
        named_idx: dict[str, int] = {}
        for item in version_rows:
            hname = item["holder_name"]
            if hname is None:
                deduped.append(item)
            elif hname in named_idx:
                deduped[named_idx[hname]] = item
            else:
                named_idx[hname] = len(deduped)
                deduped.append(item)

        float_ratios = [h["hold_float_ratio"] for h in deduped if h["hold_float_ratio"] is not None]
        hold_ratios = [h["hold_ratio"] for h in deduped if h["hold_ratio"] is not None]
        hold_amounts = [h["hold_amount"] for h in deduped if h["hold_amount"] is not None]
        hold_changes = [h["hold_change"] for h in deduped if h["hold_change"] is not None]

        per_symbol.setdefault(sym, []).append(
            {
                "end_date": end_iso,
                "ann_date": latest_ann,
                "top10_float_ratio": round(sum(float_ratios), 4) if float_ratios else None,
                "top10_hold_ratio": round(sum(hold_ratios), 4) if hold_ratios else None,
                "top10_hold_shares": round(sum(hold_amounts), 2) if hold_amounts else None,
                "top10_hold_change_shares": round(sum(hold_changes), 2) if hold_changes else None,
                "holder_record_count": len(deduped),
            }
        )

    records: list[dict[str, Any]] = []
    for sym in sorted(per_symbol):
        periods_list = sorted(per_symbol[sym], key=lambda item: (item["end_date"], item["ann_date"]))
        latest = periods_list[-1]
        prev = periods_list[-2] if len(periods_list) >= 2 else None
        eff_ann = max(latest["ann_date"], prev["ann_date"]) if prev is not None else latest["ann_date"]
        prev_float_ratio = prev["top10_float_ratio"] if prev is not None else None
        ratio_change: float | None = None
        if latest["top10_float_ratio"] is not None and prev_float_ratio is not None:
            ratio_change = round(latest["top10_float_ratio"] - prev_float_ratio, 4)

        records.append(
            {
                "symbol": sym,
                "trade_date": td_iso,
                "scope": scope,
                "end_date": latest["end_date"],
                "ann_date": eff_ann,
                "top10_float_ratio": latest["top10_float_ratio"],
                "top10_hold_ratio": latest["top10_hold_ratio"],
                "prev_end_date": prev["end_date"] if prev is not None else None,
                "prev_top10_float_ratio": prev_float_ratio,
                "top10_float_ratio_change": ratio_change,
                "top10_hold_shares": latest["top10_hold_shares"],
                "top10_hold_change_shares": latest["top10_hold_change_shares"],
                "holder_record_count": latest["holder_record_count"],
            }
        )

    gaps: list[Gap] = []
    if any_truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message=f"Tushare {api_name} 分页可能触发最大页数上限截断",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare {api_name} 未返回 {td_iso} 可用 PIT 前十大股东记录",
                source=NAME,
            )
        )
    notes = [
        f"前十大股东 PIT 口径（scope={scope}）：严格过滤 ann_date < {td_iso}，按 (symbol, end_date) 选取最新已公告版本聚合"
    ]
    if queried_periods:
        notes.append(f"覆盖报告期: {', '.join(queried_periods)}")
    if filtered_non_a:
        notes.append(f"Tushare {api_name} 已过滤非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="top10_holders",
        source=NAME,
        endpoint=api_name,
        requested_at=requested_at,
        received_at=latest_received,
        as_of=None,
        units=units_for(_TOP10_HOLDERS_FIELDS, dataset="top10_holders"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_holder_trade(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取严格 PIT（仅按 ann_date < trade_date）的回看窗口内重要股东净增减持聚合。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None
    window_days = _parse_positive_int_param(
        params.get("window_days"), "window_days", _DEFAULT_HOLDER_TRADE_WINDOW_DAYS
    )

    win_start = td - timedelta(days=window_days)
    win_start_iso = win_start.isoformat()
    win_end = td - timedelta(days=1)

    token = _require_credential(credential)
    requested_at = now_shanghai()
    fields_str = (
        "ts_code,ann_date,holder_name,holder_type,in_de,change_vol,change_ratio,"
        "after_share,after_ratio,avg_price,total_share"
    )
    if target_sym is not None:
        api_params: dict[str, Any] = {
            "ts_code": target_sym,
            "start_date": win_start.strftime("%Y%m%d"),
            "end_date": win_end.strftime("%Y%m%d"),
        }
        rows, truncated, received_at = _call_tushare_paginated(
            "stk_holdertrade",
            api_params,
            fields_str,
            token,
            http,
            page_size=_HOLDER_TRADE_PAGE_SIZE,
        )
    else:
        rows, truncated, received_at = _call_tushare_date_chunks(
            "stk_holdertrade",
            {},
            win_start,
            win_end,
            fields_str,
            token,
            http,
            date_field="ann_date",
            chunk_days=_HOLDER_TRADE_CHUNK_DAYS,
            page_size=_HOLDER_TRADE_PAGE_SIZE,
        )

    buckets: dict[str, dict[str, Any]] = {}
    filtered_non_a = 0
    skipped_unknown_dir = 0
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        try:
            ann_iso = parse_compact_date(row.get("ann_date"), optional=True)
        except SourceError:
            continue
        # 严格仅按 ann_date 过滤（严禁使用 begin_date / close_date）
        if not ann_iso or ann_iso < win_start_iso or ann_iso >= td_iso:
            continue

        direction = str(row.get("in_de") or "").strip().upper()
        if direction == "IN":
            sign = 1.0
        elif direction == "DE":
            sign = -1.0
        else:
            skipped_unknown_dir += 1
            continue

        vol = parse_number(row.get("change_vol"))
        ratio = parse_number(row.get("change_ratio"))

        slot = buckets.setdefault(
            sym,
            {
                "inc": 0,
                "dec": 0,
                "vol_sum": 0.0,
                "vol_missing": False,
                "ratio_sum": 0.0,
                "ratio_missing": False,
                "latest_ann": ann_iso,
            },
        )
        if direction == "IN":
            slot["inc"] += 1
        else:
            slot["dec"] += 1
        if ann_iso > slot["latest_ann"]:
            slot["latest_ann"] = ann_iso
        if vol is None:
            slot["vol_missing"] = True
        else:
            slot["vol_sum"] += sign * abs(vol)
        if ratio is None:
            slot["ratio_missing"] = True
        else:
            slot["ratio_sum"] += sign * abs(ratio)

    records: list[dict[str, Any]] = []
    for sym in sorted(buckets):
        slot = buckets[sym]
        inc_cnt = int(slot["inc"])
        dec_cnt = int(slot["dec"])
        latest_ann = str(slot["latest_ann"])
        records.append(
            {
                "symbol": sym,
                "trade_date": td_iso,
                "window_days": window_days,
                "ann_date": latest_ann,
                "latest_ann_date": latest_ann,
                "net_trade_shares": None if slot["vol_missing"] else round(float(slot["vol_sum"]), 2),
                "net_trade_ratio_pct": None if slot["ratio_missing"] else round(float(slot["ratio_sum"]), 4),
                "increase_count": inc_cnt,
                "decrease_count": dec_cnt,
                "event_count": inc_cnt + dec_cnt,
            }
        )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="Tushare stk_holdertrade 分页可能触发最大页数上限截断",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare stk_holdertrade 在 {win_start_iso} 至 {td_iso} 前未返回有效增减持记录",
                source=NAME,
            )
        )
    notes = [
        f"股东增减持 PIT 口径：严格按 {win_start_iso} <= ann_date < {td_iso} 聚合（未使用 begin_date/close_date），change_ratio 为占流通股 %"
    ]
    if filtered_non_a:
        notes.append(f"Tushare stk_holdertrade 已过滤非 A 股代码 {filtered_non_a} 条")
    if skipped_unknown_dir:
        notes.append(f"Tushare stk_holdertrade 已跳过无效方向(in_de)记录 {skipped_unknown_dir} 条")

    return DataResult(
        dataset="holder_trade",
        source=NAME,
        endpoint="stk_holdertrade",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_HOLDER_TRADE_FIELDS, dataset="holder_trade"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_equity_pledge(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取严格 PIT 中登周报股权质押统计（仅用 pledge_stat，严禁使用 pledge_detail）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None

    fields_str = "ts_code,end_date,pledge_count,unrest_pledge,rest_pledge,total_share,pledge_ratio"
    token = _require_credential(credential)
    requested_at = now_shanghai()

    raw_rows: list[dict[str, Any]] = []
    truncated = False
    latest_received: datetime | None = None
    matched_end_date: str | None = None

    if target_sym is not None:
        latest_end_d, probe_received = _resolve_latest_pledge_end_date(td, token, http)
        latest_received = probe_received
        if latest_end_d is not None:
            matched_end_date = latest_end_d.isoformat()
            raw_rows, truncated, latest_received = _call_tushare_paginated(
                "pledge_stat",
                {"ts_code": target_sym, "end_date": latest_end_d.strftime("%Y%m%d")},
                fields_str,
                token,
                http,
                page_size=_PLEDGE_STAT_PAGE_SIZE,
            )
    else:
        for cand_d in _pledge_candidate_end_dates(td):
            cand_rows, cand_trunc, rec_at = _call_tushare_paginated(
                "pledge_stat",
                {"end_date": cand_d.strftime("%Y%m%d")},
                fields_str,
                token,
                http,
                page_size=_PLEDGE_STAT_PAGE_SIZE,
            )
            latest_received = rec_at
            valid_cand = False
            for r in cand_rows:
                try:
                    e_iso = parse_compact_date(r.get("end_date"), optional=True)
                except SourceError:
                    continue
                if e_iso and (date.fromisoformat(e_iso) + timedelta(days=_PLEDGE_LAG_DAYS) < td):
                    valid_cand = True
                    break
            if valid_cand:
                raw_rows = cand_rows
                truncated = cand_trunc
                matched_end_date = cand_d.isoformat()
                break

    best_by_sym: dict[str, tuple[str, dict[str, Any]]] = {}
    filtered_non_a = 0
    for row in raw_rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        try:
            end_iso = parse_compact_date(row.get("end_date"), optional=True)
        except SourceError:
            continue
        if not end_iso:
            continue
        if matched_end_date is not None and end_iso != matched_end_date:
            continue
        end_d = date.fromisoformat(end_iso)
        # 强制保守发布滞后：end_date + 4 自然日 < trade_date（等效 effective_date = end_date + 5 <= trade_date）
        if not (end_d + timedelta(days=_PLEDGE_LAG_DAYS) < td):
            continue

        effective_iso = (end_d + timedelta(days=_PLEDGE_LAG_DAYS + 1)).isoformat()
        rec = {
            "symbol": sym,
            "trade_date": td_iso,
            "end_date": end_iso,
            "effective_date": effective_iso,
            "pledge_count": parse_int(row.get("pledge_count")),
            "unrest_pledge": parse_number(row.get("unrest_pledge"), multiplier=10000),
            "rest_pledge": parse_number(row.get("rest_pledge"), multiplier=10000),
            "total_share": parse_number(row.get("total_share"), multiplier=10000),
            "pledge_ratio": parse_number(row.get("pledge_ratio")),
        }
        existing = best_by_sym.get(sym)
        if existing is None or end_iso >= existing[0]:
            best_by_sym[sym] = (end_iso, rec)

    records = [best_by_sym[sym][1] for sym in sorted(best_by_sym)]
    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="Tushare pledge_stat 分页可能触发最大页数上限截断",
                source=NAME,
            )
        )
    if not records:
        if target_sym is not None and matched_end_date is not None:
            no_data_msg = (
                f"Tushare pledge_stat 在最新已生效中登周报日 {matched_end_date} "
                f"无 {target_sym} 质押记录（未上榜/当前零质押）"
            )
        else:
            no_data_msg = f"Tushare pledge_stat 未返回 {td_iso} 已生效的 PIT 股权质押周报记录"
        gaps.append(Gap(code="NO_DATA", message=no_data_msg, source=NAME))
    notes = [
        f"股权质押 PIT 口径：仅使用 pledge_stat，强制滞后 end_date + {_PLEDGE_LAG_DAYS} 自然日 < {td_iso}（effective_date <= {td_iso}），万股统一 ×10000 转股"
    ]
    if matched_end_date:
        notes.append(f"命中中登周报统计日: {matched_end_date}")
    if filtered_non_a:
        notes.append(f"Tushare pledge_stat 已过滤非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="equity_pledge",
        source=NAME,
        endpoint="pledge_stat",
        requested_at=requested_at,
        received_at=latest_received,
        as_of=None,
        units=units_for(_EQUITY_PLEDGE_FIELDS, dataset="equity_pledge"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_share_float(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取严格 PIT（ann_date < trade_date）的未来窗口限售股解禁计划聚合（float_share 原值即股，×1）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None
    window_days = _parse_positive_int_param(
        params.get("window_days"), "window_days", _DEFAULT_SHARE_FLOAT_WINDOW_DAYS
    )

    win_end = td + timedelta(days=window_days)
    win_end_iso = win_end.isoformat()

    token = _require_credential(credential)
    requested_at = now_shanghai()
    fields_str = "ts_code,ann_date,float_date,float_share,float_ratio,holder_name,share_type"

    if target_sym is not None:
        rows, truncated, received_at = _call_tushare_paginated(
            "share_float",
            {
                "ts_code": target_sym,
                "start_date": td.strftime("%Y%m%d"),
                "end_date": win_end.strftime("%Y%m%d"),
            },
            fields_str,
            token,
            http,
            page_size=_SHARE_FLOAT_PAGE_SIZE,
        )
    else:
        rows, truncated, received_at = _call_tushare_date_chunks(
            "share_float",
            {},
            td,
            win_end,
            fields_str,
            token,
            http,
            date_field="float_date",
            chunk_days=_SHARE_FLOAT_CHUNK_DAYS,
            page_size=_SHARE_FLOAT_PAGE_SIZE,
        )

    # 第一层去重：按 (symbol, float_date, share_type) -> ann_date 分桶，仅取最新已公告版本（防首发排期与解禁前公告双算）
    grouped_batch: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = {}
    filtered_non_a = 0
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        try:
            ann_iso = parse_compact_date(row.get("ann_date"), optional=True)
            float_iso = parse_compact_date(row.get("float_date"), optional=True)
        except SourceError:
            continue
        # 严格 PIT：ann_date < trade_date，且解禁日位于 [trade_date, trade_date + window_days]
        if not ann_iso or ann_iso >= td_iso:
            continue
        if not float_iso or float_iso < td_iso or float_iso > win_end_iso:
            continue

        # 单位防坑：share_float.float_share 原值即为股（×1），绝不可 ×10000
        item = {
            "ann_date": ann_iso,
            "float_date": float_iso,
            "holder_name": _clean_text(row.get("holder_name")),
            "share_type": _clean_text(row.get("share_type")) or "",
            "float_share": parse_number(row.get("float_share")),
            "float_ratio": parse_number(row.get("float_ratio")),
        }
        grouped_batch.setdefault((sym, float_iso, item["share_type"]), {}).setdefault(ann_iso, []).append(item)

    by_sym_date: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for (sym, float_iso, _share_type), by_ann in grouped_batch.items():
        latest_ann = max(by_ann.keys())
        version_rows = by_ann[latest_ann]
        deduped_batch: list[dict[str, Any]] = []
        named_idx: dict[str, int] = {}
        for item in version_rows:
            hname = item["holder_name"]
            if hname is None:
                deduped_batch.append(item)
            elif hname in named_idx:
                deduped_batch[named_idx[hname]] = item
            else:
                named_idx[hname] = len(deduped_batch)
                deduped_batch.append(item)
        by_sym_date.setdefault((sym, float_iso), []).extend(deduped_batch)

    # 第二层去重：同 (symbol, float_date) 若同一股东因不同 share_type 文案跨公告日重复出现，仅保留最新 ann_date
    buckets: dict[str, dict[str, Any]] = {}
    for (sym, float_iso), items in by_sym_date.items():
        max_ann_for_holder: dict[str, str] = {}
        for item in items:
            hname = item["holder_name"]
            if hname is not None:
                prev_ann = max_ann_for_holder.get(hname)
                if prev_ann is None or item["ann_date"] > prev_ann:
                    max_ann_for_holder[hname] = item["ann_date"]

        for item in items:
            hname = item["holder_name"]
            if hname is not None and item["ann_date"] != max_ann_for_holder[hname]:
                continue

            slot = buckets.setdefault(
                sym,
                {
                    "count": 0,
                    "share_sum": 0.0,
                    "share_missing": False,
                    "ratio_sum": 0.0,
                    "ratio_missing": False,
                    "next_float_date": float_iso,
                    "latest_ann_date": item["ann_date"],
                },
            )
            slot["count"] += 1
            if float_iso < slot["next_float_date"]:
                slot["next_float_date"] = float_iso
            if item["ann_date"] > slot["latest_ann_date"]:
                slot["latest_ann_date"] = item["ann_date"]
            if item["float_share"] is None:
                slot["share_missing"] = True
            else:
                slot["share_sum"] += item["float_share"]
            if item["float_ratio"] is None:
                slot["ratio_missing"] = True
            else:
                slot["ratio_sum"] += item["float_ratio"]

    records: list[dict[str, Any]] = []
    for sym in sorted(buckets):
        slot = buckets[sym]
        latest_ann = str(slot["latest_ann_date"])
        records.append(
            {
                "symbol": sym,
                "trade_date": td_iso,
                "window_days": window_days,
                "ann_date": latest_ann,
                "latest_ann_date": latest_ann,
                "next_float_date": str(slot["next_float_date"]),
                "upcoming_float_shares": None if slot["share_missing"] else round(float(slot["share_sum"]), 2),
                "upcoming_float_ratio_pct": None if slot["ratio_missing"] else round(float(slot["ratio_sum"]), 4),
                "unlock_event_count": int(slot["count"]),
            }
        )

    gaps: list[Gap] = []
    if truncated:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="Tushare share_float 分页可能触发最大页数上限截断",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare share_float 未返回 {td_iso} 至 {win_end_iso} 已公告限售解禁记录",
                source=NAME,
            )
        )
    notes = [
        f"限售解禁 PIT 口径：严格过滤 ann_date < {td_iso} 且 {td_iso} <= float_date <= {win_end_iso}，按 (symbol, float_date, share_type) 去重取最新已公告版本，float_share 原值即股（×1）"
    ]
    if filtered_non_a:
        notes.append(f"Tushare share_float 已过滤非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="share_float",
        source=NAME,
        endpoint="share_float",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_SHARE_FLOAT_FIELDS, dataset="share_float"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_sw_industry(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取最新申万 2021 一级行业（31 类）全市场个股归属（index_classify + index_member_all）。"""
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None

    token = _require_credential(credential)
    requested_at = now_shanghai()

    cls_rows, cls_trunc, rec_cls = _call_tushare_paginated(
        "index_classify",
        {"level": "L1", "src": "SW2021"},
        "index_code,industry_name,level,src",
        token,
        http,
        page_size=200,
        max_pages=2,
    )
    l1_name_by_code: dict[str, str] = {}
    for row in cls_rows:
        code = str(row.get("index_code") or "").strip().upper()
        name = _clean_text(row.get("industry_name"))
        if code and name:
            l1_name_by_code[code] = name

    mem_params: dict[str, Any] = {"is_new": "Y"}
    if target_sym is not None:
        mem_params["ts_code"] = target_sym
    mem_rows, mem_trunc, received_at = _call_tushare_paginated(
        "index_member_all",
        mem_params,
        "l1_code,l1_name,ts_code,in_date,out_date,is_new",
        token,
        http,
        page_size=_DEFAULT_PAGE_SIZE,
        max_pages=10,
    )
    if received_at is None:
        received_at = rec_cls

    latest_by_sym: dict[str, dict[str, Any]] = {}
    filtered_non_a = 0
    for row in mem_rows:
        raw_code = str(row.get("ts_code") or "").strip()
        try:
            sym = normalize_symbol(raw_code)
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        l1_code = str(row.get("l1_code") or "").strip().upper()
        if not l1_code:
            continue
        if l1_name_by_code and l1_code not in l1_name_by_code:
            continue
        l1_name = l1_name_by_code.get(l1_code) or _clean_text(row.get("l1_name"))
        if not l1_name:
            continue
        try:
            in_iso = parse_compact_date(row.get("in_date"), optional=True)
            out_iso = parse_compact_date(row.get("out_date"), optional=True)
        except SourceError:
            in_iso, out_iso = None, None
        cand = {
            "symbol": sym,
            "trade_date": td_iso,
            "industry_code": l1_code,
            "industry_name": l1_name,
            "in_date": in_iso,
            "out_date": out_iso,
        }
        prev = latest_by_sym.get(sym)
        if prev is None or (in_iso or "") >= (prev.get("in_date") or ""):
            latest_by_sym[sym] = cand

    records = [latest_by_sym[s] for s in sorted(latest_by_sym)]
    gaps: list[Gap] = []
    if cls_trunc or mem_trunc:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message="Tushare index_classify/index_member_all 分页可能被截断",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare 未返回 {td_iso} 申万 2021 一级行业归属记录",
                source=NAME,
                symbol=target_sym,
            )
        )
    notes = [
        f"申万一级行业口径：Tushare SW2021 一级行业（共 {len(l1_name_by_code)} 类，实盘最新在册成员 is_new='Y'）"
    ]
    if filtered_non_a:
        notes.append(f"Tushare index_member_all 已过滤非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="sw_industry",
        source=NAME,
        endpoint="index_classify+index_member_all",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_SW_INDUSTRY_FIELDS, dataset="sw_industry"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_auction_snapshot(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 09:25 开盘集合竞价快照（stk_auction，vol 原值即为股，amount 原值为元）。"""
    raw_symbols = params.get("symbols")
    if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
        raise ValueError("auction_snapshot 需要非空的 symbols 列表")
    symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_symbols))
    stage = str(params.get("stage") or "final").strip().lower()
    if stage not in AUCTION_STAGES:
        raise ValueError(f"stage 必须是 {AUCTION_STAGES} 之一，收到: {stage!r}")

    td = (
        parse_iso_date(params["trade_date"], "trade_date")
        if params.get("trade_date") is not None
        else now_shanghai().date()
    )
    td_compact = td.strftime("%Y%m%d")
    token = _require_credential(credential)
    requested_at = now_shanghai()

    records_by_sym: dict[str, dict[str, Any]] = {}
    latest_received: datetime | None = None
    truncated_any = False

    for offset in range(0, len(symbols), _AUCTION_BATCH_SIZE):
        batch = symbols[offset : offset + _AUCTION_BATCH_SIZE]
        rows, truncated, rec_at = _call_tushare(
            "stk_auction",
            {"trade_date": td_compact, "ts_code": ",".join(batch)},
            "ts_code,trade_date,vol,price,amount,pre_close,turnover_rate,volume_ratio,float_share",
            token,
            http,
        )
        latest_received = rec_at
        if truncated:
            truncated_any = True
        for row in rows:
            raw_code = str(row.get("ts_code") or "").strip()
            try:
                sym = normalize_symbol(raw_code)
            except ValueError as exc:
                raise SourceError("SOURCE_RESPONSE", f"Tushare stk_auction 代码异常: {raw_code!r}") from exc
            auc_px = parse_price(row.get("price"))
            prev_px = parse_price(row.get("pre_close"))
            auc_vol = parse_number(row.get("vol"))
            auc_amt = parse_number(row.get("amount"))
            auc_to = parse_number(row.get("turnover_rate"))
            auc_vr = parse_number(row.get("volume_ratio"))
            if auc_amt is not None and auc_amt <= 0 and (
                auc_vol is None or auc_vol > 0 or (auc_to is not None and auc_to > 0)
            ):
                auc_amt = None
            if auc_vr is not None and auc_vr <= 0:
                auc_vr = None
            auc_pct = (
                round((auc_px / prev_px - 1.0) * 100.0, 4)
                if auc_px is not None and prev_px is not None and prev_px > 0
                else None
            )
            ready = auc_px is not None and prev_px is not None
            records_by_sym[sym] = {
                "symbol": sym,
                "name": None,
                "auction_price": auc_px,
                "auction_pct": auc_pct,
                "auction_volume": auc_vol,
                "auction_amount": auc_amt,
                "auction_unmatched": None,
                "auction_turnover_pct": auc_to,
                "auction_yesterday_ratio_pct": None,
                "auction_volume_ratio": auc_vr,
                "prev_close": prev_px,
                "open": auc_px,
                "last": None,
                "float_mv": None,
                "auction_phase": "final" if ready else "pre_open",
                "data_status": "final" if ready else "not_ready",
            }

    records = [records_by_sym[s] for s in symbols if s in records_by_sym]
    gaps = missing_field_gaps("auction_snapshot", _AUCTION_SNAPSHOT_FIELDS, NAME)
    if truncated_any:
        gaps.append(
            Gap(code="POSSIBLY_TRUNCATED", message="Tushare stk_auction 返回可能被截断", source=NAME)
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare stk_auction 未返回 {td.isoformat()} 集合竞价数据",
                source=NAME,
            )
        )
    else:
        for sym in symbols:
            if sym not in records_by_sym:
                gaps.append(
                    Gap(
                        code="NO_DATA",
                        message="Tushare stk_auction 未返回该标的集合竞价记录",
                        source=NAME,
                        symbol=sym,
                    )
                )

    as_of = datetime.combine(td, time(9, 25), tzinfo=SHANGHAI) if records else None
    return DataResult(
        dataset="auction_snapshot",
        source=NAME,
        endpoint="stk_auction",
        requested_at=requested_at,
        received_at=latest_received,
        as_of=as_of,
        units=units_for(_AUCTION_SNAPSHOT_FIELDS, dataset="auction_snapshot"),
        records=records,
        gaps=gaps,
        notes=["Tushare stk_auction 不含未匹配量（auction_unmatched）与占昨量比例"],
    )


def _resolve_date_or_symbol_range(
    dataset: str,
    params: dict[str, Any],
) -> tuple[dict[str, Any], date | None, str | None]:
    """解析全市场单日（trade_date）或单股区间（symbol+start+end）两选一参数。"""
    has_by_date = params.get("trade_date") is not None
    has_by_symbol = any(params.get(k) is not None for k in ("symbol", "start", "end"))
    if has_by_date == has_by_symbol:
        raise ValueError(f"{dataset} 须二选一指定 trade_date（全市场）或 symbol+start+end（单股）")
    if has_by_date:
        td = parse_iso_date(params["trade_date"], "trade_date")
        return {"trade_date": td.strftime("%Y%m%d")}, td, None
    symbol = normalize_symbol(params.get("symbol"))
    start_d = parse_iso_date(params.get("start"), "start")
    end_d = parse_iso_date(params.get("end"), "end")
    if start_d > end_d:
        raise ValueError("start 不能晚于 end")
    return (
        {
            "ts_code": symbol,
            "start_date": start_d.strftime("%Y%m%d"),
            "end_date": end_d.strftime("%Y%m%d"),
        },
        None,
        symbol,
    )


def _summarize_dragon_tiger_seats(
    raw_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int, float | None, float | None, float | None]:
    """标准化并排序单次龙虎榜上榜席位，去重统计总席位及机构专用席位汇总。"""
    buy_items: list[tuple[int, dict[str, Any]]] = []
    sell_items: list[tuple[int, dict[str, Any]]] = []

    for idx, row in enumerate(raw_rows):
        raw_side = clean_text(row.get("side"))
        side = _DRAGON_TIGER_SIDE_MAP.get(raw_side or "")
        if side is None:
            raise SourceError("SOURCE_RESPONSE", f"Tushare top_inst 未知买卖方向 side: {row.get('side')!r}")
        seat_name = clean_text(row.get("exalter"))
        item: dict[str, Any] = {
            "seat_name": seat_name,
            "side": side,
            "rank": None,
            "buy_amount": parse_number(row.get("buy")),
            "sell_amount": parse_number(row.get("sell")),
            "net_amount": parse_number(row.get("net_buy")),
            "buy_ratio_pct": parse_number(row.get("buy_rate")),
            "sell_ratio_pct": parse_number(row.get("sell_rate")),
            "is_institution": seat_name == "机构专用",
        }
        if side == DRAGON_TIGER_SIDES[0]:
            buy_items.append((idx, item))
        else:
            sell_items.append((idx, item))

    buy_items.sort(key=lambda pair: (pair[1]["buy_amount"] is None, -(pair[1]["buy_amount"] or 0.0), pair[0]))
    sell_items.sort(key=lambda pair: (pair[1]["sell_amount"] is None, -(pair[1]["sell_amount"] or 0.0), pair[0]))

    seats: list[dict[str, Any]] = []
    for pos, (_, item) in enumerate(buy_items, start=1):
        item["rank"] = pos
        seats.append(item)
    for pos, (_, item) in enumerate(sell_items, start=1):
        item["rank"] = pos
        seats.append(item)

    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, Any, Any, Any]] = set()
    for seat in seats:
        key = (
            seat["seat_name"],
            seat["buy_amount"],
            seat["sell_amount"],
            seat["net_amount"],
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(seat)

    seat_count = len(deduped)
    inst_rows = [s for s in deduped if s["is_institution"]]
    inst_seat_count = len(inst_rows)
    if inst_seat_count == 0:
        return seats, seat_count, 0, 0.0, 0.0, 0.0

    buy_vals = [s["buy_amount"] for s in inst_rows if s["buy_amount"] is not None]
    sell_vals = [s["sell_amount"] for s in inst_rows if s["sell_amount"] is not None]
    net_vals = [s["net_amount"] for s in inst_rows if s["net_amount"] is not None]
    return (
        seats,
        seat_count,
        inst_seat_count,
        round(sum(buy_vals), 2) if buy_vals else None,
        round(sum(sell_vals), 2) if sell_vals else None,
        round(sum(net_vals), 2) if net_vals else None,
    )


def fetch_dragon_tiger(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 龙虎榜每日明细（top_list）及可选营业部/机构席位（top_inst），金额原值即为元。"""
    if params.get("start") is not None or params.get("end") is not None:
        raise ValueError("dragon_tiger 仅支持 trade_date 或 trade_date+symbol，不支持 start/end")
    td = parse_iso_date(params.get("trade_date"), "trade_date")
    td_iso = td.isoformat()
    raw_sym = params.get("symbol")
    target_sym = normalize_symbol(raw_sym) if raw_sym is not None else None
    raw_inc = params.get("include_seats")
    if raw_inc is None:
        include_seats = target_sym is not None
    elif isinstance(raw_inc, bool):
        include_seats = raw_inc
    else:
        raise ValueError(f"include_seats 必须是布尔值，收到: {raw_inc!r}")

    token = _require_credential(credential)
    requested_at = now_shanghai()

    list_params: dict[str, Any] = {"trade_date": td.strftime("%Y%m%d")}
    if target_sym is not None:
        list_params["ts_code"] = target_sym

    list_rows, list_trunc, list_received = _call_tushare_paginated(
        "top_list",
        list_params,
        "trade_date,ts_code,name,close,pct_change,turnover_rate,amount,l_sell,l_buy,l_amount,net_amount,net_rate,amount_rate,float_values,reason",
        token,
        http,
        page_size=_DEFAULT_PAGE_SIZE,
    )

    records: list[dict[str, Any]] = []
    filtered_non_a = 0
    sym_date_counts: dict[tuple[str, str], int] = {}
    for row in list_rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        row_date = parse_trade_date(row.get("trade_date"))
        assert row_date is not None
        sym_date_counts[(sym, row_date)] = sym_date_counts.get((sym, row_date), 0) + 1
        records.append(
            {
                "symbol": sym,
                "name": clean_text(row.get("name")),
                "trade_date": row_date,
                "reason": clean_text(row.get("reason")),
                "close": parse_price(row.get("close")),
                "pct_change": parse_number(row.get("pct_change")),
                "turnover_rate": parse_number(row.get("turnover_rate")),
                "amount": parse_number(row.get("amount")),
                "billboard_buy_amount": parse_number(row.get("l_buy")),
                "billboard_sell_amount": parse_number(row.get("l_sell")),
                "billboard_net_amount": parse_number(row.get("net_amount")),
                "billboard_amount": parse_number(row.get("l_amount")),
                "billboard_net_ratio_pct": parse_number(row.get("net_rate")),
                "billboard_amount_ratio_pct": parse_number(row.get("amount_rate")),
                "float_mv": parse_number(row.get("float_values")),
                "seat_count": None,
                "inst_seat_count": None,
                "inst_buy_amount": None,
                "inst_sell_amount": None,
                "inst_net_amount": None,
                "seats": None,
            }
        )

    gaps: list[Gap] = missing_field_gaps("dragon_tiger", _DRAGON_TIGER_FIELDS, NAME)
    if list_trunc:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare top_list 返回可能被截断", source=NAME))

    notes = ["Tushare Pro top_list 与 top_inst 金额原值均为元（CNY），占比字段原值即为 %"]
    if filtered_non_a:
        notes.append(f"Tushare top_list 已过滤非 A 股代码 {filtered_non_a} 条")

    latest_received = list_received
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare top_list 在 {td_iso} 未返回龙虎榜记录",
                source=NAME,
                symbol=target_sym,
            )
        )
        return DataResult(
            dataset="dragon_tiger",
            source=NAME,
            endpoint="top_list+top_inst" if include_seats else "top_list",
            requested_at=requested_at,
            received_at=latest_received,
            as_of=None,
            units=units_for(_DRAGON_TIGER_FIELDS, dataset="dragon_tiger"),
            records=records,
            gaps=gaps,
            notes=notes,
        )

    if include_seats:
        try:
            inst_rows, inst_trunc, inst_received = _call_tushare_paginated(
                "top_inst",
                list_params,
                "trade_date,ts_code,exalter,side,buy,buy_rate,sell,sell_rate,net_buy,reason",
                token,
                http,
                page_size=_DEFAULT_PAGE_SIZE,
            )
        except SourceError as exc:
            gaps.append(
                Gap(
                    code=exc.code,
                    message=f"Tushare top_inst 席位明细请求失败: {exc.message}",
                    source=NAME,
                    field="seats",
                )
            )
            notes.append(f"Tushare top_inst 席位明细不可用（{exc.code}），已保留 top_list 榜单主表")
        else:
            latest_received = inst_received
            if inst_trunc:
                gaps.append(
                    Gap(
                        code="POSSIBLY_TRUNCATED",
                        message="Tushare top_inst 返回可能被截断",
                        source=NAME,
                        field="seats",
                    )
                )
            inst_by_exact: dict[tuple[str, str, str | None], list[dict[str, Any]]] = {}
            inst_by_sym_date: dict[tuple[str, str], list[dict[str, Any]]] = {}
            inst_reasons_by_sym_date: dict[tuple[str, str], set[str]] = {}
            for row in inst_rows:
                try:
                    sym = normalize_symbol(str(row.get("ts_code") or ""))
                except ValueError:
                    continue
                if target_sym is not None and sym != target_sym:
                    continue
                r_date = parse_trade_date(row.get("trade_date"))
                assert r_date is not None
                r_reason = clean_text(row.get("reason"))
                inst_by_exact.setdefault((sym, r_date, r_reason), []).append(row)
                inst_by_sym_date.setdefault((sym, r_date), []).append(row)
                if r_reason is not None:
                    inst_reasons_by_sym_date.setdefault((sym, r_date), set()).add(r_reason)

            for rec in records:
                sym = rec["symbol"]
                r_date = rec["trade_date"]
                r_reason = rec["reason"]
                matched = inst_by_exact.get((sym, r_date, r_reason))
                if (
                    matched is None
                    and sym_date_counts.get((sym, r_date), 0) == 1
                    and len(inst_reasons_by_sym_date.get((sym, r_date), set())) <= 1
                ):
                    matched = inst_by_sym_date.get((sym, r_date))

                if not matched:
                    rec["seats"] = []
                    gaps.append(
                        Gap(
                            code="NO_DATA",
                            message=f"Tushare top_inst 未返回 {sym} ({r_date}) 席位明细",
                            source=NAME,
                            symbol=sym,
                        )
                    )
                    continue

                seats, seat_cnt, inst_cnt, inst_buy, inst_sell, inst_net = _summarize_dragon_tiger_seats(matched)
                rec["seats"] = seats
                rec["seat_count"] = seat_cnt
                rec["inst_seat_count"] = inst_cnt
                rec["inst_buy_amount"] = inst_buy
                rec["inst_sell_amount"] = inst_sell
                rec["inst_net_amount"] = inst_net

    return DataResult(
        dataset="dragon_tiger",
        source=NAME,
        endpoint="top_list+top_inst" if include_seats else "top_list",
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
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 融资融券每日明细（margin_detail；金额原值为元，融券余量/卖出/偿还原值为股）。"""
    api_params, _td, target_sym = _resolve_date_or_symbol_range("margin_trading", params)
    token = _require_credential(credential)
    requested_at = now_shanghai()

    rows, truncated, received_at = _call_tushare_paginated(
        "margin_detail",
        api_params,
        "trade_date,ts_code,name,rzye,rqye,rzmre,rqyl,rzche,rqchl,rqmcl,rzrqye",
        token,
        http,
        page_size=_LARGE_PAGE_SIZE,
    )

    records: list[dict[str, Any]] = []
    filtered_non_a = 0
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        fin_buy = parse_number(row.get("rzmre"))
        fin_repay = parse_number(row.get("rzche"))
        fin_net = round(fin_buy - fin_repay, 2) if (fin_buy is not None and fin_repay is not None) else None
        records.append(
            {
                "symbol": sym,
                "name": clean_text(row.get("name")),
                "trade_date": parse_trade_date(row.get("trade_date")),
                "financing_balance": parse_number(row.get("rzye")),
                "financing_buy": fin_buy,
                "financing_repay": fin_repay,
                "financing_net_buy": fin_net,
                "short_balance": parse_number(row.get("rqye")),
                "short_volume": parse_number(row.get("rqyl")),
                "short_sell_volume": parse_number(row.get("rqmcl")),
                "short_repay_volume": parse_number(row.get("rqchl")),
                "margin_total_balance": parse_number(row.get("rzrqye")),
                "financing_mv_ratio_pct": None,
            }
        )

    gaps = missing_field_gaps("margin_trading", _MARGIN_TRADING_FIELDS, NAME)
    if truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare margin_detail 返回可能被截断", source=NAME))
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="Tushare margin_detail 未返回有效 A 股融资融券记录",
                source=NAME,
                symbol=target_sym,
            )
        )
    notes = ["Tushare margin_detail 金额原值为元、股数原值为股；不直接提供融资余额占流通市值比（financing_mv_ratio_pct）"]
    if filtered_non_a:
        notes.append(f"Tushare margin_detail 已过滤 ETF 等非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="margin_trading",
        source=NAME,
        endpoint="margin_detail",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_MARGIN_TRADING_FIELDS, dataset="margin_trading"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_northbound_flow(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare 沪深港通北向资金（moneyflow_hsgt；百万元 ×1000000 转元，严格执行 2024-08-19 净买额/成交额分界）。"""
    has_by_date = params.get("trade_date") is not None
    has_range = any(params.get(k) is not None for k in ("start", "end"))
    if has_by_date == has_range:
        raise ValueError("northbound_flow 须二选一指定 trade_date 或 start+end")

    if has_by_date:
        td = parse_iso_date(params["trade_date"], "trade_date")
        start_iso = td.isoformat()
        end_iso = start_iso
        api_params: dict[str, Any] = {"trade_date": td.strftime("%Y%m%d")}
    else:
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        start_iso = start_d.isoformat()
        end_iso = end_d.isoformat()
        api_params = {
            "start_date": start_d.strftime("%Y%m%d"),
            "end_date": end_d.strftime("%Y%m%d"),
        }

    token = _require_credential(credential)
    requested_at = now_shanghai()

    rows, truncated, received_at = _call_tushare_paginated(
        "moneyflow_hsgt",
        api_params,
        "trade_date,hgt,sgt,north_money",
        token,
        http,
        page_size=_DEFAULT_PAGE_SIZE,
    )

    records_by_date: dict[str, dict[str, Any]] = {}
    partial_channel_dates: list[str] = []
    for row in rows:
        td_iso = parse_trade_date(row.get("trade_date"))
        assert td_iso is not None
        if not (start_iso <= td_iso <= end_iso):
            continue
        era = northbound_disclosure_era(td_iso)
        hgt_cny = parse_number(row.get("hgt"), multiplier=_NORTHBOUND_MULTIPLIER)
        sgt_cny = parse_number(row.get("sgt"), multiplier=_NORTHBOUND_MULTIPLIER)
        north_cny = parse_number(row.get("north_money"), multiplier=_NORTHBOUND_MULTIPLIER)

        if hgt_cny is not None and sgt_cny is not None:
            total_val: float | None = north_cny if north_cny is not None else round(hgt_cny + sgt_cny, 2)
        else:
            total_val = None
            partial_channel_dates.append(td_iso)

        if era == "net_buy":
            records_by_date[td_iso] = {
                "trade_date": td_iso,
                "disclosure_era": "net_buy",
                "sh_net_buy": hgt_cny,
                "sz_net_buy": sgt_cny,
                "total_net_buy": total_val,
                "sh_buy_amount": None,
                "sh_sell_amount": None,
                "sz_buy_amount": None,
                "sz_sell_amount": None,
                "sh_turnover": None,
                "sz_turnover": None,
                "total_turnover": None,
            }
        else:
            records_by_date[td_iso] = {
                "trade_date": td_iso,
                "disclosure_era": "turnover",
                "sh_net_buy": None,
                "sz_net_buy": None,
                "total_net_buy": None,
                "sh_buy_amount": None,
                "sh_sell_amount": None,
                "sz_buy_amount": None,
                "sz_sell_amount": None,
                "sh_turnover": hgt_cny,
                "sz_turnover": sgt_cny,
                "total_turnover": total_val,
            }

    records = [records_by_date[d] for d in sorted(records_by_date)]
    gaps = missing_field_gaps("northbound_flow", _NORTHBOUND_FLOW_FIELDS, NAME)
    if truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare moneyflow_hsgt 返回可能被截断", source=NAME))
    if partial_channel_dates:
        sample_days = ", ".join(sorted(set(partial_channel_dates))[:5])
        gaps.append(
            Gap(
                code="NO_DATA",
                message=f"Tushare moneyflow_hsgt 在 {sample_days} 缺少沪股通或深股通单边通道数据，未填零合计",
                source=NAME,
            )
        )
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="Tushare moneyflow_hsgt 未返回有效北向资金记录",
                source=NAME,
            )
        )
    notes = [
        f"北向资金口径分界 {NORTHBOUND_TURNOVER_CUTOVER}：之前为净买额（net_buy），自该日起为成交总额（turnover，净买额强制为 None）；原值百万元已 ×1000000 换算为元（CNY）"
    ]

    return DataResult(
        dataset="northbound_flow",
        source=NAME,
        endpoint="moneyflow_hsgt",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_NORTHBOUND_FLOW_FIELDS, dataset="northbound_flow"),
        records=records,
        gaps=gaps,
        notes=notes,
    )


def fetch_block_trades(
    params: dict[str, Any],
    credential: str | None,
    http: Callable[..., tuple[bytes, datetime]] = fetch,
) -> DataResult:
    """获取 Tushare A 股大宗交易明细（block_trade；vol 万股 ×10000 转股，amount 万元 ×10000 转元）。"""
    api_params, _td, target_sym = _resolve_date_or_symbol_range("block_trades", params)
    token = _require_credential(credential)
    requested_at = now_shanghai()

    rows, truncated, received_at = _call_tushare_paginated(
        "block_trade",
        api_params,
        "ts_code,trade_date,price,vol,amount,buyer,seller",
        token,
        http,
        page_size=_DEFAULT_PAGE_SIZE,
    )

    records: list[dict[str, Any]] = []
    filtered_non_a = 0
    for row in rows:
        try:
            sym = normalize_symbol(str(row.get("ts_code") or ""))
        except ValueError:
            filtered_non_a += 1
            continue
        if target_sym is not None and sym != target_sym:
            continue
        records.append(
            {
                "symbol": sym,
                "name": None,
                "trade_date": parse_trade_date(row.get("trade_date")),
                "deal_price": parse_price(row.get("price")),
                "close": None,
                "premium_pct": None,
                "volume": parse_number(row.get("vol"), multiplier=10000),
                "amount": parse_number(row.get("amount"), multiplier=10000),
                "buyer_seat": clean_text(row.get("buyer")),
                "seller_seat": clean_text(row.get("seller")),
            }
        )

    gaps = missing_field_gaps("block_trades", _BLOCK_TRADES_FIELDS, NAME)
    if truncated:
        gaps.append(Gap(code="POSSIBLY_TRUNCATED", message="Tushare block_trade 返回可能被截断", source=NAME))
    if not records:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="Tushare block_trade 未返回有效大宗交易记录",
                source=NAME,
                symbol=target_sym,
            )
        )
    notes = ["Tushare block_trade 原值 vol 为万股（×10000 转股）、amount 为万元（×10000 转元）；不提供股票名称、收盘价与折溢价率"]
    if filtered_non_a:
        notes.append(f"Tushare block_trade 已过滤非 A 股代码 {filtered_non_a} 条")

    return DataResult(
        dataset="block_trades",
        source=NAME,
        endpoint="block_trade",
        requested_at=requested_at,
        received_at=received_at,
        as_of=None,
        units=units_for(_BLOCK_TRADES_FIELDS, dataset="block_trades"),
        records=records,
        gaps=gaps,
        notes=notes,
    )

