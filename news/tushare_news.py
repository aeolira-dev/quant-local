"""Tushare Pro major_news 财经长文采集器（纯标准库，单次上限 800 行）。"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import hashlib
import json
from typing import Any, Callable

from core.config import Settings
from core.market import now_shanghai
from core.models import Gap
from data.http import SourceError, decode_json, fetch, resolve_service_endpoint
from news.models import (
    NewsFetchResult,
    NewsItem,
    classify_time_precision,
    ensure_shanghai_dt,
    normalize_title_key,
    parse_iso_date_strict,
    strip_html,
)

SOURCE_NAME = "tushare_major"
CREDENTIAL = "TUSHARE_TOKEN"
_DEFAULT_API_URL = "https://api.tushare.pro"
API_URL = _DEFAULT_API_URL
MAX_ROWS_PER_CALL = 800
DEFAULT_MIN_INTERVAL_SEC = 0.35

_RATE_LIMIT_TERMS = ("每分钟", "每小时", "每秒", "每天最多", "访问频率", "访问次数", "限流", "rate limit")
_ACCESS_DENIED_TERMS = ("token", "权限", "积分", "permission", "unauthorized", "forbidden")
_INVALID_REQUEST_TERMS = ("参数", "parameter", "invalid argument")


def _resolve_token(settings: Settings | None, token: str | None) -> str | None:
    raw = token if token is not None else (settings.credential(CREDENTIAL) if settings else None)
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def _map_tushare_error(code: int, raw_msg: Any) -> SourceError:
    text = str(raw_msg or "")
    lower = text.lower()
    if any(term in lower for term in _RATE_LIMIT_TERMS):
        return SourceError("RATE_LIMITED", f"Tushare major_news 请求限流: {text}")
    if code in (2002, 40203) or any(term in lower for term in _ACCESS_DENIED_TERMS):
        return SourceError("ACCESS_DENIED", f"Tushare major_news 鉴权或权限不足: {text}")
    if any(term in lower for term in _INVALID_REQUEST_TERMS):
        return SourceError("INVALID_REQUEST", f"Tushare major_news 请求参数无效: {text}")
    return SourceError("SOURCE_RESPONSE", f"Tushare major_news 返回错误 code={code}: {text}")


def _format_ts_datetime(value: str | date | datetime, *, end_of_day: bool) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        suffix = "23:59:59" if end_of_day else "00:00:00"
        return f"{value.isoformat()} {suffix}"
    text = str(value).strip()
    if len(text) == 10:
        parsed = parse_iso_date_strict(text, "date")
        suffix = "23:59:59" if end_of_day else "00:00:00"
        return f"{parsed.isoformat()} {suffix}"
    # 验证可被 ISO 解析
    datetime.fromisoformat(text)
    return text


def _parse_pub_time(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return ensure_shanghai_dt(text)
    except ValueError:
        return None


def fetch_tushare_major_news(
    settings: Settings | None = None,
    *,
    start_date: str | date | datetime | None = None,
    end_date: str | date | datetime | None = None,
    src: str = "",
    include_content: bool = False,
    limit: int = MAX_ROWS_PER_CALL,
    offset: int = 0,
    token: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    min_interval: float = DEFAULT_MIN_INTERVAL_SEC,
) -> NewsFetchResult:
    """采集 Tushare major_news 财经长文（上限 800 行/次，缺 TUSHARE_TOKEN 显式报 MISSING_CREDENTIAL）。"""
    requested_at = now_shanghai()
    resolved_token = _resolve_token(settings, token)
    if not resolved_token:
        return NewsFetchResult(
            source=SOURCE_NAME,
            endpoint="major_news",
            requested_at=requested_at,
            gaps=[Gap(code="MISSING_CREDENTIAL", message=f"缺少 Tushare 凭据 {CREDENTIAL}", source=SOURCE_NAME)],
        )

    try:
        end_str = _format_ts_datetime(end_date, end_of_day=True) if end_date is not None else requested_at.strftime("%Y-%m-%d %H:%M:%S")
        start_str = (
            _format_ts_datetime(start_date, end_of_day=False)
            if start_date is not None
            else (requested_at - timedelta(days=1)).strftime("%Y-%m-%d 00:00:00")
        )
    except ValueError as exc:
        return NewsFetchResult(
            source=SOURCE_NAME,
            endpoint="major_news",
            requested_at=requested_at,
            gaps=[Gap(code="INVALID_REQUEST", message=f"日期参数无效: {exc}", source=SOURCE_NAME)],
        )

    clamped_limit = max(1, min(int(limit), MAX_ROWS_PER_CALL))
    params: dict[str, Any] = {
        "start_date": start_str,
        "end_date": end_str,
        "limit": clamped_limit,
        "offset": max(0, int(offset)),
    }
    if src.strip():
        params["src"] = src.strip()

    fields = "title,pub_time,src,url,content" if include_content else "title,pub_time,src,url"
    body = json.dumps(
        {
            "api_name": "major_news",
            "token": resolved_token,
            "params": params,
            "fields": fields,
        }
    ).encode("utf-8")

    http_fn = http or fetch
    api_url = resolve_service_endpoint("tushare", "TUSHARE_API_URL", API_URL, _DEFAULT_API_URL, settings=settings)
    try:
        raw, received_at = http_fn(
            api_url,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            body=body,
            min_interval=max(0.0, float(min_interval)),
        )
        payload = decode_json(raw)
        if not isinstance(payload, dict) or type(payload.get("code")) is not int:
            raise SourceError("SOURCE_RESPONSE", "Tushare major_news 返回体结构无效")
        if payload["code"] != 0:
            raise _map_tushare_error(payload["code"], payload.get("msg"))
        data = payload.get("data")
        if not isinstance(data, dict):
            raise SourceError("SOURCE_RESPONSE", "Tushare major_news 缺少有效 data 字段")
        cols = data.get("fields")
        raw_items = data.get("items")
        if not isinstance(cols, list) or not isinstance(raw_items, list):
            raise SourceError("SOURCE_RESPONSE", "Tushare major_news fields/items 结构无效")
    except SourceError as exc:
        return NewsFetchResult(
            source=SOURCE_NAME,
            endpoint="major_news",
            requested_at=requested_at,
            gaps=[Gap(code=exc.code, message=exc.message, source=SOURCE_NAME)],
        )

    has_more = data.get("has_more") is True
    items: list[NewsItem] = []
    for row_vals in raw_items:
        if not isinstance(row_vals, list) or len(row_vals) != len(cols):
            continue
        row = dict(zip(cols, row_vals))
        title = strip_html(row.get("title"))
        if not title:
            continue
        pub_time_raw = str(row.get("pub_time") or "").strip()
        pub_dt = _parse_pub_time(pub_time_raw)
        src_name = str(row.get("src") or "").strip() or None
        url = str(row.get("url") or "").strip() or None
        plain_content = strip_html(row.get("content")) if include_content else ""
        summary = plain_content[:240] if plain_content else title
        uid_seed = f"{src_name or ''}|{pub_time_raw}|{url or title}"
        upstream_id = hashlib.sha256(uid_seed.encode("utf-8")).hexdigest()[:24]
        items.append(
            NewsItem(
                source=SOURCE_NAME,
                upstream_id=upstream_id,
                category="major_news",
                title=title,
                summary=summary,
                content=plain_content or None,
                url=url,
                symbols=(),
                published_at=pub_dt,
                received_at=received_at,
                time_precision=classify_time_precision(pub_dt),
                publisher=src_name,
                title_key=normalize_title_key(title),
            )
        )

    gaps: list[Gap] = []
    if has_more or len(raw_items) >= MAX_ROWS_PER_CALL:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message=(
                    f"Tushare major_news 返回 {len(raw_items)} 行（单次上限 {MAX_ROWS_PER_CALL}，"
                    f"has_more={has_more}），结果可能被截断"
                ),
                source=SOURCE_NAME,
            )
        )

    return NewsFetchResult(
        source=SOURCE_NAME,
        endpoint="major_news",
        requested_at=requested_at,
        received_at=received_at,
        items=items,
        gaps=gaps,
    )
