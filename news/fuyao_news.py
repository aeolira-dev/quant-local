"""同花顺扶摇实时快讯、个股新闻流、热门专题与正文详情采集器（纯标准库）。"""

from __future__ import annotations

from datetime import datetime
import hashlib
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urlsplit

from core.config import Settings
from core.market import normalize_symbol, now_shanghai
from core.models import Gap
from data.http import SourceError, decode_json, fetch, resolve_service_endpoint
from news.models import (
    NewsFetchResult,
    NewsItem,
    classify_time_precision,
    ensure_shanghai_dt,
    normalize_title_key,
    strip_html,
    timestamp_ms_to_shanghai,
)

CREDENTIAL = "FUYAO_API_KEY"
_DEFAULT_BASE_URL = "https://fuyao.aicubes.cn"
BASE_URL = _DEFAULT_BASE_URL
FLASH_LIST_ENDPOINT = "/api/news/flash/list"
STOCK_TIMELINE_ENDPOINT = "/api/news/stock/timeline-list"
TOPIC_HOT_LIST_ENDPOINT = "/api/news/topic/hot-list"
ARTICLE_DETAIL_ENDPOINT = "/api/news/article/detail"

DEFAULT_MIN_INTERVAL_SEC = 0.06


def _resolve_credential(settings: Settings | None, credential: str | None) -> str | None:
    raw = credential if credential is not None else (settings.credential(CREDENTIAL) if settings else None)
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def _map_fuyao_error(code: int, message: str | None) -> SourceError:
    detail = f" ({message})" if message else ""
    if code in (2001, 2003, 2004):
        return SourceError("ACCESS_DENIED", f"扶摇新闻鉴权或权限错误 code={code}{detail}")
    if code in (4001, 429):
        return SourceError("RATE_LIMITED", f"扶摇新闻请求限流 code={code}{detail}")
    if code in (1001, 1002, 1003, 1004, 3001, 3004):
        return SourceError("INVALID_REQUEST", f"扶摇新闻请求参数错误 code={code}{detail}")
    if code in (3002, 5001, 5002, 5003):
        return SourceError("SOURCE_UNAVAILABLE", f"扶摇新闻服务暂不可用 code={code}{detail}")
    return SourceError("SOURCE_RESPONSE", f"扶摇新闻返回未知错误 code={code}{detail}")


def _call_fuyao_news(
    endpoint: str,
    query: dict[str, Any],
    api_key: str,
    http_fn: Callable[..., tuple[bytes, datetime]],
    *,
    min_interval: float,
    settings: Settings | None = None,
) -> tuple[Any, datetime]:
    qs = f"?{urlencode(query)}" if query else ""
    base_url = resolve_service_endpoint("fuyao", "FUYAO_BASE_URL", BASE_URL, _DEFAULT_BASE_URL, settings=settings)
    url = f"{base_url}{endpoint}{qs}"
    raw, received_at = http_fn(
        url,
        method="GET",
        headers={"X-api-key": api_key, "Accept": "application/json"},
        min_interval=max(0.0, float(min_interval)),
    )
    payload = decode_json(raw)
    if not isinstance(payload, dict) or type(payload.get("code")) is not int:
        raise SourceError("SOURCE_RESPONSE", "扶摇新闻返回体结构无效")
    if payload["code"] != 0:
        raise _map_fuyao_error(payload["code"], payload.get("message"))
    return payload.get("data"), received_at


def _extract_rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for key in ("item", "items", "list", "records", "data", "news", "topics"):
            val = data.get(key)
            if isinstance(val, list):
                return [row for row in val if isinstance(row, dict)]
    return []


def _extract_symbols_from_row(row: dict[str, Any], default_symbol: str | None = None) -> tuple[str, ...]:
    found: list[str] = []
    if default_symbol:
        found.append(default_symbol)
    for key in ("thscode", "symbol", "stock_code", "code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            try:
                sym = normalize_symbol(val.strip())
                if sym not in found:
                    found.append(sym)
            except ValueError:
                pass
    for key in ("thscodes", "symbols", "stocks", "stock_list", "related_stocks"):
        val = row.get(key)
        if isinstance(val, list):
            for entry in val:
                raw_code = entry if isinstance(entry, str) else (
                    entry.get("thscode") or entry.get("code") or entry.get("symbol")
                    if isinstance(entry, dict)
                    else None
                )
                if isinstance(raw_code, str) and raw_code.strip():
                    try:
                        sym = normalize_symbol(raw_code.strip())
                        if sym not in found:
                            found.append(sym)
                    except ValueError:
                        pass
    return tuple(found)


def _extract_tags(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    out: list[str] = []
    if isinstance(raw, str):
        for part in raw.replace("，", ",").split(","):
            p = part.strip()
            if p and p not in out:
                out.append(p)
    elif isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                val = entry.strip()
            elif isinstance(entry, dict):
                val = str(entry.get("name") or entry.get("tag_name") or entry.get("title") or "").strip()
            else:
                val = ""
            if val and val not in out:
                out.append(val)
    return tuple(out)


def _parse_any_time(row: dict[str, Any], keys: tuple[str, ...]) -> datetime | None:
    for key in keys:
        val = row.get(key)
        if val is None or val == "":
            continue
        if isinstance(val, (int, float)) or (isinstance(val, str) and val.strip().isdigit()):
            dt = timestamp_ms_to_shanghai(val)
            if dt is not None:
                return dt
        elif isinstance(val, str):
            text = val.strip().replace("Z", "+00:00")
            try:
                return ensure_shanghai_dt(text)
            except ValueError:
                continue
    return None


def extract_encoded_seq(encoded_url_or_seq: str | None) -> str | None:
    """从扶摇 encoded_url 或密文串提取 /api/news/article/detail 所需的 encoded_seq。"""
    if not encoded_url_or_seq or not isinstance(encoded_url_or_seq, str):
        return None
    text = encoded_url_or_seq.strip()
    if not text:
        return None
    if "://" not in text and "/" not in text and "?" not in text:
        return text
    parsed = urlsplit(text)
    qs = parse_qs(parsed.query)
    for key in ("encoded_seq", "seq", "id"):
        vals = qs.get(key)
        if vals and vals[0].strip():
            return vals[0].strip()
    segs = [seg for seg in parsed.path.split("/") if seg]
    if not segs:
        return None
    last = segs[-1]
    if "." in last:
        last = last.rsplit(".", 1)[0]
    return last.strip() or None


def _stable_id(prefix: str, *parts: Any) -> str:
    joined = "|".join(str(p or "") for p in parts)
    return f"{prefix}_{hashlib.sha256(joined.encode('utf-8')).hexdigest()[:20]}"


def fetch_fuyao_flash(
    settings: Settings | None = None,
    *,
    tag_id: int = 21103,
    seq: int = 0,
    limit: int | None = None,
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    min_interval: float = DEFAULT_MIN_INTERVAL_SEC,
) -> NewsFetchResult:
    """采集扶摇 7×24 A 股实时快讯（/api/news/flash/list）。"""
    source = "fuyao_flash"
    requested_at = now_shanghai()
    api_key = _resolve_credential(settings, credential)
    if not api_key:
        return NewsFetchResult(
            source=source,
            endpoint=FLASH_LIST_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code="MISSING_CREDENTIAL", message=f"缺少扶摇凭据 {CREDENTIAL}", source=source)],
        )

    http_fn = http or fetch
    query: dict[str, Any] = {"tag_id": int(tag_id), "seq": int(seq)}
    try:
        data, received_at = _call_fuyao_news(
            FLASH_LIST_ENDPOINT, query, api_key, http_fn, min_interval=min_interval, settings=settings
        )
    except SourceError as exc:
        return NewsFetchResult(
            source=source,
            endpoint=FLASH_LIST_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code=exc.code, message=exc.message, source=source)],
        )

    rows = _extract_rows(data)
    if limit is not None and limit > 0:
        rows = rows[: int(limit)]

    items: list[NewsItem] = []
    for row in rows:
        title = strip_html(row.get("title"))
        summary = strip_html(row.get("summary") or row.get("digest") or row.get("content"))
        if not title and summary:
            title = summary[:80]
        if not title:
            continue
        upstream_id = str(row.get("id") or row.get("seq") or "").strip() or _stable_id(
            "flash", row.get("create_time_ms"), title
        )
        pub_dt = _parse_any_time(row, ("create_time_ms", "publish_time_ms", "update_time_ms", "ctime"))
        encoded_url = str(row.get("encoded_url") or row.get("url") or "").strip() or None
        items.append(
            NewsItem(
                source=source,
                upstream_id=upstream_id,
                category="flash",
                title=title,
                summary=summary or title,
                url=encoded_url,
                symbols=_extract_symbols_from_row(row),
                published_at=pub_dt,
                received_at=received_at,
                time_precision=classify_time_precision(pub_dt),
                publisher=str(row.get("source") or "同花顺快讯").strip(),
                tags=_extract_tags(row.get("tags")),
                title_key=normalize_title_key(title),
                extra={
                    "seq": row.get("seq"),
                    "type": row.get("type"),
                    "encoded_seq": extract_encoded_seq(encoded_url),
                },
            )
        )

    return NewsFetchResult(
        source=source,
        endpoint=FLASH_LIST_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        items=items,
    )


def fetch_fuyao_stock_news(
    settings: Settings | None,
    symbol: str,
    *,
    offset: str = "first",
    size: int = 20,
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    min_interval: float = DEFAULT_MIN_INTERVAL_SEC,
) -> NewsFetchResult:
    """采集扶摇个股分时新闻流（/api/news/stock/timeline-list）。"""
    source = "fuyao_stock"
    requested_at = now_shanghai()
    try:
        norm_sym = normalize_symbol(symbol)
    except ValueError as exc:
        return NewsFetchResult(
            source=source,
            endpoint=STOCK_TIMELINE_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code="INVALID_REQUEST", message=str(exc), source=source)],
        )

    api_key = _resolve_credential(settings, credential)
    if not api_key:
        return NewsFetchResult(
            source=source,
            endpoint=STOCK_TIMELINE_ENDPOINT,
            requested_at=requested_at,
            gaps=[
                Gap(
                    code="MISSING_CREDENTIAL",
                    message=f"缺少扶摇凭据 {CREDENTIAL}",
                    source=source,
                    symbol=norm_sym,
                )
            ],
        )

    http_fn = http or fetch
    query = {
        "thscode": norm_sym,
        "offset": str(offset or "first"),
        "size": max(1, min(int(size), 50)),
    }
    try:
        data, received_at = _call_fuyao_news(
            STOCK_TIMELINE_ENDPOINT, query, api_key, http_fn, min_interval=min_interval, settings=settings
        )
    except SourceError as exc:
        return NewsFetchResult(
            source=source,
            endpoint=STOCK_TIMELINE_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code=exc.code, message=exc.message, source=source, symbol=norm_sym)],
        )

    rows = _extract_rows(data)[: query["size"]]
    items: list[NewsItem] = []
    for row in rows:
        title = strip_html(row.get("title"))
        summary = strip_html(row.get("summary") or row.get("digest"))
        if not title and summary:
            title = summary[:80]
        if not title:
            continue
        jump_url = str(row.get("jump_url") or row.get("encoded_url") or row.get("url") or "").strip() or None
        upstream_id = str(row.get("seq") or row.get("id") or "").strip() or _stable_id(
            "stock", norm_sym, row.get("publish_time_ms"), title
        )
        pub_dt = _parse_any_time(row, ("publish_time_ms", "create_time_ms", "pub_time"))
        items.append(
            NewsItem(
                source=source,
                upstream_id=upstream_id,
                category="stock_news",
                title=title,
                summary=summary or title,
                url=jump_url,
                symbols=_extract_symbols_from_row(row, default_symbol=norm_sym),
                published_at=pub_dt,
                received_at=received_at,
                time_precision=classify_time_precision(pub_dt),
                publisher=str(row.get("source") or "").strip() or None,
                tags=_extract_tags(row.get("tags")),
                title_key=normalize_title_key(title),
                extra={
                    "encoded_seq": extract_encoded_seq(jump_url),
                    "next_offset": data.get("next_offset") if isinstance(data, dict) else None,
                },
            )
        )

    return NewsFetchResult(
        source=source,
        endpoint=STOCK_TIMELINE_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        items=items,
    )


def _format_propagation_chain(chain: Any) -> str:
    if not chain:
        return ""
    if isinstance(chain, str):
        return strip_html(chain)
    if isinstance(chain, list):
        parts: list[str] = []
        for node in chain:
            if isinstance(node, str) and node.strip():
                parts.append(node.strip())
            elif isinstance(node, dict):
                label = str(node.get("name") or node.get("title") or node.get("desc") or "").strip()
                if label:
                    parts.append(label)
        return " -> ".join(parts)
    if isinstance(chain, dict):
        return strip_html(str(chain.get("summary") or chain.get("desc") or chain.get("title") or ""))
    return ""


def fetch_fuyao_hot_topics(
    settings: Settings | None = None,
    *,
    tab_id: int = 1,
    limit: int = 10,
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    min_interval: float = DEFAULT_MIN_INTERVAL_SEC,
) -> NewsFetchResult:
    """采集扶摇热门深度专题及题材传导链（/api/news/topic/hot-list，单页上限 10 条）。"""
    source = "fuyao_topic"
    requested_at = now_shanghai()
    api_key = _resolve_credential(settings, credential)
    if not api_key:
        return NewsFetchResult(
            source=source,
            endpoint=TOPIC_HOT_LIST_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code="MISSING_CREDENTIAL", message=f"缺少扶摇凭据 {CREDENTIAL}", source=source)],
        )

    http_fn = http or fetch
    clamped_limit = max(1, min(int(limit), 10))
    query = {"tab_id": int(tab_id), "limit": clamped_limit}
    try:
        data, received_at = _call_fuyao_news(
            TOPIC_HOT_LIST_ENDPOINT, query, api_key, http_fn, min_interval=min_interval, settings=settings
        )
    except SourceError as exc:
        return NewsFetchResult(
            source=source,
            endpoint=TOPIC_HOT_LIST_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code=exc.code, message=exc.message, source=source)],
        )

    rows = _extract_rows(data)[:clamped_limit]
    items: list[NewsItem] = []
    for row in rows:
        title = strip_html(row.get("title") or row.get("topic_name"))
        if not title:
            continue
        chain = row.get("propagation_chain")
        chain_text = _format_propagation_chain(chain)
        summary = strip_html(row.get("summary") or row.get("content") or row.get("desc"))
        if chain_text and chain_text not in summary:
            summary = f"{summary}｜传导链: {chain_text}" if summary else f"传导链: {chain_text}"
        upstream_id = str(row.get("id") or row.get("topic_id") or row.get("seq") or "").strip() or _stable_id(
            "topic", row.get("source_created_at"), title
        )
        pub_dt = _parse_any_time(row, ("source_created_at", "publish_time_ms", "create_time_ms", "created_at"))
        url = str(row.get("url") or row.get("jump_url") or row.get("encoded_url") or "").strip() or None
        items.append(
            NewsItem(
                source=source,
                upstream_id=upstream_id,
                category="topic",
                title=title,
                summary=summary or title,
                url=url,
                symbols=_extract_symbols_from_row(row),
                published_at=pub_dt,
                received_at=received_at,
                time_precision=classify_time_precision(pub_dt),
                publisher=str(row.get("source") or "同花顺专题").strip(),
                tags=_extract_tags(row.get("tags")),
                title_key=normalize_title_key(title),
                extra={
                    "propagation_chain": chain,
                    "important_flag": row.get("important_flag"),
                },
            )
        )

    return NewsFetchResult(
        source=source,
        endpoint=TOPIC_HOT_LIST_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        items=items,
    )


def fetch_fuyao_article_detail(
    settings: Settings | None,
    encoded_seq_or_url: str,
    *,
    client_type: str = "WEB",
    credential: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    min_interval: float = DEFAULT_MIN_INTERVAL_SEC,
) -> NewsFetchResult:
    """按 encoded_seq 或 encoded_url 可选获取扶摇新闻正文详情（/api/news/article/detail）。"""
    source = "fuyao_article"
    requested_at = now_shanghai()
    encoded_seq = extract_encoded_seq(encoded_seq_or_url)
    if not encoded_seq:
        return NewsFetchResult(
            source=source,
            endpoint=ARTICLE_DETAIL_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code="INVALID_REQUEST", message="无法从参数提取有效的 encoded_seq", source=source)],
        )

    api_key = _resolve_credential(settings, credential)
    if not api_key:
        return NewsFetchResult(
            source=source,
            endpoint=ARTICLE_DETAIL_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code="MISSING_CREDENTIAL", message=f"缺少扶摇凭据 {CREDENTIAL}", source=source)],
        )

    http_fn = http or fetch
    query = {"client_type": str(client_type or "WEB"), "encoded_seq": encoded_seq}
    try:
        data, received_at = _call_fuyao_news(
            ARTICLE_DETAIL_ENDPOINT, query, api_key, http_fn, min_interval=min_interval, settings=settings
        )
    except SourceError as exc:
        return NewsFetchResult(
            source=source,
            endpoint=ARTICLE_DETAIL_ENDPOINT,
            requested_at=requested_at,
            gaps=[Gap(code=exc.code, message=exc.message, source=source)],
        )

    row = data if isinstance(data, dict) else {}
    raw_content = row.get("content")
    plain_content = strip_html(raw_content)
    title = strip_html(row.get("title")) or plain_content[:80] or f"文章 {encoded_seq[:12]}"
    summary = strip_html(row.get("summary")) or plain_content[:240] or title
    pub_dt = _parse_any_time(row, ("publish_time_ms", "create_time_ms"))
    item = NewsItem(
        source=source,
        upstream_id=encoded_seq,
        category="article",
        title=title,
        summary=summary,
        content=plain_content or None,
        url=encoded_seq_or_url if "://" in str(encoded_seq_or_url) else None,
        symbols=_extract_symbols_from_row(row),
        published_at=pub_dt,
        received_at=received_at,
        time_precision=classify_time_precision(pub_dt),
        publisher=str(row.get("source") or "").strip() or None,
        title_key=normalize_title_key(title),
        extra={"is_kuaixun": row.get("is_kuaixun")},
    )
    return NewsFetchResult(
        source=source,
        endpoint=ARTICLE_DETAIL_ENDPOINT,
        requested_at=requested_at,
        received_at=received_at,
        items=[item],
    )
