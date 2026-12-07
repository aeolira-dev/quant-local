"""巨潮资讯网（CNINFO）公开公告零依赖采集器（纯标准库）。

工程护栏：
- 缓存 szse_stock.json 至 <private>/data/news/cninfo_stock_map.json，缺失回退 topSearch/query；
- 固定 pageSize=30、pageNum<=100，并按 announcementId 判重止停防御第 101 页静默回卷第 1 页；
- totalAnnouncement > 3000 自动按 plate（sh/sz/bj）或单日 seDate 切片，单切片仍超限显式记 POSSIBLY_TRUNCATED；
- 默认 >=0.3s 主机节流；
- 严格区分 exact 与 date_only（凡 00:00:00+08:00 标为 date_only），落盘 published_at 与 received_at，并保留规范 PDF 链接。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import time
from typing import Any, Callable
from urllib.parse import urlencode

from core.config import Settings
from core.market import normalize_symbol, now_shanghai, split_symbol
from core.models import Gap
from data.http import DEFAULT_USER_AGENT, SourceError, decode_json, fetch
from news.models import (
    NewsFetchResult,
    NewsItem,
    classify_time_precision,
    normalize_title_key,
    parse_iso_date_strict,
    strip_html,
    timestamp_ms_to_shanghai,
)

SOURCE_NAME = "cninfo"
STOCK_MAP_URL = "https://www.cninfo.com.cn/new/data/szse_stock.json"
TOP_SEARCH_URL = "https://www.cninfo.com.cn/new/information/topSearch/query"
HIS_ANNOUNCEMENT_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
STATIC_PDF_BASE = "https://static.cninfo.com.cn/"

PAGE_SIZE = 30
MAX_PAGES = 100
HARD_TOTAL_LIMIT = PAGE_SIZE * MAX_PAGES  # 3000
MIN_INTERVAL_SEC = 0.35
VALID_PLATES = ("sh", "sz", "bj")

_BASE_HEADERS: dict[str, str] = {
    "User-Agent": DEFAULT_USER_AGENT,
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Referer": "https://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    "Origin": "https://www.cninfo.com.cn",
    "X-Requested-With": "XMLHttpRequest",
}


def build_cninfo_pdf_url(adjunct_url: str | None) -> str | None:
    """根据巨潮 adjunctUrl 构建规范 PDF 链接。"""
    if not adjunct_url or not isinstance(adjunct_url, str):
        return None
    cleaned = adjunct_url.strip()
    if not cleaned:
        return None
    if cleaned.startswith("https://") or cleaned.startswith("http://"):
        return cleaned
    return f"{STATIC_PDF_BASE}{cleaned.lstrip('/')}"


def _build_detail_url(
    sec_code: str | None,
    announcement_id: str,
    org_id: str | None,
    announcement_date: str | None,
) -> str | None:
    if not sec_code or not org_id:
        return None
    params = {
        "stockCode": sec_code,
        "announcementId": announcement_id,
        "orgId": org_id,
    }
    if announcement_date:
        params["announcementTime"] = announcement_date
    return f"https://www.cninfo.com.cn/new/disclosure/detail?{urlencode(params)}"


def _stock_map_cache_path(settings: Settings) -> Path:
    return settings.path("data") / "news" / "cninfo_stock_map.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _parse_stock_list_payload(payload: Any) -> dict[str, dict[str, Any]]:
    rows = payload.get("stockList") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise SourceError("SOURCE_RESPONSE", "巨潮 szse_stock.json 缺少有效的 stockList 数组")
    mapping: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        code = str(row.get("code") or "").strip()
        org_id = str(row.get("orgId") or "").strip()
        if not code or not org_id:
            continue
        mapping[code] = {
            "code": code,
            "org_id": org_id,
            "name": str(row.get("zwjc") or "").strip() or None,
            "category": str(row.get("category") or "").strip() or None,
        }
    return mapping


def load_cninfo_stock_map(
    settings: Settings | None = None,
    *,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    refresh: bool = False,
    min_interval: float = MIN_INTERVAL_SEC,
    max_age_hours: float = 24.0,
) -> dict[str, dict[str, Any]]:
    """加载或缓存巨潮股票 code -> orgId 映射表（优先读 <private>/data/news/cninfo_stock_map.json）。"""
    cache_path = _stock_map_cache_path(settings) if settings is not None else None
    if cache_path is not None and not refresh and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_map = cached.get("by_code") if isinstance(cached, dict) else None
            fetched_at_raw = cached.get("fetched_at") if isinstance(cached, dict) else None
            fresh = True
            if isinstance(fetched_at_raw, str) and max_age_hours > 0:
                age_sec = (now_shanghai() - datetime.fromisoformat(fetched_at_raw)).total_seconds()
                fresh = age_sec <= max_age_hours * 3600.0
            if isinstance(cached_map, dict) and cached_map and fresh:
                return dict(cached_map)
        except (OSError, ValueError):
            pass

    http_fn = http or fetch
    raw, received_at = http_fn(
        STOCK_MAP_URL,
        method="GET",
        headers=dict(_BASE_HEADERS),
        min_interval=max(0.0, float(min_interval)),
    )
    payload = decode_json(raw)
    mapping = _parse_stock_list_payload(payload)
    if cache_path is not None and mapping:
        _atomic_write_json(
            cache_path,
            {
                "fetched_at": received_at.isoformat(),
                "source_url": STOCK_MAP_URL,
                "count": len(mapping),
                "by_code": mapping,
            },
        )
    return mapping


def query_cninfo_top_search(
    code: str,
    *,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    min_interval: float = MIN_INTERVAL_SEC,
) -> dict[str, Any] | None:
    """回退调用巨潮 topSearch/query 解析单只股票（含新股/退市股）orgId。"""
    http_fn = http or fetch
    body = urlencode({"keyWord": code, "maxNum": "10"}).encode("utf-8")
    headers = {
        **_BASE_HEADERS,
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    }
    raw, _ = http_fn(
        TOP_SEARCH_URL,
        method="POST",
        headers=headers,
        body=body,
        min_interval=max(0.0, float(min_interval)),
    )
    payload = decode_json(raw)
    if not isinstance(payload, list):
        raise SourceError("SOURCE_RESPONSE", "巨潮 topSearch/query 返回结构无效")
    for row in payload:
        if not isinstance(row, dict):
            continue
        row_code = str(row.get("code") or "").strip()
        org_id = str(row.get("orgId") or "").strip()
        if row_code == code and org_id:
            raw_delisted = row.get("delisted")
            delisted = str(raw_delisted).lower() == "true" if raw_delisted is not None else False
            return {
                "code": row_code,
                "org_id": org_id,
                "name": str(row.get("zwjc") or "").strip() or None,
                "category": str(row.get("category") or "").strip() or None,
                "delisted": delisted,
            }
    return None


def resolve_cninfo_org_id(
    symbol_or_code: str,
    settings: Settings | None = None,
    *,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    stock_map: dict[str, dict[str, Any]] | None = None,
    min_interval: float = MIN_INTERVAL_SEC,
) -> tuple[str, str, str | None]:
    """将 A 股代码或 6 位代码解析为 `(6位代码, orgId, 简称)`；映射缺失时自动回退 topSearch/query。"""
    raw_text = str(symbol_or_code).strip()
    if not raw_text:
        raise SourceError("INVALID_REQUEST", "股票代码不能为空")
    try:
        code, _ = split_symbol(raw_text)
    except ValueError:
        if len(raw_text) == 6 and raw_text.isdigit():
            code = raw_text
        else:
            raise SourceError("INVALID_REQUEST", f"无法识别的股票代码: {symbol_or_code!r}") from None

    mapping = stock_map if stock_map is not None else load_cninfo_stock_map(
        settings,
        http=http,
        min_interval=min_interval,
    )
    entry = mapping.get(code)
    if entry and entry.get("org_id"):
        return code, str(entry["org_id"]), entry.get("name")

    fallback = query_cninfo_top_search(code, http=http, min_interval=min_interval)
    if fallback is None or not fallback.get("org_id"):
        raise SourceError("NO_DATA", f"巨潮映射与 topSearch 均未找到股票 {code} 的 orgId")

    mapping[code] = fallback
    if settings is not None:
        cache_path = _stock_map_cache_path(settings)
        _atomic_write_json(
            cache_path,
            {
                "fetched_at": now_shanghai().isoformat(),
                "source_url": STOCK_MAP_URL,
                "count": len(mapping),
                "by_code": mapping,
            },
        )
    return code, str(fallback["org_id"]), fallback.get("name")


def _parse_announcement_row(row: dict[str, Any], received_at: datetime) -> NewsItem | None:
    ann_id = str(row.get("announcementId") or "").strip()
    raw_title = strip_html(row.get("announcementTitle"))
    if not ann_id or not raw_title:
        return None

    sec_code = str(row.get("secCode") or "").strip()
    sec_name = str(row.get("secName") or "").strip() or None
    org_id = str(row.get("orgId") or "").strip() or None

    symbols: tuple[str, ...] = ()
    if sec_code:
        try:
            symbols = (normalize_symbol(sec_code),)
        except ValueError:
            symbols = ()

    pub_dt = timestamp_ms_to_shanghai(row.get("announcementTime"))
    precision = classify_time_precision(pub_dt)
    ann_date = pub_dt.date().isoformat() if pub_dt is not None else None

    pdf_url = build_cninfo_pdf_url(row.get("adjunctUrl"))
    detail_url = _build_detail_url(sec_code, ann_id, org_id, ann_date)

    ann_type_name = str(row.get("announcementTypeName") or "").strip()
    tags = tuple(t.strip() for t in ann_type_name.split("||") if t.strip()) if ann_type_name else ()
    summary_parts = [p for p in (sec_name, raw_title) if p]
    summary = "：".join(summary_parts) if sec_name and not raw_title.startswith(sec_name) else raw_title

    extra: dict[str, Any] = {
        "sec_code": sec_code or None,
        "sec_name": sec_name,
        "org_id": org_id,
        "adjunct_type": row.get("adjunctType"),
        "adjunct_size": row.get("adjunctSize"),
        "announcement_type": row.get("announcementType"),
    }
    return NewsItem(
        source=SOURCE_NAME,
        upstream_id=ann_id,
        category="announcement",
        title=raw_title,
        summary=summary,
        content=None,
        url=detail_url or pdf_url,
        pdf_url=pdf_url,
        symbols=symbols,
        published_at=pub_dt,
        received_at=received_at,
        time_precision=precision,
        announcement_date=ann_date,
        publisher=sec_name,
        tags=tags,
        sentiment="unknown",
        title_key=normalize_title_key(raw_title),
        extra=extra,
    )


def _post_his_announcement(
    *,
    page_num: int,
    start_iso: str,
    end_iso: str,
    plate: str,
    stock_param: str,
    category: str,
    searchkey: str,
    http_fn: Callable[..., tuple[bytes, datetime]],
    min_interval: float,
) -> tuple[dict[str, Any], datetime]:
    form_data = {
        "pageNum": str(page_num),
        "pageSize": str(PAGE_SIZE),
        "column": "szse",
        "tabName": "fulltext",
        "plate": plate,
        "stock": stock_param,
        "searchkey": searchkey,
        "secid": "",
        "category": category,
        "trade": "",
        "seDate": f"{start_iso}~{end_iso}",
        "sortName": "",
        "sortType": "",
        "isHLtitle": "false",
    }
    headers = {
        **_BASE_HEADERS,
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    }
    raw, received_at = http_fn(
        HIS_ANNOUNCEMENT_URL,
        method="POST",
        headers=headers,
        body=urlencode(form_data).encode("utf-8"),
        min_interval=min_interval,
    )
    payload = decode_json(raw)
    if not isinstance(payload, dict):
        raise SourceError("SOURCE_RESPONSE", "巨潮 hisAnnouncement/query 返回体不是 JSON 对象")
    return payload, received_at


def _fetch_slice(
    *,
    start_d: date,
    end_d: date,
    plate: str,
    stock_param: str,
    category: str,
    searchkey: str,
    effective_max_pages: int,
    auto_slice: bool,
    http_fn: Callable[..., tuple[bytes, datetime]],
    min_interval: float,
    symbol_for_gap: str | None,
) -> tuple[list[NewsItem], list[Gap], list[str], datetime | None]:
    start_iso = start_d.isoformat()
    end_iso = end_d.isoformat()
    slice_label = f"plate={plate or 'all'} seDate={start_iso}~{end_iso}"

    payload1, recv1 = _post_his_announcement(
        page_num=1,
        start_iso=start_iso,
        end_iso=end_iso,
        plate=plate,
        stock_param=stock_param,
        category=category,
        searchkey=searchkey,
        http_fn=http_fn,
        min_interval=min_interval,
    )
    total_ann = payload1.get("totalAnnouncement")
    total_count = int(total_ann) if isinstance(total_ann, int) and not isinstance(total_ann, bool) else 0

    # 超出 3000 硬上限时自动按 plate 或日期区间递归切片，避免 100 页静默截断
    if auto_slice and total_count > HARD_TOTAL_LIMIT:
        if not stock_param and not plate:
            all_items: list[NewsItem] = []
            all_gaps: list[Gap] = []
            all_notes: list[str] = [f"切片拆分({slice_label}): totalAnnouncement={total_count} > {HARD_TOTAL_LIMIT}，按 plate(sh/sz/bj) 自动拆分"]
            latest_recv: datetime | None = recv1
            seen_global: set[str] = set()
            for sub_plate in VALID_PLATES:
                sub_items, sub_gaps, sub_notes, sub_recv = _fetch_slice(
                    start_d=start_d,
                    end_d=end_d,
                    plate=sub_plate,
                    stock_param=stock_param,
                    category=category,
                    searchkey=searchkey,
                    effective_max_pages=effective_max_pages,
                    auto_slice=True,
                    http_fn=http_fn,
                    min_interval=min_interval,
                    symbol_for_gap=symbol_for_gap,
                )
                for it in sub_items:
                    if it.upstream_id not in seen_global:
                        seen_global.add(it.upstream_id)
                        all_items.append(it)
                all_gaps.extend(sub_gaps)
                all_notes.extend(sub_notes)
                if sub_recv is not None and (latest_recv is None or sub_recv > latest_recv):
                    latest_recv = sub_recv
            return all_items, all_gaps, all_notes, latest_recv

        if start_d < end_d:
            span = (end_d - start_d).days
            mid_d = start_d + timedelta(days=span // 2)
            all_items = []
            all_gaps = []
            all_notes = [
                f"日期二分({slice_label}): totalAnnouncement={total_count} > {HARD_TOTAL_LIMIT}，"
                f"拆分为 {start_iso}~{mid_d.isoformat()} 与 {(mid_d + timedelta(days=1)).isoformat()}~{end_iso}"
            ]
            latest_recv = recv1
            seen_global = set()
            for sub_start, sub_end in ((start_d, mid_d), (mid_d + timedelta(days=1), end_d)):
                sub_items, sub_gaps, sub_notes, sub_recv = _fetch_slice(
                    start_d=sub_start,
                    end_d=sub_end,
                    plate=plate,
                    stock_param=stock_param,
                    category=category,
                    searchkey=searchkey,
                    effective_max_pages=effective_max_pages,
                    auto_slice=True,
                    http_fn=http_fn,
                    min_interval=min_interval,
                    symbol_for_gap=symbol_for_gap,
                )
                for it in sub_items:
                    if it.upstream_id not in seen_global:
                        seen_global.add(it.upstream_id)
                        all_items.append(it)
                all_gaps.extend(sub_gaps)
                all_notes.extend(sub_notes)
                if sub_recv is not None and (latest_recv is None or sub_recv > latest_recv):
                    latest_recv = sub_recv
            return all_items, all_gaps, all_notes, latest_recv

    # 单切片分页抓取（严格 pageNum <= min(max_pages, 100) 且按 announcementId 判重止停）
    items: list[NewsItem] = []
    gaps: list[Gap] = []
    notes: list[str] = []
    seen_ids: set[str] = set()
    latest_recv = recv1
    truncated_recorded = False

    if total_count > HARD_TOTAL_LIMIT:
        gaps.append(
            Gap(
                code="POSSIBLY_TRUNCATED",
                message=(
                    f"巨潮单切片（{slice_label}）totalAnnouncement={total_count} 超出接口 3000 条硬上限，"
                    f"已限制最多抓取 {effective_max_pages} 页并标注可能截断"
                ),
                source=SOURCE_NAME,
                symbol=symbol_for_gap,
            )
        )
        truncated_recorded = True

    def _consume_page(payload: dict[str, Any], recv_dt: datetime, page_num: int) -> tuple[int, int, bool]:
        raw_list = payload.get("announcements")
        if raw_list is None:
            return 0, 0, False
        if not isinstance(raw_list, list):
            raise SourceError("SOURCE_RESPONSE", f"巨潮第 {page_num} 页 announcements 字段非列表")
        new_count = 0
        for row in raw_list:
            if not isinstance(row, dict):
                continue
            item = _parse_announcement_row(row, recv_dt)
            if item is None:
                continue
            if item.upstream_id in seen_ids:
                continue
            seen_ids.add(item.upstream_id)
            items.append(item)
            new_count += 1
        has_more = bool(payload.get("hasMore"))
        return len(raw_list), new_count, has_more

    row_count, new_count, has_more = _consume_page(payload1, recv1, 1)
    if row_count == 0 or not has_more or row_count < PAGE_SIZE:
        return items, gaps, notes, latest_recv

    for page_num in range(2, effective_max_pages + 1):
        payload_n, recv_n = _post_his_announcement(
            page_num=page_num,
            start_iso=start_iso,
            end_iso=end_iso,
            plate=plate,
            stock_param=stock_param,
            category=category,
            searchkey=searchkey,
            http_fn=http_fn,
            min_interval=min_interval,
        )
        latest_recv = recv_n
        row_count, new_count, has_more = _consume_page(payload_n, recv_n, page_num)
        if row_count == 0:
            break
        if new_count == 0:
            notes.append(
                f"巨潮分页第 {page_num} 页未返回任何新增 announcementId（疑似上游静默回卷第 1 页），已立即止停"
            )
            if total_count > len(seen_ids) and not truncated_recorded:
                gaps.append(
                    Gap(
                        code="POSSIBLY_TRUNCATED",
                        message=(
                            f"巨潮分页第 {page_num} 页触发重复回卷止停（已采 {len(seen_ids)} / 声明 {total_count} 条）"
                        ),
                        source=SOURCE_NAME,
                        symbol=symbol_for_gap,
                    )
                )
                truncated_recorded = True
            break
        if not has_more or row_count < PAGE_SIZE:
            break
    else:
        # 已触达 effective_max_pages 仍存在剩余页
        if (has_more or (total_count > len(seen_ids))) and not truncated_recorded:
            gaps.append(
                Gap(
                    code="POSSIBLY_TRUNCATED",
                    message=(
                        f"巨潮切片（{slice_label}）已达页数上限 {effective_max_pages} 页"
                        f"（已采 {len(seen_ids)} / 声明 {total_count} 条），结果可能截断"
                    ),
                    source=SOURCE_NAME,
                    symbol=symbol_for_gap,
                )
            )

    return items, gaps, notes, latest_recv


def fetch_cninfo_announcements(
    settings: Settings | None = None,
    *,
    symbol: str | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    plate: str | None = None,
    category: str = "",
    searchkey: str = "",
    max_pages: int = MAX_PAGES,
    auto_slice: bool = True,
    stock_map: dict[str, dict[str, Any]] | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    min_interval: float = MIN_INTERVAL_SEC,
) -> NewsFetchResult:
    """采集巨潮资讯网公开公告元数据与规范 PDF 链接（免 Key，纯标准库）。"""
    requested_at = now_shanghai()
    http_fn = http or fetch

    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
        return NewsFetchResult(
            source=SOURCE_NAME,
            endpoint=HIS_ANNOUNCEMENT_URL,
            requested_at=requested_at,
            gaps=[Gap(code="INVALID_REQUEST", message=f"max_pages 必须为正整数: {max_pages!r}", source=SOURCE_NAME)],
        )
    effective_max_pages = min(max_pages, MAX_PAGES)

    today_d = requested_at.date()
    try:
        end_d = parse_iso_date_strict(end_date, "end_date") if end_date is not None else today_d
        start_d = (
            parse_iso_date_strict(start_date, "start_date")
            if start_date is not None
            else (end_d - timedelta(days=2))
        )
    except ValueError as exc:
        return NewsFetchResult(
            source=SOURCE_NAME,
            endpoint=HIS_ANNOUNCEMENT_URL,
            requested_at=requested_at,
            gaps=[Gap(code="INVALID_REQUEST", message=str(exc), source=SOURCE_NAME)],
        )

    if start_d > end_d:
        return NewsFetchResult(
            source=SOURCE_NAME,
            endpoint=HIS_ANNOUNCEMENT_URL,
            requested_at=requested_at,
            gaps=[
                Gap(
                    code="INVALID_REQUEST",
                    message=f"start_date({start_d.isoformat()}) 不能晚于 end_date({end_d.isoformat()})",
                    source=SOURCE_NAME,
                )
            ],
        )

    clean_plate = (plate or "").strip().lower()
    if clean_plate and clean_plate not in VALID_PLATES:
        return NewsFetchResult(
            source=SOURCE_NAME,
            endpoint=HIS_ANNOUNCEMENT_URL,
            requested_at=requested_at,
            gaps=[
                Gap(
                    code="INVALID_REQUEST",
                    message=f"plate 仅支持 sh/sz/bj 或空值，收到: {plate!r}",
                    source=SOURCE_NAME,
                )
            ],
        )

    norm_symbol: str | None = None
    stock_param = ""
    if symbol is not None and str(symbol).strip():
        try:
            norm_symbol = normalize_symbol(str(symbol))
            code, org_id, _ = resolve_cninfo_org_id(
                norm_symbol,
                settings,
                http=http_fn,
                stock_map=stock_map,
                min_interval=min_interval,
            )
            stock_param = f"{code},{org_id}"
        except (ValueError, SourceError) as exc:
            err_code = exc.code if isinstance(exc, SourceError) else "INVALID_REQUEST"
            return NewsFetchResult(
                source=SOURCE_NAME,
                endpoint=HIS_ANNOUNCEMENT_URL,
                requested_at=requested_at,
                gaps=[Gap(code=err_code, message=str(exc), source=SOURCE_NAME, symbol=norm_symbol)],
            )

    try:
        items, gaps, notes, recv_dt = _fetch_slice(
            start_d=start_d,
            end_d=end_d,
            plate=clean_plate,
            stock_param=stock_param,
            category=category.strip(),
            searchkey=searchkey.strip(),
            effective_max_pages=effective_max_pages,
            auto_slice=auto_slice,
            http_fn=http_fn,
            min_interval=max(0.0, float(min_interval)),
            symbol_for_gap=norm_symbol,
        )
    except SourceError as exc:
        return NewsFetchResult(
            source=SOURCE_NAME,
            endpoint=HIS_ANNOUNCEMENT_URL,
            requested_at=requested_at,
            gaps=[Gap(code=exc.code, message=exc.message, source=SOURCE_NAME, symbol=norm_symbol)],
        )

    return NewsFetchResult(
        source=SOURCE_NAME,
        endpoint=HIS_ANNOUNCEMENT_URL,
        requested_at=requested_at,
        received_at=recv_dt,
        items=items,
        gaps=gaps,
        notes=notes,
    )
