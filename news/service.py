"""独立新闻/公告采集、情绪简报导出与 strategies ai_extractor 证据提供服务（纯标准库）。"""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any, Callable, Sequence

from core.config import Settings
from core.market import normalize_symbol, now_shanghai
from core.models import GAP_CODES, Gap, TextEvidence
from news.cninfo import fetch_cninfo_announcements
from news.fuyao_news import (
    fetch_fuyao_flash,
    fetch_fuyao_hot_topics,
    fetch_fuyao_stock_news,
)
from news.models import (
    NewsFetchResult,
    NewsItem,
    SentimentBrief,
    classify_time_precision,
    ensure_shanghai_dt,
    filter_items_pit,
    normalize_title_key,
    parse_iso_date_strict,
    strip_html,
)
from news.sentiment import build_sentiment_brief, items_to_text_evidences
from news.store import archive_stats, query_news_items, upsert_news_items
from news.tushare_news import fetch_tushare_major_news
from report.sanitize import build_sanitize_context, sanitize_text

_SENTIMENT_CN: dict[str, str] = {
    "positive": "偏积极",
    "negative": "偏谨慎/负面",
    "neutral": "中性",
    "unknown": "证据不足",
}


def render_news_brief(
    brief: SentimentBrief,
    items: Sequence[NewsItem] = (),
    *,
    settings: Settings | None = None,
    max_headlines: int = 8,
    sanitize: bool = True,
) -> str:
    """渲染适合对话框阅读的脱敏中文市场/个股情绪简报。"""
    scope = f"标的 {brief.symbol}" if brief.symbol else "市场综合"
    date_part = f"｜截至 {brief.as_of_date}" if brief.as_of_date else ""
    overall_cn = _SENTIMENT_CN.get(brief.overall_sentiment, brief.overall_sentiment)
    score_str = f"{brief.net_score:+.3f}" if brief.net_score is not None else "—"

    lines: list[str] = [
        f"【新闻与公告情绪简报】{scope}{date_part}",
        f"- 总体情绪：{overall_cn}（规则均分 {score_str}）｜有效条目 {brief.total_count} 条"
        f"（正 {brief.positive_count} / 负 {brief.negative_count} / 中 {brief.neutral_count} / 未知 {brief.unknown_count}）",
        f"- 清洗统计：过滤噪音 {brief.filtered_noise_count} 条｜二级去重合并 {brief.dedup_dropped_count} 条｜结构化证据 {len(brief.evidences)} 条",
    ]

    if items:
        lines.append("")
        lines.append("【重点条目】")
        for idx, it in enumerate(items[: max(1, int(max_headlines))], start=1):
            sent_cn = _SENTIMENT_CN.get(it.sentiment, it.sentiment)
            ts = (
                it.published_at.strftime("%Y-%m-%d %H:%M")
                if it.published_at and it.time_precision == "exact"
                else (it.announcement_date or "时间未知")
            )
            prec_tag = "[日]" if it.time_precision == "date_only" else "[时]"
            sym_tag = f"[{','.join(it.symbols[:2])}] " if it.symbols else ""
            reason = f" — {it.sentiment_reasons[0]}" if it.sentiment_reasons else ""
            lines.append(f"{idx}. [{sent_cn}] {ts}{prec_tag} {sym_tag}{it.title} ({it.source}){reason}")
    elif not brief.total_count:
        lines.append("- 当前筛选范围内无匹配的新闻或公告归档记录。")

    if brief.gaps:
        lines.append("")
        lines.append("【采集缺口】")
        for gap in brief.gaps[:6]:
            cn = GAP_CODES.get(gap.code, gap.code)
            lines.append(f"- [{gap.code}·{cn}] {gap.message}")

    text = "\n".join(lines)
    if sanitize:
        ctx = build_sanitize_context(settings)
        return sanitize_text(text, ctx)
    return text


def collect_news(
    settings: Settings | None = None,
    *,
    sources: Sequence[str] = ("cninfo", "fuyao_flash", "fuyao_topic"),
    symbol: str | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    plate: str | None = None,
    category: str = "",
    persist: bool = True,
    drop_noise: bool = True,
    deduplicate: bool = True,
    max_evidence_items: int = 20,
    max_evidence_chars: int = 6000,
    llm_extractor: Callable[..., list[TextEvidence]] | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    min_interval: float | None = None,
) -> dict[str, Any]:
    """增量采集多源新闻/公告、执行降噪去重与规则情绪打分、可选落本地 SQLite 并输出脱敏简报。"""
    norm_sym = normalize_symbol(symbol) if symbol else None
    fetch_results: list[NewsFetchResult] = []
    all_items: list[NewsItem] = []
    all_gaps: list[Gap] = []

    for src in sources:
        src_name = str(src).strip()
        if src_name == "cninfo":
            kw: dict[str, Any] = {
                "symbol": norm_sym,
                "start_date": start_date,
                "end_date": end_date,
                "plate": plate,
                "category": category,
                "http": http,
            }
            if min_interval is not None:
                kw["min_interval"] = min_interval
            res = fetch_cninfo_announcements(settings, **kw)
        elif src_name == "fuyao_flash":
            kw = {"http": http}
            if min_interval is not None:
                kw["min_interval"] = min_interval
            res = fetch_fuyao_flash(settings, **kw)
        elif src_name == "fuyao_stock":
            if not norm_sym:
                res = NewsFetchResult(
                    source="fuyao_stock",
                    endpoint="/api/news/stock/timeline-list",
                    requested_at=now_shanghai(),
                    gaps=[Gap(code="INVALID_REQUEST", message="fuyao_stock 需要指定 symbol", source="fuyao_stock")],
                )
            else:
                kw = {"http": http}
                if min_interval is not None:
                    kw["min_interval"] = min_interval
                res = fetch_fuyao_stock_news(settings, norm_sym, **kw)
        elif src_name == "fuyao_topic":
            kw = {"http": http}
            if min_interval is not None:
                kw["min_interval"] = min_interval
            res = fetch_fuyao_hot_topics(settings, **kw)
        elif src_name == "tushare_major":
            kw = {"start_date": start_date, "end_date": end_date, "http": http}
            if min_interval is not None:
                kw["min_interval"] = min_interval
            res = fetch_tushare_major_news(settings, **kw)
        else:
            res = NewsFetchResult(
                source=src_name or "unknown",
                endpoint="",
                requested_at=now_shanghai(),
                gaps=[Gap(code="INVALID_REQUEST", message=f"未知新闻源: {src_name!r}", source=src_name or None)],
            )
        fetch_results.append(res)
        all_items.extend(res.items)
        all_gaps.extend(res.gaps)

    as_of_iso = parse_iso_date_strict(end_date, "end_date").isoformat() if end_date is not None else now_shanghai().date().isoformat()
    brief, scored_items = build_sentiment_brief(
        all_items,
        as_of_date=as_of_iso,
        symbol=norm_sym,
        gaps=all_gaps,
        drop_noise=drop_noise,
        deduplicate=deduplicate,
        max_evidence_items=max_evidence_items,
        max_evidence_chars=max_evidence_chars,
        llm_extractor=llm_extractor,
    )

    store_summary: dict[str, int] | None = None
    if persist and settings is not None:
        store_summary = upsert_news_items(settings, scored_items)

    return {
        "as_of_date": as_of_iso,
        "symbol": norm_sym,
        "sources": [r.source for r in fetch_results],
        "source_statuses": {r.source: r.status for r in fetch_results},
        "fetched_count": len(all_items),
        "stored": store_summary,
        "brief": brief.to_dict(),
        "text_summary": render_news_brief(brief, scored_items, settings=settings, sanitize=True),
        "items": [it.to_dict() for it in scored_items],
    }


def get_news_brief(
    settings: Settings,
    *,
    symbol: str | None = None,
    as_of_date: str | date | None = None,
    cutoff_time: time = time(15, 0),
    strict_prev_day: bool = False,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    sources: Sequence[str] | None = None,
    sentiment: str | None = None,
    keyword: str | None = None,
    limit: int = 30,
    max_evidence_items: int = 20,
    max_evidence_chars: int = 6000,
    llm_extractor: Callable[..., list[TextEvidence]] | None = None,
    sanitize: bool = True,
) -> dict[str, Any]:
    """从本地 SQLite 归档查询（支持严格 PIT 过滤）并生成脱敏中文简报与 TextEvidence。"""
    norm_sym = normalize_symbol(symbol) if symbol else None
    as_of_iso = parse_iso_date_strict(as_of_date, "as_of_date").isoformat() if as_of_date is not None else None

    items = query_news_items(
        settings,
        symbol=norm_sym,
        sources=sources,
        sentiment=sentiment,
        start_date=start_date,
        end_date=end_date,
        as_of_trade_date=as_of_iso,
        cutoff_time=cutoff_time,
        strict_prev_day=strict_prev_day,
        keyword=keyword,
        limit=limit,
    )
    brief, scored_items = build_sentiment_brief(
        items,
        as_of_date=as_of_iso,
        symbol=norm_sym,
        drop_noise=False,
        deduplicate=True,
        max_evidence_items=max_evidence_items,
        max_evidence_chars=max_evidence_chars,
        llm_extractor=llm_extractor,
    )
    return {
        "as_of_date": as_of_iso,
        "symbol": norm_sym,
        "archive_stats": archive_stats(settings),
        "brief": brief.to_dict(),
        "text_summary": render_news_brief(brief, scored_items, settings=settings, sanitize=sanitize),
        "items": [it.to_dict() for it in scored_items],
    }


def make_evidence_extractor(
    settings: Settings,
    *,
    as_of_date: str | date | None = None,
    cutoff_time: time = time(15, 0),
    strict_prev_day: bool = False,
    sources: Sequence[str] | None = None,
    max_items: int = 12,
    max_total_chars: int = 4000,
    llm_extractor: Callable[..., list[TextEvidence]] | None = None,
) -> Callable[[str, list[dict[str, Any]], str | None], list[TextEvidence]]:
    """构造可直接注入 `strategies` 的 `ai_extractor` 回调函数（严格遵循 PIT 与零模型成本默认规则）。"""

    def _extract(
        query: str,
        texts: list[dict[str, Any]],
        *,
        symbol: str | None = None,
    ) -> list[TextEvidence]:
        norm_sym = normalize_symbol(symbol) if symbol else None
        candidate_items: list[NewsItem] = []

        # 1. 消费策略显式传入的原始文本记录
        recv_now = now_shanghai()
        for idx, row in enumerate(texts or ()):
            if not isinstance(row, dict):
                continue
            title = strip_html(row.get("title") or row.get("summary") or row.get("text"))
            if not title:
                continue
            pub_dt = ensure_shanghai_dt(row.get("published_at"))
            recv_dt = ensure_shanghai_dt(row.get("received_at")) or recv_now
            row_sym = row.get("symbol") or norm_sym
            syms = (normalize_symbol(str(row_sym)),) if row_sym else ()
            candidate_items.append(
                NewsItem(
                    source=str(row.get("source") or "external_text"),
                    upstream_id=str(row.get("upstream_id") or f"ext_{idx}"),
                    category=str(row.get("category") or "stock_news")
                    if row.get("category") in ("announcement", "flash", "stock_news", "topic", "major_news", "article")
                    else "stock_news",
                    title=title,
                    summary=strip_html(row.get("summary") or row.get("text") or title),
                    url=row.get("url"),
                    pdf_url=row.get("pdf_url"),
                    symbols=syms,
                    published_at=pub_dt,
                    received_at=recv_dt,
                    time_precision=str(row.get("time_precision") or classify_time_precision(pub_dt)),
                    title_key=normalize_title_key(title),
                )
            )

        # 2. 补充本地 SQLite 归档中满足严格 PIT 条件的条目
        archived = query_news_items(
            settings,
            symbol=norm_sym,
            sources=sources,
            as_of_trade_date=as_of_date,
            cutoff_time=cutoff_time,
            strict_prev_day=strict_prev_day,
            limit=max(20, max_items * 2),
        )
        candidate_items.extend(archived)

        if as_of_date is not None and candidate_items:
            candidate_items = filter_items_pit(
                candidate_items,
                as_of_date,
                cutoff_time=cutoff_time,
                strict_prev_day=strict_prev_day,
            )

        if not candidate_items:
            return []

        _, scored = build_sentiment_brief(
            candidate_items,
            as_of_date=parse_iso_date_strict(as_of_date, "as_of_date").isoformat() if as_of_date else None,
            symbol=norm_sym,
            drop_noise=True,
            deduplicate=True,
            max_evidence_items=max_items,
            max_evidence_chars=max_total_chars,
        )
        return items_to_text_evidences(
            scored,
            max_items=max_items,
            max_total_chars=max_total_chars,
            default_symbol=norm_sym,
            llm_extractor=llm_extractor,
            query=query,
        )

    return _extract
