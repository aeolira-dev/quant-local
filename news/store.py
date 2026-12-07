"""新闻与公告本地 SQLite 归档存储（<private>/data/news/news_archive.sqlite，纯标准库）。"""

from __future__ import annotations

from contextlib import closing
from datetime import date, time
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Sequence

from core.config import Settings
from core.market import normalize_symbol
from core.models import TEXT_SENTIMENTS
from news.models import (
    NewsItem,
    ensure_shanghai_dt,
    filter_items_pit,
    parse_iso_date_strict,
)


def archive_db_path(settings: Settings) -> Path:
    """返回私人工作区新闻归档 SQLite 文件路径。"""
    news_dir = settings.path("data") / "news"
    news_dir.mkdir(parents=True, exist_ok=True)
    return news_dir / "news_archive.sqlite"


def _connect(settings: Settings) -> sqlite3.Connection:
    conn = sqlite3.connect(str(archive_db_path(settings)), timeout=15)
    conn.row_factory = sqlite3.Row
    with conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS news_items ("
            "source TEXT NOT NULL, "
            "upstream_id TEXT NOT NULL, "
            "category TEXT NOT NULL, "
            "title TEXT NOT NULL, "
            "title_key TEXT NOT NULL, "
            "summary TEXT NOT NULL, "
            "content TEXT, "
            "url TEXT, "
            "pdf_url TEXT, "
            "symbols_json TEXT NOT NULL, "
            "published_at TEXT, "
            "received_at TEXT NOT NULL, "
            "time_precision TEXT NOT NULL, "
            "announcement_date TEXT, "
            "publisher TEXT, "
            "tags_json TEXT NOT NULL, "
            "sentiment TEXT NOT NULL, "
            "sentiment_score REAL, "
            "sentiment_reasons_json TEXT NOT NULL, "
            "extra_json TEXT NOT NULL, "
            "PRIMARY KEY (source, upstream_id))"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS news_item_symbols ("
            "source TEXT NOT NULL, "
            "upstream_id TEXT NOT NULL, "
            "symbol TEXT NOT NULL, "
            "PRIMARY KEY (source, upstream_id, symbol))"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_items_ann_date "
            "ON news_items (announcement_date DESC, published_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_items_sentiment "
            "ON news_items (sentiment, announcement_date DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_items_title_key "
            "ON news_items (title_key)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_item_symbols_sym "
            "ON news_item_symbols (symbol)"
        )
    return conn


def _row_to_item(row: sqlite3.Row) -> NewsItem:
    return NewsItem(
        source=str(row["source"]),
        upstream_id=str(row["upstream_id"]),
        category=str(row["category"]),
        title=str(row["title"]),
        summary=str(row["summary"]),
        content=row["content"],
        url=row["url"],
        pdf_url=row["pdf_url"],
        symbols=tuple(json.loads(str(row["symbols_json"]))),
        published_at=ensure_shanghai_dt(row["published_at"]),
        received_at=ensure_shanghai_dt(row["received_at"]),  # type: ignore[arg-type]
        time_precision=str(row["time_precision"]),
        announcement_date=row["announcement_date"],
        publisher=row["publisher"],
        tags=tuple(json.loads(str(row["tags_json"]))),
        sentiment=str(row["sentiment"]),
        sentiment_score=row["sentiment_score"],
        sentiment_reasons=tuple(json.loads(str(row["sentiment_reasons_json"]))),
        title_key=str(row["title_key"]),
        extra=dict(json.loads(str(row["extra_json"]))),
    )


def upsert_news_items(settings: Settings, items: Iterable[NewsItem]) -> dict[str, int]:
    """按 `(source, upstream_id)` 幂等写入或更新新闻归档条目。"""
    item_list = list(items)
    if not item_list:
        return {"inserted": 0, "updated": 0, "total": 0}

    inserted = 0
    updated = 0
    with closing(_connect(settings)) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            for item in item_list:
                exists = conn.execute(
                    "SELECT 1 FROM news_items WHERE source = ? AND upstream_id = ?",
                    (item.source, item.upstream_id),
                ).fetchone()
                params = (
                    item.source,
                    item.upstream_id,
                    item.category,
                    item.title,
                    item.title_key,
                    item.summary,
                    item.content,
                    item.url,
                    item.pdf_url,
                    json.dumps(list(item.symbols), ensure_ascii=False),
                    item.published_at.isoformat() if item.published_at else None,
                    item.received_at.isoformat(),
                    item.time_precision,
                    item.announcement_date,
                    item.publisher,
                    json.dumps(list(item.tags), ensure_ascii=False),
                    item.sentiment,
                    item.sentiment_score,
                    json.dumps(list(item.sentiment_reasons), ensure_ascii=False),
                    json.dumps(dict(item.extra), ensure_ascii=False),
                )
                if exists is None:
                    inserted += 1
                    conn.execute(
                        "INSERT INTO news_items ("
                        "source, upstream_id, category, title, title_key, summary, content, url, pdf_url, "
                        "symbols_json, published_at, received_at, time_precision, announcement_date, publisher, "
                        "tags_json, sentiment, sentiment_score, sentiment_reasons_json, extra_json"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        params,
                    )
                else:
                    updated += 1
                    conn.execute(
                        "UPDATE news_items SET "
                        "category=?, title=?, title_key=?, summary=?, content=?, url=?, pdf_url=?, "
                        "symbols_json=?, published_at=?, received_at=?, time_precision=?, announcement_date=?, "
                        "publisher=?, tags_json=?, sentiment=?, sentiment_score=?, sentiment_reasons_json=?, extra_json=? "
                        "WHERE source=? AND upstream_id=?",
                        params[2:] + (item.source, item.upstream_id),
                    )
                conn.execute(
                    "DELETE FROM news_item_symbols WHERE source = ? AND upstream_id = ?",
                    (item.source, item.upstream_id),
                )
                for sym in item.symbols:
                    conn.execute(
                        "INSERT OR IGNORE INTO news_item_symbols (source, upstream_id, symbol) VALUES (?, ?, ?)",
                        (item.source, item.upstream_id, sym),
                    )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return {"inserted": inserted, "updated": updated, "total": len(item_list)}


def query_news_items(
    settings: Settings,
    *,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    source: str | None = None,
    sources: Sequence[str] | None = None,
    category: str | None = None,
    sentiment: str | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    as_of_trade_date: str | date | None = None,
    cutoff_time: time = time(15, 0),
    strict_prev_day: bool = False,
    keyword: str | None = None,
    limit: int = 100,
) -> list[NewsItem]:
    """按标的、日期、来源、情绪与严格 PIT 截止日查询归档新闻/公告。"""
    clauses: list[str] = []
    args: list[Any] = []
    join_sql = ""

    target_syms: list[str] = []
    if symbol is not None and str(symbol).strip():
        target_syms.append(normalize_symbol(str(symbol)))
    if symbols:
        for s in symbols:
            ns = normalize_symbol(str(s))
            if ns not in target_syms:
                target_syms.append(ns)
    if target_syms:
        join_sql = (
            "INNER JOIN news_item_symbols ns "
            "ON ns.source = n.source AND ns.upstream_id = n.upstream_id"
        )
        placeholders = ",".join("?" for _ in target_syms)
        clauses.append(f"ns.symbol IN ({placeholders})")
        args.extend(target_syms)

    target_sources: list[str] = []
    if source is not None and source.strip():
        target_sources.append(source.strip())
    if sources:
        for src in sources:
            cleaned = str(src).strip()
            if cleaned and cleaned not in target_sources:
                target_sources.append(cleaned)
    if target_sources:
        placeholders = ",".join("?" for _ in target_sources)
        clauses.append(f"n.source IN ({placeholders})")
        args.extend(target_sources)

    if category is not None and category.strip():
        clauses.append("n.category = ?")
        args.append(category.strip())

    if sentiment is not None and sentiment.strip():
        if sentiment not in TEXT_SENTIMENTS:
            raise ValueError(f"sentiment 非法: {sentiment!r}")
        clauses.append("n.sentiment = ?")
        args.append(sentiment)

    if start_date is not None:
        clauses.append("n.announcement_date >= ?")
        args.append(parse_iso_date_strict(start_date, "start_date").isoformat())

    if end_date is not None:
        clauses.append("n.announcement_date <= ?")
        args.append(parse_iso_date_strict(end_date, "end_date").isoformat())

    if as_of_trade_date is not None:
        td_iso = parse_iso_date_strict(as_of_trade_date, "as_of_trade_date").isoformat()
        clauses.append("n.announcement_date IS NOT NULL AND n.announcement_date <= ?")
        args.append(td_iso)

    if keyword is not None and keyword.strip():
        kw = f"%{keyword.strip()}%"
        clauses.append("(n.title LIKE ? OR n.summary LIKE ?)")
        args.extend([kw, kw])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(int(limit), 5000))
    # PIT 过滤可能剔除同日 date_only/盘后条目，因此 SQL 先放宽取回再严格过滤后截断
    sql_limit = min(5000, safe_limit * 4) if as_of_trade_date is not None else safe_limit

    with closing(_connect(settings)) as conn:
        rows = conn.execute(
            f"SELECT DISTINCT n.* FROM news_items n {join_sql} {where_sql} "
            f"ORDER BY COALESCE(n.published_at, n.announcement_date, '') DESC, n.received_at DESC "
            f"LIMIT ?",
            (*args, sql_limit),
        ).fetchall()

    items = [_row_to_item(row) for row in rows]
    if as_of_trade_date is not None:
        items = filter_items_pit(
            items,
            as_of_trade_date,
            cutoff_time=cutoff_time,
            strict_prev_day=strict_prev_day,
        )
    return items[:safe_limit]


def archive_stats(settings: Settings) -> dict[str, Any]:
    """统计本地新闻归档规模、来源分布、情绪分布与日期覆盖范围。"""
    with closing(_connect(settings)) as conn:
        total = int(conn.execute("SELECT COUNT(*) FROM news_items").fetchone()[0])
        by_source = {
            str(r["source"]): int(r["cnt"])
            for r in conn.execute("SELECT source, COUNT(*) AS cnt FROM news_items GROUP BY source").fetchall()
        }
        by_sentiment = {
            str(r["sentiment"]): int(r["cnt"])
            for r in conn.execute("SELECT sentiment, COUNT(*) AS cnt FROM news_items GROUP BY sentiment").fetchall()
        }
        date_row = conn.execute(
            "SELECT MIN(announcement_date) AS min_d, MAX(announcement_date) AS max_d FROM news_items"
        ).fetchone()
    return {
        "total": total,
        "by_source": by_source,
        "by_sentiment": by_sentiment,
        "min_announcement_date": date_row["min_d"] if date_row else None,
        "max_announcement_date": date_row["max_d"] if date_row else None,
    }
