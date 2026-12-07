"""新闻、公告与情绪分析标准化数据模型与严格 PIT 时点过滤契约（纯标准库）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time
import html
import math
import re
from typing import Any, Iterable

from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import TEXT_SENTIMENTS, Gap, TextEvidence

NEWS_SOURCES = (
    "cninfo",
    "fuyao_flash",
    "fuyao_stock",
    "fuyao_topic",
    "fuyao_article",
    "tushare_major",
)
TIME_PRECISIONS = ("exact", "date_only")
NEWS_CATEGORIES = ("announcement", "flash", "stock_news", "topic", "major_news", "article")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_WIRE_PREFIX_RE = re.compile(
    r"^(?:\s*(?:【[^】]{1,10}】|\[[^\]]{1,10}\]))+"
)
_NON_ALNUM_CJK_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")


def ensure_shanghai_dt(value: datetime | str | None) -> datetime | None:
    """将 datetime 或 ISO 字符串标准化为上海时区 datetime。"""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        dt = datetime.fromisoformat(text)
    elif isinstance(value, datetime):
        dt = value
    else:
        raise ValueError(f"时间值类型非法: {type(value).__name__}")
    return dt.astimezone(SHANGHAI) if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


def parse_iso_date_strict(value: str | date, name: str = "date") -> date:
    """解析 YYYY-MM-DD 格式日期。"""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须为 YYYY-MM-DD 日期字符串: {value!r}")
    text = value.strip()
    parsed = date.fromisoformat(text)
    if parsed.isoformat() != text:
        raise ValueError(f"{name} 格式必须为 YYYY-MM-DD: {value!r}")
    return parsed


def strip_html(text: str | None) -> str:
    """剥离 HTML 标签与实体并压缩多余空白。"""
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", no_tags).strip()


def normalize_title_key(title: str, max_len: int = 48) -> str:
    """生成跨源二级去重用的规范化标题键（去媒体前缀、去标点小写前 48 字符）。"""
    cleaned = strip_html(title)
    without_prefix = _WIRE_PREFIX_RE.sub("", cleaned)
    compact = _NON_ALNUM_CJK_RE.sub("", without_prefix).lower()
    if not compact:
        compact = _NON_ALNUM_CJK_RE.sub("", cleaned).lower()
    return compact[:max_len]


def classify_time_precision(dt: datetime | None) -> str:
    """判定发布时间精度：缺失或上海时区 00:00:00 统一标记为 date_only，其余为 exact。"""
    if dt is None:
        return "date_only"
    sh_dt = ensure_shanghai_dt(dt)
    assert sh_dt is not None
    if (
        sh_dt.hour == 0
        and sh_dt.minute == 0
        and sh_dt.second == 0
        and sh_dt.microsecond == 0
    ):
        return "date_only"
    return "exact"


def timestamp_ms_to_shanghai(ms: Any) -> datetime | None:
    """将 Unix 毫秒戳（int 或纯数字字符串）转为上海时区 datetime。"""
    if ms is None or isinstance(ms, bool):
        return None
    if isinstance(ms, str):
        text = ms.strip()
        if not text:
            return None
        try:
            num = int(text)
        except ValueError:
            try:
                num = int(float(text))
            except ValueError:
                return None
    elif isinstance(ms, (int, float)):
        if not math.isfinite(float(ms)):
            return None
        num = int(ms)
    else:
        return None
    # 10 位秒戳兼容转为毫秒
    seconds = num / 1000.0 if abs(num) >= 10**11 else float(num)
    try:
        return datetime.fromtimestamp(seconds, tz=SHANGHAI)
    except (OverflowError, OSError, ValueError):
        return None


@dataclass(frozen=True)
class NewsItem:
    """标准化新闻/公告条目（保留发布时间精度与接收时间，防未来函数）。"""

    source: str
    upstream_id: str
    category: str
    title: str
    summary: str
    received_at: datetime
    content: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    symbols: tuple[str, ...] = ()
    published_at: datetime | None = None
    time_precision: str = "exact"
    announcement_date: str | None = None
    publisher: str | None = None
    tags: tuple[str, ...] = ()
    sentiment: str = "unknown"
    sentiment_score: float | None = None
    sentiment_reasons: tuple[str, ...] = ()
    title_key: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("NewsItem.source 不能为空")
        if not isinstance(self.upstream_id, str) or not self.upstream_id.strip():
            raise ValueError("NewsItem.upstream_id 不能为空")
        if self.category not in NEWS_CATEGORIES:
            raise ValueError(f"NewsItem.category 非法: {self.category!r}")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("NewsItem.title 不能为空")
        if not isinstance(self.summary, str):
            raise ValueError("NewsItem.summary 必须为字符串")
        recv = ensure_shanghai_dt(self.received_at)
        if recv is None:
            raise ValueError("NewsItem.received_at 不能为空")
        object.__setattr__(self, "received_at", recv)

        pub = ensure_shanghai_dt(self.published_at)
        object.__setattr__(self, "published_at", pub)

        precision = self.time_precision
        if precision not in TIME_PRECISIONS:
            raise ValueError(f"NewsItem.time_precision 非法: {precision!r}")
        # 强制防未来函数：00:00:00+08:00 或无发布时间绝不允许标为 exact
        if pub is None or classify_time_precision(pub) == "date_only":
            precision = "date_only"
        object.__setattr__(self, "time_precision", precision)

        ann_date = self.announcement_date
        if ann_date is not None:
            ann_date = parse_iso_date_strict(ann_date, "announcement_date").isoformat()
        elif pub is not None:
            ann_date = pub.astimezone(SHANGHAI).date().isoformat()
        object.__setattr__(self, "announcement_date", ann_date)

        norm_syms: list[str] = []
        for raw_sym in self.symbols:
            if not raw_sym:
                continue
            sym = normalize_symbol(str(raw_sym))
            if sym not in norm_syms:
                norm_syms.append(sym)
        object.__setattr__(self, "symbols", tuple(norm_syms))

        object.__setattr__(self, "tags", tuple(str(t).strip() for t in self.tags if str(t).strip()))

        if self.sentiment not in TEXT_SENTIMENTS:
            raise ValueError(f"NewsItem.sentiment 非法: {self.sentiment!r}")
        if self.sentiment_score is not None:
            if isinstance(self.sentiment_score, bool) or not isinstance(self.sentiment_score, (int, float)):
                raise ValueError(f"NewsItem.sentiment_score 必须为有限数值或 None: {self.sentiment_score!r}")
            score_val = float(self.sentiment_score)
            if not math.isfinite(score_val):
                raise ValueError(f"NewsItem.sentiment_score 不能为 NaN/Inf: {self.sentiment_score!r}")
            object.__setattr__(self, "sentiment_score", score_val)

        object.__setattr__(
            self,
            "sentiment_reasons",
            tuple(str(r).strip() for r in self.sentiment_reasons if str(r).strip()),
        )
        tkey = self.title_key.strip() if isinstance(self.title_key, str) else ""
        if not tkey:
            tkey = normalize_title_key(self.title)
        object.__setattr__(self, "title_key", tkey)
        if not isinstance(self.extra, dict):
            raise ValueError("NewsItem.extra 必须为字典")

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "source": self.source,
            "upstream_id": self.upstream_id,
            "category": self.category,
            "title": self.title,
            "summary": self.summary,
            "content": self.content,
            "url": self.url,
            "pdf_url": self.pdf_url,
            "symbols": list(self.symbols),
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "received_at": self.received_at.isoformat(),
            "time_precision": self.time_precision,
            "announcement_date": self.announcement_date,
            "publisher": self.publisher,
            "tags": list(self.tags),
            "sentiment": self.sentiment,
            "sentiment_score": self.sentiment_score,
            "sentiment_reasons": list(self.sentiment_reasons),
            "title_key": self.title_key,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NewsItem:
        """从字典还原 NewsItem。"""
        return cls(
            source=str(data["source"]),
            upstream_id=str(data["upstream_id"]),
            category=str(data["category"]),
            title=str(data["title"]),
            summary=str(data.get("summary") or ""),
            content=data.get("content"),
            url=data.get("url"),
            pdf_url=data.get("pdf_url"),
            symbols=tuple(data.get("symbols") or ()),
            published_at=ensure_shanghai_dt(data.get("published_at")),
            received_at=ensure_shanghai_dt(data["received_at"]) or now_shanghai(),
            time_precision=str(data.get("time_precision") or "exact"),
            announcement_date=data.get("announcement_date"),
            publisher=data.get("publisher"),
            tags=tuple(data.get("tags") or ()),
            sentiment=str(data.get("sentiment") or "unknown"),
            sentiment_score=data.get("sentiment_score"),
            sentiment_reasons=tuple(data.get("sentiment_reasons") or ()),
            title_key=str(data.get("title_key") or ""),
            extra=dict(data.get("extra") or {}),
        )


def is_item_available_pit(
    item: NewsItem,
    trade_date: str | date,
    *,
    cutoff_time: time = time(15, 0),
    strict_prev_day: bool = False,
) -> bool:
    """严格 PIT 可用性判定：
    1. 无发布日期的条目一律不可证明在 trade_date 前已知，返回 False；
    2. `announcement_date < trade_date` 一律可用；
    3. `announcement_date > trade_date` 为未来信息，一律不可用；
    4. `announcement_date == trade_date` 时：
       - `time_precision == "date_only"`（含全部 `00:00:00+08:00` 公告）严格不可用，仅次交易日可用；
       - 盘后（`published_at >= 15:00`）公告严格不可用，仅次交易日可用；
       - 若 `strict_prev_day=True` 则同日全部不可用；
       - 仅当 `time_precision == "exact"` 且 `published_at < 15:00` 且 `published_at.time() <= cutoff_time` 时可用。
    """
    td = parse_iso_date_strict(trade_date, "trade_date")
    ann_d: date | None = None
    if item.announcement_date is not None:
        ann_d = parse_iso_date_strict(item.announcement_date, "announcement_date")
    elif item.published_at is not None:
        ann_d = item.published_at.astimezone(SHANGHAI).date()

    if ann_d is None:
        return False
    if ann_d < td:
        return True
    if ann_d > td:
        return False

    # ann_d == td
    if strict_prev_day:
        return False
    if item.time_precision != "exact" or item.published_at is None:
        return False

    pub_sh = item.published_at.astimezone(SHANGHAI)
    if classify_time_precision(pub_sh) != "exact":
        return False
    if pub_sh.time() >= time(15, 0):
        return False
    return pub_sh.time() <= cutoff_time


def filter_items_pit(
    items: Iterable[NewsItem],
    trade_date: str | date,
    *,
    cutoff_time: time = time(15, 0),
    strict_prev_day: bool = False,
) -> list[NewsItem]:
    """按严格 PIT 防未来函数规则过滤新闻/公告列表。"""
    return [
        item
        for item in items
        if is_item_available_pit(
            item,
            trade_date,
            cutoff_time=cutoff_time,
            strict_prev_day=strict_prev_day,
        )
    ]


@dataclass
class NewsFetchResult:
    """单次新闻/公告采集返回对象。"""

    source: str
    endpoint: str
    requested_at: datetime
    received_at: datetime | None = None
    items: list[NewsItem] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        """返回 ok / partial / error。"""
        if not self.items and self.gaps:
            return "error"
        if self.gaps:
            return "partial"
        return "ok"

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "source": self.source,
            "endpoint": self.endpoint,
            "status": self.status,
            "requested_at": self.requested_at.isoformat(),
            "received_at": self.received_at.isoformat() if self.received_at else None,
            "items": [item.to_dict() for item in self.items],
            "gaps": [
                {
                    "code": g.code,
                    "message": g.message,
                    "source": g.source,
                    "field": g.field,
                    "symbol": g.symbol,
                }
                for g in self.gaps
            ],
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NewsFetchResult:
        """从字典还原 NewsFetchResult。"""
        return cls(
            source=str(data["source"]),
            endpoint=str(data["endpoint"]),
            requested_at=ensure_shanghai_dt(data["requested_at"]) or now_shanghai(),
            received_at=ensure_shanghai_dt(data.get("received_at")),
            items=[NewsItem.from_dict(row) for row in (data.get("items") or [])],
            gaps=[Gap(**g) for g in (data.get("gaps") or [])],
            notes=[str(n) for n in (data.get("notes") or [])],
        )


@dataclass(frozen=True)
class SentimentBrief:
    """市场或个股情绪统计与结构化证据摘要。"""

    as_of_date: str | None
    symbol: str | None
    total_count: int
    filtered_noise_count: int
    dedup_dropped_count: int
    positive_count: int
    negative_count: int
    neutral_count: int
    unknown_count: int
    net_score: float | None
    overall_sentiment: str
    highlights: tuple[dict[str, Any], ...] = ()
    evidences: tuple[TextEvidence, ...] = ()
    gaps: tuple[Gap, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "as_of_date": self.as_of_date,
            "symbol": self.symbol,
            "total_count": self.total_count,
            "filtered_noise_count": self.filtered_noise_count,
            "dedup_dropped_count": self.dedup_dropped_count,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "neutral_count": self.neutral_count,
            "unknown_count": self.unknown_count,
            "net_score": self.net_score,
            "overall_sentiment": self.overall_sentiment,
            "highlights": [dict(h) for h in self.highlights],
            "evidences": [e.to_dict() for e in self.evidences],
            "gaps": [
                {
                    "code": g.code,
                    "message": g.message,
                    "source": g.source,
                    "field": g.field,
                    "symbol": g.symbol,
                }
                for g in self.gaps
            ],
        }
