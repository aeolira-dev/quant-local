"""新闻/公告二级去重、噪音过滤、规则情绪打分（含反义反转词护栏）与 TextEvidence 生成（纯标准库）。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Callable, Iterable, Sequence

from core.market import normalize_symbol
from core.models import Gap, TextEvidence
from news.models import NewsItem, SentimentBrief, normalize_title_key, strip_html

# 跨源二级去重优先级（官方公告 > 个股新闻 > 专题 > 快讯 > 长文）
_SOURCE_PRIORITY: dict[str, int] = {
    "cninfo": 50,
    "fuyao_stock": 40,
    "fuyao_topic": 35,
    "fuyao_flash": 30,
    "tushare_major": 20,
    "fuyao_article": 15,
}

# 噪音过滤正则：互动易/e互动问答、融资融券常规播报、股吧人气播报
_NOISE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("互动易问答", re.compile(r"互动易|上证e互动|深交所互动|在互动平台(?:表示|回复|称)|答投资者问|投资者提问")),
    ("融资融券播报", re.compile(r"融资融券信息显示|融资净买入|获融资买入|融资买入\d|融资余额(?:增加|减少|报)|融券余额|两融余额|融资偿还")),
    ("股吧社区噪音", re.compile(r"股吧热帖|人气榜第\d|东方财富股吧|淘股吧热议")),
)


@dataclass(frozen=True)
class _ReversalRule:
    label: str
    pattern: re.Pattern[str]
    weight: float
    suppress_terms: tuple[str, ...]
    skip_suppress_if: re.Pattern[str] | None = None


# 正面反义反转护栏：必须在负面词扫描前先匹配、消解匹配片段并按语境抑制对应负面词误报
_POSITIVE_REVERSAL_RULES: tuple[_ReversalRule, ...] = (
    _ReversalRule(
        label="不减持/终止减持",
        pattern=re.compile(
            r"(?:承诺|决定|自愿|计划)?(?:不|不再|放弃|终止|提前终止|取消|未实施|停止)(?:实施|通过集中竞价|通过大宗交易)?(?:股份)?减持"
        ),
        weight=1.6,
        suppress_terms=("减持", "清仓式减持"),
    ),
    _ReversalRule(
        label="解除质押/已解押",
        pattern=re.compile(
            r"(?:部分|全部|办理|完成|已)?(?:解除(?:部分|全部|股份|股权)?质押|解押)|(?:股份|股权)质押(?:已)?解除"
        ),
        weight=1.4,
        suppress_terms=("质押", "高比例质押"),
        skip_suppress_if=re.compile(r"(?:再|新增|继续|补充|办理新)质押"),
    ),
    _ReversalRule(
        label="免于/不予处罚",
        pattern=re.compile(r"(?:免于|不予|撤销|解除|终止)(?:行政)?处罚"),
        weight=1.5,
        suppress_terms=("行政处罚", "处罚"),
    ),
    _ReversalRule(
        label="撤销风险警示",
        pattern=re.compile(r"(?:申请|获准|完成|同意)?(?:撤销|解除)(?:退市|其他)?风险警示|摘帽"),
        weight=1.8,
        suppress_terms=("风险警示", "退市风险", "实施ST"),
    ),
    _ReversalRule(
        label="胜诉/撤诉/和解",
        pattern=re.compile(r"(?:一审|二审|终审|重审)?胜诉|原告撤诉|(?:收到|获准)?撤诉裁定|撤销诉讼|不再起诉|和解结案"),
        weight=1.5,
        suppress_terms=("诉讼", "仲裁"),
    ),
    _ReversalRule(
        label="终止调查/未发现违规",
        pattern=re.compile(r"(?:终止|解除|撤销)(?:立案)?调查|未发现违法违规"),
        weight=1.5,
        suppress_terms=("立案调查", "违规"),
    ),
    _ReversalRule(
        label="扭亏为盈/亏损收窄",
        pattern=re.compile(r"扭亏为盈|实现扭亏|摆脱亏损|亏损(?:大幅)?收窄|大幅减亏"),
        weight=1.4,
        suppress_terms=("亏损", "首亏", "续亏", "预亏"),
    ),
    _ReversalRule(
        label="解除司法冻结",
        pattern=re.compile(r"(?:解除|撤销)(?:部分|全部)?(?:司法|轮候)?冻结"),
        weight=1.3,
        suppress_terms=("司法冻结", "冻结"),
    ),
    _ReversalRule(
        label="否定违约/违规/退市风险",
        pattern=re.compile(r"(?:未|不|无)(?:构成|存在|发生)(?:重大)?(?:违约|违规|行政处罚|退市风险|资金占用)"),
        weight=1.2,
        suppress_terms=("违约", "违规", "行政处罚", "退市风险", "资金占用"),
    ),
)

# 负面反义反转护栏：正向词被取消/终止/不及预期 -> 负面
_NEGATIVE_REVERSAL_RULES: tuple[_ReversalRule, ...] = (
    _ReversalRule(
        label="取消/终止利好计划",
        pattern=re.compile(r"(?:取消|终止|放弃|撤回)(?:实施)?(?:回购|增持|分红|派息|重大资产重组|定增|收购)"),
        weight=-1.6,
        suppress_terms=("回购", "增持", "分红", "重组", "收购"),
    ),
    _ReversalRule(
        label="不及预期/未获通过",
        pattern=re.compile(r"(?:不及|低于)预期|未能中标|未获(?:证监会|交易所|审核)?通过|被否决|终止上市"),
        weight=-1.6,
        suppress_terms=("超预期", "中标", "获批"),
    ),
)

_POSITIVE_TERMS: tuple[tuple[str, float], ...] = (
    ("业绩预增", 1.5),
    ("大幅增长", 1.3),
    ("超预期", 1.4),
    ("净利润同比增", 1.3),
    ("净利预增", 1.4),
    ("增持", 1.2),
    ("回购", 1.2),
    ("中标", 1.1),
    ("签订重大合同", 1.3),
    ("战略合作", 0.9),
    ("获批", 1.2),
    ("获得批文", 1.2),
    ("订单饱满", 1.0),
    ("新签订单", 1.0),
    ("分红", 0.8),
    ("产品涨价", 1.0),
    ("景气度提升", 0.9),
    ("涨停", 0.8),
    ("突破", 0.7),
    ("高增长", 1.1),
)

_NEGATIVE_TERMS: tuple[tuple[str, float], ...] = (
    ("清仓式减持", -1.8),
    ("减持", -1.2),
    ("高比例质押", -1.5),
    ("质押", -0.8),
    ("立案调查", -1.8),
    ("行政处罚", -1.7),
    ("处罚", -1.2),
    ("警示函", -1.2),
    ("监管函", -1.0),
    ("退市风险", -2.0),
    ("风险警示", -1.7),
    ("实施ST", -1.8),
    ("业绩预亏", -1.6),
    ("业绩预减", -1.3),
    ("首亏", -1.6),
    ("续亏", -1.5),
    ("下修业绩", -1.5),
    ("大幅下滑", -1.3),
    ("净利润下降", -1.2),
    ("亏损", -1.1),
    ("债务逾期", -1.6),
    ("违约", -1.5),
    ("司法冻结", -1.4),
    ("冻结", -1.0),
    ("违规担保", -1.7),
    ("资金占用", -1.7),
    ("商誉减值", -1.3),
    ("诉讼", -1.0),
    ("仲裁", -0.9),
    ("停产", -1.3),
    ("违规", -1.2),
)


def is_noise_item(item: NewsItem) -> tuple[bool, str | None]:
    """判断条目是否属于互动易/融资融券/股吧等应过滤噪音。"""
    combined = f"{item.title} {item.summary}"
    for label, pattern in _NOISE_PATTERNS:
        if pattern.search(combined):
            return True, label
    return False, None


def filter_noise_items(items: Iterable[NewsItem]) -> tuple[list[NewsItem], int]:
    """过滤噪音条目，返回 `(保留列表, 过滤计数)`。"""
    kept: list[NewsItem] = []
    dropped = 0
    for item in items:
        noisy, _ = is_noise_item(item)
        if noisy:
            dropped += 1
        else:
            kept.append(item)
    return kept, dropped


def _item_richness(item: NewsItem) -> tuple[int, int, int, int, int]:
    return (
        _SOURCE_PRIORITY.get(item.source, 10),
        1 if item.time_precision == "exact" else 0,
        1 if item.pdf_url else 0,
        len(item.symbols),
        len(item.summary) + len(item.content or ""),
    )


def deduplicate_items(items: Iterable[NewsItem]) -> tuple[list[NewsItem], int]:
    """二级去重：
    1. 一级按 `(source, upstream_id)` 幂等去重；
    2. 二级跨源按规范化标题键 `title_key` 去重，保留信息更丰富/优先级更高的来源条目。
    """
    primary_map: dict[tuple[str, str], NewsItem] = {}
    dropped = 0
    for item in items:
        key = (item.source, item.upstream_id)
        if key in primary_map:
            dropped += 1
            if _item_richness(item) > _item_richness(primary_map[key]):
                primary_map[key] = item
        else:
            primary_map[key] = item

    title_map: dict[str, NewsItem] = {}
    ordered_keys: list[str] = []
    for item in primary_map.values():
        tkey = item.title_key or normalize_title_key(item.title)
        if not tkey:
            unique_fallback = f"__raw__{item.source}__{item.upstream_id}"
            title_map[unique_fallback] = item
            ordered_keys.append(unique_fallback)
            continue
        if tkey in title_map:
            dropped += 1
            if _item_richness(item) > _item_richness(title_map[tkey]):
                title_map[tkey] = item
        else:
            title_map[tkey] = item
            ordered_keys.append(tkey)

    return [title_map[k] for k in ordered_keys], dropped


def _score_text_segment(
    text: str,
    *,
    multiplier: float,
    suppressed_neg: set[str],
    suppressed_pos: set[str],
    reasons: list[str],
) -> float:
    if not text.strip():
        return 0.0
    working = text
    score = 0.0

    # 第 1 步：正面反义反转正则（先消解再扫负面词，防止不减持/解除质押/胜诉被误标负面）
    for rule in _POSITIVE_REVERSAL_RULES:
        matches = list(rule.pattern.finditer(working))
        if matches:
            score += rule.weight * multiplier
            reasons.append(f"反义反转保护(+): 命中「{matches[0].group(0)}」({rule.label})")
            if rule.skip_suppress_if is None or not rule.skip_suppress_if.search(text):
                suppressed_neg.update(rule.suppress_terms)
            working = rule.pattern.sub(" ", working)

    # 第 2 步：负面反义反转正则
    for rule in _NEGATIVE_REVERSAL_RULES:
        matches = list(rule.pattern.finditer(working))
        if matches:
            score += rule.weight * multiplier
            reasons.append(f"反义反转预警(-): 命中「{matches[0].group(0)}」({rule.label})")
            suppressed_pos.update(rule.suppress_terms)
            working = rule.pattern.sub(" ", working)

    # 第 3 步：常规正向词扫描
    for term, weight in _POSITIVE_TERMS:
        if term in suppressed_pos:
            continue
        if term in working:
            score += weight * multiplier
            reasons.append(f"正向词(+): 「{term}」")
            working = working.replace(term, " ")

    # 第 4 步：常规负向词扫描
    for term, weight in _NEGATIVE_TERMS:
        if term in suppressed_neg:
            continue
        if term in working:
            score += weight * multiplier
            reasons.append(f"负向词(-): 「{term}」")
            working = working.replace(term, " ")

    return score


def score_item_sentiment(item: NewsItem) -> NewsItem:
    """使用纯规则（含反义反转词护栏）为单条新闻/公告打分并返回更新后的 NewsItem。"""
    title_text = strip_html(item.title)
    summary_text = strip_html(item.summary)
    if summary_text == title_text:
        summary_text = ""

    if not title_text and not summary_text:
        return replace(
            item,
            sentiment="unknown",
            sentiment_score=None,
            sentiment_reasons=("缺少可分析文本，标记 unknown",),
        )

    suppressed_neg: set[str] = set()
    suppressed_pos: set[str] = set()
    reasons: list[str] = []

    title_score = _score_text_segment(
        title_text,
        multiplier=1.5,
        suppressed_neg=suppressed_neg,
        suppressed_pos=suppressed_pos,
        reasons=reasons,
    )
    summary_score = _score_text_segment(
        summary_text,
        multiplier=0.8,
        suppressed_neg=suppressed_neg,
        suppressed_pos=suppressed_pos,
        reasons=reasons,
    )
    total_score = round(title_score + summary_score, 3)

    if total_score >= 0.5:
        sentiment = "positive"
    elif total_score <= -0.5:
        sentiment = "negative"
    else:
        sentiment = "neutral"
        if not reasons:
            reasons.append("未命中显著正负情绪词，判定中性")

    dedup_reasons = tuple(dict.fromkeys(reasons))
    return replace(
        item,
        sentiment=sentiment,
        sentiment_score=total_score,
        sentiment_reasons=dedup_reasons,
    )


def score_items(items: Iterable[NewsItem]) -> list[NewsItem]:
    """批量规则打分。"""
    return [score_item_sentiment(item) for item in items]


def _build_bounded_quote(item: NewsItem, max_quote_chars: int) -> str:
    base = strip_html(item.summary or item.title) or item.title
    ref_url = item.pdf_url or item.url
    if ref_url:
        suffix = f" [来源: {ref_url}]"
        avail = max(20, max_quote_chars - len(suffix))
        snippet = base[:avail].rstrip()
        if len(base) > avail:
            snippet = snippet.rstrip("…") + "…"
        quote = f"{snippet}{suffix}"
    else:
        quote = base[:max_quote_chars]
    return quote[:max_quote_chars].strip() or item.title[:max_quote_chars]


def _cap_evidences(
    evidences: Sequence[TextEvidence],
    *,
    max_items: int,
    max_total_chars: int,
) -> list[TextEvidence]:
    capped: list[TextEvidence] = []
    used_chars = 0
    for ev in evidences:
        if len(capped) >= max_items:
            break
        ev_chars = len(ev.topic) + len(ev.summary) + len(ev.quote) + len(ev.source)
        if capped and used_chars + ev_chars > max_total_chars:
            break
        capped.append(ev)
        used_chars += ev_chars
    return capped


def items_to_text_evidences(
    items: Sequence[NewsItem],
    *,
    max_items: int = 20,
    max_total_chars: int = 6000,
    max_quote_chars: int = 280,
    default_symbol: str | None = None,
    llm_extractor: Callable[..., list[TextEvidence]] | None = None,
    query: str = "",
) -> list[TextEvidence]:
    """将标准化新闻/公告转为 core.models.TextEvidence 列表，强制条数与总字符上限；支持可选 llm_extractor 回调。"""
    norm_default_sym = normalize_symbol(default_symbol) if default_symbol else None

    if llm_extractor is not None:
        bounded_payload = [
            {
                "source": item.source,
                "upstream_id": item.upstream_id,
                "category": item.category,
                "title": item.title[:160],
                "summary": (item.summary or item.title)[:320],
                "url": item.pdf_url or item.url,
                "symbols": list(item.symbols),
                "published_at": item.published_at.isoformat() if item.published_at else None,
                "received_at": item.received_at.isoformat(),
                "time_precision": item.time_precision,
            }
            for item in items[: max(1, max_items)]
        ]
        extracted = llm_extractor(query or "新闻公告情绪证据提取", bounded_payload, symbol=norm_default_sym)
        if not isinstance(extracted, list) or not all(isinstance(ev, TextEvidence) for ev in extracted):
            raise TypeError("llm_extractor 必须返回 list[TextEvidence]")
        return _cap_evidences(extracted, max_items=max_items, max_total_chars=max_total_chars)

    evidences: list[TextEvidence] = []
    used_chars = 0
    for item in items:
        if len(evidences) >= max_items:
            break
        scored = item if item.sentiment != "unknown" or item.sentiment_score is not None else score_item_sentiment(item)
        sym = norm_default_sym or (scored.symbols[0] if scored.symbols else None)
        reason_note = f"（{'; '.join(scored.sentiment_reasons[:2])}）" if scored.sentiment_reasons else ""
        summary_text = f"{scored.title}{reason_note}"[:240]
        quote_text = _build_bounded_quote(scored, max_quote_chars=max_quote_chars)
        source_label = f"{scored.source}:{scored.publisher}" if scored.publisher else scored.source
        topic = scored.tags[0] if scored.tags else scored.category

        ev = TextEvidence(
            topic=topic,
            summary=summary_text,
            sentiment=scored.sentiment,
            source=source_label,
            quote=quote_text,
            published_at=scored.published_at,
            received_at=scored.received_at,
            symbol=sym,
        )
        ev_chars = len(ev.topic) + len(ev.summary) + len(ev.quote) + len(ev.source)
        if evidences and used_chars + ev_chars > max_total_chars:
            break
        evidences.append(ev)
        used_chars += ev_chars
    return evidences


def build_sentiment_brief(
    items: Sequence[NewsItem],
    *,
    as_of_date: str | None = None,
    symbol: str | None = None,
    gaps: Sequence[Gap] = (),
    drop_noise: bool = True,
    deduplicate: bool = True,
    max_evidence_items: int = 20,
    max_evidence_chars: int = 6000,
    llm_extractor: Callable[..., list[TextEvidence]] | None = None,
    query: str = "",
) -> tuple[SentimentBrief, list[NewsItem]]:
    """执行降噪、二级去重、规则打分，输出市场/个股 SentimentBrief 与标准 TextEvidence。"""
    norm_sym = normalize_symbol(symbol) if symbol else None
    working = list(items)
    filtered_noise_count = 0
    dedup_dropped_count = 0

    if drop_noise:
        working, filtered_noise_count = filter_noise_items(working)
    if deduplicate:
        working, dedup_dropped_count = deduplicate_items(working)

    scored = score_items(working)
    # 按发布时间（缺失落末尾）与情绪强度降序排重点条目
    scored.sort(
        key=lambda it: (
            it.published_at.isoformat() if it.published_at else "",
            abs(it.sentiment_score or 0.0),
            it.upstream_id,
        ),
        reverse=True,
    )

    pos = sum(1 for it in scored if it.sentiment == "positive")
    neg = sum(1 for it in scored if it.sentiment == "negative")
    neu = sum(1 for it in scored if it.sentiment == "neutral")
    unk = sum(1 for it in scored if it.sentiment == "unknown")

    numeric_scores = [it.sentiment_score for it in scored if it.sentiment_score is not None]
    if numeric_scores:
        net_score: float | None = round(sum(numeric_scores) / len(numeric_scores), 3)
        if net_score >= 0.35:
            overall = "positive"
        elif net_score <= -0.35:
            overall = "negative"
        else:
            overall = "neutral"
    else:
        net_score = None
        overall = "unknown"

    highlights = tuple(
        {
            "source": it.source,
            "category": it.category,
            "title": it.title,
            "sentiment": it.sentiment,
            "sentiment_score": it.sentiment_score,
            "reasons": list(it.sentiment_reasons[:2]),
            "symbols": list(it.symbols),
            "published_at": it.published_at.isoformat() if it.published_at else None,
            "time_precision": it.time_precision,
            "url": it.pdf_url or it.url,
        }
        for it in scored[: min(10, len(scored))]
    )

    evidences = tuple(
        items_to_text_evidences(
            scored,
            max_items=max_evidence_items,
            max_total_chars=max_evidence_chars,
            default_symbol=norm_sym,
            llm_extractor=llm_extractor,
            query=query,
        )
    )

    brief = SentimentBrief(
        as_of_date=as_of_date,
        symbol=norm_sym,
        total_count=len(scored),
        filtered_noise_count=filtered_noise_count,
        dedup_dropped_count=dedup_dropped_count,
        positive_count=pos,
        negative_count=neg,
        neutral_count=neu,
        unknown_count=unk,
        net_score=net_score,
        overall_sentiment=overall,
        highlights=highlights,
        evidences=evidences,
        gaps=tuple(gaps),
    )
    return brief, scored
