"""主线概念类策略共用的概念筛选、涨停共振统计与代码解析辅助函数（纯标准库）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
import re
from statistics import median
from typing import Any, Iterable

from core.market import SHANGHAI
from core.models import CandidateItem
from strategies.runner import StrategyContext

DEFAULT_EXCLUDE_CONCEPT_KEYWORDS: tuple[str, ...] = (
    "融资融券",
    "转融券",
    "沪股通",
    "深股通",
    "标普",
    "MSCI",
    "富时",
    "证金",
    "汇金",
    "ST板块",
    "次新股",
    "同花顺",
    "高股息",
    "国企改革",
    "地方国企",
    "央企国企",
    "专精特新",
    "参股银行",
    "参股券商",
    "参股保险",
    "预增",
    "季报",
    "中报",
    "年报",
)

_BOARD_CODE_EXTRACT_RE = re.compile(r"\b[A-Z0-9]{4,12}\.(?:TI|DC|SH|SZ|BJ)\b")


@dataclass(frozen=True)
class RankedConcept:
    """盘后主线概念评分结果（含相对全概念中位数超额强弱）。"""

    board_code: str
    board_name: str
    ret_5d: float
    rel_ret_5d: float
    ret_1d: float
    rel_ret_1d: float
    up_days_5d: int
    limit_up_count: int
    score: float


def close_dt(as_of_date: str) -> datetime:
    """将交易日转为上海收盘时间 15:00。"""
    return datetime.combine(date.fromisoformat(as_of_date), time(15, 0), tzinfo=SHANGHAI)


def is_excluded_concept(name: str | None, keywords: Iterable[str]) -> bool:
    """判断板块名称是否命中非题材宽泛标签黑名单。"""
    if not name:
        return True
    upper_name = name.upper()
    for kw in keywords:
        if kw and kw.upper() in upper_name:
            return True
    return False


def is_st_name(name: str | None) -> bool:
    """判断股票简称是否含 ST 或退市警示标识。"""
    if not name:
        return False
    return "ST" in name.upper() or "退" in name


def is_10pct_mainboard(symbol: str) -> bool:
    """判断是否为 10% 涨跌幅主板（沪市 60xxxx / 深市 00xxxx）。"""
    return symbol.startswith(("60", "00")) and symbol.endswith((".SH", ".SZ"))


def extract_board_codes_from_candidate(cand: CandidateItem) -> list[str]:
    """从冻结初选候选项的 CheckEvidence 中提取所属主线板块代码（保持去重顺序）。"""
    found: list[str] = []
    for chk in cand.checks:
        texts = [str(chk.actual)] if isinstance(chk.actual, str) else []
        texts.append(chk.reason)
        for text in texts:
            for code in _BOARD_CODE_EXTRACT_RE.findall(text.upper()):
                if code not in found:
                    found.append(code)
    return found


def compute_board_metrics(
    bars: list[dict[str, Any]],
    as_of_date: str,
    lookback_days: int = 5,
) -> tuple[float | None, float | None, int]:
    """从升序板块日线计算近 N 日涨幅(%)、当日涨幅(%)与近 N 日收红天数。"""
    valid = [
        b for b in bars
        if b.get("trade_date") and str(b["trade_date"]) <= as_of_date and b.get("close") is not None and float(b["close"]) > 0
    ]
    if not valid or str(valid[-1]["trade_date"]) != as_of_date:
        return None, None, 0

    latest = valid[-1]
    c_now = float(latest["close"])
    ret_1d: float | None = None
    if latest.get("pct_change") is not None:
        ret_1d = float(latest["pct_change"])
    elif latest.get("prev_close") is not None and float(latest["prev_close"]) > 0:
        ret_1d = (c_now / float(latest["prev_close"]) - 1.0) * 100.0
    elif len(valid) >= 2:
        prev_c = float(valid[-2]["close"])
        if prev_c > 0:
            ret_1d = (c_now / prev_c - 1.0) * 100.0

    need = max(2, lookback_days + 1)
    if len(valid) < need:
        return None, ret_1d, 0

    window = valid[-need:]
    c_start = float(window[0]["close"])
    ret_nd = (c_now / c_start - 1.0) * 100.0 if c_start > 0 else None

    up_days = 0
    for idx in range(1, len(window)):
        bar = window[idx]
        pct = bar.get("pct_change")
        if pct is not None:
            if float(pct) > 0:
                up_days += 1
        else:
            prev_c = float(window[idx - 1]["close"])
            if float(bar["close"]) > prev_c:
                up_days += 1

    return ret_nd, ret_1d, up_days


def rank_mainline_concepts(
    ctx: StrategyContext,
    *,
    lookback_days: int = 5,
    min_rel_ret_5d: float = 1.0,
    min_ret_5d: float | None = None,
    min_ret_1d: float = -0.5,
    min_limit_up_count: int = 0,
    top_n: int = 5,
    exclude_keywords: Iterable[str] = DEFAULT_EXCLUDE_CONCEPT_KEYWORDS,
    limit_up_weight: float = 0.7,
    limit_up_cap: int = 10,
) -> tuple[list[RankedConcept], dict[str, list[str]], list[str]]:
    """综合近 N 日板块相对全市场概念中位数的超额强弱与当日非 ST 涨停聚类，筛选并排序主线概念。

    返回 `(ranked_concepts, stock_to_all_concepts_map, diagnostic_notes)`。
    """
    notes: list[str] = []
    concepts = ctx.concept_list()
    if not concepts:
        return [], {}, ["缺少概念板块目录（concept_list），无法识别主线概念"]

    name_by_code: dict[str, str] = {}
    for row in concepts:
        bc = str(row.get("board_code") or "").strip().upper()
        bn = str(row.get("board_name") or "").strip()
        if bc and not is_excluded_concept(bn, exclude_keywords):
            name_by_code[bc] = bn

    # 统计当日非 ST 涨停股的所属概念分布（单次批量反查，最多 100 只/批）
    lu_rows = ctx.limit_pool("limit_up")
    non_st_lu_syms: list[str] = []
    for row in lu_rows:
        sym = str(row.get("symbol") or "").strip()
        if not sym:
            continue
        if row.get("is_st") is True or is_st_name(row.get("name")):
            continue
        if sym not in non_st_lu_syms:
            non_st_lu_syms.append(sym)

    lu_count_by_board: dict[str, int] = {}
    stock_concepts: dict[str, list[str]] = {}
    if non_st_lu_syms:
        mem_rows = ctx.fetch_concept_members(symbols=non_st_lu_syms, board_type="concept")
        seen_pairs: set[tuple[str, str]] = set()
        for mr in mem_rows:
            bc = str(mr.get("board_code") or "").strip().upper()
            sym = str(mr.get("symbol") or "").strip()
            if not bc or not sym or bc not in name_by_code:
                continue
            if (bc, sym) in seen_pairs:
                continue
            seen_pairs.add((bc, sym))
            lu_count_by_board[bc] = lu_count_by_board.get(bc, 0) + 1
            stock_concepts.setdefault(sym, []).append(bc)

    all_bars = ctx.all_board_bars()
    if not all_bars:
        notes.append("缺少板块指数历史日线（board_index_bars），无法计算概念多日趋势")
        return [], stock_concepts, notes

    raw_metrics: list[tuple[str, str, float, float, int, int]] = []
    for bc, bn in name_by_code.items():
        bars = all_bars.get(bc)
        if not bars:
            continue
        ret_nd, ret_1d, up_days = compute_board_metrics(bars, ctx.as_of_date, lookback_days=lookback_days)
        if ret_nd is None or ret_1d is None:
            continue
        raw_metrics.append((bc, bn, ret_nd, ret_1d, up_days, lu_count_by_board.get(bc, 0)))

    if not raw_metrics:
        notes.append("板块指数日线未覆盖截止日完整观察窗口，无法排序主线概念")
        return [], stock_concepts, notes

    # 横截面中位数（>=2 个板块时用于去大盘 Beta；单板块测试样例保留 0 基准）
    med_5d = median(item[2] for item in raw_metrics) if len(raw_metrics) >= 2 else 0.0
    med_1d = median(item[3] for item in raw_metrics) if len(raw_metrics) >= 2 else 0.0

    ranked: list[RankedConcept] = []
    for bc, bn, ret_nd, ret_1d, up_days, lu_cnt in raw_metrics:
        rel_5d = ret_nd - med_5d
        rel_1d = ret_1d - med_1d
        if rel_5d < min_rel_ret_5d:
            continue
        if min_ret_5d is not None and ret_nd < min_ret_5d:
            continue
        if ret_1d < min_ret_1d or lu_cnt < min_limit_up_count:
            continue
        score = round(rel_5d + 1.0 * rel_1d + min(lu_cnt, limit_up_cap) * limit_up_weight, 4)
        ranked.append(
            RankedConcept(
                board_code=bc,
                board_name=bn,
                ret_5d=round(ret_nd, 4),
                rel_ret_5d=round(rel_5d, 4),
                ret_1d=round(ret_1d, 4),
                rel_ret_1d=round(rel_1d, 4),
                up_days_5d=up_days,
                limit_up_count=lu_cnt,
                score=score,
            )
        )

    ranked.sort(key=lambda item: (-item.score, -item.limit_up_count, item.board_code))
    top_concepts = ranked[: max(0, int(top_n))]
    regime_note = (
        f"概念横截面基准（{len(raw_metrics)} 个题材）："
        f"{lookback_days}日中位数 {med_5d:+.2f}%、当日中位数 {med_1d:+.2f}%"
    )
    notes.append(regime_note)
    if top_concepts:
        desc = "、".join(
            f"{c.board_name}({c.board_code}, {lookback_days}日{c.ret_5d:+.2f}%/超额{c.rel_ret_5d:+.2f}%, 当日{c.ret_1d:+.2f}%, 涨停{c.limit_up_count}只)"
            for c in top_concepts
        )
        notes.append(f"本期识别主线概念 {len(top_concepts)} 个：{desc}")
    else:
        floor_part = f"且绝对>={min_ret_5d}%" if min_ret_5d is not None else ""
        notes.append(
            f"在 {len(raw_metrics)} 个候选题材概念中，无满足 {lookback_days} 日相对超额 >= {min_rel_ret_5d}%{floor_part}、"
            f"当日 >= {min_ret_1d}% 且涨停 >= {min_limit_up_count} 只的主线概念"
        )
    return top_concepts, stock_concepts, notes
