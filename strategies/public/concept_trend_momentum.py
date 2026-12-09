"""公开两段式策略：主线概念强势趋势（盘后主线概念+动量资金共振，次日14:48尾盘复核不追高）。"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from core.market import now_shanghai
from core.models import (
    CandidateItem,
    CheckEvidence,
    ExitAdvice,
    PlanResult,
    PositionInput,
    RejectedSummary,
)
from strategies.public._concept_common import (
    DEFAULT_EXCLUDE_CONCEPT_KEYWORDS,
    RankedConcept,
    close_dt,
    extract_board_codes_from_candidate,
    is_st_name,
    rank_mainline_concepts,
)
from strategies.runner import StrategyContext

META = {
    "id": "concept_trend_momentum",
    "name": "主线概念强势趋势（两段式）",
    "version": "1.0.0",
    "visibility": "public",
    "category": "趋势动量",
    "schedule": {
        "draft": "post_close",
        "confirm": "pre_close_1450",
    },
    "factors": (
        "ret_5d",
        "ret_20d",
        "amount_mean_20d",
        "ma10_bias",
        "ma20_bias",
        "volume_ratio_5d",
        "moneyflow_net_inflow_rate",
    ),
    "datasets": (
        "stock_list",
        "concept_list",
        "board_index_bars",
        "concept_members",
        "limit_pool",
        "daily_bars",
        "stock_moneyflow",
        "realtime_quote",
        "board_index_snapshot",
    ),
    "dataset_fields": {
        "realtime_quote": ("last", "prev_close", "limit_up", "limit_down", "open", "high", "low"),
    },
    "uses_ai_evidence": False,
    "params": {
        "concept_lookback_days": 5,
        "top_concepts": 5,
        "min_concept_rel_ret_5d": 1.0,
        "min_concept_ret_5d": -6.0,
        "min_concept_ret_1d": 0.0,
        "min_concept_limit_up_count": 1,
        "exclude_st": True,
        "exclude_bj": True,
        "min_price": 5.0,
        "min_amount_mean_20d": 200_000_000.0,
        "min_ret_20d": 5.0,
        "max_ret_20d": 45.0,
        "min_ret_5d": 2.0,
        "max_ret_5d": 22.0,
        "min_ma20_bias": 0.0,
        "max_ma20_bias": 15.0,
        "min_ma10_bias": -1.0,
        "max_ma10_bias": 10.0,
        "min_volume_ratio_5d": 1.0,
        "min_net_inflow_rate": 1.0,
        "max_positions": 4,
        "single_weight_pct": 20.0,
        "min_confirm_gain_pct": -3.0,
        "max_confirm_gain_pct": 4.0,
        "max_intraday_pullback_pct": 4.5,
        "min_concept_intraday_pct": -2.5,
        "require_board_snapshot": False,
        "stop_loss_pct": -6.0,
        "take_profit_pct": 20.0,
        "trailing_activate_pct": 10.0,
        "trailing_drawdown_pct": 6.0,
        "ma10_break_tolerance_pct": 1.5,
    },
    "description": (
        "T日盘后基于同花顺概念指数5日趋势与涨停聚类筛选主线概念，并在主线成分股内精选"
        "高流动性、中短期动量共振、均线结构健康且东财主力资金净流入标的；"
        "T+1日14:48尾盘复核不追高、防冲高回落与主线破位；持仓采用硬止损、移动止盈与10日均线破位退出。"
    ),
}


def _eval_trend_candidate(
    ctx: StrategyContext,
    sym: str,
    matched_concepts: list[RankedConcept],
    params: dict[str, Any],
    *,
    stock_src: str | None,
    bar_src: str | None,
    concept_src: str | None,
    as_of_dt: datetime,
) -> tuple[str | None, float | None, float | None, list[CheckEvidence]]:
    checks: list[CheckEvidence] = []
    name = ctx.stock_name(sym)
    best_concept = matched_concepts[0]
    concept_label = "、".join(f"{c.board_code} {c.board_name}({c.ret_5d:+.2f}%)" for c in matched_concepts[:2])

    # 1. 风险警示过滤
    if params["exclude_st"]:
        if name is None:
            checks.append(
                CheckEvidence(
                    name="风险警示过滤",
                    status="missing",
                    actual=None,
                    threshold="非 ST / 退市整理股",
                    unit="",
                    reason="缺少股票名称，无法确认是否 ST 或退市风险股",
                    source=stock_src,
                    as_of=as_of_dt,
                )
            )
        elif is_st_name(name):
            checks.append(
                CheckEvidence(
                    name="风险警示过滤",
                    status="failed",
                    actual=name,
                    threshold="非 ST / 退市整理股",
                    unit="",
                    reason=f"名称含风险或退市标识（{name}）",
                    source=stock_src,
                    as_of=as_of_dt,
                )
            )
        else:
            checks.append(
                CheckEvidence(
                    name="风险警示过滤",
                    status="passed",
                    actual=name,
                    threshold="非 ST / 退市整理股",
                    unit="",
                    reason=f"非 ST / 退市警示股（{name}）",
                    source=stock_src,
                    as_of=as_of_dt,
                )
            )

    # 2. 北交所过滤
    if params["exclude_bj"]:
        is_bj = sym.endswith(".BJ")
        checks.append(
            CheckEvidence(
                name="板块过滤",
                status="failed" if is_bj else "passed",
                actual=sym[-2:],
                threshold="非 BJ",
                unit="",
                reason="参数 exclude_bj=True，排除北交所标的" if is_bj else "沪深 A 股标的",
                source=stock_src,
                as_of=as_of_dt,
            )
        )

    # 3. 主线概念归属
    checks.append(
        CheckEvidence(
            name="主线概念归属",
            status="passed",
            actual=concept_label,
            threshold=f"属于 Top {params['top_concepts']} 主线概念",
            unit="",
            reason=(
                f"归属主线概念 {concept_label}（主概念近{params['concept_lookback_days']}日"
                f" {best_concept.ret_5d:+.2f}%，当日 {best_concept.ret_1d:+.2f}%，涨停 {best_concept.limit_up_count} 只）"
            ),
            source=concept_src,
            as_of=as_of_dt,
        )
    )

    # 4. 最低股价
    latest = ctx.latest_bar(sym)
    close_px: float | None = None
    if latest is None or str(latest.get("trade_date")) != ctx.as_of_date or latest.get("close") is None:
        checks.append(
            CheckEvidence(
                name="最低股价",
                status="missing",
                actual=None,
                threshold=f">= {params['min_price']}",
                unit="CNY/share",
                reason=f"截止日 {ctx.as_of_date} 缺少有效收盘价（可能停牌）",
                source=bar_src,
                as_of=as_of_dt,
            )
        )
    else:
        close_px = float(latest["close"])
        min_px = float(params["min_price"])
        ok_px = close_px >= min_px
        checks.append(
            CheckEvidence(
                name="最低股价",
                status="passed" if ok_px else "failed",
                actual=round(close_px, 4),
                threshold=f">= {min_px}",
                unit="CNY/share",
                reason=f"收盘价 {close_px:.2f} 元 {'达到' if ok_px else '低于'} {min_px:.2f} 元门槛",
                source=bar_src,
                as_of=as_of_dt,
            )
        )

    # 5. 流动性（20日均成交额）
    fv_amt = ctx.factor("amount_mean_20d", sym)
    min_amt = float(params["min_amount_mean_20d"])
    if fv_amt is None or fv_amt.value is None:
        checks.append(
            CheckEvidence(
                name="20日均成交额",
                status="missing",
                actual=None,
                threshold=f">= {min_amt:.0f}",
                unit="CNY",
                reason=fv_amt.missing_reason if fv_amt and fv_amt.missing_reason else "缺少 20 日均成交额因子",
                source=fv_amt.source if fv_amt else bar_src,
                as_of=fv_amt.as_of if fv_amt else as_of_dt,
            )
        )
    else:
        ok_amt = fv_amt.value >= min_amt
        checks.append(
            CheckEvidence(
                name="20日均成交额",
                status="passed" if ok_amt else "failed",
                actual=round(fv_amt.value, 2),
                threshold=f">= {min_amt:.0f}",
                unit="CNY",
                reason=f"20日均成交额 {fv_amt.value / 1e8:.2f} 亿元 {'达到' if ok_amt else '低于'} {min_amt / 1e8:.2f} 亿元门槛",
                source=fv_amt.source,
                as_of=fv_amt.as_of,
            )
        )

    # 6. 20日与5日动量共振
    fv_r20 = ctx.factor("ret_20d", sym)
    lo20, hi20 = float(params["min_ret_20d"]), float(params["max_ret_20d"])
    if fv_r20 is None or fv_r20.value is None:
        checks.append(
            CheckEvidence(
                name="20日复权动量",
                status="missing",
                actual=None,
                threshold=f"[{lo20}, {hi20}]",
                unit="%",
                reason=fv_r20.missing_reason if fv_r20 and fv_r20.missing_reason else "缺少 20 日复权收益率因子",
                source=fv_r20.source if fv_r20 else bar_src,
                as_of=fv_r20.as_of if fv_r20 else as_of_dt,
            )
        )
    else:
        ok_r20 = lo20 <= fv_r20.value <= hi20
        checks.append(
            CheckEvidence(
                name="20日复权动量",
                status="passed" if ok_r20 else "failed",
                actual=round(fv_r20.value, 4),
                threshold=f"[{lo20}, {hi20}]",
                unit="%",
                reason=f"20日复权涨幅 {fv_r20.value:+.2f}% {'位于' if ok_r20 else '超出'} [{lo20}%, {hi20}%]",
                source=fv_r20.source,
                as_of=fv_r20.as_of,
            )
        )

    fv_r5 = ctx.factor("ret_5d", sym)
    lo5, hi5 = float(params["min_ret_5d"]), float(params["max_ret_5d"])
    if fv_r5 is None or fv_r5.value is None:
        checks.append(
            CheckEvidence(
                name="5日短期动量",
                status="missing",
                actual=None,
                threshold=f"[{lo5}, {hi5}]",
                unit="%",
                reason=fv_r5.missing_reason if fv_r5 and fv_r5.missing_reason else "缺少 5 日复权收益率因子",
                source=fv_r5.source if fv_r5 else bar_src,
                as_of=fv_r5.as_of if fv_r5 else as_of_dt,
            )
        )
    else:
        ok_r5 = lo5 <= fv_r5.value <= hi5
        checks.append(
            CheckEvidence(
                name="5日短期动量",
                status="passed" if ok_r5 else "failed",
                actual=round(fv_r5.value, 4),
                threshold=f"[{lo5}, {hi5}]",
                unit="%",
                reason=f"5日复权涨幅 {fv_r5.value:+.2f}% {'位于' if ok_r5 else '超出'} [{lo5}%, {hi5}%]",
                source=fv_r5.source,
                as_of=fv_r5.as_of,
            )
        )

    # 7. 均线结构（20日与10日乖离率）
    fv_b20 = ctx.factor("ma20_bias", sym)
    lo_b20, hi_b20 = float(params["min_ma20_bias"]), float(params["max_ma20_bias"])
    if fv_b20 is None or fv_b20.value is None:
        checks.append(
            CheckEvidence(
                name="20日均线乖离",
                status="missing",
                actual=None,
                threshold=f"[{lo_b20}, {hi_b20}]",
                unit="%",
                reason=fv_b20.missing_reason if fv_b20 and fv_b20.missing_reason else "缺少 20 日均线乖离率因子",
                source=fv_b20.source if fv_b20 else bar_src,
                as_of=fv_b20.as_of if fv_b20 else as_of_dt,
            )
        )
    else:
        ok_b20 = lo_b20 <= fv_b20.value <= hi_b20
        checks.append(
            CheckEvidence(
                name="20日均线乖离",
                status="passed" if ok_b20 else "failed",
                actual=round(fv_b20.value, 4),
                threshold=f"[{lo_b20}, {hi_b20}]",
                unit="%",
                reason=f"20日均线乖离 {fv_b20.value:+.2f}% {'位于' if ok_b20 else '超出'} [{lo_b20}%, {hi_b20}%]",
                source=fv_b20.source,
                as_of=fv_b20.as_of,
            )
        )

    fv_b10 = ctx.factor("ma10_bias", sym)
    lo_b10, hi_b10 = float(params["min_ma10_bias"]), float(params["max_ma10_bias"])
    if fv_b10 is None or fv_b10.value is None:
        checks.append(
            CheckEvidence(
                name="10日均线乖离",
                status="missing",
                actual=None,
                threshold=f"[{lo_b10}, {hi_b10}]",
                unit="%",
                reason=fv_b10.missing_reason if fv_b10 and fv_b10.missing_reason else "缺少 10 日均线乖离率因子",
                source=fv_b10.source if fv_b10 else bar_src,
                as_of=fv_b10.as_of if fv_b10 else as_of_dt,
            )
        )
    else:
        ok_b10 = lo_b10 <= fv_b10.value <= hi_b10
        checks.append(
            CheckEvidence(
                name="10日均线乖离",
                status="passed" if ok_b10 else "failed",
                actual=round(fv_b10.value, 4),
                threshold=f"[{lo_b10}, {hi_b10}]",
                unit="%",
                reason=f"10日均线乖离 {fv_b10.value:+.2f}% {'位于' if ok_b10 else '超出'} [{lo_b10}%, {hi_b10}%]",
                source=fv_b10.source,
                as_of=fv_b10.as_of,
            )
        )

    # 8. 量能与主力资金共振
    fv_vr = ctx.factor("volume_ratio_5d", sym)
    min_vr = float(params["min_volume_ratio_5d"])
    if fv_vr is None or fv_vr.value is None:
        checks.append(
            CheckEvidence(
                name="5日量比共振",
                status="missing",
                actual=None,
                threshold=f">= {min_vr}",
                unit="ratio",
                reason=fv_vr.missing_reason if fv_vr and fv_vr.missing_reason else "缺少 5 日量比因子",
                source=fv_vr.source if fv_vr else bar_src,
                as_of=fv_vr.as_of if fv_vr else as_of_dt,
            )
        )
    else:
        ok_vr = fv_vr.value >= min_vr
        checks.append(
            CheckEvidence(
                name="5日量比共振",
                status="passed" if ok_vr else "failed",
                actual=round(fv_vr.value, 4),
                threshold=f">= {min_vr}",
                unit="ratio",
                reason=f"5日量比 {fv_vr.value:.2f} {'达到' if ok_vr else '低于'} {min_vr:.2f} 门槛",
                source=fv_vr.source,
                as_of=fv_vr.as_of,
            )
        )

    fv_mf = ctx.factor("moneyflow_net_inflow_rate", sym)
    min_mf = float(params["min_net_inflow_rate"])
    if fv_mf is None or fv_mf.value is None:
        checks.append(
            CheckEvidence(
                name="主力资金共振",
                status="missing",
                actual=None,
                threshold=f">= {min_mf}% 且净流入 > 0",
                unit="%",
                reason=fv_mf.missing_reason if fv_mf and fv_mf.missing_reason else "缺少东财盘后主力资金流数据",
                source=fv_mf.source if fv_mf else None,
                as_of=fv_mf.as_of if fv_mf else as_of_dt,
            )
        )
    else:
        net_cny = float(fv_mf.details.get("net_inflow_cny") or 0.0)
        ok_mf = fv_mf.value >= min_mf and net_cny > 0
        checks.append(
            CheckEvidence(
                name="主力资金共振",
                status="passed" if ok_mf else "failed",
                actual=round(fv_mf.value, 4),
                threshold=f">= {min_mf}% 且净流入 > 0",
                unit="%",
                reason=(
                    f"主力资金净流入占比 {fv_mf.value:+.2f}%（净额 {net_cny / 1e4:+.1f} 万元），"
                    f"{'满足' if ok_mf else '未达'}共振门槛"
                ),
                source=fv_mf.source,
                as_of=fv_mf.as_of,
            )
        )

    score: float | None = None
    if (
        all(c.status == "passed" for c in checks)
        and fv_r5 is not None and fv_r5.value is not None
        and fv_r20 is not None and fv_r20.value is not None
        and fv_b10 is not None and fv_b10.value is not None
        and fv_mf is not None and fv_mf.value is not None
    ):
        score = round(
            0.40 * best_concept.score
            + 0.35 * fv_r5.value
            + 0.25 * fv_r20.value
            + 1.50 * fv_mf.value
            - 0.50 * max(0.0, fv_b10.value - 5.0),
            6,
        )

    return name, close_px, score, checks


def screen_post_close(ctx: StrategyContext, params: dict[str, Any]) -> PlanResult:
    """T日盘后初选：识别近N日主线概念并在成分股内精选动量与资金共振标的。"""
    stock_ds = ctx.dataset_result("stock_list")
    bar_ds = ctx.dataset_result("daily_bars")
    concept_ds = ctx.dataset_result("concept_list")
    stock_src = stock_ds.source if stock_ds else None
    bar_src = bar_ds.source if bar_ds else None
    concept_src = concept_ds.source if concept_ds else None
    as_of_dt = close_dt(ctx.as_of_date)

    ret_map = ctx.factor_map("ret_20d")
    universe = list(ret_map.keys()) if ret_map else [str(r["symbol"]) for r in ctx.stock_list() if r.get("symbol")]

    top_concepts, _, concept_notes = rank_mainline_concepts(
        ctx,
        lookback_days=int(params["concept_lookback_days"]),
        min_rel_ret_5d=float(params["min_concept_rel_ret_5d"]),
        min_ret_5d=float(params["min_concept_ret_5d"]),
        min_ret_1d=float(params["min_concept_ret_1d"]),
        min_limit_up_count=int(params["min_concept_limit_up_count"]),
        top_n=int(params["top_concepts"]),
        exclude_keywords=DEFAULT_EXCLUDE_CONCEPT_KEYWORDS,
    )

    rejected_buckets: dict[str, list[str]] = defaultdict(list)
    if not top_concepts:
        if not ctx.concept_list() or not ctx.all_board_bars():
            reason = "证据不足（缺少概念目录或板块指数日线）"
        else:
            reason = "当日无满足门槛的主线概念"
        rejected_buckets[reason].extend(universe)
        return PlanResult(
            strategy_id=ctx.strategy_id,
            strategy_name=META["name"],
            strategy_version=ctx.strategy_version,
            strategy_sha256=ctx.strategy_sha256,
            stage="draft",
            as_of_date=ctx.as_of_date,
            generated_at=now_shanghai(),
            params=dict(params),
            universe_count=len(universe),
            candidates=[],
            rejected_summary=[
                RejectedSummary(reason=reason, count=len(universe), sample_symbols=tuple(universe[:5]))
            ],
            data_sources=ctx.data_sources(),
            gaps=ctx.all_gaps(),
            notes=concept_notes,
            ai_calls=ctx.ai_calls,
        )

    # 仅对 Top 主线概念拉取成分股（少量请求，零全市场扫接口）
    sym_to_concepts: dict[str, list[RankedConcept]] = defaultdict(list)
    for concept in top_concepts:
        members = ctx.fetch_concept_members(board_code=concept.board_code)
        for mr in members:
            sym = str(mr.get("symbol") or "").strip()
            if sym and concept not in sym_to_concepts[sym]:
                sym_to_concepts[sym].append(concept)

    qualified: list[tuple[float, str, str | None, float, list[RankedConcept], tuple[CheckEvidence, ...]]] = []
    for sym in universe:
        matched = sym_to_concepts.get(sym)
        if not matched:
            rejected_buckets["非当前主线概念成分股"].append(sym)
            continue
        name, close_px, score, checks = _eval_trend_candidate(
            ctx,
            sym,
            matched,
            params,
            stock_src=stock_src,
            bar_src=bar_src,
            concept_src=concept_src,
            as_of_dt=as_of_dt,
        )
        if any(c.status == "missing" for c in checks):
            rejected_buckets["证据不足（缺数或停牌）"].append(sym)
            continue
        failed = [c for c in checks if c.status == "failed"]
        if failed:
            rejected_buckets[f"未通过:{failed[0].name}"].append(sym)
            continue
        assert score is not None and close_px is not None
        qualified.append((score, sym, name, close_px, matched, tuple(checks)))

    qualified.sort(key=lambda item: (-item[0], item[1]))
    limit = max(0, int(params["max_positions"]))
    kept = qualified[:limit]
    for _, sym, _, _, _, _ in qualified[limit:]:
        rejected_buckets["超出初选名额上限"].append(sym)

    candidates: list[CandidateItem] = []
    max_gain_pct = float(params["max_confirm_gain_pct"])
    weight_pct = float(params["single_weight_pct"])
    exit_rules = (
        f"硬止损：浮亏达到 {params['stop_loss_pct']}% 止损退出",
        f"移动止盈：盈利超 +{params['trailing_activate_pct']}% 后自高点回撤达 {params['trailing_drawdown_pct']}% 锁盈退出",
        f"目标止盈：盈利达到 +{params['take_profit_pct']}% 止盈退出",
        f"趋势破位：跌破 10 日复权均线超 {params['ma10_break_tolerance_pct']}% 退出",
    )

    for score, sym, name, close_px, matched, checks in kept:
        max_entry = round(close_px * (1.0 + max_gain_pct / 100.0), 2)
        fv_r5 = ctx.factor("ret_5d", sym)
        fv_r20 = ctx.factor("ret_20d", sym)
        fv_mf = ctx.factor("moneyflow_net_inflow_rate", sym)
        primary_c = matched[0]
        summary = (
            f"主线【{primary_c.board_name}】(5日{primary_c.ret_5d:+.1f}%)｜"
            f"5日{fv_r5.value:+.1f}% / 20日{fv_r20.value:+.1f}%｜"
            f"主力净占比{fv_mf.value:+.2f}%｜得分{score:.2f}"
        )
        candidates.append(
            CandidateItem(
                symbol=sym,
                name=name,
                action="consider",
                score=score,
                summary=summary,
                checks=checks,
                entry_condition=f"T+1 14:48 尾盘涨幅不超 +{max_gain_pct:.1f}%（<= {max_entry:.2f} 元）、未涨停且未冲高大幅回落可介入",
                max_entry_price=max_entry,
                target_weight_pct=weight_pct,
                exit_rules=exit_rules,
                reference_price=close_px,
            )
        )

    rejected_summary = [
        RejectedSummary(reason=reason, count=len(syms), sample_symbols=tuple(syms[:5]))
        for reason, syms in sorted(rejected_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]

    return PlanResult(
        strategy_id=ctx.strategy_id,
        strategy_name=META["name"],
        strategy_version=ctx.strategy_version,
        strategy_sha256=ctx.strategy_sha256,
        stage="draft",
        as_of_date=ctx.as_of_date,
        generated_at=now_shanghai(),
        params=dict(params),
        universe_count=len(universe),
        candidates=candidates,
        rejected_summary=rejected_summary,
        data_sources=ctx.data_sources(),
        gaps=ctx.all_gaps(),
        notes=concept_notes + ["盘后初选完成；次日 14:48 尾盘将结合实时行情与主线板块走势复核不追高。"],
        ai_calls=ctx.ai_calls,
    )


def confirm_before_trade(
    ctx: StrategyContext,
    draft_plan: PlanResult,
    params: dict[str, Any],
) -> PlanResult:
    """T+1 14:48 尾盘复核：验证不追高、未封板、防冲高回落与主线概念日内健康度。"""
    qt_ds = ctx.dataset_result("realtime_quote")
    qt_src = qt_ds.source if qt_ds else None
    qt_as_of = qt_ds.as_of if qt_ds else None

    min_gain = float(params["min_confirm_gain_pct"])
    max_gain = float(params["max_confirm_gain_pct"])
    max_pullback = float(params["max_intraday_pullback_pct"])
    min_concept_pct = float(params["min_concept_intraday_pct"])
    require_board_snap = bool(params["require_board_snapshot"])

    active_cands = [c for c in draft_plan.candidates if c.action in ("consider", "watch")]
    all_board_codes: list[str] = []
    cand_boards: dict[str, list[str]] = {}
    for cand in active_cands:
        codes = extract_board_codes_from_candidate(cand)
        cand_boards[cand.symbol] = codes
        for bc in codes:
            if bc not in all_board_codes:
                all_board_codes.append(bc)

    board_snaps = ctx.fetch_board_index_snapshot(all_board_codes) if all_board_codes else {}
    board_ds = ctx.dataset_result("board_index_snapshot")
    board_src = board_ds.source if board_ds else None
    board_as_of = board_ds.as_of if board_ds else None

    notes: list[str] = [f"已对 {draft_plan.as_of_date} 冻结初选名单（共 {len(active_cands)} 只）完成 14:48 尾盘复核。"]
    if all_board_codes and not board_snaps and not require_board_snap:
        notes.append("未获取到主线板块实时指数快照，本次尾盘复核未启用板块日内跌幅过滤。")

    confirmed_items: list[CandidateItem] = []
    for cand in active_cands:
        q = ctx.quote(cand.symbol)
        checks: list[CheckEvidence] = []

        if q is None or q.get("last") is None or q.get("prev_close") is None or float(q["prev_close"]) <= 0:
            checks.append(
                CheckEvidence(
                    name="实时报价有效性",
                    status="missing",
                    actual=None,
                    threshold="有效现价与昨收",
                    unit="CNY/share",
                    reason="缺少实时最新价或昨收价，无法执行尾盘复核",
                    source=qt_src,
                    as_of=qt_as_of,
                )
            )
            confirmed_items.append(
                CandidateItem(
                    symbol=cand.symbol,
                    name=cand.name,
                    action="insufficient_evidence",
                    score=cand.score,
                    summary="证据不足：缺少尾盘实时报价，暂不交易",
                    checks=tuple(checks),
                    entry_condition=cand.entry_condition,
                    max_entry_price=cand.max_entry_price,
                    target_weight_pct=cand.target_weight_pct,
                    exit_rules=cand.exit_rules,
                    reference_price=cand.reference_price,
                )
            )
            continue

        last_px = float(q["last"])
        prev_px = float(q["prev_close"])
        name = cand.name or ctx.stock_name(cand.symbol)
        checks.append(
            CheckEvidence(
                name="实时报价有效性",
                status="passed",
                actual=round(last_px, 4),
                threshold="有效现价与昨收",
                unit="CNY/share",
                reason=f"尾盘现价 {last_px:.2f} 元，昨收 {prev_px:.2f} 元",
                source=qt_src,
                as_of=qt_as_of,
            )
        )

        # 涨跌停拦截
        limit_up = q.get("limit_up")
        limit_down = q.get("limit_down")
        if limit_up is None:
            checks.append(
                CheckEvidence(
                    name="涨跌停拦截",
                    status="missing",
                    actual=None,
                    threshold="未触及涨停/跌停",
                    unit="CNY/share",
                    reason="实时源未提供涨停价，无法确认是否封板",
                    source=qt_src,
                    as_of=qt_as_of,
                )
            )
        else:
            lu_px = float(limit_up)
            ld_px = float(limit_down) if limit_down is not None else None
            hit_up = last_px >= lu_px - 1e-4
            hit_down = ld_px is not None and last_px <= ld_px + 1e-4
            if hit_up:
                l_status, l_reason = "failed", f"现价 {last_px:.2f} 已触及涨停价 {lu_px:.2f}，封板不追买"
            elif hit_down:
                l_status, l_reason = "failed", f"现价 {last_px:.2f} 触及跌停价 {ld_px:.2f}，弱势不接飞刀"
            else:
                l_status, l_reason = "passed", f"现价 {last_px:.2f} 未触及涨停({lu_px:.2f})"
            checks.append(
                CheckEvidence(
                    name="涨跌停拦截",
                    status=l_status,
                    actual=round(last_px, 4),
                    threshold=f"< {lu_px:.2f}",
                    unit="CNY/share",
                    reason=l_reason,
                    source=qt_src,
                    as_of=qt_as_of,
                )
            )

        # 尾盘涨幅不追高区间
        gain_pct = (last_px / prev_px - 1.0) * 100.0
        if gain_pct > max_gain:
            g_status = "failed"
            g_reason = f"尾盘涨幅 +{gain_pct:.2f}% 超出不追高上限 +{max_gain:.2f}%"
        elif gain_pct < min_gain:
            g_status = "failed"
            g_reason = f"尾盘跌幅 {gain_pct:.2f}% 低于下限 {min_gain:.2f}%，趋势转弱"
        else:
            g_status = "passed"
            g_reason = f"尾盘涨跌幅 {gain_pct:+.2f}% 位于 [{min_gain}%, +{max_gain}%]"
        checks.append(
            CheckEvidence(
                name="尾盘不追高区间",
                status=g_status,
                actual=round(gain_pct, 4),
                threshold=f"[{min_gain}, {max_gain}]",
                unit="%",
                reason=g_reason,
                source=qt_src,
                as_of=qt_as_of,
            )
        )

        # 防冲高回落长上影
        high_px = q.get("high")
        if high_px is not None and float(high_px) > 0:
            pullback_pct = max(0.0, (float(high_px) - last_px) / prev_px * 100.0)
            ok_pb = pullback_pct <= max_pullback
            checks.append(
                CheckEvidence(
                    name="日内冲高回落控制",
                    status="passed" if ok_pb else "failed",
                    actual=round(pullback_pct, 4),
                    threshold=f"<= {max_pullback}",
                    unit="%",
                    reason=(
                        f"自日内高点 {float(high_px):.2f} 回落 {pullback_pct:.2f}% "
                        f"{'未超' if ok_pb else '超过'} {max_pullback:.2f}% 上限"
                    ),
                    source=qt_src,
                    as_of=qt_as_of,
                )
            )

        # 主线概念日内健康度
        c_codes = cand_boards.get(cand.symbol, [])
        c_pcts = [
            (bc, float(board_snaps[bc]["pct_change"]))
            for bc in c_codes
            if bc in board_snaps and board_snaps[bc].get("pct_change") is not None
        ]
        if c_pcts:
            best_bc, best_pct = max(c_pcts, key=lambda item: item[1])
            ok_board = best_pct >= min_concept_pct
            checks.append(
                CheckEvidence(
                    name="主线概念日内强度",
                    status="passed" if ok_board else "failed",
                    actual=round(best_pct, 4),
                    threshold=f">= {min_concept_pct}",
                    unit="%",
                    reason=(
                        f"主线板块 {best_bc} 日内 {best_pct:+.2f}% "
                        f"{'未破位' if ok_board else f'跌破 {min_concept_pct:.2f}% 退潮线'}"
                    ),
                    source=board_src,
                    as_of=board_as_of,
                )
            )
        elif require_board_snap and c_codes:
            checks.append(
                CheckEvidence(
                    name="主线概念日内强度",
                    status="missing",
                    actual=None,
                    threshold=f">= {min_concept_pct}",
                    unit="%",
                    reason="缺少主线板块实时指数快照，无法确认板块日内状态",
                    source=board_src,
                    as_of=board_as_of,
                )
            )

        if any(c.status == "missing" for c in checks):
            action = "insufficient_evidence"
            summary = f"证据不足：{next(c.reason for c in checks if c.status == 'missing')}"
        elif any(c.status == "failed" for c in checks):
            action = "skip"
            summary = f"放弃：{next(c.reason for c in checks if c.status == 'failed')}"
        else:
            action = "consider"
            summary = f"尾盘复核通过：现价 {last_px:.2f} 元（{gain_pct:+.2f}%），形态与主线均健康"

        max_entry = round(prev_px * (1.0 + max_gain / 100.0), 2)
        if limit_up is not None:
            max_entry = min(max_entry, round(float(limit_up) - 0.01, 2))

        confirmed_items.append(
            CandidateItem(
                symbol=cand.symbol,
                name=name,
                action=action,
                score=cand.score,
                summary=summary,
                checks=tuple(checks),
                entry_condition=f"尾盘不高于 {max_entry:.2f} 元且未涨停可手动介入",
                max_entry_price=max_entry,
                target_weight_pct=cand.target_weight_pct,
                exit_rules=cand.exit_rules,
                reference_price=last_px,
            )
        )

    return PlanResult(
        strategy_id=ctx.strategy_id,
        strategy_name=META["name"],
        strategy_version=ctx.strategy_version,
        strategy_sha256=ctx.strategy_sha256,
        stage="confirm",
        as_of_date=ctx.as_of_date,
        generated_at=now_shanghai(),
        params=dict(params),
        universe_count=len(confirmed_items),
        candidates=confirmed_items,
        rejected_summary=[],
        data_sources=ctx.data_sources(),
        gaps=ctx.all_gaps(),
        notes=notes,
        ai_calls=ctx.ai_calls,
        source_draft_date=draft_plan.as_of_date,
    )


def _compute_ma10_unadjusted(bars: list[dict[str, Any]], as_of_date: str) -> float | None:
    valid = [
        b for b in bars
        if b.get("trade_date") and str(b["trade_date"]) <= as_of_date
        and b.get("close") is not None and float(b["close"]) > 0
        and b.get("adj_factor") is not None and float(b["adj_factor"]) > 0
    ]
    if len(valid) < 10:
        return None
    window = valid[-10:]
    latest_adj = float(window[-1]["adj_factor"])
    ma_adj = sum(float(b["close"]) * float(b["adj_factor"]) for b in window) / 10.0
    return ma_adj / latest_adj


def check_exit(
    ctx: StrategyContext,
    positions: list[PositionInput],
    params: dict[str, Any],
) -> list[ExitAdvice]:
    """持仓退出检查：T+1保护 + 硬止损 + 移动止盈 + 绝对止盈 + 10日均线趋势破位。"""
    stop_loss = float(params["stop_loss_pct"])
    take_profit = float(params["take_profit_pct"])
    trail_act = float(params["trailing_activate_pct"])
    trail_dd = float(params["trailing_drawdown_pct"])
    ma_tol = float(params["ma10_break_tolerance_pct"])
    qt_ds = ctx.dataset_result("realtime_quote")
    bar_ds = ctx.dataset_result("daily_bars")

    advices: list[ExitAdvice] = []
    for pos in positions:
        q = ctx.quote(pos.symbol)
        bar = ctx.latest_bar(pos.symbol)
        cur_price: float | None = None
        src: str | None = None
        as_of: datetime | None = None

        if q is not None and q.get("last") is not None:
            cur_price = float(q["last"])
            src = qt_ds.source if qt_ds else None
            as_of = qt_ds.as_of if qt_ds else None
        elif bar is not None and bar.get("close") is not None:
            cur_price = float(bar["close"])
            src = bar_ds.source if bar_ds else None
            as_of = bar_ds.as_of if bar_ds else None

        if cur_price is None:
            advices.append(
                ExitAdvice(
                    symbol=pos.symbol,
                    name=pos.name,
                    action="insufficient_evidence",
                    reason="缺少实时现价与最新收盘价，无法评估趋势与退出条件",
                    current_price=None,
                    return_pct=None,
                    checks=(
                        CheckEvidence(
                            name="最新价格获取",
                            status="missing",
                            actual=None,
                            threshold="有效现价",
                            unit="CNY/share",
                            reason="实时报价与日线收盘价均缺失",
                            source=src,
                            as_of=as_of,
                        ),
                    ),
                    as_of=as_of,
                    source=src,
                )
            )
            continue

        ret_pct = round((cur_price / pos.entry_price - 1.0) * 100.0, 4)
        is_t0 = pos.entry_date == ctx.as_of_date
        peak_px = max(pos.highest_price or pos.entry_price, cur_price)
        peak_gain_pct = (peak_px / pos.entry_price - 1.0) * 100.0
        dd_from_peak_pct = (cur_price / peak_px - 1.0) * 100.0
        trail_triggered = peak_gain_pct >= trail_act and dd_from_peak_pct <= -trail_dd

        ma10_px = _compute_ma10_unadjusted(ctx.bars(pos.symbol), ctx.as_of_date)
        ma_broken = ma10_px is not None and cur_price < ma10_px * (1.0 - ma_tol / 100.0)

        checks: list[CheckEvidence] = [
            CheckEvidence(
                name="A股T+1限卖检查",
                status="failed" if is_t0 else "passed",
                actual=pos.entry_date,
                threshold=f"< {ctx.as_of_date}",
                unit="text",
                reason="当日买入受 A 股 T+1 限制，次交易日方可卖出" if is_t0 else "满足 T+1 可卖条件",
                source=src,
                as_of=as_of,
            ),
            CheckEvidence(
                name="硬止损检查",
                status="failed" if ret_pct <= stop_loss else "passed",
                actual=ret_pct,
                threshold=f"> {stop_loss}",
                unit="%",
                reason=(
                    f"当前收益 {ret_pct:+.2f}% 触及硬止损线 {stop_loss:.2f}%"
                    if ret_pct <= stop_loss
                    else f"当前收益 {ret_pct:+.2f}% 高于止损线 {stop_loss:.2f}%"
                ),
                source=src,
                as_of=as_of,
            ),
            CheckEvidence(
                name="移动止盈检查",
                status="failed" if trail_triggered else "passed",
                actual=round(dd_from_peak_pct, 4),
                threshold=f"盈利>={trail_act}%且回撤>={trail_dd}%触发",
                unit="%",
                reason=(
                    f"峰值浮盈 +{peak_gain_pct:.2f}%，当前自高点回撤 {dd_from_peak_pct:.2f}% 触发移动止盈"
                    if trail_triggered
                    else f"峰值浮盈 {peak_gain_pct:+.2f}%，自高点回撤 {dd_from_peak_pct:.2f}% 未触发移动止盈"
                ),
                source=src,
                as_of=as_of,
            ),
            CheckEvidence(
                name="目标止盈检查",
                status="failed" if ret_pct >= take_profit else "passed",
                actual=ret_pct,
                threshold=f"< {take_profit}",
                unit="%",
                reason=(
                    f"当前收益 {ret_pct:+.2f}% 达到止盈线 +{take_profit:.2f}%"
                    if ret_pct >= take_profit
                    else f"当前收益 {ret_pct:+.2f}% 未达止盈线 +{take_profit:.2f}%"
                ),
                source=src,
                as_of=as_of,
            ),
        ]
        if ma10_px is not None:
            checks.append(
                CheckEvidence(
                    name="10日均线趋势检查",
                    status="failed" if ma_broken else "passed",
                    actual=round(cur_price, 4),
                    threshold=f">= {ma10_px * (1.0 - ma_tol / 100.0):.2f}",
                    unit="CNY/share",
                    reason=(
                        f"现价 {cur_price:.2f} 跌破 10 日均线({ma10_px:.2f})超 {ma_tol:.1f}%，趋势破位"
                        if ma_broken
                        else f"现价 {cur_price:.2f} 维持在 10 日均线({ma10_px:.2f})支撑上方"
                    ),
                    source=bar_ds.source if bar_ds else src,
                    as_of=as_of,
                )
            )

        if is_t0:
            action = "hold"
            reason = f"当日买入受 A 股 T+1 限制（当前浮盈亏 {ret_pct:+.2f}%）"
        elif ret_pct <= stop_loss:
            action = "exit"
            reason = f"触发硬止损退出：当前收益 {ret_pct:+.2f}% <= {stop_loss:.2f}%"
        elif trail_triggered:
            action = "exit"
            reason = f"触发移动止盈退出：峰值 +{peak_gain_pct:.2f}% 后回撤 {dd_from_peak_pct:.2f}%"
        elif ret_pct >= take_profit:
            action = "exit"
            reason = f"触发目标止盈退出：当前收益 {ret_pct:+.2f}% >= +{take_profit:.2f}%"
        elif ma_broken:
            action = "exit"
            reason = f"触发趋势破位退出：现价 {cur_price:.2f} 跌破 10 日均线({ma10_px:.2f})"
        else:
            action = "hold"
            reason = f"趋势延续继续持有（当前收益 {ret_pct:+.2f}%）"

        advices.append(
            ExitAdvice(
                symbol=pos.symbol,
                name=pos.name,
                action=action,
                reason=reason,
                current_price=cur_price,
                return_pct=ret_pct,
                checks=tuple(checks),
                as_of=as_of,
                source=src,
            )
        )
    return advices
