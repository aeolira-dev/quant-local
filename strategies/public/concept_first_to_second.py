"""公开两段式策略：主线概念一进二打法A（盘后主线优质首板，次日09:26竞价确认高开承接未涨停，硬止损+断板退出保赔率）。"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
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
    is_10pct_mainboard,
    is_st_name,
    rank_mainline_concepts,
)
from strategies.runner import StrategyContext

META = {
    "id": "concept_first_to_second",
    "name": "主线概念一进二（09:26竞价确认）",
    "version": "1.0.0",
    "visibility": "public",
    "category": "短线事件",
    "schedule": {
        "draft": "post_close",
        "confirm": "post_auction_0926",
    },
    "factors": ("ret_5d", "amount_mean_20d", "volume_ratio_5d"),
    "datasets": (
        "stock_list",
        "concept_list",
        "board_index_bars",
        "concept_members",
        "limit_pool",
        "limit_stats",
        "daily_bars",
        "daily_metrics",
        "auction_snapshot",
        "realtime_quote",
        "board_index_snapshot",
    ),
    "dataset_fields": {
        "realtime_quote": ("last", "prev_close", "limit_up", "limit_down"),
    },
    "uses_ai_evidence": False,
    "params": {
        "concept_lookback_days": 5,
        "top_concepts": 6,
        "min_concept_rel_ret_5d": 0.0,
        "min_concept_ret_1d": 0.0,
        "min_concept_limit_up_count": 2,
        "min_market_seal_rate_pct": 45.0,
        "min_market_limit_up_count": 20,
        "exclude_st": True,
        "exclude_new": True,
        "exclude_20cm": True,
        "max_first_limit_time": "14:00",
        "max_open_times": 2,
        "min_seal_amount": 20_000_000.0,
        "min_amount_mean_20d": 80_000_000.0,
        "min_float_mv": 2_000_000_000.0,
        "max_float_mv": 50_000_000_000.0,
        "max_ret_5d": 25.0,
        "min_volume_ratio_5d": 1.0,
        "max_volume_ratio_5d": 6.0,
        "max_draft_candidates": 6,
        "max_positions": 3,
        "single_weight_pct": 15.0,
        "min_auction_gap_pct": 1.5,
        "max_auction_gap_pct": 5.5,
        "min_auction_yday_ratio_pct": 3.0,
        "min_auction_amount": 10_000_000.0,
        "max_auction_turnover_pct": 6.0,
        "max_unmatched_sell_ratio": 1.5,
        "max_entry_slip_pct": 1.0,
        "min_concept_intraday_pct": -1.5,
        "require_board_snapshot": False,
        "stop_loss_pct": -5.0,
        "take_profit_pct": 25.0,
        "board_limit_threshold_pct": 9.5,
        "board_break_exit_pct": -2.0,
        "rebound_hold_pct": 5.0,
        "trailing_drawdown_pct": 7.0,
        "max_hold_calendar_days": 5,
    },
    "description": (
        "打法A：T日盘后核验涨停封板情绪并在主线概念（涨停聚类>=2且趋势向上）内筛选优质主板首板；"
        "T+1日09:26依据扶摇集合竞价终态与涨停价确认+1.5%~+5.5%适度高开、真实量能承接且未一字涨停介入；"
        "持仓执行-5%硬止损、次日不晋级/断板果断退出与封板续持规则以保护赔率。"
    ),
}


def _time_to_minutes(text: str | None) -> int | None:
    if not text:
        return None
    parts = text.strip().split(":")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]) * 60 + int(parts[1])
    except ValueError:
        return None


def _eval_first_board(
    ctx: StrategyContext,
    sym: str,
    lp_row: dict[str, Any],
    matched_concepts: list[RankedConcept],
    stats_row: dict[str, Any] | None,
    params: dict[str, Any],
    *,
    lp_src: str | None,
    stats_src: str | None,
    bar_src: str | None,
    metrics_src: str | None,
    concept_src: str | None,
    as_of_dt: datetime,
) -> tuple[str | None, float | None, float | None, list[CheckEvidence]]:
    checks: list[CheckEvidence] = []
    name = lp_row.get("name") or ctx.stock_name(sym)

    # 1. 市场封板情绪门槛
    min_seal_rate = float(params["min_market_seal_rate_pct"])
    min_lu_cnt = int(params["min_market_limit_up_count"])
    if stats_row is None or stats_row.get("seal_rate_pct") is None or stats_row.get("limit_up_count") is None:
        checks.append(
            CheckEvidence(
                name="市场封板情绪门槛",
                status="missing",
                actual=None,
                threshold=f"封板率 >= {min_seal_rate}% 且涨停 >= {min_lu_cnt} 家",
                unit="%",
                reason="缺少当日涨停市场统计（limit_stats），无法确认接力情绪环境",
                source=stats_src,
                as_of=as_of_dt,
            )
        )
    else:
        sr = float(stats_row["seal_rate_pct"])
        lu_c = int(stats_row["limit_up_count"])
        ok_mood = sr >= min_seal_rate and lu_c >= min_lu_cnt
        checks.append(
            CheckEvidence(
                name="市场封板情绪门槛",
                status="passed" if ok_mood else "failed",
                actual=round(sr, 2),
                threshold=f"封板率 >= {min_seal_rate}% 且涨停 >= {min_lu_cnt} 家",
                unit="%",
                reason=f"当日封板率 {sr:.1f}%、涨停 {lu_c} 家，{'满足' if ok_mood else '低于'}接力情绪门槛",
                source=stats_src,
                as_of=as_of_dt,
            )
        )

    # 2. 首板身份与 ST/新股过滤
    lim_times = lp_row.get("limit_times")
    is_st = bool(lp_row.get("is_st") is True or is_st_name(name))
    is_new = bool(lp_row.get("is_new") is True)
    if lim_times is None:
        checks.append(
            CheckEvidence(
                name="首板身份确认",
                status="missing",
                actual=None,
                threshold="limit_times == 1 且非 ST/新股",
                unit="count",
                reason="涨停池缺少连板次数（limit_times），无法确认是否首板",
                source=lp_src,
                as_of=as_of_dt,
            )
        )
    else:
        lt_int = int(lim_times)
        if params["exclude_st"] and is_st:
            fb_status, fb_reason = "failed", f"风险警示股（{name}）不参与一进二"
        elif params["exclude_new"] and is_new:
            fb_status, fb_reason = "failed", "未开板新股不参与一进二"
        elif lt_int != 1:
            fb_status, fb_reason = "failed", f"当前为 {lt_int} 连板，非一进二首板标的"
        else:
            fb_status, fb_reason = "passed", "非 ST / 非未开板新股首板"
        checks.append(
            CheckEvidence(
                name="首板身份确认",
                status=fb_status,
                actual=lt_int,
                threshold="== 1 且非 ST/新股",
                unit="count",
                reason=fb_reason,
                source=lp_src,
                as_of=as_of_dt,
            )
        )

    # 3. 10% 主板限制
    if params["exclude_20cm"]:
        ok_board = is_10pct_mainboard(sym)
        checks.append(
            CheckEvidence(
                name="10%主板范围",
                status="passed" if ok_board else "failed",
                actual=sym[:2] + "." + sym[-2:],
                threshold="沪深 10% 主板（60/00）",
                unit="",
                reason="沪深 10% 涨跌幅主板首板" if ok_board else "非 10% 主板（创业板/科创板/北交所波动规则不同）",
                source=lp_src,
                as_of=as_of_dt,
            )
        )

    # 4. 主线概念共振
    if not matched_concepts:
        checks.append(
            CheckEvidence(
                name="主线概念共振",
                status="failed",
                actual="无匹配主线概念",
                threshold=f"归属 Top {params['top_concepts']} 主线概念(涨停>={params['min_concept_limit_up_count']}只)",
                unit="",
                reason="该首板未命中当日主线概念梯队，排除孤立个股板",
                source=concept_src,
                as_of=as_of_dt,
            )
        )
    else:
        best_c = matched_concepts[0]
        label = "、".join(f"{c.board_code} {c.board_name}(涨停{c.limit_up_count})" for c in matched_concepts[:2])
        checks.append(
            CheckEvidence(
                name="主线概念共振",
                status="passed",
                actual=label,
                threshold=f"归属 Top {params['top_concepts']} 主线概念(涨停>={params['min_concept_limit_up_count']}只)",
                unit="",
                reason=(
                    f"命中主线概念 {label}（主概念5日 {best_c.ret_5d:+.2f}%、当日 {best_c.ret_1d:+.2f}%）"
                ),
                source=concept_src,
                as_of=as_of_dt,
            )
        )

    # 5. 首次封板时间与炸板开板次数
    first_t = lp_row.get("first_limit_time")
    max_t = str(params["max_first_limit_time"])
    ft_min = _time_to_minutes(first_t)
    max_min = _time_to_minutes(max_t)
    if ft_min is None or max_min is None:
        checks.append(
            CheckEvidence(
                name="首次封板时间",
                status="missing",
                actual=None,
                threshold=f"<= {max_t}",
                unit="text",
                reason="涨停池缺少首次封板时间",
                source=lp_src,
                as_of=as_of_dt,
            )
        )
    else:
        ok_time = ft_min <= max_min
        checks.append(
            CheckEvidence(
                name="首次封板时间",
                status="passed" if ok_time else "failed",
                actual=str(first_t),
                threshold=f"<= {max_t}",
                unit="text",
                reason=f"首次封板 {first_t} {'早于/等于' if ok_time else '晚于'} {max_t}（排除尾盘偷袭板）",
                source=lp_src,
                as_of=as_of_dt,
            )
        )

    open_times = lp_row.get("open_times")
    max_opens = int(params["max_open_times"])
    if open_times is not None:
        ot_int = int(open_times)
        ok_open = ot_int <= max_opens
        checks.append(
            CheckEvidence(
                name="封板分歧控制",
                status="passed" if ok_open else "failed",
                actual=ot_int,
                threshold=f"<= {max_opens}",
                unit="count",
                reason=f"盘中开板 {ot_int} 次 {'未超' if ok_open else '超过'} {max_opens} 次上限",
                source=lp_src,
                as_of=as_of_dt,
            )
        )

    # 6. 收盘封单金额
    seal_amt = lp_row.get("seal_amount")
    min_seal = float(params["min_seal_amount"])
    if seal_amt is None:
        checks.append(
            CheckEvidence(
                name="收盘封单强度",
                status="missing",
                actual=None,
                threshold=f">= {min_seal:.0f}",
                unit="CNY",
                reason="涨停池缺少收盘封单金额（seal_amount）",
                source=lp_src,
                as_of=as_of_dt,
            )
        )
    else:
        seal_val = float(seal_amt)
        ok_seal = seal_val >= min_seal
        checks.append(
            CheckEvidence(
                name="收盘封单强度",
                status="passed" if ok_seal else "failed",
                actual=round(seal_val, 2),
                threshold=f">= {min_seal:.0f}",
                unit="CNY",
                reason=f"收盘封单 {seal_val / 1e7:.2f} 千万元 {'达到' if ok_seal else '低于'} {min_seal / 1e7:.2f} 千万元门槛",
                source=lp_src,
                as_of=as_of_dt,
            )
        )

    # 7. 流动性与流通市值区间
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

    dm_row = ctx.metrics(sym)
    float_mv = dm_row.get("float_mv") if dm_row else lp_row.get("float_mv")
    min_mv, max_mv = float(params["min_float_mv"]), float(params["max_float_mv"])
    if float_mv is None:
        checks.append(
            CheckEvidence(
                name="流通市值区间",
                status="missing",
                actual=None,
                threshold=f"[{min_mv / 1e8:.0f}亿, {max_mv / 1e8:.0f}亿]",
                unit="CNY",
                reason="缺少流通市值（daily_metrics/limit_pool）",
                source=metrics_src or lp_src,
                as_of=as_of_dt,
            )
        )
    else:
        mv_val = float(float_mv)
        ok_mv = min_mv <= mv_val <= max_mv
        checks.append(
            CheckEvidence(
                name="流通市值区间",
                status="passed" if ok_mv else "failed",
                actual=round(mv_val, 2),
                threshold=f"[{min_mv / 1e8:.0f}亿, {max_mv / 1e8:.0f}亿]",
                unit="CNY",
                reason=f"流通市值 {mv_val / 1e8:.1f} 亿元 {'位于' if ok_mv else '超出'} [{min_mv / 1e8:.0f}亿, {max_mv / 1e8:.0f}亿]",
                source=metrics_src or lp_src,
                as_of=as_of_dt,
            )
        )

    # 8. 低位首板（5日涨幅不过热 + 5日量比健康）
    fv_r5 = ctx.factor("ret_5d", sym)
    max_r5 = float(params["max_ret_5d"])
    if fv_r5 is None or fv_r5.value is None:
        checks.append(
            CheckEvidence(
                name="首板位置控制",
                status="missing",
                actual=None,
                threshold=f"<= {max_r5}%",
                unit="%",
                reason=fv_r5.missing_reason if fv_r5 and fv_r5.missing_reason else "缺少 5 日复权收益率因子",
                source=fv_r5.source if fv_r5 else bar_src,
                as_of=fv_r5.as_of if fv_r5 else as_of_dt,
            )
        )
    else:
        ok_r5 = fv_r5.value <= max_r5
        checks.append(
            CheckEvidence(
                name="首板位置控制",
                status="passed" if ok_r5 else "failed",
                actual=round(fv_r5.value, 4),
                threshold=f"<= {max_r5}%",
                unit="%",
                reason=f"含首板近 5 日累计涨幅 {fv_r5.value:+.2f}% {'位于' if ok_r5 else '超出'}低位上限 +{max_r5:.1f}%",
                source=fv_r5.source,
                as_of=fv_r5.as_of,
            )
        )

    fv_vr = ctx.factor("volume_ratio_5d", sym)
    lo_vr, hi_vr = float(params["min_volume_ratio_5d"]), float(params["max_volume_ratio_5d"])
    if fv_vr is None or fv_vr.value is None:
        checks.append(
            CheckEvidence(
                name="首板放量承接",
                status="missing",
                actual=None,
                threshold=f"[{lo_vr}, {hi_vr}]",
                unit="ratio",
                reason=fv_vr.missing_reason if fv_vr and fv_vr.missing_reason else "缺少 5 日量比因子",
                source=fv_vr.source if fv_vr else bar_src,
                as_of=fv_vr.as_of if fv_vr else as_of_dt,
            )
        )
    else:
        ok_vr = lo_vr <= fv_vr.value <= hi_vr
        checks.append(
            CheckEvidence(
                name="首板放量承接",
                status="passed" if ok_vr else "failed",
                actual=round(fv_vr.value, 4),
                threshold=f"[{lo_vr}, {hi_vr}]",
                unit="ratio",
                reason=f"首板 5 日量比 {fv_vr.value:.2f} {'位于' if ok_vr else '超出'} [{lo_vr}, {hi_vr}]",
                source=fv_vr.source,
                as_of=fv_vr.as_of,
            )
        )

    latest_bar = ctx.latest_bar(sym)
    close_px = (
        float(lp_row["close"])
        if lp_row.get("close") is not None
        else (float(latest_bar["close"]) if latest_bar and latest_bar.get("close") is not None else None)
    )

    score: float | None = None
    if (
        all(c.status == "passed" for c in checks)
        and matched_concepts
        and ft_min is not None
        and seal_amt is not None
        and float_mv is not None and float(float_mv) > 0
        and fv_r5 is not None and fv_r5.value is not None
    ):
        # 越早封板、封单占流通市值比越高、主线强度越高、前期涨幅越低得分越高
        time_bonus = max(0.0, (840 - ft_min) / 30.0)
        seal_ratio_pct = min(5.0, float(seal_amt) / float(float_mv) * 100.0)
        score = round(
            0.45 * matched_concepts[0].score
            + 1.2 * time_bonus
            + 3.0 * seal_ratio_pct
            - 0.25 * max(0.0, fv_r5.value - 10.0),
            6,
        )

    return name, close_px, score, checks


def screen_post_close(ctx: StrategyContext, params: dict[str, Any]) -> PlanResult:
    """T日盘后初选：在当日主线概念内筛选符合赔率与质量门槛的优质首板观察名单。"""
    lp_ds = ctx.dataset_result("limit_pool")
    stats_ds = ctx.dataset_result("limit_stats")
    bar_ds = ctx.dataset_result("daily_bars")
    dm_ds = ctx.dataset_result("daily_metrics")
    concept_ds = ctx.dataset_result("concept_list")
    lp_src = lp_ds.source if lp_ds else None
    stats_src = stats_ds.source if stats_ds else None
    bar_src = bar_ds.source if bar_ds else None
    metrics_src = dm_ds.source if dm_ds else None
    concept_src = concept_ds.source if concept_ds else None
    as_of_dt = close_dt(ctx.as_of_date)

    ret_map = ctx.factor_map("ret_5d")
    universe = list(ret_map.keys()) if ret_map else [str(r["symbol"]) for r in ctx.stock_list() if r.get("symbol")]
    lu_rows = ctx.limit_pool("limit_up")
    lu_by_sym = {str(r["symbol"]): r for r in lu_rows if r.get("symbol")}

    stats_row = ctx.limit_stats()
    notes: list[str] = []
    if stats_row is not None and stats_row.get("seal_rate_pct") is not None:
        notes.append(
            f"市场涨停情绪：封板率 {float(stats_row['seal_rate_pct']):.1f}%｜"
            f"涨停 {stats_row.get('limit_up_count')} 家 / 炸板 {stats_row.get('limit_break_count')} 家｜"
            f"二板晋级率 {stats_row.get('two_board_promo_pct')}%｜最高连板 {stats_row.get('max_board_height')} 板"
        )

    rejected_buckets: dict[str, list[str]] = defaultdict(list)
    if not lu_by_sym:
        reason = "证据不足（缺少当日涨停池数据）"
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
            notes=notes + ["未获取到当日涨停池数据，跳过一进二初选。"],
            ai_calls=ctx.ai_calls,
        )

    top_concepts, stock_concepts, concept_notes = rank_mainline_concepts(
        ctx,
        lookback_days=int(params["concept_lookback_days"]),
        min_rel_ret_5d=float(params["min_concept_rel_ret_5d"]),
        min_ret_5d=None,
        min_ret_1d=float(params["min_concept_ret_1d"]),
        min_limit_up_count=int(params["min_concept_limit_up_count"]),
        top_n=int(params["top_concepts"]),
        exclude_keywords=DEFAULT_EXCLUDE_CONCEPT_KEYWORDS,
        limit_up_weight=0.8,
        limit_up_cap=12,
    )
    notes.extend(concept_notes)
    top_map = {c.board_code: c for c in top_concepts}

    qualified: list[tuple[float, str, str | None, float, list[RankedConcept], dict[str, Any], tuple[CheckEvidence, ...]]] = []
    for sym in universe:
        lp_row = lu_by_sym.get(sym)
        if lp_row is None:
            rejected_buckets["非当日涨停股"].append(sym)
            continue
        matched = [top_map[bc] for bc in stock_concepts.get(sym, []) if bc in top_map]
        matched.sort(key=lambda item: -item.score)
        name, close_px, score, checks = _eval_first_board(
            ctx,
            sym,
            lp_row,
            matched,
            stats_row,
            params,
            lp_src=lp_src,
            stats_src=stats_src,
            bar_src=bar_src,
            metrics_src=metrics_src,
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
        if close_px is None or score is None:
            rejected_buckets["证据不足（缺数或停牌）"].append(sym)
            continue
        qualified.append((score, sym, name, close_px, matched, lp_row, tuple(checks)))

    qualified.sort(key=lambda item: (-item[0], item[1]))
    draft_cap = max(0, int(params["max_draft_candidates"]))
    kept = qualified[:draft_cap]
    for _, sym, _, _, _, _, _ in qualified[draft_cap:]:
        rejected_buckets["超出初选名额上限"].append(sym)

    min_gap = float(params["min_auction_gap_pct"])
    max_gap = float(params["max_auction_gap_pct"])
    weight_pct = float(params["single_weight_pct"])
    exit_rules = (
        f"硬止损：浮亏达到 {params['stop_loss_pct']}% 严格止损",
        f"断板/不晋级退出：次日未封涨停晋级且未强反包(+{params['rebound_hold_pct']}%)则果断退出",
        f"连板转弱退出：已晋级连板次日开盘/盘中跌破 {params['board_break_exit_pct']}% 或自高点回撤达 {params['trailing_drawdown_pct']}% 退出",
        f"涨停续持与时限：封板持仓继续持有；未封板达 +{params['take_profit_pct']}% 或持仓满 {params['max_hold_calendar_days']} 自然日退出",
    )

    candidates: list[CandidateItem] = []
    for score, sym, name, close_px, matched, lp_row, checks in kept:
        max_entry = round(close_px * (1.0 + max_gap / 100.0), 2)
        c0 = matched[0]
        ft = lp_row.get("first_limit_time") or "—"
        seal_m = float(lp_row.get("seal_amount") or 0.0) / 1e7
        reason_txt = lp_row.get("limit_reason")
        reason_part = f"｜{reason_txt[:24]}" if isinstance(reason_txt, str) and reason_txt else ""
        summary = (
            f"主线【{c0.board_name}】(涨停{c0.limit_up_count}只)｜首板 {ft} 封单 {seal_m:.2f}千万"
            f"{reason_part}｜初选得分 {score:.2f}"
        )
        candidates.append(
            CandidateItem(
                symbol=sym,
                name=name,
                action="consider",
                score=score,
                summary=summary,
                checks=checks,
                entry_condition=(
                    f"T+1 09:26 竞价高开 [{min_gap:+.1f}%, +{max_gap:.1f}%]（<= {max_entry:.2f} 元）、"
                    f"竞价额 >= {float(params['min_auction_amount']) / 1e7:.1f}千万 且未一字涨停介入"
                ),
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
        notes=notes + ["盘后首板初选完成；次日 09:26 须经集合竞价终态复核高开承接与未一字涨停后再决定介入。"],
        ai_calls=ctx.ai_calls,
    )


def confirm_before_trade(
    ctx: StrategyContext,
    draft_plan: PlanResult,
    params: dict[str, Any],
) -> PlanResult:
    """T+1 09:26 集合竞价终态复核：高开承接区间 + 量能确认 + 未一字涨停拦截。"""
    auc_ds = ctx.dataset_result("auction_snapshot")
    qt_ds = ctx.dataset_result("realtime_quote")
    auc_src = auc_ds.source if auc_ds else None
    auc_as_of = auc_ds.as_of if auc_ds else None
    qt_src = qt_ds.source if qt_ds else None
    qt_as_of = qt_ds.as_of if qt_ds else None

    min_gap = float(params["min_auction_gap_pct"])
    max_gap = float(params["max_auction_gap_pct"])
    min_yday_ratio = float(params["min_auction_yday_ratio_pct"])
    min_auc_amt = float(params["min_auction_amount"])
    max_auc_to = float(params["max_auction_turnover_pct"])
    max_sell_ratio = float(params["max_unmatched_sell_ratio"])
    max_slip = float(params["max_entry_slip_pct"])
    min_concept_pct = float(params["min_concept_intraday_pct"])
    require_board_snap = bool(params["require_board_snapshot"])
    max_pos = max(0, int(params["max_positions"]))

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

    notes: list[str] = [f"已对 {draft_plan.as_of_date} 冻结首板名单（共 {len(active_cands)} 只）完成 09:26 集合竞价复核。"]
    if all_board_codes and not board_snaps and not require_board_snap:
        notes.append("未获取到主线板块实时指数快照，本次竞价复核未启用板块竞价过滤。")

    evaluated: list[tuple[str, float, CandidateItem]] = []
    for cand in active_cands:
        auc = ctx.auction(cand.symbol)
        q = ctx.quote(cand.symbol)
        checks: list[CheckEvidence] = []
        name = cand.name or ctx.stock_name(cand.symbol)

        # 1. 集合竞价终态有效性
        data_status = str(auc.get("data_status") or "").lower() if auc else ""
        auc_px = auc.get("auction_price") if auc else None
        prev_px = auc.get("prev_close") if auc else (q.get("prev_close") if q else None)
        if auc is None or data_status == "not_ready" or auc_px is None or prev_px is None or float(prev_px) <= 0:
            reason = (
                "集合竞价数据状态为 not_ready（尚未就绪）"
                if data_status == "not_ready"
                else "缺少扶摇集合竞价快照（auction_snapshot）或有效竞价价格"
            )
            checks.append(
                CheckEvidence(
                    name="集合竞价有效性",
                    status="missing",
                    actual=data_status or None,
                    threshold="就绪且含有效竞价价/昨收",
                    unit="CNY/share",
                    reason=reason,
                    source=auc_src,
                    as_of=auc_as_of,
                )
            )
            evaluated.append(
                (
                    "insufficient_evidence",
                    cand.score or 0.0,
                    CandidateItem(
                        symbol=cand.symbol,
                        name=name,
                        action="insufficient_evidence",
                        score=cand.score,
                        summary=f"证据不足：{reason}",
                        checks=tuple(checks),
                        entry_condition=cand.entry_condition,
                        max_entry_price=cand.max_entry_price,
                        target_weight_pct=cand.target_weight_pct,
                        exit_rules=cand.exit_rules,
                        reference_price=cand.reference_price,
                    ),
                )
            )
            continue

        ap = float(auc_px)
        pc = float(prev_px)
        auc_pct = float(auc["auction_pct"]) if auc.get("auction_pct") is not None else (ap / pc - 1.0) * 100.0
        checks.append(
            CheckEvidence(
                name="集合竞价有效性",
                status="passed",
                actual=round(ap, 4),
                threshold="就绪且含有效竞价价/昨收",
                unit="CNY/share",
                reason=f"竞价价 {ap:.2f} 元（{auc_pct:+.2f}%），昨收 {pc:.2f} 元，状态 {auc.get('data_status') or 'ready'}",
                source=auc_src,
                as_of=auc_as_of,
            )
        )

        # 2. 未一字涨停拦截
        limit_up = q.get("limit_up") if q else None
        if limit_up is None:
            checks.append(
                CheckEvidence(
                    name="未一字涨停拦截",
                    status="missing",
                    actual=None,
                    threshold="竞价价 < 涨停价",
                    unit="CNY/share",
                    reason="实时报价缺少涨停价（limit_up），无法确认是否一字涨停",
                    source=qt_src,
                    as_of=qt_as_of,
                )
            )
        else:
            lu_px = float(limit_up)
            hit_lu = ap >= lu_px - 1e-4
            checks.append(
                CheckEvidence(
                    name="未一字涨停拦截",
                    status="failed" if hit_lu else "passed",
                    actual=round(ap, 4),
                    threshold=f"< {lu_px:.2f}",
                    unit="CNY/share",
                    reason=(
                        f"竞价价 {ap:.2f} 已一字涨停({lu_px:.2f})，无法正常成交放弃"
                        if hit_lu
                        else f"竞价价 {ap:.2f} 低于涨停价 {lu_px:.2f}，保留可成交与赔率空间"
                    ),
                    source=qt_src,
                    as_of=qt_as_of,
                )
            )

        # 3. 适度高开赔率区间（+1.5% ~ +5.5%）
        if auc_pct < min_gap:
            g_status = "failed"
            g_reason = f"竞价涨幅 {auc_pct:+.2f}% 低于承接下限 +{min_gap:.2f}%，晋级意愿偏弱"
        elif auc_pct > max_gap:
            g_status = "failed"
            g_reason = f"竞价涨幅 +{auc_pct:.2f}% 高于上限 +{max_gap:.2f}%，上方空间透支盈亏比恶化"
        else:
            g_status = "passed"
            g_reason = f"竞价高开 {auc_pct:+.2f}% 位于黄金赔率区间 [+{min_gap:.1f}%, +{max_gap:.1f}%]"
        checks.append(
            CheckEvidence(
                name="竞价高开赔率区间",
                status=g_status,
                actual=round(auc_pct, 4),
                threshold=f"[{min_gap}, {max_gap}]",
                unit="%",
                reason=g_reason,
                source=auc_src,
                as_of=auc_as_of,
            )
        )

        # 4. 竞价真实量能与金额承接
        auc_amt = auc.get("auction_amount")
        yday_ratio = auc.get("auction_yesterday_ratio_pct")
        if auc_amt is None or yday_ratio is None:
            checks.append(
                CheckEvidence(
                    name="竞价量能承接",
                    status="missing",
                    actual=None,
                    threshold=f"竞价额 >= {min_auc_amt / 1e7:.1f}千万 且占昨量 >= {min_yday_ratio}%",
                    unit="%",
                    reason="集合竞价缺少成交额或占昨量比例字段",
                    source=auc_src,
                    as_of=auc_as_of,
                )
            )
        else:
            amt_v = float(auc_amt)
            yr_v = float(yday_ratio)
            ok_vol = amt_v >= min_auc_amt and yr_v >= min_yday_ratio
            checks.append(
                CheckEvidence(
                    name="竞价量能承接",
                    status="passed" if ok_vol else "failed",
                    actual=round(yr_v, 4),
                    threshold=f"竞价额 >= {min_auc_amt / 1e7:.1f}千万 且占昨量 >= {min_yday_ratio}%",
                    unit="%",
                    reason=(
                        f"竞价额 {amt_v / 1e7:.2f} 千万元、占昨日成交量 {yr_v:.2f}%，"
                        f"{'满足' if ok_vol else '不足'}真实承接门槛"
                    ),
                    source=auc_src,
                    as_of=auc_as_of,
                )
            )

        # 5. 竞价换手不过热与未匹配抛压控制
        auc_to = auc.get("auction_turnover_pct")
        if auc_to is not None:
            to_v = float(auc_to)
            ok_to = to_v <= max_auc_to
            checks.append(
                CheckEvidence(
                    name="竞价换手过热拦截",
                    status="passed" if ok_to else "failed",
                    actual=round(to_v, 4),
                    threshold=f"<= {max_auc_to}",
                    unit="%",
                    reason=f"竞价换手率 {to_v:.2f}% {'未超' if ok_to else '超过'} {max_auc_to:.1f}% 爆量派发红线",
                    source=auc_src,
                    as_of=auc_as_of,
                )
            )

        auc_vol = auc.get("auction_volume")
        auc_unmatched = auc.get("auction_unmatched")
        if auc_vol is not None and float(auc_vol) > 0 and auc_unmatched is not None:
            unm_v = float(auc_unmatched)
            heavy_sell = unm_v < 0 and abs(unm_v) > float(auc_vol) * max_sell_ratio
            checks.append(
                CheckEvidence(
                    name="竞价未匹配抛压检查",
                    status="failed" if heavy_sell else "passed",
                    actual=round(unm_v, 0),
                    threshold=f"未匹配卖单 <= 竞价量 × {max_sell_ratio}",
                    unit="shares",
                    reason=(
                        f"竞价未匹配量 {unm_v:+.0f} 股（卖压超过竞价成交量 {float(auc_vol):.0f} 股的 {max_sell_ratio} 倍）"
                        if heavy_sell
                        else f"竞价未匹配量 {unm_v:+.0f} 股，未见异常压盘"
                    ),
                    source=auc_src,
                    as_of=auc_as_of,
                )
            )

        # 6. 主线概念竞价/实时状态
        c_codes = cand_boards.get(cand.symbol, [])
        c_pcts = [
            (bc, float(board_snaps[bc]["pct_change"]))
            for bc in c_codes
            if bc in board_snaps and board_snaps[bc].get("pct_change") is not None
        ]
        if c_pcts:
            best_bc, best_pct = max(c_pcts, key=lambda item: item[1])
            ok_b = best_pct >= min_concept_pct
            checks.append(
                CheckEvidence(
                    name="主线板块竞价状态",
                    status="passed" if ok_b else "failed",
                    actual=round(best_pct, 4),
                    threshold=f">= {min_concept_pct}",
                    unit="%",
                    reason=(
                        f"主线板块 {best_bc} 实时 {best_pct:+.2f}% "
                        f"{'维持强势' if ok_b else f'跌破 {min_concept_pct:.2f}% 板块退潮线'}"
                    ),
                    source=board_src,
                    as_of=board_as_of,
                )
            )
        elif require_board_snap and c_codes:
            checks.append(
                CheckEvidence(
                    name="主线板块竞价状态",
                    status="missing",
                    actual=None,
                    threshold=f">= {min_concept_pct}",
                    unit="%",
                    reason="缺少主线板块实时指数快照",
                    source=board_src,
                    as_of=board_as_of,
                )
            )

        if any(c.status == "missing" for c in checks):
            action = "insufficient_evidence"
            summary = f"证据不足：{next(c.reason for c in checks if c.status == 'missing')}"
            confirm_score = cand.score or 0.0
        elif any(c.status == "failed" for c in checks):
            action = "skip"
            summary = f"放弃：{next(c.reason for c in checks if c.status == 'failed')}"
            confirm_score = cand.score or 0.0
        else:
            action = "consider"
            yr_val = float(yday_ratio or 0.0)
            # 偏好初选分高、竞价承接强且涨幅靠近区间中枢(+3.0%)的标的
            confirm_score = round((cand.score or 0.0) + 0.5 * min(yr_val, 12.0) - 0.8 * abs(auc_pct - 3.0), 4)
            summary = (
                f"09:26 竞价通过：竞价 {ap:.2f} 元（{auc_pct:+.2f}%），"
                f"占昨量 {yr_val:.2f}%，未一字涨停"
            )

        max_entry = round(ap * (1.0 + max_slip / 100.0), 2)
        if limit_up is not None:
            max_entry = min(max_entry, round(float(limit_up) - 0.01, 2))

        evaluated.append(
            (
                action,
                confirm_score,
                CandidateItem(
                    symbol=cand.symbol,
                    name=name,
                    action=action,
                    score=confirm_score,
                    summary=summary,
                    checks=tuple(checks),
                    entry_condition=f"09:26–09:30 开盘不高于 {max_entry:.2f} 元且未涨停介入",
                    max_entry_price=max_entry,
                    target_weight_pct=float(params["single_weight_pct"]),
                    exit_rules=cand.exit_rules,
                    reference_price=ap,
                ),
            )
        )

    # 若竞价通过数超出最大同时持仓名额，保留综合得分最高的 max_positions 只为 consider，其余降为 watch
    passed_items = [e for e in evaluated if e[0] == "consider"]
    passed_items.sort(key=lambda item: (-item[1], item[2].symbol))
    kept_syms = {item[2].symbol for item in passed_items[:max_pos]}

    confirmed_items: list[CandidateItem] = []
    for action, _, item in evaluated:
        if action == "consider" and item.symbol not in kept_syms:
            confirmed_items.append(
                CandidateItem(
                    symbol=item.symbol,
                    name=item.name,
                    action="watch",
                    score=item.score,
                    summary=f"观察备选（超出单日最大介入名额 {max_pos} 只）：{item.summary}",
                    checks=item.checks,
                    entry_condition=item.entry_condition,
                    max_entry_price=item.max_entry_price,
                    target_weight_pct=item.target_weight_pct,
                    exit_rules=item.exit_rules,
                    reference_price=item.reference_price,
                )
            )
        else:
            confirmed_items.append(item)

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


def _prior_completed_bar_pct(bars: list[dict[str, Any]], as_of_date: str) -> tuple[str | None, float | None]:
    """返回严格早于 as_of_date 的最近一根已完成日线的日期与涨跌幅(%)。"""
    prior = [
        b for b in bars
        if b.get("trade_date") and str(b["trade_date"]) < as_of_date
        and b.get("close") is not None and float(b["close"]) > 0
    ]
    if not prior:
        return None, None
    last_bar = prior[-1]
    day_iso = str(last_bar["trade_date"])
    if last_bar.get("pct_change") is not None:
        return day_iso, float(last_bar["pct_change"])
    c_now = float(last_bar["close"])
    if last_bar.get("prev_close") is not None and float(last_bar["prev_close"]) > 0:
        return day_iso, (c_now / float(last_bar["prev_close"]) - 1.0) * 100.0
    if len(prior) >= 2:
        c_prev = float(prior[-2]["close"])
        if c_prev > 0:
            return day_iso, (c_now / c_prev - 1.0) * 100.0
    return day_iso, None


def check_exit(
    ctx: StrategyContext,
    positions: list[PositionInput],
    params: dict[str, Any],
) -> list[ExitAdvice]:
    """持仓退出检查：T+1 保护 + 硬止损 + 涨停续持 + 不晋级/断板果断退出 + 移动止盈/时限退出。"""
    stop_loss = float(params["stop_loss_pct"])
    take_profit = float(params["take_profit_pct"])
    board_thresh = float(params["board_limit_threshold_pct"])
    break_exit = float(params["board_break_exit_pct"])
    rebound_hold = float(params["rebound_hold_pct"])
    trail_dd = float(params["trailing_drawdown_pct"])
    max_hold_days = int(params["max_hold_calendar_days"])

    qt_ds = ctx.dataset_result("realtime_quote")
    bar_ds = ctx.dataset_result("daily_bars")
    as_of_d = date.fromisoformat(ctx.as_of_date)

    advices: list[ExitAdvice] = []
    for pos in positions:
        q = ctx.quote(pos.symbol)
        bar = ctx.latest_bar(pos.symbol)
        cur_price: float | None = None
        prev_close: float | None = None
        limit_up: float | None = None
        src: str | None = None
        as_of: datetime | None = None

        if q is not None and q.get("last") is not None:
            cur_price = float(q["last"])
            prev_close = float(q["prev_close"]) if q.get("prev_close") is not None else None
            limit_up = float(q["limit_up"]) if q.get("limit_up") is not None else None
            src = qt_ds.source if qt_ds else None
            as_of = qt_ds.as_of if qt_ds else None
        elif bar is not None and bar.get("close") is not None:
            cur_price = float(bar["close"])
            prev_close = float(bar["prev_close"]) if bar.get("prev_close") is not None else None
            src = bar_ds.source if bar_ds else None
            as_of = bar_ds.as_of if bar_ds else None

        if cur_price is None:
            advices.append(
                ExitAdvice(
                    symbol=pos.symbol,
                    name=pos.name,
                    action="insufficient_evidence",
                    reason="缺少实时现价与最新收盘价，无法评估一进二退出规则",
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
        is_sealed_lu = limit_up is not None and cur_price >= limit_up - 0.01
        intraday_pct = (
            (cur_price / prev_close - 1.0) * 100.0
            if prev_close is not None and prev_close > 0
            else None
        )
        prior_day, prior_pct = _prior_completed_bar_pct(ctx.bars(pos.symbol), ctx.as_of_date)
        promoted_yesterday = prior_pct is not None and prior_pct >= board_thresh
        failed_promotion = prior_pct is not None and prior_pct < board_thresh
        hold_days = (as_of_d - date.fromisoformat(pos.entry_date)).days

        peak_px = max(pos.highest_price or pos.entry_price, cur_price)
        dd_from_peak = (cur_price / peak_px - 1.0) * 100.0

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
                    else f"当前收益 {ret_pct:+.2f}% 高于硬止损线 {stop_loss:.2f}%"
                ),
                source=src,
                as_of=as_of,
            ),
        ]

        if limit_up is not None:
            checks.append(
                CheckEvidence(
                    name="当前涨停续持检查",
                    status="passed" if is_sealed_lu else "failed",
                    actual=round(cur_price, 4),
                    threshold=f">= {limit_up:.2f}",
                    unit="CNY/share",
                    reason=(
                        f"现价 {cur_price:.2f} 封住涨停({limit_up:.2f})，连板续持保赔率"
                        if is_sealed_lu
                        else f"现价 {cur_price:.2f} 未封涨停({limit_up:.2f})"
                    ),
                    source=src,
                    as_of=as_of,
                )
            )

        if prior_pct is not None:
            checks.append(
                CheckEvidence(
                    name="前日晋级/断板检查",
                    status="passed" if promoted_yesterday else "failed",
                    actual=round(prior_pct, 2),
                    threshold=f">= {board_thresh}%",
                    unit="%",
                    reason=(
                        f"前交易日({prior_day})涨幅 {prior_pct:+.2f}% 确认涨停晋级"
                        if promoted_yesterday
                        else f"前交易日({prior_day})涨幅 {prior_pct:+.2f}% 未封板/已断板"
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
        elif is_sealed_lu:
            action = "hold"
            reason = f"当前封住涨停({limit_up:.2f})，连板续持让利润奔跑（收益 {ret_pct:+.2f}%）"
        elif failed_promotion:
            if intraday_pct is not None and intraday_pct >= rebound_hold:
                action = "hold"
                reason = f"前日未晋级但今日强反包 {intraday_pct:+.2f}% >= +{rebound_hold:.1f}%，暂留观察"
            else:
                action = "exit"
                reason = (
                    f"触发不晋级/断板退出：前交易日({prior_day})涨幅 {prior_pct:+.2f}% 未封板，"
                    f"当前未强反包（收益 {ret_pct:+.2f}%）"
                )
        elif promoted_yesterday and (
            (intraday_pct is not None and intraday_pct <= break_exit)
            or dd_from_peak <= -trail_dd
        ):
            action = "exit"
            reason = (
                f"触发断板锁盈退出：连板次日转弱（当日 "
                f"{f'{intraday_pct:+.2f}%' if intraday_pct is not None else '—'}，自高点回撤 {dd_from_peak:.2f}%）"
            )
        elif ret_pct >= take_profit:
            action = "exit"
            reason = f"触发止盈退出：未封涨停且收益 {ret_pct:+.2f}% >= +{take_profit:.2f}%"
        elif hold_days >= max_hold_days:
            action = "exit"
            reason = f"触发短线持有时限退出：持仓已满 {hold_days} 天且未封涨停（收益 {ret_pct:+.2f}%）"
        else:
            action = "hold"
            reason = f"短线强势延续继续持有（当前收益 {ret_pct:+.2f}%）"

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
