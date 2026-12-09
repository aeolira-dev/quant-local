"""公开两段式示例策略：20日动量与流动性筛选。"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time
from typing import Any

from core.market import SHANGHAI, now_shanghai
from core.models import (
    CandidateItem,
    CheckEvidence,
    ExitAdvice,
    FactorValue,
    PlanResult,
    PositionInput,
    RejectedSummary,
)
from strategies.runner import StrategyContext

META = {
    "id": "demo_momentum_liquid",
    "name": "20日动量与流动性筛选（公开示例）",
    "version": "1.0.0",
    "visibility": "public",
    "category": "趋势动量",
    "schedule": {
        "draft": "post_close",
        "confirm": "pre_open_auction",
    },
    "factors": ("ret_20d", "amount_mean_20d", "ma20_bias"),
    "datasets": ("stock_list", "daily_bars", "realtime_quote"),
    "dataset_fields": {
        "realtime_quote": ("last", "prev_close", "limit_up", "limit_down"),
    },
    "uses_ai_evidence": False,
    "params": {
        "exclude_st": True,
        "exclude_bj": False,
        "min_price": 3.0,
        "min_amount_mean_20d": 100_000_000.0,
        "min_ret_20d": 5.0,
        "max_ret_20d": 35.0,
        "min_ma20_bias": 0.0,
        "max_ma20_bias": 10.0,
        "max_positions": 5,
        "single_weight_pct": 20.0,
        "max_gap_up_pct": 3.0,
        "min_gap_down_pct": -4.0,
        "stop_loss_pct": -6.0,
        "take_profit_pct": 15.0,
    },
    "description": "盘后按流动性、20日复权动量与均线乖离初选，次日开盘前按实时价与涨跌停状态复核不追高，并带T+1止损止盈检查。",
}


def _close_dt(as_of_date: str) -> datetime:
    return datetime.combine(date.fromisoformat(as_of_date), time(15, 0), tzinfo=SHANGHAI)


def _build_passed_draft_checks(
    sym: str,
    name: str | None,
    close_px: float,
    fv_amt: FactorValue,
    fv_ret: FactorValue,
    fv_bias: FactorValue,
    *,
    exclude_st: bool,
    exclude_bj: bool,
    min_px: float,
    min_amt: float,
    min_ret: float,
    max_ret: float,
    min_bias: float,
    max_bias: float,
    stock_src: str | None,
    bar_src: str | None,
    as_of_dt: datetime,
) -> tuple[CheckEvidence, ...]:
    """为通过全部初选过滤的候选股构造完整逐条 CheckEvidence 证据。"""
    amt_val = float(fv_amt.value)  # type: ignore[arg-type]
    ret_val = float(fv_ret.value)  # type: ignore[arg-type]
    bias_val = float(fv_bias.value)  # type: ignore[arg-type]
    checks: list[CheckEvidence] = []

    if exclude_st:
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
    else:
        checks.append(
            CheckEvidence(
                name="风险警示过滤",
                status="passed",
                actual=name or "未过滤",
                threshold="未启用过滤",
                unit="",
                reason="未启用 ST 风险过滤",
                source=stock_src,
                as_of=as_of_dt,
            )
        )

    if exclude_bj:
        checks.append(
            CheckEvidence(
                name="板块过滤",
                status="passed",
                actual=sym[-2:],
                threshold="非 BJ",
                unit="",
                reason="非北交所标的",
                source=stock_src,
                as_of=as_of_dt,
            )
        )

    checks.append(
        CheckEvidence(
            name="最低股价",
            status="passed",
            actual=round(close_px, 4),
            threshold=f">= {min_px}",
            unit="CNY/share",
            reason=f"收盘价 {close_px:.2f} 元 达到 {min_px:.2f} 元门槛",
            source=bar_src,
            as_of=as_of_dt,
        )
    )
    checks.append(
        CheckEvidence(
            name="20日均成交额",
            status="passed",
            actual=round(amt_val, 2),
            threshold=f">= {min_amt:.0f}",
            unit="CNY",
            reason=f"20日均成交额 {amt_val / 1e8:.2f} 亿元 达到 {min_amt / 1e8:.2f} 亿元门槛",
            source=fv_amt.source,
            as_of=fv_amt.as_of,
        )
    )
    checks.append(
        CheckEvidence(
            name="20日复权收益率",
            status="passed",
            actual=round(ret_val, 4),
            threshold=f"[{min_ret}, {max_ret}]",
            unit="%",
            reason=f"20日复权收益 {ret_val:.2f}% 位于 [{min_ret}%, {max_ret}%]",
            source=fv_ret.source,
            as_of=fv_ret.as_of,
        )
    )
    checks.append(
        CheckEvidence(
            name="20日均线乖离率",
            status="passed",
            actual=round(bias_val, 4),
            threshold=f"[{min_bias}, {max_bias}]",
            unit="%",
            reason=f"20日均线乖离 {bias_val:.2f}% 位于 [{min_bias}%, {max_bias}%]",
            source=fv_bias.source,
            as_of=fv_bias.as_of,
        )
    )
    return tuple(checks)


def screen_post_close(ctx: StrategyContext, params: dict[str, Any]) -> PlanResult:
    """盘后初选：逐股筛查流动性、20日动量与乖离率并按得分截取候选池。"""
    stock_ds = ctx.dataset_result("stock_list")
    bar_ds = ctx.dataset_result("daily_bars")
    stock_src = stock_ds.source if stock_ds else None
    bar_src = bar_ds.source if bar_ds else None
    as_of_date = ctx.as_of_date
    as_of_dt = _close_dt(as_of_date)

    ret_map = ctx.factor_map("ret_20d")
    amt_map = ctx.factor_map("amount_mean_20d")
    bias_map = ctx.factor_map("ma20_bias")
    universe = list(ret_map.keys())
    if not universe:
        universe = [str(r["symbol"]) for r in ctx.stock_list() if r.get("symbol")]

    exclude_st = bool(params["exclude_st"])
    exclude_bj = bool(params["exclude_bj"])
    min_px = float(params["min_price"])
    min_amt = float(params["min_amount_mean_20d"])
    min_ret = float(params["min_ret_20d"])
    max_ret = float(params["max_ret_20d"])
    min_bias = float(params["min_ma20_bias"])
    max_bias = float(params["max_ma20_bias"])

    qualified: list[tuple[float, str, str | None, float, FactorValue, FactorValue, FactorValue]] = []
    rejected_buckets: dict[str, list[str]] = defaultdict(list)
    missing_bucket = rejected_buckets["证据不足（缺数或停牌）"]

    for sym in universe:
        fv_ret = ret_map.get(sym)
        if fv_ret is None or fv_ret.value is None:
            missing_bucket.append(sym)
            continue
        fv_amt = amt_map.get(sym)
        if fv_amt is None or fv_amt.value is None:
            missing_bucket.append(sym)
            continue
        fv_bias = bias_map.get(sym)
        if fv_bias is None or fv_bias.value is None:
            missing_bucket.append(sym)
            continue

        latest = ctx.latest_bar(sym)
        if latest is None:
            missing_bucket.append(sym)
            continue
        bar_td = latest.get("trade_date")
        raw_close = latest.get("close")
        if raw_close is None or (bar_td != as_of_date and str(bar_td) != as_of_date):
            missing_bucket.append(sym)
            continue

        name: str | None = None
        if exclude_st:
            name = ctx.stock_name(sym)
            if name is None:
                missing_bucket.append(sym)
                continue
            if "ST" in name.upper() or "退" in name:
                rejected_buckets["未通过:风险警示过滤"].append(sym)
                continue

        if exclude_bj and sym.endswith(".BJ"):
            rejected_buckets["未通过:板块过滤"].append(sym)
            continue

        close_px = float(raw_close)
        if close_px < min_px:
            rejected_buckets["未通过:最低股价"].append(sym)
            continue

        amt_val = fv_amt.value
        if amt_val < min_amt:
            rejected_buckets["未通过:20日均成交额"].append(sym)
            continue

        ret_val = fv_ret.value
        if not (min_ret <= ret_val <= max_ret):
            rejected_buckets["未通过:20日复权收益率"].append(sym)
            continue

        bias_val = fv_bias.value
        if not (min_bias <= bias_val <= max_bias):
            rejected_buckets["未通过:20日均线乖离率"].append(sym)
            continue

        score = round(ret_val - 0.5 * abs(bias_val), 6)
        qualified.append((score, sym, name, close_px, fv_amt, fv_ret, fv_bias))

    if not missing_bucket:
        rejected_buckets.pop("证据不足（缺数或停牌）", None)

    qualified.sort(key=lambda item: (-item[0], item[1]))
    limit = max(0, int(params["max_positions"]))
    kept = qualified[:limit]
    overflow = qualified[limit:]
    for _, sym, _, _, _, _, _ in overflow:
        rejected_buckets["超出初选名额上限"].append(sym)

    candidates: list[CandidateItem] = []
    gap_up_pct = float(params["max_gap_up_pct"])
    weight_pct = float(params["single_weight_pct"])
    exit_rules = (
        f"亏损达到 {params['stop_loss_pct']}% 止损退出",
        f"盈利达到 +{params['take_profit_pct']}% 止盈退出",
        "收盘有效跌破 20 日复权均线考虑退出",
    )

    for score, sym, name, close_px, fv_amt, fv_ret, fv_bias in kept:
        if not exclude_st:
            name = ctx.stock_name(sym)
        checks = _build_passed_draft_checks(
            sym,
            name,
            close_px,
            fv_amt,
            fv_ret,
            fv_bias,
            exclude_st=exclude_st,
            exclude_bj=exclude_bj,
            min_px=min_px,
            min_amt=min_amt,
            min_ret=min_ret,
            max_ret=max_ret,
            min_bias=min_bias,
            max_bias=max_bias,
            stock_src=stock_src,
            bar_src=bar_src,
            as_of_dt=as_of_dt,
        )
        max_entry = round(close_px * (1.0 + gap_up_pct / 100.0), 2)
        summary = (
            f"20日涨幅 {fv_ret.value:.2f}%，乖离 {fv_bias.value:.2f}%，"
            f"均成交额 {fv_amt.value / 1e8:.2f} 亿元，初选得分 {score:.2f}"
        )
        candidates.append(
            CandidateItem(
                symbol=sym,
                name=name,
                action="consider",
                score=score,
                summary=summary,
                checks=checks,
                entry_condition=f"T+1 开盘或早盘回踩不高于 {max_entry:.2f} 元且未涨停可考虑",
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
        notes=["盘后初选完成；次日交易前须结合实时报价复核不追高与涨停状态。"],
        ai_calls=ctx.ai_calls,
    )


def confirm_before_trade(
    ctx: StrategyContext,
    draft_plan: PlanResult,
    params: dict[str, Any],
) -> PlanResult:
    """交易前复核：检查冻结初选名单的实时报价、涨停状态与跳空幅度。"""
    qt_ds = ctx.dataset_result("realtime_quote")
    qt_src = qt_ds.source if qt_ds else None
    qt_as_of = qt_ds.as_of if qt_ds else None
    max_gap_up = float(params["max_gap_up_pct"])
    min_gap_down = float(params["min_gap_down_pct"])

    confirmed_items: list[CandidateItem] = []
    for cand in draft_plan.candidates:
        if cand.action not in ("consider", "watch"):
            continue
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
                    reason="缺少实时最新价或昨收价，无法执行交易前复核",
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
                    summary="证据不足：缺少实时报价或昨收价，暂不交易",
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
                reason=f"最新价 {last_px:.2f} 元，昨收 {prev_px:.2f} 元",
                source=qt_src,
                as_of=qt_as_of,
            )
        )

        # 涨停检查
        limit_up = q.get("limit_up")
        if limit_up is None:
            checks.append(
                CheckEvidence(
                    name="涨停板拦截",
                    status="missing",
                    actual=None,
                    threshold="现价 < 涨停价",
                    unit="CNY/share",
                    reason="实时源未提供涨停价，无法确认是否封板",
                    source=qt_src,
                    as_of=qt_as_of,
                )
            )
        else:
            lu_px = float(limit_up)
            hit_limit = last_px >= lu_px - 1e-4
            checks.append(
                CheckEvidence(
                    name="涨停板拦截",
                    status="failed" if hit_limit else "passed",
                    actual=round(last_px, 4),
                    threshold=f"< {lu_px:.2f}",
                    unit="CNY/share",
                    reason=(
                        f"现价 {last_px:.2f} 已触及涨停价 {lu_px:.2f}，一字/封板不追买"
                        if hit_limit
                        else f"现价 {last_px:.2f} 低于涨停价 {lu_px:.2f}"
                    ),
                    source=qt_src,
                    as_of=qt_as_of,
                )
            )

        # 跳空幅度检查
        gap_pct = (last_px / prev_px - 1.0) * 100.0
        if gap_pct > max_gap_up:
            gap_status = "failed"
            gap_reason = f"高开超阈值不追价（当前 +{gap_pct:.2f}% > 上限 +{max_gap_up:.2f}%）"
        elif gap_pct < min_gap_down:
            gap_status = "failed"
            gap_reason = f"低开超阈值形态破坏（当前 {gap_pct:.2f}% < 下限 {min_gap_down:.2f}%）"
        else:
            gap_status = "passed"
            gap_reason = f"相对昨收变动 {gap_pct:+.2f}% 位于 [{min_gap_down}%, +{max_gap_up}%]"
        checks.append(
            CheckEvidence(
                name="开盘跳空区间",
                status=gap_status,
                actual=round(gap_pct, 4),
                threshold=f"[{min_gap_down}, {max_gap_up}]",
                unit="%",
                reason=gap_reason,
                source=qt_src,
                as_of=qt_as_of,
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
            summary = f"复核通过：现价 {last_px:.2f} 元（{gap_pct:+.2f}%），满足手动买入条件"

        max_entry = round(prev_px * (1.0 + max_gap_up / 100.0), 2)
        if limit_up is not None:
            max_entry = min(max_entry, float(limit_up))

        confirmed_items.append(
            CandidateItem(
                symbol=cand.symbol,
                name=name,
                action=action,
                score=cand.score,
                summary=summary,
                checks=tuple(checks),
                entry_condition=f"不高于 {max_entry:.2f} 元且未涨停可手动介入",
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
        notes=[f"已对 {draft_plan.as_of_date} 冻结初选名单（共 {len(confirmed_items)} 只）完成交易前实时复核。"],
        ai_calls=ctx.ai_calls,
        source_draft_date=draft_plan.as_of_date,
    )


def check_exit(
    ctx: StrategyContext,
    positions: list[PositionInput],
    params: dict[str, Any],
) -> list[ExitAdvice]:
    """持仓退出检查：执行止损、止盈与 A 股 T+1 当日限卖保护。"""
    stop_loss = float(params["stop_loss_pct"])
    take_profit = float(params["take_profit_pct"])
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
                    reason="缺少实时现价与最新收盘价，无法评估盈亏与退出条件",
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
        checks: list[CheckEvidence] = [
            CheckEvidence(
                name="A股T+1限卖检查",
                status="failed" if is_t0 else "passed",
                actual=pos.entry_date,
                threshold=f"< {ctx.as_of_date}",
                unit="text",
                reason=(
                    "当日买入受 A 股 T+1 限制，次交易日方可卖出"
                    if is_t0
                    else "持仓已过买入当日，满足 T+1 可卖条件"
                ),
                source=src,
                as_of=as_of,
            ),
            CheckEvidence(
                name="止损线检查",
                status="failed" if ret_pct <= stop_loss else "passed",
                actual=ret_pct,
                threshold=f"> {stop_loss}",
                unit="%",
                reason=(
                    f"当前收益率 {ret_pct:+.2f}% 触及止损线 {stop_loss:.2f}%"
                    if ret_pct <= stop_loss
                    else f"当前收益率 {ret_pct:+.2f}% 高于止损线 {stop_loss:.2f}%"
                ),
                source=src,
                as_of=as_of,
            ),
            CheckEvidence(
                name="止盈线检查",
                status="failed" if ret_pct >= take_profit else "passed",
                actual=ret_pct,
                threshold=f"< {take_profit}",
                unit="%",
                reason=(
                    f"当前收益率 {ret_pct:+.2f}% 达到止盈线 +{take_profit:.2f}%"
                    if ret_pct >= take_profit
                    else f"当前收益率 {ret_pct:+.2f}% 未达止盈线 +{take_profit:.2f}%"
                ),
                source=src,
                as_of=as_of,
            ),
        ]

        if is_t0:
            action = "hold"
            reason = f"当日买入受 A 股 T+1 限制，次交易日方可卖出（当前浮盈亏 {ret_pct:+.2f}%）"
        elif ret_pct <= stop_loss:
            action = "exit"
            reason = f"触发止损退出：当前收益率 {ret_pct:+.2f}% <= 止损线 {stop_loss:.2f}%"
        elif ret_pct >= take_profit:
            action = "exit"
            reason = f"触发止盈退出：当前收益率 {ret_pct:+.2f}% >= 止盈线 +{take_profit:.2f}%"
        else:
            action = "hold"
            reason = f"继续持有：当前收益率 {ret_pct:+.2f}% 位于止损止盈区间内"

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
