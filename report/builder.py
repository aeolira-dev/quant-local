"""报告单一事实源组装与一致性校验（严格只读 ledger 公开接口，绝不重拉行情或另算收益）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

from core.config import Settings
from core.market import SHANGHAI, now_shanghai
from core.models import (
    ACTION_TYPES,
    CandidateItem,
    CheckEvidence,
    ExitAdvice,
    Gap,
    PlanResult,
    RejectedSummary,
)
from ledger import (
    OBSERVATION_DISCLAIMER,
    AccountSnapshot,
    AccountState,
    ArchivedRun,
    LedgerError,
    LedgerEvent,
    ObservationRecord,
    get_observations,
    list_accounts,
    list_runs,
    load_account,
    load_account_events,
    load_nav_history,
    load_run,
)
from report.sanitize import (
    ReportError,
    SanitizeContext,
    build_sanitize_context,
    sanitize_account_event_text,
    sanitize_data,
    sanitize_text,
)

ACCOUNT_DISCLAIMER = "前向模拟扣费账本（非真实资金实盘）"

STAGE_LABELS: dict[str, str] = {
    "draft": "盘后初选",
    "confirm": "交易前复核",
}

ACTION_LABELS: dict[str, str] = {
    "consider": "可考虑",
    "watch": "观察等待",
    "skip": "放弃",
    "insufficient_evidence": "证据不足",
}

EXIT_ACTION_LABELS: dict[str, str] = {
    "hold": "继续持有",
    "exit": "建议退出",
    "reduce": "建议减仓",
    "insufficient_evidence": "证据不足",
}

OBSERVATION_STATUS_LABELS: dict[str, str] = {
    "observed": "已观察",
    "pending": "待到达",
    "missing": "缺数/停牌",
}


def _ensure_tz(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


def _san_opt(text: str | None, ctx: SanitizeContext) -> str | None:
    if text is None:
        return None
    return sanitize_text(text, ctx)


def _sanitize_check(chk: CheckEvidence, ctx: SanitizeContext) -> CheckEvidence:
    actual: float | str | None = sanitize_text(chk.actual, ctx) if isinstance(chk.actual, str) else chk.actual
    return CheckEvidence(
        name=sanitize_text(chk.name, ctx),
        status=chk.status,
        actual=actual,
        threshold=sanitize_text(chk.threshold, ctx),
        unit=sanitize_text(chk.unit, ctx),
        reason=sanitize_text(chk.reason, ctx),
        source=_san_opt(chk.source, ctx),
        as_of=chk.as_of,
    )


def _sanitize_candidate(cand: CandidateItem, ctx: SanitizeContext) -> CandidateItem:
    return CandidateItem(
        symbol=cand.symbol,
        name=_san_opt(cand.name, ctx),
        action=cand.action,
        score=cand.score,
        summary=sanitize_text(cand.summary, ctx),
        checks=tuple(_sanitize_check(c, ctx) for c in cand.checks),
        entry_condition=_san_opt(cand.entry_condition, ctx),
        max_entry_price=cand.max_entry_price,
        target_weight_pct=cand.target_weight_pct,
        exit_rules=tuple(sanitize_text(r, ctx) for r in cand.exit_rules),
        reference_price=cand.reference_price,
    )


def _sanitize_gap(gap: Gap, ctx: SanitizeContext) -> Gap:
    return Gap(
        code=gap.code,
        message=sanitize_text(gap.message, ctx),
        source=_san_opt(gap.source, ctx),
        field=_san_opt(gap.field, ctx),
        symbol=gap.symbol,
    )


def _sanitize_archived_run(archived: ArchivedRun, ctx: SanitizeContext) -> ArchivedRun:
    plan = archived.plan
    clean_plan = PlanResult(
        strategy_id=plan.strategy_id,
        strategy_name=sanitize_text(plan.strategy_name, ctx),
        strategy_version=plan.strategy_version,
        strategy_sha256=plan.strategy_sha256,
        stage=plan.stage,
        as_of_date=plan.as_of_date,
        generated_at=_ensure_tz(plan.generated_at),
        params=sanitize_data(dict(plan.params), ctx),
        universe_count=plan.universe_count,
        candidates=[_sanitize_candidate(c, ctx) for c in plan.candidates],
        rejected_summary=[
            RejectedSummary(
                reason=sanitize_text(r.reason, ctx),
                count=r.count,
                sample_symbols=r.sample_symbols,
            )
            for r in plan.rejected_summary
        ],
        data_sources={
            sanitize_text(str(k), ctx): _san_opt(v, ctx)
            for k, v in plan.data_sources.items()
        },
        gaps=[_sanitize_gap(g, ctx) for g in plan.gaps],
        notes=[sanitize_text(n, ctx) for n in plan.notes],
        ai_calls=plan.ai_calls,
        source_draft_date=plan.source_draft_date,
        max_positions=plan.max_positions,
        rebalance_mode=plan.rebalance_mode,
        buffer_size=plan.buffer_size,
        max_per_industry=plan.max_per_industry,
        param_labels={
            sanitize_text(str(k), ctx): (sanitize_text(v[0], ctx), sanitize_text(v[1], ctx))
            for k, v in plan.param_labels.items()
        },
    )
    return ArchivedRun(
        run_id=archived.run_id,
        strategy_id=archived.strategy_id,
        strategy_version=archived.strategy_version,
        stage=archived.stage,
        as_of_date=archived.as_of_date,
        archived_at=_ensure_tz(archived.archived_at),
        retrospective=archived.retrospective,
        source_run_id=archived.source_run_id,
        plan_path="",
        plan=clean_plan,
    )


def _sanitize_exit_advice(advice: ExitAdvice, ctx: SanitizeContext) -> ExitAdvice:
    return ExitAdvice(
        symbol=advice.symbol,
        name=_san_opt(advice.name, ctx),
        action=advice.action,
        reason=sanitize_text(advice.reason, ctx),
        current_price=advice.current_price,
        return_pct=advice.return_pct,
        checks=tuple(_sanitize_check(c, ctx) for c in advice.checks),
        as_of=advice.as_of,
        source=_san_opt(advice.source, ctx),
    )


@dataclass(frozen=True)
class ReportStats:
    """严格由同一份归档计划单次计算得出的统计事实。"""

    universe_count: int
    candidate_count: int
    action_counts: dict[str, int]
    rejected_total: int
    accounted_universe: int
    universe_reconciled: bool
    unaccounted_count: int
    check_counts: dict[str, int]
    gap_count: int

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "universe_count": self.universe_count,
            "candidate_count": self.candidate_count,
            "action_counts": dict(self.action_counts),
            "rejected_total": self.rejected_total,
            "accounted_universe": self.accounted_universe,
            "universe_reconciled": self.universe_reconciled,
            "unaccounted_count": self.unaccounted_count,
            "check_counts": dict(self.check_counts),
            "gap_count": self.gap_count,
        }


@dataclass(frozen=True)
class ObservationRowView:
    """结合原冻结候选信息与 T+N 观察记录的只读展示行。"""

    symbol: str
    name: str | None
    horizon: int
    revision: int
    target_date: str | None
    status: str
    base_price: float | None
    target_price: float | None
    return_pct: float | None
    max_entry_price: float | None
    entry_triggered: bool | None
    trigger_detail: str | None
    missing_reason: str | None
    source: str | None
    checked_at: datetime

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "symbol": self.symbol,
            "name": self.name,
            "horizon": self.horizon,
            "revision": self.revision,
            "target_date": self.target_date,
            "status": self.status,
            "base_price": self.base_price,
            "target_price": self.target_price,
            "return_pct": self.return_pct,
            "max_entry_price": self.max_entry_price,
            "entry_triggered": self.entry_triggered,
            "trigger_detail": self.trigger_detail,
            "missing_reason": self.missing_reason,
            "source": self.source,
            "checked_at": self.checked_at.isoformat(),
        }


@dataclass(frozen=True)
class PriorReviewData:
    """前次或本期冻结原名单的 T+N 价格观察复盘视图。"""

    run_id: str
    strategy_id: str
    strategy_version: str
    stage: str
    plan_date: str
    scope_label: str
    original_candidate_count: int
    latest_revision: int | None
    disclaimer: str
    horizons: tuple[int, ...]
    summary_by_horizon: dict[int, dict[str, Any]]
    rows: tuple[ObservationRowView, ...]
    unreviewed_candidates: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "run_id": self.run_id,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "stage": self.stage,
            "plan_date": self.plan_date,
            "scope_label": self.scope_label,
            "original_candidate_count": self.original_candidate_count,
            "latest_revision": self.latest_revision,
            "disclaimer": self.disclaimer,
            "horizons": list(self.horizons),
            "summary_by_horizon": {str(k): dict(v) for k, v in self.summary_by_horizon.items()},
            "rows": [r.to_dict() for r in self.rows],
            "unreviewed_candidates": [dict(c) for c in self.unreviewed_candidates],
        }


@dataclass(frozen=True)
class AccountPositionView:
    """模拟账户单股持仓只读视图（默认脱敏股数与绝对成本额）。"""

    symbol: str
    first_buy_day: str
    last_buy_day: str
    avg_cost_yuan: float
    t1_status: str
    cost_weight_pct: float | None
    total_shares: int | None = None
    sellable_shares: int | None = None
    locked_today_shares: int | None = None
    cost_basis_yuan: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "symbol": self.symbol,
            "first_buy_day": self.first_buy_day,
            "last_buy_day": self.last_buy_day,
            "avg_cost_yuan": self.avg_cost_yuan,
            "t1_status": self.t1_status,
            "cost_weight_pct": self.cost_weight_pct,
            "total_shares": self.total_shares,
            "sellable_shares": self.sellable_shares,
            "locked_today_shares": self.locked_today_shares,
            "cost_basis_yuan": self.cost_basis_yuan,
        }


@dataclass(frozen=True)
class AccountEventView:
    """模拟账户流水只读视图（默认脱敏成交额、费用、现金变动与股数）。"""

    seq: int
    event_type: str
    trading_day: str
    timestamp: datetime
    symbol: str | None
    side: str | None
    raw_price: float | None
    reject_code: str | None
    reject_reason: str | None
    run_id: str | None
    note: str
    requested_shares: int | None = None
    filled_shares: int | None = None
    gross_yuan: float | None = None
    commission_yuan: float | None = None
    stamp_tax_yuan: float | None = None
    slippage_yuan: float | None = None
    net_cash_delta_yuan: float | None = None
    realized_pnl_delta_yuan: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "seq": self.seq,
            "event_type": self.event_type,
            "trading_day": self.trading_day,
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "side": self.side,
            "raw_price": self.raw_price,
            "reject_code": self.reject_code,
            "reject_reason": self.reject_reason,
            "run_id": self.run_id,
            "note": self.note,
            "requested_shares": self.requested_shares,
            "filled_shares": self.filled_shares,
            "gross_yuan": self.gross_yuan,
            "commission_yuan": self.commission_yuan,
            "stamp_tax_yuan": self.stamp_tax_yuan,
            "slippage_yuan": self.slippage_yuan,
            "net_cash_delta_yuan": self.net_cash_delta_yuan,
            "realized_pnl_delta_yuan": self.realized_pnl_delta_yuan,
        }


@dataclass(frozen=True)
class AccountNavPoint:
    """模拟账户单日净值点（收益率严格取自已保存 AccountSnapshot）。"""

    trading_day: str
    total_return_pct: float
    nav_index: float
    cash_ratio_pct: float | None
    position_ratio_pct: float | None
    missing_price_symbols: tuple[str, ...]
    equity_yuan: float | None = None
    cash_yuan: float | None = None
    market_value_yuan: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "trading_day": self.trading_day,
            "total_return_pct": self.total_return_pct,
            "nav_index": self.nav_index,
            "cash_ratio_pct": self.cash_ratio_pct,
            "position_ratio_pct": self.position_ratio_pct,
            "missing_price_symbols": list(self.missing_price_symbols),
            "equity_yuan": self.equity_yuan,
            "cash_yuan": self.cash_yuan,
            "market_value_yuan": self.market_value_yuan,
        }


@dataclass(frozen=True)
class AccountSummaryData:
    """独立前向模拟账本只读摘要（默认脱敏全部绝对个人资金额）。"""

    account_id: str
    strategy_id: str
    strategy_version: str
    last_trading_day: str | None
    disclaimer: str
    fees: dict[str, Any]
    total_return_pct: float | None
    latest_nav_day: str | None
    cash_ratio_pct: float | None
    position_ratio_pct: float | None
    missing_price_symbols: tuple[str, ...]
    positions_count: int
    positions: tuple[AccountPositionView, ...]
    events_count: int
    filled_count: int
    rejected_count: int
    recent_events: tuple[AccountEventView, ...]
    nav_history: tuple[AccountNavPoint, ...]
    amounts_redacted: bool
    initial_cash_yuan: float | None = None
    cash_yuan: float | None = None
    market_value_yuan: float | None = None
    equity_yuan: float | None = None
    realized_pnl_yuan: float | None = None
    unrealized_pnl_yuan: float | None = None
    has_unsettled_activity: bool = False

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "account_id": self.account_id,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "last_trading_day": self.last_trading_day,
            "disclaimer": self.disclaimer,
            "fees": dict(self.fees),
            "total_return_pct": self.total_return_pct,
            "latest_nav_day": self.latest_nav_day,
            "cash_ratio_pct": self.cash_ratio_pct,
            "position_ratio_pct": self.position_ratio_pct,
            "missing_price_symbols": list(self.missing_price_symbols),
            "positions_count": self.positions_count,
            "positions": [p.to_dict() for p in self.positions],
            "events_count": self.events_count,
            "filled_count": self.filled_count,
            "rejected_count": self.rejected_count,
            "recent_events": [e.to_dict() for e in self.recent_events],
            "nav_history": [n.to_dict() for n in self.nav_history],
            "amounts_redacted": self.amounts_redacted,
            "initial_cash_yuan": self.initial_cash_yuan,
            "cash_yuan": self.cash_yuan,
            "market_value_yuan": self.market_value_yuan,
            "equity_yuan": self.equity_yuan,
            "realized_pnl_yuan": self.realized_pnl_yuan,
            "unrealized_pnl_yuan": self.unrealized_pnl_yuan,
            "has_unsettled_activity": self.has_unsettled_activity,
        }


def is_empty_confirm_without_blocking_gaps(plan: PlanResult) -> bool:
    """判断是否为前日冻结初选本就为空且无非字段缺失类阻断缺口的 confirm 计划。"""
    return (
        plan.stage == "confirm"
        and plan.universe_count == 0
        and not plan.candidates
        and all(g.code == "FIELD_NOT_PROVIDED" for g in plan.gaps)
    )


@dataclass(frozen=True)
class ReportBundle:
    """供对话摘要与离线 HTML 研报共用的单一事实源包。"""

    generated_at: datetime
    run: ArchivedRun
    source_draft_summary: dict[str, Any] | None
    stats: ReportStats
    prior_review: PriorReviewData | None
    account: AccountSummaryData | None
    market_context: dict[str, Any] | None
    exit_advices: tuple[ExitAdvice, ...]
    verdict_headline: str
    verdict_bullets: tuple[str, ...]
    amounts_redacted: bool
    raw_appendix: dict[str, Any] = field(default_factory=dict)


def _compute_stats(plan: PlanResult) -> ReportStats:
    action_counts = {act: 0 for act in ACTION_TYPES}
    check_counts = {"total": 0, "passed": 0, "failed": 0, "missing": 0}
    for cand in plan.candidates:
        action_counts[cand.action] = action_counts.get(cand.action, 0) + 1
        for chk in cand.checks:
            check_counts["total"] += 1
            check_counts[chk.status] = check_counts.get(chk.status, 0) + 1

    candidate_count = len(plan.candidates)
    rejected_total = sum(r.count for r in plan.rejected_summary)
    accounted = candidate_count + rejected_total
    unaccounted = plan.universe_count - accounted
    return ReportStats(
        universe_count=plan.universe_count,
        candidate_count=candidate_count,
        action_counts=action_counts,
        rejected_total=rejected_total,
        accounted_universe=accounted,
        universe_reconciled=(unaccounted == 0),
        unaccounted_count=unaccounted,
        check_counts=check_counts,
        gap_count=len(plan.gaps),
    )


def _build_prior_review(
    target_run: ArchivedRun,
    observations: list[ObservationRecord],
    *,
    scope_label: str,
    ctx: SanitizeContext,
) -> PriorReviewData:
    cand_order = {c.symbol: idx for idx, c in enumerate(target_run.plan.candidates)}
    cand_map = {c.symbol: c for c in target_run.plan.candidates}

    rows: list[ObservationRowView] = []
    for rec in observations:
        cand = cand_map.get(rec.symbol)
        rows.append(
            ObservationRowView(
                symbol=rec.symbol,
                name=_san_opt(cand.name, ctx) if cand else None,
                horizon=rec.horizon,
                revision=rec.revision,
                target_date=rec.target_date,
                status=rec.status,
                base_price=rec.base_price,
                target_price=rec.target_price,
                return_pct=rec.return_pct,
                max_entry_price=cand.max_entry_price if cand else None,
                entry_triggered=rec.entry_triggered,
                trigger_detail=_san_opt(rec.trigger_detail, ctx),
                missing_reason=_san_opt(rec.missing_reason, ctx),
                source=_san_opt(rec.source, ctx),
                checked_at=_ensure_tz(rec.checked_at),
            )
        )
    rows.sort(key=lambda r: (r.horizon, cand_order.get(r.symbol, 10**9), r.symbol))

    horizons = tuple(sorted({r.horizon for r in rows}))
    summary_by_horizon: dict[int, dict[str, Any]] = {}
    for h in horizons:
        bucket = [r for r in rows if r.horizon == h]
        obs_status = [r for r in bucket if r.status == "observed"]
        obs_with_ret = [r for r in obs_status if r.return_pct is not None]
        pend_rows = [r for r in bucket if r.status == "pending"]
        miss_rows = [r for r in bucket if r.status == "missing"]
        triggered_rows = [r for r in bucket if r.entry_triggered is True]
        not_triggered_rows = [r for r in bucket if r.entry_triggered is False]
        up_count = sum(1 for r in obs_with_ret if float(r.return_pct) > 0)
        down_count = sum(1 for r in obs_with_ret if float(r.return_pct) < 0)
        flat_count = sum(1 for r in obs_with_ret if float(r.return_pct) == 0)
        mean_ret = (
            round(sum(float(r.return_pct) for r in obs_with_ret) / len(obs_with_ret), 4)
            if obs_with_ret
            else None
        )
        win_rate = (
            round(up_count * 100.0 / len(obs_with_ret), 2)
            if obs_with_ret
            else None
        )
        summary_by_horizon[h] = {
            "total_count": len(bucket),
            "observed_count": len(obs_status),
            "pending_count": len(pend_rows),
            "missing_count": len(miss_rows),
            "triggered_count": len(triggered_rows),
            "not_triggered_count": len(not_triggered_rows),
            "up_count": up_count,
            "down_count": down_count,
            "flat_count": flat_count,
            "mean_return_pct": mean_ret,
            "win_rate_pct": win_rate,
        }

    unreviewed = tuple(
        {
            "symbol": c.symbol,
            "name": _san_opt(c.name, ctx),
            "action": c.action,
            "reference_price": c.reference_price,
            "max_entry_price": c.max_entry_price,
            "summary": sanitize_text(c.summary, ctx),
        }
        for c in target_run.plan.candidates
    ) if not rows else ()

    return PriorReviewData(
        run_id=target_run.run_id,
        strategy_id=target_run.strategy_id,
        strategy_version=target_run.strategy_version,
        stage=target_run.stage,
        plan_date=target_run.as_of_date,
        scope_label=scope_label,
        original_candidate_count=len(target_run.plan.candidates),
        latest_revision=max((r.revision for r in rows), default=None),
        disclaimer=OBSERVATION_DISCLAIMER,
        horizons=horizons,
        summary_by_horizon=summary_by_horizon,
        rows=tuple(rows),
        unreviewed_candidates=unreviewed,
    )


def _resolve_prior_review(
    settings: Settings,
    primary: ArchivedRun,
    prior_run_id: str | None,
    ctx: SanitizeContext,
) -> PriorReviewData | None:
    if prior_run_id is not None:
        target = load_run(settings, prior_run_id)
        obs = get_observations(settings, target.run_id, latest_only=True)
        return _build_prior_review(target, obs, scope_label="指定原名单复盘", ctx=ctx)

    runs = list_runs(settings, strategy_id=primary.strategy_id)
    earlier = [
        r
        for r in runs
        if r["strategy_version"] == primary.strategy_version
        and r["run_id"] != primary.run_id
        and r["as_of_date"] < primary.as_of_date
    ]
    if earlier:
        latest_date = max(r["as_of_date"] for r in earlier)
        same_day = [r for r in earlier if r["as_of_date"] == latest_date]
        scored: list[tuple[tuple[int, int, str, str], dict[str, Any], list[ObservationRecord]]] = []
        for item in same_day:
            obs = get_observations(settings, item["run_id"], latest_only=True)
            key = (
                1 if obs else 0,
                1 if item["stage"] == "confirm" else 0,
                str(item["archived_at"]),
                str(item["run_id"]),
            )
            scored.append((key, item, obs))
        scored.sort(key=lambda entry: entry[0], reverse=True)
        _, chosen_meta, chosen_obs = scored[0]
        chosen_run = load_run(settings, chosen_meta["run_id"])
        return _build_prior_review(chosen_run, chosen_obs, scope_label="前次原名单复盘", ctx=ctx)

    self_obs = get_observations(settings, primary.run_id, latest_only=True)
    if self_obs:
        return _build_prior_review(primary, self_obs, scope_label="本期原名单后续观察复盘", ctx=ctx)
    return None


def _build_account_summary(
    state: AccountState,
    nav_snaps: list[AccountSnapshot],
    events: list[LedgerEvent],
    ctx: SanitizeContext,
) -> AccountSummaryData:
    include_amt = ctx.include_account_amounts
    latest_nav = nav_snaps[-1] if nav_snaps else None

    total_return_pct = latest_nav.total_return_pct if latest_nav is not None else None
    latest_nav_day = latest_nav.trading_day if latest_nav is not None else None
    cash_ratio_pct = (
        round(latest_nav.cash_cents / latest_nav.equity_cents * 100.0, 2)
        if latest_nav is not None and latest_nav.equity_cents > 0
        else None
    )
    position_ratio_pct = (
        round(latest_nav.market_value_cents / latest_nav.equity_cents * 100.0, 2)
        if latest_nav is not None and latest_nav.equity_cents > 0
        else None
    )
    missing_price_symbols = latest_nav.missing_price_symbols if latest_nav is not None else ()
    disclaimer = latest_nav.disclaimer if latest_nav is not None else ACCOUNT_DISCLAIMER

    positions: list[AccountPositionView] = []
    for sym, pos in sorted(state.positions.items()):
        if pos.locked_today_shares == 0:
            t1_status = "可卖"
        elif pos.sellable_shares == 0:
            t1_status = "当日锁仓（T+1）"
        else:
            t1_status = "部分锁仓（T+1）"
        cost_weight_pct = (
            round(pos.cost_basis_cents / state.initial_cash_cents * 100.0, 2)
            if state.initial_cash_cents > 0
            else None
        )
        positions.append(
            AccountPositionView(
                symbol=sym,
                first_buy_day=pos.first_buy_day,
                last_buy_day=pos.last_buy_day,
                avg_cost_yuan=round(pos.avg_cost_cents / 100.0, 2),
                t1_status=t1_status,
                cost_weight_pct=cost_weight_pct,
                total_shares=pos.total_shares if include_amt else None,
                sellable_shares=pos.sellable_shares if include_amt else None,
                locked_today_shares=pos.locked_today_shares if include_amt else None,
                cost_basis_yuan=round(pos.cost_basis_cents / 100.0, 2) if include_amt else None,
            )
        )

    filled_count = sum(1 for ev in events if ev.event_type == "order_filled")
    rejected_count = sum(1 for ev in events if ev.event_type == "order_rejected")
    has_unsettled_activity = bool(
        state.last_trading_day
        and (latest_nav is None or state.last_trading_day > latest_nav.trading_day)
        and any(
            ev.event_type == "order_filled"
            and (latest_nav is None or ev.trading_day > latest_nav.trading_day)
            for ev in events
        )
    )
    recent_views: list[AccountEventView] = []
    for ev in reversed(events[-30:]):
        clean_reason = sanitize_account_event_text(ev.event_type, ev.reject_code, ev.reject_reason, ctx)
        clean_note = sanitize_account_event_text(ev.event_type, None, ev.note, ctx) or ""
        recent_views.append(
            AccountEventView(
                seq=ev.seq,
                event_type=ev.event_type,
                trading_day=ev.trading_day,
                timestamp=_ensure_tz(ev.timestamp),
                symbol=ev.symbol,
                side=ev.side,
                raw_price=ev.raw_price,
                reject_code=ev.reject_code,
                reject_reason=clean_reason,
                run_id=ev.run_id,
                note=clean_note,
                requested_shares=ev.requested_shares if include_amt else None,
                filled_shares=ev.filled_shares if include_amt else None,
                gross_yuan=round(ev.gross_cents / 100.0, 2) if include_amt else None,
                commission_yuan=round(ev.commission_cents / 100.0, 2) if include_amt else None,
                stamp_tax_yuan=round(ev.stamp_tax_cents / 100.0, 2) if include_amt else None,
                slippage_yuan=round(ev.slippage_cents / 100.0, 2) if include_amt else None,
                net_cash_delta_yuan=round(ev.net_cash_delta_cents / 100.0, 2) if include_amt else None,
                realized_pnl_delta_yuan=round(ev.realized_pnl_delta_cents / 100.0, 2) if include_amt else None,
            )
        )

    nav_views = tuple(
        AccountNavPoint(
            trading_day=snap.trading_day,
            total_return_pct=snap.total_return_pct,
            nav_index=round(1.0 + snap.total_return_pct / 100.0, 4),
            cash_ratio_pct=(
                round(snap.cash_cents / snap.equity_cents * 100.0, 2)
                if snap.equity_cents > 0
                else None
            ),
            position_ratio_pct=(
                round(snap.market_value_cents / snap.equity_cents * 100.0, 2)
                if snap.equity_cents > 0
                else None
            ),
            missing_price_symbols=snap.missing_price_symbols,
            equity_yuan=round(snap.equity_cents / 100.0, 2) if include_amt else None,
            cash_yuan=round(snap.cash_cents / 100.0, 2) if include_amt else None,
            market_value_yuan=round(snap.market_value_cents / 100.0, 2) if include_amt else None,
        )
        for snap in nav_snaps
    )

    fees_dict = {
        "commission_rate_bps": state.fees.commission_rate_bps,
        "min_commission_yuan": round(state.fees.min_commission_cents / 100.0, 2),
        "stamp_tax_sell_bps": state.fees.stamp_tax_sell_bps,
        "slippage_bps": state.fees.slippage_bps,
    }

    return AccountSummaryData(
        account_id=state.account_id,
        strategy_id=state.strategy_id,
        strategy_version=state.strategy_version,
        last_trading_day=state.last_trading_day,
        disclaimer=disclaimer,
        fees=fees_dict,
        total_return_pct=total_return_pct,
        latest_nav_day=latest_nav_day,
        cash_ratio_pct=cash_ratio_pct,
        position_ratio_pct=position_ratio_pct,
        missing_price_symbols=missing_price_symbols,
        positions_count=len(positions),
        positions=tuple(positions),
        events_count=len(events),
        filled_count=filled_count,
        rejected_count=rejected_count,
        recent_events=tuple(recent_views),
        nav_history=nav_views,
        amounts_redacted=not include_amt,
        initial_cash_yuan=round(state.initial_cash_cents / 100.0, 2) if include_amt else None,
        cash_yuan=round(state.cash_cents / 100.0, 2) if include_amt else None,
        market_value_yuan=(
            round(latest_nav.market_value_cents / 100.0, 2)
            if include_amt and latest_nav is not None
            else None
        ),
        equity_yuan=(
            round(latest_nav.equity_cents / 100.0, 2)
            if include_amt and latest_nav is not None
            else None
        ),
        realized_pnl_yuan=round(state.realized_pnl_cents / 100.0, 2) if include_amt else None,
        unrealized_pnl_yuan=(
            round(latest_nav.unrealized_pnl_cents / 100.0, 2)
            if include_amt and latest_nav is not None
            else None
        ),
        has_unsettled_activity=has_unsettled_activity,
    )


def _resolve_account_summary(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    ctx: SanitizeContext,
) -> AccountSummaryData | None:
    existing = list_accounts(settings)
    found = any(
        item["strategy_id"] == strategy_id and item["strategy_version"] == strategy_version
        for item in existing
    )
    if not found:
        return None
    state = load_account(settings, strategy_id, strategy_version)
    nav_snaps = load_nav_history(settings, strategy_id, strategy_version)
    events = load_account_events(settings, strategy_id, strategy_version)
    return _build_account_summary(state, nav_snaps, events, ctx)


def _build_verdict(
    run: ArchivedRun,
    stats: ReportStats,
    prior_review: PriorReviewData | None,
    account: AccountSummaryData | None,
) -> tuple[str, tuple[str, ...]]:
    plan = run.plan
    stage_cn = STAGE_LABELS.get(plan.stage, plan.stage)
    retro_cn = "（事后补查）" if run.retrospective else ""
    consider = stats.action_counts.get("consider", 0)
    watch = stats.action_counts.get("watch", 0)
    skip = stats.action_counts.get("skip", 0)
    insuff = stats.action_counts.get("insufficient_evidence", 0)

    prefix = f"{plan.as_of_date} {plan.strategy_name} v{plan.strategy_version} {stage_cn}{retro_cn}："
    if stats.candidate_count == 0:
        if is_empty_confirm_without_blocking_gaps(plan):
            if stats.gap_count > 0:
                headline = (
                    f"{prefix}无候选标的（前日冻结初选名单为空 0 只；"
                    f"另记录 {stats.gap_count} 条非阻断字段缺口，详见第 7 章）。"
                )
            else:
                headline = f"{prefix}无候选标的（前日冻结初选名单为空 0 只）。"
        elif stats.gap_count > 0:
            headline = f"{prefix}无候选标的（记录 {stats.gap_count} 条数据缺口，请先核查缺项，不直接视为无机会）。"
        else:
            headline = f"{prefix}无候选标的（标的池 {stats.universe_count} 只均未满足策略门槛）。"
    else:
        consider_syms = [
            f"{c.name}({c.symbol})" if c.name else c.symbol
            for c in plan.candidates
            if c.action == "consider"
        ][:5]
        focus = f"；重点可考虑：{'、'.join(consider_syms)}" if consider_syms else ""
        headline = (
            f"{prefix}共 {stats.candidate_count} 只候选"
            f"（可考虑 {consider}、观察等待 {watch}、放弃 {skip}、证据不足 {insuff}）{focus}。"
        )

    bullets: list[str] = []
    ai_note = "0 次（纯代码规则）" if plan.ai_calls == 0 else f"{plan.ai_calls} 次"
    reconcile_note = (
        "计数完全一致"
        if stats.universe_reconciled
        else f"未归类差额 {stats.unaccounted_count} 只"
    )
    bullets.append(
        f"筛选覆盖：标的池 {stats.universe_count} 只，候选 {stats.candidate_count} 只，"
        f"淘汰汇总 {stats.rejected_total} 只（{reconcile_note}）；AI 调用 {ai_note}。"
    )

    if prior_review is not None:
        if prior_review.horizons:
            h0 = prior_review.horizons[0]
            hsum = prior_review.summary_by_horizon[h0]
            mean_str = (
                f"{hsum['mean_return_pct']:+.2f}%"
                if hsum["mean_return_pct"] is not None
                else "暂无均值"
            )
            win_str = (
                f"{hsum['win_rate_pct']:.1f}%"
                if hsum["win_rate_pct"] is not None
                else "—"
            )
            bullets.append(
                f"{prior_review.scope_label}（{prior_review.plan_date} 原名单 {prior_review.original_candidate_count} 只）："
                f"T+{h0} 已观察 {hsum['observed_count']} 只、触发入场 {hsum['triggered_count']} 只、"
                f"均值 {mean_str}、红盘率 {win_str}（{prior_review.disclaimer}）。"
            )
        else:
            bullets.append(
                f"{prior_review.scope_label}（{prior_review.plan_date} 原名单 {prior_review.original_candidate_count} 只）："
                "已冻结归档，尚未执行 T+N 观察复盘。"
            )
    else:
        bullets.append("原名单复盘：此前交易日暂无同策略版本归档，本份为首期记录。")

    if account is not None:
        redact_tag = "，个人资金绝对额已脱敏" if account.amounts_redacted else ""
        if (
            account.has_unsettled_activity
            and account.latest_nav_day is not None
            and account.total_return_pct is not None
        ):
            pos_ratio = (
                f"、当时仓位占比 {account.position_ratio_pct:.1f}%"
                if account.position_ratio_pct is not None
                else ""
            )
            bullets.append(
                f"前向模拟账本：盘后净值截至 {account.latest_nav_day} 累计收益 {account.total_return_pct:+.2f}%{pos_ratio}；"
                f"今日（{account.last_trading_day}）盘中已新成交，当前持仓 {account.positions_count} 只（待盘后盯市更新净值，"
                f"{account.disclaimer}{redact_tag}）。"
            )
        else:
            ret_str = (
                f"{account.total_return_pct:+.2f}%（截至 {account.latest_nav_day}）"
                if account.total_return_pct is not None
                else "尚无净值快照"
            )
            pos_ratio = (
                f"、仓位占比 {account.position_ratio_pct:.1f}%"
                if account.position_ratio_pct is not None
                else ""
            )
            bullets.append(
                f"前向模拟账本：累计收益 {ret_str}，当前持仓 {account.positions_count} 只{pos_ratio}"
                f"（{account.disclaimer}{redact_tag}）。"
            )

    if stats.gap_count > 0 or insuff > 0 or stats.check_counts["missing"] > 0:
        bullets.append(
            f"缺口与证据提示：数据缺口 {stats.gap_count} 条，证据不足候选 {insuff} 只，"
            f"缺失检查项 {stats.check_counts['missing']} 条，请结合第 7 章核验。"
        )
    else:
        bullets.append("数据缺口：本次归档未记录缺口条目，检查项均具备完整判定数值。")

    return headline, tuple(bullets)


def build_report_bundle(
    settings: Settings,
    run_id: str,
    *,
    prior_run_id: str | None = None,
    include_account: bool = True,
    include_account_amounts: bool = False,
    market_context: dict[str, Any] | None = None,
    exit_advices: Iterable[ExitAdvice] | None = None,
    now: datetime | None = None,
) -> ReportBundle:
    """只读读取 ledger 归档、观察记录与模拟账本，组装单一事实源 ReportBundle。"""
    ctx = build_sanitize_context(settings, include_account_amounts=include_account_amounts)
    raw_primary = load_run(settings, run_id)
    primary = _sanitize_archived_run(raw_primary, ctx)

    source_draft_summary: dict[str, Any] | None = None
    if primary.source_run_id:
        try:
            src_run = _sanitize_archived_run(load_run(settings, primary.source_run_id), ctx)
            source_draft_summary = {
                "run_id": src_run.run_id,
                "stage": src_run.stage,
                "as_of_date": src_run.as_of_date,
                "archived_at": src_run.archived_at.isoformat(),
                "candidate_count": len(src_run.plan.candidates),
                "universe_count": src_run.plan.universe_count,
                "retrospective": src_run.retrospective,
            }
        except LedgerError:
            source_draft_summary = {
                "run_id": primary.source_run_id,
                "missing": True,
                "note": "未在归档库中找到关联初选记录",
            }

    stats = _compute_stats(primary.plan)
    prior_review = _resolve_prior_review(settings, raw_primary, prior_run_id, ctx)
    account = (
        _resolve_account_summary(settings, raw_primary.strategy_id, raw_primary.strategy_version, ctx)
        if include_account
        else None
    )

    effective_market = market_context if market_context is not None else raw_primary.plan.market_context
    clean_market = sanitize_data(dict(effective_market), ctx) if effective_market is not None else None
    clean_exits = tuple(_sanitize_exit_advice(item, ctx) for item in (exit_advices or ()))

    headline, bullets = _build_verdict(primary, stats, prior_review, account)
    generated_at = _ensure_tz(now or now_shanghai())

    run_dict = primary.to_dict()
    run_dict.pop("plan_path", None)
    raw_appendix = sanitize_data(
        {
            "run": run_dict,
            "stats": stats.to_dict(),
            "source_draft": source_draft_summary,
            "prior_review": prior_review.to_dict() if prior_review else None,
            "account": account.to_dict() if account else None,
            "market_context": clean_market,
            "exit_advices": [e.to_dict() for e in clean_exits],
        },
        ctx,
    )

    return ReportBundle(
        generated_at=generated_at,
        run=primary,
        source_draft_summary=source_draft_summary,
        stats=stats,
        prior_review=prior_review,
        account=account,
        market_context=clean_market,
        exit_advices=clean_exits,
        verdict_headline=headline,
        verdict_bullets=bullets,
        amounts_redacted=not include_account_amounts,
        raw_appendix=raw_appendix,
    )


def verify_bundle_consistency(bundle: ReportBundle) -> list[str]:
    """校验 ReportBundle 内部汇总计数与明细是否严格一致，返回错误列表。"""
    errors: list[str] = []
    plan = bundle.run.plan
    stats = bundle.stats

    if stats.candidate_count != len(plan.candidates):
        errors.append(
            f"candidate_count ({stats.candidate_count}) != len(candidates) ({len(plan.candidates)})"
        )
    if sum(stats.action_counts.values()) != stats.candidate_count:
        errors.append(
            f"sum(action_counts) ({sum(stats.action_counts.values())}) != candidate_count ({stats.candidate_count})"
        )
    for act in ACTION_TYPES:
        actual_cnt = sum(1 for c in plan.candidates if c.action == act)
        if stats.action_counts.get(act, 0) != actual_cnt:
            errors.append(f"action_counts[{act!r}] ({stats.action_counts.get(act)}) != 明细数 ({actual_cnt})")

    actual_rejected = sum(r.count for r in plan.rejected_summary)
    if stats.rejected_total != actual_rejected:
        errors.append(f"rejected_total ({stats.rejected_total}) != sum(rejected_summary) ({actual_rejected})")
    if stats.accounted_universe != stats.candidate_count + stats.rejected_total:
        errors.append(
            f"accounted_universe ({stats.accounted_universe}) != candidate_count + rejected_total "
            f"({stats.candidate_count + stats.rejected_total})"
        )
    if stats.unaccounted_count != stats.universe_count - stats.accounted_universe:
        errors.append("unaccounted_count 与 universe_count - accounted_universe 不一致")
    if stats.universe_reconciled != (stats.unaccounted_count == 0):
        errors.append("universe_reconciled 标志与 unaccounted_count 不一致")

    chk = stats.check_counts
    if chk.get("passed", 0) + chk.get("failed", 0) + chk.get("missing", 0) != chk.get("total", 0):
        errors.append("check_counts 分项之和不等于 total")
    actual_checks_total = sum(len(c.checks) for c in plan.candidates)
    if chk.get("total", 0) != actual_checks_total:
        errors.append(f"check_counts['total'] ({chk.get('total')}) != 明细检查项总数 ({actual_checks_total})")

    if stats.gap_count != len(plan.gaps):
        errors.append(f"gap_count ({stats.gap_count}) != len(gaps) ({len(plan.gaps)})")

    if bundle.prior_review is not None:
        pr = bundle.prior_review
        total_bucket_rows = 0
        for h in pr.horizons:
            hsum = pr.summary_by_horizon.get(h)
            if hsum is None:
                errors.append(f"prior_review 缺少 T+{h} 汇总")
                continue
            bucket = [r for r in pr.rows if r.horizon == h]
            total_bucket_rows += len(bucket)
            sum_status = hsum["observed_count"] + hsum["pending_count"] + hsum["missing_count"]
            if sum_status != len(bucket):
                errors.append(f"prior_review T+{h} 状态计数之和 ({sum_status}) != 行数 ({len(bucket)})")
            if hsum["total_count"] != len(bucket):
                errors.append(f"prior_review T+{h} total_count ({hsum['total_count']}) != 行数 ({len(bucket)})")
        if total_bucket_rows != len(pr.rows):
            errors.append(f"prior_review 各期行数之和 ({total_bucket_rows}) != rows 总数 ({len(pr.rows)})")

    if bundle.account is not None:
        acc = bundle.account
        if acc.positions_count != len(acc.positions):
            errors.append(f"account.positions_count ({acc.positions_count}) != len(positions) ({len(acc.positions)})")
        if acc.amounts_redacted:
            for attr in (
                "initial_cash_yuan",
                "cash_yuan",
                "market_value_yuan",
                "equity_yuan",
                "realized_pnl_yuan",
                "unrealized_pnl_yuan",
            ):
                if getattr(acc, attr) is not None:
                    errors.append(f"脱敏模式下 account.{attr} 必须为 None")
            for pos in acc.positions:
                for attr in ("total_shares", "sellable_shares", "locked_today_shares", "cost_basis_yuan"):
                    if getattr(pos, attr) is not None:
                        errors.append(f"脱敏模式下 position.{attr} 必须为 None")
            for ev in acc.recent_events:
                for attr in (
                    "requested_shares",
                    "filled_shares",
                    "gross_yuan",
                    "commission_yuan",
                    "stamp_tax_yuan",
                    "slippage_yuan",
                    "net_cash_delta_yuan",
                    "realized_pnl_delta_yuan",
                ):
                    if getattr(ev, attr) is not None:
                        errors.append(f"脱敏模式下 event.{attr} 必须为 None")
            for pt in acc.nav_history:
                for attr in ("equity_yuan", "cash_yuan", "market_value_yuan"):
                    if getattr(pt, attr) is not None:
                        errors.append(f"脱敏模式下 nav_point.{attr} 必须为 None")

    return errors
