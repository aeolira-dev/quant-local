"""冻结原名单 T+N 观察复盘（严禁修改原名单，且与扣费前向模拟账本完全分离）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable

from core.config import Settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import DataResult, Gap
from data import fetch as data_fetch
from data.fields import parse_iso_date
from ledger.store import (
    OBSERVATION_DISCLAIMER,
    ObservationRecord,
    load_run,
    save_observations,
)


@dataclass
class ReviewReport:
    """单次原名单 T+N 观察复盘汇总报告。"""

    run_id: str
    strategy_id: str
    as_of_date: str
    plan_date: str
    revision: int
    disclaimer: str
    horizons: tuple[int, ...]
    records: list[ObservationRecord]
    summary_by_horizon: dict[int, dict[str, Any]]
    gaps: list[Gap] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "run_id": self.run_id,
            "strategy_id": self.strategy_id,
            "as_of_date": self.as_of_date,
            "plan_date": self.plan_date,
            "revision": self.revision,
            "disclaimer": self.disclaimer,
            "horizons": list(self.horizons),
            "records": [r.to_dict() for r in self.records],
            "summary_by_horizon": {str(k): dict(v) for k, v in self.summary_by_horizon.items()},
            "gaps": [{"code": g.code, "message": g.message, "source": g.source, "field": g.field, "symbol": g.symbol} for g in self.gaps],
        }


def _fetch_bars(
    fetch_fn: Callable[..., DataResult],
    settings: Settings,
    symbols: list[str],
    start_iso: str,
    end_iso: str,
) -> DataResult:
    kwargs: dict[str, Any] = {"start": start_iso, "end": end_iso}
    if len(symbols) == 1:
        kwargs["symbol"] = symbols[0]
    else:
        kwargs["symbols"] = list(symbols)
    return fetch_fn("daily_bars", settings, **kwargs)


def review_run_observations(
    settings: Settings,
    run_id: str,
    as_of_date: str | date,
    *,
    horizons: tuple[int, ...] = (1, 3, 5),
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> ReviewReport:
    """对冻结归档计划的原名单做 T+N 价格与条件触发观察，并追加写入新修订版。"""
    archived = load_run(settings, run_id)
    plan = archived.plan
    plan_date = plan.as_of_date
    as_of_iso = parse_iso_date(as_of_date, "as_of_date").isoformat()
    if as_of_iso < plan_date:
        raise ValueError(f"复盘截止日 {as_of_iso} 不能早于原计划日期 {plan_date}")

    norm_horizons = tuple(dict.fromkeys(horizons))
    if not norm_horizons or not all(isinstance(h, int) and not isinstance(h, bool) and h >= 1 for h in norm_horizons):
        raise ValueError(f"horizons 必须为非空正整数元组: {horizons!r}")

    checked_at = now or now_shanghai()
    if checked_at.tzinfo is None:
        checked_at = checked_at.replace(tzinfo=SHANGHAI)

    if not plan.candidates:
        rev = save_observations(settings, archived.run_id, [])
        return ReviewReport(
            run_id=archived.run_id,
            strategy_id=plan.strategy_id,
            as_of_date=as_of_iso,
            plan_date=plan_date,
            revision=rev,
            disclaimer=OBSERVATION_DISCLAIMER,
            horizons=norm_horizons,
            records=[],
            summary_by_horizon={
                h: {
                    "observed_count": 0,
                    "pending_count": 0,
                    "missing_count": 0,
                    "mean_return_pct": None,
                    "win_rate_pct": None,
                    "triggered_count": 0,
                }
                for h in norm_horizons
            },
            gaps=[],
        )

    fetch_fn = fetcher or data_fetch
    gaps: list[Gap] = []

    cal_res = fetch_fn("trade_calendar", settings, start=plan_date, end=as_of_iso)
    gaps.extend(cal_res.gaps)
    future_days = sorted(
        {
            str(r["trade_date"])
            for r in cal_res.records
            if r.get("trade_date") and plan_date < str(r["trade_date"]) <= as_of_iso
        }
    )

    symbols = list(dict.fromkeys(c.symbol for c in plan.candidates))
    bar_map: dict[str, dict[str, dict[str, Any]]] = {}
    bar_source: str | None = None

    if future_days:
        bar_res = _fetch_bars(fetch_fn, settings, symbols, plan_date, as_of_iso)
        bar_source = bar_res.source
        gaps.extend(bar_res.gaps)
        for row in bar_res.records:
            raw_sym = row.get("symbol")
            td = row.get("trade_date")
            if not raw_sym or not td:
                continue
            try:
                sym = normalize_symbol(str(raw_sym))
            except ValueError:
                continue
            bar_map.setdefault(sym, {})[str(td)] = dict(row)

    draft_records: list[ObservationRecord] = []
    for cand in plan.candidates:
        sym_bars = bar_map.get(cand.symbol, {})
        base_bar = sym_bars.get(plan_date)

        entry_triggered: bool | None = None
        trigger_detail: str | None = None
        if future_days:
            t1_day = future_days[0]
            t1_bar = sym_bars.get(t1_day)
            if cand.max_entry_price is not None:
                if t1_bar is None or t1_bar.get("open") is None or t1_bar.get("low") is None:
                    entry_triggered = None
                    trigger_detail = f"T+1 ({t1_day}) 缺少开盘或最低价，无法核实是否触发最高买入价"
                else:
                    t1_open = float(t1_bar["open"])
                    t1_low = float(t1_bar["low"])
                    triggered = (
                        t1_open <= cand.max_entry_price + 1e-6
                        or t1_low <= cand.max_entry_price + 1e-6
                    )
                    entry_triggered = triggered
                    trigger_detail = (
                        f"T+1 ({t1_day}) 开盘 {t1_open:.2f} / 最低 {t1_low:.2f} "
                        f"{'触发' if triggered else '高于'} 最高可接受价 {cand.max_entry_price:.2f}"
                    )
            else:
                trigger_detail = "原计划未设定最高可接受买入价"
        else:
            trigger_detail = "尚未到达 T+1 交易日"

        for h in norm_horizons:
            if len(future_days) < h:
                base_px = (
                    float(base_bar["close"])
                    if base_bar and base_bar.get("close") is not None
                    else cand.reference_price
                )
                draft_records.append(
                    ObservationRecord(
                        run_id=archived.run_id,
                        symbol=cand.symbol,
                        horizon=h,
                        revision=1,
                        target_date=None,
                        status="pending",
                        base_price=base_px,
                        target_price=None,
                        return_pct=None,
                        entry_triggered=entry_triggered,
                        trigger_detail=trigger_detail,
                        missing_reason=f"尚未到达 T+{h} 交易日",
                        source=bar_source,
                        checked_at=checked_at,
                    )
                )
                continue

            target_day = future_days[h - 1]
            target_bar = sym_bars.get(target_day)
            if target_bar is None or target_bar.get("close") is None:
                base_px = (
                    float(base_bar["close"])
                    if base_bar and base_bar.get("close") is not None
                    else cand.reference_price
                )
                draft_records.append(
                    ObservationRecord(
                        run_id=archived.run_id,
                        symbol=cand.symbol,
                        horizon=h,
                        revision=1,
                        target_date=target_day,
                        status="missing",
                        base_price=base_px,
                        target_price=None,
                        return_pct=None,
                        entry_triggered=entry_triggered,
                        trigger_detail=trigger_detail,
                        missing_reason=f"{target_day} 缺少收盘价（可能停牌）",
                        source=bar_source,
                        checked_at=checked_at,
                    )
                )
                continue

            target_close = float(target_bar["close"])
            target_adj = target_bar.get("adj_factor")
            base_adj = base_bar.get("adj_factor") if base_bar else None
            base_close = (
                float(base_bar["close"])
                if base_bar and base_bar.get("close") is not None
                else None
            )

            detail_note = trigger_detail
            if base_close is not None and base_close > 0:
                if (
                    base_adj is not None
                    and target_adj is not None
                    and float(base_adj) > 0
                    and float(target_adj) > 0
                ):
                    ret_pct = round(
                        ((target_close * float(target_adj)) / (base_close * float(base_adj)) - 1.0) * 100.0,
                        4,
                    )
                else:
                    ret_pct = round((target_close / base_close - 1.0) * 100.0, 4)
                    detail_note = f"{detail_note}（缺少复权因子，按原始收盘价观察）" if detail_note else "按原始收盘价观察"
                base_px_used: float | None = base_close
                status = "observed"
                missing_reason = None
            elif cand.reference_price is not None and cand.reference_price > 0:
                base_px_used = float(cand.reference_price)
                ret_pct = round((target_close / base_px_used - 1.0) * 100.0, 4)
                status = "observed"
                missing_reason = None
                detail_note = (
                    f"{detail_note}（缺 {plan_date} 日线，回退原名单参考价 {base_px_used:.2f}）"
                    if detail_note
                    else f"回退原名单参考价 {base_px_used:.2f}"
                )
            else:
                base_px_used = None
                ret_pct = None
                status = "missing"
                missing_reason = f"{plan_date} 缺少基准收盘价与参考价"

            draft_records.append(
                ObservationRecord(
                    run_id=archived.run_id,
                    symbol=cand.symbol,
                    horizon=h,
                    revision=1,
                    target_date=target_day,
                    status=status,
                    base_price=base_px_used,
                    target_price=target_close if status == "observed" else None,
                    return_pct=ret_pct,
                    entry_triggered=entry_triggered,
                    trigger_detail=detail_note,
                    missing_reason=missing_reason,
                    source=bar_source,
                    checked_at=checked_at,
                )
            )

    revision = save_observations(settings, archived.run_id, draft_records)
    final_records = [
        ObservationRecord(
            run_id=r.run_id,
            symbol=r.symbol,
            horizon=r.horizon,
            revision=revision,
            target_date=r.target_date,
            status=r.status,
            base_price=r.base_price,
            target_price=r.target_price,
            return_pct=r.return_pct,
            entry_triggered=r.entry_triggered,
            trigger_detail=r.trigger_detail,
            missing_reason=r.missing_reason,
            source=r.source,
            checked_at=r.checked_at,
            disclaimer=r.disclaimer,
        )
        for r in draft_records
    ]

    summary_by_horizon: dict[int, dict[str, Any]] = {}
    for h in norm_horizons:
        bucket = [r for r in final_records if r.horizon == h]
        obs = [r for r in bucket if r.status == "observed" and r.return_pct is not None]
        pend = [r for r in bucket if r.status == "pending"]
        miss = [r for r in bucket if r.status == "missing"]
        triggered = [r for r in bucket if r.entry_triggered is True]
        mean_ret = round(sum(float(r.return_pct) for r in obs) / len(obs), 4) if obs else None
        win_rate = round(sum(1 for r in obs if float(r.return_pct) > 0) * 100.0 / len(obs), 2) if obs else None
        summary_by_horizon[h] = {
            "observed_count": len(obs),
            "pending_count": len(pend),
            "missing_count": len(miss),
            "mean_return_pct": mean_ret,
            "win_rate_pct": win_rate,
            "triggered_count": len(triggered),
        }

    return ReviewReport(
        run_id=archived.run_id,
        strategy_id=plan.strategy_id,
        as_of_date=as_of_iso,
        plan_date=plan_date,
        revision=revision,
        disclaimer=OBSERVATION_DISCLAIMER,
        horizons=norm_horizons,
        records=final_records,
        summary_by_horizon=summary_by_horizon,
        gaps=gaps,
    )
