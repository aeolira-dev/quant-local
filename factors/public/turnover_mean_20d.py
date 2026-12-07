"""公开基础因子：20日平均换手率（基于 20 个连续有效交易日 daily_metrics.turnover_rate）。"""

from __future__ import annotations

import math

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "turnover_mean_20d",
    "name": "20日平均换手率",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_metrics",),
    "required_fields": ("turnover_rate",),
    "warmup_days": 20,
    "depends_on": (),
    "unit": "%",
    "description": "近20个连续有效交易日换手率算术均值（%）；停牌、缺数或不足20日显式标明原因，绝不填零",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的计算近 20 个连续有效交易日的平均换手率（%）。"""
    dm_ds = ctx.dataset_result("daily_metrics")
    source = dm_ds.source if dm_ds is not None else None
    as_of = as_of_close_time(ctx.as_of_date)
    expected_days = ctx.metrics_window_days[-20:] if len(ctx.metrics_window_days) >= 20 else ()
    results: dict[str, FactorValue] = {}

    for sym in universe:
        hist = ctx.metrics_history(sym)
        if not hist:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"缺少截止 {ctx.as_of_date} 的日线换手率历史数据",
            )
            continue

        by_day: dict[str, float] = {}
        invalid_day: str | None = None
        for row in hist:
            td = str(row.get("trade_date") or "")
            if not td or td > ctx.as_of_date:
                continue
            raw_to = row.get("turnover_rate")
            if raw_to is None or isinstance(raw_to, bool):
                invalid_day = td
                continue
            val = float(raw_to)
            if not math.isfinite(val) or val <= 0.0:
                invalid_day = td
                continue
            by_day[td] = val

        if ctx.as_of_date not in by_day:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"截止日 {ctx.as_of_date} 停牌或缺少有效换手率（turnover_rate）",
            )
            continue

        if expected_days:
            missing_in_win = [d for d in expected_days if d not in by_day]
            if missing_in_win:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason=(
                        f"近 20 个交易日存在停牌或换手率缺失（缺失 {len(missing_in_win)} 日，如 {missing_in_win[0]}）"
                    ),
                )
                continue
            used_days = list(expected_days)
            vals = [by_day[d] for d in used_days]
        else:
            sorted_days = sorted(by_day)
            if len(sorted_days) < 20:
                reason = (
                    f"近 20 日窗口存在无效或零换手记录（如 {invalid_day}），有效仅 {len(sorted_days)} 日"
                    if invalid_day is not None
                    else f"有效换手率不足 20 个交易日（仅 {len(sorted_days)} 日）"
                )
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason=reason,
                )
                continue
            used_days = sorted_days[-20:]
            vals = [by_day[d] for d in used_days]

        mean_val = round(sum(vals) / 20.0, 6)
        results[sym] = FactorValue(
            value=mean_val,
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "start_date": used_days[0],
                "end_date": used_days[-1],
                "days_used": 20,
            },
        )
    return results
