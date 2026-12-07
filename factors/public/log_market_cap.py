"""公开基础因子：总市值自然对数（ln(总市值元)）。"""

from __future__ import annotations

import math

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "log_market_cap",
    "name": "对数总市值",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_metrics",),
    "required_fields": ("total_mv",),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "ratio",
    "description": "当日总市值（人民币元）的自然对数，用于规模分层与市值风控",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """计算总市值自然对数，同时在明细保留人民币元总市值。"""
    ds = ctx.dataset_result("daily_metrics")
    source = ds.source if ds is not None else None
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        row = ctx.metrics(sym)
        if row is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"缺少 {ctx.as_of_date} 日线市值指标数据",
            )
            continue
        td = row.get("trade_date")
        if td is not None and str(td) != ctx.as_of_date:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"日线市值指标日期 {td} 与截止日 {ctx.as_of_date} 不一致",
            )
            continue
        mv = row.get("total_mv")
        if mv is None or float(mv) <= 0:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="总市值缺失或非正",
            )
            continue

        mv_val = float(mv)
        results[sym] = FactorValue(
            value=round(math.log(mv_val), 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={"total_mv_cny": round(mv_val, 2), "trade_date": ctx.as_of_date},
        )
    return results
