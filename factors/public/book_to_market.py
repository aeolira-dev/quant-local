"""公开基础因子：账面市值比（B/M = 1 / PB）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "book_to_market",
    "name": "账面市值比(1/PB)",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_metrics",),
    "required_fields": ("pb",),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "ratio",
    "description": "市净率倒数（1 / PB），PB <= 0 或缺失时显式标注缺数",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的读取截止日 PB 并计算账面市值比 1/PB。"""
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
                missing_reason=f"缺少 {ctx.as_of_date} 日线估值指标数据",
            )
            continue
        td = row.get("trade_date")
        if td is not None and str(td) != ctx.as_of_date:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"日线估值指标日期 {td} 与截止日 {ctx.as_of_date} 不一致",
            )
            continue
        pb = row.get("pb")
        if pb is None or float(pb) <= 0:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="市净率 PB 缺失或非正（可能净资产为负）",
            )
            continue

        pb_val = float(pb)
        results[sym] = FactorValue(
            value=round(1.0 / pb_val, 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={"pb": round(pb_val, 4), "trade_date": ctx.as_of_date},
        )
    return results
