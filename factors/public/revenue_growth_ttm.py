"""公开财报 PIT 因子：营业收入同比增速（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "revenue_growth_ttm",
    "name": "营业收入同比增速",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("financial_ttm",),
    "required_fields": ("revenue_yoy", "report_period", "ann_date"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "严格 PIT 最新已披露报告期营业收入同比增长率（%）",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """读取严格 PIT 营业收入同比增速（%）。"""
    ds = ctx.dataset_result("financial_ttm")
    source = ds.source if ds is not None else None
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        fin = ctx.financial_ttm(sym)
        if fin is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"缺少截止 {ctx.as_of_date} 前已披露的 PIT 财报 TTM 数据",
            )
            continue
        ann_date = fin.get("ann_date")
        if not ann_date or str(ann_date) >= ctx.as_of_date:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"财报公告日({ann_date})未早于交易日 {ctx.as_of_date}",
            )
            continue
        yoy = fin.get("revenue_yoy")
        if yoy is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="缺少最新报告期营业收入同比增速",
            )
            continue

        results[sym] = FactorValue(
            value=round(float(yoy), 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "report_period": fin.get("report_period"),
                "ann_date": str(ann_date),
            },
        )
    return results
