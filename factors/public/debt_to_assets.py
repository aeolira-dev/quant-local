"""公开财报 PIT 因子：资产负债率（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "debt_to_assets",
    "name": "资产负债率",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("financial_ttm",),
    "required_fields": ("debt_to_assets", "report_period", "ann_date"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "严格 PIT 最新已披露报告期总负债占总资产百分比（%），用于排查高杠杆风险",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """读取严格 PIT 资产负债率（%）。"""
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
        d2a = fin.get("debt_to_assets")
        if d2a is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="缺少最新报告期资产负债率数据",
            )
            continue

        results[sym] = FactorValue(
            value=round(float(d2a), 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "report_period": fin.get("report_period"),
                "ann_date": str(ann_date),
            },
        )
    return results
