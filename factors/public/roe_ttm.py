"""公开财报 PIT 因子：净资产收益率 TTM（ROE TTM，%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "roe_ttm",
    "name": "净资产收益率(ROE TTM)",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("financial_ttm",),
    "required_fields": ("roe_ttm", "report_period", "ann_date"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "严格 PIT 归母净利润 TTM 除以平均归母净资产（%），公告日须早于决策日",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """读取截止日可用 PIT 财报 ROE TTM（%）。"""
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
        roe_val = fin.get("roe_ttm")
        if roe_val is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="缺少归母净利润 TTM 或有效归母净资产，无法计算 ROE TTM",
            )
            continue

        results[sym] = FactorValue(
            value=round(float(roe_val), 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "report_period": fin.get("report_period"),
                "ann_date": str(ann_date),
            },
        )
    return results
