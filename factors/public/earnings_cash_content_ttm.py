"""公开财报 PIT 因子：盈利现金含量（经营现金流净额 TTM ÷ 归母净利润 TTM）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "earnings_cash_content_ttm",
    "name": "盈利现金含量(TTM)",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("financial_ttm",),
    "required_fields": ("earnings_cash_content_ttm", "ocf_ttm", "net_profit_attr_p_ttm", "report_period", "ann_date"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "ratio",
    "description": "经营活动现金流净额 TTM 除以归母净利润 TTM（仅对盈利公司有意义，亏损公司标为缺数）",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """读取严格 PIT 盈利现金含量比率。"""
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
        ratio = fin.get("earnings_cash_content_ttm")
        if ratio is None:
            np_v = fin.get("net_profit_attr_p_ttm")
            reason = (
                "归母净利润 TTM 非正，盈利现金含量无定义"
                if np_v is not None and float(np_v) <= 0
                else "缺少经营现金流净额或归母净利润 TTM 数据"
            )
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=reason,
            )
            continue

        results[sym] = FactorValue(
            value=round(float(ratio), 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "ocf_ttm_cny": fin.get("ocf_ttm"),
                "net_profit_attr_p_ttm_cny": fin.get("net_profit_attr_p_ttm"),
                "report_period": fin.get("report_period"),
                "ann_date": str(ann_date),
            },
        )
    return results
