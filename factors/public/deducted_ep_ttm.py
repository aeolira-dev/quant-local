"""公开财报 PIT 因子：扣非盈利收益率（扣非 E/P = 扣非归母净利润 TTM ÷ 总市值，%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "deducted_ep_ttm",
    "name": "扣非盈利收益率(E/P)",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("financial_ttm", "daily_metrics"),
    "required_fields": ("deducted_profit_ttm", "report_period", "ann_date", "total_mv"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "严格 PIT 扣非归母净利润(TTM)除以当日总市值（%），保留零利润与负利润，缺数不填零",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按 PIT 财报 TTM 扣非归母净利润与当日总市值计算扣非 E/P（%）。"""
    fin_ds = ctx.dataset_result("financial_ttm")
    dm_ds = ctx.dataset_result("daily_metrics")
    source = fin_ds.source if fin_ds is not None else (dm_ds.source if dm_ds is not None else None)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        fin = ctx.financial_ttm(sym)
        dm = ctx.metrics(sym)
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
                missing_reason=f"财报公告日({ann_date})未早于交易日 {ctx.as_of_date}，按防未来函数规则不可用",
            )
            continue
        ded_profit = fin.get("deducted_profit_ttm")
        if ded_profit is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="缺少扣非归母净利润 TTM 完整拼装期数",
            )
            continue
        if dm is None or dm.get("total_mv") is None or float(dm["total_mv"]) <= 0:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"缺少 {ctx.as_of_date} 有效总市值，无法计算扣非 E/P",
            )
            continue

        profit_cny = float(ded_profit)
        mv_cny = float(dm["total_mv"])
        ep_pct = (profit_cny / mv_cny) * 100.0
        results[sym] = FactorValue(
            value=round(ep_pct, 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "deducted_profit_ttm_cny": round(profit_cny, 2),
                "total_mv_cny": round(mv_cny, 2),
                "report_period": fin.get("report_period"),
                "ann_date": str(ann_date),
            },
        )
    return results
