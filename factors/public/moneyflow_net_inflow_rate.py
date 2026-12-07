"""公开基础因子：主力资金净流入占比（东财盘后口径）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "moneyflow_net_inflow_rate",
    "name": "主力资金净流入占比",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("stock_moneyflow",),
    "required_fields": ("net_inflow", "net_inflow_rate"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "当日主力资金净流入占成交额百分比（附带净流入人民币元明细，缺数不填零）",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的读取截止日主力资金净流入占比，缺数或日期不匹配时显式标注原因。"""
    ds = ctx.dataset_result("stock_moneyflow")
    source = ds.source if ds is not None else None
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        row = ctx.stock_moneyflow(sym)
        if row is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"缺少 {ctx.as_of_date} 东财主力资金流数据",
            )
            continue
        td = row.get("trade_date")
        if td is not None and str(td) != ctx.as_of_date:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"主力资金流日期 {td} 与截止日 {ctx.as_of_date} 不一致",
            )
            continue
        rate = row.get("net_inflow_rate")
        net_amt = row.get("net_inflow")
        if rate is None or net_amt is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="主力资金净流入额或净占比字段缺失",
            )
            continue

        results[sym] = FactorValue(
            value=float(rate),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "trade_date": ctx.as_of_date,
                "net_inflow_cny": float(net_amt),
                "elg_net_inflow_cny": (
                    float(row["elg_net_inflow"]) if row.get("elg_net_inflow") is not None else None
                ),
                "lg_net_inflow_cny": (
                    float(row["lg_net_inflow"]) if row.get("lg_net_inflow") is not None else None
                ),
            },
        )
    return results
