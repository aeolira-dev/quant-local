"""公开股东 PIT 因子：中登周报股权质押占总股本比（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "equity_pledge_ratio",
    "name": "股权质押占总股本比",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("equity_pledge",),
    "required_fields": ("pledge_ratio", "end_date", "effective_date"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "中登周报（pledge_stat）股权质押占总股本比（%），强制保守发布滞后生效；仅全市场截面完整无截断时未上榜在市股返回 0.0，缺数或报错一律返回 None",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """计算严格 PIT 中登周报股权质押占总股本比（%）。"""
    ds = ctx.dataset_result("equity_pledge")
    source = ds.source if ds is not None else None
    as_of = as_of_close_time(ctx.as_of_date)
    is_truncated = ds is not None and any(g.code == "POSSIBLY_TRUNCATED" for g in ds.gaps)
    has_valid_cross_section = (
        ds is not None
        and ds.status == "ok"
        and not ds.stale
        and not is_truncated
        and ctx.valid_dataset_count("equity_pledge") > 0
    )
    results: dict[str, FactorValue] = {}

    for sym in universe:
        row = ctx.equity_pledge(sym)
        if row is not None:
            eff_date = row.get("effective_date")
            if not eff_date or str(eff_date) > ctx.as_of_date:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason=f"股权质押周报生效日({eff_date})晚于交易日 {ctx.as_of_date}",
                )
                continue
            ratio = row.get("pledge_ratio")
            if ratio is None:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason="股权质押记录缺少质押占总股本比例字段",
                )
                continue

            results[sym] = FactorValue(
                value=round(float(ratio), 6),
                unit=META["unit"],
                as_of=as_of,
                source=source,
                details={
                    "end_date": row.get("end_date"),
                    "effective_date": str(eff_date),
                    "pledge_count": row.get("pledge_count"),
                    "unrest_pledge_shares": row.get("unrest_pledge"),
                    "rest_pledge_shares": row.get("rest_pledge"),
                    "total_share": row.get("total_share"),
                    "unreported_as_zero_pledge": False,
                },
            )
            continue

        pit_reason = ctx.pit_rejected_reason("equity_pledge", sym)
        if pit_reason:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=pit_reason,
            )
            continue

        if has_valid_cross_section:
            results[sym] = FactorValue(
                value=0.0,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                details={
                    "unreported_as_zero_pledge": True,
                    "pledge_count": 0,
                },
            )
        else:
            if ds is None:
                reason = f"未加载 {ctx.as_of_date} 股权质押周报全市场截面数据"
            elif is_truncated:
                reason = "股权质押周报全市场截面存在分页截断(POSSIBLY_TRUNCATED)，禁止将未上榜标的视作零质押"
            elif ds.status != "ok":
                reason = f"股权质押周报全市场截面状态异常({ds.status})，禁止将未上榜标的视作零质押"
            else:
                reason = f"缺少截止 {ctx.as_of_date} 已生效的 PIT 股权质押周报全市场截面记录"
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=reason,
            )
    return results
