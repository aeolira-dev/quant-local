"""公开股东 PIT 因子：近 90 日已公告重要股东净增减持占流通股比（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "holder_net_trade_ratio_90d",
    "name": "近90日股东净增减持占比",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("holder_trade",),
    "required_fields": ("net_trade_ratio_pct", "event_count", "latest_ann_date"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "近90自然日已公告重要股东净增减持占流通股比（%），严格仅按公告日 < 决策日聚合；仅全市场截面完整无截断时无事件返回 0.0，缺数或报错一律返回 None",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """计算近 90 日已公告重要股东净增减持占流通股比（%）。"""
    ds = ctx.dataset_result("holder_trade")
    source = ds.source if ds is not None else None
    as_of = as_of_close_time(ctx.as_of_date)
    is_truncated = ds is not None and any(g.code == "POSSIBLY_TRUNCATED" for g in ds.gaps)
    has_valid_cross_section = (
        ds is not None
        and ds.status == "ok"
        and not ds.stale
        and not is_truncated
        and ctx.valid_dataset_count("holder_trade") > 0
    )
    results: dict[str, FactorValue] = {}

    for sym in universe:
        row = ctx.holder_trade(sym)
        if row is not None:
            ann_date = row.get("latest_ann_date") or row.get("ann_date")
            if not ann_date or str(ann_date) >= ctx.as_of_date:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason=f"股东增减持公告日({ann_date})未早于交易日 {ctx.as_of_date}",
                )
                continue
            if is_truncated:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason="重要股东增减持全市场分页可能截断，无法确认 90 日聚合完整",
                )
                continue
            ratio = row.get("net_trade_ratio_pct")
            if ratio is None:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason="重要股东增减持记录缺少净增减持占流通股比字段",
                )
                continue

            results[sym] = FactorValue(
                value=round(float(ratio), 6),
                unit=META["unit"],
                as_of=as_of,
                source=source,
                details={
                    "event_count": row.get("event_count"),
                    "increase_count": row.get("increase_count"),
                    "decrease_count": row.get("decrease_count"),
                    "net_trade_shares": row.get("net_trade_shares"),
                    "latest_ann_date": str(ann_date),
                    "window_days": row.get("window_days", 90),
                },
            )
            continue

        pit_reason = ctx.pit_rejected_reason("holder_trade", sym)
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
                    "event_count": 0,
                    "increase_count": 0,
                    "decrease_count": 0,
                    "net_trade_shares": 0.0,
                    "latest_ann_date": None,
                    "window_days": 90,
                },
            )
        else:
            if ds is None:
                reason = f"未加载 {ctx.as_of_date} 重要股东增减持全市场截面数据"
            elif is_truncated:
                reason = "重要股东增减持全市场截面存在分页截断(POSSIBLY_TRUNCATED)，禁止将未命中标的视作零事件"
            elif ds.status != "ok":
                reason = f"重要股东增减持全市场截面状态异常({ds.status})，禁止将未命中标的视作零事件"
            else:
                reason = f"缺少截止 {ctx.as_of_date} 前有效 PIT 重要股东增减持全市场截面记录"
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=reason,
            )
    return results
