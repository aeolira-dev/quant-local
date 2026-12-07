"""公开股东 PIT 因子：未来 90 日已公告限售解禁占总股本比（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "upcoming_float_unlock_ratio_90d",
    "name": "未来90日限售解禁占总股本比",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("share_float",),
    "required_fields": ("upcoming_float_ratio_pct", "unlock_event_count", "latest_ann_date"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "未来90自然日内已公告限售股解禁占总股本比（%），严格仅按公告日 < 决策日聚合；仅全市场截面完整无截断时无解禁返回 0.0，缺数或报错一律返回 None",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """计算未来 90 日已公告限售解禁占总股本比（%）。"""
    ds = ctx.dataset_result("share_float")
    source = ds.source if ds is not None else None
    as_of = as_of_close_time(ctx.as_of_date)
    is_truncated = ds is not None and any(g.code == "POSSIBLY_TRUNCATED" for g in ds.gaps)
    has_valid_cross_section = (
        ds is not None
        and ds.status == "ok"
        and not ds.stale
        and not is_truncated
        and ctx.valid_dataset_count("share_float") > 0
    )
    results: dict[str, FactorValue] = {}

    for sym in universe:
        row = ctx.share_float(sym)
        if row is not None:
            ann_date = row.get("latest_ann_date") or row.get("ann_date")
            if not ann_date or str(ann_date) >= ctx.as_of_date:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason=f"限售解禁公告日({ann_date})未早于交易日 {ctx.as_of_date}",
                )
                continue
            if is_truncated:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason="限售解禁全市场分页可能截断，无法确认未来 90 日解禁聚合完整",
                )
                continue
            ratio = row.get("upcoming_float_ratio_pct")
            if ratio is None:
                results[sym] = FactorValue(
                    value=None,
                    unit=META["unit"],
                    as_of=as_of,
                    source=source,
                    missing_reason="限售解禁记录缺少未来窗口解禁占总股本比例字段",
                )
                continue

            results[sym] = FactorValue(
                value=round(float(ratio), 6),
                unit=META["unit"],
                as_of=as_of,
                source=source,
                details={
                    "unlock_event_count": row.get("unlock_event_count"),
                    "upcoming_float_shares": row.get("upcoming_float_shares"),
                    "next_float_date": row.get("next_float_date"),
                    "latest_ann_date": str(ann_date),
                    "window_days": row.get("window_days", 90),
                },
            )
            continue

        pit_reason = ctx.pit_rejected_reason("share_float", sym)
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
                    "unlock_event_count": 0,
                    "upcoming_float_shares": 0.0,
                    "next_float_date": None,
                    "latest_ann_date": None,
                    "window_days": 90,
                },
            )
        else:
            if ds is None:
                reason = f"未加载 {ctx.as_of_date} 限售解禁全市场截面数据"
            elif is_truncated:
                reason = "限售解禁全市场截面存在分页截断(POSSIBLY_TRUNCATED)，禁止将未命中标的视作零解禁"
            elif ds.status != "ok":
                reason = f"限售解禁全市场截面状态异常({ds.status})，禁止将未命中标的视作零解禁"
            else:
                reason = f"缺少截止 {ctx.as_of_date} 前有效 PIT 限售解禁全市场截面记录"
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=reason,
            )
    return results
