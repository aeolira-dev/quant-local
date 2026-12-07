"""公开股东 PIT 因子：前十大流通股东合计占流通股比（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "top10_float_ratio",
    "name": "前十大流通股东合计占比",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("top10_holders",),
    "required_fields": ("top10_float_ratio", "end_date", "ann_date"),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "严格 PIT 最新已公告前十大流通股东合计占流通股比（%），公告日须早于决策日，缺数不填零",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """读取截止日可用 PIT 前十大流通股东合计占流通股比（%）。"""
    ds = ctx.dataset_result("top10_holders")
    source = ds.source if ds is not None else None
    as_of = as_of_close_time(ctx.as_of_date)
    is_truncated = ds is not None and any(g.code == "POSSIBLY_TRUNCATED" for g in ds.gaps)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        if is_truncated:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="前十大股东数据分页可能截断(POSSIBLY_TRUNCATED)，无法确保前十大股东聚合完整",
            )
            continue

        row = ctx.top10_holders(sym)
        if row is None:
            pit_reason = ctx.pit_rejected_reason("top10_holders", sym)
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=pit_reason or f"缺少截止 {ctx.as_of_date} 前已披露的 PIT 前十大股东数据",
            )
            continue

        ann_date = row.get("ann_date")
        if not ann_date or str(ann_date) >= ctx.as_of_date:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"前十大股东公告日({ann_date})未早于交易日 {ctx.as_of_date}",
            )
            continue

        ratio = row.get("top10_float_ratio")
        if ratio is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="前十大流通股东合计占流通股比字段缺失",
            )
            continue

        results[sym] = FactorValue(
            value=round(float(ratio), 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "end_date": row.get("end_date"),
                "ann_date": str(ann_date),
                "top10_hold_ratio": row.get("top10_hold_ratio"),
                "top10_float_ratio_change": row.get("top10_float_ratio_change"),
                "top10_hold_shares": row.get("top10_hold_shares"),
                "holder_record_count": row.get("holder_record_count"),
                "scope": row.get("scope"),
            },
        )
    return results
