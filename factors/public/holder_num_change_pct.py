"""公开股东 PIT 因子：股东户数环比变化率（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time

META = {
    "id": "holder_num_change_pct",
    "name": "股东户数环比变化率",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("shareholder_count",),
    "required_fields": (
        "holder_num",
        "prev_holder_num",
        "holder_num_change_pct",
        "end_date",
        "ann_date",
    ),
    "warmup_days": 1,
    "depends_on": (),
    "unit": "%",
    "description": "严格 PIT 最新已公告股东户数较上期变化率（%），公告日须早于决策日，任一期缺数或上期非正返回 None 绝不填零",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """读取截止日可用 PIT 股东户数环比变化率（%）。"""
    ds = ctx.dataset_result("shareholder_count")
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
                missing_reason="股东户数数据分页可能截断(POSSIBLY_TRUNCATED)，无法确保最新期与上期修订完整",
            )
            continue

        row = ctx.shareholder_count(sym)
        if row is None:
            pit_reason = ctx.pit_rejected_reason("shareholder_count", sym)
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=pit_reason or f"缺少截止 {ctx.as_of_date} 前已披露的 PIT 股东户数数据",
            )
            continue

        ann_date = row.get("ann_date")
        if not ann_date or str(ann_date) >= ctx.as_of_date:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=f"股东户数公告日({ann_date})未早于交易日 {ctx.as_of_date}",
            )
            continue

        holder_num = row.get("holder_num")
        prev_holder_num = row.get("prev_holder_num")
        if holder_num is None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="最新期股东户数为空，无法计算环比变化率",
            )
            continue
        if prev_holder_num is None or float(prev_holder_num) <= 0:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="缺少有效上期股东户数（或上期户数非正），无法计算环比变化率",
            )
            continue

        chg = row.get("holder_num_change_pct")
        if chg is None:
            val = round(((float(holder_num) - float(prev_holder_num)) / float(prev_holder_num)) * 100.0, 6)
        else:
            val = round(float(chg), 6)

        results[sym] = FactorValue(
            value=val,
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "holder_num": int(holder_num),
                "prev_holder_num": int(prev_holder_num),
                "end_date": row.get("end_date"),
                "prev_end_date": row.get("prev_end_date"),
                "ann_date": str(ann_date),
            },
        )
    return results
