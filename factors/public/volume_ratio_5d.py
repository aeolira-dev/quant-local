"""公开基础因子：5日量比（当日成交量 / 前5日均成交量）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {
    "id": "volume_ratio_5d",
    "name": "5日量比",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_bars",),
    "required_fields": ("volume",),
    "warmup_days": 6,
    "depends_on": (),
    "unit": "ratio",
    "description": "当日成交量与前5个交易日平均成交量之比（衡量放量承接与资金活跃度）",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的计算 5 日量比，窗口内成交量缺失或前 5 日均量为 0 时显式标明缺数。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        window, err = require_daily_window(ctx, sym, 6, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None

        prior = window[:5]
        cur = window[-1]
        if cur.get("volume") is None or any(bar.get("volume") is None for bar in prior):
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="近 6 个交易日存在成交量缺失",
            )
            continue

        cur_vol = float(cur["volume"])
        prior_mean = sum(float(bar["volume"]) for bar in prior) / 5.0
        if cur_vol < 0 or prior_mean <= 0:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="前 5 个交易日均成交量非正，无法计算量比",
            )
            continue

        val = cur_vol / prior_mean
        results[sym] = FactorValue(
            value=val,
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "start_date": prior[0]["trade_date"],
                "end_date": cur["trade_date"],
                "bars_used": 6,
            },
        )
    return results
