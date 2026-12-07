"""公开基础因子：20日均成交额。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {
    "id": "amount_mean_20d",
    "name": "20日均成交额",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_bars",),
    "required_fields": ("amount",),
    "warmup_days": 20,
    "depends_on": (),
    "unit": "CNY",
    "description": "近20个交易日成交额算术均值（人民币元）",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的计算近 20 个交易日平均成交额，窗口内任一日缺失则标明原因。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        window, err = require_daily_window(ctx, sym, 20, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        if any(bar.get("amount") is None for bar in window):
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="近 20 个交易日存在成交额缺失",
            )
            continue

        val = sum(float(bar["amount"]) for bar in window) / 20.0
        results[sym] = FactorValue(
            value=val,
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "start_date": window[0]["trade_date"],
                "end_date": window[-1]["trade_date"],
                "bars_used": 20,
            },
        )
    return results
