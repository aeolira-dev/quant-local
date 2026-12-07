"""公开基础因子：20日复权收益率。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {
    "id": "ret_20d",
    "name": "20日复权收益率",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_bars",),
    "required_fields": ("close", "adj_factor"),
    "warmup_days": 21,
    "depends_on": (),
    "unit": "%",
    "description": "近20个交易日复权收盘价累计涨跌幅（使用相对后复权因子计算）",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的计算 20 日复权收益率，缺数显式返回原因，绝不填零。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        window, err = require_daily_window(ctx, sym, 21, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        b_prev, b_now = window[0], window[-1]
        c_prev, a_prev = b_prev.get("close"), b_prev.get("adj_factor")
        c_now, a_now = b_now.get("close"), b_now.get("adj_factor")
        if (
            c_prev is None
            or a_prev is None
            or c_now is None
            or a_now is None
            or float(c_prev) <= 0
            or float(a_prev) <= 0
            or float(c_now) <= 0
            or float(a_now) <= 0
        ):
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="计算区间端点缺少有效收盘价或复权因子",
            )
            continue

        val = ((float(c_now) * float(a_now)) / (float(c_prev) * float(a_prev)) - 1.0) * 100.0
        results[sym] = FactorValue(
            value=val,
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "start_date": b_prev["trade_date"],
                "end_date": b_now["trade_date"],
                "bars_used": 21,
            },
        )
    return results
