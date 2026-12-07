"""公开基础因子：12-1 月中期动量（过去 252 个交易日累计涨跌幅，剔除最近 21 个交易日）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {
    "id": "momentum_12_1",
    "name": "12-1月中期动量",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_bars",),
    "required_fields": ("close", "adj_factor"),
    "warmup_days": 253,
    "depends_on": (),
    "unit": "%",
    "description": "t-252 至 t-21 交易日复权收盘价累计收益率（剔除近1个月短线反转噪音），缺数显式返回原因绝不填零",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的计算 12-1 月复权动量收益率（%），不足 253 个有效交易日显式标缺。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        window, err = require_daily_window(ctx, sym, 253, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        b_start, b_skip = window[0], window[-22]
        c_start, a_start = b_start.get("close"), b_start.get("adj_factor")
        c_skip, a_skip = b_skip.get("close"), b_skip.get("adj_factor")
        if (
            c_start is None
            or a_start is None
            or c_skip is None
            or a_skip is None
            or float(c_start) <= 0
            or float(a_start) <= 0
            or float(c_skip) <= 0
            or float(a_skip) <= 0
        ):
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="计算区间端点缺少有效收盘价或复权因子",
            )
            continue

        val = ((float(c_skip) * float(a_skip)) / (float(c_start) * float(a_start)) - 1.0) * 100.0
        results[sym] = FactorValue(
            value=val,
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "start_date": b_start["trade_date"],
                "end_date": b_skip["trade_date"],
                "bars_used": 253,
            },
        )
    return results
