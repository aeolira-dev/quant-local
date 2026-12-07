"""公开基础因子：20日复权均线乖离率。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {
    "id": "ma20_bias",
    "name": "20日复权均线乖离率",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_bars",),
    "required_fields": ("close", "adj_factor"),
    "warmup_days": 20,
    "depends_on": (),
    "unit": "%",
    "description": "当日复权收盘价相对20日复权均线的偏离百分比",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的计算 20 日复权均线乖离率，窗口内缺收盘价或复权因子则返回缺数原因。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        window, err = require_daily_window(ctx, sym, 20, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None

        adj_closes: list[float] = []
        valid = True
        for bar in window:
            c, a = bar.get("close"), bar.get("adj_factor")
            if c is None or a is None or float(c) <= 0 or float(a) <= 0:
                valid = False
                break
            adj_closes.append(float(c) * float(a))

        if not valid:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason="近 20 个交易日存在收盘价或复权因子缺失",
            )
            continue

        ma20 = sum(adj_closes) / 20.0
        val = (adj_closes[-1] / ma20 - 1.0) * 100.0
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
