"""公开基础因子：60 日复权均线乖离率（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {
    "id": "ma60_bias",
    "name": "60日均线乖离率",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_bars",),
    "required_fields": ("close", "adj_factor"),
    "warmup_days": 60,
    "depends_on": (),
    "unit": "%",
    "description": "近 60 个交易日后复权收盘价相对 60 日复权均线的偏离百分比",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """计算 60 日复权均线乖离率，缺数、停牌或复权因子无效时显式返回原因。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        window, err = require_daily_window(ctx, sym, 60, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None

        adj_closes: list[float] = []
        missing_reason: str | None = None
        for bar in window:
            c = bar.get("close")
            af = bar.get("adj_factor")
            if c is None or float(c) <= 0 or af is None or float(af) <= 0:
                missing_reason = f"交易日 {bar.get('trade_date')} 收盘价或复权因子缺失"
                break
            adj_closes.append(float(c) * float(af))

        if missing_reason is not None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=missing_reason,
            )
            continue

        ma60 = sum(adj_closes) / 60.0
        bias_pct = (adj_closes[-1] / ma60 - 1.0) * 100.0
        results[sym] = FactorValue(
            value=round(bias_pct, 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "start_date": str(window[0]["trade_date"]),
                "end_date": str(window[-1]["trade_date"]),
                "window_bars": 60,
            },
        )
    return results
