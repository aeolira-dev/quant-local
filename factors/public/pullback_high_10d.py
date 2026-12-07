"""公开基础因子：距近 10 日复权最高价回撤幅度（%）。"""

from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {
    "id": "pullback_high_10d",
    "name": "距10日高点回撤",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_bars",),
    "required_fields": ("high", "close", "adj_factor"),
    "warmup_days": 10,
    "depends_on": (),
    "unit": "%",
    "description": "截止日后复权收盘价相对近 10 个交易日后复权最高价的回撤百分比（<= 0）",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """计算距近 10 日复权高点回撤百分比，用于衡量强势股分歧回踩幅度。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        window, err = require_daily_window(ctx, sym, 10, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None

        adj_highs: list[float] = []
        missing_reason: str | None = None
        for bar in window:
            h = bar.get("high")
            c = bar.get("close")
            af = bar.get("adj_factor")
            if h is None or float(h) <= 0 or c is None or float(c) <= 0 or af is None or float(af) <= 0:
                missing_reason = f"交易日 {bar.get('trade_date')} 最高价、收盘价或复权因子缺失"
                break
            adj_highs.append(float(h) * float(af))

        if missing_reason is not None:
            results[sym] = FactorValue(
                value=None,
                unit=META["unit"],
                as_of=as_of,
                source=source,
                missing_reason=missing_reason,
            )
            continue

        peak_adj = max(adj_highs)
        latest = window[-1]
        close_adj = float(latest["close"]) * float(latest["adj_factor"])
        pullback_pct = (close_adj / peak_adj - 1.0) * 100.0
        results[sym] = FactorValue(
            value=round(pullback_pct, 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "start_date": str(window[0]["trade_date"]),
                "end_date": str(window[-1]["trade_date"]),
            },
        )
    return results
