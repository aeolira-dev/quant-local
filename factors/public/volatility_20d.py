"""公开基础因子：20 日复权日收益率波动率（%，样本标准差）。"""

from __future__ import annotations

import math

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {
    "id": "volatility_20d",
    "name": "20日收益波动率",
    "version": "1.0.0",
    "visibility": "public",
    "required_datasets": ("daily_bars",),
    "required_fields": ("close", "adj_factor"),
    "warmup_days": 21,
    "depends_on": (),
    "unit": "%",
    "description": "近 20 个交易日后复权日收益率的样本标准差（百分比），用于过滤极端高波标的",
}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """计算近 20 日后复权日收益率样本标准差（%）。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {}

    for sym in universe:
        window, err = require_daily_window(ctx, sym, 21, META["unit"])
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

        rets = [
            (adj_closes[i] / adj_closes[i - 1] - 1.0) * 100.0
            for i in range(1, len(adj_closes))
        ]
        mean_r = sum(rets) / len(rets)
        var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        vol_pct = math.sqrt(var)
        results[sym] = FactorValue(
            value=round(vol_pct, 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={
                "start_date": str(window[1]["trade_date"]),
                "end_date": str(window[-1]["trade_date"]),
                "mean_daily_return_pct": round(mean_r, 4),
            },
        )
    return results
