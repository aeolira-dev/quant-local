"""公开日线基础因子共用的前置校验与截止时间辅助函数。"""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any

from core.market import SHANGHAI
from core.models import FactorValue
from factors.engine import FactorContext


def as_of_close_time(as_of_date: str) -> datetime:
    """将业务日期转为上海收盘时间 15:00。"""
    return datetime.combine(date.fromisoformat(as_of_date), time(15, 0), tzinfo=SHANGHAI)


def daily_bars_source(ctx: FactorContext) -> str | None:
    """获取日线数据集的实际来源名称。"""
    ds = ctx.dataset_result("daily_bars")
    return ds.source if ds is not None else None


def require_daily_window(
    ctx: FactorContext,
    symbol: str,
    min_bars: int,
    unit: str,
) -> tuple[list[dict[str, Any]] | None, FactorValue | None]:
    """校验标的在截止日有效且满足最小交易日数，不足时返回显式缺数 FactorValue。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    bars = ctx.bars(symbol)
    if not bars:
        return None, FactorValue(
            value=None,
            unit=unit,
            as_of=as_of,
            source=source,
            missing_reason="缺少日线行情数据",
        )
    latest_date = str(bars[-1]["trade_date"])
    if latest_date != ctx.as_of_date:
        return None, FactorValue(
            value=None,
            unit=unit,
            as_of=as_of,
            source=source,
            missing_reason=f"标的在 {ctx.as_of_date} 无有效行情（可能停牌，最新日线 {latest_date}）",
        )
    if len(bars) < min_bars:
        return None, FactorValue(
            value=None,
            unit=unit,
            as_of=as_of,
            source=source,
            missing_reason=f"历史交易日不足 {min_bars} 日（当前仅 {len(bars)} 日）",
        )
    return bars[-min_bars:], None
