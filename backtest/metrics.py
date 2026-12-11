"""历史回测标准绩效指标、结果契约与归档（纯标准库，绝不触碰 runs/ 与 accounts/）。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import threading
import time as time_mod
from typing import Any, Mapping, Sequence

from core.config import Settings
from core.market import SHANGHAI, now_shanghai
from core.models import Gap

TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE_ANNUAL = 0.02
DEFAULT_COMPARISON_BENCHMARKS: tuple[tuple[str, str], ...] = (
    ("000300.SH", "沪深300"),
    ("000852.SH", "中证1000"),
    ("000688.SH", "科创50"),
    ("H00300.CSI", "沪深300全收益"),
    ("H00852.CSI", "中证1000全收益"),
)
PRICE_INDEX_RETURN_BASIS_NOTE = (
    "价格指数（不含分红再投资；策略账户含分红现金，长周期超额可能偏乐观约1.5%-2%/年）"
)
TOTAL_RETURN_INDEX_RETURN_BASIS_NOTE = (
    "全收益指数（含分红再投资，与含分红策略账户同口径）"
)
_TOTAL_RETURN_NAME_RE = re.compile(r"(?<![A-Za-z])TR(?![A-Za-z])", re.IGNORECASE)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")

BACKTEST_BASE_DISCLAIMER = (
    "历史回测结果仅用于策略研发与边界检验，不构成投资建议，且不能替代前向模拟验证或实盘表现。"
)


def _ensure_tz(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


@dataclass(frozen=True)
class BacktestTradeRecord:
    """回测撮合成交或拒单流水记录（金额为整数分）。"""

    trading_day: str
    symbol: str
    side: str
    requested_shares: int
    filled_shares: int
    raw_price: float | None
    gross_cents: int
    slippage_cents: int
    commission_cents: int
    stamp_tax_cents: int
    net_cash_delta_cents: int
    realized_pnl_delta_cents: int
    reject_code: str | None = None
    reject_reason: str | None = None
    note: str = ""

    @property
    def is_filled(self) -> bool:
        return self.reject_code is None and self.filled_shares > 0

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "trading_day": self.trading_day,
            "symbol": self.symbol,
            "side": self.side,
            "requested_shares": self.requested_shares,
            "filled_shares": self.filled_shares,
            "raw_price": self.raw_price,
            "gross_cents": self.gross_cents,
            "slippage_cents": self.slippage_cents,
            "commission_cents": self.commission_cents,
            "stamp_tax_cents": self.stamp_tax_cents,
            "net_cash_delta_cents": self.net_cash_delta_cents,
            "realized_pnl_delta_cents": self.realized_pnl_delta_cents,
            "reject_code": self.reject_code,
            "reject_reason": self.reject_reason,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BacktestTradeRecord:
        """从字典还原 BacktestTradeRecord。"""
        return cls(
            trading_day=str(data["trading_day"]),
            symbol=str(data["symbol"]),
            side=str(data["side"]),
            requested_shares=int(data["requested_shares"]),
            filled_shares=int(data["filled_shares"]),
            raw_price=data.get("raw_price"),
            gross_cents=int(data["gross_cents"]),
            slippage_cents=int(data["slippage_cents"]),
            commission_cents=int(data["commission_cents"]),
            stamp_tax_cents=int(data["stamp_tax_cents"]),
            net_cash_delta_cents=int(data["net_cash_delta_cents"]),
            realized_pnl_delta_cents=int(data["realized_pnl_delta_cents"]),
            reject_code=data.get("reject_code"),
            reject_reason=data.get("reject_reason"),
            note=str(data.get("note", "")),
        )


@dataclass(frozen=True)
class BacktestNavPoint:
    """单交易日日终账户净值快照（金额为整数分）。"""

    trading_day: str
    cash_cents: int
    market_value_cents: int
    equity_cents: int
    realized_pnl_cents: int
    unrealized_pnl_cents: int
    total_return_pct: float
    positions_count: int = 0
    missing_price_count: int = 0
    corp_actions_applied: int = 0
    dividend_cash_cents: int = 0

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "trading_day": self.trading_day,
            "cash_cents": self.cash_cents,
            "market_value_cents": self.market_value_cents,
            "equity_cents": self.equity_cents,
            "realized_pnl_cents": self.realized_pnl_cents,
            "unrealized_pnl_cents": self.unrealized_pnl_cents,
            "total_return_pct": self.total_return_pct,
            "positions_count": self.positions_count,
            "missing_price_count": self.missing_price_count,
            "corp_actions_applied": self.corp_actions_applied,
            "dividend_cash_cents": self.dividend_cash_cents,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BacktestNavPoint:
        """从字典还原 BacktestNavPoint。"""
        return cls(
            trading_day=str(data["trading_day"]),
            cash_cents=int(data["cash_cents"]),
            market_value_cents=int(data["market_value_cents"]),
            equity_cents=int(data["equity_cents"]),
            realized_pnl_cents=int(data["realized_pnl_cents"]),
            unrealized_pnl_cents=int(data["unrealized_pnl_cents"]),
            total_return_pct=float(data["total_return_pct"]),
            positions_count=int(data.get("positions_count", 0)),
            missing_price_count=int(data.get("missing_price_count", 0)),
            corp_actions_applied=int(data.get("corp_actions_applied", 0)),
            dividend_cash_cents=int(data.get("dividend_cash_cents", 0)),
        )


@dataclass(frozen=True)
class BacktestMetrics:
    """回测标准绩效指标与费用分解。"""

    trading_days: int
    initial_cash_cents: int
    final_equity_cents: int
    final_cash_cents: int
    total_return_pct: float
    annualized_return_pct: float
    max_drawdown_pct: float
    max_drawdown_start: str | None
    max_drawdown_end: str | None
    annualized_volatility_pct: float
    sharpe_ratio: float | None
    calmar_ratio: float | None
    filled_orders_count: int
    rejected_orders_count: int
    buy_count: int
    sell_count: int
    win_count: int
    loss_count: int
    breakeven_count: int
    win_rate_pct: float | None
    profit_loss_ratio: float | None
    annualized_turnover_pct: float
    total_traded_gross_cents: int
    total_commission_cents: int
    total_stamp_tax_cents: int
    total_slippage_cents: int
    total_fees_cents: int
    total_dividend_cash_cents: int
    corp_actions_applied: int
    reject_counts_by_code: dict[str, int] = field(default_factory=dict)
    bilateral_annualized_turnover_pct: float = 0.0
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL
    sortino_ratio: float | None = None
    max_underwater_days: int | None = None
    max_drawdown_recovery_days: int | None = None
    participation_shrunk_orders_count: int = 0
    participation_rejected_orders_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "trading_days": self.trading_days,
            "initial_cash_cents": self.initial_cash_cents,
            "final_equity_cents": self.final_equity_cents,
            "final_cash_cents": self.final_cash_cents,
            "total_return_pct": self.total_return_pct,
            "annualized_return_pct": self.annualized_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "max_drawdown_start": self.max_drawdown_start,
            "max_drawdown_end": self.max_drawdown_end,
            "max_drawdown_recovery_days": self.max_drawdown_recovery_days,
            "annualized_volatility_pct": self.annualized_volatility_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "risk_free_rate_annual": self.risk_free_rate_annual,
            "calmar_ratio": self.calmar_ratio,
            "max_underwater_days": self.max_underwater_days,
            "filled_orders_count": self.filled_orders_count,
            "rejected_orders_count": self.rejected_orders_count,
            "buy_count": self.buy_count,
            "sell_count": self.sell_count,
            "win_count": self.win_count,
            "loss_count": self.loss_count,
            "breakeven_count": self.breakeven_count,
            "win_rate_pct": self.win_rate_pct,
            "profit_loss_ratio": self.profit_loss_ratio,
            "annualized_turnover_pct": self.annualized_turnover_pct,
            "bilateral_annualized_turnover_pct": self.bilateral_annualized_turnover_pct,
            "total_traded_gross_cents": self.total_traded_gross_cents,
            "total_commission_cents": self.total_commission_cents,
            "total_stamp_tax_cents": self.total_stamp_tax_cents,
            "total_slippage_cents": self.total_slippage_cents,
            "total_fees_cents": self.total_fees_cents,
            "total_dividend_cash_cents": self.total_dividend_cash_cents,
            "corp_actions_applied": self.corp_actions_applied,
            "participation_shrunk_orders_count": self.participation_shrunk_orders_count,
            "participation_rejected_orders_count": self.participation_rejected_orders_count,
            "reject_counts_by_code": dict(self.reject_counts_by_code),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BacktestMetrics:
        """从字典还原 BacktestMetrics。"""
        one_way_turn = float(data["annualized_turnover_pct"])
        raw_bilateral = data.get("bilateral_annualized_turnover_pct")
        bilateral_turn = (
            float(raw_bilateral) if raw_bilateral is not None else round(one_way_turn * 2.0, 4)
        )
        raw_rf = data.get("risk_free_rate_annual")
        rf_annual = float(raw_rf) if raw_rf is not None else 0.0
        raw_sortino = data.get("sortino_ratio")
        raw_uw = data.get("max_underwater_days")
        raw_rec = data.get("max_drawdown_recovery_days")
        return cls(
            trading_days=int(data["trading_days"]),
            initial_cash_cents=int(data["initial_cash_cents"]),
            final_equity_cents=int(data["final_equity_cents"]),
            final_cash_cents=int(data["final_cash_cents"]),
            total_return_pct=float(data["total_return_pct"]),
            annualized_return_pct=float(data["annualized_return_pct"]),
            max_drawdown_pct=float(data["max_drawdown_pct"]),
            max_drawdown_start=data.get("max_drawdown_start"),
            max_drawdown_end=data.get("max_drawdown_end"),
            annualized_volatility_pct=float(data["annualized_volatility_pct"]),
            sharpe_ratio=data.get("sharpe_ratio"),
            calmar_ratio=data.get("calmar_ratio"),
            filled_orders_count=int(data["filled_orders_count"]),
            rejected_orders_count=int(data["rejected_orders_count"]),
            buy_count=int(data["buy_count"]),
            sell_count=int(data["sell_count"]),
            win_count=int(data["win_count"]),
            loss_count=int(data["loss_count"]),
            breakeven_count=int(data["breakeven_count"]),
            win_rate_pct=data.get("win_rate_pct"),
            profit_loss_ratio=data.get("profit_loss_ratio"),
            annualized_turnover_pct=one_way_turn,
            total_traded_gross_cents=int(data["total_traded_gross_cents"]),
            total_commission_cents=int(data["total_commission_cents"]),
            total_stamp_tax_cents=int(data["total_stamp_tax_cents"]),
            total_slippage_cents=int(data["total_slippage_cents"]),
            total_fees_cents=int(data["total_fees_cents"]),
            total_dividend_cash_cents=int(data["total_dividend_cash_cents"]),
            corp_actions_applied=int(data["corp_actions_applied"]),
            reject_counts_by_code={
                str(k): int(v) for k, v in (data.get("reject_counts_by_code") or {}).items()
            },
            bilateral_annualized_turnover_pct=bilateral_turn,
            risk_free_rate_annual=rf_annual,
            sortino_ratio=float(raw_sortino) if raw_sortino is not None else None,
            max_underwater_days=int(raw_uw) if raw_uw is not None else None,
            max_drawdown_recovery_days=int(raw_rec) if raw_rec is not None else None,
            participation_shrunk_orders_count=int(data.get("participation_shrunk_orders_count", 0)),
            participation_rejected_orders_count=int(
                data.get(
                    "participation_rejected_orders_count",
                    (data.get("reject_counts_by_code") or {}).get("EXCEEDS_PARTICIPATION_CAP", 0),
                )
            ),
        )


def compute_backtest_metrics(
    initial_cash_cents: int,
    nav_series: list[BacktestNavPoint],
    trades: list[BacktestTradeRecord],
    *,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
) -> BacktestMetrics:
    """根据逐日净值曲线与成交流水计算标准绩效指标与费用分解。

    指标口径：
    - 夏普比率：年化无风险利率默认 2.0%（按 252 个交易日复利折算日无风险收益）；
    - 胜率与盈亏比：严格按已实现平仓卖出笔数统计；
    - 换手率：同时记录单边（`annualized_turnover_pct`）与双边（`bilateral_annualized_turnover_pct`）年化换手；
    - 累计费用：`total_fees_cents = 佣金 + 印花税 + 双边滑点` 全额加总。
    """
    if initial_cash_cents <= 0:
        raise ValueError(f"initial_cash_cents 必须为正整数分: {initial_cash_cents!r}")
    if (
        isinstance(risk_free_rate_annual, bool)
        or not isinstance(risk_free_rate_annual, (int, float))
        or not math.isfinite(float(risk_free_rate_annual))
        or float(risk_free_rate_annual) <= -1.0
    ):
        raise ValueError(f"risk_free_rate_annual 必须为大于 -1.0 的有限数值: {risk_free_rate_annual!r}")
    rf_annual = float(risk_free_rate_annual)

    n_days = len(nav_series)
    final_equity = nav_series[-1].equity_cents if nav_series else initial_cash_cents
    final_cash = nav_series[-1].cash_cents if nav_series else initial_cash_cents

    total_ret = (final_equity / initial_cash_cents - 1.0) * 100.0
    if n_days <= 0:
        ann_ret = 0.0
    elif final_equity <= 0:
        ann_ret = -100.0
    else:
        ann_ret = ((final_equity / initial_cash_cents) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0) * 100.0

    # Max drawdown, recovery duration & underwater duration (anchored at initial_cash before day 0)
    peak_eq = initial_cash_cents
    peak_day: str | None = nav_series[0].trading_day if nav_series else None
    max_dd = 0.0
    dd_start: str | None = None
    dd_end: str | None = None
    dd_peak_eq = initial_cash_cents
    dd_end_idx: int | None = None
    cur_uw = 0
    max_uw = 0

    daily_rets: list[float] = []
    prev_eq = initial_cash_cents
    total_div_cash = 0
    total_ca = 0
    eq_sum = 0

    for idx, pt in enumerate(nav_series):
        eq = pt.equity_cents
        eq_sum += eq
        total_div_cash += pt.dividend_cash_cents
        total_ca += pt.corp_actions_applied

        if prev_eq > 0:
            daily_rets.append(eq / prev_eq - 1.0)
        prev_eq = eq

        if eq >= peak_eq:
            if eq > peak_eq:
                peak_eq = eq
                peak_day = pt.trading_day
            cur_uw = 0
        elif peak_eq > 0:
            cur_uw += 1
            if cur_uw > max_uw:
                max_uw = cur_uw
            dd = (1.0 - eq / peak_eq) * 100.0
            if dd > max_dd:
                max_dd = dd
                dd_start = peak_day
                dd_end = pt.trading_day
                dd_peak_eq = peak_eq
                dd_end_idx = idx

    dd_recovery_days: int | None = None
    if n_days > 0:
        if dd_end_idx is None:
            dd_recovery_days = 0
        else:
            for j in range(dd_end_idx + 1, n_days):
                if nav_series[j].equity_cents >= dd_peak_eq:
                    dd_recovery_days = j - dd_end_idx
                    break

    ann_vol = 0.0
    sharpe: float | None = None
    sortino: float | None = None
    if len(daily_rets) >= 2:
        mean_r = sum(daily_rets) / len(daily_rets)
        var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
        std_r = math.sqrt(max(0.0, var_r))
        ann_vol = std_r * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
        if std_r > 1e-12:
            sharpe = round(((mean_r - rf_daily) / std_r) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)
        downside_sq_sum = sum(min(0.0, r - rf_daily) ** 2 for r in daily_rets)
        downside_std = math.sqrt(downside_sq_sum / len(daily_rets))
        if downside_std > 1e-12:
            sortino = round(((mean_r - rf_daily) / downside_std) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)

    calmar: float | None = round(ann_ret / max_dd, 4) if max_dd > 1e-9 else None

    filled_count = 0
    rejected_count = 0
    participation_shrunk_count = 0
    participation_rejected_count = 0
    buy_count = 0
    sell_count = 0
    win_pnls: list[int] = []
    loss_pnls: list[int] = []
    breakeven_count = 0
    total_traded_gross = 0
    total_comm = 0
    total_tax = 0
    total_slip = 0
    reject_counts: dict[str, int] = {}

    for tr in trades:
        if tr.is_filled:
            filled_count += 1
            total_traded_gross += tr.gross_cents
            total_comm += tr.commission_cents
            total_tax += tr.stamp_tax_cents
            total_slip += tr.slippage_cents
            if tr.side == "buy":
                buy_count += 1
                if tr.requested_shares > 0 and tr.filled_shares < tr.requested_shares:
                    participation_shrunk_count += 1
            elif tr.side == "sell":
                sell_count += 1
                if tr.realized_pnl_delta_cents > 0:
                    win_pnls.append(tr.realized_pnl_delta_cents)
                elif tr.realized_pnl_delta_cents < 0:
                    loss_pnls.append(tr.realized_pnl_delta_cents)
                else:
                    breakeven_count += 1
        else:
            rejected_count += 1
            code = tr.reject_code or "UNKNOWN"
            reject_counts[code] = reject_counts.get(code, 0) + 1
            if code == "EXCEEDS_PARTICIPATION_CAP":
                participation_rejected_count += 1

    win_rate: float | None = None
    if sell_count > 0:
        win_rate = round(len(win_pnls) / sell_count * 100.0, 4)

    pl_ratio: float | None = None
    if win_pnls and loss_pnls:
        avg_win = sum(win_pnls) / len(win_pnls)
        avg_loss = abs(sum(loss_pnls) / len(loss_pnls))
        if avg_loss > 0:
            pl_ratio = round(avg_win / avg_loss, 4)

    avg_eq = (eq_sum / n_days) if n_days > 0 else float(initial_cash_cents)
    if n_days > 0 and avg_eq > 0:
        # One-way annualized turnover (%): 0.5 * (buy + sell gross) / avg_equity * (252 / n_days) * 100
        ann_turnover = round(
            (0.5 * total_traded_gross / avg_eq) * (TRADING_DAYS_PER_YEAR / n_days) * 100.0, 4
        )
        # Bilateral annualized turnover (%): (buy + sell gross) / avg_equity * (252 / n_days) * 100
        bilateral_ann_turnover = round(
            (total_traded_gross / avg_eq) * (TRADING_DAYS_PER_YEAR / n_days) * 100.0, 4
        )
    else:
        ann_turnover = 0.0
        bilateral_ann_turnover = 0.0

    return BacktestMetrics(
        trading_days=n_days,
        initial_cash_cents=initial_cash_cents,
        final_equity_cents=final_equity,
        final_cash_cents=final_cash,
        total_return_pct=round(total_ret, 4),
        annualized_return_pct=round(ann_ret, 4),
        max_drawdown_pct=round(max_dd, 4),
        max_drawdown_start=dd_start,
        max_drawdown_end=dd_end,
        annualized_volatility_pct=round(ann_vol, 4),
        sharpe_ratio=sharpe,
        calmar_ratio=calmar,
        filled_orders_count=filled_count,
        rejected_orders_count=rejected_count,
        buy_count=buy_count,
        sell_count=sell_count,
        win_count=len(win_pnls),
        loss_count=len(loss_pnls),
        breakeven_count=breakeven_count,
        win_rate_pct=win_rate,
        profit_loss_ratio=pl_ratio,
        annualized_turnover_pct=ann_turnover,
        total_traded_gross_cents=total_traded_gross,
        total_commission_cents=total_comm,
        total_stamp_tax_cents=total_tax,
        total_slippage_cents=total_slip,
        total_fees_cents=total_comm + total_tax + total_slip,
        total_dividend_cash_cents=total_div_cash,
        corp_actions_applied=total_ca,
        reject_counts_by_code=dict(sorted(reject_counts.items())),
        bilateral_annualized_turnover_pct=bilateral_ann_turnover,
        risk_free_rate_annual=rf_annual,
        sortino_ratio=sortino,
        max_underwater_days=max_uw,
        max_drawdown_recovery_days=dd_recovery_days,
        participation_shrunk_orders_count=participation_shrunk_count,
        participation_rejected_orders_count=participation_rejected_count,
    )


@dataclass(frozen=True)
class BenchmarkComparison:
    """回测区间内基准指数同期表现与策略超额收益对比。"""

    board_code: str
    name: str
    start_date: str | None
    end_date: str | None
    trading_days: int
    base_close: float | None
    end_close: float | None
    total_return_pct: float | None
    annualized_return_pct: float | None
    max_drawdown_pct: float | None
    annualized_volatility_pct: float | None
    sharpe_ratio: float | None
    excess_return_pct: float | None
    excess_annualized_return_pct: float | None
    missing_reason: str | None = None
    aligned_days: int = 0
    tracking_error_pct: float | None = None
    information_ratio: float | None = None
    excess_max_drawdown_pct: float | None = None
    excess_max_drawdown_start: str | None = None
    excess_max_drawdown_end: str | None = None
    excess_win_rate_pct: float | None = None
    is_price_index: bool = True
    return_basis_note: str | None = None
    excess_calmar_ratio: float | None = None
    excess_max_underwater_days: int | None = None
    excess_profit_loss_ratio: float | None = None
    monthly_excess_win_rate_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "board_code": self.board_code,
            "name": self.name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "trading_days": self.trading_days,
            "base_close": self.base_close,
            "end_close": self.end_close,
            "total_return_pct": self.total_return_pct,
            "annualized_return_pct": self.annualized_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "annualized_volatility_pct": self.annualized_volatility_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "excess_return_pct": self.excess_return_pct,
            "excess_annualized_return_pct": self.excess_annualized_return_pct,
            "missing_reason": self.missing_reason,
            "aligned_days": self.aligned_days,
            "tracking_error_pct": self.tracking_error_pct,
            "information_ratio": self.information_ratio,
            "excess_max_drawdown_pct": self.excess_max_drawdown_pct,
            "excess_max_drawdown_start": self.excess_max_drawdown_start,
            "excess_max_drawdown_end": self.excess_max_drawdown_end,
            "excess_win_rate_pct": self.excess_win_rate_pct,
            "excess_calmar_ratio": self.excess_calmar_ratio,
            "excess_max_underwater_days": self.excess_max_underwater_days,
            "excess_profit_loss_ratio": self.excess_profit_loss_ratio,
            "monthly_excess_win_rate_pct": self.monthly_excess_win_rate_pct,
            "is_price_index": self.is_price_index,
            "return_basis_note": self.return_basis_note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkComparison:
        """从字典还原 BenchmarkComparison。"""
        raw_aligned = data.get("aligned_days")
        raw_is_price = data.get("is_price_index")
        return cls(
            board_code=str(data["board_code"]),
            name=str(data.get("name") or data["board_code"]),
            start_date=data.get("start_date"),
            end_date=data.get("end_date"),
            trading_days=int(data.get("trading_days") or 0),
            base_close=float(data["base_close"]) if data.get("base_close") is not None else None,
            end_close=float(data["end_close"]) if data.get("end_close") is not None else None,
            total_return_pct=float(data["total_return_pct"]) if data.get("total_return_pct") is not None else None,
            annualized_return_pct=(
                float(data["annualized_return_pct"]) if data.get("annualized_return_pct") is not None else None
            ),
            max_drawdown_pct=float(data["max_drawdown_pct"]) if data.get("max_drawdown_pct") is not None else None,
            annualized_volatility_pct=(
                float(data["annualized_volatility_pct"]) if data.get("annualized_volatility_pct") is not None else None
            ),
            sharpe_ratio=float(data["sharpe_ratio"]) if data.get("sharpe_ratio") is not None else None,
            excess_return_pct=float(data["excess_return_pct"]) if data.get("excess_return_pct") is not None else None,
            excess_annualized_return_pct=(
                float(data["excess_annualized_return_pct"])
                if data.get("excess_annualized_return_pct") is not None
                else None
            ),
            missing_reason=data.get("missing_reason"),
            aligned_days=int(raw_aligned) if raw_aligned is not None else 0,
            tracking_error_pct=(
                float(data["tracking_error_pct"]) if data.get("tracking_error_pct") is not None else None
            ),
            information_ratio=(
                float(data["information_ratio"]) if data.get("information_ratio") is not None else None
            ),
            excess_max_drawdown_pct=(
                float(data["excess_max_drawdown_pct"]) if data.get("excess_max_drawdown_pct") is not None else None
            ),
            excess_max_drawdown_start=data.get("excess_max_drawdown_start"),
            excess_max_drawdown_end=data.get("excess_max_drawdown_end"),
            excess_win_rate_pct=(
                float(data["excess_win_rate_pct"]) if data.get("excess_win_rate_pct") is not None else None
            ),
            is_price_index=bool(raw_is_price) if raw_is_price is not None else True,
            return_basis_note=data.get("return_basis_note"),
            excess_calmar_ratio=(
                float(data["excess_calmar_ratio"]) if data.get("excess_calmar_ratio") is not None else None
            ),
            excess_max_underwater_days=(
                int(data["excess_max_underwater_days"])
                if data.get("excess_max_underwater_days") is not None
                else None
            ),
            excess_profit_loss_ratio=(
                float(data["excess_profit_loss_ratio"])
                if data.get("excess_profit_loss_ratio") is not None
                else None
            ),
            monthly_excess_win_rate_pct=(
                float(data["monthly_excess_win_rate_pct"])
                if data.get("monthly_excess_win_rate_pct") is not None
                else None
            ),
        )


def _classify_benchmark_return_basis(board_code: str, name: str) -> tuple[bool, str | None]:
    """判断基准是否为价格指数（不含分红再投资），并附带对应口径说明。"""
    norm_code = str(board_code).strip().upper()
    norm_name = str(name or "").strip()
    is_total_return = (
        norm_code.startswith("H00")
        or "全收益" in norm_name
        or "TOTAL RETURN" in norm_name.upper()
        or bool(_TOTAL_RETURN_NAME_RE.search(norm_name))
    )
    if is_total_return:
        return False, TOTAL_RETURN_INDEX_RETURN_BASIS_NOTE
    return True, PRICE_INDEX_RETURN_BASIS_NOTE


def _finite_pos_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if (math.isfinite(num) and num > 0.0) else None


def compute_benchmark_comparisons(
    trading_days: Sequence[str],
    strategy_metrics: BacktestMetrics,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    benchmarks: Sequence[tuple[str, str]] = DEFAULT_COMPARISON_BENCHMARKS,
    risk_free_rate_annual: float | None = None,
    nav_series: Sequence[BacktestNavPoint] | None = None,
    initial_cash_cents: int | None = None,
) -> list[BenchmarkComparison]:
    """按回测相同交易日窗口与夏普无风险口径计算基准指数表现及超额收益（缺数显式标注，不静默填零）。"""
    rf_annual = strategy_metrics.risk_free_rate_annual if risk_free_rate_annual is None else float(risk_free_rate_annual)
    norm_days = [str(d) for d in trading_days if d]
    if not norm_days:
        empty_out: list[BenchmarkComparison] = []
        for code, name in benchmarks:
            norm_code = str(code).strip().upper()
            is_price_idx, basis_note = _classify_benchmark_return_basis(norm_code, str(name))
            empty_out.append(
                BenchmarkComparison(
                    board_code=norm_code,
                    name=str(name),
                    start_date=None,
                    end_date=None,
                    trading_days=0,
                    base_close=None,
                    end_close=None,
                    total_return_pct=None,
                    annualized_return_pct=None,
                    max_drawdown_pct=None,
                    annualized_volatility_pct=None,
                    sharpe_ratio=None,
                    excess_return_pct=None,
                    excess_annualized_return_pct=None,
                    missing_reason="回测区间内无有效交易日",
                    is_price_index=is_price_idx,
                    return_basis_note=basis_note,
                )
            )
        return empty_out

    eff_init_cash = (
        int(initial_cash_cents)
        if initial_cash_cents is not None
        else int(strategy_metrics.initial_cash_cents)
    )
    strat_rets_by_day: dict[str, float] = {}
    if nav_series:
        prev_eq = eff_init_cash
        for pt in nav_series:
            eq = int(pt.equity_cents)
            if prev_eq > 0:
                strat_rets_by_day[str(pt.trading_day)] = eq / prev_eq - 1.0
            prev_eq = eq

    start_d = norm_days[0]
    end_d = norm_days[-1]
    out: list[BenchmarkComparison] = []
    for raw_code, name in benchmarks:
        code = str(raw_code).strip().upper()
        name_str = str(name)
        is_price_idx, basis_note = _classify_benchmark_return_basis(code, name_str)
        raw_rows = benchmark_bars_by_code.get(code) or ()
        by_day: dict[str, tuple[float, float | None, float | None]] = {}
        for row in raw_rows:
            td = str(row.get("trade_date") or "").strip()
            close_v = _finite_pos_float(row.get("close"))
            if not td or close_v is None:
                continue
            by_day[td] = (
                close_v,
                _finite_pos_float(row.get("prev_close")),
                _finite_pos_float(row.get("open")),
            )

        prior_dates = sorted(td for td in by_day if td < start_d)
        window_days = [d for d in norm_days if d in by_day]
        if not window_days:
            out.append(
                BenchmarkComparison(
                    board_code=code,
                    name=name_str,
                    start_date=start_d,
                    end_date=end_d,
                    trading_days=0,
                    base_close=None,
                    end_close=None,
                    total_return_pct=None,
                    annualized_return_pct=None,
                    max_drawdown_pct=None,
                    annualized_volatility_pct=None,
                    sharpe_ratio=None,
                    excess_return_pct=None,
                    excess_annualized_return_pct=None,
                    missing_reason=f"缺少 {start_d} ~ {end_d} 期间基准 {code} 日线数据",
                    is_price_index=is_price_idx,
                    return_basis_note=basis_note,
                )
            )
            continue

        if window_days[0] > start_d:
            out.append(
                BenchmarkComparison(
                    board_code=code,
                    name=name_str,
                    start_date=window_days[0],
                    end_date=window_days[-1],
                    trading_days=len(window_days),
                    base_close=None,
                    end_close=None,
                    total_return_pct=None,
                    annualized_return_pct=None,
                    max_drawdown_pct=None,
                    annualized_volatility_pct=None,
                    sharpe_ratio=None,
                    excess_return_pct=None,
                    excess_annualized_return_pct=None,
                    missing_reason=f"基准 {code} 自 {window_days[0]} 起可用，未覆盖回测起始日 {start_d}",
                    is_price_index=is_price_idx,
                    return_basis_note=basis_note,
                )
            )
            continue

        if window_days[-1] < end_d:
            out.append(
                BenchmarkComparison(
                    board_code=code,
                    name=name_str,
                    start_date=window_days[0],
                    end_date=window_days[-1],
                    trading_days=len(window_days),
                    base_close=None,
                    end_close=None,
                    total_return_pct=None,
                    annualized_return_pct=None,
                    max_drawdown_pct=None,
                    annualized_volatility_pct=None,
                    sharpe_ratio=None,
                    excess_return_pct=None,
                    excess_annualized_return_pct=None,
                    missing_reason=f"基准 {code} 仅覆盖至 {window_days[-1]}，未覆盖回测结束日 {end_d}",
                    is_price_index=is_price_idx,
                    return_basis_note=basis_note,
                )
            )
            continue

        first_close, first_prev_close, first_open = by_day[window_days[0]]
        day0_has_anchor = True
        if prior_dates:
            base_close = by_day[prior_dates[-1]][0]
        elif first_prev_close is not None:
            base_close = first_prev_close
        elif first_open is not None:
            base_close = first_open
        else:
            base_close = first_close
            day0_has_anchor = False

        n_days = len(window_days)
        effective_return_days = n_days if day0_has_anchor else (n_days - 1)
        end_close = by_day[window_days[-1]][0]
        total_ret_raw = (end_close / base_close - 1.0) * 100.0
        if effective_return_days <= 0:
            ann_ret_raw = 0.0
        else:
            ann_ret_raw = (
                (end_close / base_close) ** (TRADING_DAYS_PER_YEAR / effective_return_days) - 1.0
            ) * 100.0

        peak_c = base_close
        max_dd = 0.0
        prev_c = base_close
        daily_rets: list[float] = []
        bench_rets_by_day: dict[str, float] = {}
        for idx, d in enumerate(window_days):
            c = by_day[d][0]
            if (idx > 0 or day0_has_anchor) and prev_c > 0.0:
                ret_d = c / prev_c - 1.0
                daily_rets.append(ret_d)
                bench_rets_by_day[d] = ret_d
            prev_c = c
            if c > peak_c:
                peak_c = c
            elif peak_c > 0.0:
                dd = (1.0 - c / peak_c) * 100.0
                if dd > max_dd:
                    max_dd = dd

        ann_vol = 0.0
        sharpe: float | None = None
        if len(daily_rets) >= 2:
            mean_r = sum(daily_rets) / len(daily_rets)
            var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
            std_r = math.sqrt(max(0.0, var_r))
            ann_vol = std_r * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
            if std_r > 1e-12:
                rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
                sharpe = round(((mean_r - rf_daily) / std_r) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)

        aligned_excess: list[tuple[str, float]] = [
            (d, strat_rets_by_day[d] - bench_rets_by_day[d])
            for d in window_days
            if d in strat_rets_by_day and d in bench_rets_by_day
        ]
        aligned_days = len(aligned_excess)
        tracking_error_pct: float | None = None
        information_ratio: float | None = None
        excess_max_drawdown_pct: float | None = None
        excess_max_drawdown_start: str | None = None
        excess_max_drawdown_end: str | None = None
        excess_win_rate_pct: float | None = None
        excess_max_underwater_days: int | None = None
        excess_profit_loss_ratio: float | None = None
        monthly_excess_win_rate_pct: float | None = None

        if aligned_days >= 1:
            win_days = sum(1 for _, r_ex in aligned_excess if r_ex > 0.0)
            excess_win_rate_pct = round(win_days / aligned_days * 100.0, 4)

            ex_wins = [r_ex for _, r_ex in aligned_excess if r_ex > 0.0]
            ex_losses = [r_ex for _, r_ex in aligned_excess if r_ex < 0.0]
            if ex_wins and ex_losses:
                avg_ex_win = sum(ex_wins) / len(ex_wins)
                avg_ex_loss = abs(sum(ex_losses) / len(ex_losses))
                if avg_ex_loss > 1e-12:
                    excess_profit_loss_ratio = round(avg_ex_win / avg_ex_loss, 4)

            monthly_prods: dict[str, list[float]] = {}
            for d, _ in aligned_excess:
                ym = d[:7]
                pair = monthly_prods.get(ym)
                if pair is None:
                    pair = [1.0, 1.0]
                    monthly_prods[ym] = pair
                pair[0] *= 1.0 + strat_rets_by_day[d]
                pair[1] *= 1.0 + bench_rets_by_day[d]
            if monthly_prods:
                win_months = sum(1 for s_p, b_p in monthly_prods.values() if (s_p - b_p) > 1e-12)
                monthly_excess_win_rate_pct = round(win_months / len(monthly_prods) * 100.0, 4)

            wealth = 1.0
            peak_wealth = 1.0
            peak_day: str | None = aligned_excess[0][0]
            ex_max_dd = 0.0
            ex_dd_start: str | None = None
            ex_dd_end: str | None = None
            cur_ex_uw = 0
            max_ex_uw = 0
            for d, r_ex in aligned_excess:
                factor = 1.0 + r_ex
                wealth = wealth * factor if factor > 0.0 else 0.0
                if wealth > peak_wealth:
                    peak_wealth = wealth
                    peak_day = d
                    cur_ex_uw = 0
                elif peak_wealth > 0.0:
                    if wealth >= peak_wealth * (1.0 - 1e-12):
                        cur_ex_uw = 0
                    else:
                        cur_ex_uw += 1
                        if cur_ex_uw > max_ex_uw:
                            max_ex_uw = cur_ex_uw
                    dd = (1.0 - wealth / peak_wealth) * 100.0
                    if dd > ex_max_dd:
                        ex_max_dd = dd
                        ex_dd_start = peak_day
                        ex_dd_end = d
            excess_max_drawdown_pct = round(ex_max_dd, 4)
            excess_max_drawdown_start = ex_dd_start
            excess_max_drawdown_end = ex_dd_end
            excess_max_underwater_days = max_ex_uw

        if aligned_days >= 2:
            mean_ex = sum(r_ex for _, r_ex in aligned_excess) / aligned_days
            var_ex = sum((r_ex - mean_ex) ** 2 for _, r_ex in aligned_excess) / (aligned_days - 1)
            std_ex = math.sqrt(max(0.0, var_ex))
            tracking_error_pct = round(std_ex * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0, 4)
            if std_ex > 1e-12:
                information_ratio = round((mean_ex / std_ex) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)

        total_ret = round(total_ret_raw, 4)
        ann_ret = round(ann_ret_raw, 4)
        excess_ann_ret = round(strategy_metrics.annualized_return_pct - ann_ret, 4)
        excess_calmar_ratio: float | None = None
        if excess_max_drawdown_pct is not None and excess_max_drawdown_pct > 1e-9:
            excess_calmar_ratio = round(excess_ann_ret / excess_max_drawdown_pct, 4)

        out.append(
            BenchmarkComparison(
                board_code=code,
                name=name_str,
                start_date=start_d,
                end_date=end_d,
                trading_days=n_days,
                base_close=round(base_close, 4),
                end_close=round(end_close, 4),
                total_return_pct=total_ret,
                annualized_return_pct=ann_ret,
                max_drawdown_pct=round(max_dd, 4),
                annualized_volatility_pct=round(ann_vol, 4),
                sharpe_ratio=sharpe,
                excess_return_pct=round(strategy_metrics.total_return_pct - total_ret, 4),
                excess_annualized_return_pct=excess_ann_ret,
                missing_reason=None,
                aligned_days=aligned_days,
                tracking_error_pct=tracking_error_pct,
                information_ratio=information_ratio,
                excess_max_drawdown_pct=excess_max_drawdown_pct,
                excess_max_drawdown_start=excess_max_drawdown_start,
                excess_max_drawdown_end=excess_max_drawdown_end,
                excess_win_rate_pct=excess_win_rate_pct,
                is_price_index=is_price_idx,
                return_basis_note=basis_note,
                excess_calmar_ratio=excess_calmar_ratio,
                excess_max_underwater_days=excess_max_underwater_days,
                excess_profit_loss_ratio=excess_profit_loss_ratio,
                monthly_excess_win_rate_pct=monthly_excess_win_rate_pct,
            )
        )
    return out


@dataclass
class BacktestResult:
    """结构化历史回测完整结果对象（支持 JSON 往返与私人目录隔离落盘）。"""

    backtest_id: str
    mode: str
    backend: str
    strategy_id: str
    strategy_version: str | None
    start_date: str
    end_date: str
    execution_price_mode: str
    generated_at: datetime
    initial_cash_cents: int
    fees: dict[str, Any]
    params: dict[str, Any]
    universe_count: int
    has_delisted_stocks: bool
    delisted_symbol_count: int
    metrics: BacktestMetrics
    nav_series: list[BacktestNavPoint]
    trades: list[BacktestTradeRecord]
    corporate_actions: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    coverage_warnings: list[str] = field(default_factory=list)
    disclaimers: list[str] = field(default_factory=list)
    timing_sec: dict[str, float] = field(default_factory=dict)
    benchmarks: list[BenchmarkComparison] = field(default_factory=list)
    strategy_name: str | None = None
    strategy_category: str | None = None
    family_id: str | None = None
    family_name: str | None = None
    family_desc: str | None = None
    variant_label: str | None = None
    is_extension: bool = False
    variant_order: int | None = None

    def __post_init__(self) -> None:
        if BACKTEST_BASE_DISCLAIMER not in self.disclaimers:
            self.disclaimers.append(BACKTEST_BASE_DISCLAIMER)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 落盘的字典。"""
        out: dict[str, Any] = {
            "backtest_id": self.backtest_id,
            "mode": self.mode,
            "backend": self.backend,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "execution_price_mode": self.execution_price_mode,
            "generated_at": _ensure_tz(self.generated_at).isoformat(),
            "initial_cash_cents": self.initial_cash_cents,
            "fees": dict(self.fees),
            "params": dict(self.params),
            "universe_count": self.universe_count,
            "has_delisted_stocks": self.has_delisted_stocks,
            "delisted_symbol_count": self.delisted_symbol_count,
            "metrics": self.metrics.to_dict(),
            "benchmarks": [b.to_dict() for b in self.benchmarks],
            "nav_series": [pt.to_dict() for pt in self.nav_series],
            "trades": [tr.to_dict() for tr in self.trades],
            "corporate_actions": [dict(ca) for ca in self.corporate_actions],
            "gaps": [asdict(g) for g in self.gaps],
            "coverage_warnings": list(self.coverage_warnings),
            "disclaimers": list(self.disclaimers),
            "timing_sec": dict(self.timing_sec),
        }
        if self.strategy_name is not None:
            out["strategy_name"] = self.strategy_name
        if self.strategy_category is not None:
            out["strategy_category"] = self.strategy_category
        if self.family_id is not None:
            out["family_id"] = self.family_id
        if self.family_name is not None:
            out["family_name"] = self.family_name
        if self.family_desc is not None:
            out["family_desc"] = self.family_desc
        if self.variant_label is not None:
            out["variant_label"] = self.variant_label
        if self.is_extension:
            out["is_extension"] = True
        if self.variant_order is not None:
            out["variant_order"] = self.variant_order
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BacktestResult:
        """从序列化字典还原 BacktestResult。"""
        raw_vorder = data.get("variant_order")
        vorder = (
            int(raw_vorder)
            if raw_vorder is not None and not isinstance(raw_vorder, bool)
            else None
        )
        return cls(
            backtest_id=str(data["backtest_id"]),
            mode=str(data["mode"]),
            backend=str(data["backend"]),
            strategy_id=str(data["strategy_id"]),
            strategy_version=data.get("strategy_version"),
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            execution_price_mode=str(data["execution_price_mode"]),
            generated_at=datetime.fromisoformat(str(data["generated_at"])),
            initial_cash_cents=int(data["initial_cash_cents"]),
            fees=dict(data.get("fees") or {}),
            params=dict(data.get("params") or {}),
            universe_count=int(data["universe_count"]),
            has_delisted_stocks=bool(data["has_delisted_stocks"]),
            delisted_symbol_count=int(data["delisted_symbol_count"]),
            metrics=BacktestMetrics.from_dict(data["metrics"]),
            nav_series=[BacktestNavPoint.from_dict(p) for p in (data.get("nav_series") or [])],
            trades=[BacktestTradeRecord.from_dict(t) for t in (data.get("trades") or [])],
            corporate_actions=[dict(ca) for ca in (data.get("corporate_actions") or [])],
            gaps=[Gap(**g) for g in (data.get("gaps") or [])],
            coverage_warnings=[str(w) for w in (data.get("coverage_warnings") or [])],
            disclaimers=[str(d) for d in (data.get("disclaimers") or [])],
            timing_sec={str(k): float(v) for k, v in (data.get("timing_sec") or {}).items()},
            benchmarks=[BenchmarkComparison.from_dict(b) for b in (data.get("benchmarks") or [])],
            strategy_name=data.get("strategy_name"),
            strategy_category=data.get("strategy_category"),
            family_id=data.get("family_id"),
            family_name=data.get("family_name"),
            family_desc=data.get("family_desc"),
            variant_label=data.get("variant_label"),
            is_extension=bool(data.get("is_extension", False)),
            variant_order=vorder,
        )


def compute_drawdown_stats_from_nav_dicts(
    nav_series: Sequence[Mapping[str, Any]],
    *,
    initial_cash_cents: int | float | None = None,
) -> tuple[str | None, str | None, int | None, int | None]:
    """从原始 nav_series 字典列表零重算推导 (max_drawdown_start, max_drawdown_end, max_drawdown_recovery_days, max_underwater_days)。"""
    if not nav_series:
        return None, None, None, None
    ordered = sorted(
        (p for p in nav_series if isinstance(p, Mapping) and p.get("trading_day")),
        key=lambda p: str(p["trading_day"]),
    )
    if not ordered:
        return None, None, None, None

    init_eq: float | None = None
    if (
        initial_cash_cents is not None
        and not isinstance(initial_cash_cents, bool)
        and isinstance(initial_cash_cents, (int, float))
        and math.isfinite(float(initial_cash_cents))
        and float(initial_cash_cents) > 0.0
    ):
        init_eq = float(initial_cash_cents)

    def _finite_num(raw: Any) -> float | None:
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        fv = float(raw)
        return fv if math.isfinite(fv) else None

    series_vals: list[tuple[str, float]] = []
    all_have_equity = all(_finite_num(p.get("equity_cents")) is not None for p in ordered)
    if all_have_equity:
        for p in ordered:
            eq_v = _finite_num(p.get("equity_cents"))
            if eq_v is not None:
                series_vals.append((str(p["trading_day"]), eq_v))
        if not series_vals:
            return None, None, None, None
        if init_eq is not None:
            peak_val = init_eq
        else:
            tot0 = _finite_num(ordered[0].get("total_return_pct"))
            if tot0 is not None and (1.0 + tot0 / 100.0) > 1e-9:
                peak_val = series_vals[0][1] / (1.0 + tot0 / 100.0)
            else:
                peak_val = series_vals[0][1]
    else:
        peak_val = 1.0
        for p in ordered:
            tot_ret = _finite_num(p.get("total_return_pct"))
            eq_raw = _finite_num(p.get("equity_cents"))
            if init_eq is not None and eq_raw is not None:
                val = eq_raw / init_eq
            elif tot_ret is not None:
                val = 1.0 + tot_ret / 100.0
            else:
                continue
            series_vals.append((str(p["trading_day"]), val))

    if not series_vals:
        return None, None, None, None

    peak_day: str | None = series_vals[0][0]
    max_dd = 0.0
    dd_start: str | None = None
    dd_end: str | None = None
    dd_peak_val = peak_val
    dd_end_idx: int | None = None
    cur_uw = 0
    max_uw = 0

    for idx, (day, val) in enumerate(series_vals):
        if val >= peak_val * (1.0 - 1e-12):
            if val > peak_val:
                peak_val = val
                peak_day = day
            cur_uw = 0
        elif peak_val > 0.0:
            cur_uw += 1
            if cur_uw > max_uw:
                max_uw = cur_uw
            dd = (1.0 - val / peak_val) * 100.0
            if dd > max_dd:
                max_dd = dd
                dd_start = peak_day
                dd_end = day
                dd_peak_val = peak_val
                dd_end_idx = idx

    dd_recovery_days: int | None = None
    if dd_end_idx is None:
        dd_recovery_days = 0
    else:
        for j in range(dd_end_idx + 1, len(series_vals)):
            if series_vals[j][1] >= dd_peak_val * (1.0 - 1e-12):
                dd_recovery_days = j - dd_end_idx
                break

    return dd_start, dd_end, dd_recovery_days, max_uw


def make_backtest_id(strategy_id: str, mode: str, *, now: datetime | None = None) -> str:
    """生成唯一且文件名安全的回测归档 ID。"""
    ts = _ensure_tz(now or now_shanghai()).strftime("%Y%m%d_%H%M%S")
    safe_strat = re.sub(r"[^A-Za-z0-9_.\-]", "_", strategy_id)[:48]
    safe_mode = re.sub(r"[^A-Za-z0-9_.\-]", "_", mode)[:24]
    return f"bt_{safe_strat}_{safe_mode}_{ts}_{time_mod.time_ns() % 1_000_000:06d}"


def backtests_dir(settings: Settings) -> Path:
    """返回私人目录下独立回测归档目录（位于 data/backtests，不触碰 runs/ 与 accounts/）。"""
    return settings.path("data") / "backtests"


_SUMMARY_INDEX_SCHEMA_VERSION = 2
_SUMMARY_INDEX_SUBDIR = "_cache"
_SUMMARY_INDEX_FILENAME = "summary_index.json"
_SUMMARY_MEM_CACHE_MAX_ROOTS = 16
_SUMMARY_CACHE_LOCK = threading.Lock()
_BACKTEST_SUMMARY_MEM_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _summary_index_path(root: Path) -> Path:
    return root / _SUMMARY_INDEX_SUBDIR / _SUMMARY_INDEX_FILENAME


def clear_backtest_summary_cache() -> None:
    """清空 list_backtest_results 的进程内内存摘要缓存（不影响磁盘轻量索引文件）。"""
    with _SUMMARY_CACHE_LOCK:
        _BACKTEST_SUMMARY_MEM_CACHE.clear()


def _clone_backtest_summary(item: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(item)
    bms = item.get("benchmarks")
    if isinstance(bms, list):
        out["benchmarks"] = [dict(b) if isinstance(b, Mapping) else b for b in bms]
    params = item.get("params")
    if isinstance(params, Mapping):
        out["params"] = dict(params)
    return out


def _extract_backtest_summary_from_dict(data: Mapping[str, Any], default_id: str) -> dict[str, Any]:
    metrics = data.get("metrics") or {}
    fees = data.get("fees") or {}

    dd_start = metrics.get("max_drawdown_start")
    dd_end = metrics.get("max_drawdown_end")
    raw_rec = metrics.get("max_drawdown_recovery_days")
    dd_rec = (
        int(raw_rec)
        if raw_rec is not None and not isinstance(raw_rec, bool)
        else None
    )
    max_uw = metrics.get("max_underwater_days")

    need_derive = (
        dd_rec is None
        or max_uw is None
        or (
            metrics.get("max_drawdown_pct") is not None
            and not isinstance(metrics.get("max_drawdown_pct"), bool)
            and float(metrics.get("max_drawdown_pct") or 0.0) > 1e-9
            and (dd_start is None or dd_end is None)
        )
    )
    if need_derive:
        raw_nav = data.get("nav_series")
        if isinstance(raw_nav, list) and raw_nav:
            init_cash = data.get("initial_cash_cents")
            if init_cash is None:
                init_cash = metrics.get("initial_cash_cents")
            d_start, d_end, d_rec, d_uw = compute_drawdown_stats_from_nav_dicts(
                raw_nav,
                initial_cash_cents=init_cash,
            )
            if dd_start is None:
                dd_start = d_start
            if dd_end is None:
                dd_end = d_end
            if dd_rec is None:
                dd_rec = d_rec
            if max_uw is None:
                max_uw = d_uw

    raw_vorder = data.get("variant_order")
    vorder = (
        int(raw_vorder)
        if raw_vorder is not None and not isinstance(raw_vorder, bool)
        else None
    )
    return {
        "backtest_id": data.get("backtest_id", default_id),
        "mode": data.get("mode"),
        "backend": data.get("backend"),
        "strategy_id": data.get("strategy_id"),
        "strategy_version": data.get("strategy_version"),
        "strategy_name": data.get("strategy_name"),
        "strategy_category": data.get("strategy_category"),
        "family_id": data.get("family_id"),
        "family_name": data.get("family_name"),
        "family_desc": data.get("family_desc"),
        "variant_label": data.get("variant_label"),
        "is_extension": (
            bool(data["is_extension"]) if "is_extension" in data and data["is_extension"] is not None else None
        ),
        "variant_order": vorder,
        "execution_price_mode": data.get("execution_price_mode"),
        "start_date": data.get("start_date"),
        "end_date": data.get("end_date"),
        "trading_days": metrics.get("trading_days"),
        "total_return_pct": metrics.get("total_return_pct"),
        "annualized_return_pct": metrics.get("annualized_return_pct"),
        "max_drawdown_pct": metrics.get("max_drawdown_pct"),
        "max_drawdown_start": dd_start,
        "max_drawdown_end": dd_end,
        "max_drawdown_recovery_days": dd_rec,
        "sharpe_ratio": metrics.get("sharpe_ratio"),
        "sortino_ratio": metrics.get("sortino_ratio"),
        "calmar_ratio": metrics.get("calmar_ratio"),
        "max_underwater_days": max_uw,
        "bilateral_annualized_turnover_pct": metrics.get("bilateral_annualized_turnover_pct"),
        "filled_orders_count": metrics.get("filled_orders_count"),
        "rejected_orders_count": metrics.get("rejected_orders_count"),
        "slippage_bps": fees.get("slippage_bps"),
        "has_delisted_stocks": data.get("has_delisted_stocks"),
        "params": dict(data.get("params") or {}) if isinstance(data.get("params"), Mapping) else {},
        "benchmarks": [
            {
                "board_code": b.get("board_code"),
                "name": b.get("name"),
                "total_return_pct": b.get("total_return_pct"),
                "annualized_return_pct": b.get("annualized_return_pct"),
                "excess_return_pct": b.get("excess_return_pct"),
                "excess_annualized_return_pct": b.get("excess_annualized_return_pct"),
                "information_ratio": b.get("information_ratio"),
                "excess_max_drawdown_pct": b.get("excess_max_drawdown_pct"),
                "is_price_index": b.get("is_price_index"),
                "missing_reason": b.get("missing_reason"),
            }
            for b in (data.get("benchmarks") or [])
        ],
        "generated_at": data.get("generated_at"),
    }


def _stat_pair(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_size), int(st.st_mtime_ns))


def _load_disk_summary_index(
    index_path: Path,
) -> tuple[tuple[int, int] | None, dict[str, tuple[tuple[str, int, int], dict[str, Any]]]]:
    st_pair = _stat_pair(index_path)
    if st_pair is None:
        return None, {}
    try:
        doc = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return st_pair, {}
    if not isinstance(doc, dict) or doc.get("schema_version") != _SUMMARY_INDEX_SCHEMA_VERSION:
        return st_pair, {}
    raw_entries = doc.get("entries")
    if not isinstance(raw_entries, dict):
        return st_pair, {}
    entries: dict[str, tuple[tuple[str, int, int], dict[str, Any]]] = {}
    for name, rec in raw_entries.items():
        if not isinstance(name, str) or not isinstance(rec, dict):
            continue
        sz = rec.get("size")
        mt = rec.get("mtime_ns")
        summary = rec.get("summary")
        if (
            isinstance(sz, int)
            and not isinstance(sz, bool)
            and isinstance(mt, int)
            and not isinstance(mt, bool)
            and isinstance(summary, dict)
        ):
            entries[name] = ((name, sz, mt), summary)
    return st_pair, entries


def _save_disk_summary_index(
    index_path: Path,
    entries: Mapping[str, tuple[tuple[str, int, int], dict[str, Any]]],
) -> tuple[int, int] | None:
    if not entries and not index_path.exists():
        return None
    payload = {
        "schema_version": _SUMMARY_INDEX_SCHEMA_VERSION,
        "entries": {
            name: {
                "size": fp[1],
                "mtime_ns": fp[2],
                "summary": summary,
            }
            for name, (fp, summary) in entries.items()
        },
    }
    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = index_path.with_name(f".{index_path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
        try:
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(tmp, index_path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    except OSError:
        return None
    return _stat_pair(index_path)


def _update_summary_cache_after_save(dest: Path, payload: Mapping[str, Any]) -> None:
    try:
        st = dest.stat()
    except OSError:
        return
    fp = (dest.name, int(st.st_size), int(st.st_mtime_ns))
    summary = _extract_backtest_summary_from_dict(payload, dest.stem)
    root = dest.parent
    root_key = str(root.resolve())
    index_path = _summary_index_path(root)

    disk_entries: dict[str, tuple[tuple[str, int, int], dict[str, Any]]] | None = None
    if index_path.is_file():
        _, disk_entries = _load_disk_summary_index(index_path)
        disk_entries[dest.name] = (fp, summary)
        new_disk_stat = _save_disk_summary_index(index_path, disk_entries)
    else:
        new_disk_stat = None

    with _SUMMARY_CACHE_LOCK:
        cached = _BACKTEST_SUMMARY_MEM_CACHE.get(root_key)
        if cached is not None:
            cached["entries"][dest.name] = (fp, summary)
            if new_disk_stat is not None:
                cached["disk_stat"] = new_disk_stat
            _BACKTEST_SUMMARY_MEM_CACHE.move_to_end(root_key)


def save_backtest_result(settings: Settings, result: BacktestResult) -> Path:
    """将 BacktestResult 原子写入 <private>/data/backtests/<backtest_id>.json。"""
    if not result.backtest_id or not _SAFE_ID_RE.match(result.backtest_id):
        raise ValueError(f"非法 backtest_id: {result.backtest_id!r}")
    dest = backtests_dir(settings) / f"{result.backtest_id}.json"
    payload = result.to_dict()
    _atomic_write_json(dest, payload)
    _update_summary_cache_after_save(dest, payload)
    return dest


def load_backtest_result(settings: Settings, backtest_id: str) -> BacktestResult:
    """只读加载已落盘的历史回测结果 JSON。"""
    if not backtest_id or not _SAFE_ID_RE.match(backtest_id):
        raise ValueError(f"非法 backtest_id: {backtest_id!r}")
    path = backtests_dir(settings) / f"{backtest_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"回测归档不存在: {backtest_id}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return BacktestResult.from_dict(payload)


def list_backtest_results(settings: Settings) -> list[dict[str, Any]]:
    """列举 <private>/data/backtests/ 下全部回测归档摘要（按 (name, size, mtime_ns) 增量校验的内存+落盘轻量缓存）。"""
    root = backtests_dir(settings)
    if not root.is_dir():
        return []

    live_files: list[tuple[str, Path, tuple[str, int, int]]] = []
    try:
        with os.scandir(root) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or not name.endswith(".json"):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                live_files.append((name, Path(entry.path), (name, int(st.st_size), int(st.st_mtime_ns))))
    except OSError:
        return []

    live_files.sort(key=lambda item: item[0], reverse=True)
    root_key = str(root.resolve())
    index_path = _summary_index_path(root)

    with _SUMMARY_CACHE_LOCK:
        cached_bucket = _BACKTEST_SUMMARY_MEM_CACHE.get(root_key)
        if cached_bucket is not None:
            _BACKTEST_SUMMARY_MEM_CACHE.move_to_end(root_key)
            mem_entries: dict[str, tuple[tuple[str, int, int], dict[str, Any]]] = dict(cached_bucket["entries"])
            cached_disk_stat: tuple[int, int] | None = cached_bucket["disk_stat"]
            mem_loaded = True
        else:
            mem_entries = {}
            cached_disk_stat = None
            mem_loaded = False

    disk_loaded = False
    disk_entries: dict[str, tuple[tuple[str, int, int], dict[str, Any]]] = {}
    disk_stat: tuple[int, int] | None = cached_disk_stat

    if not mem_loaded:
        disk_stat, disk_entries = _load_disk_summary_index(index_path)
        disk_loaded = True
        mem_entries = dict(disk_entries)

    live_names = {name for name, _, _ in live_files}
    new_entries: dict[str, tuple[tuple[str, int, int], dict[str, Any]]] = {}
    ordered_summaries: list[dict[str, Any]] = []
    disk_dirty = bool(set(mem_entries.keys()) - live_names)

    for name, path, fp in live_files:
        hit = mem_entries.get(name)
        if hit is not None and hit[0] == fp:
            new_entries[name] = hit
            ordered_summaries.append(hit[1])
            continue

        # 内存未命中或文件变更：若落盘索引已被其他进程刷新，先轻量尝试命中落盘索引
        if not disk_loaded:
            cur_disk_stat = _stat_pair(index_path)
            if cur_disk_stat is not None and cur_disk_stat != cached_disk_stat:
                disk_stat, disk_entries = _load_disk_summary_index(index_path)
            else:
                disk_stat = cur_disk_stat
            disk_loaded = True

        disk_hit = disk_entries.get(name)
        if disk_hit is not None and disk_hit[0] == fp:
            new_entries[name] = disk_hit
            ordered_summaries.append(disk_hit[1])
            continue

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            summary = _extract_backtest_summary_from_dict(data, path.stem)
        except (OSError, ValueError):
            if name in mem_entries:
                disk_dirty = True
            continue
        new_entries[name] = (fp, summary)
        ordered_summaries.append(summary)
        disk_dirty = True

    if new_entries and disk_stat is None and not index_path.exists():
        disk_dirty = True

    final_disk_stat = disk_stat
    if disk_dirty:
        saved_stat = _save_disk_summary_index(index_path, new_entries)
        if saved_stat is not None:
            final_disk_stat = saved_stat

    with _SUMMARY_CACHE_LOCK:
        _BACKTEST_SUMMARY_MEM_CACHE[root_key] = {
            "disk_stat": final_disk_stat,
            "entries": new_entries,
        }
        _BACKTEST_SUMMARY_MEM_CACHE.move_to_end(root_key)
        while len(_BACKTEST_SUMMARY_MEM_CACHE) > _SUMMARY_MEM_CACHE_MAX_ROOTS:
            _BACKTEST_SUMMARY_MEM_CACHE.popitem(last=False)

    return [_clone_backtest_summary(s) for s in ordered_summaries]
