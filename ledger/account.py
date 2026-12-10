"""纯确定性整数分 A 股前向模拟账本（独立状态机与 JSONL 全流水重放）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import re
import time as time_mod
from typing import Any

from core.config import (
    DEFAULT_ACCOUNT_COMMISSION_RATE_BPS,
    DEFAULT_ACCOUNT_MIN_COMMISSION_CENTS,
    DEFAULT_ACCOUNT_SLIPPAGE_BPS,
    DEFAULT_ACCOUNT_STAMP_TAX_SELL_BPS,
    AccountDefaults,
    Settings,
)
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import PositionInput
from data.fields import parse_iso_date
from ledger.store import LedgerError

_VERSION_SAFE_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _round_cents(value: Decimal) -> int:
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _ensure_tz(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


@dataclass(frozen=True)
class FeeConfig:
    """A 股模拟撮合费率配置（默认万一佣金最低 5 元、万五卖出印花税、双边 0.1% 滑点）。"""

    commission_rate_bps: float = DEFAULT_ACCOUNT_COMMISSION_RATE_BPS
    min_commission_cents: int = DEFAULT_ACCOUNT_MIN_COMMISSION_CENTS
    stamp_tax_sell_bps: float = DEFAULT_ACCOUNT_STAMP_TAX_SELL_BPS
    slippage_bps: float = DEFAULT_ACCOUNT_SLIPPAGE_BPS

    def __post_init__(self) -> None:
        for attr in ("commission_rate_bps", "stamp_tax_sell_bps", "slippage_bps"):
            raw = getattr(self, attr)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"FeeConfig.{attr} 必须为非负有限数值: {raw!r}")
            val = float(raw)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"FeeConfig.{attr} 必须为非负有限数值: {raw!r}")
            object.__setattr__(self, attr, val)
        if (
            isinstance(self.min_commission_cents, bool)
            or not isinstance(self.min_commission_cents, int)
            or self.min_commission_cents < 0
        ):
            raise ValueError(f"FeeConfig.min_commission_cents 必须为非负整数分: {self.min_commission_cents!r}")

    @classmethod
    def from_account_defaults(cls, defaults: AccountDefaults) -> FeeConfig:
        """从工作区 [account] 默认配置构造 FeeConfig。"""
        return cls(
            commission_rate_bps=defaults.commission_rate_bps,
            min_commission_cents=defaults.min_commission_cents,
            stamp_tax_sell_bps=defaults.stamp_tax_sell_bps,
            slippage_bps=defaults.slippage_bps,
        )

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "commission_rate_bps": self.commission_rate_bps,
            "min_commission_cents": self.min_commission_cents,
            "stamp_tax_sell_bps": self.stamp_tax_sell_bps,
            "slippage_bps": self.slippage_bps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeeConfig:
        """从字典还原 FeeConfig。"""
        return cls(
            commission_rate_bps=float(data.get("commission_rate_bps", DEFAULT_ACCOUNT_COMMISSION_RATE_BPS)),
            min_commission_cents=int(data.get("min_commission_cents", DEFAULT_ACCOUNT_MIN_COMMISSION_CENTS)),
            stamp_tax_sell_bps=float(data.get("stamp_tax_sell_bps", DEFAULT_ACCOUNT_STAMP_TAX_SELL_BPS)),
            slippage_bps=float(data.get("slippage_bps", DEFAULT_ACCOUNT_SLIPPAGE_BPS)),
        )


@dataclass(frozen=True)
class MarketQuote:
    """订单撮合使用的不复权原始行情报价。"""

    price: float | None
    limit_up: float | None = None
    limit_down: float | None = None
    suspended: bool = False
    volume: float | None = None
    amount: float | None = None


@dataclass(frozen=True)
class OrderRequest:
    """模拟交易指令请求。"""

    symbol: str
    side: str
    shares: int
    trading_day: str
    reason: str = ""
    run_id: str | None = None
    max_price: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        if self.side not in ("buy", "sell"):
            raise ValueError(f"OrderRequest.side 必须为 'buy' 或 'sell': {self.side!r}")
        if isinstance(self.shares, bool) or not isinstance(self.shares, int):
            raise ValueError(f"OrderRequest.shares 必须为整数: {self.shares!r}")
        parse_iso_date(self.trading_day, "trading_day")


@dataclass(frozen=True)
class PositionState:
    """单只标的持仓状态（成本与份额严格区分 T+1 可卖与当日锁定）。"""

    symbol: str
    total_shares: int
    sellable_shares: int
    locked_today_shares: int
    cost_basis_cents: int
    first_buy_day: str
    last_buy_day: str

    @property
    def avg_cost_cents(self) -> int:
        """每股平均成本（整数分）。"""
        if self.total_shares <= 0:
            return 0
        return _round_cents(Decimal(self.cost_basis_cents) / Decimal(self.total_shares))

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "symbol": self.symbol,
            "total_shares": self.total_shares,
            "sellable_shares": self.sellable_shares,
            "locked_today_shares": self.locked_today_shares,
            "cost_basis_cents": self.cost_basis_cents,
            "first_buy_day": self.first_buy_day,
            "last_buy_day": self.last_buy_day,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PositionState:
        """从字典还原 PositionState。"""
        return cls(
            symbol=str(data["symbol"]),
            total_shares=int(data["total_shares"]),
            sellable_shares=int(data["sellable_shares"]),
            locked_today_shares=int(data["locked_today_shares"]),
            cost_basis_cents=int(data["cost_basis_cents"]),
            first_buy_day=str(data["first_buy_day"]),
            last_buy_day=str(data["last_buy_day"]),
        )


@dataclass(frozen=True)
class AccountState:
    """纯确定性模拟账户状态快照（所有金额为整数分）。"""

    account_id: str
    strategy_id: str
    strategy_version: str
    initial_cash_cents: int
    cash_cents: int
    realized_pnl_cents: int
    fees: FeeConfig
    last_trading_day: str | None
    positions: dict[str, PositionState]
    order_seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "account_id": self.account_id,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "initial_cash_cents": self.initial_cash_cents,
            "cash_cents": self.cash_cents,
            "realized_pnl_cents": self.realized_pnl_cents,
            "fees": self.fees.to_dict(),
            "last_trading_day": self.last_trading_day,
            "positions": {sym: pos.to_dict() for sym, pos in sorted(self.positions.items())},
            "order_seq": self.order_seq,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AccountState:
        """从字典还原 AccountState。"""
        raw_pos = data.get("positions") or {}
        return cls(
            account_id=str(data["account_id"]),
            strategy_id=str(data["strategy_id"]),
            strategy_version=str(data["strategy_version"]),
            initial_cash_cents=int(data["initial_cash_cents"]),
            cash_cents=int(data["cash_cents"]),
            realized_pnl_cents=int(data["realized_pnl_cents"]),
            fees=FeeConfig.from_dict(data.get("fees") or {}),
            last_trading_day=data.get("last_trading_day"),
            positions={str(sym): PositionState.from_dict(p) for sym, p in raw_pos.items()},
            order_seq=int(data.get("order_seq", 0)),
        )


@dataclass(frozen=True)
class LedgerEvent:
    """不可变账本事件流水。"""

    seq: int
    event_type: str
    trading_day: str
    timestamp: datetime
    symbol: str | None
    side: str | None
    requested_shares: int
    filled_shares: int
    raw_price: float | None
    gross_cents: int
    slippage_cents: int
    commission_cents: int
    stamp_tax_cents: int
    net_cash_delta_cents: int
    realized_pnl_delta_cents: int
    reject_code: str | None
    reject_reason: str | None
    run_id: str | None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "seq": self.seq,
            "event_type": self.event_type,
            "trading_day": self.trading_day,
            "timestamp": self.timestamp.isoformat(),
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
            "run_id": self.run_id,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerEvent:
        """从字典还原 LedgerEvent。"""
        return cls(
            seq=int(data["seq"]),
            event_type=str(data["event_type"]),
            trading_day=str(data["trading_day"]),
            timestamp=datetime.fromisoformat(str(data["timestamp"])),
            symbol=data.get("symbol"),
            side=data.get("side"),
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
            run_id=data.get("run_id"),
            note=str(data.get("note", "")),
        )


@dataclass(frozen=True)
class AccountSnapshot:
    """模拟账户日终市值与收益快照。"""

    account_id: str
    trading_day: str
    cash_cents: int
    market_value_cents: int
    equity_cents: int
    initial_cash_cents: int
    realized_pnl_cents: int
    unrealized_pnl_cents: int
    total_return_pct: float
    missing_price_symbols: tuple[str, ...]
    disclaimer: str = "前向模拟扣费账本（非真实资金实盘）"

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "account_id": self.account_id,
            "trading_day": self.trading_day,
            "cash_cents": self.cash_cents,
            "market_value_cents": self.market_value_cents,
            "equity_cents": self.equity_cents,
            "initial_cash_cents": self.initial_cash_cents,
            "realized_pnl_cents": self.realized_pnl_cents,
            "unrealized_pnl_cents": self.unrealized_pnl_cents,
            "total_return_pct": self.total_return_pct,
            "missing_price_symbols": list(self.missing_price_symbols),
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AccountSnapshot:
        """从字典还原 AccountSnapshot。"""
        return cls(
            account_id=str(data["account_id"]),
            trading_day=str(data["trading_day"]),
            cash_cents=int(data["cash_cents"]),
            market_value_cents=int(data["market_value_cents"]),
            equity_cents=int(data["equity_cents"]),
            initial_cash_cents=int(data["initial_cash_cents"]),
            realized_pnl_cents=int(data["realized_pnl_cents"]),
            unrealized_pnl_cents=int(data["unrealized_pnl_cents"]),
            total_return_pct=float(data["total_return_pct"]),
            missing_price_symbols=tuple(str(s) for s in (data.get("missing_price_symbols") or ())),
            disclaimer=str(data.get("disclaimer") or "前向模拟扣费账本（非真实资金实盘）"),
        )


def rollover_day(state: AccountState, trading_day: str) -> AccountState:
    """推进账户交易日并在跨日时将昨日锁仓份额解锁为可卖份额（纯函数）。"""
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat()
    if state.last_trading_day is not None and day_iso < state.last_trading_day:
        raise LedgerError(f"交易日不能倒退: {day_iso} < {state.last_trading_day}")
    if state.last_trading_day is not None and day_iso == state.last_trading_day:
        return state

    unlocked_positions = {
        sym: PositionState(
            symbol=pos.symbol,
            total_shares=pos.total_shares,
            sellable_shares=pos.total_shares,
            locked_today_shares=0,
            cost_basis_cents=pos.cost_basis_cents,
            first_buy_day=pos.first_buy_day,
            last_buy_day=pos.last_buy_day,
        )
        for sym, pos in state.positions.items()
    }
    return AccountState(
        account_id=state.account_id,
        strategy_id=state.strategy_id,
        strategy_version=state.strategy_version,
        initial_cash_cents=state.initial_cash_cents,
        cash_cents=state.cash_cents,
        realized_pnl_cents=state.realized_pnl_cents,
        fees=state.fees,
        last_trading_day=day_iso,
        positions=unlocked_positions,
        order_seq=state.order_seq,
    )


def _rejected_event(
    seq: int,
    order: OrderRequest,
    raw_price: float | None,
    ts: datetime,
    code: str,
    reason: str,
) -> LedgerEvent:
    return LedgerEvent(
        seq=seq,
        event_type="order_rejected",
        trading_day=order.trading_day,
        timestamp=ts,
        symbol=order.symbol,
        side=order.side,
        requested_shares=order.shares,
        filled_shares=0,
        raw_price=raw_price,
        gross_cents=0,
        slippage_cents=0,
        commission_cents=0,
        stamp_tax_cents=0,
        net_cash_delta_cents=0,
        realized_pnl_delta_cents=0,
        reject_code=code,
        reject_reason=reason,
        run_id=order.run_id,
        note=order.reason,
    )


def validate_participation_pct(max_daily_amount_participation_pct: float | None) -> float | None:
    """校验单笔买入占标的当日成交额参与率上限（None 表示不启用，启用时须位于 (0, 100]）。"""
    if max_daily_amount_participation_pct is None:
        return None
    if isinstance(max_daily_amount_participation_pct, bool) or not isinstance(
        max_daily_amount_participation_pct, (int, float)
    ):
        raise ValueError(
            f"max_daily_amount_participation_pct 必须为 (0, 100] 的有限数值或 None: {max_daily_amount_participation_pct!r}"
        )
    val = float(max_daily_amount_participation_pct)
    if not math.isfinite(val) or val <= 0.0 or val > 100.0:
        raise ValueError(
            f"max_daily_amount_participation_pct 必须为 (0, 100] 的有限数值或 None: {max_daily_amount_participation_pct!r}"
        )
    return val


def compute_participation_cap_shares(
    daily_amount: float,
    max_participation_pct: float,
    price: float,
    *,
    symbol: str | None = None,
) -> int:
    """按标的当日成交额 × 参与率上限与分板整手规则计算单笔最大可买股数（与 Rust 整数核逐股一致）。"""
    if (
        isinstance(daily_amount, bool)
        or not isinstance(daily_amount, (int, float))
        or not math.isfinite(float(daily_amount))
        or float(daily_amount) <= 0.0
    ):
        return 0
    pct = validate_participation_pct(max_participation_pct)
    assert pct is not None
    if (
        isinstance(price, bool)
        or not isinstance(price, (int, float))
        or not math.isfinite(float(price))
        or float(price) <= 0.0
    ):
        return 0

    amount_cents = _round_cents(Decimal(str(float(daily_amount))) * Decimal("100"))
    pct_micro = int((Decimal(str(pct)) * Decimal("1000000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    price_micro = int((Decimal(str(float(price))) * Decimal("1000000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if amount_cents <= 0 or pct_micro <= 0 or price_micro <= 0:
        return 0
    if is_star_board_symbol(symbol):
        raw_shares = (amount_cents * pct_micro) // (price_micro * 10_000)
        return raw_shares if raw_shares >= 200 else 0
    lots = (amount_cents * pct_micro) // (price_micro * 1_000_000)
    return lots * 100 if lots > 0 else 0


def apply_order(
    state: AccountState,
    order: OrderRequest,
    market: MarketQuote,
    *,
    timestamp: datetime | None = None,
    max_daily_amount_participation_pct: float | None = None,
) -> tuple[AccountState, LedgerEvent]:
    """纯确定性 A 股撮合状态转换函数（整手、T+1、涨跌停/停牌拦截、可选成交额参与率缩量/拒单、整数分费用）。"""
    cap_pct = validate_participation_pct(max_daily_amount_participation_pct)
    rolled = rollover_day(state, order.trading_day)
    seq = rolled.order_seq + 1
    ts = _ensure_tz(timestamp or now_shanghai())

    def reject(code: str, reason: str) -> tuple[AccountState, LedgerEvent]:
        new_state = AccountState(
            account_id=rolled.account_id,
            strategy_id=rolled.strategy_id,
            strategy_version=rolled.strategy_version,
            initial_cash_cents=rolled.initial_cash_cents,
            cash_cents=rolled.cash_cents,
            realized_pnl_cents=rolled.realized_pnl_cents,
            fees=rolled.fees,
            last_trading_day=rolled.last_trading_day,
            positions=dict(rolled.positions),
            order_seq=seq,
        )
        return new_state, _rejected_event(seq, order, market.price, ts, code, reason)

    if (
        market.suspended
        or market.price is None
        or not math.isfinite(float(market.price))
        or float(market.price) <= 0
        or (market.volume is not None and market.volume <= 0)
    ):
        return reject("SUSPENDED_OR_NO_PRICE", "标的停牌、零成交量或缺少有效价格，不可成交")

    price = float(market.price)
    price_dec = Decimal(str(price))
    shares_dec = Decimal(order.shares)
    slip_rate = Decimal(str(rolled.fees.slippage_bps)) / Decimal("10000")
    comm_rate = Decimal(str(rolled.fees.commission_rate_bps)) / Decimal("10000")
    tax_rate = Decimal(str(rolled.fees.stamp_tax_sell_bps)) / Decimal("10000")

    if order.side == "buy":
        if is_star_board_symbol(order.symbol):
            if order.shares < 200:
                return reject("INVALID_LOT_SIZE", f"科创板买入须不少于 200 股（以上按 1 股递增），收到 {order.shares}")
        elif order.shares <= 0 or order.shares % 100 != 0:
            return reject("INVALID_LOT_SIZE", f"A 股买入须为 100 股正整数倍，收到 {order.shares}")
        if market.limit_up is not None and price >= float(market.limit_up) - 1e-4:
            return reject("LIMIT_UP_NO_BUY", f"现价 {price:.2f} 已涨停（{market.limit_up:.2f}），涨停不买")
        if order.max_price is not None and price > float(order.max_price) + 1e-6:
            return reject("ABOVE_MAX_PRICE", f"现价 {price:.2f} 高于最高可接受价 {order.max_price:.2f}")

        eff_shares = order.shares
        eff_note = order.reason
        if cap_pct is not None and market.amount is not None:
            amt_val = float(market.amount)
            cap_shares = (
                compute_participation_cap_shares(amt_val, cap_pct, price, symbol=order.symbol)
                if math.isfinite(amt_val) and amt_val > 0.0
                else 0
            )
            if eff_shares > cap_shares:
                min_sh = min_buy_shares(order.symbol)
                if cap_shares < min_sh:
                    return reject(
                        "EXCEEDS_PARTICIPATION_CAP",
                        f"当日成交额 {amt_val:.2f} 元 × 参与率上限 {cap_pct:g}% 向下取整不足最低买入 {min_sh} 股",
                    )
                eff_shares = cap_shares
                shrink_tag = f"[参与率缩量 {order.shares}->{eff_shares}股]"
                eff_note = f"{order.reason} {shrink_tag}".strip()

        eff_shares_dec = Decimal(eff_shares)
        raw_gross = _round_cents(price_dec * eff_shares_dec * Decimal("100"))
        gross = _round_cents(price_dec * (Decimal("1") + slip_rate) * eff_shares_dec * Decimal("100"))
        slippage = gross - raw_gross
        commission = max(rolled.fees.min_commission_cents, _round_cents(Decimal(gross) * comm_rate))
        total_cost = gross + commission
        if total_cost > rolled.cash_cents:
            return reject("INSUFFICIENT_CASH", f"可用资金 {rolled.cash_cents} 分不足以支付 {total_cost} 分")

        new_positions = dict(rolled.positions)
        prev_pos = new_positions.get(order.symbol)
        if prev_pos is None:
            new_positions[order.symbol] = PositionState(
                symbol=order.symbol,
                total_shares=eff_shares,
                sellable_shares=0,
                locked_today_shares=eff_shares,
                cost_basis_cents=total_cost,
                first_buy_day=order.trading_day,
                last_buy_day=order.trading_day,
            )
        else:
            new_positions[order.symbol] = PositionState(
                symbol=order.symbol,
                total_shares=prev_pos.total_shares + eff_shares,
                sellable_shares=prev_pos.sellable_shares,
                locked_today_shares=prev_pos.locked_today_shares + eff_shares,
                cost_basis_cents=prev_pos.cost_basis_cents + total_cost,
                first_buy_day=prev_pos.first_buy_day,
                last_buy_day=order.trading_day,
            )

        new_state = AccountState(
            account_id=rolled.account_id,
            strategy_id=rolled.strategy_id,
            strategy_version=rolled.strategy_version,
            initial_cash_cents=rolled.initial_cash_cents,
            cash_cents=rolled.cash_cents - total_cost,
            realized_pnl_cents=rolled.realized_pnl_cents,
            fees=rolled.fees,
            last_trading_day=rolled.last_trading_day,
            positions=new_positions,
            order_seq=seq,
        )
        ev = LedgerEvent(
            seq=seq,
            event_type="order_filled",
            trading_day=order.trading_day,
            timestamp=ts,
            symbol=order.symbol,
            side="buy",
            requested_shares=order.shares,
            filled_shares=eff_shares,
            raw_price=price,
            gross_cents=gross,
            slippage_cents=slippage,
            commission_cents=commission,
            stamp_tax_cents=0,
            net_cash_delta_cents=-total_cost,
            realized_pnl_delta_cents=0,
            reject_code=None,
            reject_reason=None,
            run_id=order.run_id,
            note=eff_note,
        )
        return new_state, ev

    # Sell side
    pos = rolled.positions.get(order.symbol)
    if pos is None or order.shares <= 0:
        return reject("NO_POSITION", f"无 {order.symbol} 持仓或卖出股数非正")
    if order.shares > pos.sellable_shares:
        return reject(
            "T1_LOCKED",
            f"T+1 可卖数量不足：申请卖出 {order.shares} 股，当前可卖 {pos.sellable_shares} 股（总持仓 {pos.total_shares}）",
        )
    if order.shares < pos.sellable_shares:
        if is_star_board_symbol(order.symbol):
            if order.shares < 200:
                return reject("INVALID_LOT_SIZE", f"科创板部分卖出须不少于 200 股（清仓 {pos.sellable_shares} 股可零股）")
        elif order.shares % 100 != 0:
            return reject("INVALID_LOT_SIZE", f"部分卖出须为 100 股整数倍（清仓 {pos.sellable_shares} 股可零股）")
    if market.limit_down is not None and price <= float(market.limit_down) + 1e-4:
        return reject("LIMIT_DOWN_NO_SELL", f"现价 {price:.2f} 已跌停（{market.limit_down:.2f}），跌停不卖")

    raw_gross = _round_cents(price_dec * shares_dec * Decimal("100"))
    gross = _round_cents(price_dec * (Decimal("1") - slip_rate) * shares_dec * Decimal("100"))
    slippage = raw_gross - gross
    commission = max(rolled.fees.min_commission_cents, _round_cents(Decimal(gross) * comm_rate))
    stamp_tax = _round_cents(Decimal(gross) * tax_rate)
    net_proceeds = gross - commission - stamp_tax

    if order.shares == pos.total_shares:
        released_cost = pos.cost_basis_cents
    else:
        released_cost = _round_cents(
            Decimal(pos.cost_basis_cents) * shares_dec / Decimal(pos.total_shares)
        )
    pnl_delta = net_proceeds - released_cost

    new_positions = dict(rolled.positions)
    rem_total = pos.total_shares - order.shares
    if rem_total == 0:
        del new_positions[order.symbol]
    else:
        new_positions[order.symbol] = PositionState(
            symbol=pos.symbol,
            total_shares=rem_total,
            sellable_shares=pos.sellable_shares - order.shares,
            locked_today_shares=pos.locked_today_shares,
            cost_basis_cents=pos.cost_basis_cents - released_cost,
            first_buy_day=pos.first_buy_day,
            last_buy_day=pos.last_buy_day,
        )

    new_state = AccountState(
        account_id=rolled.account_id,
        strategy_id=rolled.strategy_id,
        strategy_version=rolled.strategy_version,
        initial_cash_cents=rolled.initial_cash_cents,
        cash_cents=rolled.cash_cents + net_proceeds,
        realized_pnl_cents=rolled.realized_pnl_cents + pnl_delta,
        fees=rolled.fees,
        last_trading_day=rolled.last_trading_day,
        positions=new_positions,
        order_seq=seq,
    )
    ev = LedgerEvent(
        seq=seq,
        event_type="order_filled",
        trading_day=order.trading_day,
        timestamp=ts,
        symbol=order.symbol,
        side="sell",
        requested_shares=order.shares,
        filled_shares=order.shares,
        raw_price=price,
        gross_cents=gross,
        slippage_cents=slippage,
        commission_cents=commission,
        stamp_tax_cents=stamp_tax,
        net_cash_delta_cents=net_proceeds,
        realized_pnl_delta_cents=pnl_delta,
        reject_code=None,
        reject_reason=None,
        run_id=order.run_id,
        note=order.reason,
    )
    return new_state, ev


def compute_snapshot(
    state: AccountState,
    trading_day: str,
    prices_by_symbol: dict[str, float | None],
) -> AccountSnapshot:
    """按交易日计算账户净值快照，缺失价格显式标记并按成本暂估（绝不按 0 估值）。"""
    rolled = rollover_day(state, trading_day)
    normalized_prices: dict[str, float | None] = {}
    for raw_sym, px in prices_by_symbol.items():
        try:
            normalized_prices[normalize_symbol(raw_sym)] = px
        except ValueError:
            continue

    market_value = 0
    missing_syms: list[str] = []
    for sym, pos in sorted(rolled.positions.items()):
        px = normalized_prices.get(sym)
        if px is None or not math.isfinite(float(px)) or float(px) <= 0:
            missing_syms.append(sym)
            market_value += pos.cost_basis_cents
        else:
            market_value += _round_cents(Decimal(str(float(px))) * Decimal(pos.total_shares) * Decimal("100"))

    equity = rolled.cash_cents + market_value
    unrealized = equity - rolled.initial_cash_cents - rolled.realized_pnl_cents
    ret_pct = round((equity / rolled.initial_cash_cents - 1.0) * 100.0, 4) if rolled.initial_cash_cents > 0 else 0.0
    return AccountSnapshot(
        account_id=rolled.account_id,
        trading_day=rolled.last_trading_day or parse_iso_date(trading_day, "trading_day").isoformat(),
        cash_cents=rolled.cash_cents,
        market_value_cents=market_value,
        equity_cents=equity,
        initial_cash_cents=rolled.initial_cash_cents,
        realized_pnl_cents=rolled.realized_pnl_cents,
        unrealized_pnl_cents=unrealized,
        total_return_pct=ret_pct,
        missing_price_symbols=tuple(missing_syms),
    )


def account_id_for(strategy_id: str, strategy_version: str) -> str:
    """按策略编号与版本生成隔离账户目录名。"""
    if not strategy_id or not _VERSION_SAFE_RE.match(strategy_id):
        raise LedgerError(f"非法 strategy_id: {strategy_id!r}")
    if not strategy_version or not _VERSION_SAFE_RE.match(strategy_version):
        raise LedgerError(f"非法 strategy_version: {strategy_version!r}")
    return f"{strategy_id}__v{strategy_version}"


def _account_dir(settings: Settings, strategy_id: str, strategy_version: str) -> Path:
    return settings.path("accounts") / account_id_for(strategy_id, strategy_version)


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


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(payload, ensure_ascii=False) + "\n")


def init_account(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    *,
    initial_cash_cents: int | None = None,
    fees: FeeConfig | None = None,
    trading_day: str | None = None,
    now: datetime | None = None,
) -> AccountState:
    """初始化策略版本专属前向模拟账户；未传参数时读取 [account] 默认配置，已存在时拒绝覆盖。"""
    defaults = settings.account_defaults()
    cash_cents = defaults.initial_cash_cents if initial_cash_cents is None else initial_cash_cents
    if isinstance(cash_cents, bool) or not isinstance(cash_cents, int) or cash_cents <= 0:
        raise ValueError(f"initial_cash_cents 必须为正整数分: {cash_cents!r}")

    acc_dir = _account_dir(settings, strategy_id, strategy_version)
    state_file = acc_dir / "state.json"
    events_file = acc_dir / "events.jsonl"
    if state_file.exists() or events_file.exists():
        raise LedgerError(f"模拟账户 {acc_dir.name} 已存在，禁止重复初始化覆盖或原地改写初始本金")

    ts = _ensure_tz(now or now_shanghai())
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat() if trading_day else None
    fee_cfg = fees if fees is not None else FeeConfig.from_account_defaults(defaults)
    acc_id = acc_dir.name
    state = AccountState(
        account_id=acc_id,
        strategy_id=strategy_id,
        strategy_version=strategy_version,
        initial_cash_cents=cash_cents,
        cash_cents=cash_cents,
        realized_pnl_cents=0,
        fees=fee_cfg,
        last_trading_day=day_iso,
        positions={},
        order_seq=0,
    )

    init_meta = json.dumps(
        {
            "account_id": acc_id,
            "strategy_id": strategy_id,
            "strategy_version": strategy_version,
            "initial_cash_cents": cash_cents,
            "fees": fee_cfg.to_dict(),
            "last_trading_day": day_iso,
        },
        ensure_ascii=False,
    )
    init_event = LedgerEvent(
        seq=0,
        event_type="init",
        trading_day=day_iso or ts.date().isoformat(),
        timestamp=ts,
        symbol=None,
        side=None,
        requested_shares=0,
        filled_shares=0,
        raw_price=None,
        gross_cents=0,
        slippage_cents=0,
        commission_cents=0,
        stamp_tax_cents=0,
        net_cash_delta_cents=cash_cents,
        realized_pnl_delta_cents=0,
        reject_code=None,
        reject_reason=None,
        run_id=None,
        note=init_meta,
    )
    _append_jsonl(events_file, init_event.to_dict())
    _atomic_write_json(state_file, state.to_dict())
    return state


def account_exists(settings: Settings, strategy_id: str, strategy_version: str) -> bool:
    """判断指定策略版本的模拟账户是否已初始化。"""
    return (_account_dir(settings, strategy_id, strategy_version) / "state.json").is_file()


def ensure_account(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    *,
    initial_cash_cents: int | None = None,
    fees: FeeConfig | None = None,
    trading_day: str | None = None,
    now: datetime | None = None,
) -> tuple[AccountState, bool]:
    """若策略版本尚无模拟账户则按配置自动初始化；已存在时原样加载，绝不改写初始本金。"""
    if account_exists(settings, strategy_id, strategy_version):
        return load_account(settings, strategy_id, strategy_version), False
    state = init_account(
        settings,
        strategy_id,
        strategy_version,
        initial_cash_cents=initial_cash_cents,
        fees=fees,
        trading_day=trading_day,
        now=now,
    )
    return state, True


def load_account(settings: Settings, strategy_id: str, strategy_version: str) -> AccountState:
    """读取模拟账户最新持久化状态。"""
    state_file = _account_dir(settings, strategy_id, strategy_version) / "state.json"
    if not state_file.is_file():
        raise LedgerError(f"模拟账户不存在: {state_file.parent.name}")
    payload = json.loads(state_file.read_text(encoding="utf-8"))
    return AccountState.from_dict(payload)


def load_nav_history(settings: Settings, strategy_id: str, strategy_version: str) -> list[AccountSnapshot]:
    """只读读取模拟账户净值历史序列。"""
    acc_dir = _account_dir(settings, strategy_id, strategy_version)
    if not (acc_dir / "state.json").is_file():
        raise LedgerError(f"模拟账户不存在: {acc_dir.name}")
    nav_file = acc_dir / "nav_history.jsonl"
    if not nav_file.is_file():
        return []
    return [
        AccountSnapshot.from_dict(json.loads(ln))
        for ln in nav_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def load_account_events(settings: Settings, strategy_id: str, strategy_version: str) -> list[LedgerEvent]:
    """只读读取模拟账户事件流水列表。"""
    acc_dir = _account_dir(settings, strategy_id, strategy_version)
    events_file = acc_dir / "events.jsonl"
    if not events_file.is_file():
        raise LedgerError(f"模拟账户流水文件不存在: {acc_dir.name}")
    return [
        LedgerEvent.from_dict(json.loads(ln))
        for ln in events_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def replay_account(settings: Settings, strategy_id: str, strategy_version: str) -> AccountState:
    """仅从 events.jsonl 从头重放并重建完整模拟账户状态。"""
    events_file = _account_dir(settings, strategy_id, strategy_version) / "events.jsonl"
    if not events_file.is_file():
        raise LedgerError(f"模拟账户流水文件不存在: {events_file.parent.name}")

    lines = [ln for ln in events_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise LedgerError("模拟账户流水文件为空")

    init_ev = LedgerEvent.from_dict(json.loads(lines[0]))
    if init_ev.event_type != "init":
        raise LedgerError("流水首条记录不是 init 事件")
    meta = json.loads(init_ev.note)
    state = AccountState(
        account_id=str(meta["account_id"]),
        strategy_id=str(meta["strategy_id"]),
        strategy_version=str(meta["strategy_version"]),
        initial_cash_cents=int(meta["initial_cash_cents"]),
        cash_cents=int(meta["initial_cash_cents"]),
        realized_pnl_cents=0,
        fees=FeeConfig.from_dict(meta.get("fees") or {}),
        last_trading_day=meta.get("last_trading_day"),
        positions={},
        order_seq=0,
    )

    for raw_line in lines[1:]:
        ev = LedgerEvent.from_dict(json.loads(raw_line))
        if ev.event_type in ("day_rollover", "sim_run_applied"):
            rolled = rollover_day(state, ev.trading_day)
            state = AccountState(
                account_id=rolled.account_id,
                strategy_id=rolled.strategy_id,
                strategy_version=rolled.strategy_version,
                initial_cash_cents=rolled.initial_cash_cents,
                cash_cents=rolled.cash_cents,
                realized_pnl_cents=rolled.realized_pnl_cents,
                fees=rolled.fees,
                last_trading_day=rolled.last_trading_day,
                positions=rolled.positions,
                order_seq=ev.seq,
            )
            continue

        if ev.event_type in ("order_filled", "order_rejected"):
            order = OrderRequest(
                symbol=str(ev.symbol),
                side=str(ev.side),
                shares=ev.filled_shares if ev.event_type == "order_filled" else ev.requested_shares,
                trading_day=ev.trading_day,
                reason=ev.note,
                run_id=ev.run_id,
            )
            if ev.event_type == "order_rejected":
                rolled = rollover_day(state, ev.trading_day)
                state = AccountState(
                    account_id=rolled.account_id,
                    strategy_id=rolled.strategy_id,
                    strategy_version=rolled.strategy_version,
                    initial_cash_cents=rolled.initial_cash_cents,
                    cash_cents=rolled.cash_cents,
                    realized_pnl_cents=rolled.realized_pnl_cents,
                    fees=rolled.fees,
                    last_trading_day=rolled.last_trading_day,
                    positions=rolled.positions,
                    order_seq=ev.seq,
                )
            else:
                state, replayed_ev = apply_order(
                    state,
                    order,
                    MarketQuote(price=ev.raw_price),
                    timestamp=ev.timestamp,
                )
                if replayed_ev.net_cash_delta_cents != ev.net_cash_delta_cents or replayed_ev.seq != ev.seq:
                    raise LedgerError(f"流水重放出现不一致 seq={ev.seq}")
            continue

        raise LedgerError(f"未知流水事件类型: {ev.event_type!r}")

    return state


def submit_order(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    order: OrderRequest,
    market: MarketQuote,
    *,
    now: datetime | None = None,
    max_daily_amount_participation_pct: float | None = None,
) -> tuple[AccountState, LedgerEvent]:
    """执行单笔模拟订单并将流水追加与状态快照持久化。"""
    state = load_account(settings, strategy_id, strategy_version)
    new_state, event = apply_order(
        state,
        order,
        market,
        timestamp=now,
        max_daily_amount_participation_pct=max_daily_amount_participation_pct,
    )
    acc_dir = _account_dir(settings, strategy_id, strategy_version)
    _append_jsonl(acc_dir / "events.jsonl", event.to_dict())
    _atomic_write_json(acc_dir / "state.json", new_state.to_dict())
    return new_state, event


def mark_to_market(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    trading_day: str | date,
    prices_by_symbol: dict[str, float | None],
    *,
    now: datetime | None = None,
) -> AccountSnapshot:
    """推进账户交易日（必要时记录日切事件）并追加写入净值历史。"""
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat()
    state = load_account(settings, strategy_id, strategy_version)
    acc_dir = _account_dir(settings, strategy_id, strategy_version)

    if state.last_trading_day is None or day_iso > state.last_trading_day:
        rolled = rollover_day(state, day_iso)
        seq = rolled.order_seq + 1
        new_state = AccountState(
            account_id=rolled.account_id,
            strategy_id=rolled.strategy_id,
            strategy_version=rolled.strategy_version,
            initial_cash_cents=rolled.initial_cash_cents,
            cash_cents=rolled.cash_cents,
            realized_pnl_cents=rolled.realized_pnl_cents,
            fees=rolled.fees,
            last_trading_day=rolled.last_trading_day,
            positions=rolled.positions,
            order_seq=seq,
        )
        rollover_ev = LedgerEvent(
            seq=seq,
            event_type="day_rollover",
            trading_day=day_iso,
            timestamp=_ensure_tz(now or now_shanghai()),
            symbol=None,
            side=None,
            requested_shares=0,
            filled_shares=0,
            raw_price=None,
            gross_cents=0,
            slippage_cents=0,
            commission_cents=0,
            stamp_tax_cents=0,
            net_cash_delta_cents=0,
            realized_pnl_delta_cents=0,
            reject_code=None,
            reject_reason=None,
            run_id=None,
            note="交易日切换解锁 T+1 可卖数量",
        )
        _append_jsonl(acc_dir / "events.jsonl", rollover_ev.to_dict())
        _atomic_write_json(acc_dir / "state.json", new_state.to_dict())
        state = new_state
    elif day_iso < state.last_trading_day:
        raise LedgerError(f"交易日不能倒退: {day_iso} < {state.last_trading_day}")

    snap = compute_snapshot(state, day_iso, prices_by_symbol)
    nav_file = acc_dir / "nav_history.jsonl"
    existing_lines: list[dict[str, Any]] = []
    if nav_file.is_file():
        for raw_ln in nav_file.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            item = json.loads(raw_ln)
            if item.get("trading_day") != day_iso:
                existing_lines.append(item)
    existing_lines.append(snap.to_dict())
    tmp_nav = nav_file.with_name(f".{nav_file.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp_nav.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in existing_lines),
            encoding="utf-8",
        )
        os.replace(tmp_nav, nav_file)
    finally:
        if tmp_nav.exists():
            try:
                tmp_nav.unlink()
            except OSError:
                pass
    return snap


def account_positions_as_inputs(state: AccountState) -> list[PositionInput]:
    """将模拟账户持仓转为策略退出检查所需的 PositionInput 列表。"""
    return [
        PositionInput(
            symbol=pos.symbol,
            entry_date=pos.last_buy_day,
            entry_price=round(pos.avg_cost_cents / 100.0, 4),
            shares=pos.total_shares,
        )
        for _, pos in sorted(state.positions.items())
        if pos.total_shares > 0
    ]


@dataclass(frozen=True)
class ExitIntent:
    """待由账本校验 T+1 与撮合执行的模拟卖出意向。"""

    symbol: str
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))


@dataclass(frozen=True)
class BuyIntent:
    """待由账本按总资产权重整手计算并撮合执行的模拟买入意向。"""

    symbol: str
    target_weight_pct: float | None
    max_price: float | None = None
    reason: str = ""
    industry: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        if self.industry is not None:
            txt = str(self.industry).strip()
            object.__setattr__(self, "industry", txt or None)


@dataclass(frozen=True)
class SimRunOutcome:
    """单次归档驱动前向模拟推进的标准化结果。"""

    account_id: str
    run_id: str
    trading_day: str
    already_applied: bool
    skipped: bool
    events: tuple[LedgerEvent, ...]
    skipped_exits: tuple[dict[str, str], ...]
    skipped_buys: tuple[dict[str, str], ...]
    state: AccountState

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        filled = sum(1 for ev in self.events if ev.event_type == "order_filled")
        rejected = sum(1 for ev in self.events if ev.event_type == "order_rejected")
        return {
            "account_id": self.account_id,
            "run_id": self.run_id,
            "trading_day": self.trading_day,
            "already_applied": self.already_applied,
            "skipped": self.skipped,
            "filled_count": filled,
            "rejected_count": rejected,
            "events": [ev.to_dict() for ev in self.events],
            "skipped_exits": [dict(item) for item in self.skipped_exits],
            "skipped_buys": [dict(item) for item in self.skipped_buys],
            "account": {
                "cash_cents": self.state.cash_cents,
                "initial_cash_cents": self.state.initial_cash_cents,
                "realized_pnl_cents": self.state.realized_pnl_cents,
                "positions_count": len(self.state.positions),
                "last_trading_day": self.state.last_trading_day,
                "order_seq": self.state.order_seq,
            },
        }


def has_applied_run(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    run_id: str,
) -> bool:
    """判断指定归档 run_id 是否已在账户流水中驱动过模拟推进。"""
    if not isinstance(run_id, str) or not run_id.strip():
        raise LedgerError("run_id 不能为空")
    events = load_account_events(settings, strategy_id, strategy_version)
    return any(ev.run_id == run_id for ev in events)


def is_star_board_symbol(symbol: str | None) -> bool:
    """判断标的是否为上交所科创板股票（68xxxx.SH，最低买入 200 股且以上按 1 股递增）。"""
    if not symbol:
        return False
    try:
        norm = normalize_symbol(symbol)
    except ValueError:
        norm = str(symbol).strip().upper()
    return norm.startswith("68") and norm.endswith(".SH")


def min_buy_shares(symbol: str | None = None) -> int:
    """返回标的最低买入股数（科创板 200 股，其余 A 股 100 股）。"""
    return 200 if is_star_board_symbol(symbol) else 100


def compute_target_buy_shares(
    equity_cents: int,
    target_weight_pct: float,
    price: float,
    *,
    symbol: str | None = None,
) -> int:
    """按账户最新总资产 × target_weight_pct 与标的分板规则计算目标买入股数。

    - 科创板（68xxxx.SH）：最低 200 股，200 股以上按 1 股递增；不足 200 股返回 0。
    - 其余 A 股（或未传入 symbol）：向下取整为 100 股整数倍；不足 100 股返回 0。
    """
    if (
        isinstance(equity_cents, bool)
        or not isinstance(equity_cents, int)
        or equity_cents <= 0
    ):
        return 0
    if (
        isinstance(target_weight_pct, bool)
        or not isinstance(target_weight_pct, (int, float))
        or not math.isfinite(float(target_weight_pct))
        or float(target_weight_pct) <= 0
    ):
        return 0
    if (
        isinstance(price, bool)
        or not isinstance(price, (int, float))
        or not math.isfinite(float(price))
        or float(price) <= 0
    ):
        return 0

    budget_cents = Decimal(equity_cents) * Decimal(str(float(target_weight_pct))) / Decimal("100")
    if is_star_board_symbol(symbol):
        share_cost_cents = Decimal(str(float(price))) * Decimal("100")
        if share_cost_cents <= 0:
            return 0
        raw_shares = int(budget_cents // share_cost_cents)
        return raw_shares if raw_shares >= 200 else 0

    lot_cost_cents = Decimal(str(float(price))) * Decimal("10000")
    if lot_cost_cents <= 0:
        return 0
    lots = int(budget_cents // lot_cost_cents)
    return max(0, lots) * 100


def _is_untradable_quote(market: MarketQuote) -> bool:
    return (
        market.suspended
        or market.price is None
        or not math.isfinite(float(market.price))
        or float(market.price) <= 0
        or (market.volume is not None and market.volume <= 0)
    )


def apply_sim_run(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    *,
    run_id: str,
    trading_day: str | date,
    exit_intents: list[ExitIntent] | tuple[ExitIntent, ...],
    buy_intents: list[BuyIntent] | tuple[BuyIntent, ...],
    quotes_by_symbol: dict[str, MarketQuote],
    max_positions: int | None = None,
    max_per_industry: int | None = None,
    held_industries: dict[str, str | None] | None = None,
    max_daily_amount_participation_pct: float | None = None,
    now: datetime | None = None,
) -> SimRunOutcome:
    """按单个 confirm 归档 run_id 原子防重地先卖后买推进模拟账本（纯规则留在 ledger）。"""
    if not isinstance(run_id, str) or not run_id.strip():
        raise LedgerError("run_id 不能为空")
    if max_positions is not None:
        if isinstance(max_positions, bool) or not isinstance(max_positions, int) or max_positions < 0:
            raise ValueError(f"max_positions 必须为非负整数或 None: {max_positions!r}")
    if max_per_industry is not None:
        if isinstance(max_per_industry, bool) or not isinstance(max_per_industry, int) or max_per_industry < 0:
            raise ValueError(f"max_per_industry 必须为非负整数或 None: {max_per_industry!r}")
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat()
    state = load_account(settings, strategy_id, strategy_version)

    if has_applied_run(settings, strategy_id, strategy_version, run_id):
        return SimRunOutcome(
            account_id=state.account_id,
            run_id=run_id,
            trading_day=day_iso,
            already_applied=True,
            skipped=True,
            events=(),
            skipped_exits=(),
            skipped_buys=(),
            state=state,
        )

    # 先验证交易日不倒退并获得当日 T+1 解锁后的逻辑视角
    rolled_check = rollover_day(state, day_iso)
    norm_quotes: dict[str, MarketQuote] = {}
    for raw_sym, q in quotes_by_symbol.items():
        norm_quotes[normalize_symbol(raw_sym)] = q

    events: list[LedgerEvent] = []
    skipped_exits: list[dict[str, str]] = []
    skipped_buys: list[dict[str, str]] = []
    ts = _ensure_tz(now or now_shanghai())

    # 1. 先退出检查卖出（仅对已过 A 股 T+1 限卖保护的可卖持仓提交模拟卖出）
    seen_exits: set[str] = set()
    exited_symbols: set[str] = set()
    for intent in exit_intents:
        sym = intent.symbol
        if sym in seen_exits:
            continue
        seen_exits.add(sym)
        pos = rolled_check.positions.get(sym)
        if pos is None or pos.total_shares <= 0:
            skipped_exits.append({"symbol": sym, "reason": "账户当前无该标的持仓，跳过卖出"})
            continue
        if pos.sellable_shares <= 0:
            skipped_exits.append(
                {"symbol": sym, "reason": "当日买入受 A 股 T+1 限卖保护，次交易日方可卖出"}
            )
            continue
        market = norm_quotes.get(sym) or MarketQuote(price=None, suspended=True)
        order = OrderRequest(
            symbol=sym,
            side="sell",
            shares=pos.sellable_shares,
            trading_day=day_iso,
            reason=intent.reason or "持仓退出检查触发模拟卖出",
            run_id=run_id,
        )
        state, ev = submit_order(settings, strategy_id, strategy_version, order, market, now=ts)
        events.append(ev)
        if ev.event_type == "order_filled":
            exited_symbols.add(sym)
        rolled_check = rollover_day(state, day_iso)

    # 2. 再按复核结果对当前未持有标的买入（避免重复加仓，亦不同窗反手买回刚退出标的，并执行持仓数/单行业上限）
    mark_prices: dict[str, float | None] = {
        sym: (float(q.price) if q.price is not None and math.isfinite(float(q.price)) and float(q.price) > 0 else None)
        for sym, q in norm_quotes.items()
    }
    norm_held_ind: dict[str, str] = {}
    if held_industries:
        for raw_s, raw_ind in held_industries.items():
            if not raw_ind or not str(raw_ind).strip():
                continue
            try:
                norm_held_ind[normalize_symbol(raw_s)] = str(raw_ind).strip()
            except ValueError:
                continue
    ind_counts: dict[str, int] = {}
    for held_s, pos in state.positions.items():
        if pos.total_shares > 0:
            ind_val = norm_held_ind.get(held_s)
            if ind_val:
                ind_counts[ind_val] = ind_counts.get(ind_val, 0) + 1

    seen_buys: set[str] = set()
    for intent in buy_intents:
        sym = intent.symbol
        if sym in seen_buys:
            continue
        seen_buys.add(sym)
        if sym in state.positions and state.positions[sym].total_shares > 0:
            skipped_buys.append({"symbol": sym, "reason": "当前已持有该标的，跳过以避免重复加仓"})
            continue
        if sym in exited_symbols:
            skipped_buys.append({"symbol": sym, "reason": "本批次刚触发退出卖出，跳过以避免同窗反手买回"})
            continue
        active_pos_count = sum(1 for p in state.positions.values() if p.total_shares > 0)
        if max_positions is not None and active_pos_count >= max_positions:
            skipped_buys.append(
                {
                    "symbol": sym,
                    "reason": f"当前持仓数已达当日上限（{active_pos_count}/{max_positions} 只），跳过买入",
                }
            )
            continue
        eff_ind = intent.industry or norm_held_ind.get(sym)
        if max_per_industry is not None and max_per_industry > 0 and eff_ind:
            if ind_counts.get(eff_ind, 0) >= max_per_industry:
                skipped_buys.append(
                    {
                        "symbol": sym,
                        "reason": f"行业【{eff_ind}】持仓已达单行业上限（{ind_counts[eff_ind]}/{max_per_industry} 只），跳过买入",
                    }
                )
                continue
        if (
            intent.target_weight_pct is None
            or isinstance(intent.target_weight_pct, bool)
            or not math.isfinite(float(intent.target_weight_pct))
            or float(intent.target_weight_pct) <= 0
        ):
            skipped_buys.append({"symbol": sym, "reason": "候选缺少有效目标仓位比例 target_weight_pct"})
            continue

        market = norm_quotes.get(sym) or MarketQuote(price=None, suspended=True)
        min_sh = min_buy_shares(sym)
        if _is_untradable_quote(market):
            # 停牌/无有效价/零成交量交由账本正常拒单并写入事件流水
            shares = min_sh
        else:
            assert market.price is not None
            snap = compute_snapshot(state, day_iso, mark_prices)
            shares = compute_target_buy_shares(
                snap.equity_cents, float(intent.target_weight_pct), float(market.price), symbol=sym
            )
            if shares < min_sh:
                skipped_buys.append(
                    {"symbol": sym, "reason": f"按账户最新总资产与目标仓位向下取整不足最低买入股数 {min_sh} 股"}
                )
                continue

        order = OrderRequest(
            symbol=sym,
            side="buy",
            shares=shares,
            trading_day=day_iso,
            reason=intent.reason or f"交易前复核确认买入（目标仓位 {float(intent.target_weight_pct):.1f}%）",
            run_id=run_id,
            max_price=intent.max_price,
        )
        state, ev = submit_order(
            settings,
            strategy_id,
            strategy_version,
            order,
            market,
            now=ts,
            max_daily_amount_participation_pct=max_daily_amount_participation_pct,
        )
        events.append(ev)
        if ev.event_type == "order_filled" and eff_ind:
            ind_counts[eff_ind] = ind_counts.get(eff_ind, 0) + 1

    # 3. 若本批次未产生任何订单事件，追加 sim_run_applied 事件保证该 run_id 永久防重且可重放
    if not events:
        rolled = rollover_day(state, day_iso)
        seq = rolled.order_seq + 1
        new_state = AccountState(
            account_id=rolled.account_id,
            strategy_id=rolled.strategy_id,
            strategy_version=rolled.strategy_version,
            initial_cash_cents=rolled.initial_cash_cents,
            cash_cents=rolled.cash_cents,
            realized_pnl_cents=rolled.realized_pnl_cents,
            fees=rolled.fees,
            last_trading_day=rolled.last_trading_day,
            positions=rolled.positions,
            order_seq=seq,
        )
        marker_ev = LedgerEvent(
            seq=seq,
            event_type="sim_run_applied",
            trading_day=day_iso,
            timestamp=ts,
            symbol=None,
            side=None,
            requested_shares=0,
            filled_shares=0,
            raw_price=None,
            gross_cents=0,
            slippage_cents=0,
            commission_cents=0,
            stamp_tax_cents=0,
            net_cash_delta_cents=0,
            realized_pnl_delta_cents=0,
            reject_code=None,
            reject_reason=None,
            run_id=run_id,
            note="复核归档模拟推进完成（本批次无可提交委托）",
        )
        acc_dir = _account_dir(settings, strategy_id, strategy_version)
        _append_jsonl(acc_dir / "events.jsonl", marker_ev.to_dict())
        _atomic_write_json(acc_dir / "state.json", new_state.to_dict())
        state = new_state
        events.append(marker_ev)

    return SimRunOutcome(
        account_id=state.account_id,
        run_id=run_id,
        trading_day=day_iso,
        already_applied=False,
        skipped=False,
        events=tuple(events),
        skipped_exits=tuple(skipped_exits),
        skipped_buys=tuple(skipped_buys),
        state=state,
    )


def list_accounts(settings: Settings) -> list[dict[str, Any]]:
    """只读列举全部已初始化模拟账户状态摘要。"""
    acc_root = settings.path("accounts")
    if not acc_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(acc_root.iterdir(), key=lambda p: p.name):
        state_file = sub / "state.json"
        if sub.is_dir() and state_file.is_file():
            state = AccountState.from_dict(json.loads(state_file.read_text(encoding="utf-8")))
            out.append(
                {
                    "account_id": state.account_id,
                    "strategy_id": state.strategy_id,
                    "strategy_version": state.strategy_version,
                    "cash_cents": state.cash_cents,
                    "initial_cash_cents": state.initial_cash_cents,
                    "realized_pnl_cents": state.realized_pnl_cents,
                    "positions_count": len(state.positions),
                    "last_trading_day": state.last_trading_day,
                    "order_seq": state.order_seq,
                }
            )
    return out
