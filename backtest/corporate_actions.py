"""A 股除权分红送转配股结算引擎（纯标准库整数分，净值严格守恒）。"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Any, Iterable

from core.market import normalize_symbol
from data.fields import parse_iso_date
from ledger.account import AccountState, PositionState


def _round_cents(value: Decimal) -> int:
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _clean_non_neg_float(value: Any, name: str) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为非负有限数值: {value!r}")
    num = float(value)
    if not math.isfinite(num) or num < 0:
        raise ValueError(f"{name} 必须为非负有限数值: {value!r}")
    return num


@dataclass(frozen=True)
class CorporateActionEvent:
    """单只标的在除权除息日（ex_date）的分红/送转/配股事件。"""

    symbol: str
    ex_date: str
    dividend_per_share: float = 0.0
    per_share_bonus: float = 0.0
    allotment_ratio: float = 0.0
    allotment_price: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        object.__setattr__(self, "ex_date", parse_iso_date(self.ex_date, "ex_date").isoformat())
        object.__setattr__(
            self, "dividend_per_share", _clean_non_neg_float(self.dividend_per_share, "dividend_per_share")
        )
        object.__setattr__(
            self, "per_share_bonus", _clean_non_neg_float(self.per_share_bonus, "per_share_bonus")
        )
        object.__setattr__(
            self, "allotment_ratio", _clean_non_neg_float(self.allotment_ratio, "allotment_ratio")
        )
        object.__setattr__(
            self, "allotment_price", _clean_non_neg_float(self.allotment_price, "allotment_price")
        )

    def is_noop(self) -> bool:
        """判断事件是否无任何分红/送转/配股变动。"""
        return (
            self.dividend_per_share <= 0.0
            and self.per_share_bonus <= 0.0
            and self.allotment_ratio <= 0.0
        )

    def ex_rights_ref_price(self, prev_close: float | None) -> float | None:
        """按与 data/adjust.py 一致的公式计算除权除息参考价。"""
        if prev_close is None or not math.isfinite(float(prev_close)) or float(prev_close) <= 0:
            return None
        pc = Decimal(str(float(prev_close)))
        div = Decimal(str(self.dividend_per_share))
        bonus = Decimal(str(self.per_share_bonus))
        ar = Decimal(str(self.allotment_ratio))
        ap = Decimal(str(self.allotment_price))
        denom = Decimal("1") + bonus + ar
        if denom <= 0:
            return None
        ref = (pc - div + ap * ar) / denom
        if ref <= 0:
            return None
        return float(ref)

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "symbol": self.symbol,
            "ex_date": self.ex_date,
            "dividend_per_share": self.dividend_per_share,
            "per_share_bonus": self.per_share_bonus,
            "allotment_ratio": self.allotment_ratio,
            "allotment_price": self.allotment_price,
        }


@dataclass(frozen=True)
class CorporateActionSettlement:
    """除权分红送转配股结算流水记录（金额为整数分）。"""

    symbol: str
    ex_date: str
    old_shares: int
    new_shares: int
    bonus_shares: int
    allotment_shares: int
    dividend_cash_cents: int
    fractional_cash_cents: int
    allotment_cost_cents: int
    net_cash_delta_cents: int
    realized_pnl_delta_cents: int
    old_cost_basis_cents: int
    new_cost_basis_cents: int
    old_peak_price: float | None = None
    new_peak_price: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "symbol": self.symbol,
            "ex_date": self.ex_date,
            "old_shares": self.old_shares,
            "new_shares": self.new_shares,
            "bonus_shares": self.bonus_shares,
            "allotment_shares": self.allotment_shares,
            "dividend_cash_cents": self.dividend_cash_cents,
            "fractional_cash_cents": self.fractional_cash_cents,
            "allotment_cost_cents": self.allotment_cost_cents,
            "net_cash_delta_cents": self.net_cash_delta_cents,
            "realized_pnl_delta_cents": self.realized_pnl_delta_cents,
            "old_cost_basis_cents": self.old_cost_basis_cents,
            "new_cost_basis_cents": self.new_cost_basis_cents,
            "old_peak_price": self.old_peak_price,
            "new_peak_price": self.new_peak_price,
            "note": self.note,
        }


def adjust_peak_price_for_action(
    peak_price: float | None,
    event: CorporateActionEvent,
    *,
    prev_close: float | None = None,
) -> float | None:
    """将持仓历史最高价换算为除权除息后可比价格，避免除权日误触发移动止盈。"""
    if peak_price is None or not math.isfinite(float(peak_price)) or float(peak_price) <= 0:
        return peak_price
    if event.is_noop():
        return float(peak_price)

    peak_dec = Decimal(str(float(peak_price)))
    ref_px = event.ex_rights_ref_price(prev_close)
    if prev_close is not None and float(prev_close) > 0 and ref_px is not None and ref_px > 0:
        scaled = peak_dec * Decimal(str(ref_px)) / Decimal(str(float(prev_close)))
        if scaled > 0:
            return round(float(scaled), 6)

    div = Decimal(str(event.dividend_per_share))
    bonus = Decimal(str(event.per_share_bonus))
    ar = Decimal(str(event.allotment_ratio))
    ap = Decimal(str(event.allotment_price))
    denom = Decimal("1") + bonus + ar
    if denom <= 0:
        return float(peak_price)
    adjusted = (peak_dec - div + ap * ar) / denom
    if adjusted > 0:
        return round(float(adjusted), 6)
    return round(float(peak_dec / denom), 6)


def apply_corporate_action(
    state: AccountState,
    event: CorporateActionEvent,
    *,
    prev_close: float | None = None,
    peak_price: float | None = None,
) -> tuple[AccountState, CorporateActionSettlement | None, float | None]:
    """对不复权持仓在除权日精确结算现金分红、送转增股、配股缴款与成本/最高价换算。

    设计不变量：当除权日价格等于理论除权参考价 `(prev_close - div + ap * ar) / (1 + bonus + ar)`
    且账户有足够现金足额参与配股时，无交易持仓跨除权日净值严格守恒（0 分误差）。
    """
    pos = state.positions.get(event.symbol)
    if pos is None or pos.total_shares <= 0 or event.is_noop():
        return state, None, peak_price

    shares = pos.total_shares
    shares_dec = Decimal(shares)
    div_dec = Decimal(str(event.dividend_per_share))
    bonus_dec = Decimal(str(event.per_share_bonus))
    ar_dec = Decimal(str(event.allotment_ratio))
    ap_dec = Decimal(str(event.allotment_price))

    div_cash_cents = _round_cents(shares_dec * div_dec * Decimal("100")) if div_dec > 0 else 0

    bonus_shares = 0
    frac_cash_cents = 0
    ref_px = event.ex_rights_ref_price(prev_close)
    if bonus_dec > 0:
        exact_bonus = shares_dec * bonus_dec
        bonus_shares = int(exact_bonus)
        frac_bonus = exact_bonus - Decimal(bonus_shares)
        if frac_bonus > 0 and ref_px is not None and ref_px > 0:
            frac_cash_cents = _round_cents(frac_bonus * Decimal(str(ref_px)) * Decimal("100"))

    allot_shares = 0
    allot_cost_cents = 0
    notes: list[str] = []
    total_div_inflow = div_cash_cents + frac_cash_cents

    if ar_dec > 0:
        entitled = int(shares_dec * ar_dec)
        if entitled > 0:
            if ap_dec <= 0:
                allot_shares = entitled
                allot_cost_cents = 0
            else:
                available_cash = state.cash_cents + total_div_inflow
                full_cost = _round_cents(Decimal(entitled) * ap_dec * Decimal("100"))
                if full_cost <= available_cash:
                    allot_shares = entitled
                    allot_cost_cents = full_cost
                elif available_cash > 0:
                    # 资金不足时按可用现金最大整数股参与配股并显式记录说明
                    ap_cents_exact = ap_dec * Decimal("100")
                    affordable = min(entitled, int(Decimal(available_cash) // ap_cents_exact))
                    while (
                        affordable > 0
                        and _round_cents(Decimal(affordable) * ap_dec * Decimal("100")) > available_cash
                    ):
                        affordable -= 1
                    allot_shares = affordable
                    allot_cost_cents = (
                        _round_cents(Decimal(affordable) * ap_dec * Decimal("100"))
                        if affordable > 0
                        else 0
                    )
                    notes.append(
                        f"现金不足全额配股：获配 {entitled} 股，实际认购 {allot_shares} 股（需 {full_cost} 分，可用 {available_cash} 分）"
                    )
                else:
                    notes.append(f"现金不足放弃配股：获配 {entitled} 股，可用现金 {available_cash} 分")

    cost_reduction = min(pos.cost_basis_cents, total_div_inflow)
    excess_div = total_div_inflow - cost_reduction
    new_cost_basis = pos.cost_basis_cents - cost_reduction + allot_cost_cents
    net_cash_delta = total_div_inflow - allot_cost_cents
    new_total_shares = pos.total_shares + bonus_shares + allot_shares
    new_sellable_shares = pos.sellable_shares + bonus_shares + allot_shares

    new_positions = dict(state.positions)
    new_positions[event.symbol] = PositionState(
        symbol=pos.symbol,
        total_shares=new_total_shares,
        sellable_shares=new_sellable_shares,
        locked_today_shares=pos.locked_today_shares,
        cost_basis_cents=new_cost_basis,
        first_buy_day=pos.first_buy_day,
        last_buy_day=pos.last_buy_day,
    )
    new_state = AccountState(
        account_id=state.account_id,
        strategy_id=state.strategy_id,
        strategy_version=state.strategy_version,
        initial_cash_cents=state.initial_cash_cents,
        cash_cents=state.cash_cents + net_cash_delta,
        realized_pnl_cents=state.realized_pnl_cents + excess_div,
        fees=state.fees,
        last_trading_day=state.last_trading_day,
        positions=new_positions,
        order_seq=state.order_seq,
    )

    new_peak = adjust_peak_price_for_action(peak_price, event, prev_close=prev_close)
    settlement = CorporateActionSettlement(
        symbol=event.symbol,
        ex_date=event.ex_date,
        old_shares=pos.total_shares,
        new_shares=new_total_shares,
        bonus_shares=bonus_shares,
        allotment_shares=allot_shares,
        dividend_cash_cents=div_cash_cents,
        fractional_cash_cents=frac_cash_cents,
        allotment_cost_cents=allot_cost_cents,
        net_cash_delta_cents=net_cash_delta,
        realized_pnl_delta_cents=excess_div,
        old_cost_basis_cents=pos.cost_basis_cents,
        new_cost_basis_cents=new_cost_basis,
        old_peak_price=peak_price,
        new_peak_price=new_peak,
        note="；".join(notes),
    )
    return new_state, settlement, new_peak


def apply_corporate_actions_for_day(
    state: AccountState,
    events: Iterable[CorporateActionEvent],
    *,
    prev_closes: dict[str, float | None] | None = None,
    peak_prices: dict[str, float] | None = None,
) -> tuple[AccountState, list[CorporateActionSettlement], dict[str, float]]:
    """按股票代码顺序批量执行单交易日的除权分红送转结算。"""
    cur_state = state
    updated_peaks = dict(peak_prices or {})
    settlements: list[CorporateActionSettlement] = []
    prev_map = prev_closes or {}

    sorted_events = sorted(events, key=lambda item: (item.ex_date, item.symbol))
    for ev in sorted_events:
        if ev.symbol not in cur_state.positions:
            continue
        cur_state, settlement, new_peak = apply_corporate_action(
            cur_state,
            ev,
            prev_close=prev_map.get(ev.symbol),
            peak_price=updated_peaks.get(ev.symbol),
        )
        if settlement is not None:
            settlements.append(settlement)
            if new_peak is not None:
                updated_peaks[ev.symbol] = new_peak
    return cur_state, settlements, updated_peaks
