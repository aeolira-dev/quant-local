//! Pure integer-cent deterministic A-share backtest execution kernel (C-ABI cdylib).
//!
//! All monetary values are stored in integer cents (`i64`) and all prices/ratios in
//! fixed-point micro-units (`10^6` = 1.0 CNY or 1.0 ratio). Arithmetic uses `i128`
//! with exact `ROUND_HALF_UP` to match Python `Decimal + ROUND_HALF_UP` in
//! `ledger/account.py` with zero-cent discrepancy.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

pub const ABI_VERSION: u32 = 4;

pub const SIDE_BUY: i32 = 1;
pub const SIDE_SELL: i32 = 2;

// Buffered & rebalance trade reason codes (mapped to Chinese notes in Python bridge)
pub const BUF_REASON_NONE: i32 = 0;
pub const BUF_REASON_STOP_LOSS: i32 = 1;
pub const BUF_REASON_TRAILING_STOP: i32 = 2;
pub const BUF_REASON_FLAT_EXIT: i32 = 3;
pub const BUF_REASON_BUFFER_EXIT: i32 = 4;
pub const BUF_REASON_INDUSTRY_EXIT: i32 = 5;
pub const REASON_PENDING_SELL_RETRY: i32 = 6;
pub const BUF_REASON_BUY_RANK_BASE: i32 = 1000;

const STAR_MIN_SHARES: i64 = 200;
const MAIN_LOT_SHARES: i64 = 100;

// Frozen rejection priority order:
// unknown_symbol -> non_trading_day -> suspended -> lot_size ->
// limit_up/limit_down -> no_position/t_plus_1 -> max_price -> cash
pub const REJECT_NONE: i32 = 0;
pub const REJECT_UNKNOWN_SYMBOL: i32 = 1;
pub const REJECT_NON_TRADING_DAY: i32 = 2;
pub const REJECT_SUSPENDED: i32 = 3;
pub const REJECT_LOT_SIZE: i32 = 4;
pub const REJECT_LIMIT_UP: i32 = 5;
pub const REJECT_LIMIT_DOWN: i32 = 6;
pub const REJECT_T_PLUS_1: i32 = 7;
pub const REJECT_NO_POSITION: i32 = 8;
pub const REJECT_MAX_PRICE: i32 = 9;
pub const REJECT_INSUFFICIENT_CASH: i32 = 10;
pub const REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL: i32 = 11;
pub const REJECT_PARTICIPATION_CAP: i32 = 12;

const PRICE_SCALE: i128 = 1_000_000;
const RATE_DENOM: i128 = 100_000_000; // 1.0 = 10^8, 1 bps = 10^4
const LIMIT_EPS_MICRO: i64 = 100; // 1e-4 CNY
const MAX_PRICE_EPS_MICRO: i64 = 1; // 1e-6 CNY

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CFeeConfig {
    pub commission_rate_scaled: i64, // bps * 10_000 (1.0 bps -> 10_000)
    pub min_commission_cents: i64,
    pub stamp_tax_sell_scaled: i64, // bps * 10_000 (5.0 bps -> 50_000)
    pub slippage_scaled: i64,       // bps * 10_000 (10.0 bps -> 100_000)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CCorpAction {
    pub day_idx: i32,
    pub sym_idx: i32,
    pub dividend_micro: i64,
    pub bonus_micro: i64,
    pub allotment_ratio_micro: i64,
    pub allotment_price_micro: i64,
    pub ref_price_micro: i64,
    pub prev_close_micro: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct COrderInput {
    pub day_idx: i32,
    pub sym_idx: i32,
    pub side: i32,
    pub reserved: i32,
    pub shares: i64,
    pub max_price_micro: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct COrderOutput {
    pub day_idx: i32,
    pub sym_idx: i32,
    pub side: i32,
    pub reject_code: i32,
    pub requested_shares: i64,
    pub filled_shares: i64,
    pub raw_price_micro: i64,
    pub gross_cents: i64,
    pub slippage_cents: i64,
    pub commission_cents: i64,
    pub stamp_tax_cents: i64,
    pub net_cash_delta_cents: i64,
    pub realized_pnl_delta_cents: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CDailyNav {
    pub day_idx: i32,
    pub missing_price_count: i32,
    pub positions_count: i32,
    pub corp_actions_applied: i32,
    pub cash_cents: i64,
    pub market_value_cents: i64,
    pub equity_cents: i64,
    pub realized_pnl_cents: i64,
    pub unrealized_pnl_cents: i64,
    pub dividend_cash_cents: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CSignalInput {
    pub day_idx: i32,
    pub sym_idx: i32,
    pub target_weight_scaled: i64, // target_weight_pct * 1_000_000 (20% -> 20_000_000)
    pub max_price_micro: i64,      // <= 0 means no max price cap
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CRebalanceConfig {
    pub max_positions: i32,       // <= 0 means unlimited
    pub sell_not_in_target: i32,  // 1 = rotate out positions not in target on signal days
    pub carry_pending_sells: i32, // 1 = carry over limit-down/suspended exit sells to future days
    pub reserved: i32,
    pub stop_loss_bps: i64,       // e.g. -600 for -6.0%; 0 = disabled
    pub take_profit_bps: i64,     // e.g. 1500 for +15.0%; 0 = disabled
    pub trailing_activate_bps: i64,
    pub trailing_drawdown_bps: i64,
    pub max_participation_pct_micro: i64, // <= 0 means disabled; e.g. 2.0% -> 2_000_000
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CBufferedSignalInput {
    pub day_idx: i32,
    pub sym_idx: i32,
    pub rank: i32,
    pub industry_id: i32,          // 0 = unknown/none; >= 1 = integer industry id
    pub target_weight_scaled: i64, // target_weight_pct * 1_000_000
    pub prev_close_micro: i64,     // <= 0 means none (falls back to corp action ref_price if present)
    pub max_price_micro: i64,      // <= 0 means no explicit max price cap
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CBufferedRebalanceConfig {
    pub buffer_size: i32,            // >= 1
    pub max_per_industry: i32,       // <= 0 means unlimited
    pub has_min_confirm_gain: i32,   // 0 or 1
    pub has_max_confirm_gain: i32,   // 0 or 1
    pub carry_pending_sells: i32,    // 0 or 1
    pub reserved: i32,
    pub min_confirm_gain_micro: i64, // signed pct * 1_000_000
    pub max_confirm_gain_micro: i64, // signed pct * 1_000_000
    pub stop_loss_bps: i64,          // e.g. -600 for -6.0%; 0 = disabled
    pub trailing_activate_bps: i64,  // e.g. 1000 for +10.0%; 0 = disabled
    pub trailing_drawdown_bps: i64,  // e.g. 500 for 5.0%; 0 = disabled
    pub max_participation_pct_micro: i64, // <= 0 means disabled; e.g. 2.0% -> 2_000_000
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CSymbolMigration {
    pub day_idx: i32,
    pub old_sym_idx: i32,
    pub new_sym_idx: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct COrthColumnDiag {
    pub original_variance: f64,
    pub residual_variance: f64,
    pub variance_retained: f64,
    pub r_squared: f64,
    pub is_collinear: i32,
    pub reserved: i32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Position {
    total_shares: i64,
    sellable_shares: i64,
    locked_today_shares: i64,
    cost_basis_cents: i64,
    peak_price_micro: i64,
}

#[derive(Clone, Copy, Debug)]
struct MarketBar {
    exec_price_micro: i64,
    high_price_micro: i64,
    close_price_micro: i64,
    limit_up_micro: i64,
    limit_down_micro: i64,
    amount_cents: i64, // < 0 means missing; >= 0 means daily turnover in integer cents
    suspended: bool,
}

#[inline]
fn round_div_half_up(num: i128, den: i128) -> i64 {
    debug_assert!(den > 0);
    if num >= 0 {
        ((num * 2 + den) / (den * 2)) as i64
    } else {
        -((-num * 2 + den) / (den * 2)) as i64
    }
}

#[inline]
fn compute_raw_gross_cents(price_micro: i64, shares: i64) -> i64 {
    // price_micro / 10^6 * shares * 100 = (price_micro * shares) / 10^4
    round_div_half_up((price_micro as i128) * (shares as i128), 10_000)
}

#[inline]
fn compute_slipped_gross_cents(price_micro: i64, shares: i64, slip_scaled: i64, is_buy: bool) -> i64 {
    let mult = if is_buy {
        RATE_DENOM + (slip_scaled as i128)
    } else {
        RATE_DENOM - (slip_scaled as i128)
    };
    // (price_micro / 10^6) * (mult / 10^8) * shares * 100 = (price_micro * mult * shares) / 10^12
    round_div_half_up(
        (price_micro as i128) * mult * (shares as i128),
        1_000_000_000_000,
    )
}

#[inline]
fn compute_rate_cents(gross_cents: i64, rate_scaled: i64) -> i64 {
    round_div_half_up((gross_cents as i128) * (rate_scaled as i128), RATE_DENOM)
}

#[inline]
fn compute_target_buy_shares(
    equity_cents: i64,
    target_weight_scaled: i64,
    price_micro: i64,
    is_star: bool,
) -> i64 {
    if equity_cents <= 0 || target_weight_scaled <= 0 || price_micro <= 0 {
        return 0;
    }
    let num = (equity_cents as i128) * (target_weight_scaled as i128);
    if is_star {
        // budget_cents = (equity_cents * target_weight_scaled) / 10^8
        // share_cost_cents = price_micro / 10^4
        // raw_shares = floor((equity_cents * target_weight_scaled) / (price_micro * 10_000))
        let den = (price_micro as i128) * 10_000;
        if den <= 0 {
            return 0;
        }
        let raw_shares = (num / den) as i64;
        if raw_shares < STAR_MIN_SHARES {
            0
        } else {
            raw_shares
        }
    } else {
        // lot_cost_cents = (price_micro / 10^6) * 10000 = price_micro / 100
        // lots = floor((equity * weight) / (price_micro * 10^6))
        let den = (price_micro as i128) * PRICE_SCALE;
        if den <= 0 {
            return 0;
        }
        let lots = num / den;
        if lots <= 0 {
            0
        } else {
            (lots as i64) * MAIN_LOT_SHARES
        }
    }
}

#[inline]
fn compute_participation_cap_shares(
    amount_cents: i64,
    pct_micro: i64,
    price_micro: i64,
    is_star: bool,
) -> i64 {
    if amount_cents <= 0 || pct_micro <= 0 || price_micro <= 0 {
        return 0;
    }
    compute_target_buy_shares(amount_cents, pct_micro, price_micro, is_star)
}

struct MarketView<'a> {
    n_days: usize,
    n_symbols: usize,
    sym_is_star: &'a [u8],
    day_is_trading: &'a [u8],
    day_bar_offsets: &'a [u32],
    bar_sym_idx: &'a [u32],
    bar_exec_price_micro: &'a [i64],
    bar_high_price_micro: &'a [i64],
    bar_close_price_micro: &'a [i64],
    bar_limit_up_micro: &'a [i64],
    bar_limit_down_micro: &'a [i64],
    bar_amount_cents: &'a [i64],
    bar_suspended: &'a [u8],
}

impl<'a> MarketView<'a> {
    #[inline]
    fn is_star(&self, sym_idx: usize) -> bool {
        sym_idx < self.sym_is_star.len() && self.sym_is_star[sym_idx] != 0
    }

    #[inline]
    fn get_bar(&self, day_idx: usize, sym_idx: usize) -> Option<MarketBar> {
        if day_idx >= self.n_days || sym_idx >= self.n_symbols {
            return None;
        }
        let start = self.day_bar_offsets[day_idx] as usize;
        let end = self.day_bar_offsets[day_idx + 1] as usize;
        if start >= end || end > self.bar_sym_idx.len() {
            return None;
        }
        let target = sym_idx as u32;
        let slice_syms = &self.bar_sym_idx[start..end];
        match slice_syms.binary_search(&target) {
            Ok(pos) => {
                let idx = start + pos;
                Some(MarketBar {
                    exec_price_micro: self.bar_exec_price_micro[idx],
                    high_price_micro: self.bar_high_price_micro[idx],
                    close_price_micro: self.bar_close_price_micro[idx],
                    limit_up_micro: self.bar_limit_up_micro[idx],
                    limit_down_micro: self.bar_limit_down_micro[idx],
                    amount_cents: if idx < self.bar_amount_cents.len() {
                        self.bar_amount_cents[idx]
                    } else {
                        -1
                    },
                    suspended: self.bar_suspended[idx] != 0,
                })
            }
            Err(_) => None,
        }
    }
}

struct EngineState {
    initial_cash_cents: i64,
    cash_cents: i64,
    realized_pnl_cents: i64,
    fees: CFeeConfig,
    positions: Vec<Position>,
    pending_sell_reason: Vec<i32>,
    active_syms: Vec<usize>,
    in_active: Vec<bool>,
}

impl EngineState {
    fn new(initial_cash_cents: i64, fees: CFeeConfig, n_symbols: usize) -> Self {
        Self {
            initial_cash_cents,
            cash_cents: initial_cash_cents,
            realized_pnl_cents: 0,
            fees,
            positions: vec![Position::default(); n_symbols],
            pending_sell_reason: vec![0; n_symbols],
            active_syms: Vec::with_capacity(64),
            in_active: vec![false; n_symbols],
        }
    }

    fn rollover_day(&mut self) {
        for &s in &self.active_syms {
            let p = &mut self.positions[s];
            p.sellable_shares = p.total_shares;
            p.locked_today_shares = 0;
        }
    }

    fn apply_symbol_migration(&mut self, mig: &CSymbolMigration) -> bool {
        if mig.old_sym_idx < 0
            || mig.new_sym_idx < 0
            || mig.old_sym_idx == mig.new_sym_idx
            || (mig.old_sym_idx as usize) >= self.positions.len()
            || (mig.new_sym_idx as usize) >= self.positions.len()
        {
            return false;
        }
        let old_s = mig.old_sym_idx as usize;
        let new_s = mig.new_sym_idx as usize;
        let old_pos = self.positions[old_s];
        if old_pos.total_shares <= 0 {
            return false;
        }
        let new_pos = &mut self.positions[new_s];
        new_pos.total_shares += old_pos.total_shares;
        new_pos.sellable_shares += old_pos.sellable_shares;
        new_pos.locked_today_shares += old_pos.locked_today_shares;
        new_pos.cost_basis_cents += old_pos.cost_basis_cents;
        if old_pos.peak_price_micro > new_pos.peak_price_micro {
            new_pos.peak_price_micro = old_pos.peak_price_micro;
        }
        self.positions[old_s] = Position::default();

        let old_pending = self.pending_sell_reason[old_s];
        if old_pending != 0 && self.pending_sell_reason[new_s] == 0 {
            self.pending_sell_reason[new_s] = old_pending;
        }
        self.pending_sell_reason[old_s] = 0;

        self.prune_closed();
        self.add_active(new_s);
        true
    }

    fn add_active(&mut self, s: usize) {
        if !self.in_active[s] {
            self.in_active[s] = true;
            self.active_syms.push(s);
            self.active_syms.sort_unstable();
        }
    }

    fn prune_closed(&mut self) {
        let positions = &self.positions;
        let in_active = &mut self.in_active;
        self.active_syms.retain(|&s| {
            if positions[s].total_shares > 0 {
                true
            } else {
                in_active[s] = false;
                false
            }
        });
    }

    fn apply_corp_action(&mut self, ca: &CCorpAction) -> (bool, i64) {
        if ca.sym_idx < 0 || (ca.sym_idx as usize) >= self.positions.len() {
            return (false, 0);
        }
        let s = ca.sym_idx as usize;
        let pos = &mut self.positions[s];
        if pos.total_shares <= 0 {
            return (false, 0);
        }

        let shares = pos.total_shares as i128;
        let div_cash_cents = if ca.dividend_micro > 0 {
            round_div_half_up(shares * (ca.dividend_micro as i128), 10_000)
        } else {
            0
        };

        let mut bonus_shares: i64 = 0;
        let mut frac_cash_cents: i64 = 0;
        if ca.bonus_micro > 0 {
            let exact_micro = shares * (ca.bonus_micro as i128);
            bonus_shares = (exact_micro / PRICE_SCALE) as i64;
            let frac_micro = exact_micro % PRICE_SCALE;
            if frac_micro > 0 && ca.ref_price_micro > 0 {
                // (frac_micro / 10^6) * (ref_price_micro / 10^6) * 100 = frac_micro * ref_price_micro / 10^10
                frac_cash_cents =
                    round_div_half_up(frac_micro * (ca.ref_price_micro as i128), 10_000_000_000);
            }
        }

        let mut allot_shares: i64 = 0;
        let mut allot_cost_cents: i64 = 0;
        let total_div_inflow = div_cash_cents + frac_cash_cents;
        if ca.allotment_ratio_micro > 0 {
            let entitled = ((shares * (ca.allotment_ratio_micro as i128)) / PRICE_SCALE) as i64;
            if entitled > 0 {
                if ca.allotment_price_micro <= 0 {
                    allot_shares = entitled;
                    allot_cost_cents = 0;
                } else {
                    let available_cash = self.cash_cents + total_div_inflow;
                    let full_cost = compute_raw_gross_cents(ca.allotment_price_micro, entitled);
                    if full_cost <= available_cash {
                        allot_shares = entitled;
                        allot_cost_cents = full_cost;
                    } else if available_cash > 0 {
                        // Max whole shares affordable: floor(available_cash * 10_000 / allotment_price_micro)
                        let mut affordable = (((available_cash as i128) * 10_000)
                            / (ca.allotment_price_micro as i128))
                            as i64;
                        if affordable > entitled {
                            affordable = entitled;
                        }
                        while affordable > 0
                            && compute_raw_gross_cents(ca.allotment_price_micro, affordable)
                                > available_cash
                        {
                            affordable -= 1;
                        }
                        allot_shares = affordable;
                        allot_cost_cents = if affordable > 0 {
                            compute_raw_gross_cents(ca.allotment_price_micro, affordable)
                        } else {
                            0
                        };
                    }
                }
            }
        }

        let cost_reduction = pos.cost_basis_cents.min(total_div_inflow);
        let excess_div = total_div_inflow - cost_reduction;
        pos.cost_basis_cents = pos.cost_basis_cents - cost_reduction + allot_cost_cents;
        self.realized_pnl_cents += excess_div;
        self.cash_cents = self.cash_cents + total_div_inflow - allot_cost_cents;
        pos.total_shares += bonus_shares + allot_shares;
        pos.sellable_shares += bonus_shares + allot_shares;

        if pos.peak_price_micro > 0 {
            let denom_micro = PRICE_SCALE + (ca.bonus_micro as i128) + (ca.allotment_ratio_micro as i128);
            if ca.prev_close_micro > 0 && ca.ref_price_micro > 0 {
                let adj_peak = round_div_half_up(
                    (pos.peak_price_micro as i128) * (ca.ref_price_micro as i128),
                    ca.prev_close_micro as i128,
                );
                if adj_peak > 0 {
                    pos.peak_price_micro = adj_peak;
                }
            } else if denom_micro > 0 {
                let num = (pos.peak_price_micro as i128) * PRICE_SCALE
                    - (ca.dividend_micro as i128) * PRICE_SCALE
                    + (ca.allotment_price_micro as i128) * (ca.allotment_ratio_micro as i128);
                let adj_peak = round_div_half_up(num, denom_micro);
                if adj_peak > 0 {
                    pos.peak_price_micro = adj_peak;
                } else {
                    pos.peak_price_micro = round_div_half_up(
                        (pos.peak_price_micro as i128) * PRICE_SCALE,
                        denom_micro,
                    );
                }
            }
        }

        (true, total_div_inflow)
    }

    fn execute_order(
        &mut self,
        mv: &MarketView<'_>,
        order: &COrderInput,
        max_participation_pct_micro: i64,
    ) -> COrderOutput {
        let mut out = COrderOutput {
            day_idx: order.day_idx,
            sym_idx: order.sym_idx,
            side: order.side,
            reject_code: REJECT_NONE,
            requested_shares: order.shares,
            ..COrderOutput::default()
        };

        // 1. unknown_symbol
        if order.sym_idx < 0 || (order.sym_idx as usize) >= mv.n_symbols {
            out.reject_code = REJECT_UNKNOWN_SYMBOL;
            return out;
        }
        // 2. non_trading_day
        if order.day_idx < 0
            || (order.day_idx as usize) >= mv.n_days
            || mv.day_is_trading[order.day_idx as usize] == 0
        {
            out.reject_code = REJECT_NON_TRADING_DAY;
            return out;
        }

        let d = order.day_idx as usize;
        let s = order.sym_idx as usize;

        // 3. suspended / no price
        let bar = match mv.get_bar(d, s) {
            Some(b) if !b.suspended && b.exec_price_micro > 0 => b,
            Some(b) => {
                out.raw_price_micro = b.exec_price_micro.max(0);
                out.reject_code = REJECT_SUSPENDED;
                return out;
            }
            None => {
                out.reject_code = REJECT_SUSPENDED;
                return out;
            }
        };
        let price = bar.exec_price_micro;
        out.raw_price_micro = price;
        let is_star = mv.is_star(s);

        if order.side == SIDE_BUY {
            // 4. lot_size (STAR board: >= 200 by 1 share; others: positive multiples of 100)
            if is_star {
                if order.shares < STAR_MIN_SHARES {
                    out.reject_code = REJECT_LOT_SIZE;
                    return out;
                }
            } else if order.shares <= 0 || order.shares % MAIN_LOT_SHARES != 0 {
                out.reject_code = REJECT_LOT_SIZE;
                return out;
            }
            // 5. limit_up
            if bar.limit_up_micro > 0 && price >= bar.limit_up_micro - LIMIT_EPS_MICRO {
                out.reject_code = REJECT_LIMIT_UP;
                return out;
            }
            // 7. max_price
            if order.max_price_micro > 0 && price > order.max_price_micro + MAX_PRICE_EPS_MICRO {
                out.reject_code = REJECT_MAX_PRICE;
                return out;
            }

            // 7.5. daily amount participation cap (shrink to lot boundary or reject if < min_sh)
            let mut eff_shares = order.shares;
            if max_participation_pct_micro > 0 && bar.amount_cents >= 0 {
                let cap_shares = compute_participation_cap_shares(
                    bar.amount_cents,
                    max_participation_pct_micro,
                    price,
                    is_star,
                );
                if eff_shares > cap_shares {
                    let min_sh = if is_star { STAR_MIN_SHARES } else { MAIN_LOT_SHARES };
                    if cap_shares < min_sh {
                        out.reject_code = REJECT_PARTICIPATION_CAP;
                        return out;
                    }
                    eff_shares = cap_shares;
                }
            }

            let raw_gross = compute_raw_gross_cents(price, eff_shares);
            let gross = compute_slipped_gross_cents(price, eff_shares, self.fees.slippage_scaled, true);
            let slippage = gross - raw_gross;
            let commission = self
                .fees
                .min_commission_cents
                .max(compute_rate_cents(gross, self.fees.commission_rate_scaled));
            let total_cost = gross + commission;

            // 8. cash
            if total_cost > self.cash_cents {
                out.reject_code = REJECT_INSUFFICIENT_CASH;
                return out;
            }

            self.cash_cents -= total_cost;
            let pos = &mut self.positions[s];
            pos.total_shares += eff_shares;
            pos.locked_today_shares += eff_shares;
            pos.cost_basis_cents += total_cost;
            if pos.peak_price_micro < price {
                pos.peak_price_micro = price;
            }
            self.add_active(s);

            out.filled_shares = eff_shares;
            out.gross_cents = gross;
            out.slippage_cents = slippage;
            out.commission_cents = commission;
            out.stamp_tax_cents = 0;
            out.net_cash_delta_cents = -total_cost;
            out.realized_pnl_delta_cents = 0;
            return out;
        }

        if order.side == SIDE_SELL {
            let pos_snapshot = self.positions[s];
            // 4. lot_size (full liquidation of odd-lot sellable_shares is allowed)
            if order.shares <= 0 {
                out.reject_code = REJECT_LOT_SIZE;
                return out;
            }
            if pos_snapshot.total_shares > 0 {
                if order.shares < pos_snapshot.sellable_shares {
                    if is_star {
                        if order.shares < STAR_MIN_SHARES {
                            out.reject_code = REJECT_LOT_SIZE;
                            return out;
                        }
                    } else if order.shares % MAIN_LOT_SHARES != 0 {
                        out.reject_code = REJECT_LOT_SIZE;
                        return out;
                    }
                }
            } else if is_star {
                if order.shares < STAR_MIN_SHARES {
                    out.reject_code = REJECT_LOT_SIZE;
                    return out;
                }
            } else if order.shares % MAIN_LOT_SHARES != 0 {
                out.reject_code = REJECT_LOT_SIZE;
                return out;
            }
            // 5. limit_down
            if bar.limit_down_micro > 0 && price <= bar.limit_down_micro + LIMIT_EPS_MICRO {
                out.reject_code = REJECT_LIMIT_DOWN;
                return out;
            }
            // 6. no_position / t_plus_1
            if pos_snapshot.total_shares <= 0 {
                out.reject_code = REJECT_NO_POSITION;
                return out;
            }
            if order.shares > pos_snapshot.sellable_shares {
                out.reject_code = REJECT_T_PLUS_1;
                return out;
            }

            let raw_gross = compute_raw_gross_cents(price, order.shares);
            let gross = compute_slipped_gross_cents(price, order.shares, self.fees.slippage_scaled, false);
            let slippage = raw_gross - gross;
            let commission = self
                .fees
                .min_commission_cents
                .max(compute_rate_cents(gross, self.fees.commission_rate_scaled));
            let stamp_tax = compute_rate_cents(gross, self.fees.stamp_tax_sell_scaled);
            let net_proceeds = gross - commission - stamp_tax;

            let released_cost = if order.shares == pos_snapshot.total_shares {
                pos_snapshot.cost_basis_cents
            } else {
                round_div_half_up(
                    (pos_snapshot.cost_basis_cents as i128) * (order.shares as i128),
                    pos_snapshot.total_shares as i128,
                )
            };
            let pnl_delta = net_proceeds - released_cost;

            self.cash_cents += net_proceeds;
            self.realized_pnl_cents += pnl_delta;
            let pos = &mut self.positions[s];
            pos.total_shares -= order.shares;
            pos.sellable_shares -= order.shares;
            pos.cost_basis_cents -= released_cost;
            if pos.total_shares == 0 {
                pos.peak_price_micro = 0;
                self.pending_sell_reason[s] = 0;
                self.prune_closed();
            }

            out.filled_shares = order.shares;
            out.gross_cents = gross;
            out.slippage_cents = slippage;
            out.commission_cents = commission;
            out.stamp_tax_cents = stamp_tax;
            out.net_cash_delta_cents = net_proceeds;
            out.realized_pnl_delta_cents = pnl_delta;
            return out;
        }

        out.reject_code = REJECT_LOT_SIZE;
        out
    }

    fn compute_equity_with_exec_prices(&self, mv: &MarketView<'_>, day_idx: usize) -> i64 {
        let mut market_value: i64 = 0;
        for &s in &self.active_syms {
            let pos = &self.positions[s];
            if pos.total_shares <= 0 {
                continue;
            }
            match mv.get_bar(day_idx, s) {
                Some(b) if b.exec_price_micro > 0 => {
                    market_value += compute_raw_gross_cents(b.exec_price_micro, pos.total_shares);
                }
                _ => {
                    market_value += pos.cost_basis_cents;
                }
            }
        }
        self.cash_cents + market_value
    }

    fn update_eod_peaks_and_snapshot(
        &mut self,
        mv: &MarketView<'_>,
        day_idx: usize,
        corp_actions_applied: i32,
        dividend_cash_cents: i64,
    ) -> CDailyNav {
        let mut market_value: i64 = 0;
        let mut missing_count: i32 = 0;
        let mut pos_count: i32 = 0;
        for &s in &self.active_syms {
            let pos = &mut self.positions[s];
            if pos.total_shares <= 0 {
                continue;
            }
            pos_count += 1;
            match mv.get_bar(day_idx, s) {
                Some(b) if !b.suspended && b.close_price_micro > 0 => {
                    let peak_cand = if b.high_price_micro > 0 {
                        b.high_price_micro.max(b.close_price_micro)
                    } else {
                        b.close_price_micro
                    };
                    if peak_cand > pos.peak_price_micro {
                        pos.peak_price_micro = peak_cand;
                    }
                    market_value += compute_raw_gross_cents(b.close_price_micro, pos.total_shares);
                }
                _ => {
                    missing_count += 1;
                    market_value += pos.cost_basis_cents;
                }
            }
        }
        let equity = self.cash_cents + market_value;
        let unrealized = equity - self.initial_cash_cents - self.realized_pnl_cents;
        CDailyNav {
            day_idx: day_idx as i32,
            missing_price_count: missing_count,
            positions_count: pos_count,
            corp_actions_applied,
            cash_cents: self.cash_cents,
            market_value_cents: market_value,
            equity_cents: equity,
            realized_pnl_cents: self.realized_pnl_cents,
            unrealized_pnl_cents: unrealized,
            dividend_cash_cents,
        }
    }
}

#[no_mangle]
pub extern "C" fn quant_bt_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub unsafe extern "C" fn quant_bt_struct_sizes(out_sizes: *mut u32, count: u32) -> i32 {
    if out_sizes.is_null() || count < 11 {
        return -1;
    }
    let out = slice::from_raw_parts_mut(out_sizes, count as usize);
    out[0] = std::mem::size_of::<CFeeConfig>() as u32;
    out[1] = std::mem::size_of::<CCorpAction>() as u32;
    out[2] = std::mem::size_of::<COrderInput>() as u32;
    out[3] = std::mem::size_of::<COrderOutput>() as u32;
    out[4] = std::mem::size_of::<CDailyNav>() as u32;
    out[5] = std::mem::size_of::<CSignalInput>() as u32;
    out[6] = std::mem::size_of::<CRebalanceConfig>() as u32;
    out[7] = std::mem::size_of::<CBufferedSignalInput>() as u32;
    out[8] = std::mem::size_of::<CBufferedRebalanceConfig>() as u32;
    out[9] = std::mem::size_of::<CSymbolMigration>() as u32;
    out[10] = std::mem::size_of::<COrthColumnDiag>() as u32;
    0
}

#[no_mangle]
pub unsafe extern "C" fn quant_bt_run_orders(
    initial_cash_cents: i64,
    fees: *const CFeeConfig,
    max_participation_pct_micro: i64,
    n_days: u32,
    n_symbols: u32,
    sym_is_star: *const u8,
    day_is_trading: *const u8,
    day_bar_offsets: *const u32,
    n_bars: u32,
    bar_sym_idx: *const u32,
    bar_exec_price_micro: *const i64,
    bar_high_price_micro: *const i64,
    bar_close_price_micro: *const i64,
    bar_limit_up_micro: *const i64,
    bar_limit_down_micro: *const i64,
    bar_amount_cents: *const i64,
    bar_suspended: *const u8,
    corp_actions: *const CCorpAction,
    n_corp_actions: u32,
    migrations: *const CSymbolMigration,
    n_migrations: u32,
    orders_in: *const COrderInput,
    n_orders: u32,
    orders_out: *mut COrderOutput,
    nav_out: *mut CDailyNav,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if initial_cash_cents <= 0 || fees.is_null() {
            return -1;
        }
        if n_orders > 0 && (orders_in.is_null() || orders_out.is_null()) {
            return -5;
        }
        if n_days == 0 {
            let n_syms_u = n_symbols as usize;
            if n_orders > 0 {
                let ord_in = slice::from_raw_parts(orders_in, n_orders as usize);
                let ord_out = slice::from_raw_parts_mut(orders_out, n_orders as usize);
                for (i, ord) in ord_in.iter().enumerate() {
                    let code = if ord.sym_idx < 0 || (ord.sym_idx as usize) >= n_syms_u {
                        REJECT_UNKNOWN_SYMBOL
                    } else {
                        REJECT_NON_TRADING_DAY
                    };
                    ord_out[i] = COrderOutput {
                        day_idx: ord.day_idx,
                        sym_idx: ord.sym_idx,
                        side: ord.side,
                        reject_code: code,
                        requested_shares: ord.shares,
                        ..COrderOutput::default()
                    };
                }
            }
            return 0;
        }
        if day_is_trading.is_null()
            || day_bar_offsets.is_null()
            || nav_out.is_null()
            || (n_symbols > 0 && sym_is_star.is_null())
        {
            return -2;
        }
        if n_bars > 0
            && (bar_sym_idx.is_null()
                || bar_exec_price_micro.is_null()
                || bar_high_price_micro.is_null()
                || bar_close_price_micro.is_null()
                || bar_limit_up_micro.is_null()
                || bar_limit_down_micro.is_null()
                || bar_suspended.is_null())
        {
            return -3;
        }
        if n_corp_actions > 0 && corp_actions.is_null() {
            return -4;
        }
        if n_migrations > 0 && migrations.is_null() {
            return -6;
        }
        if n_orders > 0 && (orders_in.is_null() || orders_out.is_null()) {
            return -5;
        }

        let n_days_u = n_days as usize;
        let n_syms_u = n_symbols as usize;
        let n_bars_u = n_bars as usize;
        let mv = MarketView {
            n_days: n_days_u,
            n_symbols: n_syms_u,
            sym_is_star: if n_syms_u > 0 {
                slice::from_raw_parts(sym_is_star, n_syms_u)
            } else {
                &[]
            },
            day_is_trading: slice::from_raw_parts(day_is_trading, n_days_u),
            day_bar_offsets: slice::from_raw_parts(day_bar_offsets, n_days_u + 1),
            bar_sym_idx: if n_bars_u > 0 {
                slice::from_raw_parts(bar_sym_idx, n_bars_u)
            } else {
                &[]
            },
            bar_exec_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_exec_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_high_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_high_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_close_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_close_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_limit_up_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_limit_up_micro, n_bars_u)
            } else {
                &[]
            },
            bar_limit_down_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_limit_down_micro, n_bars_u)
            } else {
                &[]
            },
            bar_amount_cents: if n_bars_u > 0 && !bar_amount_cents.is_null() {
                slice::from_raw_parts(bar_amount_cents, n_bars_u)
            } else {
                &[]
            },
            bar_suspended: if n_bars_u > 0 {
                slice::from_raw_parts(bar_suspended, n_bars_u)
            } else {
                &[]
            },
        };

        let ca_slice = if n_corp_actions > 0 {
            slice::from_raw_parts(corp_actions, n_corp_actions as usize)
        } else {
            &[]
        };
        let mig_slice = if n_migrations > 0 {
            slice::from_raw_parts(migrations, n_migrations as usize)
        } else {
            &[]
        };
        let ord_in = if n_orders > 0 {
            slice::from_raw_parts(orders_in, n_orders as usize)
        } else {
            &[]
        };
        let ord_out = if n_orders > 0 {
            slice::from_raw_parts_mut(orders_out, n_orders as usize)
        } else {
            &mut []
        };
        let nav_slice = slice::from_raw_parts_mut(nav_out, n_days_u);

        let mut ca_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, ca) in ca_slice.iter().enumerate() {
            if ca.day_idx >= 0 && (ca.day_idx as usize) < n_days_u {
                ca_by_day[ca.day_idx as usize].push(i);
            }
        }
        let mut mig_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, mig) in mig_slice.iter().enumerate() {
            if mig.day_idx >= 0 && (mig.day_idx as usize) < n_days_u {
                mig_by_day[mig.day_idx as usize].push(i);
            }
        }

        let mut orders_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, ord) in ord_in.iter().enumerate() {
            if ord.day_idx >= 0 && (ord.day_idx as usize) < n_days_u {
                orders_by_day[ord.day_idx as usize].push(i);
            } else {
                let code = if ord.sym_idx < 0 || (ord.sym_idx as usize) >= n_syms_u {
                    REJECT_UNKNOWN_SYMBOL
                } else {
                    REJECT_NON_TRADING_DAY
                };
                ord_out[i] = COrderOutput {
                    day_idx: ord.day_idx,
                    sym_idx: ord.sym_idx,
                    side: ord.side,
                    reject_code: code,
                    requested_shares: ord.shares,
                    ..COrderOutput::default()
                };
            }
        }

        let mut engine = EngineState::new(initial_cash_cents, *fees, n_syms_u);
        for d in 0..n_days_u {
            let is_trading = mv.day_is_trading[d] != 0;
            let mut ca_applied = 0i32;
            let mut div_cash = 0i64;
            if is_trading {
                engine.rollover_day();
                for &mi in &mig_by_day[d] {
                    engine.apply_symbol_migration(&mig_slice[mi]);
                }
                for &ci in &ca_by_day[d] {
                    let (applied, inflow) = engine.apply_corp_action(&ca_slice[ci]);
                    if applied {
                        ca_applied += 1;
                        div_cash += inflow;
                    }
                }
            }
            for &oi in &orders_by_day[d] {
                ord_out[oi] = engine.execute_order(&mv, &ord_in[oi], max_participation_pct_micro);
            }
            nav_slice[d] = engine.update_eod_peaks_and_snapshot(&mv, d, ca_applied, div_cash);
        }
        0
    }));
    res.unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn quant_bt_run_rebalance(
    initial_cash_cents: i64,
    fees: *const CFeeConfig,
    cfg: *const CRebalanceConfig,
    n_days: u32,
    n_symbols: u32,
    sym_is_star: *const u8,
    day_is_trading: *const u8,
    day_bar_offsets: *const u32,
    n_bars: u32,
    bar_sym_idx: *const u32,
    bar_exec_price_micro: *const i64,
    bar_high_price_micro: *const i64,
    bar_close_price_micro: *const i64,
    bar_limit_up_micro: *const i64,
    bar_limit_down_micro: *const i64,
    bar_amount_cents: *const i64,
    bar_suspended: *const u8,
    corp_actions: *const CCorpAction,
    n_corp_actions: u32,
    migrations: *const CSymbolMigration,
    n_migrations: u32,
    signals_in: *const CSignalInput,
    n_signals: u32,
    orders_out: *mut COrderOutput,
    order_reasons_out: *mut i32,
    max_orders_out: u32,
    out_order_count: *mut u32,
    nav_out: *mut CDailyNav,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if initial_cash_cents <= 0 || fees.is_null() || cfg.is_null() || out_order_count.is_null() {
            return -1;
        }
        if n_days == 0 {
            *out_order_count = 0;
            return 0;
        }
        if nav_out.is_null()
            || day_is_trading.is_null()
            || day_bar_offsets.is_null()
            || (n_symbols > 0 && sym_is_star.is_null())
        {
            return -1;
        }
        if n_bars > 0
            && (bar_sym_idx.is_null()
                || bar_exec_price_micro.is_null()
                || bar_high_price_micro.is_null()
                || bar_close_price_micro.is_null()
                || bar_limit_up_micro.is_null()
                || bar_limit_down_micro.is_null()
                || bar_suspended.is_null())
        {
            return -2;
        }
        if n_corp_actions > 0 && corp_actions.is_null() {
            return -3;
        }
        if n_migrations > 0 && migrations.is_null() {
            return -6;
        }
        if n_signals > 0 && signals_in.is_null() {
            return -4;
        }
        if max_orders_out > 0 && orders_out.is_null() {
            return -5;
        }

        let n_days_u = n_days as usize;
        let n_syms_u = n_symbols as usize;
        let n_bars_u = n_bars as usize;
        let mv = MarketView {
            n_days: n_days_u,
            n_symbols: n_syms_u,
            sym_is_star: if n_syms_u > 0 {
                slice::from_raw_parts(sym_is_star, n_syms_u)
            } else {
                &[]
            },
            day_is_trading: slice::from_raw_parts(day_is_trading, n_days_u),
            day_bar_offsets: slice::from_raw_parts(day_bar_offsets, n_days_u + 1),
            bar_sym_idx: if n_bars_u > 0 {
                slice::from_raw_parts(bar_sym_idx, n_bars_u)
            } else {
                &[]
            },
            bar_exec_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_exec_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_high_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_high_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_close_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_close_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_limit_up_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_limit_up_micro, n_bars_u)
            } else {
                &[]
            },
            bar_limit_down_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_limit_down_micro, n_bars_u)
            } else {
                &[]
            },
            bar_amount_cents: if n_bars_u > 0 && !bar_amount_cents.is_null() {
                slice::from_raw_parts(bar_amount_cents, n_bars_u)
            } else {
                &[]
            },
            bar_suspended: if n_bars_u > 0 {
                slice::from_raw_parts(bar_suspended, n_bars_u)
            } else {
                &[]
            },
        };

        let ca_slice = if n_corp_actions > 0 {
            slice::from_raw_parts(corp_actions, n_corp_actions as usize)
        } else {
            &[]
        };
        let mig_slice = if n_migrations > 0 {
            slice::from_raw_parts(migrations, n_migrations as usize)
        } else {
            &[]
        };
        let sig_slice = if n_signals > 0 {
            slice::from_raw_parts(signals_in, n_signals as usize)
        } else {
            &[]
        };
        let ord_out = if max_orders_out > 0 {
            slice::from_raw_parts_mut(orders_out, max_orders_out as usize)
        } else {
            &mut []
        };
        let reasons_out = if max_orders_out > 0 && !order_reasons_out.is_null() {
            slice::from_raw_parts_mut(order_reasons_out, max_orders_out as usize)
        } else {
            &mut []
        };
        let nav_slice = slice::from_raw_parts_mut(nav_out, n_days_u);
        let rebal = *cfg;
        let carry_pending = rebal.carry_pending_sells != 0;

        let mut ca_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, ca) in ca_slice.iter().enumerate() {
            if ca.day_idx >= 0 && (ca.day_idx as usize) < n_days_u {
                ca_by_day[ca.day_idx as usize].push(i);
            }
        }
        let mut mig_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, mig) in mig_slice.iter().enumerate() {
            if mig.day_idx >= 0 && (mig.day_idx as usize) < n_days_u {
                mig_by_day[mig.day_idx as usize].push(i);
            }
        }

        let mut sig_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, sig) in sig_slice.iter().enumerate() {
            if sig.day_idx >= 0 && (sig.day_idx as usize) < n_days_u {
                sig_by_day[sig.day_idx as usize].push(i);
            }
        }

        let mut engine = EngineState::new(initial_cash_cents, *fees, n_syms_u);
        let mut emitted: usize = 0;
        let mut in_target = vec![false; n_syms_u];
        let mut exited_today = vec![false; n_syms_u];
        let mut attempted_exit_today = vec![false; n_syms_u];
        let mut touched_target: Vec<usize> = Vec::with_capacity(64);
        let mut touched_exited: Vec<usize> = Vec::with_capacity(64);
        let mut touched_attempted: Vec<usize> = Vec::with_capacity(64);

        for d in 0..n_days_u {
            let is_trading = mv.day_is_trading[d] != 0;
            if !is_trading {
                nav_slice[d] = engine.update_eod_peaks_and_snapshot(&mv, d, 0, 0);
                continue;
            }

            engine.rollover_day();
            for &mi in &mig_by_day[d] {
                engine.apply_symbol_migration(&mig_slice[mi]);
            }
            let mut ca_applied = 0i32;
            let mut div_cash = 0i64;
            for &ci in &ca_by_day[d] {
                let (applied, inflow) = engine.apply_corp_action(&ca_slice[ci]);
                if applied {
                    ca_applied += 1;
                    div_cash += inflow;
                }
            }

            // 0. Retry carry-over pending sells (ascending sym_idx, after migration + corp actions)
            let mut had_blocked_sell_today = false;
            if carry_pending && !engine.active_syms.is_empty() {
                let pending_snapshot = engine.active_syms.clone();
                for s in pending_snapshot {
                    if engine.pending_sell_reason[s] == 0 {
                        continue;
                    }
                    let pos = engine.positions[s];
                    if pos.total_shares <= 0 {
                        engine.pending_sell_reason[s] = 0;
                        continue;
                    }
                    if pos.sellable_shares <= 0 {
                        continue;
                    }
                    let order = COrderInput {
                        day_idx: d as i32,
                        sym_idx: s as i32,
                        side: SIDE_SELL,
                        reserved: 0,
                        shares: pos.sellable_shares,
                        max_price_micro: 0,
                    };
                    let res = engine.execute_order(&mv, &order, 0);
                    if emitted < ord_out.len() {
                        ord_out[emitted] = res;
                    }
                    if emitted < reasons_out.len() {
                        reasons_out[emitted] = REASON_PENDING_SELL_RETRY;
                    }
                    emitted += 1;
                    if res.reject_code == REJECT_NONE && res.filled_shares > 0 {
                        if engine.positions[s].total_shares == 0 {
                            engine.pending_sell_reason[s] = 0;
                        }
                        if !exited_today[s] {
                            exited_today[s] = true;
                            touched_exited.push(s);
                        }
                        if !attempted_exit_today[s] {
                            attempted_exit_today[s] = true;
                            touched_attempted.push(s);
                        }
                    } else {
                        if res.reject_code == REJECT_LIMIT_DOWN
                            || res.reject_code == REJECT_SUSPENDED
                        {
                            had_blocked_sell_today = true;
                        }
                        if !attempted_exit_today[s] {
                            attempted_exit_today[s] = true;
                            touched_attempted.push(s);
                        }
                    }
                }
            }

            let day_sigs = &sig_by_day[d];
            let has_rebal_signals = !day_sigs.is_empty();
            for &si in day_sigs {
                let sym = sig_slice[si].sym_idx;
                if sym >= 0 && (sym as usize) < n_syms_u && !in_target[sym as usize] {
                    in_target[sym as usize] = true;
                    touched_target.push(sym as usize);
                }
            }

            // 1. Check exits on currently active positions (sorted ascending by sym_idx)
            let active_snapshot = engine.active_syms.clone();
            for s in active_snapshot {
                if carry_pending && attempted_exit_today[s] {
                    continue;
                }
                let pos = engine.positions[s];
                if pos.total_shares <= 0 || pos.sellable_shares <= 0 {
                    continue;
                }
                let mut should_exit = false;
                if rebal.sell_not_in_target != 0 && has_rebal_signals && !in_target[s] {
                    should_exit = true;
                }
                if !should_exit {
                    if let Some(bar) = mv.get_bar(d, s) {
                        if !bar.suspended && bar.exec_price_micro > 0 && pos.cost_basis_cents > 0 {
                            let avg_cost_micro = round_div_half_up(
                                (pos.cost_basis_cents as i128) * 10_000,
                                pos.total_shares as i128,
                            );
                            if avg_cost_micro > 0 {
                                let ret_bps = (((bar.exec_price_micro as i128)
                                    - (avg_cost_micro as i128))
                                    * 10_000)
                                    / (avg_cost_micro as i128);
                                if rebal.stop_loss_bps < 0 && (ret_bps as i64) <= rebal.stop_loss_bps {
                                    should_exit = true;
                                } else if rebal.take_profit_bps > 0
                                    && (ret_bps as i64) >= rebal.take_profit_bps
                                {
                                    should_exit = true;
                                } else if rebal.trailing_activate_bps > 0
                                    && rebal.trailing_drawdown_bps > 0
                                {
                                    let peak_px = pos.peak_price_micro.max(bar.exec_price_micro);
                                    if peak_px > 0 {
                                        let peak_gain_bps = (((peak_px as i128)
                                            - (avg_cost_micro as i128))
                                            * 10_000)
                                            / (avg_cost_micro as i128);
                                        let dd_bps = (((bar.exec_price_micro as i128)
                                            - (peak_px as i128))
                                            * 10_000)
                                            / (peak_px as i128);
                                        if (peak_gain_bps as i64) >= rebal.trailing_activate_bps
                                            && (dd_bps as i64) <= -rebal.trailing_drawdown_bps
                                        {
                                            should_exit = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if should_exit {
                    let order = COrderInput {
                        day_idx: d as i32,
                        sym_idx: s as i32,
                        side: SIDE_SELL,
                        reserved: 0,
                        shares: pos.sellable_shares,
                        max_price_micro: 0,
                    };
                    let res = engine.execute_order(&mv, &order, 0);
                    if emitted < ord_out.len() {
                        ord_out[emitted] = res;
                    }
                    if emitted < reasons_out.len() {
                        reasons_out[emitted] = BUF_REASON_NONE;
                    }
                    emitted += 1;
                    if res.reject_code == REJECT_NONE && res.filled_shares > 0 {
                        if engine.positions[s].total_shares == 0 {
                            engine.pending_sell_reason[s] = 0;
                        }
                        if !exited_today[s] {
                            exited_today[s] = true;
                            touched_exited.push(s);
                        }
                    } else if res.reject_code == REJECT_LIMIT_DOWN
                        || res.reject_code == REJECT_SUSPENDED
                    {
                        had_blocked_sell_today = true;
                        if carry_pending {
                            engine.pending_sell_reason[s] = 1;
                            if !attempted_exit_today[s] {
                                attempted_exit_today[s] = true;
                                touched_attempted.push(s);
                            }
                        }
                    }
                }
            }

            // 2. Process buys in signal rank order
            for &si in day_sigs {
                let sig = sig_slice[si];
                if sig.sym_idx < 0 || (sig.sym_idx as usize) >= n_syms_u {
                    continue;
                }
                let s = sig.sym_idx as usize;
                if engine.positions[s].total_shares > 0 || exited_today[s] {
                    continue;
                }
                if rebal.max_positions > 0
                    && (engine.active_syms.len() as i32) >= rebal.max_positions
                {
                    break;
                }
                if sig.target_weight_scaled <= 0 {
                    continue;
                }
                let is_star = mv.is_star(s);
                let min_sh = if is_star {
                    STAR_MIN_SHARES
                } else {
                    MAIN_LOT_SHARES
                };
                let shares = match mv.get_bar(d, s) {
                    Some(b) if !b.suspended && b.exec_price_micro > 0 => {
                        let eq = engine.compute_equity_with_exec_prices(&mv, d);
                        let sh = compute_target_buy_shares(
                            eq,
                            sig.target_weight_scaled,
                            b.exec_price_micro,
                            is_star,
                        );
                        if sh < min_sh {
                            continue;
                        }
                        sh
                    }
                    _ => min_sh, // let execute_order emit REJECT_SUSPENDED
                };

                let order = COrderInput {
                    day_idx: d as i32,
                    sym_idx: s as i32,
                    side: SIDE_BUY,
                    reserved: 0,
                    shares,
                    max_price_micro: sig.max_price_micro,
                };
                let mut res = engine.execute_order(&mv, &order, rebal.max_participation_pct_micro);
                if res.reject_code == REJECT_INSUFFICIENT_CASH && had_blocked_sell_today {
                    res.reject_code = REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL;
                }
                if emitted < ord_out.len() {
                    ord_out[emitted] = res;
                }
                if emitted < reasons_out.len() {
                    reasons_out[emitted] = BUF_REASON_NONE;
                }
                emitted += 1;
            }

            // Cleanup day markers
            for &s in &touched_target {
                in_target[s] = false;
            }
            touched_target.clear();
            for &s in &touched_exited {
                exited_today[s] = false;
            }
            touched_exited.clear();
            for &s in &touched_attempted {
                attempted_exit_today[s] = false;
            }
            touched_attempted.clear();

            nav_slice[d] = engine.update_eod_peaks_and_snapshot(&mv, d, ca_applied, div_cash);
        }

        *out_order_count = emitted as u32;
        0
    }));
    res.unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn quant_bt_run_buffered_rebalance(
    initial_cash_cents: i64,
    fees: *const CFeeConfig,
    cfg: *const CBufferedRebalanceConfig,
    n_days: u32,
    n_symbols: u32,
    sym_is_star: *const u8,
    day_is_trading: *const u8,
    day_max_positions: *const i32,
    day_bar_offsets: *const u32,
    n_bars: u32,
    bar_sym_idx: *const u32,
    bar_exec_price_micro: *const i64,
    bar_high_price_micro: *const i64,
    bar_close_price_micro: *const i64,
    bar_limit_up_micro: *const i64,
    bar_limit_down_micro: *const i64,
    bar_amount_cents: *const i64,
    bar_suspended: *const u8,
    corp_actions: *const CCorpAction,
    n_corp_actions: u32,
    migrations: *const CSymbolMigration,
    n_migrations: u32,
    signals_in: *const CBufferedSignalInput,
    n_signals: u32,
    orders_out: *mut COrderOutput,
    order_reasons_out: *mut i32,
    max_orders_out: u32,
    out_order_count: *mut u32,
    nav_out: *mut CDailyNav,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if initial_cash_cents <= 0 || fees.is_null() || cfg.is_null() || out_order_count.is_null() {
            return -1;
        }
        if n_days == 0 {
            *out_order_count = 0;
            return 0;
        }
        if nav_out.is_null()
            || day_is_trading.is_null()
            || day_max_positions.is_null()
            || day_bar_offsets.is_null()
            || (n_symbols > 0 && sym_is_star.is_null())
        {
            return -1;
        }
        if n_bars > 0
            && (bar_sym_idx.is_null()
                || bar_exec_price_micro.is_null()
                || bar_high_price_micro.is_null()
                || bar_close_price_micro.is_null()
                || bar_limit_up_micro.is_null()
                || bar_limit_down_micro.is_null()
                || bar_suspended.is_null())
        {
            return -2;
        }
        if n_corp_actions > 0 && corp_actions.is_null() {
            return -3;
        }
        if n_migrations > 0 && migrations.is_null() {
            return -7;
        }
        if n_signals > 0 && signals_in.is_null() {
            return -4;
        }
        if max_orders_out > 0 && orders_out.is_null() {
            return -5;
        }

        let n_days_u = n_days as usize;
        let n_syms_u = n_symbols as usize;
        let n_bars_u = n_bars as usize;
        let mv = MarketView {
            n_days: n_days_u,
            n_symbols: n_syms_u,
            sym_is_star: if n_syms_u > 0 {
                slice::from_raw_parts(sym_is_star, n_syms_u)
            } else {
                &[]
            },
            day_is_trading: slice::from_raw_parts(day_is_trading, n_days_u),
            day_bar_offsets: slice::from_raw_parts(day_bar_offsets, n_days_u + 1),
            bar_sym_idx: if n_bars_u > 0 {
                slice::from_raw_parts(bar_sym_idx, n_bars_u)
            } else {
                &[]
            },
            bar_exec_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_exec_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_high_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_high_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_close_price_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_close_price_micro, n_bars_u)
            } else {
                &[]
            },
            bar_limit_up_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_limit_up_micro, n_bars_u)
            } else {
                &[]
            },
            bar_limit_down_micro: if n_bars_u > 0 {
                slice::from_raw_parts(bar_limit_down_micro, n_bars_u)
            } else {
                &[]
            },
            bar_amount_cents: if n_bars_u > 0 && !bar_amount_cents.is_null() {
                slice::from_raw_parts(bar_amount_cents, n_bars_u)
            } else {
                &[]
            },
            bar_suspended: if n_bars_u > 0 {
                slice::from_raw_parts(bar_suspended, n_bars_u)
            } else {
                &[]
            },
        };

        let day_max_pos_slice = slice::from_raw_parts(day_max_positions, n_days_u);
        let ca_slice = if n_corp_actions > 0 {
            slice::from_raw_parts(corp_actions, n_corp_actions as usize)
        } else {
            &[]
        };
        let mig_slice = if n_migrations > 0 {
            slice::from_raw_parts(migrations, n_migrations as usize)
        } else {
            &[]
        };
        let sig_slice = if n_signals > 0 {
            slice::from_raw_parts(signals_in, n_signals as usize)
        } else {
            &[]
        };
        let ord_out = if max_orders_out > 0 {
            slice::from_raw_parts_mut(orders_out, max_orders_out as usize)
        } else {
            &mut []
        };
        let reasons_out = if max_orders_out > 0 && !order_reasons_out.is_null() {
            slice::from_raw_parts_mut(order_reasons_out, max_orders_out as usize)
        } else {
            &mut []
        };
        let nav_slice = slice::from_raw_parts_mut(nav_out, n_days_u);
        let bcfg = *cfg;

        let buf_n = bcfg.buffer_size.max(1);
        let max_ind = bcfg.max_per_industry.max(0);
        let has_min_cg = bcfg.has_min_confirm_gain != 0;
        let has_max_cg = bcfg.has_max_confirm_gain != 0;
        let carry_pending = bcfg.carry_pending_sells != 0;

        let mut max_ind_id: usize = 0;
        for sig in sig_slice {
            if sig.industry_id > 0 && (sig.industry_id as usize) > max_ind_id {
                max_ind_id = sig.industry_id as usize;
            }
        }
        if max_ind_id > 1_000_000 {
            return -6;
        }

        let mut ca_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, ca) in ca_slice.iter().enumerate() {
            if ca.day_idx >= 0 && (ca.day_idx as usize) < n_days_u {
                ca_by_day[ca.day_idx as usize].push(i);
            }
        }
        let mut mig_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, mig) in mig_slice.iter().enumerate() {
            if mig.day_idx >= 0 && (mig.day_idx as usize) < n_days_u {
                mig_by_day[mig.day_idx as usize].push(i);
            }
        }

        let mut sig_by_day: Vec<Vec<usize>> = vec![Vec::new(); n_days_u];
        for (i, sig) in sig_slice.iter().enumerate() {
            if sig.day_idx >= 0 && (sig.day_idx as usize) < n_days_u {
                sig_by_day[sig.day_idx as usize].push(i);
            }
        }
        for day_list in &mut sig_by_day {
            if day_list.len() > 1 {
                day_list.sort_by_key(|&idx| (sig_slice[idx].rank, sig_slice[idx].sym_idx));
            }
        }

        let mut engine = EngineState::new(initial_cash_cents, *fees, n_syms_u);
        let mut emitted: usize = 0;

        let mut known_ind: Vec<i32> = vec![0; n_syms_u];
        let mut in_buf: Vec<bool> = vec![false; n_syms_u];
        let mut in_buf_rank: Vec<i32> = vec![0; n_syms_u];
        let mut in_buf_ind: Vec<i32> = vec![0; n_syms_u];
        let mut touched_buf: Vec<usize> = Vec::with_capacity(64);

        let mut exited_today: Vec<bool> = vec![false; n_syms_u];
        let mut touched_exited: Vec<usize> = Vec::with_capacity(64);
        let mut attempted_exit_today: Vec<bool> = vec![false; n_syms_u];
        let mut touched_attempted: Vec<usize> = Vec::with_capacity(64);

        let mut kept_ind_cnt: Vec<i32> = vec![0; max_ind_id + 1];
        let mut touched_kept_ind: Vec<usize> = Vec::with_capacity(32);

        let mut ind_counts_now: Vec<i32> = vec![0; max_ind_id + 1];
        let mut touched_now_ind: Vec<usize> = Vec::with_capacity(32);

        let mut in_buf_held: Vec<(i32, usize, i32)> = Vec::with_capacity(64);
        let mut to_sell: Vec<(usize, i32)> = Vec::with_capacity(64);

        let check_daily_exits = bcfg.stop_loss_bps < 0
            || (bcfg.trailing_activate_bps > 0 && bcfg.trailing_drawdown_bps > 0);

        for d in 0..n_days_u {
            if mv.day_is_trading[d] == 0 {
                nav_slice[d] = engine.update_eod_peaks_and_snapshot(&mv, d, 0, 0);
                continue;
            }

            engine.rollover_day();
            for &mi in &mig_by_day[d] {
                let mig = &mig_slice[mi];
                if engine.apply_symbol_migration(mig) {
                    let old_s = mig.old_sym_idx as usize;
                    let new_s = mig.new_sym_idx as usize;
                    if known_ind[new_s] == 0 && known_ind[old_s] != 0 {
                        known_ind[new_s] = known_ind[old_s];
                    }
                    known_ind[old_s] = 0;
                }
            }
            let mut ca_applied = 0i32;
            let mut div_cash = 0i64;
            for &ci in &ca_by_day[d] {
                let (applied, inflow) = engine.apply_corp_action(&ca_slice[ci]);
                if applied {
                    ca_applied += 1;
                    div_cash += inflow;
                }
            }

            // 0. Retry carry-over pending sells (ascending sym_idx, after migration + corp actions)
            let mut had_blocked_sell_today = false;
            if carry_pending && !engine.active_syms.is_empty() {
                let pending_snapshot = engine.active_syms.clone();
                for s in pending_snapshot {
                    if engine.pending_sell_reason[s] == 0 {
                        continue;
                    }
                    let pos = engine.positions[s];
                    if pos.total_shares <= 0 {
                        engine.pending_sell_reason[s] = 0;
                        continue;
                    }
                    if pos.sellable_shares <= 0 {
                        continue;
                    }
                    let order = COrderInput {
                        day_idx: d as i32,
                        sym_idx: s as i32,
                        side: SIDE_SELL,
                        reserved: 0,
                        shares: pos.sellable_shares,
                        max_price_micro: 0,
                    };
                    let res = engine.execute_order(&mv, &order, 0);
                    if emitted < ord_out.len() {
                        ord_out[emitted] = res;
                    }
                    if emitted < reasons_out.len() {
                        reasons_out[emitted] = REASON_PENDING_SELL_RETRY;
                    }
                    emitted += 1;
                    if res.reject_code == REJECT_NONE && res.filled_shares > 0 {
                        if engine.positions[s].total_shares == 0 {
                            engine.pending_sell_reason[s] = 0;
                        }
                        if !exited_today[s] {
                            exited_today[s] = true;
                            touched_exited.push(s);
                        }
                        if !attempted_exit_today[s] {
                            attempted_exit_today[s] = true;
                            touched_attempted.push(s);
                        }
                    } else {
                        if res.reject_code == REJECT_LIMIT_DOWN
                            || res.reject_code == REJECT_SUSPENDED
                        {
                            had_blocked_sell_today = true;
                        }
                        if !attempted_exit_today[s] {
                            attempted_exit_today[s] = true;
                            touched_attempted.push(s);
                        }
                    }
                }
            }

            // 1. Daily hard stop-loss / trailing take-profit
            if check_daily_exits && !engine.active_syms.is_empty() {
                let active_snapshot = engine.active_syms.clone();
                for s in active_snapshot {
                    if carry_pending && attempted_exit_today[s] {
                        continue;
                    }
                    let pos = engine.positions[s];
                    if pos.total_shares <= 0 || pos.sellable_shares <= 0 {
                        continue;
                    }
                    let mut exit_reason = BUF_REASON_NONE;
                    if let Some(bar) = mv.get_bar(d, s) {
                        if !bar.suspended && bar.exec_price_micro > 0 && pos.cost_basis_cents > 0 {
                            let avg_cost_micro = round_div_half_up(
                                (pos.cost_basis_cents as i128) * 10_000,
                                pos.total_shares as i128,
                            );
                            if avg_cost_micro > 0 {
                                let ret_bps = (((bar.exec_price_micro as i128)
                                    - (avg_cost_micro as i128))
                                    * 10_000)
                                    / (avg_cost_micro as i128);
                                if bcfg.stop_loss_bps < 0 && (ret_bps as i64) <= bcfg.stop_loss_bps {
                                    exit_reason = BUF_REASON_STOP_LOSS;
                                } else if bcfg.trailing_activate_bps > 0
                                    && bcfg.trailing_drawdown_bps > 0
                                {
                                    let peak_px = pos.peak_price_micro.max(bar.exec_price_micro);
                                    if peak_px > 0 {
                                        let peak_gain_bps = (((peak_px as i128)
                                            - (avg_cost_micro as i128))
                                            * 10_000)
                                            / (avg_cost_micro as i128);
                                        let dd_bps = (((bar.exec_price_micro as i128)
                                            - (peak_px as i128))
                                            * 10_000)
                                            / (peak_px as i128);
                                        if (peak_gain_bps as i64) >= bcfg.trailing_activate_bps
                                            && (dd_bps as i64) <= -bcfg.trailing_drawdown_bps
                                        {
                                            exit_reason = BUF_REASON_TRAILING_STOP;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if exit_reason != BUF_REASON_NONE {
                        let order = COrderInput {
                            day_idx: d as i32,
                            sym_idx: s as i32,
                            side: SIDE_SELL,
                            reserved: 0,
                            shares: pos.sellable_shares,
                            max_price_micro: 0,
                        };
                        let res = engine.execute_order(&mv, &order, 0);
                        if emitted < ord_out.len() {
                            ord_out[emitted] = res;
                        }
                        if emitted < reasons_out.len() {
                            reasons_out[emitted] = exit_reason;
                        }
                        emitted += 1;
                        if res.reject_code == REJECT_NONE && res.filled_shares > 0 {
                            if engine.positions[s].total_shares == 0 {
                                engine.pending_sell_reason[s] = 0;
                            }
                            if !exited_today[s] {
                                exited_today[s] = true;
                                touched_exited.push(s);
                            }
                        } else if res.reject_code == REJECT_LIMIT_DOWN
                            || res.reject_code == REJECT_SUSPENDED
                        {
                            had_blocked_sell_today = true;
                            if carry_pending {
                                engine.pending_sell_reason[s] = exit_reason;
                                if !attempted_exit_today[s] {
                                    attempted_exit_today[s] = true;
                                    touched_attempted.push(s);
                                }
                            }
                        }
                    }
                }
            }

            // 2. Rebalance day (day_max_pos >= 0; < 0 means non-rebalance day)
            let day_max_pos = day_max_pos_slice[d];
            if day_max_pos >= 0 {
                let day_sigs = &sig_by_day[d];
                for &si in day_sigs {
                    let sig = sig_slice[si];
                    if sig.rank <= buf_n && sig.sym_idx >= 0 && (sig.sym_idx as usize) < n_syms_u {
                        let s = sig.sym_idx as usize;
                        if !in_buf[s] {
                            in_buf[s] = true;
                            touched_buf.push(s);
                        }
                        in_buf_rank[s] = sig.rank;
                        in_buf_ind[s] = sig.industry_id;
                        if sig.industry_id > 0 {
                            known_ind[s] = sig.industry_id;
                        }
                    }
                }

                // 2a. Buffer & industry-cap exits
                if !engine.active_syms.is_empty() {
                    in_buf_held.clear();
                    to_sell.clear();
                    for &s in &engine.active_syms {
                        if engine.positions[s].total_shares <= 0 {
                            continue;
                        }
                        if day_max_pos <= 0 {
                            to_sell.push((s, BUF_REASON_FLAT_EXIT));
                            continue;
                        }
                        if !in_buf[s] {
                            to_sell.push((s, BUF_REASON_BUFFER_EXIT));
                        } else {
                            let ind_s = if in_buf_ind[s] > 0 {
                                in_buf_ind[s]
                            } else {
                                known_ind[s]
                            };
                            in_buf_held.push((in_buf_rank[s], s, ind_s));
                        }
                    }

                    if max_ind > 0 && !in_buf_held.is_empty() {
                        in_buf_held.sort_unstable_by_key(|&(rk, s, _)| (rk, s));
                        for &(_rk, s, ind_s) in &in_buf_held {
                            if ind_s > 0 && (ind_s as usize) <= max_ind_id {
                                let iid = ind_s as usize;
                                if kept_ind_cnt[iid] >= max_ind {
                                    to_sell.push((s, BUF_REASON_INDUSTRY_EXIT));
                                } else {
                                    if kept_ind_cnt[iid] == 0 {
                                        touched_kept_ind.push(iid);
                                    }
                                    kept_ind_cnt[iid] += 1;
                                }
                            }
                        }
                        for &iid in &touched_kept_ind {
                            kept_ind_cnt[iid] = 0;
                        }
                        touched_kept_ind.clear();
                    }

                    to_sell.sort_unstable_by_key(|&(s, _)| s);
                    for &(s, reason_code) in &to_sell {
                        if carry_pending && attempted_exit_today[s] {
                            continue;
                        }
                        let sellable = engine.positions[s].sellable_shares;
                        if sellable <= 0 {
                            continue;
                        }
                        let order = COrderInput {
                            day_idx: d as i32,
                            sym_idx: s as i32,
                            side: SIDE_SELL,
                            reserved: 0,
                            shares: sellable,
                            max_price_micro: 0,
                        };
                        let res = engine.execute_order(&mv, &order, 0);
                        if emitted < ord_out.len() {
                            ord_out[emitted] = res;
                        }
                        if emitted < reasons_out.len() {
                            reasons_out[emitted] = reason_code;
                        }
                        emitted += 1;
                        if res.reject_code == REJECT_NONE && res.filled_shares > 0 {
                            if engine.positions[s].total_shares == 0 {
                                engine.pending_sell_reason[s] = 0;
                            }
                            if !exited_today[s] {
                                exited_today[s] = true;
                                touched_exited.push(s);
                            }
                        } else if res.reject_code == REJECT_LIMIT_DOWN
                            || res.reject_code == REJECT_SUSPENDED
                        {
                            had_blocked_sell_today = true;
                            if carry_pending {
                                engine.pending_sell_reason[s] = reason_code;
                                if !attempted_exit_today[s] {
                                    attempted_exit_today[s] = true;
                                    touched_attempted.push(s);
                                }
                            }
                        }
                    }
                }

                // 2b. Rank-ordered buys (1..buffer_size)
                if day_max_pos > 0 && !day_sigs.is_empty() {
                    for &s in &engine.active_syms {
                        if engine.positions[s].total_shares <= 0 {
                            continue;
                        }
                        let ind_s = if in_buf[s] && in_buf_ind[s] > 0 {
                            in_buf_ind[s]
                        } else {
                            known_ind[s]
                        };
                        if ind_s > 0 && (ind_s as usize) <= max_ind_id {
                            let iid = ind_s as usize;
                            if ind_counts_now[iid] == 0 {
                                touched_now_ind.push(iid);
                            }
                            ind_counts_now[iid] += 1;
                        }
                    }

                    for &si in day_sigs {
                        let sig = sig_slice[si];
                        if sig.rank > buf_n {
                            break;
                        }
                        if sig.sym_idx < 0 || (sig.sym_idx as usize) >= n_syms_u {
                            continue;
                        }
                        let s = sig.sym_idx as usize;
                        if engine.positions[s].total_shares > 0 || exited_today[s] {
                            continue;
                        }
                        if (engine.active_syms.len() as i32) >= day_max_pos {
                            break;
                        }
                        let ind_s = sig.industry_id;
                        if max_ind > 0
                            && ind_s > 0
                            && (ind_s as usize) <= max_ind_id
                            && ind_counts_now[ind_s as usize] >= max_ind
                        {
                            continue;
                        }
                        if sig.target_weight_scaled <= 0 {
                            continue;
                        }

                        let bar = match mv.get_bar(d, s) {
                            Some(b) if !b.suspended && b.exec_price_micro > 0 => b,
                            _ => continue,
                        };
                        let exec_px_m = bar.exec_price_micro;
                        let lu_m = bar.limit_up_micro;
                        let ld_m = bar.limit_down_micro;

                        let mut eff_max_px_m = sig.max_price_micro;
                        if has_min_cg || has_max_cg {
                            let mut prev_c_m = sig.prev_close_micro;
                            if prev_c_m <= 0 {
                                for &ci in &ca_by_day[d] {
                                    let ca = ca_slice[ci];
                                    if ca.sym_idx == sig.sym_idx && ca.ref_price_micro > 0 {
                                        prev_c_m = ca.ref_price_micro;
                                    }
                                }
                            }
                            if prev_c_m > 0 {
                                let diff_scaled =
                                    ((exec_px_m as i128) - (prev_c_m as i128)) * 100_000_000i128;
                                if has_min_cg
                                    && diff_scaled
                                        < (bcfg.min_confirm_gain_micro as i128) * (prev_c_m as i128)
                                {
                                    continue;
                                }
                                if has_max_cg
                                    && diff_scaled
                                        > (bcfg.max_confirm_gain_micro as i128) * (prev_c_m as i128)
                                {
                                    continue;
                                }
                                if lu_m > 0 && exec_px_m >= lu_m - LIMIT_EPS_MICRO {
                                    continue;
                                }
                                if ld_m > 0 && exec_px_m <= ld_m + LIMIT_EPS_MICRO {
                                    continue;
                                }
                                if has_max_cg && eff_max_px_m <= 0 {
                                    let cap_cents = round_div_half_up(
                                        (prev_c_m as i128)
                                            * (100_000_000i128
                                                + (bcfg.max_confirm_gain_micro as i128)),
                                        1_000_000_000_000i128,
                                    );
                                    let mut cap_m = if cap_cents > 0 {
                                        cap_cents * 10_000
                                    } else {
                                        0
                                    };
                                    if lu_m > 0 {
                                        let lu_cap_cents =
                                            round_div_half_up((lu_m - 10_000) as i128, 10_000);
                                        let lu_cap_m = if lu_cap_cents > 0 {
                                            lu_cap_cents * 10_000
                                        } else {
                                            0
                                        };
                                        cap_m = cap_m.min(lu_cap_m);
                                    }
                                    eff_max_px_m = cap_m;
                                }
                            }
                        }

                        let is_star = mv.is_star(s);
                        let min_sh = if is_star {
                            STAR_MIN_SHARES
                        } else {
                            MAIN_LOT_SHARES
                        };
                        let eq = engine.compute_equity_with_exec_prices(&mv, d);
                        let sh = compute_target_buy_shares(
                            eq,
                            sig.target_weight_scaled,
                            exec_px_m,
                            is_star,
                        );
                        if sh < min_sh {
                            continue;
                        }

                        let order = COrderInput {
                            day_idx: d as i32,
                            sym_idx: s as i32,
                            side: SIDE_BUY,
                            reserved: 0,
                            shares: sh,
                            max_price_micro: eff_max_px_m,
                        };
                        let mut res = engine.execute_order(&mv, &order, bcfg.max_participation_pct_micro);
                        if res.reject_code == REJECT_INSUFFICIENT_CASH && had_blocked_sell_today {
                            res.reject_code = REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL;
                        }
                        if emitted < ord_out.len() {
                            ord_out[emitted] = res;
                        }
                        if emitted < reasons_out.len() {
                            reasons_out[emitted] = BUF_REASON_BUY_RANK_BASE + sig.rank;
                        }
                        emitted += 1;
                        if res.reject_code == REJECT_NONE && res.filled_shares > 0 {
                            if ind_s > 0 && (ind_s as usize) <= max_ind_id {
                                let iid = ind_s as usize;
                                if ind_counts_now[iid] == 0 {
                                    touched_now_ind.push(iid);
                                }
                                ind_counts_now[iid] += 1;
                                known_ind[s] = ind_s;
                            }
                        }
                    }

                    for &iid in &touched_now_ind {
                        ind_counts_now[iid] = 0;
                    }
                    touched_now_ind.clear();
                }

                for &s in &touched_buf {
                    in_buf[s] = false;
                }
                touched_buf.clear();
            }

            for &s in &touched_exited {
                exited_today[s] = false;
            }
            touched_exited.clear();
            for &s in &touched_attempted {
                attempted_exit_today[s] = false;
            }
            touched_attempted.clear();

            nav_slice[d] = engine.update_eod_peaks_and_snapshot(&mv, d, ca_applied, div_cash);
        }

        *out_order_count = emitted as u32;
        0
    }));
    res.unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn quant_bt_sequential_orthogonalize(
    rows: u32,
    cols: u32,
    matrix_in: *const f64,
    tolerance: f64,
    matrix_out: *mut f64,
    diag_out: *mut COrthColumnDiag,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return -2;
        }
        let n = rows as usize;
        let k = cols as usize;
        if k == 0 {
            return 0;
        }
        if diag_out.is_null() {
            return -1;
        }
        let diag_slice = slice::from_raw_parts_mut(diag_out, k);
        if n == 0 {
            for j in 0..k {
                diag_slice[j] = COrthColumnDiag {
                    original_variance: 0.0,
                    residual_variance: 0.0,
                    variance_retained: 0.0,
                    r_squared: 1.0,
                    is_collinear: 1,
                    reserved: 0,
                };
            }
            return 0;
        }
        if matrix_in.is_null() || matrix_out.is_null() {
            return -1;
        }
        let total = match n.checked_mul(k) {
            Some(v) => v,
            None => return -4,
        };
        let in_slice = slice::from_raw_parts(matrix_in, total);
        let out_slice = slice::from_raw_parts_mut(matrix_out, total);

        for &val in in_slice {
            if !val.is_finite() {
                return -3;
            }
        }

        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut r: Vec<f64> = vec![0.0; n];
        let n_f = n as f64;
        let ddof_f = if n >= 2 { (n - 1) as f64 } else { 1.0 };

        for j in 0..k {
            let mut sum_x = 0.0f64;
            let mut raw_ss = 0.0f64;
            for i in 0..n {
                let v = in_slice[i * k + j];
                r[i] = v;
                sum_x += v;
                raw_ss += v * v;
            }
            let mean_x = sum_x / n_f;
            let mut ss_orig = 0.0f64;
            for v in &mut r {
                *v -= mean_x;
                ss_orig += (*v) * (*v);
            }
            let orig_var = if n >= 2 { ss_orig / ddof_f } else { 0.0 };
            let zero_thresh = tolerance * raw_ss.max(tolerance);
            if n < 2 || !ss_orig.is_finite() || ss_orig <= zero_thresh {
                for i in 0..n {
                    out_slice[i * k + j] = 0.0;
                }
                diag_slice[j] = COrthColumnDiag {
                    original_variance: orig_var,
                    residual_variance: 0.0,
                    variance_retained: 0.0,
                    r_squared: 1.0,
                    is_collinear: 1,
                    reserved: 0,
                };
                continue;
            }

            // Two-pass Modified Gram-Schmidt (Kahan-Parlett) against intercept + accepted basis
            for pass in 0..2 {
                if pass > 0 {
                    let m_r = r.iter().sum::<f64>() / n_f;
                    for v in &mut r {
                        *v -= m_r;
                    }
                }
                for q in &basis {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot += r[i] * q[i];
                    }
                    for i in 0..n {
                        r[i] -= dot * q[i];
                    }
                }
            }
            let m_final = r.iter().sum::<f64>() / n_f;
            let mut ss_resid = 0.0f64;
            for v in &mut r {
                *v -= m_final;
                ss_resid += (*v) * (*v);
            }
            let var_ret = if ss_orig > 0.0 && ss_resid.is_finite() {
                (ss_resid / ss_orig).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let r_sq = (1.0 - var_ret).clamp(0.0, 1.0);
            if !ss_resid.is_finite() || ss_resid <= 0.0 || var_ret <= tolerance {
                for i in 0..n {
                    out_slice[i * k + j] = 0.0;
                }
                diag_slice[j] = COrthColumnDiag {
                    original_variance: orig_var,
                    residual_variance: 0.0,
                    variance_retained: var_ret,
                    r_squared: r_sq,
                    is_collinear: 1,
                    reserved: 0,
                };
            } else {
                let norm = ss_resid.sqrt();
                let mut q = vec![0.0f64; n];
                for i in 0..n {
                    out_slice[i * k + j] = r[i];
                    q[i] = r[i] / norm;
                }
                basis.push(q);
                diag_slice[j] = COrthColumnDiag {
                    original_variance: orig_var,
                    residual_variance: ss_resid / ddof_f,
                    variance_retained: var_ret,
                    r_squared: r_sq,
                    is_collinear: 0,
                    reserved: 0,
                };
            }
        }
        0
    }));
    res.unwrap_or(-99)
}
