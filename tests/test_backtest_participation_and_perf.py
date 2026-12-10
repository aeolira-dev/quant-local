"""Unit tests for daily amount participation cap (v4 ABI), PrecomputedFactorStore, and multi-fee signal reuse."""

from __future__ import annotations

from array import array
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import tempfile
import unittest

import polars as pl

from backtest.data_feed import HistoryCoverageReport, HistoryPanel
from backtest.engine import (
    run_buffered_panel_backtest,
    run_panel_backtest,
    run_strategy_backtest,
    run_strategy_backtest_multi_fees,
)
from backtest.metrics import compute_backtest_metrics
from backtest.polars_kernel import (
    BufferedSignalItem,
    PrecomputedFactorStore,
    build_kernel_market_data,
    precompute_public_factors_panel,
    run_buffered_rebalance_kernel,
)
from backtest.rust_bridge import (
    ABI_VERSION,
    KernelMarketData,
    KernelOrderSpec,
    KernelSignalSpec,
    RebalanceRules,
    build_rust_kernel,
    is_rust_available,
    run_orders_kernel,
    run_rebalance_kernel,
)
from core.config import load_settings
from core.market import SHANGHAI
from core.models import CandidateItem, ExitAdvice, PlanResult, PositionInput
from ledger.account import (
    AccountState,
    FeeConfig,
    MarketQuote,
    OrderRequest,
    apply_order,
    compute_participation_cap_shares,
    init_account,
    replay_account,
    submit_order,
    validate_participation_pct,
)
from strategies.registry import StrategyRegistry, StrategySpec


def _make_market(
    dates: list[str],
    symbols: list[str],
    bars: list[tuple[int, int, float, float, float, float, float, float | None, bool]],
) -> KernelMarketData:
    """bars: (day_idx, sym_idx, exec_px, high_px, close_px, lu, ld, amount_cny_or_none, suspended)."""
    n_days = len(dates)
    by_day: list[list[tuple]] = [[] for _ in range(n_days)]
    for row in bars:
        by_day[row[0]].append(row)
    offsets = array("I", [0] * (n_days + 1))
    sym_idx_arr = array("I")
    exec_arr = array("q")
    high_arr = array("q")
    close_arr = array("q")
    lu_arr = array("q")
    ld_arr = array("q")
    amt_arr = array("q")
    susp_arr = bytearray()
    cur = 0
    for d in range(n_days):
        offsets[d] = cur
        for row in sorted(by_day[d], key=lambda x: x[1]):
            _, s_i, e_p, h_p, c_p, lu_p, ld_p, amt_cny, is_s = row
            sym_idx_arr.append(s_i)
            exec_arr.append(int(round(e_p * 1_000_000)))
            high_arr.append(int(round(h_p * 1_000_000)))
            close_arr.append(int(round(c_p * 1_000_000)))
            lu_arr.append(int(round(lu_p * 1_000_000)))
            ld_arr.append(int(round(ld_p * 1_000_000)))
            amt_arr.append(-1 if amt_cny is None else int(round(amt_cny * 100)))
            susp_arr.append(1 if is_s else 0)
            cur += 1
    offsets[n_days] = cur
    return KernelMarketData(
        dates=dates,
        symbols=symbols,
        day_is_trading=bytearray([1] * n_days),
        day_bar_offsets=offsets,
        bar_sym_idx=sym_idx_arr,
        bar_exec_price_micro=exec_arr,
        bar_high_price_micro=high_arr,
        bar_close_price_micro=close_arr,
        bar_limit_up_micro=lu_arr,
        bar_limit_down_micro=ld_arr,
        bar_suspended=susp_arr,
        bar_amount_cents=amt_arr,
    )


class TestParticipationCapacityConstraint(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not is_rust_available():
            build_rust_kernel(release=True)

    def test_abi_v4_and_validation(self) -> None:
        self.assertGreaterEqual(ABI_VERSION, 4)
        self.assertTrue(is_rust_available())
        self.assertIsNone(validate_participation_pct(None))
        self.assertEqual(validate_participation_pct(2.5), 2.5)
        self.assertEqual(validate_participation_pct(100), 100.0)
        for bad in (0, -1.0, 100.01, True, False, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate_participation_pct(bad)  # type: ignore[arg-type]

    def test_ledger_mainboard_and_star_shrink_reject_and_replay(self) -> None:
        # Mainboard: price=10.0, daily amount=500_000 CNY, cap=2% => max 10_000 CNY = 1000 shares
        self.assertEqual(compute_participation_cap_shares(500_000.0, 2.0, 10.0, symbol="000001.SZ"), 1000)
        # Mainboard: amount=45_000 CNY, cap=2% => max 900 CNY = 90 shares < 100 => 0
        self.assertEqual(compute_participation_cap_shares(45_000.0, 2.0, 10.0, symbol="000001.SZ"), 0)
        # STAR board: price=10.0, amount=107_500 CNY, cap=2% => max 2_150 CNY = 215 shares (>= 200, 1-share step)
        self.assertEqual(compute_participation_cap_shares(107_500.0, 2.0, 10.0, symbol="688001.SH"), 215)
        # STAR board: price=10.0, amount=99_500 CNY, cap=2% => max 1_990 CNY = 199 shares (< 200) => 0
        self.assertEqual(compute_participation_cap_shares(99_500.0, 2.0, 10.0, symbol="688001.SH"), 0)

        fees = FeeConfig(commission_rate_bps=1.0, min_commission_cents=500, stamp_tax_sell_bps=5.0, slippage_bps=10.0)
        ts = datetime(2025, 1, 6, 14, 50, tzinfo=SHANGHAI)
        state = AccountState(
            account_id="test__v1",
            strategy_id="test",
            strategy_version="1.0.0",
            initial_cash_cents=100_000_000,
            cash_cents=100_000_000,
            realized_pnl_cents=0,
            fees=fees,
            last_trading_day=None,
            positions={},
        )

        # 1. Mainboard shrink 5000 -> 1000 shares
        s1, ev1 = apply_order(
            state,
            OrderRequest(symbol="000001.SZ", side="buy", shares=5000, trading_day="2025-01-06"),
            MarketQuote(price=10.0, amount=500_000.0, volume=50_000.0),
            timestamp=ts,
            max_daily_amount_participation_pct=2.0,
        )
        self.assertEqual(ev1.event_type, "order_filled")
        self.assertEqual(ev1.requested_shares, 5000)
        self.assertEqual(ev1.filled_shares, 1000)
        self.assertEqual(s1.positions["000001.SZ"].total_shares, 1000)

        # 2. Mainboard reject (< 100 shares after cap)
        s2, ev2 = apply_order(
            s1,
            OrderRequest(symbol="000002.SZ", side="buy", shares=500, trading_day="2025-01-06"),
            MarketQuote(price=10.0, amount=45_000.0, volume=4_500.0),
            timestamp=ts,
            max_daily_amount_participation_pct=2.0,
        )
        self.assertEqual(ev2.event_type, "order_rejected")
        self.assertEqual(ev2.reject_code, "EXCEEDS_PARTICIPATION_CAP")
        self.assertEqual(ev2.filled_shares, 0)

        # 3. STAR board shrink 500 -> 215 shares
        s3, ev3 = apply_order(
            s2,
            OrderRequest(symbol="688001.SH", side="buy", shares=500, trading_day="2025-01-06"),
            MarketQuote(price=10.0, amount=107_500.0, volume=10_750.0),
            timestamp=ts,
            max_daily_amount_participation_pct=2.0,
        )
        self.assertEqual(ev3.event_type, "order_filled")
        self.assertEqual(ev3.requested_shares, 500)
        self.assertEqual(ev3.filled_shares, 215)
        self.assertEqual(s3.positions["688001.SH"].total_shares, 215)

        # 4. STAR board reject (199 < 200)
        s4, ev4 = apply_order(
            s3,
            OrderRequest(symbol="688002.SH", side="buy", shares=300, trading_day="2025-01-06"),
            MarketQuote(price=10.0, amount=99_500.0, volume=9_950.0),
            timestamp=ts,
            max_daily_amount_participation_pct=2.0,
        )
        self.assertEqual(ev4.event_type, "order_rejected")
        self.assertEqual(ev4.reject_code, "EXCEEDS_PARTICIPATION_CAP")

        # 5. Missing amount (None) does not fabricate zero
        s5, ev5 = apply_order(
            s4,
            OrderRequest(symbol="000003.SZ", side="buy", shares=300, trading_day="2025-01-06"),
            MarketQuote(price=10.0, amount=None, volume=1000.0),
            timestamp=ts,
            max_daily_amount_participation_pct=2.0,
        )
        self.assertEqual(ev5.event_type, "order_filled")
        self.assertEqual(ev5.filled_shares, 300)

        # 6. Persisted ledger replay succeeds with shrunk filled_shares
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.toml").write_text("", encoding="utf-8")
            settings = load_settings(Path(tmp))
            init_account(settings, "cap_replay", "1.0.0", initial_cash_cents=100_000_000, fees=fees, now=ts)
            st_after, ev_sub = submit_order(
                settings,
                "cap_replay",
                "1.0.0",
                OrderRequest(symbol="688001.SH", side="buy", shares=500, trading_day="2025-01-06"),
                MarketQuote(price=10.0, amount=107_500.0, volume=10_750.0),
                now=ts,
                max_daily_amount_participation_pct=2.0,
            )
            self.assertEqual(ev_sub.filled_shares, 215)
            replayed = replay_account(settings, "cap_replay", "1.0.0")
            self.assertEqual(replayed.cash_cents, st_after.cash_cents)
            self.assertEqual(replayed.positions["688001.SH"].total_shares, 215)

    def test_rust_vs_python_orders_rebalance_buffered_and_pending_sells_parity(self) -> None:
        dates = ["2025-01-06", "2025-01-07", "2025-01-08"]
        symbols = ["000001.SZ", "000002.SZ", "688001.SH", "688002.SH"]
        # Day 0: buy all 4 under 2% participation cap
        #   000001.SZ: amount=500k -> cap 1000 sh (shrink from target)
        #   000002.SZ: amount=45k  -> cap 0 sh (REJECT EXCEEDS_PARTICIPATION_CAP)
        #   688001.SH: amount=107.5k -> cap 215 sh (STAR shrink)
        #   688002.SH: amount=99.5k  -> cap 0 sh (STAR REJECT EXCEEDS_PARTICIPATION_CAP)
        # Day 1: 000001.SZ hits limit_down -> pending sell carried to Day 2
        # Day 2: 000001.SZ opens normally -> pending sell succeeds (not blocked by buy participation cap!)
        bars = [
            (0, 0, 10.0, 10.2, 10.0, 11.0, 9.0, 500_000.0, False),
            (0, 1, 10.0, 10.2, 10.0, 11.0, 9.0, 45_000.0, False),
            (0, 2, 10.0, 10.2, 10.0, 12.0, 8.0, 107_500.0, False),
            (0, 3, 10.0, 10.2, 10.0, 12.0, 8.0, 99_500.0, False),
            (1, 0, 9.0, 9.5, 9.0, 11.0, 9.0, 100_000.0, False),   # limit down!
            (1, 1, 10.0, 10.1, 10.0, 11.0, 9.0, 50_000.0, False),
            (1, 2, 10.5, 10.8, 10.5, 12.0, 8.0, 200_000.0, False),
            (1, 3, 10.0, 10.2, 10.0, 12.0, 8.0, 200_000.0, False),
            (2, 0, 9.2, 9.5, 9.2, 9.9, 8.1, 50_000.0, False),     # sellable even with tiny amount
            (2, 1, 10.0, 10.2, 10.0, 11.0, 9.0, 500_000.0, False),
            (2, 2, 10.6, 10.9, 10.6, 12.6, 8.4, 200_000.0, False),
            (2, 3, 10.2, 10.4, 10.2, 12.0, 8.0, 500_000.0, False),
        ]
        mkt = _make_market(dates, symbols, bars)
        fees = FeeConfig(commission_rate_bps=1.0, min_commission_cents=500, stamp_tax_sell_bps=5.0, slippage_bps=10.0)

        # A. run_orders_kernel Rust vs Python
        orders = [
            KernelOrderSpec(day_idx=0, sym_idx=0, side="buy", shares=5000),
            KernelOrderSpec(day_idx=0, sym_idx=1, side="buy", shares=500),
            KernelOrderSpec(day_idx=0, sym_idx=2, side="buy", shares=500),
            KernelOrderSpec(day_idx=0, sym_idx=3, side="buy", shares=300),
            KernelOrderSpec(day_idx=1, sym_idx=0, side="sell", shares=1000),
            KernelOrderSpec(day_idx=2, sym_idx=0, side="sell", shares=1000),
        ]
        out_r = run_orders_kernel(
            mkt, orders, initial_cash_cents=100_000_000, fees=fees, backend="rust", max_daily_amount_participation_pct=2.0
        )
        out_p = run_orders_kernel(
            mkt, orders, initial_cash_cents=100_000_000, fees=fees, backend="python", max_daily_amount_participation_pct=2.0
        )
        self.assertEqual(out_r.backend, "rust_cdylib")
        self.assertEqual(out_r.trades, out_p.trades)
        self.assertEqual(out_r.nav_points, out_p.nav_points)
        m_ord = compute_backtest_metrics(100_000_000, out_r.nav_points, out_r.trades)
        self.assertEqual(m_ord.participation_shrunk_orders_count, 2)
        self.assertEqual(m_ord.participation_rejected_orders_count, 2)
        self.assertEqual(m_ord.reject_counts_by_code.get("EXCEEDS_PARTICIPATION_CAP"), 2)
        self.assertEqual(m_ord.reject_counts_by_code.get("LIMIT_DOWN_NO_SELL"), 1)
        self.assertEqual(out_r.trades[0].filled_shares, 1000)
        self.assertEqual(out_r.trades[2].filled_shares, 215)
        self.assertEqual(out_r.trades[5].filled_shares, 1000)

        # B. run_rebalance_kernel Rust vs Python (with carry_pending_sells=True)
        sigs = [
            KernelSignalSpec(day_idx=0, sym_idx=0, target_weight_pct=20.0),
            KernelSignalSpec(day_idx=0, sym_idx=1, target_weight_pct=20.0),
            KernelSignalSpec(day_idx=0, sym_idx=2, target_weight_pct=20.0),
            KernelSignalSpec(day_idx=0, sym_idx=3, target_weight_pct=20.0),
            KernelSignalSpec(day_idx=1, sym_idx=2, target_weight_pct=20.0),  # rotates out 000001.SZ -> hits limit_down -> carried to day 2
        ]
        rules = RebalanceRules(
            max_positions=4,
            sell_not_in_target=True,
            carry_pending_sells=True,
            max_daily_amount_participation_pct=2.0,
        )
        rb_r = run_rebalance_kernel(mkt, sigs, rules, initial_cash_cents=100_000_000, fees=fees, backend="rust")
        rb_p = run_rebalance_kernel(mkt, sigs, rules, initial_cash_cents=100_000_000, fees=fees, backend="python")
        self.assertEqual(rb_r.trades, rb_p.trades)
        self.assertEqual(rb_r.nav_points, rb_p.nav_points)
        m_rb = compute_backtest_metrics(100_000_000, rb_r.nav_points, rb_r.trades)
        self.assertEqual(m_rb.participation_shrunk_orders_count, 2)
        self.assertEqual(m_rb.participation_rejected_orders_count, 2)
        # Verify day-1 limit-down sell was carried over and filled on day 2
        sells_sym0 = [t for t in rb_r.trades if t.symbol == "000001.SZ" and t.side == "sell"]
        self.assertEqual(len(sells_sym0), 2)
        self.assertEqual(sells_sym0[0].reject_code, "LIMIT_DOWN_NO_SELL")
        self.assertTrue(sells_sym0[1].is_filled)
        self.assertEqual(sells_sym0[1].trading_day, "2025-01-08")

        # C. run_buffered_rebalance_kernel Rust vs Python
        bsigs = [
            BufferedSignalItem(day_idx=0, sym_idx=0, rank=1, industry="I1", target_weight_pct=20.0, ref_close=10.0),
            BufferedSignalItem(day_idx=0, sym_idx=1, rank=2, industry="I2", target_weight_pct=20.0, ref_close=10.0),
            BufferedSignalItem(day_idx=0, sym_idx=2, rank=3, industry="I3", target_weight_pct=20.0, ref_close=10.0),
            BufferedSignalItem(day_idx=0, sym_idx=3, rank=4, industry="I4", target_weight_pct=20.0, ref_close=10.0),
            BufferedSignalItem(day_idx=1, sym_idx=2, rank=1, industry="I3", target_weight_pct=20.0, ref_close=10.0),
        ]
        bf_r = run_buffered_rebalance_kernel(
            mkt, bsigs, {0: 4, 1: 4}, buffer_size=4, max_per_industry=2,
            initial_cash_cents=100_000_000, fees=fees, carry_pending_sells=True,
            backend="rust", max_daily_amount_participation_pct=2.0,
        )
        bf_p = run_buffered_rebalance_kernel(
            mkt, bsigs, {0: 4, 1: 4}, buffer_size=4, max_per_industry=2,
            initial_cash_cents=100_000_000, fees=fees, carry_pending_sells=True,
            backend="python", max_daily_amount_participation_pct=2.0,
        )
        self.assertEqual(bf_r.trades, bf_p.trades)
        self.assertEqual(bf_r.nav_points, bf_p.nav_points)
        m_bf = compute_backtest_metrics(100_000_000, bf_r.nav_points, bf_r.trades)
        self.assertEqual(m_bf.participation_shrunk_orders_count, 2)
        self.assertEqual(m_bf.participation_rejected_orders_count, 2)


class TestPrecomputedStoreAndMultiFeeReuse(unittest.TestCase):
    def _build_synthetic_panel(self, n_days: int = 140) -> HistoryPanel:
        from datetime import date, timedelta

        days: list[str] = []
        d = date(2024, 1, 2)
        while len(days) < n_days:
            if d.weekday() < 5:
                days.append(d.isoformat())
            d += timedelta(days=1)

        syms = ["000001.SZ", "688001.SH", "000002.SZ"]
        bar_rows = []
        dm_rows = []
        for idx, td in enumerate(days):
            for s_i, sym in enumerate(syms):
                px = round(10.0 + s_i * 2.0 + (idx % 15) * 0.15, 2)
                amt = 500_000.0 if (sym == "000001.SZ" and idx % 20 == 1) else 50_000_000.0
                bar_rows.append(
                    {
                        "symbol": sym,
                        "trade_date": td,
                        "open": px,
                        "high": round(px * 1.02, 2),
                        "low": round(px * 0.98, 2),
                        "close": px,
                        "prev_close": px,
                        "volume": amt / px,
                        "amount": amt,
                        "adj_factor": 1.0,
                        "limit_up": round(px * (1.2 if sym.startswith("68") else 1.1), 2),
                        "limit_down": round(px * (0.8 if sym.startswith("68") else 0.9), 2),
                        "suspended": False,
                    }
                )
                dm_rows.append(
                    {
                        "symbol": sym,
                        "trade_date": td,
                        "turnover_rate": 1.5 + s_i * 0.4,
                        "pb": 1.2 + s_i * 0.3,
                        "total_mv": 5_000_000_000.0 * (s_i + 1),
                        "float_mv": 4_000_000_000.0 * (s_i + 1),
                    }
                )
        fin_rows = [
            {
                "symbol": sym,
                "report_period": "2023-12-31",
                "ann_date": "2024-01-01",
                "public_date": "2024-01-01",
                "effective_date": "2024-01-01",
                "ttm_effective_date": "2024-01-01",
                "deducted_profit_ttm": 300_000_000.0 * (s_i + 1),
                "net_profit_attr_p_ttm": 350_000_000.0 * (s_i + 1),
                "roe_ttm": 12.0 + s_i,
                "earnings_cash_content_ttm": 1.1,
                "revenue_yoy": 15.0 + s_i * 2.0,
                "debt_to_assets": 45.0,
            }
            for s_i, sym in enumerate(syms)
        ]
        bars_df = pl.DataFrame(bar_rows)
        dm_df = pl.DataFrame(dm_rows)
        fin_df = pl.DataFrame(fin_rows)
        cov = HistoryCoverageReport(
            min_date=days[0],
            max_date=days[-1],
            trading_days_count=len(days),
            total_symbols=len(syms),
            active_symbols_in_window=len(syms),
            has_delisted_stocks=False,
            delisted_symbol_count=0,
            delisted_detection_method="synthetic",
            aux_datasets_available=("daily_metrics", "financial_events"),
            aux_datasets_missing=(),
            calendar_source="synthetic",
            stock_names_source="synthetic",
            price_limits_source="synthetic",
            gaps=[],
            coverage_warnings=[],
            disclaimers=[],
        )
        return HistoryPanel(
            bars_df=bars_df,
            events_df=pl.DataFrame(
                schema={
                    "symbol": pl.String,
                    "ex_date": pl.String,
                    "effective_trade_date": pl.String,
                    "dividend_per_share": pl.Float64,
                    "per_share_bonus": pl.Float64,
                    "allotment_ratio": pl.Float64,
                    "allotment_price": pl.Float64,
                }
            ),
            trading_days=tuple(days),
            all_loaded_days=tuple(days),
            stock_metadata={s: {"symbol": s, "name": f"测试{s[:6]}", "industry": "测试行业"} for s in syms},
            coverage=cov,
            aux_tables={"daily_metrics": dm_df, "financial_events": fin_df},
        )

    def test_precomputed_store_chunked_pop_and_clear(self) -> None:
        panel = self._build_synthetic_panel(n_days=140)
        # 140 days spans > 2 chunks of 64 days
        draft_days = list(panel.trading_days[25:-1])
        fids = ["amount_mean_20d", "turnover_mean_20d", "deducted_ep_ttm", "roe_ttm", "revenue_growth_ttm"]
        store = precompute_public_factors_panel(panel, fids, draft_days)
        self.assertIsInstance(store, PrecomputedFactorStore)
        self.assertEqual(len(store), len(draft_days))
        first_day = draft_days[0]
        last_day = draft_days[-1]
        # Non-destructive lookup works across chunk boundary
        d_first = store[first_day]
        d_last = store[last_day]
        self.assertIn("000001.SZ", d_first["deducted_ep_ttm"])
        self.assertIn("688001.SH", d_last["roe_ttm"])
        self.assertAlmostEqual(d_last["roe_ttm"]["688001.SH"], 13.0, places=6)
        # Sequential pop releases every day cleanly
        popped_count = 0
        for d in draft_days:
            item = store.pop(d, None)
            self.assertIsNotNone(item)
            popped_count += 1
        self.assertEqual(popped_count, len(draft_days))
        self.assertEqual(len(store), 0)

    def test_wrap_precomputed_restores_log_market_cap_and_bm_details(self) -> None:
        import math
        from backtest.engine import _wrap_day_precomputed_factors

        mv_cny = 12_500_000_000.0
        pb_val = 2.5
        wrapped = _wrap_day_precomputed_factors(
            "2025-01-06",
            {
                "log_market_cap": {"000001.SZ": round(math.log(mv_cny), 6)},
                "book_to_market": {"000001.SZ": round(1.0 / pb_val, 6)},
            },
        )
        assert wrapped is not None
        fv_lmv = wrapped["log_market_cap"]["000001.SZ"]
        self.assertIn("total_mv_cny", fv_lmv.details)
        self.assertAlmostEqual(fv_lmv.details["total_mv_cny"] / mv_cny, 1.0, places=5)
        self.assertEqual(fv_lmv.details["trade_date"], "2025-01-06")
        fv_bm = wrapped["book_to_market"]["000001.SZ"]
        self.assertAlmostEqual(fv_bm.details["pb"], pb_val, places=3)
        self.assertEqual(fv_bm.details["trade_date"], "2025-01-06")

    def test_multi_fee_signal_reuse_zero_cent_parity_and_single_screen_call(self) -> None:
        panel = self._build_synthetic_panel(n_days=60)
        start_d, end_d = panel.trading_days[25], panel.trading_days[-1]

        call_counts = {"draft": 0, "confirm": 0}

        def screen_post_close(ctx, params):
            call_counts["draft"] += 1
            ep_map = ctx.factor_map("deducted_ep_ttm")
            cands = []
            for idx, sym in enumerate(["000001.SZ", "688001.SH"], start=1):
                fv = ep_map.get(sym)
                sc = float(fv.value) if fv and fv.value is not None else float(idx)
                bar = ctx.latest_bar(sym)
                px = float(bar["close"]) if bar else 10.0
                cands.append(
                    CandidateItem(
                        symbol=sym,
                        name=sym,
                        action="consider",
                        score=sc,
                        summary=f"pick#{idx}",
                        checks=(),
                        entry_condition="close",
                        max_entry_price=round(px * 1.1, 2),
                        target_weight_pct=25.0,
                        exit_rules=(),
                        reference_price=px,
                        rank=idx,
                    )
                )
            return PlanResult(
                strategy_id="syn_multi_fee",
                strategy_name="合成多滑点校验",
                strategy_version="1.0.0",
                strategy_sha256="0" * 64,
                stage="draft",
                as_of_date=ctx.as_of_date,
                generated_at=datetime(2024, 3, 1, 15, 0, tzinfo=SHANGHAI),
                params=dict(params),
                universe_count=3,
                candidates=cands,
                rejected_summary=[],
                data_sources={},
                gaps=[],
                notes=[],
                ai_calls=0,
                max_positions=2,
            )

        def confirm_before_trade(ctx, draft_plan, params):
            call_counts["confirm"] += 1
            return replace(draft_plan, stage="confirm", as_of_date=ctx.as_of_date, source_draft_date=draft_plan.as_of_date)

        def check_exit(ctx, positions, params):
            out = []
            for p in positions:
                q = ctx.quote(p.symbol)
                px = float(q["last"]) if q and q.get("last") else p.entry_price
                ret = (px / p.entry_price - 1.0) * 100.0
                act = "exit" if ret >= 2.0 else "hold"
                out.append(ExitAdvice(symbol=p.symbol, name=p.name, action=act, reason="tp" if act == "exit" else "hold", current_price=px, return_pct=ret, checks=()))
            return out

        spec = StrategySpec(
            id="syn_multi_fee",
            name="合成多滑点校验",
            version="1.0.0",
            visibility="public",
            draft_window="post_close",
            confirm_window="pre_close_1450",
            factors=("deducted_ep_ttm", "amount_mean_20d"),
            datasets=("stock_list", "daily_bars", "daily_metrics", "financial_ttm", "realtime_quote"),
            dataset_fields={},
            uses_ai_evidence=False,
            params={"max_positions": 2, "single_weight_pct": 25.0},
            description="synthetic parity test",
            screen_post_close=screen_post_close,
            confirm_before_trade=confirm_before_trade,
            check_exit=check_exit,
            source_path=Path(__file__),
            source_sha256="0" * 64,
            category="other",
        )
        s_reg = StrategyRegistry()
        s_reg.register(spec)

        f1 = FeeConfig(commission_rate_bps=1.0, min_commission_cents=500, stamp_tax_sell_bps=5.0, slippage_bps=10.0)
        f2 = FeeConfig(commission_rate_bps=1.0, min_commission_cents=500, stamp_tax_sell_bps=5.0, slippage_bps=20.0)

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.toml").write_text("", encoding="utf-8")
            settings = load_settings(Path(tmp))
            # Independent single runs
            s_r1 = run_strategy_backtest(
                settings, "syn_multi_fee", start_d, end_d,
                fees=f1, rebalance_every_n_days=5, strategy_registry=s_reg, panel=panel,
                max_daily_amount_participation_pct=2.0, benchmarks=(),
            )
            s_r2 = run_strategy_backtest(
                settings, "syn_multi_fee", start_d, end_d,
                fees=f2, rebalance_every_n_days=5, strategy_registry=s_reg, panel=panel,
                max_daily_amount_participation_pct=2.0, benchmarks=(),
            )
            single_draft_calls = call_counts["draft"]
            single_confirm_calls = call_counts["confirm"]

            # Shared multi-fee run
            call_counts["draft"] = 0
            call_counts["confirm"] = 0
            m_r1, m_r2 = run_strategy_backtest_multi_fees(
                settings, "syn_multi_fee", start_d, end_d,
                fees_list=[f1, f2], rebalance_every_n_days=5, strategy_registry=s_reg, panel=panel,
                max_daily_amount_participation_pct=2.0, benchmarks=(),
            )
            # Screen & confirm called HALF as many times (exactly once per rebalance day, not twice!)
            self.assertEqual(call_counts["draft"] * 2, single_draft_calls)
            self.assertEqual(call_counts["confirm"] * 2, single_confirm_calls)
            # 0-cent bit-exact parity on trades and daily NAV
            self.assertEqual(m_r1.trades, s_r1.trades)
            self.assertEqual(m_r1.nav_series, s_r1.nav_series)
            self.assertEqual(m_r2.trades, s_r2.trades)
            self.assertEqual(m_r2.nav_series, s_r2.nav_series)
            # Participation cap also verified inside strategy_reuse
            self.assertGreaterEqual(m_r1.metrics.participation_shrunk_orders_count, 1)


if __name__ == "__main__":
    unittest.main()
