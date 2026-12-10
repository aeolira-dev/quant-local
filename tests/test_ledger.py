"""不可变档案、防重声明、原名单观察复盘与整数分前向模拟账本单元测试。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from core.config import Settings
from core.market import SHANGHAI
from core.models import (
    CandidateItem,
    CheckEvidence,
    DataResult,
    PlanResult,
    PositionInput,
)
from ledger import (
    AccountSnapshot,
    BuyIntent,
    ExitIntent,
    FeeConfig,
    LedgerError,
    MarketQuote,
    OBSERVATION_DISCLAIMER,
    OrderRequest,
    account_positions_as_inputs,
    acquire_claim,
    apply_order,
    apply_sim_run,
    archive_plan,
    compute_target_buy_shares,
    ensure_account,
    get_claim,
    get_observations,
    has_applied_run,
    init_account,
    list_accounts,
    list_runs,
    load_account,
    load_account_events,
    load_nav_history,
    load_run,
    mark_claim_completed,
    mark_claim_failed,
    mark_to_market,
    replay_account,
    review_run_observations,
    submit_order,
)


def _make_settings(root: Path) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return Settings(root=root, config={}, _credentials={})


def _make_plan(
    *,
    strategy_id: str = "demo_momentum_liquid",
    version: str = "1.0.0",
    stage: str = "draft",
    as_of_date: str = "2026-11-25",
    candidates: list[CandidateItem] | None = None,
) -> PlanResult:
    chk = CheckEvidence(
        name="动量",
        status="passed",
        actual=10.0,
        threshold="[5, 35]",
        unit="%",
        reason="通过",
    )
    default_cands = [
        CandidateItem(
            symbol="600000.SH",
            name="浦发银行",
            action="consider",
            score=10.0,
            summary="候选1",
            checks=(chk,),
            max_entry_price=10.30,
            target_weight_pct=20.0,
            reference_price=10.0,
        ),
        CandidateItem(
            symbol="000001.SZ",
            name="平安银行",
            action="consider",
            score=8.0,
            summary="候选2",
            checks=(chk,),
            max_entry_price=12.00,
            target_weight_pct=20.0,
            reference_price=12.0,
        ),
    ]
    return PlanResult(
        strategy_id=strategy_id,
        strategy_name="示例策略",
        strategy_version=version,
        strategy_sha256="deadbeef" * 8,
        stage=stage,
        as_of_date=as_of_date,
        generated_at=datetime(2026, 11, 25, 16, 30, tzinfo=SHANGHAI),
        params={"max_positions": 5},
        universe_count=100,
        candidates=candidates if candidates is not None else default_cands,
        rejected_summary=[],
        data_sources={"daily_bars": "local_history"},
    )


class StoreAndClaimTests(unittest.TestCase):
    def test_immutable_archive_and_retrospective_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            plan = _make_plan()

            arch1 = archive_plan(settings, plan, run_id="run_fixed_001")
            plan_file = settings.path("runs") / "run_fixed_001" / "plan.json"
            raw_before = plan_file.read_bytes()

            with self.assertRaises(LedgerError):
                archive_plan(settings, plan, run_id="run_fixed_001")
            self.assertEqual(plan_file.read_bytes(), raw_before)

            arch2 = archive_plan(
                settings,
                plan,
                retrospective=True,
                source_run_id=arch1.run_id,
            )
            self.assertNotEqual(arch1.run_id, arch2.run_id)
            self.assertTrue(arch2.retrospective)
            self.assertEqual(arch2.source_run_id, arch1.run_id)

            loaded = load_run(settings, arch1.run_id)
            self.assertEqual(loaded.plan.strategy_id, "demo_momentum_liquid")
            runs = list_runs(settings, strategy_id="demo_momentum_liquid", stage="draft")
            self.assertEqual(len(runs), 2)

    def test_atomic_claims_retained_across_failures_and_over_8_days(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            old_dt = datetime(2026, 11, 10, 16, 0, tzinfo=SHANGHAI)
            self.assertTrue(
                acquire_claim(
                    settings,
                    "demo_momentum_liquid",
                    "1.0.0",
                    "2026-11-10",
                    "draft",
                    old_dt,
                    now=old_dt,
                )
            )
            mark_claim_failed(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                "2026-11-10",
                "draft",
                "network timeout",
                now=old_dt,
            )
            # Duplicate claim on same failed day still returns False
            self.assertFalse(
                acquire_claim(
                    settings,
                    "demo_momentum_liquid",
                    "1.0.0",
                    "2026-11-10",
                    "draft",
                    old_dt,
                    now=old_dt,
                )
            )

            # 15 days later, acquiring a new claim MUST NOT purge old claims
            new_dt = old_dt + timedelta(days=15)
            self.assertTrue(
                acquire_claim(
                    settings,
                    "demo_momentum_liquid",
                    "1.0.0",
                    "2026-11-25",
                    "draft",
                    new_dt,
                    now=new_dt,
                )
            )
            mark_claim_completed(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                "2026-11-25",
                "draft",
                "run_20261125",
                now=new_dt,
            )

            old_claim = get_claim(settings, "demo_momentum_liquid", "1.0.0", "2026-11-10", "draft")
            new_claim = get_claim(settings, "demo_momentum_liquid", "1.0.0", "2026-11-25", "draft")
            self.assertIsNotNone(old_claim)
            assert old_claim is not None
            self.assertEqual(old_claim.status, "failed")
            self.assertEqual(old_claim.error_message, "network timeout")
            assert new_claim is not None
            self.assertEqual(new_claim.status, "completed")
            self.assertEqual(new_claim.run_id, "run_20261125")


class ObservationReviewTests(unittest.TestCase):
    def test_t_plus_n_observations_with_adj_trigger_suspension_pending_and_revisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            plan = _make_plan(as_of_date="2026-11-20")
            archived = archive_plan(settings, plan, run_id="run_obs_1")
            plan_file = settings.path("runs") / "run_obs_1" / "plan.json"
            frozen_bytes = plan_file.read_bytes()

            def fake_fetcher(dataset, _s, **kwargs):
                if dataset == "trade_calendar":
                    return DataResult(
                        dataset="trade_calendar",
                        source="fuyao",
                        endpoint="/cal",
                        requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                        records=[
                            {"trade_date": "2026-11-20"},
                            {"trade_date": "2026-11-23"},  # T+1
                            {"trade_date": "2026-11-24"},  # T+2
                            {"trade_date": "2026-11-25"},  # T+3
                        ],
                    )
                return DataResult(
                    dataset="daily_bars",
                    source="local_history",
                    endpoint="/bars",
                    requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                    records=[
                        # 600000.SH: ex-dividend on T+1 (adj 1.0 -> 1.25, price 10 -> 8.8 => +10% return), low 8.7 triggers max_entry 10.30
                        {"symbol": "600000.SH", "trade_date": "2026-11-20", "open": 10.0, "low": 9.9, "close": 10.0, "adj_factor": 1.0},
                        {"symbol": "600000.SH", "trade_date": "2026-11-23", "open": 8.9, "low": 8.7, "close": 8.8, "adj_factor": 1.25},
                        # T+3 suspended (no bar on 2026-11-25)
                        # 000001.SZ: T+1 gapped above max_entry_price 12.00 (open=12.5, low=12.3 => not triggered)
                        {"symbol": "000001.SZ", "trade_date": "2026-11-20", "open": 12.0, "low": 11.9, "close": 12.0, "adj_factor": 1.0},
                        {"symbol": "000001.SZ", "trade_date": "2026-11-23", "open": 12.5, "low": 12.3, "close": 12.6, "adj_factor": 1.0},
                        {"symbol": "000001.SZ", "trade_date": "2026-11-25", "open": 12.6, "low": 12.4, "close": 13.2, "adj_factor": 1.0},
                    ],
                )

            rev1 = review_run_observations(settings, archived.run_id, "2026-11-25", fetcher=fake_fetcher)
            self.assertEqual(rev1.revision, 1)
            self.assertEqual(rev1.disclaimer, OBSERVATION_DISCLAIMER)
            self.assertEqual(plan_file.read_bytes(), frozen_bytes)
            self.assertEqual(list_accounts(settings), [])

            by_key = {(r.symbol, r.horizon): r for r in rev1.records}
            self.assertEqual(by_key[("600000.SH", 1)].status, "observed")
            self.assertAlmostEqual(by_key[("600000.SH", 1)].return_pct, 10.0, places=4)
            self.assertTrue(by_key[("600000.SH", 1)].entry_triggered)
            self.assertEqual(by_key[("600000.SH", 3)].status, "missing")
            self.assertEqual(by_key[("600000.SH", 5)].status, "pending")

            self.assertFalse(by_key[("000001.SZ", 1)].entry_triggered)
            self.assertEqual(by_key[("000001.SZ", 3)].status, "observed")
            self.assertAlmostEqual(by_key[("000001.SZ", 3)].return_pct, 10.0, places=4)

            self.assertEqual(rev1.summary_by_horizon[1]["observed_count"], 2)
            self.assertEqual(rev1.summary_by_horizon[1]["triggered_count"], 1)
            self.assertEqual(rev1.summary_by_horizon[5]["pending_count"], 2)

            rev2 = review_run_observations(settings, archived.run_id, "2026-11-25", fetcher=fake_fetcher)
            self.assertEqual(rev2.revision, 2)
            self.assertEqual(len(get_observations(settings, archived.run_id, latest_only=True)), 6)
            self.assertEqual(len(get_observations(settings, archived.run_id, latest_only=False)), 12)


class ForwardAccountTests(unittest.TestCase):
    def test_hand_calculated_fees_risk_guards_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            state0 = init_account(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                initial_cash_cents=100_000_000,  # 1,000,000.00 RMB
                trading_day="2026-11-24",
            )
            with self.assertRaises(LedgerError):
                init_account(settings, "demo_momentum_liquid", "1.0.0")

            # 1) Reject invalid lot size (150 shares), limit-up, above max_price, suspended, insufficient cash
            for bad_order, quote, expected_code in [
                (OrderRequest("600000.SH", "buy", 150, "2026-11-25"), MarketQuote(10.0), "INVALID_LOT_SIZE"),
                (OrderRequest("600000.SH", "buy", 100, "2026-11-25"), MarketQuote(11.0, limit_up=11.0), "LIMIT_UP_NO_BUY"),
                (OrderRequest("600000.SH", "buy", 100, "2026-11-25", max_price=10.5), MarketQuote(10.6), "ABOVE_MAX_PRICE"),
                (OrderRequest("600000.SH", "buy", 100, "2026-11-25"), MarketQuote(10.0, suspended=True), "SUSPENDED_OR_NO_PRICE"),
                (OrderRequest("600000.SH", "buy", 100, "2026-11-25"), MarketQuote(10.0, volume=0), "SUSPENDED_OR_NO_PRICE"),
                (OrderRequest("600000.SH", "buy", 200_000, "2026-11-25"), MarketQuote(10.0), "INSUFFICIENT_CASH"),
            ]:
                with self.subTest(expected_code=expected_code):
                    _, ev = submit_order(settings, "demo_momentum_liquid", "1.0.0", bad_order, quote)
                    self.assertEqual(ev.event_type, "order_rejected")
                    self.assertEqual(ev.reject_code, expected_code)

            # 2) Small buy triggering min 5 RMB commission:
            # 100 shares @ 10.00, slippage=0.1% -> eff=10.01 -> gross=100,100 cents, slippage=100, comm=500 -> total=100,600 cents
            s_buy1, ev_buy1 = submit_order(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                OrderRequest("600000.SH", "buy", 100, "2026-11-25", run_id="r1"),
                MarketQuote(10.0),
            )
            self.assertEqual(ev_buy1.event_type, "order_filled")
            self.assertEqual(ev_buy1.gross_cents, 100_100)
            self.assertEqual(ev_buy1.slippage_cents, 100)
            self.assertEqual(ev_buy1.commission_cents, 500)
            self.assertEqual(ev_buy1.net_cash_delta_cents, -100_600)
            self.assertEqual(s_buy1.positions["600000.SH"].sellable_shares, 0)
            self.assertEqual(s_buy1.positions["600000.SH"].locked_today_shares, 100)

            # 3) Same-day sell blocked by T+1
            _, ev_t1 = submit_order(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                OrderRequest("600000.SH", "sell", 100, "2026-11-25"),
                MarketQuote(10.2),
            )
            self.assertEqual(ev_t1.reject_code, "T1_LOCKED")

            # 4) Next day large buy (10,000 shares @ 10.00 -> gross=10,010,000, comm=1,001 > 500)
            s_buy2, ev_buy2 = submit_order(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                OrderRequest("000001.SZ", "buy", 10_000, "2026-11-26"),
                MarketQuote(10.0),
            )
            self.assertEqual(ev_buy2.gross_cents, 10_010_000)
            self.assertEqual(ev_buy2.commission_cents, 1_001)
            self.assertEqual(ev_buy2.net_cash_delta_cents, -10_011_001)
            # 600000.SH unlocked on 2026-11-26!
            self.assertEqual(s_buy2.positions["600000.SH"].sellable_shares, 100)

            # 5) Limit-down sell blocked
            _, ev_ld = submit_order(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                OrderRequest("600000.SH", "sell", 100, "2026-11-26"),
                MarketQuote(9.0, limit_down=9.0),
            )
            self.assertEqual(ev_ld.reject_code, "LIMIT_DOWN_NO_SELL")

            # 6) Next-day normal sell of 600000.SH (100 shares @ 11.00):
            # eff=11.00 * 0.999 = 10.989 -> gross=109,890, slip=110, comm=500, tax=55 -> net=109,335
            # realized_pnl = 109,335 - 100,600 = +8,735 cents
            s_sell, ev_sell = submit_order(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                OrderRequest("600000.SH", "sell", 100, "2026-11-26"),
                MarketQuote(11.0, limit_down=9.9),
            )
            self.assertEqual(ev_sell.gross_cents, 109_890)
            self.assertEqual(ev_sell.slippage_cents, 110)
            self.assertEqual(ev_sell.commission_cents, 500)
            self.assertEqual(ev_sell.stamp_tax_cents, 55)
            self.assertEqual(ev_sell.net_cash_delta_cents, 109_335)
            self.assertEqual(ev_sell.realized_pnl_delta_cents, 8_735)
            self.assertNotIn("600000.SH", s_sell.positions)

            # 7) Next day mark_to_market unlocks 000001.SZ & handles missing price without zeroing
            snap = mark_to_market(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                "2026-11-27",
                {"000001.SZ": None},
            )
            self.assertEqual(snap.missing_price_symbols, ("000001.SZ",))
            self.assertEqual(snap.market_value_cents, 10_011_001)
            self.assertEqual(snap.equity_cents, snap.initial_cash_cents + snap.realized_pnl_cents + snap.unrealized_pnl_cents)

            loaded = load_account(settings, "demo_momentum_liquid", "1.0.0")
            replayed = replay_account(settings, "demo_momentum_liquid", "1.0.0")
            self.assertEqual(loaded, replayed)
            self.assertEqual(loaded.positions["000001.SZ"].sellable_shares, 10_000)

            nav_list = load_nav_history(settings, "demo_momentum_liquid", "1.0.0")
            self.assertEqual(len(nav_list), 1)
            self.assertEqual(nav_list[0], snap)
            self.assertEqual(AccountSnapshot.from_dict(snap.to_dict()), snap)

            events_list = load_account_events(settings, "demo_momentum_liquid", "1.0.0")
            self.assertGreaterEqual(len(events_list), 10)
            self.assertEqual(events_list[0].event_type, "init")
            self.assertEqual(events_list[-1].event_type, "day_rollover")

            with self.assertRaises(LedgerError):
                load_nav_history(settings, "missing_strategy", "1.0.0")
            with self.assertRaises(LedgerError):
                load_account_events(settings, "missing_strategy", "1.0.0")

            pos_inputs = account_positions_as_inputs(loaded)
            self.assertEqual(len(pos_inputs), 1)
            self.assertIsInstance(pos_inputs[0], PositionInput)
            self.assertEqual(pos_inputs[0].symbol, "000001.SZ")

            # Version isolation (v1.1.0 is completely separate from v1.0.0)
            v11 = init_account(settings, "demo_momentum_liquid", "1.1.0", initial_cash_cents=50_000_000)
            self.assertEqual(v11.positions, {})
            self.assertEqual(len(list_accounts(settings)), 2)

            # Custom fee config pure apply_order check
            s_custom, ev_custom = apply_order(
                state0,
                OrderRequest("600000.SH", "buy", 100, "2026-11-25"),
                MarketQuote(10.0),
            )
            self.assertEqual(s_custom.cash_cents, 100_000_000 - 100_600)
            self.assertEqual(FeeConfig.from_dict(state0.fees.to_dict()), state0.fees)

    def test_account_defaults_and_sim_run_dedup_guards_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
                (root / sub).mkdir(parents=True, exist_ok=True)
            settings = Settings(
                root=root,
                config={
                    "account": {
                        "initial_cash_cents": 20_000_000,  # 200,000 RMB
                        "commission_rate_bps": 2.0,
                        "min_commission_cents": 500,
                        "stamp_tax_sell_bps": 5.0,
                        "slippage_bps": 10.0,
                    }
                },
                _credentials={},
            )

            # ensure_account uses [account] defaults; second call preserves existing account without overwriting
            st, created = ensure_account(settings, "demo_momentum_liquid", "1.0.0", trading_day="2026-11-25")
            self.assertTrue(created)
            self.assertEqual(st.initial_cash_cents, 20_000_000)
            self.assertEqual(st.fees.commission_rate_bps, 2.0)

            st_again, created2 = ensure_account(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                initial_cash_cents=99_999_900,
            )
            self.assertFalse(created2)
            self.assertEqual(st_again.initial_cash_cents, 20_000_000)

            # Lot sizing helper
            self.assertEqual(compute_target_buy_shares(100_000_000, 20.0, 11.05), 18_000)
            self.assertEqual(compute_target_buy_shares(10_000_000, 10.0, 150.0), 0)

            # Day 1 batch: buy 1 normal, 1 limit-up rejected, 1 above max_price rejected, 1 suspended rejected
            out1 = apply_sim_run(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                run_id="confirm_day1",
                trading_day="2026-11-25",
                exit_intents=[],
                buy_intents=[
                    BuyIntent("600000.SH", target_weight_pct=20.0, max_price=10.50),
                    BuyIntent("000001.SZ", target_weight_pct=20.0, max_price=12.00),
                    BuyIntent("300750.SZ", target_weight_pct=20.0, max_price=10.20),
                    BuyIntent("600002.SH", target_weight_pct=20.0, max_price=15.00),
                ],
                quotes_by_symbol={
                    "600000.SH": MarketQuote(10.0, limit_up=11.0, limit_down=9.0),
                    "000001.SZ": MarketQuote(11.0, limit_up=11.0, limit_down=9.0),  # limit-up
                    "300750.SZ": MarketQuote(10.5, limit_up=12.0, limit_down=8.0),  # above max_price
                    "600002.SH": MarketQuote(None, suspended=True),                 # suspended
                },
            )
            self.assertFalse(out1.already_applied)
            self.assertTrue(has_applied_run(settings, "demo_momentum_liquid", "1.0.0", "confirm_day1"))
            ev_by_sym = {ev.symbol: ev for ev in out1.events}
            self.assertEqual(ev_by_sym["600000.SH"].event_type, "order_filled")
            self.assertEqual(ev_by_sym["600000.SH"].filled_shares, 4000)
            self.assertEqual(ev_by_sym["000001.SZ"].reject_code, "LIMIT_UP_NO_BUY")
            self.assertEqual(ev_by_sym["300750.SZ"].reject_code, "ABOVE_MAX_PRICE")
            self.assertEqual(ev_by_sym["600002.SH"].reject_code, "SUSPENDED_OR_NO_PRICE")

            # Duplicate same run_id is blocked without adding events
            events_before = len(load_account_events(settings, "demo_momentum_liquid", "1.0.0"))
            out1_dup = apply_sim_run(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                run_id="confirm_day1",
                trading_day="2026-11-25",
                exit_intents=[],
                buy_intents=[BuyIntent("600000.SH", target_weight_pct=20.0)],
                quotes_by_symbol={"600000.SH": MarketQuote(10.0)},
            )
            self.assertTrue(out1_dup.already_applied)
            self.assertTrue(out1_dup.skipped)
            self.assertEqual(len(load_account_events(settings, "demo_momentum_liquid", "1.0.0")), events_before)

            # Same-day exit blocked by T+1 & duplicate buy of held symbol skipped -> writes sim_run_applied marker
            out_t0 = apply_sim_run(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                run_id="confirm_day1_pm",
                trading_day="2026-11-25",
                exit_intents=[ExitIntent("600000.SH", reason="止损")],
                buy_intents=[BuyIntent("600000.SH", target_weight_pct=20.0)],
                quotes_by_symbol={"600000.SH": MarketQuote(9.2, limit_up=11.0, limit_down=9.0)},
            )
            self.assertEqual(len(out_t0.skipped_exits), 1)
            self.assertIn("T+1", out_t0.skipped_exits[0]["reason"])
            self.assertEqual(len(out_t0.skipped_buys), 1)
            self.assertEqual(out_t0.events[0].event_type, "sim_run_applied")
            self.assertTrue(has_applied_run(settings, "demo_momentum_liquid", "1.0.0", "confirm_day1_pm"))

            # Next day exit unlocks T+1 and sells before buying new symbol; insufficient cash also rejected cleanly
            out2 = apply_sim_run(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                run_id="confirm_day2",
                trading_day="2026-11-26",
                exit_intents=[ExitIntent("600000.SH", reason="止盈")],
                buy_intents=[
                    BuyIntent("000001.SZ", target_weight_pct=50.0, max_price=12.0),
                    BuyIntent("300750.SZ", target_weight_pct=80.0, max_price=12.0),
                ],
                quotes_by_symbol={
                    "600000.SH": MarketQuote(11.6, limit_up=12.0, limit_down=9.0),
                    "000001.SZ": MarketQuote(10.0, limit_up=11.0, limit_down=9.0),
                    "300750.SZ": MarketQuote(10.0, limit_up=11.0, limit_down=9.0),
                },
            )
            self.assertEqual([ev.side for ev in out2.events], ["sell", "buy", "buy"])
            self.assertEqual(out2.events[0].event_type, "order_filled")
            self.assertEqual(out2.events[1].event_type, "order_filled")
            self.assertEqual(out2.events[2].event_type, "order_rejected")
            self.assertEqual(out2.events[2].reject_code, "INSUFFICIENT_CASH")
            self.assertNotIn("600000.SH", out2.state.positions)
            self.assertIn("000001.SZ", out2.state.positions)
            self.assertEqual(load_account(settings, "demo_momentum_liquid", "1.0.0"), replay_account(settings, "demo_momentum_liquid", "1.0.0"))

    def test_star_board_200_share_lot_size_rules(self) -> None:
        from ledger.account import is_star_board_symbol, min_buy_shares

        self.assertTrue(is_star_board_symbol("688981.SH"))
        self.assertTrue(is_star_board_symbol("689009.SH"))
        self.assertFalse(is_star_board_symbol("300750.SZ"))
        self.assertFalse(is_star_board_symbol("600000.SH"))
        self.assertEqual(min_buy_shares("688981.SH"), 200)
        self.assertEqual(min_buy_shares("600000.SH"), 100)

        # Target buy shares: STAR board >= 200 with 1-share increments, < 200 -> 0
        # 100,000 yuan * 10% = 10,000 yuan @ 45.00 -> floor(10000/45) = 222 shares
        self.assertEqual(compute_target_buy_shares(10_000_000, 10.0, 45.0, symbol="688981.SH"), 222)
        # 10,000 yuan @ 60.00 -> 166 < 200 -> 0
        self.assertEqual(compute_target_buy_shares(10_000_000, 10.0, 60.0, symbol="688981.SH"), 0)
        # Mainboard still rounds down to 100-share lots
        self.assertEqual(compute_target_buy_shares(10_000_000, 10.0, 45.0, symbol="600000.SH"), 200)

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            init_account(settings, "star_test", "1.0.0", initial_cash_cents=100_000_000, trading_day="2026-11-24")

            # Buy 100 or 199 shares of STAR board -> rejected INVALID_LOT_SIZE
            for bad_sh in (100, 199):
                _, ev_bad = submit_order(
                    settings, "star_test", "1.0.0",
                    OrderRequest("688981.SH", "buy", bad_sh, "2026-11-25"),
                    MarketQuote(50.0, limit_up=60.0, limit_down=40.0),
                )
                self.assertEqual(ev_bad.event_type, "order_rejected")
                self.assertEqual(ev_bad.reject_code, "INVALID_LOT_SIZE")

            # Buy 253 shares (non-multiple of 100, >= 200) -> accepted
            st1, ev_ok = submit_order(
                settings, "star_test", "1.0.0",
                OrderRequest("688981.SH", "buy", 253, "2026-11-25"),
                MarketQuote(50.0, limit_up=60.0, limit_down=40.0),
            )
            self.assertEqual(ev_ok.event_type, "order_filled")
            self.assertEqual(ev_ok.filled_shares, 253)
            self.assertEqual(st1.positions["688981.SH"].total_shares, 253)

            # Next day: partial sell 150 (< 200) rejected; partial sell 201 (>= 200) accepted; remaining 52 full sell accepted
            _, ev_ps_bad = submit_order(
                settings, "star_test", "1.0.0",
                OrderRequest("688981.SH", "sell", 150, "2026-11-26"),
                MarketQuote(52.0, limit_up=60.0, limit_down=40.0),
            )
            self.assertEqual(ev_ps_bad.event_type, "order_rejected")
            self.assertEqual(ev_ps_bad.reject_code, "INVALID_LOT_SIZE")

            st2, ev_ps_ok = submit_order(
                settings, "star_test", "1.0.0",
                OrderRequest("688981.SH", "sell", 201, "2026-11-26"),
                MarketQuote(52.0, limit_up=60.0, limit_down=40.0),
            )
            self.assertEqual(ev_ps_ok.event_type, "order_filled")
            self.assertEqual(st2.positions["688981.SH"].total_shares, 52)

            st3, ev_full = submit_order(
                settings, "star_test", "1.0.0",
                OrderRequest("688981.SH", "sell", 52, "2026-11-26"),
                MarketQuote(52.0, limit_up=60.0, limit_down=40.0),
            )
            self.assertEqual(ev_full.event_type, "order_filled")
            self.assertNotIn("688981.SH", st3.positions)


class LedgerIsolationTests(unittest.TestCase):
    def test_get_all_latest_observations_matches_per_run_queries(self) -> None:
        from ledger import ObservationRecord, get_all_latest_observations, get_observations, save_observations

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            self.assertEqual(get_all_latest_observations(settings), {})
            now_dt = datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)
            for rid, sid in (("run_batch_a", "strat_a"), ("run_batch_b", "strat_b")):
                archive_plan(
                    settings,
                    PlanResult(
                        strategy_id=sid,
                        strategy_name=sid,
                        strategy_version="1.0.0",
                        strategy_sha256=None,
                        stage="draft",
                        as_of_date="2026-11-25",
                        generated_at=now_dt,
                        params={},
                        universe_count=1,
                        candidates=[],
                        rejected_summary=[],
                        data_sources={},
                    ),
                    run_id=rid,
                    now=now_dt,
                )
            save_observations(
                settings,
                "run_batch_a",
                [
                    ObservationRecord("run_batch_a", "600000.SH", 1, 1, "2026-11-26", "observed", 10.0, 10.2, 2.0, True, "hit", None, "mock", now_dt),
                ],
            )
            save_observations(
                settings,
                "run_batch_a",
                [
                    ObservationRecord("run_batch_a", "600000.SH", 1, 2, "2026-11-26", "observed", 10.0, 10.5, 5.0, True, "rev2", None, "mock", now_dt),
                ],
            )
            save_observations(
                settings,
                "run_batch_b",
                [
                    ObservationRecord("run_batch_b", "000001.SZ", 3, 1, "2026-11-30", "pending", 12.0, None, None, None, None, "wait", None, now_dt),
                ],
            )

            all_map = get_all_latest_observations(settings)
            self.assertEqual(set(all_map.keys()), {"run_batch_a", "run_batch_b"})
            self.assertEqual(all_map["run_batch_a"], get_observations(settings, "run_batch_a", latest_only=True))
            self.assertEqual(all_map["run_batch_b"], get_observations(settings, "run_batch_b", latest_only=True))
            self.assertEqual(all_map["run_batch_a"][0].revision, 2)

            filtered = get_all_latest_observations(settings, run_ids=["run_batch_b", "run_missing"])
            self.assertEqual(set(filtered.keys()), {"run_batch_b"})
            self.assertEqual(filtered["run_batch_b"], all_map["run_batch_b"])

    def test_ledger_does_not_import_polars_strategies_or_factors(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, ledger; "
                    "assert 'polars' not in sys.modules; "
                    "assert 'strategies' not in sys.modules; "
                    "assert 'factors' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
