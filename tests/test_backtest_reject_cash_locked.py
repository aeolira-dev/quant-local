"""验证 INSUFFICIENT_CASH_LOCKED_BY_SELL 拒单拆分（Rust/Python 核 0 分同契约 + strategy_reuse 端到端 + 纯标准库顶层隔离）。"""

from __future__ import annotations

from array import array
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import polars as pl

from backtest.data_feed import HistoryCoverageReport, HistoryPanel
from backtest.engine import run_strategy_backtest
from backtest.metrics import compute_backtest_metrics
from backtest.polars_kernel import BufferedSignalItem, run_buffered_rebalance_kernel
from backtest.rust_bridge import (
    REJECT_CODE_TO_NAME,
    REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL,
    REJECT_REASON_MAP,
    KernelMarketData,
    KernelSignalSpec,
    RebalanceRules,
    is_rust_available,
    run_rebalance_kernel,
    to_micro,
)
from core.config import Settings
from core.market import now_shanghai
from core.models import CandidateItem, ExitAdvice, PlanResult
from factors.registry import FactorRegistry
from ledger.account import FeeConfig
from strategies.registry import StrategyRegistry, StrategySpec


def _build_csr_market(
    dates: list[str],
    symbols: list[str],
    day_bars: list[list[tuple[int, float, float, float, float, float, int]]],
) -> KernelMarketData:
    offsets = array("I", [0])
    b_sym = array("I")
    b_exec = array("q")
    b_high = array("q")
    b_close = array("q")
    b_lu = array("q")
    b_ld = array("q")
    b_susp = bytearray()
    for bars in day_bars:
        for s_i, ex, hi, cl, lu, ld, su in sorted(bars, key=lambda x: x[0]):
            b_sym.append(s_i)
            b_exec.append(to_micro(ex))
            b_high.append(to_micro(hi))
            b_close.append(to_micro(cl))
            b_lu.append(to_micro(lu))
            b_ld.append(to_micro(ld))
            b_susp.append(su)
        offsets.append(len(b_sym))
    return KernelMarketData(
        dates=dates,
        symbols=symbols,
        day_is_trading=bytearray([1] * len(dates)),
        day_bar_offsets=offsets,
        bar_sym_idx=b_sym,
        bar_exec_price_micro=b_exec,
        bar_high_price_micro=b_high,
        bar_close_price_micro=b_close,
        bar_limit_up_micro=b_lu,
        bar_limit_down_micro=b_ld,
        bar_suspended=b_susp,
    )


def _assert_kernel_exact_parity(tc: unittest.TestCase, rust_out, py_out) -> None:
    tc.assertEqual(rust_out.backend, "rust_cdylib")
    tc.assertEqual(py_out.backend, "python")
    tc.assertEqual(len(rust_out.nav_points), len(py_out.nav_points))
    for r_nav, p_nav in zip(rust_out.nav_points, py_out.nav_points):
        tc.assertEqual(r_nav, p_nav)
    tc.assertEqual(len(rust_out.trades), len(py_out.trades))
    for r_tr, p_tr in zip(rust_out.trades, py_out.trades):
        tc.assertEqual(r_tr, p_tr)


class TestRejectCashLockedBySell(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(is_rust_available(), "Rust release cdylib must be built and loadable")
        self.fees = FeeConfig(
            commission_rate_bps=2.5,
            min_commission_cents=500,
            stamp_tax_sell_bps=5.0,
            slippage_bps=10.0,
        )
        self.initial_cash_cents = 10_000_000  # 100,000 CNY

    def test_constants_and_reason_mapping(self) -> None:
        self.assertEqual(
            REJECT_CODE_TO_NAME[REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL],
            "INSUFFICIENT_CASH_LOCKED_BY_SELL",
        )
        self.assertEqual(
            REJECT_REASON_MAP["INSUFFICIENT_CASH_LOCKED_BY_SELL"],
            "资金不足（当日存在跌停/停牌卖单受阻，资金未回笼）",
        )

    def test_buffered_kernel_limit_down_and_next_day_reset(self) -> None:
        dates = ["2025-01-02", "2025-01-03", "2025-01-06"]
        symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]
        # Day 0: buy sym0 at 10.0 (90% weight -> ~90k spent, ~10k cash left)
        # Day 1: sym0 dropped from buffer -> sell blocked by limit-down (price == limit_down == 9.0);
        #        same-day buy sym1 (90% weight) fails -> INSUFFICIENT_CASH_LOCKED_BY_SELL
        # Day 2: sym0 is back inside buffer (no sell attempted on Day 2, carry_pending_sells=False);
        #        buy sym2 (90% weight) fails -> regular INSUFFICIENT_CASH
        market = _build_csr_market(
            dates,
            symbols,
            [
                [
                    (0, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
                [
                    (0, 9.0, 9.0, 9.0, 11.0, 9.0, 0),  # limit-down
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
                [
                    (0, 9.5, 9.6, 9.5, 9.9, 8.1, 0),
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
            ],
        )
        signals = [
            BufferedSignalItem(day_idx=0, sym_idx=0, rank=1, industry="bank", target_weight_pct=90.0),
            # Day 1: buffer_size=2, only sym1 in buffer -> sym0 forced to exit (limit-down), sym1 attempts buy
            BufferedSignalItem(day_idx=1, sym_idx=1, rank=1, industry="tech", target_weight_pct=90.0),
            # Day 2: sym0 kept in buffer (no sell today), sym2 attempts buy with insufficient cash
            BufferedSignalItem(day_idx=2, sym_idx=0, rank=1, industry="bank", target_weight_pct=90.0),
            BufferedSignalItem(day_idx=2, sym_idx=2, rank=2, industry="med", target_weight_pct=90.0),
        ]
        rebal_caps = {0: 2, 1: 2, 2: 2}

        rust_out = run_buffered_rebalance_kernel(
            market,
            signals,
            rebal_caps,
            buffer_size=2,
            max_per_industry=2,
            initial_cash_cents=self.initial_cash_cents,
            fees=self.fees,
            carry_pending_sells=False,
            backend="rust",
        )
        py_out = run_buffered_rebalance_kernel(
            market,
            signals,
            rebal_caps,
            buffer_size=2,
            max_per_industry=2,
            initial_cash_cents=self.initial_cash_cents,
            fees=self.fees,
            carry_pending_sells=False,
            backend="python",
        )
        _assert_kernel_exact_parity(self, rust_out, py_out)

        day1_sells = [t for t in rust_out.trades if t.trading_day == "2025-01-03" and t.side == "sell"]
        day1_buys = [t for t in rust_out.trades if t.trading_day == "2025-01-03" and t.side == "buy"]
        day2_buys = [t for t in rust_out.trades if t.trading_day == "2025-01-06" and t.side == "buy"]

        self.assertEqual(len(day1_sells), 1)
        self.assertEqual(day1_sells[0].reject_code, "LIMIT_DOWN_NO_SELL")
        self.assertEqual(len(day1_buys), 1)
        self.assertEqual(day1_buys[0].reject_code, "INSUFFICIENT_CASH_LOCKED_BY_SELL")
        self.assertEqual(
            day1_buys[0].reject_reason,
            REJECT_REASON_MAP["INSUFFICIENT_CASH_LOCKED_BY_SELL"],
        )

        self.assertEqual(len(day2_buys), 1)
        self.assertEqual(day2_buys[0].reject_code, "INSUFFICIENT_CASH")

        metrics = compute_backtest_metrics(self.initial_cash_cents, rust_out.nav_points, rust_out.trades)
        self.assertEqual(metrics.reject_counts_by_code.get("INSUFFICIENT_CASH_LOCKED_BY_SELL"), 1)
        self.assertEqual(metrics.reject_counts_by_code.get("INSUFFICIENT_CASH"), 1)
        self.assertEqual(metrics.reject_counts_by_code.get("LIMIT_DOWN_NO_SELL"), 1)

    def test_buffered_kernel_suspended_sell_and_carry_pending_retry(self) -> None:
        dates = ["2025-01-02", "2025-01-03", "2025-01-06"]
        symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]
        # Day 0: buy sym0 (90% weight)
        # Day 1: sym0 suspended -> rebalance sell blocked (SUSPENDED_OR_NO_PRICE), buy sym1 -> INSUFFICIENT_CASH_LOCKED_BY_SELL
        # Day 2: carry_pending_sells=True retries sym0 sell, still suspended -> buy sym2 -> INSUFFICIENT_CASH_LOCKED_BY_SELL
        market = _build_csr_market(
            dates,
            symbols,
            [
                [
                    (0, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
                [
                    (0, 10.0, 10.0, 10.0, 11.0, 9.0, 1),  # suspended
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
                [
                    (0, 10.0, 10.0, 10.0, 11.0, 9.0, 1),  # still suspended on pending retry
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
            ],
        )
        signals = [
            BufferedSignalItem(day_idx=0, sym_idx=0, rank=1, industry="bank", target_weight_pct=90.0),
            BufferedSignalItem(day_idx=1, sym_idx=1, rank=1, industry="tech", target_weight_pct=90.0),
            BufferedSignalItem(day_idx=2, sym_idx=2, rank=1, industry="med", target_weight_pct=90.0),
        ]
        rebal_caps = {0: 2, 1: 2, 2: 2}

        rust_out = run_buffered_rebalance_kernel(
            market,
            signals,
            rebal_caps,
            buffer_size=2,
            max_per_industry=2,
            initial_cash_cents=self.initial_cash_cents,
            fees=self.fees,
            carry_pending_sells=True,
            backend="rust",
        )
        py_out = run_buffered_rebalance_kernel(
            market,
            signals,
            rebal_caps,
            buffer_size=2,
            max_per_industry=2,
            initial_cash_cents=self.initial_cash_cents,
            fees=self.fees,
            carry_pending_sells=True,
            backend="python",
        )
        _assert_kernel_exact_parity(self, rust_out, py_out)

        day1_buys = [t for t in rust_out.trades if t.trading_day == "2025-01-03" and t.side == "buy"]
        day2_buys = [t for t in rust_out.trades if t.trading_day == "2025-01-06" and t.side == "buy"]
        self.assertEqual([t.reject_code for t in day1_buys], ["INSUFFICIENT_CASH_LOCKED_BY_SELL"])
        self.assertEqual([t.reject_code for t in day2_buys], ["INSUFFICIENT_CASH_LOCKED_BY_SELL"])

        metrics = compute_backtest_metrics(self.initial_cash_cents, rust_out.nav_points, rust_out.trades)
        self.assertEqual(metrics.reject_counts_by_code.get("INSUFFICIENT_CASH_LOCKED_BY_SELL"), 2)
        self.assertEqual(metrics.reject_counts_by_code.get("SUSPENDED_OR_NO_PRICE"), 2)
        self.assertNotIn("INSUFFICIENT_CASH", metrics.reject_counts_by_code)

    def test_rebalance_kernel_limit_down_suspended_and_reset(self) -> None:
        dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]
        symbols = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
        # Day 0: buy sym0 (90% weight)
        # Day 1: target={sym1} -> sell sym0 blocked by limit-down; buy sym1 -> INSUFFICIENT_CASH_LOCKED_BY_SELL
        # Day 2: target={sym2} -> pending retry sell sym0 blocked by suspension; buy sym2 -> INSUFFICIENT_CASH_LOCKED_BY_SELL
        # Day 3: carry_pending_sells=False run or target includes sym0: test both!
        market = _build_csr_market(
            dates,
            symbols,
            [
                [
                    (0, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (3, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
                [
                    (0, 9.0, 9.0, 9.0, 11.0, 9.0, 0),  # limit-down
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (3, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
                [
                    (0, 9.0, 9.0, 9.0, 9.9, 8.1, 1),  # suspended
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (3, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
                [
                    (0, 9.5, 9.6, 9.5, 9.9, 8.1, 0),  # normal, kept in target (no sell today)
                    (1, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (2, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                    (3, 10.0, 10.2, 10.0, 11.0, 9.0, 0),
                ],
            ],
        )
        signals = [
            KernelSignalSpec(day_idx=0, sym_idx=0, target_weight_pct=90.0),
            KernelSignalSpec(day_idx=1, sym_idx=1, target_weight_pct=90.0),
            KernelSignalSpec(day_idx=2, sym_idx=2, target_weight_pct=90.0),
            KernelSignalSpec(day_idx=3, sym_idx=0, target_weight_pct=90.0),
            KernelSignalSpec(day_idx=3, sym_idx=3, target_weight_pct=90.0),
        ]
        rules = RebalanceRules(
            max_positions=2,
            sell_not_in_target=True,
            carry_pending_sells=False,
        )

        rust_out = run_rebalance_kernel(
            market,
            signals,
            rules,
            initial_cash_cents=self.initial_cash_cents,
            fees=self.fees,
            backend="rust",
        )
        py_out = run_rebalance_kernel(
            market,
            signals,
            rules,
            initial_cash_cents=self.initial_cash_cents,
            fees=self.fees,
            backend="python",
        )
        _assert_kernel_exact_parity(self, rust_out, py_out)

        by_day_buy = {
            t.trading_day: t.reject_code
            for t in rust_out.trades
            if t.side == "buy"
        }
        self.assertEqual(by_day_buy["2025-01-02"], None)
        self.assertEqual(by_day_buy["2025-01-03"], "INSUFFICIENT_CASH_LOCKED_BY_SELL")
        self.assertEqual(by_day_buy["2025-01-06"], "INSUFFICIENT_CASH_LOCKED_BY_SELL")
        self.assertEqual(by_day_buy["2025-01-07"], "INSUFFICIENT_CASH")

        metrics = compute_backtest_metrics(self.initial_cash_cents, rust_out.nav_points, rust_out.trades)
        self.assertEqual(metrics.reject_counts_by_code.get("INSUFFICIENT_CASH_LOCKED_BY_SELL"), 2)
        self.assertEqual(metrics.reject_counts_by_code.get("INSUFFICIENT_CASH"), 1)
        self.assertEqual(metrics.reject_counts_by_code.get("LIMIT_DOWN_NO_SELL"), 1)
        self.assertEqual(metrics.reject_counts_by_code.get("SUSPENDED_OR_NO_PRICE"), 1)

    def test_strategy_backtest_e2e_limit_down_exit_locks_cash(self) -> None:
        # Day 0 (2025-01-02): post_close drafts sym0 (90% weight)
        # Day 1 (2025-01-03): buys sym0 (~90k spent, ~10k cash left); post_close drafts sym1 (90% weight)
        # Day 2 (2025-01-06): check_exit exits sym0 -> blocked by LIMIT_DOWN_NO_SELL;
        #                     buy sym1 -> INSUFFICIENT_CASH_LOCKED_BY_SELL;
        #                     post_close drafts sym2 (90% weight)
        # Day 3 (2025-01-07): carry_pending_sells=False, check_exit does not exit sym0;
        #                     buy sym2 -> regular INSUFFICIENT_CASH
        days = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]
        rows = [
            # 2025-01-02
            {"symbol": "000001.SZ", "trade_date": days[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            {"symbol": "000002.SZ", "trade_date": days[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            {"symbol": "000003.SZ", "trade_date": days[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            # 2025-01-03
            {"symbol": "000001.SZ", "trade_date": days[1], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            {"symbol": "000002.SZ", "trade_date": days[1], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            {"symbol": "000003.SZ", "trade_date": days[1], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            # 2025-01-06: 000001.SZ hits limit_down at open (9.0 == limit_down)
            {"symbol": "000001.SZ", "trade_date": days[2], "open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0, "prev_close": 10.0, "volume": 1e5, "amount": 9e5, "adj_factor": 1.0, "adj_close": 9.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            {"symbol": "000002.SZ", "trade_date": days[2], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            {"symbol": "000003.SZ", "trade_date": days[2], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            # 2025-01-07: normal prices, no exit triggered
            {"symbol": "000001.SZ", "trade_date": days[3], "open": 9.5, "high": 9.6, "low": 9.4, "close": 9.5, "prev_close": 9.0, "volume": 1e6, "amount": 9.5e6, "adj_factor": 1.0, "adj_close": 9.5, "limit_up": 9.9, "limit_down": 8.1, "suspended": False},
            {"symbol": "000002.SZ", "trade_date": days[3], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
            {"symbol": "000003.SZ", "trade_date": days[3], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "prev_close": 10.0, "volume": 1e6, "amount": 1e7, "adj_factor": 1.0, "adj_close": 10.0, "limit_up": 11.0, "limit_down": 9.0, "suspended": False},
        ]
        bars_df = pl.DataFrame(rows)
        events_df = pl.DataFrame(
            schema={
                "symbol": pl.String,
                "ex_date": pl.String,
                "dividend_per_share": pl.Float64,
                "per_share_bonus": pl.Float64,
                "allotment_ratio": pl.Float64,
                "allotment_price": pl.Float64,
                "ref_price": pl.Float64,
            }
        )
        cov = HistoryCoverageReport(
            min_date=days[0],
            max_date=days[-1],
            trading_days_count=len(days),
            total_symbols=3,
            active_symbols_in_window=3,
            has_delisted_stocks=False,
            delisted_symbol_count=0,
            delisted_detection_method="synthetic",
            aux_datasets_available=(),
            aux_datasets_missing=(),
            calendar_source="synthetic",
            stock_names_source="synthetic",
            price_limits_source="synthetic",
        )
        panel = HistoryPanel(
            bars_df=bars_df,
            events_df=events_df,
            aux_tables={},
            stock_metadata={
                "000001.SZ": {"symbol": "000001.SZ", "name": "平安测试"},
                "000002.SZ": {"symbol": "000002.SZ", "name": "万科测试"},
                "000003.SZ": {"symbol": "000003.SZ", "name": "国农测试"},
            },
            trading_days=days,
            all_loaded_days=days,
            coverage=cov,
        )

        def _screen(ctx, params):
            d = ctx.as_of_date
            pick = {days[0]: "000001.SZ", days[1]: "000002.SZ", days[2]: "000003.SZ"}.get(d)
            cands = (
                [
                    CandidateItem(
                        symbol=pick,
                        name=pick,
                        action="consider",
                        score=1.0,
                        checks=[],
                        target_weight_pct=90.0,
                        summary="synthetic pick",
                    )
                ]
                if pick
                else []
            )
            return PlanResult(
                strategy_id="syn_locked_cash",
                strategy_name="Synthetic Locked Cash",
                strategy_version="1.0.0",
                strategy_sha256=None,
                stage="draft",
                as_of_date=d,
                generated_at=now_shanghai(),
                params=dict(params),
                universe_count=3,
                candidates=cands,
                rejected_summary=[],
                data_sources={},
            )

        def _check_exit(ctx, positions, params):
            out = []
            if ctx.as_of_date == days[2]:
                for pos in positions:
                    if pos.symbol == "000001.SZ":
                        out.append(
                            ExitAdvice(
                                symbol=pos.symbol,
                                name=pos.name,
                                action="exit",
                                reason="测试跌停触发止损",
                                current_price=9.0,
                                return_pct=-10.0,
                                checks=[],
                                as_of=now_shanghai(),
                                source="synthetic",
                            )
                        )
            return out

        spec = StrategySpec(
            id="syn_locked_cash",
            name="Synthetic Locked Cash",
            version="1.0.0",
            visibility="public",
            description="Test strategy for INSUFFICIENT_CASH_LOCKED_BY_SELL",
            draft_window="post_close",
            confirm_window="pre_open",
            datasets=("daily_bars",),
            dataset_fields={},
            factors=(),
            uses_ai_evidence=False,
            params={"max_positions": 2, "single_weight_pct": 90.0},
            screen_post_close=_screen,
            confirm_before_trade=None,
            check_exit=_check_exit,
        )
        s_reg = StrategyRegistry()
        s_reg.register(spec)
        f_reg = FactorRegistry()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
                (root / sub).mkdir(parents=True, exist_ok=True)
            settings = Settings(root=root, config={}, _credentials={})

            res = run_strategy_backtest(
                settings,
                "syn_locked_cash",
                days[0],
                days[-1],
                initial_cash_cents=self.initial_cash_cents,
                fees=self.fees,
                execution_price_mode="open",
                strategy_registry=s_reg,
                factor_registry=f_reg,
                panel=panel,
                benchmarks=(),
                carry_pending_sells=False,
            )

        day2_sell = [t for t in res.trades if t.trading_day == days[2] and t.side == "sell"]
        day2_buy = [t for t in res.trades if t.trading_day == days[2] and t.side == "buy"]
        day3_buy = [t for t in res.trades if t.trading_day == days[3] and t.side == "buy"]

        self.assertEqual(len(day2_sell), 1)
        self.assertEqual(day2_sell[0].reject_code, "LIMIT_DOWN_NO_SELL")
        self.assertEqual(len(day2_buy), 1)
        self.assertEqual(day2_buy[0].reject_code, "INSUFFICIENT_CASH_LOCKED_BY_SELL")
        self.assertEqual(
            day2_buy[0].reject_reason,
            REJECT_REASON_MAP["INSUFFICIENT_CASH_LOCKED_BY_SELL"],
        )
        self.assertEqual(len(day3_buy), 1)
        self.assertEqual(day3_buy[0].reject_code, "INSUFFICIENT_CASH")

        self.assertEqual(res.metrics.reject_counts_by_code.get("INSUFFICIENT_CASH_LOCKED_BY_SELL"), 1)
        self.assertEqual(res.metrics.reject_counts_by_code.get("INSUFFICIENT_CASH"), 1)
        self.assertEqual(res.metrics.reject_counts_by_code.get("LIMIT_DOWN_NO_SELL"), 1)

    def test_zero_top_level_polars_pandas_imports(self) -> None:
        code = (
            "import sys; "
            "import backtest.rust_bridge, backtest.polars_kernel, backtest.engine; "
            "bad = [m for m in ('polars', 'pandas') if m in sys.modules]; "
            "assert not bad, f'unexpected top-level imports: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
