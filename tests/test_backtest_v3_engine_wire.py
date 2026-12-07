"""backtest v3 引擎接线（顺延卖出、1:1 换码迁仓、财务重述冷静期、低内存面板路径与 CLI/MCP）单元测试。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time as time_mod
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import polars as pl

from backtest import (
    BacktestResult,
    get_backtest_job,
    load_history_panel,
    run_buffered_panel_backtest,
    run_fast_strategy_backtest,
    run_panel_backtest,
    run_strategy_backtest,
    start_backtest_job,
)
import backtest.engine as bt_engine
import backtest.polars_kernel as bt_pk
import backtest.rust_bridge as bt_rb
from core.config import SOURCE_ROOT, Settings, load_settings
from core.market import SHANGHAI
from core.models import CandidateItem, ExitAdvice, PlanResult
from entry.cli import main as cli_main
from entry.mcp_server import QuantMCPServer
from entry.workspace import init_workspace
from ledger.account import AccountState, PositionState
from strategies.registry import StrategyRegistry, validate_strategy


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _weekdays(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _write_history(
    ws: Path,
    daily_rows: list[dict],
    *,
    adj_rows: list[dict] | None = None,
    names: dict[str, str] | None = None,
    price_limits_rows: list[dict] | None = None,
    with_aux_minimal: bool = False,
    days: list[date] | None = None,
) -> Settings:
    init_workspace(ws)
    settings = load_settings(ws)
    hist_dir = ws / "data" / "history"
    daily_dir = hist_dir / "daily_k"
    daily_dir.mkdir(parents=True, exist_ok=True)

    by_year: dict[int, list[dict]] = {}
    for row in daily_rows:
        yr = datetime.fromtimestamp(row["date_ms"] / 1000.0, tz=SHANGHAI).year
        by_year.setdefault(yr, []).append(row)
    for yr, rows in by_year.items():
        pl.DataFrame(rows).sort(["thscode", "date_ms"]).write_parquet(daily_dir / f"year={yr}.parquet")

    adj_schema = {
        "thscode": pl.String,
        "ex_date_ms": pl.Int64,
        "dividend_per_share": pl.Float64,
        "per_share_bonus": pl.Float64,
        "allotment_ratio": pl.Float64,
        "allotment_price": pl.Float64,
    }
    pl.DataFrame(adj_rows or [], schema=adj_schema).write_parquet(hist_dir / "adjustment_events.parquet")

    if names:
        lg_dir = ws / "data" / "last_good"
        lg_dir.mkdir(parents=True, exist_ok=True)
        (lg_dir / "market_snapshot.json").write_text(
            json.dumps(
                {"records": [{"symbol": s, "name": n} for s, n in names.items()]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    if price_limits_rows:
        pl_dir = hist_dir / "aux" / "price_limits"
        pl_dir.mkdir(parents=True, exist_ok=True)
        by_yr_pl: dict[int, list[dict]] = {}
        for row in price_limits_rows:
            yr = int(str(row["trade_date"])[:4])
            by_yr_pl.setdefault(yr, []).append(row)
        for yr, rows in by_yr_pl.items():
            pl.DataFrame(rows).write_parquet(pl_dir / f"year={yr}.parquet")

    if with_aux_minimal and days:
        aux_root = hist_dir / "aux"
        aux_root.mkdir(parents=True, exist_ok=True)
        syms = sorted(names.keys()) if names else sorted({r["thscode"] for r in daily_rows})
        pl.DataFrame(
            [
                {
                    "symbol": s,
                    "name": (names or {}).get(s, s),
                    "industry": "电子" if i % 2 == 0 else "银行",
                    "list_date": "2015-01-01",
                    "delist_date": None,
                    "list_status": "L",
                }
                for i, s in enumerate(syms)
            ]
        ).write_parquet(aux_root / "stock_list_full.parquet")
        pl.DataFrame(
            [
                {
                    "symbol": s,
                    "name": (names or {}).get(s, s),
                    "start_date": "2015-01-01",
                    "end_date": None,
                    "ann_date": "2015-01-01",
                    "change_reason": "其他",
                    "is_st": False,
                    "is_delisting_period": False,
                    "is_risk_warning": False,
                }
                for s in syms
            ]
        ).write_parquet(aux_root / "stock_st.parquet")
        pl.DataFrame([{"trade_date": d.isoformat(), "is_open": 1} for d in days]).write_parquet(
            aux_root / "trade_cal.parquet"
        )
        dm_rows = []
        for idx, s in enumerate(syms):
            for i, d in enumerate(days):
                dm_rows.append(
                    {
                        "symbol": s,
                        "trade_date": d.isoformat(),
                        "turnover_rate": 0.9 + idx * 0.4 + (i % 3) * 0.05,
                        "volume_ratio": 1.0,
                        "pe_ttm": 12.0 + idx,
                        "pb": 1.5,
                        "total_mv": float((idx + 1) * 1.5e10),
                        "float_mv": float((idx + 1) * 1.2e10),
                    }
                )
        dm_dir = aux_root / "daily_metrics"
        dm_dir.mkdir(parents=True, exist_ok=True)
        for yr in sorted({d.year for d in days}):
            sub_dm = [r for r in dm_rows if r["trade_date"].startswith(f"{yr}-")]
            pl.DataFrame(sub_dm).write_parquet(dm_dir / f"year={yr}.parquet")

        pl.DataFrame(
            [
                {
                    "symbol": s,
                    "report_period": "2024-09-30",
                    "ann_date": "2024-10-30",
                    "public_date": "2024-10-30",
                    "effective_date": "2024-10-31",
                    "ttm_effective_date": "2024-10-31",
                    "deducted_profit_ttm": float((10 - idx) * 6e8),
                    "net_profit_attr_p_ttm": float((10 - idx) * 6.5e8),
                    "revenue_ttm": 25_000_000_000.0,
                    "ocf_ttm": float((10 - idx) * 7e8),
                    "roe_ttm": 14.0 + idx,
                    "earnings_cash_content_ttm": 1.1,
                    "revenue_growth_ttm": 10.0,
                    "debt_to_assets": 40.0,
                }
                for idx, s in enumerate(syms)
            ]
        ).write_parquet(aux_root / "financial_events.parquet")

        pl.DataFrame(
            [
                {
                    "symbol": s,
                    "industry_code": "801080.SI" if i % 2 == 0 else "801780.SI",
                    "industry_name": "电子" if i % 2 == 0 else "银行",
                    "in_date": "2021-07-30",
                    "out_date": None,
                }
                for i, s in enumerate(syms)
            ]
        ).write_parquet(aux_root / "sw_industry.parquet")

    return settings


def _passthrough_confirm(ctx, draft: PlanResult, params: dict) -> PlanResult:
    return replace(draft, stage="confirm", as_of_date=ctx.as_of_date)


def _mk_advice(pos, action: str, reason: str) -> ExitAdvice:
    return ExitAdvice(
        symbol=pos.symbol,
        name=pos.name,
        action=action,
        current_price=None,
        return_pct=None,
        reason=reason,
        checks=(),
    )


def _make_stub_migrate_fn():
    """与 backtest/symbol_continuity.py 契约一致的纯标准库迁仓测试桩。"""

    def _migrate(state: AccountState, rule, *, peak_prices=None, pending_sells=None):
        peaks = dict(peak_prices or {})
        pending = dict(pending_sells or {})
        pos = state.positions.get(rule.old_symbol)
        if pos is None or pos.total_shares <= 0:
            return state, None, peaks, pending
        new_positions = dict(state.positions)
        new_positions.pop(rule.old_symbol)
        new_positions[rule.new_symbol] = PositionState(
            symbol=rule.new_symbol,
            total_shares=pos.total_shares,
            sellable_shares=pos.sellable_shares,
            locked_today_shares=pos.locked_today_shares,
            cost_basis_cents=pos.cost_basis_cents,
            first_buy_day=pos.first_buy_day,
            last_buy_day=pos.last_buy_day,
        )
        new_state = AccountState(
            account_id=state.account_id,
            strategy_id=state.strategy_id,
            strategy_version=state.strategy_version,
            initial_cash_cents=state.initial_cash_cents,
            cash_cents=state.cash_cents,
            realized_pnl_cents=state.realized_pnl_cents,
            fees=state.fees,
            last_trading_day=state.last_trading_day,
            positions=new_positions,
            order_seq=state.order_seq,
        )
        if rule.old_symbol in peaks:
            peaks[rule.new_symbol] = peaks.pop(rule.old_symbol)
        if rule.old_symbol in pending:
            pending[rule.new_symbol] = pending.pop(rule.old_symbol)
        rec = {
            "event_type": "symbol_migration",
            "old_symbol": rule.old_symbol,
            "new_symbol": rule.new_symbol,
            "effective_date": rule.effective_date,
            "shares": pos.total_shares,
            "cost_basis_cents": pos.cost_basis_cents,
            "note": getattr(rule, "note", ""),
        }
        return new_state, rec, peaks, pending

    return _migrate


class TestTopLevelImportIsolationV3(unittest.TestCase):
    def test_backtest_and_entry_import_zero_polars(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest, backtest.engine, backtest.jobs, "
                    "entry, entry.workspace, entry.cli, entry.mcp_server; "
                    "assert 'polars' not in sys.modules, 'polars leaked'; "
                    "assert 'baostock' not in sys.modules, 'baostock leaked'; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestStrategyBacktestPendingSellsAndMigration(unittest.TestCase):
    def test_pending_sell_limit_down_no_duplicate_and_no_same_day_rebuy(self) -> None:
        """跌停拒单进入 pending_sells、同日不重复拒单、次日开板顺延清仓且当日不回买、carry=False 不顺延。"""
        with tempfile.TemporaryDirectory() as tmp:
            days = _weekdays(date(2025, 2, 10), 6)  # d0..d5
            # d0: 10.00 -> d1: buy 600001.SH @ 10.00 -> d2: limit-down @ 9.00 -> d3: normal @ 9.20 -> d4: 9.40 -> d5: 9.50
            px_a = [10.00, 10.00, 9.00, 9.20, 9.40, 9.50]
            daily_rows = []
            for d, px in zip(days, px_a):
                daily_rows.append(
                    {
                        "thscode": "600001.SH",
                        "date_ms": _ms(d),
                        "open_price": px,
                        "high_price": px,
                        "low_price": px,
                        "close_price": px,
                        "volume": 1_000_000.0,
                        "turnover": 1_000_000.0 * px,
                    }
                )
            settings = _write_history(Path(tmp) / "ws", daily_rows, names={"600001.SH": "测试甲"})
            d_iso = [d.isoformat() for d in days]

            def screen_post_close(ctx, params):
                # d0 选入供 d1 买入；d1 刻意为空(使 d2 buf_exits 也想卖)；d2 再次选入供 d3 检验同日不回买；d3 再次选入供 d4 正常买回
                cands = []
                if ctx.as_of_date in (d_iso[0], d_iso[2], d_iso[3]):
                    cands.append(
                        CandidateItem(
                            symbol="600001.SH",
                            name="测试甲",
                            action="consider",
                            score=10.0,
                            summary="测试信号",
                            checks=(),
                            target_weight_pct=50.0,
                            rank=1,
                            industry="银行",
                        )
                    )
                return PlanResult(
                    strategy_id="pending_ld_test",
                    strategy_name="跌停顺延测试",
                    strategy_version="1.0.0",
                    strategy_sha256=None,
                    stage="draft",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2025, 2, 10, 15, 0, tzinfo=SHANGHAI),
                    params=params,
                    universe_count=1,
                    candidates=cands,
                    rejected_summary=[],
                    data_sources={},
                    rebalance_mode="buffered_top_n",
                    max_positions=2,
                    buffer_size=5,
                    max_per_industry=2,
                )

            def check_exit(ctx, positions, params):
                out = []
                for pos in positions:
                    # d2 触发硬止损（同日 buf_exits 也会触发跌出缓冲区，用于检验无重复拒单）
                    if ctx.as_of_date == d_iso[2]:
                        out.append(_mk_advice(pos, "exit", "测试硬止损"))
                    else:
                        out.append(_mk_advice(pos, "hold", "持有"))
                return out

            meta = {
                "id": "pending_ld_test",
                "name": "跌停顺延测试",
                "version": "1.0.0",
                "visibility": "private",
                "rebalance_mode": "buffered_top_n",
                "schedule": {"draft": "post_close", "confirm": "pre_close_1450"},
                "factors": (),
                "datasets": ("stock_list", "daily_bars"),
                "uses_ai_evidence": False,
                "params": {"max_positions": 2, "buffer_size": 5, "max_per_industry": 2, "single_weight_pct": 50.0},
                "description": "测试跌停顺延卖出",
            }
            s_reg = StrategyRegistry()
            s_reg.register(
                validate_strategy(
                    meta,
                    screen_post_close=screen_post_close,
                    confirm_before_trade=_passthrough_confirm,
                    check_exit=check_exit,
                )
            )

            res_carry = run_strategy_backtest(
                settings,
                "pending_ld_test",
                d_iso[0],
                d_iso[-1],
                initial_cash_cents=10_000_000,
                execution_price_mode="close",
                strategy_registry=s_reg,
                carry_pending_sells=True,
            )

            # d1: 买入成交
            d1_trades = [t for t in res_carry.trades if t.trading_day == d_iso[1]]
            self.assertEqual(len(d1_trades), 1)
            self.assertEqual(d1_trades[0].side, "buy")
            self.assertTrue(d1_trades[0].is_filled)
            bought_shares = d1_trades[0].filled_shares

            # d2: 跌停，check_exit 拒单 1 次，buf_exits 被 attempted_exit_today 跳过（绝不产生第 2 条重复卖单拒单！）
            d2_trades = [t for t in res_carry.trades if t.trading_day == d_iso[2]]
            self.assertEqual(len(d2_trades), 1)
            self.assertEqual(d2_trades[0].side, "sell")
            self.assertEqual(d2_trades[0].reject_code, "LIMIT_DOWN_NO_SELL")

            # d3: 开板，pending_sells 自动全额卖出且同日不被 confirm 再次买入（exited_today 护栏）
            d3_trades = [t for t in res_carry.trades if t.trading_day == d_iso[3]]
            self.assertEqual(len(d3_trades), 1)
            self.assertEqual(d3_trades[0].side, "sell")
            self.assertTrue(d3_trades[0].is_filled)
            self.assertEqual(d3_trades[0].filled_shares, bought_shares)
            self.assertIn("跌停/停牌顺延卖出(原:测试硬止损)", d3_trades[0].note)

            # d4: pending_sells 已清空，允许新信号正常买回
            d4_trades = [t for t in res_carry.trades if t.trading_day == d_iso[4]]
            self.assertEqual(len(d4_trades), 1)
            self.assertEqual(d4_trades[0].side, "buy")
            self.assertTrue(d4_trades[0].is_filled)

            # 对照 carry_pending_sells=False：d2 拒单后 d3 不会自动顺延卖出（且 d2 允许旧行为两次尝试）
            res_no_carry = run_strategy_backtest(
                settings,
                "pending_ld_test",
                d_iso[0],
                d_iso[-1],
                initial_cash_cents=10_000_000,
                execution_price_mode="close",
                strategy_registry=s_reg,
                carry_pending_sells=False,
            )
            d3_no_carry = [t for t in res_no_carry.trades if t.trading_day == d_iso[3]]
            self.assertEqual(len(d3_no_carry), 0)

    def test_pending_sell_across_multi_day_suspension_with_bonus_shares(self) -> None:
        """停牌多日顺延卖出期间叠加送转股，复牌当日先除权增股后一次性卖清（原股+送股），停牌期不重复拒单。"""
        with tempfile.TemporaryDirectory() as tmp:
            days = _weekdays(date(2025, 3, 3), 6)  # d0..d5
            # 600001.SH: d0..d1 正常 @10.00，d2..d3 停牌缺行且 d3 为 10 送 5 除权日（按 A 股口径顺延至复牌日 d4 生效），
            # d4 复牌 @6.67（除权参考价 10/1.5=6.6667），d5 @6.70；配 600002.SH 维持全 6 日交易日历
            daily_rows = [
                {"thscode": "600001.SH", "date_ms": _ms(days[0]), "open_price": 10.0, "high_price": 10.0, "low_price": 10.0, "close_price": 10.0, "volume": 1e6, "turnover": 1e7},
                {"thscode": "600001.SH", "date_ms": _ms(days[1]), "open_price": 10.0, "high_price": 10.0, "low_price": 10.0, "close_price": 10.0, "volume": 1e6, "turnover": 1e7},
                {"thscode": "600001.SH", "date_ms": _ms(days[4]), "open_price": 6.67, "high_price": 6.70, "low_price": 6.60, "close_price": 6.67, "volume": 2e6, "turnover": 1.334e7},
                {"thscode": "600001.SH", "date_ms": _ms(days[5]), "open_price": 6.70, "high_price": 6.75, "low_price": 6.65, "close_price": 6.70, "volume": 2e6, "turnover": 1.34e7},
                *[
                    {"thscode": "600002.SH", "date_ms": _ms(d), "open_price": 20.0, "high_price": 20.2, "low_price": 19.8, "close_price": 20.0, "volume": 1e6, "turnover": 2e7}
                    for d in days
                ],
            ]
            adj_rows = [
                {
                    "thscode": "600001.SH",
                    "ex_date_ms": _ms(days[3]),
                    "dividend_per_share": 0.0,
                    "per_share_bonus": 0.5,
                    "allotment_ratio": 0.0,
                    "allotment_price": 0.0,
                }
            ]
            settings = _write_history(
                Path(tmp) / "ws",
                daily_rows,
                adj_rows=adj_rows,
                names={"600001.SH": "停牌送转测试", "600002.SH": "日历锚定股"},
            )
            d_iso = [d.isoformat() for d in days]

            def screen_post_close(ctx, params):
                cands = []
                if ctx.as_of_date == d_iso[0]:
                    cands.append(
                        CandidateItem(
                            symbol="600001.SH",
                            name="停牌送转测试",
                            action="consider",
                            score=10.0,
                            summary="建仓",
                            checks=(),
                            target_weight_pct=50.0,
                        )
                    )
                return PlanResult(
                    strategy_id="susp_bonus_test",
                    strategy_name="停牌送转顺延",
                    strategy_version="1.0.0",
                    strategy_sha256=None,
                    stage="draft",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2025, 3, 3, 15, 0, tzinfo=SHANGHAI),
                    params=params,
                    universe_count=1,
                    candidates=cands,
                    rejected_summary=[],
                    data_sources={},
                )

            def check_exit(ctx, positions, params):
                # d2 与 d3 均返回退出信号；测试 d3 顺延重试失败后 check_exit 不再重复发单
                return [
                    _mk_advice(p, "exit", "停牌期止损")
                    if ctx.as_of_date in (d_iso[2], d_iso[3])
                    else _mk_advice(p, "hold", "持有")
                    for p in positions
                ]

            meta = {
                "id": "susp_bonus_test",
                "name": "停牌送转顺延",
                "version": "1.0.0",
                "visibility": "private",
                "schedule": {"draft": "post_close", "confirm": "pre_close_1450"},
                "factors": (),
                "datasets": ("stock_list", "daily_bars"),
                "uses_ai_evidence": False,
                "params": {"max_positions": 2, "single_weight_pct": 50.0},
                "description": "测试停牌送转顺延卖清",
            }
            s_reg = StrategyRegistry()
            s_reg.register(
                validate_strategy(
                    meta,
                    screen_post_close=screen_post_close,
                    confirm_before_trade=_passthrough_confirm,
                    check_exit=check_exit,
                )
            )

            res = run_strategy_backtest(
                settings,
                "susp_bonus_test",
                d_iso[0],
                d_iso[-1],
                initial_cash_cents=10_000_000,
                execution_price_mode="close",
                strategy_registry=s_reg,
                carry_pending_sells=True,
            )

            d1_buy = [t for t in res.trades if t.trading_day == d_iso[1]]
            self.assertEqual(len(d1_buy), 1)
            orig_shares = d1_buy[0].filled_shares
            self.assertEqual(orig_shares, 5000)  # 50% of 100k @ 10.00

            # d2: 停牌触发首次卖单拒单
            d2_tr = [t for t in res.trades if t.trading_day == d_iso[2]]
            self.assertEqual(len(d2_tr), 1)
            self.assertEqual(d2_tr[0].reject_code, "SUSPENDED_OR_NO_PRICE")

            # d3: 仍停牌，仅顺延重试拒单 1 次（check_exit 被 attempted_exit_today 跳过，无重复拒单）
            d3_tr = [t for t in res.trades if t.trading_day == d_iso[3]]
            self.assertEqual(len(d3_tr), 1)
            self.assertEqual(d3_tr[0].reject_code, "SUSPENDED_OR_NO_PRICE")
            self.assertIn("跌停/停牌顺延卖出", d3_tr[0].note)

            # d4: 复牌，先除权 10 送 5 (+2500 股 -> 7500 股)，再顺延卖出全部 7500 股清仓！
            d4_tr = [t for t in res.trades if t.trading_day == d_iso[4]]
            self.assertEqual(len(d4_tr), 1)
            self.assertTrue(d4_tr[0].is_filled)
            self.assertEqual(d4_tr[0].filled_shares, orig_shares + orig_shares // 2)
            self.assertEqual(res.nav_series[4].corp_actions_applied, 1)
            self.assertEqual(res.nav_series[4].positions_count, 0)
            self.assertEqual(res.nav_series[5].positions_count, 0)

    def test_strategy_backtest_symbol_migration_and_restatement_cooldown(self) -> None:
        """验证 1:1 换码迁仓（含 pending_sells 承接与 ca_records 留痕）及财务重述冷静期仅禁新开仓不禁持有/卖出。"""
        with tempfile.TemporaryDirectory() as tmp:
            # 构造跨 2025-02-17 的 5 个交易日：2025-02-12, 13, 14, 17, 18
            days = [
                date(2025, 2, 12),
                date(2025, 2, 13),
                date(2025, 2, 14),
                date(2025, 2, 17),
                date(2025, 2, 18),
            ]
            d_iso = [d.isoformat() for d in days]
            daily_rows = [
                # 300114.SZ (old) exists on d0..d2, hits limit-down on d2 (20% ChiNext: 50 * 0.8 = 40.00)
                {"thscode": "300114.SZ", "date_ms": _ms(days[0]), "open_price": 50.0, "high_price": 51.0, "low_price": 49.0, "close_price": 50.0, "volume": 1e6, "turnover": 5e7},
                {"thscode": "300114.SZ", "date_ms": _ms(days[1]), "open_price": 50.0, "high_price": 52.0, "low_price": 49.5, "close_price": 50.0, "volume": 1e6, "turnover": 5e7},
                {"thscode": "300114.SZ", "date_ms": _ms(days[2]), "open_price": 40.0, "high_price": 40.0, "low_price": 40.0, "close_price": 40.0, "volume": 1e6, "turnover": 4e7},
                # 302132.SZ (new) exists on d3..d4 (migrated 2025-02-17)
                {"thscode": "302132.SZ", "date_ms": _ms(days[3]), "open_price": 41.0, "high_price": 42.0, "low_price": 40.5, "close_price": 41.0, "volume": 1e6, "turnover": 4.1e7},
                {"thscode": "302132.SZ", "date_ms": _ms(days[4]), "open_price": 41.5, "high_price": 42.0, "low_price": 41.0, "close_price": 41.5, "volume": 1e6, "turnover": 4.15e7},
                # 600001.SH (in restatement cooldown on d3), 600002.SH (clean replacement)
                *[
                    {"thscode": "600001.SH", "date_ms": _ms(d), "open_price": 10.0, "high_price": 10.1, "low_price": 9.9, "close_price": 10.0, "volume": 1e6, "turnover": 1e7}
                    for d in days
                ],
                *[
                    {"thscode": "600002.SH", "date_ms": _ms(d), "open_price": 10.0, "high_price": 10.1, "low_price": 9.9, "close_price": 10.0, "volume": 1e6, "turnover": 1e7}
                    for d in days
                ],
            ]
            settings = _write_history(
                Path(tmp) / "ws",
                daily_rows,
                names={
                    "300114.SZ": "中航电测",
                    "302132.SZ": "中航成飞",
                    "600001.SH": "重述测试股",
                    "600002.SH": "正常替补股",
                },
            )
            panel = load_history_panel(settings, start_date=d_iso[0], end_date=d_iso[-1], warmup_calendar_days=10)

            @dataclass(frozen=True)
            class _Rule:
                old_symbol: str
                new_symbol: str
                effective_date: str
                note: str = ""

            rule_300114 = _Rule("300114.SZ", "302132.SZ", "2025-02-17", "中航电测更名中航成飞1:1换码")
            stub_mod = SimpleNamespace(
                active_symbol_migrations=lambda s=None, e=None: [rule_300114],
                migrate_account_position=_make_stub_migrate_fn(),
            )

            def screen_post_close(ctx, params):
                cands = []
                if ctx.as_of_date == d_iso[0]:
                    # d1 买入 300114.SZ
                    cands.append(CandidateItem("300114.SZ", "中航电测", "consider", 10.0, "买旧码", (), target_weight_pct=40.0))
                elif ctx.as_of_date == d_iso[2]:
                    # d3 候选顺序：先 600001.SH（处于重述冷静期应被跳过），再 600002.SH（应顺位买入）
                    cands.append(CandidateItem("600001.SH", "重述测试股", "consider", 9.0, "冷静期应跳过", (), target_weight_pct=40.0))
                    cands.append(CandidateItem("600002.SH", "正常替补股", "consider", 8.0, "正常顺位买入", (), target_weight_pct=40.0))
                return PlanResult(
                    strategy_id="mig_cd_test",
                    strategy_name="迁仓与冷静期测试",
                    strategy_version="1.0.0",
                    strategy_sha256=None,
                    stage="draft",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2025, 2, 12, 15, 0, tzinfo=SHANGHAI),
                    params=params,
                    universe_count=4,
                    candidates=cands,
                    rejected_summary=[],
                    data_sources={},
                )

            def check_exit(ctx, positions, params):
                out = []
                for p in positions:
                    if ctx.as_of_date == d_iso[2] and p.symbol == "300114.SZ":
                        out.append(_mk_advice(p, "exit", "换码前跌停止损"))
                    elif ctx.as_of_date == d_iso[4] and p.symbol == "600002.SH":
                        # 即使 600002.SH 在 d4 也标为冷静期，已有持仓仍可正常卖出
                        out.append(_mk_advice(p, "exit", "冷静期允许卖出"))
                    else:
                        out.append(_mk_advice(p, "hold", "持有"))
                return out

            meta = {
                "id": "mig_cd_test",
                "name": "迁仓与冷静期测试",
                "version": "1.0.0",
                "visibility": "private",
                "schedule": {"draft": "post_close", "confirm": "pre_close_1450"},
                "factors": (),
                "datasets": ("stock_list", "daily_bars"),
                "uses_ai_evidence": False,
                "params": {"max_positions": 1, "single_weight_pct": 40.0},
                "description": "测试换码迁仓与重述冷静期",
            }
            s_reg = StrategyRegistry()
            s_reg.register(
                validate_strategy(
                    meta,
                    screen_post_close=screen_post_close,
                    confirm_before_trade=_passthrough_confirm,
                    check_exit=check_exit,
                )
            )

            def fake_cooldown(self_fetcher, sym, trade_date=None, *, cooldown_days=180):
                # d3 拦 600001.SH 买入；d4 对已持有的 600002.SH 返回 True（验证绝不阻塞卖出）
                if sym == "600001.SH" and trade_date == d_iso[3] and cooldown_days == 180:
                    return True
                if sym == "600002.SH" and trade_date == d_iso[4] and cooldown_days == 180:
                    return True
                return False

            with (
                patch.object(bt_engine, "_symbol_continuity", stub_mod),
                patch.object(bt_engine.PITMemoryFetcher, "is_in_financial_restatement_cooldown", fake_cooldown, create=True),
            ):
                res = run_strategy_backtest(
                    settings,
                    "mig_cd_test",
                    d_iso[0],
                    d_iso[-1],
                    initial_cash_cents=10_000_000,
                    execution_price_mode="close",
                    strategy_registry=s_reg,
                    panel=panel,
                    carry_pending_sells=True,
                    financial_restatement_cooldown_days=180,
                )

            # 1) 迁仓记录落入 corporate_actions
            mig_recs = [r for r in res.corporate_actions if r.get("old_symbol") == "300114.SZ"]
            self.assertEqual(len(mig_recs), 1)
            self.assertEqual(mig_recs[0]["new_symbol"], "302132.SZ")

            # 2) d3 顺延卖单在新代码 302132.SZ 上成交，且买单跳过 600001.SH 改买 600002.SH
            d3_sells = [t for t in res.trades if t.trading_day == d_iso[3] and t.side == "sell"]
            self.assertEqual(len(d3_sells), 1)
            self.assertEqual(d3_sells[0].symbol, "302132.SZ")
            self.assertTrue(d3_sells[0].is_filled)
            self.assertIn("跌停/停牌顺延卖出", d3_sells[0].note)

            d3_buys = [t for t in res.trades if t.trading_day == d_iso[3] and t.side == "buy"]
            self.assertEqual([t.symbol for t in d3_buys], ["600002.SH"])
            self.assertTrue(d3_buys[0].is_filled)

            # 3) d4 冷静期不阻塞已持有 600002.SH 的卖出
            d4_sells = [t for t in res.trades if t.trading_day == d_iso[4] and t.side == "sell"]
            self.assertEqual([t.symbol for t in d4_sells], ["600002.SH"])
            self.assertTrue(d4_sells[0].is_filled)


class TestPanelAndBufferedPanelV3Wiring(unittest.TestCase):
    def test_panel_and_buffered_panel_fast_path_migrations_and_cooldown_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 窗口横跨真实 1:1 换码日 2025-02-17（300114.SZ -> 302132.SZ），
            # 保留足够多只同行业标的以保证剔除 302132.SZ(换码前) 与 600001.SH(重述冷静期) 后截面仍有有效方差
            days = _weekdays(date(2025, 1, 15), 30)
            d_iso = [d.isoformat() for d in days]
            self.assertIn("2025-02-17", d_iso)
            daily_rows = []
            for sym, base in (
                ("300114.SZ", 10.0),
                ("302132.SZ", 10.0),
                ("600001.SH", 12.0),
                ("600002.SH", 14.0),
                ("600003.SH", 16.0),
                ("600004.SH", 18.0),
            ):
                for i, d in enumerate(days):
                    px = round(base * (1.0 + 0.005 * i), 2)
                    daily_rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": px,
                            "high_price": round(px * 1.01, 2),
                            "low_price": round(px * 0.99, 2),
                            "close_price": px,
                            "volume": 20_000_000.0,
                            "turnover": 250_000_000.0,
                        }
                    )
            settings = _write_history(
                Path(tmp) / "ws",
                daily_rows,
                names={
                    "300114.SZ": "旧码样例",
                    "302132.SZ": "新码样例",
                    "600001.SH": "银行甲",
                    "600002.SH": "电子乙",
                    "600003.SH": "电子丙",
                    "600004.SH": "银行丁",
                },
                with_aux_minimal=True,
                days=days,
            )
            start_iso = d_iso[21]
            end_iso = d_iso[-1]

            # Validation rejects negative/bool cooldown
            with self.assertRaises(ValueError):
                run_panel_backtest(settings, start_date=start_iso, end_date=end_iso, financial_restatement_cooldown_days=-1)
            with self.assertRaises(ValueError):
                run_buffered_panel_backtest(settings, start_date=start_iso, end_date=end_iso, financial_restatement_cooldown_days=True)  # type: ignore[arg-type]

            cd_df = pl.DataFrame(
                [
                    {
                        "symbol": "600001.SH",
                        "report_period": "2024-09-30",
                        "orig_ann_date": "2024-10-30",
                        "restatement_ann_date": "2025-01-15",
                        "cooldown_start": "2025-01-16",
                        "cooldown_end": "2025-07-14",
                    }
                ]
            )

            # 1) run_buffered_panel_backtest: uses build_buffered_signal_panel, forwards restatement_cooldowns_df,
            # expands active_syms with 302132.SZ, packs real KernelSymbolMigrationSpec, and forwards carry_pending_sells!
            fast_panel_calls: list[list[str]] = []
            seen_sig_cd: list[int] = []
            seen_buf_kernel: dict[str, object] = {}

            orig_fast_panel = bt_pk.build_buffered_signal_panel
            orig_buf_sig = bt_pk.build_buffered_panel_signals
            orig_buf_kern = bt_pk.run_buffered_rebalance_kernel

            def wrapped_fast_panel(hist_panel, sig_dates, *, params=None):
                fast_panel_calls.append(list(sig_dates))
                return orig_fast_panel(hist_panel, sig_dates, params=params)

            def wrapped_buf_sig(panel_df, trading_days, *, restatement_cooldowns_df=None, **kwargs):
                seen_sig_cd.append(restatement_cooldowns_df.height if restatement_cooldowns_df is not None else 0)
                return orig_buf_sig(panel_df, trading_days, restatement_cooldowns_df=restatement_cooldowns_df, **kwargs)

            def wrapped_buf_kern(market, signals, caps, *, carry_pending_sells=False, symbol_migrations=(), backend="auto", **kwargs):
                seen_buf_kernel["symbols"] = list(market.symbols)
                seen_buf_kernel["carry_pending_sells"] = carry_pending_sells
                seen_buf_kernel["symbol_migrations"] = list(symbol_migrations)
                return orig_buf_kern(
                    market,
                    signals,
                    caps,
                    carry_pending_sells=carry_pending_sells,
                    symbol_migrations=symbol_migrations,
                    backend=backend,
                    **kwargs,
                )

            with (
                patch.object(bt_engine._symbol_continuity, "detect_financial_restatement_cooldowns", return_value=cd_df),
                patch.object(bt_pk, "build_buffered_signal_panel", wrapped_fast_panel),
                patch.object(bt_pk, "build_buffered_panel_signals", wrapped_buf_sig),
                patch.object(bt_pk, "run_buffered_rebalance_kernel", wrapped_buf_kern),
            ):
                res_buf = run_buffered_panel_backtest(
                    settings,
                    start_date=start_iso,
                    end_date=end_iso,
                    backend="python",
                    rebalance_every_n_days=3,
                    carry_pending_sells=False,
                    financial_restatement_cooldown_days=180,
                )

            self.assertEqual(len(fast_panel_calls), 1)
            self.assertGreater(len(fast_panel_calls[0]), 0)
            self.assertEqual(seen_sig_cd, [1])
            self.assertIs(seen_buf_kernel["carry_pending_sells"], False)
            self.assertIn("300114.SZ", seen_buf_kernel["symbols"])
            self.assertIn("302132.SZ", seen_buf_kernel["symbols"])
            migs_passed = seen_buf_kernel["symbol_migrations"]
            self.assertEqual(len(migs_passed), 1)
            self.assertEqual(res_buf.backend, "python")

            # 2) run_panel_backtest: forwards symbol_migrations & excludes cooldown symbol from signals
            seen_panel_migs: list[list] = []
            orig_rebal = bt_rb.run_rebalance_kernel

            def wrapped_rebal(market, sig_specs, rules, *, symbol_migrations=(), **kwargs):
                seen_panel_migs.append(list(symbol_migrations))
                return orig_rebal(market, sig_specs, rules, symbol_migrations=symbol_migrations, **kwargs)

            panel_sigs = pl.DataFrame(
                [
                    {"signal_date": d_iso[21], "exec_date": d_iso[22], "symbol": "300114.SZ", "score": 9.0, "target_weight_pct": 40.0, "max_price": None},
                    {"signal_date": d_iso[21], "exec_date": d_iso[22], "symbol": "600001.SH", "score": 8.0, "target_weight_pct": 40.0, "max_price": None},
                ]
            )
            with (
                patch.object(bt_engine._symbol_continuity, "detect_financial_restatement_cooldowns", return_value=cd_df),
                patch.object(bt_rb, "run_rebalance_kernel", wrapped_rebal),
            ):
                res_p = run_panel_backtest(
                    settings,
                    start_date=start_iso,
                    end_date=end_iso,
                    signals_df=panel_sigs,
                    backend="python",
                    carry_pending_sells=True,
                    financial_restatement_cooldown_days=180,
                )
            # 600001.SH 处于冷静期被剔除，仅买 300114.SZ，同时 302132.SZ 被自动加入并打包迁仓规格
            self.assertEqual(len(seen_panel_migs), 1)
            self.assertEqual(len(seen_panel_migs[0]), 1)
            self.assertTrue(all(t.symbol != "600001.SH" for t in res_p.trades))

            # 3) run_fast_strategy_backtest forwards both kwargs
            with patch.object(bt_engine, "run_buffered_panel_backtest", wraps=bt_engine.run_buffered_panel_backtest) as spy_buf:
                run_fast_strategy_backtest(
                    settings,
                    strategy_id="buffered_panel",
                    start_date=start_iso,
                    end_date=end_iso,
                    backend="python",
                    carry_pending_sells=False,
                    financial_restatement_cooldown_days=120,
                )
                self.assertEqual(spy_buf.call_count, 1)
                self.assertIs(spy_buf.call_args.kwargs["carry_pending_sells"], False)
                self.assertEqual(spy_buf.call_args.kwargs["financial_restatement_cooldown_days"], 120)


class TestCliAndMcpBacktestV3(unittest.TestCase):
    def test_cli_flags_carry_pending_sells_and_restatement_cooldown_days(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "cli_ws"
            days = _weekdays(date(2025, 1, 2), 30)
            d_iso = [d.isoformat() for d in days]
            daily_rows = [
                {
                    "thscode": sym,
                    "date_ms": _ms(d),
                    "open_price": round(10.0 + 0.05 * i, 2),
                    "high_price": round(10.1 + 0.05 * i, 2),
                    "low_price": round(9.9 + 0.05 * i, 2),
                    "close_price": round(10.0 + 0.05 * i, 2),
                    "volume": 20_000_000.0,
                    "turnover": 250_000_000.0,
                }
                for sym in ("600001.SH", "000001.SZ")
                for i, d in enumerate(days)
            ]
            _write_history(
                ws,
                daily_rows,
                names={"600001.SH": "浦发样例", "000001.SZ": "平安样例"},
                with_aux_minimal=True,
                days=days,
            )
            start_iso, end_iso = d_iso[21], d_iso[-1]

            # 1) CLI backtest strategy forwards --no-carry-pending-sells & --restatement-cooldown-days
            with patch("entry.workspace.run_strategy_backtest", wraps=run_strategy_backtest) as spy_s:
                out_buf = io.StringIO()
                err_buf = io.StringIO()
                with patch("sys.stdout", out_buf), patch("sys.stderr", err_buf):
                    rc = cli_main(
                        [
                            "--root",
                            str(ws),
                            "backtest",
                            "strategy",
                            "demo_momentum_liquid",
                            "--start",
                            start_iso,
                            "--end",
                            end_iso,
                            "--rebalance-every",
                            "5",
                            "--no-carry-pending-sells",
                            "--restatement-cooldown-days",
                            "180",
                            "--no-progress",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0, msg=err_buf.getvalue())
                self.assertEqual(spy_s.call_count, 1)
                self.assertIs(spy_s.call_args.kwargs["carry_pending_sells"], False)
                self.assertEqual(spy_s.call_args.kwargs["financial_restatement_cooldown_days"], 180)
                self.assertEqual(json.loads(out_buf.getvalue())["strategy_id"], "demo_momentum_liquid")

            # 2) CLI backtest panel forwards --no-carry-pending-sells & --restatement-cooldown-days
            with patch("entry.workspace.run_fast_strategy_backtest", wraps=run_fast_strategy_backtest) as spy_p:
                out_buf2 = io.StringIO()
                err_buf2 = io.StringIO()
                with patch("sys.stdout", out_buf2), patch("sys.stderr", err_buf2):
                    rc2 = cli_main(
                        [
                            "--root",
                            str(ws),
                            "backtest",
                            "panel",
                            "--strategy",
                            "buffered_panel",
                            "--start",
                            start_iso,
                            "--end",
                            end_iso,
                            "--backend",
                            "python",
                            "--no-carry-pending-sells",
                            "--restatement-cooldown-days",
                            "90",
                            "--no-progress",
                            "--json",
                        ]
                    )
                self.assertEqual(rc2, 0, msg=err_buf2.getvalue())
                self.assertEqual(spy_p.call_count, 1)
                self.assertIs(spy_p.call_args.kwargs["carry_pending_sells"], False)
                self.assertEqual(spy_p.call_args.kwargs["financial_restatement_cooldown_days"], 90)
                self.assertEqual(json.loads(out_buf2.getvalue())["strategy_id"], "buffered_panel")

            # 3) CLI negative --restatement-cooldown-days fails cleanly with exit code 1
            err_neg = io.StringIO()
            with patch("sys.stderr", err_neg):
                rc_neg = cli_main(
                    [
                        "--root",
                        str(ws),
                        "backtest",
                        "panel",
                        "--start",
                        start_iso,
                        "--end",
                        end_iso,
                        "--restatement-cooldown-days",
                        "-5",
                        "--no-progress",
                    ]
                )
            self.assertEqual(rc_neg, 1)
            self.assertIn("financial_restatement_cooldown_days", err_neg.getvalue())

    def test_mcp_quant_run_backtest_schema_validation_forwarding_and_sanitization(self) -> None:
        secret_tok = "MCP_V3_SECRET_TOKEN_776655"
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "mcp_v3_ws"
            days = _weekdays(date(2025, 1, 2), 30)
            d_iso = [d.isoformat() for d in days]
            daily_rows = [
                {
                    "thscode": sym,
                    "date_ms": _ms(d),
                    "open_price": round(10.0 + 0.05 * i, 2),
                    "high_price": round(10.1 + 0.05 * i, 2),
                    "low_price": round(9.9 + 0.05 * i, 2),
                    "close_price": round(10.0 + 0.05 * i, 2),
                    "volume": 20_000_000.0,
                    "turnover": 250_000_000.0,
                }
                for sym in ("600001.SH", "000001.SZ")
                for i, d in enumerate(days)
            ]
            settings = _write_history(
                ws,
                daily_rows,
                names={"600001.SH": "浦发样例", "000001.SZ": "平安样例"},
                with_aux_minimal=True,
                days=days,
            )
            (ws / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
            settings = load_settings(ws)
            start_iso, end_iso = d_iso[21], d_iso[-1]

            srv = QuantMCPServer(settings=settings)

            # 1) Tool count strictly 25, additionalProperties=False, new props declared on quant_run_backtest
            tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert tools_resp is not None
            tools = tools_resp["result"]["tools"]
            self.assertEqual(len(tools), 29)
            for t in tools:
                self.assertIs(t["inputSchema"]["additionalProperties"], False)

            bt_tool = [t for t in tools if t["name"] == "quant_run_backtest"][0]
            props = bt_tool["inputSchema"]["properties"]
            self.assertEqual(props["carry_pending_sells"]["type"], "boolean")
            self.assertIs(props["carry_pending_sells"]["default"], True)
            self.assertEqual(props["financial_restatement_cooldown_days"]["type"], "integer")
            self.assertEqual(props["financial_restatement_cooldown_days"]["minimum"], 0)
            self.assertNotIn("default", props["financial_restatement_cooldown_days"])

            # 2) Schema validation rejects invalid types/ranges & sanitizes errors
            for req_id, bad_args in enumerate(
                [
                    {"start_date": start_iso, "end_date": end_iso, "carry_pending_sells": "yes"},
                    {"start_date": start_iso, "end_date": end_iso, "financial_restatement_cooldown_days": -1},
                    {"start_date": start_iso, "end_date": end_iso, "financial_restatement_cooldown_days": True},
                    {"start_date": start_iso, "end_date": end_iso, "financial_restatement_cooldown_days": 9999},
                ],
                start=10,
            ):
                resp = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "tools/call",
                        "params": {"name": "quant_run_backtest", "arguments": bad_args},
                    }
                )
                assert resp is not None and resp["result"]["isError"]
                txt = resp["result"]["content"][0]["text"]
                self.assertNotIn(str(ws), txt)
                self.assertNotIn(str(SOURCE_ROOT), txt)
                self.assertNotIn(secret_tok, txt)

            # Unknown extra property rejected with JSON-RPC -32602
            resp_extra = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 20,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_backtest",
                        "arguments": {"start_date": start_iso, "end_date": end_iso, "unknown_flag": 1},
                    },
                }
            )
            assert resp_extra is not None
            self.assertEqual(resp_extra["error"]["code"], -32602)

            # 3) Sync panel call forwards kwargs & output is sanitized
            with patch("entry.workspace.run_fast_strategy_backtest", wraps=run_fast_strategy_backtest) as spy_sync:
                resp_sync = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 21,
                        "method": "tools/call",
                        "params": {
                            "name": "quant_run_backtest",
                            "arguments": {
                                "mode": "panel",
                                "strategy_id": "demo_momentum_liquid",
                                "start_date": start_iso,
                                "end_date": end_iso,
                                "backend": "python",
                                "carry_pending_sells": False,
                                "financial_restatement_cooldown_days": 180,
                            },
                        },
                    }
                )
            assert resp_sync is not None and not resp_sync["result"]["isError"]
            sync_txt = resp_sync["result"]["content"][0]["text"]
            self.assertNotIn(str(ws), sync_txt)
            self.assertNotIn(str(SOURCE_ROOT), sync_txt)
            self.assertNotIn(secret_tok, sync_txt)
            self.assertEqual(spy_sync.call_count, 1)
            self.assertIs(spy_sync.call_args.kwargs["carry_pending_sells"], False)
            self.assertEqual(spy_sync.call_args.kwargs["financial_restatement_cooldown_days"], 180)

            # 4) Async job persists & executes with carry_pending_sells=False and financial_restatement_cooldown_days=180
            resp_async = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 22,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_backtest",
                        "arguments": {
                            "mode": "panel",
                            "strategy_id": "demo_momentum_liquid",
                            "start_date": start_iso,
                            "end_date": end_iso,
                            "backend": "python",
                            "carry_pending_sells": False,
                            "financial_restatement_cooldown_days": 180,
                            "async_job": True,
                        },
                    },
                }
            )
            assert resp_async is not None and not resp_async["result"]["isError"]
            async_txt = resp_async["result"]["content"][0]["text"]
            self.assertNotIn(str(ws), async_txt)
            self.assertNotIn(str(SOURCE_ROOT), async_txt)
            self.assertNotIn(secret_tok, async_txt)
            job_payload = json.loads(async_txt)
            self.assertIs(job_payload["carry_pending_sells"], False)
            self.assertEqual(job_payload["financial_restatement_cooldown_days"], 180)

            job_id = job_payload["job_id"]
            deadline = time_mod.monotonic() + 30.0
            final_job = job_payload
            while time_mod.monotonic() < deadline:
                final_job = get_backtest_job(settings, job_id)
                if final_job["status"] in ("completed", "failed", "cancelled"):
                    break
                time_mod.sleep(0.15)
            self.assertEqual(final_job["status"], "completed", msg=f"job error: {final_job.get('error')}")
            self.assertIs(final_job["carry_pending_sells"], False)
            self.assertEqual(final_job["financial_restatement_cooldown_days"], 180)


if __name__ == "__main__":
    unittest.main()
