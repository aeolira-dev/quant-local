"""可解释策略库、两段式运行器与公开示例策略单元测试。"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from core.market import SHANGHAI
from core.models import (
    CandidateItem,
    CheckEvidence,
    DataResult,
    ExitAdvice,
    PlanResult,
    PositionInput,
    RejectedSummary,
    TextEvidence,
)
from strategies import (
    StrategyExecutionError,
    StrategyRegistry,
    StrategyRegistryError,
    discover_strategies,
    run_check_exit,
    run_confirm_before_trade,
    run_post_close,
)
from strategies.registry import validate_strategy


def _trading_dates(start: date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _make_bars(symbol: str, dates: list[str], *, start_px: float, end_px: float, amount: float) -> list[dict]:
    n = len(dates)
    rows: list[dict] = []
    for idx, d in enumerate(dates):
        # First 19 days flat at start_px (so ma20 is near start_px), last day moves to end_px
        px = start_px if idx < n - 1 else end_px
        rows.append(
            {
                "symbol": symbol,
                "trade_date": d,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": amount / px,
                "amount": amount,
                "adj_factor": 1.0,
            }
        )
    return rows


class StrategyModelsTests(unittest.TestCase):
    def test_validation_and_json_roundtrips(self) -> None:
        now_dt = datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI)
        with self.assertRaises(ValueError):
            CheckEvidence(name="c", status="bad_status", actual=1.0, threshold=">0", unit="%", reason="r")
        with self.assertRaises(ValueError):
            CheckEvidence(name="c", status="passed", actual=float("nan"), threshold=">0", unit="%", reason="r")
        with self.assertRaises(ValueError):
            CandidateItem(symbol="600000.SH", name="浦发", action="bad_action", score=1.0, summary="s", checks=())
        with self.assertRaises(ValueError):
            PositionInput(symbol="600000.SH", entry_date="2026-11-25", entry_price=10.0, shares=0)
        with self.assertRaises(ValueError):
            PositionInput(symbol="600000.SH", entry_date="2026-11-25", entry_price=-1.0, shares=100)
        with self.assertRaises(ValueError):
            PositionInput(symbol="600000.SH", entry_date="2026-11-25", entry_price=10.0, shares=True)  # type: ignore[arg-type]

        chk = CheckEvidence(name="动量", status="passed", actual=12.5, threshold="[5, 35]", unit="%", reason="通过", source="local_history", as_of=now_dt)
        self.assertEqual(CheckEvidence.from_dict(chk.to_dict()), chk)

        te = TextEvidence(topic="公告", summary="预增", sentiment="positive", source="cninfo", quote="同比+50%", published_at=now_dt, received_at=now_dt, symbol="600000")
        self.assertEqual(te.symbol, "600000.SH")
        self.assertEqual(TextEvidence.from_dict(te.to_dict()), te)

        cand = CandidateItem(
            symbol="600000.SH",
            name="浦发银行",
            action="consider",
            score=10.0,
            summary="候选",
            checks=(chk,),
            entry_condition="<=11.0",
            max_entry_price=11.0,
            target_weight_pct=20.0,
            exit_rules=("止损-6%",),
            reference_price=10.67,
        )
        plan = PlanResult(
            strategy_id="demo_momentum_liquid",
            strategy_name="demo",
            strategy_version="1.0.0",
            strategy_sha256="abc",
            stage="draft",
            as_of_date="2026-11-25",
            generated_at=now_dt,
            params={"max_positions": 5},
            universe_count=10,
            candidates=[cand],
            rejected_summary=[RejectedSummary(reason="未通过", count=9, sample_symbols=("000001.SZ",))],
            data_sources={"daily_bars": "local_history"},
        )
        self.assertEqual(PlanResult.from_dict(plan.to_dict()), plan)

        pos = PositionInput(symbol="sh600000", entry_date="2026-11-25", entry_price=10.0, shares=100, name="浦发")
        self.assertEqual(PositionInput.from_dict(pos.to_dict()), pos)

        adv = ExitAdvice(symbol="600000.SH", name="浦发", action="hold", reason="持有", current_price=10.5, return_pct=5.0, checks=(chk,), as_of=now_dt, source="tencent")
        self.assertEqual(ExitAdvice.from_dict(adv.to_dict()), adv)


class StrategyRegistryTests(unittest.TestCase):
    def test_discovery_sha256_versioning_and_validation(self) -> None:
        reg = discover_strategies()
        demo = reg.require("demo_momentum_liquid")
        self.assertEqual(demo.visibility, "public")
        self.assertIsNotNone(demo.source_sha256)
        self.assertEqual(len(demo.source_sha256 or ""), 64)

        with tempfile.TemporaryDirectory() as tmp:
            priv_dir = Path(tmp) / "priv_strategies"
            priv_dir.mkdir()
            (priv_dir / "_helper.py").write_text("X = 1\n", encoding="utf-8")
            (priv_dir / "custom_strat.py").write_text(
                (
                    "META = {\n"
                    "    'id': 'priv_alpha',\n"
                    "    'name': '私人示例',\n"
                    "    'version': '1.0.0',\n"
                    "    'visibility': 'private',\n"
                    "    'schedule': {'draft': 'post_close', 'confirm': 'none'},\n"
                    "    'factors': (),\n"
                    "    'datasets': ('stock_list',),\n"
                    "    'uses_ai_evidence': False,\n"
                    "    'params': {},\n"
                    "    'description': 'priv',\n"
                    "}\n"
                    "def screen_post_close(ctx, params): pass\n"
                ),
                encoding="utf-8",
            )
            full_reg = discover_strategies(private_dir=priv_dir)
            self.assertEqual(
                [s.id for s in full_reg.list_strategies()],
                [
                    "concept_first_to_second",
                    "concept_trend_momentum",
                    "demo_momentum_liquid",
                    "priv_alpha",
                ],
            )
            self.assertEqual(
                [s.id for s in full_reg.list_strategies(visibility="private")],
                ["priv_alpha"],
            )

            # Equal version rejected; higher version overrides
            with self.assertRaises(StrategyRegistryError):
                full_reg.register(
                    validate_strategy(
                        {
                            "id": "demo_momentum_liquid",
                            "name": "dup",
                            "version": "1.0.0",
                            "visibility": "private",
                            "schedule": {"draft": "post_close", "confirm": "none"},
                            "factors": (),
                            "datasets": ("stock_list",),
                            "uses_ai_evidence": False,
                            "params": {},
                            "description": "d",
                        },
                        screen_post_close=lambda c, p: None,
                    )
                )
            full_reg.register(
                validate_strategy(
                    {
                        "id": "demo_momentum_liquid",
                        "name": "override",
                        "version": "1.1.0",
                        "visibility": "private",
                        "schedule": {"draft": "post_close", "confirm": "none"},
                        "factors": (),
                        "datasets": ("stock_list",),
                        "uses_ai_evidence": False,
                        "params": {},
                        "description": "d",
                    },
                    screen_post_close=lambda c, p: None,
                )
            )
            self.assertEqual(full_reg.require("demo_momentum_liquid").version, "1.1.0")

            # Visibility mismatch rejected
            bad_dir = Path(tmp) / "bad_vis"
            bad_dir.mkdir()
            (bad_dir / "bad.py").write_text(
                (
                    "META = {'id': 'x_bad', 'name': 'x', 'version': '1.0.0', 'visibility': 'public',\n"
                    "        'schedule': {'draft': 'post_close', 'confirm': 'none'}, 'factors': (),\n"
                    "        'datasets': ('stock_list',), 'uses_ai_evidence': False, 'params': {}, 'description': 'x'}\n"
                    "def screen_post_close(ctx, params): pass\n"
                ),
                encoding="utf-8",
            )
            with self.assertRaises(StrategyRegistryError):
                discover_strategies(private_dir=bad_dir)

        # Missing hook for declared window & invalid dataset_fields rejected
        base_meta = {
            "id": "valid_id",
            "name": "n",
            "version": "1.0.0",
            "visibility": "public",
            "schedule": {"draft": "post_close", "confirm": "pre_open_auction"},
            "factors": (),
            "datasets": ("realtime_quote",),
            "uses_ai_evidence": False,
            "params": {},
            "description": "d",
        }
        with self.assertRaises(StrategyRegistryError):
            validate_strategy(base_meta, screen_post_close=lambda c, p: None, confirm_before_trade=None)
        with self.assertRaises(StrategyRegistryError):
            validate_strategy(
                {**base_meta, "dataset_fields": {"daily_bars": ("last",)}},
                screen_post_close=lambda c, p: None,
                confirm_before_trade=lambda c, d, p: None,
            )
        with self.assertRaises(StrategyRegistryError):
            validate_strategy(
                {**base_meta, "dataset_fields": {"realtime_quote": ("nonexistent_field",)}},
                screen_post_close=lambda c, p: None,
                confirm_before_trade=lambda c, d, p: None,
            )

        # post_auction_0926 and pre_close_1450 confirm windows are valid
        for win in ("post_auction_0926", "pre_close_1450", "pre_open_auction"):
            spec_win = validate_strategy(
                {**base_meta, "schedule": {"draft": "post_close", "confirm": win}},
                screen_post_close=lambda c, p: None,
                confirm_before_trade=lambda c, d, p: None,
            )
            self.assertEqual(spec_win.confirm_window, win)


class TwoStageRunnerTests(unittest.TestCase):
    def test_demo_two_stage_and_exit_flows(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        as_of = dates[-1]
        next_day = _trading_dates(date.fromisoformat(as_of) + timedelta(days=1), 2)[0]

        stock_rows = [
            {"symbol": "600000.SH", "name": "浦发银行"},
            {"symbol": "000001.SZ", "name": "平安银行"},
            {"symbol": "300750.SZ", "name": "宁德时代"},
            {"symbol": "600001.SH", "name": "*ST退市"},
            {"symbol": "688981.SH", "name": "中芯国际"},
            {"symbol": "600002.SH", "name": "齐鲁高科"},
            {"symbol": "920000.BJ", "name": "安徽凤凰"},
        ]
        all_bars = (
            _make_bars("600000.SH", dates, start_px=10.0, end_px=11.0, amount=2e8)      # +10% pass, high score
            + _make_bars("000001.SZ", dates, start_px=10.0, end_px=10.8, amount=2e8)    # +8% pass
            + _make_bars("300750.SZ", dates, start_px=10.0, end_px=10.6, amount=2e8)    # +6% pass -> overflow if max_positions=2
            + _make_bars("600001.SH", dates, start_px=10.0, end_px=11.0, amount=2e8)    # ST fail
            + _make_bars("688981.SH", dates, start_px=10.0, end_px=11.0, amount=5e7)    # low liquidity fail
            + _make_bars("600002.SH", dates, start_px=10.0, end_px=15.0, amount=2e8)    # +50% momentum > max_ret_20d fail
            + _make_bars("920000.BJ", dates[:15], start_px=10.0, end_px=11.0, amount=2e8)  # missing (suspended/short)
        )

        def draft_fetcher(dataset, settings, **kwargs):
            self.assertNotEqual(dataset, "realtime_quote")
            if dataset == "stock_list":
                return DataResult(
                    dataset="stock_list",
                    source="fuyao",
                    endpoint="/list",
                    requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                    records=stock_rows,
                )
            return DataResult(
                dataset="daily_bars",
                source="local_history",
                endpoint="/daily",
                requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                records=all_bars,
            )

        with self.assertRaises(ValueError):
            run_post_close(
                "demo_momentum_liquid",
                as_of,
                param_overrides={"nonexistent_param": 1},
                fetcher=draft_fetcher,
            )

        draft = run_post_close(
            "demo_momentum_liquid",
            as_of,
            param_overrides={"max_positions": 2},
            fetcher=draft_fetcher,
        )
        self.assertEqual(draft.stage, "draft")
        self.assertEqual(draft.ai_calls, 0)
        self.assertEqual(draft.universe_count, 7)
        self.assertEqual([c.symbol for c in draft.candidates], ["600000.SH", "000001.SZ"])
        self.assertEqual(len(draft.candidates) + sum(r.count for r in draft.rejected_summary), draft.universe_count)
        rej_map = {r.reason: r.count for r in draft.rejected_summary}
        self.assertEqual(rej_map["超出初选名额上限"], 1)
        self.assertEqual(rej_map["证据不足（缺数或停牌）"], 1)

        # Confirm stage covering consider, high-gap skip, limit-up skip, missing quote
        draft_snapshot = draft.to_dict()
        draft_four = PlanResult.from_dict(draft_snapshot)
        draft_four.candidates.extend(
            [
                CandidateItem(symbol="300750.SZ", name="宁德时代", action="consider", score=5.0, summary="s", checks=()),
                CandidateItem(symbol="600002.SH", name="齐鲁高科", action="consider", score=4.0, summary="s", checks=()),
            ]
        )
        four_snapshot = draft_four.to_dict()

        def confirm_fetcher(dataset, settings, **kwargs):
            self.assertEqual(dataset, "realtime_quote")
            self.assertIn("limit_up", kwargs.get("required_fields", ()))
            return DataResult(
                dataset="realtime_quote",
                source="tencent",
                endpoint="/qt",
                requested_at=datetime(2026, 11, 26, 9, 25, tzinfo=SHANGHAI),
                as_of=datetime(2026, 11, 26, 9, 25, tzinfo=SHANGHAI),
                records=[
                    {"symbol": "600000.SH", "last": 11.10, "prev_close": 11.00, "limit_up": 12.10, "limit_down": 9.90},
                    {"symbol": "000001.SZ", "last": 11.30, "prev_close": 10.80, "limit_up": 11.88, "limit_down": 9.72},
                    {"symbol": "300750.SZ", "last": 12.72, "prev_close": 10.60, "limit_up": 12.72, "limit_down": 8.48},
                ],
            )

        confirm = run_confirm_before_trade("demo_momentum_liquid", draft_four, next_day, fetcher=confirm_fetcher)
        self.assertEqual(draft_four.to_dict(), four_snapshot)
        self.assertEqual(confirm.stage, "confirm")
        self.assertEqual(confirm.ai_calls, 0)
        self.assertEqual(confirm.source_draft_date, as_of)
        actions = {c.symbol: c.action for c in confirm.candidates}
        self.assertEqual(actions["600000.SH"], "consider")
        self.assertEqual(actions["000001.SZ"], "skip")
        self.assertEqual(actions["300750.SZ"], "skip")
        self.assertEqual(actions["600002.SH"], "insufficient_evidence")

        # Check exit: stop loss, take profit, hold, missing price, and T+1 protection
        positions = [
            PositionInput(symbol="600000.SH", entry_date=as_of, entry_price=10.0, shares=100, name="浦发"),  # -7% -> exit
            PositionInput(symbol="000001.SZ", entry_date=as_of, entry_price=10.0, shares=100, name="平安"),  # +16% -> exit
            PositionInput(symbol="300750.SZ", entry_date=as_of, entry_price=10.0, shares=100, name="宁德"),  # +2% -> hold
            PositionInput(symbol="600002.SH", entry_date=as_of, entry_price=10.0, shares=100, name="齐鲁"),  # missing -> insufficient_evidence
            PositionInput(symbol="688981.SH", entry_date=next_day, entry_price=100.0, shares=200, name="中芯"),  # -8% bought today -> T+1 hold
        ]

        def exit_fetcher(dataset, settings, **kwargs):
            if dataset == "realtime_quote":
                return DataResult(
                    dataset="realtime_quote",
                    source="tencent",
                    endpoint="/qt",
                    requested_at=datetime(2026, 11, 26, 14, 50, tzinfo=SHANGHAI),
                    records=[
                        {"symbol": "600000.SH", "last": 9.30},
                        {"symbol": "000001.SZ", "last": 11.60},
                        {"symbol": "300750.SZ", "last": 10.20},
                        {"symbol": "688981.SH", "last": 92.00},
                    ],
                )
            return DataResult(dataset=dataset, source=None, endpoint=None, requested_at=datetime(2026, 11, 26, 14, 50, tzinfo=SHANGHAI), records=[])

        advices = run_check_exit("demo_momentum_liquid", positions, next_day, fetcher=exit_fetcher)
        adv_by_sym = {a.symbol: a for a in advices}
        self.assertEqual(adv_by_sym["600000.SH"].action, "exit")
        self.assertEqual(adv_by_sym["000001.SZ"].action, "exit")
        self.assertEqual(adv_by_sym["300750.SZ"].action, "hold")
        self.assertEqual(adv_by_sym["600002.SH"].action, "insufficient_evidence")
        self.assertEqual(adv_by_sym["688981.SH"].action, "hold")
        self.assertIn("T+1", adv_by_sym["688981.SH"].reason)

    def test_ai_evidence_guard_and_callback(self) -> None:
        reg = StrategyRegistry()
        ai_calls_seen = 0

        def pure_hook(ctx, params):
            ctx.extract_ai_evidence("test", [{"text": "hi"}], symbol="600000.SH")
            return PlanResult(
                strategy_id="pure_bad",
                strategy_name="p",
                strategy_version="1.0.0",
                strategy_sha256=None,
                stage="draft",
                as_of_date=ctx.as_of_date,
                generated_at=datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI),
                params={},
                universe_count=1,
                candidates=[],
                rejected_summary=[],
                data_sources={},
            )

        reg.register(
            validate_strategy(
                {
                    "id": "pure_bad",
                    "name": "p",
                    "version": "1.0.0",
                    "visibility": "public",
                    "schedule": {"draft": "post_close", "confirm": "none"},
                    "factors": (),
                    "datasets": ("stock_list",),
                    "uses_ai_evidence": False,
                    "params": {},
                    "description": "p",
                },
                screen_post_close=pure_hook,
            )
        )

        def fake_ai(query, texts, *, symbol=None):
            nonlocal ai_calls_seen
            ai_calls_seen += 1
            now_dt = datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI)
            return [
                TextEvidence(
                    topic=query,
                    summary="ok",
                    sentiment="positive",
                    source="cninfo",
                    quote="quote",
                    published_at=now_dt,
                    received_at=now_dt,
                    symbol=symbol,
                )
            ]

        def ok_fetcher(dataset, settings, **kwargs):
            return DataResult(
                dataset=dataset,
                source="fuyao",
                endpoint="/m",
                requested_at=datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI),
                records=[{"symbol": "600000.SH", "name": "浦发"}],
            )

        with self.assertRaises(StrategyExecutionError):
            run_post_close("pure_bad", "2026-11-25", strategy_registry=reg, fetcher=ok_fetcher, ai_extractor=fake_ai)
        self.assertEqual(ai_calls_seen, 0)

        def ai_hook(ctx, params):
            ev = ctx.extract_ai_evidence("业绩", [{"text": "预增"}], symbol="600000.SH")
            return PlanResult(
                strategy_id="ai_ok",
                strategy_name="a",
                strategy_version="1.0.0",
                strategy_sha256=None,
                stage="draft",
                as_of_date=ctx.as_of_date,
                generated_at=datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI),
                params={},
                universe_count=1,
                candidates=[],
                rejected_summary=[],
                data_sources={},
                notes=[f"ev={len(ev)}"],
            )

        reg.register(
            validate_strategy(
                {
                    "id": "ai_ok",
                    "name": "a",
                    "version": "1.0.0",
                    "visibility": "public",
                    "schedule": {"draft": "post_close", "confirm": "none"},
                    "factors": (),
                    "datasets": ("stock_list",),
                    "uses_ai_evidence": True,
                    "params": {},
                    "description": "a",
                },
                screen_post_close=ai_hook,
            )
        )
        res_with_ai = run_post_close("ai_ok", "2026-11-25", strategy_registry=reg, fetcher=ok_fetcher, ai_extractor=fake_ai)
        self.assertEqual(res_with_ai.ai_calls, 1)
        self.assertEqual(res_with_ai.notes, ["ev=1"])

        res_no_ai = run_post_close("ai_ok", "2026-11-25", strategy_registry=reg, fetcher=ok_fetcher, ai_extractor=None)
        self.assertEqual(res_no_ai.ai_calls, 0)
        self.assertEqual(res_no_ai.notes, ["ev=0"])
        self.assertTrue(any(g.code == "CAPABILITY_UNAVAILABLE" for g in res_no_ai.gaps))

    def test_concept_trend_momentum_full_two_stage_and_exit(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        as_of = dates[-1]
        next_day = _trading_dates(date.fromisoformat(as_of) + timedelta(days=1), 1)[0]
        board_dates = dates[-6:]

        def make_trend_bars(sym: str, *, base_px: float, end_px: float, amt: float, last_vol_mult: float = 1.6) -> list[dict]:
            rows = []
            for idx, d in enumerate(dates):
                if idx < 15:
                    px = base_px
                elif idx < 20:
                    px = base_px + (end_px - base_px) * 0.4
                else:
                    px = end_px
                vol = (amt / px) * (last_vol_mult if idx == 20 else 1.0)
                rows.append(
                    {
                        "symbol": sym,
                        "trade_date": d,
                        "open": px,
                        "high": px,
                        "low": px,
                        "close": px,
                        "prev_close": base_px,
                        "volume": vol,
                        "amount": amt,
                        "adj_factor": 1.0,
                    }
                )
            return rows

        stock_rows = [
            {"symbol": "600100.SH", "name": "同方趋势"},  # mainline + pass all
            {"symbol": "000200.SZ", "name": "主线低流"},  # mainline + fails moneyflow
            {"symbol": "600300.SH", "name": "非主线股"},  # not in mainline
            {"symbol": "600400.SH", "name": "主线缺资"},  # mainline + missing moneyflow
        ]
        all_bars = (
            make_trend_bars("600100.SH", base_px=10.0, end_px=11.2, amt=3e8)
            + make_trend_bars("000200.SZ", base_px=10.0, end_px=11.0, amt=3e8)
            + make_trend_bars("600300.SH", base_px=10.0, end_px=11.2, amt=3e8)
            + make_trend_bars("600400.SH", base_px=10.0, end_px=11.2, amt=3e8)
        )

        def draft_fetcher(dataset, settings, **kwargs):
            now_dt = datetime(2026, 11, 26, 16, 15, tzinfo=SHANGHAI)
            if dataset == "stock_list":
                return DataResult(dataset=dataset, source="fuyao", endpoint="/sl", requested_at=now_dt, records=stock_rows)
            if dataset == "trade_calendar":
                return DataResult(dataset=dataset, source="fuyao", endpoint="/cal", requested_at=now_dt, records=[{"trade_date": d} for d in dates])
            if dataset == "daily_bars":
                return DataResult(dataset=dataset, source="local_history", endpoint="/bars", requested_at=now_dt, records=all_bars)
            if dataset == "concept_list":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/cl", requested_at=now_dt,
                    records=[
                        {"board_code": "885887.TI", "board_name": "数据中心(AIDC)", "board_type": "concept", "taxonomy": "ths"},
                        {"board_code": "885338.TI", "board_name": "融资融券", "board_type": "concept", "taxonomy": "ths"},  # meta tag excluded
                    ],
                )
            if dataset == "board_index_bars":
                td = kwargs["trade_date"]
                idx = board_dates.index(td)
                close_v = 1000.0 + idx * 16.0  # +8% over 5d, +1.5% on last day
                return DataResult(
                    dataset=dataset, source="tushare", endpoint="ths_daily", requested_at=now_dt,
                    records=[
                        {"board_code": "885887.TI", "trade_date": td, "close": close_v, "pct_change": 1.5},
                        {"board_code": "885338.TI", "trade_date": td, "close": 2000.0 + idx * 50.0, "pct_change": 2.5},
                    ],
                )
            if dataset == "limit_pool":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/lp", requested_at=now_dt,
                    records=[{"symbol": "600100.SH", "name": "同方趋势", "pool_type": "limit_up", "is_st": False, "limit_times": 1}],
                )
            if dataset == "concept_members":
                if kwargs.get("symbols"):
                    return DataResult(
                        dataset=dataset, source="fuyao", endpoint="/cm_sym", requested_at=now_dt,
                        records=[{"board_code": "885887.TI", "board_name": "数据中心(AIDC)", "board_type": "concept", "symbol": "600100.SH"}],
                    )
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/cm_bc", requested_at=now_dt,
                    records=[
                        {"board_code": "885887.TI", "symbol": "600100.SH", "name": "同方趋势"},
                        {"board_code": "885887.TI", "symbol": "000200.SZ", "name": "主线低流"},
                        {"board_code": "885887.TI", "symbol": "600400.SH", "name": "主线缺资"},
                    ],
                )
            if dataset == "stock_moneyflow":
                return DataResult(
                    dataset=dataset, source="tushare", endpoint="moneyflow_dc", requested_at=now_dt,
                    records=[
                        {"symbol": "600100.SH", "trade_date": as_of, "net_inflow": 50_000_000.0, "net_inflow_rate": 5.2},
                        {"symbol": "000200.SZ", "trade_date": as_of, "net_inflow": -10_000_000.0, "net_inflow_rate": -1.5},
                    ],
                )
            raise AssertionError(f"unexpected dataset {dataset}")

        draft = run_post_close("concept_trend_momentum", as_of, fetcher=draft_fetcher)
        self.assertEqual(draft.stage, "draft")
        self.assertEqual(draft.ai_calls, 0)
        self.assertEqual([c.symbol for c in draft.candidates], ["600100.SH"])
        self.assertEqual(len(draft.candidates) + sum(r.count for r in draft.rejected_summary), draft.universe_count)
        rej = {r.reason: r.count for r in draft.rejected_summary}
        self.assertEqual(rej["非当前主线概念成分股"], 1)
        self.assertEqual(rej["证据不足（缺数或停牌）"], 1)
        self.assertEqual(rej["未通过:主力资金共振"], 1)

        # Confirm at 14:48: test pass, intraday pullback skip, and board crash skip
        def confirm_fetcher(dataset, settings, **kwargs):
            now_dt = datetime(2026, 11, 27, 14, 48, tzinfo=SHANGHAI)
            if dataset == "realtime_quote":
                return DataResult(
                    dataset=dataset, source="tencent", endpoint="/qt", requested_at=now_dt, as_of=now_dt,
                    records=[{"symbol": "600100.SH", "last": 11.40, "prev_close": 11.20, "open": 11.25, "high": 11.55, "low": 11.18, "limit_up": 12.32, "limit_down": 10.08}],
                )
            if dataset == "board_index_snapshot":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/idx_snap", requested_at=now_dt, as_of=now_dt,
                    records=[{"board_code": "885887.TI", "last": 1100.0, "pct_change": 1.2}],
                )
            raise AssertionError(f"unexpected dataset {dataset}")

        conf = run_confirm_before_trade("concept_trend_momentum", draft, next_day, fetcher=confirm_fetcher)
        self.assertEqual(conf.candidates[0].action, "consider")
        self.assertIn("board_index_snapshot", conf.data_sources)

        # Board crash (-3.5%) causes skip
        def crash_confirm_fetcher(dataset, settings, **kwargs):
            if dataset == "board_index_snapshot":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/idx_snap",
                    requested_at=datetime(2026, 11, 27, 14, 48, tzinfo=SHANGHAI),
                    records=[{"board_code": "885887.TI", "last": 1040.0, "pct_change": -3.5}],
                )
            return confirm_fetcher(dataset, settings, **kwargs)

        conf_crash = run_confirm_before_trade("concept_trend_momentum", draft, next_day, fetcher=crash_confirm_fetcher)
        self.assertEqual(conf_crash.candidates[0].action, "skip")
        self.assertIn("主线", conf_crash.candidates[0].summary)

        # Exit check: trailing drawdown, MA10 break, stop-loss, T+1
        pos_list = [
            PositionInput(symbol="600100.SH", entry_date=as_of, entry_price=10.0, shares=100, highest_price=11.5, name="移动止盈"),  # peak +15%, cur 10.7 (-6.96% dd) -> exit
            PositionInput(symbol="000200.SZ", entry_date=as_of, entry_price=11.0, shares=100, name="均线破位"),  # cur 10.5 (-4.5% > -6% sl, but < ma10 10.9) -> exit
            PositionInput(symbol="600300.SH", entry_date=next_day, entry_price=10.0, shares=100, name="T0锁仓"),  # T+1 hold
        ]

        def exit_fetcher(dataset, settings, **kwargs):
            now_dt = datetime(2026, 11, 27, 14, 48, tzinfo=SHANGHAI)
            if dataset == "realtime_quote":
                return DataResult(
                    dataset=dataset, source="tencent", endpoint="/qt", requested_at=now_dt,
                    records=[
                        {"symbol": "600100.SH", "last": 10.70},
                        {"symbol": "000200.SZ", "last": 10.50},
                        {"symbol": "600300.SH", "last": 9.00},
                    ],
                )
            return DataResult(
                dataset="daily_bars", source="local_history", endpoint="/bars", requested_at=now_dt,
                records=[
                    {"symbol": "000200.SZ", "trade_date": d, "close": 10.90, "adj_factor": 1.0}
                    for d in dates[-10:]
                ],
            )

        advices = run_check_exit("concept_trend_momentum", pos_list, next_day, fetcher=exit_fetcher)
        by_sym = {a.symbol: a for a in advices}
        self.assertEqual(by_sym["600100.SH"].action, "exit")
        self.assertIn("移动止盈", by_sym["600100.SH"].reason)
        self.assertEqual(by_sym["000200.SZ"].action, "exit")
        self.assertIn("10 日均线", by_sym["000200.SZ"].reason)
        self.assertEqual(by_sym["600300.SH"].action, "hold")

    def test_concept_first_to_second_full_two_stage_and_board_exit(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        as_of = dates[-1]
        next_day = _trading_dates(date.fromisoformat(as_of) + timedelta(days=1), 1)[0]
        board_dates = dates[-6:]

        def make_fb_bars(sym: str, *, prev_px: float = 10.0, close_px: float = 11.0, amt: float = 1.5e8, last_vol_mult: float = 2.0) -> list[dict]:
            rows = []
            for idx, d in enumerate(dates):
                px = prev_px if idx < 20 else close_px
                vol = (amt / px) * (last_vol_mult if idx == 20 else 1.0)
                rows.append(
                    {
                        "symbol": sym,
                        "trade_date": d,
                        "open": px,
                        "high": px,
                        "low": px,
                        "close": px,
                        "prev_close": prev_px,
                        "volume": vol,
                        "amount": amt,
                        "adj_factor": 1.0,
                    }
                )
            return rows

        stock_rows = [
            {"symbol": "600501.SH", "name": "航天首板"},  # mainline first board -> pass
            {"symbol": "002502.SZ", "name": "算力首板"},  # mainline first board -> pass (will open +7% -> skip at 09:26)
            {"symbol": "600503.SH", "name": "二连板股"},  # limit_times=2 -> reject
            {"symbol": "300504.SZ", "name": "创业首板"},  # 20cm -> reject
            {"symbol": "600505.SH", "name": "普通非板"},  # not in limit_up -> reject
        ]
        all_bars = (
            make_fb_bars("600501.SH")
            + make_fb_bars("002502.SZ")
            + make_fb_bars("600503.SH")
            + make_fb_bars("300504.SZ")
            + make_fb_bars("600505.SH", close_px=10.1)
        )

        def draft_fetcher(dataset, settings, **kwargs):
            now_dt = datetime(2026, 11, 26, 16, 15, tzinfo=SHANGHAI)
            if dataset == "stock_list":
                return DataResult(dataset=dataset, source="fuyao", endpoint="/sl", requested_at=now_dt, records=stock_rows)
            if dataset == "trade_calendar":
                return DataResult(dataset=dataset, source="fuyao", endpoint="/cal", requested_at=now_dt, records=[{"trade_date": d} for d in dates])
            if dataset == "daily_bars":
                return DataResult(dataset=dataset, source="local_history", endpoint="/bars", requested_at=now_dt, records=all_bars)
            if dataset == "daily_metrics":
                return DataResult(
                    dataset=dataset, source="tushare", endpoint="daily_basic", requested_at=now_dt,
                    records=[{"symbol": r["symbol"], "trade_date": as_of, "float_mv": 8_000_000_000.0} for r in stock_rows],
                )
            if dataset == "concept_list":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/cl", requested_at=now_dt,
                    records=[{"board_code": "886078.TI", "board_name": "商业航天", "board_type": "concept", "taxonomy": "ths"}],
                )
            if dataset == "board_index_bars":
                td = kwargs["trade_date"]
                idx = board_dates.index(td)
                return DataResult(
                    dataset=dataset, source="tushare", endpoint="ths_daily", requested_at=now_dt,
                    records=[{"board_code": "886078.TI", "trade_date": td, "close": 1000.0 + idx * 12.0, "pct_change": 1.2}],
                )
            if dataset == "limit_pool":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/lp", requested_at=now_dt,
                    records=[
                        {"symbol": "600501.SH", "name": "航天首板", "trade_date": as_of, "pool_type": "limit_up", "close": 11.0, "pct_change": 10.0, "first_limit_time": "09:50", "open_times": None, "limit_times": 1, "seal_amount": 80_000_000.0, "is_st": False, "is_new": False, "limit_reason": "商业航天"},
                        {"symbol": "002502.SZ", "name": "算力首板", "trade_date": as_of, "pool_type": "limit_up", "close": 11.0, "pct_change": 10.0, "first_limit_time": "10:20", "open_times": 1, "limit_times": 1, "seal_amount": 50_000_000.0, "is_st": False, "is_new": False, "limit_reason": "商业航天"},
                        {"symbol": "600503.SH", "name": "二连板股", "trade_date": as_of, "pool_type": "limit_up", "close": 12.1, "pct_change": 10.0, "first_limit_time": "09:35", "open_times": 0, "limit_times": 2, "seal_amount": 90_000_000.0, "is_st": False, "is_new": False},
                        {"symbol": "300504.SZ", "name": "创业首板", "trade_date": as_of, "pool_type": "limit_up", "close": 12.0, "pct_change": 20.0, "first_limit_time": "09:45", "open_times": 0, "limit_times": 1, "seal_amount": 90_000_000.0, "is_st": False, "is_new": False},
                    ],
                )
            if dataset == "limit_stats":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/ls", requested_at=now_dt,
                    records=[{"trade_date": as_of, "seal_rate_pct": 68.5, "limit_up_count": 62, "limit_break_count": 28, "two_board_promo_pct": 25.0, "max_board_height": 5}],
                )
            if dataset == "concept_members":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/cm", requested_at=now_dt,
                    records=[
                        {"board_code": "886078.TI", "board_name": "商业航天", "board_type": "concept", "symbol": s}
                        for s in ("600501.SH", "002502.SZ", "600503.SH", "300504.SZ")
                    ],
                )
            raise AssertionError(f"unexpected dataset {dataset}")

        draft = run_post_close("concept_first_to_second", as_of, fetcher=draft_fetcher)
        self.assertEqual([c.symbol for c in draft.candidates], ["600501.SH", "002502.SZ"])
        self.assertEqual(len(draft.candidates) + sum(r.count for r in draft.rejected_summary), draft.universe_count)

        # 09:26 confirm: 600501 opens +3.2% with healthy volume -> consider; 002502 opens +7.2% -> skip (bad risk/reward)
        def confirm_fetcher(dataset, settings, **kwargs):
            now_dt = datetime(2026, 11, 27, 9, 26, tzinfo=SHANGHAI)
            if dataset == "auction_snapshot":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/auc", requested_at=now_dt, as_of=now_dt,
                    records=[
                        {
                            "symbol": "600501.SH", "name": "航天首板", "auction_price": 11.35, "auction_pct": 3.18,
                            "auction_volume": 2_000_000.0, "auction_amount": 22_700_000.0, "auction_unmatched": 300_000.0,
                            "auction_turnover_pct": 1.2, "auction_yesterday_ratio_pct": 6.5, "prev_close": 11.0,
                            "auction_phase": "final", "data_status": "ready",
                        },
                        {
                            "symbol": "002502.SZ", "name": "算力首板", "auction_price": 11.79, "auction_pct": 7.18,
                            "auction_volume": 2_000_000.0, "auction_amount": 23_580_000.0, "auction_unmatched": 100_000.0,
                            "auction_turnover_pct": 1.5, "auction_yesterday_ratio_pct": 5.0, "prev_close": 11.0,
                            "auction_phase": "final", "data_status": "ready",
                        },
                    ],
                )
            if dataset == "realtime_quote":
                return DataResult(
                    dataset=dataset, source="tencent", endpoint="/qt", requested_at=now_dt, as_of=now_dt,
                    records=[
                        {"symbol": "600501.SH", "last": 11.35, "prev_close": 11.0, "limit_up": 12.10, "limit_down": 9.90},
                        {"symbol": "002502.SZ", "last": 11.79, "prev_close": 11.0, "limit_up": 12.10, "limit_down": 9.90},
                    ],
                )
            if dataset == "board_index_snapshot":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/idx_snap", requested_at=now_dt, as_of=now_dt,
                    records=[{"board_code": "886078.TI", "last": 1070.0, "pct_change": 0.8}],
                )
            raise AssertionError(f"unexpected dataset {dataset}")

        conf = run_confirm_before_trade("concept_first_to_second", draft, next_day, fetcher=confirm_fetcher)
        act_map = {c.symbol: c.action for c in conf.candidates}
        self.assertEqual(act_map["600501.SH"], "consider")
        self.assertEqual(act_map["002502.SZ"], "skip")

        # Exit rules: hard stop-loss, sealed limit-up hold, failed-promotion exit, promoted-then-weak exit
        pos_list = [
            PositionInput(symbol="600501.SH", entry_date=as_of, entry_price=11.35, shares=100, name="未晋级退出"),
            PositionInput(symbol="002502.SZ", entry_date=as_of, entry_price=11.00, shares=100, name="连板封死续持"),
            PositionInput(symbol="600503.SH", entry_date=as_of, entry_price=10.00, shares=100, name="硬止损"),
            PositionInput(symbol="600505.SH", entry_date=as_of, entry_price=10.00, shares=100, highest_price=11.0, name="晋级次日转弱"),
        ]

        def exit_fetcher(dataset, settings, **kwargs):
            now_dt = datetime(2026, 11, 27, 9, 26, tzinfo=SHANGHAI)
            if dataset == "realtime_quote":
                return DataResult(
                    dataset=dataset, source="tencent", endpoint="/qt", requested_at=now_dt,
                    records=[
                        {"symbol": "600501.SH", "last": 11.40, "prev_close": 11.40, "limit_up": 12.54},  # +0.44% ret, failed promo yesterday -> exit!
                        {"symbol": "002502.SZ", "last": 13.31, "prev_close": 12.10, "limit_up": 13.31},  # sealed LU -> hold!
                        {"symbol": "600503.SH", "last": 9.40, "prev_close": 10.00, "limit_up": 11.00},   # -6% -> hard stop exit!
                        {"symbol": "600505.SH", "last": 10.65, "prev_close": 11.00, "limit_up": 12.10},  # promoted yesterday, -3.18% today -> exit!
                    ],
                )
            return DataResult(
                dataset="daily_bars", source="local_history", endpoint="/bars", requested_at=now_dt,
                records=[
                    {"symbol": "600501.SH", "trade_date": as_of, "close": 11.40, "prev_close": 11.00, "pct_change": 3.64},  # NOT limit-up!
                    {"symbol": "002502.SZ", "trade_date": as_of, "close": 12.10, "prev_close": 11.00, "pct_change": 10.00},
                    {"symbol": "600503.SH", "trade_date": as_of, "close": 10.00, "prev_close": 10.00, "pct_change": 0.00},
                    {"symbol": "600505.SH", "trade_date": as_of, "close": 11.00, "prev_close": 10.00, "pct_change": 10.00},
                ],
            )

        advices = run_check_exit("concept_first_to_second", pos_list, next_day, fetcher=exit_fetcher)
        adv_map = {a.symbol: a for a in advices}
        self.assertEqual(adv_map["600501.SH"].action, "exit")
        self.assertIn("不晋级", adv_map["600501.SH"].reason)
        self.assertEqual(adv_map["002502.SZ"].action, "hold")
        self.assertIn("涨停", adv_map["002502.SZ"].reason)
        self.assertEqual(adv_map["600503.SH"].action, "exit")
        self.assertIn("硬止损", adv_map["600503.SH"].reason)
        self.assertEqual(adv_map["600505.SH"].action, "exit")
        self.assertIn("断板锁盈", adv_map["600505.SH"].reason)

    def test_strategy_context_index_bars_pit_and_financial_ttm_exit(self) -> None:
        from strategies.runner import StrategyContext

        calls: list[dict] = []

        def scoped_fetch(ds, **kw):
            calls.append({"ds": ds, **kw})
            return DataResult(
                dataset=ds,
                source="fuyao",
                endpoint="/idx",
                requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                records=[
                    {"board_code": "000300.SH", "trade_date": "2026-11-25", "close": 3900.0},
                    {"board_code": "000300.SH", "trade_date": "2026-11-26", "close": 3950.0},
                    {"board_code": "000300.SH", "trade_date": "2026-11-27", "close": 9999.0},  # future bar MUST be filtered out
                ],
            )

        ctx = StrategyContext(
            as_of_date="2026-11-26",
            stage="draft",
            strategy_id="test_idx",
            strategy_version="1.0.0",
            strategy_sha256="abc",
            uses_ai_evidence=False,
            stock_list_rows=[],
            stock_by_symbol={},
            bars_by_symbol={},
            quote_by_symbol={},
            snapshot_by_symbol={},
            metrics_by_symbol={},
            factor_values={},
            datasets={},
            gaps=[],
            financial_ttm_by_symbol={"600519.SH": {"symbol": "600519.SH", "deducted_profit_ttm": 100.0}},
            declared_datasets=frozenset({"board_index_bars", "financial_ttm"}),
            scoped_fetcher=scoped_fetch,
        )
        bars1 = ctx.fetch_index_bars("000300.SH", lookback_bars=60)
        bars2 = ctx.fetch_index_bars("000300.SH", lookback_bars=60)
        self.assertEqual(len(calls), 1)
        self.assertEqual([b["trade_date"] for b in bars1], ["2026-11-25", "2026-11-26"])
        self.assertEqual(bars1, bars2)
        self.assertEqual(ctx.financial_ttm("600519.SH")["deducted_profit_ttm"], 100.0)

    def test_board_bars_window_post_close_snapshot_fallback_and_pit_guards(self) -> None:
        from datetime import date, datetime
        from core.market import SHANGHAI
        from core.models import Gap
        from strategies.runner import _fetch_board_bars_window

        snap_calls: list[list[str]] = []
        snap_as_of_override: list[datetime] = [datetime(2026, 11, 27, 15, 5, tzinfo=SHANGHAI)]

        def fake_fetch(dataset: str, _settings: Any, **kwargs: Any) -> DataResult:
            now_dt = datetime(2026, 11, 27, 16, 10, tzinfo=SHANGHAI)
            if dataset == "trade_calendar":
                return DataResult(
                    dataset="trade_calendar",
                    source="fuyao",
                    endpoint="/cal",
                    requested_at=now_dt,
                    received_at=now_dt,
                    as_of=now_dt,
                    records=[{"trade_date": "2026-11-26"}, {"trade_date": "2026-11-27"}],
                )
            if dataset == "board_index_bars":
                td = kwargs.get("trade_date")
                if td == "2026-11-26":
                    return DataResult(
                        dataset="board_index_bars",
                        source="tushare",
                        endpoint="ths_daily",
                        requested_at=now_dt,
                        received_at=now_dt,
                        as_of=now_dt,
                        records=[
                            {
                                "board_code": "885431.TI",
                                "trade_date": "2026-11-26",
                                "open": 3400.0,
                                "high": 3430.0,
                                "low": 3390.0,
                                "close": 3413.314,
                                "pct_change": 1.2,
                            }
                        ],
                    )
                return DataResult(
                    dataset="board_index_bars",
                    source=None,
                    endpoint="ths_daily",
                    requested_at=now_dt,
                    received_at=now_dt,
                    as_of=None,
                    records=[],
                    gaps=[Gap(code="NO_DATA", message="ths_daily 尚未入库", source="tushare")],
                )
            if dataset == "board_index_snapshot":
                snap_calls.append(list(kwargs.get("symbols") or []))
                return DataResult(
                    dataset="board_index_snapshot",
                    source="fuyao",
                    endpoint="/snap",
                    requested_at=now_dt,
                    received_at=now_dt,
                    as_of=snap_as_of_override[0],
                    records=[
                        {
                            "board_code": "885431.TI",
                            "last": 3703.879,
                            "prev_close": 3413.314,
                            "open": 3426.116,
                            "high": 3703.879,
                            "low": 3414.636,
                            "volume": 24561668000.0,
                            "amount": 436432990000.0,
                            "pct_change": 8.5127,
                        }
                    ],
                )
            raise AssertionError(f"unexpected dataset: {dataset}")

        # 1. 当日盘后 >= 15:05：自动用扶摇收盘快照补齐当日板块收盘点位
        res_ok = _fetch_board_bars_window(
            fake_fetch,
            None,
            date(2026, 11, 27),
            2,
            (),
            concept_codes=["885431.TI"],
            now=datetime(2026, 11, 27, 16, 10, tzinfo=SHANGHAI),
        )
        self.assertEqual(len(snap_calls), 1)
        self.assertEqual(res_ok.source, "tushare+fuyao")
        self.assertEqual([r["trade_date"] for r in res_ok.records], ["2026-11-26", "2026-11-27"])
        self.assertAlmostEqual(res_ok.records[-1]["close"], 3703.879)
        self.assertEqual(res_ok.gaps, [])
        self.assertTrue(any("补齐 1 个概念收盘点位" in n for n in res_ok.notes))

        # 2. 盘中（< 15:05）：严禁使用盘中快照冒充收盘
        snap_calls.clear()
        res_intraday = _fetch_board_bars_window(
            fake_fetch,
            None,
            date(2026, 11, 27),
            2,
            (),
            concept_codes=["885431.TI"],
            now=datetime(2026, 11, 27, 14, 50, tzinfo=SHANGHAI),
        )
        self.assertEqual(snap_calls, [])
        self.assertEqual([r["trade_date"] for r in res_intraday.records], ["2026-11-26"])
        self.assertTrue(any(g.code == "NO_DATA" for g in res_intraday.gaps))

        # 3. 历史日期（as_of_d != today）：严禁用今日快照污染历史
        snap_calls.clear()
        res_hist = _fetch_board_bars_window(
            fake_fetch,
            None,
            date(2026, 11, 27),
            2,
            (),
            concept_codes=["885431.TI"],
            now=datetime(2026, 11, 28, 16, 10, tzinfo=SHANGHAI),
        )
        self.assertEqual(snap_calls, [])
        self.assertEqual([r["trade_date"] for r in res_hist.records], ["2026-11-26"])
        self.assertTrue(any(g.code == "NO_DATA" for g in res_hist.gaps))

        # 4. 快照自身时间戳早于 15:00：拒绝并入收盘日线
        snap_calls.clear()
        snap_as_of_override[0] = datetime(2026, 11, 27, 14, 59, tzinfo=SHANGHAI)
        res_preclose_snap = _fetch_board_bars_window(
            fake_fetch,
            None,
            date(2026, 11, 27),
            2,
            (),
            concept_codes=["885431.TI"],
            now=datetime(2026, 11, 27, 16, 10, tzinfo=SHANGHAI),
        )
        self.assertEqual(len(snap_calls), 1)
        self.assertEqual([r["trade_date"] for r in res_preclose_snap.records], ["2026-11-26"])
        self.assertTrue(any(g.code == "NO_DATA" for g in res_preclose_snap.gaps))

    def test_validate_strategy_param_labels(self) -> None:
        base_meta = {
            "id": "demo_param_lbl",
            "name": "参数中文名测试",
            "version": "1.0.0",
            "visibility": "public",
            "schedule": {"draft": "post_close", "confirm": "none"},
            "factors": (),
            "datasets": ("stock_list",),
            "uses_ai_evidence": False,
            "params": {"my_cap": 5.0, "my_note": "ok"},
            "param_labels": {"my_cap": ("自定义上限", "%"), "my_note": "自定义说明"},
            "description": "校验 META.param_labels 解析",
        }
        spec = validate_strategy(base_meta, screen_post_close=lambda ctx, p: None)
        self.assertEqual(spec.param_labels, {"my_cap": ("自定义上限", "%"), "my_note": ("自定义说明", "")})

        bad_meta = {**base_meta, "param_labels": {"my_cap": 123}}
        with self.assertRaises(StrategyRegistryError):
            validate_strategy(bad_meta, screen_post_close=lambda ctx, p: None)

    def test_run_check_exit_fills_missing_names_before_and_after_hook(self) -> None:
        seen_names: dict[str, str | None] = {}

        def custom_exit(ctx, positions, params):
            for p in positions:
                seen_names[p.symbol] = p.name
            return [
                ExitAdvice(
                    symbol=p.symbol,
                    name=None if p.symbol == "600000.SH" else p.name,
                    action="hold",
                    reason="测试持有",
                    current_price=10.5,
                    return_pct=5.0,
                    checks=(),
                )
                for p in positions
            ]

        reg = StrategyRegistry()
        reg.register(
            validate_strategy(
                {
                    "id": "exit_name_test",
                    "name": "退出名称补全测试",
                    "version": "1.0.0",
                    "visibility": "public",
                    "schedule": {"draft": "post_close", "confirm": "none"},
                    "factors": (),
                    "datasets": ("realtime_quote",),
                    "uses_ai_evidence": False,
                    "params": {},
                    "description": "验证 run_check_exit 前后兜底补全股票名称",
                },
                screen_post_close=lambda ctx, p: None,
                check_exit=custom_exit,
            )
        )

        def qt_fetcher(dataset, _settings, **kwargs):
            self.assertEqual(dataset, "realtime_quote")
            return DataResult(
                dataset="realtime_quote",
                source="tencent",
                endpoint="/qt",
                requested_at=datetime(2026, 12, 1, 13, 30, tzinfo=SHANGHAI),
                records=[
                    {"symbol": "600000.SH", "name": "浦发银行", "last": 10.5},
                    {"symbol": "000001.SZ", "name": "平安银行", "last": 10.5},
                ],
            )

        advices = run_check_exit(
            "exit_name_test",
            [
                PositionInput(symbol="600000.SH", entry_date="2026-11-30", entry_price=10.0, shares=100),
                PositionInput(symbol="000001.SZ", entry_date="2026-11-30", entry_price=10.0, shares=100, name="既有名称"),
            ],
            "2026-12-01",
            strategy_registry=reg,
            fetcher=qt_fetcher,
        )
        self.assertEqual(seen_names, {"600000.SH": "浦发银行", "000001.SZ": "既有名称"})
        adv_map = {a.symbol: a.name for a in advices}
        self.assertEqual(adv_map, {"600000.SH": "浦发银行", "000001.SZ": "既有名称"})

    def test_run_check_exit_extends_lookback_for_old_entry_date(self) -> None:
        from core.models import ExitAdvice, PositionInput
        from strategies.registry import StrategyRegistry, validate_strategy
        from strategies.runner import run_check_exit

        seen_starts: list[str] = []
        reg = StrategyRegistry()
        reg.register(
            validate_strategy(
                {
                    "id": "exit_lookback_test",
                    "name": "长持仓回看窗口测试",
                    "version": "1.0.0",
                    "visibility": "public",
                    "schedule": {"draft": "post_close", "confirm": "none"},
                    "factors": (),
                    "datasets": ("daily_bars",),
                    "uses_ai_evidence": False,
                    "params": {},
                    "description": "验证旧入场持仓自动拉长日线回看天数",
                },
                screen_post_close=lambda ctx, p: None,
                check_exit=lambda ctx, pos_list, p: [
                    ExitAdvice(
                        symbol=pos.symbol,
                        name=pos.name,
                        action="hold",
                        reason="持有",
                        current_price=10.0,
                        return_pct=0.0,
                        checks=(),
                    )
                    for pos in pos_list
                ],
            )
        )

        def bar_fetcher(dataset, _settings, **kwargs):
            self.assertEqual(dataset, "daily_bars")
            seen_starts.append(str(kwargs.get("start")))
            return DataResult(
                dataset="daily_bars",
                source="fuyao",
                endpoint="/bars",
                requested_at=datetime(2026, 12, 1, 15, 0, tzinfo=SHANGHAI),
                records=[{"symbol": "600000.SH", "trade_date": "2026-12-01", "close": 10.0, "adj_factor": 1.0}],
            )

        run_check_exit(
            "exit_lookback_test",
            [PositionInput(symbol="600000.SH", entry_date="2026-07-01", entry_price=9.0, shares=100)],
            "2026-12-01",
            strategy_registry=reg,
            fetcher=bar_fetcher,
        )
        # 2026-12-01 - 2026-07-01 = 153 天 -> 回看窗口应扩展至 153 + 60 = 213 天（早于默认 110 天）
        self.assertEqual(len(seen_starts), 1)
        self.assertLessEqual(seen_starts[0], "2026-05-05")

        # 持仓超过 365 天时（426 天），不得在 365 天处截断，须继续延展至入场日前以覆盖入场前 20 日波动率窗
        run_check_exit(
            "exit_lookback_test",
            [PositionInput(symbol="600000.SH", entry_date="2025-10-01", entry_price=9.0, shares=100)],
            "2026-12-01",
            strategy_registry=reg,
            fetcher=bar_fetcher,
        )
        self.assertEqual(len(seen_starts), 2)
        self.assertLessEqual(seen_starts[1], "2025-08-05")

    def test_run_check_exit_skips_pit_by_default_and_honors_exit_datasets(self) -> None:
        from core.models import ExitAdvice, PositionInput
        from strategies.registry import StrategyRegistry, StrategyRegistryError, validate_strategy
        from strategies.runner import run_check_exit

        pit_datasets = (
            "financial_ttm",
            "shareholder_count",
            "top10_holders",
            "holder_trade",
            "equity_pledge",
            "share_float",
        )
        base_meta = {
            "id": "exit_pit_default_test",
            "name": "默认跳过 PIT 退出测试",
            "version": "1.0.0",
            "visibility": "public",
            "schedule": {"draft": "post_close", "confirm": "none"},
            "factors": (),
            "datasets": ("realtime_quote", "daily_bars") + pit_datasets,
            "uses_ai_evidence": False,
            "params": {},
            "description": "未声明 exit_datasets 时 run_check_exit 仅拉取 realtime_quote 和 daily_bars",
        }
        seen_ctx: dict[str, object] = {}

        def _exit_hook(ctx, pos_list, _params):
            seen_ctx["ft"] = ctx.financial_ttm("600000.SH")
            seen_ctx["ep"] = ctx.equity_pledge("600000.SH")
            seen_ctx["sc"] = ctx.shareholder_count("600000.SH")
            return [
                ExitAdvice(
                    symbol=pos.symbol,
                    name=pos.name,
                    action="hold",
                    reason="持有",
                    current_price=10.5,
                    return_pct=5.0,
                    checks=(),
                )
                for pos in pos_list
            ]

        reg = StrategyRegistry()
        reg.register(validate_strategy(base_meta, screen_post_close=lambda c, p: None, check_exit=_exit_hook))
        reg.register(
            validate_strategy(
                {
                    **base_meta,
                    "id": "exit_pit_opt_in_test",
                    "exit_datasets": ("financial_ttm", "equity_pledge"),
                },
                screen_post_close=lambda c, p: None,
                check_exit=_exit_hook,
            )
        )

        # 非法 exit_datasets 名称应被校验拦截
        with self.assertRaises(StrategyRegistryError):
            validate_strategy(
                {**base_meta, "id": "bad_exit_ds", "exit_datasets": ("nonexistent_ds",)},
                screen_post_close=lambda c, p: None,
                check_exit=_exit_hook,
            )

        fetched_ds: list[str] = []

        def mock_fetcher(dataset, _settings, **kwargs):
            fetched_ds.append(dataset)
            if dataset == "realtime_quote":
                recs = [{"symbol": "600000.SH", "name": "浦发银行", "last": 10.5}]
            elif dataset == "daily_bars":
                recs = [{"symbol": "600000.SH", "trade_date": "2026-12-01", "close": 10.0, "adj_factor": 1.0}]
            elif dataset == "financial_ttm":
                recs = [{"symbol": "600000.SH", "trade_date": "2026-12-01", "ann_date": "2026-10-30", "roe_ttm": 12.0}]
            elif dataset == "equity_pledge":
                recs = [{"symbol": "600000.SH", "trade_date": "2026-12-01", "effective_date": "2026-11-25", "pledge_ratio": 1.5}]
            else:
                recs = []
            return DataResult(
                dataset=dataset,
                source="mock",
                endpoint=dataset,
                requested_at=datetime(2026, 12, 1, 9, 26, tzinfo=SHANGHAI),
                records=recs,
            )

        positions = [PositionInput(symbol="600000.SH", entry_date="2026-11-20", entry_price=10.0, shares=100)]

        # 1) 默认未声明 exit_datasets：绝不拉取 6 张 PIT 表
        run_check_exit("exit_pit_default_test", positions, "2026-12-01", strategy_registry=reg, fetcher=mock_fetcher)
        self.assertEqual(fetched_ds, ["realtime_quote", "daily_bars"])
        self.assertIsNone(seen_ctx["ft"])
        self.assertIsNone(seen_ctx["ep"])
        self.assertIsNone(seen_ctx["sc"])

        # 2) 显式声明 exit_datasets=("financial_ttm", "equity_pledge")：仅按需拉取这两张 PIT 表
        fetched_ds.clear()
        seen_ctx.clear()
        run_check_exit("exit_pit_opt_in_test", positions, "2026-12-01", strategy_registry=reg, fetcher=mock_fetcher)
        self.assertEqual(fetched_ds, ["realtime_quote", "daily_bars", "financial_ttm", "equity_pledge"])
        self.assertIsNotNone(seen_ctx["ft"])
        self.assertEqual(seen_ctx["ft"]["roe_ttm"], 12.0)
        self.assertIsNotNone(seen_ctx["ep"])
        self.assertEqual(seen_ctx["ep"]["pledge_ratio"], 1.5)
        self.assertIsNone(seen_ctx["sc"])

    def test_strategies_package_does_not_import_polars(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, strategies; assert 'polars' not in sys.modules"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
