"""回测热路径优化与零拷贝只读视图单元测试。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date, datetime, time, timedelta
import subprocess
import sys
import unittest
from unittest.mock import patch

from core.market import SHANGHAI
from core.models import CheckEvidence, DataResult, ExitAdvice, FactorValue, PlanResult, PositionInput
from factors import FactorRegistry, compute_factors, discover_factors
from factors.engine import FactorContext, _filter_pit_records, _index_by_symbol
from factors.registry import validate_meta
from strategies import StrategyRegistry, run_check_exit, run_post_close
from strategies.public import demo_momentum_liquid
from strategies.registry import validate_strategy
from strategies.runner import StrategyContext, _filter_pit_by_symbol


class TestFactorValueFromTrusted(unittest.TestCase):
    def test_from_trusted_matches_normal_and_preserves_validation(self) -> None:
        as_of = datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI)
        fv_fast = FactorValue.from_trusted(12.5, "%", as_of=as_of, source="backtest_pit")
        fv_norm = FactorValue(value=12.5, unit="%", as_of=as_of, source="backtest_pit")

        self.assertEqual(fv_fast, fv_norm)
        self.assertIs(type(fv_fast.value), float)
        self.assertEqual(fv_fast.unit, "%")
        self.assertEqual(fv_fast.as_of, as_of)
        self.assertIsNone(fv_fast.missing_reason)
        self.assertEqual(fv_fast.source, "backtest_pit")
        self.assertEqual(fv_fast.details, {})
        self.assertEqual(FactorValue.from_dict(fv_fast.to_dict()), fv_fast)

        # 整数入参也转为 float，且每个实例拥有独立 details 字典
        fv_int = FactorValue.from_trusted(10, "%")
        self.assertIs(type(fv_int.value), float)
        self.assertEqual(fv_int.value, 10.0)
        fv_fast.details["k"] = 1
        self.assertEqual(fv_int.details, {})

        # 保持 frozen 不可变
        with self.assertRaises(FrozenInstanceError):
            fv_fast.value = 99.0  # type: ignore[misc]

        # 普通构造校验 100% 保持原样
        with self.assertRaises(ValueError):
            FactorValue(value=None, unit="%")
        with self.assertRaises(ValueError):
            FactorValue(value=None, unit="%", missing_reason="   ")
        for bad in (float("nan"), float("inf"), True, "1.2"):
            with self.assertRaises(ValueError):
                FactorValue(value=bad, unit="%")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FactorValue(value=1.0, unit=" ")
        with self.assertRaises(ValueError):
            FactorValue(value=1.0, unit="%", details=[])  # type: ignore[arg-type]


class TestReadonlyViewsParity(unittest.TestCase):
    def test_factor_context_all_getters_readonly_zero_copy_and_parity(self) -> None:
        bar_row = {"symbol": "600519.SH", "trade_date": "2026-11-25", "close": 1500.0}
        dm_row = {"symbol": "600519.SH", "trade_date": "2026-11-25", "turnover_rate": 1.2, "total_mv": 1e12}
        snap_row = {"symbol": "600519.SH", "last": 1500.0}
        mf_row = {"symbol": "600519.SH", "trade_date": "2026-11-25", "net_inflow_rate": 2.3}
        pl_row = {"symbol": "600519.SH", "trade_date": "2026-11-25", "limit_up": 1650.0}
        lp_row = {"symbol": "600519.SH", "trade_date": "2026-11-25", "pool_type": "limit_up"}
        fin_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "roe_ttm": 28.0}
        shc_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "holder_num": 100000}
        t10_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "top10_float_ratio": 75.0}
        ht_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "net_trade_ratio": 0.1}
        ep_row = {"symbol": "600519.SH", "effective_date": "2026-11-20", "pledge_ratio": 0.5}
        sf_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "float_ratio": 0.0}

        common_kwargs = dict(
            as_of_date="2026-11-25",
            bars_by_symbol={"600519.SH": [bar_row]},
            metrics_by_symbol={"600519.SH": dm_row},
            metrics_history_by_symbol={"600519.SH": [dm_row]},
            metrics_window_days=("2026-11-25",),
            snapshot_by_symbol={"600519.SH": snap_row},
            stock_moneyflow_by_symbol={"600519.SH": mf_row},
            price_limits_by_symbol={"600519.SH": pl_row},
            limit_pool_by_symbol={"600519.SH": lp_row},
            financial_ttm_by_symbol={"600519.SH": fin_row},
            shareholder_count_by_symbol={"600519.SH": shc_row},
            top10_holders_by_symbol={"600519.SH": t10_row},
            holder_trade_by_symbol={"600519.SH": ht_row},
            equity_pledge_by_symbol={"600519.SH": ep_row},
            share_float_by_symbol={"600519.SH": sf_row},
            pit_rejected_by_dataset={"financial_ttm": {"000001.SZ": "同日公告拦截"}},
            datasets={},
            computed_factors={},
            allowed_deps=frozenset(),
        )
        ctx_ro = FactorContext(**common_kwargs, readonly_views=True)
        ctx_cp = FactorContext(**common_kwargs, readonly_views=False)

        single_getters = [
            ("metrics", dm_row),
            ("snapshot", snap_row),
            ("stock_moneyflow", mf_row),
            ("price_limit", pl_row),
            ("limit_pool", lp_row),
            ("financial_ttm", fin_row),
            ("shareholder_count", shc_row),
            ("top10_holders", t10_row),
            ("holder_trade", ht_row),
            ("equity_pledge", ep_row),
            ("share_float", sf_row),
        ]
        for method, expected in single_getters:
            with self.subTest(getter=method):
                val_ro = getattr(ctx_ro, method)("600519.SH")
                val_ro_unnorm = getattr(ctx_ro, method)("sh600519")
                val_cp = getattr(ctx_cp, method)("600519.SH")
                self.assertIs(val_ro, expected)
                self.assertIs(val_ro_unnorm, expected)
                self.assertEqual(val_cp, expected)
                self.assertIsNot(val_cp, expected)
                self.assertIsNone(getattr(ctx_ro, method)("000001.SZ"))
                with self.assertRaises(ValueError):
                    getattr(ctx_ro, method)("INVALID")

        # bars 与 metrics_history 零逐行 dict 复制，但返回新列表壳防止外部 append 污染
        self.assertIs(ctx_ro.bars("600519.SH")[0], bar_row)
        self.assertIs(ctx_ro.bars("600519")[0], bar_row)
        self.assertIsNot(ctx_cp.bars("600519.SH")[0], bar_row)

        self.assertIs(ctx_ro.metrics_history("600519.SH")[0], dm_row)
        self.assertIs(ctx_ro.metrics_history("600519")[0], dm_row)
        self.assertIsNot(ctx_cp.metrics_history("600519.SH")[0], dm_row)
        self.assertEqual(ctx_ro.metrics_history("000001.SZ"), [])

        # metrics_history 回退 metrics_by_symbol
        ctx_ro_single = FactorContext(
            **{**common_kwargs, "metrics_history_by_symbol": {}},
            readonly_views=True,
        )
        self.assertIs(ctx_ro_single.metrics_history("600519.SH")[0], dm_row)
        self.assertIs(ctx_ro_single.metrics_history("600519")[0], dm_row)

        # pit_rejected_reason
        self.assertEqual(ctx_ro.pit_rejected_reason("financial_ttm", "000001.SZ"), "同日公告拦截")
        self.assertEqual(ctx_ro.pit_rejected_reason("financial_ttm", "000001"), "同日公告拦截")
        self.assertIsNone(ctx_ro.pit_rejected_reason("shareholder_count", "000001.SZ"))

        # _index_by_symbol & _filter_pit_records copy_row=False 保持 PIT 拦截且不复制 dict
        idx_ro = _index_by_symbol([dm_row], as_of_iso="2026-11-25", copy_row=False)
        idx_cp = _index_by_symbol([dm_row], as_of_iso="2026-11-25", copy_row=True)
        self.assertIs(idx_ro["600519.SH"], dm_row)
        self.assertIsNot(idx_cp["600519.SH"], dm_row)

        bad_fin = {"symbol": "000001.SZ", "ann_date": "2026-11-25", "roe_ttm": 50.0}
        valid_ro, rej_ro = _filter_pit_records("financial_ttm", [fin_row, bad_fin], "2026-11-25", copy_row=False)
        self.assertIs(valid_ro["600519.SH"], fin_row)
        self.assertNotIn("000001.SZ", valid_ro)
        self.assertIn("000001.SZ", rej_ro)

    def test_strategy_context_readonly_sw_industry_and_shareholder_getters(self) -> None:
        sw_row = {"symbol": "600519.SH", "industry_code": "801120.SI", "industry_name": "食品饮料"}
        sl_fallback = {"symbol": "000001.SZ", "name": "平安银行", "sw_industry_name": "银行"}
        shc_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "holder_num": 100000}
        t10_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "top10_float_ratio": 75.0}
        ht_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "net_trade_ratio": 0.1}
        ep_row = {"symbol": "600519.SH", "effective_date": "2026-11-20", "pledge_ratio": 0.5}
        sf_row = {"symbol": "600519.SH", "ann_date": "2026-10-25", "float_ratio": 0.0}
        lp_row = {"symbol": "600519.SH", "pool_type": "limit_up"}
        ls_row = {"trade_date": "2026-11-25", "limit_up_count": 50}

        common = dict(
            as_of_date="2026-11-25",
            stage="draft",
            strategy_id="s1",
            strategy_version="1.0.0",
            strategy_sha256="abc",
            uses_ai_evidence=False,
            stock_list_rows=[sl_fallback],
            stock_by_symbol={"000001.SZ": sl_fallback},
            bars_by_symbol={},
            quote_by_symbol={},
            snapshot_by_symbol={},
            metrics_by_symbol={},
            factor_values={},
            datasets={},
            gaps=[],
            limit_pool_rows=[lp_row],
            limit_stats_row=ls_row,
            shareholder_count_by_symbol={"600519.SH": shc_row},
            top10_holders_by_symbol={"600519.SH": t10_row},
            holder_trade_by_symbol={"600519.SH": ht_row},
            equity_pledge_by_symbol={"600519.SH": ep_row},
            share_float_by_symbol={"600519.SH": sf_row},
            sw_industry_by_symbol={"600519.SH": sw_row},
        )
        ctx_ro = StrategyContext(**common, readonly_views=True)
        ctx_cp = StrategyContext(**common, readonly_views=False)

        for method, expected in (
            ("shareholder_count", shc_row),
            ("top10_holders", t10_row),
            ("holder_trade", ht_row),
            ("equity_pledge", ep_row),
            ("share_float", sf_row),
            ("sw_industry", sw_row),
            ("limit_pool_entry", lp_row),
        ):
            with self.subTest(getter=method):
                self.assertIs(getattr(ctx_ro, method)("600519.SH"), expected)
                self.assertIs(getattr(ctx_ro, method)("600519"), expected)
                cp_val = getattr(ctx_cp, method)("600519.SH")
                self.assertEqual(cp_val, expected)
                self.assertIsNot(cp_val, expected)

        self.assertIs(ctx_ro.limit_stats(), ls_row)
        self.assertIsNot(ctx_cp.limit_stats(), ls_row)

        self.assertEqual(ctx_ro.sw_industry_name("600519.SH"), "食品饮料")
        self.assertEqual(ctx_ro.sw_industry_name("600519"), "食品饮料")
        self.assertEqual(ctx_ro.sw_industry_name("000001.SZ"), "银行")
        self.assertEqual(ctx_ro.sw_industry_name("000001"), "银行")
        self.assertIsNone(ctx_ro.sw_industry_name("300750.SZ"))
        with self.assertRaises(ValueError):
            ctx_ro.sw_industry_name("BAD_SYM")

        # _filter_pit_by_symbol copy_row=False 保持严格 PIT 且零复制
        bad_row = {"symbol": "000001.SZ", "ann_date": "2026-11-25", "holder_num": 500}
        pit_ro = _filter_pit_by_symbol("shareholder_count", [shc_row, bad_row], "2026-11-25", copy_row=False)
        pit_cp = _filter_pit_by_symbol("shareholder_count", [shc_row, bad_row], "2026-11-25", copy_row=True)
        self.assertIs(pit_ro["600519.SH"], shc_row)
        self.assertIsNot(pit_cp["600519.SH"], shc_row)
        self.assertNotIn("000001.SZ", pit_ro)


class TestComputeFactorsPrecomputedSkipping(unittest.TestCase):
    def test_precomputed_turnover_skips_20d_daily_metrics_fetch_loop(self) -> None:
        as_of = "2026-11-25"
        as_of_dt = datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI)
        calls: list[tuple[str, dict]] = []

        class MockFetcher:
            readonly_backtest_views = True

            def __call__(self, dataset, _settings=None, **kwargs):
                calls.append((dataset, dict(kwargs)))
                if dataset == "daily_metrics":
                    return DataResult(
                        dataset="daily_metrics",
                        source="backtest_aux",
                        endpoint="mock/dm",
                        requested_at=as_of_dt,
                        records=[
                            {"symbol": "600519.SH", "trade_date": as_of, "total_mv": 1000.0, "turnover_rate": 1.0}
                        ],
                    )
                if dataset == "financial_ttm":
                    return DataResult(
                        dataset="financial_ttm",
                        source="backtest_aux",
                        endpoint="mock/fin",
                        requested_at=as_of_dt,
                        records=[
                            {
                                "symbol": "600519.SH",
                                "trade_date": as_of,
                                "report_period": "2026-09-30",
                                "ann_date": "2026-10-30",
                                "deducted_profit_ttm": 80.0,
                            }
                        ],
                    )
                raise AssertionError(f"unexpected dataset fetch: {dataset} {kwargs}")

        precomp = {
            "turnover_mean_20d": {
                "600519.SH": FactorValue.from_trusted(2.5, "%", as_of=as_of_dt, source="backtest_pit"),
            }
        }
        res = compute_factors(
            ["deducted_ep_ttm", "turnover_mean_20d"],
            ["600519.SH", "000001.SZ"],
            as_of,
            fetcher=MockFetcher(),
            precomputed_factors=precomp,
        )
        dm_calls = [c for c in calls if c[0] == "daily_metrics"]
        cal_calls = [c for c in calls if c[0] == "trade_calendar"]
        self.assertEqual(len(dm_calls), 1, f"预计算 turnover_mean_20d 后只应拉取 1 天 daily_metrics: {dm_calls}")
        self.assertEqual(dm_calls[0][1]["trade_date"], as_of)
        self.assertEqual(cal_calls, [])

        self.assertAlmostEqual(res.values["deducted_ep_ttm"]["600519.SH"].value or 0.0, 8.0, places=6)
        self.assertAlmostEqual(res.values["turnover_mean_20d"]["600519.SH"].value or 0.0, 2.5, places=6)
        self.assertIsNone(res.values["turnover_mean_20d"]["000001.SZ"].value)
        self.assertEqual(res.values["turnover_mean_20d"]["000001.SZ"].source, "backtest_pit")
        self.assertTrue(bool(res.values["turnover_mean_20d"]["000001.SZ"].missing_reason))

    def test_all_precomputed_skips_all_fetches_and_preserves_derived_dependencies(self) -> None:
        as_of = "2026-11-25"
        as_of_dt = datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI)
        calls: list[str] = []

        class FailingFetcher:
            readonly_backtest_views = True

            def __call__(self, dataset, _settings=None, **kwargs):
                calls.append(dataset)
                raise AssertionError(f"should not fetch {dataset}")

        precomp = {
            "ret_20d": {
                "600000.SH": FactorValue.from_trusted(12.0, "%", as_of=as_of_dt, source="backtest_pit"),
            },
            "amount_mean_20d": {
                "600000.SH": FactorValue.from_trusted(2e8, "CNY", as_of=as_of_dt, source="backtest_pit"),
            },
            "ma20_bias": {
                "600000.SH": FactorValue.from_trusted(3.0, "%", as_of=as_of_dt, source="backtest_pit"),
            },
        }
        res = compute_factors(
            ["ret_20d", "amount_mean_20d", "ma20_bias"],
            ["600000.SH", "000001.SZ"],
            as_of,
            fetcher=FailingFetcher(),
            precomputed_factors=precomp,
        )
        self.assertEqual(calls, [])
        self.assertEqual(res.datasets, {})
        self.assertIsNone(res.bars_by_symbol)
        self.assertEqual(res.values["ret_20d"]["600000.SH"].value, 12.0)
        self.assertIsNone(res.values["ret_20d"]["000001.SZ"].value)
        self.assertEqual(res.values["ret_20d"]["000001.SZ"].source, "backtest_pit")
        self.assertEqual(res.values["ret_20d"]["000001.SZ"].missing_reason, "缺少或不足有效日线行情")

        # 派生因子依赖已预计算的前置因子：同样不触发底层 daily_bars 拉取
        reg = FactorRegistry()
        for spec in discover_factors().list_factors():
            reg.register(spec)
        reg.register(
            validate_meta(
                {
                    "id": "ret_minus_bias_test",
                    "name": "收益减乖离",
                    "version": "1.0.0",
                    "visibility": "public",
                    "required_datasets": (),
                    "required_fields": (),
                    "warmup_days": 1,
                    "depends_on": ("ret_20d", "ma20_bias"),
                    "unit": "%",
                    "description": "derived test",
                },
                lambda ctx, uni: {
                    s: (
                        FactorValue(
                            value=ctx.factor("ret_20d")[s].value - ctx.factor("ma20_bias")[s].value,
                            unit="%",
                            as_of=as_of_dt,
                            source="derived",
                        )
                        if ctx.factor("ret_20d")[s].value is not None and ctx.factor("ma20_bias")[s].value is not None
                        else FactorValue(value=None, unit="%", missing_reason="前置缺失")
                    )
                    for s in uni
                },
            )
        )
        res_derived = compute_factors(
            ["ret_minus_bias_test"],
            ["600000.SH", "000001.SZ"],
            as_of,
            registry=reg,
            fetcher=FailingFetcher(),
            precomputed_factors=precomp,
        )
        self.assertEqual(calls, [])
        self.assertAlmostEqual(res_derived.values["ret_minus_bias_test"]["600000.SH"].value or 0.0, 9.0, places=9)
        self.assertIsNone(res_derived.values["ret_minus_bias_test"]["000001.SZ"].value)

    def test_run_post_close_with_precomputed_factors_fetches_60d_bars_and_zero_copy_sw(self) -> None:
        as_of = "2026-11-25"
        as_of_dt = datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI)
        grouped_calls: list[tuple[str, str]] = []
        sw_rec = {"symbol": "600000.SH", "trade_date": as_of, "industry_code": "801780.SI", "industry_name": "银行"}
        seen_sw_obj: list[dict | None] = []

        class MockReadonlyFetcher:
            readonly_backtest_views = True

            def grouped_bars_readonly(self, symbols, start, end, *, required_fields=()):
                grouped_calls.append((start, end))
                bars = {
                    s: [{"symbol": s, "trade_date": as_of, "close": 11.0, "adj_factor": 1.0}]
                    for s in symbols
                }
                return bars, DataResult(
                    dataset="daily_bars",
                    source="backtest_pit",
                    endpoint="memory/daily_bars",
                    requested_at=as_of_dt,
                    as_of=as_of_dt,
                    records=[],
                )

            def __call__(self, dataset, _settings=None, **kwargs):
                if dataset == "stock_list":
                    return DataResult(
                        dataset="stock_list",
                        source="backtest_pit",
                        endpoint="memory/sl",
                        requested_at=as_of_dt,
                        records=[{"symbol": "600000.SH", "name": "浦发银行"}],
                    )
                if dataset == "sw_industry":
                    return DataResult(
                        dataset="sw_industry",
                        source="backtest_aux",
                        endpoint="memory/sw",
                        requested_at=as_of_dt,
                        records=[sw_rec],
                    )
                raise AssertionError(f"unexpected fetch: {dataset} {kwargs}")

        def screen_fn(ctx, params):
            seen_sw_obj.append(ctx.sw_industry("600000.SH"))
            return PlanResult(
                strategy_id=ctx.strategy_id,
                strategy_name="s",
                strategy_version=ctx.strategy_version,
                strategy_sha256=ctx.strategy_sha256,
                stage="draft",
                as_of_date=ctx.as_of_date,
                generated_at=as_of_dt,
                params=dict(params),
                universe_count=1,
                candidates=[],
                rejected_summary=[],
                data_sources=ctx.data_sources(),
            )

        s_reg = StrategyRegistry()
        s_reg.register(
            validate_strategy(
                {
                    "id": "precomp_sw_test",
                    "name": "precomp_sw_test",
                    "version": "1.0.0",
                    "visibility": "public",
                    "schedule": {"draft": "post_close", "confirm": "none"},
                    "factors": ("ma60_bias",),
                    "datasets": ("stock_list", "daily_bars", "sw_industry"),
                    "uses_ai_evidence": False,
                    "params": {},
                    "description": "test",
                },
                screen_post_close=screen_fn,
            )
        )
        precomp = {
            "ma60_bias": {
                "600000.SH": FactorValue.from_trusted(4.0, "%", as_of=as_of_dt, source="backtest_pit"),
            }
        }
        plan = run_post_close(
            "precomp_sw_test",
            as_of,
            strategy_registry=s_reg,
            fetcher=MockReadonlyFetcher(),
            precomputed_factors=precomp,
        )
        # ma60_bias 原本需要 140 天预热窗口；预计算后应跳过因子拉取，由 runner 按 60 天窗口拉取
        self.assertEqual(len(grouped_calls), 1)
        expected_start = (date.fromisoformat(as_of) - timedelta(days=60)).isoformat()
        self.assertEqual(grouped_calls[0], (expected_start, as_of))
        self.assertIs(seen_sw_obj[0], sw_rec)
        self.assertEqual(plan.data_sources.get("sw_industry"), "backtest_aux")


class TestRunCheckExitSymbolsFiltering(unittest.TestCase):
    def test_run_check_exit_passes_symbols_only_under_readonly_views(self) -> None:
        as_of = "2026-11-26"
        as_of_dt = datetime(2026, 11, 26, 14, 50, tzinfo=SHANGHAI)
        pit_ds_names = (
            "financial_ttm",
            "shareholder_count",
            "top10_holders",
            "holder_trade",
            "equity_pledge",
            "share_float",
        )
        seen_objs: dict[str, dict | None] = {}

        def check_exit_fn(ctx, positions, params):
            for ds_name in pit_ds_names:
                seen_objs[ds_name] = getattr(ctx, ds_name)("600519.SH")
            return [
                ExitAdvice(
                    symbol=p.symbol,
                    name=p.name,
                    action="hold",
                    reason="持有",
                    current_price=10.5,
                    return_pct=5.0,
                    checks=(),
                )
                for p in positions
            ]

        s_reg = StrategyRegistry()
        s_reg.register(
            validate_strategy(
                {
                    "id": "pit_exit_test",
                    "name": "pit_exit_test",
                    "version": "1.0.0",
                    "visibility": "public",
                    "schedule": {"draft": "post_close", "confirm": "none"},
                    "factors": (),
                    "datasets": ("realtime_quote",) + pit_ds_names,
                    "exit_datasets": pit_ds_names,
                    "uses_ai_evidence": False,
                    "params": {},
                    "description": "test pit exit",
                },
                screen_post_close=lambda c, p: None,
                check_exit=check_exit_fn,
            )
        )
        s_reg.register(
            validate_strategy(
                {
                    "id": "pit_exit_default_skip",
                    "name": "pit_exit_default_skip",
                    "version": "1.0.0",
                    "visibility": "public",
                    "schedule": {"draft": "post_close", "confirm": "none"},
                    "factors": (),
                    "datasets": ("realtime_quote",) + pit_ds_names,
                    "uses_ai_evidence": False,
                    "params": {},
                    "description": "default run_check_exit skips PIT tables",
                },
                screen_post_close=lambda c, p: None,
                check_exit=check_exit_fn,
            )
        )
        positions = [
            PositionInput(symbol="600519.SH", entry_date="2026-11-20", entry_price=10.0, shares=100, name="茅台"),
            PositionInput(symbol="000001.SZ", entry_date="2026-11-20", entry_price=10.0, shares=100, name="平安"),
        ]
        source_rows = {
            "financial_ttm": {"symbol": "600519.SH", "ann_date": "2026-10-30", "roe_ttm": 25.0},
            "shareholder_count": {"symbol": "600519.SH", "ann_date": "2026-10-30", "holder_num": 1000},
            "top10_holders": {"symbol": "600519.SH", "ann_date": "2026-10-30", "top10_float_ratio": 70.0},
            "holder_trade": {"symbol": "600519.SH", "ann_date": "2026-10-30", "net_trade_ratio": 0.1},
            "equity_pledge": {"symbol": "600519.SH", "effective_date": "2026-11-20", "pledge_ratio": 0.2},
            "share_float": {"symbol": "600519.SH", "ann_date": "2026-10-30", "float_ratio": 0.0},
        }
        leaked_row = {"symbol": "000001.SZ", "ann_date": as_of, "effective_date": "2026-11-27", "roe_ttm": 99.0}

        for ro_flag in (True, False):
            with self.subTest(readonly_views=ro_flag):
                pit_calls: dict[str, dict] = {}
                seen_objs.clear()

                class Fetcher:
                    readonly_backtest_views = ro_flag

                    def __call__(self, dataset, _settings=None, **kwargs):
                        if dataset == "realtime_quote":
                            return DataResult(
                                dataset="realtime_quote",
                                source="mock",
                                endpoint="qt",
                                requested_at=as_of_dt,
                                records=[
                                    {"symbol": "600519.SH", "last": 10.5},
                                    {"symbol": "000001.SZ", "last": 10.5},
                                ],
                            )
                        pit_calls[dataset] = dict(kwargs)
                        return DataResult(
                            dataset=dataset,
                            source="mock",
                            endpoint=dataset,
                            requested_at=as_of_dt,
                            records=[source_rows[dataset], leaked_row],
                        )

                run_check_exit("pit_exit_test", positions, as_of, strategy_registry=s_reg, fetcher=Fetcher())
                for ds_name in pit_ds_names:
                    if ro_flag:
                        self.assertEqual(pit_calls[ds_name].get("symbols"), ["600519.SH", "000001.SZ"])
                        self.assertIs(seen_objs[ds_name], source_rows[ds_name])
                    else:
                        self.assertNotIn("symbols", pit_calls[ds_name])
                        self.assertEqual(seen_objs[ds_name], source_rows[ds_name])
                        self.assertIsNot(seen_objs[ds_name], source_rows[ds_name])

                # 未声明 exit_datasets 时默认不预拉 6 张 PIT 表
                pit_calls.clear()
                seen_objs.clear()
                run_check_exit("pit_exit_default_skip", positions, as_of, strategy_registry=s_reg, fetcher=Fetcher())
                self.assertEqual(pit_calls, {})
                for ds_name in pit_ds_names:
                    self.assertIsNone(seen_objs[ds_name])


class TestDemoMomentumLiquidHotpathParity(unittest.TestCase):
    def _reference_screen_post_close(self, ctx: StrategyContext, params: dict) -> tuple[list[dict], list[dict]]:
        """保留优化前逐条全量构造 CheckEvidence 的参考实现用于严格等价对比。"""
        from collections import defaultdict

        stock_ds = ctx.dataset_result("stock_list")
        bar_ds = ctx.dataset_result("daily_bars")
        stock_src = stock_ds.source if stock_ds else None
        bar_src = bar_ds.source if bar_ds else None
        as_of_dt = datetime.combine(date.fromisoformat(ctx.as_of_date), time(15, 0), tzinfo=SHANGHAI)

        ret_map = ctx.factor_map("ret_20d")
        universe = list(ret_map.keys())
        if not universe:
            universe = [str(r["symbol"]) for r in ctx.stock_list() if r.get("symbol")]

        qualified = []
        rejected_buckets: dict[str, list[str]] = defaultdict(list)

        for sym in universe:
            checks: list[CheckEvidence] = []
            name = ctx.stock_name(sym)
            if params["exclude_st"]:
                if name is None:
                    checks.append(CheckEvidence("风险警示过滤", "missing", None, "非 ST / 退市整理股", "", "缺少股票名称，无法确认是否 ST 或退市风险股", stock_src, as_of_dt))
                elif "ST" in name.upper() or "退" in name:
                    checks.append(CheckEvidence("风险警示过滤", "failed", name, "非 ST / 退市整理股", "", f"名称含风险或退市标识（{name}）", stock_src, as_of_dt))
                else:
                    checks.append(CheckEvidence("风险警示过滤", "passed", name, "非 ST / 退市整理股", "", f"非 ST / 退市警示股（{name}）", stock_src, as_of_dt))
            else:
                checks.append(CheckEvidence("风险警示过滤", "passed", name or "未过滤", "未启用过滤", "", "未启用 ST 风险过滤", stock_src, as_of_dt))

            if params["exclude_bj"]:
                is_bj = sym.endswith(".BJ")
                checks.append(CheckEvidence("板块过滤", "failed" if is_bj else "passed", sym[-2:], "非 BJ", "", "参数 exclude_bj=True，排除北交所标的" if is_bj else "非北交所标的", stock_src, as_of_dt))

            latest = ctx.latest_bar(sym)
            close_px = None
            if latest is None or str(latest.get("trade_date")) != ctx.as_of_date or latest.get("close") is None:
                checks.append(CheckEvidence("最低股价", "missing", None, f">= {params['min_price']}", "CNY/share", f"截止日 {ctx.as_of_date} 缺少有效收盘价（可能停牌或数据未覆盖）", bar_src, as_of_dt))
            else:
                close_px = float(latest["close"])
                min_px = float(params["min_price"])
                passed_px = close_px >= min_px
                checks.append(CheckEvidence("最低股价", "passed" if passed_px else "failed", round(close_px, 4), f">= {min_px}", "CNY/share", f"收盘价 {close_px:.2f} 元 {'达到' if passed_px else '低于'} {min_px:.2f} 元门槛", bar_src, as_of_dt))

            fv_amt = ctx.factor("amount_mean_20d", sym)
            min_amt = float(params["min_amount_mean_20d"])
            if fv_amt is None or fv_amt.value is None:
                checks.append(CheckEvidence("20日均成交额", "missing", None, f">= {min_amt:.0f}", "CNY", fv_amt.missing_reason if fv_amt and fv_amt.missing_reason else "缺少 20 日均成交额因子", fv_amt.source if fv_amt else bar_src, fv_amt.as_of if fv_amt else as_of_dt))
            else:
                passed_amt = fv_amt.value >= min_amt
                checks.append(CheckEvidence("20日均成交额", "passed" if passed_amt else "failed", round(fv_amt.value, 2), f">= {min_amt:.0f}", "CNY", f"20日均成交额 {fv_amt.value / 1e8:.2f} 亿元 {'达到' if passed_amt else '低于'} {min_amt / 1e8:.2f} 亿元门槛", fv_amt.source, fv_amt.as_of))

            fv_ret = ctx.factor("ret_20d", sym)
            min_ret, max_ret = float(params["min_ret_20d"]), float(params["max_ret_20d"])
            if fv_ret is None or fv_ret.value is None:
                checks.append(CheckEvidence("20日复权收益率", "missing", None, f"[{min_ret}, {max_ret}]", "%", fv_ret.missing_reason if fv_ret and fv_ret.missing_reason else "缺少 20 日复权收益率因子", fv_ret.source if fv_ret else bar_src, fv_ret.as_of if fv_ret else as_of_dt))
            else:
                passed_ret = min_ret <= fv_ret.value <= max_ret
                checks.append(CheckEvidence("20日复权收益率", "passed" if passed_ret else "failed", round(fv_ret.value, 4), f"[{min_ret}, {max_ret}]", "%", f"20日复权收益 {fv_ret.value:.2f}% {'位于' if passed_ret else '超出'} [{min_ret}%, {max_ret}%]", fv_ret.source, fv_ret.as_of))

            fv_bias = ctx.factor("ma20_bias", sym)
            min_bias, max_bias = float(params["min_ma20_bias"]), float(params["max_ma20_bias"])
            if fv_bias is None or fv_bias.value is None:
                checks.append(CheckEvidence("20日均线乖离率", "missing", None, f"[{min_bias}, {max_bias}]", "%", fv_bias.missing_reason if fv_bias and fv_bias.missing_reason else "缺少 20 日均线乖离率因子", fv_bias.source if fv_bias else bar_src, fv_bias.as_of if fv_bias else as_of_dt))
            else:
                passed_bias = min_bias <= fv_bias.value <= max_bias
                checks.append(CheckEvidence("20日均线乖离率", "passed" if passed_bias else "failed", round(fv_bias.value, 4), f"[{min_bias}, {max_bias}]", "%", f"20日均线乖离 {fv_bias.value:.2f}% {'位于' if passed_bias else '超出'} [{min_bias}%, {max_bias}%]", fv_bias.source, fv_bias.as_of))

            if any(c.status == "missing" for c in checks):
                rejected_buckets["证据不足（缺数或停牌）"].append(sym)
                continue
            failed = [c for c in checks if c.status == "failed"]
            if failed:
                rejected_buckets[f"未通过:{failed[0].name}"].append(sym)
                continue
            score = round(fv_ret.value - 0.5 * abs(fv_bias.value), 6)
            qualified.append((score, sym, name, close_px, tuple(checks)))

        qualified.sort(key=lambda item: (-item[0], item[1]))
        limit = max(0, int(params["max_positions"]))
        kept = qualified[:limit]
        for _, sym, _, _, _ in qualified[limit:]:
            rejected_buckets["超出初选名额上限"].append(sym)

        cands = []
        for score, sym, name, close_px, checks in kept:
            max_entry = round(close_px * (1.0 + float(params["max_gap_up_pct"]) / 100.0), 2)
            ret_v = ctx.factor("ret_20d", sym)
            bias_v = ctx.factor("ma20_bias", sym)
            amt_v = ctx.factor("amount_mean_20d", sym)
            cands.append(
                {
                    "symbol": sym,
                    "name": name,
                    "action": "consider",
                    "score": score,
                    "summary": f"20日涨幅 {ret_v.value:.2f}%，乖离 {bias_v.value:.2f}%，均成交额 {amt_v.value / 1e8:.2f} 亿元，初选得分 {score:.2f}",
                    "checks": [c.to_dict() for c in checks],
                    "entry_condition": f"T+1 开盘或早盘回踩不高于 {max_entry:.2f} 元且未涨停可考虑",
                    "max_entry_price": max_entry,
                    "target_weight_pct": float(params["single_weight_pct"]),
                    "exit_rules": [
                        f"亏损达到 {params['stop_loss_pct']}% 止损退出",
                        f"盈利达到 +{params['take_profit_pct']}% 止盈退出",
                        "收盘有效跌破 20 日复权均线考虑退出",
                    ],
                    "reference_price": close_px,
                }
            )
        rejs = [
            {"reason": reason, "count": len(syms), "sample_symbols": list(syms[:5])}
            for reason, syms in sorted(rejected_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]
        return cands, rejs

    def test_demo_momentum_liquid_exact_parity_and_short_circuit_allocations(self) -> None:
        as_of = "2026-11-25"
        as_of_dt = datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI)
        fv_ok = lambda v, u: FactorValue.from_trusted(v, u, as_of=as_of_dt, source="backtest_pit")
        fv_miss = lambda u: FactorValue(value=None, unit=u, as_of=as_of_dt, source="backtest_pit", missing_reason="停牌缺数")

        # 覆盖所有分支，包括关键边界：*ST 且停牌必须归入「证据不足」而非「未通过:风险警示过滤」
        stocks = [
            ("600001.SH", "优胜甲", 12.0, 2.5e8, 18.0, 2.0, as_of),   # pass #1
            ("600002.SH", "优胜乙", 10.0, 2.0e8, 14.0, 4.0, as_of),   # pass #2
            ("600003.SH", "溢出丙", 15.0, 3.0e8, 10.0, 2.0, as_of),   # pass #3 -> overflow when max_positions=2
            ("600004.SH", "*ST活跃", 10.0, 2.0e8, 15.0, 2.0, as_of),  # fail: 风险警示过滤
            ("600005.SH", "*ST停牌", 10.0, None, None, 2.0, as_of),   # ST + missing -> 证据不足!
            ("920001.BJ", "北交活跃", 10.0, 2.0e8, 15.0, 2.0, as_of),  # fail: 板块过滤 when exclude_bj=True
            ("920002.BJ", "北交停牌", None, 2.0e8, 15.0, 2.0, "2026-11-24"),  # BJ + stale bar -> 证据不足!
            ("600006.SH", "低价股", 2.5, 2.0e8, 15.0, 2.0, as_of),     # fail: 最低股价
            ("600007.SH", "低量股", 10.0, 5.0e7, 15.0, 2.0, as_of),    # fail: 20日均成交额
            ("600008.SH", "超涨股", 10.0, 2.0e8, 45.0, 2.0, as_of),    # fail: 20日复权收益率
            ("600009.SH", "高乖离", 10.0, 2.0e8, 15.0, 12.0, as_of),   # fail: 20日均线乖离率
            ("600010.SH", None, 10.0, 2.0e8, 16.0, 1.0, as_of),        # missing name when exclude_st=True; pass when False!
        ]

        stock_list_rows = [{"symbol": s, "name": n} for s, n, *_ in stocks]
        stock_by_sym = {r["symbol"]: r for r in stock_list_rows}
        bars_by_sym = {
            s: [{"symbol": s, "trade_date": td, "close": px}]
            for s, _, px, _, _, _, td in stocks
            if px is not None
        }
        factor_values = {
            "amount_mean_20d": {s: (fv_ok(amt, "CNY") if amt is not None else fv_miss("CNY")) for s, _, _, amt, _, _, _ in stocks},
            "ret_20d": {s: (fv_ok(ret, "%") if ret is not None else fv_miss("%")) for s, _, _, _, ret, _, _ in stocks},
            "ma20_bias": {s: (fv_ok(bias, "%") if bias is not None else fv_miss("%")) for s, _, _, _, _, bias, _ in stocks},
        }
        datasets = {
            "stock_list": DataResult("stock_list", "backtest_pit", "m/sl", as_of_dt, as_of=as_of_dt),
            "daily_bars": DataResult("daily_bars", "backtest_pit", "m/db", as_of_dt, as_of=as_of_dt),
        }

        ctx = StrategyContext(
            as_of_date=as_of,
            stage="draft",
            strategy_id="demo_momentum_liquid",
            strategy_version="1.0.0",
            strategy_sha256="sha",
            uses_ai_evidence=False,
            stock_list_rows=stock_list_rows,
            stock_by_symbol=stock_by_sym,
            bars_by_symbol=bars_by_sym,
            quote_by_symbol={},
            snapshot_by_symbol={},
            metrics_by_symbol={},
            factor_values=factor_values,
            datasets=datasets,
            gaps=[],
            readonly_views=True,
        )

        for exclude_st, exclude_bj in ((True, True), (True, False), (False, False)):
            with self.subTest(exclude_st=exclude_st, exclude_bj=exclude_bj):
                params = {
                    **demo_momentum_liquid.META["params"],
                    "exclude_st": exclude_st,
                    "exclude_bj": exclude_bj,
                    "max_positions": 2,
                }
                ref_cands, ref_rejs = self._reference_screen_post_close(ctx, params)

                alloc_count = 0
                orig_cls = CheckEvidence

                def counting_check(*args, **kwargs):
                    nonlocal alloc_count
                    alloc_count += 1
                    return orig_cls(*args, **kwargs)

                with patch.object(demo_momentum_liquid, "CheckEvidence", side_effect=counting_check):
                    plan = demo_momentum_liquid.screen_post_close(ctx, params)

                self.assertEqual([c.to_dict() for c in plan.candidates], ref_cands)
                self.assertEqual([r.to_dict() for r in plan.rejected_summary], ref_rejs)
                # 仅对最终入选的 kept 候选（2 只）构造 CheckEvidence，绝不为被淘汰/溢出股票分配
                checks_per_kept = 6 if exclude_bj else 5
                self.assertEqual(alloc_count, len(plan.candidates) * checks_per_kept)

        # 验证 0 缺数场景下绝不输出 count=0 的空「证据不足」桶
        clean_ctx = StrategyContext(
            as_of_date=as_of,
            stage="draft",
            strategy_id="demo_momentum_liquid",
            strategy_version="1.0.0",
            strategy_sha256="sha",
            uses_ai_evidence=False,
            stock_list_rows=[{"symbol": "600001.SH", "name": "优胜甲"}],
            stock_by_symbol={"600001.SH": {"symbol": "600001.SH", "name": "优胜甲"}},
            bars_by_symbol={"600001.SH": [{"symbol": "600001.SH", "trade_date": as_of, "close": 12.0}]},
            quote_by_symbol={},
            snapshot_by_symbol={},
            metrics_by_symbol={},
            factor_values={
                "amount_mean_20d": {"600001.SH": fv_ok(2.5e8, "CNY")},
                "ret_20d": {"600001.SH": fv_ok(18.0, "%")},
                "ma20_bias": {"600001.SH": fv_ok(2.0, "%")},
            },
            datasets=datasets,
            gaps=[],
            readonly_views=True,
        )
        clean_plan = demo_momentum_liquid.screen_post_close(clean_ctx, dict(demo_momentum_liquid.META["params"]))
        self.assertEqual(len(clean_plan.candidates), 1)
        self.assertEqual(clean_plan.rejected_summary, [])


class TestCoreModulesPureStdlib(unittest.TestCase):
    def test_no_polars_imported_by_core_factors_strategies(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, core.models, factors, strategies, strategies.public.demo_momentum_liquid; "
                    "assert 'polars' not in sys.modules, 'polars leaked into core/factors/strategies'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
