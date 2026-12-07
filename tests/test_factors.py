"""独立因子库、依赖拓扑引擎与公开基础因子单元测试。"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from core.market import SHANGHAI
from core.models import DataResult, FactorValue
from factors import (
    FactorExecutionError,
    FactorRegistry,
    FactorRegistryError,
    FactorSpec,
    compute_factors,
    discover_factors,
)
from factors.registry import validate_meta


def _dummy_compute(ctx, universe):
    return {}


def _make_spec(
    fid: str,
    *,
    version: str = "1.0.0",
    visibility: str = "public",
    datasets: tuple[str, ...] = ("daily_bars",),
    fields: tuple[str, ...] = ("close",),
    warmup_days: int = 1,
    depends_on: tuple[str, ...] = (),
    unit: str = "%",
    compute=_dummy_compute,
) -> FactorSpec:
    return validate_meta(
        {
            "id": fid,
            "name": fid,
            "version": version,
            "visibility": visibility,
            "required_datasets": datasets,
            "required_fields": fields,
            "warmup_days": warmup_days,
            "depends_on": depends_on,
            "unit": unit,
            "description": f"desc {fid}",
        },
        compute,
    )


def _trading_dates(start: date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


class FactorValueTests(unittest.TestCase):
    def test_contract_validation_and_roundtrip(self) -> None:
        with self.assertRaises(ValueError):
            FactorValue(value=None, unit="%")
        with self.assertRaises(ValueError):
            FactorValue(value=None, unit="%", missing_reason="   ")
        for bad_val in (float("nan"), float("inf"), True, "1.0"):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    FactorValue(value=bad_val, unit="%")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FactorValue(value=1.0, unit="")

        dt = datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI)
        fv = FactorValue(
            value=12,
            unit="%",
            as_of=dt,
            source="local_history",
            details={"bars_used": 21},
        )
        self.assertIs(type(fv.value), float)
        restored = FactorValue.from_dict(fv.to_dict())
        self.assertEqual(restored, fv)

        fv_missing = FactorValue(value=None, unit="CNY", missing_reason="缺少数据")
        self.assertEqual(FactorValue.from_dict(fv_missing.to_dict()), fv_missing)


class FactorRegistryTests(unittest.TestCase):
    def test_discovery_version_override_and_validation(self) -> None:
        pub_reg = discover_factors()
        self.assertEqual(
            [s.id for s in pub_reg.list_factors()],
            [
                "amount_mean_20d",
                "book_to_market",
                "debt_to_assets",
                "deducted_ep_ttm",
                "earnings_cash_content_ttm",
                "equity_pledge_ratio",
                "holder_net_trade_ratio_90d",
                "holder_num_change_pct",
                "log_market_cap",
                "ma10_bias",
                "ma20_bias",
                "ma60_bias",
                "momentum_12_1",
                "moneyflow_net_inflow_rate",
                "pullback_high_10d",
                "ret_20d",
                "ret_5d",
                "revenue_growth_ttm",
                "roe_ttm",
                "top10_float_ratio",
                "turnover_mean_20d",
                "upcoming_float_unlock_ratio_90d",
                "volatility_20d",
                "volume_ratio_5d",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            priv_dir = Path(tmp) / "private_factors"
            priv_dir.mkdir()
            (priv_dir / "_helper.py").write_text("X = 1\n", encoding="utf-8")
            (priv_dir / "derived_momentum.py").write_text(
                (
                    "from core.models import FactorValue\n"
                    "META = {\n"
                    "    'id': 'ret_minus_bias',\n"
                    "    'name': '收益乖离差',\n"
                    "    'version': '1.0.0',\n"
                    "    'visibility': 'private',\n"
                    "    'required_datasets': (),\n"
                    "    'required_fields': (),\n"
                    "    'warmup_days': 1,\n"
                    "    'depends_on': ('ret_20d', 'ma20_bias'),\n"
                    "    'unit': '%',\n"
                    "    'description': 'derived',\n"
                    "}\n"
                    "def compute(ctx, universe):\n"
                    "    r = ctx.factor('ret_20d')\n"
                    "    b = ctx.factor('ma20_bias')\n"
                    "    out = {}\n"
                    "    for s in universe:\n"
                    "        if r[s].value is None or b[s].value is None:\n"
                    "            out[s] = FactorValue(value=None, unit='%', missing_reason=r[s].missing_reason or b[s].missing_reason)\n"
                    "        else:\n"
                    "            out[s] = FactorValue(value=r[s].value - b[s].value, unit='%')\n"
                    "    return out\n"
                ),
                encoding="utf-8",
            )
            reg = discover_factors(private_dir=priv_dir)
            self.assertIn("ret_minus_bias", [s.id for s in reg.list_factors(visibility="private")])
            self.assertEqual(reg.calculation_order(["ret_minus_bias"]), ["ma20_bias", "ret_20d", "ret_minus_bias"])
            self.assertEqual(reg.warmup_days(["ret_minus_bias"]), 21)
            self.assertEqual(reg.required_data(["ret_minus_bias"]), {"daily_bars": ("adj_factor", "close")})

            # Version checks: equal version fails, higher version overrides
            with self.assertRaises(FactorRegistryError):
                reg.register(_make_spec("ret_20d", version="1.0"))
            reg.register(_make_spec("ret_20d", version="1.1.0", visibility="private"))
            self.assertEqual(reg.require("ret_20d").version, "1.1.0")

            # Visibility mismatch rejected
            bad_priv = Path(tmp) / "bad_priv"
            bad_priv.mkdir()
            (bad_priv / "wrong_vis.py").write_text(
                (
                    "META = {'id': 'x_bad', 'name': 'x', 'version': '1.0.0', 'visibility': 'public',\n"
                    "        'required_datasets': (), 'required_fields': (), 'warmup_days': 1,\n"
                    "        'depends_on': (), 'unit': '%', 'description': 'x'}\n"
                    "def compute(ctx, universe): return {}\n"
                ),
                encoding="utf-8",
            )
            with self.assertRaises(FactorRegistryError):
                discover_factors(private_dir=bad_priv)

        # Invalid meta checks
        with self.assertRaises(FactorRegistryError):
            validate_meta({"id": "missing_keys"}, _dummy_compute)
        with self.assertRaises(FactorRegistryError):
            _make_spec("bad_ds", datasets=("unknown_ds",), fields=())
        with self.assertRaises(FactorRegistryError):
            _make_spec("bad_warmup", warmup_days=0)
        with self.assertRaises(FactorRegistryError):
            _make_spec("bad_field", datasets=("daily_bars",), fields=("turnover_rate",))

    def test_topology_warmup_and_cycle_rejection(self) -> None:
        reg = FactorRegistry()
        reg.register(_make_spec("a", warmup_days=21))
        reg.register(_make_spec("b", warmup_days=10, depends_on=("a",)))
        reg.register(_make_spec("c", warmup_days=6, depends_on=("b",)))
        self.assertEqual(reg.calculation_order(["c"]), ["a", "b", "c"])
        self.assertEqual(reg.warmup_days(["c"]), 35)

        diamond = FactorRegistry()
        diamond.register(_make_spec("a", warmup_days=5))
        diamond.register(_make_spec("b", warmup_days=15, depends_on=("a",)))
        diamond.register(_make_spec("c", warmup_days=20, depends_on=("a",)))
        diamond.register(_make_spec("d", warmup_days=1, depends_on=("b", "c")))
        self.assertEqual(diamond.calculation_order(["d"]), ["a", "b", "c", "d"])
        self.assertEqual(diamond.warmup_days(["d"]), 24)

        with self.assertRaises(FactorRegistryError):
            _make_spec("self_loop", depends_on=("self_loop",))

        cyc = FactorRegistry()
        cyc.register(_make_spec("x", depends_on=("z",)))
        cyc.register(_make_spec("y", depends_on=("x",)))
        with self.assertRaises(FactorRegistryError):
            cyc.register(_make_spec("z", depends_on=("y",)))
        with self.assertRaises(FactorRegistryError):
            cyc.calculation_order(["x"])

        with self.assertRaises(FactorRegistryError):
            reg.calculation_order(["not_exist"])


class FactorEngineTests(unittest.TestCase):
    def _build_bars(self, symbol: str, dates: list[str], *, ex_idx: int = 10) -> list[dict]:
        rows: list[dict] = []
        for idx, d in enumerate(dates):
            if idx < ex_idx:
                close = 10.0
                adj = 1.0
            else:
                # 除权跳变 1.0 -> 1.25，同时原价从 10.0 回落到 8.0，末日 8.8 (+10% 复权收益)
                adj = 1.25
                close = 8.0 if idx < len(dates) - 1 else 8.8
            rows.append(
                {
                    "symbol": symbol,
                    "trade_date": d,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 1000.0,
                    "amount": float((idx + 1) * 1000.0),
                    "adj_factor": adj,
                }
            )
        return rows

    def test_hand_calculations_and_scale_invariance(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        as_of = dates[-1]
        bars = self._build_bars("600000.SH", dates)

        def fake_fetcher(dataset, settings, **kwargs):
            self.assertEqual(dataset, "daily_bars")
            return DataResult(
                dataset="daily_bars",
                source="local_history",
                endpoint="mock",
                requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                records=bars,
            )

        res = compute_factors(
            ["ret_20d", "amount_mean_20d", "ma20_bias"],
            ["600000.SH"],
            as_of,
            fetcher=fake_fetcher,
        )
        self.assertEqual(res.warmup_days, 21)
        ret_fv = res.values["ret_20d"]["600000.SH"]
        amt_fv = res.values["amount_mean_20d"]["600000.SH"]
        bias_fv = res.values["ma20_bias"]["600000.SH"]

        # ret_20d: (8.8 * 1.25) / (10.0 * 1.0) - 1 = 11.0 / 10.0 - 1 = +10.0%
        self.assertAlmostEqual(ret_fv.value, 10.0, places=9)
        self.assertEqual(ret_fv.unit, "%")
        self.assertEqual(ret_fv.source, "local_history")
        self.assertEqual(ret_fv.details["bars_used"], 21)

        # amount_mean_20d: bars[-20:] have amounts 2000..21000 => mean = 11500
        self.assertAlmostEqual(amt_fv.value, 11500.0, places=9)
        self.assertEqual(amt_fv.unit, "CNY")

        # ma20_bias: 19 days of 10.0 (9*10*1 + 10*8*1.25) + 1 day of 11.0 => sum = 201.0, ma20 = 10.05
        expected_bias = (11.0 / 10.05 - 1.0) * 100.0
        self.assertAlmostEqual(bias_fv.value, expected_bias, places=9)

        # Scale invariance: multiply all adj_factor by 10.0
        scaled_bars = [{**r, "adj_factor": r["adj_factor"] * 10.0} for r in bars]
        res_scaled = compute_factors(
            ["ret_20d", "ma20_bias"],
            ["600000.SH"],
            as_of,
            fetcher=lambda *a, **kw: DataResult(
                dataset="daily_bars",
                source="local_history",
                endpoint="mock",
                requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                records=scaled_bars,
            ),
        )
        self.assertAlmostEqual(res_scaled.values["ret_20d"]["600000.SH"].value, ret_fv.value, places=9)
        self.assertAlmostEqual(res_scaled.values["ma20_bias"]["600000.SH"].value, bias_fv.value, places=9)

    def test_missing_data_anti_lookahead_and_derived_dependency_guard(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 23)
        as_of = dates[20]  # 21 bars up to as_of; dates[21], dates[22] are future bars!
        bars_short = self._build_bars("600000.SH", dates[6:21])
        bars_null_amt = self._build_bars("000001.SZ", dates[:21])
        bars_null_amt[-3]["amount"] = None
        bars_suspended = self._build_bars("688981.SH", dates[:20])  # latest date < as_of
        bars_future = self._build_bars("300750.SZ", dates)  # includes future dates[21], dates[22]

        all_bars = bars_short + bars_null_amt + bars_suspended + bars_future
        future_only_bars = [dict(r) for r in bars_future if r["trade_date"] <= as_of]

        def fake_fetcher(dataset, settings, **kwargs):
            return DataResult(
                dataset="daily_bars",
                source="local_history",
                endpoint="mock",
                requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                records=all_bars,
            )

        res = compute_factors(
            ["ret_20d", "amount_mean_20d"],
            ["600000.SH", "000001.SZ", "688981.SH", "300750.SZ", "920000.BJ"],
            as_of,
            fetcher=fake_fetcher,
        )

        # Insufficient bars -> None + reason
        self.assertIsNone(res.values["ret_20d"]["600000.SH"].value)
        self.assertIn("不足", res.values["ret_20d"]["600000.SH"].missing_reason or "")
        # Null amount -> None + reason
        self.assertIsNone(res.values["amount_mean_20d"]["000001.SZ"].value)
        self.assertIn("成交额缺失", res.values["amount_mean_20d"]["000001.SZ"].missing_reason or "")
        # Suspended on as_of -> None + reason
        self.assertIsNone(res.values["ret_20d"]["688981.SH"].value)
        self.assertIn("停牌", res.values["ret_20d"]["688981.SH"].missing_reason or "")
        # No bars at all -> None + reason
        self.assertIsNone(res.values["ret_20d"]["920000.BJ"].value)

        # Future bars truncated strictly at as_of_date
        res_clean = compute_factors(
            ["ret_20d", "amount_mean_20d"],
            ["300750.SZ"],
            as_of,
            fetcher=lambda *a, **kw: DataResult(
                dataset="daily_bars",
                source="local_history",
                endpoint="mock",
                requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                records=future_only_bars,
            ),
        )
        self.assertEqual(
            res.values["ret_20d"]["300750.SZ"].value,
            res_clean.values["ret_20d"]["300750.SZ"].value,
        )
        self.assertEqual(
            res.values["amount_mean_20d"]["300750.SZ"].value,
            res_clean.values["amount_mean_20d"]["300750.SZ"].value,
        )

        # Derived factor accessing undeclared dependency raises FactorExecutionError
        reg = FactorRegistry()
        for spec in discover_factors().list_factors():
            reg.register(spec)
        reg.register(
            _make_spec(
                "sneaky_factor",
                datasets=(),
                fields=(),
                depends_on=(),
                compute=lambda ctx, uni: {s: ctx.factor("ret_20d")[s] for s in uni},
            )
        )
        with self.assertRaises(FactorExecutionError):
            compute_factors(["sneaky_factor"], ["600000.SH"], as_of, registry=reg, fetcher=fake_fetcher)

        # Derived factor propagates missing_reason, and engine fills missing symbol outputs
        reg2 = FactorRegistry()
        for spec in discover_factors().list_factors():
            reg2.register(spec)
        reg2.register(
            _make_spec(
                "partial_return",
                datasets=(),
                fields=(),
                depends_on=("ret_20d",),
                compute=lambda ctx, uni: {
                    "600000.SH": FactorValue(
                        value=None,
                        unit="%",
                        missing_reason=f"前置缺失: {ctx.factor('ret_20d')['600000.SH'].missing_reason}",
                    )
                },
            )
        )
        res_dep = compute_factors(
            ["partial_return"],
            ["600000.SH", "300750.SZ"],
            as_of,
            registry=reg2,
            fetcher=fake_fetcher,
        )
        self.assertIn("前置缺失", res_dep.values["partial_return"]["600000.SH"].missing_reason or "")
        self.assertIsNone(res_dep.values["partial_return"]["300750.SZ"].value)
        self.assertIn("未返回", res_dep.values["partial_return"]["300750.SZ"].missing_reason or "")

    def test_new_public_factors_hand_calculations_and_missing_guards(self) -> None:
        dates = _trading_dates(date(2026, 11, 1), 10)
        as_of = dates[-1]
        # Build 10 bars: first 5 days close=10, vol=1000; next 4 days close=10, vol=1000; last day close=11 (adj=1.25 vs 1.0 split on idx=5? Keep adj=1.0 for clean math)
        bars_ok = []
        for idx, d in enumerate(dates):
            px = 10.0 if idx < 9 else 11.0
            vol = 1000.0 if idx < 9 else 2500.0
            bars_ok.append(
                {
                    "symbol": "600000.SH",
                    "trade_date": d,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "volume": vol,
                    "amount": px * vol,
                    "adj_factor": 1.0,
                }
            )
        bars_zero_vol = [{**b, "symbol": "000001.SZ", "volume": 0.0} for b in bars_ok]

        def fake_fetcher(dataset, settings, **kwargs):
            if dataset == "daily_bars":
                return DataResult(
                    dataset="daily_bars",
                    source="local_history",
                    endpoint="/bars",
                    requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                    records=bars_ok + bars_zero_vol,
                )
            if dataset == "stock_moneyflow":
                self.assertEqual(kwargs.get("trade_date"), as_of)
                return DataResult(
                    dataset="stock_moneyflow",
                    source="tushare",
                    endpoint="moneyflow_dc",
                    requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                    records=[
                        {
                            "symbol": "600000.SH",
                            "trade_date": as_of,
                            "net_inflow": 25000000.0,
                            "net_inflow_rate": 4.5,
                            "elg_net_inflow": 18000000.0,
                            "lg_net_inflow": 7000000.0,
                        },
                        {
                            "symbol": "000001.SZ",
                            "trade_date": dates[-2],  # stale date must NOT match as_of
                            "net_inflow": 1000000.0,
                            "net_inflow_rate": 1.0,
                        },
                    ],
                )
            raise AssertionError(f"unexpected dataset {dataset}")

        res = compute_factors(
            ["ret_5d", "ma10_bias", "volume_ratio_5d", "moneyflow_net_inflow_rate"],
            ["600000.SH", "000001.SZ"],
            as_of,
            fetcher=fake_fetcher,
        )
        # ret_5d: (11 / 10 - 1) * 100 = 10.0%
        self.assertAlmostEqual(res.values["ret_5d"]["600000.SH"].value, 10.0, places=9)
        # ma10_bias: 9*10 + 1*11 = 101 => ma10 = 10.1 => (11/10.1 - 1)*100
        self.assertAlmostEqual(res.values["ma10_bias"]["600000.SH"].value, (11.0 / 10.1 - 1.0) * 100.0, places=9)
        # volume_ratio_5d: 2500 / 1000 = 2.5
        self.assertAlmostEqual(res.values["volume_ratio_5d"]["600000.SH"].value, 2.5, places=9)
        # moneyflow_net_inflow_rate: 4.5%, net_inflow_cny = 25_000_000
        mf_ok = res.values["moneyflow_net_inflow_rate"]["600000.SH"]
        self.assertAlmostEqual(mf_ok.value, 4.5, places=9)
        self.assertEqual(mf_ok.details["net_inflow_cny"], 25000000.0)

        # Zero prior volume & stale moneyflow date both explicitly report missing_reason
        self.assertIsNone(res.values["volume_ratio_5d"]["000001.SZ"].value)
        self.assertIn("非正", res.values["volume_ratio_5d"]["000001.SZ"].missing_reason or "")
        self.assertIsNone(res.values["moneyflow_net_inflow_rate"]["000001.SZ"].value)
        self.assertIn("不一致", res.values["moneyflow_net_inflow_rate"]["000001.SZ"].missing_reason or "")

    def test_new_price_valuation_and_pit_financial_factors_hand_check_and_anti_lookahead(self) -> None:
        import math

        dates = _trading_dates(date(2026, 8, 1), 65)
        as_of = dates[-1]
        bars_a = []
        for idx, d in enumerate(dates):
            # First 59 days close=10.0, high=10.0; day -5 has high=12.0; last day close=10.8 (pullback = (10.8/12 - 1)*100 = -10.0%)
            c = 10.8 if idx == len(dates) - 1 else 10.0
            h = 12.0 if idx == len(dates) - 5 else c
            bars_a.append(
                {
                    "symbol": "600519.SH",
                    "trade_date": d,
                    "open": c,
                    "high": h,
                    "low": c,
                    "close": c,
                    "volume": 1000.0,
                    "amount": 10000.0,
                    "adj_factor": 1.0,
                }
            )
        bars_b = [{**b, "symbol": "000001.SZ"} for b in bars_a]

        def fake_fetcher(dataset, settings, **kwargs):
            now_dt = datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)
            if dataset == "daily_bars":
                return DataResult(dataset=dataset, source="local_history", endpoint="/b", requested_at=now_dt, records=bars_a + bars_b)
            if dataset == "daily_metrics":
                return DataResult(
                    dataset=dataset,
                    source="tushare",
                    endpoint="daily_basic",
                    requested_at=now_dt,
                    records=[
                        {"symbol": "600519.SH", "trade_date": as_of, "pb": 4.0, "total_mv": 1000.0},
                        {"symbol": "000001.SZ", "trade_date": as_of, "pb": -1.0, "total_mv": 500.0},
                    ],
                )
            if dataset == "financial_ttm":
                return DataResult(
                    dataset=dataset,
                    source="tushare",
                    endpoint="fin",
                    requested_at=now_dt,
                    records=[
                        {
                            "symbol": "600519.SH",
                            "trade_date": as_of,
                            "report_period": "2026-09-30",
                            "ann_date": dates[-5],
                            "deducted_profit_ttm": 80.0,
                            "net_profit_attr_p_ttm": 80.0,
                            "ocf_ttm": 96.0,
                            "roe_ttm": 25.0,
                            "revenue_yoy": 12.5,
                            "debt_to_assets": 18.0,
                            "earnings_cash_content_ttm": 1.2,
                        },
                        {
                            # Same-day announcement MUST be blocked by FactorEngine PIT filter
                            "symbol": "000001.SZ",
                            "trade_date": as_of,
                            "report_period": "2026-09-30",
                            "ann_date": as_of,
                            "deducted_profit_ttm": 50.0,
                            "roe_ttm": 15.0,
                            "revenue_yoy": 10.0,
                            "debt_to_assets": 50.0,
                            "earnings_cash_content_ttm": 1.0,
                        },
                    ],
                )
            raise AssertionError(f"unexpected {dataset}")

        res = compute_factors(
            [
                "ma60_bias",
                "volatility_20d",
                "pullback_high_10d",
                "book_to_market",
                "log_market_cap",
                "deducted_ep_ttm",
                "roe_ttm",
                "earnings_cash_content_ttm",
                "revenue_growth_ttm",
                "debt_to_assets",
            ],
            ["600519.SH", "000001.SZ"],
            as_of,
            fetcher=fake_fetcher,
        )
        # ma60: (59*10 + 10.8)/60 = 10.013333...
        expected_ma60_bias = (10.8 / ((59 * 10.0 + 10.8) / 60.0) - 1.0) * 100.0
        self.assertAlmostEqual(res.values["ma60_bias"]["600519.SH"].value, expected_ma60_bias, places=5)
        self.assertAlmostEqual(res.values["pullback_high_10d"]["600519.SH"].value, -10.0, places=5)
        self.assertGreater(res.values["volatility_20d"]["600519.SH"].value, 0.0)
        self.assertAlmostEqual(res.values["book_to_market"]["600519.SH"].value, 0.25, places=6)
        self.assertAlmostEqual(res.values["log_market_cap"]["600519.SH"].value, math.log(1000.0), places=5)
        self.assertAlmostEqual(res.values["deducted_ep_ttm"]["600519.SH"].value, 8.0, places=6)
        self.assertAlmostEqual(res.values["roe_ttm"]["600519.SH"].value, 25.0, places=6)
        self.assertAlmostEqual(res.values["earnings_cash_content_ttm"]["600519.SH"].value, 1.2, places=6)
        self.assertAlmostEqual(res.values["revenue_growth_ttm"]["600519.SH"].value, 12.5, places=6)
        self.assertAlmostEqual(res.values["debt_to_assets"]["600519.SH"].value, 18.0, places=6)

        # Negative PB and same-day PIT financial record must explicitly be None with missing_reason
        self.assertIsNone(res.values["book_to_market"]["000001.SZ"].value)
        self.assertIsNone(res.values["deducted_ep_ttm"]["000001.SZ"].value)
        self.assertIsNone(res.values["roe_ttm"]["000001.SZ"].value)

    def test_turnover_mean_20d_and_cross_sectional_preprocess(self) -> None:
        from datetime import date, timedelta
        import math
        from factors.preprocess import (
            mad_winsorize_map,
            ols_neutralize_map,
            preprocess_cross_section,
            zscore_map,
        )

        # 1. 验证 turnover_mean_20d：20 日完整有效 -> 精确均值；缺 1 日停牌或 0 换手 -> 显式缺数绝不填零
        days: list[str] = []
        cur = date(2026, 3, 2)
        while len(days) < 20:
            if cur.weekday() < 5:
                days.append(cur.isoformat())
            cur += timedelta(days=1)
        as_of = days[-1]

        dm_calls: list[str] = []

        def fake_fetcher(dataset, _settings, **_kwargs):
            if dataset == "trade_calendar":
                return DataResult(
                    dataset="trade_calendar",
                    source="mock",
                    endpoint="cal",
                    requested_at=datetime(2026, 4, 1, 15, 0, tzinfo=SHANGHAI),
                    records=[{"trade_date": d} for d in days],
                )
            if dataset == "daily_metrics":
                td = str(_kwargs["trade_date"])
                dm_calls.append(td)
                idx = days.index(td)
                recs = [
                    # 600519: 20 天连续有效换手 1.0, 2.0, ..., 20.0 -> 均值 10.5%
                    {"symbol": "600519.SH", "trade_date": td, "turnover_rate": float(idx + 1)},
                ]
                # 000001: 第 10 天停牌缺失
                if idx != 10:
                    recs.append({"symbol": "000001.SZ", "trade_date": td, "turnover_rate": 2.0})
                # 000002: 当日换手为 0（停牌占位）
                recs.append({"symbol": "000002.SZ", "trade_date": td, "turnover_rate": 0.0 if idx == 19 else 3.0})
                return DataResult(
                    dataset="daily_metrics",
                    source="mock_dm",
                    endpoint="daily_basic",
                    requested_at=datetime(2026, 4, 1, 15, 0, tzinfo=SHANGHAI),
                    records=recs,
                )
            raise AssertionError(f"unexpected dataset: {dataset}")

        res = compute_factors(
            ["turnover_mean_20d"],
            ["600519.SH", "000001.SZ", "000002.SZ"],
            as_of,
            fetcher=fake_fetcher,
        )
        self.assertEqual(len(dm_calls), 20)
        fv_ok = res.values["turnover_mean_20d"]["600519.SH"]
        self.assertAlmostEqual(fv_ok.value, 10.5, places=6)
        self.assertEqual(fv_ok.unit, "%")
        # 停牌缺日与零换手必须显式返回 None + missing_reason
        self.assertIsNone(res.values["turnover_mean_20d"]["000001.SZ"].value)
        self.assertIn("缺失", res.values["turnover_mean_20d"]["000001.SZ"].missing_reason)
        self.assertIsNone(res.values["turnover_mean_20d"]["000002.SZ"].value)

        # 2. 验证 3×MAD -> 行业+ln(总市值) OLS 中性化 -> 样本标准差 Z-Score
        raw = {
            "A1": 2.0, "A2": 4.0, "A3": 6.0, "A4": 8.0, "A5": 500.0,  # A5 为极端离群值
            "B1": 10.0, "B2": 14.0, "B3": 18.0, "B4": 22.0, "B5": 26.0,
            "C_MISSING_VAL": None,
            "C_MISSING_IND": 12.0,
            "C_MISSING_MV": 12.0,
        }
        inds = {
            "A1": "银行", "A2": "银行", "A3": "银行", "A4": "银行", "A5": "银行",
            "B1": "电子", "B2": "电子", "B3": "电子", "B4": "电子", "B5": "电子",
            "C_MISSING_VAL": "电子",
            "C_MISSING_IND": None,
            "C_MISSING_MV": "银行",
        }
        mvs = {
            "A1": 1e10, "A2": 2e10, "A3": 4e10, "A4": 8e10, "A5": 16e10,
            "B1": 1e10, "B2": 3e10, "B3": 5e10, "B4": 9e10, "B5": 20e10,
            "C_MISSING_VAL": 5e10,
            "C_MISSING_IND": 5e10,
            "C_MISSING_MV": None,
        }

        w_map = mad_winsorize_map({k: v for k, v in raw.items() if v is not None}, n=3.0, scale=1.4826)
        self.assertLess(w_map["A5"], 100.0)

        log_mvs = {k: math.log(v) for k, v in mvs.items() if v is not None}
        neu = ols_neutralize_map(w_map, industries=inds, log_mv=log_mvs, neutralize_industry=True, neutralize_size=True)
        # 缺失行业或市值的标的必须被剔除，绝不填零
        self.assertNotIn("C_MISSING_VAL", neu)
        self.assertNotIn("C_MISSING_IND", neu)
        self.assertNotIn("C_MISSING_MV", neu)
        self.assertEqual(len(neu), 10)
        # 验证组内均值严格为 0（行业中性）
        self.assertAlmostEqual(sum(neu[k] for k in ("A1", "A2", "A3", "A4", "A5")), 0.0, places=9)
        self.assertAlmostEqual(sum(neu[k] for k in ("B1", "B2", "B3", "B4", "B5")), 0.0, places=9)
        # 验证与 ln(total_mv) 内积严格为 0（市值中性）
        dot_sz = sum(neu[k] * log_mvs[k] for k in neu)
        self.assertAlmostEqual(dot_sz, 0.0, places=9)

        # 验证样本标准差 Z-Score（均值=0, 样本标准差 ddof=1 严格为 1）
        z = preprocess_cross_section(raw, industries=inds, total_mv=mvs)
        self.assertEqual(len(z), 10)
        mean_z = sum(z.values()) / len(z)
        std_z = math.sqrt(sum((v - mean_z) ** 2 for v in z.values()) / (len(z) - 1))
        self.assertAlmostEqual(mean_z, 0.0, places=10)
        self.assertAlmostEqual(std_z, 1.0, places=10)

    def test_factors_package_does_not_import_polars(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, factors; assert 'polars' not in sys.modules"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
