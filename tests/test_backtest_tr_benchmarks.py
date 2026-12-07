"""全收益宽基基准（.CSI）归一化、回填、对比口径与隔离性单元测试。"""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import polars as pl

from backtest.backfill import (
    DEFAULT_BENCHMARK_INDICES,
    _normalize_board_or_benchmark_code,
    aux_dir,
    backfill_board_index_bars_dc,
)
from backtest.metrics import (
    DEFAULT_COMPARISON_BENCHMARKS,
    PRICE_INDEX_RETURN_BASIS_NOTE,
    TOTAL_RETURN_INDEX_RETURN_BASIS_NOTE,
    TRADING_DAYS_PER_YEAR,
    BacktestNavPoint,
    compute_backtest_metrics,
    compute_benchmark_comparisons,
)
from core.config import load_settings
from core.market import SHANGHAI
from core.models import DataResult
from entry.workspace import init_workspace


class TestTotalReturnBenchmarks(unittest.TestCase):
    def test_csi_normalization_and_default_constants(self) -> None:
        self.assertEqual(_normalize_board_or_benchmark_code("h00300.csi"), "H00300.CSI")
        self.assertEqual(_normalize_board_or_benchmark_code(" H00852.CSI "), "H00852.CSI")
        self.assertEqual(_normalize_board_or_benchmark_code("000300.sh"), "000300.SH")
        with self.assertRaises(ValueError):
            _normalize_board_or_benchmark_code("BAD.UNKNOWN")

        for code in ("000300.SH", "000852.SH", "000688.SH", "000905.SH", "H00300.CSI", "H00852.CSI", "H00905.CSI"):
            self.assertIn(code, DEFAULT_BENCHMARK_INDICES)

        self.assertEqual(
            DEFAULT_COMPARISON_BENCHMARKS,
            (
                ("000300.SH", "沪深300"),
                ("000852.SH", "中证1000"),
                ("000688.SH", "科创50"),
                ("H00300.CSI", "沪深300全收益"),
                ("H00852.CSI", "中证1000全收益"),
            ),
        )

    def test_backfill_board_index_bars_csi_with_mock_fetcher_and_tushare_http(self) -> None:
        days = ["2026-01-05", "2026-01-06", "2026-01-07"]
        now_dt = datetime(2026, 1, 7, 16, 0, tzinfo=SHANGHAI)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            settings = load_settings(ws)

            calls: list[dict] = []

            def fake_fetcher(dataset: str, _settings, **kwargs) -> DataResult:
                calls.append({"dataset": dataset, **kwargs})
                sym = kwargs.get("symbol")
                if sym == "H00300.CSI":
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="index_daily",
                        requested_at=now_dt,
                        received_at=now_dt,
                        as_of=None,
                        records=[
                            {
                                "board_code": "h00300.csi",
                                "trade_date": "2026-01-05",
                                "open": None,
                                "high": None,
                                "low": None,
                                "close": 6000.0,
                                "prev_close": 5950.0,
                                "pct_change": 0.8403,
                            },
                            {
                                "board_code": "H00300.CSI",
                                "trade_date": "2026-01-06",
                                "open": None,
                                "high": None,
                                "low": None,
                                "close": 6060.0,
                                "prev_close": 6000.0,
                                "pct_change": 1.0,
                            },
                            {
                                "board_code": "H00300.CSI",
                                "trade_date": "2026-01-07",
                                "open": None,
                                "high": None,
                                "low": None,
                                "close": 6030.0,
                                "prev_close": 6060.0,
                                "pct_change": -0.495,
                            },
                        ],
                    )
                return DataResult(
                    dataset=dataset,
                    source="mock",
                    endpoint="dc_daily",
                    requested_at=now_dt,
                    received_at=now_dt,
                    as_of=None,
                    records=[],
                )

            summary = backfill_board_index_bars_dc(
                settings,
                days,
                benchmark_indices=("H00300.CSI",),
                include_dc=False,
                fetcher=fake_fetcher,
            )
            self.assertEqual(summary["benchmarks_fetched"], ["H00300.CSI"])
            self.assertEqual(summary["rows_written"], 3)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["symbol"], "H00300.CSI")

            part = aux_dir(settings) / "board_index_bars" / "year=2026.parquet"
            self.assertTrue(part.is_file())
            df = pl.read_parquet(part)
            self.assertEqual(df.height, 3)
            self.assertEqual(df["board_code"].to_list(), ["H00300.CSI"] * 3)
            self.assertEqual(df["close"].to_list(), [6000.0, 6060.0, 6030.0])
            self.assertEqual(df.schema["open"], pl.Float64)
            self.assertEqual(df.schema["close"], pl.Float64)

            # 增量跳过：覆盖到 2026-01-07 后再次运行不重复拉取
            summary_skip = backfill_board_index_bars_dc(
                settings,
                days,
                benchmark_indices=("H00300.CSI",),
                include_dc=False,
                fetcher=fake_fetcher,
            )
            self.assertEqual(summary_skip["benchmarks_fetched"], [])
            self.assertEqual(len(calls), 1)

            # 直接走 Tushare index_daily HTTP 路径（通过 mock http 与虚拟 token，无真实网络请求）
            (ws / ".env").write_text("TUSHARE_TOKEN=dummy_test_token\n", encoding="utf-8")
            settings_ts = load_settings(ws)
            http_payloads: list[dict] = []

            def fake_http(url: str, *, method: str = "GET", headers=None, body=None, timeout=None, **_extra):
                payload = json.loads(body.decode("utf-8")) if isinstance(body, (bytes, bytearray)) else {}
                http_payloads.append(payload)
                resp = {
                    "code": 0,
                    "msg": "",
                    "data": {
                        "fields": [
                            "ts_code",
                            "trade_date",
                            "open",
                            "high",
                            "low",
                            "close",
                            "pre_close",
                            "pct_chg",
                            "vol",
                            "amount",
                        ],
                        "items": [
                            ["H00852.CSI", "20260105", None, None, None, 7500.0, 7450.0, 0.6711, None, None],
                            ["H00852.CSI", "20260107", None, None, None, 7650.0, 7580.0, 0.9235, 100.0, 200.0],
                        ],
                    },
                }
                return json.dumps(resp).encode("utf-8"), now_dt

            ts_summary = backfill_board_index_bars_dc(
                settings_ts,
                days,
                benchmark_indices=("H00852.CSI",),
                include_dc=False,
                fetcher=None,
                http=fake_http,
            )
            self.assertEqual(ts_summary["benchmarks_fetched"], ["H00852.CSI"])
            self.assertEqual(http_payloads[0]["api_name"], "index_daily")
            self.assertEqual(http_payloads[0]["params"]["ts_code"], "H00852.CSI")

            df_after = pl.read_parquet(part).filter(pl.col("board_code") == "H00852.CSI").sort("trade_date")
            self.assertEqual(df_after.height, 2)
            self.assertEqual(df_after["close"].to_list(), [7500.0, 7650.0])
            self.assertEqual(df_after["volume"].to_list(), [None, 10_000.0])
            self.assertEqual(df_after["amount"].to_list(), [None, 200_000.0])

            # 宽基价格指数（000300.SH / 000852.SH / 000905.SH）同样可通过 Tushare index_daily 稳定入库
            price_payloads: list[dict] = []

            def fake_price_http(url: str, *, method: str = "GET", headers=None, body=None, timeout=None, **_extra):
                payload = json.loads(body.decode("utf-8")) if isinstance(body, (bytes, bytearray)) else {}
                price_payloads.append(payload)
                code = payload["params"]["ts_code"]
                resp = {
                    "code": 0,
                    "msg": "",
                    "data": {
                        "fields": ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"],
                        "items": [
                            [code, "20260105", 4000.0, 4020.0, 3980.0, 4010.0, 3995.0, 0.3755, 1000.0, 5000.0],
                            [code, "20260107", 4010.0, 4050.0, 4005.0, 4040.0, 4010.0, 0.7481, 1200.0, 6000.0],
                        ],
                    },
                }
                return json.dumps(resp).encode("utf-8"), now_dt

            price_summary = backfill_board_index_bars_dc(
                settings_ts,
                days,
                benchmark_indices=("000300.SH", "000852.SH", "000905.SH"),
                include_dc=False,
                fetcher=None,
                http=fake_price_http,
            )
            self.assertEqual(price_summary["benchmarks_fetched"], ["000300.SH", "000852.SH", "000905.SH"])
            self.assertEqual([p["api_name"] for p in price_payloads], ["index_daily", "index_daily", "index_daily"])
            df_px = pl.read_parquet(part)
            for idx_code in ("000300.SH", "000852.SH", "000905.SH"):
                sub = df_px.filter(pl.col("board_code") == idx_code).sort("trade_date")
                self.assertEqual(sub.height, 2)
                self.assertEqual(sub["close"].to_list(), [4010.0, 4040.0])

            # 在线源均失败而 router 回退 local_history 时，回填不得误将本地旧库计为新拉取成功
            from unittest.mock import patch

            with patch(
                "backtest.backfill.data_fetch",
                return_value=DataResult(
                    dataset="board_index_bars",
                    source="local_history",
                    endpoint="local_history/aux/board_index_bars",
                    requested_at=now_dt,
                    received_at=now_dt,
                    records=[{"board_code": "000300.SH", "trade_date": "2026-01-05", "close": 4010.0}],
                ),
            ):
                stale_summary = backfill_board_index_bars_dc(
                    settings_ts,
                    ["2026-01-08"],
                    benchmark_indices=("000300.SH",),
                    include_dc=False,
                    fetcher=None,
                )
            self.assertEqual(stale_summary["benchmarks_fetched"], [])
            self.assertTrue(any(g["source"] == "local_history" for g in stale_summary["gaps"]))

    def test_price_vs_total_return_side_by_side_exact_ir_and_excess_mdd(self) -> None:
        days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
        initial_cash = 1_000_000
        # 策略日收益: +3%, +2%, -2%, +4%
        equities = [1_030_000, 1_050_600, 1_029_588, 1_070_772]
        nav = [
            BacktestNavPoint(
                trading_day=d,
                cash_cents=eq,
                market_value_cents=0,
                equity_cents=eq,
                realized_pnl_cents=eq - initial_cash,
                unrealized_pnl_cents=0,
                total_return_pct=(eq / initial_cash - 1.0) * 100.0,
            )
            for d, eq in zip(days, equities)
        ]
        strat_m = compute_backtest_metrics(initial_cash, nav, [])

        # 价格指数 000300.SH 日收益: +1%, +1%, -1%, +2%
        # 全收益指数 H00300.CSI 日收益（含分红再投资）: +1%, +3%, -1%, +2%
        bars_map = {
            "000300.SH": [
                {"trade_date": "2026-01-02", "close": 1000.0},
                {"trade_date": "2026-01-05", "close": 1010.0},
                {"trade_date": "2026-01-06", "close": 1020.1},
                {"trade_date": "2026-01-07", "close": 1009.899},
                {"trade_date": "2026-01-08", "close": 1030.09698},
            ],
            "H00300.CSI": [
                {"trade_date": "2026-01-02", "close": 2000.0},
                {"trade_date": "2026-01-05", "close": 2020.0},
                {"trade_date": "2026-01-06", "close": 2080.6},
                {"trade_date": "2026-01-07", "close": 2059.794},
                {"trade_date": "2026-01-08", "close": 2100.98988},
            ],
        }

        res = compute_benchmark_comparisons(
            days,
            strat_m,
            bars_map,
            benchmarks=(("000300.SH", "沪深300"), ("H00300.CSI", "沪深300全收益")),
            nav_series=nav,
        )
        self.assertEqual(len(res), 2)
        price_b, tr_b = res

        self.assertTrue(price_b.is_price_index)
        self.assertEqual(price_b.return_basis_note, PRICE_INDEX_RETURN_BASIS_NOTE)
        self.assertFalse(tr_b.is_price_index)
        self.assertEqual(tr_b.return_basis_note, TOTAL_RETURN_INDEX_RETURN_BASIS_NOTE)

        # 手算验证：策略精确日收益序列
        strat_rets = [
            1_030_000 / 1_000_000 - 1.0,
            1_050_600 / 1_030_000 - 1.0,
            1_029_588 / 1_050_600 - 1.0,
            1_070_772 / 1_029_588 - 1.0,
        ]
        for comp, bench_rets in (
            (price_b, [0.01, 0.01, -0.01, 0.02]),
            (tr_b, [0.01, 0.03, -0.01, 0.02]),
        ):
            ex = [s - b for s, b in zip(strat_rets, bench_rets)]
            mean_ex = sum(ex) / len(ex)
            std_ex = math.sqrt(sum((x - mean_ex) ** 2 for x in ex) / (len(ex) - 1))
            expected_ir = round((mean_ex / std_ex) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)
            self.assertEqual(comp.aligned_days, 4)
            self.assertEqual(comp.information_ratio, expected_ir)

            wealth = 1.0
            peak = 1.0
            mdd = 0.0
            for x in ex:
                wealth *= 1.0 + x
                peak = max(peak, wealth)
                mdd = max(mdd, (1.0 - wealth / peak) * 100.0)
            self.assertEqual(comp.excess_max_drawdown_pct, round(mdd, 4))

        # 全收益基准含分红，因此同期基准收益更高、策略相对其超额收益更低
        self.assertGreater(tr_b.total_return_pct or 0.0, price_b.total_return_pct or 0.0)
        self.assertLess(tr_b.excess_return_pct or 0.0, price_b.excess_return_pct or 0.0)
        self.assertGreater(tr_b.excess_max_drawdown_pct or 0.0, price_b.excess_max_drawdown_pct or 0.0)

    def test_zero_top_level_polars_and_pandas_import_isolation(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest.backfill, backtest.metrics; "
                    "assert 'polars' not in sys.modules, 'polars leaked'; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
