"""backtest/engine.py、backtest/jobs.py 与 CLI/MCP 交互体验与异步任务单元测试。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time as time_mod
import unittest
from unittest.mock import patch

import polars as pl

from backtest import (
    BacktestCancelledError,
    BacktestResult,
    cancel_backtest_job,
    get_backtest_job,
    list_backtest_jobs,
    list_backtest_results,
    list_vectorized_strategies,
    load_history_panel,
    run_buffered_panel_backtest,
    run_fast_strategy_backtest,
    run_panel_backtest,
    run_strategy_backtest,
    start_backtest_job,
)
from backtest.engine import _wrap_day_precomputed_factors
from backtest.jobs import _is_pid_alive
from core.config import SOURCE_ROOT, Settings, load_settings
from core.market import SHANGHAI
from core.models import FactorValue
from entry.cli import main as cli_main
from entry.mcp_server import QuantMCPServer
from entry.workspace import execute_backtest_backfill, execute_backtest_panel, init_workspace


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


def _build_synthetic_workspace(
    ws: Path,
    *,
    n_days: int = 50,
    with_aux: bool = False,
    secret_tok: str | None = None,
) -> tuple[Settings, list[date]]:
    init_workspace(ws)
    if secret_tok:
        (ws / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
    settings = load_settings(ws)

    days = _weekdays(date(2025, 1, 2), n_days)
    symbols = [
        ("600001.SH", "浦发样例", "801780.SI", "银行", 10.0, 0.008),
        ("600002.SH", "招商样例", "801780.SI", "银行", 12.0, 0.006),
        ("000001.SZ", "平安样例", "801080.SI", "电子", 15.0, 0.010),
        ("000002.SZ", "万科样例", "801080.SI", "电子", 8.0, 0.007),
        ("600005.SH", "医药样例", "801150.SI", "医药生物", 20.0, 0.009),
        ("600006.SH", "消费样例", "801150.SI", "医药生物", 18.0, 0.005),
        ("600007.SH", "食品样例", "801120.SI", "食品饮料", 14.0, 0.004),
        ("600008.SH", "饮料样例", "801120.SI", "食品饮料", 16.0, 0.007),
    ]

    daily_rows: list[dict] = []
    dm_rows: list[dict] = []
    for sym_idx, (sym, _name, _ind_code, _ind, base_px, drift) in enumerate(symbols):
        for i, d in enumerate(days):
            px = round(base_px * (1.0 + drift * i), 2)
            daily_rows.append(
                {
                    "thscode": sym,
                    "date_ms": _ms(d),
                    "open_price": round(px * 0.998, 2),
                    "high_price": round(px * 1.015, 2),
                    "low_price": round(px * 0.990, 2),
                    "close_price": px,
                    "volume": 20_000_000.0,
                    "turnover": 250_000_000.0,
                }
            )
            if with_aux:
                dm_rows.append(
                    {
                        "symbol": sym,
                        "trade_date": d.isoformat(),
                        "turnover_rate": 0.8 + sym_idx * 0.35 + (i % 3) * 0.05,
                        "volume_ratio": 1.0,
                        "pe_ttm": 10.0 + sym_idx,
                        "pb": 1.5,
                        "total_mv": float((sym_idx + 1) * 1.2e10),
                        "float_mv": float((sym_idx + 1) * 1.0e10),
                    }
                )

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
    pl.DataFrame([], schema=adj_schema).write_parquet(hist_dir / "adjustment_events.parquet")

    lg_dir = ws / "data" / "last_good"
    lg_dir.mkdir(parents=True, exist_ok=True)
    (lg_dir / "market_snapshot.json").write_text(
        json.dumps(
            {"records": [{"symbol": s, "name": n} for s, n, *_ in symbols]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if with_aux:
        aux_root = hist_dir / "aux"
        aux_root.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            [
                {
                    "symbol": s,
                    "name": n,
                    "industry": ind,
                    "list_date": "2015-01-01",
                    "delist_date": None,
                    "list_status": "L",
                }
                for s, n, _ic, ind, *_ in symbols
            ]
        ).write_parquet(aux_root / "stock_list_full.parquet")
        pl.DataFrame(
            [
                {
                    "symbol": s,
                    "name": n,
                    "start_date": "2015-01-01",
                    "end_date": None,
                    "ann_date": "2015-01-01",
                    "change_reason": "其他",
                    "is_st": False,
                    "is_delisting_period": False,
                    "is_risk_warning": False,
                }
                for s, n, *_ in symbols
            ]
        ).write_parquet(aux_root / "stock_st.parquet")
        pl.DataFrame([{"trade_date": d.isoformat(), "is_open": 1} for d in days]).write_parquet(
            aux_root / "trade_cal.parquet"
        )

        dm_dir = aux_root / "daily_metrics"
        dm_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(dm_rows).write_parquet(dm_dir / "year=2025.parquet")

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
                    "revenue_ttm": 30_000_000_000.0,
                    "ocf_ttm": float((10 - idx) * 7e8),
                    "roe_ttm": 15.0 + idx,
                    "earnings_cash_content_ttm": 1.1,
                    "revenue_growth_ttm": 12.0,
                    "debt_to_assets": 40.0,
                }
                for idx, (s, *_) in enumerate(symbols)
            ]
        ).write_parquet(aux_root / "financial_events.parquet")

        pl.DataFrame(
            [
                {
                    "symbol": s,
                    "industry_code": ind_code,
                    "industry_name": ind,
                    "in_date": "2021-07-30",
                    "out_date": None,
                }
                for s, _n, ind_code, ind, *_ in symbols
            ]
        ).write_parquet(aux_root / "sw_industry.parquet")

    return settings, days


class TestIsolationAndPrecomputeContracts(unittest.TestCase):
    def test_import_backtest_jobs_and_entry_does_not_load_polars(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest, backtest.jobs, entry; "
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

    def test_strategy_backtest_uses_polars_precompute_and_from_trusted_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, days = _build_synthetic_workspace(Path(tmp) / "ws", n_days=35)
            start_iso = days[22].isoformat()
            end_iso = days[-1].isoformat()

            precomp_calls: list[tuple[list[str], list[str]]] = []

            def fake_precompute(hist_panel, factor_ids, draft_days):
                precomp_calls.append((list(factor_ids), list(draft_days)))
                return {
                    d: {fid: {"600001.SH": 12.5 if fid != "amount_mean_20d" else 2e8} for fid in factor_ids}
                    for d in draft_days
                }

            trusted_calls: list[str] = []

            def fake_from_trusted(value, unit, *, as_of=None, source=None):
                trusted_calls.append(unit)
                return FactorValue(value=value, unit=unit, as_of=as_of, source=source)

            import backtest.polars_kernel as pk

            with (
                patch.object(pk, "precompute_public_factors_panel", fake_precompute, create=True),
                patch.object(
                    pk,
                    "PRECOMPUTABLE_PUBLIC_FACTORS",
                    {"ret_20d": "%", "amount_mean_20d": "CNY", "ma20_bias": "%"},
                    create=True,
                ),
                patch.object(FactorValue, "from_trusted", classmethod(lambda cls, *a, **kw: fake_from_trusted(*a, **kw)), create=True),
            ):
                res = run_strategy_backtest(
                    settings,
                    "demo_momentum_liquid",
                    start_iso,
                    end_iso,
                    rebalance_every_n_days=2,
                )

            self.assertEqual(len(precomp_calls), 1)
            self.assertEqual(set(precomp_calls[0][0]), {"ret_20d", "amount_mean_20d", "ma20_bias"})
            self.assertGreater(len(trusted_calls), 0)
            self.assertIn("precompute_factors", res.timing_sec)

            # _wrap_day_precomputed_factors works cleanly with extended 17-factor units
            wrapped = _wrap_day_precomputed_factors("2025-02-10", {"turnover_mean_20d": {"600001.SH": 1.8}})
            assert wrapped is not None
            self.assertEqual(wrapped["turnover_mean_20d"]["600001.SH"].unit, "%")
            self.assertAlmostEqual(wrapped["turnover_mean_20d"]["600001.SH"].value or 0.0, 1.8)


class TestProgressAndCancellation(unittest.TestCase):
    def test_strategy_backtest_progress_phases_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, days = _build_synthetic_workspace(Path(tmp) / "ws", n_days=48)
            start_iso = days[22].isoformat()
            end_iso = days[-1].isoformat()

            events: list[dict] = []
            res = run_strategy_backtest(
                settings,
                "demo_momentum_liquid",
                start_iso,
                end_iso,
                rebalance_every_n_days=5,
                progress_callback=events.append,
            )
            phases = [e["phase"] for e in events]
            for expected in ("load_panel", "index_memory", "precompute_factors", "strategy_loop", "done"):
                self.assertIn(expected, phases)
            self.assertEqual(phases[-1], "done")
            loop_updates = [e for e in events if e["phase"] == "strategy_loop" and e["day_index"] > 0]
            self.assertGreaterEqual(len(loop_updates), 2)
            for ev in loop_updates:
                self.assertIn("day_index", ev)
                self.assertIn("total_days", ev)
                self.assertIn("current_date", ev)
                self.assertIn("elapsed_sec", ev)
                self.assertIn("eta_sec", ev)
            self.assertIn("precompute_factors", res.timing_sec)

            # Cancel mid-run raises BacktestCancelledError
            checks = {"n": 0}

            def cancel_after_5() -> bool:
                checks["n"] += 1
                return checks["n"] >= 6

            with self.assertRaises(BacktestCancelledError):
                run_strategy_backtest(
                    settings,
                    "demo_momentum_liquid",
                    start_iso,
                    end_iso,
                    cancel_check=cancel_after_5,
                )

    def test_panel_and_buffered_panel_progress_cancel_and_backend_forward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, days = _build_synthetic_workspace(Path(tmp) / "ws", n_days=35, with_aux=True)
            start_iso = days[22].isoformat()
            end_iso = days[-1].isoformat()

            # 1) run_panel_backtest progress & cancel
            p_events: list[dict] = []
            run_panel_backtest(
                settings,
                start_date=start_iso,
                end_date=end_iso,
                backend="python",
                progress_callback=p_events.append,
            )
            self.assertEqual(
                [e["phase"] for e in p_events],
                ["load_panel", "polars_signals", "csr_pack", "kernel_exec", "done"],
            )
            with self.assertRaises(BacktestCancelledError):
                run_panel_backtest(
                    settings,
                    start_date=start_iso,
                    end_date=end_iso,
                    backend="python",
                    cancel_check=lambda: True,
                )

            # 2) run_buffered_panel_backtest progress, cancel, and backend forwarding
            b_events: list[dict] = []
            run_buffered_panel_backtest(
                settings,
                start_date=start_iso,
                end_date=end_iso,
                backend="auto",
                rebalance_every_n_days=5,
                progress_callback=b_events.append,
            )
            self.assertEqual(
                [e["phase"] for e in b_events],
                ["load_panel", "polars_signals", "csr_pack", "kernel_exec", "done"],
            )
            with self.assertRaises(BacktestCancelledError):
                run_buffered_panel_backtest(
                    settings,
                    start_date=start_iso,
                    end_date=end_iso,
                    cancel_check=lambda: True,
                )

            # Simulate post-merge run_buffered_rebalance_kernel accepting backend kwarg
            import backtest.polars_kernel as pk

            orig_fn = pk.run_buffered_rebalance_kernel
            seen_backends: list[str] = []

            def wrapped_buf_kernel(*args, backend: str = "auto", **kwargs):
                seen_backends.append(backend)
                if "backend" in inspect.signature(orig_fn).parameters:
                    return orig_fn(*args, backend=backend, **kwargs)
                return orig_fn(*args, **kwargs)

            with patch.object(pk, "run_buffered_rebalance_kernel", wrapped_buf_kernel):
                run_buffered_panel_backtest(
                    settings,
                    start_date=start_iso,
                    end_date=end_iso,
                    backend="python",
                    rebalance_every_n_days=5,
                )
            self.assertEqual(seen_backends, ["python"])


class TestVectorizedStrategyRouting(unittest.TestCase):
    def test_builtin_and_custom_vectorized_strategy_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            settings, days = _build_synthetic_workspace(ws, n_days=35, with_aux=True)
            start_iso = days[22].isoformat()
            end_iso = days[-1].isoformat()

            # 1) demo_momentum_liquid -> run_panel_backtest
            r_mom = run_fast_strategy_backtest(
                settings,
                strategy_id="demo_momentum_liquid",
                start_date=start_iso,
                end_date=end_iso,
                backend="python",
            )
            self.assertEqual(r_mom.strategy_id, "demo_momentum_liquid")
            self.assertEqual(r_mom.mode, "panel_vectorized")
            self.assertEqual(r_mom.execution_price_mode, "open")

            # 2) buffered_panel -> run_buffered_panel_backtest (defaults close / 20d)
            r_buf = run_fast_strategy_backtest(
                settings,
                strategy_id="buffered_panel",
                start_date=start_iso,
                end_date=end_iso,
                backend="auto",
                param_overrides={"max_positions": 3, "buffer_size": 5, "max_per_industry": 2, "single_weight_pct": 25.0},
            )
            self.assertEqual(r_buf.strategy_id, "buffered_panel")
            self.assertEqual(r_buf.execution_price_mode, "close")
            self.assertGreater(r_buf.metrics.filled_orders_count, 0)

            # 3) Custom private strategy with build_vectorized_signals (standard signals_df)
            custom_std_py = ws / "strategies" / "custom_vec_std.py"
            custom_std_py.write_text(
                "\n".join(
                    [
                        "import polars as pl",
                        "META = {",
                        "    'id': 'custom_vec_std',",
                        "    'name': '自定义向量化标准策略',",
                        "    'version': '1.2.0',",
                        "    'visibility': 'private',",
                        "    'schedule': {'draft': 'post_close', 'confirm': 'none'},",
                        "    'factors': (),",
                        "    'datasets': ('stock_list', 'daily_bars', 'daily_metrics'),",
                        "    'uses_ai_evidence': False,",
                        "    'params': {'max_positions': 2, 'single_weight_pct': 30.0},",
                        "    'description': '测试自定义 build_vectorized_signals',",
                        "}",
                        "def screen_post_close(ctx, params):",
                        "    raise RuntimeError('should use vectorized path')",
                        "def build_vectorized_signals(enriched_panel_df, trading_days, params):",
                        "    assert 'turnover_mean_20d' in enriched_panel_df.columns",
                        "    if len(trading_days) < 2:",
                        "        return pl.DataFrame(schema={'exec_date': pl.String, 'symbol': pl.String, 'score': pl.Float64, 'target_weight_pct': pl.Float64})",
                        "    rows = [",
                        "        {'exec_date': trading_days[1], 'symbol': '600001.SH', 'score': 10.0, 'target_weight_pct': float(params['single_weight_pct'])},",
                        "        {'exec_date': trading_days[1], 'symbol': '000001.SZ', 'score': 9.0, 'target_weight_pct': float(params['single_weight_pct'])},",
                        "    ]",
                        "    return pl.DataFrame(rows)",
                    ]
                ),
                encoding="utf-8",
            )

            # 4) Custom private strategy with build_vectorized_signals returning buffered (df, caps) tuple
            custom_buf_py = ws / "strategies" / "custom_vec_buf.py"
            custom_buf_py.write_text(
                "\n".join(
                    [
                        "import polars as pl",
                        "META = {",
                        "    'id': 'custom_vec_buf',",
                        "    'name': '自定义向量化缓冲策略',",
                        "    'version': '2.0.0',",
                        "    'visibility': 'private',",
                        "    'rebalance_mode': 'buffered_top_n',",
                        "    'schedule': {'draft': 'post_close', 'confirm': 'pre_close_1450'},",
                        "    'factors': (),",
                        "    'datasets': ('stock_list', 'daily_bars', 'daily_metrics'),",
                        "    'uses_ai_evidence': False,",
                        "    'params': {'max_positions': 2, 'buffer_size': 4, 'max_per_industry': 2, 'single_weight_pct': 25.0},",
                        "    'description': '测试自定义缓冲 build_vectorized_signals',",
                        "}",
                        "def screen_post_close(ctx, params):",
                        "    raise RuntimeError('should use vectorized path')",
                        "def confirm_before_trade(ctx, draft, params):",
                        "    return draft",
                        "def build_vectorized_signals(enriched_panel_df, trading_days, params):",
                        "    rows = [",
                        "        {'exec_date': trading_days[1], 'symbol': '600001.SH', 'rank': 1, 'industry': '银行', 'target_weight_pct': 25.0, 'ref_close': 11.0},",
                        "        {'exec_date': trading_days[1], 'symbol': '000001.SZ', 'rank': 2, 'industry': '电子', 'target_weight_pct': 25.0, 'ref_close': 16.0},",
                        "    ]",
                        "    return pl.DataFrame(rows), {trading_days[1]: 2}",
                    ]
                ),
                encoding="utf-8",
            )

            # 5) Custom private strategy defining run_vectorized_backtest directly
            custom_run_py = ws / "strategies" / "custom_vec_runner.py"
            custom_run_py.write_text(
                "\n".join(
                    [
                        "from backtest.engine import run_panel_backtest",
                        "META = {",
                        "    'id': 'custom_vec_runner',",
                        "    'name': '自定义向量化运行器策略',",
                        "    'version': '3.0.0',",
                        "    'visibility': 'private',",
                        "    'schedule': {'draft': 'post_close', 'confirm': 'none'},",
                        "    'factors': (),",
                        "    'datasets': ('stock_list', 'daily_bars'),",
                        "    'uses_ai_evidence': False,",
                        "    'params': {'max_positions': 2},",
                        "    'description': '测试自定义 run_vectorized_backtest',",
                        "}",
                        "def screen_post_close(ctx, params):",
                        "    raise RuntimeError('should use custom runner')",
                        "def run_vectorized_backtest(settings, start_date, end_date, backend='auto', strategy_id='custom_vec_runner'):",
                        "    return run_panel_backtest(settings, start_date=start_date, end_date=end_date, orders=[], backend=backend, strategy_id=strategy_id)",
                    ]
                ),
                encoding="utf-8",
            )

            supported = list_vectorized_strategies(settings)
            self.assertIn("demo_momentum_liquid", supported)
            self.assertIn("buffered_panel", supported)
            self.assertIn("custom_vec_std", supported)
            self.assertIn("custom_vec_buf", supported)
            self.assertIn("custom_vec_runner", supported)

            r_runner = run_fast_strategy_backtest(
                settings,
                strategy_id="custom_vec_runner",
                start_date=start_iso,
                end_date=end_iso,
                backend="python",
            )
            self.assertEqual(r_runner.strategy_id, "custom_vec_runner")
            self.assertEqual(r_runner.backend, "python")

            r_std = run_fast_strategy_backtest(
                settings,
                strategy_id="custom_vec_std",
                start_date=start_iso,
                end_date=end_iso,
                backend="python",
            )
            self.assertEqual(r_std.strategy_id, "custom_vec_std")
            self.assertEqual(r_std.strategy_version, "1.2.0")
            self.assertGreater(r_std.metrics.filled_orders_count, 0)

            r_cbuf = run_fast_strategy_backtest(
                settings,
                strategy_id="custom_vec_buf",
                start_date=start_iso,
                end_date=end_iso,
                backend="auto",
            )
            self.assertEqual(r_cbuf.strategy_id, "custom_vec_buf")
            self.assertEqual(r_cbuf.strategy_version, "2.0.0")
            self.assertEqual(r_cbuf.execution_price_mode, "close")
            self.assertGreater(r_cbuf.metrics.filled_orders_count, 0)

            # 5) Unsupported strategy produces clear error naming supported strategies & mode='strategy'
            with self.assertRaises(ValueError) as ctx:
                run_fast_strategy_backtest(
                    settings,
                    strategy_id="concept_trend_momentum",
                    start_date=start_iso,
                    end_date=end_iso,
                )
            msg = str(ctx.exception)
            self.assertIn("demo_momentum_liquid", msg)
            self.assertIn("buffered_panel", msg)
            self.assertIn("mode='strategy'", msg)


class TestCliProgressAndStrategyOptions(unittest.TestCase):
    def test_cli_stderr_progress_does_not_corrupt_json_and_no_progress_silences_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "cli_ws"
            settings, days = _build_synthetic_workspace(ws, n_days=35, with_aux=True)
            start_iso = days[22].isoformat()
            end_iso = days[-1].isoformat()

            # 1) backtest strategy --json: pure JSON on stdout, progress lines on stderr
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with patch("sys.stdout", out_buf), patch("sys.stderr", err_buf):
                rc = cli_main([
                    "--root", str(ws), "backtest", "strategy", "demo_momentum_liquid",
                    "--start", start_iso, "--end", end_iso, "--rebalance-every", "5", "--json",
                ])
            self.assertEqual(rc, 0)
            parsed = json.loads(out_buf.getvalue())
            self.assertEqual(parsed["strategy_id"], "demo_momentum_liquid")
            self.assertIn("precompute_factors", parsed["timing_sec"])
            self.assertIn("[回测]", err_buf.getvalue())

            # 2) --no-progress suppresses stderr output completely
            out_buf2 = io.StringIO()
            err_buf2 = io.StringIO()
            with patch("sys.stdout", out_buf2), patch("sys.stderr", err_buf2):
                rc2 = cli_main([
                    "--root", str(ws), "backtest", "strategy", "demo_momentum_liquid",
                    "--start", start_iso, "--end", end_iso, "--rebalance-every", "5", "--no-progress", "--json",
                ])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out_buf2.getvalue())["strategy_id"], "demo_momentum_liquid")
            self.assertEqual(err_buf2.getvalue(), "")

            # 3) backtest panel --strategy buffered_panel --json
            out_buf3 = io.StringIO()
            err_buf3 = io.StringIO()
            with patch("sys.stdout", out_buf3), patch("sys.stderr", err_buf3):
                rc3 = cli_main([
                    "--root", str(ws), "backtest", "panel", "--strategy", "buffered_panel",
                    "--start", start_iso, "--end", end_iso, "--backend", "auto", "--json",
                ])
            self.assertEqual(rc3, 0)
            panel_out = json.loads(out_buf3.getvalue())
            self.assertEqual(panel_out["strategy_id"], "buffered_panel")
            self.assertEqual(panel_out["execution_price_mode"], "close")
            self.assertIn("[回测]", err_buf3.getvalue())

            # 4) backtest backfill gracefully forwards progress_callback when supported
            def fake_bf(st, datasets, s, e, *, overwrite=False, fetcher=None, progress_callback=None, flush_every_n_days=None):
                if progress_callback:
                    progress_callback({"dataset": "daily_metrics", "completed_days": 5, "total_days": 10, "elapsed_sec": 0.5, "eta_sec": 0.5})
                return {"daily_metrics": {"rows": 100}}

            with patch("entry.workspace.backfill_aux_datasets", fake_bf):
                bf_out = io.StringIO()
                bf_err = io.StringIO()
                with patch("sys.stdout", bf_out), patch("sys.stderr", bf_err):
                    rc_bf = cli_main([
                        "--root", str(ws), "backtest", "backfill",
                        "--datasets", "daily_metrics", "--start", start_iso, "--end", end_iso, "--json",
                    ])
                self.assertEqual(rc_bf, 0)
                self.assertEqual(json.loads(bf_out.getvalue())["count"], 1)
                self.assertIn("[回填] daily_metrics 5/10", bf_err.getvalue())

                # Direct workspace call with flush_every_n_days
                res_bf = execute_backtest_backfill(
                    settings, ["daily_metrics"], start_iso, end_iso, flush_every_n_days=10
                )
                self.assertEqual(res_bf["count"], 1)


class TestBackgroundJobsAndMcpIntegration(unittest.TestCase):
    def test_jobs_start_poll_complete_and_cancel_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "jobs_ws"
            settings, days = _build_synthetic_workspace(ws, n_days=32)
            start_iso = days[22].isoformat()
            end_iso = days[-1].isoformat()

            # 1) Real worker subprocess completes panel job and saves result
            t0 = time_mod.monotonic()
            started = start_backtest_job(
                settings,
                mode="panel",
                strategy_id="demo_momentum_liquid",
                start_date=start_iso,
                end_date=end_iso,
                backend="python",
                save=True,
            )
            spawn_sec = time_mod.monotonic() - t0
            self.assertLess(spawn_sec, 5.0)
            self.assertEqual(started["status"], "running")
            job_id = started["job_id"]
            self.assertIsInstance(started["pid"], int)

            deadline = time_mod.monotonic() + 30.0
            polled = started
            while time_mod.monotonic() < deadline:
                polled = get_backtest_job(settings, job_id)
                if polled["status"] in ("completed", "failed", "cancelled"):
                    break
                time_mod.sleep(0.15)
            self.assertEqual(polled["status"], "completed", msg=f"job error: {polled.get('error')}")
            self.assertIsNotNone(polled["backtest_id"])
            self.assertIsInstance(polled["result"], dict)
            self.assertEqual(polled["result"]["strategy_id"], "demo_momentum_liquid")

            # list_backtest_results sees only saved archive, NOT _jobs/*.json
            saved_list = list_backtest_results(settings)
            self.assertEqual(len(saved_list), 1)
            self.assertEqual(saved_list[0]["backtest_id"], polled["backtest_id"])

            # list_backtest_jobs sees our completed job
            listed_jobs = list_backtest_jobs(settings)
            self.assertEqual(listed_jobs[0]["job_id"], job_id)

            # CLI backtest jobs --job-id works
            out_buf = io.StringIO()
            with patch("sys.stdout", out_buf):
                rc_j = cli_main(["--root", str(ws), "backtest", "jobs", "--job-id", job_id, "--json"])
            self.assertEqual(rc_j, 0)
            self.assertEqual(json.loads(out_buf.getvalue())["job"]["status"], "completed")

            # 2) Long-running job cancelled cleanly with OS process termination
            slow_job = start_backtest_job(
                settings,
                mode="panel",
                strategy_id="demo_momentum_liquid",
                start_date=start_iso,
                end_date=end_iso,
                worker_cmd=[sys.executable, "-c", "import time; time.sleep(60)"],
            )
            slow_id = slow_job["job_id"]
            slow_pid = slow_job["pid"]
            self.assertTrue(_is_pid_alive(slow_pid))

            cancelled = cancel_backtest_job(settings, slow_id)
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertFalse(cancelled["already_finished"])
            # Wait briefly for OS process table cleanup
            for _ in range(20):
                if not _is_pid_alive(slow_pid):
                    break
                time_mod.sleep(0.05)
            self.assertFalse(_is_pid_alive(slow_pid))

            # Second cancel is idempotent and reports already_finished=True
            cancelled2 = cancel_backtest_job(settings, slow_id)
            self.assertTrue(cancelled2["already_finished"])
            self.assertEqual(cancelled2["status"], "cancelled")

            # CLI backtest cancel works cleanly
            out_c = io.StringIO()
            with patch("sys.stdout", out_c):
                rc_c = cli_main(["--root", str(ws), "backtest", "cancel", slow_id, "--json"])
            self.assertEqual(rc_c, 0)
            self.assertEqual(json.loads(out_c.getvalue())["job"]["status"], "cancelled")

    def test_mcp_async_backtest_poll_list_cancel_and_sanitization(self) -> None:
        secret_tok = "MCP_BT_JOB_SECRET_998811"
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "mcp_jobs_ws"
            settings, days = _build_synthetic_workspace(ws, n_days=32, secret_tok=secret_tok)
            start_iso = days[22].isoformat()
            end_iso = days[-1].isoformat()

            srv = QuantMCPServer(settings=settings)

            # Tool count stays 25 and additionalProperties stays False
            tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert tools_resp is not None
            tools = tools_resp["result"]["tools"]
            self.assertEqual(len(tools), 27)
            for t in tools:
                self.assertIs(t["inputSchema"]["additionalProperties"], False)

            # 1) Start async_job=True via quant_run_backtest (non-blocking & sanitized)
            r_start = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_backtest",
                        "arguments": {
                            "mode": "panel",
                            "strategy_id": "demo_momentum_liquid",
                            "start_date": start_iso,
                            "end_date": end_iso,
                            "backend": "python",
                            "async_job": True,
                        },
                    },
                }
            )
            assert r_start is not None and not r_start["result"]["isError"]
            start_txt = r_start["result"]["content"][0]["text"]
            self.assertNotIn(str(ws), start_txt)
            self.assertNotIn(str(SOURCE_ROOT), start_txt)
            self.assertNotIn(secret_tok, start_txt)
            job_id = json.loads(start_txt)["job_id"]

            # 2) Poll via quant_list_backtests(job_id=...)
            deadline = time_mod.monotonic() + 30.0
            final_txt = ""
            final_job: dict = {}
            while time_mod.monotonic() < deadline:
                r_poll = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "quant_list_backtests",
                            "arguments": {"job_id": job_id},
                        },
                    }
                )
                assert r_poll is not None and not r_poll["result"]["isError"]
                final_txt = r_poll["result"]["content"][0]["text"]
                final_job = json.loads(final_txt)["job"]
                if final_job["status"] in ("completed", "failed", "cancelled"):
                    break
                time_mod.sleep(0.15)

            self.assertEqual(final_job["status"], "completed", msg=f"job error: {final_job.get('error')}")
            self.assertNotIn(str(ws), final_txt)
            self.assertNotIn(str(SOURCE_ROOT), final_txt)
            self.assertNotIn(secret_tok, final_txt)

            # 3) List with include_jobs=True
            r_list = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_list_backtests",
                        "arguments": {"include_jobs": True},
                    },
                }
            )
            assert r_list is not None and not r_list["result"]["isError"]
            list_txt = r_list["result"]["content"][0]["text"]
            list_payload = json.loads(list_txt)
            self.assertGreaterEqual(list_payload["jobs_count"], 1)
            self.assertNotIn(str(ws), list_txt)
            self.assertNotIn(secret_tok, list_txt)

            # 4) Cancel slow job via quant_list_backtests(cancel_job_id=...)
            slow = start_backtest_job(
                settings,
                mode="panel",
                strategy_id="demo_momentum_liquid",
                start_date=start_iso,
                end_date=end_iso,
                worker_cmd=[sys.executable, "-c", "import time; time.sleep(60)"],
            )
            r_cancel = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_list_backtests",
                        "arguments": {"cancel_job_id": slow["job_id"]},
                    },
                }
            )
            assert r_cancel is not None and not r_cancel["result"]["isError"]
            cancel_txt = r_cancel["result"]["content"][0]["text"]
            cancel_payload = json.loads(cancel_txt)
            self.assertEqual(cancel_payload["action"], "cancel")
            self.assertEqual(cancel_payload["job"]["status"], "cancelled")
            self.assertNotIn(str(ws), cancel_txt)
            self.assertNotIn(secret_tok, cancel_txt)

            # 5) Unsupported strategy in panel mode returns clear sanitized error
            r_unsup = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_backtest",
                        "arguments": {
                            "mode": "panel",
                            "strategy_id": "concept_trend_momentum",
                            "start_date": start_iso,
                            "end_date": end_iso,
                        },
                    },
                }
            )
            assert r_unsup is not None and r_unsup["result"]["isError"]
            err_txt = r_unsup["result"]["content"][0]["text"]
            self.assertIn("mode='strategy'", err_txt)
            self.assertNotIn(str(ws), err_txt)
            self.assertNotIn(secret_tok, err_txt)


if __name__ == "__main__":
    unittest.main()
