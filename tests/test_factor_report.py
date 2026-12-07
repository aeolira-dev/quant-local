"""单因子研究复盘报告（report/charts.py、report/factor_report.py、research/store.py、research/jobs.py、CLI/MCP）单元测试。"""

from __future__ import annotations

import ast
from datetime import date, datetime
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI
from entry.cli import main as cli_main
from entry.mcp_server import QuantMCPServer
from entry.workspace import (
    execute_research_experiments,
    execute_research_factor_report,
    execute_research_factor_study,
    execute_research_factor_study_job_cancel,
    execute_research_factor_study_job_get,
    execute_research_factor_study_job_start,
)
from report import (
    ReportError,
    build_sanitize_context,
    export_factor_report,
    find_leaks,
    render_bar_chart_svg,
    render_corr_bar_svg,
    render_line_chart_svg,
)
from research import (
    BufferedBacktestSpec,
    BufferedBacktestSummary,
    FactorEvaluationResult,
    GateCheck,
    IcDecayPoint,
    IcDecayResult,
    QuantileGroupResult,
    ResearchIsolationError,
    SingleFactorStudyResult,
    SplitMetrics,
    SplitWindow,
    StudyGateConfig,
    TemporalSplit,
    count_total_trials,
    list_factor_studies,
    load_factor_study,
    run_single_factor_study,
    save_experiment,
)
from research.factor_lab import _evaluate_study_gates
from tests.test_research_factor_lab import _write_synthetic_full_workspace


class _ExternalUrlFinder(HTMLParser):
    """静态检查离线 HTML 零外部资产链接。"""

    def __init__(self) -> None:
        super().__init__()
        self.external: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for k, v in attrs:
            if k in ("src", "href") and v:
                low = v.strip().lower()
                if low.startswith(("http://", "https://", "//")):
                    self.external.append(f"{tag}[{k}]={v}")


class TestFactorReportIsolationAndCharts(unittest.TestCase):
    """核验模块单向依赖红线、顶层零 polars 与纯标准库内联 SVG 原语。"""

    def test_report_factor_modules_forbid_research_and_heavy_imports(self) -> None:
        report_dir = SOURCE_ROOT / "report"
        forbidden = {"research", "backtest", "data", "factors", "strategies", "entry", "polars", "pandas", "sqlite3", "urllib"}
        for fname in ("charts.py", "factor_report.py"):
            py_file = report_dir / fname
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden, msg=f"{fname} 违规导入 {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden, msg=f"{fname} 违规导入 {node.module}")

    def test_zero_top_level_polars_for_report_and_research_jobs(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, report, report.charts, report.factor_report, research, research.jobs; "
                    "assert 'polars' not in sys.modules, 'polars leaked'; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_svg_chart_primitives_and_empty_fallbacks(self) -> None:
        line_svg = render_line_chart_svg(
            [{"label": "累计IC", "points": [("2024-01-02", 0.05), ("2024-01-03", 0.12), ("2024-01-04", 0.18)]}],
            ref_line=0.0,
            regions=[{"label": "Train", "start_x": "2024-01-02", "end_x": "2024-01-04", "fill": "rgba(37,99,235,0.06)"}],
        )
        self.assertIn("<svg", line_svg)
        self.assertIn("累计IC", line_svg)
        self.assertIn("empty", render_line_chart_svg([]))

        bar_svg = render_bar_chart_svg(
            ["2022", "2023", "2024"],
            [{"label": "IC", "values": [0.04, -0.02, 0.05], "pos_color": "#e11d48", "neg_color": "#16a34a"}],
        )
        self.assertIn("<svg", bar_svg)
        self.assertIn("2024", bar_svg)

        corr_svg = render_corr_bar_svg([("turnover_mean_20d", 0.82, "主因子"), ("ret_20d", -0.25, "基础风格")])
        self.assertIn("<svg", corr_svg)
        self.assertIn("turnover_mean_20d", corr_svg)


class TestVerdictGateBranches(unittest.TestCase):
    """核验四档定性评级（pass / filter_only / watch / reject）逻辑覆盖。"""

    def _make_decay(self, ic: float, icir: float, t_nw: float, p_val: float) -> IcDecayResult:
        return IcDecayResult(
            factor_col="f_clean",
            split_name="test",
            start_date="2024-01-02",
            end_date="2026-11-27",
            entry_mode="next_open",
            direction=1,
            horizons=(20,),
            points=(
                IcDecayPoint(
                    horizon=20,
                    entry_mode="next_open",
                    evaluated_days=600,
                    paired_rows=500000,
                    dropped_fwd_return_rows=0,
                    coverage_ratio=0.95,
                    rank_ic_mean=ic,
                    rank_ic_std=abs(ic / icir) if icir else 0.1,
                    icir=icir,
                    rank_ic_t_stat=t_nw,
                    rank_ic_t_stat_iid=t_nw * 1.5,
                    newey_west_lag=19,
                    rank_ic_p_value=p_val,
                    rank_ic_win_rate=0.72,
                    rank_ic_positive_rate=0.72,
                    long_short_spread_pct=1.8,
                    directional_spread_pct=1.8,
                    monotonicity=1.0,
                    directional_monotonicity=1.0,
                ),
            ),
            peak_horizon=20,
            half_life_horizon=None,
        )

    def _make_bt(self, mult: float, ex_ann: float, ir: float) -> BufferedBacktestSummary:
        return BufferedBacktestSummary(
            window_name="oos",
            slippage_mult=mult,
            slippage_bps=10.0 * mult,
            start_date="2024-01-02",
            end_date="2026-11-27",
            trading_days=680,
            total_return_pct=30.0,
            annualized_return_pct=10.0,
            max_drawdown_pct=15.0,
            sharpe_ratio=0.8,
            annualized_turnover_pct=200.0,
            bilateral_annualized_turnover_pct=400.0,
            filled_orders_count=500,
            rejected_orders_count=10,
            benchmark_code="H00852.CSI",
            benchmark_total_return_pct=5.0,
            benchmark_annualized_return_pct=2.0,
            excess_total_return_pct=25.0,
            excess_annualized_return_pct=ex_ann,
            information_ratio=ir,
            tracking_error_pct=8.0,
            excess_max_drawdown_pct=6.0,
            excess_max_drawdown_start="2024-02-01",
            excess_max_drawdown_end="2024-02-08",
            excess_win_rate_pct=55.0,
            mean_max_industry_count=6.0,
            p95_max_industry_count=9,
            max_industry_count=11,
            mean_top1_industry_pct=12.0,
        )

    def test_four_tier_verdict_classification(self) -> None:
        q5_good = QuantileGroupResult(
            split_name="test",
            horizon=20,
            n_groups=5,
            days=600,
            direction=1,
            group_mean_returns_pct=(-0.8, -0.1, 0.2, 0.5, 1.1),
            group_excess_ew_pct=(-0.9, -0.2, 0.0, 0.3, 0.8),
            group_beat_ew_rates=(0.3, 0.45, 0.5, 0.6, 0.75),
            monotonicity=1.0,
            directional_monotonicity=1.0,
            long_short_spread_pct=1.9,
            directional_spread_pct=1.9,
        )
        yr_good = [{"year": str(y), "days": 240, "rank_ic_mean": 0.04, "icir": 0.4, "win_rate": 0.7} for y in range(2020, 2026)]
        cov = {"train": 0.95, "valid": 0.95, "test": 0.95}
        dec_good = {"train": self._make_decay(0.05, 0.5, 8.0, 1e-10), "test": self._make_decay(0.045, 0.45, 6.5, 1e-8)}

        # 1) pass
        _, v_pass, _, _, _, _, _ = _evaluate_study_gates(
            factor_id="good_f",
            dir_h=20,
            direction=1,
            clean_cov=cov,
            ic_decay_map=dec_good,
            yearly_ic_map={20: yr_good},
            quantiles_5={"test": {20: q5_good}},
            long_short_attr={"test": {"q5": {"long_group": "Q5", "short_group": "Q1", "long_excess_ew_pct": 0.8, "short_excess_ew_pct": -0.9, "long_contribution_share": 0.47}}},
            correlations={"max_abs_corr_with_anchors": 0.25, "most_correlated_anchor": "turnover_mean_20d"},
            backtests=(self._make_bt(1.0, 8.0, 0.65), self._make_bt(2.0, 5.5, 0.45)),
            gate=StudyGateConfig(),
            n_trials=5,
            has_delisted_stocks=True,
            warnings=(),
            run_backtest=True,
            ran_neighbor_backtest=False,
            ran_random_baseline=False,
            ran_orth=False,
        )
        self.assertEqual(v_pass, "pass")

        # 2) filter_only（多头端<=0，空头暴跌驱动）
        _, v_filter, _, _, _, _, _ = _evaluate_study_gates(
            factor_id="short_only_f",
            dir_h=20,
            direction=1,
            clean_cov=cov,
            ic_decay_map=dec_good,
            yearly_ic_map={20: yr_good},
            quantiles_5={"test": {20: q5_good}},
            long_short_attr={"test": {"q5": {"long_group": "Q5", "short_group": "Q1", "long_excess_ew_pct": -0.05, "short_excess_ew_pct": -1.4, "long_contribution_share": 0.0}}},
            correlations={"max_abs_corr_with_anchors": 0.2, "most_correlated_anchor": "turnover_mean_20d"},
            backtests=(self._make_bt(1.0, -1.5, -0.1), self._make_bt(2.0, -3.5, -0.3)),
            gate=StudyGateConfig(),
            n_trials=5,
            has_delisted_stocks=True,
            warnings=(),
            run_backtest=True,
            ran_neighbor_backtest=False,
            ran_random_baseline=False,
            ran_orth=False,
        )
        self.assertEqual(v_filter, "filter_only")

        # 3) watch（统计和多头端有效，但 2x 滑点被摩擦吞噬）
        _, v_watch, _, _, _, _, _ = _evaluate_study_gates(
            factor_id="watch_f",
            dir_h=20,
            direction=1,
            clean_cov=cov,
            ic_decay_map=dec_good,
            yearly_ic_map={20: yr_good},
            quantiles_5={"test": {20: q5_good}},
            long_short_attr={"test": {"q5": {"long_group": "Q5", "short_group": "Q1", "long_excess_ew_pct": 0.6, "short_excess_ew_pct": -0.6, "long_contribution_share": 0.5}}},
            correlations={"max_abs_corr_with_anchors": 0.25, "most_correlated_anchor": "turnover_mean_20d"},
            backtests=(self._make_bt(1.0, 2.5, 0.35), self._make_bt(2.0, -0.8, -0.1)),
            gate=StudyGateConfig(),
            n_trials=5,
            has_delisted_stocks=True,
            warnings=(),
            run_backtest=True,
            ran_neighbor_backtest=False,
            ran_random_baseline=False,
            ran_orth=False,
        )
        self.assertEqual(v_watch, "watch")

        # 4) reject（样本外反转）
        dec_bad = {"train": self._make_decay(0.05, 0.5, 8.0, 1e-10), "test": self._make_decay(-0.03, -0.3, -3.5, 0.001)}
        _, v_rej, _, _, _, _, _ = _evaluate_study_gates(
            factor_id="bad_f",
            dir_h=20,
            direction=1,
            clean_cov=cov,
            ic_decay_map=dec_bad,
            yearly_ic_map={20: yr_good},
            quantiles_5={"test": {20: q5_good}},
            long_short_attr={"test": {"q5": {"long_group": "Q5", "short_group": "Q1", "long_excess_ew_pct": -0.3, "short_excess_ew_pct": 0.2, "long_contribution_share": 0.0}}},
            correlations={},
            backtests=(self._make_bt(1.0, -5.0, -0.4), self._make_bt(2.0, -7.0, -0.6)),
            gate=StudyGateConfig(),
            n_trials=5,
            has_delisted_stocks=True,
            warnings=(),
            run_backtest=True,
            ran_neighbor_backtest=False,
            ran_random_baseline=False,
            ran_orth=False,
        )
        self.assertEqual(v_rej, "reject")


class TestEndToEndFactorReportCliAndMcp(unittest.TestCase):
    """端到端核验七步研究入库、离线脱敏 HTML 报告、跨档案邻域对比、旧挖掘兼容与 MCP 同步/异步流程。"""

    def test_full_pipeline_report_compare_legacy_and_mcp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            settings, _, day_strs = _write_synthetic_full_workspace(root, n_days=280)
            secret_tok = "TEST_SECRET_TOKEN_XYZ_987654321"
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")

            eval_start = day_strs[70]
            train_end = day_strs[160]
            valid_end = day_strs[215]
            eval_end = day_strs[-1]

            # 1) 跑第一份完整七步研究（含组合档位邻域、正交增量与落盘入库）
            res1 = run_single_factor_study(
                settings,
                "ma20_bias",
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                horizons=(1, 5),
                direction_horizon=5,
                embargo_days=5,
                backtest_spec=BufferedBacktestSpec(
                    top_n=5,
                    buffer_size=10,
                    max_per_industry=0,
                    rebalance_every_n_days=2,
                    slippage_multipliers=(1.0, 2.0),
                    backend="python",
                ),
                compare_backtest_specs=(
                    BufferedBacktestSpec(
                        top_n=3,
                        buffer_size=8,
                        max_per_industry=0,
                        rebalance_every_n_days=2,
                        slippage_multipliers=(1.0,),
                        backend="python",
                    ),
                ),
                orth_against_anchors=True,
                save=True,
            )
            # JSON 往返无损
            restored = SingleFactorStudyResult.from_dict(res1.to_dict())
            self.assertEqual(restored.study_id, res1.study_id)
            self.assertEqual(restored.verdict, res1.verdict)
            self.assertTrue(res1.daily_ic_series.get("5"))
            self.assertEqual(res1.quantile_nav_series.get("method"), "daily_h1_next_open_compounded")
            self.assertTrue(res1.quantile_nav_series.get("points"))
            self.assertIn("raw_vs_clean_ic", res1.preprocess_diagnostics)
            self.assertIn("rank_autocorr", res1.signal_turnover)
            self.assertIn("turnover_mean_20d", res1.correlations.get("anchor_corrs") or {})
            self.assertIsNotNone(res1.correlations.get("orthogonalize_incremental"))
            self.assertTrue(res1.gate_checks)
            self.assertEqual(len(res1.neighbor_backtests), 2)  # oos + full (1x)
            self.assertTrue(any(b.nav_curve for b in res1.backtests))

            # SQLite 登记与试错计数
            self.assertEqual(count_total_trials(settings), 1)
            studies = list_factor_studies(settings)
            self.assertEqual(len(studies), 1)
            self.assertEqual(studies[0]["study_id"], res1.study_id)
            loaded = load_factor_study(settings, res1.study_id)
            self.assertEqual(loaded["factor_id"], "ma20_bias")

            # 2) 跑第二份同族参数对照研究（ret_5d）并导出含邻域对比的离线 HTML 报告
            res2 = run_single_factor_study(
                settings,
                "ret_5d",
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                horizons=(1, 5),
                direction_horizon=5,
                embargo_days=5,
                run_backtest=False,
                save=True,
            )
            self.assertEqual(count_total_trials(settings), 2)
            self.assertEqual(res2.n_trials, 2)

            rep1 = execute_research_factor_report(
                settings,
                study_id=res1.study_id,
                compare_study_ids=[res2.study_id],
            )
            html_path = Path(rep1["html_path"])
            self.assertTrue(html_path.is_file())
            self.assertEqual(html_path.parent, (root / "data" / "research" / "reports").resolve())
            # 确认严禁污染日常选股 reports/ 目录
            self.assertEqual(list((root / "reports").glob("*.html")), [])
            self.assertEqual(rep1["compare_count"], 1)

            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("ma20_bias", html_text)
            self.assertIn("ret_5d", html_text)
            self.assertGreaterEqual(html_text.count("<svg"), 6)
            self.assertIn("daily_h1_next_open_compounded", html_text)
            self.assertIn("图 7：样本内", html_text)

            # 零外链校验 + 零泄漏校验
            url_parser = _ExternalUrlFinder()
            url_parser.feed(html_text)
            self.assertEqual(url_parser.external, [])
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            self.assertEqual(find_leaks(html_text, ctx), [])
            self.assertEqual(find_leaks(rep1["chat_summary"], ctx), [])
            self.assertNotIn(secret_tok, html_text)
            self.assertNotIn("initial_cash_cents", html_text)
            self.assertNotIn(str(root), html_text)

            # 同 ID 重导递增 _r2.html 不覆盖
            rep1_r2 = execute_research_factor_report(settings, study_id=res1.study_id)
            self.assertTrue(rep1_r2["html_filename"].endswith("_r2.html"))

            # 3) 兼容未入库历史旧版精简 JSON（缺新字段）
            legacy_id = "study_20250101_000001_000001"
            legacy_json = {
                "study_id": legacy_id,
                "factor_id": "legacy_factor",
                "evaluated_col": "legacy_factor_clean",
                "direction": -1,
                "direction_h5": -1,
                "preprocessed": True,
                "universe_spec": {},
                "preprocess_spec": {},
                "backtest_spec": {},
                "split": res1.split.to_dict(),
                "universe_rows": 1000,
                "universe_trading_days": 100,
                "raw_coverage_by_split": {"train": 0.9, "valid": 0.9, "test": 0.9},
                "clean_coverage_by_split": {"train": 0.9, "valid": 0.9, "test": 0.9},
                "ic_decay_by_split": {k: v.to_dict() for k, v in res1.ic_decay_by_split.items()},
                "yearly_ic_by_horizon": {"5": res1.yearly_ic_by_horizon.get(5, [])},
                "quantiles_5": {},
                "quantiles_10": {},
                "backtests": [],
                "warnings": [],
                "created_at": "2025-01-01T16:00:00+08:00",
                "elapsed_sec": 12.3,
            }
            (root / "data" / "research" / "factor_studies" / f"{legacy_id}_legacy_factor.json").write_text(
                json.dumps(legacy_json, ensure_ascii=False), encoding="utf-8"
            )
            all_studies = list_factor_studies(settings)
            self.assertIn(legacy_id, {s["study_id"] for s in all_studies})
            rep_legacy = execute_research_factor_report(settings, study_id=legacy_id)
            self.assertEqual(rep_legacy["verdict"], "unrated")
            self.assertTrue(Path(rep_legacy["html_path"]).is_file())

            # 4) 兼容自动挖掘实验（FactorEvaluationResult）降级导出 + 按 factor_id 自动查找
            sm_dummy = SplitMetrics(
                split_name="test",
                start_date=res1.split.test.start_date,
                end_date=res1.split.test.end_date,
                trading_days=res1.split.test.count,
                evaluated_days=20,
                active_rows=600,
                valid_factor_rows=570,
                missing_factor_rows=30,
                paired_rows=550,
                coverage_ratio=0.95,
                rank_ic_mean=0.04,
                rank_ic_std=0.08,
                icir=0.5,
                rank_ic_win_rate=0.7,
                rank_ic_positive_rate=0.7,
                rank_ic_t_stat=2.5,
                rank_ic_p_value=0.02,
                quantile_returns={"Q1": -0.5, "Q2": -0.1, "Q3": 0.1, "Q4": 0.3, "Q5": 0.8},
                long_short_spread_pct=1.3,
                directional_spread_pct=1.3,
                monotonicity=1.0,
                directional_monotonicity=1.0,
                yearly_direction_consistency=1.0,
                subperiod_ics={"2024": 0.04},
            )
            exp_obj = FactorEvaluationResult(
                experiment_id="exp_demo_mined_001",
                factor_id="mined_alpha_demo",
                name="挖掘测试因子",
                hypothesis="测试挖掘档案渲染降级",
                formula_desc="ret_5d / volatility_20d",
                forward_horizon=5,
                embargo_days=5,
                n_trials=12,
                direction=1,
                split=res1.split,
                train_metrics=sm_dummy,
                valid_metrics=sm_dummy,
                test_metrics=sm_dummy,
                max_abs_corr_with_existing=0.35,
                most_correlated_factor="ret_5d",
                existing_factor_corrs={"ret_5d": 0.35},
                multiple_testing_method="bonferroni",
                adjusted_p_value=0.24,
                required_abs_t_stat=2.8,
                oos_backtest=None,
                gate_checks=[GateCheck("multiple_testing_t_stat", False, 2.5, 2.8, "多重检验未通过")],
                passed=False,
                status="rejected",
                rejection_reasons=["多重检验未通过"],
                summary="未通过多重检验",
                evaluated_at=datetime(2026, 12, 6, 12, 0, tzinfo=SHANGHAI),
                draft_path=str(root / "data" / "research" / "candidates" / "mined_alpha_demo.py"),
            )
            save_experiment(settings, exp_obj)
            rep_exp = execute_research_factor_report(settings, factor_id="mined_alpha_demo")
            self.assertEqual(rep_exp["source_kind"], "experiment")
            self.assertEqual(rep_exp["report_id"], "exp_demo_mined_001")
            exp_html = Path(rep_exp["html_path"]).read_text(encoding="utf-8")
            self.assertEqual(find_leaks(exp_html, ctx), [])
            self.assertNotIn(str(root), exp_html)
            self.assertIn("未执行标准初池", exp_html)

            # 5) 路径越界拦截：禁止把研究报告写进源码仓或日常 reports/
            with self.assertRaises(ResearchIsolationError):
                execute_research_factor_report(
                    settings,
                    study_id=res1.study_id,
                    output_path=root / "reports" / "illegal.html",
                )
            with self.assertRaises(ReportError):
                export_factor_report(
                    settings,
                    res1.to_dict(),
                    output_path=SOURCE_ROOT / "illegal_factor_report.html",
                )

            # 6) CLI research factor-report 与 research experiments
            rc_rep = cli_main(
                [
                    "--root",
                    str(root),
                    "research",
                    "factor-report",
                    "--study-id",
                    res1.study_id,
                    "--compare",
                    res2.study_id,
                    "--json",
                ]
            )
            self.assertEqual(rc_rep, 0)
            rc_exp = cli_main(["--root", str(root), "research", "experiments", "--factor-id", "ma20_bias", "--json"])
            self.assertEqual(rc_exp, 0)

            # 7) MCP 工具：quant_research_experiments + quant_research_factor_report + quant_research_factor_study (async_job)
            srv = QuantMCPServer(settings=settings)
            resp_list = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "quant_research_experiments", "arguments": {"factor_id": "ma20_bias"}},
                }
            )
            assert resp_list is not None
            self.assertFalse(resp_list["result"]["isError"])
            list_data = json.loads(resp_list["result"]["content"][0]["text"])
            self.assertEqual(list_data["factor_studies_count"], 1)
            self.assertEqual(list_data["factor_studies"][0]["study_id"], res1.study_id)

            resp_rep = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_factor_report",
                        "arguments": {"factor_id": "ma20_bias", "compare_study_ids": [res2.study_id]},
                    },
                }
            )
            assert resp_rep is not None
            self.assertFalse(resp_rep["result"]["isError"])
            rep_raw_txt = resp_rep["result"]["content"][0]["text"]
            self.assertNotIn(str(root), rep_raw_txt)
            self.assertNotIn(secret_tok, rep_raw_txt)
            rep_mcp = json.loads(rep_raw_txt)
            self.assertEqual(rep_mcp["report_id"], res1.study_id)
            self.assertEqual(rep_mcp["compare_count"], 1)
            self.assertTrue(str(rep_mcp["report_rel_path"]).startswith("data/research/reports/"))

            # 测试 MCP 异步后台研究任务全生命周期（启动 -> 轮询完成 -> 自动产出报告）
            resp_async = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_factor_study",
                        "arguments": {
                            "factor_id": "ret_20d",
                            "start_date": eval_start,
                            "end_date": eval_end,
                            "train_end": train_end,
                            "valid_end": valid_end,
                            "run_backtest": False,
                            "save": True,
                            "export_report": True,
                            "async_job": True,
                        },
                    },
                }
            )
            assert resp_async is not None
            self.assertFalse(resp_async["result"]["isError"])
            job_init = json.loads(resp_async["result"]["content"][0]["text"])
            job_id = job_init["job_id"]
            self.assertTrue(job_id.startswith("fsjob_"))

            deadline = time.monotonic() + 60.0
            final_job = None
            while time.monotonic() < deadline:
                poll_resp = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 13,
                        "method": "tools/call",
                        "params": {"name": "quant_research_experiments", "arguments": {"job_id": job_id}},
                    }
                )
                assert poll_resp is not None
                final_job = json.loads(poll_resp["result"]["content"][0]["text"])["job"]
                if final_job["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.25)
            assert final_job is not None
            self.assertEqual(final_job["status"], "completed", msg=f"异步研究失败: {final_job.get('error')}")
            self.assertTrue(final_job.get("study_id"))
            self.assertTrue(final_job.get("report_filename"))
            self.assertTrue((root / "data" / "research" / "reports" / final_job["report_filename"]).is_file())

            # 8) 同步调用 quant_research_factor_study（含自动出报告与紧凑返回）及非法参数互斥校验
            resp_sync = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 14,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_factor_study",
                        "arguments": {
                            "factor_id": "volatility_20d",
                            "start_date": eval_start,
                            "end_date": eval_end,
                            "train_end": train_end,
                            "valid_end": valid_end,
                            "run_backtest": False,
                            "save": True,
                            "export_report": True,
                            "async_job": False,
                        },
                    },
                }
            )
            assert resp_sync is not None
            self.assertFalse(resp_sync["result"]["isError"])
            sync_txt = resp_sync["result"]["content"][0]["text"]
            self.assertNotIn(str(root), sync_txt)
            self.assertNotIn(secret_tok, sync_txt)
            sync_data = json.loads(sync_txt)
            self.assertEqual(sync_data["factor_id"], "volatility_20d")
            self.assertIsNotNone(sync_data.get("report"))
            self.assertTrue((root / "data" / "research" / "reports" / sync_data["report"]["html_filename"]).is_file())

            resp_bad = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 15,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_factor_report",
                        "arguments": {"study_id": res1.study_id, "experiment_id": "exp_demo_mined_001"},
                    },
                }
            )
            assert resp_bad is not None
            self.assertTrue(resp_bad["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
