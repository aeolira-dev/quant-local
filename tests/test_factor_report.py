"""单因子研究复盘报告（report/charts.py、report/factor_report.py、research/store.py、research/jobs.py、CLI/MCP）单元测试。"""

from __future__ import annotations

import ast
from contextlib import closing
from datetime import date, datetime
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from core.config import SOURCE_ROOT, Settings, load_settings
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
    init_workspace,
)
from factors.registry import discover_factors
from report import (
    ReportError,
    build_sanitize_context,
    export_factor_index,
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
    save_factor_study_record,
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
            self.assertIn('<a href="index.html">← 返回因子总索引</a>', html_text)
            self.assertGreaterEqual(html_text.count("<svg"), 6)
            self.assertIn("daily_h1_next_open_compounded", html_text)
            self.assertIn("图 7：样本内", html_text)

            # 报告导出自动刷新总索引页
            self.assertEqual(rep1["index_html_filename"], "index.html")
            self.assertEqual(rep1["index_rel_path"], "data/research/reports/index.html")
            idx_path = Path(rep1["index_html_path"])
            self.assertEqual(idx_path, (root / "data" / "research" / "reports" / "index.html").resolve())
            self.assertTrue(idx_path.is_file())
            self.assertIn(f'href="{rep1["html_filename"]}"', idx_path.read_text(encoding="utf-8"))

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

            # 同 ID 重导递增 _r2.html 不覆盖，总索引自动切换链接至最新修订版 _r2.html
            rep1_r2 = execute_research_factor_report(settings, study_id=res1.study_id)
            self.assertTrue(rep1_r2["html_filename"].endswith("_r2.html"))
            self.assertIn(f'href="{rep1_r2["html_filename"]}"', idx_path.read_text(encoding="utf-8"))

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
            self.assertEqual(rep_mcp["index_html_filename"], "index.html")
            self.assertEqual(rep_mcp["index_rel_path"], "data/research/reports/index.html")
            self.assertNotIn("index_html_path", rep_mcp)

            # 测试 MCP 异步后台研究任务全生命周期（启动 -> 轮询完成 -> 自动产出报告并刷新总索引）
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
            self.assertEqual(final_job.get("index_html_filename"), "index.html")
            self.assertTrue((root / "data" / "research" / "reports" / final_job["report_filename"]).is_file())
            self.assertIn(
                f'href="{final_job["report_filename"]}"',
                idx_path.read_text(encoding="utf-8"),
            )

            # 8) 同步调用 quant_research_factor_study（默认 export_report=True 自动出报告+刷新总索引）及非法参数互斥校验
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
            self.assertEqual(sync_data["report"]["index_html_filename"], "index.html")
            self.assertEqual(sync_data["report"]["index_rel_path"], "data/research/reports/index.html")
            self.assertTrue((root / "data" / "research" / "reports" / sync_data["report"]["html_filename"]).is_file())
            self.assertIn(
                f'href="{sync_data["report"]["html_filename"]}"',
                idx_path.read_text(encoding="utf-8"),
            )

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


class TestFactorIndexPage(unittest.TestCase):
    """核验离线单文件因子总索引页（data/research/reports/index.html）的聚合、链接、自动刷新、隔离与脱敏。"""

    @staticmethod
    def _make_study_payload(
        study_id: str,
        factor_id: str,
        factor_name: str,
        *,
        verdict: str | None = "pass",
        direction: int = 1,
        test_ic: float = 0.045,
        test_icir: float = 0.48,
        test_t_nw: float = 4.2,
        oos_1x_excess: float | None = 9.5,
        oos_1x_ir: float | None = 0.85,
        oos_2x_excess: float | None = 6.2,
        created_at: str = "2026-12-06T16:00:00+08:00",
        extra_description: str = "",
    ) -> dict:
        payload: dict = {
            "study_id": study_id,
            "factor_id": factor_id,
            "factor_meta": {
                "id": factor_id,
                "name": factor_name,
                "version": "1.0.0",
                "unit": "ratio",
                "warmup_days": 20,
                "description": extra_description or f"{factor_name} 描述",
            },
            "evaluated_col": f"{factor_id}_clean",
            "direction": direction,
            "preprocessed": True,
            "universe_spec": {},
            "preprocess_spec": {},
            "backtest_spec": {},
            "split": {
                "train": {"start_date": "2015-01-05", "end_date": "2020-12-31", "count": 1460},
                "valid": {"start_date": "2021-02-01", "end_date": "2023-12-29", "count": 700},
                "test": {"start_date": "2024-02-01", "end_date": "2026-11-27", "count": 680},
                "forward_horizon": 20,
                "embargo_days": 20,
                "train_valid_embargo": [],
                "valid_test_embargo": [],
                "total_trading_days": 2880,
            },
            "universe_rows": 120000,
            "universe_trading_days": 2880,
            "raw_coverage_by_split": {"train": 0.96, "valid": 0.95, "test": 0.94},
            "clean_coverage_by_split": {"train": 0.95, "valid": 0.94, "test": 0.93},
            "ic_decay_by_split": {
                "train": {
                    "points": [
                        {
                            "horizon": 20,
                            "evaluated_days": 1400,
                            "rank_ic_mean": test_ic * 1.1,
                            "rank_ic_std": 0.09,
                            "icir": test_icir * 1.05,
                            "rank_ic_t_stat": test_t_nw * 1.2,
                            "rank_ic_t_stat_iid": test_t_nw * 1.6,
                            "rank_ic_win_rate": 0.72,
                        }
                    ],
                    "peak_horizon": 20,
                },
                "test": {
                    "points": [
                        {
                            "horizon": 20,
                            "evaluated_days": 650,
                            "rank_ic_mean": test_ic,
                            "rank_ic_std": 0.09,
                            "icir": test_icir,
                            "rank_ic_t_stat": test_t_nw,
                            "rank_ic_t_stat_iid": test_t_nw * 1.4,
                            "rank_ic_win_rate": 0.69,
                        }
                    ],
                    "peak_horizon": 20,
                },
            },
            "yearly_ic_by_horizon": {"20": [{"year": "2024", "days": 240, "rank_ic_mean": test_ic, "icir": test_icir, "win_rate": 0.7}]},
            "quantiles_5": {
                "test": {
                    "20": {
                        "split_name": "test",
                        "horizon": 20,
                        "n_groups": 5,
                        "days": 650,
                        "direction": direction,
                        "group_mean_returns_pct": [-0.6, -0.1, 0.1, 0.4, 0.9],
                        "directional_spread_pct": 1.5,
                        "directional_monotonicity": 1.0,
                    }
                }
            },
            "quantiles_10": {},
            "backtests": (
                [
                    {
                        "window_name": "oos",
                        "slippage_mult": 1.0,
                        "slippage_bps": 10.0,
                        "start_date": "2024-02-01",
                        "end_date": "2026-11-27",
                        "trading_days": 680,
                        "annualized_return_pct": 14.0,
                        "max_drawdown_pct": 12.0,
                        "sharpe_ratio": 1.05,
                        "excess_annualized_return_pct": oos_1x_excess,
                        "information_ratio": oos_1x_ir,
                        "annualized_turnover_pct": 180.0,
                        "bilateral_annualized_turnover_pct": 360.0,
                        "benchmark_code": "H00852.CSI",
                    },
                    {
                        "window_name": "oos",
                        "slippage_mult": 2.0,
                        "slippage_bps": 20.0,
                        "start_date": "2024-02-01",
                        "end_date": "2026-11-27",
                        "trading_days": 680,
                        "annualized_return_pct": 10.5,
                        "max_drawdown_pct": 13.5,
                        "sharpe_ratio": 0.78,
                        "excess_annualized_return_pct": oos_2x_excess,
                        "information_ratio": 0.55,
                        "annualized_turnover_pct": 180.0,
                        "bilateral_annualized_turnover_pct": 360.0,
                        "benchmark_code": "H00852.CSI",
                    },
                ]
                if oos_1x_excess is not None
                else []
            ),
            "warnings": [],
            "n_trials": 4,
            "required_abs_t_stat": 2.5,
            "gate_checks": [],
            "created_at": created_at,
            "elapsed_sec": 8.2,
        }
        if verdict is not None:
            payload["verdict"] = verdict
        return payload

    @staticmethod
    def _write_private_factor(factors_dir: Path, factor_id: str, name: str, description: str) -> Path:
        factors_dir.mkdir(parents=True, exist_ok=True)
        path = factors_dir / f"{factor_id}.py"
        code = (
            "from core.models import FactorValue\n"
            f"META = {{\n"
            f"    'id': {factor_id!r},\n"
            f"    'name': {name!r},\n"
            f"    'version': '1.0.0',\n"
            f"    'visibility': 'private',\n"
            f"    'required_datasets': ('daily_bars',),\n"
            f"    'required_fields': ('close',),\n"
            f"    'warmup_days': 20,\n"
            f"    'depends_on': (),\n"
            f"    'unit': 'ratio',\n"
            f"    'description': {description!r},\n"
            f"}}\n"
            "def compute(ctx, universe):\n"
            "    return {s: FactorValue(value=None, unit='ratio', as_of=ctx.as_of_date, missing_reason='demo') for s in universe}\n"
        )
        path.write_text(code, encoding="utf-8")
        return path

    def test_export_factor_index_mixed_states_counts_and_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_idx_ws"
            init_workspace(root)
            settings = load_settings(root)
            secret_tok = "TEST_INDEX_SECRET_TOKEN_9988776655"
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")

            # 两个私有因子：一个已测2次且有多版本HTML（含 _r2 与 _r10），一个未测试
            self._write_private_factor(
                root / "factors",
                "priv_tested_alpha",
                "私有已测动量因子",
                f"私有因子说明（含测试敏感串 {secret_tok} 与路径 {root}，应自动脱敏）",
            )
            self._write_private_factor(
                root / "factors",
                "priv_untested_beta",
                "私有未测候选因子",
                "尚未运行单因子回测的私有因子",
            )

            public_count = len(discover_factors(settings).list_factors(visibility="public"))
            self.assertGreater(public_count, 0)

            # 1) priv_tested_alpha: 两次研究（旧 reject，新 pass），且存在 base / _r2 / _r10 三个 HTML
            save_factor_study_record(
                settings,
                self._make_study_payload(
                    "study_20250101_090000_000001",
                    "priv_tested_alpha",
                    "私有已测动量因子",
                    verdict="reject",
                    test_ic=0.005,
                    test_t_nw=0.6,
                    oos_1x_excess=-2.1,
                    created_at="2025-01-01T15:30:00+08:00",
                ),
            )
            save_factor_study_record(
                settings,
                self._make_study_payload(
                    "study_20261207_093638_034700",
                    "priv_tested_alpha",
                    "私有已测动量因子",
                    verdict="pass",
                    direction=-1,
                    test_ic=-0.062,
                    test_t_nw=-5.8,
                    oos_1x_excess=12.4,
                    created_at="2026-12-07T09:36:38+08:00",
                ),
            )

            # 2) ma20_bias（公开）: watch，有 _r2.html 修订版
            save_factor_study_record(
                settings,
                self._make_study_payload(
                    "study_20261206_100000_000001",
                    "ma20_bias",
                    "20日均线乖离率",
                    verdict="watch",
                    test_ic=-0.031,
                    test_t_nw=-3.1,
                    oos_1x_excess=4.2,
                    created_at="2026-12-06T10:00:00+08:00",
                ),
            )

            # 3) ret_5d（公开）: filter_only，有单版 .html
            save_factor_study_record(
                settings,
                self._make_study_payload(
                    "study_20261206_110000_000001",
                    "ret_5d",
                    "5日收益率",
                    verdict="filter_only",
                    test_ic=-0.028,
                    test_t_nw=-2.9,
                    oos_1x_excess=-0.8,
                    created_at="2026-12-06T11:00:00+08:00",
                ),
            )

            # 4) ret_20d（公开）: reject，有 JSON 但尚无 HTML
            save_factor_study_record(
                settings,
                self._make_study_payload(
                    "study_20261206_120000_000001",
                    "ret_20d",
                    "20日收益率",
                    verdict="reject",
                    test_ic=0.008,
                    test_t_nw=0.9,
                    oos_1x_excess=-4.5,
                    created_at="2026-12-06T12:00:00+08:00",
                ),
            )

            # 5) removed_legacy_factor（已从注册表移除的历史研究）: 未定级 unrated，尚无 HTML
            save_factor_study_record(
                settings,
                self._make_study_payload(
                    "study_20250601_120000_000001",
                    "removed_legacy_factor",
                    "已移除旧因子",
                    verdict=None,
                    test_ic=0.022,
                    test_t_nw=2.1,
                    oos_1x_excess=None,
                    created_at="2025-06-01T12:00:00+08:00",
                ),
            )

            rep_dir = root / "data" / "research" / "reports"
            rep_dir.mkdir(parents=True, exist_ok=True)
            # 模拟已存在单版与多版本 HTML（含 _r2 与 _r10 验证数值比较而非字典序）
            (rep_dir / "study_20261207_093638_034700.html").write_text("<html>base</html>", encoding="utf-8")
            (rep_dir / "study_20261207_093638_034700_r2.html").write_text("<html>r2</html>", encoding="utf-8")
            (rep_dir / "study_20261207_093638_034700_r10.html").write_text("<html>r10</html>", encoding="utf-8")
            (rep_dir / "study_20261206_100000_000001.html").write_text("<html>base</html>", encoding="utf-8")
            (rep_dir / "study_20261206_100000_000001_r2.html").write_text("<html>r2</html>", encoding="utf-8")
            (rep_dir / "study_20261206_110000_000001.html").write_text("<html>single</html>", encoding="utf-8")

            idx = export_factor_index(settings)
            self.assertEqual(idx.html_path, (rep_dir / "index.html").resolve())
            self.assertTrue(idx.html_path.is_file())

            # 精确核验各项统计计数
            self.assertEqual(idx.private_count, 2)
            self.assertEqual(idx.public_count, public_count)
            self.assertEqual(idx.archived_count, 1)
            self.assertEqual(idx.total_factors, public_count + 2 + 1)
            self.assertEqual(idx.tested_count, 5)
            self.assertEqual(idx.untested_count, idx.total_factors - 5)
            self.assertEqual(idx.with_report_count, 3)
            self.assertEqual(idx.total_studies_count, 6)
            self.assertEqual(
                idx.verdict_counts,
                {
                    "pass": 1,
                    "watch": 1,
                    "filter_only": 1,
                    "reject": 1,
                    "unrated": 1,
                    "untested": idx.untested_count,
                },
            )

            rows_by_id = {r.factor_id: r for r in idx.view.rows}
            # 私有已测2次，优先最新研究且链接 _r10.html
            r_priv = rows_by_id["priv_tested_alpha"]
            self.assertEqual(r_priv.visibility, "private")
            self.assertEqual(r_priv.study_count, 2)
            self.assertEqual(r_priv.latest_study_id, "study_20261207_093638_034700")
            self.assertEqual(r_priv.verdict, "pass")
            self.assertEqual(r_priv.report_filename, "study_20261207_093638_034700_r10.html")

            # 公开已测 _r2.html 优先于 base.html
            self.assertEqual(rows_by_id["ma20_bias"].report_filename, "study_20261206_100000_000001_r2.html")
            self.assertEqual(rows_by_id["ret_5d"].report_filename, "study_20261206_110000_000001.html")
            # 已测无 HTML
            self.assertTrue(rows_by_id["ret_20d"].tested)
            self.assertIsNone(rows_by_id["ret_20d"].report_filename)
            # 私有未测因子
            self.assertFalse(rows_by_id["priv_untested_beta"].tested)
            self.assertEqual(rows_by_id["priv_untested_beta"].visibility, "private")
            self.assertEqual(rows_by_id["priv_untested_beta"].verdict, "untested")
            # 已归档/未注册因子
            r_arch = rows_by_id["removed_legacy_factor"]
            self.assertFalse(r_arch.is_registered)
            self.assertEqual(r_arch.visibility, "archived")
            self.assertEqual(r_arch.source_label, "已归档/未注册")
            self.assertEqual(r_arch.verdict, "unrated")

            # 核验 HTML 内容、相对链接、交互控件、零外链与脱敏
            html_text = idx.html_path.read_text(encoding="utf-8")
            self.assertIn('href="study_20261207_093638_034700_r10.html"', html_text)
            self.assertIn('href="study_20261206_100000_000001_r2.html"', html_text)
            self.assertIn('href="study_20261206_110000_000001.html"', html_text)
            self.assertIn("共 2 次", html_text)
            self.assertIn("未导出报告", html_text)
            self.assertIn("未测试", html_text)
            self.assertIn("已归档/未注册", html_text)
            self.assertIn('id="index-search"', html_text)
            self.assertIn('id="index-source"', html_text)
            self.assertIn('id="index-verdict"', html_text)
            self.assertIn('id="index-tested"', html_text)
            self.assertIn('data-sort-key="abs_ic"', html_text)
            self.assertIn('data-sort-key="abs_t_nw"', html_text)
            self.assertIn('data-sort-key="oos_excess"', html_text)
            self.assertIn('data-sort-key="tested_at"', html_text)

            url_parser = _ExternalUrlFinder()
            url_parser.feed(html_text)
            self.assertEqual(url_parser.external, [])

            ctx = build_sanitize_context(settings, include_account_amounts=False)
            self.assertEqual(find_leaks(html_text, ctx), [])
            self.assertNotIn(secret_tok, html_text)
            self.assertNotIn(str(root), html_text)
            self.assertNotIn("initial_cash_cents", html_text)

    def test_export_factor_report_auto_refreshes_index_and_external_output_non_pollution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_auto_ws"
            external_dir = Path(tmp) / "external_out"
            init_workspace(root)
            settings = load_settings(root)

            payload = self._make_study_payload(
                "study_20261207_100000_000111",
                "ma20_bias",
                "20日均线乖离率",
                verdict="pass",
            )
            save_factor_study_record(settings, payload)

            # 1) 直接调用 export_factor_report 自动落盘单因子报告 + 自动刷新默认 index.html
            exp1 = export_factor_report(settings, payload)
            default_index = (root / "data" / "research" / "reports" / "index.html").resolve()
            self.assertEqual(exp1.index_html_path, default_index)
            self.assertEqual(exp1.index_html_filename, "index.html")
            self.assertTrue(default_index.is_file())
            self.assertIn('<a href="index.html">← 返回因子总索引</a>', exp1.html_path.read_text(encoding="utf-8"))
            self.assertIn(f'href="{exp1.html_filename}"', default_index.read_text(encoding="utf-8"))

            # 2) 同 study_id 二次导出生成 _r2.html，自动刷新 index.html 指向 _r2.html
            exp2 = export_factor_report(settings, payload)
            self.assertTrue(exp2.html_filename.endswith("_r2.html"))
            self.assertIn(f'href="{exp2.html_filename}"', default_index.read_text(encoding="utf-8"))

            # 3) 指定外部自定义 output_path 时，不污染外部目录（仅刷新默认目录 index.html）
            custom_file = external_dir / "custom_copy.html"
            exp_ext = export_factor_report(settings, payload, output_path=custom_file)
            self.assertTrue(custom_file.is_file())
            self.assertFalse((external_dir / "index.html").exists())
            self.assertEqual(exp_ext.index_html_path, default_index)
            self.assertTrue(default_index.is_file())

    def test_factor_index_isolation_and_leak_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_guard_ws"
            init_workspace(root)
            settings = load_settings(root)
            secret_tok = "SECRET_LEAK_CANARY_44556677"
            (root / ".env").write_text(f"FUYAO_API_KEY={secret_tok}\n", encoding="utf-8")

            # 禁止写入 SOURCE_ROOT
            with self.assertRaises(ReportError):
                export_factor_index(settings, output_path=SOURCE_ROOT / "illegal_factor_index.html")

            # 禁止经由工作区入口写入日常选股 reports/ 目录
            with self.assertRaises(ResearchIsolationError):
                execute_research_factor_report(
                    settings,
                    rebuild_index=True,
                    output_path=root / "reports" / "illegal_index.html",
                )

            # 强制 find_leaks() 闸门拦截：若渲染产物残留密钥/账本金额字段/本机路径，立即中止且不落盘
            default_index = root / "data" / "research" / "reports" / "index.html"
            with mock.patch(
                "report.factor_report.render_factor_index_html",
                return_value=f"<html><body>leaked {secret_tok} initial_cash_cents=100 {root}</body></html>",
            ):
                with self.assertRaises(ReportError) as cm:
                    export_factor_index(settings)
                self.assertIn("脱敏自检未通过", str(cm.exception))
            self.assertFalse(default_index.exists())

    def test_mcp_and_cli_zero_arg_rebuild_index_and_backfill_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_rebuild_ws"
            init_workspace(root)
            settings = load_settings(root)
            secret_tok = "MCP_REBUILD_SECRET_999888777"
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")

            p1 = self._make_study_payload(
                "study_20261207_080000_000001",
                "ma20_bias",
                "20日均线乖离率",
                verdict="pass",
                created_at="2026-12-07T08:00:00+08:00",
            )
            p2 = self._make_study_payload(
                "study_20261207_081000_000002",
                "ret_5d",
                "5日收益率",
                verdict="watch",
                created_at="2026-12-07T08:10:00+08:00",
            )
            save_factor_study_record(settings, p1)
            save_factor_study_record(settings, p2)

            srv = QuantMCPServer(settings=settings)
            # 1) 无参数调用 quant_research_factor_report -> 一键重刷总索引（不补导 HTML）
            resp_idx = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 101,
                    "method": "tools/call",
                    "params": {"name": "quant_research_factor_report", "arguments": {}},
                }
            )
            assert resp_idx is not None
            self.assertFalse(resp_idx["result"]["isError"])
            raw_idx = resp_idx["result"]["content"][0]["text"]
            self.assertNotIn(str(root), raw_idx)
            self.assertNotIn(secret_tok, raw_idx)
            idx_data = json.loads(raw_idx)
            self.assertEqual(idx_data["mode"], "index_only")
            self.assertEqual(idx_data["index_html_filename"], "index.html")
            self.assertEqual(idx_data["index_rel_path"], "data/research/reports/index.html")
            self.assertNotIn("index_html_path", idx_data)
            self.assertEqual(idx_data["tested_count"], 2)
            self.assertEqual(idx_data["with_report_count"], 0)
            self.assertEqual(idx_data["backfilled_count"], 0)

            # 2) 带 backfill_missing=True -> 自动补导 2 份缺失 HTML 并刷新总索引
            resp_bf = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 102,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_factor_report",
                        "arguments": {"rebuild_index": True, "backfill_missing": True},
                    },
                }
            )
            assert resp_bf is not None
            self.assertFalse(resp_bf["result"]["isError"])
            bf_data = json.loads(resp_bf["result"]["content"][0]["text"])
            self.assertEqual(bf_data["backfilled_count"], 2)
            self.assertEqual(bf_data["with_report_count"], 2)
            idx_html = (root / "data" / "research" / "reports" / "index.html").read_text(encoding="utf-8")
            self.assertIn('href="study_20261207_080000_000001.html"', idx_html)
            self.assertIn('href="study_20261207_081000_000002.html"', idx_html)

            # 3) CLI --rebuild-index 验收
            rc = cli_main(["--root", str(root), "research", "factor-report", "--rebuild-index", "--json"])
            self.assertEqual(rc, 0)


class _VisibleTextExtractor(HTMLParser):
    """提取正文可见文本（排除 style/script 与默认折叠的原始档案附录 sec-appendix）。"""

    def __init__(self) -> None:
        super().__init__()
        self._skip_stack: list[str] = []
        self._appendix_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag in ("style", "script"):
            self._skip_stack.append(tag)
        if tag == "details" and attr_map.get("id") == "sec-appendix":
            self._appendix_depth = 1
        elif self._appendix_depth > 0:
            self._appendix_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._skip_stack and self._skip_stack[-1] == tag:
            self._skip_stack.pop()
        if self._appendix_depth > 0:
            self._appendix_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_stack and self._appendix_depth == 0:
            s = " ".join(data.split())
            if s:
                self.chunks.append(s)


def _extract_visible_text(html_text: str) -> str:
    parser = _VisibleTextExtractor()
    parser.feed(html_text)
    return "\n".join(parser.chunks)


class TestFactorReportReadabilityUpgrade(unittest.TestCase):
    """核验单因子复盘报告与总索引页可读性改造的全部 P0/P1 验收点与存量重导兼容性。"""

    def test_reject_reason_labels_cover_rust_bridge_and_render_chinese_only(self) -> None:
        from backtest.rust_bridge import REJECT_REASON_MAP
        from report.factor_report import REJECT_REASON_LABELS

        missing = set(REJECT_REASON_MAP.keys()) - set(REJECT_REASON_LABELS.keys())
        self.assertEqual(missing, set(), msg=f"REJECT_REASON_LABELS 缺少 rust_bridge 键: {missing}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_rej_ws"
            init_workspace(root)
            settings = load_settings(root)
            payload = TestFactorIndexPage._make_study_payload(
                "study_20261207_150000_000001",
                "turnover_mean_20d",
                "20日平均换手率",
                verdict="pass",
                direction=-1,
            )
            payload["backtests"][0]["rejected_by_reason"] = {
                "SUSPENDED_OR_NO_PRICE": 18,
                "LIMIT_UP_NO_BUY": 9,
                "LIMIT_DOWN_NO_SELL": 4,
                "ABOVE_MAX_PRICE": 2,
                "NO_POSITION": 1,
            }
            exp = export_factor_report(settings, payload, refresh_index=False)
            vis = _extract_visible_text(exp.html_path.read_text(encoding="utf-8"))
            self.assertIn("标的停牌、零成交量或缺少有效价格，不可成交", vis)
            self.assertIn("触及涨停价，涨停无法买入", vis)
            self.assertIn("触及跌停价，跌停无法卖出", vis)
            self.assertIn("成交参考价高于最高可接受限价", vis)
            self.assertIn("无该标的持仓", vis)
            for raw_code in ("SUSPENDED_OR_NO_PRICE", "LIMIT_UP_NO_BUY", "LIMIT_DOWN_NO_SELL", "ABOVE_MAX_PRICE", "NO_POSITION"):
                self.assertNotIn(raw_code, vis, msg=f"正文可见区不应裸露拒单英文码: {raw_code}")

    def test_chart_y_floor_prevents_negative_nav_ticks_and_custom_bar_legend(self) -> None:
        import re

        tick_pat = r'text-anchor="end"[^>]*>([+-]?\d+\.\d+)</text>'
        svg_unbounded = render_line_chart_svg(
            [{"label": "Q1（做多顶组）", "points": [("2020-01-02", 1.0), ("2026-11-27", 14.8)]}],
            y_format="{:.2f}",
            ref_line=1.0,
        )
        unbounded_ticks = [float(m) for m in re.findall(tick_pat, svg_unbounded)]
        self.assertTrue(unbounded_ticks)
        self.assertLess(min(unbounded_ticks), 0.0)

        svg_nav = render_line_chart_svg(
            [{"label": "Q1（做多顶组）", "points": [("2020-01-02", 1.0), ("2026-11-27", 14.8)]}],
            y_format="{:.2f}",
            ref_line=1.0,
            y_floor=0.0,
        )
        ticks = [float(m) for m in re.findall(tick_pat, svg_nav)]
        self.assertTrue(ticks)
        self.assertGreaterEqual(min(ticks), 0.0, msg=f"净值图 Y 轴出现负数刻度: {ticks}")

        svg_bar = render_bar_chart_svg(
            ["2021", "2022", "2023"],
            [{"label": "分年同向 RankIC", "values": [0.09, -0.02, 0.11], "pos_color": "#e11d48", "neg_color": "#16a34a"}],
            pos_label="同向有效",
            neg_label="当年反转",
        )
        self.assertIn("同向有效", svg_bar)
        self.assertIn("当年反转", svg_bar)
        self.assertNotIn(">正向<", svg_bar)
        self.assertNotIn(">负向<", svg_bar)

    def test_p0_p1_readability_kpi_gates_legacy_normalization_and_chinese_names(self) -> None:
        import re

        # 1) 直接核验 _evaluate_study_gates 失败分支无 16 位浮点尾数且 p<0.0001 不显示为 0
        q5 = QuantileGroupResult(
            split_name="test",
            horizon=20,
            n_groups=5,
            days=600,
            direction=-1,
            group_mean_returns_pct=(0.2, 0.1, 0.0, -0.1, -0.2),
            group_excess_ew_pct=(0.1, 0.0, -0.1, -0.2, -0.3),
            group_beat_ew_rates=(0.55, 0.5, 0.45, 0.4, 0.35),
            monotonicity=-0.4,
            directional_monotonicity=0.4,
            long_short_spread_pct=-0.4,
            directional_spread_pct=0.4,
        )
        bt_helper = TestVerdictGateBranches()
        dec_fail = {
            "train": bt_helper._make_decay(-0.05, -0.45, -5.0, 0.0),
            "test": bt_helper._make_decay(-0.018112, -0.151234, -1.12345, 0.17280405000000003),
        }
        checks_fail, _, _, summary_fail, _, _, _ = _evaluate_study_gates(
            factor_id="fail_demo",
            dir_h=20,
            direction=-1,
            clean_cov={"train": 0.95, "valid": 0.94, "test": 0.93},
            ic_decay_map=dec_fail,
            yearly_ic_map={20: [{"year": "2024", "days": 240, "rank_ic_mean": -0.018, "icir": -0.15, "win_rate": 0.52}]},
            quantiles_5={"test": {20: q5}},
            long_short_attr={"test": {"q5": {"long_group": "Q1", "short_group": "Q5", "long_excess_ew_pct": -0.12345, "short_excess_ew_pct": -0.2, "long_contribution_share": 0.2}}},
            correlations={"max_abs_corr_with_anchors": 0.42, "most_correlated_anchor": "amount_mean_20d", "factor_names": {"amount_mean_20d": "20日均成交额"}},
            backtests=(bt_helper._make_bt(1.0, -3.1444, -0.2512), bt_helper._make_bt(2.0, -5.2345, -0.4123)),
            gate=StudyGateConfig(),
            n_trials=4,
            has_delisted_stocks=True,
            warnings=(),
            run_backtest=True,
            ran_neighbor_backtest=False,
            ran_random_baseline=False,
            ran_orth=False,
        )
        all_reasons = "\n".join(str(c["reason"]) for c in checks_fail) + "\n" + summary_fail
        self.assertNotIn("0.6912162", all_reasons)
        self.assertNotIn("0.018112", all_reasons)
        self.assertNotIn("-3.1444%", all_reasons)
        self.assertIn("0.6912", all_reasons)
        self.assertIn("0.0181", all_reasons)
        self.assertIn("-3.14%", all_reasons)
        self.assertIn("核心必过项", summary_fail)

        # 2) 完整负向 pass 报告 + 历史旧字段重导规范化
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_read_ws"
            init_workspace(root)
            settings = load_settings(root)
            TestFactorIndexPage._write_private_factor(
                root / "factors",
                "priv_corr_alpha",
                "私有量价动能因子",
                "用于核验图 7 与文字自动映射私有因子中文名",
            )

            p_pass = TestFactorIndexPage._make_study_payload(
                "study_20261207_134559_704200",
                "turnover_mean_20d",
                "20日平均换手率",
                verdict="pass",
                direction=-1,
                test_ic=-0.1119,
                test_icir=-0.890,
                test_t_nw=-6.71,
                oos_1x_excess=9.1636,
                oos_1x_ir=0.661,
                oos_2x_excess=6.68,
            )
            p_pass["split"]["test"]["start_date"] = "2024-01-30"
            p_pass["backtests"][0]["start_date"] = "2024-01-02"
            p_pass["backtests"][0]["mean_max_industry_count"] = 16.95
            p_pass["backtests"][0]["max_industry_count"] = 37
            p_pass["backtests"][0]["mean_top1_industry_pct"] = 33.9
            p_pass["backtests"][0]["nav_curve"] = [
                {"d": "2024-01-02", "nav": 1.0, "bench": 1.0, "excess": 1.0},
                {"d": "2026-11-27", "nav": 12.5, "bench": 2.2, "excess": 5.6},
            ]
            p_pass["backtests"][1]["start_date"] = "2024-01-02"
            p_pass["backtests"][1]["information_ratio"] = 0.496
            p_pass["adjusted_p_value"] = 0.0
            p_pass["long_short_attribution"] = {
                "test": {"q5": {"long_group": "Q1", "short_group": "Q5", "long_excess_ew_pct": 1.52, "short_excess_ew_pct": -1.28, "long_contribution_share": 0.54}}
            }
            p_pass["quantile_nav_series"] = {
                "method": "daily_h1_next_open_compounded",
                "points": [
                    {"d": "2020-01-02", "Q1": 1.0, "Q2": 1.0, "Q3": 1.0, "Q4": 1.0, "Q5": 1.0, "ew": 1.0},
                    {"d": "2026-11-27", "Q1": 15.2, "Q2": 7.0, "Q3": 3.5, "Q4": 1.5, "Q5": 0.4, "ew": 3.8},
                ],
            }
            p_pass["quantiles_10"] = {
                "test": {
                    "20": {
                        "split_name": "test",
                        "horizon": 20,
                        "n_groups": 10,
                        "days": 650,
                        "direction": -1,
                        "group_mean_returns_pct": [2.0, 1.5, 1.0, 0.6, 0.2, -0.1, -0.4, -0.7, -1.0, -1.4],
                        "group_excess_ew_pct": [1.8, 1.2, 0.7, 0.3, 0.0, -0.2, -0.5, -0.8, -1.1, -1.5],
                        "directional_monotonicity": 1.0,
                    }
                }
            }
            p_pass["correlations"] = {
                "anchor_corrs": {"amount_mean_20d": 0.42, "priv_corr_alpha": -0.18},
                "style_corrs": {"ret_20d": 0.31},
                "max_abs_corr_with_anchors": 0.42,
                "most_correlated_anchor": "amount_mean_20d",
                "max_abs_corr_with_styles": 0.31,
                "most_correlated_style": "ret_20d",
            }
            p_pass["gate_checks"] = [
                {"name": "coverage_train", "passed": True, "required": True, "actual": 0.9513, "threshold": 0.6, "reason": "Train 覆盖率 95.1% >= 60.0%"},
                {"name": "train_test_sign_match", "passed": True, "required": True, "actual": "train=-0.1180, test=-0.1119", "threshold": "same_sign", "reason": "Test H20 RankIC=-0.1119 与 Train 一致"},
                {"name": "multiple_testing_t_nw", "passed": True, "required": True, "actual": 6.71, "threshold": 2.5, "reason": "Test |t_nw|=6.71 >= 2.50（n_trials=4, p_adj=0.0000）"},
                {"name": "yearly_direction_consistency", "passed": True, "required": True, "actual": 0.75, "threshold": 0.5, "reason": "Full 4 个自然年方向一致率 75.0% >= 50.0%"},
                {"name": "anchor_correlation_cap", "passed": True, "required": True, "actual": 0.42, "threshold": 0.7, "reason": "样本内与主因子池最大 |相关|=0.420 (amount_mean_20d) <= 0.700"},
                {"name": "oos_1x_excess_ann", "passed": True, "required": True, "actual": 9.1636, "threshold": "> +0.0%", "reason": "OOS 1x 年化超额 +9.16% > 0%"},
                {"name": "oos_1x_ir", "passed": True, "required": False, "actual": 0.661, "threshold": 0.3, "reason": "OOS 1x IR=+0.661（参考项）"},
            ]
            p_pass["verdict_summary"] = "旧模板文案：通过全部 6 项"
            p_pass["limitations"] = [
                "未附跑多档组合参数邻域回测（compare_backtest_specs 未启用），可通过 compare_study_ids 做同族横向对比。",
                "未开启随机选股对照基线（run_random_baseline=True 可开启）。",
                "未开启相对主因子池的顺序正交化检验（orth_against_anchors=True 可开启）。",
            ]

            exp_pass = export_factor_report(settings, p_pass, refresh_index=False)
            html_pass = exp_pass.html_path.read_text(encoding="utf-8")
            vis_pass = _extract_visible_text(html_pass)

            # 闸门计数前后统一
            self.assertGreaterEqual(vis_pass.count("核心必过项"), 2)
            self.assertIn("6/6", vis_pass)
            self.assertIn("另含", vis_pass)
            self.assertIn("参考项", vis_pass)
            # KPI 对称与清晰口径
            self.assertNotIn("/ IR", vis_pass)
            self.assertIn("超额信息比率 +0.661", vis_pass)
            self.assertIn("超额信息比率 +0.496", vis_pass)
            self.assertIn("t = -6.71", vis_pass)
            self.assertIn("|t| ≥ 2.50 通过", vis_pass)
            self.assertIn("< 0.0001", vis_pass)
            self.assertIn("样本内与主因子池最大 |相关|", vis_pass)
            # 行业集中度清晰排版
            self.assertIn("日均 16.95 只（占 33.9%）｜峰值 37 只", vis_pass)
            # 第 5 章分组表头与口径区别 + 第 6 章隔离带说明
            self.assertIn("Q1 最低（做多顶组）", vis_pass)
            self.assertIn("Q5 最高（做空底组）", vis_pass)
            self.assertIn("相对初池等权的超额收益", vis_pass)
            self.assertIn("隔离带缓冲期", vis_pass)
            # 图 3 / 图 5 图例与图 7 公开+私有因子中文名
            self.assertIn("同向有效", html_pass)
            self.assertIn("当年反转", html_pass)
            self.assertIn("跑赢初池", html_pass)
            self.assertIn("跑输初池", html_pass)
            self.assertIn("20日均成交额（amount_mean_20d）", vis_pass)
            self.assertIn("私有量价动能因子（priv_corr_alpha）", vis_pass)
            # 第 8 章全中文、去代码参数名、去 same_sign、术语悬浮提示与速查表
            self.assertIn("方向一致", vis_pass)
            self.assertIn("95.1%", vis_pass)
            self.assertIn("≥ 60.0%", vis_pass)
            self.assertIn('<abbr class="term"', html_pass)
            self.assertIn("指标口径速查", vis_pass)
            for forbidden in ("same_sign", "(Limitations)", "compare_backtest_specs", "run_random_baseline", "orth_against_anchors", "Test(OOS)", "n_trials="):
                self.assertNotIn(forbidden, vis_pass, msg=f"正文可见区残留代码黑话: {forbidden}")
            # 图 4 / 6A / 6B 净值图 Y 轴零负刻度
            nav_svg_checked = 0
            for svg in re.findall(r"<svg.*?</svg>", html_pass, flags=re.S):
                if "净值" in svg:
                    nav_svg_checked += 1
                    ticks_nav = [float(m) for m in re.findall(r'text-anchor="end"[^>]*>([+-]?\d+\.\d+)</text>', svg)]
                    self.assertTrue(ticks_nav)
                    self.assertGreaterEqual(min(ticks_nav), 0.0, msg=f"净值 SVG 出现负刻度: {ticks_nav}")
            self.assertGreaterEqual(nav_svg_checked, 3)

            # 3) 无主因子池（仅基础风格池）+ 历史未格式化失败文案重导验证
            p_style_only = TestFactorIndexPage._make_study_payload(
                "study_20261207_142405_148600",
                "ret_20d",
                "20日收益率",
                verdict="reject",
                direction=-1,
                test_ic=-0.018112,
                test_t_nw=-1.12,
                oos_1x_excess=-3.1444,
            )
            p_style_only["correlations"] = {
                "anchor_corrs": {},
                "style_corrs": {"volatility_20d": 0.48},
                "max_abs_corr_with_styles": 0.48,
                "most_correlated_style": "volatility_20d",
            }
            p_style_only["gate_checks"] = [
                {"name": "multiple_testing_t_nw", "passed": False, "required": True, "actual": 1.12, "threshold": 2.5, "reason": "Test |t_nw|=1.12 < 2.50（n_trials=4, p_adj=0.6912162000000001）"},
                {"name": "oos_1x_excess_ann", "passed": False, "required": True, "actual": -3.1444, "threshold": "> +0.0%", "reason": "OOS 1x 年化超额 -3.1444% <= 0"},
            ]
            exp_style = export_factor_report(settings, p_style_only, refresh_index=False)
            vis_style = _extract_visible_text(exp_style.html_path.read_text(encoding="utf-8"))
            self.assertIn("样本内与基础风格池最大 |相关|", vis_style)
            self.assertIn("20日收益波动率（volatility_20d）", vis_style)
            self.assertNotIn("0.6912162", vis_style)
            self.assertIn("0.6912", vis_style)
            self.assertNotIn("-3.1444%", vis_style)
            self.assertIn("-3.14%", vis_style)

    def test_index_symmetric_1x_2x_sqlite_migration_and_batch_overwrite_reexport(self) -> None:
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_mig_ws"
            init_workspace(root)
            settings = load_settings(root)

            payload = TestFactorIndexPage._make_study_payload(
                "study_20261207_134559_704200",
                "turnover_mean_20d",
                "20日平均换手率",
                verdict="pass",
                direction=-1,
                test_ic=-0.1119,
                test_icir=-0.890,
                test_t_nw=-6.71,
                oos_1x_excess=9.16,
                oos_1x_ir=0.661,
                oos_2x_excess=6.68,
            )
            payload["backtests"][1]["information_ratio"] = 0.496
            save_factor_study_record(settings, payload)

            # 模拟历史旧表结构（移除 oos_2x_ir 列，验证无损 ALTER TABLE 迁移 + 只读回读 JSON 补全）
            db_path = root / "data" / "research" / "experiments.sqlite"
            with closing(sqlite3.connect(db_path)) as conn:
                with conn:
                    conn.execute("ALTER TABLE factor_studies DROP COLUMN oos_2x_ir")
            rows = list_factor_studies(settings)
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]["oos_2x_ir"]), 0.496, places=4)
            with closing(sqlite3.connect(db_path)) as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(factor_studies)").fetchall()}
            self.assertIn("oos_2x_ir", cols)

            # 模拟历史旧版 _r2.html（无返回索引导航条），验证 backfill_missing + overwrite 原位刷新且不递增 _r3.html
            rep_dir = root / "data" / "research" / "reports"
            rep_dir.mkdir(parents=True, exist_ok=True)
            r2_file = rep_dir / "study_20261207_134559_704200_r2.html"
            r2_file.write_text("<html><body>OLD_TEMPLATE_NO_NAV</body></html>", encoding="utf-8")

            res = execute_research_factor_report(
                settings,
                rebuild_index=True,
                backfill_missing=True,
                overwrite=True,
            )
            self.assertEqual(res["backfilled_count"], 1)
            self.assertFalse((rep_dir / "study_20261207_134559_704200_r3.html").exists())
            refreshed_r2 = r2_file.read_text(encoding="utf-8")
            self.assertNotIn("OLD_TEMPLATE_NO_NAV", refreshed_r2)
            self.assertIn('<a href="index.html">← 返回因子总索引</a>', refreshed_r2)

            # 核验总索引页 1x/2x 双列对称、零英文评级后缀与新检索占位文案
            idx_html = (rep_dir / "index.html").read_text(encoding="utf-8")
            idx_vis = _extract_visible_text(idx_html)
            self.assertIn('href="study_20261207_134559_704200_r2.html"', idx_html)
            self.assertIn('data-sort-key="oos_excess"', idx_html)
            self.assertIn('data-sort-key="oos_2x_excess"', idx_html)
            self.assertIn("超额信息比率 +0.661", idx_vis)
            self.assertIn("超额信息比率 +0.496", idx_vis)
            self.assertIn("+9.16%", idx_vis)
            self.assertIn("+6.68%", idx_vis)
            self.assertIn('placeholder="输入因子代码、中文名或档案号"', idx_html)
            for eng_suffix in ("(pass)", "(watch)", "(filter_only)", "(reject)", "(untested)", "(unrated)"):
                self.assertNotIn(eng_suffix, idx_vis, msg=f"总索引页不应保留冗余英文后缀: {eng_suffix}")

            # 核验 CLI 批量原位重导入口
            rc = cli_main(
                [
                    "--root",
                    str(root),
                    "research",
                    "factor-report",
                    "--rebuild-index",
                    "--backfill-missing",
                    "--overwrite",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)


class TestFactorAttributionMigrationAndHeatmap(unittest.TestCase):
    """核验单因子绩效归因卡片/热力图、旧版 SQLite 6 列无损迁移、旧 JSON 只读回填与零重算重导。"""

    def test_single_factor_report_risk_cards_yearly_enrichment_and_monthly_heatmap(self) -> None:
        from research.factor_lab import BufferedBacktestSummary

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_attr_ws"
            init_workspace(root)
            settings = load_settings(root)

            payload = TestFactorIndexPage._make_study_payload(
                "study_20261208_100000_000101",
                "turnover_mean_20d",
                "20日平均换手率",
                verdict="pass",
                direction=-1,
                oos_1x_excess=11.4,
                oos_1x_ir=0.92,
                oos_2x_excess=8.8,
            )
            payload["backtests"][0].update(
                {
                    "total_return_pct": 42.5,
                    "excess_total_return_pct": 28.6,
                    "max_drawdown_start": "2024-06-03",
                    "max_drawdown_end": "2024-08-19",
                    "annualized_volatility_pct": 18.2,
                    "calmar_ratio": 1.1667,
                    "sortino_ratio": 1.54,
                    "max_underwater_days": 64,
                    "excess_max_drawdown_pct": 6.4,
                    "excess_max_drawdown_start": "2025-02-05",
                    "excess_max_drawdown_end": "2025-03-18",
                    "excess_calmar_ratio": 1.7813,
                    "excess_max_underwater_days": 38,
                    "tracking_error_pct": 12.39,
                    "excess_win_rate_pct": 54.8,
                    "excess_profit_loss_ratio": 1.19,
                    "monthly_excess_win_rate_pct": 66.7,
                    "win_rate_pct": 58.2,
                    "profit_loss_ratio": 1.42,
                    "total_fees_ratio_pct": 2.35,
                    "filled_orders_count": 190,
                    "rejected_orders_count": 10,
                    "yearly_breakdown": [
                        {
                            "year": "2024",
                            "days": 242,
                            "strat_ret_pct": 18.5,
                            "bench_ret_pct": 7.2,
                            "excess_pct": 11.3,
                            "strat_mdd_pct": 9.8,
                            "sharpe_ratio": 0.94,
                            "annualized_volatility_pct": 17.6,
                            "calmar_ratio": 1.89,
                            "ir": 0.91,
                            "excess_mdd_pct": 4.9,
                            "monthly_excess_win_rate_pct": 66.7,
                        },
                        {
                            "year": "2025",
                            "days": 240,
                            "strat_ret_pct": 21.0,
                            "bench_ret_pct": 9.4,
                            "excess_pct": 11.6,
                            "strat_mdd_pct": 11.2,
                            "sharpe_ratio": 1.12,
                            "annualized_volatility_pct": 18.5,
                            "calmar_ratio": 1.88,
                            "ir": 0.95,
                            "excess_mdd_pct": 6.4,
                            "monthly_excess_win_rate_pct": 75.0,
                        },
                    ],
                    "monthly_breakdown": [
                        {"ym": "2024-01", "year": "2024", "month": 1, "days": 20, "strat_ret_pct": 3.2, "bench_ret_pct": 1.1, "excess_pct": 2.1},
                        {"ym": "2024-02", "year": "2024", "month": 2, "days": 16, "strat_ret_pct": -1.4, "bench_ret_pct": 0.6, "excess_pct": -2.0},
                        {"ym": "2025-01", "year": "2025", "month": 1, "days": 18, "strat_ret_pct": 4.5, "bench_ret_pct": 1.2, "excess_pct": 3.3},
                    ],
                }
            )
            # 核验 BufferedBacktestSummary 新旧字典往返
            bt_obj = BufferedBacktestSummary.from_dict(payload["backtests"][0])
            self.assertEqual(bt_obj.sortino_ratio, 1.54)
            self.assertEqual(bt_obj.max_underwater_days, 64)
            self.assertEqual(bt_obj.excess_calmar_ratio, 1.7813)
            self.assertEqual(bt_obj.excess_max_underwater_days, 38)
            self.assertEqual(bt_obj.excess_profit_loss_ratio, 1.19)
            self.assertEqual(bt_obj.monthly_excess_win_rate_pct, 66.7)
            self.assertEqual(len(bt_obj.monthly_breakdown), 3)
            self.assertEqual(BufferedBacktestSummary.from_dict(bt_obj.to_dict()).to_dict(), bt_obj.to_dict())

            save_factor_study_record(settings, payload)
            exp = export_factor_report(settings, payload)
            html_text = exp.html_path.read_text(encoding="utf-8")
            vis_text = _extract_visible_text(html_text)

            # 核验摘要卡、主表、逐年表、月度热力图全部正确渲染且不破坏可读性红线
            self.assertNotIn("/ IR", vis_text)
            for expected in (
                "累计收益与累计超额",
                "索提诺 +1.54",
                "超额卡玛 +1.78",
                "64日 / 38日",
                "66.7%",
                "58.2%",
                "当年绝对最大回撤",
                "当年夏普",
                "年度 × 月度超额收益热力矩阵",
                "+2.1%",
                "-2.0%",
                "+3.3%",
            ):
                self.assertIn(expected, vis_text, msg=f"单因子报告缺失关键归因展示: {expected}")
            self.assertIn('class="hm-tbl"', html_text)

            # 核验总索引新增可排序风险收益列
            idx_html = exp.index_html_path.read_text(encoding="utf-8")
            for sort_key in ("oos_sharpe", "oos_mdd", "oos_excess_mdd", "oos_excess_calmar", "oos_turnover"):
                self.assertIn(f'data-sort-key="{sort_key}"', idx_html)

            ctx = build_sanitize_context(settings, include_account_amounts=False)
            self.assertEqual(find_leaks(html_text, ctx), [])
            self.assertEqual(find_leaks(idx_html, ctx), [])

    def test_legacy_sqlite_6col_migration_json_backfill_and_zero_recompute_reexport(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_legacy_6col_ws"
            init_workspace(root)
            settings = load_settings(root)

            # 模拟历史旧版 JSON（无 sortino_ratio / calmar_ratio / excess_calmar_ratio / max_underwater_days / monthly_breakdown）
            legacy_payload = TestFactorIndexPage._make_study_payload(
                "study_20251101_093000_000001",
                "ma20_bias",
                "20日均线乖离率",
                verdict="pass",
                direction=-1,
                oos_1x_excess=9.6,
                oos_1x_ir=0.72,
                oos_2x_excess=7.2,
            )
            legacy_payload["backtests"][0]["excess_max_drawdown_pct"] = 8.0
            legacy_payload["backtests"][0]["total_return_pct"] = 22.0
            legacy_payload["backtests"].append(
                {
                    "window_name": "full",
                    "start_date": "2014-01-02",
                    "end_date": "2025-10-31",
                    "slippage_mult": 1.0,
                    "slippage_bps": 10.0,
                    "total_return_pct": 312.5,
                    "annualized_return_pct": 13.4,
                    "benchmark_total_return_pct": 18.2,
                    "benchmark_annualized_return_pct": 1.5,
                    "excess_annualized_return_pct": 11.1,
                    "excess_total_return_pct": 250.0,
                    "information_ratio": 0.85,
                    "sharpe_ratio": 0.78,
                    "max_drawdown_pct": 36.5,
                    "excess_max_drawdown_pct": 14.2,
                    "annualized_turnover_pct": 180.0,
                }
            )
            save_factor_study_record(settings, legacy_payload)

            # 模拟历史旧表：移除 10 个新增风险与绝对收益列，验证自动 ALTER TABLE 无损迁移 + 只读回读 JSON 补全
            db_path = root / "data" / "research" / "experiments.sqlite"
            risk_cols = (
                "oos_1x_sharpe",
                "oos_1x_calmar",
                "oos_1x_mdd_pct",
                "oos_1x_excess_mdd_pct",
                "oos_1x_excess_calmar",
                "oos_1x_underwater_days",
                "oos_1x_ann_ret_pct",
                "oos_1x_total_ret_pct",
                "full_1x_ann_ret_pct",
                "full_1x_total_ret_pct",
            )
            with closing(sqlite3.connect(db_path)) as conn:
                with conn:
                    for col in risk_cols:
                        conn.execute(f"ALTER TABLE factor_studies DROP COLUMN {col}")

            rows = list_factor_studies(settings)
            self.assertEqual(len(rows), 1)
            r0 = rows[0]
            # SQLite 列已自动补齐
            with closing(sqlite3.connect(db_path)) as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(factor_studies)").fetchall()}
            for col in risk_cols:
                self.assertIn(col, cols)

            # 从旧 JSON 只读回填夏普、回撤、超额回撤、卡玛/超额卡玛与 4 个绝对收益列
            self.assertAlmostEqual(float(r0["oos_1x_sharpe"]), 1.05, places=4)
            self.assertAlmostEqual(float(r0["oos_1x_mdd_pct"]), 12.0, places=4)
            self.assertAlmostEqual(float(r0["oos_1x_excess_mdd_pct"]), 8.0, places=4)
            self.assertAlmostEqual(float(r0["oos_1x_calmar"]), round(14.0 / 12.0, 4), places=4)
            self.assertAlmostEqual(float(r0["oos_1x_excess_calmar"]), round(9.6 / 8.0, 4), places=4)
            self.assertIsNone(r0["oos_1x_underwater_days"])
            self.assertAlmostEqual(float(r0["oos_1x_ann_ret_pct"]), 14.0, places=4)
            self.assertAlmostEqual(float(r0["oos_1x_total_ret_pct"]), 22.0, places=4)
            self.assertAlmostEqual(float(r0["full_1x_ann_ret_pct"]), 13.4, places=4)
            self.assertAlmostEqual(float(r0["full_1x_total_ret_pct"]), 312.5, places=4)

            # 零重算 CLI 重导旧档案 + 重刷总索引
            rc = cli_main(
                [
                    "--root",
                    str(root),
                    "research",
                    "factor-report",
                    "--rebuild-index",
                    "--backfill-missing",
                    "--overwrite",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            rep_dir = root / "data" / "research" / "reports"
            rep_html = (rep_dir / "study_20251101_093000_000001.html").read_text(encoding="utf-8")
            idx_html = (rep_dir / "index.html").read_text(encoding="utf-8")
            # 旧档案无月度明细时优雅提示，不报错；旧档案未记录初始资金时按默认 100 万折算并注明
            self.assertIn("未采集逐月超额明细", rep_html)
            self.assertIn("按 100万 本金折算", rep_html)
            self.assertIn("100万 → 412万", rep_html)
            # 总索引页已补显旧档案回填的绝对收益与风险指标
            self.assertIn("+14.00%", idx_html)
            self.assertIn("全周期 +13.40%", idx_html)
            self.assertIn("累计 +312.5%", idx_html)
            self.assertIn("+1.05", idx_html)
            self.assertIn("12.00%", idx_html)
            self.assertIn("8.00%", idx_html)
            self.assertIn("+1.20", idx_html)

    def test_profit_overview_layout_audit_drawers_no_backtest_fallback_and_handle_close(self) -> None:
        import research.store as store_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ux_layout_ws"
            init_workspace(root)
            settings = load_settings(root)

            # 1) 验证 research/store.py 所有数据库读写均确定性关闭 sqlite3 连接（防 Windows WinError 32）
            orig_connect = store_mod.sqlite3.connect
            tracked: list[tuple[sqlite3.Connection, list[bool]]] = []

            class _TrackedConn:
                def __init__(self, inner: sqlite3.Connection) -> None:
                    self._inner = inner
                    self._closed = [False]
                    tracked.append((inner, self._closed))

                def close(self) -> None:
                    self._closed[0] = True
                    self._inner.close()

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._inner.__exit__(exc_type, exc, tb)

                def __getattr__(self, name: str):
                    return getattr(self._inner, name)

                def __setattr__(self, name: str, value) -> None:
                    if name in ("_inner", "_closed"):
                        object.__setattr__(self, name, value)
                    else:
                        setattr(self._inner, name, value)

            def _wrapped_connect(*args, **kwargs):
                return _TrackedConn(orig_connect(*args, **kwargs))

            payload = TestFactorIndexPage._make_study_payload(
                "study_20261207_190000_000001",
                "turnover_mean_20d",
                "20日平均换手率",
                verdict="pass",
                direction=-1,
                oos_1x_excess=14.02,
                oos_1x_ir=0.907,
                oos_2x_excess=11.56,
            )
            payload["backtest_spec"] = {"initial_cash_yuan": 10_000_000.0, "top_n": 50}
            payload["backtests"][0]["total_return_pct"] = 51.03
            payload["backtests"][0]["annualized_return_pct"] = 15.93
            payload["backtests"].append(
                {
                    "window_name": "full",
                    "start_date": "2015-01-05",
                    "end_date": "2026-11-27",
                    "slippage_mult": 1.0,
                    "slippage_bps": 10.0,
                    "total_return_pct": 547.64,
                    "annualized_return_pct": 17.68,
                    "benchmark_total_return_pct": 10.50,
                    "benchmark_annualized_return_pct": 0.87,
                    "excess_annualized_return_pct": 16.6,
                    "excess_total_return_pct": 486.1,
                    "information_ratio": 0.92,
                    "sharpe_ratio": 0.67,
                    "max_drawdown_pct": 46.10,
                    "excess_max_drawdown_pct": 19.23,
                    "annualized_turnover_pct": 160.0,
                    "yearly_breakdown": [
                        {"year": "2024", "days": 240, "strat_ret_pct": 22.5, "bench_ret_pct": 5.2, "excess_pct": 17.3, "ir": 1.1, "excess_mdd_pct": 6.4},
                        {"year": "2025", "days": 242, "strat_ret_pct": 18.4, "bench_ret_pct": 3.1, "excess_pct": 15.3, "ir": 0.95, "excess_mdd_pct": 5.8},
                    ],
                }
            )
            with mock.patch.object(store_mod.sqlite3, "connect", side_effect=_wrapped_connect):
                save_factor_study_record(settings, payload)
                listed = list_factor_studies(settings)
                self.assertEqual(len(listed), 1)
                loaded = load_factor_study(settings, payload["study_id"])
                self.assertIsNotNone(loaded)
            self.assertGreaterEqual(len(tracked), 3)
            self.assertTrue(all(flag[0] for _, flag in tracked), "存在未关闭的 sqlite3 连接句柄")

            # 2) 验证首屏 4 张“赚钱账本”主卡片 + 统计速览条 + 默认展开决策页 + 默认折叠审计抽屉 + 逐年表前 4 列顺序
            exported = export_factor_report(settings, payload, overwrite=True)
            html = exported.html_path.read_text(encoding="utf-8")
            self.assertIn('id="sec-profit-overview"', html)
            self.assertIn("1,000万 → 6,476万", html)
            self.assertNotIn("按 100万 本金折算", html)
            self.assertIn('class="stats-ribbon"', html)
            self.assertIn('id="btn-toggle-all-audit"', html)
            self.assertIn("展开全部审计细节", html)
            self.assertIn("仅看收益与结论", html)

            # 导航条紧跟 Hero 位于 KPI 卡片与决策主屏之上，且按钮统一样式、精简为单行主锚点
            pos_hero_end = html.index("</header>")
            pos_jump = html.index('<div class="jump-bar">')
            pos_kpi = html.index('id="sec-profit-overview"')
            self.assertLess(pos_hero_end, pos_jump)
            self.assertLess(pos_jump, pos_kpi)
            jump_slice = html[pos_jump:pos_kpi]
            self.assertNotIn("primary-jump", jump_slice)
            self.assertIn('href="#sec-audit-group"', jump_slice)
            self.assertNotIn('href="#sec-1"', jump_slice)
            self.assertIn(".jump-links a,.btn-toggle-audit{display:inline-flex;", html)

            # 决策主屏（第 1 节实战收益 + 第 2 节定性结论）必须早于折叠审计抽屉出现，且审计抽屉默认折叠（无 open 属性）
            pos_sec6 = html.index('<section id="sec-6">')
            pos_verdict = html.index('<section id="sec-verdict-summary">')
            pos_drawer1 = html.index('<details class="audit-drawer" id="sec-1">')
            pos_drawer8 = html.index('<details class="audit-drawer" id="sec-8">')
            self.assertLess(pos_sec6, pos_verdict)
            self.assertLess(pos_verdict, pos_drawer1)
            self.assertLess(pos_drawer1, pos_drawer8)
            for did in ("sec-1", "sec-2", "sec-3", "sec-4", "sec-5", "sec-6-audit", "sec-7", "sec-8"):
                self.assertIn(f'<details class="audit-drawer" id="{did}">', html)
                self.assertNotIn(f'<details class="audit-drawer" id="{did}" open', html)

            # 逐年表前 4 列严格为：年份 | 策略收益 | 基准收益 | 超额收益
            self.assertIn(
                '<tr><th class="num">年份</th><th class="num">策略收益</th><th class="num">基准收益</th><th class="num">超额收益</th>',
                html,
            )

            # 3) 验证总索引页绝对收益列紧跟“定性评级”且可排序，colspan=16
            idx_html = (exported.html_path.parent / "index.html").read_text(encoding="utf-8")
            pos_verdict_th = idx_html.index('data-sort-key="verdict_rank"')
            pos_ann_th = idx_html.index('data-sort-key="oos_ann_ret"')
            pos_ic_th = idx_html.index('data-sort-key="abs_ic"')
            self.assertLess(pos_verdict_th, pos_ann_th)
            self.assertLess(pos_ann_th, pos_ic_th)
            self.assertIn('colspan="16"', idx_html)
            self.assertIn("OOS 1x 年化收益", idx_html)

            # 4) 验证未执行扣费回测（--no-backtest）时优雅回退为统计预测卡，不报错不空白
            no_bt_payload = dict(payload)
            no_bt_payload["study_id"] = "study_20261207_190000_000002"
            no_bt_payload["backtests"] = []
            no_bt_exp = export_factor_report(settings, no_bt_payload, overwrite=True, refresh_index=False)
            no_bt_html = no_bt_exp.html_path.read_text(encoding="utf-8")
            self.assertIn("未执行扣费组合回测", no_bt_html)
            self.assertIn('id="sec-profit-overview"', no_bt_html)
            self.assertIn("样本外 ", no_bt_html)
            self.assertNotIn("1,000万 →", no_bt_html)


if __name__ == "__main__":
    unittest.main()


