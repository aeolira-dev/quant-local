"""原生多因子合成研究、消融/调仓频率横评、离线 HTML 报告与总索引单元测试与回归测试。"""

from __future__ import annotations

import ast
from contextlib import closing
from datetime import datetime
from html.parser import HTMLParser
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

from core.config import SOURCE_ROOT, load_settings
from core.market import SHANGHAI
from entry.cli import main as cli_main
from entry.mcp_server import QuantMCPServer
from entry.workspace import (
    execute_research_experiments,
    execute_research_multifactor_report,
    execute_research_multifactor_study,
    execute_research_multifactor_study_job_cancel,
    execute_research_multifactor_study_job_get,
    execute_research_multifactor_study_job_start,
    init_workspace,
)
from report import (
    ReportError,
    build_sanitize_context,
    export_factor_index,
    export_multifactor_index,
    export_multifactor_report,
    find_leaks,
)
from research import (
    BufferedBacktestSummary,
    FactorComponentSpec,
    IcDecayPoint,
    IcDecayResult,
    MultiFactorGateConfig,
    MultiFactorSpec,
    QuantileGroupResult,
    ResearchIsolationError,
    assert_isolated_research_path,
    build_multifactor_score_column,
    count_total_trials,
    list_multifactor_studies,
    load_multifactor_study,
    run_multifactor_study,
    save_multifactor_study_record,
    select_frozen_primary_in_sample,
)
from research.multifactor_lab import _evaluate_multifactor_gates
from research.store import experiments_db_path, multifactor_reports_dir, multifactor_studies_dir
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


class TestMultiFactorArchitectureAndIsolation(unittest.TestCase):
    """核验单向依赖 AST 红线、顶层零 polars/pandas 与隔离写盘约束。"""

    def test_report_multifactor_module_forbids_heavy_and_upward_imports(self) -> None:
        py_file = SOURCE_ROOT / "report" / "multifactor_report.py"
        forbidden = {
            "research",
            "backtest",
            "data",
            "factors",
            "strategies",
            "entry",
            "polars",
            "pandas",
            "sqlite3",
            "urllib",
        }
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(
                        alias.name.split(".")[0],
                        forbidden,
                        msg=f"report/multifactor_report.py 违规导入 {alias.name}",
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(
                    node.module.split(".")[0],
                    forbidden,
                    msg=f"report/multifactor_report.py 违规导入 {node.module}",
                )

    def test_research_multifactor_lab_zero_top_level_polars_or_pandas(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, research, research.multifactor_lab, research.jobs, "
                    "report, report.multifactor_report; "
                    "assert 'polars' not in sys.modules, 'polars leaked at import'; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked at import'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_isolation_blocks_non_research_directories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ws"
            init_workspace(root)
            settings = load_settings(root)
            for forbidden_sub in ("factors", "strategies", "runs", "accounts"):
                with self.assertRaises(ResearchIsolationError):
                    assert_isolated_research_path(settings, root / forbidden_sub / "leak.html")
            with self.assertRaises(ResearchIsolationError):
                assert_isolated_research_path(settings, SOURCE_ROOT / "leak.html")


class TestMultiFactorScoreSynthesis(unittest.TestCase):
    """核验 Rank [0,100]/Z-Score 合成、缺数不填零、cap_quantile 封顶与 filter_drop/penalty 排雷。"""

    def _make_sample_df(self):
        import polars as pl

        # 单交易日 10 只股票，便于精确手算百分位、封顶、硬踢与单边扣分
        rows = [
            # sym, f1(越大越好), f2(越小越好), f_risk(越大越差), f_pen(越大越差)
            ("000001.SZ", 1.0, 10.0, 1.0, 1.0),
            ("000002.SZ", 2.0, 9.0, 2.0, 2.0),
            ("000003.SZ", 3.0, 8.0, 3.0, 3.0),
            ("000004.SZ", 4.0, 7.0, 4.0, 4.0),
            ("000005.SZ", 5.0, 6.0, 5.0, 5.0),
            ("000006.SZ", 6.0, 5.0, 6.0, 6.0),
            ("000007.SZ", 7.0, 4.0, 7.0, 7.0),
            ("000008.SZ", 8.0, 3.0, 8.0, 8.0),
            ("000009.SZ", 9.0, 2.0, 9.0, 9.0),
            ("000010.SZ", 10.0, 1.0, 100.0, 100.0),
            # 缺数与非有限值样本：必须严格保持 null，绝不静默填零
            ("000011.SZ", None, None, None, None),
            ("000012.SZ", float("nan"), float("inf"), None, float("-inf")),
            # 仅 f1 有效、f2 缺失
            ("000013.SZ", 5.5, None, None, None),
        ]
        return pl.DataFrame(
            {
                "trade_date": ["2024-01-02"] * len(rows),
                "symbol": [r[0] for r in rows],
                "f1": [r[1] for r in rows],
                "f2": [r[2] for r in rows],
                "f_risk": [r[3] for r in rows],
                "f_pen": [r[4] for r in rows],
            }
        )

    def test_rank_synthesis_and_strict_null_preservation(self) -> None:
        df = self._make_sample_df()
        spec = MultiFactorSpec(
            scheme_id="mf_rank_null",
            name="等权Rank检验",
            stage="B",
            scoring_method="rank",
            components=(
                FactorComponentSpec(factor_id="f1", direction=1, weight=1.0, role="score"),
                FactorComponentSpec(factor_id="f2", direction=-1, weight=1.0, role="score"),
            ),
        )
        out, diag = build_multifactor_score_column(
            df,
            spec,
            out_col="mf_score",
            use_clean_columns=False,
        )
        scores = {r["symbol"]: r["mf_score"] for r in out.select(["symbol", "mf_score"]).iter_rows(named=True)}
        # 缺数与 NaN/Inf 必须保持 None，绝不填零
        self.assertIsNone(scores["000011.SZ"])
        self.assertIsNone(scores["000012.SZ"])
        # min_valid_score_factors 默认等于全部打分因子数(2)，单缺数标的亦必须为 None
        self.assertIsNone(scores["000013.SZ"])
        # 其余 10 只标的在 [0, 100] 且严格递增（f1 递增 + (-f2) 递增）
        valid_vals = [scores[f"0000{i:02d}.SZ"] for i in range(1, 11)]
        for v in valid_vals:
            self.assertIsNotNone(v)
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 100.0)
        self.assertEqual(valid_vals, sorted(valid_vals))
        self.assertAlmostEqual(valid_vals[-1], 100.0, places=4)
        self.assertEqual(diag["valid_score_rows"], 10)

        # 允许 min_valid_score_factors=1 时，000013.SZ 只按有效因子 f1 重归一而非把 f2 填零
        spec_relaxed = MultiFactorSpec(
            scheme_id="mf_rank_relaxed",
            name="容忍单缺口",
            stage="B",
            scoring_method="rank",
            components=spec.components,
            min_valid_score_factors=1,
        )
        out_r, _ = build_multifactor_score_column(df, spec_relaxed, use_clean_columns=False)
        sc_r = {r["symbol"]: r["mf_score"] for r in out_r.select(["symbol", "mf_score"]).iter_rows(named=True)}
        self.assertIsNotNone(sc_r["000013.SZ"])
        self.assertGreater(sc_r["000013.SZ"], sc_r["000005.SZ"])
        self.assertLess(sc_r["000013.SZ"], sc_r["000006.SZ"])
        self.assertIsNone(sc_r["000011.SZ"])
        self.assertIsNone(sc_r["000012.SZ"])

    def test_cap_quantile_truncates_top_tail(self) -> None:
        df = self._make_sample_df()
        spec_uncapped = MultiFactorSpec(
            scheme_id="mf_uncapped",
            name="无封顶",
            stage="B",
            scoring_method="rank",
            components=(FactorComponentSpec(factor_id="f1", direction=1, weight=1.0, role="score"),),
        )
        spec_capped = MultiFactorSpec(
            scheme_id="mf_capped",
            name="80分位封顶",
            stage="B",
            scoring_method="rank",
            components=(
                FactorComponentSpec(factor_id="f1", direction=1, weight=1.0, role="score", cap_quantile=80.0),
            ),
        )
        out_u, _ = build_multifactor_score_column(df, spec_uncapped, use_clean_columns=False)
        out_c, diag_c = build_multifactor_score_column(df, spec_capped, use_clean_columns=False)
        su = {r["symbol"]: r["mf_score"] for r in out_u.select(["symbol", "mf_score"]).iter_rows(named=True)}
        sc = {r["symbol"]: r["mf_score"] for r in out_c.select(["symbol", "mf_score"]).iter_rows(named=True)}
        # 头部极值被严格封顶至 80.0，不再升至 100.0
        self.assertAlmostEqual(su["000010.SZ"], 100.0, places=4)
        self.assertAlmostEqual(sc["000010.SZ"], 80.0, places=4)
        self.assertAlmostEqual(sc["000009.SZ"], 80.0, places=4)
        # 低于 80 分位的标的保持不变
        self.assertAlmostEqual(sc["000002.SZ"], su["000002.SZ"], places=6)
        self.assertGreater(diag_c["score_components"][0]["capped_rows"], 0)

    def test_filter_drop_and_one_sided_penalty(self) -> None:
        df = self._make_sample_df()
        # filter_drop: direction=-1 表示 f_risk 越大越差，tail_quantile=90.0 踢出最差 10% (即 000010.SZ)
        spec_filter = MultiFactorSpec(
            scheme_id="mf_filter",
            name="前端硬踢排雷",
            stage="C",
            scoring_method="rank",
            components=(
                FactorComponentSpec(factor_id="f1", direction=1, weight=1.0, role="score"),
                FactorComponentSpec(factor_id="f_risk", direction=-1, role="filter_drop", tail_quantile=90.0),
            ),
        )
        out_f, diag_f = build_multifactor_score_column(df, spec_filter, use_clean_columns=False)
        sf = {r["symbol"]: r["mf_score"] for r in out_f.select(["symbol", "mf_score"]).iter_rows(named=True)}
        self.assertIsNone(sf["000010.SZ"])  # 最差尾部被前端硬踢
        self.assertIsNotNone(sf["000009.SZ"])  # 未触雷标的正常参与打分
        self.assertIsNotNone(sf["000013.SZ"])  # f_risk 缺失时保持中性不被误踢
        self.assertEqual(diag_f["filter_dropped_rows"], 1)

        # penalty: 单边只扣不加，最差 10% 扣 15 分，其余正常标的扣分为精确 0.0
        spec_base = MultiFactorSpec(
            scheme_id="mf_base_for_pen",
            name="基准",
            stage="B",
            scoring_method="rank",
            components=(FactorComponentSpec(factor_id="f1", direction=1, weight=1.0, role="score"),),
        )
        spec_pen = MultiFactorSpec(
            scheme_id="mf_pen",
            name="单边扣分",
            stage="C",
            scoring_method="rank",
            components=(
                FactorComponentSpec(factor_id="f1", direction=1, weight=1.0, role="score"),
                FactorComponentSpec(
                    factor_id="f_pen",
                    direction=-1,
                    role="penalty",
                    tail_quantile=90.0,
                    penalty_points=15.0,
                ),
            ),
        )
        out_b, _ = build_multifactor_score_column(df, spec_base, use_clean_columns=False)
        out_p, diag_p = build_multifactor_score_column(df, spec_pen, use_clean_columns=False)
        sb = {r["symbol"]: r["mf_score"] for r in out_b.select(["symbol", "mf_score"]).iter_rows(named=True)}
        sp = {r["symbol"]: r["mf_score"] for r in out_p.select(["symbol", "mf_score"]).iter_rows(named=True)}
        # 仅 000010.SZ 被扣 15 分
        self.assertAlmostEqual(sb["000010.SZ"] - sp["000010.SZ"], 15.0, places=6)
        # 其余正常标的（以及 f_pen 缺失的 000013.SZ）绝不加分、也不误扣分（差值严格为 0）
        for sym in ("000001.SZ", "000005.SZ", "000009.SZ", "000013.SZ"):
            self.assertAlmostEqual(sp[sym], sb[sym], places=6)
        self.assertEqual(diag_p["penalty_components"][0]["triggered_rows"], 1)

    def test_zscore_scoring_method_option(self) -> None:
        df = self._make_sample_df()
        spec_z = MultiFactorSpec(
            scheme_id="mf_zscore",
            name="Z-Score对照",
            stage="B",
            scoring_method="zscore",
            components=(
                FactorComponentSpec(factor_id="f1", direction=1, weight=1.0, role="score", cap_quantile=90.0),
                FactorComponentSpec(factor_id="f2", direction=-1, weight=1.0, role="score"),
            ),
        )
        out_z, diag_z = build_multifactor_score_column(df, spec_z, use_clean_columns=False)
        sz = {r["symbol"]: r["mf_score"] for r in out_z.select(["symbol", "mf_score"]).iter_rows(named=True)}
        self.assertIsNone(sz["000011.SZ"])
        self.assertIsNone(sz["000012.SZ"])
        self.assertGreater(sz["000010.SZ"], sz["000001.SZ"])
        self.assertEqual(diag_z["scoring_method"], "zscore")


class TestInSampleBlindSelectionAndGates(unittest.TestCase):
    """核验样本内盲选严禁偷看 Test(OOS)，以及多因子门禁 pass/watch/reject 分支。"""

    def test_in_sample_blind_selection_ignores_oos_fields(self) -> None:
        grid_1 = [
            {
                "scheme_id": "scheme_a",
                "rebalance_every_n_days": 5,
                "is_2x_ir": 1.25,
                "is_2x_excess_ann_pct": 14.0,
                "is_1x_ir": 1.50,
                "is_1x_excess_ann_pct": 18.0,
                "is_bilateral_turnover_pct": 300.0,
                "oos_2x_ir": -5.0,
                "oos_2x_excess_ann_pct": -50.0,
                "test_rank_ic": -0.5,
            },
            {
                "scheme_id": "scheme_b",
                "rebalance_every_n_days": 10,
                "is_2x_ir": 0.90,
                "is_2x_excess_ann_pct": 10.0,
                "is_1x_ir": 1.10,
                "is_1x_excess_ann_pct": 12.0,
                "is_bilateral_turnover_pct": 180.0,
                "oos_2x_ir": 99.0,
                "oos_2x_excess_ann_pct": 999.0,
                "test_rank_ic": 0.99,
            },
        ]
        # 反转 OOS 指标后结果必须完全一致
        grid_2 = [
            {**grid_1[0], "oos_2x_ir": 88.0, "oos_2x_excess_ann_pct": 888.0, "test_rank_ic": 0.88},
            {**grid_1[1], "oos_2x_ir": -88.0, "oos_2x_excess_ann_pct": -888.0, "test_rank_ic": -0.88},
        ]
        w1 = select_frozen_primary_in_sample(grid_1)
        w2 = select_frozen_primary_in_sample(grid_2)
        self.assertEqual(w1["scheme_id"], "scheme_a")
        self.assertEqual(w1["rebalance_every_n_days"], 5)
        self.assertEqual(w2["scheme_id"], w1["scheme_id"])
        self.assertEqual(w2["rebalance_every_n_days"], w1["rebalance_every_n_days"])
        for k in w1:
            self.assertFalse(str(k).lower().startswith(("oos_", "test_")))

    def _make_decay(self, ic: float, icir: float, t_nw: float, p_val: float) -> IcDecayResult:
        return IcDecayResult(
            factor_col="mf_score",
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
                    evaluated_days=500,
                    paired_rows=400000,
                    dropped_fwd_return_rows=0,
                    coverage_ratio=0.95,
                    rank_ic_mean=ic,
                    rank_ic_std=abs(ic / icir) if icir else 0.1,
                    icir=icir,
                    rank_ic_t_stat=t_nw,
                    rank_ic_t_stat_iid=t_nw * 1.4,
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

    def _make_bt(
        self,
        mult: float,
        ex_ann: float,
        ir: float,
        *,
        top1_ind_pct: float = 18.0,
        bilat_to: float = 350.0,
    ) -> BufferedBacktestSummary:
        return BufferedBacktestSummary(
            window_name="oos",
            slippage_mult=mult,
            slippage_bps=10.0 * mult,
            start_date="2024-01-02",
            end_date="2026-11-27",
            trading_days=680,
            total_return_pct=40.0,
            annualized_return_pct=14.0,
            max_drawdown_pct=14.0,
            sharpe_ratio=1.0,
            annualized_turnover_pct=bilat_to / 2.0,
            bilateral_annualized_turnover_pct=bilat_to,
            filled_orders_count=500,
            rejected_orders_count=5,
            total_fees_ratio_pct=1.2,
            benchmark_code="000985.CSI",
            benchmark_total_return_pct=15.0,
            benchmark_annualized_return_pct=5.0,
            excess_total_return_pct=25.0,
            excess_annualized_return_pct=ex_ann,
            tracking_error_pct=10.0,
            information_ratio=ir,
            excess_max_drawdown_pct=8.0,
            excess_max_drawdown_start="2024-01-05",
            excess_max_drawdown_end="2024-02-08",
            excess_win_rate_pct=56.0,
            mean_max_industry_count=6.0,
            p95_max_industry_count=9,
            max_industry_count=10,
            mean_top1_industry_pct=top1_ind_pct,
        )

    def test_multifactor_gates_pass_watch_reject_and_industry_cap(self) -> None:
        cov = {"train": 0.95, "valid": 0.95, "test": 0.95}
        q5_good = QuantileGroupResult(
            split_name="test",
            horizon=20,
            n_groups=5,
            days=500,
            direction=1,
            group_mean_returns_pct=(-0.8, -0.1, 0.2, 0.5, 1.1),
            group_excess_ew_pct=(-0.9, -0.2, 0.0, 0.3, 0.8),
            group_beat_ew_rates=(0.3, 0.45, 0.5, 0.6, 0.75),
            monotonicity=1.0,
            directional_monotonicity=1.0,
            long_short_spread_pct=1.9,
            directional_spread_pct=1.9,
        )
        ls_good = {
            "test": {
                "q5": {
                    "long_group": "Q5",
                    "short_group": "Q1",
                    "long_excess_ew_pct": 0.8,
                    "short_excess_ew_pct": -0.9,
                    "long_contribution_share": 0.47,
                }
            }
        }
        yearly_good = [
            {"year": str(y), "days": 240, "rank_ic_mean": 0.045, "icir": 0.45, "win_rate": 0.7}
            for y in range(2022, 2026)
        ]
        gate = MultiFactorGateConfig(max_top1_industry_pct=25.0)

        # 1) 全通过 -> pass
        _, v_pass, _, _, _, req_t_1, _ = _evaluate_multifactor_gates(
            dir_h=20,
            coverage_by_split=cov,
            ic_decay_map={"train": self._make_decay(0.05, 0.5, 4.5, 1e-4), "test": self._make_decay(0.05, 0.5, 4.5, 1e-4)},
            yearly_ic_map={20: yearly_good},
            quantiles_5={"test": {20: q5_good}},
            long_short_attr=ls_good,
            backtests=(self._make_bt(1.0, 12.0, 1.1, top1_ind_pct=19.5), self._make_bt(2.0, 9.0, 0.85, top1_ind_pct=19.5)),
            n_trials=1,
            gate=gate,
            run_backtest=True,
            has_delisted_stocks=True,
            ran_uncapped_compare=True,
            ran_neighbors=True,
            ran_random_baseline=True,
            warnings=(),
        )
        self.assertEqual(v_pass, "pass")

        # 2) 单行业占比超限（32% > 25%）-> 降级为 watch，并核验该检查未通过
        checks_ind, v_ind, _, _, _, req_t_50, _ = _evaluate_multifactor_gates(
            dir_h=20,
            coverage_by_split=cov,
            ic_decay_map={"train": self._make_decay(0.05, 0.5, 5.0, 1e-5), "test": self._make_decay(0.05, 0.5, 5.0, 1e-5)},
            yearly_ic_map={20: yearly_good},
            quantiles_5={"test": {20: q5_good}},
            long_short_attr=ls_good,
            backtests=(self._make_bt(1.0, 12.0, 1.1, top1_ind_pct=32.0), self._make_bt(2.0, 9.0, 0.85, top1_ind_pct=32.0)),
            n_trials=50,
            gate=gate,
            run_backtest=True,
            has_delisted_stocks=True,
            ran_uncapped_compare=True,
            ran_neighbors=True,
            ran_random_baseline=True,
            warnings=(),
        )
        self.assertEqual(v_ind, "watch")
        self.assertGreater(req_t_50, req_t_1)  # 多重检验阈值随试错数递增
        ind_chk = [c for c in checks_ind if c["name"] == "top1_industry_pct_cap"][0]
        self.assertFalse(ind_chk["passed"])

        # 3) 样本外 IC 反向 -> reject
        _, v_rej, _, _, _, _, _ = _evaluate_multifactor_gates(
            dir_h=20,
            coverage_by_split=cov,
            ic_decay_map={"train": self._make_decay(0.05, 0.5, 4.0, 1e-4), "test": self._make_decay(-0.02, -0.2, -1.5, 0.8)},
            yearly_ic_map={20: yearly_good},
            quantiles_5={"test": {20: q5_good}},
            long_short_attr=ls_good,
            backtests=(self._make_bt(1.0, -3.0, -0.4), self._make_bt(2.0, -5.0, -0.6)),
            n_trials=5,
            gate=gate,
            run_backtest=True,
            has_delisted_stocks=True,
            ran_uncapped_compare=True,
            ran_neighbors=True,
            ran_random_baseline=True,
            warnings=(),
        )
        self.assertEqual(v_rej, "reject")


class TestMultiFactorEndToEndReportMCPCLI(unittest.TestCase):
    """端到端核验多因子引擎、SQLite 兼容建表、离线脱敏 HTML 报告/总索引互跳、MCP 与异步任务。"""

    def _build_ablation_specs(self) -> tuple[dict, list[dict]]:
        spec_a = {
            "scheme_id": "mf_a_single",
            "name": "A基线：单因子低波",
            "stage": "A",
            "scoring_method": "rank",
            "components": [
                {"factor_id": "volatility_20d", "direction": -1, "weight": 1.0, "role": "score"},
            ],
        }
        spec_b = {
            "scheme_id": "mf_b_capped_ew",
            "name": "B合成：双因子90分位封顶等权",
            "stage": "B",
            "scoring_method": "rank",
            "components": [
                {"factor_id": "volatility_20d", "direction": -1, "weight": 1.0, "role": "score", "cap_quantile": 90.0},
                {"factor_id": "ma20_bias", "direction": -1, "weight": 1.0, "role": "score"},
            ],
        }
        spec_c = {
            "scheme_id": "mf_c_risk_ctrl",
            "name": "C排雷：双因子+前端硬踢+单边扣分",
            "stage": "C",
            "scoring_method": "rank",
            "components": [
                {"factor_id": "volatility_20d", "direction": -1, "weight": 1.0, "role": "score", "cap_quantile": 90.0},
                {"factor_id": "ma20_bias", "direction": -1, "weight": 1.0, "role": "score"},
                {"factor_id": "turnover_mean_20d", "direction": -1, "role": "filter_drop", "tail_quantile": 90.0},
                {"factor_id": "ret_20d", "direction": -1, "role": "penalty", "tail_quantile": 85.0, "penalty_points": 8.0},
            ],
        }
        return spec_c, [spec_a, spec_b]

    def test_end_to_end_study_store_report_index_mcp_cli_and_async_job(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "quant_mf_ws"
            secret_tok = "TUSHARE_MF_SECRET_9876543210ABCDEF"
            _, _, days = _write_synthetic_full_workspace(root, n_days=220)
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
            settings = load_settings(root)

            # 1) 构造旧版 experiments.sqlite（不含 multifactor_studies 表），验证无损兼容建表
            db_path = experiments_db_path(settings)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(str(db_path))) as conn:
                with conn:
                    conn.execute(
                        "CREATE TABLE experiments ("
                        "experiment_id TEXT PRIMARY KEY, run_id TEXT, factor_id TEXT, name TEXT, "
                        "hypothesis TEXT, formula_desc TEXT, status TEXT, passed INTEGER, n_trials INTEGER, "
                        "direction INTEGER, train_rank_ic REAL, valid_rank_ic REAL, test_rank_ic REAL, "
                        "test_icir REAL, test_t_stat REAL, adjusted_p_value REAL, test_monotonicity REAL, "
                        "test_coverage REAL, max_abs_corr_with_existing REAL, oos_net_return_pct REAL, "
                        "oos_excess_return_pct REAL, rejection_reasons_json TEXT, draft_path TEXT, "
                        "artifact_rel_path TEXT, evaluated_at TEXT)"
                    )

            eval_start = days[40]
            train_end = days[105]
            valid_end = days[155]
            eval_end = days[-1]

            spec_primary, ablations = self._build_ablation_specs()
            stress_wins = [
                ("合成压力窗", days[165], days[190]),
                ("未覆盖历史窗", "2010-01-01", "2010-03-01"),
            ]

            # 2) 运行核心多因子合成研究（三级消融 × 调仓频率 + 无行业上限对照 + 持仓邻域 + 随机基线）
            res = run_multifactor_study(
                settings,
                spec_primary,
                ablation_specs=ablations,
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                top_n=6,
                buffer_size=12,
                max_per_industry=2,
                rebalance_freqs=(1, 5, 10),
                backend="python",
                compare_uncapped_industry=True,
                neighbor_top_ns=(4, 6, 8),
                stress_windows=stress_wins,
                run_backtest=True,
                run_random_baseline=True,
                random_baseline_trials=5,
                save=True,
            )

            self.assertTrue(res.study_id.startswith("mfstudy_"))
            self.assertEqual(len(res.ablation_results), 3)
            self.assertEqual(len(res.rebalance_freq_results), 3)
            self.assertEqual(len(res.in_sample_grid), 9)
            # 确认样本内网格不含任何 OOS/Test 字段，且冻结主方案与盲选函数完全一致
            for cell in res.in_sample_grid:
                for k in cell:
                    self.assertFalse(str(k).lower().startswith(("oos_", "test_")))
            blind = select_frozen_primary_in_sample(res.in_sample_grid)
            self.assertEqual(res.frozen_primary_scheme_id, blind["scheme_id"])
            self.assertEqual(res.frozen_primary_rebalance_days, int(blind["rebalance_every_n_days"]))

            # 核验全部消融方案（不仅限于冻结主方案）均含全量风控指标、轻量级逐年明细与压力区间明细，且不携带大体积 nav_curve
            required_oos_risk_keys = (
                "oos_1x_sharpe_ratio",
                "oos_1x_calmar_ratio",
                "oos_1x_sortino_ratio",
                "oos_1x_annualized_volatility_pct",
                "oos_1x_mdd_pct",
                "oos_1x_excess_mdd_pct",
                "oos_1x_excess_calmar_ratio",
                "oos_1x_max_underwater_days",
                "oos_1x_excess_max_underwater_days",
                "oos_1x_tracking_error_pct",
                "oos_1x_excess_win_rate_pct",
                "oos_1x_monthly_excess_win_rate_pct",
            )
            for ab in res.ablation_results:
                self.assertNotIn("nav_curve", ab)
                for rk in required_oos_risk_keys:
                    self.assertIn(rk, ab, msg=f"ablation {ab.get('scheme_id')} 缺少 {rk}")
                for fk in (
                    "full_1x_total_ret_pct",
                    "full_1x_end_nav_mult",
                    "full_1x_ann_ret_pct",
                    "oos_1x_total_ret_pct",
                    "oos_2x_total_ret_pct",
                ):
                    self.assertIn(fk, ab, msg=f"ablation {ab.get('scheme_id')} 缺少 {fk}")
                    self.assertIsNotNone(ab[fk], msg=f"ablation {ab.get('scheme_id')} 的 {fk} 不应为空")
                self.assertTrue(ab.get("yearly_breakdown"), msg=f"ablation {ab.get('scheme_id')} 缺少 yearly_breakdown")
                for yr_row in ab["yearly_breakdown"]:
                    for yk in ("strat_mdd_pct", "sharpe_ratio", "annualized_volatility_pct", "calmar_ratio", "monthly_excess_win_rate_pct"):
                        self.assertIn(yk, yr_row)
                self.assertEqual(len(ab.get("stress_windows") or ()), 2)
                self.assertTrue(ab["stress_windows"][0]["covered"])
                self.assertFalse(ab["stress_windows"][1]["covered"])

            for rf in res.rebalance_freq_results:
                for rk in required_oos_risk_keys:
                    self.assertIn(rk, rf)

            # 无行业上限水分对照、持仓邻域、压力窗口与随机基线核验
            self.assertIsNotNone(res.uncapped_industry_comparison)
            assert res.uncapped_industry_comparison is not None
            for side in ("capped", "uncapped"):
                for rk in required_oos_risk_keys:
                    self.assertIn(rk, res.uncapped_industry_comparison[side])
            self.assertEqual(len(res.neighbor_backtests), 3)
            self.assertEqual([n["top_n"] for n in res.neighbor_backtests], [4, 6, 8])
            for nb in res.neighbor_backtests:
                for rk in required_oos_risk_keys:
                    self.assertIn(rk, nb)
            self.assertEqual(len(res.stress_windows), 2)
            self.assertTrue(res.stress_windows[0]["covered"])
            self.assertFalse(res.stress_windows[1]["covered"])
            self.assertIsNone(res.stress_windows[1]["excess_1x_pct"])
            self.assertIsNotNone(res.random_baseline)
            assert res.random_baseline is not None
            self.assertIn("net_selection_excess_ann_pct", res.random_baseline)
            self.assertIn("target_percentile_rank", res.random_baseline)
            self.assertIn("empirical_p_value", res.random_baseline)

            # 核验主方案全周期 1x 回测含逐月明细与风控小指标
            full_1x_bt = next(bt for bt in res.backtests if bt.window_name == "full" and abs(bt.slippage_mult - 1.0) < 1e-6)
            self.assertTrue(full_1x_bt.monthly_breakdown)
            self.assertIsNotNone(full_1x_bt.max_underwater_days)
            self.assertIsNotNone(full_1x_bt.excess_max_underwater_days)
            self.assertIsNotNone(full_1x_bt.monthly_excess_win_rate_pct)

            # SQLite 登记 + 试错计数 + 隔离路径校验（绝不写入 factors/strategies/runs/accounts）
            self.assertGreaterEqual(count_total_trials(settings), 1)
            listed = list_multifactor_studies(settings)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["study_id"], res.study_id)
            self.assertIn("oos_1x_sharpe", listed[0])
            self.assertIn("oos_1x_mdd_pct", listed[0])
            self.assertIn("oos_1x_excess_mdd_pct", listed[0])
            loaded = load_multifactor_study(settings, res.study_id)
            self.assertEqual(loaded["study_id"], res.study_id)
            for forbidden_sub in ("factors", "strategies", "runs", "accounts"):
                self.assertEqual(list((root / forbidden_sub).glob("*")), [])

            # 3) 导出单份离线脱敏 HTML 报告与总索引 + 零泄漏 + 双向互跳核验
            fixed_now = datetime(2026, 12, 7, 15, 30, 0, tzinfo=SHANGHAI)
            rep_out = execute_research_multifactor_report(
                settings,
                study_id=res.study_id,
                now=fixed_now,
            )
            html_path = Path(rep_out["html_path"])
            idx_path = Path(rep_out["index_html_path"])
            self.assertTrue(html_path.is_file())
            self.assertTrue(idx_path.is_file())
            self.assertEqual(html_path.parent, multifactor_reports_dir(settings))

            html_text = html_path.read_text(encoding="utf-8")
            idx_text = idx_path.read_text(encoding="utf-8")
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            self.assertEqual(find_leaks(html_text, ctx), [])
            self.assertEqual(find_leaks(idx_text, ctx), [])
            self.assertNotIn(str(root), html_text)
            self.assertNotIn(secret_tok, html_text)
            self.assertNotIn(str(root), idx_text)
            self.assertNotIn(secret_tok, idx_text)

            # 静态校验零外部 CDN/JS/CSS 链接
            for doc in (html_text, idx_text):
                finder = _ExternalUrlFinder()
                finder.feed(doc)
                self.assertEqual(finder.external, [], msg=f"发现外部链接: {finder.external}")

            # 核验首屏 4 张“赚钱账本”主卡片、紧凑统计速览条、默认展开决策主屏、折叠审计抽屉、矩阵三模式切换与内联 SVG
            for sec_id in ('id="sec-1"', 'id="sec-2"', 'id="sec-3"', 'id="sec-4"', 'id="sec-5"', 'id="sec-6"'):
                self.assertIn(sec_id, html_text)
            for ux_marker in (
                'id="sec-profit-overview"',
                'class="stats-ribbon"',
                'id="btn-toggle-all-audit"',
                "展开全部审计细节",
                "仅看收益与结论",
                'data-matrix-switch="mf-scheme-matrices"',
                'class="matrix-view mode-actual"',
                'data-mode="actual"',
                'data-mode="excess"',
                'data-mode="detail"',
                'data-bg-actual=',
                'data-bg-excess=',
                '<tr><th class="num">年份</th><th class="num">策略收益</th><th class="num">基准收益</th><th class="num">超额收益</th>',
            ):
                self.assertIn(ux_marker, html_text, msg=f"多因子报告缺失新交互/架构标记: {ux_marker}")
            # 导航条紧跟 Hero 位于 KPI 卡片之上，且按钮统一样式、精简为单行主锚点
            pos_hero_end = html_text.index("</header>")
            pos_jump = html_text.index('<div class="jump-bar">')
            pos_kpi = html_text.index('id="sec-profit-overview"')
            self.assertLess(pos_hero_end, pos_jump)
            self.assertLess(pos_jump, pos_kpi)
            jump_slice = html_text[pos_jump:pos_kpi]
            self.assertNotIn("primary-jump", jump_slice)
            self.assertIn('href="#sec-audit-group"', jump_slice)
            self.assertNotIn('href="#sec-1-universe"', jump_slice)
            self.assertIn(".jump-links a,.btn-toggle-audit{display:inline-flex;", html_text)

            # 决策主屏（sec-5 核心收益与横评 -> sec-1 合成配方与定性）必须早于折叠审计抽屉出现，且审计抽屉默认折叠
            pos_sec5 = html_text.index('<section id="sec-5">')
            pos_sec1 = html_text.index('<section id="sec-1">')
            pos_d1 = html_text.index('<details class="audit-drawer" id="sec-1-universe">')
            pos_d6 = html_text.index('<details class="audit-drawer" id="sec-6">')
            self.assertLess(pos_sec5, pos_sec1)
            self.assertLess(pos_sec1, pos_d1)
            self.assertLess(pos_d1, pos_d6)
            for did in ("sec-1-universe", "sec-2", "sec-3-water", "sec-4", "sec-5-robust", "sec-6"):
                self.assertIn(f'<details class="audit-drawer" id="{did}">', html_text)
                self.assertNotIn(f'<details class="audit-drawer" id="{did}" open', html_text)
            for matrix_marker in (
                'id="sec-3-matrix"',
                "3.3A 全周期分年度收益与超额横向对比",
                "3.3B 极端压力区间收益与超额横向对比",
                "合成压力窗",
                'class="hm-tbl"',
                "最长水下修复交易日数",
            ):
                self.assertIn(matrix_marker, html_text, msg=f"多因子报告缺失: {matrix_marker}")
            # 确认全部 3 个消融方案 ID 均出现在 3.3 多方案对比矩阵区块中（含简化表头 data-scheme-id 属性）
            sec3_pos = html_text.index('id="sec-3-matrix"')
            sec4_pos = html_text.index('id="sec-4"')
            sec3_matrix_slice = html_text[sec3_pos:sec4_pos]
            for sid_m in ("mf_a_single", "mf_b_capped_ew", "mf_c_risk_ctrl"):
                self.assertIn(f'data-scheme-id="{sid_m}"', sec3_matrix_slice)
            self.assertIn("<svg", html_text)
            # 核验多因子总索引控件：评级卡、检索、阶段/评级下拉、重置、可排序表头（含紧跟定性评级的 OOS 1x 年化收益）、折叠 IS 网格、单因子互跳
            for marker in (
                'id="mf-index-search"',
                'id="mf-index-stage"',
                'id="mf-index-verdict"',
                'id="mf-index-reset"',
                'data-sort-key="oos_ann_ret"',
                'data-sort-key="test_ic"',
                'data-sort-key="oos_1x_excess"',
                'data-sort-key="oos_2x_excess"',
                'data-sort-key="oos_sharpe"',
                'data-sort-key="oos_mdd"',
                'data-sort-key="oos_excess_mdd"',
                'data-sort-key="oos_excess_calmar"',
                'data-sort-key="turnover"',
                'colspan="14"',
                'id="sec-is-grid"',
                'href="../reports/index.html"',
                f'href="{html_path.name}"',
            ):
                self.assertIn(marker, idx_text)
            pos_v_th = idx_text.index('data-sort-key="verdict_rank"')
            pos_a_th = idx_text.index('data-sort-key="oos_ann_ret"')
            pos_ic_th = idx_text.index('data-sort-key="test_ic"')
            self.assertLess(pos_v_th, pos_a_th)
            self.assertLess(pos_a_th, pos_ic_th)

            # 核验单因子总索引顶栏已具备跳转到 ../multifactor_reports/index.html 的双向链接
            sf_idx = export_factor_index(settings, now=fixed_now)
            sf_idx_html = sf_idx.html_path.read_text(encoding="utf-8")
            self.assertIn('href="../multifactor_reports/index.html"', sf_idx_html)

            # 核验即使向 payload 注入伪造本机路径与密钥，脱敏后仍零泄漏
            dirty_payload = dict(loaded)
            dirty_payload["notes"] = f"leak path={root} token={secret_tok}"
            dirty_payload["warnings"] = [f"warn {root} {secret_tok}"]
            clean_exp = export_multifactor_report(
                settings,
                dirty_payload,
                output_path=multifactor_reports_dir(settings) / "sanitized_check.html",
                overwrite=True,
                refresh_index=False,
                now=fixed_now,
            )
            clean_html = clean_exp.html_path.read_text(encoding="utf-8")
            self.assertEqual(find_leaks(clean_html, ctx), [])
            self.assertNotIn(secret_tok, clean_html)
            self.assertNotIn(str(root), clean_html)

            # 4) 零重算补导 backfill_missing 与 rebuild_index
            extra_payload = dict(loaded)
            extra_payload["study_id"] = "mfstudy_extra_backfill_01"
            save_multifactor_study_record(settings, extra_payload)
            bf_out = execute_research_multifactor_report(
                settings,
                rebuild_index=True,
                backfill_missing=True,
                now=fixed_now,
            )
            self.assertEqual(bf_out["mode"], "index_only")
            self.assertIn("mfstudy_extra_backfill_01", bf_out["backfilled_study_ids"])
            self.assertTrue((multifactor_reports_dir(settings) / "mfstudy_extra_backfill_01.html").is_file())

            # 5) MCP 工具 schema、同步调用、报告导出、experiments 过滤与异步任务生命周期
            srv = QuantMCPServer(settings=settings)
            tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert tools_resp is not None
            tools = tools_resp["result"]["tools"]
            tool_map = {t["name"]: t for t in tools}
            self.assertIn("quant_research_multifactor_study", tool_map)
            self.assertIn("quant_research_multifactor_report", tool_map)
            self.assertIs(tool_map["quant_research_multifactor_study"]["inputSchema"]["additionalProperties"], False)
            self.assertIs(tool_map["quant_research_multifactor_report"]["inputSchema"]["additionalProperties"], False)

            # MCP experiments: kind="multifactor" 与 scheme_id 过滤
            exp_resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_experiments",
                        "arguments": {"kind": "multifactor", "scheme_id": res.scheme_id},
                    },
                }
            )
            assert exp_resp is not None
            self.assertFalse(exp_resp["result"]["isError"])
            exp_data = json.loads(exp_resp["result"]["content"][0]["text"])
            self.assertEqual(exp_data["kind"], "multifactor")
            self.assertGreaterEqual(exp_data["multifactor_studies_count"], 1)
            self.assertEqual(exp_data["factor_studies_count"], 0)

            # MCP 同步调用 quant_research_multifactor_study（校验紧凑输出不含 nav_curve 与绝对路径）
            mf_sync_resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_multifactor_study",
                        "arguments": {
                            "primary_spec": ablations[1],
                            "start_date": eval_start,
                            "end_date": eval_end,
                            "train_end": train_end,
                            "valid_end": valid_end,
                            "rebalance_freqs": [5],
                            "top_n": 6,
                            "buffer_size": 12,
                            "max_per_industry": 2,
                            "compare_uncapped_industry": False,
                            "backend": "python",
                            "save": True,
                            "export_report": True,
                        },
                    },
                }
            )
            assert mf_sync_resp is not None
            self.assertFalse(mf_sync_resp["result"]["isError"], msg=mf_sync_resp["result"]["content"][0]["text"])
            mf_sync_raw = mf_sync_resp["result"]["content"][0]["text"]
            self.assertNotIn(str(root), mf_sync_raw)
            self.assertNotIn(secret_tok, mf_sync_raw)
            mf_sync = json.loads(mf_sync_raw)
            self.assertTrue(mf_sync.get("ablation_results"))
            self.assertTrue(mf_sync.get("rebalance_freq_results"))
            self.assertTrue(mf_sync.get("coverage_by_split"))
            self.assertIsInstance(mf_sync.get("selection_audit"), dict)
            for bt in mf_sync.get("backtests") or ():
                self.assertNotIn("nav_curve", bt)
            self.assertIsNotNone(mf_sync.get("report"))
            self.assertNotIn("html_path", mf_sync["report"])
            self.assertNotIn("index_html_path", mf_sync["report"])

            # MCP quant_research_multifactor_report
            mf_rep_resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_multifactor_report",
                        "arguments": {"scheme_id": res.scheme_id},
                    },
                }
            )
            assert mf_rep_resp is not None
            self.assertFalse(mf_rep_resp["result"]["isError"])
            mf_rep_txt = mf_rep_resp["result"]["content"][0]["text"]
            self.assertNotIn(str(root), mf_rep_txt)
            self.assertNotIn(secret_tok, mf_rep_txt)
            mf_rep = json.loads(mf_rep_txt)
            self.assertTrue(str(mf_rep["report_rel_path"]).startswith("data/research/multifactor_reports/"))

            # MCP 异步后台多因子研究任务（mfjob_... 启动 -> 轮询完成 -> 报告与总索引落盘）
            mf_async_resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_research_multifactor_study",
                        "arguments": {
                            "primary_spec": ablations[0],
                            "start_date": eval_start,
                            "end_date": eval_end,
                            "train_end": train_end,
                            "valid_end": valid_end,
                            "rebalance_freqs": [5],
                            "run_backtest": False,
                            "save": True,
                            "export_report": True,
                            "async_job": True,
                        },
                    },
                }
            )
            assert mf_async_resp is not None
            self.assertFalse(mf_async_resp["result"]["isError"], msg=mf_async_resp["result"]["content"][0]["text"])
            job_init = json.loads(mf_async_resp["result"]["content"][0]["text"])
            mf_job_id = job_init["job_id"]
            self.assertTrue(mf_job_id.startswith("mfjob_"))

            deadline = time.monotonic() + 60.0
            final_job = None
            while time.monotonic() < deadline:
                poll = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {"name": "quant_research_experiments", "arguments": {"job_id": mf_job_id}},
                    }
                )
                assert poll is not None
                final_job = json.loads(poll["result"]["content"][0]["text"])["job"]
                if final_job["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.25)
            assert final_job is not None
            self.assertEqual(final_job["status"], "completed", msg=f"异步多因子任务失败: {final_job.get('error')}")
            self.assertTrue(str(final_job.get("study_id") or "").startswith("mfstudy_"))
            self.assertTrue((multifactor_reports_dir(settings) / final_job["report_filename"]).is_file())

            # 验证多因子任务取消流程（使用可控长睡子进程模拟运行中任务）
            sleep_job = execute_research_multifactor_study_job_start(
                settings,
                ablations[0],
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                rebalance_freqs=(5,),
                run_backtest=False,
                worker_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
            )
            sleep_jid = sleep_job["job_id"]
            self.assertTrue(sleep_jid.startswith("mfjob_"))
            cancel_resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "quant_research_experiments", "arguments": {"cancel_job_id": sleep_jid}},
                }
            )
            assert cancel_resp is not None
            self.assertFalse(cancel_resp["result"]["isError"])
            cancel_data = json.loads(cancel_resp["result"]["content"][0]["text"])
            self.assertEqual(cancel_data["job"]["status"], "cancelled")
            self.assertEqual(execute_research_multifactor_study_job_get(settings, sleep_jid)["status"], "cancelled")

            # 6) CLI 回归检查：multifactor-study / multifactor-report / experiments --kind multifactor
            spec_file = Path(td) / "mf_cli_spec.json"
            spec_file.write_text(json.dumps(ablations[0], ensure_ascii=False), encoding="utf-8")
            rc_mf = cli_main(
                [
                    "--root",
                    str(root),
                    "research",
                    "multifactor-study",
                    "--spec-json",
                    f"@{spec_file}",
                    "--start",
                    eval_start,
                    "--end",
                    eval_end,
                    "--train-end",
                    train_end,
                    "--valid-end",
                    valid_end,
                    "--rebalance-freqs",
                    "5",
                    "--no-backtest",
                    "--save",
                    "--export-report",
                    "--json",
                ]
            )
            self.assertEqual(rc_mf, 0)
            rc_rep = cli_main(
                [
                    "--root",
                    str(root),
                    "research",
                    "multifactor-report",
                    "--rebuild-index",
                    "--json",
                ]
            )
            self.assertEqual(rc_rep, 0)
            rc_exp = cli_main(
                [
                    "--root",
                    str(root),
                    "research",
                    "experiments",
                    "--kind",
                    "multifactor",
                    "--include-jobs",
                    "--json",
                ]
            )
            self.assertEqual(rc_exp, 0)

    def test_initial_cash_yuan_passthrough_and_zero_leak_report(self) -> None:
        from unittest.mock import patch
        from core.config import DEFAULT_ACCOUNT_INITIAL_CASH_CENTS
        from research.factor_lab import UniverseSpec
        from research.models import ResearchError

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "mf_cash_ws"
            settings, _, day_strs = _write_synthetic_full_workspace(root, n_days=240, seed=29)
            eval_start = day_strs[35]
            train_end = day_strs[105]
            valid_end = day_strs[170]
            eval_end = day_strs[-1]
            u_spec = UniverseSpec(min_amount_mean_20d=0.0, min_float_mv=0.0, restatement_cooldown_days=0)
            spec = MultiFactorSpec(
                scheme_id="mf_cash_scale",
                name="资金口径透传检验",
                stage="A",
                scoring_method="rank",
                components=(
                    FactorComponentSpec(factor_id="turnover_mean_20d", direction=-1, weight=1.0, role="score"),
                    FactorComponentSpec(factor_id="ret_20d", direction=1, weight=1.0, role="score"),
                ),
            )

            # 1) 未配置 [account] 且未传 initial_cash_yuan -> 回退 DEFAULT_ACCOUNT_INITIAL_CASH_CENTS (100 万元)
            res_default = run_multifactor_study(
                settings,
                spec,
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                horizons=(5,),
                primary_horizon=5,
                embargo_days=5,
                universe_spec=u_spec,
                top_n=5,
                buffer_size=10,
                max_per_industry=3,
                rebalance_freqs=(10,),
                compare_uncapped_industry=False,
                run_backtest=True,
                save=False,
            )
            self.assertEqual(res_default.backtest_spec["initial_cash_cents"], DEFAULT_ACCOUNT_INITIAL_CASH_CENTS)

            # 2) 配置 config.toml [account].initial_cash_cents = 50_000_000 (50 万个人版) -> 默认自动继承
            cfg_path = root / "config.toml"
            cfg_path.write_text("[account]\ninitial_cash_cents = 50000000\n", encoding="utf-8")
            settings_50w = load_settings(root)
            res_50w = run_multifactor_study(
                settings_50w,
                spec,
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                horizons=(5,),
                primary_horizon=5,
                embargo_days=5,
                universe_spec=u_spec,
                top_n=5,
                buffer_size=10,
                max_per_industry=3,
                rebalance_freqs=(10,),
                compare_uncapped_industry=False,
                run_backtest=True,
                save=False,
            )
            self.assertEqual(res_50w.backtest_spec["initial_cash_cents"], 50_000_000)

            # 3) 显式传入 initial_cash_yuan = 7_654_321 (独有字面量，便于检测防泄漏) 覆盖工作区默认值并导出脱敏 HTML 报告
            unique_cash_yuan = 7_654_321
            res_override = execute_research_multifactor_study(
                settings_50w,
                spec.to_dict(),
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                top_n=5,
                buffer_size=10,
                max_per_industry=3,
                rebalance_freqs=(10,),
                initial_cash_yuan=unique_cash_yuan,
                compare_uncapped_industry=False,
                run_backtest=True,
                save=True,
                export_report=True,
            )
            self.assertEqual(res_override["backtest_spec"]["initial_cash_cents"], unique_cash_yuan * 100)
            html_path = Path(res_override["report"]["html_path"])
            html_text = html_path.read_text(encoding="utf-8")
            ctx = build_sanitize_context(settings_50w)
            self.assertEqual(
                find_leaks(
                    html_text,
                    ctx,
                    forbidden_literals=(str(unique_cash_yuan), str(unique_cash_yuan * 100), "7,654,321"),
                ),
                [],
            )
            self.assertNotIn("initial_cash_cents", html_text)
            self.assertNotIn("initial_cash_yuan", html_text)
            self.assertEqual(
                find_leaks(
                    res_override["report"]["chat_summary"],
                    ctx,
                    forbidden_literals=(str(unique_cash_yuan), str(unique_cash_yuan * 100)),
                ),
                [],
            )

            # 4) 校验非法 initial_cash_yuan 立即报错
            for bad_cash in (0, -500_000, True, float("nan"), float("inf")):
                with self.assertRaises(ResearchError):
                    run_multifactor_study(
                        settings_50w,
                        spec,
                        start_date=eval_start,
                        end_date=eval_end,
                        train_end=train_end,
                        valid_end=valid_end,
                        initial_cash_yuan=bad_cash,  # type: ignore[arg-type]
                        run_backtest=False,
                    )

            # 5) 校验 CLI --initial-cash-yuan 透传
            spec_file = root / "mf_cash_spec.json"
            spec_file.write_text(json.dumps(spec.to_dict(), ensure_ascii=False), encoding="utf-8")
            captured_cli: dict = {}

            def _fake_exec_mf(s, p_spec, **kw):
                captured_cli.update(kw)
                return {
                    "study_id": "mfstudy_cli_mock",
                    "scheme_id": spec.scheme_id,
                    "summary_text": "ok",
                }

            with patch("entry.cli.execute_research_multifactor_study", side_effect=_fake_exec_mf):
                rc = cli_main(
                    [
                        "--root",
                        str(root),
                        "research",
                        "multifactor-study",
                        "--spec-json",
                        f"@{spec_file}",
                        "--start",
                        eval_start,
                        "--end",
                        eval_end,
                        "--train-end",
                        train_end,
                        "--valid-end",
                        valid_end,
                        "--initial-cash-yuan",
                        "10000000",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(captured_cli["initial_cash_yuan"], 10_000_000.0)

            # 6) 校验 MCP quant_research_multifactor_study schema 与同步/异步透传
            srv = QuantMCPServer(root=root)
            tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            mf_tool = next(t for t in tools_resp["result"]["tools"] if t["name"] == "quant_research_multifactor_study")
            self.assertIn("initial_cash_yuan", mf_tool["inputSchema"]["properties"])

            captured_mcp: dict = {}

            def _fake_mcp_exec(s, p_spec, **kw):
                captured_mcp.update(kw)
                return {
                    "study_id": "mfstudy_mcp_mock",
                    "scheme_id": spec.scheme_id,
                    "backtests": [],
                }

            with patch("entry.mcp_server.execute_research_multifactor_study", side_effect=_fake_mcp_exec):
                call_resp = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "quant_research_multifactor_study",
                            "arguments": {
                                "primary_spec": spec.to_dict(),
                                "initial_cash_yuan": 10_000_000,
                                "run_backtest": False,
                                "save": False,
                                "export_report": False,
                            },
                        },
                    }
                )
            self.assertNotIn("error", call_resp)
            self.assertFalse(call_resp["result"].get("isError", False))
            self.assertEqual(captured_mcp["initial_cash_yuan"], 10_000_000.0)

            # 7) 校验后台异步任务 mfjob_ 参数落盘透传 initial_cash_yuan
            job = execute_research_multifactor_study_job_start(
                settings_50w,
                spec,
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                initial_cash_yuan=10_000_000,
                worker_cmd=[sys.executable, "-c", "pass"],
            )
            self.assertEqual(job["params"]["initial_cash_yuan"], 10_000_000.0)

    def test_legacy_multifactor_sqlite_6col_migration_backfill_and_zero_recompute_reexport(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "mf_legacy_mig_ws"
            init_workspace(root)
            settings = load_settings(root)

            # 模拟历史旧版多因子 JSON（无 sortino / calmar / underwater / monthly_breakdown，ablation 无 yearly_breakdown / stress_windows）
            legacy_payload = {
                "study_id": "mfstudy_20251101_100000_000001",
                "scheme_id": "mf_legacy_v1",
                "scheme_name": "历史旧版双因子",
                "stage": "B",
                "scoring_method": "rank",
                "primary_spec": {
                    "scheme_id": "mf_legacy_v1",
                    "name": "历史旧版双因子",
                    "stage": "B",
                    "scoring_method": "rank",
                    "components": [
                        {"factor_id": "volatility_20d", "direction": -1, "weight": 1.0, "role": "score"},
                        {"factor_id": "ma20_bias", "direction": -1, "weight": 1.0, "role": "score"},
                    ],
                },
                "frozen_primary_scheme_id": "mf_legacy_v1",
                "frozen_primary_rebalance_days": 5,
                "selection_audit": {
                    "used_oos_data": False,
                    "in_sample_scope": "train+valid",
                    "candidates_evaluated": 2,
                    "rule_description": "legacy test",
                },
                "universe_spec": {"boards": ["main", "gem"]},
                "split": {
                    "train": {"start_date": "2018-01-02", "end_date": "2021-12-31", "count": 960},
                    "valid": {"start_date": "2022-01-04", "end_date": "2023-12-29", "count": 480},
                    "test": {"start_date": "2024-02-01", "end_date": "2025-10-31", "count": 420},
                    "embargo_days": 20,
                },
                "backtest_spec": {"top_n": 30, "buffer_size": 90, "max_per_industry": 6},
                "universe_rows": 10000,
                "universe_trading_days": 1860,
                "has_delisted_stocks": True,
                "component_diagnostics": {},
                "coverage_by_split": {"train": 0.95, "valid": 0.95, "test": 0.95},
                "ic_decay_by_split": {
                    "test": {
                        "points": [
                            {
                                "horizon": 20,
                                "evaluated_days": 400,
                                "rank_ic_mean": 0.055,
                                "rank_ic_std": 0.09,
                                "icir": 0.61,
                                "rank_ic_t_stat": 4.2,
                                "rank_ic_t_stat_iid": 6.1,
                                "rank_ic_win_rate": 0.72,
                            }
                        ]
                    }
                },
                "yearly_ic_by_horizon": {},
                "daily_ic_series": {},
                "quantiles_5": {},
                "quantiles_10": {},
                "quantile_nav_series": {},
                "long_short_attribution": {},
                "signal_turnover": {},
                "backtests": [
                    {
                        "window_name": "oos",
                        "slippage_mult": 1.0,
                        "slippage_bps": 10.0,
                        "start_date": "2024-02-01",
                        "end_date": "2025-10-31",
                        "trading_days": 420,
                        "annualized_return_pct": 18.0,
                        "max_drawdown_pct": 12.0,
                        "sharpe_ratio": 1.25,
                        "excess_annualized_return_pct": 10.8,
                        "information_ratio": 0.96,
                        "excess_max_drawdown_pct": 7.2,
                        "annualized_turnover_pct": 140.0,
                        "bilateral_annualized_turnover_pct": 280.0,
                        "mean_top1_industry_pct": 18.5,
                        "benchmark_code": "H00852.CSI",
                    },
                    {
                        "window_name": "oos",
                        "slippage_mult": 2.0,
                        "slippage_bps": 20.0,
                        "start_date": "2024-02-01",
                        "end_date": "2025-10-31",
                        "trading_days": 420,
                        "total_return_pct": 26.8,
                        "annualized_return_pct": 15.2,
                        "max_drawdown_pct": 13.0,
                        "sharpe_ratio": 1.04,
                        "excess_annualized_return_pct": 8.0,
                        "information_ratio": 0.72,
                        "excess_max_drawdown_pct": 8.1,
                        "annualized_turnover_pct": 140.0,
                        "bilateral_annualized_turnover_pct": 280.0,
                        "mean_top1_industry_pct": 18.5,
                        "benchmark_code": "H00852.CSI",
                    },
                    {
                        "window_name": "full",
                        "slippage_mult": 1.0,
                        "slippage_bps": 10.0,
                        "start_date": "2014-01-02",
                        "end_date": "2025-10-31",
                        "trading_days": 2800,
                        "total_return_pct": 547.64,
                        "annualized_return_pct": 17.68,
                        "benchmark_total_return_pct": 10.50,
                        "benchmark_annualized_return_pct": 0.87,
                        "max_drawdown_pct": 46.10,
                        "sharpe_ratio": 0.67,
                        "excess_annualized_return_pct": 16.5,
                        "information_ratio": 0.91,
                        "excess_max_drawdown_pct": 21.4,
                        "annualized_turnover_pct": 145.0,
                        "bilateral_annualized_turnover_pct": 290.0,
                        "mean_top1_industry_pct": 19.0,
                        "benchmark_code": "H00852.CSI",
                    },
                ],
                "ablation_results": [
                    {
                        "scheme_id": "mf_legacy_v1",
                        "scheme_name": "历史旧版双因子",
                        "stage": "B",
                        "is_frozen_primary": True,
                        "oos_1x_excess_ann_pct": 10.8,
                        "oos_1x_ir": 0.96,
                        "oos_2x_excess_ann_pct": 8.0,
                        "oos_2x_ir": 0.72,
                    }
                ],
                "rebalance_freq_results": [],
                "in_sample_grid": [],
                "uncapped_industry_comparison": None,
                "neighbor_backtests": [],
                "stress_windows": [],
                "random_baseline": None,
                "primary_horizon": 20,
                "n_trials": 2,
                "multiple_testing_method": "bonferroni",
                "adjusted_p_value": 0.001,
                "required_abs_t_stat": 2.24,
                "gate_checks": [],
                "verdict": "pass",
                "verdict_label": "合格候选",
                "verdict_summary": "旧版多因子历史档案测试",
                "limitations": ["合成旧档案测试"],
                "warnings": [],
                "created_at": "2025-11-01T10:00:00+08:00",
                "elapsed_sec": 3.5,
            }
            legacy_payload["backtests"][0]["total_return_pct"] = 33.4
            save_multifactor_study_record(settings, legacy_payload)

            # 删除 10 个新增风险与绝对收益列模拟旧库结构
            db_path = experiments_db_path(settings)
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
            with closing(sqlite3.connect(str(db_path))) as conn:
                with conn:
                    for col in risk_cols:
                        conn.execute(f"ALTER TABLE multifactor_studies DROP COLUMN {col}")

            listed = list_multifactor_studies(settings)
            self.assertEqual(len(listed), 1)
            r0 = listed[0]
            with closing(sqlite3.connect(str(db_path))) as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(multifactor_studies)").fetchall()}
            for col in risk_cols:
                self.assertIn(col, cols)

            # 旧 JSON 只读回填夏普/回撤/超额回撤、比值回退的卡玛/超额卡玛与 4 个绝对收益列
            self.assertAlmostEqual(float(r0["oos_1x_sharpe"]), 1.25, places=4)
            self.assertAlmostEqual(float(r0["oos_1x_mdd_pct"]), 12.0, places=4)
            self.assertAlmostEqual(float(r0["oos_1x_excess_mdd_pct"]), 7.2, places=4)
            self.assertAlmostEqual(float(r0["oos_1x_calmar"]), round(18.0 / 12.0, 4), places=4)
            self.assertAlmostEqual(float(r0["oos_1x_excess_calmar"]), round(10.8 / 7.2, 4), places=4)
            self.assertIsNone(r0["oos_1x_underwater_days"])
            self.assertAlmostEqual(float(r0["oos_1x_ann_ret_pct"]), 18.0, places=4)
            self.assertAlmostEqual(float(r0["oos_1x_total_ret_pct"]), 33.4, places=4)
            self.assertAlmostEqual(float(r0["full_1x_ann_ret_pct"]), 17.68, places=4)
            self.assertAlmostEqual(float(r0["full_1x_total_ret_pct"]), 547.64, places=4)

            # CLI 零重算重导旧档案 + 重刷总索引
            rc = cli_main(
                [
                    "--root",
                    str(root),
                    "research",
                    "multifactor-report",
                    "--rebuild-index",
                    "--backfill-missing",
                    "--overwrite",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            rep_dir = multifactor_reports_dir(settings)
            rep_html = (rep_dir / "mfstudy_20251101_100000_000001.html").read_text(encoding="utf-8")
            idx_html = (rep_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("历史旧版档案", rep_html)
            self.assertIn("未采集逐月超额明细", rep_html)
            self.assertIn("+547.64%", rep_html)
            self.assertIn("100万 → 648万", rep_html)
            self.assertIn("按 100万 本金折算", rep_html)
            self.assertIn("+18.00%", idx_html)
            self.assertIn("全周期 +17.68%", idx_html)
            self.assertIn("累计 +547.6%", idx_html)
            self.assertIn("+1.25", idx_html)
            self.assertIn("12.00%", idx_html)
            self.assertIn("7.20%", idx_html)
            self.assertIn("+1.50", idx_html)
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            self.assertEqual(find_leaks(rep_html, ctx), [])
            self.assertEqual(find_leaks(idx_html, ctx), [])

            # 验证旧版非主方案缺少全周期精确字段时由逐年 1x 收益连乘推算并标注 *年复利估算
            est_payload = dict(legacy_payload)
            est_payload["study_id"] = "mfstudy_20251102_100000_000002"
            est_payload["backtest_spec"] = {"top_n": 30, "buffer_size": 20, "max_per_industry": 6, "initial_cash_yuan": 10_000_000.0}
            est_payload["ablation_results"] = [
                {
                    "scheme_id": "mf_legacy_v1",
                    "scheme_name": "历史旧版双因子",
                    "stage": "B",
                    "is_frozen_primary": True,
                    "oos_1x_ann_ret_pct": 18.0,
                    "oos_1x_excess_ann_pct": 10.8,
                    "oos_1x_ir": 0.96,
                    "oos_2x_excess_ann_pct": 8.0,
                    "oos_2x_ir": 0.72,
                    "yearly_breakdown": [
                        {"year": "2023", "strat_ret_pct": 25.0, "bench_ret_pct": -5.0, "excess_pct": 30.0},
                        {"year": "2024", "strat_ret_pct": 20.0, "bench_ret_pct": 4.0, "excess_pct": 16.0},
                    ],
                },
                {
                    "scheme_id": "mf_legacy_alt",
                    "scheme_name": "历史对照方案（无全周期精确值）",
                    "stage": "B",
                    "is_frozen_primary": False,
                    "oos_1x_ann_ret_pct": 12.0,
                    "oos_1x_excess_ann_pct": 6.5,
                    "oos_1x_ir": 0.55,
                    "oos_2x_excess_ann_pct": 4.2,
                    "oos_2x_ir": 0.38,
                    "yearly_breakdown": [
                        {"year": "2023", "strat_ret_pct": 20.0, "bench_ret_pct": -5.0, "excess_pct": 25.0},
                        {"year": "2024", "strat_ret_pct": 10.0, "bench_ret_pct": 4.0, "excess_pct": 6.0},
                    ],
                },
            ]
            est_exp = export_multifactor_report(settings, est_payload, overwrite=True, refresh_index=False)
            est_html = est_exp.html_path.read_text(encoding="utf-8")
            self.assertIn("1,000万 → 6,476万", est_html)
            self.assertIn("*年复利估算", est_html)
            self.assertIn("+32.0%", est_html)
            self.assertIn("终值 1.32x", est_html)

            # 验证多因子未开启组合回测（--no-backtest）时优雅回退为统计预测卡，不报错
            no_bt_payload = dict(legacy_payload)
            no_bt_payload["study_id"] = "mfstudy_20251103_100000_000003"
            no_bt_payload["backtests"] = []
            no_bt_exp = export_multifactor_report(settings, no_bt_payload, overwrite=True, refresh_index=False)
            no_bt_html = no_bt_exp.html_path.read_text(encoding="utf-8")
            self.assertIn("未执行扣费组合回测", no_bt_html)
            self.assertIn('id="sec-profit-overview"', no_bt_html)
            self.assertIn("样本外综合分 RankIC", no_bt_html)


if __name__ == "__main__":
    unittest.main()

