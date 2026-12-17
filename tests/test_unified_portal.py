"""全站双主入口统一报告与策略回测/单策略模拟归档体系单元测试。"""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import tempfile
import unittest

from backtest.metrics import (
    BacktestNavPoint,
    BacktestResult,
    BacktestTradeRecord,
    BenchmarkComparison,
    compute_backtest_metrics,
    save_backtest_result,
)
from core.config import SOURCE_ROOT, Settings, load_settings
from core.market import SHANGHAI
from core.models import (
    CandidateItem,
    CheckEvidence,
    DataResult,
    Gap,
    PlanResult,
    normalize_strategy_category,
)
from entry import (
    QuantMCPServer,
    execute_account_init,
    execute_account_mark,
    execute_backtest_report,
    execute_confirm,
    execute_draft,
    execute_export_public_site,
    execute_export_report,
    execute_refresh_portal,
    execute_research_factor_report,
    execute_review,
    init_workspace,
    main as cli_main,
)
from entry.workspace import execute_research_multifactor_report
from ledger import (
    BuyIntent,
    ExitIntent,
    FeeConfig,
    MarketQuote,
    account_id_for,
    apply_sim_run,
    archive_plan,
    init_account,
    mark_to_market,
    review_run_observations,
)
from report import (
    CategorySubpage,
    build_backtest_hub_view,
    build_backtest_report_view,
    build_sanitize_context,
    export_backtest_hub,
    export_backtest_report,
    export_dashboard,
    export_factor_report,
    export_multifactor_report,
    export_report,
    find_leaks,
    scan_site_directory_leaks,
)
from research.store import save_factor_study_record, save_multifactor_study_record
from strategies import StrategySpec
from strategies.registry import validate_strategy


class _LinkAndUrlAuditor(HTMLParser):
    """收集 HTML 文档中全部 href/src 链接，校验零外链与零断链。"""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []
        self.external: list[str] = []
        self.absolute_paths: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, val in attrs:
            if name not in ("href", "src") or not val:
                continue
            v = val.strip()
            if not v or v.startswith("#") or v.startswith("data:") or v.startswith("javascript:"):
                continue
            lower = v.lower()
            if lower.startswith(("http://", "https://", "//", "file://", "mailto:")):
                self.external.append(f"{tag}[{name}]={v}")
                continue
            if v.startswith("/") or (len(v) >= 2 and v[1] == ":"):
                self.absolute_paths.append(f"{tag}[{name}]={v}")
                continue
            if name == "href":
                self.hrefs.append(v)


def _assert_all_site_links_valid(testcase: unittest.TestCase, root: Path) -> list[Path]:
    """全站递归扫描全部 .html 文件，验证零外链、零绝对路径、零断链、共享顶栏齐全。"""
    resolved_root = root.expanduser().resolve()
    html_files = sorted(
        p for p in resolved_root.rglob("*.html")
        if p.is_file() and not p.name.startswith(".") and "public_site" not in p.parts
    )
    testcase.assertGreater(len(html_files), 0, "预期生成至少 1 份 HTML 页面")

    for html_path in html_files:
        text = html_path.read_text(encoding="utf-8")
        auditor = _LinkAndUrlAuditor()
        auditor.feed(text)
        rel_self = html_path.relative_to(resolved_root).as_posix()
        testcase.assertEqual(auditor.external, [], msg=f"{rel_self} 发现外部链接: {auditor.external}")
        testcase.assertEqual(auditor.absolute_paths, [], msg=f"{rel_self} 发现绝对路径链接: {auditor.absolute_paths}")
        testcase.assertIn('class="site-nav"', text, msg=f"{rel_self} 缺少共享顶部导航栏")
        testcase.assertIn("历史回测中心", text, msg=f"{rel_self} 顶栏缺少「历史回测中心」")
        testcase.assertIn("模拟盘中心", text, msg=f"{rel_self} 顶栏缺少「模拟盘中心」")
        for href in auditor.hrefs:
            target_part = href.split("#", 1)[0].split("?", 1)[0]
            if not target_part:
                continue
            resolved_target = (html_path.parent / target_part).resolve()
            testcase.assertTrue(
                resolved_target == resolved_root or resolved_root in resolved_target.parents,
                msg=f"{rel_self} 链接越界工作区: {href} -> {resolved_target}",
            )
            testcase.assertTrue(
                resolved_target.is_file(),
                msg=f"{rel_self} 存在断链: {href} (解析目标 {resolved_target} 不存在)",
            )
    return html_files


def _make_sample_backtest_result(
    *,
    backtest_id: str,
    strategy_id: str,
    strategy_name: str | None = None,
    strategy_category: str | None = None,
    strategy_version: str = "1.0.0",
    slippage_bps: float = 10.0,
    start_date: str = "2024-11-01",
    end_date: str = "2025-03-31",
    generated_at: datetime | None = None,
    return_scale: float = 1.0,
) -> BacktestResult:
    """构造跨年、含 5 基准与成交/拒单/缺口/警告的合成策略回测结果。"""
    initial_cash = 100_000_000  # 100 万（脱敏报告绝不可泄露原始分或精确元）
    cur_d = date.fromisoformat(start_date)
    end_d = date.fromisoformat(end_date)
    trading_days: list[str] = []
    while cur_d <= end_d:
        if cur_d.weekday() < 5:
            trading_days.append(cur_d.isoformat())
        cur_d += timedelta(days=1)

    nav_series: list[BacktestNavPoint] = []
    eq = float(initial_cash)
    for idx, td in enumerate(trading_days):
        step = (0.0022 if (idx % 5 != 3) else -0.0045) * return_scale
        eq = max(initial_cash * 0.5, eq * (1.0 + step))
        eq_cents = int(round(eq))
        mv = int(round(eq_cents * 0.7))
        cash = eq_cents - mv
        tot_ret = (eq_cents / initial_cash - 1.0) * 100.0
        nav_series.append(
            BacktestNavPoint(
                trading_day=td,
                cash_cents=cash,
                market_value_cents=mv,
                equity_cents=eq_cents,
                realized_pnl_cents=int((eq_cents - initial_cash) * 0.4),
                unrealized_pnl_cents=int((eq_cents - initial_cash) * 0.6),
                total_return_pct=round(tot_ret, 4),
                positions_count=4 if idx > 0 else 0,
            )
        )

    trades = [
        BacktestTradeRecord(
            trading_day=trading_days[1],
            symbol="600519.SH",
            side="buy",
            requested_shares=1000,
            filled_shares=1000,
            raw_price=150.0,
            gross_cents=15_015_000,
            slippage_cents=15_000,
            commission_cents=1501,
            stamp_tax_cents=0,
            net_cash_delta_cents=-15_016_501,
            realized_pnl_delta_cents=0,
            note="开盘建仓 1000 股，约 150000 元",
        ),
        BacktestTradeRecord(
            trading_day=trading_days[5],
            symbol="300750.SZ",
            side="buy",
            requested_shares=500,
            filled_shares=0,
            raw_price=200.0,
            gross_cents=0,
            slippage_cents=0,
            commission_cents=0,
            stamp_tax_cents=0,
            net_cash_delta_cents=0,
            realized_pnl_delta_cents=0,
            reject_code="LIMIT_UP_BLOCKED",
            reject_reason="一字涨停无法买入（500 股）",
        ),
        BacktestTradeRecord(
            trading_day=trading_days[12],
            symbol="600519.SH",
            side="sell",
            requested_shares=1000,
            filled_shares=1000,
            raw_price=165.0,
            gross_cents=16_483_500,
            slippage_cents=16_500,
            commission_cents=1648,
            stamp_tax_cents=8242,
            net_cash_delta_cents=16_473_610,
            realized_pnl_delta_cents=1_457_109,
            note="止盈平仓 1000 股",
        ),
    ]
    metrics = compute_backtest_metrics(initial_cash, nav_series, trades)

    benchmarks = [
        BenchmarkComparison(
            board_code="H00852.CSI",
            name="中证1000全收益",
            start_date=trading_days[0],
            end_date=trading_days[-1],
            trading_days=len(trading_days),
            base_close=6000.0,
            end_close=6480.0,
            total_return_pct=8.0,
            annualized_return_pct=19.5,
            max_drawdown_pct=7.2,
            annualized_volatility_pct=18.4,
            sharpe_ratio=0.95,
            excess_return_pct=round(metrics.total_return_pct - 8.0, 4),
            excess_annualized_return_pct=round(metrics.annualized_return_pct - 19.5, 4),
            is_price_index=False,
            return_basis_note="全收益指数（含股息再投资）",
            information_ratio=1.32,
            excess_max_drawdown_pct=4.1,
            excess_calmar_ratio=2.1,
            excess_max_underwater_days=14,
            monthly_excess_win_rate_pct=66.7,
        ),
        BenchmarkComparison(
            board_code="000300.SH",
            name="沪深300",
            start_date=trading_days[0],
            end_date=trading_days[-1],
            trading_days=len(trading_days),
            base_close=3800.0,
            end_close=3990.0,
            total_return_pct=5.0,
            annualized_return_pct=12.1,
            max_drawdown_pct=6.5,
            annualized_volatility_pct=15.0,
            sharpe_ratio=0.67,
            excess_return_pct=round(metrics.total_return_pct - 5.0, 4),
            excess_annualized_return_pct=round(metrics.annualized_return_pct - 12.1, 4),
            is_price_index=True,
            return_basis_note="价格指数（不含分红）",
            information_ratio=1.45,
        ),
        BenchmarkComparison(
            board_code="000905.SH",
            name="中证500",
            start_date=trading_days[0],
            end_date=trading_days[-1],
            trading_days=len(trading_days),
            base_close=5500.0,
            end_close=5830.0,
            total_return_pct=6.0,
            annualized_return_pct=14.6,
            max_drawdown_pct=7.0,
            annualized_volatility_pct=17.2,
            sharpe_ratio=0.73,
            excess_return_pct=round(metrics.total_return_pct - 6.0, 4),
            excess_annualized_return_pct=round(metrics.annualized_return_pct - 14.6, 4),
            is_price_index=True,
        ),
        BenchmarkComparison(
            board_code="000852.SH",
            name="中证1000",
            start_date=trading_days[0],
            end_date=trading_days[-1],
            trading_days=len(trading_days),
            base_close=5800.0,
            end_close=6206.0,
            total_return_pct=7.0,
            annualized_return_pct=17.0,
            max_drawdown_pct=7.8,
            annualized_volatility_pct=19.0,
            sharpe_ratio=0.79,
            excess_return_pct=round(metrics.total_return_pct - 7.0, 4),
            excess_annualized_return_pct=round(metrics.annualized_return_pct - 17.0, 4),
            is_price_index=True,
        ),
        BenchmarkComparison(
            board_code="399006.SZ",
            name="创业板指",
            start_date=trading_days[0],
            end_date=trading_days[-1],
            trading_days=len(trading_days),
            base_close=2100.0,
            end_close=2205.0,
            total_return_pct=5.0,
            annualized_return_pct=12.1,
            max_drawdown_pct=9.2,
            annualized_volatility_pct=24.0,
            sharpe_ratio=0.42,
            excess_return_pct=round(metrics.total_return_pct - 5.0, 4),
            excess_annualized_return_pct=round(metrics.annualized_return_pct - 12.1, 4),
            is_price_index=True,
        ),
    ]

    return BacktestResult(
        backtest_id=backtest_id,
        mode="strategy_reuse",
        backend="python",
        strategy_id=strategy_id,
        strategy_version=strategy_version,
        start_date=trading_days[0],
        end_date=trading_days[-1],
        execution_price_mode="open",
        generated_at=generated_at or datetime(2026, 12, 8, 16, 30, 0, tzinfo=SHANGHAI),
        initial_cash_cents=initial_cash,
        fees={
            "commission_rate_bps": 1.0,
            "min_commission_cents": 500,
            "stamp_tax_sell_bps": 5.0,
            "slippage_bps": slippage_bps,
        },
        params={"max_positions": 5, "rebalance_every_n_days": 5},
        universe_count=1200,
        has_delisted_stocks=True,
        delisted_symbol_count=35,
        metrics=metrics,
        nav_series=nav_series,
        trades=trades,
        corporate_actions=[{"ex_date": trading_days[8], "symbol": "600519.SH", "cash_div": 2.5}],
        gaps=[Gap(code="NO_DATA", message="合成回测示例缺口", field="daily_bars")],
        coverage_warnings=["日线近似撮合口径：按次日开盘价撮合并施加双边滑点"],
        disclaimers=["历史回测不代表未来实盘收益，严禁直接用于自动下单。"],
        timing_sec={"total": 0.42},
        benchmarks=benchmarks,
        strategy_name=strategy_name,
        strategy_category=strategy_category,
    )


def _make_sample_multifactor_study_payload(
    *,
    study_id: str = "mfstudy_demo_alpha_20261208_120000",
    scheme_id: str = "demo_mf_v1",
    scheme_name: str = "公开合成多因子样例",
) -> dict:
    return {
        "study_id": study_id,
        "created_at": "2026-12-08T12:00:00+08:00",
        "scheme_id": scheme_id,
        "scheme_name": scheme_name,
        "stage": "A",
        "scoring_method": "rank",
        "frozen_primary_scheme_id": scheme_id,
        "frozen_primary_rebalance_days": 5,
        "verdict": "pass",
        "verdict_label": "合格候选",
        "verdict_summary": "合成测试样本外通过全部闸门。",
        "n_trials": 4,
        "required_abs_t_stat": 2.5,
        "adjusted_p_value": 0.01,
        "primary_spec": {
            "scheme_id": scheme_id,
            "name": scheme_name,
            "stage": "A",
            "scoring_method": "rank",
            "components": [
                {"factor_id": "ma20_bias", "direction": -1, "weight": 1.0, "role": "score"},
                {"factor_id": "ret_20d", "direction": -1, "weight": 1.0, "role": "score"},
            ],
        },
        "backtest_spec": {
            "top_n": 30,
            "buffer_size": 90,
            "max_per_industry": 6,
            "rebalance_every_n_days": 5,
            "execution_price_mode": "open",
        },
        "split": {
            "train": {"start": "2020-01-01", "end": "2022-12-31"},
            "valid": {"start": "2023-01-01", "end": "2023-12-31"},
            "test": {"start": "2024-01-01", "end": "2025-12-31"},
        },
        "ic_decay_by_split": {
            "test": {
                "points": [
                    {"horizon": 20, "rank_ic_mean": 0.045, "icir": 0.62, "rank_ic_t_stat": 3.4},
                ]
            }
        },
        "quantiles_5": {
            "test": {"20": {"directional_monotonicity": 0.9, "groups": []}}
        },
        "backtests": [
            {
                "window_name": "test",
                "slippage_mult": 1.0,
                "start_date": "2024-01-02",
                "end_date": "2025-12-31",
                "total_return_pct": 38.5,
                "annualized_return_pct": 17.8,
                "max_drawdown_pct": 11.2,
                "sharpe_ratio": 1.35,
                "calmar_ratio": 1.59,
                "max_underwater_days": 32,
                "benchmark_total_return_pct": 12.0,
                "benchmark_annualized_return_pct": 5.8,
                "excess_annualized_return_pct": 12.0,
                "information_ratio": 1.41,
                "excess_max_drawdown_pct": 4.8,
                "excess_calmar_ratio": 2.5,
                "bilateral_annualized_turnover_pct": 420.0,
                "nav_curve": [
                    {"d": "2024-01-02", "nav": 1.0, "bench": 1.0},
                    {"d": "2024-12-31", "nav": 1.18, "bench": 1.05},
                    {"d": "2025-12-31", "nav": 1.385, "bench": 1.12},
                ],
                "yearly_breakdown": [
                    {"year": "2024", "ret_pct": 18.0, "bench_ret_pct": 5.0, "excess_pct": 13.0, "max_dd_pct": 8.0},
                    {"year": "2025", "ret_pct": 17.3, "bench_ret_pct": 6.6, "excess_pct": 10.7, "max_dd_pct": 11.2},
                ],
                "monthly_breakdown": [
                    {"ym": "2024-01", "ret_pct": 2.1, "bench_ret_pct": 0.5, "excess_pct": 1.6},
                    {"ym": "2025-12", "ret_pct": 3.4, "bench_ret_pct": 1.1, "excess_pct": 2.3},
                ],
            },
            {
                "window_name": "test",
                "slippage_mult": 2.0,
                "start_date": "2024-01-02",
                "end_date": "2025-12-31",
                "total_return_pct": 31.2,
                "annualized_return_pct": 14.5,
                "max_drawdown_pct": 12.1,
                "sharpe_ratio": 1.12,
                "excess_annualized_return_pct": 8.7,
                "information_ratio": 1.08,
                "bilateral_annualized_turnover_pct": 420.0,
            },
            {
                "window_name": "full",
                "slippage_mult": 1.0,
                "start_date": "2020-01-02",
                "end_date": "2025-12-31",
                "total_return_pct": 145.0,
                "annualized_return_pct": 16.1,
                "max_drawdown_pct": 14.5,
                "sharpe_ratio": 1.28,
                "excess_annualized_return_pct": 11.4,
                "information_ratio": 1.33,
                "nav_curve": [
                    {"d": "2020-01-02", "nav": 1.0, "bench": 1.0},
                    {"d": "2023-12-31", "nav": 1.77, "bench": 1.15},
                    {"d": "2025-12-31", "nav": 2.45, "bench": 1.29},
                ],
                "yearly_breakdown": [
                    {"year": "2024", "ret_pct": 18.0, "bench_ret_pct": 5.0, "excess_pct": 13.0, "max_dd_pct": 8.0},
                    {"year": "2025", "ret_pct": 17.3, "bench_ret_pct": 6.6, "excess_pct": 10.7, "max_dd_pct": 11.2},
                ],
                "monthly_breakdown": [
                    {"ym": "2024-01", "ret_pct": 2.1, "bench_ret_pct": 0.5, "excess_pct": 1.6},
                    {"ym": "2025-12", "ret_pct": 3.4, "bench_ret_pct": 1.1, "excess_pct": 2.3},
                ],
            },
        ],
        "ablation_results": [],
        "rebalance_freq_results": [],
        "in_sample_grid": [],
        "gate_checks": [{"name": "oos_ic", "passed": True, "detail": "ok"}],
        "warnings": [],
    }


def _make_sample_factor_study_payload(
    *,
    study_id: str = "study_ma20_bias_20261208_110000",
    factor_id: str = "ma20_bias",
) -> dict:
    return {
        "study_id": study_id,
        "created_at": "2026-12-08T11:00:00+08:00",
        "factor_id": factor_id,
        "evaluated_col": f"{factor_id}_clean",
        "direction": -1,
        "verdict": "pass",
        "verdict_label": "合格留存",
        "verdict_summary": "合成单因子样例通过验证。",
        "n_trials": 1,
        "required_abs_t_stat": 2.0,
        "adjusted_p_value": 0.01,
        "split": {
            "train": {"start": "2020-01-01", "end": "2022-12-31"},
            "valid": {"start": "2023-01-01", "end": "2023-12-31"},
            "test": {"start": "2024-01-01", "end": "2025-12-31"},
        },
        "ic_decay_by_split": {
            "test": {
                "points": [
                    {"horizon": 20, "rank_ic_mean": -0.042, "icir": -0.58, "rank_ic_t_stat": -3.1},
                ]
            }
        },
        "quantiles_5": {"test": {"20": {"directional_monotonicity": 0.85, "groups": []}}},
        "backtests": [],
        "correlations": [],
        "gate_checks": [{"name": "oos_ic", "passed": True, "detail": "ok"}],
        "warnings": [],
    }


class UnifiedPortalArchitectureTests(unittest.TestCase):
    def test_report_layer_strict_unidirectional_imports_ast(self) -> None:
        """AST 硬校验 report/ 全量源码严格单向依赖，绝不导入 research/backtest/data/factors/strategies/entry/polars/sqlite3/urllib。"""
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
        report_dir = SOURCE_ROOT / "report"
        py_files = sorted(report_dir.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for py_path in py_files:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertNotIn(
                            top,
                            forbidden,
                            msg=f"{py_path.name} 违规 import {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    self.assertNotIn(
                        top,
                        forbidden,
                        msg=f"{py_path.name} 违规 from {node.module} import ...",
                    )

    def test_open_strategy_category_and_config_mapping(self) -> None:
        """验证开放式 META.category 校验与本地 config.toml [strategy_categories] 映射。"""
        self.assertIsNone(normalize_strategy_category(None))
        with self.assertRaises(ValueError):
            normalize_strategy_category("")
        self.assertEqual(normalize_strategy_category("MULTIFACTOR"), "multifactor")
        self.assertEqual(normalize_strategy_category("OTHER"), "other")
        self.assertEqual(normalize_strategy_category("timing_rotation"), "timing_rotation")
        self.assertEqual(normalize_strategy_category("板块轮动与择时"), "板块轮动与择时")

        with self.assertRaises(ValueError):
            normalize_strategy_category("bad/cat")
        with self.assertRaises(ValueError):
            normalize_strategy_category("bad\nline")
        with self.assertRaises(ValueError):
            normalize_strategy_category("x" * 65)

        def _noop(*_args, **_kwargs):
            return None

        meta_ok = {
            "id": "open_cat_strat",
            "name": "开放分类策略",
            "version": "1.0.0",
            "visibility": "public",
            "schedule": {"draft": "post_close", "confirm": "none"},
            "factors": (),
            "datasets": ("daily_bars",),
            "uses_ai_evidence": False,
            "params": {},
            "description": "ok",
            "category": "趋势进攻",
        }
        parsed_ok = validate_strategy(meta_ok, screen_post_close=_noop)
        self.assertEqual(parsed_ok.category, "趋势进攻")

        meta_no_cat = {k: v for k, v in meta_ok.items() if k != "category"}
        parsed_no_cat = validate_strategy(meta_no_cat, screen_post_close=_noop)
        self.assertIsNone(parsed_no_cat.category)

        meta_bad = {**meta_ok, "id": "bad_cat_strat", "category": "illegal/path"}
        with self.assertRaises(Exception):
            validate_strategy(meta_bad, screen_post_close=_noop)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_cat"
            init_workspace(root)
            cfg = root / "config.toml"
            cfg.write_text(
                cfg.read_text(encoding="utf-8")
                + '\n[strategy_categories]\n'
                + 'timing_rotation = "择时与趋势进攻"\n'
                + '[strategy_categories.event_short]\n'
                + 'label = "短线事件与形态"\n'
                + 'description = "竞价接力与涨停回调"\n',
                encoding="utf-8",
            )
            settings = load_settings(root)
            labels = settings.strategy_category_labels()
            self.assertEqual(labels["timing_rotation"][0], "择时与趋势进攻")
            self.assertEqual(labels["event_short"][0], "短线事件与形态")
            self.assertEqual(labels["event_short"][1], "竞价接力与涨停回调")


class BacktestReportAndHubTests(unittest.TestCase):
    def test_backtest_report_legacy_compat_sanitization_and_2x_stress_pairing(self) -> None:
        """测试策略历史回测 HTML 报告（含兼容无 category 旧 bt_*.json、2x 滑点自动配对、零泄漏、零外链）。"""
        secret_tok = "TS_SECRET_UNIFIED_99887766"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_bt_rep"
            init_workspace(root)
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
            settings = load_settings(root)

            # 1) 新版含 category 的 1x 与 2x 滑点回测
            bt_1x = _make_sample_backtest_result(
                backtest_id="bt_demo_momentum_liquid_1x",
                strategy_id="demo_momentum_liquid",
                strategy_name="20日动量与流动性筛选（公开示例）",
                strategy_category="趋势动量",
                slippage_bps=10.0,
                return_scale=1.0,
            )
            bt_2x = _make_sample_backtest_result(
                backtest_id="bt_demo_momentum_liquid_2x",
                strategy_id="demo_momentum_liquid",
                strategy_name="20日动量与流动性筛选（公开示例）",
                strategy_category="趋势动量",
                slippage_bps=20.0,
                return_scale=0.82,
            )
            save_backtest_result(settings, bt_1x)
            save_backtest_result(settings, bt_2x)

            # 2) 模拟历史存量老档案：缺失 strategy_category / strategy_name / benchmarks / sortino / calmar
            legacy_id = "bt_legacy_old_strat_20250101"
            legacy_payload = {
                "backtest_id": legacy_id,
                "mode": "panel_vectorized",
                "backend": "python",
                "strategy_id": "legacy_unregistered_strat",
                "strategy_version": None,
                "start_date": "2024-11-01",
                "end_date": "2025-02-28",
                "execution_price_mode": "open",
                "generated_at": "2025-03-01T10:00:00+08:00",
                "initial_cash_cents": 100_000_000,
                "fees": {"commission_rate_bps": 1.0, "slippage_bps": 10.0},
                "params": {"top_n": 10},
                "metrics": {
                    "trading_days": 40,
                    "total_return_pct": 6.5,
                    "annualized_return_pct": 18.2,
                    "max_drawdown_pct": 4.3,
                    "sharpe_ratio": 1.25,
                    "filled_orders_count": 12,
                    "rejected_orders_count": 1,
                    "buy_count": 6,
                    "sell_count": 6,
                },
                "nav_series": [
                    {"trading_day": "2024-11-01", "equity_cents": 100_000_000, "total_return_pct": 0.0, "positions_count": 2},
                    {"trading_day": "2024-12-31", "equity_cents": 103_000_000, "total_return_pct": 3.0, "positions_count": 2},
                    {"trading_day": "2025-02-28", "equity_cents": 106_500_000, "total_return_pct": 6.5, "positions_count": 2},
                ],
                "trades": [],
                "gaps": [],
                "coverage_warnings": [],
                "disclaimers": [],
            }
            (root / "data" / "backtests" / f"{legacy_id}.json").write_text(
                json.dumps(legacy_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # 批量零重算补导全部历史 bt_*.json 并刷新回测中心（3 份均导出详报，但 2x 伴生行自动折叠进 1x 主行）
            res = execute_backtest_report(settings, backfill_missing=True)
            self.assertEqual(res["mode"], "hub_only")
            self.assertEqual(res["backfilled_count"], 3)
            self.assertEqual(res["backtest_records_count"], 2)
            self.assertEqual(res["with_report_count"], 2)

            ctx = build_sanitize_context(settings, include_account_amounts=False)
            rep_1x_path = root / "data" / "backtests" / "reports" / "bt_demo_momentum_liquid_1x.html"
            rep_2x_path = root / "data" / "backtests" / "reports" / "bt_demo_momentum_liquid_2x.html"
            rep_leg_path = root / "data" / "backtests" / "reports" / f"{legacy_id}.html"
            hub_path = root / "data" / "backtests" / "index.html"
            self.assertTrue(rep_1x_path.is_file())
            self.assertTrue(rep_2x_path.is_file())
            self.assertTrue(rep_leg_path.is_file())
            self.assertTrue(hub_path.is_file())

            html_1x = rep_1x_path.read_text(encoding="utf-8")
            html_leg = rep_leg_path.read_text(encoding="utf-8")
            html_hub = hub_path.read_text(encoding="utf-8")

            for doc_name, doc_text in (("1x", html_1x), ("legacy", html_leg), ("hub", html_hub)):
                self.assertEqual(find_leaks(doc_text, ctx), [], msg=f"{doc_name} 存在脱敏泄漏")
                self.assertNotIn(secret_tok, doc_text)
                self.assertNotIn(str(root), doc_text)
                # 绝对金额（100_000_000 分 / 150000 元）必须被剥离
                self.assertNotIn("100000000", doc_text)
                self.assertNotIn("150000", doc_text)

            # 2x 伴生行不再独立占行，而是折叠为 1x 主行收益率单元格内的可点击压测链接
            self.assertNotIn('data-record-id="bt_demo_momentum_liquid_2x"', html_hub)
            self.assertIn('data-record-id="bt_demo_momentum_liquid_1x"', html_hub)
            self.assertIn('class="stress-link" href="reports/bt_demo_momentum_liquid_2x.html"', html_hub)
            self.assertIn("2×滑点(20bp):", html_hub)

            # 首屏卡片、SVG 曲线、逐年/月度矩阵、5 基准与 2x 滑点配对均存在，且严格遵循 1→6 章节顺序
            self.assertIn("<svg", html_1x)
            self.assertIn("中证1000全收益", html_1x)
            self.assertIn("沪深300", html_1x)
            self.assertIn("2024", html_1x)
            self.assertIn("2025", html_1x)
            self.assertIn("2×", html_1x)
            self.assertEqual(html_1x.count('data-sync-group="bt-nav-dd"'), 2)
            # 历史旧档案无 family_* / sortino / calmar 无报错回退 other 分类且不填零
            self.assertIn("其他 / 未分类", html_leg)
            self.assertIn("legacy_unregistered_strat", html_hub)
            self.assertIn("索提诺 — · 卡玛 —", html_hub)
            # 确认未在空白 reports/ 中凭空创建模拟盘看板（隔离约束）
            self.assertEqual(list((root / "reports").glob("*.html")), [])

    def test_backtest_report_strips_corporate_actions_prefixed_cents_and_notes(self) -> None:
        """回归测试：bt_*.json 含 corporate_actions（dividend_cash_cents / *_cost_basis_cents 等）时脱敏自检通过且零泄漏。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_bt_ca"
            init_workspace(root)
            settings = load_settings(root)

            bt = _make_sample_backtest_result(
                backtest_id="bt_with_corp_actions",
                strategy_id="demo_momentum_liquid",
                strategy_name="20日动量与流动性筛选（公开示例）",
                strategy_category="趋势动量",
            )
            bt.corporate_actions = [
                {
                    "symbol": "600519.SH",
                    "ex_date": "2024-11-18",
                    "old_shares": 1200,
                    "new_shares": 1440,
                    "bonus_shares": 240,
                    "allotment_shares": 0,
                    "dividend_cash_cents": 345_600,
                    "fractional_cash_cents": 1_234,
                    "allotment_cost_cents": 50_000,
                    "net_cash_delta_cents": 296_834,
                    "realized_pnl_delta_cents": 0,
                    "old_cost_basis_cents": 18_000_000,
                    "new_cost_basis_cents": 17_703_166,
                    "old_peak_price": 162.5,
                    "new_peak_price": 135.2,
                    "note": "现金不足全额配股：获配 2000 股，实际认购 1000 股（需 80000 分，可用 50000 分，差额 300 元）",
                },
                {
                    "event_type": "symbol_migration",
                    "old_symbol": "600837.SH",
                    "new_symbol": "601211.SH",
                    "symbol": "601211.SH",
                    "effective_date": "2025-01-10",
                    "shares": 1500,
                    "total_shares": 1500,
                    "sellable_shares": 1500,
                    "locked_today_shares": 0,
                    "cost_basis_cents": 12_345_600,
                    "fee_cents": 0,
                    "custom_cash_cents_v2": 99_999,
                    "custom_cost_basis_cents_after": 88_888,
                    "net_cash_delta_cents": 0,
                    "realized_pnl_delta_cents": 0,
                    "note": "600837.SH -> 601211.SH 1:1 换码迁仓",
                },
            ]
            save_backtest_result(settings, bt)

            # 复现 `report portal --overwrite-backtests` 路径，确保不会因 corporate_actions 金额键中断
            portal_res = execute_refresh_portal(
                settings,
                backfill_backtests=True,
                overwrite_backtests=True,
            )
            self.assertEqual(portal_res["backfilled_backtests_count"], 1)

            rep_path = root / "data" / "backtests" / "reports" / "bt_with_corp_actions.html"
            self.assertTrue(rep_path.is_file())
            html = rep_path.read_text(encoding="utf-8")

            ctx = build_sanitize_context(settings, include_account_amounts=False)
            self.assertEqual(find_leaks(html, ctx), [])

            for forbidden_token in (
                "cash_cents",
                "cost_basis_cents",
                "dividend_cash_cents",
                "fractional_cash_cents",
                "allotment_cost_cents",
                "old_cost_basis_cents",
                "new_cost_basis_cents",
                "fee_cents",
                "custom_cash_cents_v2",
                "custom_cost_basis_cents_after",
                "17703166",
                "12345600",
                "80000 分",
                "50000 分",
                "2000 股",
                "300 元",
            ):
                self.assertNotIn(forbidden_token, html, msg=f"脱敏失败，HTML 中残留 {forbidden_token!r}")

            # 非敏感除权元数据仍完整保留
            self.assertIn("2024-11-18", html)
            self.assertIn("135.2", html)
            self.assertIn("symbol_migration", html)

    def test_backtest_hub_category_tabs_and_multifactor_subpages_and_custom_subpage(self) -> None:
        """测试历史回测中心统一聚合 bt_* + mfstudy_*、同级开放分类分页、单因子仅挂在多因子下及自定义子页挂接。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_hub"
            init_workspace(root)
            cfg = root / "config.toml"
            cfg.write_text(
                cfg.read_text(encoding="utf-8")
                + '\n[strategy_categories]\n'
                + 'timing_rotation = "择时与趋势进攻"\n',
                encoding="utf-8",
            )
            settings = load_settings(root)

            # 保存 1 份单因子研究（绝不可出现在回测中心顶层总表或作为顶层策略分页）
            sf_payload = _make_sample_factor_study_payload()
            save_factor_study_record(settings, sf_payload)
            execute_research_factor_report(settings, study_id=sf_payload["study_id"])

            # 保存 1 份多因子合成研究（归入 multifactor）
            mf_payload = _make_sample_multifactor_study_payload()
            save_multifactor_study_record(settings, mf_payload)
            execute_research_multifactor_report(settings, study_id=mf_payload["study_id"])

            # 保存 1 份 timing_rotation 策略回测
            bt_tr = _make_sample_backtest_result(
                backtest_id="bt_timing_demo_01",
                strategy_id="timing_demo_strat",
                strategy_name="大盘择时轮动演示",
                strategy_category="timing_rotation",
            )
            save_backtest_result(settings, bt_tr)
            execute_backtest_report(settings, backtest_id=bt_tr.backtest_id)

            # 创建自定义附属研究子页并验证通用挂接能力
            custom_sub_file = root / "data" / "research" / "timing_notes.html"
            custom_sub_file.parent.mkdir(parents=True, exist_ok=True)
            custom_sub_file.write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")
            extra_sp = CategorySubpage(
                category="timing_rotation",
                key="timing_regime_notes",
                title="大盘择时状态字典",
                description="择时类策略专属附属研究子页示例。",
                rel_path_from_root="data/research/timing_notes.html",
                badge="附属研究子页",
            )
            hub_exp = export_backtest_hub(settings, extra_subpages=(extra_sp,))
            hub_html = hub_exp.html_path.read_text(encoding="utf-8")

            # 1) 总表同时包含 bt_* 与 mfstudy_*，但不包含单因子 study_id
            self.assertEqual(hub_exp.backtest_records_count, 1)
            self.assertEqual(hub_exp.multifactor_records_count, 1)
            self.assertEqual(hub_exp.total_records, 2)
            self.assertIn("bt_timing_demo_01", hub_html)
            self.assertIn("demo_mf_v1", hub_html)
            self.assertNotIn(sf_payload["study_id"], hub_html)

            # 2) 开放分类按 config.toml 显示中文标签，且 multifactor 与 timing_rotation 为平级标签
            self.assertIn("多因子策略", hub_html)
            self.assertIn("择时与趋势进攻", hub_html)
            self.assertIn('data-cat-tab="multifactor"', hub_html)
            self.assertIn('data-cat-tab="timing_rotation"', hub_html)

            # 3) 单因子体检索引与多因子独立总索引仅挂在 multifactor 子页区；自定义子页挂在 timing_rotation 子页区
            self.assertIn('data-subpage-panel="multifactor"', hub_html)
            self.assertIn("../research/reports/index.html", hub_html)
            self.assertIn("../research/multifactor_reports/index.html", hub_html)
            self.assertIn('data-subpage-panel="timing_rotation"', hub_html)
            self.assertIn("../research/timing_notes.html", hub_html)
            # 4) 未跑回测的内置示例策略空分类（趋势动量 / trend_momentum）自动隐藏，不渲染 0 条空标签
            self.assertNotIn("趋势动量", hub_html)
            self.assertNotIn('data-cat-tab="trend_momentum"', hub_html)

    def test_hub_excel_family_rowspan_extensions_metrics_benchmark_overlay_and_empty_tab_hiding(self) -> None:
        """端到端校验：策略 META 家族字段校验、config.toml [strategy_families] 归组、Excel 合并大格 rowspan、
        可折叠拓展区、核心指标列（修复天数/Sortino/Calmar）、默认仅展示 bt_* 开关及本地 parquet 基准虚线叠加。"""
        import re
        import polars as pl
        from strategies.registry import StrategyRegistryError, validate_strategy

        # 1) 验证策略 META 放行可选家族元数据并对非法类型报错
        good_meta = {
            "id": "demo_family_core",
            "name": "演示家族核心版",
            "version": "1.0.0",
            "visibility": "private",
            "description": "演示家族核心策略",
            "schedule": {"draft": "post_close", "confirm": "none"},
            "factors": [],
            "datasets": ["daily_bars"],
            "params": {"top_n": 15},
            "uses_ai_evidence": False,
            "category": "multifactor",
            "family_id": "demo_funnel",
            "family_name": "演示漏斗家族",
            "family_desc": "等权漏斗多因子选股母策略",
            "variant_label": "漏斗·15股进攻",
            "is_extension": False,
            "variant_order": 1,
        }
        spec_ok = validate_strategy(
            good_meta,
            screen_post_close=lambda ctx, params: [],
            expected_visibility="private",
            source_path=Path("/tmp/demo_family_core.py"),
            source_sha256="a" * 64,
        )
        self.assertEqual(spec_ok.family_id, "demo_funnel")
        self.assertEqual(spec_ok.variant_label, "漏斗·15股进攻")
        self.assertEqual(spec_ok.variant_order, 1)
        self.assertFalse(spec_ok.is_extension)

        bad_meta = dict(good_meta, is_extension="yes")
        with self.assertRaises(StrategyRegistryError):
            validate_strategy(
                bad_meta,
                screen_post_close=lambda ctx, params: [],
                expected_visibility="private",
                source_path=Path("/tmp/demo_bad.py"),
                source_sha256="b" * 64,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_excel_hub"
            init_workspace(root)
            cfg = root / "config.toml"
            cfg.write_text(
                cfg.read_text(encoding="utf-8")
                + '\n[strategy_families.demo_funnel]\n'
                + 'family_name = "演示漏斗家族"\n'
                + 'family_desc = "等权漏斗多因子核心母策略"\n'
                + 'category = "multifactor"\n'
                + '\n[strategy_families.demo_funnel.variants.strat_funnel_15]\n'
                + 'variant_label = "漏斗·15股进攻"\n'
                + 'variant_order = 1\n'
                + 'is_extension = false\n'
                + '\n[strategy_families.demo_funnel.variants.strat_funnel_timing40]\n'
                + 'variant_label = "漏斗·均线40%保底"\n'
                + 'variant_order = 2\n'
                + 'is_extension = false\n'
                + '\n[strategy_families.demo_funnel.variants.strat_funnel_ablation]\n'
                + 'variant_label = "漏斗·对照消融微调"\n'
                + 'variant_order = 10\n'
                + 'is_extension = true\n',
                encoding="utf-8",
            )
            settings = load_settings(root)

            from dataclasses import replace as dc_replace

            # 2) 构造同一家族下 2 个核心版本（其中一个是 timing_rotation 控仓变体，应被统一归入家族唯一主分类 multifactor）
            #    + 1 个 is_extension=True 拓展变体（且构造未修复回撤边界）+ 1 份 2x 伴生压测 + 1 份 mfstudy_*
            bt_core1_1x = _make_sample_backtest_result(
                backtest_id="bt_funnel_15_1x",
                strategy_id="strat_funnel_15",
                strategy_name="演示漏斗15股",
                strategy_category="multifactor",
                slippage_bps=10.0,
                return_scale=1.0,
            )
            bt_core1_1x.metrics = dc_replace(
                bt_core1_1x.metrics,
                max_drawdown_recovery_days=18,
                max_underwater_days=26,
                sortino_ratio=1.92,
                calmar_ratio=1.45,
            )

            bt_core1_2x = _make_sample_backtest_result(
                backtest_id="bt_funnel_15_2x",
                strategy_id="strat_funnel_15",
                strategy_name="演示漏斗15股",
                strategy_category="multifactor",
                slippage_bps=20.0,
                return_scale=0.85,
            )

            bt_core2 = _make_sample_backtest_result(
                backtest_id="bt_funnel_timing40_1x",
                strategy_id="strat_funnel_timing40",
                strategy_name="演示漏斗择时40%保底",
                strategy_category="timing_rotation",
                slippage_bps=10.0,
                return_scale=0.92,
            )
            bt_core2.metrics = dc_replace(
                bt_core2.metrics,
                max_drawdown_recovery_days=12,
                max_underwater_days=19,
                sortino_ratio=2.15,
                calmar_ratio=1.88,
            )

            bt_ext = _make_sample_backtest_result(
                backtest_id="bt_funnel_ablation_1x",
                strategy_id="strat_funnel_ablation",
                strategy_name="演示漏斗消融对照",
                strategy_category="multifactor",
                slippage_bps=10.0,
                return_scale=0.70,
            )
            # 构造期末真实尚未站上前高的净值尾段（最后 42 日水下未修复），与 metrics 口径严格一致
            peak_idx = max(0, len(bt_ext.nav_series) - 43)
            peak_eq = bt_ext.nav_series[peak_idx].equity_cents
            unrec_nav: list[BacktestNavPoint] = list(bt_ext.nav_series[: peak_idx + 1])
            for tail_i, pt in enumerate(bt_ext.nav_series[peak_idx + 1 :], start=1):
                drop_ratio = 0.08 if tail_i < 20 else 0.05
                new_eq = int(round(peak_eq * (1.0 - drop_ratio)))
                new_mv = int(round(new_eq * 0.7))
                unrec_nav.append(
                    dc_replace(
                        pt,
                        equity_cents=new_eq,
                        market_value_cents=new_mv,
                        cash_cents=new_eq - new_mv,
                        total_return_pct=round((new_eq / bt_ext.initial_cash_cents - 1.0) * 100.0, 4),
                    )
                )
            bt_ext.nav_series = unrec_nav
            bt_ext.metrics = dc_replace(
                bt_ext.metrics,
                max_drawdown_pct=8.0,
                max_drawdown_recovery_days=None,
                max_underwater_days=42,
                sortino_ratio=None,
                calmar_ratio=0.62,
            )

            for bt_item in (bt_core1_1x, bt_core1_2x, bt_core2, bt_ext):
                save_backtest_result(settings, bt_item)

            mf_payload = _make_sample_multifactor_study_payload()
            save_multifactor_study_record(settings, mf_payload)
            execute_research_multifactor_report(settings, study_id=mf_payload["study_id"])

            # 3) 写入本地 data/history/aux/board_index_bars/year=2024.parquet 与 year=2025.parquet，验证零重算基准虚线叠加
            bb_dir = root / "data" / "history" / "aux" / "board_index_bars"
            bb_dir.mkdir(parents=True, exist_ok=True)
            rows_2024: list[dict] = []
            rows_2025: list[dict] = []
            for idx, pt in enumerate(bt_core1_1x.nav_series):
                d = pt.trading_day
                target = rows_2024 if d.startswith("2024-") else rows_2025
                target.append({"board_code": "H00852.CSI", "trade_date": d, "close": 5000.0 + idx * 12.0})
                target.append({"board_code": "H00300.CSI", "trade_date": d, "close": 4000.0 + idx * 6.0})
            if rows_2024:
                pl.DataFrame(rows_2024).write_parquet(bb_dir / "year=2024.parquet")
            if rows_2025:
                pl.DataFrame(rows_2025).write_parquet(bb_dir / "year=2025.parquet")

            res = execute_backtest_report(settings, backfill_missing=True)
            # 4 份 bt_* 全部导出离线报告，其中 1 份 2x 伴生行被自动折叠 -> 主表 3 条 bt_* + 1 条 mfstudy_*
            self.assertEqual(res["backfilled_count"], 4)
            self.assertEqual(res["backtest_records_count"], 3)

            hub_html = (root / "data" / "backtests" / "index.html").read_text(encoding="utf-8")
            rep_core1_html = (root / "data" / "backtests" / "reports" / "bt_funnel_15_1x.html").read_text(encoding="utf-8")

            # A) Excel 合并大格 rowspan：demo_funnel 有 2 个核心行 + 1 个拓展折叠开关行 -> 初始 rowspan="3"，且家族名可点击直达家族专页
            self.assertIn('<tbody class="family-group" data-family="demo_funnel" data-category="multifactor"', hub_html)
            self.assertIn(
                '<td class="cell-family" rowspan="3"><div class="fam-name">'
                '<a class="fam-link" href="families/demo_funnel.html">演示漏斗家族</a></div>',
                hub_html,
            )
            self.assertIn(
                '<a class="fam-page-btn" href="families/demo_funnel.html">家族专页（对比全部变体）→</a>',
                hub_html,
            )
            self.assertIn('href="categories/multifactor.html">进入「多因子策略」独立总览页 →</a>', hub_html)
            self.assertIn('<td class="cell-category" rowspan="3"><span class="badge b-cat">多因子策略</span></td>', hub_html)
            # 确认同一家族内定时变体已统一归入 multifactor，不再拆出 timing_rotation 空标签或多余家族
            self.assertNotIn('data-cat-tab="timing_rotation"', hub_html)
            self.assertNotIn('data-cat-tab="trend_momentum"', hub_html)
            # 核心版本按 variant_order 排定顺序：漏斗·15股进攻 在 漏斗·均线40%保底 之前
            pos_v1 = hub_html.find("漏斗·15股进攻")
            pos_v2 = hub_html.find("漏斗·均线40%保底")
            self.assertGreater(pos_v1, 0)
            self.assertGreater(pos_v2, pos_v1)
            # 可折叠拓展区开关行 + 默认 hidden 的拓展行
            self.assertIn("▶ 展开微调与对照拓展（1 项）", hub_html)
            self.assertIn('class="ext-row" data-hub-row="1" data-record-id="bt_funnel_ablation_1x"', hub_html)
            self.assertIn('data-extension="1"', hub_html)

            # B) 核心 8 列内容：2x 折叠进 1x 收益率栏、已修复与未修复回撤、Sortino/Calmar（缺数显示 —）
            self.assertNotIn('data-record-id="bt_funnel_15_2x"', hub_html)
            self.assertIn('class="stress-link" href="reports/bt_funnel_15_2x.html"', hub_html)
            self.assertIn("修复 18 交易日 · 最长水下 26 日", hub_html)
            self.assertIn("截至期末未修复 · 最长水下 42 日", hub_html)
            self.assertIn("索提诺 +1.92 · 卡玛 +1.45", hub_html)
            self.assertIn("索提诺 — · 卡玛 +0.62", hub_html)
            self.assertIn("查看详报", hub_html)

            # C) 默认策略回测筛选开关（含多因子研究草案默认未勾选，但多因子草案及附属研究子页入口均完整保留）
            self.assertIn('id="hub-include-mf"', hub_html)
            self.assertNotIn('id="hub-include-mf" checked', hub_html)
            self.assertIn("含多因子研究草案", hub_html)
            self.assertIn("多因子合成研究方案", hub_html)
            self.assertIn('data-subpage-panel="multifactor"', hub_html)

            # D) 单策略详报图 2A 已从本地 board_index_bars/*.parquet 自动叠加 H00852.CSI 与 H00300.CSI 虚线并归一化为 1.000
            chart_jsons = [
                json.loads(m)
                for m in re.findall(r'<script type="application/json" class="chart-data">(.*?)</script>', rep_core1_html, re.S)
            ]
            self.assertEqual(len(chart_jsons), 2)
            self.assertEqual(len(chart_jsons[0]["series"]), 3)
            self.assertEqual(chart_jsons[0]["series"][1]["values"][0], 1.0)
            self.assertEqual(chart_jsons[0]["series"][2]["values"][0], 1.0)
            self.assertIn("H00852.CSI", rep_core1_html)
            self.assertIn("H00300.CSI", rep_core1_html)
            self.assertIn('data-category-slot="multifactor"', rep_core1_html)

            # E) 脱敏零泄漏与零外链验证
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            for txt in (hub_html, rep_core1_html):
                self.assertEqual(find_leaks(txt, ctx), [])
                self.assertNotIn("http://", txt)
                self.assertNotIn("https://", txt)

    def test_legacy_recovery_derivation_causal_attribution_and_aux_provider_cache(self) -> None:
        """端到端验证：旧档 null 修复天数准确反推、真实 aux Parquet 因果归因、config.toml 人工备注与进程内缓存复用。"""
        from unittest.mock import patch

        import polars as pl

        from backtest import list_backtest_results, save_backtest_result
        from entry.workspace import (
            _BACKTEST_AUX_CACHE,
            _BENCHMARK_BARS_CACHE,
            execute_backtest_report,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "private_attr_e2e"
            init_workspace(root)
            cfg = root / "config.toml"
            cfg.write_text(
                cfg.read_text(encoding="utf-8")
                + '\n[strategy_families.demo_attr_family]\n'
                + 'family_id = "demo_attr_family"\n'
                + 'family_name = "演示因果归因家族"\n'
                + 'category = "multifactor"\n'
                + 'pros = ["多季度震荡与成长行情均有稳定超额"]\n'
                + 'cons = "极端流动性踩踏期满仓回撤较大"\n'
                + 'regime_fit = "适配中小盘成长与结构性轮动"\n'
                + 'research_note = ["2026Q1 归因体检基线归档"]\n'
                + '\n[strategy_families.demo_attr_strat]\n'
                + 'family_id = "demo_attr_family"\n'
                + 'variant_label = "标准版"\n',
                encoding="utf-8",
            )
            settings = load_settings(root)
            from dataclasses import replace as dc_replace

            # 构造 1 年以上（覆盖 2024-01-02 ~ 2025-12-31，跨 2024.01 踩踏与 2025 科技成长浪）的净值：
            # 前 25 日冲高至 1.25 -> 随后深跌 36% 至 0.80（第 45 日见底）-> 第 95 日站上前高 1.26（修复 50 交易日）
            cur_d = date(2024, 1, 2)
            end_d = date(2025, 12, 31)
            tdays: list[str] = []
            while cur_d <= end_d:
                if cur_d.weekday() < 5:
                    tdays.append(cur_d.isoformat())
                cur_d += timedelta(days=1)

            initial_cash = 100_000_000
            nav_series: list[BacktestNavPoint] = []
            for i, d in enumerate(tdays):
                if i <= 25:
                    nav = 1.0 + (0.25 * i / 25.0)
                elif i <= 45:
                    nav = 1.25 - (0.45 * (i - 25) / 20.0)  # 谷底 0.80 -> 回撤 36.0%
                elif i <= 95:
                    nav = 0.80 + (0.45 * (i - 45) / 50.0)  # 第 95 日精确站回前高 1.25 -> 修复 50 交易日
                else:
                    nav = 1.25 + 0.002 * (i - 95)
                eq_c = int(round(initial_cash * nav))
                mv_c = int(round(eq_c * 0.92))
                nav_series.append(
                    BacktestNavPoint(
                        trading_day=d,
                        cash_cents=eq_c - mv_c,
                        market_value_cents=mv_c,
                        equity_cents=eq_c,
                        realized_pnl_cents=int((eq_c - initial_cash) * 0.5),
                        unrealized_pnl_cents=int((eq_c - initial_cash) * 0.5),
                        total_return_pct=round((nav - 1.0) * 100.0, 4),
                        positions_count=10,
                    )
                )
            expected_rec_date = tdays[95]

            trades = [
                # 回撤段亏损平仓（电子 + 医药生物）
                BacktestTradeRecord(
                    trading_day=tdays[30],
                    symbol="002475.SZ",
                    side="sell",
                    requested_shares=1000,
                    filled_shares=1000,
                    raw_price=30.0,
                    gross_cents=3_000_000,
                    slippage_cents=3_000,
                    commission_cents=500,
                    stamp_tax_cents=1_500,
                    net_cash_delta_cents=2_995_000,
                    realized_pnl_delta_cents=-1_200_000,
                ),
                BacktestTradeRecord(
                    trading_day=tdays[40],
                    symbol="600276.SH",
                    side="sell",
                    requested_shares=800,
                    filled_shares=800,
                    raw_price=40.0,
                    gross_cents=3_200_000,
                    slippage_cents=3_200,
                    commission_cents=500,
                    stamp_tax_cents=1_600,
                    net_cash_delta_cents=3_194_700,
                    realized_pnl_delta_cents=-600_000,
                ),
                # 主升浪盈利平仓（计算机妖股高集中 + 机械设备）
                BacktestTradeRecord(
                    trading_day=tdays[70],
                    symbol="300059.SZ",
                    side="sell",
                    requested_shares=2000,
                    filled_shares=2000,
                    raw_price=25.0,
                    gross_cents=5_000_000,
                    slippage_cents=5_000,
                    commission_cents=500,
                    stamp_tax_cents=2_500,
                    net_cash_delta_cents=4_992_000,
                    realized_pnl_delta_cents=4_500_000,
                ),
                BacktestTradeRecord(
                    trading_day=tdays[120],
                    symbol="600031.SH",
                    side="sell",
                    requested_shares=1500,
                    filled_shares=1500,
                    raw_price=18.0,
                    gross_cents=2_700_000,
                    slippage_cents=2_700,
                    commission_cents=500,
                    stamp_tax_cents=1_350,
                    net_cash_delta_cents=2_695_450,
                    realized_pnl_delta_cents=900_000,
                ),
                # Rust 核真实拒单码
                BacktestTradeRecord(
                    trading_day=tdays[35],
                    symbol="002475.SZ",
                    side="buy",
                    requested_shares=500,
                    filled_shares=0,
                    raw_price=0.0,
                    gross_cents=0,
                    slippage_cents=0,
                    commission_cents=0,
                    stamp_tax_cents=0,
                    net_cash_delta_cents=0,
                    realized_pnl_delta_cents=0,
                    reject_code="SUSPENDED_OR_NO_PRICE",
                    reject_reason="停牌或无有效行情",
                ),
                BacktestTradeRecord(
                    trading_day=tdays[36],
                    symbol="600276.SH",
                    side="buy",
                    requested_shares=500,
                    filled_shares=0,
                    raw_price=40.0,
                    gross_cents=0,
                    slippage_cents=0,
                    commission_cents=0,
                    stamp_tax_cents=0,
                    net_cash_delta_cents=0,
                    realized_pnl_delta_cents=0,
                    reject_code="INSUFFICIENT_CASH_LOCKED_BY_SELL",
                    reject_reason="卖出受阻锁定现金",
                ),
            ]

            metrics_obj = compute_backtest_metrics(initial_cash, nav_series, trades)
            # 模拟旧 bt_*.json：故意把 max_drawdown_recovery_days 落盘为 None
            metrics_legacy = dc_replace(metrics_obj, max_drawdown_recovery_days=None)
            bt_a = BacktestResult(
                backtest_id="bt_demo_attr_1x",
                strategy_id="demo_attr_strat",
                strategy_name="演示因果归因策略",
                strategy_version="1.0.0",
                strategy_category="multifactor",
                mode="buffered",
                backend="rust",
                execution_price_mode="open",
                start_date=tdays[0],
                end_date=tdays[-1],
                initial_cash_cents=initial_cash,
                fees={"commission_rate_bps": 1.0, "stamp_tax_sell_bps": 5.0, "slippage_bps": 10.0},
                params={"top_n": 15, "rebalance_every_n_days": 5, "max_industry_weight": 0.25},
                universe_count=3000,
                has_delisted_stocks=True,
                delisted_symbol_count=120,
                metrics=metrics_legacy,
                benchmarks=[
                    BenchmarkComparison(
                        board_code="H00852.CSI",
                        name="中证1000全收益",
                        start_date=tdays[0],
                        end_date=tdays[-1],
                        trading_days=len(tdays),
                        base_close=5000.0,
                        end_close=6200.0,
                        total_return_pct=24.0,
                        annualized_return_pct=11.5,
                        max_drawdown_pct=18.0,
                        annualized_volatility_pct=22.0,
                        sharpe_ratio=0.55,
                        excess_return_pct=60.0,
                        excess_annualized_return_pct=25.0,
                        information_ratio=1.35,
                        excess_max_drawdown_pct=12.0,
                    )
                ],
                nav_series=nav_series,
                trades=trades,
                corporate_actions=[],
                gaps=[],
                coverage_warnings=[],
                disclaimers=["历史回测仅供参考"],
                timing_sec={"total": 0.2},
                generated_at=datetime(2026, 2, 1, 10, 0, tzinfo=SHANGHAI),
            )
            bt_b = dc_replace(
                bt_a,
                backtest_id="bt_demo_attr_2x",
                fees={"commission_rate_bps": 1.0, "stamp_tax_sell_bps": 5.0, "slippage_bps": 20.0},
            )
            save_backtest_result(settings, bt_a)
            save_backtest_result(settings, bt_b)

            # 写入真实本地辅助表：sw_industry.parquet、stock_list_full.parquet、board_index_bars/*.parquet
            aux_dir = root / "data" / "history" / "aux"
            bb_dir = aux_dir / "board_index_bars"
            bb_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {"symbol": "002475.SZ", "name": "立讯示例", "industry": "电子", "list_date": "2010-09-15", "delist_date": None, "list_status": "L"},
                    {"symbol": "600276.SH", "name": "恒瑞示例", "industry": "医药生物", "list_date": "2000-10-18", "delist_date": None, "list_status": "L"},
                    {"symbol": "300059.SZ", "name": "东财示例", "industry": "非银金融", "list_date": "2010-03-19", "delist_date": None, "list_status": "L"},
                    {"symbol": "600031.SH", "name": "三一示例", "industry": "机械设备", "list_date": "2003-07-03", "delist_date": None, "list_status": "L"},
                ]
            ).write_parquet(aux_dir / "stock_list_full.parquet")
            pl.DataFrame(
                [
                    {"symbol": "002475.SZ", "industry_code": "801080.SI", "industry_name": "电子", "in_date": "2021-12-13", "out_date": None},
                    {"symbol": "600276.SH", "industry_code": "801150.SI", "industry_name": "医药生物", "in_date": "2021-12-13", "out_date": None},
                    {"symbol": "300059.SZ", "industry_code": "801750.SI", "industry_name": "计算机", "in_date": "2021-12-13", "out_date": None},
                    {"symbol": "600031.SH", "industry_code": "801890.SI", "industry_name": "机械设备", "in_date": "2021-12-13", "out_date": None},
                ]
            ).write_parquet(aux_dir / "sw_industry.parquet")

            # 基准序列含牛/熊/震荡季度变化
            b_rows_24: list[dict] = []
            b_rows_25: list[dict] = []
            b_close = 5000.0
            for idx, d in enumerate(tdays):
                if d <= "2024-03-31":
                    b_close *= 0.9975  # Q1 熊市 < -10%
                elif d <= "2024-06-30":
                    b_close *= 1.0003  # Q2 震荡
                elif d <= "2024-09-30":
                    b_close *= 1.0032  # Q3 牛市 > +10%
                else:
                    b_close *= 1.0009
                tgt = b_rows_24 if d.startswith("2024-") else b_rows_25
                tgt.append({"board_code": "H00852.CSI", "trade_date": d, "close": round(b_close, 4)})
                tgt.append({"board_code": "H00300.CSI", "trade_date": d, "close": round(b_close * 0.8, 4)})
            pl.DataFrame(b_rows_24).write_parquet(bb_dir / "year=2024.parquet")
            pl.DataFrame(b_rows_25).write_parquet(bb_dir / "year=2025.parquet")

            # 1) 验证 list_backtest_results 对旧档 null 修复天数准确推导为 50（绝非 None）
            listed = {r["backtest_id"]: r for r in list_backtest_results(settings)}
            self.assertEqual(listed["bt_demo_attr_1x"]["max_drawdown_recovery_days"], 50)

            # 2) 清空缓存后批量导出 2 份报告，监控 polars.scan_parquet 调用次数验证进程内缓存生效
            _BENCHMARK_BARS_CACHE.clear()
            _BACKTEST_AUX_CACHE.clear()
            orig_scan = pl.scan_parquet
            scan_calls: list[Any] = []

            def _counting_scan(*args: Any, **kwargs: Any) -> Any:
                scan_calls.append(args[0] if args else None)
                return orig_scan(*args, **kwargs)

            with patch.object(pl, "scan_parquet", side_effect=_counting_scan):
                res = execute_backtest_report(settings, backfill_missing=True, overwrite=True)

            self.assertEqual(res["backfilled_count"], 2)
            # 仅首次导出扫描 3 次（board_index_bars + stock_list_full + sw_industry），第 2 份 100% 命中缓存
            self.assertEqual(len(scan_calls), 3)

            rep_html = (root / "data" / "backtests" / "reports" / "bt_demo_attr_1x.html").read_text(encoding="utf-8")
            hub_html = (root / "data" / "backtests" / "index.html").read_text(encoding="utf-8")

            # A) 1x 详报与回测中心均准确显示修复 50 交易日与修复日期，不误报「截至期末未修复」
            self.assertIn(f"修复 50 交易日（{expected_rec_date}）", rep_html)
            self.assertNotIn("截至期末未修复", rep_html)
            self.assertIn("修复 50 交易日", hub_html)

            # B) 顶部诊断卡 + config.toml 人工研究备注 + 妖股集中度硬伤预警
            self.assertIn("一页看懂：策略机制、核心优点与真实硬伤", rep_html)
            self.assertIn("多季度震荡与成长行情均有稳定超额", rep_html)
            self.assertIn("极端流动性踩踏期满仓回撤较大", rep_html)
            self.assertIn("适配中小盘成长与结构性轮动", rep_html)
            self.assertIn("2026Q1 归因体检基线归档", rep_html)
            self.assertIn("盈利高度依赖少数牛股", rep_html)

            # C) 波段归因、经典历史窗口、三态、行业贡献榜与个股名称均真实落盘且中文化拒单码
            self.assertIn("2.2 为什么回撤：历史最狠 Top 3 回撤段归因拆解", rep_html)
            self.assertIn("2.3 为什么上涨：历史最猛 Top 3 主升浪归因拆解", rep_html)
            self.assertIn("2024.01 微盘流动性踩踏", rep_html)
            self.assertIn("2025 科技成长主升浪", rep_html)
            self.assertIn("3.3 牛 / 熊 / 震荡市场三态收益拆解", rep_html)
            self.assertIn("3.4 申万一级行业盈亏贡献榜", rep_html)
            self.assertIn("3.5 个股盈利集中度体检", rep_html)
            self.assertIn("立讯示例", rep_html)
            self.assertIn("东财示例", rep_html)
            self.assertIn("计算机", rep_html)
            self.assertIn("电子", rep_html)
            self.assertIn("停牌或缺少有效价格", rep_html)
            self.assertIn("卖出受阻导致可用资金锁定不足", rep_html)
            self.assertIn("目标持仓数量", rep_html)

            # D) 严格脱敏与零外链
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            self.assertEqual(find_leaks(rep_html, ctx), [])
            self.assertNotIn("realized_pnl_delta_cents", rep_html)
            self.assertNotIn("100000000", rep_html)
            self.assertNotIn("http://", rep_html)
            self.assertNotIn("https://", rep_html)


class FullSiteUnifiedPortalEndToEndTests(unittest.TestCase):
    def _build_full_workspace(self, root: Path, secret_tok: str) -> tuple[Settings, dict[str, str]]:
        init_workspace(root)
        (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
        cfg = root / "config.toml"
        cfg.write_text(
            cfg.read_text(encoding="utf-8")
            + '\n[strategy_categories]\n'
            + 'timing_rotation = "择时与趋势进攻"\n',
            encoding="utf-8",
        )
        settings = load_settings(root)
        fixed_now = datetime(2026, 12, 8, 16, 0, 0, tzinfo=SHANGHAI)

        # 1) 历史回测档案（与活跃模拟账户同策略 ID + 另一分类策略 + 多因子研究 + 单因子研究）
        bt_demo = _make_sample_backtest_result(
            backtest_id="bt_demo_momentum_liquid_20261208",
            strategy_id="demo_momentum_liquid",
            strategy_name="20日动量与流动性筛选（公开示例）",
            strategy_category="趋势动量",
            generated_at=fixed_now,
        )
        bt_timing = _make_sample_backtest_result(
            backtest_id="bt_timing_rotation_20261208",
            strategy_id="custom_timing_strategy",
            strategy_name="趋势择时进攻演示",
            strategy_category="timing_rotation",
            generated_at=fixed_now,
        )
        save_backtest_result(settings, bt_demo)
        save_backtest_result(settings, bt_timing)

        sf_payload = _make_sample_factor_study_payload()
        save_factor_study_record(settings, sf_payload)
        export_factor_report(settings, sf_payload, source_kind="study", now=fixed_now)

        mf_payload = _make_sample_multifactor_study_payload()
        save_multifactor_study_record(settings, mf_payload)
        export_multifactor_report(settings, mf_payload, now=fixed_now)

        # 2) 前向模拟账户 1（活跃：持仓 + 成交 + 拒单 + 多日净值 + 归档名单 + T+N 观察 + 单日研报）
        sid_active = "demo_momentum_liquid"
        sver_active = "1.0.0"
        init_account(
            settings,
            sid_active,
            sver_active,
            initial_cash_cents=10_000_000,
            fees=FeeConfig(1.0, 500, 5.0, 10.0),
            trading_day="2026-12-01",
            now=fixed_now,
        )
        plan_draft = PlanResult(
            strategy_id=sid_active,
            strategy_name="20日动量与流动性筛选（公开示例）",
            strategy_version=sver_active,
            strategy_sha256="a" * 64,
            stage="draft",
            as_of_date="2026-12-01",
            generated_at=datetime(2026, 12, 1, 16, 10, 0, tzinfo=SHANGHAI),
            universe_count=100,
            candidates=[
                CandidateItem(
                    symbol="600519.SH",
                    name="贵州茅台",
                    action="consider",
                    score=88.5,
                    target_weight_pct=25.0,
                    reference_price=150.0,
                    max_entry_price=155.0,
                    summary="动量与流动性达标",
                    checks=[CheckEvidence("ret_20d", "passed", 12.5, ">0", "%", "20日涨幅达标")],
                ),
                CandidateItem(
                    symbol="300750.SZ",
                    name="宁德时代",
                    action="consider",
                    score=81.0,
                    target_weight_pct=25.0,
                    reference_price=200.0,
                    max_entry_price=205.0,
                    summary="趋势达标",
                    checks=[CheckEvidence("ret_20d", "passed", 9.8, ">0", "%", "20日涨幅达标")],
                ),
            ],
            rejected_summary=[],
            data_sources={"daily_bars": "mock"},
            gaps=[],
            notes=["合成盘后初选"],
            params={"max_positions": 5},
        )
        arch_draft = archive_plan(settings, plan_draft, now=datetime(2026, 12, 1, 16, 15, 0, tzinfo=SHANGHAI))

        plan_confirm = PlanResult(
            strategy_id=sid_active,
            strategy_name="20日动量与流动性筛选（公开示例）",
            strategy_version=sver_active,
            strategy_sha256="a" * 64,
            stage="confirm",
            as_of_date="2026-12-02",
            generated_at=datetime(2026, 12, 2, 9, 26, 0, tzinfo=SHANGHAI),
            universe_count=2,
            candidates=[
                CandidateItem(
                    symbol="600519.SH",
                    name="贵州茅台",
                    action="consider",
                    score=88.5,
                    target_weight_pct=25.0,
                    reference_price=151.0,
                    max_entry_price=155.0,
                    summary="复核确认买入",
                    checks=[CheckEvidence("ret_20d", "passed", 12.5, ">0", "%", "20日涨幅达标")],
                ),
                CandidateItem(
                    symbol="300750.SZ",
                    name="宁德时代",
                    action="consider",
                    score=81.0,
                    target_weight_pct=25.0,
                    reference_price=220.0,
                    max_entry_price=205.0,
                    summary="超限价风控拦截演示",
                    checks=[CheckEvidence("ret_20d", "passed", 9.8, ">0", "%", "20日涨幅达标")],
                ),
            ],
            rejected_summary=[],
            data_sources={"realtime_quote": "mock"},
            gaps=[],
            notes=["合成交易前复核"],
            params={"max_positions": 5},
        )
        arch_confirm = archive_plan(
            settings,
            plan_confirm,
            source_run_id=arch_draft.run_id,
            now=datetime(2026, 12, 2, 9, 27, 0, tzinfo=SHANGHAI),
        )
        apply_sim_run(
            settings,
            sid_active,
            sver_active,
            run_id=arch_confirm.run_id,
            trading_day="2026-12-02",
            exit_intents=[],
            buy_intents=[
                BuyIntent(symbol="600519.SH", target_weight_pct=25.0, max_price=155.0, reason="复核买入"),
                BuyIntent(symbol="300750.SZ", target_weight_pct=25.0, max_price=205.0, reason="复核买入"),
            ],
            quotes_by_symbol={
                "600519.SH": MarketQuote(price=151.0, limit_up=165.0, limit_down=135.0, suspended=False),
                "300750.SZ": MarketQuote(price=220.0, limit_up=220.0, limit_down=180.0, suspended=False),
            },
            max_positions=5,
            now=datetime(2026, 12, 2, 9, 30, 0, tzinfo=SHANGHAI),
        )
        mark_to_market(
            settings,
            sid_active,
            sver_active,
            "2026-12-02",
            {"600519.SH": 153.0},
            now=datetime(2026, 12, 2, 16, 0, 0, tzinfo=SHANGHAI),
        )
        mark_to_market(
            settings,
            sid_active,
            sver_active,
            "2026-12-03",
            {"600519.SH": 156.5},
            now=datetime(2026, 12, 3, 16, 0, 0, tzinfo=SHANGHAI),
        )
        # 为原名单生成 T+1/T+3 观察复盘
        def _mock_obs_fetcher(dataset: str, _settings: Settings, **kwargs):
            now_t = fixed_now
            if dataset == "trade_calendar":
                return DataResult(
                    dataset=dataset,
                    source="mock",
                    endpoint="mock",
                    requested_at=now_t,
                    received_at=now_t,
                    records=[{"trade_date": f"2026-12-0{d}"} for d in range(1, 9)],
                )
            if dataset == "daily_bars":
                recs = []
                for d_idx, d_str in enumerate(("2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05")):
                    recs.append(
                        {"symbol": "600519.SH", "trade_date": d_str, "open": 150.0 + d_idx, "high": 152.0 + d_idx, "low": 149.0 + d_idx, "close": 151.0 + d_idx}
                    )
                    recs.append(
                        {"symbol": "300750.SZ", "trade_date": d_str, "open": 200.0 + d_idx, "high": 203.0 + d_idx, "low": 199.0 + d_idx, "close": 201.0 + d_idx}
                    )
                return DataResult(
                    dataset=dataset,
                    source="mock",
                    endpoint="mock",
                    requested_at=now_t,
                    received_at=now_t,
                    records=recs,
                )
            return DataResult(dataset=dataset, source="mock", endpoint="mock", requested_at=now_t, received_at=now_t)

        review_run_observations(
            settings,
            arch_draft.run_id,
            "2026-12-05",
            horizons=(1, 3, 5),
            fetcher=_mock_obs_fetcher,
            now=fixed_now,
        )
        export_report(settings, arch_draft.run_id, now=fixed_now)
        export_report(settings, arch_confirm.run_id, now=fixed_now)

        # 3) 前向模拟账户 2（长期空仓归档态：0 持仓 0 成交）
        sid_idle = "concept_first_to_second"
        sver_idle = "1.0.0"
        init_account(
            settings,
            sid_idle,
            sver_idle,
            initial_cash_cents=10_000_000,
            fees=FeeConfig(1.0, 500, 5.0, 10.0),
            trading_day="2026-12-01",
            now=fixed_now,
        )

        return settings, {
            "bt_demo": bt_demo.backtest_id,
            "bt_timing": bt_timing.backtest_id,
            "draft_run_id": arch_draft.run_id,
            "confirm_run_id": arch_confirm.run_id,
            "active_acc_id": account_id_for(sid_active, sver_active),
            "idle_acc_id": account_id_for(sid_idle, sver_idle),
        }

    def test_full_portal_rebuild_zero_broken_links_three_layer_paper_and_public_site_isolation(self) -> None:
        """端到端校验：全站双主入口重建、三层模拟盘双向钻取、零断链、零外链、零泄漏与公开静态站边界隔离。"""
        secret_tok = "TS_PORTAL_SECRET_66554433"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_portal"
            settings, ids = self._build_full_workspace(root, secret_tok)

            res = execute_refresh_portal(
                settings,
                backfill_backtests=True,
                refresh_research_indexes=True,
            )
            self.assertEqual(res["portal_rel_path"], "index.html")
            self.assertEqual(res["backtest_hub_rel_path"], "data/backtests/index.html")
            self.assertEqual(res["dashboard_rel_path"], "reports/dashboard.html")
            self.assertEqual(res["backfilled_backtests_count"], 2)
            self.assertEqual(res["backtest_records_count"], 2)
            self.assertEqual(res["multifactor_records_count"], 1)
            self.assertEqual(res["backtest_total_records"], 3)
            self.assertEqual(res["paper_accounts_count"], 2)
            self.assertEqual(res["paper_active_accounts_count"], 1)
            self.assertEqual(res["account_reports_count"], 2)

            # 1) 全站零断链 + 零外链 + 顶栏齐全校验
            crawled = _assert_all_site_links_valid(self, root)
            rel_set = {p.relative_to(root.resolve()).as_posix() for p in crawled}
            expected_pages = {
                "index.html",
                "data/backtests/index.html",
                f"data/backtests/reports/{ids['bt_demo']}.html",
                f"data/backtests/reports/{ids['bt_timing']}.html",
                "data/research/reports/index.html",
                "data/research/multifactor_reports/index.html",
                "reports/dashboard.html",
                f"reports/accounts/{ids['active_acc_id']}.html",
                f"reports/accounts/{ids['idle_acc_id']}.html",
                f"reports/{ids['draft_run_id']}.html",
                f"reports/{ids['confirm_run_id']}.html",
            }
            self.assertTrue(expected_pages.issubset(rel_set), msg=f"缺失预期页面: {expected_pages - rel_set}")

            # 2) 脱敏页面零泄漏检查（根入口、回测中心、回测报告、单因子/多因子索引）
            strict_ctx = build_sanitize_context(settings, include_account_amounts=False)
            for rel_p in (
                "index.html",
                "data/backtests/index.html",
                f"data/backtests/reports/{ids['bt_demo']}.html",
                "data/research/reports/index.html",
                "data/research/multifactor_reports/index.html",
            ):
                txt = (root / rel_p).read_text(encoding="utf-8")
                self.assertEqual(find_leaks(txt, strict_ctx), [], msg=f"{rel_p} 存在脱敏泄漏")
                self.assertNotIn(secret_tok, txt)
                self.assertNotIn(str(root), txt)

            # 3) 模拟盘第一层（dashboard.html）：活跃/全部/空仓切换、点击策略名钻取第二层、直达回测与最新操作单
            dash_html = (root / "reports" / "dashboard.html").read_text(encoding="utf-8")
            self.assertIn('data-acc-view="active"', dash_html)
            self.assertIn('data-acc-view="all"', dash_html)
            self.assertIn('data-acc-view="idle"', dash_html)
            self.assertIn('data-activity="active"', dash_html)
            self.assertIn('data-activity="idle"', dash_html)
            self.assertIn(f'href="accounts/{ids["active_acc_id"]}.html"', dash_html)
            self.assertIn(f'href="accounts/{ids["idle_acc_id"]}.html"', dash_html)
            self.assertIn(f'href="../data/backtests/reports/{ids["bt_demo"]}.html"', dash_html)
            self.assertIn(f'href="{ids["confirm_run_id"]}.html"', dash_html)

            # 4) 模拟盘第二层（accounts/<id>.html）：本机自查版标注、持仓、成交/拒单、观察复盘、历次操作单、历史回测双向跳转
            acc_html = (root / "reports" / "accounts" / f"{ids['active_acc_id']}.html").read_text(encoding="utf-8")
            self.assertIn("本机自查版 · 含绝对资金与持仓明细 · 严禁直接对外发布", acc_html)
            self.assertIn("600519.SH", acc_html)
            self.assertIn("300750.SZ", acc_html)
            self.assertIn("原名单 T+1 / T+3 / T+5 观察复盘汇总", acc_html)
            self.assertIn(f'href="../{ids["draft_run_id"]}.html"', acc_html)
            self.assertIn(f'href="../{ids["confirm_run_id"]}.html"', acc_html)
            self.assertIn(f'href="../../data/backtests/reports/{ids["bt_demo"]}.html"', acc_html)
            priv_ctx = build_sanitize_context(settings, include_account_amounts=True)
            self.assertEqual(find_leaks(acc_html, priv_ctx), [])

            # 策略回测报告反向链接到模拟盘第二层
            bt_demo_html = (root / "data" / "backtests" / "reports" / f"{ids['bt_demo']}.html").read_text(encoding="utf-8")
            self.assertIn(f'href="../../../reports/accounts/{ids["active_acc_id"]}.html"', bt_demo_html)

            # 5) 模拟盘第三层（单日研报）：共享顶栏 + 返回所属策略累计模拟报告与模拟盘总览
            day_html = (root / "reports" / f"{ids['confirm_run_id']}.html").read_text(encoding="utf-8")
            self.assertIn(f'href="accounts/{ids["active_acc_id"]}.html"', day_html)
            self.assertIn('href="dashboard.html"', day_html)

            # 6) 对外公开静态站边界严守：不混入任何本机导航或私人模拟页
            pub_dir = Path(tmp) / "public_site_out"
            execute_export_public_site(settings, site_dir=pub_dir)
            self.assertEqual(scan_site_directory_leaks(pub_dir, strict_ctx), [])
            for pub_html_p in pub_dir.rglob("*.html"):
                pub_txt = pub_html_p.read_text(encoding="utf-8")
                self.assertNotIn("data/backtests/index.html", pub_txt)
                self.assertNotIn("reports/accounts/", pub_txt)
                self.assertNotIn("本机自查版 · 含绝对资金", pub_txt)

    def test_cli_and_mcp_backtest_report_and_refresh_portal_zero_path_leaks(self) -> None:
        """测试 CLI (`backtest report`, `report portal`) 与 MCP (`quant_backtest_report`, `quant_refresh_portal`)。"""
        secret_tok = "TS_MCP_PORTAL_SECRET_112233"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_cli_mcp"
            settings, ids = self._build_full_workspace(root, secret_tok)

            # 1) CLI backtest report --backfill-missing --json
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main(["--root", str(root), "backtest", "report", "--backfill-missing", "--json"])
            self.assertEqual(rc1, 0)
            out1 = json.loads(buf1.getvalue())
            self.assertEqual(out1["mode"], "hub_only")
            self.assertEqual(out1["backfilled_count"], 2)

            # 2) CLI report portal --json
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--root", str(root), "report", "portal", "--json"])
            self.assertEqual(rc2, 0)
            out2 = json.loads(buf2.getvalue())
            self.assertEqual(out2["portal_rel_path"], "index.html")
            self.assertEqual(out2["account_reports_count"], 2)

            # 3) MCP quant_backtest_report & quant_refresh_portal（确认响应体绝对不含本机绝对路径与密钥）
            server = QuantMCPServer(settings=settings)
            resp_bt = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 101,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_backtest_report",
                        "arguments": {"strategy_id": "demo_momentum_liquid", "overwrite": True},
                    },
                }
            )
            assert resp_bt is not None
            self.assertFalse(resp_bt["result"]["isError"])
            bt_txt = resp_bt["result"]["content"][0]["text"]
            self.assertNotIn(str(root), bt_txt)
            self.assertNotIn(secret_tok, bt_txt)
            bt_json = json.loads(bt_txt)
            self.assertEqual(bt_json["backtest_id"], ids["bt_demo"])
            self.assertNotIn("html_path", bt_json)

            resp_portal = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 102,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_refresh_portal",
                        "arguments": {"backfill_backtests": True, "refresh_research_indexes": True},
                    },
                }
            )
            assert resp_portal is not None
            self.assertFalse(resp_portal["result"]["isError"])
            portal_txt = resp_portal["result"]["content"][0]["text"]
            self.assertNotIn(str(root), portal_txt)
            self.assertNotIn(secret_tok, portal_txt)
            portal_json = json.loads(portal_txt)
            self.assertEqual(portal_json["portal_rel_path"], "index.html")
            self.assertEqual(portal_json["backtest_hub_rel_path"], "data/backtests/index.html")
            self.assertEqual(portal_json["dashboard_rel_path"], "reports/dashboard.html")
            self.assertNotIn("portal_html_path", portal_json)
            self.assertNotIn("backtest_hub_html_path", portal_json)
            self.assertNotIn("dashboard_html_path", portal_json)

    def test_auto_refresh_linkage_on_quant_run_backtest_save_and_account_mark(self) -> None:
        """测试 quant_run_backtest(save=True) 与 execute_account_mark 自动增量刷新对应报告、中心索引与根入口。"""
        import polars as pl

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_auto_refresh"
            init_workspace(root)
            settings = load_settings(root)

            # 写入最小合成历史 Parquet（30 个交易日）供 quant_run_backtest(save=True) 运行
            days: list[date] = []
            cur = date(2025, 1, 2)
            while len(days) < 30:
                if cur.weekday() < 5:
                    days.append(cur)
                cur += timedelta(days=1)
            rows = []
            for idx, d in enumerate(days):
                px = 10.0 + idx * 0.15
                d_ms = int(datetime(d.year, d.month, d.day, tzinfo=SHANGHAI).timestamp() * 1000)
                rows.append(
                    {
                        "thscode": "600000.SH",
                        "date_ms": d_ms,
                        "open_price": px,
                        "high_price": px * 1.02,
                        "low_price": px * 0.99,
                        "close_price": px * 1.01,
                        "volume": 20_000_000.0,
                        "turnover": 250_000_000.0,
                    }
                )
            hist_root = root / "data" / "history"
            daily_dir = hist_root / "daily_k"
            daily_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(rows).sort(["thscode", "date_ms"]).write_parquet(daily_dir / "year=2025.parquet")
            pl.DataFrame(
                [],
                schema={
                    "thscode": pl.String,
                    "ex_date_ms": pl.Int64,
                    "dividend_per_share": pl.Float64,
                    "per_share_bonus": pl.Float64,
                    "allotment_ratio": pl.Float64,
                    "allotment_price": pl.Float64,
                },
            ).write_parquet(hist_root / "adjustment_events.parquet")

            # 1) MCP quant_run_backtest(save=True) 自动导出策略回测报告并刷新回测中心与根入口
            server = QuantMCPServer(settings=settings)
            resp = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 201,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_backtest",
                        "arguments": {
                            "mode": "strategy",
                            "strategy_id": "demo_momentum_liquid",
                            "start_date": days[22].isoformat(),
                            "end_date": days[-1].isoformat(),
                            "save": True,
                        },
                    },
                }
            )
            assert resp is not None
            self.assertFalse(resp["result"]["isError"], msg=resp["result"]["content"][0]["text"])
            raw_txt = resp["result"]["content"][0]["text"]
            self.assertNotIn(str(root), raw_txt)
            bt_out = json.loads(raw_txt)
            self.assertIn("report", bt_out)
            self.assertNotIn("html_path", bt_out["report"])
            rep_file = root / bt_out["report"]["report_rel_path"]
            self.assertTrue(rep_file.is_file())
            self.assertTrue((root / "data" / "backtests" / "index.html").is_file())
            self.assertTrue((root / "index.html").is_file())
            self.assertIn(bt_out["backtest_id"], (root / "data" / "backtests" / "index.html").read_text(encoding="utf-8"))

            # 2) 初始化模拟账户并执行 execute_account_mark -> 自动刷新单策略累计模拟报告、dashboard 与根入口
            execute_account_init(settings, "demo_momentum_liquid", trading_day="2025-02-10")
            def _mock_close_fetcher(dataset: str, _s: Settings, **kwargs):
                now_t = datetime(2025, 2, 11, 16, 0, 0, tzinfo=SHANGHAI)
                return DataResult(dataset=dataset, source="mock", endpoint="mock", requested_at=now_t, received_at=now_t, records=[])

            execute_account_mark(
                settings,
                "demo_momentum_liquid",
                "2025-02-11",
                fetcher=_mock_close_fetcher,
                now=datetime(2025, 2, 11, 16, 0, 0, tzinfo=SHANGHAI),
            )
            acc_file = root / "reports" / "accounts" / "demo_momentum_liquid__v1.0.0.html"
            self.assertTrue(acc_file.is_file())
            self.assertTrue((root / "reports" / "dashboard.html").is_file())
            self.assertIn(bt_out["backtest_id"], acc_file.read_text(encoding="utf-8"))
            _assert_all_site_links_valid(self, root)

    def test_strategy_meta_provider_decoupled_from_backtest_hub_provider(self) -> None:
        """验证 get_strategy_meta_from_provider 走独立只读策略元信息提供者，绝不触发全量回测扫描。"""
        from report.backtest_report import (
            export_backtest_hub,
            get_backtest_hub_provider,
            get_strategy_meta_from_provider,
            get_strategy_meta_provider,
            register_backtest_hub_provider,
            register_strategy_meta_provider,
        )

        orig_hub = get_backtest_hub_provider()
        orig_meta = get_strategy_meta_provider()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "priv_meta_decouple"
                init_workspace(root)
                settings = load_settings(root)

                hub_calls = 0
                meta_calls = 0

                def _spy_hub(_s: Settings):
                    nonlocal hub_calls
                    hub_calls += 1
                    return {
                        "backtests": [],
                        "multifactor_studies": [],
                        "strategy_meta": {"from_hub": {"id": "from_hub", "name": "来自回测中心"}},
                        "factor_index_stats": {},
                    }

                def _spy_meta(_s: Settings):
                    nonlocal meta_calls
                    meta_calls += 1
                    return {"demo_momentum_liquid": {"id": "demo_momentum_liquid", "name": "独立元数据策略"}}

                register_backtest_hub_provider(_spy_hub)
                register_strategy_meta_provider(_spy_meta)

                got = get_strategy_meta_from_provider(settings)
                self.assertEqual(meta_calls, 1)
                self.assertEqual(hub_calls, 0)
                self.assertEqual(got["demo_momentum_liquid"]["name"], "独立元数据策略")

                # export_backtest_hub 已显式传入 backtests 与 multifactor_studies 时，仅缺 strategy_meta 不应触发 hub provider
                export_backtest_hub(settings, backtests=[], multifactor_studies=[])
                self.assertEqual(hub_calls, 0)
                self.assertEqual(meta_calls, 2)

                # 向后兼容：若未注册独立 strategy_meta provider，则安全回退至 backtest_hub provider
                register_strategy_meta_provider(None)  # type: ignore[arg-type]
                got_fallback = get_strategy_meta_from_provider(settings)
                self.assertEqual(hub_calls, 1)
                self.assertEqual(got_fallback["from_hub"]["name"], "来自回测中心")
        finally:
            if orig_hub is not None:
                register_backtest_hub_provider(orig_hub)
            if orig_meta is not None:
                register_strategy_meta_provider(orig_meta)

    def test_refresh_paper_portal_single_pass_dedup_and_incremental_accounts(self) -> None:
        """验证 _refresh_paper_portal 单轮复用 hub_inputs/dashboard_data、增量只刷新变更账户与缺失自动补导。"""
        from unittest.mock import patch

        import entry.workspace as ws_mod
        import report.account_report as acc_mod
        import report.dashboard as dash_mod

        secret_tok = "TS_INCR_PORTAL_SECRET_9988"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_incr_portal"
            settings, _ids = self._build_full_workspace(root, secret_tok)
            now_dt = datetime(2026, 2, 10, 16, 0, tzinfo=SHANGHAI)

            # 先全量生成初始门户与全部两份账户报告
            execute_refresh_portal(settings, backfill_backtests=True, refresh_research_indexes=False, now=now_dt)
            acc_demo = root / "reports" / "accounts" / "demo_momentum_liquid__v1.0.0.html"
            acc_idle = root / "reports" / "accounts" / "concept_first_to_second__v1.0.0.html"
            self.assertTrue(acc_demo.is_file())
            self.assertTrue(acc_idle.is_file())

            # 1) 增量只刷新 demo_momentum_liquid：concept_first_to_second 不应被重绘，且 hub_inputs 与 dashboard_data 均仅算 1 次
            idle_sentinel = acc_idle.read_text(encoding="utf-8")
            with (
                patch.object(ws_mod, "_collect_backtest_hub_inputs", wraps=ws_mod._collect_backtest_hub_inputs) as spy_hub,
                patch.object(dash_mod, "build_dashboard_data", wraps=dash_mod.build_dashboard_data) as spy_dash,
                patch.object(acc_mod, "export_account_report", wraps=acc_mod.export_account_report) as spy_acc,
            ):
                ws_mod._refresh_paper_portal(
                    settings,
                    now=datetime(2026, 2, 11, 16, 0, tzinfo=SHANGHAI),
                    account_keys=[("demo_momentum_liquid", "1.0.0")],
                )
                self.assertEqual(spy_hub.call_count, 1)
                self.assertEqual(spy_dash.call_count, 1)
                self.assertEqual(spy_acc.call_count, 1)
                self.assertEqual(spy_acc.call_args.args[1], "demo_momentum_liquid")
            # 未变动策略的 HTML 内容保持完全未触碰
            self.assertEqual(acc_idle.read_text(encoding="utf-8"), idle_sentinel)

            # 2) 若另一账户的目标 HTML 缺失，即使只传单个 account_keys 也会自动补齐缺失页
            acc_idle.unlink()
            with patch.object(acc_mod, "export_account_report", wraps=acc_mod.export_account_report) as spy_acc2:
                ws_mod._refresh_paper_portal(
                    settings,
                    now=datetime(2026, 2, 12, 16, 0, tzinfo=SHANGHAI),
                    account_keys=[("demo_momentum_liquid", "1.0.0")],
                )
                rendered_sids = sorted(c.args[1] for c in spy_acc2.call_args_list)
                self.assertEqual(rendered_sids, ["concept_first_to_second", "demo_momentum_liquid"])
            self.assertTrue(acc_idle.is_file())

            # 3) 显式全量刷新（account_keys=None / execute_refresh_portal）：重绘全部账户且仅构建 1 次 dashboard
            with (
                patch.object(ws_mod, "_collect_backtest_hub_inputs", wraps=ws_mod._collect_backtest_hub_inputs) as spy_hub_full,
                patch.object(dash_mod, "build_dashboard_data", wraps=dash_mod.build_dashboard_data) as spy_dash_full,
                patch.object(acc_mod, "export_account_report", wraps=acc_mod.export_account_report) as spy_acc_full,
            ):
                execute_refresh_portal(
                    settings,
                    backfill_backtests=False,
                    refresh_research_indexes=False,
                    now=datetime(2026, 2, 13, 16, 0, tzinfo=SHANGHAI),
                )
                self.assertEqual(spy_hub_full.call_count, 1)
                self.assertEqual(spy_dash_full.call_count, 1)
                self.assertEqual(
                    sorted(c.args[1] for c in spy_acc_full.call_args_list),
                    ["concept_first_to_second", "demo_momentum_liquid"],
                )

            _assert_all_site_links_valid(self, root)

    def test_draft_single_refresh_and_refresh_portal_false_across_workspace_cli_mcp(self) -> None:
        """验证单次 execute_draft 仅刷新 1 次门户、refresh_portal=False 跳过刷新及 CLI/MCP 向后兼容。"""
        from unittest.mock import patch

        import entry.workspace as ws_mod

        secret_tok = "TS_DRAFT_REFRESH_SECRET_7766"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_draft_refresh"
            init_workspace(root)
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
            settings = load_settings(root)
            execute_account_init(settings, "demo_momentum_liquid", trading_day="2026-11-10")

            # 构造 30 个交易日合成行情供 demo_momentum_liquid 跑通 draft + confirm + mark
            days: list[date] = []
            cur = date(2026, 10, 12)
            while len(days) < 30:
                if cur.weekday() < 5:
                    days.append(cur)
                cur += timedelta(days=1)
            bars = [
                {
                    "symbol": "600000.SH",
                    "trade_date": d.isoformat(),
                    "open": 10.0 + i * 0.1,
                    "high": 10.3 + i * 0.1,
                    "low": 9.9 + i * 0.1,
                    "close": 10.2 + i * 0.1,
                    "prev_close": 10.1 + i * 0.1,
                    "volume": 20_000_000,
                    "amount": 250_000_000.0,
                    "adj_factor": 1.0,
                }
                for i, d in enumerate(days)
            ]
            draft_day = days[-2].isoformat()
            confirm_day = days[-1].isoformat()

            def _mock_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                now_t = datetime(2026, 11, 25, 15, 30, tzinfo=SHANGHAI)
                if dataset == "stock_list":
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="mock",
                        requested_at=now_t,
                        received_at=now_t,
                        records=[{"symbol": "600000.SH", "name": "浦发银行", "industry": "银行", "list_date": "1999-11-10"}],
                    )
                if dataset == "daily_bars":
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="mock",
                        requested_at=now_t,
                        received_at=now_t,
                        records=list(bars),
                    )
                if dataset == "realtime_quote":
                    return DataResult(
                        dataset=dataset,
                        source="mock",
                        endpoint="mock",
                        requested_at=now_t,
                        received_at=now_t,
                        records=[
                            {
                                "symbol": "600000.SH",
                                "name": "浦发银行",
                                "last": 13.0,
                                "prev_close": 12.9,
                                "open": 12.95,
                                "high": 13.1,
                                "low": 12.85,
                                "limit_up": 14.19,
                                "limit_down": 11.61,
                            }
                        ],
                    )
                return DataResult(dataset=dataset, source="mock", endpoint="mock", requested_at=now_t, received_at=now_t, records=[])

            # 1) execute_draft(mark_account=True, export_html=True) 仅刷新门户 1 次（修复原 2 次重复刷新），且传单策略 account_keys
            with (
                patch.object(ws_mod, "_refresh_paper_portal", wraps=ws_mod._refresh_paper_portal) as spy_refresh,
                patch("strategies.runner.fetch_market_context", return_value=None),
            ):
                d1 = execute_draft(
                    settings,
                    "demo_momentum_liquid",
                    draft_day,
                    mark_account=True,
                    export_html=True,
                    fetcher=_mock_fetcher,
                    now=datetime(2026, 11, 24, 16, 0, tzinfo=SHANGHAI),
                )
                self.assertEqual(spy_refresh.call_count, 1)
                self.assertEqual(spy_refresh.call_args.kwargs.get("account_keys"), [("demo_momentum_liquid", "1.0.0")])
            self.assertIn("account_mark", d1)
            self.assertFalse(d1["account_mark"].get("skipped"))
            self.assertIn("report", d1)

            # 2) execute_draft(refresh_portal=False) 跳过门户刷新，但照常归档、盯市与导出单期研报
            with (
                patch.object(ws_mod, "_refresh_paper_portal", wraps=ws_mod._refresh_paper_portal) as spy_refresh,
                patch("strategies.runner.fetch_market_context", return_value=None),
            ):
                d2 = execute_draft(
                    settings,
                    "demo_momentum_liquid",
                    draft_day,
                    mark_account=True,
                    export_html=True,
                    refresh_portal=False,
                    fetcher=_mock_fetcher,
                    now=datetime(2026, 11, 24, 16, 5, tzinfo=SHANGHAI),
                )
                self.assertEqual(spy_refresh.call_count, 0)
            self.assertTrue(Path(d2["report"]["html_path"]).is_file())

            # 3) execute_confirm(refresh_portal=False) 跳过门户刷新，但照常归档、模拟推进与导出单期研报
            with (
                patch.object(ws_mod, "_refresh_paper_portal", wraps=ws_mod._refresh_paper_portal) as spy_refresh,
                patch("strategies.runner.fetch_market_context", return_value=None),
            ):
                c1 = execute_confirm(
                    settings,
                    "demo_momentum_liquid",
                    confirm_day,
                    draft_run_id=d1["run_id"],
                    auto_sim=True,
                    export_html=True,
                    refresh_portal=False,
                    fetcher=_mock_fetcher,
                    now=datetime(2026, 11, 25, 9, 26, tzinfo=SHANGHAI),
                )
                self.assertEqual(spy_refresh.call_count, 0)
            self.assertIn("sim", c1)
            self.assertTrue(Path(c1["report"]["html_path"]).is_file())

            # 4) execute_confirm 默认 refresh_portal=True 刷新 1 次并透传单策略 account_keys
            with (
                patch.object(ws_mod, "_refresh_paper_portal", wraps=ws_mod._refresh_paper_portal) as spy_refresh,
                patch("strategies.runner.fetch_market_context", return_value=None),
            ):
                execute_confirm(
                    settings,
                    "demo_momentum_liquid",
                    confirm_day,
                    draft_run_id=d2["run_id"],
                    auto_sim=False,
                    export_html=True,
                    fetcher=_mock_fetcher,
                    now=datetime(2026, 11, 25, 9, 27, tzinfo=SHANGHAI),
                )
                self.assertEqual(spy_refresh.call_count, 1)
                self.assertEqual(spy_refresh.call_args.kwargs.get("account_keys"), [("demo_momentum_liquid", "1.0.0")])

            # 5) execute_account_mark(refresh_portal=False) 跳过门户刷新
            with patch.object(ws_mod, "_refresh_paper_portal", wraps=ws_mod._refresh_paper_portal) as spy_refresh:
                execute_account_mark(
                    settings,
                    "demo_momentum_liquid",
                    confirm_day,
                    refresh_portal=False,
                    fetcher=_mock_fetcher,
                    now=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                )
                self.assertEqual(spy_refresh.call_count, 0)

            # 6) CLI --no-refresh-portal（run draft / run confirm）与 MCP refresh_portal=false / 默认向后兼容
            with (
                patch.object(ws_mod, "_refresh_paper_portal", wraps=ws_mod._refresh_paper_portal) as spy_refresh,
                patch("entry.workspace.data_fetch", side_effect=_mock_fetcher),
                patch("strategies.runner.data_fetch", side_effect=_mock_fetcher),
                patch("strategies.runner.fetch_market_context", return_value=None),
            ):
                buf_cli = io.StringIO()
                with redirect_stdout(buf_cli):
                    rc_d = cli_main([
                        "--root", str(root), "run", "draft", "demo_momentum_liquid",
                        "--date", draft_day, "--export-report", "--no-refresh-portal", "--json",
                    ])
                self.assertEqual(rc_d, 0)
                cli_draft_id = json.loads(buf_cli.getvalue())["run_id"]

                buf_cli2 = io.StringIO()
                with redirect_stdout(buf_cli2):
                    rc_c = cli_main([
                        "--root", str(root), "run", "confirm", "demo_momentum_liquid",
                        "--date", confirm_day, "--draft-run-id", cli_draft_id,
                        "--auto-sim", "--export-report", "--no-refresh-portal", "--json",
                    ])
                self.assertEqual(rc_c, 0)
                self.assertEqual(spy_refresh.call_count, 0)

            server = QuantMCPServer(
                settings=settings,
                fetcher=_mock_fetcher,
                now_provider=lambda: datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
            )
            with (
                patch.object(ws_mod, "_refresh_paper_portal", wraps=ws_mod._refresh_paper_portal) as spy_refresh,
                patch("strategies.runner.fetch_market_context", return_value=None),
            ):
                r_d_no = server.handle_request({
                    "jsonrpc": "2.0",
                    "id": 301,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_draft",
                        "arguments": {
                            "strategy_id": "demo_momentum_liquid",
                            "as_of_date": draft_day,
                            "mark_account": True,
                            "export_report": True,
                            "refresh_portal": False,
                        },
                    },
                })
                assert r_d_no is not None and not r_d_no["result"]["isError"]
                raw_d = r_d_no["result"]["content"][0]["text"]
                self.assertNotIn(str(root), raw_d)
                self.assertNotIn(secret_tok, raw_d)
                mcp_draft_id = json.loads(raw_d)["run_id"]

                r_c_no = server.handle_request({
                    "jsonrpc": "2.0",
                    "id": 302,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_confirm",
                        "arguments": {
                            "strategy_id": "demo_momentum_liquid",
                            "as_of_date": confirm_day,
                            "draft_run_id": mcp_draft_id,
                            "auto_sim": True,
                            "export_report": True,
                            "refresh_portal": False,
                        },
                    },
                })
                assert r_c_no is not None and not r_c_no["result"]["isError"]
                raw_c = r_c_no["result"]["content"][0]["text"]
                self.assertNotIn(str(root), raw_c)
                self.assertNotIn(secret_tok, raw_c)
                self.assertEqual(spy_refresh.call_count, 0)

                # 默认省略 refresh_portal -> 向后兼容刷新 1 次
                r_d_def = server.handle_request({
                    "jsonrpc": "2.0",
                    "id": 303,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_draft",
                        "arguments": {
                            "strategy_id": "demo_momentum_liquid",
                            "as_of_date": draft_day,
                            "mark_account": True,
                            "export_report": True,
                        },
                    },
                })
                assert r_d_def is not None and not r_d_def["result"]["isError"]
                self.assertEqual(spy_refresh.call_count, 1)

    def test_four_tier_navigation_backfill_and_refresh_portal_zero_broken_links(self) -> None:
        from entry.mcp_server import QuantMCPServer
        from report.sanitize import build_sanitize_context, find_leaks

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            init_workspace(root)
            (root / "config.toml").write_text(
                (
                    "[account]\n"
                    "initial_cash_cents = 100_000_000\n"
                    "\n"
                    "[strategy_categories]\n"
                    'timing_rotation = "择时与轮动"\n'
                    "\n"
                    "[strategy_families.nav_fam]\n"
                    'family_name = "四级导览演示家族"\n'
                    'family_desc = "验证总入口到单份详报的完整四级闭环跳转"\n'
                    'category = "multifactor"\n'
                    'pool_scope = "沪深主板+双创，流通市值>=30亿"\n'
                    'capacity_tier = "持仓15只等权，参考容量1500万"\n'
                    'timing_risk_rule = "主版无择时，衍生版叠加EMA120"\n'
                    'cons = ["高波动微盘窗口期回撤较深"]\n'
                    'banned_scope = "禁止套用于ST及低流动性标的"\n'
                    'verdict_status = "主力推荐"\n'
                    "\n"
                    "[strategy_families.nav_fam.variants.nav_core]\n"
                    'variant_label = "主版本"\n'
                    "variant_order = 10\n"
                    "\n"
                    "[strategy_families.nav_fam.variants.nav_timing]\n"
                    'variant_label = "均线控仓对照"\n'
                    "is_extension = true\n"
                    "variant_order = 20\n"
                ),
                encoding="utf-8",
            )
            secret_tok = "tok_four_tier_nav_999"
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
            settings = load_settings(root)

            bt_dir = root / "data" / "backtests"
            bt_dir.mkdir(parents=True, exist_ok=True)
            nav_days = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"]

            def _write_bt(bid: str, sid: str, name: str, cat: str, params: dict, slope: float) -> None:
                payload = {
                    "backtest_id": bid,
                    "strategy_id": sid,
                    "strategy_name": name,
                    "strategy_version": "1.0.0",
                    "strategy_category": cat,
                    "mode": "strategy_reuse",
                    "backend": "python",
                    "execution_price_mode": "open",
                    "start_date": nav_days[0],
                    "end_date": nav_days[-1],
                    "trading_days": len(nav_days),
                    "initial_cash_cents": 100_000_000,
                    "fees": {"slippage_bps": 10.0},
                    "params": params,
                    "metrics": {
                        "total_return_pct": round(slope * 400.0, 2),
                        "annualized_return_pct": round(slope * 2400.0, 2),
                        "max_drawdown_pct": 8.5,
                        "max_drawdown_recovery_days": 3,
                        "max_underwater_days": 3,
                        "sharpe_ratio": 1.35,
                        "bilateral_annualized_turnover_pct": 520.0,
                    },
                    "benchmarks": [
                        {
                            "board_code": "H00852.CSI",
                            "name": "中证1000全收益",
                            "excess_annualized_return_pct": 12.0,
                            "information_ratio": 1.1,
                            "is_price_index": False,
                        }
                    ],
                    "nav_series": [
                        {
                            "trading_day": d,
                            "equity_cents": int(round(100_000_000 * (1.0 + slope * i))),
                            "total_return_pct": round(slope * i * 100.0, 4),
                        }
                        for i, d in enumerate(nav_days)
                    ],
                    "generated_at": "2026-02-01T15:00:00+08:00",
                }
                (bt_dir / f"{bid}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            # nav_timing 故意设不同原生分类 timing_rotation，验证家族统一归入 multifactor 后单份详报无断链
            _write_bt("bt_nav_core", "nav_core", "主版本策略", "multifactor", {"max_positions": 15}, 0.012)
            _write_bt(
                "bt_nav_timing",
                "nav_timing",
                "均线控仓变体",
                "timing_rotation",
                {"max_positions": 15, "use_ema_timing": True, "ema_window": 120},
                0.008,
            )
            _write_bt(
                "bt_nav_solo",
                "nav_solo",
                "独立轮动策略",
                "timing_rotation",
                {"max_positions": 6, "benchmark_index": "000300.SH"},
                0.010,
            )

            server = QuantMCPServer(settings=settings, now_provider=lambda: datetime(2026, 2, 2, 16, 0, tzinfo=SHANGHAI))

            # 1) quant_backtest_report(backfill_missing=True, overwrite=True) 不重跑回测一键重绘全部单报告+家族+大分类+总入口
            r_bt = server.handle_request({
                "jsonrpc": "2.0",
                "id": 401,
                "method": "tools/call",
                "params": {
                    "name": "quant_backtest_report",
                    "arguments": {"backfill_missing": True, "overwrite": True},
                },
            })
            assert r_bt is not None and not r_bt["result"]["isError"]
            raw_bt_txt = r_bt["result"]["content"][0]["text"]
            self.assertNotIn(str(root), raw_bt_txt)
            self.assertNotIn(secret_tok, raw_bt_txt)
            bt_payload = json.loads(raw_bt_txt)
            self.assertEqual(bt_payload["backfilled_count"], 3)
            self.assertEqual(bt_payload["family_pages_count"], 2)
            self.assertEqual(bt_payload["category_pages_count"], 2)

            # 2) quant_refresh_portal 一键全站重刷（含单因子/多因子子索引、模拟盘看板、大分类、家族专页、根入口）
            r_ref = server.handle_request({
                "jsonrpc": "2.0",
                "id": 402,
                "method": "tools/call",
                "params": {
                    "name": "quant_refresh_portal",
                    "arguments": {
                        "backfill_backtests": True,
                        "overwrite_backtests": True,
                        "refresh_research_indexes": True,
                    },
                },
            })
            assert r_ref is not None and not r_ref["result"]["isError"]
            raw_ref_txt = r_ref["result"]["content"][0]["text"]
            self.assertNotIn(str(root), raw_ref_txt)
            self.assertNotIn(secret_tok, raw_ref_txt)
            ref_payload = json.loads(raw_ref_txt)
            self.assertEqual(ref_payload["family_pages_count"], 2)
            self.assertEqual(ref_payload["category_pages_count"], 2)

            # 3) 验证四级入口全部直连且全站零断链、零外链、零泄漏
            root_html = (root / "index.html").read_text(encoding="utf-8")
            self.assertIn('href="data/backtests/categories/multifactor.html"', root_html)
            self.assertIn('href="data/backtests/categories/timing_rotation.html"', root_html)
            self.assertIn('href="data/backtests/families/nav_fam.html"', root_html)
            self.assertIn("策略家族专页直达", root_html)

            rep_timing_html = (root / "data" / "backtests" / "reports" / "bt_nav_timing.html").read_text(encoding="utf-8")
            self.assertIn('href="../families/nav_fam.html"', rep_timing_html)
            self.assertIn("← 返回所属家族对比页", rep_timing_html)
            self.assertIn('href="../categories/multifactor.html"', rep_timing_html)
            self.assertIn('data-spec-card="unified"', rep_timing_html)

            fam_html = (root / "data" / "backtests" / "families" / "nav_fam.html").read_text(encoding="utf-8")
            self.assertIn('id="sec-family-overlay"', fam_html)
            self.assertIn("主版本", fam_html)
            self.assertIn("均线控仓对照", fam_html)

            crawled = _assert_all_site_links_valid(self, root)
            crawled_rel = {p.relative_to(root).as_posix() for p in crawled}
            self.assertIn("data/backtests/categories/multifactor.html", crawled_rel)
            self.assertIn("data/backtests/categories/timing_rotation.html", crawled_rel)
            self.assertIn("data/backtests/families/nav_fam.html", crawled_rel)
            self.assertIn("data/backtests/families/nav_solo.html", crawled_rel)

            ctx = build_sanitize_context(settings, include_account_amounts=False)
            for rel_check in (
                "index.html",
                "data/backtests/index.html",
                "data/backtests/categories/multifactor.html",
                "data/backtests/categories/timing_rotation.html",
                "data/backtests/families/nav_fam.html",
                "data/backtests/families/nav_solo.html",
                "data/backtests/reports/bt_nav_core.html",
                "data/backtests/reports/bt_nav_timing.html",
            ):
                txt = (root / rel_check).read_text(encoding="utf-8")
                self.assertEqual(find_leaks(txt, ctx), [], f"发现脱敏泄漏: {rel_check}")

    def test_custom_nested_paths_and_by_date_readable_full_site_zero_broken_links(self) -> None:
        """端到端校验：config.toml [paths] 多层自定义子目录 + [report] by_date/readable/hide_technical_ids 下，
        init_workspace、单日研报、账户报告、看板、回测/研究全链路零断链且公开站导出结构保持不变。"""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "priv_nested_custom"
            root.mkdir(parents=True, exist_ok=True)
            secret_tok = "tok_nested_portal_secret_889900"
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
            (root / "config.toml").write_text(
                (
                    "[paths]\n"
                    'factors = "自定义/factors"\n'
                    'strategies = "自定义/strategies"\n'
                    'data = "_system/data"\n'
                    'runs = "_system/runs"\n'
                    'accounts = "_system/accounts"\n'
                    'reports = "每日报告/总览"\n'
                    "\n"
                    "[report]\n"
                    'daily_layout = "by_date"\n'
                    'daily_subdir = "每日研报"\n'
                    'accounts_subdir = "账户档案"\n'
                    'filename_style = "readable"\n'
                    "hide_technical_ids = true\n"
                ),
                encoding="utf-8",
            )

            # 1) init_workspace 必须尊重已有 [paths]，不创建硬编码默认目录
            init_workspace(root)
            settings = load_settings(root)
            for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
                self.assertTrue(settings.path(sub).is_dir(), msg=f"自定义子目录未创建: {sub}")
            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "reports").exists())
            self.assertFalse((root / "accounts").exists())

            # 2) 写入单因子研究 + 多因子研究 + 策略回测（均落入 _system/data/...）
            sf_payload = _make_sample_factor_study_payload()
            save_factor_study_record(settings, sf_payload)
            sf_exp = execute_research_factor_report(settings, study_id=sf_payload["study_id"])
            self.assertTrue(sf_exp["report_rel_path"].startswith("_system/data/research/reports/"))

            mf_payload = _make_sample_multifactor_study_payload()
            save_multifactor_study_record(settings, mf_payload)
            mf_exp = execute_research_multifactor_report(settings, study_id=mf_payload["study_id"])
            self.assertTrue(mf_exp["report_rel_path"].startswith("_system/data/research/multifactor_reports/"))

            sid = "demo_nested_strat"
            sname = "演示嵌套策略"
            bt_res = _make_sample_backtest_result(
                backtest_id="bt_nested_demo_01",
                strategy_id=sid,
                strategy_name=sname,
                strategy_category="multifactor",
                strategy_version="1.0.0",
            )
            save_backtest_result(settings, bt_res)

            # 3) 写入模拟账户 + 盘后初选 + 尾盘复核 + 盯市 + 复盘 + 单日研报导出
            init_account(settings, sid, "1.0.0", trading_day="2026-11-26")
            draft_plan = PlanResult(
                strategy_id=sid,
                strategy_name=sname,
                strategy_version="1.0.0",
                strategy_sha256="a" * 64,
                stage="draft",
                as_of_date="2026-11-26",
                generated_at=datetime(2026, 11, 26, 15, 15, tzinfo=SHANGHAI),
                universe_count=10,
                candidates=[
                    CandidateItem(
                        symbol="000001.SZ",
                        name="平安银行",
                        score=90.0,
                        action="consider",
                        reference_price=12.0,
                        max_entry_price=12.3,
                        target_weight_pct=20.0,
                        entry_condition="低于最高价入场",
                        summary="演示候选",
                        checks=[],
                    )
                ],
                rejected_summary=[],
                params={"top_n": 5},
                data_sources={"daily_bars": "local_history"},
            )
            confirm_plan = PlanResult(
                strategy_id=sid,
                strategy_name=sname,
                strategy_version="1.0.0",
                strategy_sha256="a" * 64,
                stage="confirm",
                as_of_date="2026-11-27",
                generated_at=datetime(2026, 11, 27, 14, 50, tzinfo=SHANGHAI),
                universe_count=10,
                candidates=[
                    CandidateItem(
                        symbol="000001.SZ",
                        name="平安银行",
                        score=91.0,
                        action="consider",
                        reference_price=12.1,
                        max_entry_price=12.4,
                        target_weight_pct=20.0,
                        entry_condition="尾盘不追高",
                        summary="尾盘确认通过",
                        checks=[],
                    )
                ],
                rejected_summary=[],
                params={"top_n": 5},
                data_sources={"realtime_quote": "tencent"},
            )
            run_draft = archive_plan(settings, draft_plan)
            run_confirm = archive_plan(settings, confirm_plan, source_run_id=run_draft.run_id)
            apply_sim_run(
                settings,
                sid,
                "1.0.0",
                run_id=run_confirm.run_id,
                trading_day="2026-11-27",
                exit_intents=[],
                buy_intents=[
                    BuyIntent(
                        symbol="000001.SZ",
                        target_weight_pct=20.0,
                        max_price=12.4,
                        reason="尾盘复核买入",
                    )
                ],
                quotes_by_symbol={
                    "000001.SZ": MarketQuote(price=12.1, limit_up=13.31, limit_down=10.89, suspended=False),
                },
                max_positions=5,
                now=datetime(2026, 11, 27, 14, 52, tzinfo=SHANGHAI),
            )
            mark_to_market(
                settings,
                sid,
                "1.0.0",
                "2026-11-27",
                {"000001.SZ": 12.25},
                now=datetime(2026, 11, 27, 15, 5, tzinfo=SHANGHAI),
            )
            exp_draft = export_report(settings, run_draft.run_id)
            exp_confirm = export_report(settings, run_confirm.run_id, confirm_window="pre_close_1450")

            # 4) 一键刷新全站门户（含回测单报告、大分类、家族专页、看板、账户报告、研究总索引、根入口）
            portal_res = execute_refresh_portal(
                settings,
                backfill_backtests=True,
                overwrite_backtests=True,
                refresh_research_indexes=True,
            )
            self.assertEqual(portal_res["backtest_hub_rel_path"], "_system/data/backtests/index.html")
            self.assertEqual(portal_res["dashboard_rel_path"], "每日报告/总览/dashboard.html")
            self.assertIn("每日报告/总览/账户档案/演示嵌套策略.html", portal_res["account_report_rel_paths"])

            # 验证单日研报与账户报告实际落盘路径
            self.assertEqual(
                exp_draft.html_path,
                root / "每日报告" / "总览" / "每日研报" / "2026-11-26" / "盘后初选_演示嵌套策略.html",
            )
            self.assertEqual(
                exp_confirm.html_path,
                root / "每日报告" / "总览" / "每日研报" / "2026-11-27" / "尾盘复核_演示嵌套策略.html",
            )
            acc_file = root / "每日报告" / "总览" / "账户档案" / "演示嵌套策略.html"
            self.assertTrue(acc_file.is_file())

            # 验证回测单报告通过账户索引反查到真实中文可读路径（而非硬编码 reports/accounts/sid__v1.0.0.html）
            bt_rep_html = (root / "_system" / "data" / "backtests" / "reports" / "bt_nested_demo_01.html").read_text(
                encoding="utf-8"
            )
            self.assertIn("演示嵌套策略.html", bt_rep_html)
            self.assertNotIn("reports/accounts/demo_nested_strat__v1.0.0.html", bt_rep_html)

            # 5) 递归全站链接审计：零断链、零外链、零绝对路径、全站所有页面含共享顶栏
            crawled = _assert_all_site_links_valid(self, root)
            crawled_rel = {p.relative_to(root).as_posix() for p in crawled}
            for expected_rel in (
                "index.html",
                "_system/data/backtests/index.html",
                "_system/data/backtests/reports/bt_nested_demo_01.html",
                "_system/data/research/reports/index.html",
                "_system/data/research/multifactor_reports/index.html",
                "每日报告/总览/dashboard.html",
                "每日报告/总览/账户档案/演示嵌套策略.html",
                "每日报告/总览/每日研报/2026-11-26/盘后初选_演示嵌套策略.html",
                "每日报告/总览/每日研报/2026-11-27/尾盘复核_演示嵌套策略.html",
            ):
                self.assertIn(expected_rel, crawled_rel, msg=f"全站未找到预期页面: {expected_rel}")

            # 6) 脱敏零泄漏校验（根入口、回测体系、研究体系、单日脱敏研报、对话摘要）
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            for rel_san in (
                "index.html",
                "_system/data/backtests/index.html",
                "_system/data/backtests/reports/bt_nested_demo_01.html",
                "_system/data/research/reports/index.html",
                "_system/data/research/multifactor_reports/index.html",
                "每日报告/总览/每日研报/2026-11-26/盘后初选_演示嵌套策略.html",
                "每日报告/总览/每日研报/2026-11-27/尾盘复核_演示嵌套策略.html",
            ):
                txt = (root / rel_san).read_text(encoding="utf-8")
                self.assertEqual(find_leaks(txt, ctx), [], msg=f"页面存在脱敏泄漏: {rel_san}")
            self.assertEqual(find_leaks(exp_draft.chat_summary, ctx), [])
            self.assertEqual(find_leaks(exp_confirm.chat_summary, ctx), [])

            # 7) 独立公开静态站导出结构保持原样不变（不混入私人 [paths]/[report] 路径）
            pub_out = base / "public_site_out"
            pub_res = execute_export_public_site(
                settings,
                site_dir=pub_out,
                include_private_ids=(sid,),
                commit=False,
            )
            self.assertTrue((pub_out / "index.html").is_file())
            self.assertTrue((pub_out / "data" / "site_manifest.json").is_file())
            self.assertFalse((pub_out / "每日报告").exists())
            self.assertFalse((pub_out / "_system").exists())
            self.assertIn("summary", pub_res)
            self.assertEqual(scan_site_directory_leaks(pub_out, ctx), [])


if __name__ == "__main__":
    unittest.main()
