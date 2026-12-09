"""report/ 模块单元测试：单一事实源一致性、两本账分离、强脱敏防泄漏、离线 HTML 与解耦检查。"""

from __future__ import annotations

import ast
from datetime import datetime
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI
from core.models import (
    CandidateItem,
    CheckEvidence,
    DataResult,
    ExitAdvice,
    Gap,
    PlanResult,
    RejectedSummary,
)
from ledger import (
    OBSERVATION_DISCLAIMER,
    MarketQuote,
    OrderRequest,
    archive_plan,
    init_account,
    mark_to_market,
    review_run_observations,
    submit_order,
)
from report import (
    ACCOUNT_DISCLAIMER,
    DEFAULT_DASHBOARD_FILENAME,
    ReportError,
    build_dashboard_data,
    build_report_bundle,
    build_sanitize_context,
    export_dashboard,
    export_report,
    find_leaks,
    render_chat_summary,
    render_dashboard_html,
    render_report_html,
    verify_bundle_consistency,
)


def _make_settings(
    root: Path,
    *,
    env_text: str | None = None,
    credentials: dict[str, str] | None = None,
    config: dict | None = None,
) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    if env_text is not None:
        (root / ".env").write_text(env_text, encoding="utf-8")
    return Settings(root=root, config=config or {}, _credentials=credentials or {})


def _make_check(
    name: str,
    status: str,
    actual: float | str | None,
    threshold: str,
    unit: str,
    reason: str,
    source: str | None = "local_history",
) -> CheckEvidence:
    return CheckEvidence(
        name=name,
        status=status,
        actual=actual,
        threshold=threshold,
        unit=unit,
        reason=reason,
        source=source,
        as_of=datetime(2026, 11, 26, 9, 25, tzinfo=SHANGHAI),
    )


class _SectionAndAssetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.external_urls: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._script_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if attr_map.get("id"):
            self.ids.add(str(attr_map["id"]))
        for key in ("src", "href"):
            val = attr_map.get(key)
            if val and val.strip().lower().startswith(("http://", "https://", "//")):
                self.external_urls.append(f"{tag}[{key}]={val}")
        if tag == "script":
            self._in_script = True
            self._script_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_script:
            self.scripts.append("".join(self._script_buf))
            self._in_script = False


class ReportConsistencyAndSeparationTests(unittest.TestCase):
    def test_single_source_of_truth_two_ledgers_and_no_recompute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))

            draft_plan = PlanResult(
                strategy_id="demo_momentum_liquid",
                strategy_name="20日动量与流动性筛选",
                strategy_version="1.0.0",
                strategy_sha256="a" * 64,
                stage="draft",
                as_of_date="2026-11-25",
                generated_at=datetime(2026, 11, 25, 16, 10, tzinfo=SHANGHAI),
                params={"max_positions": 5, "min_ret_20d": 5.0},
                universe_count=12,
                candidates=[
                    CandidateItem(
                        symbol="600000.SH",
                        name="浦发银行",
                        action="consider",
                        score=11.5,
                        summary="满足流动性与动量",
                        checks=(
                            _make_check("20日均成交额", "passed", 2.5e8, ">= 100000000", "CNY", "成交额 2.50 亿元"),
                            _make_check("20日复权收益率", "passed", 12.5, "[5, 35]", "%", "动量达标"),
                        ),
                        entry_condition="<= 10.30",
                        max_entry_price=10.30,
                        target_weight_pct=20.0,
                        exit_rules=("亏损 -6% 止损",),
                        reference_price=10.0,
                    ),
                    CandidateItem(
                        symbol="000001.SZ",
                        name="平安银行",
                        action="consider",
                        score=9.5,
                        summary="满足门槛",
                        checks=(_make_check("20日复权收益率", "passed", 9.5, "[5, 35]", "%", "动量达标"),),
                        entry_condition="<= 12.36",
                        max_entry_price=12.36,
                        target_weight_pct=20.0,
                        exit_rules=("亏损 -6% 止损",),
                        reference_price=12.0,
                    ),
                ],
                rejected_summary=[
                    RejectedSummary(reason="未通过:20日均成交额", count=7, sample_symbols=("300750.SZ",)),
                    RejectedSummary(reason="证据不足（缺数或停牌）", count=3, sample_symbols=("688981.SH",)),
                ],
                data_sources={"stock_list": "fuyao", "daily_bars": "local_history"},
                notes=["盘后初选完成"],
            )
            draft_arch = archive_plan(settings, draft_plan, run_id="run_draft_20261125")

            def fake_fetcher(dataset, _s, **kwargs):
                if dataset == "trade_calendar":
                    return DataResult(
                        dataset="trade_calendar",
                        source="fuyao",
                        endpoint="/cal",
                        requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                        records=[{"trade_date": "2026-11-25"}, {"trade_date": "2026-11-26"}],
                    )
                return DataResult(
                    dataset="daily_bars",
                    source="local_history",
                    endpoint="/bars",
                    requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                    records=[
                        {"symbol": "600000.SH", "trade_date": "2026-11-25", "open": 10.0, "low": 9.9, "close": 10.0, "adj_factor": 1.0},
                        {"symbol": "600000.SH", "trade_date": "2026-11-26", "open": 10.1, "low": 10.0, "close": 10.5, "adj_factor": 1.0},
                        {"symbol": "000001.SZ", "trade_date": "2026-11-25", "open": 12.0, "low": 11.9, "close": 12.0, "adj_factor": 1.0},
                        {"symbol": "000001.SZ", "trade_date": "2026-11-26", "open": 12.6, "low": 12.5, "close": 12.6, "adj_factor": 1.0},
                    ],
                )

            review_run_observations(settings, draft_arch.run_id, "2026-11-26", fetcher=fake_fetcher)

            # 2026-11-26 confirm covering all 4 action types
            confirm_plan = PlanResult(
                strategy_id="demo_momentum_liquid",
                strategy_name="20日动量与流动性筛选",
                strategy_version="1.0.0",
                strategy_sha256="a" * 64,
                stage="confirm",
                as_of_date="2026-11-26",
                generated_at=datetime(2026, 11, 26, 9, 25, tzinfo=SHANGHAI),
                params={"max_positions": 5},
                universe_count=4,
                candidates=[
                    CandidateItem(
                        symbol="600000.SH",
                        name="浦发银行",
                        action="consider",
                        score=11.5,
                        summary="开盘未高开，满足手动介入",
                        checks=(_make_check("开盘跳空区间", "passed", 1.0, "[-4, 3]", "%", "幅度 +1.00%", "tencent"),),
                        entry_condition="<= 10.30",
                        max_entry_price=10.30,
                        target_weight_pct=20.0,
                        exit_rules=("亏损 -6% 止损",),
                        reference_price=10.10,
                    ),
                    CandidateItem(
                        symbol="000001.SZ",
                        name="平安银行",
                        action="watch",
                        score=9.5,
                        summary="接近高开上限，先观察",
                        checks=(_make_check("开盘跳空区间", "passed", 2.8, "[-4, 3]", "%", "幅度 +2.80%", "tencent"),),
                        entry_condition="<= 12.36",
                        max_entry_price=12.36,
                        target_weight_pct=20.0,
                        exit_rules=("亏损 -6% 止损",),
                        reference_price=12.33,
                    ),
                    CandidateItem(
                        symbol="300750.SZ",
                        name="宁德时代",
                        action="skip",
                        score=8.0,
                        summary="高开超上限不追价",
                        checks=(_make_check("开盘跳空区间", "failed", 4.5, "[-4, 3]", "%", "高开 +4.50%", "tencent"),),
                        reference_price=209.0,
                    ),
                    CandidateItem(
                        symbol="688981.SH",
                        name="中芯国际",
                        action="insufficient_evidence",
                        score=7.0,
                        summary="缺失涨停价，挂起",
                        checks=(_make_check("涨停板拦截", "missing", None, "现价 < 涨停价", "CNY/share", "缺涨停价", "tencent"),),
                    ),
                ],
                rejected_summary=[],
                data_sources={"realtime_quote": "tencent"},
                gaps=[Gap(code="FIELD_NOT_PROVIDED", message="实时源未返回涨停价", source="tencent", field="limit_up", symbol="688981.SH")],
                source_draft_date="2026-11-25",
            )
            confirm_arch = archive_plan(
                settings,
                confirm_plan,
                run_id="run_confirm_20261126",
                retrospective=True,
                source_run_id=draft_arch.run_id,
            )

            # Initialize forward simulation account WITHOUT nav_history first
            init_account(settings, "demo_momentum_liquid", "1.0.0", initial_cash_cents=765_432_100, trading_day="2026-11-25")
            submit_order(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                OrderRequest("600000.SH", "buy", 13_500, "2026-11-26", run_id=confirm_arch.run_id),
                MarketQuote(price=10.10),
            )

            # Before mark_to_market: report must NOT recompute return_pct
            bundle_no_nav = build_report_bundle(settings, confirm_arch.run_id)
            self.assertEqual(verify_bundle_consistency(bundle_no_nav), [])
            self.assertIsNotNone(bundle_no_nav.account)
            assert bundle_no_nav.account is not None
            self.assertIsNone(bundle_no_nav.account.total_return_pct)
            summary_no_nav = render_chat_summary(bundle_no_nav)
            self.assertIn("尚无净值快照", summary_no_nav)

            # Now record official AccountSnapshot via ledger.mark_to_market
            snap = mark_to_market(settings, "demo_momentum_liquid", "1.0.0", "2026-11-26", {"600000.SH": 10.50})
            ex_adv = [
                ExitAdvice(
                    symbol="600000.SH",
                    name="浦发银行",
                    action="hold",
                    reason="当日买入受 T+1 限制",
                    current_price=10.50,
                    return_pct=3.96,
                    checks=(_make_check("A股T+1限卖检查", "failed", "2026-11-26", "< 2026-11-26", "text", "当日买入不可卖"),),
                    source="tencent",
                )
            ]
            exported = export_report(
                settings,
                confirm_arch.run_id,
                market_context={"advancing": 3200, "declining": 1900, "flat": 120, "source": "sina", "as_of": "2026-11-26 15:00"},
                exit_advices=ex_adv,
            )
            bundle = exported.bundle
            self.assertEqual(verify_bundle_consistency(bundle), [])
            self.assertEqual(bundle.stats.universe_count, 4)
            self.assertEqual(bundle.stats.candidate_count, 4)
            self.assertEqual(bundle.stats.action_counts["consider"], 1)
            self.assertEqual(bundle.stats.action_counts["watch"], 1)
            self.assertEqual(bundle.stats.action_counts["skip"], 1)
            self.assertEqual(bundle.stats.action_counts["insufficient_evidence"], 1)
            self.assertEqual(bundle.stats.check_counts, {"total": 4, "passed": 2, "failed": 1, "missing": 1})
            self.assertEqual(bundle.stats.gap_count, 1)

            # Exact AccountSnapshot return_pct preserved without recomputation
            assert bundle.account is not None
            self.assertEqual(bundle.account.total_return_pct, snap.total_return_pct)

            # Both disclaimers present in HTML and chat summary
            html_text = exported.html_path.read_text(encoding="utf-8")
            self.assertIn(OBSERVATION_DISCLAIMER, html_text)
            self.assertIn(ACCOUNT_DISCLAIMER, html_text)
            self.assertIn(OBSERVATION_DISCLAIMER, exported.chat_summary)
            self.assertIn(ACCOUNT_DISCLAIMER, exported.chat_summary)
            self.assertIn("事后补查", html_text)
            self.assertIn(f"{snap.total_return_pct:+.2f}%", html_text)
            self.assertIn(f"{snap.total_return_pct:+.2f}%", exported.chat_summary)
            self.assertIn("可考虑 1、观察等待 1、放弃 1、证据不足 1", exported.chat_summary)

            # Repeated export creates revision _r2 without overwriting original
            exported2 = export_report(settings, confirm_arch.run_id)
            self.assertTrue(exported2.html_path.name.endswith("_r2.html"))
            self.assertTrue(exported.html_path.exists())
            self.assertTrue(exported2.html_path.exists())

    def test_zero_candidates_with_gaps_and_unreconciled_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            plan = PlanResult(
                strategy_id="empty_strat",
                strategy_name="零候选示例",
                strategy_version="1.0.0",
                strategy_sha256="b" * 64,
                stage="draft",
                as_of_date="2026-11-26",
                generated_at=datetime(2026, 11, 26, 15, 30, tzinfo=SHANGHAI),
                params={},
                universe_count=10,
                candidates=[],
                rejected_summary=[RejectedSummary(reason="流动性不足", count=6)],
                data_sources={"daily_bars": None},
                gaps=[Gap(code="MISSING_CREDENTIAL", message="缺少 TUSHARE_TOKEN", source="tushare")],
            )
            arch = archive_plan(settings, plan, run_id="run_empty_gap")
            exported = export_report(settings, arch.run_id)
            self.assertFalse(exported.bundle.stats.universe_reconciled)
            self.assertEqual(exported.bundle.stats.unaccounted_count, 4)
            self.assertIn("数据缺口", exported.chat_summary)
            self.assertNotIn("今日无机会", exported.chat_summary)
            html_text = exported.html_path.read_text(encoding="utf-8")
            self.assertIn("严禁将数据缺失包装为", html_text)
            self.assertIn("差额 4 只", html_text)

    def test_self_review_fallback_and_explicit_prior_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            plan = PlanResult(
                strategy_id="self_strat",
                strategy_name="单期复盘测试",
                strategy_version="1.0.0",
                strategy_sha256="c" * 64,
                stage="draft",
                as_of_date="2026-11-20",
                generated_at=datetime(2026, 11, 20, 15, 10, tzinfo=SHANGHAI),
                params={},
                universe_count=1,
                candidates=[
                    CandidateItem(
                        symbol="600000.SH",
                        name="浦发银行",
                        action="consider",
                        score=10.0,
                        summary="入选",
                        checks=(),
                        max_entry_price=10.2,
                        reference_price=10.0,
                    )
                ],
                rejected_summary=[],
                data_sources={"daily_bars": "local_history"},
            )
            arch = archive_plan(settings, plan, run_id="run_self_1")
            # No observation yet -> prior_review is None
            b0 = build_report_bundle(settings, arch.run_id)
            self.assertIsNone(b0.prior_review)

            def obs_fetcher(dataset, _s, **kwargs):
                if dataset == "trade_calendar":
                    return DataResult(
                        dataset="trade_calendar",
                        source="fuyao",
                        endpoint="/cal",
                        requested_at=datetime(2026, 11, 24, 16, 0, tzinfo=SHANGHAI),
                        records=[{"trade_date": "2026-11-20"}, {"trade_date": "2026-11-23"}],
                    )
                return DataResult(
                    dataset="daily_bars",
                    source="local_history",
                    endpoint="/bars",
                    requested_at=datetime(2026, 11, 24, 16, 0, tzinfo=SHANGHAI),
                    records=[
                        {"symbol": "600000.SH", "trade_date": "2026-11-20", "open": 10.0, "low": 9.9, "close": 10.0, "adj_factor": 1.0},
                        {"symbol": "600000.SH", "trade_date": "2026-11-23", "open": 10.1, "low": 10.0, "close": 10.4, "adj_factor": 1.0},
                    ],
                )

            review_run_observations(settings, arch.run_id, "2026-11-23", fetcher=obs_fetcher)
            b1 = build_report_bundle(settings, arch.run_id)
            self.assertIsNotNone(b1.prior_review)
            assert b1.prior_review is not None
            self.assertEqual(b1.prior_review.scope_label, "本期原名单后续观察复盘")
            self.assertEqual(verify_bundle_consistency(b1), [])


class ReportSanitizationAndSecurityTests(unittest.TestCase):
    def test_redaction_strips_secrets_paths_and_personal_amounts(self) -> None:
        secret_fuyao = "FY_TEST_SECRET_987654321"
        secret_inline = "sk-testsecretvalue1234567890"
        win_extra = r"D:\SecretQuantFolder\sub\file.parquet"
        unix_extra = "/home/trader/private_notes/todo.txt"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            settings = _make_settings(
                root,
                env_text=f"FUYAO_API_KEY={secret_fuyao}\nTUSHARE_TOKEN=TS_TOKEN_ABCDEF123456\n",
                credentials={"CUSTOM_WEBHOOK": "WH_SECRET_XYZ_999999"},
            )
            plan = PlanResult(
                strategy_id="leak_guard",
                strategy_name="脱敏测试策略",
                strategy_version="1.0.0",
                strategy_sha256="d" * 64,
                stage="draft",
                as_of_date="2026-11-26",
                generated_at=datetime(2026, 11, 26, 15, 20, tzinfo=SHANGHAI),
                params={"note_path": str(root / "strategies" / "priv.py")},
                universe_count=1,
                candidates=[
                    CandidateItem(
                        symbol="600000.SH",
                        name="浦发<script>alert(1)</script>",
                        action="consider",
                        score=10.0,
                        summary=f"路径测试 {root} 与 {SOURCE_ROOT}，成交额 3.21 亿元，参考价 10.00",
                        checks=(
                            _make_check(
                                "流动性",
                                "passed",
                                3.21e8,
                                ">= 100000000",
                                "CNY",
                                f"读取 {win_extra} 成功；Bearer {secret_fuyao} token={secret_inline}",
                            ),
                        ),
                        entry_condition="不高于 10.30 元",
                        max_entry_price=10.30,
                        target_weight_pct=20.0,
                        exit_rules=(f"参考文件 {unix_extra}",),
                        reference_price=10.0,
                    )
                ],
                rejected_summary=[],
                data_sources={"daily_bars": "local_history"},
                gaps=[
                    Gap(
                        code="SOURCE_RESPONSE",
                        message=f"加载失败: {root / 'data' / 'cache.json'} | file:///C:/Users/tester/secret.txt | WH_SECRET_XYZ_999999",
                        source="fuyao",
                    )
                ],
                notes=[f"家目录 {(Path.home() / 'secret.txt')}"],
            )
            arch = archive_plan(settings, plan, run_id="run_sanitize_01")

            init_account(settings, "leak_guard", "1.0.0", initial_cash_cents=765_432_100, trading_day="2026-11-25")
            submit_order(
                settings,
                "leak_guard",
                "1.0.0",
                OrderRequest("600000.SH", "buy", 13_500, "2026-11-26", reason="买入 13500 股，初始资金 7654321 元"),
                MarketQuote(price=10.0),
            )
            # Trigger T1_LOCKED and INSUFFICIENT_CASH rejections containing personal amounts/shares
            submit_order(
                settings,
                "leak_guard",
                "1.0.0",
                OrderRequest("600000.SH", "sell", 13_500, "2026-11-26"),
                MarketQuote(price=10.1),
            )
            submit_order(
                settings,
                "leak_guard",
                "1.0.0",
                OrderRequest("000001.SZ", "buy", 999_900, "2026-11-26"),
                MarketQuote(price=10.0),
            )
            mark_to_market(settings, "leak_guard", "1.0.0", "2026-11-26", {"600000.SH": 10.2})

            exported = export_report(settings, arch.run_id)
            html_text = exported.html_path.read_text(encoding="utf-8")
            summary_text = exported.chat_summary

            # Zero secrets, zero paths, zero personal capital/share literals anywhere (including appendix)
            for sensitive in (
                secret_fuyao,
                "TS_TOKEN_ABCDEF123456",
                "WH_SECRET_XYZ_999999",
                secret_inline,
                str(root),
                str(SOURCE_ROOT),
                str(Path.home()),
                win_extra,
                unix_extra,
                "C:/Users/tester",
                "7654321",
                "7,654,321",
                "13500",
                "999900",
                "initial_cash_cents",
                "cash_cents",
            ):
                self.assertNotIn(sensitive, html_text, msg=f"HTML 残留敏感内容: {sensitive}")
                self.assertNotIn(sensitive, summary_text, msg=f"摘要残留敏感内容: {sensitive}")

            # Public market figures & target weight preserved
            self.assertIn("3.21 亿元", html_text)
            self.assertIn("20.0%", html_text)
            self.assertIn("10.30", html_text)

            # XSS script tag escaped properly; no unescaped alert(1) script execution
            self.assertNotIn("<script>alert(1)</script>", html_text)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_text)

            # Check HTML structure, zero external assets, and 7 chapters + appendix
            parser = _SectionAndAssetParser()
            parser.feed(html_text)
            self.assertEqual(parser.external_urls, [])
            for expected_id in ("sec-1", "sec-2", "sec-3", "sec-4", "sec-5", "sec-6", "sec-7", "sec-appendix"):
                self.assertIn(expected_id, parser.ids)
            self.assertEqual(len(parser.scripts), 1)

            # Confirm find_leaks actively detects leaks on unsanitized text
            ctx = build_sanitize_context(settings, extra_secrets=[secret_inline], extra_paths=[win_extra])
            self.assertEqual(find_leaks(html_text, ctx), [])
            self.assertEqual(find_leaks(summary_text, ctx), [])
            dirty = f"leaked key {secret_fuyao} path {root} cash_cents=100"
            detected = find_leaks(dirty, ctx)
            self.assertGreaterEqual(len(detected), 3)

            # Corrupt stats triggers ReportError in verify_bundle_consistency
            bad_bundle = build_report_bundle(settings, arch.run_id)
            object.__setattr__(bad_bundle.stats, "candidate_count", 999)
            self.assertTrue(verify_bundle_consistency(bad_bundle))


class ReportDecouplingTests(unittest.TestCase):
    def test_report_ast_imports_only_stdlib_core_and_ledger(self) -> None:
        report_dir = Path(__file__).resolve().parents[1] / "report"
        forbidden_roots = {"data", "factors", "strategies", "entry", "polars", "sqlite3", "urllib"}
        for py_file in sorted(report_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_roots, msg=f"{py_file.name} 违规导入 {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden_roots, msg=f"{py_file.name} 违规从 {node.module} 导入")

    def test_import_report_does_not_load_polars_strategies_or_factors(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, report; "
                    "assert 'polars' not in sys.modules; "
                    "assert 'strategies' not in sys.modules; "
                    "assert 'factors' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_export_rejects_overwrite_on_explicit_output_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            plan = PlanResult(
                strategy_id="s1",
                strategy_name="s1",
                strategy_version="1.0.0",
                strategy_sha256="e" * 64,
                stage="draft",
                as_of_date="2026-11-26",
                generated_at=datetime(2026, 11, 26, 15, 20, tzinfo=SHANGHAI),
                params={},
                universe_count=0,
                candidates=[],
                rejected_summary=[],
                data_sources={},
            )
            arch = archive_plan(settings, plan, run_id="run_dup_out")
            explicit = Path(tmp) / "custom.html"
            export_report(settings, arch.run_id, output_path=explicit)
            with self.assertRaises(ReportError):
                export_report(settings, arch.run_id, output_path=explicit, overwrite=False)
            # render_report_html returns complete doctype
            self.assertTrue(render_report_html(build_report_bundle(settings, arch.run_id)).startswith("<!doctype html>"))

    def test_html_uses_plain_chinese_labels_in_body(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            plan = PlanResult(
                strategy_id="demo_momentum_liquid",
                strategy_name="20日动量与流动性筛选（公开示例）",
                strategy_version="1.0.0",
                strategy_sha256="f" * 64,
                stage="draft",
                as_of_date="2026-11-26",
                generated_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                params={"min_amount_mean_20d": 100_000_000.0, "exclude_st": True},
                universe_count=1,
                candidates=[],
                rejected_summary=[],
                data_sources={"daily_bars": "local_history", "stock_list": "fuyao+tushare"},
                gaps=[Gap(code="FIELD_NOT_PROVIDED", message="缺少字段", source="fuyao", field="industry")],
            )
            arch = archive_plan(settings, plan, run_id="20261126_demo_momentum_liquid_v1.0.0_draft_abcd1234")
            html_text = render_report_html(build_report_bundle(settings, arch.run_id))
            body_before_appendix = html_text.split('<details class="archive"', 1)[0]
            self.assertIn("第 1.0.0 版", body_before_appendix)
            self.assertIn("#abcd1234", body_before_appendix)
            self.assertIn("本地历史库", body_before_appendix)
            self.assertIn("扶摇行情 + Tushare", body_before_appendix)
            self.assertIn("最低 20 日均成交额", body_before_appendix)
            self.assertIn("1.00 亿元", body_before_appendix)
            self.assertIn("所属行业", body_before_appendix)
            self.assertNotIn("QUANT LOCAL", body_before_appendix)
            self.assertNotIn("（consider）", body_before_appendix)

    def test_html_param_labels_custom_board_suffix_and_empty_formatting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            plan = PlanResult(
                strategy_id="custom_labels_demo",
                strategy_name="中文参数测试策略",
                strategy_version="1.0.0",
                strategy_sha256="a" * 64,
                stage="confirm",
                as_of_date="2026-11-30",
                generated_at=datetime(2026, 11, 30, 14, 55, tzinfo=SHANGHAI),
                params={
                    "default_max_gain_pct": 4.0,
                    "ma_mid_days": 30,
                    "max_picks": 5,
                    "picks_dir": "",
                    "stop_loss_mainboard_pct": -15.0,
                    "stop_loss_20cm_pct": -20.0,
                    "stop_loss_bj_pct": -30.0,
                    "stop_loss_10cm": -8.0,
                    "ma20_break_tol_20cm": 4.5,
                    "full_position_weights_pct": [18.0, 20.0, 22.0],
                    "min_ma60_bias": None,
                    "my_private_alpha_cap": 3.5,
                },
                param_labels={"my_private_alpha_cap": ("自定义阿尔法上限", "%")},
                universe_count=0,
                candidates=[],
                rejected_summary=[],
                data_sources={"sw_industry": "tushare"},
            )
            arch = archive_plan(settings, plan, run_id="20261130_custom_labels_demo_v1.0.0_confirm_11223344")
            html_text = render_report_html(build_report_bundle(settings, arch.run_id))
            body = html_text.split('<details class="archive"', 1)[0]

            for expected in (
                "申万一级行业分类",
                "次日复核默认最高涨幅上限",
                "择时中均线窗口",
                "30 日",
                "单期精选数量上限",
                "5 只",
                "定稿选股单目录",
                "默认",
                "主板固定止损线",
                "-15%",
                "创业/科创板固定止损线",
                "-20%",
                "北交所固定止损线",
                "-30%",
                "固定止损线（主板 10%）",
                "-8%",
                "20 日均线破位容忍幅度（创业/科创 20cm）",
                "4.5%",
                "满档分名次目标仓位",
                "18% / 20% / 22%",
                "未启用",
                "自定义阿尔法上限",
                "3.5%",
            ):
                self.assertIn(expected, body)
            for raw_key in (
                "default_max_gain_pct",
                "ma_mid_days",
                "max_picks",
                "picks_dir",
                "stop_loss_mainboard_pct",
                "stop_loss_20cm_pct",
                "stop_loss_bj_pct",
                "my_private_alpha_cap",
            ):
                self.assertNotIn(raw_key, body)


class PrivateDashboardTests(unittest.TestCase):
    def test_empty_workspace_and_multi_strategy_dashboard_with_resonance_and_zero_leaks(self) -> None:
        secret_fuyao = "FY_DASH_SECRET_889900"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_dash"
            settings = _make_settings(
                root,
                env_text=f"FUYAO_API_KEY={secret_fuyao}\n",
                config={"dashboard": {"featured_strategy_id": "sample_featured_portfolio"}},
            )

            # 1) Empty workspace exports cleanly with 0 accounts / 0 leaks
            empty_exp = export_dashboard(settings, now=datetime(2026, 11, 30, 15, 30, tzinfo=SHANGHAI))
            self.assertEqual(empty_exp.html_filename, DEFAULT_DASHBOARD_FILENAME)
            self.assertEqual(empty_exp.html_path, root / "reports" / DEFAULT_DASHBOARD_FILENAME)
            self.assertEqual(empty_exp.accounts_count, 0)
            self.assertEqual(empty_exp.active_positions_count, 0)
            empty_html = empty_exp.html_path.read_text(encoding="utf-8")
            self.assertIn("当前尚未初始化任何前向模拟账户", empty_html)
            self.assertNotIn(str(root), empty_html)
            self.assertNotIn(secret_fuyao, empty_html)

            # 2) Populate sample_featured_portfolio + background strategy with shared symbol & rejected order
            p_leader = PlanResult(
                strategy_id="sample_featured_portfolio",
                strategy_name="示例精选组合",
                strategy_version="1.0.0",
                strategy_sha256="a" * 64,
                stage="confirm",
                as_of_date="2026-11-30",
                generated_at=datetime(2026, 11, 30, 14, 55, tzinfo=SHANGHAI),
                params={},
                universe_count=1,
                candidates=[
                    CandidateItem(
                        symbol="600499.SH",
                        name="科达制造",
                        action="consider",
                        score=95.0,
                        summary="尾盘复核通过",
                        checks=(_make_check("报价", "passed", 13.02, "<=13.5", "CNY/share", "达标"),),
                        entry_condition="<=13.50",
                        max_entry_price=13.50,
                        target_weight_pct=15.0,
                        exit_rules=("-15%止损",),
                        reference_price=13.02,
                    )
                ],
                rejected_summary=[],
                data_sources={"realtime_quote": "tencent"},
            )
            p_bg = PlanResult(
                strategy_id="sample_timing_rotation",
                strategy_name="示例择时轮动",
                strategy_version="1.1.0",
                strategy_sha256="b" * 64,
                stage="confirm",
                as_of_date="2026-11-30",
                generated_at=datetime(2026, 11, 30, 14, 54, tzinfo=SHANGHAI),
                params={},
                universe_count=1,
                candidates=[
                    CandidateItem(
                        symbol="600499.SH",
                        name="科达制造",
                        action="consider",
                        score=88.0,
                        summary="轮动入选",
                        checks=(_make_check("报价", "passed", 13.02, "<=13.5", "CNY/share", "达标"),),
                        entry_condition="<=13.50",
                        max_entry_price=13.50,
                        target_weight_pct=15.0,
                        exit_rules=("-10%止损",),
                        reference_price=13.02,
                    )
                ],
                rejected_summary=[],
                data_sources={"realtime_quote": "tencent"},
            )
            arch_leader = archive_plan(settings, p_leader, run_id="20261130_leader_confirm_01")
            arch_bg = archive_plan(settings, p_bg, run_id="20261130_bg_confirm_01")
            export_report(settings, arch_leader.run_id)

            init_account(settings, "sample_featured_portfolio", "1.0.0", initial_cash_cents=1_000_000_000, trading_day="2026-11-27")
            mark_to_market(settings, "sample_featured_portfolio", "1.0.0", "2026-11-27", {})
            submit_order(
                settings,
                "sample_featured_portfolio",
                "1.0.0",
                OrderRequest("600499.SH", "buy", 115_200, "2026-11-30", reason=f"建仓 {secret_fuyao}", run_id=arch_leader.run_id),
                MarketQuote(price=13.02),
            )

            init_account(settings, "sample_timing_rotation", "1.1.0", initial_cash_cents=1_000_000_000, trading_day="2026-11-27")
            mark_to_market(settings, "sample_timing_rotation", "1.1.0", "2026-11-27", {})
            submit_order(
                settings,
                "sample_timing_rotation",
                "1.1.0",
                OrderRequest("600499.SH", "buy", 10_000, "2026-11-30", reason="轮动买入", run_id=arch_bg.run_id),
                MarketQuote(price=13.02),
            )
            # Trigger a T+1 rejection
            submit_order(
                settings,
                "sample_timing_rotation",
                "1.1.0",
                OrderRequest("600499.SH", "sell", 10_000, "2026-11-30", run_id=arch_bg.run_id),
                MarketQuote(price=13.10),
            )

            data = build_dashboard_data(settings, now=datetime(2026, 11, 30, 15, 45, tzinfo=SHANGHAI))
            self.assertEqual(data["accounts"][0]["strategy_id"], "sample_featured_portfolio")
            self.assertTrue(data["accounts"][0]["has_unsettled_activity"])
            self.assertEqual(data["summary"]["accounts_count"], 2)
            self.assertEqual(data["summary"]["active_positions_count"], 2)
            self.assertEqual(data["summary"]["unique_held_symbols_count"], 1)
            self.assertEqual(data["summary"]["resonance_symbols_count"], 1)
            self.assertEqual(data["summary"]["filled_trades_count"], 2)
            self.assertEqual(data["summary"]["rejected_trades_count"], 1)

            exp = export_dashboard(settings, now=datetime(2026, 11, 30, 15, 45, tzinfo=SHANGHAI))
            html_text = exp.html_path.read_text(encoding="utf-8")
            self.assertIn("对外精选", html_text)
            self.assertIn("共振 ×2", html_text)
            self.assertIn("含当日未结算新成交", html_text)
            self.assertIn("T+1 锁定", html_text)
            self.assertIn("风控拒单", html_text)
            self.assertIn('<svg class="nav-svg"', html_text)
            self.assertIn('href="20261130_leader_confirm_01.html"', html_text)
            self.assertIn("科达制造", html_text)

            parser = _SectionAndAssetParser()
            parser.feed(html_text)
            self.assertEqual(parser.external_urls, [])

            for forbidden in (secret_fuyao, str(root), str(SOURCE_ROOT), str(Path.home())):
                self.assertNotIn(forbidden, html_text)

            # 3) Custom output outside reports/ omits broken relative href and stays leak-free
            custom_out = Path(tmp) / "outside_dashboard.html"
            exp_out = export_dashboard(settings, output_path=custom_out, title="自定义标题")
            out_html = exp_out.html_path.read_text(encoding="utf-8")
            self.assertIn("自定义标题", out_html)
            self.assertNotIn('href="20261130_leader_confirm_01.html"', out_html)
            self.assertNotIn(str(root), out_html)

    def test_empty_confirm_nonblocking_gaps_and_unsettled_intraday_account_display(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))

            # 1) confirm with universe_count=0 and only FIELD_NOT_PROVIDED gaps -> no false "无机会/缺数阻断" alarm
            empty_confirm = PlanResult(
                strategy_id="sample_theme_rotation",
                strategy_name="示例主线轮动",
                strategy_version="1.0.0",
                strategy_sha256="a" * 64,
                stage="confirm",
                as_of_date="2026-12-02",
                generated_at=datetime(2026, 12, 2, 9, 26, tzinfo=SHANGHAI),
                params={},
                universe_count=0,
                candidates=[],
                rejected_summary=[],
                data_sources={"board_index_bars": "fuyao"},
                gaps=[
                    Gap(
                        code="FIELD_NOT_PROVIDED",
                        message="当前数据源未提供该标准字段: turnover_rate",
                        source="fuyao",
                        field="turnover_rate",
                    )
                ],
                source_draft_date="2026-12-01",
            )
            arch_empty = archive_plan(settings, empty_confirm, run_id="20261202_second_tier_confirm_01")
            exp_empty = export_report(settings, arch_empty.run_id)
            self.assertIn("前日冻结初选名单为空 0 只", exp_empty.bundle.verdict_headline)
            self.assertIn("非阻断字段缺口", exp_empty.bundle.verdict_headline)
            self.assertNotIn("不直接视为无机会", exp_empty.bundle.verdict_headline)
            self.assertIn("前日冻结初选名单为空（0 只）", exp_empty.chat_summary)
            self.assertNotIn("不将缺数视为无机会", exp_empty.chat_summary)
            html_empty = exp_empty.html_path.read_text(encoding="utf-8")
            self.assertIn("前日冻结初选名单为空（0 只）", html_empty)
            self.assertNotIn("严禁将数据缺失包装为", html_empty)

            # 2) confirm with universe_count=0 and a NO_DATA blocking gap -> keeps missing-data alarm
            blocking_confirm = PlanResult(
                strategy_id="sample_theme_rotation",
                strategy_name="示例主线轮动",
                strategy_version="1.0.0",
                strategy_sha256="a" * 64,
                stage="confirm",
                as_of_date="2026-12-02",
                generated_at=datetime(2026, 12, 2, 9, 26, tzinfo=SHANGHAI),
                params={},
                universe_count=0,
                candidates=[],
                rejected_summary=[],
                data_sources={"board_index_bars": None},
                gaps=[Gap(code="NO_DATA", message="指数日线缺失", source="fuyao")],
                source_draft_date="2026-12-01",
            )
            arch_blk = archive_plan(settings, blocking_confirm, run_id="20261202_second_tier_confirm_blk")
            exp_blk = export_report(settings, arch_blk.run_id)
            self.assertIn("不直接视为无机会", exp_blk.bundle.verdict_headline)
            self.assertIn("不将缺数视为无机会", exp_blk.chat_summary)

            # 3) Intraday trades after previous day's mark_to_market -> separates NAV day from intraday holdings
            relay_confirm = PlanResult(
                strategy_id="sample_auction_relay",
                strategy_name="示例竞价接力",
                strategy_version="1.0.0",
                strategy_sha256="b" * 64,
                stage="confirm",
                as_of_date="2026-12-02",
                generated_at=datetime(2026, 12, 2, 9, 27, tzinfo=SHANGHAI),
                params={},
                universe_count=1,
                candidates=[
                    CandidateItem(
                        symbol="600392.SH",
                        name="盛和资源",
                        action="consider",
                        score=18.3,
                        summary="竞价通过",
                        checks=(_make_check("竞价", "passed", 15.71, ">=15.5", "CNY/share", "通过"),),
                        entry_condition="<=15.87",
                        max_entry_price=15.87,
                        target_weight_pct=24.0,
                        exit_rules=("-6%止损",),
                        reference_price=15.71,
                    )
                ],
                rejected_summary=[],
                data_sources={"realtime_quote": "tencent", "auction_snapshot": "fuyao"},
                source_draft_date="2026-12-01",
            )
            arch_relay = archive_plan(settings, relay_confirm, run_id="20261202_relay_confirm_01")
            init_account(settings, "sample_auction_relay", "1.0.0", initial_cash_cents=1_000_000_000, trading_day="2026-12-01")
            mark_to_market(settings, "sample_auction_relay", "1.0.0", "2026-12-01", {})
            submit_order(
                settings,
                "sample_auction_relay",
                "1.0.0",
                OrderRequest("600392.SH", "buy", 152_700, "2026-12-02", run_id=arch_relay.run_id),
                MarketQuote(price=15.71),
            )

            exp_relay = export_report(settings, arch_relay.run_id)
            self.assertEqual(verify_bundle_consistency(exp_relay.bundle), [])
            assert exp_relay.bundle.account is not None
            self.assertTrue(exp_relay.bundle.account.has_unsettled_activity)
            self.assertIn("截至 2026-12-01", exp_relay.chat_summary)
            self.assertIn("今日（2026-12-02）盘中已新成交", exp_relay.chat_summary)
            self.assertIn("待盘后盯市更新净值", exp_relay.chat_summary)
            html_relay = exp_relay.html_path.read_text(encoding="utf-8")
            self.assertIn("含当日未结算新成交（待盘后盯市）", html_relay)
            self.assertIn("截至 2026-12-01 收盘净值，盘中未重算", html_relay)


class InteractiveChartsAndBacktestReportStructureTests(unittest.TestCase):
    """验证互动联动 SVG 折线图原语、图 2A 基准叠加、以及所有品类回测详报统一的 1→6 章节骨架与第 5 节专属插槽。"""

    def test_render_line_chart_svg_sync_group_crosshair_dots_tooltip_and_zero_external_links(self) -> None:
        from report.charts import CHART_INTERACTIVE_CSS, CHART_SYNC_SCRIPT, render_line_chart_svg

        pts_a = [("2025-01-02", 1.0), ("2025-01-03", 1.04), ("2025-01-06", 1.02), ("2025-01-07", 1.08)]
        pts_b = [("2025-01-02", 1.0), ("2025-01-03", 1.01), ("2025-01-06", 0.99), ("2025-01-07", 1.03)]
        html_nav = render_line_chart_svg(
            [
                {"label": "演示策略", "points": pts_a, "color": "#e11d48", "role": "strategy", "show_cum_return": True},
                {
                    "label": "中证1000全收益",
                    "points": pts_b,
                    "color": "#2563eb",
                    "dashed": True,
                    "role": "benchmark",
                    "is_primary_benchmark": True,
                    "show_cum_return": True,
                },
            ],
            width=920,
            height=290,
            title="测试净值对比",
            y_format="{:.3f}",
            sync_group="bt-nav-dd",
            interactive=True,
        )
        self.assertIn('data-sync-group="bt-nav-dd"', html_nav)
        self.assertIn('class="chart-crosshair"', html_nav)
        self.assertIn('stroke="#475569"', html_nav)
        self.assertIn('stroke-dasharray="4 3"', html_nav)
        self.assertEqual(html_nav.count('class="chart-hover-dot"'), 2)
        self.assertIn('class="chart-tooltip" hidden', html_nav)
        self.assertIn('<script type="application/json" class="chart-data">', html_nav)
        self.assertIn('stroke-dasharray="5 3"', html_nav)

        # 解析内联 JSON 载荷并校验几何与对齐字段完整
        m = re.search(r'<script type="application/json" class="chart-data">(.*?)</script>', html_nav, re.S)
        self.assertIsNotNone(m)
        payload = json.loads(m.group(1))
        self.assertEqual(payload["x_labels"], ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
        self.assertEqual(payload["width"], 920)
        self.assertIn("pad_left", payload)
        self.assertIn("plot_w", payload)
        self.assertIn("y_min", payload)
        self.assertIn("y_max", payload)
        self.assertEqual(len(payload["series"]), 2)
        self.assertEqual(payload["series"][0]["role"], "strategy")
        self.assertEqual(payload["series"][1]["role"], "benchmark")

        # 关闭 interactive=False 时兼容旧纯静态输出，不含交互覆盖层
        html_static = render_line_chart_svg(
            [{"label": "静态序列", "points": pts_a}],
            interactive=False,
        )
        self.assertNotIn('class="chart-crosshair"', html_static)
        self.assertNotIn('class="chart-tooltip"', html_static)

        # 零外链检查
        for snippet in (html_nav, CHART_INTERACTIVE_CSS, CHART_SYNC_SCRIPT):
            self.assertNotIn("http://", snippet)
            self.assertNotIn("https://", snippet)
            self.assertNotIn("//cdn", snippet)

    def _build_synthetic_bt_payload(
        self,
        *,
        category: str,
        strategy_id: str,
        strategy_name: str,
        span_years: int = 1,
        params: dict | None = None,
    ) -> dict:
        from datetime import date, timedelta

        start_d = date(2020, 1, 2) if span_years >= 4 else date(2024, 11, 1)
        n_days = 1040 if span_years >= 4 else 60
        nav_series = []
        eq = 100_000_000
        cur = start_d
        for i in range(n_days):
            while cur.weekday() >= 5:
                cur += timedelta(days=1)
            step = 0.004 if (i % 7) not in (2, 5) else -0.005
            eq = int(round(eq * (1.0 + step)))
            # 交替构造满仓/保底/空仓以覆盖择时仓位分布统计
            if i % 10 < 6:
                mv, pos_n = int(eq * 0.92), 10
            elif i % 10 < 9:
                mv, pos_n = int(eq * 0.40), 4
            else:
                mv, pos_n = 0, 0
            nav_series.append(
                {
                    "trading_day": cur.isoformat(),
                    "equity_cents": eq,
                    "cash_cents": max(0, eq - mv),
                    "market_value_cents": mv,
                    "positions_count": pos_n,
                    "total_return_pct": round((eq / 100_000_000 - 1.0) * 100.0, 4),
                }
            )
            cur += timedelta(days=1)

        trades = [
            {"trading_day": nav_series[2]["trading_day"], "symbol": "000001.SZ", "side": "buy", "filled_shares": 1000, "raw_price": 12.0, "reject_code": None, "note": "买入"},
            {"trading_day": nav_series[5]["trading_day"], "symbol": "000001.SZ", "side": "sell", "filled_shares": 1000, "raw_price": 12.6, "reject_code": None, "note": "止盈"},
            {"trading_day": nav_series[6]["trading_day"], "symbol": "000002.SZ", "side": "buy", "filled_shares": 0, "raw_price": 15.0, "reject_code": "LIMIT_UP_BLOCKED", "reject_reason": "涨停无法买入"},
            {"trading_day": nav_series[7]["trading_day"], "symbol": "000003.SZ", "side": "sell", "filled_shares": 0, "raw_price": 9.8, "reject_code": "T1_LOCKED", "reject_reason": "T+1锁仓"},
        ]
        return {
            "backtest_id": f"bt_{strategy_id}_test",
            "mode": "panel_vectorized",
            "backend": "python",
            "strategy_id": strategy_id,
            "strategy_version": "1.0.0",
            "strategy_name": strategy_name,
            "strategy_category": category,
            "execution_price_mode": "open",
            "start_date": nav_series[0]["trading_day"],
            "end_date": nav_series[-1]["trading_day"],
            "initial_cash_cents": 100_000_000,
            "fees": {"commission_rate_bps": 1.0, "slippage_bps": 10.0},
            "params": params or {"top_n": 15},
            "metrics": {
                "trading_days": len(nav_series),
                "total_return_pct": nav_series[-1]["total_return_pct"],
                "annualized_return_pct": 21.5,
                "max_drawdown_pct": 12.4,
                "max_drawdown_start": nav_series[5]["trading_day"],
                "max_drawdown_end": nav_series[10]["trading_day"],
                "max_drawdown_recovery_days": 14,
                "max_underwater_days": 22,
                "sharpe_ratio": 1.48,
                "sortino_ratio": 2.05,
                "calmar_ratio": 1.73,
                "bilateral_annualized_turnover_pct": 850.0,
                "filled_orders_count": 2,
                "rejected_orders_count": 2,
                "buy_count": 1,
                "sell_count": 1,
                "reject_counts_by_code": {"LIMIT_UP_BLOCKED": 1, "T1_LOCKED": 1},
            },
            "benchmarks": [
                {
                    "board_code": "H00852.CSI",
                    "name": "中证1000全收益",
                    "total_return_pct": 8.0,
                    "annualized_return_pct": 6.5,
                    "max_drawdown_pct": 15.0,
                    "sharpe_ratio": 0.45,
                    "excess_return_pct": 12.0,
                    "excess_annualized_return_pct": 15.0,
                    "information_ratio": 1.32,
                    "excess_max_drawdown_pct": 6.2,
                    "is_price_index": False,
                    "missing_reason": None,
                },
                {
                    "board_code": "H00300.CSI",
                    "name": "沪深300全收益",
                    "total_return_pct": 5.0,
                    "annualized_return_pct": 4.2,
                    "max_drawdown_pct": 11.0,
                    "sharpe_ratio": 0.35,
                    "excess_return_pct": 15.0,
                    "excess_annualized_return_pct": 17.3,
                    "information_ratio": 1.15,
                    "excess_max_drawdown_pct": 7.5,
                    "is_price_index": False,
                    "missing_reason": None,
                },
            ],
            "nav_series": nav_series,
            "trades": trades,
            "gaps": [],
            "coverage_warnings": [],
            "disclaimers": ["历史回测仅供参考"],
            "generated_at": "2026-01-15T10:00:00+08:00",
        }

    def test_unified_6_section_order_category_slots_and_benchmark_overlay(self) -> None:
        from report.backtest_report import build_backtest_report_view, render_backtest_report_html

        cases = (
            (
                "multifactor",
                "mf_strat_demo",
                "演示多因子选股",
                "multifactor",
                {"top_n": 20, "rebalance_every_n_days": 5, "max_industry_weight": 0.25},
                {"factors": ["demo_mom_20", "demo_liq_20"], "description": "等权多因子横截面选股"},
                ("多因子选股专属剖析", "demo_mom_20", "单因子体检总索引", "底层因子与合成研究快捷入口"),
            ),
            (
                "timing_rotation",
                "timing_strat_demo",
                "演示择时控仓",
                "timing_rotation",
                {"benchmark_code": "000300.SH", "ma_window": 20, "floor_position_ratio": 0.4},
                {"description": "均线迟滞择时并保留40%底仓"},
                ("择时与轮动专属剖析", "满仓 / 高仓位天数占比", "保底 / 控仓天数占比", "空仓 / 现金防守天数占比", "日均股票仓位", "择时开关与仓位控制参数"),
            ),
            (
                "mainline_short",
                "short_strat_demo",
                "演示主线短线",
                "mainline_short",
                {"max_positions": 5, "stop_loss_pct": 0.06},
                {"description": "主线龙头短线接力"},
                ("主线与短线专属剖析", "持仓周期与交易频率特征", "LIMIT_UP_BLOCKED", "T1_LOCKED", "买单拦截率", "卖单拦截率"),
            ),
            (
                "other",
                "generic_strat_demo",
                "演示通用策略",
                "generic",
                {"lookback": 30},
                {"description": "通用测试策略"},
                ("策略参数与特征摘要", "lookback"),
            ),
        )

        for cat_code, sid, sname, expected_slot, params, smeta, expected_tokens in cases:
            payload = self._build_synthetic_bt_payload(
                category=cat_code,
                strategy_id=sid,
                strategy_name=sname,
                span_years=4 if cat_code == "multifactor" else 1,
                params=params,
            )
            # 为第一条构造基准收盘价以验证图 2A 叠加虚线；其余传 None 验证无数据时优雅降级
            bench_bars = None
            if cat_code == "multifactor":
                bench_bars = {
                    "H00852.CSI": [
                        {"trade_date": pt["trading_day"], "close": 1000.0 + idx * 0.6}
                        for idx, pt in enumerate(payload["nav_series"])
                    ],
                    "H00300.CSI": [
                        {"trade_date": pt["trading_day"], "close": 4000.0 + idx * 1.2}
                        for idx, pt in enumerate(payload["nav_series"])
                    ],
                }
            mf_links = (
                (
                    {
                        "title": "单因子体检总索引",
                        "badge": "单因子研究",
                        "description": "查看单因子体检",
                        "href": "../../research/reports/index.html",
                    },
                )
                if cat_code == "multifactor"
                else ()
            )
            view = build_backtest_report_view(
                payload,
                strategy_meta=smeta,
                benchmark_bars_by_code=bench_bars,
                multifactor_links=mf_links,
            )
            html_out = render_backtest_report_html(view, include_site_nav=False)

            # 1) 严格验证 1→6 固定章节顺序
            positions = [html_out.find(f'data-report-section="{n}"') for n in range(1, 7)]
            for idx, pos in enumerate(positions, start=1):
                self.assertGreater(pos, 0, msg=f"{cat_code} 缺失第 {idx} 节")
            self.assertEqual(positions, sorted(positions), msg=f"{cat_code} 章节顺序非 1→6: {positions}")

            # 2) 验证第 5 节品类插槽命中预期内容
            self.assertIn(f'data-category-slot="{expected_slot}"', html_out)
            for tok in expected_tokens:
                self.assertIn(tok, html_out, msg=f"{cat_code} 第 5 节缺少预期内容 {tok}")

            # 3) 验证图 2A/2B 共享 sync_group="bt-nav-dd"、宽度/边距严格一致且同步脚本仅注入一次
            self.assertEqual(html_out.count('data-sync-group="bt-nav-dd"'), 2)
            self.assertEqual(html_out.count("window.__quantChartSyncInit = true"), 1)
            chart_jsons = [
                json.loads(m)
                for m in re.findall(r'<script type="application/json" class="chart-data">(.*?)</script>', html_out, re.S)
            ]
            self.assertEqual(len(chart_jsons), 2)
            self.assertEqual(chart_jsons[0]["width"], chart_jsons[1]["width"])
            self.assertEqual(chart_jsons[0]["pad_left"], chart_jsons[1]["pad_left"])
            self.assertEqual(chart_jsons[0]["plot_w"], chart_jsons[1]["plot_w"])
            self.assertEqual(chart_jsons[0]["x_labels"], chart_jsons[1]["x_labels"])

            if cat_code == "multifactor":
                # 跨度 >= 4 年自动追加前半段/后半段分段对照 + 基准虚线归一化起点 1.000
                self.assertIn("前半段（早期区间）", html_out)
                self.assertIn("后半段（近年区间）", html_out)
                self.assertEqual(len(chart_jsons[0]["series"]), 3)
                self.assertEqual(chart_jsons[0]["series"][1]["values"][0], 1.0)
                self.assertEqual(chart_jsons[0]["series"][2]["values"][0], 1.0)
            else:
                # 缺基准日线时优雅降级仅绘制策略曲线，不报错
                self.assertEqual(len(chart_jsons[0]["series"]), 1)

            # 4) 零外链且零 *_cents 资金泄漏
            parser = _SectionAndAssetParser()
            parser.feed(html_out)
            self.assertEqual(parser.external_urls, [])
            self.assertNotIn("100000000", html_out)
            self.assertNotIn("market_value_cents", html_out)


if __name__ == "__main__":
    unittest.main()
