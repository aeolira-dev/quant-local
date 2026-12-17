"""report/ 模块单元测试：单一事实源一致性、两本账分离、强脱敏防泄漏、离线 HTML 与解耦检查。"""

from __future__ import annotations

import ast
from datetime import date, datetime, timedelta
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
            self.assertIn("含今日新成交·待盘后盯市", html_text)
            self.assertIn("T+1 锁定", html_text)
            self.assertIn("风控拒单", html_text)
            self.assertIn('<svg class="chart-svg"', html_text)
            self.assertIn('class="svg-box chart-interactive"', html_text)
            self.assertIn('class="chart-crosshair"', html_text)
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

        # 5) 验证显式 custom_category_slots、secondary_benchmark_code="none" 与自定义压力窗口覆盖
        custom_payload = self._build_synthetic_bt_payload(
            category="my_custom_cat",
            strategy_id="custom_strat_demo",
            strategy_name="演示自定义分类策略",
            span_years=4,
            params={},
        )
        custom_bench_bars = {
            "H00852.CSI": [
                {"trade_date": pt["trading_day"], "close": 1000.0 + idx * 0.5}
                for idx, pt in enumerate(custom_payload["nav_series"])
            ],
            "H00300.CSI": [
                {"trade_date": pt["trading_day"], "close": 4000.0 + idx * 1.0}
                for idx, pt in enumerate(custom_payload["nav_series"])
            ],
        }
        w_start = custom_payload["nav_series"][2]["trading_day"]
        w_end = custom_payload["nav_series"][18]["trading_day"]
        custom_view = build_backtest_report_view(
            custom_payload,
            custom_category_labels={"my_custom_cat": ("自定义策略族", "")},
            custom_category_slots={"my_custom_cat": "mainline_short"},
            benchmark_bars_by_code=custom_bench_bars,
            secondary_benchmark_code="none",
            custom_stress_windows=({"name": "自定义压力关口", "start": w_start, "end": w_end, "tag": "自定义"},),
        )
        self.assertEqual(custom_view.category_slot_kind, "mainline_short")
        self.assertEqual(len(custom_view.benchmark_curves), 1)
        self.assertEqual(custom_view.benchmark_curves[0]["board_code"], "H00852.CSI")
        self.assertEqual(len(custom_view.classic_windows), 1)
        self.assertEqual(custom_view.classic_windows[0]["name"], "自定义压力关口")


class BacktestCausalDiagnosisAndAttributionTests(unittest.TestCase):
    """回归与特性验证：回撤修复反推、拒单/因子/参数中文化、顶部体检卡、波段归因、经典窗口、三态、行业与集中度。"""

    @staticmethod
    def _weekdays(start_iso: str, end_iso: str) -> list[str]:
        cur = date.fromisoformat(start_iso)
        end = date.fromisoformat(end_iso)
        out: list[str] = []
        while cur <= end:
            if cur.weekday() < 5:
                out.append(cur.isoformat())
            cur += timedelta(days=1)
        return out

    def test_drawdown_recovery_derivation_for_legacy_null_and_stripped_cash(self) -> None:
        from report.backtest_report import build_backtest_report_view, render_backtest_report_html

        days = self._weekdays("2022-01-04", "2022-09-30")
        # 使用非 100 万（500 万 = 500_000_000 分）验证剥离 initial_cash_cents 时绝不会误用 100 万锚点
        init_cents = 500_000_000
        nav_full: list[dict] = []
        for idx, d in enumerate(days):
            if idx <= 20:
                nav = 1.0 + 0.20 * (idx / 20.0)  # day 20 见顶 1.20
            elif idx <= 40:
                nav = 1.20 - 0.54 * ((idx - 20) / 20.0)  # day 40 谷底 0.66（回撤 -45%）
            elif idx <= 88:
                nav = 0.66 + 0.54 * ((idx - 40) / 48.0)  # day 88 精确站回 1.20（修复 48 交易日）
            else:
                nav = 1.20 + 0.003 * (idx - 88)
            eq_c = int(round(init_cents * nav))
            nav_full.append(
                {
                    "trading_day": d,
                    "equity_cents": eq_c,
                    "market_value_cents": int(round(eq_c * 0.9)),
                    "cash_cents": int(round(eq_c * 0.1)),
                    "total_return_pct": round((nav - 1.0) * 100.0, 4),
                    "positions_count": 10,
                }
            )
        expected_rec_date = days[88]

        def _base_payload(nav_list: list[dict], *, keep_init: bool, rec_field: str) -> dict:
            metrics: dict = {
                "total_return_pct": nav_list[-1]["total_return_pct"],
                "annualized_return_pct": 28.0,
                "max_drawdown_pct": 45.0,
                "max_drawdown_start": days[20],
                "max_drawdown_end": days[40],
                "max_underwater_days": 67,
                "sharpe_ratio": 0.9,
                "calmar_ratio": 0.62,
                "filled_orders_count": 20,
                "rejected_orders_count": 0,
                "buy_count": 10,
                "sell_count": 10,
            }
            if rec_field == "null":
                metrics["max_drawdown_recovery_days"] = None
            payload: dict = {
                "backtest_id": "bt_legacy_rec_case",
                "strategy_id": "demo_legacy_rec",
                "strategy_name": "旧档修复验证",
                "strategy_category": "multifactor",
                "mode": "buffered",
                "backend": "rust",
                "execution_price_mode": "open",
                "start_date": days[0],
                "end_date": days[-1],
                "trading_days": len(days),
                "fees": {"slippage_bps": 10.0},
                "params": {},
                "metrics": metrics,
                "benchmarks": [],
                "nav_series": nav_list,
                "trades": [],
                "generated_at": "2026-01-10T10:00:00+08:00",
            }
            if keep_init:
                payload["initial_cash_cents"] = init_cents
            return payload

        # 场景 1: metrics.max_drawdown_recovery_days 显式为 None，含 initial_cash_cents
        v1 = build_backtest_report_view(_base_payload(nav_full, keep_init=True, rec_field="null"))
        self.assertEqual(v1.max_drawdown_recovery_days, 48)
        self.assertEqual(v1.max_drawdown_recovery_date, expected_rec_date)
        h1 = render_backtest_report_html(v1, include_site_nav=False)
        self.assertIn(f"修复 48 交易日（{expected_rec_date}）", h1)
        self.assertNotIn("截至期末未修复", h1)

        # 场景 2: 缺少 max_drawdown_recovery_days 键 且 已脱敏剥离 initial_cash_cents
        v2 = build_backtest_report_view(_base_payload(nav_full, keep_init=False, rec_field="missing"))
        self.assertEqual(v2.max_drawdown_recovery_days, 48)
        self.assertEqual(v2.max_drawdown_recovery_date, expected_rec_date)

        # 场景 3: 连 equity_cents 也剥离，仅剩 total_return_pct
        nav_ret_only = [
            {"trading_day": p["trading_day"], "total_return_pct": p["total_return_pct"]}
            for p in nav_full
        ]
        v3 = build_backtest_report_view(_base_payload(nav_ret_only, keep_init=False, rec_field="null"))
        self.assertEqual(v3.max_drawdown_recovery_days, 48)
        self.assertEqual(v3.max_drawdown_recovery_date, expected_rec_date)

        # 场景 4: 真实截至期末未修复的净值序列 -> 应返回 None 并展示「截至期末未修复」
        nav_unrec = nav_full[:55]
        v4 = build_backtest_report_view(_base_payload(nav_unrec, keep_init=False, rec_field="null"))
        self.assertIsNone(v4.max_drawdown_recovery_days)
        h4 = render_backtest_report_html(v4, include_site_nav=False)
        self.assertIn("截至期末未修复", h4)

    def test_reject_code_labels_and_factor_param_chinese_localization(self) -> None:
        from report.backtest_report import (
            _REJECT_CODE_LABELS,
            build_backtest_report_view,
            render_backtest_report_html,
        )

        for code, zh in (
            ("SUSPENDED_OR_NO_PRICE", "停牌或缺少有效价格"),
            ("INSUFFICIENT_CASH_LOCKED_BY_SELL", "卖出受阻导致可用资金锁定不足"),
            ("LIMIT_UP_NO_BUY", "涨停无法买入"),
            ("LIMIT_DOWN_NO_SELL", "跌停无法卖出"),
        ):
            self.assertEqual(_REJECT_CODE_LABELS.get(code), zh)

        days = self._weekdays("2025-01-02", "2025-03-31")
        nav_series = [
            {
                "trading_day": d,
                "equity_cents": 100_000_000 + i * 100_000,
                "market_value_cents": 80_000_000,
                "cash_cents": 20_000_000 + i * 100_000,
                "total_return_pct": round(i * 0.1, 4),
                "positions_count": 5,
            }
            for i, d in enumerate(days)
        ]
        payload = {
            "backtest_id": "bt_i18n_check",
            "strategy_id": "demo_i18n_mf",
            "strategy_name": "中文化体检示例",
            "strategy_category": "multifactor",
            "mode": "buffered",
            "backend": "rust",
            "execution_price_mode": "open",
            "start_date": days[0],
            "end_date": days[-1],
            "trading_days": len(days),
            "initial_cash_cents": 100_000_000,
            "fees": {"commission_rate_bps": 1.0, "stamp_tax_sell_bps": 5.0, "slippage_bps": 10.0},
            "params": {
                "top_n": 15,
                "rebalance_every_n_days": 5,
                "max_industry_weight": 0.25,
                "custom_alpha_gate": 0.65,
            },
            "metrics": {
                "total_return_pct": 6.0,
                "annualized_return_pct": 25.0,
                "max_drawdown_pct": 3.0,
                "filled_orders_count": 20,
                "rejected_orders_count": 12,
                "reject_counts_by_code": {
                    "SUSPENDED_OR_NO_PRICE": 5,
                    "INSUFFICIENT_CASH_LOCKED_BY_SELL": 4,
                    "LIMIT_UP_NO_BUY": 2,
                    "LIMIT_DOWN_NO_SELL": 1,
                },
            },
            "benchmarks": [],
            "nav_series": nav_series,
            "trades": [],
            "generated_at": "2026-01-10T10:00:00+08:00",
        }
        smeta = {
            "factors": ["ret_20d", "roe_ttm", "custom_priv_factor"],
            "description": "使用双层质量与动量打分筛出全市场前 15 只等权持有。",
            "param_labels": {"custom_alpha_gate": ("自定义信号门槛", "")},
        }
        aux = {"factor_labels": {"custom_priv_factor": "定制自定义因子"}}

        view = build_backtest_report_view(payload, strategy_meta=smeta, aux_metadata=aux)
        html_out = render_backtest_report_html(view, include_site_nav=False)

        # 6.2 拒单码全量中文化
        self.assertIn("停牌或缺少有效价格", html_out)
        self.assertIn("卖出受阻导致可用资金锁定不足", html_out)
        self.assertIn("涨停无法买入", html_out)
        self.assertIn("跌停无法卖出", html_out)
        # 第 5 节因子中文名（内置 + 注册表注入）与参数中文说明（内置 + META.param_labels）
        self.assertIn("20日复权收益率", html_out)
        self.assertIn("净资产收益率(ROE TTM)", html_out)
        self.assertIn("定制自定义因子", html_out)
        self.assertIn("目标持仓数量", html_out)
        self.assertIn("调仓周期", html_out)
        self.assertIn("单行业权重上限", html_out)
        self.assertIn("自定义信号门槛", html_out)
        # 顶部核心逻辑直显 META.description
        self.assertIn("使用双层质量与动量打分筛出全市场前 15 只等权持有。", html_out)
        # 拒单率 12/(20+12)=37.5% >= 15% 自动在顶部硬伤卡点名第一大拒单原因
        self.assertIn("撮合拒单率偏高", html_out)
        self.assertIn("第一大拒单原因为「停牌或缺少有效价格」", html_out)

    def test_top_diagnosis_card_rules_and_manual_notes(self) -> None:
        from report.backtest_report import build_backtest_report_view, render_backtest_report_html

        days = self._weekdays("2020-01-02", "2024-12-31")
        init_cents = 100_000_000
        nav_series: list[dict] = []
        for idx, d in enumerate(days):
            if idx < 100:
                nav = 1.0 + 0.004 * idx
            elif idx < 220:
                # 深跌超过 45% 且超长水下 > 250 日
                nav = 1.40 - 0.68 * ((idx - 100) / 120.0)
            elif idx < 560:
                nav = 0.72 + 0.69 * ((idx - 220) / 340.0)
            else:
                nav = 1.41 + 0.002 * (idx - 560)
            eq_c = int(round(init_cents * nav))
            nav_series.append(
                {
                    "trading_day": d,
                    "equity_cents": eq_c,
                    "market_value_cents": int(round(eq_c * 0.96)),
                    "cash_cents": int(round(eq_c * 0.04)),
                    "total_return_pct": round((nav - 1.0) * 100.0, 4),
                    "positions_count": 15,
                }
            )
        # 造高集中度平仓记录（Top 1 单只占 > 75% 正盈利）
        trades = [
            {
                "trading_day": days[300],
                "symbol": "300001.SZ",
                "side": "sell",
                "filled_shares": 1000,
                "raw_price": 20.0,
                "realized_pnl_delta_cents": 8_000_000,
            },
            {
                "trading_day": days[400],
                "symbol": "300002.SZ",
                "side": "sell",
                "filled_shares": 1000,
                "raw_price": 20.0,
                "realized_pnl_delta_cents": 1_000_000,
            },
            {
                "trading_day": days[500],
                "symbol": "300003.SZ",
                "side": "sell",
                "filled_shares": 1000,
                "raw_price": 20.0,
                "realized_pnl_delta_cents": -500_000,
            },
        ]
        payload = {
            "backtest_id": "bt_diag_full_rules",
            "strategy_id": "demo_diag_rules",
            "strategy_name": "自动体检规则验证",
            "strategy_category": "multifactor",
            "mode": "buffered",
            "backend": "rust",
            "execution_price_mode": "open",
            "start_date": days[0],
            "end_date": days[-1],
            "trading_days": len(days),
            "initial_cash_cents": init_cents,
            "has_delisted_stocks": True,
            "fees": {"slippage_bps": 10.0},
            "params": {"top_n": 15, "rebalance_every_n_days": 5},
            "metrics": {
                "total_return_pct": nav_series[-1]["total_return_pct"],
                "annualized_return_pct": 26.5,
                "max_drawdown_pct": 48.6,
                "max_drawdown_start": days[100],
                "max_drawdown_end": days[220],
                "max_underwater_days": 380,
                "sharpe_ratio": 1.05,
                "calmar_ratio": 0.55,
                "win_rate_pct": 54.0,
                "profit_loss_ratio": 1.65,
                "bilateral_annualized_turnover_pct": 1820.0,
                "total_fees_cents": 45_000_000,
                "filled_orders_count": 80,
                "rejected_orders_count": 20,
                "buy_count": 40,
                "sell_count": 40,
                "reject_counts_by_code": {"LIMIT_UP_NO_BUY": 14, "SUSPENDED_OR_NO_PRICE": 6},
            },
            "benchmarks": [
                {
                    "board_code": "H00852.CSI",
                    "name": "中证1000全收益",
                    "total_return_pct": 15.0,
                    "annualized_return_pct": 3.0,
                    "excess_return_pct": 150.0,
                    "excess_annualized_return_pct": 23.5,
                    "information_ratio": 1.25,
                    "is_price_index": False,
                }
            ],
            "nav_series": nav_series,
            "trades": trades,
            "generated_at": "2026-01-10T10:00:00+08:00",
        }
        bench_bars = {
            "H00852.CSI": [
                {"trade_date": d, "close": 5000.0 + idx * 0.5}
                for idx, d in enumerate(days)
            ]
        }
        stress_2x = {
            "backtest_id": "bt_diag_full_rules_2x",
            "annualized_return_pct": 22.8,
            "total_return_pct": 145.0,
            "slippage_bps": 20.0,
        }
        smeta = {
            "description": "",  # 留空验证策略核心逻辑块优雅隐藏
            "pros": ["来自 META 的人工亮点"],
            "research_note": "来自 META 的投研备注",
        }
        fam_cfg = {
            "pros": ["来自 config.toml 的人工亮点", "来自 META 的人工亮点"],
            "cons": ["来自 config.toml 的人工提示风险"],
            "regime_fit": "震荡与小盘成长优先",
        }

        view = build_backtest_report_view(
            payload,
            strategy_meta=smeta,
            family_config=fam_cfg,
            stress_2x_summary=stress_2x,
            benchmark_bars_by_code=bench_bars,
        )
        html_out = render_backtest_report_html(view, include_site_nav=False)

        # META.description 为空时优雅隐藏 diag-logic 区块
        self.assertNotIn("策略核心逻辑：", html_out)
        # 绿色核心优点
        self.assertIn("前后半段双阶段正年化且双正超额", html_out)
        self.assertIn("2× 滑点压测收益留存高", html_out)
        self.assertIn("衰减 3.70 个百分点", html_out)
        self.assertIn("超额显著（IR ≥ 0.8）", html_out)
        self.assertIn("胜率 × 盈亏比结构健康", html_out)
        # 红/琥珀硬伤直报
        self.assertIn("深度回撤 / 漫长水下高危硬伤", html_out)
        self.assertIn("最大回撤 -48.60%", html_out)
        self.assertIn("单边熊市中满仓硬抗回撤", html_out)
        self.assertIn("高频换手与滑点摩擦显著吞噬收益", html_out)
        self.assertIn("撮合拒单率偏高", html_out)
        self.assertIn("第一大拒单原因为「涨停无法买入」", html_out)
        self.assertIn("盈利高度依赖少数牛股", html_out)
        self.assertIn("存在显著弱势年份或逆风市场环境", html_out)
        # 人工投研备注合并去重（标准化规格名片与一页诊断卡各展示 1 次，均无重复条目）
        self.assertEqual(view.manual_notes["pros"].count("来自 META 的人工亮点"), 1)
        self.assertIn("来自 config.toml 的人工亮点", html_out)
        self.assertIn("来自 META 的人工亮点", html_out)
        spec_slice = html_out[html_out.index('id="sec-spec-card"') : html_out.index('id="sec-overview"')]
        diag_slice = html_out[html_out.index('id="sec-diagnosis"') : html_out.index('id="sec-summary"')]
        self.assertEqual(spec_slice.count("来自 META 的人工亮点"), 1)
        self.assertEqual(diag_slice.count("来自 META 的人工亮点"), 1)
        self.assertIn("来自 config.toml 的人工提示风险", html_out)
        self.assertIn("震荡与小盘成长优先", html_out)
        self.assertIn("来自 META 的投研备注", html_out)

    def test_causal_waves_classic_windows_market_regimes_industry_and_concentration_2015_2025(self) -> None:
        from report.backtest_report import build_backtest_report_view, render_backtest_report_html

        days = self._weekdays("2015-01-05", "2025-12-31")
        init_cents = 100_000_000

        # 构造覆盖 2015-2025 的策略净值与基准序列，刻意制造 3 种不同归因标签的非重叠 Top 3 回撤段与多段主升浪：
        # 1) 2015-06-12 ~ 2015-09-15：大盘大跌 -38%，策略同跌 -40% -> 系统性大盘拖累
        # 2) 2018-01-29 ~ 2018-12-28：大盘跌 -23%，策略放大跌 -44% -> 高弹性放大波动
        # 3) 2021-02-01 ~ 2021-06-30：大盘微涨 +4%，策略逆势大跌 -30%（下半年修复创新高）-> 风格逆风 / 策略失效
        nav_val = 1.0
        b_val = 5000.0
        nav_series: list[dict] = []
        bench_rows: list[dict] = []
        for d in days:
            if "2015-01-05" <= d <= "2015-06-12":
                s_step, b_step = 0.0055, 0.0045
            elif "2015-06-15" <= d <= "2015-09-15":
                s_step, b_step = -0.0076, -0.0072
            elif "2015-09-16" <= d <= "2017-12-29":
                s_step, b_step = 0.0014, 0.0005
            elif "2018-01-29" <= d <= "2018-12-28":
                s_step, b_step = -0.0024, -0.0011
            elif "2019-01-02" <= d <= "2020-12-31":
                s_step, b_step = 0.0022, 0.0014
            elif "2021-02-01" <= d <= "2021-06-30":
                s_step, b_step = -0.0034, 0.0004
            elif "2021-07-01" <= d <= "2021-12-31":
                s_step, b_step = 0.0035, 0.0002
            elif "2022-01-04" <= d <= "2022-10-31":
                s_step, b_step = -0.0008, -0.0014
            elif "2024-01-02" <= d <= "2024-02-07":
                s_step, b_step = -0.0065, -0.0080
            elif "2025-01-02" <= d <= "2025-12-31":
                s_step, b_step = 0.0028, 0.0016
            else:
                s_step, b_step = 0.0009, 0.0003
            nav_val *= 1.0 + s_step
            b_val *= 1.0 + b_step
            eq_c = int(round(init_cents * nav_val))
            nav_series.append(
                {
                    "trading_day": d,
                    "equity_cents": eq_c,
                    "market_value_cents": int(round(eq_c * 0.9)),
                    "cash_cents": int(round(eq_c * 0.1)),
                    "total_return_pct": round((nav_val - 1.0) * 100.0, 4),
                    "positions_count": 10,
                }
            )
            bench_rows.append({"trade_date": d, "close": round(b_val, 4)})

        # 构造多行业平仓交易，并验证 000001.SZ 在 2021-12-13 申万行业切换（PIT）
        trades = [
            {"trading_day": "2015-07-15", "symbol": "000001.SZ", "side": "sell", "filled_shares": 1000, "raw_price": 12.0, "realized_pnl_delta_cents": -2_000_000},
            {"trading_day": "2015-08-18", "symbol": "600519.SH", "side": "sell", "filled_shares": 500, "raw_price": 200.0, "realized_pnl_delta_cents": -1_000_000},
            {"trading_day": "2018-06-15", "symbol": "002475.SZ", "side": "sell", "filled_shares": 1000, "raw_price": 20.0, "realized_pnl_delta_cents": -3_000_000},
            {"trading_day": "2021-04-15", "symbol": "600276.SH", "side": "sell", "filled_shares": 1000, "raw_price": 60.0, "realized_pnl_delta_cents": -2_500_000},
            # 多只主升浪正盈利股（分散至 6 只标的以验证 Top 5 / Top 10 统计）
            {"trading_day": "2020-07-15", "symbol": "300059.SZ", "side": "sell", "filled_shares": 1000, "raw_price": 30.0, "realized_pnl_delta_cents": 3_500_000},
            {"trading_day": "2020-09-15", "symbol": "000001.SZ", "side": "sell", "filled_shares": 1000, "raw_price": 15.0, "realized_pnl_delta_cents": 2_200_000},
            {"trading_day": "2025-05-15", "symbol": "000001.SZ", "side": "sell", "filled_shares": 1000, "raw_price": 18.0, "realized_pnl_delta_cents": 2_800_000},
            {"trading_day": "2025-07-15", "symbol": "688981.SH", "side": "sell", "filled_shares": 1000, "raw_price": 80.0, "realized_pnl_delta_cents": 4_000_000},
            {"trading_day": "2025-08-15", "symbol": "600031.SH", "side": "sell", "filled_shares": 1000, "raw_price": 22.0, "realized_pnl_delta_cents": 2_600_000},
            {"trading_day": "2025-09-15", "symbol": "000858.SZ", "side": "sell", "filled_shares": 500, "raw_price": 150.0, "realized_pnl_delta_cents": 2_400_000},
            {"trading_day": "2025-10-15", "symbol": "601318.SH", "side": "sell", "filled_shares": 1000, "raw_price": 55.0, "realized_pnl_delta_cents": 2_000_000},
        ]
        aux = {
            "stock_names": {
                "000001.SZ": "平安示例",
                "600519.SH": "茅台示例",
                "002475.SZ": "立讯示例",
                "600276.SH": "恒瑞示例",
                "300059.SZ": "东财示例",
                "688981.SH": "中芯示例",
                "600031.SH": "三一示例",
                "000858.SZ": "五粮示例",
                "601318.SH": "平安险例",
            },
            "sw_industry": {
                "000001.SZ": (
                    ("2014-01-01", "2021-12-12", "801780.SI", "银行"),
                    ("2021-12-13", None, "801950.SI", "多元金融"),
                ),
                "600519.SH": (("2014-01-01", None, "801120.SI", "食品饮料"),),
                "002475.SZ": (("2014-01-01", None, "801080.SI", "电子"),),
                "600276.SH": (("2014-01-01", None, "801150.SI", "医药生物"),),
                "300059.SZ": (("2014-01-01", None, "801750.SI", "计算机"),),
                "688981.SH": (("2020-07-16", None, "801080.SI", "电子"),),
                "600031.SH": (("2014-01-01", None, "801890.SI", "机械设备"),),
                "000858.SZ": (("2014-01-01", None, "801120.SI", "食品饮料"),),
                "601318.SH": (("2014-01-01", None, "801790.SI", "非银金融"),),
            },
        }
        payload = {
            "backtest_id": "bt_2015_2025_causal",
            "strategy_id": "demo_long_causal",
            "strategy_name": "十年因果归因验证",
            "strategy_category": "multifactor",
            "mode": "buffered",
            "backend": "rust",
            "execution_price_mode": "open",
            "start_date": days[0],
            "end_date": days[-1],
            "trading_days": len(days),
            "initial_cash_cents": init_cents,
            "has_delisted_stocks": True,
            "fees": {"slippage_bps": 10.0},
            "params": {"top_n": 15, "rebalance_every_n_days": 5},
            "metrics": {
                "total_return_pct": nav_series[-1]["total_return_pct"],
                "annualized_return_pct": 18.0,
                "max_drawdown_pct": 42.0,
                "max_drawdown_recovery_days": None,
                "filled_orders_count": 22,
                "rejected_orders_count": 0,
                "sell_count": len(trades),
            },
            "benchmarks": [
                {
                    "board_code": "H00852.CSI",
                    "name": "中证1000全收益",
                    "total_return_pct": 45.0,
                    "annualized_return_pct": 3.5,
                    "excess_return_pct": 300.0,
                    "excess_annualized_return_pct": 14.5,
                    "information_ratio": 0.95,
                    "is_price_index": False,
                }
            ],
            "nav_series": nav_series,
            "trades": trades,
            "generated_at": "2026-01-10T10:00:00+08:00",
        }

        view = build_backtest_report_view(
            payload,
            strategy_meta={"description": "十年跨周期测试策略"},
            benchmark_bars_by_code={"H00852.CSI": bench_rows},
            aux_metadata=aux,
        )
        html_out = render_backtest_report_html(view, include_site_nav=False)

        # Top 3 非重叠回撤段与 Top 3 非重叠主升浪
        self.assertEqual(len(view.drawdown_waves), 3)
        self.assertEqual(len(view.rally_waves), 3)
        dd_tags = {w["tag_label"] for w in view.drawdown_waves}
        self.assertIn("系统性大盘拖累", dd_tags)
        self.assertIn("高弹性放大波动", dd_tags)
        self.assertIn("风格逆风 / 策略失效", dd_tags)
        # 7 个 A 股经典历史环境关口全覆盖
        cw_names = {c["name"] for c in view.classic_windows}
        self.assertEqual(
            cw_names,
            {
                "2015 杠杆股灾",
                "2017 蓝筹白马抱团",
                "2018 去杠杆单边熊",
                "2020 核心资产结构牛",
                "2022 宏观加息熊",
                "2024.01 微盘流动性踩踏",
                "2025 科技成长主升浪",
            },
        )
        # 市场三态：牛/熊/震荡均有季度命中
        self.assertIsNotNone(view.market_regime)
        regimes_by_key = {r["code"]: r for r in view.market_regime["regimes"]}
        self.assertGreater(regimes_by_key["bull"]["quarters_count"], 0)
        self.assertGreater(regimes_by_key["bear"]["quarters_count"], 0)
        self.assertGreater(regimes_by_key["sideways"]["quarters_count"], 0)
        # 申万行业 PIT 切换生效：000001.SZ 2021-12-13 后计入「多元金融」，2015/2020 计入「银行」
        self.assertIsNotNone(view.industry_attribution)
        all_ind_names = {
            r["industry"]
            for r in (
                list(view.industry_attribution["top_profit"])
                + list(view.industry_attribution["bottom_drag"])
            )
        }
        self.assertIn("多元金融", all_ind_names)
        self.assertIn("医药生物", all_ind_names)
        # 个股盈利集中度统计
        self.assertIsNotNone(view.stock_concentration)
        self.assertIsNotNone(view.stock_concentration["top5_pos_share_pct"])
        self.assertIsNotNone(view.stock_concentration["top10_pos_share_pct"])
        self.assertIsNotNone(view.stock_concentration["ex_top5_net_ratio_pct"])

        # HTML 章节 1→6 顺序保持不变、零外链、零绝对金额 cents 泄漏
        positions = [html_out.find(f'data-report-section="{n}"') for n in range(1, 7)]
        self.assertTrue(all(p > 0 for p in positions))
        self.assertEqual(positions, sorted(positions))
        self.assertIn("2015 杠杆股灾", html_out)
        self.assertIn("2025 科技成长主升浪", html_out)
        self.assertIn("牛市（基准季度 &gt; +10%）", html_out)
        self.assertIn("熊市（基准季度 &lt; -10%）", html_out)
        self.assertIn("震荡市（基准季度 -10% ~ +10%）", html_out)
        self.assertIn("中芯示例", html_out)
        self.assertNotIn("realized_pnl_delta_cents", html_out)
        self.assertNotIn("4000000", html_out)
        self.assertNotIn("100000000", html_out)
        parser = _SectionAndAssetParser()
        parser.feed(html_out)
        self.assertEqual(parser.external_urls, [])

    def test_causal_attribution_graceful_degradation_without_aux_or_benchmarks(self) -> None:
        from report.backtest_report import build_backtest_report_view, render_backtest_report_html

        days = self._weekdays("2026-01-05", "2026-03-10")
        nav_series = [
            {
                "trading_day": d,
                "equity_cents": 100_000_000 + (i * 200_000 if i < 20 else (40 - i) * 150_000),
                "total_return_pct": round((i * 0.2 if i < 20 else (40 - i) * 0.15), 4),
            }
            for i, d in enumerate(days)
        ]
        payload = {
            "backtest_id": "bt_graceful_degrade",
            "strategy_id": "demo_degrade",
            "strategy_name": "缺表优雅降级验证",
            "strategy_category": "other",
            "mode": "buffered",
            "backend": "python",
            "execution_price_mode": "open",
            "start_date": days[0],
            "end_date": days[-1],
            "trading_days": len(days),
            "initial_cash_cents": 100_000_000,
            "fees": {"slippage_bps": 10.0},
            "params": {},
            "metrics": {"total_return_pct": 1.2, "max_drawdown_pct": 3.5},
            "benchmarks": [],
            "nav_series": nav_series,
            "trades": [
                {
                    "trading_day": days[25],
                    "symbol": "600519.SH",
                    "side": "sell",
                    "filled_shares": 100,
                    "raw_price": 1500.0,
                    "realized_pnl_delta_cents": 500_000,
                }
            ],
            "generated_at": "2026-03-12T10:00:00+08:00",
        }

        view = build_backtest_report_view(
            payload,
            benchmark_bars_by_code=None,
            aux_metadata=None,
        )
        html_out = render_backtest_report_html(view, include_site_nav=False)
        self.assertIn("本地缺少宽基基准日线（board_index_bars）", html_out)
        self.assertIn("本地未加载到申万一级行业辅助表（aux/sw_industry.parquet）", html_out)
        self.assertIn("未覆盖内置 A 股经典历史关口", html_out)
        self.assertIn("3.5 个股盈利集中度体检", html_out)
        self.assertIn("600519.SH", html_out)
        pos_hero_end = html_out.index("</header>")
        pos_jump = html_out.index('<div class="jump-bar">')
        pos_kpi = html_out.index('id="sec-overview"')
        pos_diag = html_out.index('id="sec-diagnosis"')
        self.assertLess(pos_hero_end, pos_jump)
        self.assertLess(pos_jump, pos_kpi)
        self.assertLess(pos_kpi, pos_diag)
        jump_slice = html_out[pos_jump:pos_kpi]
        self.assertNotIn("primary-jump", jump_slice)
        for sub_href in ('href="#sec-waves"', 'href="#sec-classic-windows"', 'href="#sec-attribution"', 'href="#audit-params"'):
            self.assertNotIn(sub_href, jump_slice)
        self.assertIn(".jump-links a,.btn-toggle-audit{display:inline-flex;", html_out)
        self.assertIn("const openAndScroll =", html_out)


class UnifiedSpecCardAndHierarchyReportTests(unittest.TestCase):
    @staticmethod
    def _weekdays(start_iso: str, end_iso: str) -> list[str]:
        cur = date.fromisoformat(start_iso)
        end = date.fromisoformat(end_iso)
        out: list[str] = []
        while cur <= end:
            if cur.weekday() < 5:
                out.append(cur.isoformat())
            cur += timedelta(days=1)
        return out

    def test_unified_spec_card_auto_extract_manual_override_and_hero_position(self) -> None:
        from report.backtest_report import build_backtest_report_view, render_backtest_report_html

        days = self._weekdays("2024-01-02", "2024-06-28")
        init_cents = 100_000_000
        nav_series = [
            {
                "trading_day": d,
                "equity_cents": int(round(init_cents * (1.0 + 0.002 * i))),
                "total_return_pct": round(0.2 * i, 4),
                "positions_count": 10,
            }
            for i, d in enumerate(days)
        ]
        payload = {
            "backtest_id": "bt_spec_auto_01",
            "strategy_id": "demo_spec_auto",
            "strategy_name": "参数自动提取示例",
            "strategy_category": "multifactor",
            "mode": "strategy_reuse",
            "backend": "python",
            "execution_price_mode": "close",
            "start_date": days[0],
            "end_date": days[-1],
            "trading_days": len(days),
            "initial_cash_cents": init_cents,
            "fees": {"slippage_bps": 10.0},
            "params": {
                "boards": ["main", "cyb"],
                "exclude_bj": True,
                "exclude_st": True,
                "min_float_mv": 30e8,
                "min_amount_mean_20d": 1.5e8,
                "max_positions": 15,
                "single_weight_pct": 6.5,
                "rebalance_every_n_days": 5,
                "use_ema_timing": True,
                "benchmark_index": "000300.SH",
                "ema_window": 120,
                "floor_position_ratio": 0.4,
                "stop_loss_pct": -0.08,
            },
            "metrics": {
                "total_return_pct": 25.0,
                "annualized_return_pct": 42.0,
                "max_drawdown_pct": 38.5,
                "max_underwater_days": 90,
                "sharpe_ratio": 1.35,
                "bilateral_annualized_turnover_pct": 1650.0,
                "filled_orders_count": 40,
                "rejected_orders_count": 2,
            },
            "benchmarks": [],
            "nav_series": nav_series,
            "trades": [],
            "generated_at": "2026-01-10T10:00:00+08:00",
        }
        smeta = {
            "schedule": {"draft": "post_close", "confirm": "pre_close_1448"},
            "datasets": ["daily_bars", "financial_ttm"],
            "description": "变体自身参数化说明",
        }

        # 1) 未手工配置 config.toml 字段：从 params + META 自动翻译生成 1/2/3，并显式标明「待补充实测容量边界」
        view_auto = build_backtest_report_view(payload, strategy_meta=smeta)
        html_auto = render_backtest_report_html(view_auto, include_site_nav=False)
        assert view_auto.spec_card is not None
        self.assertEqual([it.index for it in view_auto.spec_card.items], [1, 2, 3, 4, 5, 6])
        item_map = {it.key: it for it in view_auto.spec_card.items}
        self.assertIn("沪深主板", item_map["pool_scope"].text)
        self.assertIn("排除北交所", item_map["pool_scope"].text)
        self.assertIn("30 亿元", item_map["pool_scope"].text)
        self.assertIn("1.5 亿元", item_map["pool_scope"].text)
        self.assertIn("PIT 财报排雷", item_map["pool_scope"].text)
        self.assertIn("目标持仓 15 只", item_map["capacity_tier"].text)
        self.assertIn("单票上限 6.5%", item_map["capacity_tier"].text)
        self.assertIn("每 5 交易日调仓", item_map["capacity_tier"].text)
        self.assertIn("14:48", item_map["capacity_tier"].text)
        self.assertIn("待补充实测容量边界", item_map["capacity_tier"].text)
        self.assertIn("启用大盘择时", item_map["timing_risk_rule"].text)
        self.assertIn("000300.SH", item_map["timing_risk_rule"].text)
        self.assertIn("EMA120", item_map["timing_risk_rule"].text)
        self.assertIn("个股硬止损 -8%", item_map["timing_risk_rule"].text)
        # 自动从规则体检兜底缺点，并显式提醒待补充禁用边界
        self.assertIn("规则体检硬伤", item_map["cons_banned_scope"].text)
        self.assertIn("待补充实测容量边界", item_map["cons_banned_scope"].text)

        # 首屏 Hero 标题卡片紧下方、KPI 卡片正上方
        pos_hero_end = html_auto.index("</header>")
        pos_spec = html_auto.index('id="sec-spec-card"')
        pos_kpi = html_auto.index('id="sec-overview"')
        self.assertLess(pos_hero_end, pos_spec)
        self.assertLess(pos_spec, pos_kpi)
        for n in range(1, 7):
            self.assertIn(f'data-spec-item="{n}"', html_auto)

        # 2) config.toml 人工覆写优先生效
        fam_override = {
            "pool_scope": ["人工覆盖：仅沪深主板+创业板，排除科创与北交所"],
            "capacity_tier": ["人工覆盖：持仓15只等权，实盘安全容量2000万元以内"],
            "timing_risk_rule": ["人工覆盖：沪深300均线择时+个股8%硬止损"],
            "regime_fit": ["中小盘震荡轮动"],
            "pros": ["人工覆盖：回撤可控且超额稳定"],
            "cons": ["人工覆盖：单边微盘流动性踩踏承压"],
            "banned_scope": ["人工覆盖：禁止用于微盘低流动性池"],
            "verdict_status": "系列首选主力",
        }
        view_man = build_backtest_report_view(payload, strategy_meta=smeta, family_config=fam_override)
        assert view_man.spec_card is not None
        man_map = {it.key: it for it in view_man.spec_card.items}
        self.assertEqual(man_map["pool_scope"].source_tag, "人工标注")
        self.assertIn("人工覆盖：仅沪深主板+创业板", man_map["pool_scope"].text)
        self.assertFalse(man_map["capacity_tier"].is_missing)
        self.assertIn("实盘安全容量2000万元以内", man_map["capacity_tier"].text)
        self.assertEqual(man_map["timing_risk_rule"].source_tag, "人工标注")
        self.assertIn("人工覆盖：禁止用于微盘低流动性池", man_map["cons_banned_scope"].text)
        self.assertFalse(man_map["cons_banned_scope"].is_missing)
        self.assertEqual(man_map["verdict_status"].text, "系列首选主力")
        self.assertEqual(man_map["verdict_status"].badge_cls, "b-pass")

    def test_primary_benchmark_matches_benchmark_index_and_raw_sdesc_prefers_meta(self) -> None:
        from report.backtest_report import (
            _pick_primary_benchmark,
            build_backtest_report_view,
            render_backtest_report_html,
        )

        benches = [
            {
                "board_code": "H00852.CSI",
                "name": "中证1000全收益",
                "total_return_pct": 10.0,
                "annualized_return_pct": 5.0,
                "excess_annualized_return_pct": 12.0,
                "information_ratio": 0.9,
                "is_price_index": False,
            },
            {
                "board_code": "H00300.CSI",
                "name": "沪深300全收益",
                "total_return_pct": 18.0,
                "annualized_return_pct": 9.0,
                "excess_annualized_return_pct": 8.0,
                "information_ratio": 1.1,
                "is_price_index": False,
            },
            {
                "board_code": "000300.SH",
                "name": "沪深300价格指数",
                "total_return_pct": 15.0,
                "annualized_return_pct": 7.5,
                "excess_annualized_return_pct": 9.5,
                "information_ratio": 1.0,
                "is_price_index": True,
            },
        ]
        # 未指定 benchmark_index 时保持默认中证 1000 全收益优先
        pb_default = _pick_primary_benchmark(benches)
        assert pb_default is not None
        self.assertEqual(pb_default["board_code"], "H00852.CSI")

        # 策略参数指定 benchmark_index = 000300.SH 时优先匹配 H00300.CSI，缺失全收益时再回退 000300.SH
        pb_300 = _pick_primary_benchmark(benches, params={"benchmark_index": "000300.SH"})
        assert pb_300 is not None
        self.assertEqual(pb_300["board_code"], "H00300.CSI")
        pb_300_price_only = _pick_primary_benchmark([benches[0], benches[2]], params={"benchmark_index": "000300.SH"})
        assert pb_300_price_only is not None
        self.assertEqual(pb_300_price_only["board_code"], "000300.SH")

        # 单份详报优先显示具体变体自己的 META["description"]，不被 family_desc 覆盖
        days = self._weekdays("2024-01-02", "2024-12-31")
        nav_series = [
            {"trading_day": d, "equity_cents": 100_000_000 + i * 100_000, "total_return_pct": round(i * 0.1, 4)}
            for i, d in enumerate(days)
        ]
        payload = {
            "backtest_id": "bt_300_meta_desc",
            "strategy_id": "demo_300_var_a",
            "strategy_name": "沪深300趋势变体A",
            "strategy_category": "timing_rotation",
            "mode": "strategy_reuse",
            "backend": "python",
            "execution_price_mode": "close",
            "start_date": days[0],
            "end_date": days[-1],
            "trading_days": len(days),
            "initial_cash_cents": 100_000_000,
            "fees": {"slippage_bps": 10.0},
            "params": {"benchmark_index": "000300.SH", "ema_window": 60},
            "metrics": {"total_return_pct": 22.0, "annualized_return_pct": 22.0, "max_drawdown_pct": 9.5},
            "benchmarks": benches,
            "nav_series": nav_series,
            "trades": [],
            "generated_at": "2026-01-10T10:00:00+08:00",
        }
        bench_bars = {
            "H00300.CSI": [{"trade_date": d, "close": 4000.0 + i * 2.0} for i, d in enumerate(days)],
            "H00852.CSI": [{"trade_date": d, "close": 5000.0 + i * 1.0} for i, d in enumerate(days)],
        }
        smeta = {"description": "变体A专属说明：锚定沪深300 EMA60 控仓"}
        fam_cfg = {
            "family_id": "demo_300_fam",
            "family_name": "沪深300择时家族",
            "family_desc": "家族级母框架总述（应留给家族专页展示）",
            "variant_label": "变体A · EMA60",
        }
        view = build_backtest_report_view(
            payload,
            strategy_meta=smeta,
            family_config=fam_cfg,
            benchmark_bars_by_code=bench_bars,
        )
        self.assertEqual(view.primary_benchmark["board_code"], "H00300.CSI")
        self.assertEqual(view.attribution_bench_code, "H00300.CSI")
        self.assertEqual(view.strategy_desc, "变体A专属说明：锚定沪深300 EMA60 控仓")
        self.assertEqual(view.family_desc, "家族级母框架总述（应留给家族专页展示）")
        html_out = render_backtest_report_html(view, include_site_nav=False)
        self.assertIn("相对主基准年化超额（沪深300全收益）", html_out)
        self.assertIn("变体A专属说明：锚定沪深300 EMA60 控仓", html_out)
        self.assertNotIn("家族级母框架总述（应留给家族专页展示）", html_out)

    def test_family_and_category_pages_generation_variant_table_overlay_svg_and_zero_leaks(self) -> None:
        from core.config import load_settings
        from report.backtest_report import export_backtest_hub, export_backtest_report
        from report.sanitize import build_sanitize_context, find_leaks

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for sub in ("data/backtests", "data/backtests/reports", "reports", "runs", "accounts", "factors", "strategies"):
                (root / sub).mkdir(parents=True, exist_ok=True)
            (root / "config.toml").write_text(
                (
                    "[strategy_categories]\n"
                    'timing_rotation = "择时与轮动"\n'
                    "\n"
                    "[strategy_families.alpha_series]\n"
                    'family_name = "示例多因子系列"\n'
                    'family_desc = "母框架采用等权复合打分与缓冲区降换手"\n'
                    'category = "multifactor"\n'
                    'pool_scope = "沪深主板+双创（排除北交所/ST），流通市值>=30亿"\n'
                    'capacity_tier = "目标持仓20只等权，每5日调仓，参考容量2000万"\n'
                    'timing_risk_rule = "默认无大盘择时，衍生版叠加沪深300均线控仓"\n'
                    'pros = ["震荡轮动期超额稳健"]\n'
                    'cons = ["极端流动性踩踏期回撤较大"]\n'
                    'banned_scope = "禁止套用于10亿以下微盘"\n'
                    'verdict_status = "主力推荐"\n'
                    "\n"
                    "[strategy_families.alpha_series.variants.strat_v1]\n"
                    'variant_label = "标准20股主力"\n'
                    "variant_order = 10\n"
                    "\n"
                    "[strategy_families.alpha_series.variants.strat_v2]\n"
                    'variant_label = "均线控仓对照"\n'
                    "is_extension = true\n"
                    "variant_order = 20\n"
                    'variant_diff = "增加EMA120大盘择时与40%保底仓位"\n'
                    'cons = ["强趋势单边牛市踏空弹性"]\n'
                    "\n"
                    "[strategy_families.alpha_series.variants.strat_v3]\n"
                    'variant_label = "日频高频旧版"\n'
                    "is_extension = true\n"
                    "variant_order = 30\n"
                    'verdict_status = "已淘汰"\n'
                    'cons = ["双边换手过高，2x滑点显著衰减"]\n'
                ),
                encoding="utf-8",
            )
            settings = load_settings(root)
            days = self._weekdays("2024-01-02", "2024-04-30")

            def _make_bt(
                bid: str,
                sid: str,
                name: str,
                cat: str,
                params: dict,
                ann: float,
                mdd: float,
                sharpe: float,
                slip: float,
                slope: float,
            ) -> dict:
                nav_s = [
                    {
                        "trading_day": d,
                        "equity_cents": int(round(100_000_000 * (1.0 + slope * i - (0.04 if 20 <= i <= 30 else 0.0)))),
                        "total_return_pct": round((slope * i) * 100.0, 4),
                    }
                    for i, d in enumerate(days)
                ]
                return {
                    "backtest_id": bid,
                    "strategy_id": sid,
                    "strategy_name": name,
                    "strategy_category": cat,
                    "mode": "strategy_reuse",
                    "backend": "python",
                    "execution_price_mode": "open",
                    "start_date": days[0],
                    "end_date": days[-1],
                    "trading_days": len(days),
                    "initial_cash_cents": 100_000_000,
                    "fees": {"slippage_bps": slip},
                    "params": params,
                    "metrics": {
                        "total_return_pct": round(ann * 0.35, 2),
                        "annualized_return_pct": ann,
                        "max_drawdown_pct": mdd,
                        "max_drawdown_recovery_days": 14,
                        "max_underwater_days": 22,
                        "sharpe_ratio": sharpe,
                        "sortino_ratio": round(sharpe * 1.2, 2),
                        "calmar_ratio": round(ann / max(mdd, 1.0), 2),
                        "bilateral_annualized_turnover_pct": 680.0 if slip <= 10 else 1900.0,
                    },
                    "benchmarks": [
                        {
                            "board_code": "H00852.CSI",
                            "name": "中证1000全收益",
                            "excess_annualized_return_pct": ann - 5.0,
                            "information_ratio": 1.15,
                            "is_price_index": False,
                        }
                    ],
                    "nav_series": nav_s,
                    "generated_at": "2026-01-12T10:00:00+08:00",
                }

            bt1 = _make_bt(
                "bt_a_v1_1x",
                "strat_v1",
                "标准20股",
                "multifactor",
                {"max_positions": 20, "rebalance_every_n_days": 5, "use_ema_timing": False},
                26.0,
                16.5,
                1.45,
                10.0,
                0.0025,
            )
            bt1_2x = _make_bt(
                "bt_a_v1_2x",
                "strat_v1",
                "标准20股",
                "multifactor",
                {"max_positions": 20, "rebalance_every_n_days": 5, "use_ema_timing": False},
                23.2,
                17.1,
                1.30,
                20.0,
                0.0022,
            )
            bt2 = _make_bt(
                "bt_a_v2_1x",
                "strat_v2",
                "均线控仓",
                "multifactor",
                {"max_positions": 20, "rebalance_every_n_days": 5, "use_ema_timing": True, "ema_window": 120},
                19.5,
                9.8,
                1.52,
                10.0,
                0.0018,
            )
            bt3 = _make_bt(
                "bt_a_v3_1x",
                "strat_v3",
                "日频旧版",
                "multifactor",
                {"max_positions": 10, "rebalance_every_n_days": 1, "use_ema_timing": False},
                11.0,
                28.0,
                0.62,
                10.0,
                0.0009,
            )
            bt_rot = _make_bt(
                "bt_rot_1x",
                "strat_rot",
                "行业轮动示例",
                "timing_rotation",
                {"max_positions": 5, "rebalance_every_n_days": 10, "benchmark_index": "000300.SH"},
                18.0,
                14.0,
                1.20,
                10.0,
                0.0016,
            )
            smeta_map = {
                "strat_v1": {"name": "标准20股", "category": "multifactor", "factors": ["f_val", "f_mom"]},
                "strat_v2": {"name": "均线控仓", "category": "multifactor", "factors": ["f_val", "f_mom"]},
                "strat_v3": {"name": "日频旧版", "category": "multifactor", "factors": ["f_val", "f_mom"]},
                "strat_rot": {"name": "行业轮动示例", "category": "timing_rotation", "factors": ["f_trend"]},
            }
            for b in (bt1, bt1_2x, bt2, bt3, bt_rot):
                export_backtest_report(settings, b, strategy_meta=smeta_map[b["strategy_id"]], overwrite=True)

            hub_exp = export_backtest_hub(
                settings,
                backtests=[bt1, bt1_2x, bt2, bt3, bt_rot],
                multifactor_studies=[],
                strategy_meta=smeta_map,
            )
            self.assertEqual(hub_exp.family_pages_count, 2)
            self.assertEqual(hub_exp.category_pages_count, 2)

            fam_path = root / "data" / "backtests" / "families" / "alpha_series.html"
            cat_mf_path = root / "data" / "backtests" / "categories" / "multifactor.html"
            cat_rot_path = root / "data" / "backtests" / "categories" / "timing_rotation.html"
            self.assertTrue(fam_path.is_file())
            self.assertTrue(cat_mf_path.is_file())
            self.assertTrue(cat_rot_path.is_file())

            ctx = build_sanitize_context(settings, include_account_amounts=False)

            # 校验策略家族专页：统一6项名片、全变体优缺点对照表（含核心+对照+淘汰）、2x压测、SVG叠加图、零外链、零泄漏
            fam_html = fam_path.read_text(encoding="utf-8")
            self.assertEqual(find_leaks(fam_html, ctx), [])
            self.assertIn('data-spec-card="unified"', fam_html)
            self.assertLess(fam_html.index("</header>"), fam_html.index('id="sec-spec-card"'))
            self.assertIn("母框架采用等权复合打分与缓冲区降换手", fam_html)
            self.assertIn("标准20股主力", fam_html)
            self.assertIn("均线控仓对照", fam_html)
            self.assertIn("日频高频旧版", fam_html)
            self.assertIn("row-retired", fam_html)
            self.assertIn("已淘汰", fam_html)
            self.assertIn("增加EMA120大盘择时与40%保底仓位", fam_html)
            self.assertIn("强趋势单边牛市踏空弹性", fam_html)
            self.assertIn("2×滑点(20bp)", fam_html)
            self.assertIn('href="../reports/bt_a_v1_1x.html">查看详报 →</a>', fam_html)
            self.assertIn('href="../categories/multifactor.html"', fam_html)
            self.assertIn('id="sec-family-overlay"', fam_html)
            self.assertIn('data-sync-group="fam-nav-dd"', fam_html)
            ov_charts = [
                json.loads(m)
                for m in re.findall(r'<script type="application/json" class="chart-data">(.*?)</script>', fam_html, re.S)
            ]
            self.assertEqual(len(ov_charts), 2)
            self.assertEqual(len(ov_charts[0]["series"]), 3)
            parser_fam = _SectionAndAssetParser()
            parser_fam.feed(fam_html)
            self.assertEqual(parser_fam.external_urls, [])

            # 校验大分类独立总览页：简要统一名片、家族卡片、适用池子与缺点摘要、进入策略家族专页按钮、零外链、零泄漏
            cat_html = cat_mf_path.read_text(encoding="utf-8")
            self.assertEqual(find_leaks(cat_html, ctx), [])
            self.assertIn('class="spec-card spec-card-compact"', cat_html)
            self.assertLess(cat_html.index("</header>"), cat_html.index('id="sec-spec-card"'))
            self.assertIn("示例多因子系列", cat_html)
            self.assertIn("1. 适用池子：", cat_html)
            self.assertIn("5. 核心缺点与禁用边界：", cat_html)
            self.assertIn('href="../families/alpha_series.html">进入策略家族专页 →</a>', cat_html)
            parser_cat = _SectionAndAssetParser()
            parser_cat.feed(cat_html)
            self.assertEqual(parser_cat.external_urls, [])


class PaperNavBenchmarkAndInteractiveChartTests(unittest.TestCase):
    """验证模拟盘总览与单策略报告的跨建账日对齐、宽基基准叠加归一化、缺数降级、图例切换与未结算提示。"""

    def test_dashboard_and_account_report_benchmarks_launch_alignment_focus_and_degradation(self) -> None:
        from report.account_report import export_account_report
        import report.backtest_report as bt_rep_mod
        from report.backtest_report import (
            get_benchmark_bars_provider,
            register_benchmark_bars_provider,
        )

        orig_provider = get_benchmark_bars_provider()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "priv_paper_nav"
                settings = _make_settings(root)

                # 1) 早期活跃策略 A：5 个交易日（2026-11-20 .. 2026-11-26）
                init_account(settings, "strat_early", "1.0.0", initial_cash_cents=100_000_000, trading_day="2026-11-20")
                submit_order(
                    settings,
                    "strat_early",
                    "1.0.0",
                    OrderRequest("600000.SH", "buy", 50_000, "2026-11-20", reason="首日建仓"),
                    MarketQuote(price=10.0),
                )
                for day, px in (
                    ("2026-11-20", 10.0),
                    ("2026-11-23", 10.2),
                    ("2026-11-24", 10.5),
                    ("2026-11-25", 10.4),
                    ("2026-11-26", 10.8),
                ):
                    mark_to_market(settings, "strat_early", "1.0.0", day, {"600000.SH": px})

                # 2) 晚建账活跃策略 B：仅从 2026-11-24 起有 3 日快照（建账前必须为 None 不拉线）
                init_account(settings, "strat_late", "1.0.0", initial_cash_cents=100_000_000, trading_day="2026-11-24")
                submit_order(
                    settings,
                    "strat_late",
                    "1.0.0",
                    OrderRequest("000001.SZ", "buy", 50_000, "2026-11-24", reason="晚建账买入"),
                    MarketQuote(price=10.0),
                )
                for day, px in (
                    ("2026-11-24", 10.0),
                    ("2026-11-25", 10.6),
                    ("2026-11-26", 11.0),
                ):
                    mark_to_market(settings, "strat_late", "1.0.0", day, {"000001.SZ": px})

                # 3) 首日新开户 + 盘中未结算新成交策略 C：仅 2026-11-26 一条快照，2026-11-27 盘中新买未盯市
                init_account(settings, "strat_new_unsettled", "1.0.0", initial_cash_cents=100_000_000, trading_day="2026-11-26")
                mark_to_market(settings, "strat_new_unsettled", "1.0.0", "2026-11-26", {})
                submit_order(
                    settings,
                    "strat_new_unsettled",
                    "1.0.0",
                    OrderRequest("600036.SH", "buy", 20_000, "2026-11-27", reason="盘中新成交"),
                    MarketQuote(price=30.0),
                )

                # 4) 空仓归档策略 D：0 成交但有 5 日 0.00% 快照（默认应未勾选隐藏）
                init_account(settings, "strat_idle", "1.0.0", initial_cash_cents=100_000_000, trading_day="2026-11-20")
                for day in ("2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"):
                    mark_to_market(settings, "strat_idle", "1.0.0", day, {})

                # 注册只读宽基基准 provider（价格指数 000852.SH 与 000300.SH）
                bench_bars = {
                    "000852.SH": [
                        {"trade_date": "2026-11-20", "close": 5000.0},
                        {"trade_date": "2026-11-23", "close": 5050.0},
                        {"trade_date": "2026-11-24", "close": 5000.0},
                        {"trade_date": "2026-11-25", "close": 5100.0},
                        {"trade_date": "2026-11-26", "close": 5200.0},
                    ],
                    "000300.SH": [
                        {"trade_date": "2026-11-20", "close": 4000.0},
                        {"trade_date": "2026-11-23", "close": 4040.0},
                        {"trade_date": "2026-11-24", "close": 4080.0},
                        {"trade_date": "2026-11-25", "close": 4060.0},
                        {"trade_date": "2026-11-26", "close": 4120.0},
                    ],
                }
                provider_calls: list[tuple[tuple[str, ...], str, str]] = []

                def fake_bench_provider(_s, codes, sd, ed):
                    provider_calls.append((tuple(codes), sd, ed))
                    return {c: bench_bars[c] for c in codes if c in bench_bars}

                register_benchmark_bars_provider(fake_bench_provider)

                smeta = {
                    "strat_early": {"name": "早期多日策略"},
                    "strat_late": {"name": "晚建账多日策略"},
                    "strat_new_unsettled": {"name": "首日未结算策略"},
                    "strat_idle": {"name": "空仓观察策略"},
                }

                # A) 验证模拟盘总览看板（dashboard.py）
                dash_exp = export_dashboard(
                    settings,
                    now=datetime(2026, 11, 27, 10, 0, tzinfo=SHANGHAI),
                    strategy_meta=smeta,
                )
                self.assertTrue(provider_calls, msg="应通过 benchmark_bars_provider 读取宽基基准")
                dash_html = dash_exp.html_path.read_text(encoding="utf-8")

                # 顶部未结算提醒与图例标注
                self.assertIn("盘中未结算提醒（含今日新成交·待盘后盯市）", dash_html)
                self.assertIn("首日未结算策略 v1.0.0", dash_html)
                self.assertIn("含今日新成交·待盘后盯市", dash_html)
                self.assertIn("跨策略因上线日期不同，精确超额以各单策略累计报告为准", dash_html)
                # 基准图例含对齐起止日与累计涨跌：000852.SH 5000->5200 (+4.00%), 000300.SH 4000->4120 (+3.00%)
                self.assertIn("中证1000 000852.SH", dash_html)
                self.assertIn("(自 2026-11-20 起 +4.00%)", dash_html)
                self.assertIn("沪深300 000300.SH", dash_html)
                self.assertIn("(自 2026-11-20 起 +3.00%)", dash_html)

                m_dash = re.search(r'<script type="application/json" class="chart-data">(.*?)</script>', dash_html, re.S)
                self.assertIsNotNone(m_dash)
                dash_payload = json.loads(m_dash.group(1))
                self.assertEqual(
                    dash_payload["x_labels"],
                    ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"],
                )
                s_by_key = {s["series_key"]: s for s in dash_payload["series"]}

                # 晚建账策略建账前严格为 None（不强行拉到 2026-11-20 起点）
                late_vals = s_by_key["account:strat_late__v1.0.0"]["values"]
                self.assertIsNone(late_vals[0])
                self.assertIsNone(late_vals[1])
                self.assertIsNotNone(late_vals[2])
                self.assertNotIn("visible", s_by_key["account:strat_late__v1.0.0"])  # 默认开启

                # 首日未结算账户仅最后一天有值，默认未勾选隐藏，且 SVG 组内无 polyline（不拉横线）
                new_s = s_by_key["account:strat_new_unsettled__v1.0.0"]
                self.assertEqual(new_s["values"][:4], [None, None, None, None])
                self.assertEqual(new_s["values"][4], 1.0)
                self.assertFalse(new_s.get("visible", True))
                m_new_grp = re.search(
                    r'<g class="([^"]+)"[^>]*data-series-key="account:strat_new_unsettled__v1\.0\.0"[^>]*>(.*?)</g>',
                    dash_html,
                    re.S,
                )
                self.assertIsNotNone(m_new_grp)
                self.assertIn("is-hidden", m_new_grp.group(1))
                self.assertNotIn("<polyline", m_new_grp.group(2))
                self.assertIn("<circle", m_new_grp.group(2))

                # 空仓归档策略默认未勾选隐藏
                self.assertFalse(s_by_key["account:strat_idle__v1.0.0"].get("visible", True))

                # 晚建账策略 polyline 首点 X 严格位于 2026-11-24（大于左边界 pad_left=68）
                m_late_grp = re.search(
                    r'<g class="[^"]+"[^>]*data-series-key="account:strat_late__v1\.0\.0"[^>]*>(.*?)</g>',
                    dash_html,
                    re.S,
                )
                self.assertIsNotNone(m_late_grp)
                m_late_poly = re.search(r'<polyline[^>]*points="([^"]+)"', m_late_grp.group(1))
                self.assertIsNotNone(m_late_poly)
                late_first_x = float(m_late_poly.group(1).split()[0].split(",")[0])
                self.assertGreater(late_first_x, 400.0)

                # 中证1000 默认开启，沪深300 默认未勾选（可选切换），均按主轴首日 2026-11-20 归一化为 1.0
                self.assertNotIn("visible", s_by_key["bench:000852.SH"])
                self.assertEqual(s_by_key["bench:000852.SH"]["values"][0], 1.0)
                self.assertAlmostEqual(s_by_key["bench:000852.SH"]["values"][-1], 1.04, places=4)
                self.assertFalse(s_by_key["bench:000300.SH"].get("visible", True))
                self.assertEqual(s_by_key["bench:000300.SH"]["values"][0], 1.0)
                self.assertAlmostEqual(s_by_key["bench:000300.SH"]["values"][-1], 1.03, places=4)

                # 零外链与零泄漏
                parser_d = _SectionAndAssetParser()
                parser_d.feed(dash_html)
                self.assertEqual(parser_d.external_urls, [])

                # B) 验证单策略累计模拟盘报告（account_report.py）按自身首条净值日 2026-11-24 归一化基准
                acc_late_path = root / "reports" / "accounts" / "strat_late__v1.0.0.html"
                self.assertTrue(acc_late_path.is_file())
                acc_late_html = acc_late_path.read_text(encoding="utf-8")
                m_acc = re.search(r'<script type="application/json" class="chart-data">(.*?)</script>', acc_late_html, re.S)
                self.assertIsNotNone(m_acc)
                acc_payload = json.loads(m_acc.group(1))
                self.assertEqual(acc_payload["x_labels"], ["2026-11-24", "2026-11-25", "2026-11-26"])
                acc_s = {s["series_key"]: s for s in acc_payload["series"]}
                self.assertEqual(acc_s["account:strat_late__v1.0.0"]["role"], "strategy")
                self.assertEqual(acc_s["bench:000852.SH"]["role"], "benchmark")
                self.assertEqual(acc_s["bench:000300.SH"]["role"], "benchmark")
                # 000852.SH 从 2026-11-24(5000) -> 2026-11-26(5200) = 1.0400 (+4.00%)
                self.assertEqual(acc_s["bench:000852.SH"]["values"][0], 1.0)
                self.assertAlmostEqual(acc_s["bench:000852.SH"]["values"][-1], 1.04, places=4)
                # 000300.SH 从 2026-11-24(4080) -> 2026-11-26(4120) = 1.009804 (+0.98%)
                self.assertEqual(acc_s["bench:000300.SH"]["values"][0], 1.0)
                self.assertAlmostEqual(acc_s["bench:000300.SH"]["values"][-1], round(4120.0 / 4080.0, 6), places=5)
                self.assertIn("(自 2026-11-24 起 +4.00%)", acc_late_html)
                self.assertIn("(自 2026-11-24 起 +0.98%)", acc_late_html)
                self.assertIn("相对 中证1000 累计超额", acc_late_html)
                self.assertIn("沪深300", acc_late_html)

                parser_a = _SectionAndAssetParser()
                parser_a.feed(acc_late_html)
                self.assertEqual(parser_a.external_urls, [])

                # C) 验证本地缺少基准指数数据时优雅降级不报错、显式提示缺失、绝不静默填零
                register_benchmark_bars_provider(lambda _s, _codes, _sd, _ed: {})
                dash_deg = export_dashboard(
                    settings,
                    output_path=root / "reports" / "dash_no_bench.html",
                    sync_account_reports=False,
                    now=datetime(2026, 11, 27, 10, 5, tzinfo=SHANGHAI),
                    strategy_meta=smeta,
                )
                dash_deg_html = dash_deg.html_path.read_text(encoding="utf-8")
                self.assertIn("宽基基准缺数提示", dash_deg_html)
                self.assertIn("绝不静默填零", dash_deg_html)
                self.assertNotIn("bench:000852.SH", dash_deg_html)

                acc_deg = export_account_report(
                    settings,
                    "strat_late",
                    "1.0.0",
                    output_path=root / "reports" / "accounts" / "strat_late_nobench.html",
                    now=datetime(2026, 11, 27, 10, 5, tzinfo=SHANGHAI),
                    strategy_meta=smeta["strat_late"],
                )
                acc_deg_html = acc_deg.html_path.read_text(encoding="utf-8")
                self.assertIn("缺基准数据", acc_deg_html)
                self.assertIn("宽基基准缺数提示", acc_deg_html)
                self.assertIn("绝不静默填零", acc_deg_html)
                self.assertNotIn("bench:000852.SH", acc_deg_html)
        finally:
            bt_rep_mod._BENCHMARK_BARS_PROVIDER = orig_provider


class ReportLayoutReadableFilenameAndDenoisingTests(unittest.TestCase):
    """覆盖 [report] by_date 分日归档、中文易读文件名、_第2版 冲突递增、机器索引与 <meta> 回退及 hide_technical_ids 降噪。"""

    def _make_plan(
        self,
        *,
        strategy_id: str,
        strategy_name: str,
        strategy_version: str = "1.0.0",
        stage: str = "draft",
        as_of_date: str = "2026-11-26",
        generated_at: datetime | None = None,
    ) -> PlanResult:
        return PlanResult(
            strategy_id=strategy_id,
            strategy_name=strategy_name,
            strategy_version=strategy_version,
            strategy_sha256="a" * 64,
            stage=stage,
            as_of_date=as_of_date,
            generated_at=generated_at or datetime(2026, 11, 26, 15, 20, tzinfo=SHANGHAI),
            universe_count=100,
            candidates=[
                CandidateItem(
                    symbol="000001.SZ",
                    name="演示银行",
                    score=88.5,
                    action="consider",
                    reference_price=12.30,
                    max_entry_price=12.60,
                    target_weight_pct=20.0,
                    entry_condition="开盘价不高于最高可接受价",
                    summary="动量与量能达标",
                    checks=[
                        _make_check("20日收益", "passed", 12.5, ">= 5%", "%", "趋势强"),
                    ],
                )
            ],
            rejected_summary=[RejectedSummary(reason="流动性不足", count=99)],
            params={"top_n": 5},
            data_sources={"daily_bars": "local_history"},
        )

    def test_by_date_readable_filenames_confirm_windows_sanitization_and_version_suffix(self) -> None:
        from report.report_index import META_RUN_ID_NAME, load_report_index

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _make_settings(
                root,
                config={
                    "report": {
                        "daily_layout": "by_date",
                        "daily_subdir": "每日研报",
                        "accounts_subdir": "账户档案",
                        "filename_style": "readable",
                        "hide_technical_ids": False,
                    }
                },
            )
            # 策略名称特意含 Windows 非法字符，验证自动清洗
            dirty_name = '演示:策略/测试*?"<>|'
            p_draft_1 = self._make_plan(
                strategy_id="demo_win_clean",
                strategy_name=dirty_name,
                stage="draft",
                generated_at=datetime(2026, 11, 26, 15, 10, tzinfo=SHANGHAI),
            )
            p_draft_2 = self._make_plan(
                strategy_id="demo_win_clean",
                strategy_name=dirty_name,
                stage="draft",
                generated_at=datetime(2026, 11, 26, 15, 20, tzinfo=SHANGHAI),
            )
            p_draft_3 = self._make_plan(
                strategy_id="demo_win_clean",
                strategy_name=dirty_name,
                stage="draft",
                generated_at=datetime(2026, 11, 26, 15, 30, tzinfo=SHANGHAI),
            )
            run_d1 = archive_plan(settings, p_draft_1)
            run_d2 = archive_plan(settings, p_draft_2)
            run_d3 = archive_plan(settings, p_draft_3)

            exp_d1 = export_report(settings, run_d1.run_id)
            exp_d2 = export_report(settings, run_d2.run_id)
            exp_d3 = export_report(settings, run_d3.run_id)

            expected_dir = settings.path("reports") / "每日研报" / "2026-11-26"
            self.assertEqual(exp_d1.html_path.parent, expected_dir)
            self.assertEqual(exp_d1.html_path.name, "盘后初选_演示_策略_测试.html")
            self.assertEqual(exp_d2.html_path.name, "盘后初选_演示_策略_测试_第2版.html")
            self.assertEqual(exp_d3.html_path.name, "盘后初选_演示_策略_测试_第3版.html")
            for illegal_ch in '<>:"/\\|?*':
                self.assertNotIn(illegal_ch, exp_d1.html_path.name)

            # 验证 <meta name="quant-run-id"> 与共享顶栏（嵌套目录内仍自动渲染）
            html_d1 = exp_d1.html_path.read_text(encoding="utf-8")
            self.assertIn(f'<meta name="{META_RUN_ID_NAME}" content="{run_d1.run_id}">', html_d1)
            self.assertIn('class="site-nav"', html_d1)

            # 验证 confirm 按 schedule.confirm 细化阶段中文名
            for win, expected_stage in (
                ("post_auction_0926", "早盘复核"),
                ("pre_close_1450", "尾盘复核"),
                ("pre_open_auction", "交易前复核"),
                (None, "交易前复核"),
            ):
                sid = f"demo_cfm_{win or 'none'}"
                p_cfm = self._make_plan(
                    strategy_id=sid,
                    strategy_name="演示复核策略",
                    stage="confirm",
                    generated_at=datetime(2026, 11, 26, 9, 27, tzinfo=SHANGHAI),
                )
                r_cfm = archive_plan(settings, p_cfm)
                exp_cfm = export_report(
                    settings,
                    r_cfm.run_id,
                    strategy_meta={"schedule": {"confirm": win}} if win is not None else None,
                )
                self.assertEqual(exp_cfm.html_path.parent, expected_dir)
                self.assertTrue(
                    exp_cfm.html_path.name.startswith(f"{expected_stage}_演示复核策略"),
                    msg=f"confirm_window={win!r} 实际文件名: {exp_cfm.html_path.name}",
                )

            # 验证 .report_index.json 原子落盘并包含全部 runs 映射
            idx_path = settings.path("reports") / ".report_index.json"
            self.assertTrue(idx_path.is_file())
            idx = load_report_index(settings.path("reports"))
            self.assertEqual(idx["runs"][run_d1.run_id], "每日研报/2026-11-26/盘后初选_演示_策略_测试.html")
            self.assertEqual(idx["runs"][run_d2.run_id], "每日研报/2026-11-26/盘后初选_演示_策略_测试_第2版.html")
            self.assertEqual(idx["runs"][run_d3.run_id], "每日研报/2026-11-26/盘后初选_演示_策略_测试_第3版.html")

    def test_account_report_readable_filenames_and_multi_version_disambiguation(self) -> None:
        from report.account_report import export_account_report, export_all_account_reports
        from report.report_index import META_ACCOUNT_ID_NAME, load_report_index

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _make_settings(
                root,
                config={
                    "report": {
                        "daily_layout": "by_date",
                        "accounts_subdir": "账户档案",
                        "filename_style": "readable",
                    }
                },
            )
            init_account(settings, "demo_multi_ver", "1.0.0")
            meta_map = {"demo_multi_ver": {"id": "demo_multi_ver", "name": "演示版本策略"}}

            # 单版本时使用简洁中文名 {策略中文名}.html
            exp_v1 = export_account_report(
                settings,
                "demo_multi_ver",
                "1.0.0",
                strategy_meta=meta_map["demo_multi_ver"],
            )
            self.assertEqual(exp_v1.html_path, settings.path("reports") / "账户档案" / "演示版本策略.html")
            html_v1 = exp_v1.html_path.read_text(encoding="utf-8")
            self.assertIn(f'<meta name="{META_ACCOUNT_ID_NAME}" content="demo_multi_ver__v1.0.0">', html_v1)

            # 新增同策略 2.0.0 版本后，全量刷新自动附 _v{version} 区分且清理旧的未带版本文件
            init_account(settings, "demo_multi_ver", "2.0.0")
            exported_all = export_all_account_reports(settings, strategy_meta_map=meta_map)
            by_aid = {e.account_id: e for e in exported_all}
            self.assertEqual(by_aid["demo_multi_ver__v1.0.0"].html_filename, "演示版本策略_v1.0.0.html")
            self.assertEqual(by_aid["demo_multi_ver__v2.0.0"].html_filename, "演示版本策略_v2.0.0.html")
            self.assertTrue(by_aid["demo_multi_ver__v1.0.0"].html_path.is_file())
            self.assertTrue(by_aid["demo_multi_ver__v2.0.0"].html_path.is_file())
            self.assertFalse((settings.path("reports") / "账户档案" / "演示版本策略.html").exists())

            idx = load_report_index(settings.path("reports"))
            self.assertEqual(idx["accounts"]["demo_multi_ver__v1.0.0"], "账户档案/演示版本策略_v1.0.0.html")
            self.assertEqual(idx["accounts"]["demo_multi_ver__v2.0.0"], "账户档案/演示版本策略_v2.0.0.html")

    def test_report_index_and_meta_fallback_with_legacy_files(self) -> None:
        from report.account_report import (
            build_account_report_data,
            export_account_report,
            scan_account_report_files,
        )
        from report.report_index import (
            resolve_account_report_path,
            scan_account_reports,
            scan_run_reports,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            settings = _make_settings(
                root,
                config={
                    "report": {
                        "daily_layout": "by_date",
                        "daily_subdir": "每日研报",
                        "accounts_subdir": "账户档案",
                        "filename_style": "readable",
                    }
                },
            )
            # 1) 导出新版可读文件名单日研报 + 账户报告（写入 .report_index.json 与 <meta>）
            init_account(settings, "demo_indexed", "1.0.0")
            run_new = archive_plan(
                settings,
                self._make_plan(strategy_id="demo_indexed", strategy_name="演示索引策略", stage="draft"),
            )
            exp_new_run = export_report(settings, run_new.run_id)
            exp_new_acc = export_account_report(
                settings,
                "demo_indexed",
                "1.0.0",
                strategy_meta={"id": "demo_indexed", "name": "演示索引策略"},
            )

            # 2) 放入传统命名（无 <meta>、未登记索引）的存量单日研报与账户页
            init_account(settings, "demo_legacy", "1.0.0")
            run_leg = archive_plan(
                settings,
                self._make_plan(
                    strategy_id="demo_legacy",
                    strategy_name="演示存量策略",
                    stage="draft",
                    generated_at=datetime(2026, 11, 25, 15, 10, tzinfo=SHANGHAI),
                    as_of_date="2026-11-25",
                ),
            )
            legacy_run_file = settings.path("reports") / f"{run_leg.run_id}.html"
            legacy_run_file.write_text("<!doctype html><html><body>legacy run</body></html>", encoding="utf-8")
            legacy_acc_dir = settings.path("reports") / "accounts"
            legacy_acc_dir.mkdir(parents=True, exist_ok=True)
            legacy_acc_file = legacy_acc_dir / "demo_legacy__v1.0.0.html"
            legacy_acc_file.write_text("<!doctype html><html><body>legacy account</body></html>", encoding="utf-8")

            reports_dir = settings.path("reports")
            # A) 有 .report_index.json 时：同时命中索引项与存量未索引文件
            runs_with_idx = scan_run_reports(reports_dir)
            self.assertEqual(runs_with_idx[run_new.run_id], "每日研报/2026-11-26/盘后初选_演示索引策略.html")
            self.assertEqual(runs_with_idx[run_leg.run_id], f"{run_leg.run_id}.html")

            accs_with_idx = scan_account_reports(reports_dir, accounts_dir=reports_dir / "账户档案")
            self.assertEqual(accs_with_idx["demo_indexed__v1.0.0"], "账户档案/演示索引策略.html")
            self.assertEqual(accs_with_idx["demo_legacy__v1.0.0"], "accounts/demo_legacy__v1.0.0.html")
            self.assertEqual(resolve_account_report_path(settings, "demo_indexed__v1.0.0"), exp_new_acc.html_path)
            self.assertEqual(resolve_account_report_path(settings, "demo_legacy__v1.0.0"), legacy_acc_file)

            # B) 删除 .report_index.json：自动回退递归扫描 <meta> 与传统文件名，100% 找回全部文件
            (reports_dir / ".report_index.json").unlink()
            runs_no_idx = scan_run_reports(reports_dir)
            self.assertEqual(runs_no_idx[run_new.run_id], "每日研报/2026-11-26/盘后初选_演示索引策略.html")
            self.assertEqual(runs_no_idx[run_leg.run_id], f"{run_leg.run_id}.html")

            accs_no_idx = scan_account_reports(reports_dir, accounts_dir=reports_dir / "账户档案")
            self.assertEqual(accs_no_idx["demo_indexed__v1.0.0"], "账户档案/演示索引策略.html")
            self.assertEqual(accs_no_idx["demo_legacy__v1.0.0"], "accounts/demo_legacy__v1.0.0.html")
            self.assertEqual(
                scan_account_report_files(reports_dir / "账户档案", reports_dir=reports_dir)["demo_indexed__v1.0.0"],
                "演示索引策略.html",
            )
            self.assertEqual(resolve_account_report_path(settings, "demo_indexed__v1.0.0"), exp_new_acc.html_path)
            self.assertEqual(resolve_account_report_path(settings, "demo_legacy__v1.0.0"), legacy_acc_file)

            # C) 校验 dashboard 与 account_report 均能自动解析相对跳转链接
            dash_data = build_dashboard_data(settings)
            run_href_map = {r["run_id"]: r["report_filename"] for r in dash_data["runs"]}
            self.assertEqual(run_href_map[run_new.run_id], "每日研报/2026-11-26/盘后初选_演示索引策略.html")
            self.assertEqual(run_href_map[run_leg.run_id], f"{run_leg.run_id}.html")

            acc_data = build_account_report_data(
                settings,
                "demo_indexed",
                "1.0.0",
                report_dir=exp_new_acc.html_path.parent,
            )
            self.assertEqual(
                acc_data["runs"][0]["report_href"],
                "../每日研报/2026-11-26/盘后初选_演示索引策略.html",
            )
            self.assertTrue((exp_new_acc.html_path.parent / acc_data["runs"][0]["report_href"]).resolve() == exp_new_run.html_path)

    def test_hide_technical_ids_dashboard_account_daily_and_chat_summary_with_find_leaks(self) -> None:
        from report.account_report import export_account_report
        from report.report_index import short_batch_id

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            secret_tok = "tok_demo_secret_xyz987654"
            cfg = {
                "paths": {
                    "data": "_system/data",
                    "runs": "_system/runs",
                    "accounts": "_system/accounts",
                    "reports": "每日报告/总览",
                },
                "report": {
                    "daily_layout": "by_date",
                    "daily_subdir": "每日研报",
                    "accounts_subdir": "账户档案",
                    "filename_style": "readable",
                    "hide_technical_ids": True,
                },
            }
            for sub in ("factors", "strategies", "_system/data", "_system/runs", "_system/accounts", "每日报告/总览"):
                (root / sub).mkdir(parents=True, exist_ok=True)
            settings = Settings(root=root, config=cfg, _credentials={"TUSHARE_TOKEN": secret_tok})

            sid = "demo_denoise_strat"
            sname = "演示降噪策略"
            sver = "1.0.0"
            aid = f"{sid}__v{sver}"

            init_account(settings, sid, sver, trading_day="2026-11-25")
            submit_order(
                settings,
                sid,
                sver,
                OrderRequest("000001.SZ", "buy", 1000, "2026-11-26"),
                MarketQuote(price=12.30, limit_up=13.53, limit_down=11.07),
                now=datetime(2026, 11, 26, 9, 35, tzinfo=SHANGHAI),
            )
            mark_to_market(
                settings,
                sid,
                sver,
                "2026-11-26",
                {"000001.SZ": 12.60},
                now=datetime(2026, 11, 26, 15, 5, tzinfo=SHANGHAI),
            )
            run = archive_plan(
                settings,
                self._make_plan(strategy_id=sid, strategy_name=sname, strategy_version=sver, stage="draft"),
            )
            short_id = short_batch_id(run.run_id)
            smeta = {sid: {"id": sid, "name": sname}}

            exp_daily = export_report(settings, run.run_id)
            exp_acc = export_account_report(settings, sid, sver, strategy_meta=smeta[sid])
            exp_dash = export_dashboard(settings, strategy_meta=smeta, sync_account_reports=False)

            # 1) 看板：下拉框只显示策略中文名；表格去掉 <code>strategy_id</code> 英文副行（保留 data-search 与 title）；运行表显示 #xxxxxxxx
            dash_html = exp_dash.html_path.read_text(encoding="utf-8")
            self.assertIn(f'<option value="{sid}">{sname}</option>', dash_html)
            self.assertNotIn(f'<code>{sid}</code>', dash_html)
            self.assertIn(f'title="{sid} · v{sver}"', dash_html)
            self.assertIn(f'data-search="', dash_html)
            self.assertIn(f'title="完整归档编号：{run.run_id}">{short_id}</code>', dash_html)
            self.assertNotIn(f'<td><code>{run.run_id}</code></td>', dash_html)

            # 2) 单策略累计模拟盘报告：历次操作单表显示短批次码 #xxxxxxxx，悬停显示完整 run_id
            acc_html = exp_acc.html_path.read_text(encoding="utf-8")
            self.assertIn(f'title="完整归档编号：{run.run_id}">{short_id}</code>', acc_html)
            self.assertNotIn(f'<code>{run.run_id}</code>', acc_html)

            # 3) 单日研报：第 1.2 节账户标识改显示策略中文名与版本号，原始 account_id 仅保留在末尾“原始证据附录”
            daily_html = exp_daily.html_path.read_text(encoding="utf-8")
            sec1_start = daily_html.index('id="sec-1"')
            sec2_start = daily_html.index('id="sec-2"')
            sec1_html = daily_html[sec1_start:sec2_start]
            self.assertIn(f"<dt>账户标识</dt><dd>{sname} · v{sver}</dd>", sec1_html)
            self.assertNotIn(aid, sec1_html)

            app_start = daily_html.index('id="sec-appendix"')
            self.assertNotIn(aid, daily_html[:app_start])
            self.assertIn(aid, daily_html[app_start:])

            # 4) 对话摘要：hide_technical_ids=True 隐藏 strategy_id/长 run_id/account_id 并输出易读相对路径；脱敏零泄漏
            chat_clean = exp_daily.chat_summary
            self.assertIn(sname, chat_clean)
            self.assertNotIn(sid, chat_clean)
            self.assertNotIn(run.run_id, chat_clean)
            self.assertNotIn(aid, chat_clean)
            self.assertIn(short_id, chat_clean)
            self.assertIn("每日报告/总览/每日研报/2026-11-26/盘后初选_演示降噪策略.html", chat_clean)

            # 向后兼容：显式 hide_technical_ids=False 时恢复旧格式；compact=True 同时支持 hide_technical_ids=True
            bundle = build_report_bundle(settings, run.run_id)
            chat_legacy = render_chat_summary(bundle, report_filename=exp_daily.rel_path, hide_technical_ids=False)
            self.assertIn(f"（{sid} v{sver}）", chat_legacy)
            self.assertIn(run.run_id, chat_legacy)
            self.assertIn(aid, chat_legacy)

            chat_compact_clean = render_chat_summary(bundle, compact=True, hide_technical_ids=True)
            self.assertIn(sname, chat_compact_clean)
            self.assertNotIn(sid, chat_compact_clean)
            self.assertNotIn(aid, chat_compact_clean)

            # find_leaks 脱敏校验（单日脱敏研报 + 对话摘要）
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            self.assertEqual(find_leaks(daily_html, ctx), [])
            self.assertEqual(find_leaks(chat_clean, ctx), [])
            self.assertEqual(find_leaks(chat_compact_clean, ctx), [])


if __name__ == "__main__":
    unittest.main()
