"""多期战绩脱敏导出器与独立公开静态展示站生成器离线单元测试。"""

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
from unittest.mock import patch

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI
from core.models import (
    CandidateItem,
    CheckEvidence,
    DataResult,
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
from report.builder import ACCOUNT_DISCLAIMER
from report.sanitize import ReportError, build_sanitize_context
import report.site_export as site_export
from report.site_export import (
    DEFAULT_GIT_USER_EMAIL,
    DEFAULT_GIT_USER_NAME,
    DEFAULT_PUBLIC_SITE_DIR,
    DEFAULT_PUBLIC_SITE_TITLE,
    PRIVATE_REDACTED_LABEL,
    commit_public_site,
    compute_max_drawdown_pct,
    export_public_site,
    parse_public_site_config,
    render_nav_svg,
    scan_site_file_leaks,
)


def _make_settings(
    root: Path,
    *,
    config: dict | None = None,
    env_text: str | None = None,
    credentials: dict[str, str] | None = None,
) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    if env_text is not None:
        (root / ".env").write_text(env_text, encoding="utf-8")
    return Settings(root=root, config=config or {}, _credentials=credentials or {})


def _write_strategy_stub(
    directory: Path,
    *,
    strategy_id: str,
    name: str,
    version: str,
    visibility: str,
    description: str = "测试策略说明",
    params: dict | None = None,
    extra_code: str = "",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    code = (
        f"META = {{\n"
        f"    'id': {strategy_id!r},\n"
        f"    'name': {name!r},\n"
        f"    'version': {version!r},\n"
        f"    'visibility': {visibility!r},\n"
        f"    'params': {params or {}!r},\n"
        f"    'description': {description!r},\n"
        f"}}\n"
        f"{extra_code}\n"
    )
    file_path = directory / f"{strategy_id}.py"
    file_path.write_text(code, encoding="utf-8")
    return file_path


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
        as_of=datetime(2026, 11, 25, 15, 0, tzinfo=SHANGHAI),
    )


def _make_plan(
    *,
    strategy_id: str,
    strategy_name: str,
    version: str = "1.0.0",
    stage: str = "draft",
    as_of_date: str = "2026-11-24",
    params: dict | None = None,
    candidates: list[CandidateItem] | None = None,
    rejected_summary: list[RejectedSummary] | None = None,
    universe_count: int = 10,
    gaps: list[Gap] | None = None,
    notes: list[str] | None = None,
    source_draft_date: str | None = None,
) -> PlanResult:
    cands = (
        candidates
        if candidates is not None
        else [
            CandidateItem(
                symbol="600000.SH",
                name="浦发银行",
                action="consider",
                score=11.0,
                summary="量价动量满足公开规则",
                checks=(
                    _make_check("20日均成交额", "passed", 2.5e8, ">= 100000000", "CNY", "成交额 2.50 亿元"),
                ),
                entry_condition="<= 10.30",
                max_entry_price=10.30,
                target_weight_pct=20.0,
                exit_rules=("亏损 -6% 止损",),
                reference_price=10.0,
            ),
        ]
    )
    rejs = (
        rejected_summary
        if rejected_summary is not None
        else [RejectedSummary(reason="未通过流动性门槛", count=max(0, universe_count - len(cands)))]
    )
    return PlanResult(
        strategy_id=strategy_id,
        strategy_name=strategy_name,
        strategy_version=version,
        strategy_sha256="a" * 64,
        stage=stage,
        as_of_date=as_of_date,
        generated_at=datetime(2026, 11, 24, 15, 30, tzinfo=SHANGHAI),
        params=params if params is not None else {"max_positions": 5, "stop_loss_pct": -6.0},
        universe_count=universe_count,
        candidates=cands,
        rejected_summary=rejs,
        data_sources={"daily_bars": "local_history", "stock_list": "fuyao"},
        gaps=gaps or [],
        notes=notes or ["策略执行完成"],
        source_draft_date=source_draft_date,
    )


class _StrictOfflineHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.external_urls: list[str] = []
        self.svg_count = 0
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if attr_map.get("id"):
            self.ids.add(str(attr_map["id"]))
        if tag.lower() == "svg":
            self.svg_count += 1
        if tag.lower() == "a" and attr_map.get("href"):
            self.links.append(str(attr_map["href"]))
        for key in ("src", "href", "data", "poster", "action", "srcset"):
            val = attr_map.get(key)
            if val and val.strip().lower().startswith(("http://", "https://", "//")):
                self.external_urls.append(f"{tag}[{key}]={val}")


class PublicSiteConfigTests(unittest.TestCase):
    def test_parse_config_defaults_toml_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            priv_root = Path(tmp) / "priv_ws"
            cfg_site = Path(tmp) / "cfg_public_site"
            override_site = Path(tmp) / "override_public_site"

            # 无 [report.public_site] 时返回默认值
            s_empty = _make_settings(priv_root)
            c_default = parse_public_site_config(s_empty)
            self.assertEqual(c_default.site_dir, DEFAULT_PUBLIC_SITE_DIR.resolve())
            self.assertEqual(c_default.title, DEFAULT_PUBLIC_SITE_TITLE)
            self.assertEqual(c_default.include_private_ids, ())
            self.assertEqual(c_default.base_url, "")

            # 从 settings.config['report']['public_site'] 解析
            s_cfg = _make_settings(
                priv_root,
                config={
                    "report": {
                        "public_site": {
                            "site_dir": str(cfg_site),
                            "title": "自定义公开战绩站",
                            "include_private_ids": ["priv_a", "priv_a", "priv_b"],
                            "base_url": "/quant-public/",
                        }
                    }
                },
            )
            c_parsed = parse_public_site_config(s_cfg)
            self.assertEqual(c_parsed.site_dir, cfg_site.resolve())
            self.assertEqual(c_parsed.title, "自定义公开战绩站")
            self.assertEqual(c_parsed.include_private_ids, ("priv_a", "priv_b"))
            self.assertEqual(c_parsed.base_url, "/quant-public")

            # 函数参数覆盖配置（含显式空列表清空私仓白名单）
            c_over = parse_public_site_config(
                s_cfg,
                site_dir=override_site,
                title="覆盖标题",
                include_private_ids=[],
                base_url="",
            )
            self.assertEqual(c_over.site_dir, override_site.resolve())
            self.assertEqual(c_over.title, "覆盖标题")
            self.assertEqual(c_over.include_private_ids, ())
            self.assertEqual(c_over.base_url, "")

    def test_three_way_physical_separation_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            priv_root = Path(tmp) / "priv_ws"
            settings = _make_settings(priv_root)

            # 禁止落在源码仓或源码仓子目录
            with self.assertRaises(ReportError):
                parse_public_site_config(settings, site_dir=SOURCE_ROOT)
            with self.assertRaises(ReportError):
                parse_public_site_config(settings, site_dir=SOURCE_ROOT / "site_out")

            # 禁止落在私人目录内或包含私人目录
            with self.assertRaises(ReportError):
                parse_public_site_config(settings, site_dir=priv_root)
            with self.assertRaises(ReportError):
                parse_public_site_config(settings, site_dir=priv_root / "public_site")
            with self.assertRaises(ReportError):
                parse_public_site_config(settings, site_dir=Path(tmp))

            # 非法 include_private_ids 类型（裸字符串）
            with self.assertRaises(ReportError):
                parse_public_site_config(settings, site_dir=Path(tmp) / "ok_site", include_private_ids="priv_a")


class PublicSiteExportAndSeparationTests(unittest.TestCase):
    def test_multi_period_two_ledgers_svg_drawdown_and_offline_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            pub_dir = Path(tmp) / "pub_strats"
            site_dir = Path(tmp) / "public_site"
            settings = _make_settings(
                root,
                env_text="FUYAO_API_KEY=FY_SITE_SECRET_11223344\nTUSHARE_TOKEN=TS_SITE_SECRET_99887766\n",
            )

            _write_strategy_stub(
                pub_dir,
                strategy_id="pub_alpha",
                name="公开动量趋势策略",
                version="1.0.0",
                visibility="public",
                description="公开多期测试策略 A",
            )
            _write_strategy_stub(
                pub_dir,
                strategy_id="pub_beta",
                name="公开竞价首板策略",
                version="2.0.0",
                visibility="public",
                description="公开多期测试策略 B",
            )

            # pub_alpha v1.0.0：两期归档（draft + confirm）+ 观察复盘 + 多日净值含回撤
            draft_1 = _make_plan(
                strategy_id="pub_alpha",
                strategy_name="公开动量趋势策略",
                version="1.0.0",
                stage="draft",
                as_of_date="2026-11-20",
                candidates=[
                    CandidateItem(
                        symbol="600000.SH",
                        name="浦发银行",
                        action="consider",
                        score=12.0,
                        summary="满足门槛",
                        checks=(_make_check("20日收益", "passed", 10.0, ">= 5", "%", "动量达标"),),
                        max_entry_price=10.20,
                        target_weight_pct=20.0,
                        reference_price=10.0,
                    ),
                    CandidateItem(
                        symbol="000001.SZ",
                        name="平安银行",
                        action="consider",
                        score=9.0,
                        summary="满足门槛",
                        checks=(_make_check("20日收益", "passed", 8.0, ">= 5", "%", "动量达标"),),
                        max_entry_price=12.10,
                        target_weight_pct=20.0,
                        reference_price=12.0,
                    ),
                ],
                rejected_summary=[RejectedSummary(reason="流动性不足", count=8)],
                universe_count=10,
            )
            arch_d1 = archive_plan(settings, draft_1, run_id="20261120_pub_alpha_v1.0.0_draft_0001")

            def fake_obs_fetcher(dataset, _s, **kwargs):
                if dataset == "trade_calendar":
                    return DataResult(
                        dataset="trade_calendar",
                        source="fuyao",
                        endpoint="/cal",
                        requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                        records=[
                            {"trade_date": "2026-11-20"},
                            {"trade_date": "2026-11-23"},
                            {"trade_date": "2026-11-24"},
                            {"trade_date": "2026-11-25"},
                        ],
                    )
                return DataResult(
                    dataset="daily_bars",
                    source="local_history",
                    endpoint="/bars",
                    requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                    records=[
                        # 600000.SH: T+1 triggered (+6%), T+3 observed (-2%), T+5 pending
                        {"symbol": "600000.SH", "trade_date": "2026-11-20", "open": 10.0, "low": 9.9, "close": 10.0, "adj_factor": 1.0},
                        {"symbol": "600000.SH", "trade_date": "2026-11-23", "open": 10.1, "low": 10.0, "close": 10.6, "adj_factor": 1.0},
                        {"symbol": "600000.SH", "trade_date": "2026-11-25", "open": 9.9, "low": 9.7, "close": 9.8, "adj_factor": 1.0},
                        # 000001.SZ: T+1 not triggered (open/low > 12.10, +2.5%), T+3 missing (suspended)
                        {"symbol": "000001.SZ", "trade_date": "2026-11-20", "open": 12.0, "low": 11.9, "close": 12.0, "adj_factor": 1.0},
                        {"symbol": "000001.SZ", "trade_date": "2026-11-23", "open": 12.3, "low": 12.2, "close": 12.3, "adj_factor": 1.0},
                    ],
                )

            review_run_observations(settings, arch_d1.run_id, "2026-11-25", fetcher=fake_obs_fetcher)

            confirm_1 = _make_plan(
                strategy_id="pub_alpha",
                strategy_name="公开动量趋势策略",
                version="1.0.0",
                stage="confirm",
                as_of_date="2026-11-23",
                universe_count=2,
                candidates=draft_1.candidates,
                rejected_summary=[],
                source_draft_date="2026-11-20",
            )
            arch_c1 = archive_plan(
                settings,
                confirm_1,
                run_id="20261123_pub_alpha_v1.0.0_confirm_0002",
                source_run_id=arch_d1.run_id,
            )

            # 前向模拟账户：显著本金 876,543,200 分（8765432 元），多日净值先涨后回撤
            init_account(settings, "pub_alpha", "1.0.0", initial_cash_cents=876_543_200, trading_day="2026-11-20")
            submit_order(
                settings,
                "pub_alpha",
                "1.0.0",
                OrderRequest("600000.SH", "buy", 50_000, "2026-11-23", run_id=arch_c1.run_id),
                MarketQuote(price=10.0),
            )
            snap_d1 = mark_to_market(settings, "pub_alpha", "1.0.0", "2026-11-23", {"600000.SH": 11.5})
            snap_d2 = mark_to_market(settings, "pub_alpha", "1.0.0", "2026-11-24", {"600000.SH": 9.0})
            snap_d3 = mark_to_market(settings, "pub_alpha", "1.0.0", "2026-11-25", {"600000.SH": 10.2})

            # pub_beta v2.0.0：已建账但尚无净值快照（验证绝不重算收益率）
            init_account(settings, "pub_beta", "2.0.0", initial_cash_cents=500_000_000, trading_day="2026-11-25")

            exported = export_public_site(
                settings,
                site_dir=site_dir,
                title="多期公开战绩验证站",
                public_strategies_dir=pub_dir,
                now=datetime(2026, 11, 26, 18, 0, tzinfo=SHANGHAI),
            )

            # 文件产物齐备
            self.assertTrue(exported.index_path.is_file())
            self.assertTrue(exported.manifest_path.is_file())
            self.assertTrue(exported.readme_path.is_file())
            self.assertTrue(exported.nojekyll_path.is_file())
            self.assertEqual(len(exported.report_paths), 2)
            for rp in exported.report_paths:
                self.assertTrue(rp.is_file())

            manifest = json.loads(exported.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["title"], "多期公开战绩验证站")
            self.assertTrue(manifest["amounts_redacted"])
            self.assertEqual(manifest["summary"]["strategies_count"], 2)
            self.assertEqual(manifest["summary"]["public_strategies_count"], 2)
            self.assertEqual(manifest["summary"]["private_redacted_strategies_count"], 0)
            self.assertEqual(manifest["summary"]["accounts_count"], 2)
            self.assertEqual(manifest["summary"]["reports_count"], 2)

            # 验证两本账统计与单一事实源精确一致
            acc_map = {a["account_id"]: a for a in manifest["forward_accounts"]}
            acc_alpha = acc_map["pub_alpha__v1.0.0"]
            self.assertEqual(acc_alpha["total_return_pct"], snap_d3.total_return_pct)
            self.assertEqual(acc_alpha["latest_nav_day"], "2026-11-25")
            self.assertEqual(acc_alpha["filled_count"], 1)
            self.assertEqual(acc_alpha["positions_count"], 1)
            expected_dd = compute_max_drawdown_pct([snap_d1, snap_d2, snap_d3])
            self.assertEqual(acc_alpha["max_drawdown_pct"], expected_dd)
            self.assertIsNotNone(expected_dd)
            assert expected_dd is not None
            self.assertGreater(expected_dd, 0.0)

            acc_beta = acc_map["pub_beta__v2.0.0"]
            self.assertIsNone(acc_beta["total_return_pct"])
            self.assertIsNone(acc_beta["latest_nav_index"])
            self.assertIsNone(acc_beta["max_drawdown_pct"])

            # 验证原名单观察统计与入场触发率（去重不跨 T+1/T+3/T+5 翻倍）
            obs_overall = manifest["observation_reviews"]["overall"]
            self.assertEqual(obs_overall["disclaimer"], OBSERVATION_DISCLAIMER)
            self.assertEqual(obs_overall["unique_candidates_observed"], 2)
            self.assertEqual(obs_overall["triggered_count"], 1)
            self.assertEqual(obs_overall["not_triggered_count"], 1)
            self.assertEqual(obs_overall["trigger_rate_pct"], 50.0)
            self.assertEqual(obs_overall["by_horizon"]["1"]["observed_count"], 2)
            self.assertEqual(obs_overall["by_horizon"]["3"]["observed_count"], 1)
            self.assertEqual(obs_overall["by_horizon"]["3"]["missing_count"], 1)
            self.assertEqual(obs_overall["by_horizon"]["5"]["pending_count"], 2)

            # 验证 index.html 结构、双账本口径、零外链、内联 SVG 与原生筛选交互
            index_html = exported.index_path.read_text(encoding="utf-8")
            self.assertIn(ACCOUNT_DISCLAIMER, index_html)
            self.assertIn(OBSERVATION_DISCLAIMER, index_html)
            self.assertIn("A 股 T+1", index_html)
            self.assertIn("100 股整手", index_html)
            self.assertIn("佣金万一", index_html)
            self.assertIn("最低 5 元", index_html)
            self.assertIn("印花税万五", index_html)
            self.assertIn("滑点", index_html)
            self.assertIn("data-filter=\"reports-table\"", index_html)
            self.assertIn("data-strategy-filter=\"reports-table\"", index_html)

            parser = _StrictOfflineHtmlParser()
            parser.feed(index_html)
            self.assertEqual(parser.external_urls, [])
            self.assertGreaterEqual(parser.svg_count, 1)
            for sec_id in ("sec-accounts", "sec-observations", "sec-reports", "sec-disclaimers"):
                self.assertIn(sec_id, parser.ids)
            for rp in exported.report_paths:
                self.assertIn(f"reports/{rp.name}", parser.links)
                rep_parser = _StrictOfflineHtmlParser()
                rep_parser.feed(rp.read_text(encoding="utf-8"))
                self.assertEqual(rep_parser.external_urls, [])

            # 严禁暴露任何个人本金、股数、密钥或本机路径
            for file_path in [exported.index_path, exported.manifest_path, exported.readme_path, *exported.report_paths]:
                content = file_path.read_text(encoding="utf-8")
                for forbidden in (
                    "FY_SITE_SECRET_11223344",
                    "TS_SITE_SECRET_99887766",
                    "8765432",
                    "8,765,432",
                    "5000000",
                    "50000",
                    "initial_cash_cents",
                    "cash_cents",
                    str(root),
                    str(site_dir),
                    str(SOURCE_ROOT),
                ):
                    self.assertNotIn(forbidden, content, msg=f"{file_path.name} 残留敏感信息: {forbidden}")

    def test_empty_workspace_and_single_point_svg_and_drawdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp) / "priv_empty")
            site_dir = Path(tmp) / "site_empty"
            exported = export_public_site(settings, site_dir=site_dir, public_strategies_dir=Path(tmp) / "no_strats")
            self.assertEqual(exported.exported_strategy_ids, ())
            self.assertEqual(exported.report_paths, ())
            self.assertTrue(exported.index_path.is_file())
            self.assertTrue(exported.nojekyll_path.is_file())

        # 单点与恒定净值曲线均能稳定输出内联 SVG 且无除零异常
        svg_one = render_nav_svg([{"label": "S1", "nav_history": [{"trading_day": "2026-11-26", "total_return_pct": 1.25}]}])
        self.assertIn("<svg ", svg_one)
        self.assertIn("<polyline ", svg_one)
        svg_flat = render_nav_svg([{"label": "S2", "nav_history": [{"trading_day": "2026-11-26", "total_return_pct": 0.0}]}])
        self.assertIn("<svg ", svg_flat)

        # 手算最大回撤：基准 1.0 -> +10% (1.10) -> -1% (0.99)，回撤 (1.10 - 0.99) / 1.10 = 10.00%
        dd = compute_max_drawdown_pct(
            [
                {"trading_day": "2026-11-20", "total_return_pct": 10.0},
                {"trading_day": "2026-11-21", "total_return_pct": -1.0},
                {"trading_day": "2026-11-22", "total_return_pct": 5.0},
            ]
        )
        self.assertEqual(dd, 10.0)
        self.assertIsNone(compute_max_drawdown_pct([]))

    def test_render_nav_svg_respects_different_launch_dates_and_single_day_accounts(self) -> None:
        svg_multi = render_nav_svg(
            [
                {
                    "label": "早期策略",
                    "color": "#b91c1c",
                    "nav_history": [
                        {"trading_day": "2026-11-20", "total_return_pct": 0.0},
                        {"trading_day": "2026-11-23", "total_return_pct": 1.5},
                        {"trading_day": "2026-11-24", "total_return_pct": 2.0},
                        {"trading_day": "2026-11-25", "total_return_pct": 3.0},
                        {"trading_day": "2026-11-26", "total_return_pct": 4.0},
                    ],
                },
                {
                    "label": "晚建账策略",
                    "color": "#1d4ed8",
                    "nav_history": [
                        {"trading_day": "2026-11-24", "total_return_pct": 0.0},
                        {"trading_day": "2026-11-25", "total_return_pct": 1.0},
                        {"trading_day": "2026-11-26", "total_return_pct": 2.2},
                    ],
                },
                {
                    "label": "首日新开户",
                    "color": "#047857",
                    "nav_history": [
                        {"trading_day": "2026-11-26", "total_return_pct": 0.0},
                    ],
                },
            ],
            width=960,
            height=260,
        )
        # 横轴直接使用真实日期，不插入全局“基准”占位列
        self.assertNotIn(">基准<", svg_multi)
        self.assertIn(">2026-11-20<", svg_multi)
        self.assertIn(">2026-11-26<", svg_multi)

        # 仅 2 条策略有 >=2 日快照应绘制 polyline，首日新开户绝不拉出假横线
        polylines = re.findall(r'<polyline[^>]*stroke="([^"]+)"[^>]*points="([^"]+)"', svg_multi)
        self.assertEqual(len(polylines), 2)
        poly_by_color = {color: pts for color, pts in polylines}
        self.assertIn("#b91c1c", poly_by_color)
        self.assertIn("#1d4ed8", poly_by_color)
        self.assertNotIn("#047857", poly_by_color)

        # 早期策略从左边界 x=60.0 起绘，晚建账策略从 2026-11-24 位置起绘（严格 > 60.0）
        early_first_x = float(poly_by_color["#b91c1c"].split()[0].split(",")[0])
        late_first_x = float(poly_by_color["#1d4ed8"].split()[0].split(",")[0])
        self.assertAlmostEqual(early_first_x, 60.0, places=1)
        self.assertGreater(late_first_x, 400.0)
        # 首日新开户以单点标记保留在末尾真实日期
        self.assertIn("首日新开户 | 2026-11-26 | 净值 1.0000 (+0.00%)", svg_multi)


class VisibilityAndPrivacyIsolationTests(unittest.TestCase):
    def test_default_excludes_private_unknown_and_mislabeled_private_strategies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            pub_dir = Path(tmp) / "pub_strats"
            site_dir = Path(tmp) / "site_out"
            settings = _make_settings(root)

            _write_strategy_stub(
                pub_dir,
                strategy_id="pub_open",
                name="公开示例策略",
                version="1.0.0",
                visibility="public",
            )
            _write_strategy_stub(
                settings.path("strategies"),
                strategy_id="priv_hidden",
                name="绝密私仓策略",
                version="1.0.0",
                visibility="private",
                description="绝密私仓核心因子公式 SECRET_FORMULA_ALPHA",
                params={"secret_magic_ratio": 0.777123},
                extra_code="PRIVATE_SOURCE_MARKER = 'TOP_SECRET_CODE_LINE_999'",
            )
            # 私人目录内即使误标 visibility="public"，仍强制归类为 private 禁止默认导出
            _write_strategy_stub(
                settings.path("strategies"),
                strategy_id="priv_mislabeled",
                name="误标可见性的私仓策略",
                version="1.0.0",
                visibility="public",
            )

            archive_plan(settings, _make_plan(strategy_id="pub_open", strategy_name="公开示例策略"), run_id="run_pub_1")
            archive_plan(
                settings,
                _make_plan(
                    strategy_id="priv_hidden",
                    strategy_name="绝密私仓策略",
                    params={"secret_magic_ratio": 0.777123},
                    notes=["私人独门规则 PRIVATE_RULE_NOTE_888"],
                ),
                run_id="run_priv_1",
            )
            archive_plan(
                settings,
                _make_plan(strategy_id="priv_mislabeled", strategy_name="误标可见性的私仓策略"),
                run_id="run_mislabeled_1",
            )
            archive_plan(
                settings,
                _make_plan(strategy_id="unknown_orphan", strategy_name="未知来源策略"),
                run_id="run_unknown_1",
            )

            init_account(settings, "pub_open", "1.0.0", initial_cash_cents=100_000_000, trading_day="2026-11-24")
            init_account(settings, "priv_hidden", "1.0.0", initial_cash_cents=234_567_800, trading_day="2026-11-24")
            init_account(settings, "unknown_orphan", "1.0.0", initial_cash_cents=345_678_900, trading_day="2026-11-24")

            exported = export_public_site(settings, site_dir=site_dir, public_strategies_dir=pub_dir)
            self.assertEqual(exported.public_strategy_ids, ("pub_open",))
            self.assertEqual(exported.whitelisted_private_ids, ())
            self.assertEqual(exported.excluded_strategy_ids, ("priv_hidden", "priv_mislabeled", "unknown_orphan"))
            self.assertEqual([p.name for p in exported.report_paths], ["run_pub_1.html"])

            # 使用默认仓库 strategies/public 目录静态 AST 发现真实公开策略 demo_momentum_liquid
            archive_plan(
                settings,
                _make_plan(strategy_id="demo_momentum_liquid", strategy_name="20日动量与流动性筛选（公开示例）"),
                run_id="run_real_pub_demo",
            )
            exported_default = export_public_site(settings, site_dir=Path(tmp) / "site_default_pub")
            self.assertEqual(exported_default.public_strategy_ids, ("demo_momentum_liquid",))
            self.assertIn("priv_hidden", exported_default.excluded_strategy_ids)
            self.assertIn("unknown_orphan", exported_default.excluded_strategy_ids)

            all_text = "\n".join(
                f.read_text(encoding="utf-8")
                for f in site_dir.rglob("*")
                if f.is_file()
            )
            for forbidden in (
                "priv_hidden",
                "绝密私仓策略",
                "priv_mislabeled",
                "unknown_orphan",
                "SECRET_FORMULA_ALPHA",
                "0.777123",
                "TOP_SECRET_CODE_LINE_999",
                "PRIVATE_RULE_NOTE_888",
            ):
                self.assertNotIn(forbidden, all_text)

    def test_whitelisted_private_strategy_exports_only_redacted_curve_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            pub_dir = Path(tmp) / "pub_strats"
            site_dir = Path(tmp) / "site_out"
            settings = _make_settings(root)

            _write_strategy_stub(
                pub_dir,
                strategy_id="pub_open",
                name="公开基准策略",
                version="1.0.0",
                visibility="public",
            )
            _write_strategy_stub(
                settings.path("strategies"),
                strategy_id="priv_whitelisted",
                name="私仓精选一号",
                version="1.2.0",
                visibility="private",
                description="私仓核心逻辑 SECRET_DESC_XYZ",
                params={"secret_alpha_k": 42.195, "secret_beta_tag": "OMEGA_FILTER"},
                extra_code="SECRET_IMPL_TOKEN = 'NEVER_EXPORT_PRIVATE_CODE'",
            )
            _write_strategy_stub(
                settings.path("strategies"),
                strategy_id="priv_not_listed",
                name="未入白名单私仓",
                version="1.0.0",
                visibility="private",
            )

            archive_plan(settings, _make_plan(strategy_id="pub_open", strategy_name="公开基准策略"), run_id="run_pub_ok")
            priv_plan = _make_plan(
                strategy_id="priv_whitelisted",
                strategy_name="私仓精选一号",
                version="1.2.0",
                params={"secret_alpha_k": 42.195, "secret_beta_tag": "OMEGA_FILTER"},
                candidates=[
                    CandidateItem(
                        symbol="600519.SH",
                        name="贵州茅台",
                        action="consider",
                        score=99.0,
                        summary="私有信号 CUSTOM_SIGNAL_SECRET_777",
                        checks=(
                            _make_check("独门因子X", "passed", 1.23, "> 0.88", "ratio", "独门阈值说明 SECRET_CHK_999"),
                        ),
                        entry_condition="<= 1500.00 CUSTOM_ENTRY_SECRET",
                        max_entry_price=1500.0,
                        target_weight_pct=15.0,
                        exit_rules=("私密止盈规则 SECRET_EXIT_RULE",),
                        reference_price=1480.0,
                    )
                ],
                rejected_summary=[RejectedSummary(reason="私密淘汰原因 SECRET_REJ_RULE", count=9)],
                notes=["私有运行笔记 SECRET_NOTE_123"],
            )
            archive_plan(settings, priv_plan, run_id="run_priv_wl_1")
            archive_plan(
                settings,
                _make_plan(strategy_id="priv_not_listed", strategy_name="未入白名单私仓"),
                run_id="run_priv_blocked_1",
            )

            init_account(settings, "priv_whitelisted", "1.2.0", initial_cash_cents=654_321_000, trading_day="2026-11-24")
            submit_order(
                settings,
                "priv_whitelisted",
                "1.2.0",
                OrderRequest("600519.SH", "buy", 100, "2026-11-25", reason="私仓买入 100 股，本金 6543210 元"),
                MarketQuote(price=1480.0),
            )
            # 先模拟一日缺价盯市（原始快照含 missing_price_symbols=["600519.SH"]），次日恢复正常盯市
            mark_to_market(settings, "priv_whitelisted", "1.2.0", "2026-11-25", {})
            snap = mark_to_market(settings, "priv_whitelisted", "1.2.0", "2026-11-26", {"600519.SH": 1520.0})

            exported = export_public_site(
                settings,
                site_dir=site_dir,
                include_private_ids=["priv_whitelisted"],
                public_strategies_dir=pub_dir,
            )

            self.assertEqual(exported.public_strategy_ids, ("pub_open",))
            self.assertEqual(exported.whitelisted_private_ids, ("priv_whitelisted",))
            self.assertEqual(exported.excluded_strategy_ids, ("priv_not_listed",))
            # 仅公开策略生成单期明细 HTML，白名单私仓绝不导出含参数与规则明细的单期研报
            self.assertEqual([p.name for p in exported.report_paths], ["run_pub_ok.html"])

            manifest = json.loads(exported.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["summary"]["private_redacted_strategies_count"], 1)
            priv_acc = next(a for a in manifest["forward_accounts"] if a["strategy_id"] == "priv_whitelisted")
            self.assertEqual(priv_acc["visibility_mode"], "private_redacted")
            self.assertEqual(priv_acc["redaction_label"], PRIVATE_REDACTED_LABEL)
            self.assertEqual(priv_acc["total_return_pct"], snap.total_return_pct)
            self.assertTrue(priv_acc["amounts_redacted"])
            self.assertNotIn("params", priv_acc)
            self.assertEqual(priv_acc["missing_price_symbols"], [])
            for nav_pt in priv_acc["nav_history"]:
                self.assertEqual(nav_pt["missing_price_symbols"], [])

            index_html = exported.index_path.read_text(encoding="utf-8")
            self.assertIn(PRIVATE_REDACTED_LABEL, index_html)
            self.assertIn("私仓精选一号", index_html)

            # 校验全站任意文件均不泄露私仓源码、参数、自定义规则、持仓代码或个人本金
            all_text = "\n".join(
                f.read_text(encoding="utf-8")
                for f in site_dir.rglob("*")
                if f.is_file()
            )
            for forbidden in (
                "600519.SH",
                "SECRET_DESC_XYZ",
                "secret_alpha_k",
                "42.195",
                "OMEGA_FILTER",
                "NEVER_EXPORT_PRIVATE_CODE",
                "CUSTOM_SIGNAL_SECRET_777",
                "SECRET_CHK_999",
                "CUSTOM_ENTRY_SECRET",
                "SECRET_EXIT_RULE",
                "SECRET_REJ_RULE",
                "SECRET_NOTE_123",
                "6543210",
                "6,543,210",
                "priv_not_listed",
                "未入白名单私仓",
                "run_priv_wl_1",
            ):
                self.assertNotIn(forbidden, all_text, msg=f"白名单私仓脱敏失败，残留: {forbidden}")


class AtomicStagingAndLeakGateTests(unittest.TestCase):
    def test_scan_site_file_leaks_catches_paths_secrets_cdn_and_amounts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            settings = _make_settings(root, env_text="FUYAO_API_KEY=MY_SUPER_SECRET_KEY_12345\n")
            ctx = build_sanitize_context(settings, include_account_amounts=False)

            dirty_html = (
                "<!doctype html><html><head>"
                '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap.css">'
                '<script src="https://cdn.example.com/chart.min.js"></script>'
                "<style>body{background:url(https://cdn.example.com/bg.png)}</style>"
                "</head><body>"
                f"<p>秘钥 MY_SUPER_SECRET_KEY_12345 路径 {root} ~/Documents/QuantPrivate</p>"
                '<p>初始资金: 1000000 元，￥500000，"equity_yuan": 987654.32, cash_cents</p>'
                "<script>fetch('https://evil.example.com/api')</script>"
                "</body></html>"
            )
            leaks = scan_site_file_leaks(Path("index.html"), dirty_html, ctx)
            joined = "\n".join(leaks)
            self.assertIn("残留凭据密钥", joined)
            self.assertIn("残留本机路径", joined)
            self.assertIn("cash_cents", joined)
            self.assertIn("个人账户绝对资金额", joined)
            self.assertIn("非空个人账本绝对金额", joined)
            self.assertIn("货币符号", joined)
            self.assertIn("<link href> 外链", joined)
            self.assertIn("<script src> 外链", joined)
            self.assertIn("<style> 含外部 CSS", joined)
            self.assertIn("<script> 内联脚本含外部 URL", joined)

    def test_leak_gate_aborts_without_polluting_target_site_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            pub_dir = Path(tmp) / "pub_strats"
            site_dir = Path(tmp) / "target_site"
            settings = _make_settings(root)
            _write_strategy_stub(pub_dir, strategy_id="pub_ok", name="公开策略", version="1.0.0", visibility="public")
            archive_plan(settings, _make_plan(strategy_id="pub_ok", strategy_name="公开策略"), run_id="run_ok_1")

            # 1) 目标目录尚不存在时，若闸门触发外部 CDN 注入，目标目录绝不应被创建
            with patch.object(
                site_export,
                "_render_site_index_html",
                return_value='<!doctype html><html><head><script src="https://cdn.jsdelivr.net/x.js"></script></head><body></body></html>',
            ):
                with self.assertRaises(ReportError) as cm:
                    export_public_site(settings, site_dir=site_dir, public_strategies_dir=pub_dir)
                self.assertIn("零泄漏闸门未通过", str(cm.exception))
            self.assertFalse(site_dir.exists())

            # 2) 先成功导出一次并建立哨兵文件与模拟 .git，再触发 forbidden_literals 泄漏，验证原目录完全不受污染
            first = export_public_site(settings, site_dir=site_dir, title="干净标题", public_strategies_dir=pub_dir)
            orig_index = first.index_path.read_text(encoding="utf-8")
            (site_dir / ".git").mkdir()
            git_marker = site_dir / ".git" / "HEAD"
            git_marker.write_text("ref: refs/heads/main\n", encoding="utf-8")

            with self.assertRaises(ReportError):
                export_public_site(
                    settings,
                    site_dir=site_dir,
                    title="包含禁止词 CANARY_LEAK_TOKEN 的标题",
                    public_strategies_dir=pub_dir,
                    forbidden_literals=["CANARY_LEAK_TOKEN"],
                )
            self.assertEqual(first.index_path.read_text(encoding="utf-8"), orig_index)
            self.assertEqual(git_marker.read_text(encoding="utf-8"), "ref: refs/heads/main\n")

    def test_extra_secrets_and_paths_sanitized_in_public_reports_too(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            pub_dir = Path(tmp) / "pub_strats"
            extra_dir = Path(tmp) / "extra_sensitive_dir"
            site_dir = Path(tmp) / "target_site"
            settings = _make_settings(root)
            _write_strategy_stub(pub_dir, strategy_id="pub_sec", name="公开脱敏测试", version="1.0.0", visibility="public")
            archive_plan(
                settings,
                _make_plan(
                    strategy_id="pub_sec",
                    strategy_name="公开脱敏测试",
                    notes=[
                        "包含运行期额外密钥 EXTRA_RUNTIME_SECRET_7788",
                        f"包含额外目录 {extra_dir} 与目标站 {site_dir}",
                    ],
                ),
                run_id="run_pub_extra_sec",
            )

            exported = export_public_site(
                settings,
                site_dir=site_dir,
                public_strategies_dir=pub_dir,
                extra_secrets=["EXTRA_RUNTIME_SECRET_7788"],
                extra_paths=[extra_dir],
            )
            self.assertEqual(len(exported.report_paths), 1)
            report_html = exported.report_paths[0].read_text(encoding="utf-8")
            self.assertNotIn("EXTRA_RUNTIME_SECRET_7788", report_html)
            self.assertNotIn(str(extra_dir), report_html)
            self.assertNotIn(str(site_dir), report_html)
            self.assertIn("[密钥已脱敏]", report_html)
            self.assertIn("[本地路径已脱敏]", report_html)

            # 确认 HTML 结构未因脱敏被破坏且零外链
            parser = _StrictOfflineHtmlParser()
            parser.feed(report_html)
            self.assertEqual(parser.external_urls, [])
            for sec_id in ("sec-1", "sec-2", "sec-3", "sec-7", "sec-appendix"):
                self.assertIn(sec_id, parser.ids)

    def test_repeated_export_preserves_git_and_cleans_stale_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            pub_dir = Path(tmp) / "pub_strats"
            site_dir = Path(tmp) / "target_site"
            settings = _make_settings(root)
            _write_strategy_stub(pub_dir, strategy_id="pub_a", name="公开A", version="1.0.0", visibility="public")
            archive_plan(settings, _make_plan(strategy_id="pub_a", strategy_name="公开A"), run_id="run_a_1")

            export_public_site(settings, site_dir=site_dir, public_strategies_dir=pub_dir)
            (site_dir / "CNAME").write_text("example.invalid\n", encoding="utf-8")
            stale_report = site_dir / "reports" / "stale_removed.html"
            stale_report.write_text("<html>stale</html>", encoding="utf-8")
            c1 = commit_public_site(site_dir, message="initial export", settings=settings)
            self.assertTrue(c1.initialized)
            self.assertTrue(c1.committed)

            # 第二次导出：应保留 .git 与 CNAME，并清理 reports/ 下过时旧文件
            export_public_site(settings, site_dir=site_dir, title="第二版标题", public_strategies_dir=pub_dir)
            self.assertTrue((site_dir / ".git").is_dir())
            self.assertEqual((site_dir / "CNAME").read_text(encoding="utf-8"), "example.invalid\n")
            self.assertFalse(stale_report.exists())
            self.assertTrue((site_dir / "reports" / "run_a_1.html").is_file())


class LocalGitCommitTests(unittest.TestCase):
    def test_commit_public_site_local_only_no_push_and_preserves_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_ws"
            pub_dir = Path(tmp) / "pub_strats"
            site_dir = Path(tmp) / "git_public_site"
            settings = _make_settings(root)
            _write_strategy_stub(pub_dir, strategy_id="pub_g", name="公开G", version="1.0.0", visibility="public")
            archive_plan(settings, _make_plan(strategy_id="pub_g", strategy_name="公开G"), run_id="run_g_1")

            export_public_site(settings, site_dir=site_dir, title="首期站点", public_strategies_dir=pub_dir)

            recorded_git_cmds: list[list[str]] = []
            orig_run_git = site_export._run_site_git

            def spy_git(site_path: Path, args: list[str]):
                recorded_git_cmds.append(list(args))
                return orig_run_git(site_path, args)

            with patch.object(site_export, "_run_site_git", side_effect=spy_git):
                r1 = commit_public_site(site_dir, message="feat: first public site", settings=settings)
                self.assertTrue(r1.initialized)
                self.assertTrue(r1.committed)
                self.assertIsNotNone(r1.commit_sha)
                self.assertIn("index.html", r1.changed_files)
                self.assertIn(".nojekyll", r1.changed_files)

                # 无变更时不产生空提交
                r_noop = commit_public_site(site_dir, message="should skip", settings=settings)
                self.assertFalse(r_noop.initialized)
                self.assertFalse(r_noop.committed)
                self.assertEqual(r_noop.commit_sha, r1.commit_sha)

                # 重新导出更新后再提交，保留历史且累加为 2 次提交
                export_public_site(settings, site_dir=site_dir, title="二期更新站点", public_strategies_dir=pub_dir)
                r2 = commit_public_site(site_dir, message="chore: second update", settings=settings)
                self.assertFalse(r2.initialized)
                self.assertTrue(r2.committed)
                self.assertNotEqual(r2.commit_sha, r1.commit_sha)

            # 严禁任何 push 或 --global/--system 命令
            for cmd in recorded_git_cmds:
                self.assertNotIn("push", [c.lower() for c in cmd])
                self.assertNotIn("--global", [c.lower() for c in cmd])
                self.assertNotIn("--system", [c.lower() for c in cmd])

            # 核对静态站本仓本地作者与无远程仓库
            name_out = subprocess.run(
                ["git", "config", "--local", "user.name"],
                cwd=str(site_dir),
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            email_out = subprocess.run(
                ["git", "config", "--local", "user.email"],
                cwd=str(site_dir),
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            count_out = subprocess.run(
                ["git", "rev-list", "--count", "HEAD"],
                cwd=str(site_dir),
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            remotes_out = subprocess.run(
                ["git", "remote"],
                cwd=str(site_dir),
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            self.assertEqual(name_out, DEFAULT_GIT_USER_NAME)
            self.assertEqual(email_out, DEFAULT_GIT_USER_EMAIL)
            self.assertEqual(count_out, "2")
            self.assertEqual(remotes_out, "")

            # 硬拦截 push 与 --global
            with self.assertRaises(ReportError):
                orig_run_git(site_dir, ["push", "origin", "main"])
            with self.assertRaises(ReportError):
                orig_run_git(site_dir, ["config", "--global", "user.name", "Bad"])


class SiteExportDecouplingTests(unittest.TestCase):
    def test_site_export_ast_imports_only_stdlib_core_ledger_and_report(self) -> None:
        target = SOURCE_ROOT / "report" / "site_export.py"
        forbidden_roots = {"data", "factors", "strategies", "entry", "polars", "sqlite3", "urllib"}
        tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_roots)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden_roots)

    def test_import_site_export_does_not_load_polars_strategies_or_factors(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, report.site_export; "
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


if __name__ == "__main__":
    unittest.main()
