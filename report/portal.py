"""根目录统一总入口 `<private>/index.html` 与全站双主入口门户刷新器（纯标准库，零外链）。

设计约束：
- 严格遵循 `report/` 单向依赖红线：仅导入标准库、`core`、`ledger`（只读）与 `report` 内部模块；
- 根目录 `index.html` 仅展示脱敏统计摘要与相对路径导览，不含个人绝对资金额、本机绝对路径与凭据密钥，强制过 `find_leaks` 零泄漏闸门；
- 静态服务打开 `<private>/` 根目录即可直达「历史回测中心」与「模拟盘中心」两大平级主入口。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import html
import os
from pathlib import Path
import time as time_mod
from typing import Any, Mapping, Sequence

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI, now_shanghai
from report.account_report import default_account_reports_dir, export_all_account_reports
from report.backtest_report import (
    DEFAULT_BACKTEST_HUB_FILENAME,
    ExportedBacktestHub,
    build_backtest_hub_view,
    category_page_filename,
    default_backtest_categories_dir,
    default_backtest_families_dir,
    default_backtest_reports_dir,
    default_backtests_dir,
    export_backtest_hub,
    family_page_filename,
    get_backtest_hub_provider,
    get_strategy_meta_from_provider,
)
from report.dashboard import (
    DEFAULT_DASHBOARD_FILENAME,
    ExportedDashboard,
    build_dashboard_data,
    export_dashboard,
)
from report.report_index import scan_account_report_paths
from report.sanitize import (
    ReportError,
    build_sanitize_context,
    find_leaks,
    sanitize_text,
)
from report.site_nav import SITE_NAV_CSS, rel_href, render_site_nav

DEFAULT_PORTAL_FILENAME = "index.html"
DEFAULT_PORTAL_TITLE = "QUANT LOCAL · 本地量化统一总览"


def _ensure_tz(dt: datetime | None) -> datetime:
    cur = dt or now_shanghai()
    return cur if cur.tzinfo is not None else cur.replace(tzinfo=SHANGHAI)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_dt(raw: Any) -> str:
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=SHANGHAI)
        return dt.astimezone(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S")
    text = str(raw or "").strip()
    if not text:
        return "—"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=SHANGHAI)
        return dt.astimezone(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return text[:19]


def _fmt_pct_span(val: float | None, digits: int = 2) -> str:
    if val is None:
        return '<span class="muted">—</span>'
    cls = "up" if val > 0 else ("down" if val < 0 else "muted")
    return f'<span class="{cls}">{val:+.{digits}f}%</span>'


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


@dataclass(frozen=True)
class ExportedRootPortal:
    """导出的根目录统一总入口 `<private>/index.html` 结果。"""

    html_path: Path
    html_filename: str
    generated_at: datetime
    backtest_total_records: int
    paper_accounts_count: int
    paper_active_accounts_count: int
    leaks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """序列化为摘要字典。"""
        return {
            "html_path": str(self.html_path),
            "html_filename": self.html_filename,
            "rel_path": self.html_filename,
            "generated_at": self.generated_at.isoformat(),
            "backtest_total_records": self.backtest_total_records,
            "paper_accounts_count": self.paper_accounts_count,
            "paper_active_accounts_count": self.paper_active_accounts_count,
        }


def build_root_portal_data(
    settings: Settings,
    *,
    title: str | None = None,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    strategy_meta: Mapping[str, Mapping[str, Any]] | None = None,
    factor_index_stats: Mapping[str, Any] | None = None,
    dashboard_data: Mapping[str, Any] | None = None,
    portal_dir: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """只读聚合两大平级主入口（历史回测中心 + 模拟盘中心）的脱敏总览数据。"""
    now_dt = _ensure_tz(now)
    ctx = build_sanitize_context(settings, include_account_amounts=False)
    eff_root = (portal_dir or settings.root).expanduser().resolve()

    eff_bt = backtests
    eff_mf = multifactor_studies
    eff_meta = strategy_meta
    eff_sf = factor_index_stats
    prov_fn = get_backtest_hub_provider()
    if (eff_bt is None or eff_mf is None) and prov_fn is not None:
        try:
            prov = prov_fn(settings)
        except Exception:  # noqa: BLE001
            prov = {}
        if isinstance(prov, Mapping):
            if eff_bt is None:
                eff_bt = prov.get("backtests") or ()
            if eff_mf is None:
                eff_mf = prov.get("multifactor_studies") or ()
            if eff_meta is None:
                eff_meta = prov.get("strategy_meta") or {}
            if eff_sf is None:
                eff_sf = prov.get("factor_index_stats")
    if eff_meta is None:
        eff_meta = get_strategy_meta_from_provider(settings)

    hub_dir = default_backtests_dir(settings)
    bt_rep_dir = default_backtest_reports_dir(settings)
    fam_dir = default_backtest_families_dir(settings)
    cat_dir = default_backtest_categories_dir(settings)
    mf_rep_dir = (settings.path("data") / "research" / "multifactor_reports").expanduser().resolve()
    hub_view = build_backtest_hub_view(
        settings,
        backtests=eff_bt or (),
        multifactor_studies=eff_mf or (),
        strategy_meta=eff_meta,
        factor_index_stats=eff_sf,
        hub_dir=hub_dir,
        ctx=ctx,
        now=now_dt,
    )

    hub_href = rel_href(eff_root, hub_dir / DEFAULT_BACKTEST_HUB_FILENAME) or "data/backtests/index.html"
    dash_href = rel_href(eff_root, settings.path("reports") / DEFAULT_DASHBOARD_FILENAME) or "reports/dashboard.html"

    recent_bt: list[dict[str, Any]] = []
    for row in hub_view.rows:
        if len(recent_bt) >= 6:
            break
        rep_href_from_root: str | None = None
        if row.report_filename:
            target = (
                (mf_rep_dir / row.report_filename)
                if row.source_kind == "multifactor_study"
                else (bt_rep_dir / row.report_filename)
            )
            if target.is_file():
                rep_href_from_root = rel_href(eff_root, target)
        recent_bt.append(
            {
                "record_id": row.record_id,
                "display_name": row.display_name,
                "category_label": row.category_label,
                "date_range": row.date_range,
                "ann_return_pct": row.ann_return_pct,
                "max_drawdown_pct": row.max_drawdown_pct,
                "created_at": row.created_at,
                "href": rep_href_from_root,
            }
        )

    cat_pills: list[dict[str, Any]] = []
    for tab in hub_view.category_tabs:
        cat_fn = tab.category_page_filename or category_page_filename(tab.code)
        cat_file = cat_dir / cat_fn
        cat_href = (
            rel_href(eff_root, cat_file)
            if cat_file.is_file()
            else f"{hub_href}#{tab.slug}"
        ) or f"{hub_href}#{tab.slug}"
        cat_pills.append(
            {
                "code": tab.code,
                "slug": tab.slug,
                "label": tab.label,
                "count": tab.count,
                "href": cat_href,
                "has_category_page": cat_file.is_file(),
            }
        )

    family_shortcuts: list[dict[str, Any]] = []
    for grp in hub_view.family_groups:
        if len(family_shortcuts) >= 8:
            break
        fam_fn = grp.family_page_filename or family_page_filename(grp.family_id)
        fam_file = fam_dir / fam_fn
        fam_href = rel_href(eff_root, fam_file) if fam_file.is_file() else hub_href
        rep = grp.representative_row
        family_shortcuts.append(
            {
                "family_id": grp.family_id,
                "family_name": grp.family_name,
                "category_label": grp.category_label,
                "core_count": len(grp.core_rows),
                "extension_count": len(grp.extension_rows),
                "variant_count": len(grp.all_rows),
                "ann_return_pct": rep.ann_return_pct if rep is not None else grp.best_ann_return_pct,
                "max_drawdown_pct": rep.max_drawdown_pct if rep is not None else grp.best_max_drawdown_pct,
                "href": fam_href,
                "has_family_page": fam_file.is_file(),
            }
        )

    dash_data = (
        dashboard_data
        if dashboard_data is not None
        else build_dashboard_data(
            settings,
            now=now_dt,
            strategy_meta=eff_meta,
            backtests=eff_bt,
            multifactor_studies=eff_mf,
        )
    )
    dash_sum = dash_data["summary"]
    account_report_paths = scan_account_report_paths(settings)
    paper_highlights: list[dict[str, Any]] = []
    for a in dash_data["accounts"]:
        if len(paper_highlights) >= 6:
            break
        acc_href_from_root: str | None = None
        acc_file = account_report_paths.get(a["account_id"])
        if acc_file is not None and acc_file.is_file():
            acc_href_from_root = rel_href(eff_root, acc_file)
        paper_highlights.append(
            {
                "account_id": a["account_id"],
                "strategy_id": a["strategy_id"],
                "strategy_name": sanitize_text(str(a["strategy_name"]), ctx),
                "strategy_version": a["strategy_version"],
                "category_label": sanitize_text(str(a.get("category_label") or "其他 / 未分类"), ctx),
                "is_active": bool(a.get("is_active")),
                "positions_count": int(a["positions_count"]),
                "total_return_pct": a.get("total_return_pct"),
                "max_drawdown_pct": a.get("max_drawdown_pct"),
                "last_trading_day": a.get("last_trading_day"),
                "href": acc_href_from_root,
            }
        )

    return {
        "title": sanitize_text(title or DEFAULT_PORTAL_TITLE, ctx),
        "generated_at": now_dt.isoformat(),
        "home_href": DEFAULT_PORTAL_FILENAME,
        "hide_technical_ids": settings.report_display_config().hide_technical_ids,
        "backtest_center": {
            "href": hub_href,
            "total_records": hub_view.total_records,
            "backtest_records_count": hub_view.backtest_records_count,
            "multifactor_records_count": hub_view.multifactor_records_count,
            "with_report_count": hub_view.with_report_count,
            "latest_created_at": hub_view.latest_created_at,
            "categories": cat_pills,
            "families": family_shortcuts,
            "recent_items": recent_bt,
        },
        "paper_center": {
            "href": dash_href,
            "latest_day": dash_data.get("latest_day"),
            "accounts_count": int(dash_sum["accounts_count"]),
            "active_accounts_count": int(dash_sum.get("active_accounts_count", 0)),
            "accounts_with_positions": int(dash_sum["accounts_with_positions"]),
            "active_positions_count": int(dash_sum["active_positions_count"]),
            "filled_trades_count": int(dash_sum["filled_trades_count"]),
            "total_runs_count": int(dash_sum["total_runs_count"]),
            "highlights": paper_highlights,
        },
    }


_PORTAL_CSS = f"""
:root{{color-scheme:light;--ink:#0f172a;--ink2:#334155;--ink3:#64748b;--line:#e2e8f0;--bg:#f5f7fa;--card:#ffffff;--up:#e11d48;--down:#16a34a;--gold:#b45309;--blue:#2563eb}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);line-height:1.68;font-size:14.2px;padding:0 0 56px}}
.wrap{{max-width:1240px;margin:0 auto;padding:20px 18px 0}}
{SITE_NAV_CSS}
header.hero{{background:linear-gradient(135deg,#0f172a 0%,#1e293b 52%,#1e3a8a 100%);color:#fff;border-radius:16px;padding:28px 30px;box-shadow:0 10px 28px rgba(15,23,42,.18);margin-bottom:20px}}
header.hero .brand{{font-size:12.5px;letter-spacing:1.6px;color:#cbd5e1;font-weight:700;display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
header.hero h1{{margin:8px 0 6px;font-size:26px;font-weight:800;color:#fff;line-height:1.3}}
header.hero .meta{{font-size:13px;color:#cbd5e1;margin-top:8px;line-height:1.8}}
header.hero .meta b{{color:#fff}}
.pill{{display:inline-block;font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px}}
.pill-safe{{background:rgba(255,255,255,.16);color:#fef3c7}}
.pill-gold{{background:#fef08a;color:#111827}}
.hub-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin-bottom:18px}}
.hub-card{{background:var(--card);border:1px solid var(--line);border-top:4px solid #0f172a;border-radius:14px;padding:22px 24px;box-shadow:0 4px 16px rgba(15,23,42,.05);display:flex;flex-direction:column;gap:14px}}
.hub-card.bt-card{{border-top-color:#2563eb}}
.hub-card.paper-card{{border-top-color:#e11d48}}
.hub-head{{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap}}
.hub-head h2{{font-size:20px;font-weight:800;color:var(--ink);line-height:1.3}}
.hub-head .hub-sub{{font-size:12.8px;color:var(--ink3);margin-top:3px}}
.hub-cta{{display:inline-flex;align-items:center;gap:6px;padding:8px 15px;border-radius:9px;font-size:13px;font-weight:700;text-decoration:none;white-space:nowrap}}
.bt-card .hub-cta{{background:#1d4ed8;color:#fff}}
.bt-card .hub-cta:hover{{background:#1e40af}}
.paper-card .hub-cta{{background:#be123c;color:#fff}}
.paper-card .hub-cta:hover{{background:#9f1239}}
.kpi-strip{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}}
.kpi-mini{{background:#f8fafc;border:1px solid var(--line);border-radius:9px;padding:10px 12px}}
.kpi-mini .v{{font-size:20px;font-weight:800;color:var(--ink);line-height:1.25}}
.kpi-mini .k{{font-size:11.6px;color:var(--ink3);margin-top:2px}}
.pill-row{{display:flex;gap:6px;flex-wrap:wrap}}
.cat-pill{{display:inline-flex;align-items:center;gap:5px;padding:4px 10px;border-radius:999px;border:1px solid #cbd5e1;background:#f8fafc;color:var(--ink2);font-size:12px;font-weight:700;text-decoration:none}}
.cat-pill:hover{{border-color:#2563eb;color:#1d4ed8;background:#eff6ff}}
.cat-pill b{{color:var(--ink3);font-weight:700}}
.fam-pill{{display:inline-flex;align-items:center;gap:6px;padding:5px 10px;border-radius:8px;border:1px solid #bfdbfe;background:#eff6ff;color:#1e3a8a;font-size:12px;font-weight:700;text-decoration:none}}
.fam-pill:hover{{border-color:#2563eb;background:#dbeafe;color:#1d4ed8}}
.fam-pill .fp-meta{{font-size:11px;font-weight:600;color:#475569}}
.list-title{{font-size:12.5px;font-weight:800;color:var(--ink3);letter-spacing:.4px;margin-top:2px}}
.item-list{{list-style:none;display:flex;flex-direction:column;gap:7px}}
.item-row{{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 11px;border-radius:8px;border:1px solid #eef2f7;background:#fafbfd}}
.item-row:hover{{background:#f1f5f9}}
.item-main{{min-width:0}}
.item-main a{{color:var(--ink);font-weight:700;text-decoration:none}}
.item-main a:hover{{color:#1d4ed8;text-decoration:underline}}
.item-meta{{font-size:11.6px;color:var(--ink3);margin-top:1px}}
.item-right{{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:12.6px;font-weight:700}}
.badge{{display:inline-block;font-size:11px;padding:1px 6px;border-radius:4px;font-weight:700;background:#ede9fe;color:#5b21b6;margin-left:5px}}
.badge-idle{{background:#f1f5f9;color:#64748b}}
.up{{color:var(--up);font-weight:700}}
.down{{color:var(--down);font-weight:700}}
.muted{{color:var(--ink3)}}
.empty{{font-size:12.8px;color:var(--ink3);background:#f8fafc;border:1px dashed #cbd5e1;border-radius:8px;padding:10px 12px}}
.tip-bar{{background:#fff;border:1px solid var(--line);border-radius:11px;padding:14px 18px;font-size:12.8px;color:var(--ink2);line-height:1.75}}
code{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;background:#f1f5f9;color:var(--ink);padding:1px 6px;border-radius:4px;border:1px solid var(--line)}}
footer{{text-align:center;font-size:12px;color:var(--ink3);padding:20px 14px 0;border-top:1px solid var(--line);margin-top:18px;line-height:1.8}}
@media(max-width:900px){{.hub-grid{{grid-template-columns:1fr}}}}
@media(max-width:640px){{.kpi-strip{{grid-template-columns:repeat(2,minmax(0,1fr))}}header.hero{{padding:20px 16px}}.hub-card{{padding:18px 16px}}}}
""".strip()


def render_root_portal_html(data: Mapping[str, Any]) -> str:
    """将双主入口总览数据渲染为根目录 `<private>/index.html`（离线单文件、零外链、脱敏）。"""
    title = str(data["title"])
    bt = data["backtest_center"]
    pp = data["paper_center"]
    hide_ids = bool(data.get("hide_technical_ids"))

    nav_html = render_site_nav(
        "",
        active="home",
        home_href=str(data.get("home_href") or DEFAULT_PORTAL_FILENAME),
        backtest_href=str(bt.get("href") or "data/backtests/index.html"),
        paper_href=str(pp.get("href") or "reports/dashboard.html"),
    )

    cat_pills_html = "".join(
        f'<a class="cat-pill" href="{_esc(c["href"])}" title="进入大分类独立总览页">'
        f'{_esc(c["label"])} <b>{c["count"]}</b> →</a>'
        for c in bt.get("categories") or ()
    )

    fam_pills_html = "".join(
        f'<a class="fam-pill" href="{_esc(f["href"])}" title="进入策略家族专页对比全部变体">'
        f'{_esc(f["family_name"])} '
        f'<span class="fp-meta">{_esc(f["category_label"])} · {f["variant_count"]} 版 →</span></a>'
        for f in bt.get("families") or ()
        if f.get("href")
    )
    fam_section_html = (
        '    <div class="list-title">策略家族专页直达（查看统一规格名片与全变体优缺点横评）</div>\n'
        f'    <div class="pill-row">{fam_pills_html}</div>\n'
        if fam_pills_html
        else ""
    )

    bt_items_html: list[str] = []
    for item in bt.get("recent_items") or ():
        name_el = (
            f'<a href="{_esc(item["href"])}">{_esc(item["display_name"])}</a>'
            if item.get("href")
            else f'<strong>{_esc(item["display_name"])}</strong>'
        )
        mdd = item.get("max_drawdown_pct")
        mdd_s = f"回撤 -{abs(mdd):.1f}%" if mdd is not None else ""
        bt_items_html.append(
            '<li class="item-row">'
            f'<div class="item-main">{name_el}<span class="badge">{_esc(item["category_label"])}</span>'
            f'<div class="item-meta">{_esc(item["date_range"])}</div></div>'
            f'<div class="item-right">年化 {_fmt_pct_span(item.get("ann_return_pct"))}'
            f'<div class="item-meta">{_esc(mdd_s)}</div></div>'
            '</li>'
        )
    bt_recent_html = (
        f'<ul class="item-list">{"".join(bt_items_html)}</ul>'
        if bt_items_html
        else '<div class="empty">尚无历史回测记录；运行策略回测或研究后自动在此聚合展示。</div>'
    )

    pp_items_html: list[str] = []
    for item in pp.get("highlights") or ():
        tech_tip = f' title="{_esc(item["strategy_id"])} · v{_esc(item["strategy_version"])}"' if hide_ids else ""
        name_el = (
            f'<a href="{_esc(item["href"])}"{tech_tip}>{_esc(item["strategy_name"])} v{_esc(item["strategy_version"])}</a>'
            if item.get("href")
            else f'<strong{tech_tip}>{_esc(item["strategy_name"])} v{_esc(item["strategy_version"])}</strong>'
        )
        status_badge = "" if item.get("is_active") else '<span class="badge badge-idle">空仓归档</span>'
        meta_prefix = "" if hide_ids else f'<code>{_esc(item["strategy_id"])}</code> · '
        pp_items_html.append(
            '<li class="item-row">'
            f'<div class="item-main">{name_el}{status_badge}'
            f'<div class="item-meta">{meta_prefix}持仓 {item["positions_count"]} 只 · 最近 {_esc(item.get("last_trading_day") or "—")}</div></div>'
            f'<div class="item-right">{_fmt_pct_span(item.get("total_return_pct"))}'
            f'<div class="item-meta">累计收盘收益</div></div>'
            '</li>'
        )
    pp_recent_html = (
        f'<ul class="item-list">{"".join(pp_items_html)}</ul>'
        if pp_items_html
        else '<div class="empty">当前尚未初始化任何前向模拟账户。</div>'
    )

    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>\n{_PORTAL_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        f"{nav_html}\n"
        '<header class="hero">\n'
        '  <div class="brand">QUANT LOCAL · UNIFIED REPORT PORTAL '
        '<span class="pill pill-gold">双主入口总览</span> '
        '<span class="pill pill-safe">离线单文件 · 零外链 · 永不接入实盘下单</span></div>\n'
        f'  <h1>{_esc(title)}</h1>\n'
        '  <div class="meta">'
        f'历史回测 / 方案总计：<b>{bt["total_records"]}</b> 条　|　'
        f'独立模拟账户：<b>{pp["accounts_count"]}</b> 个（活跃 <b>{pp["active_accounts_count"]}</b>）　|　'
        f'模拟盘最新数据日：<b>{_esc(pp.get("latest_day") or "尚无记录")}</b>　|　'
        f'刷新时刻：<b>{_esc(_fmt_dt(data["generated_at"]))}</b>'
        "</div>\n"
        "</header>\n"
        '<div class="hub-grid">\n'
        '  <section class="hub-card bt-card">\n'
        '    <div class="hub-head">\n'
        '      <div><h2>历史回测中心</h2><div class="hub-sub">大分类总览 → 策略家族专页 → 单份因果诊断详报</div></div>\n'
        f'      <a class="hub-cta" href="{_esc(bt["href"])}">进入历史回测中心 →</a>\n'
        '    </div>\n'
        '    <div class="kpi-strip">\n'
        f'      <div class="kpi-mini"><div class="v">{bt["total_records"]}</div><div class="k">策略回测与方案总计</div></div>\n'
        f'      <div class="kpi-mini"><div class="v">{bt["with_report_count"]}</div><div class="k">已导出脱敏复盘报告</div></div>\n'
        f'      <div class="kpi-mini"><div class="v">{len(bt.get("categories") or ())}</div><div class="k">策略大分类总览页</div></div>\n'
        '    </div>\n'
        '    <div class="list-title">按策略大分类直达独立总览页（多因子下挂单因子体检子页）</div>\n'
        f'    <div class="pill-row">{cat_pills_html}</div>\n'
        f'{fam_section_html}'
        '    <div class="list-title">最近历史回测 / 研究方案</div>\n'
        f'    {bt_recent_html}\n'
        '  </section>\n'
        '  <section class="hub-card paper-card">\n'
        '    <div class="hub-head">\n'
        '      <div><h2>模拟盘中心</h2><div class="hub-sub">全策略横向对比 → 单策略累计模拟报告 → 单日操作单</div></div>\n'
        f'      <a class="hub-cta" href="{_esc(pp["href"])}">进入模拟盘中心 →</a>\n'
        '    </div>\n'
        '    <div class="kpi-strip">\n'
        f'      <div class="kpi-mini"><div class="v">{pp["accounts_count"]}</div><div class="k">模拟账户（活跃 {pp["active_accounts_count"]}）</div></div>\n'
        f'      <div class="kpi-mini"><div class="v">{pp["active_positions_count"]}</div><div class="k">当前持仓笔数（{pp["accounts_with_positions"]} 户）</div></div>\n'
        f'      <div class="kpi-mini"><div class="v">{pp["filled_trades_count"]}</div><div class="k">累计模拟成交笔数</div></div>\n'
        '    </div>\n'
        '    <div class="list-title">前向模拟策略直达（点击进入第二层单策略累计模拟报告）</div>\n'
        f'    {pp_recent_html}\n'
        '  </section>\n'
        '</div>\n'
        '<div class="tip-bar">'
        '<strong>本地离线浏览提示：</strong>在私人工作区根目录执行 <code>python -m http.server</code>，浏览器打开根路径即自动进入本总览页；'
        '全站页面间全部采用纯相对路径跳转、零外链依赖。模拟盘详情页含绝对资金与持仓明细，仅限本机自查，严禁直接对外发布。'
        '</div>\n'
        "<footer>"
        "本总览页为纯单文件离线脱敏 HTML（不含绝对资金额、本机路径与 API 密钥），由本地量化系统自动同步刷新。<br>"
        f"根入口 <code>{DEFAULT_PORTAL_FILENAME}</code> · 刷新时间 {_esc(_fmt_dt(data['generated_at']))}"
        "</footer>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


def export_root_portal(
    settings: Settings,
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    strategy_meta: Mapping[str, Mapping[str, Any]] | None = None,
    factor_index_stats: Mapping[str, Any] | None = None,
    dashboard_data: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> ExportedRootPortal:
    """渲染、执行零泄漏自检并原子落盘根目录总入口 `<private>/index.html`。"""
    now_dt = _ensure_tz(now)
    dest = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else (settings.root.expanduser().resolve() / DEFAULT_PORTAL_FILENAME)
    )
    if dest == SOURCE_ROOT or SOURCE_ROOT in dest.parents:
        raise ReportError(f"隔离红线拦截：严禁将门户入口写入源码仓库: {dest.name}")
    for sub in ("factors", "strategies", "runs", "accounts"):
        sub_p = settings.path(sub).expanduser().resolve()
        if dest == sub_p or sub_p in dest.parents:
            raise ReportError(f"隔离红线拦截：严禁将门户入口写入 {sub}/ 目录: {dest.name}")

    data = build_root_portal_data(
        settings,
        title=title,
        backtests=backtests,
        multifactor_studies=multifactor_studies,
        strategy_meta=strategy_meta,
        factor_index_stats=factor_index_stats,
        dashboard_data=dashboard_data,
        portal_dir=dest.parent,
        now=now_dt,
    )
    html_text = render_root_portal_html(data)
    ctx = build_sanitize_context(settings, include_account_amounts=False)
    leaks = find_leaks(html_text, ctx)
    if leaks:
        raise ReportError("根目录总览门户脱敏自检未通过，已中止导出: " + "；".join(leaks))

    _atomic_write_text(dest, html_text)
    return ExportedRootPortal(
        html_path=dest,
        html_filename=dest.name,
        generated_at=now_dt,
        backtest_total_records=int(data["backtest_center"]["total_records"]),
        paper_accounts_count=int(data["paper_center"]["accounts_count"]),
        paper_active_accounts_count=int(data["paper_center"]["active_accounts_count"]),
        leaks=(),
    )


def refresh_portal_pages(
    settings: Settings,
    *,
    refresh_backtest_hub: bool = True,
    refresh_paper: bool = True,
    refresh_root: bool = True,
    account_keys: Sequence[tuple[str, str]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """按需只读刷新历史回测中心、模拟盘单策略报告+总览与根目录总入口（单轮复用 hub_inputs 与 dashboard_data，严守 report/ 单向依赖）。"""
    now_dt = _ensure_tz(now)
    out: dict[str, Any] = {}

    eff_bt: Sequence[Mapping[str, Any]] | None = None
    eff_mf: Sequence[Mapping[str, Any]] | None = None
    eff_meta: Mapping[str, Mapping[str, Any]] | None = None
    eff_sf: Mapping[str, Any] | None = None
    if refresh_backtest_hub or refresh_paper or refresh_root:
        prov_fn = get_backtest_hub_provider()
        if prov_fn is not None:
            try:
                prov = prov_fn(settings)
            except Exception:  # noqa: BLE001
                prov = {}
            if isinstance(prov, Mapping):
                eff_bt = prov.get("backtests") or ()
                eff_mf = prov.get("multifactor_studies") or ()
                if isinstance(prov.get("strategy_meta"), Mapping):
                    eff_meta = prov.get("strategy_meta")
                eff_sf = prov.get("factor_index_stats")
        if eff_meta is None:
            eff_meta = get_strategy_meta_from_provider(settings)

    if refresh_backtest_hub:
        hub: ExportedBacktestHub = export_backtest_hub(
            settings,
            backtests=eff_bt,
            multifactor_studies=eff_mf,
            strategy_meta=eff_meta,
            factor_index_stats=eff_sf,
            now=now_dt,
        )
        out["backtest_hub"] = hub.to_dict()

    dash_data: Mapping[str, Any] | None = None
    if refresh_paper:
        accs = export_all_account_reports(
            settings,
            now=now_dt,
            strategy_meta_map=eff_meta,
            backtests=eff_bt,
            multifactor_studies=eff_mf,
            account_keys=account_keys,
        )
        dash: ExportedDashboard = export_dashboard(
            settings,
            now=now_dt,
            sync_account_reports=False,
            strategy_meta=eff_meta,
            backtests=eff_bt,
            multifactor_studies=eff_mf,
        )
        dash_data = dash.dashboard_data
        out["account_reports_count"] = len(accs)
        out["dashboard"] = dash.to_dict()
    if refresh_root:
        root_exp: ExportedRootPortal = export_root_portal(
            settings,
            backtests=eff_bt,
            multifactor_studies=eff_mf,
            strategy_meta=eff_meta,
            factor_index_stats=eff_sf,
            dashboard_data=dash_data,
            now=now_dt,
        )
        out["root_portal"] = root_exp.to_dict()
    return out
