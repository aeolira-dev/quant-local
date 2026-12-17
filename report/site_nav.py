"""全站双主入口共享顶栏导航、开放式策略分类显示与附属研究子页挂接（纯标准库）。

设计约束：
- 严格遵守 report/ 单向依赖红线：仅导入标准库与 core.models；
- 全站所有离线 HTML 共享同一条顶部导航栏：根目录总入口 + [ 历史回测中心 ] | [ 模拟盘中心 ]；
- 所有链接一律使用纯相对路径，零外链、零本机绝对路径、打印自动隐藏。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import html
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from core.config import SUBDIRS, Settings
from core.models import (
    DEFAULT_STRATEGY_CATEGORY,
    NATIVE_MULTIFACTOR_CATEGORY,
    STRATEGY_CATEGORY_LABELS,
)

_ASCII_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class CategorySubpage:
    """挂载在特定策略类型分页之下的附属研究子页声明（扁平数据结构）。"""

    category: str
    key: str
    title: str
    description: str
    rel_path_from_root: str = ""
    badge: str = "附属研究子页"
    subdir: str | None = None
    rel_path_in_subdir: str | None = None

    def resolve_path(self, settings: Settings) -> Path:
        """结合 Settings.path(...) 动态解析附属子页真实路径（兼容 subdir 与传统 rel_path_from_root）。"""
        if self.subdir is not None:
            base = settings.path(self.subdir)
            sub_rel = str(self.rel_path_in_subdir or "").replace("\\", "/").lstrip("/")
            return (base / sub_rel).expanduser().resolve() if sub_rel else base.expanduser().resolve()
        raw = str(self.rel_path_from_root or "").replace("\\", "/").lstrip("/")
        for sub in SUBDIRS:
            prefix = f"{sub}/"
            if raw.startswith(prefix):
                return (settings.path(sub) / raw[len(prefix) :]).expanduser().resolve()
        return (settings.root / raw).expanduser().resolve()


BUILTIN_CATEGORY_SUBPAGES: tuple[CategorySubpage, ...] = (
    CategorySubpage(
        category=NATIVE_MULTIFACTOR_CATEGORY,
        key="single_factor_index",
        title="单因子体检报告总索引",
        description="标准 PIT 初池七步单因子检验、IC 衰减、分层单调性与排雷汇总（多因子合成的底层因子体检子页）。",
        badge="底层因子体检",
        subdir="data",
        rel_path_in_subdir="research/reports/index.html",
    ),
    CategorySubpage(
        category=NATIVE_MULTIFACTOR_CATEGORY,
        key="multifactor_index",
        title="多因子研究独立总索引（含样本内消融网格）",
        description="保留全部多因子合成方案定性评级、配方拆解与可折叠样本内消融×调仓频率全量网格表。",
        badge="样本内消融网格",
        subdir="data",
        rel_path_in_subdir="research/multifactor_reports/index.html",
    ),
)

_EXTRA_CATEGORY_SUBPAGES: list[CategorySubpage] = []


def register_category_subpage(subpage: CategorySubpage) -> None:
    """为任意策略分类追加挂载附属研究子页（按 (category, key) 去重覆盖）。"""
    for idx, existing in enumerate(_EXTRA_CATEGORY_SUBPAGES):
        if existing.category == subpage.category and existing.key == subpage.key:
            _EXTRA_CATEGORY_SUBPAGES[idx] = subpage
            return
    _EXTRA_CATEGORY_SUBPAGES.append(subpage)


def get_category_subpages(
    category: str | None = None,
    *,
    extra_subpages: Sequence[CategorySubpage] = (),
) -> tuple[CategorySubpage, ...]:
    """返回内置与扩展注册的附属研究子页（可按策略分类过滤）。"""
    by_key: dict[tuple[str, str], CategorySubpage] = {}
    for item in (*BUILTIN_CATEGORY_SUBPAGES, *_EXTRA_CATEGORY_SUBPAGES, *extra_subpages):
        by_key[(item.category, item.key)] = item
    items = list(by_key.values())
    if category is not None:
        items = [it for it in items if it.category == category]
    return tuple(items)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def normalize_root_prefix(root_prefix: str) -> str:
    """规范化指向工作区根目录的纯相对路径前缀（'' / '../' / '../../' 等）。"""
    cleaned = str(root_prefix or "").replace("\\", "/").strip()
    if not cleaned or cleaned in (".", "./"):
        return ""
    return cleaned if cleaned.endswith("/") else (cleaned + "/")


def rel_href(from_dir: Path, target_path: Path) -> str | None:
    """计算 from_dir -> target_path 的纯 POSIX 相对路径；跨盘符或异常返回 None。"""
    try:
        rel = os.path.relpath(target_path.resolve(), from_dir.resolve())
    except (OSError, ValueError):
        return None
    posix = rel.replace("\\", "/")
    if not posix or posix.startswith("/") or "://" in posix:
        return None
    if len(posix) >= 2 and posix[1] == ":":
        return None
    return posix


def category_slug(category: str) -> str:
    """将开放式策略分类名转为合法、确定性的 HTML ID / URL Hash 锚点后缀。"""
    code = str(category or DEFAULT_STRATEGY_CATEGORY).strip() or DEFAULT_STRATEGY_CATEGORY
    if _ASCII_SLUG_RE.match(code):
        return f"cat-{code.lower()}"
    digest = hashlib.sha1(code.encode("utf-8")).hexdigest()[:8]
    return f"cat-u-{digest}"


def resolve_category_display(
    category: str | None,
    *,
    custom_labels: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[str, str, str]:
    """解析策略分类的规范键、中文展示名与说明（仅原生内建 multifactor 与 other，其余开放映射或原样展示）。"""
    raw = str(category).strip() if isinstance(category, str) and category.strip() else DEFAULT_STRATEGY_CATEGORY
    code = raw.lower() if raw.lower() in (NATIVE_MULTIFACTOR_CATEGORY, DEFAULT_STRATEGY_CATEGORY) else raw
    if custom_labels:
        if code in custom_labels:
            lbl, desc = custom_labels[code]
            return code, (lbl or code), desc
        if raw in custom_labels:
            lbl, desc = custom_labels[raw]
            return code, (lbl or raw), desc
    if code in STRATEGY_CATEGORY_LABELS:
        lbl, desc = STRATEGY_CATEGORY_LABELS[code]
        return code, lbl, desc
    return code, code, ""


SITE_NAV_CSS = """
.site-nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;background:#0f172a;color:#e2e8f0;border-radius:12px;padding:10px 16px;margin:0 0 14px;box-shadow:0 4px 14px rgba(15,23,42,.12)}
.site-nav-brand{display:inline-flex;align-items:center;gap:8px;color:#fff;font-weight:800;font-size:13.5px;letter-spacing:.9px;text-decoration:none;white-space:nowrap}
.site-nav-brand:hover{color:#fde68a}
.site-nav-brand .brand-dot{width:8px;height:8px;border-radius:50%;background:#f59e0b;display:inline-block}
.site-nav-tabs{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.site-nav-tab{display:inline-flex;align-items:center;gap:6px;padding:6px 14px;border-radius:8px;font-size:13px;font-weight:700;color:#cbd5e1;text-decoration:none;border:1px solid rgba(255,255,255,.12);background:rgba(255,255,255,.04);transition:background .12s,color .12s,border-color .12s;white-space:nowrap}
.site-nav-tab:hover{color:#fff;background:rgba(255,255,255,.12);border-color:rgba(255,255,255,.28)}
.site-nav-tab.active{background:#f8fafc;color:#0f172a;border-color:#f8fafc;box-shadow:0 1px 4px rgba(15,23,42,.2)}
.site-nav-sep{color:rgba(255,255,255,.24);font-size:12px;user-select:none}
.site-subnav{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin:-4px 0 14px;padding:8px 14px;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;font-size:12.5px}
.site-crumb{display:flex;align-items:center;gap:6px;flex-wrap:wrap;color:#64748b}
.site-crumb a{color:#334155;font-weight:700;text-decoration:none}
.site-crumb a:hover{color:#0f172a;text-decoration:underline}
.site-crumb .crumb-cur{color:#0f172a;font-weight:700}
.site-crumb .crumb-sep{color:#94a3b8}
.site-subnav-links{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.site-subnav-links a{display:inline-flex;align-items:center;gap:5px;padding:4px 11px;border-radius:7px;border:1px solid #cbd5e1;background:#f8fafc;color:#1e293b;font-size:12.3px;font-weight:700;text-decoration:none;white-space:nowrap}
.site-subnav-links a:hover{border-color:#94a3b8;background:#e2e8f0;color:#0f172a}
.site-subnav-links a.sub-primary{background:#eff6ff;border-color:#bfdbfe;color:#1d4ed8}
.site-subnav-links a.sub-primary:hover{background:#dbeafe;border-color:#93c5fd}
@media(max-width:640px){.site-nav{padding:10px 12px}.site-subnav{padding:8px 12px}}
@media print{.site-nav,.site-subnav{display:none!important}}
""".strip()


def site_nav_hrefs(settings: Settings, from_dir: Path) -> dict[str, str]:
    """基于当前页面目录与 Settings.path(...) 动态计算全站三大主入口相对链接。"""
    eff_dir = from_dir.expanduser().resolve()
    root_idx = settings.root.expanduser().resolve() / "index.html"
    bt_idx = (settings.path("data") / "backtests" / "index.html").expanduser().resolve()
    paper_idx = (settings.path("reports") / "dashboard.html").expanduser().resolve()
    return {
        "home_href": rel_href(eff_dir, root_idx) or "index.html",
        "backtest_href": rel_href(eff_dir, bt_idx) or "data/backtests/index.html",
        "paper_href": rel_href(eff_dir, paper_idx) or "reports/dashboard.html",
    }


def render_site_nav(
    root_prefix: str = "",
    *,
    active: str = "",
    breadcrumbs: Sequence[tuple[str, str | None]] = (),
    extra_links: Sequence[tuple[str, str]] = (),
    extra_html: str = "",
    home_href: str | None = None,
    backtest_href: str | None = None,
    paper_href: str | None = None,
) -> str:
    """渲染全站统一顶栏（根入口 + 历史回测中心 | 模拟盘中心）及可选二级面包屑/快捷返回条。"""
    prefix = normalize_root_prefix(root_prefix)
    eff_home = home_href if home_href is not None else f"{prefix}index.html"
    eff_bt = backtest_href if backtest_href is not None else f"{prefix}data/backtests/index.html"
    eff_paper = paper_href if paper_href is not None else f"{prefix}reports/dashboard.html"

    bt_cls = "site-nav-tab active" if active == "backtest" else "site-nav-tab"
    paper_cls = "site-nav-tab active" if active == "paper" else "site-nav-tab"
    home_aria = ' aria-current="page"' if active == "home" else ""
    bt_aria = ' aria-current="page"' if active == "backtest" else ""
    paper_aria = ' aria-current="page"' if active == "paper" else ""

    parts: list[str] = [
        '<nav class="site-nav" aria-label="全站主导航">',
        f'  <a class="site-nav-brand" href="{_esc(eff_home)}"{home_aria}>'
        '<i class="brand-dot" aria-hidden="true"></i>QUANT LOCAL</a>',
        '  <div class="site-nav-tabs">',
        f'    <a class="{bt_cls}" href="{_esc(eff_bt)}"{bt_aria}>历史回测中心</a>',
        '    <span class="site-nav-sep" aria-hidden="true">|</span>',
        f'    <a class="{paper_cls}" href="{_esc(eff_paper)}"{paper_aria}>模拟盘中心</a>',
        '  </div>',
        '</nav>',
    ]

    if breadcrumbs or extra_links or extra_html:
        crumb_items: list[str] = []
        for idx, (label, href) in enumerate(breadcrumbs):
            if idx > 0:
                crumb_items.append('<span class="crumb-sep" aria-hidden="true">/</span>')
            if href:
                crumb_items.append(f'<a href="{_esc(href)}">{_esc(label)}</a>')
            else:
                crumb_items.append(f'<span class="crumb-cur">{_esc(label)}</span>')

        link_items: list[str] = []
        for idx, (label, href) in enumerate(extra_links):
            cls = ' class="sub-primary"' if idx == 0 else ""
            link_items.append(f'<a{cls} href="{_esc(href)}">{_esc(label)}</a>')

        parts.append('<div class="site-subnav" role="navigation" aria-label="页面上下文导航">')
        if crumb_items:
            parts.append(f'  <div class="site-crumb">{"".join(crumb_items)}</div>')
        else:
            parts.append('  <div class="site-crumb"></div>')
        if link_items or extra_html:
            parts.append(f'  <div class="site-subnav-links">{"".join(link_items)}{extra_html}</div>')
        parts.append('</div>')

    return "\n".join(parts)
