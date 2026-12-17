"""策略历史回测离线脱敏 HTML 复盘报告与主入口一「历史回测中心」渲染器（纯标准库，零外链）。

设计约束：
- 严格遵循 `report/` 单向依赖红线：仅导入标准库、`core`、`report.charts`、`report.sanitize`、`report.site_nav`，
  严禁导入 `research`、`backtest`、`data`、`factors`、`strategies`、`entry`、`polars`、`pandas`、`sqlite3`、`urllib`；
- 跨模块数据（`bt_*.json` 列表、多因子研究列表、策略 `META.category` 等）一律经 `register_backtest_hub_provider` 回调注入；
- 强制剥离绝对资金额与股数字段并通过 `find_leaks` 零泄漏闸门；
- 全站相对路径零断链，兼容缺省 `category` / `strategy_name` 的存量 `bt_*.json`。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, datetime
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import time as time_mod
from typing import Any, Callable, Mapping, Sequence

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI, now_shanghai
from core.models import (
    DEFAULT_STRATEGY_CATEGORY,
    GAP_CODES,
    NATIVE_MULTIFACTOR_CATEGORY,
    normalize_param_labels,
)
from report.backtest_attribution import (
    build_auto_diagnosis,
    derive_drawdown_stats,
    enrich_stage_breakdown_with_benchmark,
    extract_normalized_nav,
    run_backtest_attribution,
)
from report.charts import (
    CHART_INTERACTIVE_CSS,
    CHART_SYNC_SCRIPT,
    PALETTE,
    render_line_chart_svg,
)
from report.html_renderer import (
    PARAM_LABELS as _BASE_PARAM_LABELS,
    _fmt_param_row as _fmt_shared_param_row,
    _resolve_param_label as _resolve_shared_param_label,
)
from report.report_index import resolve_account_report_path
from report.sanitize import (
    ReportError,
    SanitizeContext,
    build_sanitize_context,
    find_leaks,
    sanitize_account_event_text,
    sanitize_data,
    sanitize_text,
)
from report.site_nav import (
    SITE_NAV_CSS,
    CategorySubpage,
    category_slug,
    get_category_subpages,
    rel_href,
    render_site_nav,
    resolve_category_display,
    site_nav_hrefs,
)

DEFAULT_BACKTEST_HUB_FILENAME = "index.html"
TRADING_DAYS_PER_YEAR = 252
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.\-]+")
_REPORT_REV_RE = re.compile(r"^(?P<report_id>.+?)(?:_r(?P<rev>\d+))?\.html$")
_YUAN_AMOUNT_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?\s*(?:万元|元|CNY|RMB)")

_AMOUNT_KEYS_TO_STRIP = frozenset(
    {
        "initial_cash_cents",
        "initial_cash_yuan",
        "cash_cents",
        "final_cash_cents",
        "market_value_cents",
        "equity_cents",
        "final_equity_cents",
        "cost_basis_cents",
        "gross_cents",
        "slippage_cents",
        "commission_cents",
        "stamp_tax_cents",
        "net_cash_delta_cents",
        "realized_pnl_cents",
        "realized_pnl_delta_cents",
        "unrealized_pnl_cents",
        "total_traded_gross_cents",
        "total_commission_cents",
        "total_stamp_tax_cents",
        "total_slippage_cents",
        "total_fees_cents",
        "total_dividend_cash_cents",
    }
)

_AMOUNT_KEY_SUBSTRINGS_TO_STRIP: tuple[str, ...] = (
    "cash_cents",
    "cost_basis_cents",
    "market_value_cents",
    "equity_cents",
    "gross_cents",
    "pnl_cents",
    "pnl_delta_cents",
)

_CORPORATE_ACTION_SHARE_KEYS = frozenset(
    {
        "shares",
        "old_shares",
        "new_shares",
        "bonus_shares",
        "allotment_shares",
        "total_shares",
        "sellable_shares",
        "locked_today_shares",
    }
)

_MODE_LABELS: dict[str, str] = {
    "strategy_reuse": "精确策略复用回测",
    "panel_vectorized": "面板向量化高速回测",
    "panel_buffered": "缓冲区面板回测",
}

_EXEC_PRICE_LABELS: dict[str, str] = {
    "open": "次日开盘价撮合",
    "close": "当日收盘价撮合",
}

_REJECT_CODE_LABELS: dict[str, str] = {
    "LIMIT_UP_BLOCKED": "涨停无法买入",
    "LIMIT_UP_NO_BUY": "涨停无法买入",
    "LIMIT_DOWN_BLOCKED": "跌停无法卖出",
    "LIMIT_DOWN_NO_SELL": "跌停无法卖出",
    "SUSPENDED": "停牌不可交易",
    "SUSPENDED_OR_NO_PRICE": "停牌或缺少有效价格",
    "T1_LOCKED": "T+1 当日锁仓限卖",
    "INSUFFICIENT_CASH": "可用资金不足",
    "INSUFFICIENT_CASH_LOCKED_BY_SELL": "卖出受阻导致可用资金锁定不足",
    "INSUFFICIENT_SHARES": "可卖持仓不足",
    "NO_POSITION": "无该标的持仓",
    "INVALID_LOT_SIZE": "不符合 A 股整手规则",
    "MAX_PRICE_EXCEEDED": "超过最高可接受限价",
    "ABOVE_MAX_PRICE": "超过最高可接受限价",
    "NO_PRICE": "缺少有效撮合行情",
    "UNKNOWN_SYMBOL": "证券代码不在历史标的全集中",
    "NON_TRADING_DAY": "非交易日不可成交",
    "RESTATEMENT_COOLDOWN": "财报重述冷静期拦截",
    "EXCEEDS_PARTICIPATION_CAP": "超出当日成交额参与率上限（缩量后不足一手）",
    "UNKNOWN": "未知拒单原因",
}

_BUILTIN_FACTOR_LABELS: dict[str, str] = {
    "ret_5d": "5日复权收益率",
    "ret_20d": "20日复权收益率",
    "momentum_12_1": "12-1月中期动量",
    "amount_mean_20d": "20日均成交额",
    "turnover_mean_20d": "20日平均换手率",
    "ma10_bias": "10日复权均线乖离率",
    "ma20_bias": "20日复权均线乖离率",
    "ma60_bias": "60日均线乖离率",
    "volatility_20d": "20日收益波动率",
    "pullback_high_10d": "距10日高点回撤",
    "volume_ratio_5d": "5日量比",
    "moneyflow_net_inflow_rate": "主力资金净流入占比",
    "book_to_market": "账面市值比(1/PB)",
    "log_market_cap": "对数总市值",
    "deducted_ep_ttm": "扣非盈利收益率(E/P)",
    "roe_ttm": "净资产收益率(ROE TTM)",
    "earnings_cash_content_ttm": "盈利现金含量(TTM)",
    "revenue_growth_ttm": "营业收入同比增速",
    "debt_to_assets": "资产负债率",
    "holder_num_change_pct": "股东户数环比变化率",
    "top10_float_ratio": "前十大流通股东合计占比",
    "holder_net_trade_ratio_90d": "近90日股东净增减持占比",
    "equity_pledge_ratio": "股权质押占总股本比",
    "upcoming_float_unlock_ratio_90d": "未来90日限售解禁占总股本比",
    "pead_profit_accel": "扣非利润增速加速度",
    "pead_rev_accel": "营收增速加速度",
}

_BACKTEST_PARAM_LABELS: dict[str, tuple[str, str]] = {
    "top_n": ("目标持仓数量", "只"),
    "buffer_rank": ("缓冲留存池名次上限", "只"),
    "rebalance_every_n_days": ("调仓周期", "日"),
    "rebalance_freq": ("调仓周期", "日"),
    "scoring_method": ("多因子合成打分口径", ""),
    "cap_quantile": ("因子头部截断分位", ""),
    "min_market_cap_yi": ("总市值下限", ""),
    "max_market_cap_yi": ("总市值上限", ""),
    "max_industry_weight": ("单行业权重上限", ""),
    "factor_weights": ("因子合成权重", ""),
    "weights": ("权重配置", ""),
    "factors": ("核心参与因子", ""),
    "benchmark_code": ("择时基准指数代码", ""),
    "ma_window": ("择时均线窗口", "日"),
    "floor_position_ratio": ("弱势保底仓位比例", ""),
    "base_weight": ("保底基础仓位", ""),
    "min_position_ratio": ("最低仓位比例", ""),
    "hysteresis_band": ("均线迟滞带宽", ""),
    "lookback": ("历史回看窗口", "日"),
    "min_list_days": ("新股上市最少交易日", "日"),
    "scheme_id": ("多因子合成方案编号", ""),
    "study_id": ("关联研究归档编号", ""),
    "stop_loss_atr_mult": ("ATR 止损倍数", "倍"),
    "trailing_stop_atr_mult": ("ATR 移动止盈倍数", "倍"),
    "atr_window": ("波动率 ATR 窗口", "日"),
    "max_daily_amount_participation_pct": ("单笔买入当日成交额参与率上限", "%"),
}

_FEE_KEY_LABELS: dict[str, str] = {
    "commission_rate_bps": "双边佣金费率 (bps)",
    "stamp_tax_sell_bps": "卖出印花税率 (bps)",
    "slippage_bps": "双边成交滑点 (bps)",
    "min_commission_yuan": "单笔最低佣金 (元)",
}

_MF_VERDICT_BADGES: dict[str, tuple[str, str]] = {
    "pass": ("合格候选", "b-pass"),
    "watch": ("观察待定", "b-watch"),
    "reject": ("淘汰", "b-no"),
}

BacktestHubDataProvider = Callable[[Settings], Mapping[str, Any]]
_BACKTEST_HUB_PROVIDER: BacktestHubDataProvider | None = None

StrategyMetaProvider = Callable[[Settings], Mapping[str, Mapping[str, Any]]]
_STRATEGY_META_PROVIDER: StrategyMetaProvider | None = None

BenchmarkBarsProvider = Callable[
    [Settings, Sequence[str], str, str],
    Mapping[str, Sequence[Mapping[str, Any]]],
]
_BENCHMARK_BARS_PROVIDER: BenchmarkBarsProvider | None = None

BacktestAuxDataProvider = Callable[[Settings], Mapping[str, Any]]
_BACKTEST_AUX_PROVIDER: BacktestAuxDataProvider | None = None

BacktestNavSeriesProvider = Callable[
    [Settings, Sequence[str]],
    Mapping[str, Sequence[tuple[str, float]]],
]
_BACKTEST_NAV_PROVIDER: BacktestNavSeriesProvider | None = None


def register_backtest_hub_provider(provider: BacktestHubDataProvider) -> None:
    """由上层入口装配注册只读历史回测中心数据提供者，严守 report/ 单向依赖红线。"""
    global _BACKTEST_HUB_PROVIDER
    _BACKTEST_HUB_PROVIDER = provider


def get_backtest_hub_provider() -> BacktestHubDataProvider | None:
    """返回已注册的只读历史回测中心数据提供者（未注册返回 None）。"""
    return _BACKTEST_HUB_PROVIDER


def register_strategy_meta_provider(provider: StrategyMetaProvider) -> None:
    """由上层入口装配注册独立的只读策略元信息提供者（不触发回测与研究目录扫描），严守 report/ 单向依赖红线。"""
    global _STRATEGY_META_PROVIDER
    _STRATEGY_META_PROVIDER = provider


def get_strategy_meta_provider() -> StrategyMetaProvider | None:
    """返回已注册的独立只读策略元信息提供者（未注册返回 None）。"""
    return _STRATEGY_META_PROVIDER


def register_benchmark_bars_provider(provider: BenchmarkBarsProvider) -> None:
    """由上层入口装配注册本地基准指数日线只读提供者（供图 2A 叠加与归因分析，严守 report/ 单向依赖）。"""
    global _BENCHMARK_BARS_PROVIDER
    _BENCHMARK_BARS_PROVIDER = provider


def get_benchmark_bars_provider() -> BenchmarkBarsProvider | None:
    """返回已注册的本地基准指数日线只读提供者（未注册返回 None）。"""
    return _BENCHMARK_BARS_PROVIDER


def register_backtest_aux_provider(provider: BacktestAuxDataProvider) -> None:
    """由上层入口装配注册本地股票名称/申万行业/因子中文名只读提供者（严守 report/ 单向依赖）。"""
    global _BACKTEST_AUX_PROVIDER
    _BACKTEST_AUX_PROVIDER = provider


def get_backtest_aux_provider() -> BacktestAuxDataProvider | None:
    """返回已注册的本地回测归因辅助元数据只读提供者（未注册返回 None）。"""
    return _BACKTEST_AUX_PROVIDER


def register_backtest_nav_provider(provider: BacktestNavSeriesProvider) -> None:
    """由上层入口装配注册只读归一化净值序列提供者（供策略家族专页多变体净值/回撤叠加图，严守 report/ 单向依赖）。"""
    global _BACKTEST_NAV_PROVIDER
    _BACKTEST_NAV_PROVIDER = provider


def get_backtest_nav_provider() -> BacktestNavSeriesProvider | None:
    """返回已注册的只读回测归一化净值序列提供者（未注册返回 None）。"""
    return _BACKTEST_NAV_PROVIDER


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _is_finite(val: Any) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _opt_float(val: Any) -> float | None:
    return float(val) if _is_finite(val) else None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _fmt_num(val: Any, digits: int = 2, *, signed: bool = False, suffix: str = "") -> str:
    if not _is_finite(val):
        return "—"
    num = float(val)
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"{fmt.format(num)}{suffix}"


def _fmt_pct_span(val: Any, digits: int = 2, *, signed: bool = True) -> str:
    if not _is_finite(val):
        return '<span class="muted">—</span>'
    num = float(val)
    cls = "up" if num > 0 else ("down" if num < 0 else "muted")
    sign = "+" if (signed and num > 0) else ""
    return f'<span class="{cls}">{sign}{num:.{digits}f}%</span>'


def _fmt_drawdown_pct(val: Any, digits: int = 2) -> str:
    num = _opt_float(val)
    if num is None:
        return "—"
    mag = abs(num)
    if mag < 1e-9:
        return f"0.{'0' * digits}%"
    return f"-{mag:.{digits}f}%"


def _fmt_days(val: Any) -> str:
    iv = _opt_int(val)
    return f"{iv}日" if iv is not None else "—"


def _fmt_wan(wan: float | None) -> str:
    if not _is_finite(wan):
        return "—"
    v = float(wan)
    if abs(v) >= 100.0 or abs(v - round(v)) < 0.05:
        return f"{int(round(v)):,}万"
    return f"{v:,.1f}万"


def _calc_end_wan(initial_wan: float, total_ret_pct: Any) -> float | None:
    tot = _opt_float(total_ret_pct)
    if tot is None or not _is_finite(initial_wan) or initial_wan <= 0.0:
        return None
    return float(initial_wan) * (1.0 + tot / 100.0)


def _fmt_dt_str(raw: Any) -> str:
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


def _fmt_short_dt(raw: Any) -> str:
    full = _fmt_dt_str(raw)
    return full[:16] if len(full) >= 16 else full


def _heatmap_cell_style(ret: float) -> str:
    if ret > 1e-9:
        alpha = min(0.42, 0.08 + min(abs(ret), 15.0) / 15.0 * 0.34)
        return f"background:rgba(225,29,72,{alpha:.2f});color:#9f1239;font-weight:700"
    if ret < -1e-9:
        alpha = min(0.42, 0.08 + min(abs(ret), 15.0) / 15.0 * 0.34)
        return f"background:rgba(22,163,74,{alpha:.2f});color:#14532d;font-weight:700"
    return "background:#f8fafc;color:#475569"


def _is_sensitive_amount_key(key: Any) -> bool:
    key_l = str(key).strip().lower()
    if not key_l:
        return False
    if key_l in _AMOUNT_KEYS_TO_STRIP or key_l.endswith("_cents"):
        return True
    return any(sub in key_l for sub in _AMOUNT_KEY_SUBSTRINGS_TO_STRIP)


def _strip_sensitive_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_sensitive_keys(v)
            for k, v in obj.items()
            if not _is_sensitive_amount_key(k)
        }
    if isinstance(obj, list):
        return [_strip_sensitive_keys(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_strip_sensitive_keys(item) for item in obj)
    return obj


def _sanitize_corporate_actions_for_appendix(raw_actions: Any, ctx: SanitizeContext) -> Any:
    if not isinstance(raw_actions, list):
        return raw_actions
    if len(raw_actions) > 30:
        return f"[{len(raw_actions)} corporate actions omitted]"
    if ctx.include_account_amounts:
        return raw_actions
    cleaned_list: list[Any] = []
    for item in raw_actions:
        if not isinstance(item, Mapping):
            cleaned_list.append(item)
            continue
        row: dict[str, Any] = {}
        for k, v in item.items():
            key_s = str(k)
            if key_s.strip().lower() in _CORPORATE_ACTION_SHARE_KEYS:
                continue
            if key_s == "note" and isinstance(v, str) and v:
                note_clean = sanitize_account_event_text("corporate_action", None, v, ctx) or ""
                note_clean = _YUAN_AMOUNT_RE.sub("[金额已脱敏]", note_clean)
                row[key_s] = note_clean
            else:
                row[key_s] = v
        cleaned_list.append(row)
    return cleaned_list


def _paths_overlap(path: Path, ancestor: Path) -> bool:
    try:
        p = path.expanduser().resolve()
        a = ancestor.expanduser().resolve()
        return p == a or a in p.parents
    except OSError:
        return False


def _assert_backtest_report_dest(settings: Settings, path: Path) -> Path:
    dest = path.expanduser().resolve()
    if _paths_overlap(dest, SOURCE_ROOT):
        raise ReportError(f"隔离红线拦截：严禁将历史回测报告写入源码仓库: {dest.name}")
    for sub in ("factors", "strategies", "runs", "accounts"):
        if _paths_overlap(dest, settings.path(sub)):
            raise ReportError(f"隔离红线拦截：严禁将历史回测报告写入 {sub}/ 目录: {dest.name}")
    return dest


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


def default_backtests_dir(settings: Settings) -> Path:
    """返回默认历史回测归档目录 `<private>/data/backtests`。"""
    return (settings.path("data") / "backtests").expanduser().resolve()


def default_backtest_reports_dir(settings: Settings) -> Path:
    """返回默认策略回测 HTML 报告目录 `<private>/data/backtests/reports`。"""
    return (default_backtests_dir(settings) / "reports").expanduser().resolve()


def default_backtest_families_dir(settings: Settings) -> Path:
    """返回默认策略家族专页目录 `<private>/data/backtests/families`。"""
    return (default_backtests_dir(settings) / "families").expanduser().resolve()


def default_backtest_categories_dir(settings: Settings) -> Path:
    """返回默认策略大分类总览页目录 `<private>/data/backtests/categories`。"""
    return (default_backtests_dir(settings) / "categories").expanduser().resolve()


_ASCII_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_ASCII_CAT_FILENAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
_BENCH_CODE_RE = re.compile(r"^(H)?(\d{5,6})(?:\.([A-Z]+))?$")


def family_page_filename(family_id: str) -> str:
    """将策略家族 ID 转为稳定、跨平台安全的 HTML 文件名（常规 ASCII 直接为 `<family_id>.html`）。"""
    raw = str(family_id or "").strip() or "unknown_family"
    if _ASCII_FILENAME_RE.match(raw) and len(raw) <= 96 and raw not in (".", ".."):
        return f"{raw}.html"
    safe = _SAFE_ID_RE.sub("_", raw).strip("._")[:64]
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    return f"{safe}_{digest}.html" if safe else f"fam_{digest}.html"


def category_page_filename(category_code: str) -> str:
    """将大分类代码转为稳定、跨平台安全的 HTML 文件名（常规 ASCII 直接为 `<category_code>.html`）。"""
    raw = str(category_code or DEFAULT_STRATEGY_CATEGORY).strip() or DEFAULT_STRATEGY_CATEGORY
    if _ASCII_CAT_FILENAME_RE.match(raw) and len(raw) <= 64:
        return f"{raw.lower()}.html"
    return f"{category_slug(raw)}.html"


def _scan_html_entries(reports_dir: Path, *, skip_names: Sequence[str] = ()) -> tuple[dict[str, str], list[str]]:
    if not reports_dir.is_dir():
        return {}, []
    skip = set(skip_names)
    best: dict[str, tuple[int, str]] = {}
    all_html: list[str] = []
    for entry in sorted(reports_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        if entry.suffix.lower() != ".html" or entry.name in skip:
            continue
        all_html.append(entry.name)
        m = _REPORT_REV_RE.match(entry.name)
        if not m:
            continue
        rid = m.group("report_id")
        rev = int(m.group("rev")) if m.group("rev") else 1
        prev = best.get(rid)
        if prev is None or rev > prev[0] or (rev == prev[0] and entry.name > prev[1]):
            best[rid] = (rev, entry.name)
    return {k: fn for k, (_, fn) in best.items()}, all_html


def scan_backtest_report_files(reports_dir: Path) -> dict[str, str]:
    """扫描 `<private>/data/backtests/reports/`，返回 `backtest_id -> 最新修订版相对文件名`。"""
    exact, _ = _scan_html_entries(reports_dir)
    return exact


def _match_report_filename(item_id: str, exact_map: Mapping[str, str], all_html: Sequence[str]) -> str | None:
    sid = str(item_id or "").strip()
    if not sid:
        return None
    if sid in exact_map:
        return exact_map[sid]
    safe = _SAFE_ID_RE.sub("_", sid)[:96]
    if safe in exact_map:
        return exact_map[safe]
    for fn in sorted(all_html, reverse=True):
        if fn.startswith(f"{sid}_") or fn.startswith(f"{safe}_"):
            return fn
    return None


def _resolve_strategy_category(
    *,
    explicit_category: Any = None,
    strategy_meta: Mapping[str, Any] | None = None,
    strategy_id: str = "",
) -> str:
    """开放式策略分类解析：仅引擎原生识别 multifactor，其余一律读取显式/META 分类或回退 other。"""
    if isinstance(explicit_category, str) and explicit_category.strip():
        c = explicit_category.strip()
        return c.lower() if c.lower() in (NATIVE_MULTIFACTOR_CATEGORY, DEFAULT_STRATEGY_CATEGORY) else c
    if isinstance(strategy_meta, Mapping):
        meta_cat = strategy_meta.get("category")
        if isinstance(meta_cat, str) and meta_cat.strip():
            c = meta_cat.strip()
            return c.lower() if c.lower() in (NATIVE_MULTIFACTOR_CATEGORY, DEFAULT_STRATEGY_CATEGORY) else c
        if strategy_meta.get("rebalance_mode") == "buffered_top_n":
            return NATIVE_MULTIFACTOR_CATEGORY
    if strategy_id == "buffered_panel":
        return NATIVE_MULTIFACTOR_CATEGORY
    return DEFAULT_STRATEGY_CATEGORY


def _extract_preferred_benchmark_code(*param_maps: Mapping[str, Any] | None) -> str | None:
    """从策略参数字典序列中按优先级提取基准指数代码（benchmark_index > benchmark_code > timing_index > benchmark）。"""
    for pmap in param_maps:
        if not isinstance(pmap, Mapping):
            continue
        for key in ("benchmark_index", "benchmark_code", "timing_index", "benchmark"):
            raw = pmap.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip().upper()
    return None


def _benchmark_preference_codes(preferred_code: str | None) -> tuple[str, ...]:
    """根据策略偏好基准生成优先匹配顺序：优先匹配同指全收益（如 000300.SH -> H00300.CSI），再匹配原代码，最后回退默认宽基顺序。"""
    default_order = ("H00852.CSI", "H00300.CSI", "000852.SH", "000300.SH")
    if not preferred_code or not str(preferred_code).strip():
        return default_order
    code = str(preferred_code).strip().upper()
    ordered: list[str] = []
    m = _BENCH_CODE_RE.match(code)
    if m:
        is_tr = bool(m.group(1))
        digits = m.group(2)
        if is_tr:
            price_digits = f"0{digits}" if len(digits) == 5 else digits
            canon_price = "000300" if price_digits == "399300" else price_digits
            tr_digits = canon_price[1:] if (len(canon_price) == 6 and canon_price.startswith("0")) else canon_price
            ordered.extend([code, f"H{tr_digits}.CSI", f"H{digits}.CSI"])
            ordered.extend([f"{canon_price}.SH", f"{canon_price}.SZ", f"{canon_price}.CSI"])
        else:
            canon_price = "000300" if digits == "399300" else digits
            if len(canon_price) == 6 and canon_price.startswith("0"):
                ordered.append(f"H{canon_price[1:]}.CSI")
            ordered.append(f"H{canon_price}.CSI")
            if canon_price != digits:
                ordered.append(f"H{digits}.CSI")
            ordered.append(code)
            ordered.extend([f"{canon_price}.SH", f"{canon_price}.SZ", f"{canon_price}.CSI"])
            if canon_price != digits:
                ordered.extend([f"{digits}.SZ", f"{digits}.SH"])
    else:
        ordered.append(code)
    ordered.extend(default_order)
    return tuple(dict.fromkeys(c for c in ordered if c))


def _pick_primary_benchmark(
    benchmarks: Sequence[Mapping[str, Any]],
    *,
    preferred_code: str | None = None,
    params: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None:
    """选出主对照基准：优先匹配策略参数中的 benchmark_index（优先对应全收益指数），缺省回退中证1000/沪深300。"""
    valid = [
        b
        for b in benchmarks
        if isinstance(b, Mapping)
        and not b.get("missing_reason")
        and _is_finite(b.get("annualized_return_pct"))
    ]
    if not valid:
        return None
    eff_pref = preferred_code or _extract_preferred_benchmark_code(params)
    for code_cand in _benchmark_preference_codes(eff_pref):
        for b in valid:
            if str(b.get("board_code") or "").strip().upper() == code_cand:
                return b
    for b in valid:
        if b.get("is_price_index") is False:
            return b
    return valid[0]


def _downsample_curve(points: list[tuple[str, float]], *, max_points: int = 360) -> list[tuple[str, float]]:
    n = len(points)
    if n <= max_points:
        return points
    step = max(1, (n - 2) // (max_points - 2))
    selected = {0, n - 1}
    for i in range(0, n, step):
        selected.add(i)
    # 保留全局最高/最低点避免视觉失真
    min_i = min(range(n), key=lambda idx: points[idx][1])
    max_i = max(range(n), key=lambda idx: points[idx][1])
    selected.add(min_i)
    selected.add(max_i)
    return [points[i] for i in sorted(selected)]


def _downsample_aligned_curves(
    nav_pts: list[tuple[str, float]],
    dd_pts: list[tuple[str, float]],
    *,
    max_points: int = 360,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """对净值曲线与水下回撤曲线执行联合下采样，确保两图共享完全一致的交易日 x_labels 以保证联动竖线像素级对齐。"""
    n = min(len(nav_pts), len(dd_pts))
    if n <= max_points:
        return nav_pts[:n], dd_pts[:n]
    step = max(1, (n - 2) // (max_points - 2))
    selected = {0, n - 1}
    for i in range(0, n, step):
        selected.add(i)
    selected.add(min(range(n), key=lambda idx: nav_pts[idx][1]))
    selected.add(max(range(n), key=lambda idx: nav_pts[idx][1]))
    selected.add(min(range(n), key=lambda idx: dd_pts[idx][1]))
    selected.add(max(range(n), key=lambda idx: dd_pts[idx][1]))
    indices = sorted(selected)
    return [nav_pts[i] for i in indices], [dd_pts[i] for i in indices]


def _derive_drawdown_stats_from_nav(
    nav_series: Sequence[Mapping[str, Any]],
    initial_cash_cents: float | None = None,
) -> tuple[str | None, str | None, int | None, int | None, str | None]:
    """从原始 nav_series 纯标准库推导 (dd_start, dd_end, dd_recovery_days, max_underwater_days, dd_recovery_date)。"""
    return derive_drawdown_stats(nav_series, initial_cash_cents)


def _extract_configured_secondary_benchmark(
    settings: Settings | None,
    *param_maps: Mapping[str, Any] | None,
) -> str | None:
    """从策略参数或 config.toml [report.backtest].secondary_benchmark 提取副基准指数（传 'none' 关闭副基准叠加）。"""
    for pmap in param_maps:
        if isinstance(pmap, Mapping):
            raw = pmap.get("secondary_benchmark")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    if settings is not None:
        rep_sec = settings.config.get("report")
        if isinstance(rep_sec, Mapping):
            bt_sec = rep_sec.get("backtest")
            if isinstance(bt_sec, Mapping):
                raw = bt_sec.get("secondary_benchmark")
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
    return None


def _extract_custom_stress_windows(settings: Settings | None) -> tuple[dict[str, str], ...] | None:
    """从 config.toml [report.backtest].stress_windows 解析可选自定义压力测试历史窗口。"""
    if settings is None:
        return None
    rep_sec = settings.config.get("report")
    if not isinstance(rep_sec, Mapping):
        return None
    bt_sec = rep_sec.get("backtest")
    if not isinstance(bt_sec, Mapping):
        return None
    raw_list = bt_sec.get("stress_windows")
    if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
        return None
    out: list[dict[str, str]] = []
    for item in raw_list:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        start = str(item.get("start") or item.get("start_date") or "").strip()
        end = str(item.get("end") or item.get("end_date") or "").strip()
        if not (name and start and end):
            continue
        out.append(
            {
                "name": name,
                "start": start,
                "end": end,
                "anchor": str(item.get("anchor") or "prior_close").strip() or "prior_close",
                "tag": str(item.get("tag") or "").strip(),
            }
        )
    return tuple(out) if out else None


def _select_overlay_benchmark_specs(
    benchmarks: Sequence[Mapping[str, Any]],
    *,
    preferred_code: str | None = None,
    secondary_code: str | None = None,
    params: Mapping[str, Any] | None = None,
) -> list[tuple[str, str, bool]]:
    """选出图 2A 可叠加的基准指数规格 [(board_code, display_name, is_primary), ...]（最多 2 条）。"""
    pb = _pick_primary_benchmark(benchmarks, preferred_code=preferred_code, params=params)
    if pb is None:
        return []
    pb_code = str(pb.get("board_code") or "").strip().upper()
    if not pb_code:
        return []
    pb_name = str(pb.get("name") or pb_code).strip() or pb_code
    specs: list[tuple[str, str, bool]] = [(pb_code, pb_name, True)]

    sec_clean = str(secondary_code or "").strip()
    if sec_clean.lower() in ("none", "off", "false", "disabled"):
        return specs

    target_sec = sec_clean.upper() if sec_clean else "H00300.CSI"
    equiv_set = {"H00300.CSI", "000300.SH", "399300.SZ"} if target_sec == "H00300.CSI" else {target_sec}
    if pb_code not in equiv_set:
        sec_name = "沪深300全收益" if target_sec == "H00300.CSI" else target_sec
        for b in benchmarks:
            if isinstance(b, Mapping) and str(b.get("board_code") or "").strip().upper() == target_sec:
                cand_name = str(b.get("name") or "").strip()
                if cand_name:
                    sec_name = cand_name
                break
        specs.append((target_sec, sec_name, False))
    return specs


def _align_benchmark_curves(
    nav_curve: Sequence[tuple[str, float]],
    bench_specs: Sequence[tuple[str, str, bool]],
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    *,
    ctx: SanitizeContext,
) -> tuple[dict[str, Any], ...]:
    """将本地宽基指数收盘价按策略净值曲线交易日对齐并归一化为起点 1.000（缺数优雅降级跳过）。"""
    if len(nav_curve) < 2 or not bench_specs or not isinstance(benchmark_bars_by_code, Mapping):
        return ()

    bars_upper: dict[str, Sequence[Mapping[str, Any]]] = {
        str(k).strip().upper(): v
        for k, v in benchmark_bars_by_code.items()
        if str(k).strip() and isinstance(v, Sequence)
    }
    if not bars_upper:
        return ()

    nav_days = [str(d) for d, _ in nav_curve]
    curves: list[dict[str, Any]] = []
    for code, raw_name, is_primary in bench_specs:
        rows = bars_upper.get(code.upper())
        if not rows:
            continue
        close_by_day: dict[str, float] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            td = str(row.get("trade_date") or "").strip()
            c_val = _opt_float(row.get("close"))
            if td and c_val is not None and c_val > 0.0:
                close_by_day[td] = c_val
        aligned_days = [d for d in nav_days if d in close_by_day]
        if len(aligned_days) < 2:
            continue
        base_close = close_by_day[aligned_days[0]]
        if base_close <= 0.0:
            continue
        norm_pts = tuple((d, round(close_by_day[d] / base_close, 6)) for d in aligned_days)
        clean_name = sanitize_text(raw_name, ctx)
        curves.append(
            {
                "board_code": sanitize_text(code, ctx),
                "name": clean_name,
                "color": "#2563eb" if is_primary else "#64748b",
                "stroke_width": 1.7 if is_primary else 1.5,
                "is_primary": is_primary,
                "points": norm_pts,
            }
        )
    return tuple(curves)


def _compute_nav_breakdowns(
    nav_series: Sequence[Mapping[str, Any]],
    initial_cash_cents: float | None = None,
    *,
    rf_annual: float = 0.02,
) -> tuple[
    list[tuple[str, float]],
    list[tuple[str, float]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    float | None,
]:
    """从 nav_series 纯标准库计算归一化净值曲线、动态回撤曲线、逐年盈亏与逐月收益。"""
    if not nav_series:
        return [], [], [], [], None

    ordered = sorted(
        (p for p in nav_series if isinstance(p, Mapping) and p.get("trading_day")),
        key=lambda p: str(p["trading_day"]),
    )
    if not ordered:
        return [], [], [], [], None

    norm_pairs = extract_normalized_nav(ordered, initial_cash_cents)
    if not norm_pairs:
        return [], [], [], [], None

    pos_by_day: dict[str, int] = {}
    for pt in ordered:
        pc = _opt_int(pt.get("positions_count"))
        if pc is not None:
            pos_by_day[str(pt["trading_day"])] = pc

    rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    nav_pts: list[tuple[str, float]] = []
    dd_pts: list[tuple[str, float]] = []

    peak_nav = 1.0
    prev_nav = 1.0
    daily_records: list[dict[str, Any]] = []
    pos_counts: list[int] = []

    for d, nav in norm_pairs:
        if nav > peak_nav:
            peak_nav = nav
        dd_pct = ((nav / peak_nav) - 1.0) * 100.0 if peak_nav > 1e-12 else 0.0
        daily_ret = (nav / prev_nav - 1.0) if prev_nav > 1e-12 else 0.0
        pos_cnt = pos_by_day.get(d)
        if pos_cnt is not None:
            pos_counts.append(pos_cnt)
        nav_pts.append((d, round(nav, 6)))
        dd_pts.append((d, round(dd_pct, 4)))
        daily_records.append(
            {
                "d": d,
                "year": d[:4],
                "ym": d[:7],
                "month": int(d[5:7]) if len(d) >= 7 and d[5:7].isdigit() else 0,
                "nav": nav,
                "prev_nav": prev_nav,
                "ret": daily_ret,
                "positions_count": pos_cnt,
            }
        )
        prev_nav = nav

    if not daily_records:
        return [], [], [], [], None

    # 逐月收益（锚定上月末净值）
    by_ym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in daily_records:
        by_ym[r["ym"]].append(r)
    monthly_breakdown: list[dict[str, Any]] = []
    monthly_ret_by_year: dict[str, list[float]] = defaultdict(list)
    for ym in sorted(by_ym.keys()):
        grp = by_ym[ym]
        start_nav = grp[0]["prev_nav"]
        end_nav = grp[-1]["nav"]
        m_ret = (end_nav / start_nav - 1.0) * 100.0 if start_nav > 1e-12 else 0.0
        yr = grp[0]["year"]
        mo = grp[0]["month"]
        monthly_breakdown.append(
            {
                "ym": ym,
                "year": yr,
                "month": mo,
                "ret_pct": round(m_ret, 4),
                "days": len(grp),
            }
        )
        monthly_ret_by_year[yr].append(m_ret)

    # 逐年盈亏与风控拆解（锚定上年末净值）
    by_year: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in daily_records:
        by_year[r["year"]].append(r)
    yearly_breakdown: list[dict[str, Any]] = []
    for yr in sorted(by_year.keys()):
        grp = by_year[yr]
        start_nav = grp[0]["prev_nav"]
        end_nav = grp[-1]["nav"]
        y_ret = (end_nav / start_nav - 1.0) * 100.0 if start_nav > 1e-12 else 0.0
        # 年内最大回撤（以进入该年时的净值为初始高点）
        yr_peak = start_nav
        yr_mdd = 0.0
        for rec in grp:
            if rec["nav"] > yr_peak:
                yr_peak = rec["nav"]
            elif yr_peak > 1e-12:
                dd = (1.0 - rec["nav"] / yr_peak) * 100.0
                if dd > yr_mdd:
                    yr_mdd = dd
        rets = [rec["ret"] for rec in grp]
        ann_vol: float | None = None
        sharpe: float | None = None
        if len(rets) >= 2:
            mean_r = sum(rets) / len(rets)
            var_r = sum((x - mean_r) ** 2 for x in rets) / (len(rets) - 1)
            std_r = math.sqrt(max(0.0, var_r))
            ann_vol = round(std_r * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0, 2)
            if std_r > 1e-12:
                sharpe = round(((mean_r - rf_daily) / std_r) * math.sqrt(TRADING_DAYS_PER_YEAR), 3)
        calmar = round(y_ret / yr_mdd, 3) if yr_mdd > 1e-9 else None
        m_rets = monthly_ret_by_year.get(yr) or []
        m_win_rate = round(sum(1 for x in m_rets if x > 1e-9) / len(m_rets) * 100.0, 1) if m_rets else None
        yr_pos = [rec["positions_count"] for rec in grp if rec["positions_count"] is not None]
        avg_pos = round(sum(yr_pos) / len(yr_pos), 1) if yr_pos else None
        yearly_breakdown.append(
            {
                "year": yr,
                "ret_pct": round(y_ret, 4),
                "max_dd_pct": round(yr_mdd, 4),
                "sharpe": sharpe,
                "calmar": calmar,
                "ann_vol_pct": ann_vol,
                "monthly_win_rate_pct": m_win_rate,
                "avg_positions": avg_pos,
                "days": len(grp),
            }
        )

    overall_avg_pos = round(sum(pos_counts) / len(pos_counts), 2) if pos_counts else None
    ds_nav, ds_dd = _downsample_aligned_curves(nav_pts, dd_pts)
    return (
        ds_nav,
        ds_dd,
        yearly_breakdown,
        monthly_breakdown,
        overall_avg_pos,
    )


_VALID_SLOT_KINDS = frozenset({"multifactor", "timing_rotation", "mainline_short", "generic"})


def _resolve_category_slot_kind(
    cat_code: str,
    cat_label: str,
    *,
    explicit_slot: str | None = None,
    category_slots: Mapping[str, str] | None = None,
) -> str:
    """将开放式策略分类路由至第 5 节品类专属剖析插槽（显式声明 > config.toml > 关键词回退 > generic）。"""
    if explicit_slot:
        exp_l = str(explicit_slot).strip().lower()
        if exp_l in _VALID_SLOT_KINDS:
            return exp_l
    code_s = (cat_code or "").strip()
    code_l = code_s.lower()
    if isinstance(category_slots, Mapping) and code_s:
        mapped = category_slots.get(code_s) or category_slots.get(code_l)
        if mapped:
            map_l = str(mapped).strip().lower()
            if map_l in _VALID_SLOT_KINDS:
                return map_l
    lbl = (cat_label or "").strip()
    if code_l == NATIVE_MULTIFACTOR_CATEGORY or "多因子" in lbl:
        return "multifactor"
    if (
        code_l == "timing_rotation"
        or any(k in lbl for k in ("择时", "轮动"))
        or any(k in code_l for k in ("timing", "rotation"))
    ):
        return "timing_rotation"
    if (
        code_l in ("mainline_short", "event_short", "short_term", "concept_short")
        or any(k in lbl for k in ("主线", "短线", "打板", "接力", "一进二", "事件"))
        or any(k in code_l for k in ("mainline", "short", "event"))
    ):
        return "mainline_short"
    return "generic"


def _compute_segment_metrics(
    nav_pairs: Sequence[tuple[str, float]],
    anchor_nav: float,
    *,
    label: str,
    rf_annual: float = 0.02,
) -> dict[str, Any] | None:
    if not nav_pairs or anchor_nav <= 1e-12:
        return None
    n_days = len(nav_pairs)
    end_nav = nav_pairs[-1][1]
    tot_ret = (end_nav / anchor_nav - 1.0) * 100.0
    if end_nav <= 0.0:
        ann_ret = -100.0
    else:
        ann_ret = ((end_nav / anchor_nav) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0) * 100.0

    peak = anchor_nav
    max_dd = 0.0
    dd_peak = anchor_nav
    dd_end_idx: int | None = None
    cur_uw = 0
    max_uw = 0
    daily_rets: list[float] = []
    prev = anchor_nav
    for idx, (_d, nv) in enumerate(nav_pairs):
        if prev > 1e-12:
            daily_rets.append(nv / prev - 1.0)
        prev = nv
        if nv >= peak * (1.0 - 1e-12):
            if nv > peak:
                peak = nv
            cur_uw = 0
        elif peak > 1e-12:
            cur_uw += 1
            if cur_uw > max_uw:
                max_uw = cur_uw
            dd = (1.0 - nv / peak) * 100.0
            if dd > max_dd:
                max_dd = dd
                dd_peak = peak
                dd_end_idx = idx

    dd_rec: int | None = None
    if dd_end_idx is None:
        dd_rec = 0
    else:
        for j in range(dd_end_idx + 1, n_days):
            if nav_pairs[j][1] >= dd_peak * (1.0 - 1e-12):
                dd_rec = j - dd_end_idx
                break

    sharpe: float | None = None
    sortino: float | None = None
    if len(daily_rets) >= 2:
        mean_r = sum(daily_rets) / len(daily_rets)
        var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
        std_r = math.sqrt(max(0.0, var_r))
        rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
        if std_r > 1e-12:
            sharpe = round(((mean_r - rf_daily) / std_r) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)
        ds_std = math.sqrt(sum(min(0.0, r - rf_daily) ** 2 for r in daily_rets) / len(daily_rets))
        if ds_std > 1e-12:
            sortino = round(((mean_r - rf_daily) / ds_std) * math.sqrt(TRADING_DAYS_PER_YEAR), 4)
    calmar = round(ann_ret / max_dd, 4) if max_dd > 1e-9 else None
    return {
        "label": label,
        "start_date": nav_pairs[0][0],
        "end_date": nav_pairs[-1][0],
        "trading_days": n_days,
        "total_return_pct": round(tot_ret, 4),
        "annualized_return_pct": round(ann_ret, 4),
        "max_drawdown_pct": round(max_dd, 4),
        "max_drawdown_recovery_days": dd_rec,
        "max_underwater_days": max_uw,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
    }


def _compute_stage_breakdown(
    nav_series: Sequence[Mapping[str, Any]],
    initial_cash_cents: float | None = None,
    *,
    rf_annual: float = 0.02,
) -> tuple[dict[str, Any], ...]:
    """当回测跨度 >= 4 年时，基于 nav_series 自动拆出前半段与后半段简明对照（零绝对金额）。"""
    if not nav_series:
        return ()
    pairs = extract_normalized_nav(nav_series, initial_cash_cents)
    if len(pairs) < 40:
        return ()

    is_long_span = len(pairs) >= 4 * 240
    if not is_long_span:
        try:
            span_days = (date.fromisoformat(pairs[-1][0]) - date.fromisoformat(pairs[0][0])).days
            is_long_span = span_days >= 4 * 365 - 10
        except ValueError:
            is_long_span = False
    if not is_long_span:
        return ()

    mid = len(pairs) // 2
    if mid < 20 or (len(pairs) - mid) < 20:
        return ()
    first_seg = _compute_segment_metrics(
        pairs[:mid],
        1.0,
        label="前半段（早期区间）",
        rf_annual=rf_annual,
    )
    second_seg = _compute_segment_metrics(
        pairs[mid:],
        pairs[mid - 1][1],
        label="后半段（近年区间）",
        rf_annual=rf_annual,
    )
    return tuple(seg for seg in (first_seg, second_seg) if seg is not None)


def _compute_position_distribution(nav_series: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """基于 nav_series 计算脱敏仓位档位分布统计（满仓/高仓位、保底/低仓位、空仓天数占比及日均仓位与持仓只数）。"""
    if not nav_series:
        return None
    total_days = 0
    ratios: list[float] = []
    high_days = 0
    mid_low_days = 0
    cash_days = 0
    pos_counts: list[int] = []
    pos_active_days = 0
    pos_empty_days = 0

    for pt in nav_series:
        if not isinstance(pt, Mapping) or not pt.get("trading_day"):
            continue
        total_days += 1
        eq = _opt_float(pt.get("equity_cents"))
        mv = _opt_float(pt.get("market_value_cents"))
        pc = _opt_int(pt.get("positions_count"))
        if pc is not None:
            pos_counts.append(pc)
            if pc > 0:
                pos_active_days += 1
            else:
                pos_empty_days += 1
        if eq is not None and eq > 0.0 and mv is not None and mv >= 0.0:
            ratio = max(0.0, min(1.5, mv / eq))
            ratios.append(ratio)
            if ratio >= 0.70:
                high_days += 1
            elif ratio >= 0.01:
                mid_low_days += 1
            else:
                cash_days += 1

    if total_days == 0:
        return None
    avg_pos = round(sum(pos_counts) / len(pos_counts), 2) if pos_counts else None
    if ratios:
        n_r = len(ratios)
        return {
            "total_days": total_days,
            "has_exposure_ratio": True,
            "high_days": high_days,
            "high_pct": round(high_days / n_r * 100.0, 1),
            "mid_low_days": mid_low_days,
            "mid_low_pct": round(mid_low_days / n_r * 100.0, 1),
            "cash_days": cash_days,
            "cash_pct": round(cash_days / n_r * 100.0, 1),
            "avg_exposure_pct": round(sum(ratios) / n_r * 100.0, 1),
            "avg_positions": avg_pos,
        }
    if pos_counts:
        n_p = len(pos_counts)
        return {
            "total_days": total_days,
            "has_exposure_ratio": False,
            "high_days": None,
            "high_pct": None,
            "mid_low_days": None,
            "mid_low_pct": None,
            "cash_days": pos_empty_days,
            "cash_pct": round(pos_empty_days / n_p * 100.0, 1),
            "active_days": pos_active_days,
            "active_pct": round(pos_active_days / n_p * 100.0, 1),
            "avg_exposure_pct": None,
            "avg_positions": avg_pos,
        }
    return None


def _compute_short_term_profile(
    raw_trades: Sequence[Mapping[str, Any]],
    nav_series: Sequence[Mapping[str, Any]],
    trading_days: int,
    avg_positions: float | None,
) -> dict[str, Any]:
    """统计短线/主线策略的交易频率、持仓周期估算及买单/卖单风控拦截占比（全量脱敏，零绝对金额）。"""
    day_to_idx: dict[str, int] = {}
    for idx, pt in enumerate(
        sorted(
            (p for p in nav_series if isinstance(p, Mapping) and p.get("trading_day")),
            key=lambda p: str(p["trading_day"]),
        )
    ):
        day_to_idx[str(pt["trading_day"])] = idx

    buy_filled = 0
    buy_rejected = 0
    sell_filled = 0
    sell_rejected = 0
    buy_reject_by_code: dict[str, int] = defaultdict(int)
    sell_reject_by_code: dict[str, int] = defaultdict(int)
    open_buy_days: dict[str, list[str]] = defaultdict(list)
    hold_spans: list[int] = []

    ordered_trades = sorted(
        (tr for tr in raw_trades if isinstance(tr, Mapping)),
        key=lambda tr: str(tr.get("trading_day") or ""),
    )
    for tr in ordered_trades:
        side = str(tr.get("side") or "").strip().lower()
        sym = str(tr.get("symbol") or "").strip()
        td = str(tr.get("trading_day") or "").strip()
        rej_code = tr.get("reject_code")
        filled_sh = _opt_int(tr.get("filled_shares")) or 0
        is_filled = rej_code is None and filled_sh > 0
        if side == "buy":
            if is_filled:
                buy_filled += 1
                if sym and td:
                    open_buy_days[sym].append(td)
            else:
                buy_rejected += 1
                buy_reject_by_code[str(rej_code or "UNKNOWN")] += 1
        elif side == "sell":
            if is_filled:
                sell_filled += 1
                if sym and td and open_buy_days.get(sym):
                    entry_td = open_buy_days[sym].pop(0)
                    if entry_td in day_to_idx and td in day_to_idx:
                        hold_spans.append(max(1, day_to_idx[td] - day_to_idx[entry_td]))
                    else:
                        try:
                            delta_cal = (date.fromisoformat(td) - date.fromisoformat(entry_td)).days
                            hold_spans.append(max(1, delta_cal))
                        except ValueError:
                            pass
            else:
                sell_rejected += 1
                sell_reject_by_code[str(rej_code or "UNKNOWN")] += 1

    buy_total = buy_filled + buy_rejected
    sell_total = sell_filled + sell_rejected
    filled_total = buy_filled + sell_filled
    ann_trades = round(filled_total * (TRADING_DAYS_PER_YEAR / trading_days), 1) if trading_days > 0 else None
    avg_interval = round(trading_days / filled_total, 2) if (trading_days > 0 and filled_total > 0) else None

    avg_hold: float | None = None
    median_hold: float | None = None
    if hold_spans:
        hold_spans.sort()
        avg_hold = round(sum(hold_spans) / len(hold_spans), 1)
        m = len(hold_spans)
        median_hold = (
            float(hold_spans[m // 2])
            if m % 2 == 1
            else round((hold_spans[m // 2 - 1] + hold_spans[m // 2]) * 0.5, 1)
        )

    return {
        "buy_submitted": buy_total,
        "buy_filled": buy_filled,
        "buy_rejected": buy_rejected,
        "buy_reject_rate_pct": round(buy_rejected / buy_total * 100.0, 1) if buy_total > 0 else None,
        "sell_submitted": sell_total,
        "sell_filled": sell_filled,
        "sell_rejected": sell_rejected,
        "sell_reject_rate_pct": round(sell_rejected / sell_total * 100.0, 1) if sell_total > 0 else None,
        "buy_reject_by_code": dict(sorted(buy_reject_by_code.items(), key=lambda kv: (-kv[1], kv[0]))),
        "sell_reject_by_code": dict(sorted(sell_reject_by_code.items(), key=lambda kv: (-kv[1], kv[0]))),
        "ann_filled_trades": ann_trades,
        "avg_days_between_trades": avg_interval,
        "closed_roundtrips": len(hold_spans),
        "avg_hold_days": avg_hold,
        "median_hold_days": median_hold,
        "avg_positions": avg_positions,
    }


def _collect_multifactor_slot_links(
    settings: Settings,
    dest_dir: Path,
    *,
    strategy_id: str,
    family_id: str | None,
    params: Mapping[str, Any],
    ctx: SanitizeContext,
) -> tuple[dict[str, Any], ...]:
    """为多因子策略详报第 5 节构造零断链相对路径快捷入口（单因子总索引 / 多因子总索引 / 关联 mfstudy 详报）。"""
    cards: list[dict[str, Any]] = []
    data_dir = settings.path("data").expanduser().resolve()

    sf_idx = (data_dir / "research" / "reports" / "index.html").resolve()
    sf_href = rel_href(dest_dir, sf_idx) if sf_idx.is_file() else None
    cards.append(
        {
            "title": "单因子体检总索引",
            "badge": "底层因子体检",
            "description": "查阅各候选因子的 PIT 样本外 RankIC、IC 衰减、分层单调性与排雷体检明细。",
            "href": sf_href,
            "status_note": "进入总索引 →" if sf_href else "尚未生成（导出单因子报告后就绪）",
        }
    )

    mf_dir = (data_dir / "research" / "multifactor_reports").resolve()
    mf_idx = (mf_dir / "index.html").resolve()
    mf_href = rel_href(dest_dir, mf_idx) if mf_idx.is_file() else None
    cards.append(
        {
            "title": "多因子合成消融总索引",
            "badge": "样本内消融网格",
            "description": "查阅多因子合成方案的三级消融、调仓频率横评与样本外稳健性研究档案。",
            "href": mf_href,
            "status_note": "进入总索引 →" if mf_href else "尚未生成（导出多因子研究报告后就绪）",
        }
    )

    # 若工作区存在与当前策略关联的 mfstudy_*.html，挂接直达卡片（仅在目标文件真实存在时）
    if mf_dir.is_dir():
        cand_tokens = [
            str(tok).strip().lower()
            for tok in (params.get("scheme_id"), params.get("study_id"), strategy_id, family_id)
            if tok and str(tok).strip()
        ]
        matched_file: Path | None = None
        if cand_tokens:
            for p in sorted(mf_dir.glob("*.html"), key=lambda f: f.name, reverse=True):
                if p.name.startswith(".") or p.name == "index.html":
                    continue
                low_name = p.name.lower()
                if any(tok in low_name for tok in cand_tokens):
                    matched_file = p
                    break
        if matched_file is not None and matched_file.is_file():
            m_href = rel_href(dest_dir, matched_file)
            if m_href:
                cards.append(
                    {
                        "title": "关联多因子合成研究报告",
                        "badge": "关联 mfstudy 详报",
                        "description": sanitize_text(
                            f"已匹配同源多因子合成研究报告（{matched_file.name}），可对照查看底层因子权重与消融明细。",
                            ctx,
                        ),
                        "href": m_href,
                        "status_note": "查看研究报告 →",
                    }
                )
    return tuple(cards)


# ---------------------------------------------------------------------------
# 全局统一规则：标准化策略规格名片（1–6 固定编号与字段顺序）
# ---------------------------------------------------------------------------

_BOARD_LABELS: dict[str, str] = {
    "main": "沪深主板",
    "sh_main": "沪市主板",
    "sz_main": "深市主板",
    "cyb": "创业板",
    "chinext": "创业板",
    "kcb": "科创板",
    "star": "科创板",
    "bj": "北交所",
    "bse": "北交所",
    "all": "全市场A股",
}

_SCHEDULE_CONFIRM_LABELS: dict[str, str] = {
    "pre_close_1448": "14:48 尾盘复核执行",
    "pre_close_1450": "14:48 尾盘复核执行",
    "pre_close": "尾盘复核执行",
    "post_auction_0926": "09:26 集合竞价后执行",
    "pre_open_auction": "开盘前复核 / 集合竞价执行",
}

_PIT_FIN_FACTORS = frozenset(
    {
        "deducted_ep_ttm",
        "roe_ttm",
        "earnings_cash_content_ttm",
        "revenue_growth_ttm",
        "debt_to_assets",
        "pead_profit_accel",
        "pead_rev_accel",
    }
)


@dataclass(frozen=True)
class StrategySpecCardItem:
    """标准化策略规格名片中的单个固定编号条目（1..6，缺项显式标出）。"""

    index: int
    key: str
    title: str
    text: str
    source_tag: str
    is_missing: bool = False
    badge_cls: str = ""


@dataclass(frozen=True)
class StrategySpecCard:
    """全局统一的 6 条目标准化策略规格名片（单报告 / 策略家族专页 / 大分类导览共用）。"""

    subject_label: str
    items: tuple[StrategySpecCardItem, ...]
    verdict_status: str
    verdict_badge_cls: str

    def item_by_key(self, key: str) -> StrategySpecCardItem | None:
        """按规范字段键获取对应条目。"""
        for it in self.items:
            if it.key == key:
                return it
        return None


def _classify_verdict_badge(status_text: str) -> str:
    """将变体定位/推荐状态文本映射为统一视觉徽标样式。"""
    s = (status_text or "").strip().lower()
    if any(k in s for k in ("淘汰", "归档", "废弃", "停用", "reject", "禁用")):
        return "b-no"
    if any(k in s for k in ("主力", "首选", "推荐", "合格", "pass")):
        return "b-pass"
    if any(k in s for k in ("衍生", "对照", "拓展", "观察", "待定", "候选", "实验", "watch")):
        return "b-watch"
    return "b-muted"


def _fmt_cny_threshold(val: float, *, unit_hint: str = "") -> str:
    """将市值或成交额门槛格式化为易读中文单位（亿元 / 万元）。"""
    u = unit_hint.lower()
    if u.endswith("_yi"):
        return f"{val:g} 亿元"
    if u.endswith("_wan"):
        if val >= 10000.0:
            return f"{val / 10000.0:.2g} 亿元"
        return f"{val:g} 万元"
    if val >= 1e8:
        yi = val / 1e8
        return f"{yi:.0f} 亿元" if abs(yi - round(yi)) < 1e-6 else f"{yi:.1f} 亿元"
    if val >= 1e4:
        wan = val / 1e4
        return f"{wan:,.0f} 万元" if abs(wan - round(wan)) < 1e-6 else f"{wan:,.1f} 万元"
    return f"{val:g}"


def _fmt_pct_param(val: float, *, force_negative: bool = False) -> str:
    """兼容 0.06 与 6.0 / -6.0 两种百分比参数写法。"""
    mag = abs(val)
    if 0.0 < mag < 1.0:
        mag = mag * 100.0
    txt = f"{mag:.1f}%" if abs(mag - round(mag)) >= 0.05 else f"{mag:.0f}%"
    if force_negative or val < 0.0:
        return f"-{txt}"
    return txt


def _auto_describe_pool_scope(
    params: Mapping[str, Any],
    strategy_meta: Mapping[str, Any],
) -> tuple[str, bool]:
    """从策略 params 与 META 自动翻译生成「1. 适用池子范围」文本；无法推断时返回缺失提示。"""
    parts: list[str] = []

    raw_boards = (
        params.get("boards")
        or params.get("allowed_boards")
        or params.get("board_scope")
        or strategy_meta.get("boards")
    )
    if isinstance(raw_boards, str) and raw_boards.strip():
        b_lbl = _BOARD_LABELS.get(raw_boards.strip().lower(), raw_boards.strip())
        parts.append(f"板块：{b_lbl}")
    elif isinstance(raw_boards, Sequence) and not isinstance(raw_boards, (bytes, bytearray)):
        b_items = [
            _BOARD_LABELS.get(str(x).strip().lower(), str(x).strip())
            for x in raw_boards
            if str(x).strip()
        ]
        if b_items:
            parts.append(f"板块：{' / '.join(dict.fromkeys(b_items))}")

    excl_flags: list[str] = []
    if params.get("exclude_bj") is True:
        excl_flags.append("排除北交所")
    elif params.get("exclude_bj") is False:
        excl_flags.append("含北交所")
    if params.get("exclude_kcb_cyb") is True:
        excl_flags.append("仅沪深主板（排除双创）")
    else:
        if params.get("exclude_kcb") is True or params.get("exclude_star") is True:
            excl_flags.append("排除科创板")
        if params.get("exclude_cyb") is True or params.get("exclude_chinext") is True:
            excl_flags.append("排除创业板")
    if excl_flags:
        parts.append("、".join(excl_flags))

    for mv_key, mv_lbl in (
        ("min_float_mv", "流通市值 ≥ "),
        ("min_float_mv_yi", "流通市值 ≥ "),
        ("min_market_cap_yi", "总市值 ≥ "),
        ("min_total_mv", "总市值 ≥ "),
    ):
        v = _opt_float(params.get(mv_key))
        if v is not None and v > 0.0:
            parts.append(f"{mv_lbl}{_fmt_cny_threshold(v, unit_hint=mv_key)}")
            break

    for max_mv_key, max_mv_lbl in (
        ("max_float_mv", "流通市值 ≤ "),
        ("max_float_mv_yi", "流通市值 ≤ "),
        ("max_market_cap_yi", "总市值 ≤ "),
        ("max_total_mv", "总市值 ≤ "),
    ):
        v = _opt_float(params.get(max_mv_key))
        if v is not None and v > 0.0:
            parts.append(f"{max_mv_lbl}{_fmt_cny_threshold(v, unit_hint=max_mv_key)}")
            break

    for amt_key in (
        "min_amount_mean_20d",
        "min_amount_20d",
        "min_avg_amount_20d",
        "min_amount_mean_20d_wan",
        "min_turnover_20d",
    ):
        v = _opt_float(params.get(amt_key))
        if v is not None and v > 0.0:
            parts.append(f"20日均额 ≥ {_fmt_cny_threshold(v, unit_hint=amt_key)}")
            break

    risk_filters: list[str] = []
    if params.get("exclude_st") is True:
        risk_filters.append("排除 ST/*ST")
    elif params.get("exclude_st") is False:
        risk_filters.append("未排除 ST")
    if params.get("exclude_suspended") is True:
        risk_filters.append("排除停牌")
    min_list_d = _opt_int(params.get("min_list_days"))
    if min_list_d is not None and min_list_d > 0:
        risk_filters.append(f"上市 ≥ {min_list_d} 日")
    min_px = _opt_float(params.get("min_price"))
    if min_px is not None and min_px > 0.0:
        risk_filters.append(f"股价 ≥ {min_px:g} 元")

    datasets = {
        str(x).strip()
        for x in (strategy_meta.get("datasets") or ())
        if isinstance(x, str) and x.strip()
    }
    factors = {
        str(x).strip()
        for x in (strategy_meta.get("factors") or ())
        if isinstance(x, str) and x.strip()
    }
    has_pit_fin = (
        "financial_ttm" in datasets
        or bool(factors & _PIT_FIN_FACTORS)
        or bool(params.get("pit_financial_filter"))
        or params.get("min_roe") is not None
        or params.get("exclude_loss") is True
    )
    if has_pit_fin:
        risk_filters.append("含严格 PIT 财报排雷")
    if "equity_pledge" in datasets or "share_float" in datasets:
        risk_filters.append("含 PIT 质押/解禁排雷")
    if risk_filters:
        parts.append("、".join(risk_filters))

    if parts:
        return "；".join(parts), False
    return "未在参数/配置中显式声明适用股票池（证据不足 · 建议补充 pool_scope）", True


def _auto_describe_capacity_exec(
    params: Mapping[str, Any],
    strategy_meta: Mapping[str, Any],
    *,
    execution_price_mode: str | None = None,
) -> tuple[str, bool]:
    """从策略 params 与 META.schedule 自动翻译生成「2. 资金容量与执行口径」文本，并显式提醒未标明的容量边界。"""
    parts: list[str] = []

    pos_n = _opt_int(params.get("max_positions")) or _opt_int(params.get("top_n"))
    buf_n = _opt_int(params.get("buffer_size")) or _opt_int(params.get("buffer_rank"))
    if pos_n is not None and pos_n > 0:
        pos_txt = f"目标持仓 {pos_n} 只"
        if buf_n is not None and buf_n > pos_n:
            pos_txt += f"（缓冲池 {buf_n} 只）"
        parts.append(pos_txt)

    sw = _opt_float(params.get("single_weight_pct"))
    if sw is not None and sw > 0.0:
        parts.append(f"单票上限 {sw:g}%")
    elif pos_n is not None and pos_n > 0:
        parts.append(f"等权单票约 {100.0 / pos_n:.1f}%")

    max_ind_n = _opt_int(params.get("max_per_industry"))
    max_ind_w = _opt_float(params.get("max_industry_weight"))
    if max_ind_n is not None and max_ind_n > 0:
        parts.append(f"单行业 ≤ {max_ind_n} 只")
    elif max_ind_w is not None and max_ind_w > 0.0:
        parts.append(f"单行业权重 ≤ {_fmt_pct_param(max_ind_w)}")

    reb = _opt_int(params.get("rebalance_every_n_days")) or _opt_int(params.get("rebalance_freq"))
    if reb is not None and reb > 0:
        parts.append(f"每 {reb} 交易日调仓")

    sched = strategy_meta.get("schedule")
    sched_txt = ""
    if isinstance(sched, Mapping):
        confirm_w = str(sched.get("confirm") or "").strip()
        draft_w = str(sched.get("draft") or "").strip()
        if confirm_w and confirm_w != "none":
            sched_txt = _SCHEDULE_CONFIRM_LABELS.get(confirm_w, f"复核窗口 {confirm_w}")
        elif draft_w and draft_w != "none":
            sched_txt = "盘后选股 / 次日开盘执行"
    elif isinstance(sched, str) and sched.strip():
        sched_txt = sched.strip()
    if sched_txt:
        parts.append(f"执行窗口：{sched_txt}")
    elif execution_price_mode:
        parts.append(f"撮合口径：{_EXEC_PRICE_LABELS.get(execution_price_mode, execution_price_mode)}")

    cap_part = _opt_float(params.get("max_daily_amount_participation_pct"))
    if cap_part is not None and cap_part > 0.0:
        parts.append(f"单笔买入 ≤ 当日成交额 {cap_part:g}%")

    # 关键容量边界未人工标明时，绝不静默空白，显式提示「待补充实测容量边界」
    parts.append("实盘资金容量：待补充实测容量边界")
    return "；".join(parts), True


def _auto_describe_timing_risk(
    params: Mapping[str, Any],
    strategy_meta: Mapping[str, Any],
    *,
    mode: str | None = None,
) -> tuple[str, bool]:
    """从策略 params 与 META 自动翻译生成「3. 择时与止损风控」文本。"""
    parts: list[str] = []

    timing_toggle_keys = (
        "use_ema_timing",
        "enable_regime_switch",
        "regime_switch",
        "enable_timing",
        "use_timing",
        "use_ma_timing",
    )
    explicit_toggle: bool | None = None
    for tk in timing_toggle_keys:
        if tk in params and isinstance(params[tk], bool):
            explicit_toggle = params[tk]
            break

    bench_idx = _extract_preferred_benchmark_code(params)
    ema_w = _opt_int(params.get("ema_window"))
    ma_w = _opt_int(params.get("ma_window"))
    ma_fast = _opt_int(params.get("ma_fast"))
    ma_slow = _opt_int(params.get("ma_slow"))
    floor_pos = (
        _opt_float(params.get("floor_position_ratio"))
        if params.get("floor_position_ratio") is not None
        else (
            _opt_float(params.get("min_position_ratio"))
            if params.get("min_position_ratio") is not None
            else _opt_float(params.get("base_weight"))
        )
    )
    has_timing_params = bool(
        explicit_toggle is True
        or (
            explicit_toggle is not False
            and (ema_w or ma_w or (ma_fast and ma_slow) or floor_pos is not None)
        )
    )

    if has_timing_params:
        t_bits = ["启用大盘择时"]
        if bench_idx:
            t_bits.append(f"锚定 {bench_idx}")
        if ema_w:
            t_bits.append(f"EMA{ema_w}")
        elif ma_fast and ma_slow:
            t_bits.append(f"MA{ma_fast}/MA{ma_slow}")
        elif ma_w:
            t_bits.append(f"MA{ma_w}")
        if floor_pos is not None:
            t_bits.append(f"弱势保底仓位 {_fmt_pct_param(floor_pos)}")
        parts.append("（".join([t_bits[0], " · ".join(t_bits[1:])]) + "）" if len(t_bits) > 1 else t_bits[0])
    elif explicit_toggle is False:
        parts.append("无大盘择时（显式关闭择时开关，全天候持仓）")
    else:
        parts.append("无大盘择时开关（全天候运行）")

    risk_bits: list[str] = []
    sl_pct = _opt_float(params.get("stop_loss_pct"))
    if sl_pct is not None and abs(sl_pct) > 1e-9:
        risk_bits.append(f"个股硬止损 {_fmt_pct_param(sl_pct, force_negative=True)}")
    sl_atr = _opt_float(params.get("stop_loss_atr_mult"))
    if sl_atr is not None and sl_atr > 0.0:
        risk_bits.append(f"ATR 自适应止损 {sl_atr:g}×ATR")
    tp_pct = _opt_float(params.get("take_profit_pct"))
    if tp_pct is not None and tp_pct > 0.0:
        risk_bits.append(f"固定止盈 +{_fmt_pct_param(tp_pct)}")
    tr_act = _opt_float(params.get("trailing_activate_pct"))
    tr_dd = _opt_float(params.get("trailing_drawdown_pct"))
    tr_atr = _opt_float(params.get("trailing_stop_atr_mult"))
    if tr_act is not None or tr_dd is not None:
        detail = []
        if tr_act is not None:
            detail.append(f"盈利 {_fmt_pct_param(tr_act)} 启动")
        if tr_dd is not None:
            detail.append(f"回撤 {_fmt_pct_param(tr_dd)} 退出")
        risk_bits.append(f"移动止盈（{'、'.join(detail)}）")
    elif tr_atr is not None and tr_atr > 0.0:
        risk_bits.append(f"ATR 移动止盈 {tr_atr:g}×ATR")
    for ma_brk_k, ma_lbl in (("ma10_break_tolerance_pct", "10日均线"), ("ma20_break_tolerance_pct", "20日均线")):
        mb = _opt_float(params.get(ma_brk_k))
        if mb is not None:
            risk_bits.append(f"{ma_lbl}破位退出")
            break

    if risk_bits:
        parts.append("；".join(risk_bits))
    else:
        is_buffered = (
            strategy_meta.get("rebalance_mode") == "buffered_top_n"
            or mode == "panel_buffered"
            or params.get("buffer_size") is not None
            or params.get("buffer_rank") is not None
        )
        if is_buffered:
            parts.append("无个股硬止损，仅靠缓冲区排名调仓自然轮出")
        else:
            parts.append("未声明个股硬止损/移动止盈参数（依赖调仓信号或人工退出）")

    return "；".join(parts), False


def _fallback_pros_cons_from_metrics(
    metrics_summary: Mapping[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """当未传入完整逐日诊断（如家族/分类摘要层）时，基于真实回测指标兜底提取客观亮点与硬伤。"""
    if not isinstance(metrics_summary, Mapping):
        return [], []
    pros: list[str] = []
    cons: list[str] = []
    ann = _opt_float(metrics_summary.get("ann_return_pct"))
    mdd = _opt_float(metrics_summary.get("max_drawdown_pct"))
    sharpe = _opt_float(metrics_summary.get("sharpe_ratio"))
    ex_ann = _opt_float(metrics_summary.get("excess_ann_pct"))
    ir = _opt_float(metrics_summary.get("information_ratio"))
    turnover = _opt_float(metrics_summary.get("bilateral_annualized_turnover_pct"))
    st2_ann = _opt_float(metrics_summary.get("stress_2x_ann_pct"))
    dd_rec = _opt_int(metrics_summary.get("max_drawdown_recovery_days"))
    max_uw = _opt_int(metrics_summary.get("max_underwater_days"))
    has_rec_info = bool(metrics_summary.get("has_recovery_info"))

    if ex_ann is not None and ex_ann > 0.0 and ir is not None and ir >= 0.8:
        pros.append(f"相对基准年化超额 {ex_ann:+.2f}%（IR {ir:+.2f}）")
    elif sharpe is not None and sharpe >= 1.2:
        pros.append(f"风险收益比突出（夏普 {sharpe:+.2f}）")
    if ann is not None and ann > 0.0 and st2_ann is not None and st2_ann > 0.0:
        retention = st2_ann / ann * 100.0
        if retention >= 75.0 or (ann - st2_ann) <= 3.0:
            pros.append(f"2× 滑点抗压性强（年化留存 {st2_ann:+.2f}%，留存率 {retention:.0f}%）")
    if mdd is not None and abs(mdd) <= 22.0 and (ann or 0.0) > 0.0:
        pros.append(f"最大回撤控制稳健（-{abs(mdd):.1f}%）")
    if turnover is not None and turnover <= 600.0 and (ann or 0.0) > 0.0:
        pros.append(f"换手克制（双边年化 {turnover:.0f}%）")

    dd_mag = abs(mdd) if mdd is not None else 0.0
    if dd_mag >= 35.0 or (max_uw is not None and max_uw >= 250) or (has_rec_info and dd_mag >= 20.0 and dd_rec is None):
        rec_s = f"修复 {dd_rec} 日" if dd_rec is not None else ("截至期末未修复" if has_rec_info else "修复周期偏长")
        uw_s = f"，最长水下 {max_uw} 日" if max_uw is not None else ""
        cons.append(f"最大回撤偏深（-{dd_mag:.1f}%，{rec_s}{uw_s}）")
    if turnover is not None and turnover >= 1500.0:
        cons.append(f"高换手敏感（双边年化换手 {turnover:.0f}%，滑点冲击风险高）")
    elif ann is not None and st2_ann is not None and (ann - st2_ann) >= 5.0:
        cons.append(f"滑点敏感（2× 滑点年化衰减 {ann - st2_ann:.1f} 个百分点至 {st2_ann:+.1f}%）")
    if ann is not None and ann <= 0.0:
        cons.append(f"样本期年化收益为负（{ann:+.2f}%）")
    return pros, cons


def build_strategy_spec_card(
    *,
    subject_label: str = "标准化策略规格名片",
    params: Mapping[str, Any] | None = None,
    strategy_meta: Mapping[str, Any] | None = None,
    family_config: Mapping[str, Any] | None = None,
    auto_diagnosis: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    metrics_summary: Mapping[str, Any] | None = None,
    execution_price_mode: str | None = None,
    mode: str | None = None,
    source_kind: str = "backtest",
    verdict_code: str | None = None,
    is_extension: bool | None = None,
    is_primary_in_family: bool = False,
    ctx: SanitizeContext | None = None,
) -> StrategySpecCard:
    """统一组装 6 条目标准化策略名片：优先读取 config.toml / META 人工配置，缺项自动从参数与规则体检兜底且显式标明未填边界。"""
    eff_ctx = ctx or build_sanitize_context(None, include_account_amounts=False)
    meta_map = strategy_meta if isinstance(strategy_meta, Mapping) else {}
    fam_cfg = family_config if isinstance(family_config, Mapping) else {}
    meta_params = meta_map.get("params") if isinstance(meta_map.get("params"), Mapping) else {}
    rec_params = params if isinstance(params, Mapping) else {}
    merged_params: dict[str, Any] = {**meta_params, **rec_params}

    def _pick_manual_override(key: str) -> tuple[str, ...]:
        from_cfg = _extract_note_tuple(fam_cfg.get(key), eff_ctx)
        if from_cfg:
            return from_cfg
        return _extract_note_tuple(meta_map.get(key), eff_ctx)

    def _merge_manual(key: str) -> tuple[str, ...]:
        from_cfg = _extract_note_tuple(fam_cfg.get(key), eff_ctx)
        from_meta = _extract_note_tuple(meta_map.get(key), eff_ctx)
        return tuple(dict.fromkeys((*from_cfg, *from_meta)))

    # 1. 适用池子范围
    man_pool = _pick_manual_override("pool_scope")
    if man_pool:
        item1 = StrategySpecCardItem(
            index=1,
            key="pool_scope",
            title="适用池子范围",
            text="；".join(man_pool),
            source_tag="人工标注",
            is_missing=False,
        )
    else:
        auto_pool, pool_missing = _auto_describe_pool_scope(merged_params, meta_map)
        item1 = StrategySpecCardItem(
            index=1,
            key="pool_scope",
            title="适用池子范围",
            text=sanitize_text(auto_pool, eff_ctx),
            source_tag="待补充" if pool_missing else "参数自动提取",
            is_missing=pool_missing,
        )

    # 2. 资金容量与执行口径
    man_cap = _pick_manual_override("capacity_tier")
    if man_cap:
        item2 = StrategySpecCardItem(
            index=2,
            key="capacity_tier",
            title="资金容量与执行口径",
            text="；".join(man_cap),
            source_tag="人工标注",
            is_missing=False,
        )
    else:
        auto_cap, cap_missing = _auto_describe_capacity_exec(
            merged_params,
            meta_map,
            execution_price_mode=execution_price_mode,
        )
        item2 = StrategySpecCardItem(
            index=2,
            key="capacity_tier",
            title="资金容量与执行口径",
            text=sanitize_text(auto_cap, eff_ctx),
            source_tag="参数提取 · 待补容量",
            is_missing=cap_missing,
        )

    # 3. 择时与止损风控
    man_risk = _pick_manual_override("timing_risk_rule")
    if man_risk:
        item3 = StrategySpecCardItem(
            index=3,
            key="timing_risk_rule",
            title="择时与止损风控",
            text="；".join(man_risk),
            source_tag="人工标注",
            is_missing=False,
        )
    else:
        auto_risk, risk_missing = _auto_describe_timing_risk(merged_params, meta_map, mode=mode)
        item3 = StrategySpecCardItem(
            index=3,
            key="timing_risk_rule",
            title="择时与止损风控",
            text=sanitize_text(auto_risk, eff_ctx),
            source_tag="待补充" if risk_missing else "参数自动提取",
            is_missing=risk_missing,
        )

    # 4. 适用场景与核心优势
    man_fit = _merge_manual("regime_fit")
    man_pros = _merge_manual("pros")
    auto_pros_raw = (auto_diagnosis.get("pros") or ()) if isinstance(auto_diagnosis, Mapping) else ()
    auto_cons_raw = (auto_diagnosis.get("cons") or ()) if isinstance(auto_diagnosis, Mapping) else ()
    fb_pros, fb_cons = _fallback_pros_cons_from_metrics(metrics_summary)

    p4_parts: list[str] = []
    p4_src = "待补充"
    if man_fit:
        p4_parts.append(f"适用场景：{'；'.join(man_fit)}")
        p4_src = "人工标注"
    if man_pros:
        p4_parts.append(f"核心优势：{'；'.join(man_pros)}")
        p4_src = "人工标注"
    else:
        if auto_pros_raw:
            auto_p_txts = [
                sanitize_text(f"{it.get('title') or ''}（{it.get('detail') or ''}）" if it.get("detail") else str(it.get("title") or ""), eff_ctx)
                for it in auto_pros_raw[:2]
                if it.get("title")
            ]
            if auto_p_txts:
                p4_parts.append(f"自动体检亮点：{'；'.join(auto_p_txts)}")
                p4_src = "人工+体检" if man_fit else "规则体检兜底"
        elif fb_pros:
            p4_parts.append(f"量化亮点：{'；'.join(sanitize_text(x, eff_ctx) for x in fb_pros[:2])}")
            p4_src = "人工+指标" if man_fit else "规则体检兜底"
    if p4_parts:
        item4 = StrategySpecCardItem(
            index=4,
            key="pros_regime_fit",
            title="适用场景与核心优势",
            text="；".join(p4_parts),
            source_tag=p4_src,
            is_missing=False,
        )
    else:
        item4 = StrategySpecCardItem(
            index=4,
            key="pros_regime_fit",
            title="适用场景与核心优势",
            text="未人工标注适用场景，且当前样本未触发自动亮点阈值（待补充 regime_fit / pros）",
            source_tag="待补充",
            is_missing=True,
        )

    # 5. 核心缺点与禁用边界
    man_cons = _merge_manual("cons")
    man_banned = _pick_manual_override("banned_scope")
    p5_parts: list[str] = []
    p5_src = "规则体检兜底"
    p5_missing = False
    if man_cons:
        p5_parts.append(f"核心缺点：{'；'.join(man_cons)}")
        p5_src = "人工标注"
    elif auto_cons_raw:
        auto_c_txts = [
            sanitize_text(
                f"{it.get('title') or ''}（{it.get('detail') or ''}）"
                if it.get("detail")
                else str(it.get("title") or ""),
                eff_ctx,
            )
            for it in auto_cons_raw[:2]
            if it.get("title")
        ]
        if auto_c_txts:
            p5_parts.append(f"规则体检硬伤：{'；'.join(auto_c_txts)}")
    elif fb_cons:
        p5_parts.append(f"量化短板：{'；'.join(sanitize_text(x, eff_ctx) for x in fb_cons[:2])}")
    else:
        p5_parts.append("当前规则阈值未触发显著硬伤（仍须结合跨周期与前向模拟审慎核验）")

    if man_banned:
        p5_parts.append(f"禁用边界：{'；'.join(man_banned)}")
        if p5_src != "人工标注":
            p5_src = "人工+体检"
    else:
        p5_parts.append("禁用边界：待补充实测容量边界与禁用股票池说明")
        p5_missing = True
        if p5_src == "人工标注":
            p5_src = "人工 · 待补禁用边界"

    item5 = StrategySpecCardItem(
        index=5,
        key="cons_banned_scope",
        title="核心缺点与禁用边界",
        text="；".join(p5_parts),
        source_tag=p5_src,
        is_missing=p5_missing,
    )

    # 6. 变体定位与推荐状态
    raw_verdict = fam_cfg.get("verdict_status") or meta_map.get("verdict_status")
    verdict_items = _extract_note_tuple(raw_verdict, eff_ctx)
    if verdict_items:
        verdict_txt = " / ".join(verdict_items)
        v_src = "人工标注"
        v_missing = False
    elif is_extension is True:
        verdict_txt = "衍生对照"
        v_src = "自动推导"
        v_missing = False
    elif source_kind == "multifactor_study":
        vc = (verdict_code or "").strip().lower()
        verdict_txt = {
            "pass": "研究候选（合格）",
            "watch": "衍生对照（观察待定）",
            "reject": "已淘汰归档",
        }.get(vc, "多因子研究草案")
        v_src = "自动推导"
        v_missing = False
    elif is_primary_in_family:
        verdict_txt = "系列核心主力（待人工确认 verdict_status）"
        v_src = "待确认"
        v_missing = True
    else:
        verdict_txt = "常规候选（待人工标注 verdict_status）"
        v_src = "待补充"
        v_missing = True

    verdict_badge_cls = _classify_verdict_badge(verdict_txt)
    item6 = StrategySpecCardItem(
        index=6,
        key="verdict_status",
        title="变体定位与推荐状态",
        text=verdict_txt,
        source_tag=v_src,
        is_missing=v_missing,
        badge_cls=verdict_badge_cls,
    )

    return StrategySpecCard(
        subject_label=sanitize_text(subject_label, eff_ctx),
        items=(item1, item2, item3, item4, item5, item6),
        verdict_status=verdict_txt,
        verdict_badge_cls=verdict_badge_cls,
    )


def build_category_summary_spec_card(
    category_label: str,
    category_desc: str,
    family_cards: Sequence[tuple[str, StrategySpecCard]],
    *,
    ctx: SanitizeContext | None = None,
) -> StrategySpecCard:
    """为大分类总览页汇总生成简要版统一 6 条目规格名片（与单报告/家族专页编号与字段顺序完全一致）。"""
    eff_ctx = ctx or build_sanitize_context(None, include_account_amounts=False)

    def _summarize_field(key: str, default_missing: str) -> tuple[str, bool]:
        vals: list[str] = []
        has_missing = False
        for fname, card in family_cards:
            it = card.item_by_key(key)
            if it is None:
                continue
            if it.is_missing:
                has_missing = True
            clean_v = it.text.strip()
            if clean_v:
                prefix = f"【{fname}】" if len(family_cards) > 1 else ""
                short = clean_v if len(clean_v) <= 88 else (clean_v[:85] + "…")
                vals.append(f"{prefix}{short}")
        if not vals:
            return default_missing, True
        shown = vals[:3]
        if len(vals) > 3:
            shown.append(f"等共 {len(vals)} 个家族")
        return " ｜ ".join(shown), has_missing

    t1, m1 = _summarize_field("pool_scope", "该分类下尚未配置适用池子范围（待补充）")
    t2, m2 = _summarize_field("capacity_tier", "待补充实测容量边界")
    t3, m3 = _summarize_field("timing_risk_rule", "详见各策略家族专页择时与止损风控口径")
    t4, m4 = _summarize_field("pros_regime_fit", category_desc or "详见各策略家族专页适用场景与优势")
    t5, m5 = _summarize_field("cons_banned_scope", "待补充实测容量边界与禁用边界")

    main_fams = [
        fname
        for fname, card in family_cards
        if card.verdict_badge_cls == "b-pass"
    ]
    if main_fams:
        t6 = f"本分类共 {len(family_cards)} 个家族；当前主力/推荐：{', '.join(main_fams[:4])}"
        v_cls = "b-pass"
        m6 = False
    elif family_cards:
        t6 = f"本分类共 {len(family_cards)} 个家族（尚未人工标注主力推荐状态，点击下方家族专页横向对比）"
        v_cls = "b-watch"
        m6 = True
    else:
        t6 = "当前分类暂无策略家族记录"
        v_cls = "b-muted"
        m6 = True

    return StrategySpecCard(
        subject_label=sanitize_text(f"{category_label} · 分类统一规格概览（简要版）", eff_ctx),
        items=(
            StrategySpecCardItem(1, "pool_scope", "适用池子范围", sanitize_text(t1, eff_ctx), "分类汇总", m1),
            StrategySpecCardItem(2, "capacity_tier", "资金容量与执行口径", sanitize_text(t2, eff_ctx), "分类汇总", m2),
            StrategySpecCardItem(3, "timing_risk_rule", "择时与止损风控", sanitize_text(t3, eff_ctx), "分类汇总", m3),
            StrategySpecCardItem(4, "pros_regime_fit", "适用场景与核心优势", sanitize_text(t4, eff_ctx), "分类汇总", m4),
            StrategySpecCardItem(5, "cons_banned_scope", "核心缺点与禁用边界", sanitize_text(t5, eff_ctx), "分类汇总", m5),
            StrategySpecCardItem(6, "verdict_status", "变体定位与推荐状态", sanitize_text(t6, eff_ctx), "分类汇总", m6, v_cls),
        ),
        verdict_status=f"{len(family_cards)} 个策略家族",
        verdict_badge_cls=v_cls,
    )


def render_strategy_spec_card(
    card: StrategySpecCard,
    *,
    compact: bool = False,
    card_id: str = "sec-spec-card",
) -> str:
    """全局统一渲染 6 条目标准化策略规格名片（单报告 / 家族专页 / 大分类导览共用同一结构与编号）。"""
    items_html: list[str] = []
    for it in card.items:
        item_cls = "spec-item"
        if it.key == "cons_banned_scope":
            item_cls += " spec-item-risk"
        elif it.is_missing:
            item_cls += " spec-item-warn"
        src_cls = "b-gold" if it.is_missing else ("b-pass" if it.source_tag == "人工标注" else "b-muted")
        if it.key == "verdict_status":
            val_html = (
                f'<span class="badge {_esc(it.badge_cls or "b-muted")} spec-status-pill">'
                f'{_esc(it.text)}</span>'
            )
        else:
            val_html = f'<div class="spec-val">{_esc(it.text)}</div>'
        items_html.append(
            f'<div class="{item_cls}" data-spec-item="{it.index}" data-spec-key="{_esc(it.key)}">'
            '<div class="spec-item-head">'
            f'<span class="spec-label"><span class="spec-num">{it.index}.</span> {_esc(it.title)}</span>'
            f'<span class="badge {src_cls} spec-src">{_esc(it.source_tag)}</span>'
            '</div>'
            f'{val_html}'
            '</div>'
        )
    compact_cls = " spec-card-compact" if compact else ""
    id_attr = f' id="{_esc(card_id)}"' if card_id else ""
    return (
        f'<div class="spec-card{compact_cls}"{id_attr} data-spec-card="unified">\n'
        '  <div class="spec-card-head">\n'
        f'    <div class="spec-card-title">标准化策略规格名片 <span class="spec-card-sub">{_esc(card.subject_label)}</span></div>\n'
        f'    <span class="badge {_esc(card.verdict_badge_cls)}">{_esc(card.verdict_status)}</span>\n'
        '  </div>\n'
        f'  <div class="spec-grid">{"".join(items_html)}</div>\n'
        '</div>'
    )


# ---------------------------------------------------------------------------
# 单份策略历史回测复盘报告数据视图与渲染
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BacktestReportView:
    """单份策略历史回测脱敏复盘视图（零绝对资金额、零本机路径）。"""

    backtest_id: str
    strategy_id: str
    strategy_name: str
    strategy_version: str | None
    category_code: str
    category_label: str
    category_desc: str
    mode: str
    mode_label: str
    backend: str
    execution_price_mode: str
    execution_price_label: str
    start_date: str
    end_date: str
    trading_days: int
    universe_count: int
    has_delisted_stocks: bool
    delisted_symbol_count: int
    generated_at: str
    exported_at: datetime
    initial_cash_wan: float
    total_return_pct: float | None
    annualized_return_pct: float | None
    max_drawdown_pct: float | None
    max_drawdown_start: str | None
    max_drawdown_end: str | None
    annualized_volatility_pct: float | None
    sharpe_ratio: float | None
    sortino_ratio: float | None
    calmar_ratio: float | None
    risk_free_rate_annual: float
    max_underwater_days: int | None
    filled_orders_count: int
    rejected_orders_count: int
    buy_count: int
    sell_count: int
    win_count: int
    loss_count: int
    breakeven_count: int
    win_rate_pct: float | None
    profit_loss_ratio: float | None
    annualized_turnover_pct: float | None
    bilateral_annualized_turnover_pct: float | None
    total_fees_ratio_pct: float | None
    commission_ratio_pct: float | None
    stamp_tax_ratio_pct: float | None
    slippage_ratio_pct: float | None
    dividend_ratio_pct: float | None
    corp_actions_applied: int
    avg_positions: float | None
    reject_counts_by_code: dict[str, int]
    fees: dict[str, Any]
    params: dict[str, Any]
    benchmarks: tuple[dict[str, Any], ...]
    primary_benchmark: dict[str, Any] | None
    stress_2x_summary: dict[str, Any] | None
    nav_curve: tuple[tuple[str, float], ...]
    drawdown_curve: tuple[tuple[str, float], ...]
    yearly_breakdown: tuple[dict[str, Any], ...]
    monthly_breakdown: tuple[dict[str, Any], ...]
    trades_sample: tuple[dict[str, Any], ...]
    total_trades_records: int
    coverage_warnings: tuple[str, ...]
    gaps: tuple[dict[str, Any], ...]
    disclaimers: tuple[str, ...]
    timing_sec: dict[str, float]
    raw_appendix: dict[str, Any]
    max_drawdown_recovery_days: int | None = None
    max_drawdown_recovery_date: str | None = None
    benchmark_curves: tuple[dict[str, Any], ...] = ()
    family_id: str = ""
    family_name: str | None = None
    family_desc: str | None = None
    variant_label: str | None = None
    strategy_desc: str = ""
    strategy_meta_desc: str = ""
    strategy_factors: tuple[str, ...] = ()
    factor_display_items: tuple[tuple[str, str], ...] = ()
    param_labels: dict[str, tuple[str, str]] = field(default_factory=dict)
    stage_breakdown: tuple[dict[str, Any], ...] = ()
    category_slot_kind: str = "generic"
    position_distribution: dict[str, Any] | None = None
    short_term_profile: dict[str, Any] | None = None
    multifactor_links: tuple[dict[str, Any], ...] = ()
    auto_diagnosis: dict[str, tuple[dict[str, str], ...]] = field(
        default_factory=lambda: {"pros": (), "cons": ()}
    )
    manual_notes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    attribution_bench_name: str | None = None
    attribution_bench_code: str | None = None
    drawdown_waves: tuple[dict[str, Any], ...] = ()
    rally_waves: tuple[dict[str, Any], ...] = ()
    classic_windows: tuple[dict[str, Any], ...] = ()
    yearly_bench_returns: dict[str, float] = field(default_factory=dict)
    market_regime: dict[str, Any] | None = None
    industry_attribution: dict[str, Any] | None = None
    stock_concentration: dict[str, Any] | None = None
    spec_card: StrategySpecCard | None = None
    preferred_benchmark_code: str | None = None


@dataclass(frozen=True)
class ExportedBacktestReport:
    """导出的单份策略历史回测离线脱敏报告结果。"""

    backtest_id: str
    strategy_id: str
    category_code: str
    html_path: Path
    html_filename: str
    chat_summary: str
    view: BacktestReportView
    leaks: tuple[str, ...] = ()
    report_rel_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为摘要字典。"""
        return {
            "backtest_id": self.backtest_id,
            "strategy_id": self.strategy_id,
            "category_code": self.category_code,
            "html_path": str(self.html_path),
            "html_filename": self.html_filename,
            "report_rel_path": self.report_rel_path or f"data/backtests/reports/{self.html_filename}",
            "chat_summary": self.chat_summary,
        }


def _extract_note_tuple(raw: Any, ctx: SanitizeContext) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        cleaned = sanitize_text(raw.strip(), ctx)
        return (cleaned,) if cleaned else ()
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        items: list[str] = []
        for elem in raw:
            if isinstance(elem, str) and elem.strip():
                items.append(sanitize_text(elem.strip(), ctx))
        return tuple(dict.fromkeys(items))
    return ()


def _merge_manual_notes(
    meta_map: Mapping[str, Any],
    fam_cfg: Mapping[str, Any],
    ctx: SanitizeContext,
) -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for key in ("pros", "cons", "regime_fit", "research_note"):
        # config.toml [strategy_families] 与策略 META 合并保序去重（前者优先展示）
        from_cfg = _extract_note_tuple(fam_cfg.get(key), ctx)
        from_meta = _extract_note_tuple(meta_map.get(key), ctx)
        merged = tuple(dict.fromkeys((*from_cfg, *from_meta)))
        if merged:
            out[key] = merged
    return out


def _resolve_bt_param_label(
    key: str,
    custom_labels: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[str, str]:
    merged: dict[str, tuple[str, str]] = {**_BACKTEST_PARAM_LABELS}
    if custom_labels:
        merged.update(custom_labels)
    return _resolve_shared_param_label(key, merged)


def _format_bt_param_row(
    key: str,
    val: Any,
    custom_labels: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[str, str]:
    merged: dict[str, tuple[str, str]] = {**_BACKTEST_PARAM_LABELS}
    if custom_labels:
        merged.update(custom_labels)
    return _fmt_shared_param_row(key, val, merged)


def build_backtest_report_view(
    payload: Mapping[str, Any],
    *,
    strategy_meta: Mapping[str, Any] | None = None,
    custom_category_labels: Mapping[str, tuple[str, str]] | None = None,
    custom_category_slots: Mapping[str, str] | None = None,
    family_config: Mapping[str, Any] | None = None,
    stress_2x_summary: Mapping[str, Any] | None = None,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    aux_metadata: Mapping[str, Any] | None = None,
    multifactor_links: Sequence[Mapping[str, Any]] = (),
    secondary_benchmark_code: str | None = None,
    custom_stress_windows: Sequence[Mapping[str, str]] | None = None,
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> BacktestReportView:
    """从 bt_*.json 字典组装脱敏策略历史回测因果诊断视图（兼容旧档案、零重算推导与基准/行业归因）。"""
    if not isinstance(payload, Mapping):
        raise ReportError("回测报告 payload 必须为字典对象")
    eff_ctx = ctx or build_sanitize_context(None, include_account_amounts=False)
    exp_at = now or now_shanghai()
    if exp_at.tzinfo is None:
        exp_at = exp_at.replace(tzinfo=SHANGHAI)

    bt_id = str(payload.get("backtest_id") or "").strip()
    if not bt_id:
        raise ReportError("回测 payload 缺少 backtest_id")
    sid = str(payload.get("strategy_id") or "unknown").strip() or "unknown"
    meta_map = strategy_meta if isinstance(strategy_meta, Mapping) else {}
    fam_cfg = family_config if isinstance(family_config, Mapping) else {}
    aux_map = aux_metadata if isinstance(aux_metadata, Mapping) else {}
    raw_sname = (
        payload.get("strategy_name")
        or meta_map.get("name")
        or sid
    )
    sname = sanitize_text(str(raw_sname).strip() or sid, eff_ctx)
    sver_raw = payload.get("strategy_version") or meta_map.get("version")
    sver = str(sver_raw).strip() if sver_raw else None

    cat_raw = _resolve_strategy_category(
        explicit_category=fam_cfg.get("category") or payload.get("strategy_category"),
        strategy_meta=meta_map,
        strategy_id=sid,
    )
    cat_code, cat_label, cat_desc = resolve_category_display(
        cat_raw,
        custom_labels=custom_category_labels,
    )
    cat_label = sanitize_text(cat_label, eff_ctx)
    cat_desc = sanitize_text(cat_desc, eff_ctx)

    raw_fid = fam_cfg.get("family_id") or payload.get("family_id") or meta_map.get("family_id") or sid
    fid = sanitize_text(str(raw_fid).strip() or sid, eff_ctx)
    raw_fname = fam_cfg.get("family_name") or payload.get("family_name") or meta_map.get("family_name")
    fname = sanitize_text(str(raw_fname).strip(), eff_ctx) if raw_fname and str(raw_fname).strip() else None
    raw_fdesc = fam_cfg.get("family_desc") or payload.get("family_desc") or meta_map.get("family_desc")
    fdesc = sanitize_text(str(raw_fdesc).strip(), eff_ctx) if raw_fdesc and str(raw_fdesc).strip() else None
    raw_vlabel = fam_cfg.get("variant_label") or payload.get("variant_label") or meta_map.get("variant_label")
    vlabel = sanitize_text(str(raw_vlabel).strip(), eff_ctx) if raw_vlabel and str(raw_vlabel).strip() else None
    raw_meta_desc = meta_map.get("description") or payload.get("strategy_description") or ""
    meta_desc_clean = sanitize_text(str(raw_meta_desc).strip(), eff_ctx) if raw_meta_desc and str(raw_meta_desc).strip() else ""
    # 单份详报优先展示当前具体变体自己的 META["description"]，把 family_desc 留给策略家族专页展示总体逻辑
    raw_sdesc = meta_desc_clean or fdesc or cat_desc or ""
    sdesc = sanitize_text(str(raw_sdesc).strip(), eff_ctx) if raw_sdesc else ""
    raw_factors = meta_map.get("factors")
    strat_factors = tuple(
        sanitize_text(str(f).strip(), eff_ctx)
        for f in (raw_factors if isinstance(raw_factors, Sequence) and not isinstance(raw_factors, (str, bytes)) else ())
        if str(f).strip()
    )

    # 因子中文名映射：注册表注入优先，回退内置公开因子映射
    raw_aux_flabels = aux_map.get("factor_labels") if isinstance(aux_map.get("factor_labels"), Mapping) else {}
    merged_factor_labels: dict[str, str] = {**_BUILTIN_FACTOR_LABELS}
    for fk, fv in raw_aux_flabels.items():
        if fk and fv:
            merged_factor_labels[str(fk).strip()] = sanitize_text(str(fv).strip(), eff_ctx)
    factor_display_items = tuple(
        (fid_item, merged_factor_labels.get(fid_item, ""))
        for fid_item in strat_factors
    )

    # 参数中文标签：策略 META.param_labels > 内置回测/策略公共标签
    try:
        meta_param_labels = normalize_param_labels(meta_map.get("param_labels"))
    except ValueError:
        meta_param_labels = {}
    clean_param_labels: dict[str, tuple[str, str]] = {
        sanitize_text(k, eff_ctx): (sanitize_text(v[0], eff_ctx), sanitize_text(v[1], eff_ctx))
        for k, v in meta_param_labels.items()
    }

    clean_fees = dict(sanitize_data(_strip_sensitive_keys(dict(payload.get("fees") or {})), eff_ctx))
    clean_params = dict(sanitize_data(_strip_sensitive_keys(dict(payload.get("params") or {})), eff_ctx))
    meta_params_raw = meta_map.get("params") if isinstance(meta_map.get("params"), Mapping) else {}
    pref_bench_code = _extract_preferred_benchmark_code(clean_params, meta_params_raw)
    eff_sec_bench = secondary_benchmark_code or _extract_configured_secondary_benchmark(None, clean_params, meta_params_raw)

    raw_metrics = payload.get("metrics") if isinstance(payload.get("metrics"), Mapping) else {}
    explicit_init_cents = (
        _opt_float(payload.get("initial_cash_cents"))
        or _opt_float(raw_metrics.get("initial_cash_cents"))
    )
    if explicit_init_cents is not None and explicit_init_cents <= 0.0:
        explicit_init_cents = None
    init_cents_display = explicit_init_cents if explicit_init_cents is not None else 100_000_000.0
    init_wan = init_cents_display / 1_000_000.0

    def _ratio_pct(cents_val: Any) -> float | None:
        v = _opt_float(cents_val)
        if v is None or explicit_init_cents is None or explicit_init_cents <= 0.0:
            return None
        return round(v / explicit_init_cents * 100.0, 4)

    rf_annual = _opt_float(raw_metrics.get("risk_free_rate_annual"))
    if rf_annual is None:
        rf_annual = 0.02

    raw_nav = payload.get("nav_series") if isinstance(payload.get("nav_series"), Sequence) else ()
    nav_curve, dd_curve, yearly_bd, monthly_bd, avg_pos = _compute_nav_breakdowns(
        raw_nav,
        explicit_init_cents,
        rf_annual=rf_annual,
    )
    stage_bd = _compute_stage_breakdown(raw_nav, explicit_init_cents, rf_annual=rf_annual)
    pos_dist = _compute_position_distribution(raw_nav)

    ann_ret = _opt_float(raw_metrics.get("annualized_return_pct"))
    mdd_pct = _opt_float(raw_metrics.get("max_drawdown_pct"))
    calmar = _opt_float(raw_metrics.get("calmar_ratio"))
    if calmar is None and ann_ret is not None and mdd_pct is not None and mdd_pct > 1e-9:
        calmar = round(ann_ret / mdd_pct, 4)

    dd_start = str(raw_metrics["max_drawdown_start"]) if raw_metrics.get("max_drawdown_start") else None
    dd_end = str(raw_metrics["max_drawdown_end"]) if raw_metrics.get("max_drawdown_end") else None
    dd_rec_days = _opt_int(raw_metrics.get("max_drawdown_recovery_days"))
    dd_rec_date = (
        str(raw_metrics["max_drawdown_recovery_date"])
        if raw_metrics.get("max_drawdown_recovery_date")
        else None
    )
    max_uw = _opt_int(raw_metrics.get("max_underwater_days"))
    # 无论旧档案是缺少字段还是写入 None，抑或已脱敏剥离 initial_cash_cents，只要有原始 nav_series 即零重算核验修复天数与修复日期
    if raw_nav and (
        dd_rec_days is None
        or dd_rec_date is None
        or max_uw is None
        or (mdd_pct is not None and mdd_pct > 1e-9 and (dd_start is None or dd_end is None))
    ):
        d_s, d_e, d_rec, d_uw, d_rec_date = _derive_drawdown_stats_from_nav(raw_nav, explicit_init_cents)
        if dd_start is None:
            dd_start = d_s
        if dd_end is None:
            dd_end = d_e
        if dd_rec_days is None:
            dd_rec_days = d_rec
        if dd_rec_date is None and dd_rec_days is not None and dd_rec_days > 0:
            dd_rec_date = d_rec_date
        if max_uw is None:
            max_uw = d_uw

    raw_benchmarks = payload.get("benchmarks") if isinstance(payload.get("benchmarks"), Sequence) else ()
    clean_benchmarks: list[dict[str, Any]] = []
    for b in raw_benchmarks:
        if isinstance(b, Mapping):
            clean_benchmarks.append(dict(sanitize_data(_strip_sensitive_keys(dict(b)), eff_ctx)))
    primary_bench = _pick_primary_benchmark(clean_benchmarks, preferred_code=pref_bench_code)
    overlay_specs = _select_overlay_benchmark_specs(
        clean_benchmarks,
        preferred_code=pref_bench_code,
        secondary_code=eff_sec_bench,
    )
    bench_curves = _align_benchmark_curves(
        nav_curve,
        overlay_specs,
        benchmark_bars_by_code,
        ctx=eff_ctx,
    )

    raw_trades = payload.get("trades") if isinstance(payload.get("trades"), Sequence) else ()
    tdays_eff = _opt_int(raw_metrics.get("trading_days")) or len(raw_nav)
    short_profile = _compute_short_term_profile(raw_trades, raw_nav, tdays_eff, avg_pos)

    trades_sample: list[dict[str, Any]] = []
    tail_trades = list(raw_trades)[-200:]
    for tr in reversed(tail_trades):
        if not isinstance(tr, Mapping):
            continue
        rej_code = tr.get("reject_code")
        filled_sh = _opt_int(tr.get("filled_shares")) or 0
        is_filled = rej_code is None and filled_sh > 0
        raw_note = tr.get("reject_reason") if not is_filled else tr.get("note")
        ev_type = "order_filled" if is_filled else "order_rejected"
        clean_detail = sanitize_account_event_text(
            ev_type,
            str(rej_code) if rej_code else None,
            str(raw_note or ""),
            eff_ctx,
        ) or ""
        if clean_detail and not eff_ctx.include_account_amounts:
            clean_detail = _YUAN_AMOUNT_RE.sub("[金额已脱敏]", clean_detail)
        trades_sample.append(
            {
                "trading_day": str(tr.get("trading_day") or ""),
                "symbol": str(tr.get("symbol") or ""),
                "side": str(tr.get("side") or ""),
                "status": "filled" if is_filled else "rejected",
                "raw_price": _opt_float(tr.get("raw_price")),
                "reject_code": str(rej_code) if rej_code else None,
                "detail": clean_detail,
            }
        )

    clean_warnings = tuple(
        sanitize_text(str(w), eff_ctx) for w in (payload.get("coverage_warnings") or ()) if str(w).strip()
    )
    clean_gaps = tuple(
        dict(sanitize_data(_strip_sensitive_keys(dict(g)), eff_ctx))
        for g in (payload.get("gaps") or ())
        if isinstance(g, Mapping)
    )
    clean_disclaimers = tuple(
        sanitize_text(str(d), eff_ctx) for d in (payload.get("disclaimers") or ()) if str(d).strip()
    )
    clean_timing = {
        str(k): float(v)
        for k, v in (payload.get("timing_sec") or {}).items()
        if _is_finite(v)
    }
    clean_rejects = {
        str(k): int(v)
        for k, v in (raw_metrics.get("reject_counts_by_code") or {}).items()
        if _opt_int(v) is not None
    }

    clean_stress = (
        dict(sanitize_data(_strip_sensitive_keys(dict(stress_2x_summary)), eff_ctx))
        if isinstance(stress_2x_summary, Mapping)
        else None
    )

    appendix_raw = sanitize_data(_strip_sensitive_keys(dict(payload)), eff_ctx)
    appendix_raw["nav_series"] = f"[{len(raw_nav)} daily NAV points omitted in appendix]"
    appendix_raw["trades"] = f"[{len(raw_trades)} trade/reject records omitted in appendix]"
    if "corporate_actions" in appendix_raw:
        appendix_raw["corporate_actions"] = _sanitize_corporate_actions_for_appendix(
            appendix_raw["corporate_actions"], eff_ctx
        )

    mode = str(payload.get("mode") or "unknown")
    exec_mode = str(payload.get("execution_price_mode") or "open")
    one_way_to = _opt_float(raw_metrics.get("annualized_turnover_pct"))
    bi_to = _opt_float(raw_metrics.get("bilateral_annualized_turnover_pct"))
    if bi_to is None and one_way_to is not None:
        bi_to = round(one_way_to * 2.0, 4)

    explicit_slot_raw = (
        fam_cfg.get("slot_kind")
        or payload.get("slot_kind")
        or meta_map.get("slot_kind")
    )
    slot_kind = _resolve_category_slot_kind(
        cat_code,
        cat_label,
        explicit_slot=str(explicit_slot_raw).strip() if explicit_slot_raw else None,
        category_slots=custom_category_slots,
    )
    clean_mf_links = tuple(
        dict(sanitize_data(dict(item), eff_ctx))
        for item in multifactor_links
        if isinstance(item, Mapping)
    )

    # 因果归因引擎：Top 3 回撤/主升浪、A股经典关口、市场三态、申万行业贡献与个股集中度体检
    attr_res = run_backtest_attribution(
        raw_nav=raw_nav,
        raw_trades=raw_trades,
        explicit_init_cents=explicit_init_cents,
        primary_benchmark=primary_bench,
        benchmarks=clean_benchmarks,
        benchmark_bars_by_code=benchmark_bars_by_code,
        aux_metadata=aux_map,
        overall_mdd_pct=mdd_pct,
        ctx=eff_ctx,
        classic_windows_spec=custom_stress_windows,
    )
    stage_bd = enrich_stage_breakdown_with_benchmark(stage_bd, attr_res.get("bench_info"))

    tot_ret = _opt_float(raw_metrics.get("total_return_pct"))
    sharpe_val = _opt_float(raw_metrics.get("sharpe_ratio"))
    total_fees_ratio = _ratio_pct(raw_metrics.get("total_fees_cents"))
    filled_cnt = _opt_int(raw_metrics.get("filled_orders_count")) or 0
    rejected_cnt = _opt_int(raw_metrics.get("rejected_orders_count")) or 0
    sell_cnt = _opt_int(raw_metrics.get("sell_count")) or 0
    win_rate = _opt_float(raw_metrics.get("win_rate_pct"))
    pl_ratio = _opt_float(raw_metrics.get("profit_loss_ratio"))
    has_delisted = bool(payload.get("has_delisted_stocks"))

    auto_diag = build_auto_diagnosis(
        trading_days=tdays_eff,
        ann_ret=ann_ret,
        total_ret=tot_ret,
        mdd_pct=mdd_pct,
        dd_start=dd_start,
        dd_end=dd_end,
        dd_rec_days=dd_rec_days,
        dd_rec_date=dd_rec_date,
        max_uw_days=max_uw,
        sharpe=sharpe_val,
        calmar=calmar,
        bilateral_turnover=bi_to,
        total_fees_ratio_pct=total_fees_ratio,
        filled_orders=filled_cnt,
        rejected_orders=rejected_cnt,
        sell_count=sell_cnt,
        win_rate_pct=win_rate,
        pl_ratio=pl_ratio,
        reject_counts_by_code=clean_rejects,
        reject_code_labels=_REJECT_CODE_LABELS,
        has_delisted_stocks=has_delisted,
        primary_benchmark=primary_bench,
        stress_2x_summary=clean_stress,
        stage_breakdown=stage_bd,
        yearly_breakdown=yearly_bd,
        yearly_bench_returns=attr_res["yearly_bench_returns"],
        position_distribution=pos_dist,
        params=clean_params,
        market_regime=attr_res["market_regime"],
        stock_concentration=attr_res["stock_concentration"],
    )
    manual_notes = _merge_manual_notes(meta_map, fam_cfg, eff_ctx)

    is_ext_flag = _coerce_bool_opt(fam_cfg.get("is_extension"))
    if is_ext_flag is None:
        is_ext_flag = _coerce_bool_opt(payload.get("is_extension"))
    if is_ext_flag is None:
        is_ext_flag = _coerce_bool_opt(meta_map.get("is_extension"))

    spec_card = build_strategy_spec_card(
        subject_label=f"{fname} · {vlabel}" if (fname and vlabel and fname != vlabel) else sname,
        params=clean_params,
        strategy_meta=meta_map,
        family_config=fam_cfg,
        auto_diagnosis=auto_diag,
        metrics_summary={
            "ann_return_pct": ann_ret,
            "max_drawdown_pct": mdd_pct,
            "sharpe_ratio": sharpe_val,
            "excess_ann_pct": _opt_float(primary_bench.get("excess_annualized_return_pct")) if primary_bench else None,
            "information_ratio": _opt_float(primary_bench.get("information_ratio")) if primary_bench else None,
            "bilateral_annualized_turnover_pct": bi_to,
            "stress_2x_ann_pct": _opt_float(clean_stress.get("annualized_return_pct")) if clean_stress else None,
            "max_drawdown_recovery_days": dd_rec_days,
            "max_underwater_days": max_uw,
            "has_recovery_info": bool(raw_nav),
        },
        execution_price_mode=exec_mode,
        mode=mode,
        source_kind="backtest",
        is_extension=is_ext_flag,
        ctx=eff_ctx,
    )

    return BacktestReportView(
        backtest_id=sanitize_text(bt_id, eff_ctx),
        strategy_id=sanitize_text(sid, eff_ctx),
        strategy_name=sname,
        strategy_version=sver,
        category_code=cat_code,
        category_label=cat_label,
        category_desc=cat_desc,
        mode=mode,
        mode_label=_MODE_LABELS.get(mode, mode),
        backend=str(payload.get("backend") or "python"),
        execution_price_mode=exec_mode,
        execution_price_label=_EXEC_PRICE_LABELS.get(exec_mode, exec_mode),
        start_date=str(payload.get("start_date") or ""),
        end_date=str(payload.get("end_date") or ""),
        trading_days=tdays_eff,
        universe_count=_opt_int(payload.get("universe_count")) or 0,
        has_delisted_stocks=has_delisted,
        delisted_symbol_count=_opt_int(payload.get("delisted_symbol_count")) or 0,
        generated_at=str(payload.get("generated_at") or ""),
        exported_at=exp_at,
        initial_cash_wan=init_wan,
        total_return_pct=tot_ret,
        annualized_return_pct=ann_ret,
        max_drawdown_pct=mdd_pct,
        max_drawdown_start=dd_start,
        max_drawdown_end=dd_end,
        annualized_volatility_pct=_opt_float(raw_metrics.get("annualized_volatility_pct")),
        sharpe_ratio=sharpe_val,
        sortino_ratio=_opt_float(raw_metrics.get("sortino_ratio")),
        calmar_ratio=calmar,
        risk_free_rate_annual=rf_annual,
        max_underwater_days=max_uw,
        filled_orders_count=filled_cnt,
        rejected_orders_count=rejected_cnt,
        buy_count=_opt_int(raw_metrics.get("buy_count")) or 0,
        sell_count=sell_cnt,
        win_count=_opt_int(raw_metrics.get("win_count")) or 0,
        loss_count=_opt_int(raw_metrics.get("loss_count")) or 0,
        breakeven_count=_opt_int(raw_metrics.get("breakeven_count")) or 0,
        win_rate_pct=win_rate,
        profit_loss_ratio=pl_ratio,
        annualized_turnover_pct=one_way_to,
        bilateral_annualized_turnover_pct=bi_to,
        total_fees_ratio_pct=total_fees_ratio,
        commission_ratio_pct=_ratio_pct(raw_metrics.get("total_commission_cents")),
        stamp_tax_ratio_pct=_ratio_pct(raw_metrics.get("total_stamp_tax_cents")),
        slippage_ratio_pct=_ratio_pct(raw_metrics.get("total_slippage_cents")),
        dividend_ratio_pct=_ratio_pct(raw_metrics.get("total_dividend_cash_cents")),
        corp_actions_applied=_opt_int(raw_metrics.get("corp_actions_applied")) or 0,
        avg_positions=avg_pos,
        reject_counts_by_code=clean_rejects,
        fees=clean_fees,
        params=clean_params,
        benchmarks=tuple(clean_benchmarks),
        primary_benchmark=dict(primary_bench) if primary_bench is not None else None,
        stress_2x_summary=clean_stress,
        nav_curve=tuple(nav_curve),
        drawdown_curve=tuple(dd_curve),
        yearly_breakdown=tuple(yearly_bd),
        monthly_breakdown=tuple(monthly_bd),
        trades_sample=tuple(trades_sample),
        total_trades_records=len(raw_trades),
        coverage_warnings=clean_warnings,
        gaps=clean_gaps,
        disclaimers=clean_disclaimers,
        timing_sec=clean_timing,
        raw_appendix=dict(appendix_raw),
        max_drawdown_recovery_days=dd_rec_days,
        max_drawdown_recovery_date=dd_rec_date,
        benchmark_curves=bench_curves,
        family_id=fid,
        family_name=fname,
        family_desc=fdesc,
        variant_label=vlabel,
        strategy_desc=sdesc,
        strategy_meta_desc=meta_desc_clean,
        strategy_factors=strat_factors,
        factor_display_items=factor_display_items,
        param_labels=clean_param_labels,
        stage_breakdown=stage_bd,
        category_slot_kind=slot_kind,
        position_distribution=pos_dist,
        short_term_profile=short_profile,
        multifactor_links=clean_mf_links,
        auto_diagnosis=auto_diag,
        manual_notes=manual_notes,
        attribution_bench_name=attr_res["bench_series_name"],
        attribution_bench_code=attr_res["bench_series_code"],
        drawdown_waves=attr_res["drawdown_waves"],
        rally_waves=attr_res["rally_waves"],
        classic_windows=attr_res["classic_windows"],
        yearly_bench_returns=attr_res["yearly_bench_returns"],
        market_regime=attr_res["market_regime"],
        industry_attribution=attr_res["industry_attribution"],
        stock_concentration=attr_res["stock_concentration"],
        spec_card=spec_card,
        preferred_benchmark_code=pref_bench_code,
    )


_BT_CSS = f"""
:root{{color-scheme:light;--ink:#0f172a;--ink2:#334155;--ink3:#64748b;--line:#e2e8f0;--bg:#f5f7fa;--card:#ffffff;--up:#e11d48;--down:#16a34a;--gold:#b45309;--goldbg:#fffbeb;--blue:#2563eb;--amber:#d97706}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);line-height:1.7;font-size:14.2px;padding:0 0 56px}}
.wrap{{max-width:1280px;margin:0 auto;padding:20px 18px 0}}
{SITE_NAV_CSS}
header.hero{{background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 100%);color:#fff;border-radius:16px;padding:24px 28px;box-shadow:0 10px 28px rgba(15,23,42,.18);margin-bottom:16px}}
header.hero.hero-pos{{background:linear-gradient(135deg,#0f172a 0%,#064e3b 100%)}}
header.hero.hero-neg{{background:linear-gradient(135deg,#0f172a 0%,#7f1d1d 100%)}}
header.hero .brand{{font-size:12.5px;letter-spacing:1.4px;color:#cbd5e1;font-weight:700;display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
header.hero h1{{margin:8px 0 6px;font-size:24px;font-weight:800;color:#fff;line-height:1.35}}
header.hero .meta{{font-size:13px;color:#cbd5e1;margin-top:8px;line-height:1.85}}
header.hero .meta b{{color:#fff}}
header.hero code{{background:rgba(255,255,255,.12);color:#fef3c7;border:1px solid rgba(255,255,255,.18)}}
.hero-flaws{{margin-top:12px;background:rgba(217,119,6,.22);border:1px solid rgba(252,211,77,.48);border-radius:10px;padding:10px 14px;font-size:13px;color:#fef3c7}}
.hero-flaws b{{color:#fde68a}}
.hero-flaws ul{{margin:4px 0 0 18px}}
.pill{{display:inline-block;font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px}}
.pill-cat{{background:#fef08a;color:#111827}}
.pill-safe{{background:rgba(255,255,255,.16);color:#fef3c7}}
.pill-warn{{background:#f59e0b;color:#111827}}
.profit-grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:0 0 12px}}
.profit-card{{background:var(--card);border:1px solid var(--line);border-top:3px solid #cbd5e1;border-radius:12px;padding:15px 16px;box-shadow:0 2px 8px rgba(15,23,42,.04);display:flex;flex-direction:column;justify-content:space-between}}
.profit-card.accent{{border-top-color:#e11d48;background:linear-gradient(180deg,#fffdfd,#ffffff)}}
.profit-card.gold-top{{border-top-color:#d97706;background:linear-gradient(180deg,#fffdf5,#ffffff)}}
.profit-card.blue-top{{border-top-color:#2563eb;background:linear-gradient(180deg,#f8fbff,#ffffff)}}
.profit-card .pc-k{{font-size:12px;font-weight:700;color:var(--ink3);margin-bottom:6px;line-height:1.4}}
.profit-card .pc-v{{font-size:24px;font-weight:800;letter-spacing:-.4px;line-height:1.2;color:var(--ink);display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}}
.profit-card .pc-v .pc-sub-badge{{font-size:12px;font-weight:700;padding:2px 7px;border-radius:5px;background:#f1f5f9;color:var(--ink2)}}
.profit-card .pc-sub{{font-size:12.2px;color:var(--ink2);margin-top:8px;line-height:1.55;overflow-wrap:anywhere}}
.profit-card .pc-sub2{{font-size:11.6px;color:var(--ink3);margin-top:3px;line-height:1.45;overflow-wrap:anywhere}}
.stats-ribbon{{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:9px 12px;margin:0 0 14px}}
.sr-item{{flex:1 1 155px;min-width:140px;padding:4px 10px;border-right:1px solid #eef2f7;display:flex;flex-direction:column;justify-content:center}}
.sr-item:last-child{{border-right:none}}
.sr-k{{font-size:11.3px;color:var(--ink3);line-height:1.35}}
.sr-v{{font-size:13.2px;font-weight:700;color:var(--ink);margin-top:2px;line-height:1.35}}
.sr-sub{{font-size:11.2px;color:var(--ink3);margin-top:1px;line-height:1.35}}
.jump-bar{{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin:0 0 14px}}
.jump-links{{display:flex;align-items:center;gap:6px;flex-wrap:wrap;flex:1 1 auto;min-width:0}}
.jump-links a,.btn-toggle-audit{{display:inline-flex;align-items:center;justify-content:center;height:31px;padding:0 11px;border-radius:7px;font-family:inherit;font-size:12.3px;font-weight:600;line-height:1;white-space:nowrap;text-decoration:none;border:1px solid var(--line);background:#fff;color:var(--ink2);transition:background .12s,border-color .12s,color .12s}}
.jump-links a:hover{{border-color:#94a3b8;background:#f8fafc;color:var(--ink)}}
.btn-toggle-audit{{flex:0 0 auto;cursor:pointer;background:#f8fafc;border-color:#cbd5e1;color:var(--ink);font-weight:700}}
.btn-toggle-audit:hover{{background:#e2e8f0;border-color:#94a3b8}}
.btn-toggle-audit[data-expanded="true"]{{background:#0f172a;border-color:#0f172a;color:#fff}}
.audit-group-title{{font-size:13px;font-weight:800;color:var(--ink3);letter-spacing:.6px;margin:22px 0 10px;padding-left:4px;display:flex;align-items:center;gap:8px}}
.audit-group-title::after{{content:"";flex:1;height:1px;background:var(--line)}}
details.audit-drawer{{border:1px solid var(--line);border-radius:10px;margin:0 0 10px;background:var(--card);box-shadow:0 1px 3px rgba(15,23,42,.03)}}
details.audit-drawer>summary{{cursor:pointer;padding:12px 18px;font-size:14px;font-weight:700;color:var(--ink);list-style:none;display:flex;align-items:center;gap:10px}}
details.audit-drawer>summary::-webkit-details-marker{{display:none}}
details.audit-drawer>summary::before{{content:"▸";display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;font-size:12px;color:var(--ink3);transition:transform .15s}}
details.audit-drawer[open]>summary::before{{transform:rotate(90deg);color:var(--ink)}}
details.audit-drawer>summary .drawer-tag{{margin-left:auto;font-size:11.5px;font-weight:600;color:var(--ink3);background:#f1f5f9;padding:2px 8px;border-radius:999px}}
details.audit-drawer .drawer-body{{padding:4px 22px 20px;border-top:1px solid #eef2f7}}
section{{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:22px 24px;margin-bottom:16px}}
section h2{{font-size:18px;font-weight:800;margin-bottom:10px;display:flex;align-items:center;gap:10px;color:var(--ink)}}
section h2 .num{{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:6px;background:var(--ink);color:#fff;font-size:13px;font-weight:700;flex:0 0 auto}}
section h3,details.audit-drawer h3{{font-size:15px;font-weight:700;margin:16px 0 8px;color:var(--ink)}}
.lead{{color:var(--ink3);font-size:13.3px;margin-bottom:12px}}
code{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;background:#f1f5f9;color:var(--ink);padding:1px 6px;border-radius:4px;border:1px solid var(--line)}}
.up{{color:var(--up);font-weight:700}}
.down{{color:var(--down);font-weight:700}}
.muted{{color:var(--ink3)}}
.small{{font-size:12.3px}}
.sub-note{{font-size:11.6px;color:var(--ink3);margin-top:2px;line-height:1.4}}
.notice-bar{{border:1px solid #f5d08a;background:linear-gradient(180deg,#fffdf7,#fffbeb);border-radius:8px;padding:10px 14px;font-size:13px;color:var(--ink2);margin:10px 0 14px}}
.empty{{font-size:13px;color:var(--ink3);background:#f8fafc;border:1px dashed #cbd5e1;border-radius:8px;padding:10px 14px;margin:10px 0}}
.env-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0 14px}}
.env{{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:11px 13px}}
.env.gold{{background:var(--goldbg);border-color:#fcd34d}}
.env .v{{font-size:19px;font-weight:800;color:var(--ink);line-height:1.3}}
.env .k{{font-size:11.8px;color:var(--ink3);margin-top:3px;line-height:1.4}}
.table-wrap{{overflow-x:auto;margin:10px 0 8px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th{{background:#f1f5f9;color:var(--ink2);font-weight:700;text-align:left;padding:8px 10px;border-bottom:2px solid var(--line);white-space:nowrap;font-size:12.2px}}
td{{padding:8px 10px;border-bottom:1px solid #eef2f7;vertical-align:top}}
tbody tr:last-child td{{border-bottom:none}}
tbody tr:hover{{background:#fafbfd}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.hm-tbl th,.hm-tbl td{{padding:5px 7px;font-size:11.8px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;border:1px solid #eef2f7}}
.hm-tbl th:first-child,.hm-tbl td:first-child{{text-align:left;font-weight:700;background:#f8fafc}}
.hm-empty{{color:#cbd5e1;text-align:center!important;background:#fafafa}}
.badge{{display:inline-block;font-size:11.5px;padding:1px 7px;border-radius:4px;font-weight:700;white-space:nowrap;background:#f1f5f9;color:#475569}}
.b-pass{{background:#dcfce7;color:#166534}}
.b-gold{{background:#fef3c7;color:#92400e}}
.b-watch{{background:#dbeafe;color:#1e40af}}
.b-no{{background:#fee2e2;color:#b91c1c}}
.b-muted{{background:#f1f5f9;color:#64748b}}
.b-pub{{background:#e0f2fe;color:#075985}}
.b-cat{{background:#ede9fe;color:#5b21b6}}
.cat-tabs{{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:0 0 14px;padding:6px;background:#fff;border:1px solid var(--line);border-radius:11px}}
.cat-tab{{font:inherit;font-size:13px;font-weight:700;padding:7px 14px;border-radius:8px;border:1px solid transparent;background:transparent;color:var(--ink2);cursor:pointer;display:inline-flex;align-items:center;gap:6px;text-decoration:none;transition:background .12s,color .12s,border-color .12s}}
.cat-tab:hover{{background:#f1f5f9;color:var(--ink)}}
.cat-tab.active{{background:#0f172a;color:#fff;box-shadow:0 2px 6px rgba(15,23,42,.15)}}
.cat-tab .tab-cnt{{font-size:11.5px;padding:0 6px;border-radius:999px;background:rgba(148,163,184,.22);color:inherit}}
.cat-tab.active .tab-cnt{{background:rgba(255,255,255,.2);color:#fef3c7}}
.subpage-panel{{margin:0 0 14px;padding:14px 16px;background:linear-gradient(180deg,#f8fbff,#ffffff);border:1px solid #bfdbfe;border-radius:10px}}
.subpage-head{{font-size:13px;font-weight:800;color:#1e3a8a;margin-bottom:10px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
.subpage-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px}}
.subpage-card{{background:#fff;border:1px solid #dbeafe;border-radius:9px;padding:12px 14px;display:flex;flex-direction:column;gap:6px;justify-content:space-between}}
.subpage-card-title{{font-size:14px;font-weight:800;color:var(--ink);display:flex;align-items:center;gap:6px;flex-wrap:wrap}}
.subpage-card-desc{{font-size:12.4px;color:var(--ink2);line-height:1.5}}
.subpage-card-foot{{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-top:4px}}
th.sortable{{cursor:pointer;user-select:none}}
th.sortable:hover{{background:#e2e8f0;color:var(--ink)}}
.sort-ind{{display:inline-block;margin-left:4px;font-size:11px;color:var(--ink3)}}
th[aria-sort="ascending"] .sort-ind,th[aria-sort="descending"] .sort-ind{{color:var(--ink);font-weight:800}}
.report-link{{display:inline-block;padding:3px 9px;border-radius:6px;border:1px solid #bfdbfe;background:#eff6ff;color:#1d4ed8;font-weight:700;font-size:12px;text-decoration:none;white-space:nowrap}}
.report-link:hover{{background:#dbeafe;border-color:#93c5fd}}
.svg-box{{border:1px solid var(--line);border-radius:10px;background:#fff;padding:12px 14px;margin:14px 0}}
.svg-head{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:8px}}
.svg-title{{font-weight:700;font-size:13.5px;color:var(--ink)}}
.svg-legend{{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--ink2)}}
.lg-item{{display:inline-flex;align-items:center;gap:5px}}
.lg-swatch{{display:inline-block;width:14px;height:3px;border-radius:2px}}
.chart-svg{{width:100%;height:auto;display:block}}
{CHART_INTERACTIVE_CSS}
.hub-table{{border:1px solid var(--line)}}
.hub-table thead th{{border-right:1px solid #e2e8f0}}
.hub-table thead th:last-child{{border-right:none}}
tbody.family-group{{border-bottom:2px solid #cbd5e1}}
tbody.family-group:last-of-type{{border-bottom:none}}
td.cell-family{{background:#f8fafc;border-right:1px solid var(--line);vertical-align:middle;min-width:170px;max-width:240px}}
td.cell-category{{background:#f8fafc;border-right:1px solid var(--line);vertical-align:middle;white-space:nowrap}}
tbody.family-group tr:hover td.cell-family,tbody.family-group tr:hover td.cell-category{{background:#f8fafc}}
.fam-name{{font-size:13.6px;font-weight:800;color:var(--ink);line-height:1.4}}
.fam-desc{{font-size:11.6px;color:var(--ink3);margin-top:4px;line-height:1.45}}
.variant-link{{color:var(--ink);font-weight:700;text-decoration:none}}
.variant-link:hover{{color:#1d4ed8;text-decoration:underline}}
.stress-link{{color:#2563eb;text-decoration:none;border-bottom:1px dashed #93c5fd}}
.stress-link:hover{{color:#1e40af;border-bottom-style:solid}}
tr.ext-toggle-row td.ext-toggle-cell{{background:#f8fafc;padding:6px 10px;border-top:1px dashed #cbd5e1}}
.btn-ext-toggle{{font:inherit;font-size:12px;font-weight:700;color:#475569;background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;padding:3px 10px;cursor:pointer;display:inline-flex;align-items:center;gap:6px}}
.btn-ext-toggle:hover{{background:#eff6ff;border-color:#93c5fd;color:#1d4ed8}}
tr.ext-row{{background:#fcfcfd}}
tr.ext-row:hover{{background:#f1f5f9}}
tr.ext-row td.cell-variant{{padding-left:16px;border-left:3px solid #cbd5e1}}
.b-ext{{background:#f1f5f9;color:#475569;border:1px solid #cbd5e1}}
.toolbar{{display:none;align-items:center;gap:8px;flex-wrap:wrap;margin:10px 0;font-size:12.5px}}
.js .toolbar{{display:flex}}
.filter-lbl{{color:var(--ink2);font-weight:600}}
.toolbar input[type="search"],.toolbar select{{font:inherit;padding:6px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:var(--ink)}}
.toolbar input[type="search"]{{min-width:220px}}
.toggle-chk{{display:inline-flex;align-items:center;gap:6px;padding:5px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:var(--ink2);font-weight:600;cursor:pointer;user-select:none}}
.toggle-chk:hover{{border-color:#94a3b8;color:var(--ink)}}
.toggle-chk input[type="checkbox"]{{margin:0;width:14px;height:14px;accent-color:#0f172a;cursor:pointer}}
.btn-reset{{font:inherit;padding:5px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;color:var(--ink2);cursor:pointer}}
.btn-reset:hover{{background:#e2e8f0}}
.count-pill{{color:var(--ink3);margin-left:auto}}
[hidden]{{display:none!important}}
.archive{{border:1px solid var(--line);border-radius:9px;margin:14px 0 0;background:#fff}}
summary{{cursor:pointer;padding:12px 16px;font-size:13.5px;font-weight:700;color:var(--ink)}}
.archive-body{{padding:0 16px 16px}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:11.8px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#f8fafc;padding:12px;border-radius:6px;border:1px solid var(--line);margin-top:6px;max-height:460px;overflow:auto}}
.diag-card{{background:var(--card);border:1px solid #cbd5e1;border-radius:12px;padding:18px 20px;margin:0 0 14px;box-shadow:0 2px 10px rgba(15,23,42,.05)}}
.diag-head{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:10px}}
.diag-head h2{{font-size:16.5px;font-weight:800;color:var(--ink);display:flex;align-items:center;gap:8px}}
.diag-logic{{background:#f8fafc;border-left:3px solid #2563eb;border-radius:0 8px 8px 0;padding:10px 13px;font-size:13.3px;color:var(--ink2);margin-bottom:12px;line-height:1.65}}
.diag-logic b{{color:var(--ink)}}
.diag-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
.diag-col{{border-radius:10px;padding:12px 14px;border:1px solid var(--line)}}
.diag-col.pros{{background:linear-gradient(180deg,#f0fdf4,#ffffff);border-color:#bbf7d0}}
.diag-col.cons{{background:linear-gradient(180deg,#fffbeb,#ffffff);border-color:#fde68a}}
.diag-col-title{{font-size:13.2px;font-weight:800;margin-bottom:8px;display:flex;align-items:center;gap:6px}}
.diag-col.pros .diag-col-title{{color:#166534}}
.diag-col.cons .diag-col-title{{color:#9a3412}}
.diag-list{{list-style:none;display:flex;flex-direction:column;gap:7px}}
.diag-item{{font-size:12.8px;line-height:1.55;color:var(--ink2);padding:7px 10px;border-radius:7px;background:#fff;border:1px solid rgba(148,163,184,.25)}}
.diag-item.sev-pro{{border-left:3px solid #16a34a}}
.diag-item.sev-warn{{border-left:3px solid #d97706}}
.diag-item.sev-danger{{border-left:3px solid #dc2626;background:#fef2f2;border-color:#fecaca}}
.diag-item-t{{font-weight:700;color:var(--ink);margin-right:6px}}
.diag-manual{{margin-top:12px;padding:11px 14px;border-radius:9px;background:#f8fafc;border:1px dashed #94a3b8;font-size:12.8px;color:var(--ink2)}}
.diag-manual-title{{font-weight:800;color:#1e3a8a;margin-bottom:6px;font-size:12.8px}}
.diag-manual-row{{margin-top:4px;line-height:1.6}}
.wave-chips{{display:flex;flex-wrap:wrap;gap:4px;margin-top:3px}}
.chip-ind{{display:inline-block;font-size:11.4px;padding:1px 7px;border-radius:4px;background:#eff6ff;color:#1e40af;border:1px solid #bfdbfe;white-space:nowrap}}
.chip-stk{{display:inline-block;font-size:11.3px;padding:1px 6px;border-radius:4px;background:#f8fafc;color:var(--ink2);border:1px solid #e2e8f0;white-space:nowrap}}
.attr-grid-2{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:10px 0}}
.attr-box{{border:1px solid var(--line);border-radius:9px;padding:12px 14px;background:#fff}}
.attr-box h4{{font-size:13.5px;font-weight:800;margin-bottom:8px;color:var(--ink)}}
.conc-banner{{border-radius:9px;padding:10px 14px;font-size:13px;font-weight:600;margin:8px 0 10px;border:1px solid var(--line)}}
.conc-banner.ok{{background:#f0fdf4;border-color:#bbf7d0;color:#166534}}
.conc-banner.warn{{background:#fffbeb;border-color:#fcd34d;color:#92400e}}
.conc-banner.danger{{background:#fef2f2;border-color:#fca5a5;color:#991b1b}}
.conc-banner.na{{background:#f8fafc;border-color:#cbd5e1;color:var(--ink3)}}
.spec-card{{background:var(--card);border:1px solid #cbd5e1;border-top:4px solid #1e3a8a;border-radius:12px;padding:16px 20px;margin:0 0 14px;box-shadow:0 3px 12px rgba(15,23,42,.06)}}
.spec-card-compact{{padding:13px 16px;border-top-color:#2563eb}}
.spec-card-head{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:11px;padding-bottom:8px;border-bottom:1px solid #eef2f7}}
.spec-card-title{{font-size:15.5px;font-weight:800;color:var(--ink);display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
.spec-card-sub{{font-size:12.2px;font-weight:600;color:var(--ink3)}}
.spec-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}}
.spec-card-compact .spec-grid{{gap:8px}}
.spec-item{{background:#f8fafc;border:1px solid #e2e8f0;border-left:3px solid #3b82f6;border-radius:8px;padding:9px 12px;display:flex;flex-direction:column;gap:4px}}
.spec-card-compact .spec-item{{padding:7px 10px}}
.spec-item-warn{{border-left-color:#d97706;background:#fffdf7}}
.spec-item-risk{{border-left-color:#e11d48;background:#fff8f8;border-color:#fecdd3}}
.spec-item-head{{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}}
.spec-label{{font-size:12.6px;font-weight:800;color:var(--ink)}}
.spec-num{{color:#1d4ed8;font-weight:900;margin-right:2px}}
.spec-item-risk .spec-num{{color:#be123c}}
.spec-src{{font-size:10.6px;padding:1px 6px}}
.spec-val{{font-size:12.7px;color:var(--ink2);line-height:1.58;overflow-wrap:anywhere}}
.spec-card-compact .spec-val{{font-size:12.2px;line-height:1.48}}
.spec-status-pill{{align-self:flex-start;margin-top:2px;font-size:12.5px;padding:3px 10px}}
.fam-link{{color:var(--ink);font-weight:800;text-decoration:none}}
.fam-link:hover{{color:#1d4ed8;text-decoration:underline}}
.fam-actions{{margin-top:8px}}
.fam-page-btn{{display:inline-flex;align-items:center;gap:4px;padding:4px 9px;border-radius:6px;border:1px solid #bfdbfe;background:#eff6ff;color:#1d4ed8;font-size:11.6px;font-weight:700;text-decoration:none;white-space:nowrap}}
.fam-page-btn:hover{{background:#dbeafe;border-color:#93c5fd;color:#1e40af}}
.cat-page-bar{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin:0 0 12px;padding:10px 14px;background:linear-gradient(180deg,#f8fbff,#ffffff);border:1px solid #bfdbfe;border-radius:10px}}
.cat-page-bar-lbl{{font-size:12.6px;font-weight:700;color:#1e3a8a}}
.cat-page-links{{display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
.cat-overview-cta{{display:inline-flex;align-items:center;gap:5px;padding:5px 12px;border-radius:7px;background:#1d4ed8;color:#fff;font-size:12.4px;font-weight:700;text-decoration:none;white-space:nowrap;border:1px solid #1d4ed8}}
.cat-overview-cta:hover{{background:#1e40af;border-color:#1e40af;color:#fff}}
.cat-overview-cta.secondary{{background:#eff6ff;color:#1d4ed8;border-color:#bfdbfe}}
.cat-overview-cta.secondary:hover{{background:#dbeafe;border-color:#93c5fd;color:#1e40af}}
.family-card-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:12px 0 6px}}
.family-card{{background:var(--card);border:1px solid #cbd5e1;border-top:4px solid #1d4ed8;border-radius:12px;padding:18px 20px;box-shadow:0 3px 12px rgba(15,23,42,.05);display:flex;flex-direction:column;gap:11px;justify-content:space-between}}
.family-card-head{{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;flex-wrap:wrap}}
.family-card-title{{font-size:17px;font-weight:800;color:var(--ink);line-height:1.3}}
.family-card-title a{{color:var(--ink);text-decoration:none}}
.family-card-title a:hover{{color:#1d4ed8;text-decoration:underline}}
.family-card-desc{{font-size:12.8px;color:var(--ink2);line-height:1.58}}
.family-card-metrics{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}}
.fcm-item{{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:8px 9px}}
.fcm-v{{font-size:15px;font-weight:800;color:var(--ink);font-variant-numeric:tabular-nums}}
.fcm-k{{font-size:11px;color:var(--ink3);margin-top:2px}}
.family-card-spec{{display:flex;flex-direction:column;gap:6px;background:#fafbfd;border:1px solid #e2e8f0;border-radius:8px;padding:10px 12px;font-size:12.3px;line-height:1.5}}
.fcs-row{{color:var(--ink2)}}
.fcs-row b{{color:var(--ink)}}
.fcs-row.fcs-risk{{color:#9f1239}}
.fcs-row.fcs-risk b{{color:#be123c}}
.family-card-foot{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding-top:6px;border-top:1px solid #eef2f7}}
.fam-cta-primary{{display:inline-flex;align-items:center;gap:6px;padding:7px 14px;border-radius:8px;background:#1d4ed8;color:#fff;font-size:12.8px;font-weight:700;text-decoration:none;white-space:nowrap}}
.fam-cta-primary:hover{{background:#1e40af;color:#fff}}
.variant-diff-list{{font-size:12.2px;line-height:1.52;color:var(--ink2);min-width:220px}}
.variant-diff-tag{{font-weight:700;color:#1e40af}}
.variant-con-tag{{font-weight:700;color:#b91c1c}}
.family-principles{{background:#f8fafc;border-left:3px solid #1d4ed8;border-radius:0 8px 8px 0;padding:11px 15px;margin-bottom:12px;font-size:13.2px;color:var(--ink2);line-height:1.65}}
.row-retired{{opacity:.78;background:#fafafa}}
footer{{text-align:center;font-size:12px;color:var(--ink3);padding:20px 14px 0;border-top:1px solid var(--line);margin-top:18px;line-height:1.8}}
@media(max-width:960px){{.profit-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}.diag-grid,.attr-grid-2,.spec-grid,.family-card-grid{{grid-template-columns:1fr}}}}
@media(max-width:640px){{.wrap{{padding:14px 10px 0}}header.hero{{padding:20px 16px}}section{{padding:16px 12px}}.profit-grid{{grid-template-columns:1fr}}.family-card-metrics{{grid-template-columns:repeat(2,minmax(0,1fr))}}.sr-item{{border-right:none;border-bottom:1px solid #eef2f7}}.sr-item:last-child{{border-bottom:none}}.toolbar input[type="search"]{{min-width:0;width:100%}}.count-pill{{margin-left:0}}}}
@media print{{body{{background:#fff;padding:0}}.wrap{{max-width:none;padding:0}}header.hero{{box-shadow:none;print-color-adjust:exact;-webkit-print-color-adjust:exact}}.toolbar,.jump-bar,.cat-tabs{{display:none!important}}.table-wrap{{overflow:visible}}thead{{display:table-header-group}}tr{{break-inside:avoid}}pre{{max-height:none;overflow:visible}}[hidden]{{display:revert!important}}}}
""".strip()

_BT_REPORT_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  const toggleAllBtn = document.getElementById('btn-toggle-all-audit');
  const drawers = Array.from(document.querySelectorAll('details.audit-drawer'));
  const syncToggleLabel = () => {
    if (!toggleAllBtn) return;
    const allOpen = drawers.length > 0 && drawers.every((d) => d.open);
    toggleAllBtn.dataset.expanded = allOpen ? 'true' : 'false';
    toggleAllBtn.textContent = allOpen ? '仅看收益与风控' : '展开全部审计细节';
  };
  if (toggleAllBtn && drawers.length) {
    toggleAllBtn.addEventListener('click', () => {
      const nextOpen = toggleAllBtn.dataset.expanded !== 'true';
      for (const d of drawers) d.open = nextOpen;
      syncToggleLabel();
    });
    for (const d of drawers) d.addEventListener('toggle', syncToggleLabel);
    syncToggleLabel();
  }
  for (const input of document.querySelectorAll('[data-filter]')) {
    const targetId = input.dataset.filter;
    const root = document.getElementById(targetId);
    if (!root) continue;
    const rows = Array.from(root.querySelectorAll('[data-search]'), (el) => ({
      el,
      text: (el.dataset.search || '').toLocaleLowerCase(),
      state: el.dataset.state || '',
    }));
    const stateSel = document.querySelector('[data-state-filter="' + targetId + '"]');
    const resetBtn = document.querySelector('[data-reset-filter="' + targetId + '"]');
    const counter = document.querySelector('[data-count="' + targetId + '"]');
    const apply = () => {
      const q = input.value.trim().toLocaleLowerCase();
      const st = stateSel ? stateSel.value : '';
      let shown = 0;
      for (const item of rows) {
        const vis = (q === '' || item.text.includes(q)) && (st === '' || item.state === st);
        item.el.hidden = !vis;
        if (vis) shown += 1;
      }
      if (counter) counter.textContent = '显示 ' + shown + ' / ' + rows.length + ' 条';
    };
    input.addEventListener('input', apply);
    if (stateSel) stateSel.addEventListener('change', apply);
    if (resetBtn) {
      resetBtn.addEventListener('click', () => { input.value = ''; if (stateSel) stateSel.value = ''; apply(); });
    }
    apply();
  }

  const openAndScroll = (hashId) => {
    if (!hashId) return;
    const target = document.getElementById(hashId);
    if (!target) return;
    if (target.tagName === 'DETAILS') target.open = true;
    let cur = target.parentElement;
    while (cur) {
      if (cur.tagName === 'DETAILS') cur.open = true;
      cur = cur.parentElement;
    }
    syncToggleLabel();
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  for (const a of document.querySelectorAll('a[href^="#"]')) {
    a.addEventListener('click', (ev) => {
      const href = a.getAttribute('href') || '';
      const id = href.slice(1);
      if (!id) return;
      const target = document.getElementById(id);
      if (!target) return;
      ev.preventDefault();
      openAndScroll(id);
      if (history.replaceState) history.replaceState(null, '', '#' + id);
    });
  }
  if (window.location.hash && window.location.hash.length > 1) {
    openAndScroll(decodeURIComponent(window.location.hash.slice(1)));
  }
})();
""".strip()


def _render_monthly_return_heatmap(
    monthly_breakdown: Sequence[Mapping[str, Any]],
    yearly_breakdown: Sequence[Mapping[str, Any]],
) -> str:
    if not monthly_breakdown:
        return '<div class="empty">无逐月净值数据，跳过月度收益热力矩阵。</div>'
    by_ym: dict[tuple[str, int], float] = {}
    years_set: set[str] = set()
    for row in monthly_breakdown:
        yr = str(row.get("year") or "")
        mo = _opt_int(row.get("month"))
        ret = _opt_float(row.get("ret_pct"))
        if yr and mo and 1 <= mo <= 12 and ret is not None:
            years_set.add(yr)
            by_ym[(yr, mo)] = ret
    if not years_set:
        return '<div class="empty">无有效逐月收益记录。</div>'
    yr_map = {str(r.get("year") or ""): _opt_float(r.get("ret_pct")) for r in yearly_breakdown}
    head = "".join(f"<th>{m}月</th>" for m in range(1, 13))
    rows_html: list[str] = []
    for yr in sorted(years_set):
        cells: list[str] = [f"<td>{_esc(yr)}</td>"]
        for m in range(1, 13):
            v = by_ym.get((yr, m))
            if v is None:
                cells.append('<td class="hm-empty">—</td>')
            else:
                cells.append(f'<td style="{_heatmap_cell_style(v)}">{v:+.2f}%</td>')
        y_ret = yr_map.get(yr)
        if y_ret is not None:
            cells.append(f'<td style="{_heatmap_cell_style(y_ret)}"><b>{y_ret:+.2f}%</b></td>')
        else:
            cells.append('<td class="hm-empty">—</td>')
        rows_html.append(f"<tr>{''.join(cells)}</tr>")
    return (
        '<h3>3.2 年度 × 月度收益热力矩阵（红涨绿跌）</h3>'
        '<div class="table-wrap"><table class="hm-tbl">'
        f"<thead><tr><th>年份</th>{head}<th>全年</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def _fmt_dd_recovery_phrase(
    mdd_pct: float | None,
    recovery_days: int | None,
    underwater_days: int | None,
    *,
    recovery_date: str | None = None,
    is_backtest: bool = True,
) -> str:
    """统一格式化最大回撤修复周期与最长水下天数描述（缺数绝不填零）。"""
    parts: list[str] = []
    if mdd_pct is not None and mdd_pct <= 1e-9:
        parts.append("无回撤")
    elif recovery_days is not None:
        if recovery_date and recovery_days > 0:
            parts.append(f"修复 {recovery_days} 交易日（{recovery_date}）")
        else:
            parts.append(f"修复 {recovery_days} 交易日")
    elif is_backtest and mdd_pct is not None and mdd_pct > 1e-9:
        parts.append("截至期末未修复")
    if underwater_days is not None:
        parts.append(f"最长水下 {underwater_days} 日")
    return " · ".join(parts) if parts else "—"


def _render_param_table_rows(
    items: Sequence[tuple[str, Any]],
    custom_labels: Mapping[str, tuple[str, str]] | None,
) -> str:
    rows: list[str] = []
    for k, v in items:
        zh_lbl, fmt_val = _format_bt_param_row(k, v, custom_labels)
        if zh_lbl and zh_lbl != k:
            key_cell = f'<b>{_esc(zh_lbl)}</b> <code class="small">{_esc(k)}</code>'
        else:
            key_cell = f'<code>{_esc(k)}</code>'
        rows.append(f'<tr><td>{key_cell}</td><td class="num">{_esc(fmt_val)}</td></tr>')
    return "".join(rows)


def _render_diagnosis_card(view: BacktestReportView) -> str:
    """渲染位于顶部 KPI 与第 1 节之间的「一页看懂：策略机制、核心优点与真实硬伤」自动诊断卡。"""
    logic_html = (
        f'<div class="diag-logic"><b>策略核心逻辑：</b>{_esc(view.strategy_meta_desc)}</div>'
        if view.strategy_meta_desc
        else ""
    )
    pros = view.auto_diagnosis.get("pros") or ()
    cons = view.auto_diagnosis.get("cons") or ()

    if pros:
        pro_items = "".join(
            f'<li class="diag-item sev-pro"><span class="badge b-pass">优点</span> '
            f'<span class="diag-item-t">{_esc(item["title"])}</span>{_esc(item["detail"])}</li>'
            for item in pros
        )
        pros_body = f'<ul class="diag-list">{pro_items}</ul>'
    else:
        pros_body = '<div class="empty" style="margin:0">当前样本区间或指标未触发显著亮点阈值（如双阶段正超额、高 IR 或低回撤控仓）。</div>'

    if cons:
        con_rows: list[str] = []
        for item in cons:
            sev = item.get("severity", "warn")
            is_danger = sev == "danger"
            badge = '<span class="badge b-no">高危硬伤</span>' if is_danger else '<span class="badge b-gold">风险提醒</span>'
            cls = "sev-danger" if is_danger else "sev-warn"
            con_rows.append(
                f'<li class="diag-item {cls}">{badge} '
                f'<span class="diag-item-t">{_esc(item["title"])}</span>{_esc(item["detail"])}</li>'
            )
        cons_body = f'<ul class="diag-list">{"".join(con_rows)}</ul>'
    else:
        cons_body = '<div class="empty" style="margin:0">当前规则阈值下未触发硬伤红黄灯预警（仍须结合样本长度与前向模拟审慎评估）。</div>'

    manual_html = ""
    mn = view.manual_notes
    if mn:
        m_rows: list[str] = []
        for field_key, lbl, badge_cls in (
            ("regime_fit", "适配环境", "b-watch"),
            ("pros", "人工标注亮点", "b-pass"),
            ("cons", "人工提示风险", "b-no"),
            ("research_note", "投研备注", "b-muted"),
        ):
            vals = mn.get(field_key) or ()
            if vals:
                joined = "；".join(vals)
                m_rows.append(
                    f'<div class="diag-manual-row"><span class="badge {badge_cls}">{lbl}</span> {_esc(joined)}</div>'
                )
        if m_rows:
            manual_html = (
                '<div class="diag-manual">'
                '<div class="diag-manual-title">人工投研备注（来自策略 META / config.toml [strategy_families]）</div>'
                f'{"".join(m_rows)}'
                '</div>'
            )

    return (
        '<div class="diag-card" id="sec-diagnosis">'
        '<div class="diag-head">'
        '<h2>一页看懂：策略机制、核心优点与真实硬伤</h2>'
        f'<span class="badge b-pub">规则化客观体检 · {len(pros)} 项优点 / {len(cons)} 项硬伤提醒</span>'
        '</div>'
        f'{logic_html}'
        '<div class="diag-grid">'
        '<div class="diag-col pros">'
        f'<div class="diag-col-title">核心优点（严格基于真实回测指标触发）</div>{pros_body}'
        '</div>'
        '<div class="diag-col cons">'
        f'<div class="diag-col-title">真实硬伤与风险提醒（红/琥珀灯直报，不报喜不报忧）</div>{cons_body}'
        '</div>'
        '</div>'
        f'{manual_html}'
        '</div>'
    )


def _render_wave_chips(
    industries: Sequence[Mapping[str, Any]],
    stocks: Sequence[Mapping[str, Any]],
    *,
    has_industry_map: bool,
    used_overlap_fallback: bool,
    direction_label: str,
) -> str:
    parts: list[str] = []
    if industries:
        ind_html = "".join(
            f'<span class="chip-ind">{_esc(r["industry"])} {r["share_pct"]:.1f}%</span>'
            for r in industries
        )
        parts.append(f'<div class="wave-chips"><span class="small muted">行业：</span>{ind_html}</div>')
    elif not has_industry_map:
        parts.append('<div class="sub-note">行业：缺少本地申万行业辅助表</div>')

    if stocks:
        stk_chips: list[str] = []
        for s in stocks:
            nm = f' {s["name"]}' if s.get("name") else ""
            stk_chips.append(
                f'<span class="chip-stk"><code>{_esc(s["symbol"])}</code>{_esc(nm)} {s["share_pct"]:.1f}%</span>'
            )
        parts.append(f'<div class="wave-chips"><span class="small muted">个股：</span>{"".join(stk_chips)}</div>')
    else:
        parts.append(f'<div class="sub-note">本波段无匹配已平仓{direction_label}成交记录</div>')

    if used_overlap_fallback and stocks:
        parts.append('<div class="sub-note">（区间内无直接平仓，按跨段持仓重叠天数比例分摊估算）</div>')
    return "".join(parts)


def _render_waves_and_classic_windows(view: BacktestReportView) -> str:
    """渲染第 2 节下方的「为什么这么走」：Top 3 回撤段拆解、Top 3 主升浪拆解与 A 股经典历史环境关口体检。"""
    bench_lbl = view.attribution_bench_name or (
        str(view.primary_benchmark.get("name") or view.primary_benchmark.get("board_code") or "主基准")
        if view.primary_benchmark
        else "主基准"
    )
    parts: list[str] = ['<div id="sec-waves"></div>']

    # 2.2 历史最狠 Top 3 回撤段拆解表
    parts.append(
        f'<h3>2.2 为什么回撤：历史最狠 Top 3 回撤段归因拆解（对照基准：{_esc(bench_lbl)}）</h3>'
    )
    if view.drawdown_waves:
        dd_rows: list[str] = []
        for w in view.drawdown_waves:
            rec_d = w.get("recovery_days")
            rec_dt = w.get("recovery_date")
            if rec_d is not None and rec_dt:
                rec_html = f'修复 {rec_d} 日<div class="sub-note">{_esc(rec_dt)} 站上前高</div>'
            elif rec_d is not None:
                rec_html = f'修复 {rec_d} 日'
            else:
                rec_html = '<span class="down">截至期末未修复</span>'
            b_ret = w.get("bench_ret_pct")
            ex_ret = w.get("excess_ret_pct")
            bench_cell = (
                f'{_fmt_pct_span(b_ret)}<div class="sub-note">超额 {_fmt_pct_span(ex_ret)}</div>'
                if b_ret is not None
                else '<span class="muted">—</span>'
            )
            chips = _render_wave_chips(
                w.get("top_industries") or (),
                w.get("top_stocks") or (),
                has_industry_map=bool(w.get("has_industry_map")),
                used_overlap_fallback=bool(w.get("used_overlap_fallback")),
                direction_label="亏损",
            )
            dd_rows.append(
                f'<tr><td class="num"><b>#{w["rank"]}</b></td>'
                f'<td class="small"><b>{_esc(w["start_date"])} ~ {_esc(w["end_date"])}</b>'
                f'<div class="sub-note">下跌 {w["trading_days"]} 交易日</div></td>'
                f'<td class="num"><span class="down">-{w["depth_pct"]:.2f}%</span></td>'
                f'<td class="small">{rec_html}</td>'
                f'<td class="num">{bench_cell}</td>'
                f'<td><span class="badge {_esc(w["tag_badge_cls"])}">{_esc(w["tag_label"])}</span></td>'
                f'<td>{chips}</td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="num">序</th><th>回撤区间</th><th class="num">回撤深度</th>'
            '<th>修复周期</th><th class="num">同期基准 / 超额</th><th>定性归因</th>'
            '<th>拖累来源（占本段已实现亏损比 · 脱敏）</th>'
            f'</tr></thead><tbody>{"".join(dd_rows)}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">净值序列未检出显著回撤波段。</div>')

    # 2.3 历史最猛 Top 3 主升浪拆解表
    parts.append(
        f'<h3>2.3 为什么上涨：历史最猛 Top 3 主升浪归因拆解（对照基准：{_esc(bench_lbl)}）</h3>'
    )
    if view.rally_waves:
        up_rows: list[str] = []
        for w in view.rally_waves:
            b_ret = w.get("bench_ret_pct")
            ex_ret = w.get("excess_ret_pct")
            chips = _render_wave_chips(
                w.get("top_industries") or (),
                w.get("top_stocks") or (),
                has_industry_map=bool(w.get("has_industry_map")),
                used_overlap_fallback=bool(w.get("used_overlap_fallback")),
                direction_label="盈利",
            )
            up_rows.append(
                f'<tr><td class="num"><b>#{w["rank"]}</b></td>'
                f'<td class="small"><b>{_esc(w["start_date"])} ~ {_esc(w["end_date"])}</b>'
                f'<div class="sub-note">拉升 {w["trading_days"]} 交易日</div></td>'
                f'<td class="num"><b>{_fmt_pct_span(w["gain_pct"])}</b></td>'
                f'<td class="num">{_fmt_pct_span(b_ret)}</td>'
                f'<td class="num"><b>{_fmt_pct_span(ex_ret)}</b></td>'
                f'<td>{chips}</td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="num">序</th><th>主升浪区间</th><th class="num">策略涨幅</th>'
            '<th class="num">同期基准</th><th class="num">区间超额</th>'
            '<th>核心盈利来源（占本段已实现正盈利比 · 脱敏）</th>'
            f'</tr></thead><tbody>{"".join(up_rows)}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">净值序列未检出显著主升浪波段。</div>')

    # 2.4 A 股经典历史环境关口体检表
    parts.append('<div id="sec-classic-windows"></div>')
    parts.append(
        f'<h3>2.4 A 股经典历史环境关口体检（自动按回测区间过滤 · 基准：{_esc(bench_lbl)}）</h3>'
    )
    if view.classic_windows:
        cw_rows: list[str] = []
        for cw in view.classic_windows:
            cov_badge = ' <span class="badge b-muted">部分覆盖</span>' if cw.get("partial_coverage") else ""
            cw_rows.append(
                f'<tr><td><b>{_esc(cw["name"])}</b> <span class="badge b-pub">{_esc(cw["tag"])}</span>{cov_badge}</td>'
                f'<td class="small">{_esc(cw["actual_start"])} ~ {_esc(cw["actual_end"])}'
                f'<div class="sub-note">{cw["trading_days"]} 交易日</div></td>'
                f'<td class="num"><b>{_fmt_pct_span(cw["strategy_ret_pct"])}</b></td>'
                f'<td class="num">{_esc(_fmt_drawdown_pct(cw["max_dd_pct"]))}</td>'
                f'<td class="num">{_fmt_pct_span(cw.get("bench_ret_pct"))}</td>'
                f'<td class="num"><b>{_fmt_pct_span(cw.get("excess_ret_pct"))}</b></td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table><thead><tr>'
            '<th>历史环境关口</th><th>实际覆盖区间</th><th class="num">策略涨跌</th>'
            '<th class="num">区间最大回撤</th><th class="num">同期主基准</th><th class="num">区间相对超额</th>'
            f'</tr></thead><tbody>{"".join(cw_rows)}</tbody></table></div>'
        )
    else:
        parts.append(
            f'<div class="empty">当前回测区间（{_esc(view.start_date)} ~ {_esc(view.end_date)}）未覆盖内置 A 股经典历史关口（2015 股灾 / 2017 蓝筹 / 2018 单边熊 / 2020 结构牛 / 2022 加息熊 / 2024.01 踩踏 / 2025 成长浪，需覆盖 ≥70%）。</div>'
        )
    return "".join(parts)


def _render_profit_sources_section(view: BacktestReportView) -> str:
    """渲染第 3 节下方的「钱从哪赚来」：牛/熊/震荡三态拆解、申万一级行业盈亏贡献榜与个股集中度体检。"""
    parts: list[str] = ['<div id="sec-attribution"></div>']

    # 3.3 牛 / 熊 / 震荡市场三态拆解表
    mr = view.market_regime
    if mr and mr.get("regimes"):
        b_name = mr.get("benchmark_name") or mr.get("benchmark_code") or "主基准"
        b_code = mr.get("benchmark_code") or ""
        parts.append(
            f'<h3>3.3 牛 / 熊 / 震荡市场三态收益拆解（基准：{_esc(b_name)} <code>{_esc(b_code)}</code> · 共 {mr["total_quarters"]} 个季度）</h3>'
        )
        rg_rows: list[str] = []
        for rg in mr["regimes"]:
            if (rg.get("quarters_count") or 0) == 0:
                rg_rows.append(
                    f'<tr><td><span class="badge {_esc(rg["badge_cls"])}">{_esc(rg["label"])}</span></td>'
                    '<td class="num muted">0 季（0.0%）</td>'
                    '<td colspan="5" class="muted small">回测区间内未出现该类季度市场环境</td></tr>'
                )
            else:
                rg_rows.append(
                    f'<tr><td><span class="badge {_esc(rg["badge_cls"])}">{_esc(rg["label"])}</span></td>'
                    f'<td class="num"><b>{rg["quarters_count"]} 季</b>'
                    f'<div class="sub-note">占 {rg["time_share_pct"]:.1f}%（{rg["trading_days"]} 日）</div></td>'
                    f'<td class="num"><b>{_fmt_pct_span(rg["cum_ret_pct"])}</b>'
                    f'<div class="sub-note">季均 {_fmt_pct_span(rg["avg_quarter_ret_pct"])}</div></td>'
                    f'<td class="num">{_fmt_pct_span(rg.get("ann_ret_pct"))}</td>'
                    f'<td class="num">{_fmt_pct_span(rg["bench_cum_ret_pct"])}</td>'
                    f'<td class="num"><b>{_fmt_pct_span(rg["cum_excess_pct"])}</b>'
                    f'<div class="sub-note">季均 {_fmt_pct_span(rg["avg_quarter_excess_pct"])}</div></td>'
                    f'<td class="num">{_esc(_fmt_num(rg["win_rate_pct"], 1, suffix="%"))}'
                    f'<div class="sub-note">跑赢基准 {_esc(_fmt_num(rg["excess_win_rate_pct"], 1, suffix="%"))}</div></td></tr>'
                )
        parts.append(
            '<div class="table-wrap"><table><thead><tr>'
            '<th>市场状态（按基准自然季涨跌）</th><th class="num">季度数 / 区间占比</th>'
            '<th class="num">策略累计 / 季均</th><th class="num">策略年化</th>'
            '<th class="num">同期基准累计</th><th class="num">累计 / 季均超额</th>'
            '<th class="num">季度胜率 / 超额胜率</th>'
            f'</tr></thead><tbody>{"".join(rg_rows)}</tbody></table></div>'
        )
    else:
        parts.append(
            '<h3>3.3 牛 / 熊 / 震荡市场三态收益拆解</h3>'
            '<div class="empty">本地缺少宽基基准日线（board_index_bars）或回测跨度不足 1 个季度，无法划分牛/熊/震荡三态（绝不填零）。</div>'
        )

    # 3.4 申万一级行业盈亏贡献榜（Top 5 盈利 + Bottom 5 拖累）
    ind_attr = view.industry_attribution
    parts.append('<h3>3.4 申万一级行业盈亏贡献榜（全周期已实现平仓 · 零绝对金额脱敏）</h3>')
    if ind_attr and ind_attr.get("has_industry_map") and (ind_attr.get("closed_sell_count") or 0) > 0:
        basis_lbl = str(ind_attr.get("share_basis_label") or "占总已实现净盈利")
        t3_share = ind_attr.get("top3_pos_share_pct")
        summary_line = (
            f'全周期覆盖 <b>{ind_attr["covered_industries"]}</b> 个申万一级行业（其中 <b>{ind_attr["profitable_industries"]}</b> 个净盈利，累计平仓 {ind_attr["closed_sell_count"]} 笔）'
            + (f'；前 3 大盈利行业合计占全部正盈利行业的 <b>{t3_share:.1f}%</b>。' if t3_share is not None else '。')
        )
        parts.append(f'<p class="lead">{summary_line}</p>')

        def _render_ind_subtable(rows: Sequence[Mapping[str, Any]], empty_msg: str) -> str:
            if not rows:
                return f'<div class="empty" style="margin:0">{_esc(empty_msg)}</div>'
            tr_html = "".join(
                f'<tr><td><b>{_esc(r["industry"])}</b>'
                f'<div class="sub-note">{r["symbol_count"]} 只标的</div></td>'
                f'<td class="num"><b>{_fmt_pct_span(r["share_pct"], 1)}</b></td>'
                f'<td class="num">{r["sell_count"]}</td>'
                f'<td class="num">{_esc(_fmt_num(r.get("win_rate_pct"), 1, suffix="%"))}</td></tr>'
                for r in rows
            )
            return (
                '<div class="table-wrap" style="margin:0"><table><thead><tr>'
                f'<th>申万一级行业</th><th class="num">{_esc(basis_lbl)}</th>'
                '<th class="num">平仓次</th><th class="num">行业胜率</th>'
                f'</tr></thead><tbody>{tr_html}</tbody></table></div>'
            )

        top_tbl = _render_ind_subtable(ind_attr.get("top_profit") or (), "无净盈利行业记录。")
        bot_tbl = _render_ind_subtable(ind_attr.get("bottom_drag") or (), "无净亏损拖累行业记录。")
        parts.append(
            '<div class="attr-grid-2">'
            f'<div class="attr-box"><h4>Top 5 盈利贡献行业</h4>{top_tbl}</div>'
            f'<div class="attr-box"><h4>Bottom 5 亏损拖累行业</h4>{bot_tbl}</div>'
            '</div>'
        )
    elif ind_attr and not ind_attr.get("has_industry_map"):
        parts.append('<div class="empty">本地未加载到申万一级行业辅助表（aux/sw_industry.parquet），已优雅降级跳过行业贡献归因。</div>')
    else:
        parts.append('<div class="empty">本次回测无已实现平仓卖出记录，跳过行业盈亏贡献榜。</div>')

    # 3.5 个股盈利集中度体检（防妖股幸存偏差）
    conc = view.stock_concentration
    parts.append('<h3>3.5 个股盈利集中度体检（防妖股幸存偏差 · 全周期已实现平仓）</h3>')
    if conc and (conc.get("closed_sell_count") or 0) > 0:
        lvl = str(conc.get("alert_level") or "na")
        parts.append(f'<div class="conc-banner {_esc(lvl)}">{_esc(conc.get("alert_text") or "")}</div>')
        ex5_val = conc.get("ex_top5_net_ratio_pct")
        ex5_disp = f"{ex5_val:.1f}%" if ex5_val is not None else "总净盈亏为负"
        parts.append(
            '<div class="env-grid">'
            f'<div class="env gold"><div class="v">{_esc(_fmt_num(conc.get("top5_pos_share_pct"), 1, suffix="%"))}</div>'
            f'<div class="k">Top 5 盈利股占全部正盈利比例（正盈利标的 {conc["winners_count"]} / 总交易 {conc["total_symbols"]} 只）</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_num(conc.get("top10_pos_share_pct"), 1, suffix="%"))}</div>'
            '<div class="k">Top 10 盈利股占全部正盈利比例</div></div>'
            f'<div class="env"><div class="v">{_esc(ex5_disp)}</div>'
            '<div class="k">剔除前 5 大最赚钱个股后剩余净盈亏占总净盈亏比</div></div>'
            '</div>'
        )
        top5_stks = conc.get("top5_stocks") or ()
        if top5_stks:
            s_rows = "".join(
                f'<tr><td><code>{_esc(s["symbol"])}</code>'
                + (f' <b>{_esc(s["name"])}</b>' if s.get("name") else '')
                + '</td>'
                f'<td>{_esc(s.get("industry") or "—")}</td>'
                f'<td class="num"><b>{_esc(_fmt_num(s.get("pos_share_pct"), 1, suffix="%"))}</b></td>'
                f'<td class="num">{s["sell_count"]}</td>'
                f'<td class="num">{_esc(_fmt_num(s.get("win_rate_pct"), 1, suffix="%"))}</td></tr>'
                for s in top5_stks
            )
            parts.append(
                '<div class="table-wrap"><table><thead><tr>'
                '<th>Top 5 盈利贡献标的</th><th>所属申万行业</th>'
                '<th class="num">占全部正盈利比</th><th class="num">平仓次数</th><th class="num">个股胜率</th>'
                f'</tr></thead><tbody>{s_rows}</tbody></table></div>'
            )
    else:
        parts.append('<div class="empty">本次回测无已实现平仓记录，跳过个股盈利集中度体检。</div>')

    return "".join(parts)


def _render_category_analysis_section(view: BacktestReportView) -> tuple[str, str]:
    """渲染固定第 5 节的品类专属剖析模块（因子中文名 + 参数中文说明），返回 (标题副标, 正文 HTML)。"""
    slot = view.category_slot_kind
    if slot == "multifactor":
        parts: list[str] = [
            '<p class="lead">聚焦多因子选股的核心因子构成、打分/封顶/调仓参数，并提供底层单因子体检与多因子消融研究总索引直达入口。</p>'
        ]
        if view.factor_display_items:
            badges_list: list[str] = []
            for fid, zh_name in view.factor_display_items:
                if zh_name:
                    badges_list.append(
                        f'<span class="badge b-cat">{_esc(zh_name)} <code>{_esc(fid)}</code></span>'
                    )
                else:
                    badges_list.append(f'<span class="badge b-cat"><code>{_esc(fid)}</code></span>')
            parts.append(
                f'<h3>5.1 策略声明依赖因子（共 {len(view.factor_display_items)} 个）</h3>'
                f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin:6px 0 12px">{"".join(badges_list)}</div>'
            )
        mf_keys = (
            "top_n",
            "buffer_size",
            "buffer_rank",
            "max_per_industry",
            "max_industry_weight",
            "rebalance_every_n_days",
            "scoring_method",
            "cap_quantile",
            "min_market_cap_yi",
            "factor_weights",
            "weights",
            "factors",
        )
        picked_params = [(k, view.params[k]) for k in mf_keys if k in view.params]
        if not picked_params:
            picked_params = sorted(view.params.items())[:10]
        if picked_params:
            p_rows = _render_param_table_rows(picked_params, view.param_labels)
            parts.append(
                '<h3>5.2 选股打分、封顶与缓冲调仓参数</h3>'
                '<div class="table-wrap"><table><thead><tr><th>核心参数（中文说明 / 参数键）</th><th class="num">设定值</th></tr></thead>'
                f'<tbody>{p_rows}</tbody></table></div>'
            )
        else:
            parts.append('<div class="empty">当前回测未记录额外多因子选股参数（完整参数见第 6 节审计抽屉）。</div>')

        if view.multifactor_links:
            cards_html: list[str] = []
            for card in view.multifactor_links:
                href = card.get("href")
                action = (
                    f'<a class="report-link" href="{_esc(href)}">{_esc(card.get("status_note") or "查看 →")}</a>'
                    if href
                    else f'<span class="badge b-muted">{_esc(card.get("status_note") or "尚未生成")}</span>'
                )
                cards_html.append(
                    '<div class="subpage-card">'
                    f'<div class="subpage-card-title">{_esc(card.get("title") or "")} '
                    f'<span class="badge b-pub">{_esc(card.get("badge") or "附属研究")}</span></div>'
                    f'<div class="subpage-card-desc">{_esc(card.get("description") or "")}</div>'
                    f'<div class="subpage-card-foot"><span></span>{action}</div>'
                    '</div>'
                )
            parts.append(
                '<h3>5.3 底层因子与合成研究快捷入口</h3>'
                f'<div class="subpage-grid">{"".join(cards_html)}</div>'
            )
        return "多因子选股专属剖析", "".join(parts)

    if slot == "timing_rotation":
        parts = [
            '<p class="lead">聚焦择时开关参数与历史仓位档位分布，核查策略在趋势切换期间的仓位暴露与防守纪律。</p>'
        ]
        pd = view.position_distribution
        if pd is not None and pd.get("has_exposure_ratio"):
            parts.append(
                '<h3>5.1 历史仓位档位分布（基于逐日净值快照统计）</h3>'
                '<div class="env-grid">'
                f'<div class="env gold"><div class="v">{pd["high_pct"]:.1f}%</div>'
                f'<div class="k">满仓 / 高仓位天数占比（≥70% 仓位，共 {pd["high_days"]} 日）</div></div>'
                f'<div class="env"><div class="v">{pd["mid_low_pct"]:.1f}%</div>'
                f'<div class="k">保底 / 控仓天数占比（1%–70% 仓位，共 {pd["mid_low_days"]} 日）</div></div>'
                f'<div class="env"><div class="v">{pd["cash_pct"]:.1f}%</div>'
                f'<div class="k">空仓 / 现金防守天数占比（&lt;1% 仓位，共 {pd["cash_days"]} 日）</div></div>'
                f'<div class="env"><div class="v">{pd["avg_exposure_pct"]:.1f}%</div>'
                f'<div class="k">日均股票仓位（日均持仓 {_esc(_fmt_num(pd.get("avg_positions"), 1, suffix=" 只"))}）</div></div>'
                '</div>'
            )
        elif pd is not None:
            parts.append(
                '<h3>5.1 持仓活跃度分布（旧档未记录逐日市值，按持仓只数统计）</h3>'
                '<div class="env-grid">'
                f'<div class="env gold"><div class="v">{_esc(_fmt_num(pd.get("active_pct"), 1, suffix="%"))}</div>'
                f'<div class="k">有持仓天数占比（共 {pd.get("active_days") or 0} 日）</div></div>'
                f'<div class="env"><div class="v">{_esc(_fmt_num(pd.get("cash_pct"), 1, suffix="%"))}</div>'
                f'<div class="k">空仓天数占比（共 {pd.get("cash_days") or 0} 日）</div></div>'
                f'<div class="env"><div class="v">{_esc(_fmt_num(pd.get("avg_positions"), 1, suffix=" 只"))}</div>'
                '<div class="k">日均持仓只数（日均仓位占比未采集）</div></div>'
                '</div>'
            )
        else:
            parts.append('<div class="empty">当前回测缺少逐日净值仓位快照，无法统计仓位档位分布。</div>')

        timing_hints = (
            "timing",
            "index",
            "bench",
            "ma",
            "band",
            "hysteresis",
            "buffer",
            "floor",
            "min_pos",
            "base_weight",
            "position",
            "exposure",
            "weight",
            "rebalance",
            "top_n",
            "max_positions",
            "regime",
        )
        t_params = [
            (k, v)
            for k, v in sorted(view.params.items())
            if any(h in k.lower() for h in timing_hints)
        ]
        if not t_params:
            t_params = sorted(view.params.items())[:10]
        if t_params:
            t_rows = _render_param_table_rows(t_params, view.param_labels)
            parts.append(
                '<h3>5.2 择时开关与仓位控制参数</h3>'
                '<div class="table-wrap"><table><thead><tr><th>择时 / 仓位参数（中文说明 / 参数键）</th><th class="num">设定值</th></tr></thead>'
                f'<tbody>{t_rows}</tbody></table></div>'
            )
        else:
            parts.append('<div class="empty">本次回测未记录择时开关参数。</div>')
        return "择时与轮动专属剖析", "".join(parts)

    if slot == "mainline_short":
        sp = view.short_term_profile or {}
        parts = [
            '<p class="lead">聚焦主线与短线策略的持仓周期、交易频率特征及买单/卖单风控拦截（涨跌停、限价、T+1 等）占比拆解。</p>'
            '<h3>5.1 持仓周期与交易频率特征</h3>'
            '<div class="env-grid">'
            f'<div class="env gold"><div class="v">{_esc(_fmt_num(sp.get("avg_hold_days"), 1, suffix=" 日"))}</div>'
            f'<div class="k">平均单笔持仓周期（中位 {_esc(_fmt_num(sp.get("median_hold_days"), 1, suffix=" 日"))} · 配对 {int(sp.get("closed_roundtrips") or 0)} 笔）</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_num(sp.get("ann_filled_trades"), 1, suffix=" 笔/年"))}</div>'
            f'<div class="k">年化成交频率（平均每 {_esc(_fmt_num(sp.get("avg_days_between_trades"), 1, suffix=" 日"))} 成交 1 笔）</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_num(sp.get("buy_reject_rate_pct"), 1, suffix="%"))}</div>'
            f'<div class="k">买单拦截率（拦截 {int(sp.get("buy_rejected") or 0)} / 申报 {int(sp.get("buy_submitted") or 0)} 笔）</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_num(sp.get("sell_reject_rate_pct"), 1, suffix="%"))}</div>'
            f'<div class="k">卖单拦截率（拦截 {int(sp.get("sell_rejected") or 0)} / 申报 {int(sp.get("sell_submitted") or 0)} 笔）</div></div>'
            '</div>'
        ]
        buy_rej = sp.get("buy_reject_by_code") or {}
        sell_rej = sp.get("sell_reject_by_code") or {}
        all_codes = sorted(set(buy_rej.keys()) | set(sell_rej.keys()))
        if all_codes:
            buy_sub = int(sp.get("buy_submitted") or 0)
            sell_sub = int(sp.get("sell_submitted") or 0)
            b_rows: list[str] = []
            for code in sorted(all_codes, key=lambda c: (-(buy_rej.get(c, 0) + sell_rej.get(c, 0)), c)):
                bc = int(buy_rej.get(code, 0))
                sc = int(sell_rej.get(code, 0))
                b_pct = f"{bc / buy_sub * 100.0:.1f}%" if buy_sub > 0 else "—"
                s_pct = f"{sc / sell_sub * 100.0:.1f}%" if sell_sub > 0 else "—"
                lbl = _REJECT_CODE_LABELS.get(code, code)
                b_rows.append(
                    f'<tr><td><code>{_esc(code)}</code></td><td>{_esc(lbl)}</td>'
                    f'<td class="num"><b>{bc}</b></td><td class="num">{b_pct}</td>'
                    f'<td class="num"><b>{sc}</b></td><td class="num">{s_pct}</td></tr>'
                )
            parts.append(
                '<h3>5.2 买单 / 卖单风控拦截占比拆解</h3>'
                '<div class="table-wrap"><table><thead><tr>'
                '<th>拦截代码</th><th>中文原因</th>'
                '<th class="num">买单拦截</th><th class="num">占买单申报</th>'
                '<th class="num">卖单拦截</th><th class="num">占卖单申报</th>'
                f'</tr></thead><tbody>{"".join(b_rows)}</tbody></table></div>'
            )
        else:
            parts.append('<div class="empty">本次回测买单与卖单均未触发涨跌停、限价或 T+1 风控拦截。</div>')
        return "主线与短线专属剖析", "".join(parts)

    # 通用 / 未匹配分类：展示中文化策略依赖因子与核心参数摘要，保持 6 节骨架完整
    parts = [
        '<p class="lead">当前策略归属通用分类，此处汇总依赖因子与核心运行参数（完整参数与费率见第 6 节审计抽屉）。</p>'
    ]
    if view.factor_display_items:
        badges_list = [
            (
                f'<span class="badge b-cat">{_esc(zh_name)} <code>{_esc(fid)}</code></span>'
                if zh_name
                else f'<span class="badge b-cat"><code>{_esc(fid)}</code></span>'
            )
            for fid, zh_name in view.factor_display_items
        ]
        parts.append(
            f'<h3>5.1 策略声明依赖因子（共 {len(view.factor_display_items)} 个）</h3>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin:6px 0 12px">{"".join(badges_list)}</div>'
        )
    if view.params:
        p_rows = _render_param_table_rows(sorted(view.params.items())[:12], view.param_labels)
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>核心参数（中文说明 / 参数键）</th><th class="num">参数值</th></tr></thead>'
            f'<tbody>{p_rows}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">本次回测使用默认策略配置，未记录额外自定义参数。</div>')
    return "策略参数与特征摘要", "".join(parts)


def render_backtest_report_html(
    view: BacktestReportView,
    *,
    include_site_nav: bool = True,
    account_report_href: str | None = None,
    category_page_href: str | None = None,
    family_page_href: str | None = None,
    home_href: str | None = None,
    backtest_href: str | None = None,
    paper_href: str | None = None,
) -> str:
    """将单份策略历史回测视图渲染为统一 6 节因果诊断骨架的离线单文件脱敏 HTML 复盘报告（零外链）。"""
    title_main = view.strategy_name
    if view.family_name and view.variant_label and view.family_name != view.variant_label:
        title_main = f"{view.family_name} · {view.variant_label}"
    title = f"历史回测复盘报告 · {title_main}（{view.strategy_id}）"
    hero_cls = ""
    if view.total_return_pct is not None:
        hero_cls = " hero-pos" if view.total_return_pct >= 0 else " hero-neg"

    eff_cat_href = category_page_href or f"../categories/{category_page_filename(view.category_code)}"
    eff_fam_id = view.family_id or view.strategy_id
    eff_fam_href = family_page_href or (
        f"../families/{family_page_filename(eff_fam_id)}" if eff_fam_id else None
    )
    fam_crumb_label = view.family_name or view.strategy_name
    if fam_crumb_label == title_main:
        fam_crumb_label = f"{fam_crumb_label}（家族对比）"

    eff_home = home_href or "../../../index.html"
    eff_bt = backtest_href or "../index.html"
    crumbs: list[tuple[str, str | None]] = [
        ("总览入口", eff_home),
        ("历史回测中心", eff_bt),
        (view.category_label, eff_cat_href),
    ]
    if eff_fam_href:
        crumbs.append((fam_crumb_label, eff_fam_href))
    crumbs.append((view.variant_label or title_main, None))

    extra_links: list[tuple[str, str]] = []
    if eff_fam_href:
        extra_links.append(("← 返回所属家族对比页", eff_fam_href))
    extra_links.append((f"大分类：{view.category_label}", eff_cat_href))
    extra_links.append(("历史回测中心", eff_bt))
    if account_report_href:
        extra_links.append(("对照前向模拟报告 →", account_report_href))
    nav_html = (
        render_site_nav(
            "../../../",
            active="backtest",
            breadcrumbs=crumbs,
            extra_links=extra_links,
            home_href=home_href,
            backtest_href=backtest_href,
            paper_href=paper_href,
        )
        if include_site_nav
        else ""
    )

    alerts: list[str] = []
    if not view.has_delisted_stocks:
        alerts.append("本次回测样本池未含已退市标的，可能存在幸存者偏差，长周期收益需审慎折算。")
    alerts.extend(f"覆盖提醒：{w}" for w in view.coverage_warnings)
    if view.gaps:
        alerts.append(f"回测过程记录 {len(view.gaps)} 条数据缺口（明细见第 6 节审计抽屉）。")
    flaws_html = ""
    if alerts:
        li = "".join(f"<li>{_esc(x)}</li>" for x in alerts[:8])
        flaws_html = f'<div class="hero-flaws"><b>覆盖提醒与边界告警（共 {len(alerts)} 条）</b><ul>{li}</ul></div>'

    init_wan_s = _fmt_wan(view.initial_cash_wan)
    end_wan = _calc_end_wan(view.initial_cash_wan, view.total_return_pct)
    pb = view.primary_benchmark
    pb_tot = _opt_float(pb.get("total_return_pct")) if pb else None
    pb_ex_ann = _opt_float(pb.get("excess_annualized_return_pct")) if pb else None
    pb_ex_tot = _opt_float(pb.get("excess_return_pct")) if pb else None
    pb_ir = _opt_float(pb.get("information_ratio")) if pb else None
    pb_ex_mdd = _opt_float(pb.get("excess_max_drawdown_pct")) if pb else None
    pb_name = str(pb.get("name") or pb.get("board_code") or "基准") if pb else None

    # 顶部统一 4 张核心 KPI 卡片：① 收益率 1×/2× ② 最大回撤+修复 ③ 夏普/索提诺/卡玛 ④ 相对主基准超额+IR/换手
    slip_bps = _opt_float(view.fees.get("slippage_bps"))
    c1_sub1_parts: list[str] = [f"累计 {_fmt_pct_span(view.total_return_pct)}"]
    if end_wan is not None:
        c1_sub1_parts.append(f"<b>{_esc(init_wan_s)} → {_esc(_fmt_wan(end_wan))}</b>")
    if pb_tot is not None and pb_name:
        c1_sub1_parts.append(f"同期 {_esc(pb_name)} {_fmt_pct_span(pb_tot)}")

    if view.stress_2x_summary and _is_finite(view.stress_2x_summary.get("annualized_return_pct")):
        st_ann = _opt_float(view.stress_2x_summary.get("annualized_return_pct"))
        st_tot = _opt_float(view.stress_2x_summary.get("total_return_pct"))
        st_slip = _opt_float(view.stress_2x_summary.get("slippage_bps"))
        st_slip_txt = f"{st_slip:.0f}bp" if st_slip is not None else "2×"
        c1_sub2 = f"2×滑点({st_slip_txt})：年化 {_fmt_pct_span(st_ann)} · 累计 {_fmt_pct_span(st_tot)}"
    else:
        slip_txt = f"1×({slip_bps:.0f}bp)" if slip_bps is not None else "1×口径"
        c1_sub2 = f"{_esc(slip_txt)} · 未单独 2× 压测 · 总费用占初始资金 {_esc(_fmt_num(view.total_fees_ratio_pct, 2, suffix='%'))}"

    dd_rng = (
        f"{view.max_drawdown_start} 至 {view.max_drawdown_end}"
        if (view.max_drawdown_start and view.max_drawdown_end)
        else "起止日未采集"
    )
    dd_phrase = _fmt_dd_recovery_phrase(
        view.max_drawdown_pct,
        view.max_drawdown_recovery_days,
        view.max_underwater_days,
        recovery_date=view.max_drawdown_recovery_date,
        is_backtest=True,
    )
    c2_sub1 = f"<b>{_esc(dd_phrase)}</b>"
    c2_sub2 = f"回撤区间 {_esc(dd_rng)}"

    c3_val = f"夏普 {_esc(_fmt_num(view.sharpe_ratio, 2, signed=True))}"
    c3_sub1 = (
        f"索提诺 <b>{_esc(_fmt_num(view.sortino_ratio, 2, signed=True))}</b> · "
        f"卡玛 <b>{_esc(_fmt_num(view.calmar_ratio, 2, signed=True))}</b>"
    )
    c3_sub2 = (
        f"年化波动 {_esc(_fmt_num(view.annualized_volatility_pct, 2, suffix='%'))} · "
        f"无风险利率 {view.risk_free_rate_annual * 100:.1f}%"
    )

    if pb is not None:
        c4_title = f"相对主基准年化超额（{pb_name}）"
        c4_val = f"年化 {_fmt_pct_span(pb_ex_ann)}"
        c4_sub1 = f"信息比率 IR <b>{_esc(_fmt_num(pb_ir, 2, signed=True))}</b> · 累计超额 {_fmt_pct_span(pb_ex_tot)}"
        c4_sub2 = (
            f"双边年化换手 <b>{_esc(_fmt_num(view.bilateral_annualized_turnover_pct, 1, suffix='%'))}</b> · "
            f"超额回撤 {_esc(_fmt_drawdown_pct(pb_ex_mdd))}"
        )
    else:
        c4_title = "相对宽基基准年化超额"
        c4_val = '<span class="muted">—</span>'
        c4_sub1 = "本次回测未覆盖有效基准对比数据（绝不填零）"
        c4_sub2 = f"双边年化换手 <b>{_esc(_fmt_num(view.bilateral_annualized_turnover_pct, 1, suffix='%'))}</b> · 基准年化 —"

    total_orders = view.filled_orders_count + view.rejected_orders_count
    rej_rate = (view.rejected_orders_count / total_orders * 100.0) if total_orders > 0 else 0.0

    kpis_html = (
        '<div class="profit-grid" id="sec-overview">'
        '<div class="profit-card accent">'
        '<div class="pc-k">收益率（1× / 2× 滑点）</div>'
        f'<div class="pc-v">年化 {_fmt_pct_span(view.annualized_return_pct)}</div>'
        f'<div class="pc-sub">{" · ".join(c1_sub1_parts)}</div>'
        f'<div class="pc-sub2">{c1_sub2}</div>'
        '</div>'
        '<div class="profit-card gold-top">'
        '<div class="pc-k">最大回撤（含修复周期 / 最长水下）</div>'
        f'<div class="pc-v"><span class="down">{_esc(_fmt_drawdown_pct(view.max_drawdown_pct))}</span></div>'
        f'<div class="pc-sub">{c2_sub1}</div>'
        f'<div class="pc-sub2">{c2_sub2}</div>'
        '</div>'
        '<div class="profit-card blue-top">'
        '<div class="pc-k">风险收益指标（夏普 / 索提诺 / 卡玛）</div>'
        f'<div class="pc-v">{c3_val}</div>'
        f'<div class="pc-sub">{c3_sub1}</div>'
        f'<div class="pc-sub2">{c3_sub2}</div>'
        '</div>'
        '<div class="profit-card gold-top">'
        f'<div class="pc-k">{_esc(c4_title)}</div>'
        f'<div class="pc-v">{c4_val}</div>'
        f'<div class="pc-sub">{c4_sub1}</div>'
        f'<div class="pc-sub2">{c4_sub2}</div>'
        '</div>'
        '</div>'
        '<div class="stats-ribbon" aria-label="运行口径与覆盖速览">'
        f'<div class="sr-item"><div class="sr-k">回测区间与交易日</div>'
        f'<div class="sr-v">{_esc(view.start_date)} ~ {_esc(view.end_date)}</div>'
        f'<div class="sr-sub">共 {view.trading_days} 个交易日 · {_esc(view.execution_price_label)}</div></div>'
        f'<div class="sr-item"><div class="sr-k">总费用占初始资金比</div>'
        f'<div class="sr-v">{_esc(_fmt_num(view.total_fees_ratio_pct, 2, suffix="%"))}</div>'
        f'<div class="sr-sub">佣金 {_esc(_fmt_num(view.commission_ratio_pct, 2, suffix="%"))} · 税 {_esc(_fmt_num(view.stamp_tax_ratio_pct, 2, suffix="%"))} · 滑点 {_esc(_fmt_num(view.slippage_ratio_pct, 2, suffix="%"))}</div></div>'
        f'<div class="sr-item"><div class="sr-k">成交与持仓活跃度</div>'
        f'<div class="sr-v">{view.filled_orders_count} 笔（拒单 {rej_rate:.1f}%）</div>'
        f'<div class="sr-sub">日均持仓 {_esc(_fmt_num(view.avg_positions, 1, suffix=" 只"))} · 胜率 {_esc(_fmt_num(view.win_rate_pct, 1, suffix="%"))}</div></div>'
        f'<div class="sr-item"><div class="sr-k">分红除权与现金红利</div>'
        f'<div class="sr-v">{view.corp_actions_applied} 次</div>'
        f'<div class="sr-sub">红利占初始资金 {_esc(_fmt_num(view.dividend_ratio_pct, 2, suffix="%"))}</div></div>'
        f'<div class="sr-item"><div class="sr-k">幸存者偏差覆盖</div>'
        f'<div class="sr-v">{"含退市股（" + str(view.delisted_symbol_count) + " 只）" if view.has_delisted_stocks else "未含退市股"}</div>'
        f'<div class="sr-sub">股票池规模 {view.universe_count:,} 只</div></div>'
        '</div>'
    )

    # 顶部一页诊断卡（位于 KPI 与第 1 节之间）
    diag_card_html = _render_diagnosis_card(view)

    # 第 1 节：全周期与分阶段收益风控总表
    slip_lbl_1x = f"全周期 · 1× 滑点（{slip_bps:.0f}bp）" if slip_bps is not None else "全周期 · 1× 基准滑点"
    sec1_rows: list[str] = [
        f'<tr><td><b>{_esc(slip_lbl_1x)}</b></td>'
        f'<td class="small">{_esc(view.start_date)} ~ {_esc(view.end_date)}<div class="sub-note">{view.trading_days} 日</div></td>'
        f'<td class="num"><b>{_fmt_pct_span(view.annualized_return_pct)}</b></td>'
        f'<td class="num">{_fmt_pct_span(view.total_return_pct)}</td>'
        f'<td class="num">{_esc(_fmt_drawdown_pct(view.max_drawdown_pct))}<div class="sub-note">{_esc(dd_phrase)}</div></td>'
        f'<td class="num"><b>{_esc(_fmt_num(view.sharpe_ratio, 2, signed=True))}</b>'
        f'<div class="sub-note">索 {_esc(_fmt_num(view.sortino_ratio, 2, signed=True))} · 卡 {_esc(_fmt_num(view.calmar_ratio, 2, signed=True))}</div></td>'
        f'<td class="num"><b>{_fmt_pct_span(pb_ex_ann)}</b>'
        f'<div class="sub-note">{_esc(pb_name) if pb_name else "无主基准"} · IR {_esc(_fmt_num(pb_ir, 2, signed=True))}</div></td>'
        f'<td class="num">{_esc(_fmt_num(view.bilateral_annualized_turnover_pct, 1, suffix="%"))}</td></tr>'
    ]
    if view.stress_2x_summary and _is_finite(view.stress_2x_summary.get("annualized_return_pct")):
        st = view.stress_2x_summary
        st_slip = _opt_float(st.get("slippage_bps"))
        st_lbl = f"全周期 · 2× 滑点压测（{st_slip:.0f}bp）" if st_slip is not None else "全周期 · 2× 滑点压测"
        st_mdd = _opt_float(st.get("max_drawdown_pct"))
        st_dd_phrase = _fmt_dd_recovery_phrase(
            st_mdd,
            _opt_int(st.get("max_drawdown_recovery_days")),
            _opt_int(st.get("max_underwater_days")),
            is_backtest="max_drawdown_recovery_days" in st,
        )
        st_pb = _pick_primary_benchmark(
            st.get("benchmarks") or (),
            preferred_code=view.preferred_benchmark_code,
        )
        st_ex_ann = _opt_float(st_pb.get("excess_annualized_return_pct")) if st_pb else None
        st_ir = _opt_float(st_pb.get("information_ratio")) if st_pb else None
        st_pb_name = str(st_pb.get("name") or st_pb.get("board_code") or "") if st_pb else ""
        sec1_rows.append(
            f'<tr><td><b>{_esc(st_lbl)}</b> <span class="badge b-watch">压力测试</span></td>'
            f'<td class="small">{_esc(st.get("start_date") or view.start_date)} ~ {_esc(st.get("end_date") or view.end_date)}'
            f'<div class="sub-note">{_opt_int(st.get("trading_days")) or view.trading_days} 日</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(st.get("annualized_return_pct"))}</b></td>'
            f'<td class="num">{_fmt_pct_span(st.get("total_return_pct"))}</td>'
            f'<td class="num">{_esc(_fmt_drawdown_pct(st_mdd))}<div class="sub-note">{_esc(st_dd_phrase)}</div></td>'
            f'<td class="num"><b>{_esc(_fmt_num(st.get("sharpe_ratio"), 2, signed=True))}</b>'
            f'<div class="sub-note">索 {_esc(_fmt_num(st.get("sortino_ratio"), 2, signed=True))} · 卡 {_esc(_fmt_num(st.get("calmar_ratio"), 2, signed=True))}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(st_ex_ann)}</b>'
            f'<div class="sub-note">{_esc(st_pb_name or "—")} · IR {_esc(_fmt_num(st_ir, 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(st.get("bilateral_annualized_turnover_pct"), 1, suffix="%"))}</td></tr>'
        )
    for seg in view.stage_breakdown:
        seg_mdd = _opt_float(seg.get("max_drawdown_pct"))
        seg_dd_phrase = _fmt_dd_recovery_phrase(
            seg_mdd,
            _opt_int(seg.get("max_drawdown_recovery_days")),
            _opt_int(seg.get("max_underwater_days")),
            is_backtest=True,
        )
        seg_ex = _opt_float(seg.get("excess_annualized_return_pct"))
        seg_b_ann = _opt_float(seg.get("bench_annualized_return_pct"))
        seg_ex_cell = (
            f'<td class="num"><b>{_fmt_pct_span(seg_ex)}</b><div class="sub-note">基准 {_fmt_pct_span(seg_b_ann)}</div></td>'
            if seg_ex is not None
            else '<td class="num muted">—</td>'
        )
        sec1_rows.append(
            f'<tr><td>{_esc(seg["label"])} <span class="badge b-muted">分段核验</span></td>'
            f'<td class="small">{_esc(seg["start_date"])} ~ {_esc(seg["end_date"])}<div class="sub-note">{int(seg["trading_days"])} 日</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(seg.get("annualized_return_pct"))}</b></td>'
            f'<td class="num">{_fmt_pct_span(seg.get("total_return_pct"))}</td>'
            f'<td class="num">{_esc(_fmt_drawdown_pct(seg_mdd))}<div class="sub-note">{_esc(seg_dd_phrase)}</div></td>'
            f'<td class="num"><b>{_esc(_fmt_num(seg.get("sharpe_ratio"), 2, signed=True))}</b>'
            f'<div class="sub-note">索 {_esc(_fmt_num(seg.get("sortino_ratio"), 2, signed=True))} · 卡 {_esc(_fmt_num(seg.get("calmar_ratio"), 2, signed=True))}</div></td>'
            f'{seg_ex_cell}<td class="num muted">—</td></tr>'
        )
    sec1_lead = (
        "汇总全周期 1×/2× 滑点表现与前后半段分段对比（回测跨度满 4 年自动拆段核验，防范单一阶段幸存幻觉）。"
        if view.stage_breakdown
        else "汇总全周期 1× 与 2× 滑点收益风控指标全貌（跨度满 4 年时自动追加前后半段对照行）。"
    )
    sec1_html = (
        f'<p class="lead">{sec1_lead}</p>'
        '<div class="table-wrap"><table><thead><tr>'
        '<th>评估阶段 / 口径</th><th>区间与交易日</th>'
        '<th class="num">年化收益</th><th class="num">累计收益</th>'
        '<th class="num">最大回撤（含修复）</th><th class="num">夏普 / 索提诺 / 卡玛</th>'
        '<th class="num">相对主基准超额 / IR</th><th class="num">双边年化换手</th>'
        f'</tr></thead><tbody>{"".join(sec1_rows)}</tbody></table></div>'
    )

    # 第 2 节：归一化净值对比、动态回撤曲线与「为什么这么走」波段/经典关口归因
    sec2_parts: list[str] = []
    if len(view.nav_curve) >= 2:
        nav_series_cfg: list[dict[str, Any]] = [
            {
                "label": f"{view.strategy_name}（归一化净值）",
                "points": list(view.nav_curve),
                "color": "#e11d48",
                "fill_rgba": "rgba(225,29,72,0.08)",
                "stroke_width": 2.3,
                "role": "strategy",
                "show_cum_return": True,
            }
        ]
        for bc in view.benchmark_curves:
            bc_pts = bc.get("points") or ()
            if len(bc_pts) >= 2:
                bc_name = str(bc.get("name") or bc.get("board_code") or "基准")
                bc_code = str(bc.get("board_code") or "")
                nav_series_cfg.append(
                    {
                        "label": f"{bc_name}（{bc_code}）" if bc_code and bc_code not in bc_name else bc_name,
                        "short_label": bc_name,
                        "points": list(bc_pts),
                        "color": str(bc.get("color") or "#2563eb"),
                        "dashed": True,
                        "stroke_width": float(bc.get("stroke_width", 1.7)),
                        "role": "benchmark",
                        "is_primary_benchmark": bool(bc.get("is_primary", False)),
                        "show_cum_return": True,
                    }
                )
        nav_title = (
            f"图 2A：策略扣费归一化净值与基准对比曲线（{view.start_date} 至 {view.end_date}，起点 1.000）"
            if len(nav_series_cfg) > 1
            else f"图 2A：策略扣费归一化净值曲线（{view.start_date} 至 {view.end_date}，基准 1.000）"
        )
        sec2_parts.append(
            render_line_chart_svg(
                nav_series_cfg,
                width=920,
                height=290,
                title=nav_title,
                y_format="{:.3f}",
                ref_line=1.0,
                ref_label="初始净值 1.000",
                y_floor=0.0,
                sync_group="bt-nav-dd",
                interactive=True,
            )
        )
        sec2_parts.append(
            render_line_chart_svg(
                [
                    {
                        "label": "动态水下回撤 (%)",
                        "points": list(view.drawdown_curve),
                        "color": "#16a34a",
                        "fill_rgba": "rgba(22,163,74,0.12)",
                        "stroke_width": 1.8,
                        "tooltip_format": "{:+.2f}%",
                    }
                ],
                width=920,
                height=210,
                title="图 2B：历史动态水下回撤曲线（直观展示回撤深度与修复周期）",
                y_format="{:+.1f}%",
                ref_line=0.0,
                ref_label="高点 0.0%",
                sync_group="bt-nav-dd",
                interactive=True,
            )
        )
    else:
        sec2_parts.append('<div class="empty">有效净值采样点不足 2 个交易日，无法绘制净值与回撤曲线。</div>')
    sec2_parts.append(_render_waves_and_classic_windows(view))

    # 第 3 节：逐年盈亏、月度热力矩阵与「钱从哪赚来」市场三态/行业/集中度拆解
    sec3_parts: list[str] = []
    if view.yearly_breakdown:
        has_yr_bench = bool(view.yearly_bench_returns)
        y_rows_list: list[str] = []
        for r in view.yearly_breakdown:
            yr_k = str(r["year"])
            b_yr = view.yearly_bench_returns.get(yr_k)
            ex_yr = round(float(r["ret_pct"]) - b_yr, 2) if b_yr is not None else None
            bench_cols = (
                f'<td class="num">{_fmt_pct_span(b_yr)}</td><td class="num"><b>{_fmt_pct_span(ex_yr)}</b></td>'
                if has_yr_bench
                else ""
            )
            y_rows_list.append(
                f'<tr><td class="num"><b>{_esc(yr_k)}</b></td>'
                f'<td class="num"><b>{_fmt_pct_span(r["ret_pct"])}</b></td>'
                f'{bench_cols}'
                f'<td class="num">{_esc(_fmt_drawdown_pct(r["max_dd_pct"]))}</td>'
                f'<td class="num">{_esc(_fmt_num(r["sharpe"], 2, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_num(r["calmar"], 2, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_num(r["ann_vol_pct"], 1, suffix="%"))}</td>'
                f'<td class="num">{_esc(_fmt_num(r["monthly_win_rate_pct"], 1, suffix="%"))}</td>'
                f'<td class="num">{_esc(_fmt_num(r["avg_positions"], 1, suffix=" 只"))}</td>'
                f'<td class="num">{int(r["days"])}</td></tr>'
            )
        bench_ths = '<th class="num">同期基准</th><th class="num">当年超额</th>' if has_yr_bench else ""
        sec3_parts.append(
            '<h3>3.1 逐年盈亏与风控拆解表</h3>'
            '<div class="table-wrap"><table><thead><tr>'
            f'<th class="num">年份</th><th class="num">当年收益</th>{bench_ths}<th class="num">当年最大回撤</th>'
            '<th class="num">当年夏普</th><th class="num">当年卡玛</th><th class="num">年化波动</th>'
            '<th class="num">月度胜率</th><th class="num">日均持仓</th><th class="num">交易日</th>'
            f'</tr></thead><tbody>{"".join(y_rows_list)}</tbody></table></div>'
        )
    else:
        sec3_parts.append('<div class="empty">无逐年净值拆解数据。</div>')
    sec3_parts.append(_render_monthly_return_heatmap(view.monthly_breakdown, view.yearly_breakdown))
    sec3_parts.append(_render_profit_sources_section(view))

    # 第 4 节：宽基与全收益基准横向对比
    if view.benchmarks:
        b_rows: list[str] = []
        for b in view.benchmarks:
            code = str(b.get("board_code") or "")
            bname = str(b.get("name") or code)
            is_price = b.get("is_price_index")
            basis_tag = (
                '<span class="badge b-pass">全收益</span>'
                if is_price is False
                else '<span class="badge b-muted">价格指数</span>'
            )
            miss = b.get("missing_reason")
            if miss:
                b_rows.append(
                    f'<tr><td><b>{_esc(bname)}</b> {basis_tag}<div class="sub-note"><code>{_esc(code)}</code></div></td>'
                    f'<td colspan="8" class="muted small">证据不足：{_esc(miss)}</td></tr>'
                )
            else:
                b_rows.append(
                    f'<tr><td><b>{_esc(bname)}</b> {basis_tag}<div class="sub-note"><code>{_esc(code)}</code></div></td>'
                    f'<td class="num">{_fmt_pct_span(b.get("total_return_pct"))}'
                    f'<div class="sub-note">年化 {_fmt_pct_span(b.get("annualized_return_pct"))}</div></td>'
                    f'<td class="num">{_esc(_fmt_drawdown_pct(b.get("max_drawdown_pct")))}'
                    f'<div class="sub-note">夏普 {_esc(_fmt_num(b.get("sharpe_ratio"), 2, signed=True))}</div></td>'
                    f'<td class="num"><b>{_fmt_pct_span(b.get("excess_annualized_return_pct"))}</b>'
                    f'<div class="sub-note">累计 {_fmt_pct_span(b.get("excess_return_pct"))}</div></td>'
                    f'<td class="num"><b>{_esc(_fmt_num(b.get("information_ratio"), 3, signed=True))}</b>'
                    f'<div class="sub-note">跟踪误差 {_esc(_fmt_num(b.get("tracking_error_pct"), 2, suffix="%"))}</div></td>'
                    f'<td class="num">{_esc(_fmt_drawdown_pct(b.get("excess_max_drawdown_pct")))}'
                    f'<div class="sub-note">超额卡玛 {_esc(_fmt_num(b.get("excess_calmar_ratio"), 2, signed=True))}</div></td>'
                    f'<td class="num">{_esc(_fmt_days(b.get("excess_max_underwater_days")))}</td>'
                    f'<td class="num">{_esc(_fmt_num(b.get("monthly_excess_win_rate_pct"), 1, suffix="%"))}'
                    f'<div class="sub-note">日胜率 {_esc(_fmt_num(b.get("excess_win_rate_pct"), 1, suffix="%"))}</div></td>'
                    f'<td class="num">{_esc(_fmt_num(b.get("excess_profit_loss_ratio"), 2))}</td></tr>'
                )
        sec4_html = (
            '<p class="lead">同步对比沪深300 / 中证1000 / 科创50 及全收益宽基指数（含分红再投资的全收益指数与策略账户口径完全一致）。</p>'
            '<div class="table-wrap"><table><thead><tr>'
            '<th>基准指数</th><th class="num">基准累计 / 年化</th><th class="num">基准回撤 / 夏普</th>'
            '<th class="num">年化 / 累计超额</th><th class="num">信息比率 IR / 跟踪误差</th>'
            '<th class="num">超额回撤 / 超额卡玛</th><th class="num">超额水下天数</th>'
            '<th class="num">月/日超额胜率</th><th class="num">日超额盈亏比</th>'
            f'</tr></thead><tbody>{"".join(b_rows)}</tbody></table></div>'
        )
    else:
        sec4_html = '<div class="empty">本次历史回测归档未包含宽基基准对比明细。</div>'

    # 第 5 节：品类专属剖析模块（统一固定在第 5 节）
    sec5_title, sec5_html = _render_category_analysis_section(view)

    # 第 6 节：交易活跃度、费用拆解与验证边界
    rej_rows_html: list[str] = []
    for code, cnt in sorted(view.reject_counts_by_code.items(), key=lambda kv: (-kv[1], kv[0])):
        lbl = _REJECT_CODE_LABELS.get(code, code)
        share = (cnt / view.rejected_orders_count * 100.0) if view.rejected_orders_count > 0 else 0.0
        rej_rows_html.append(
            f'<tr><td><code>{_esc(code)}</code></td><td>{_esc(lbl)}</td>'
            f'<td class="num"><b>{cnt}</b></td><td class="num">{share:.1f}%</td></tr>'
        )
    rej_table_html = (
        '<h3>6.2 风控与撮合拒单分类统计</h3>'
        '<div class="table-wrap"><table><thead><tr><th>拒单代码</th><th>中文原因</th>'
        f'<th class="num">笔数</th><th class="num">占比</th></tr></thead><tbody>{"".join(rej_rows_html)}</tbody></table></div>'
        if rej_rows_html
        else '<div class="empty">本次回测无风控或撮合拒单记录。</div>'
    )
    sec6_html = (
        '<div class="env-grid">'
        f'<div class="env gold"><div class="v">{view.filled_orders_count}</div><div class="k">累计成交笔数（买 {view.buy_count} / 卖 {view.sell_count}）</div></div>'
        f'<div class="env"><div class="v">{view.win_count} / {view.loss_count} / {view.breakeven_count}</div><div class="k">已实现平仓：盈 / 亏 / 平（胜率 {_esc(_fmt_num(view.win_rate_pct, 1, suffix="%"))} · 盈亏比 {_esc(_fmt_num(view.profit_loss_ratio, 2))}）</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(view.total_fees_ratio_pct, 2, suffix="%"))}</div><div class="k">总费用占初始资金比（佣 {_esc(_fmt_num(view.commission_ratio_pct, 2, suffix="%"))} / 税 {_esc(_fmt_num(view.stamp_tax_ratio_pct, 2, suffix="%"))} / 滑 {_esc(_fmt_num(view.slippage_ratio_pct, 2, suffix="%"))}）</div></div>'
        f'<div class="env"><div class="v">{view.rejected_orders_count}</div><div class="k">风控 / 涨跌停 / 停牌拒单笔数（{rej_rate:.1f}%）</div></div>'
        '</div>'
        f"{rej_table_html}"
    )

    # 审计抽屉 1：策略参数与费率口径（附带中文说明）
    param_rows = _render_param_table_rows(sorted(view.params.items()), view.param_labels)
    fee_rows_list: list[str] = []
    for fk, fv in sorted(view.fees.items()):
        f_zh = _FEE_KEY_LABELS.get(fk, "")
        fk_cell = f'<b>{_esc(f_zh)}</b> <code class="small">{_esc(fk)}</code>' if f_zh else f'<code>{_esc(fk)}</code>'
        fee_rows_list.append(f'<tr><td>{fk_cell}</td><td class="num">{_esc(fv)}</td></tr>')
    fee_rows = "".join(fee_rows_list)
    audit1_html = (
        '<h3>策略参数快照</h3>'
        + (
            f'<div class="table-wrap"><table><thead><tr><th>参数说明 / 参数键</th><th class="num">参数值</th></tr></thead><tbody>{param_rows}</tbody></table></div>'
            if param_rows
            else '<div class="empty">本次回测未记录额外策略参数。</div>'
        )
        + '<h3>撮合与费用口径（已脱敏）</h3>'
        + (
            f'<div class="table-wrap"><table><thead><tr><th>费率项</th><th class="num">设定值</th></tr></thead><tbody>{fee_rows}</tbody></table></div>'
            if fee_rows
            else '<div class="empty">使用系统默认 A 股撮合费用规则。</div>'
        )
    )

    # 审计抽屉 2：覆盖告警、数据缺口与边界声明
    a2_parts: list[str] = []
    if view.coverage_warnings:
        a2_parts.append(
            '<h3>覆盖与执行告警</h3><ul>'
            + "".join(f"<li>{_esc(w)}</li>" for w in view.coverage_warnings)
            + "</ul>"
        )
    if view.gaps:
        g_rows = "".join(
            f'<tr><td><b>{_esc(GAP_CODES.get(str(g.get("code") or ""), str(g.get("code") or "")))}</b></td>'
            f'<td>{_esc(g.get("source") or "—")}</td><td>{_esc(g.get("field") or "—")}</td>'
            f'<td>{_esc(g.get("symbol") or "全范围")}</td><td>{_esc(g.get("message") or "")}</td></tr>'
            for g in view.gaps
        )
        a2_parts.append(
            '<h3>数据缺口记录</h3>'
            '<div class="table-wrap"><table><thead><tr><th>缺口类型</th><th>来源</th><th>字段</th><th>标的</th><th>说明</th></tr></thead>'
            f'<tbody>{g_rows}</tbody></table></div>'
        )
    else:
        a2_parts.append('<div class="empty">本次回测未记录数据缺口条目。</div>')
    if view.disclaimers:
        a2_parts.append(
            '<h3>口径与边界声明（Limitations）</h3><ul>'
            + "".join(f"<li>{_esc(d)}</li>" for d in view.disclaimers)
            + "</ul>"
        )
    if view.timing_sec:
        t_items = " · ".join(f"{k}: {v:.2f}s" for k, v in view.timing_sec.items())
        a2_parts.append(f'<p class="small muted" style="margin-top:8px">阶段耗时：{_esc(t_items)}</p>')
    audit2_html = "".join(a2_parts)

    # 审计抽屉 3：脱敏成交与拒单流水样本
    if view.trades_sample:
        tr_rows: list[str] = []
        for tr in view.trades_sample:
            st = tr["status"]
            side = tr["side"]
            if st == "rejected":
                badge = '<span class="badge b-no">拒单</span>'
                state_v = "rejected"
            elif side == "buy":
                badge = '<span class="badge b-gold">买入</span>'
                state_v = "buy"
            else:
                badge = '<span class="badge b-pass">卖出</span>'
                state_v = "sell"
            rej_lbl = _REJECT_CODE_LABELS.get(str(tr.get("reject_code") or ""), str(tr.get("reject_code") or ""))
            detail_txt = tr["detail"] or rej_lbl or "—"
            search_s = f"{tr['trading_day']} {tr['symbol']} {side} {detail_txt}"
            tr_rows.append(
                f'<tr data-search="{_esc(search_s)}" data-state="{state_v}">'
                f'<td class="small">{_esc(tr["trading_day"])}</td>'
                f'<td><code>{_esc(tr["symbol"])}</code></td>'
                f'<td>{badge}</td>'
                f'<td class="num">{_esc(_fmt_num(tr["raw_price"], 2))}</td>'
                f'<td class="small">{_esc(detail_txt)}</td></tr>'
            )
        audit3_html = (
            f'<p class="lead">按脱敏规范已剥离绝对股数与人民币绝对金额；展示最近 {len(view.trades_sample)} 条（累计共 {view.total_trades_records} 条）。</p>'
            '<div class="toolbar">'
            '<label class="filter-lbl" for="bt-tr-search">检索</label>'
            '<input id="bt-tr-search" type="search" data-filter="bt-trades-tbl" placeholder="日期、证券代码或原因...">'
            '<select data-state-filter="bt-trades-tbl"><option value="">全部动作</option><option value="buy">买入</option><option value="sell">卖出</option><option value="rejected">拒单</option></select>'
            '<button type="button" class="btn-reset" data-reset-filter="bt-trades-tbl">重置</button>'
            '<span class="count-pill" data-count="bt-trades-tbl"></span>'
            '</div>'
            '<div class="table-wrap" id="bt-trades-tbl"><table><thead><tr>'
            '<th>交易日</th><th>标的</th><th>动作</th><th class="num">参考撮合价</th><th>备注 / 拒单原因</th>'
            f'</tr></thead><tbody>{"".join(tr_rows)}</tbody></table></div>'
        )
    else:
        audit3_html = '<div class="empty">本次回测无成交或拒单流水。</div>'

    appendix_json = json.dumps(view.raw_appendix, ensure_ascii=False, indent=2)
    ver_part = f"v{view.strategy_version}" if view.strategy_version else "未声明版本"
    desc_line = (
        f'<div class="meta" style="margin-top:4px;color:#e2e8f0">{_esc(view.strategy_desc)}</div>\n'
        if view.strategy_desc
        else ""
    )
    spec_card_html = render_strategy_spec_card(view.spec_card) if view.spec_card is not None else ""

    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>\n{_BT_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        f"{nav_html}\n"
        f'<header class="hero{hero_cls}">\n'
        '  <div class="brand">历史回测复盘报告 '
        f'<span class="pill pill-cat">{_esc(view.category_label)}</span> '
        f'<span class="pill pill-safe">{_esc(view.mode_label)} · {_esc(view.backend)}</span> '
        '<span class="pill pill-safe">离线零外链 · 已脱敏</span></div>\n'
        f'  <h1>{_esc(title_main)}（<code>{_esc(view.strategy_id)}</code>）</h1>\n'
        f"{desc_line}"
        '  <div class="meta">'
        f'回测区间：<b>{_esc(view.start_date)} 至 {_esc(view.end_date)}</b>（<b>{view.trading_days}</b> 个交易日）　|　'
        f'策略版本：<b>{_esc(ver_part)}</b>　|　撮合口径：<b>{_esc(view.execution_price_label)}</b><br>'
        f'归档号：<code>{_esc(view.backtest_id)}</code>　|　'
        f'回测完成：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>　|　'
        f'报告导出：<b>{_esc(_fmt_dt_str(view.exported_at))}</b>'
        "</div>\n"
        f"{flaws_html}\n"
        "</header>\n"
        f"{spec_card_html}\n"
        '<div class="jump-bar">'
        '<nav class="jump-links" aria-label="章节导航">'
        '<a href="#sec-spec-card">策略规格名片</a>'
        '<a href="#sec-diagnosis">一页诊断</a>'
        '<a href="#sec-summary">1. 收益风控总表</a>'
        '<a href="#sec-curves">2. 净值与波段归因</a>'
        '<a href="#sec-calendar">3. 逐年与盈利来源</a>'
        '<a href="#sec-benchmarks">4. 宽基基准对比</a>'
        f'<a href="#sec-category-analysis">5. {_esc(sec5_title)}</a>'
        '<a href="#sec-trades-boundary">6. 交易费用与边界</a>'
        '<a href="#sec-appendix">脱敏附录</a>'
        '</nav>'
        '<button type="button" class="btn-toggle-audit" id="btn-toggle-all-audit" data-expanded="false">展开全部审计细节</button>'
        '</div>\n'
        f"{kpis_html}\n"
        f"{diag_card_html}\n"
        f'<section id="sec-summary" data-report-section="1"><h2><span class="num">1</span>全周期与分阶段收益风控总表</h2>{sec1_html}</section>\n'
        f'<section id="sec-curves" data-report-section="2"><h2><span class="num">2</span>归一化净值曲线、动态回撤与波段因果归因</h2>{"".join(sec2_parts)}</section>\n'
        f'<section id="sec-calendar" data-report-section="3"><h2><span class="num">3</span>逐年盈亏、月度热力图与盈利来源拆解</h2>{"".join(sec3_parts)}</section>\n'
        f'<section id="sec-benchmarks" data-report-section="4"><h2><span class="num">4</span>宽基与全收益基准横向对比</h2>{sec4_html}</section>\n'
        f'<section id="sec-category-analysis" data-report-section="5" data-category-slot="{_esc(view.category_slot_kind)}"><h2><span class="num">5</span>{_esc(sec5_title)}</h2>{sec5_html}</section>\n'
        f'<section id="sec-trades-boundary" data-report-section="6"><h2><span class="num">6</span>交易活跃度、费用拆解与验证边界</h2>{sec6_html}\n'
        '<div class="audit-group-title">参数、缺口与脱敏流水审计（默认折叠 · 点击单项或右上角按钮展开）</div>\n'
        f'<details class="audit-drawer" id="audit-params"><summary>审计 1：策略参数与撮合费用口径<span class="drawer-tag">{len(view.params)} 项参数 · 点击展开</span></summary><div class="drawer-body">{audit1_html}</div></details>\n'
        f'<details class="audit-drawer" id="audit-warnings"><summary>审计 2：覆盖告警、数据缺口与边界声明<span class="drawer-tag">{len(view.coverage_warnings)} 条告警 / {len(view.gaps)} 项缺口</span></summary><div class="drawer-body">{audit2_html}</div></details>\n'
        f'<details class="audit-drawer" id="audit-trades"><summary>审计 3：脱敏成交与拒单流水样本<span class="drawer-tag">最近 {len(view.trades_sample)} / {view.total_trades_records} 条</span></summary><div class="drawer-body">{audit3_html}</div></details>\n'
        f'<details class="archive" id="sec-appendix"><summary>完整脱敏回测摘要附录（归档号 {_esc(view.backtest_id)} · 点击展开）</summary><div class="archive-body"><pre>{_esc(appendix_json)}</pre></div></details>\n'
        '</section>\n'
        "<footer>"
        "本报告为纯单文件离线脱敏 HTML（零外链），仅只读历史回测归档生成，不含本机路径、凭据密钥与个人账户绝对资金额；历史回测不构成投资建议，且不能替代前向模拟验证。<br>"
        f"归档 <code>{_esc(view.backtest_id)}</code> · 导出时间 {_esc(_fmt_dt_str(view.exported_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_BT_REPORT_SCRIPT}\n{CHART_SYNC_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def render_backtest_chat_summary(
    view: BacktestReportView,
    *,
    report_filename: str | None = None,
    report_rel_path: str | None = None,
    hub_rel_path: str | None = None,
) -> str:
    """渲染策略历史回测脱敏中文对话摘要。"""
    pb = view.primary_benchmark
    lines = [
        f"【策略历史回测复盘】{view.strategy_name}（{view.strategy_id} · {view.category_label}）",
        f"- 回测区间：{view.start_date} ~ {view.end_date}（{view.trading_days} 个交易日，{view.mode_label} / {view.execution_price_label}）",
        f"- 收益与风控：累计 {_fmt_num(view.total_return_pct, 2, signed=True, suffix='%')} | "
        f"年化 {_fmt_num(view.annualized_return_pct, 2, signed=True, suffix='%')} | "
        f"夏普 {_fmt_num(view.sharpe_ratio, 2, signed=True)} | "
        f"最大回撤 {_fmt_drawdown_pct(view.max_drawdown_pct)} | "
        f"双边年化换手 {_fmt_num(view.bilateral_annualized_turnover_pct, 1, suffix='%')}",
    ]
    if pb is not None:
        bname = pb.get("name") or pb.get("board_code") or "基准"
        lines.append(
            f"- 相对 {bname}：年化超额 {_fmt_num(pb.get('excess_annualized_return_pct'), 2, signed=True, suffix='%')} | "
            f"IR {_fmt_num(pb.get('information_ratio'), 3, signed=True)} | "
            f"超额最大回撤 {_fmt_drawdown_pct(pb.get('excess_max_drawdown_pct'))}"
        )
    if report_rel_path:
        lines.append(f"- 离线脱敏报告：{report_rel_path}")
    elif report_filename:
        lines.append(f"- 离线脱敏报告：data/backtests/reports/{report_filename}")
    lines.append(f"- 历史回测中心：{hub_rel_path or 'data/backtests/index.html'}")
    return "\n".join(lines)


def _allocate_backtest_report_path(
    settings: Settings,
    backtest_id: str,
    *,
    output_path: str | Path | None,
    overwrite: bool,
) -> Path:
    if output_path is not None:
        dest = _assert_backtest_report_dest(settings, Path(output_path))
        if dest.exists() and not overwrite:
            raise ReportError(f"目标回测报告已存在，拒绝覆盖: {dest.name}")
        return dest

    safe_id = _SAFE_ID_RE.sub("_", str(backtest_id or "backtest"))[:96]
    rep_dir = default_backtest_reports_dir(settings)
    rep_dir.mkdir(parents=True, exist_ok=True)
    base = _assert_backtest_report_dest(settings, rep_dir / f"{safe_id}.html")
    if overwrite or not base.exists():
        return base
    rev = 2
    while True:
        cand = _assert_backtest_report_dest(settings, rep_dir / f"{safe_id}_r{rev}.html")
        if not cand.exists():
            return cand
        rev += 1


def _resolve_family_config_for_record(
    family_cfgs: Mapping[str, Mapping[str, Any]],
    *,
    record_id: str,
    strategy_id: str,
    explicit_family_id: Any = None,
    meta_family_id: Any = None,
) -> dict[str, Any]:
    """合并 config.toml [strategy_families] 中按家族与按策略/归档的覆写配置。"""
    if not family_cfgs:
        return {}
    by_sid = dict(family_cfgs.get(strategy_id) or {})
    by_rid = dict(family_cfgs.get(record_id) or {})
    eff_fid = (
        by_rid.get("family_id")
        or by_sid.get("family_id")
        or (str(explicit_family_id).strip() if explicit_family_id else None)
        or (str(meta_family_id).strip() if meta_family_id else None)
    )
    by_fam = dict(family_cfgs.get(eff_fid) or {}) if eff_fid else {}
    # 拓展对照变体若未显式声明 verdict_status，不盲目继承家族级主力推荐标签
    if (by_rid.get("is_extension") is True or by_sid.get("is_extension") is True) and not (
        by_rid.get("verdict_status") or by_sid.get("verdict_status")
    ):
        by_fam.pop("verdict_status", None)
    merged = {**by_fam, **by_sid, **by_rid}
    if eff_fid and "family_id" not in merged:
        merged["family_id"] = eff_fid
    return merged


def export_backtest_report(
    settings: Settings,
    payload: Mapping[str, Any],
    *,
    strategy_meta: Mapping[str, Any] | None = None,
    stress_2x_summary: Mapping[str, Any] | None = None,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    aux_metadata: Mapping[str, Any] | None = None,
    account_report_href: str | None = None,
    category_page_href: str | None = None,
    family_page_href: str | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    now: datetime | None = None,
) -> ExportedBacktestReport:
    """渲染、执行零泄漏自检并原子落盘单份策略历史回测离线脱敏 HTML 报告。"""
    if not isinstance(payload, Mapping):
        raise ReportError("回测报告 payload 必须为字典对象")
    raw_bt_id = str(payload.get("backtest_id") or "").strip()
    if not raw_bt_id:
        raise ReportError("回测 payload 缺少 backtest_id")

    ctx = build_sanitize_context(settings, include_account_amounts=False)
    custom_labels = settings.strategy_category_labels()
    custom_slots = settings.strategy_category_slots()
    family_cfgs = settings.strategy_family_configs()

    sid_raw = str(payload.get("strategy_id") or "unknown").strip() or "unknown"
    meta_map = strategy_meta if isinstance(strategy_meta, Mapping) else {}
    sec_bench = _extract_configured_secondary_benchmark(
        settings,
        payload.get("params") if isinstance(payload.get("params"), Mapping) else None,
        meta_map.get("params") if isinstance(meta_map.get("params"), Mapping) else None,
    )
    custom_stress_wins = _extract_custom_stress_windows(settings)
    fam_cfg = _resolve_family_config_for_record(
        family_cfgs,
        record_id=raw_bt_id,
        strategy_id=sid_raw,
        explicit_family_id=payload.get("family_id"),
        meta_family_id=meta_map.get("family_id"),
    )

    dest = _allocate_backtest_report_path(
        settings,
        sanitize_text(raw_bt_id, ctx),
        output_path=output_path,
        overwrite=overwrite,
    )
    default_dir = default_backtest_reports_dir(settings)
    is_default_dir = dest.parent.resolve() == default_dir.resolve()

    eff_bench_bars = benchmark_bars_by_code
    if eff_bench_bars is None and _BENCHMARK_BARS_PROVIDER is not None:
        raw_benches = payload.get("benchmarks") if isinstance(payload.get("benchmarks"), Sequence) else ()
        pref_bench = _extract_preferred_benchmark_code(
            payload.get("params") if isinstance(payload.get("params"), Mapping) else None,
            meta_map.get("params") if isinstance(meta_map.get("params"), Mapping) else None,
        )
        overlay_specs = _select_overlay_benchmark_specs(
            raw_benches,
            preferred_code=pref_bench,
            secondary_code=sec_bench,
        )
        start_d = str(payload.get("start_date") or "").strip()
        end_d = str(payload.get("end_date") or "").strip()
        if start_d and end_d:
            target_codes = list(
                dict.fromkeys(
                    [
                        *(code for code, _, _ in overlay_specs),
                        *_benchmark_preference_codes(pref_bench),
                        "H00852.CSI",
                        "H00300.CSI",
                        "000300.SH",
                        "000852.SH",
                    ]
                )
            )
            try:
                eff_bench_bars = _BENCHMARK_BARS_PROVIDER(settings, target_codes, start_d, end_d)
            except Exception:  # noqa: BLE001
                eff_bench_bars = None

    eff_aux = aux_metadata
    if eff_aux is None and _BACKTEST_AUX_PROVIDER is not None:
        try:
            eff_aux = _BACKTEST_AUX_PROVIDER(settings)
        except Exception:  # noqa: BLE001
            eff_aux = None

    mf_links: tuple[dict[str, Any], ...] = ()
    if is_default_dir:
        mf_links = _collect_multifactor_slot_links(
            settings,
            dest.parent,
            strategy_id=sid_raw,
            family_id=str(fam_cfg.get("family_id") or payload.get("family_id") or meta_map.get("family_id") or "") or None,
            params=payload.get("params") if isinstance(payload.get("params"), Mapping) else {},
            ctx=ctx,
        )

    view = build_backtest_report_view(
        payload,
        strategy_meta=strategy_meta,
        custom_category_labels=custom_labels,
        custom_category_slots=custom_slots,
        family_config=fam_cfg,
        stress_2x_summary=stress_2x_summary,
        benchmark_bars_by_code=eff_bench_bars,
        aux_metadata=eff_aux,
        multifactor_links=mf_links,
        secondary_benchmark_code=sec_bench,
        custom_stress_windows=custom_stress_wins,
        ctx=ctx,
        now=now,
    )

    eff_acc_href = account_report_href if is_default_dir else None
    if eff_acc_href is None and is_default_dir and view.strategy_version:
        acc_id = f"{view.strategy_id}__v{view.strategy_version}"
        acc_html = resolve_account_report_path(settings, acc_id)
        if acc_html is not None and acc_html.is_file():
            eff_acc_href = rel_href(dest.parent, acc_html)

    nav_hrefs = site_nav_hrefs(settings, dest.parent) if is_default_dir else {}
    html_text = render_backtest_report_html(
        view,
        include_site_nav=is_default_dir,
        account_report_href=eff_acc_href,
        category_page_href=category_page_href,
        family_page_href=family_page_href,
        home_href=nav_hrefs.get("home_href"),
        backtest_href=nav_hrefs.get("backtest_href"),
        paper_href=nav_hrefs.get("paper_href"),
    )
    resolved_root = settings.root.expanduser().resolve()
    rep_rel = (
        rel_href(resolved_root, dest.resolve())
        if resolved_root in dest.resolve().parents
        else None
    )
    hub_file = default_backtests_dir(settings) / DEFAULT_BACKTEST_HUB_FILENAME
    hub_rel = (
        rel_href(resolved_root, hub_file.resolve())
        if resolved_root in hub_file.resolve().parents
        else None
    )
    chat_summary = render_backtest_chat_summary(
        view,
        report_filename=dest.name,
        report_rel_path=rep_rel,
        hub_rel_path=hub_rel,
    )

    html_leaks = find_leaks(html_text, ctx)
    summary_leaks = find_leaks(chat_summary, ctx)
    all_leaks = [*(f"HTML: {m}" for m in html_leaks), *(f"摘要: {m}" for m in summary_leaks)]
    if all_leaks:
        raise ReportError("策略回测报告脱敏自检未通过，已中止导出: " + "；".join(all_leaks))

    _atomic_write_text(dest, html_text)
    return ExportedBacktestReport(
        backtest_id=view.backtest_id,
        strategy_id=view.strategy_id,
        category_code=view.category_code,
        html_path=dest,
        html_filename=dest.name,
        chat_summary=chat_summary,
        view=view,
        leaks=(),
        report_rel_path=rep_rel,
    )


# ---------------------------------------------------------------------------
# 主入口一：历史回测中心（<private>/data/backtests/index.html）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BacktestHubRow:
    """历史回测中心总表中的一条完整策略回测或多因子合成方案记录。"""

    record_id: str
    source_kind: str  # "backtest" | "multifactor_study"
    strategy_id: str
    display_name: str
    subtitle: str
    category_code: str
    category_label: str
    date_range: str
    date_sub: str
    ann_return_pct: float | None
    ann_return_sub: str
    total_return_pct: float | None
    sharpe_ratio: float | None
    max_drawdown_pct: float | None
    excess_ann_pct: float | None
    excess_sub: str
    stress_2x_value: float | None
    stress_2x_display: str
    stress_2x_sub: str
    verdict_badge: tuple[str, str] | None
    created_at: str
    report_href: str | None
    report_filename: str | None
    # 家族归组、扩展版本与聚焦核心风控指标（默认兼容旧构造方式）
    family_id: str = ""
    family_name: str = ""
    family_desc: str = ""
    variant_label: str = ""
    is_extension: bool = False
    variant_order: int | None = None
    sortino_ratio: float | None = None
    calmar_ratio: float | None = None
    max_drawdown_start: str | None = None
    max_drawdown_end: str | None = None
    max_drawdown_recovery_days: int | None = None
    max_underwater_days: int | None = None
    bilateral_annualized_turnover_pct: float | None = None
    slippage_bps: float | None = None
    stress_2x_total_return_pct: float | None = None
    stress_2x_slippage_bps: float | None = None
    stress_2x_href: str | None = None
    stress_2x_record_id: str | None = None
    primary_benchmark_name: str | None = None
    information_ratio: float | None = None
    # 标准化名片与家族对比专页扩展字段（均带默认值兼容旧构造）
    mode: str = ""
    mode_label: str = ""
    execution_price_mode: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    verdict_status: str = ""
    verdict_badge_cls: str = "b-muted"
    spec_card: StrategySpecCard | None = None
    variant_diff_notes: tuple[str, ...] = ()
    variant_cons_notes: tuple[str, ...] = ()
    strategy_desc: str = ""
    strategy_factors: tuple[str, ...] = ()
    trading_days: int | None = None
    stress_2x_filename: str | None = None


@dataclass(frozen=True)
class BacktestHubFamilyGroup:
    """历史回测中心中的一个策略家族分组块（对应一个合并大格 <tbody>）。"""

    family_id: str
    family_name: str
    family_desc: str
    category_code: str
    category_label: str
    core_rows: tuple[BacktestHubRow, ...]
    extension_rows: tuple[BacktestHubRow, ...]
    has_backtest: bool
    has_multifactor_study: bool
    best_ann_return_pct: float | None
    best_sharpe_ratio: float | None
    best_excess_ann_pct: float | None
    best_max_drawdown_pct: float | None
    latest_created_at: str
    family_page_filename: str = ""
    family_page_href: str = ""
    category_page_filename: str = ""
    spec_card: StrategySpecCard | None = None
    shared_factors: tuple[str, ...] = ()
    representative_row: BacktestHubRow | None = None

    @property
    def all_rows(self) -> tuple[BacktestHubRow, ...]:
        """该家族下核心版本与拓展版本的全部记录。"""
        return self.core_rows + self.extension_rows


@dataclass(frozen=True)
class BacktestHubSubpageCard:
    """挂接在指定策略类型分页下的附属研究子页卡片。"""

    category: str
    key: str
    title: str
    description: str
    badge: str
    href: str | None
    status_note: str
    stats_text: str


@dataclass(frozen=True)
class BacktestHubCategoryTab:
    """历史回测中心同级策略类型分页定义。"""

    code: str
    slug: str
    label: str
    description: str
    count: int
    subpages: tuple[BacktestHubSubpageCard, ...] = ()
    bt_count: int = 0
    category_page_filename: str = ""
    category_page_href: str = ""


@dataclass(frozen=True)
class BacktestHubView:
    """历史回测中心总页只读脱敏视图。"""

    generated_at: datetime
    rows: tuple[BacktestHubRow, ...]
    category_tabs: tuple[BacktestHubCategoryTab, ...]
    total_records: int
    backtest_records_count: int
    multifactor_records_count: int
    with_report_count: int
    latest_created_at: str | None
    family_groups: tuple[BacktestHubFamilyGroup, ...] = ()
    folded_2x_count: int = 0


@dataclass(frozen=True)
class BacktestFamilyVariantRow:
    """策略家族专页横向对比表中的单个变体代表记录（核心 + 对照/拓展全部可见）。"""

    record_id: str
    source_kind: str
    strategy_id: str
    variant_label: str
    display_name: str
    is_extension: bool
    is_primary: bool
    verdict_status: str
    verdict_badge_cls: str
    is_retired: bool
    date_range: str
    date_sub: str
    mode_label: str
    ann_return_pct: float | None
    total_return_pct: float | None
    stress_2x_ann_pct: float | None
    stress_2x_total_pct: float | None
    stress_2x_slippage_bps: float | None
    stress_2x_href: str | None
    slippage_bps: float | None
    max_drawdown_pct: float | None
    max_drawdown_recovery_days: int | None
    max_underwater_days: int | None
    sharpe_ratio: float | None
    sortino_ratio: float | None
    calmar_ratio: float | None
    excess_ann_pct: float | None
    primary_benchmark_name: str | None
    information_ratio: float | None
    bilateral_annualized_turnover_pct: float | None
    diff_notes: tuple[str, ...]
    cons_notes: tuple[str, ...]
    report_href: str | None
    report_filename: str | None
    other_runs_count: int = 0


@dataclass(frozen=True)
class BacktestFamilyPageView:
    """策略家族独立专页（data/backtests/families/<family_id>.html）只读脱敏视图。"""

    family_id: str
    family_name: str
    family_desc: str
    category_code: str
    category_label: str
    category_page_href: str
    generated_at: datetime
    spec_card: StrategySpecCard
    shared_factors: tuple[str, ...]
    factor_display_items: tuple[tuple[str, str], ...]
    core_count: int
    extension_count: int
    total_runs_count: int
    variants: tuple[BacktestFamilyVariantRow, ...]
    nav_overlay_series: tuple[dict[str, Any], ...] = ()
    dd_overlay_series: tuple[dict[str, Any], ...] = ()
    overlay_date_range: str = ""


@dataclass(frozen=True)
class BacktestCategoryPageView:
    """策略大分类独立总览页（data/backtests/categories/<category_code>.html）只读脱敏视图。"""

    category_code: str
    category_slug: str
    category_label: str
    category_desc: str
    generated_at: datetime
    spec_card: StrategySpecCard
    families: tuple[BacktestHubFamilyGroup, ...]
    subpages: tuple[BacktestHubSubpageCard, ...]
    total_records: int
    backtest_records_count: int
    multifactor_records_count: int
    with_report_count: int


@dataclass(frozen=True)
class ExportedBacktestHub:
    """导出的主入口一「历史回测中心」结果（含同步刷新的大分类总览页与策略家族专页）。"""

    html_path: Path
    html_filename: str
    generated_at: datetime
    total_records: int
    backtest_records_count: int
    multifactor_records_count: int
    with_report_count: int
    categories: tuple[str, ...]
    view: BacktestHubView
    leaks: tuple[str, ...] = ()
    family_pages_count: int = 0
    category_pages_count: int = 0
    family_page_rel_paths: tuple[str, ...] = ()
    category_page_rel_paths: tuple[str, ...] = ()
    hub_rel_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为摘要字典。"""
        return {
            "html_path": str(self.html_path),
            "html_filename": self.html_filename,
            "hub_rel_path": self.hub_rel_path or f"data/backtests/{self.html_filename}",
            "generated_at": self.generated_at.isoformat(),
            "total_records": self.total_records,
            "backtest_records_count": self.backtest_records_count,
            "multifactor_records_count": self.multifactor_records_count,
            "with_report_count": self.with_report_count,
            "categories": list(self.categories),
            "family_pages_count": self.family_pages_count,
            "category_pages_count": self.category_pages_count,
            "family_page_rel_paths": list(self.family_page_rel_paths),
            "category_page_rel_paths": list(self.category_page_rel_paths),
        }


def _extract_slippage_bps(record: Mapping[str, Any]) -> float | None:
    val = _opt_float(record.get("slippage_bps"))
    if val is not None:
        return val
    fees = record.get("fees")
    if isinstance(fees, Mapping):
        return _opt_float(fees.get("slippage_bps"))
    return None


def _extract_metric_float(record: Mapping[str, Any], key: str) -> float | None:
    val = _opt_float(record.get(key))
    if val is not None:
        return val
    metrics = record.get("metrics")
    if isinstance(metrics, Mapping):
        return _opt_float(metrics.get(key))
    return None


def _extract_metric_int(record: Mapping[str, Any], key: str) -> int | None:
    val = _opt_int(record.get(key))
    if val is not None:
        return val
    metrics = record.get("metrics")
    if isinstance(metrics, Mapping):
        return _opt_int(metrics.get(key))
    return None


def _extract_metric_str(record: Mapping[str, Any], key: str) -> str | None:
    val = record.get(key)
    if val is not None and str(val).strip():
        return str(val).strip()
    metrics = record.get("metrics")
    if isinstance(metrics, Mapping):
        mval = metrics.get(key)
        if mval is not None and str(mval).strip():
            return str(mval).strip()
    return None


def _coerce_bool_opt(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    return None


def _find_bt_2x_stress_map(backtests: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """按 (strategy_id, start_date, end_date) 自动匹配同区间双倍滑点压测对照。"""
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for b in backtests:
        if not isinstance(b, Mapping):
            continue
        sid = str(b.get("strategy_id") or "")
        sd = str(b.get("start_date") or "")
        ed = str(b.get("end_date") or "")
        if sid and sd and ed:
            grouped[(sid, sd, ed)].append(b)
    paired: dict[str, Mapping[str, Any]] = {}
    for items in grouped.values():
        if len(items) < 2:
            continue
        for item in items:
            s1 = _extract_slippage_bps(item)
            bid = str(item.get("backtest_id") or "")
            if s1 is None or s1 <= 0.0 or not bid:
                continue
            matches = [
                other
                for other in items
                if str(other.get("backtest_id") or "") != bid
                and (_extract_slippage_bps(other) or 0.0) >= s1 * 1.8
            ]
            if matches:
                matches.sort(key=lambda x: str(x.get("generated_at") or ""), reverse=True)
                paired[bid] = matches[0]
    return paired


def _collect_folded_2x_ids(stress_map: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """收集已被 1× 主行吸收挂载的 2× 滑点伴生 backtest_id。"""
    folded: set[str] = set()
    for main_bid, st_rec in stress_map.items():
        if not isinstance(st_rec, Mapping):
            continue
        st_bid = str(st_rec.get("backtest_id") or "").strip()
        if st_bid and st_bid != main_bid:
            folded.add(st_bid)
    return folded


def _resolve_family_unified_category(
    family_id: str,
    fam_rows: Sequence[BacktestHubRow],
    *,
    family_cfgs: Mapping[str, Mapping[str, Any]],
    custom_labels: Mapping[str, Mapping[str, str]],
    ctx: SanitizeContext,
) -> tuple[str, str]:
    """为同一策略家族确定唯一主分类，避免同一母策略下的控仓/择时变体被劈散。"""
    fam_direct = family_cfgs.get(family_id)
    if isinstance(fam_direct, Mapping) and str(fam_direct.get("category") or "").strip():
        c_code, c_lbl, _ = resolve_category_display(str(fam_direct["category"]).strip(), custom_labels=custom_labels)
        return c_code, sanitize_text(c_lbl, ctx)

    core_cands = [r for r in fam_rows if not r.is_extension] or list(fam_rows)
    non_other = [r for r in core_cands if r.category_code != DEFAULT_STRATEGY_CATEGORY]
    pool = non_other or core_cands

    ordered_pool = [r for r in pool if r.variant_order is not None]
    if ordered_pool:
        ordered_pool.sort(
            key=lambda r: (
                r.variant_order if r.variant_order is not None else 0,
                0 if r.source_kind == "backtest" else 1,
                "" if r.created_at else "z",
            )
        )
        chosen = ordered_pool[0]
        return chosen.category_code, chosen.category_label

    counts: dict[str, int] = defaultdict(int)
    latest_ts_by_cat: dict[str, str] = {}
    label_by_cat: dict[str, str] = {}
    for r in pool:
        counts[r.category_code] += 1
        label_by_cat[r.category_code] = r.category_label
        if r.created_at >= latest_ts_by_cat.get(r.category_code, ""):
            latest_ts_by_cat[r.category_code] = r.created_at
    best_cat = max(
        counts.keys(),
        key=lambda c: (
            counts[c],
            1 if c == NATIVE_MULTIFACTOR_CATEGORY else 0,
            latest_ts_by_cat.get(c, ""),
            c,
        ),
    )
    return best_cat, label_by_cat[best_cat]


def _extract_row_metrics_summary(row: BacktestHubRow) -> dict[str, Any]:
    return {
        "ann_return_pct": row.ann_return_pct,
        "max_drawdown_pct": row.max_drawdown_pct,
        "sharpe_ratio": row.sharpe_ratio,
        "excess_ann_pct": row.excess_ann_pct,
        "information_ratio": row.information_ratio,
        "bilateral_annualized_turnover_pct": row.bilateral_annualized_turnover_pct,
        "stress_2x_ann_pct": row.stress_2x_value if row.source_kind == "backtest" else None,
        "max_drawdown_recovery_days": row.max_drawdown_recovery_days,
        "max_underwater_days": row.max_underwater_days,
        "has_recovery_info": row.source_kind == "backtest" and row.max_drawdown_pct is not None,
    }


def resolve_backtest_family_categories(
    settings: Settings,
    *,
    backtests: Sequence[Mapping[str, Any]] = (),
    multifactor_studies: Sequence[Mapping[str, Any]] = (),
    strategy_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, tuple[str, str]]:
    """计算全部策略家族在历史回测中心中的统一归属大分类映射 `{family_id: (category_code, category_label)}`。"""
    hub_view = build_backtest_hub_view(
        settings,
        backtests=backtests,
        multifactor_studies=multifactor_studies,
        strategy_meta=strategy_meta,
    )
    return {g.family_id: (g.category_code, g.category_label) for g in hub_view.family_groups}


def build_backtest_hub_view(
    settings: Settings,
    *,
    backtests: Sequence[Mapping[str, Any]] = (),
    multifactor_studies: Sequence[Mapping[str, Any]] = (),
    strategy_meta: Mapping[str, Mapping[str, Any]] | None = None,
    factor_index_stats: Mapping[str, Any] | None = None,
    extra_subpages: Sequence[CategorySubpage] = (),
    hub_dir: Path | None = None,
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> BacktestHubView:
    """统一聚合全部策略历史回测（bt_*.json）与多因子合成方案（mfstudy_*.json），构建历史回测中心视图。"""
    eff_ctx = ctx or build_sanitize_context(settings, include_account_amounts=False)
    gen_at = now or now_shanghai()
    if gen_at.tzinfo is None:
        gen_at = gen_at.replace(tzinfo=SHANGHAI)

    eff_hub_dir = (hub_dir or default_backtests_dir(settings)).expanduser().resolve()
    bt_rep_dir = default_backtest_reports_dir(settings)
    mf_rep_dir = (settings.path("data") / "research" / "multifactor_reports").expanduser().resolve()

    bt_exact, bt_all_html = _scan_html_entries(bt_rep_dir)
    mf_exact, mf_all_html = _scan_html_entries(mf_rep_dir, skip_names=("index.html",))

    custom_labels = settings.strategy_category_labels()
    family_cfgs = settings.strategy_family_configs()
    meta_by_sid = strategy_meta if isinstance(strategy_meta, Mapping) else {}
    stress_map = _find_bt_2x_stress_map(backtests)
    folded_2x_ids = _collect_folded_2x_ids(stress_map)

    raw_rows: list[BacktestHubRow] = []
    fam_cfg_by_rid: dict[str, dict[str, Any]] = {}
    bt_count = 0
    mf_count = 0
    with_report = 0
    folded_2x_count = 0

    # 1. 各类完整策略历史回测（bt_*.json），自动折叠已被 1× 主行吸收的 2× 伴生行
    for raw in backtests:
        if not isinstance(raw, Mapping):
            continue
        raw_bid = str(raw.get("backtest_id") or "").strip()
        if raw_bid and raw_bid in folded_2x_ids:
            folded_2x_count += 1
            continue
        rec = sanitize_data(_strip_sensitive_keys(dict(raw)), eff_ctx)
        bid = str(rec.get("backtest_id") or "").strip()
        sid = str(rec.get("strategy_id") or "").strip()
        if not bid or not sid:
            continue
        bt_count += 1
        smeta = meta_by_sid.get(sid) if isinstance(meta_by_sid.get(sid), Mapping) else {}
        dname = sanitize_text(str(rec.get("strategy_name") or smeta.get("name") or sid), eff_ctx)

        fam_cfg = _resolve_family_config_for_record(
            family_cfgs,
            record_id=bid,
            strategy_id=sid,
            explicit_family_id=rec.get("family_id"),
            meta_family_id=smeta.get("family_id"),
        )
        fam_cfg_by_rid[bid] = fam_cfg
        fam_id = sanitize_text(
            str(fam_cfg.get("family_id") or rec.get("family_id") or smeta.get("family_id") or sid).strip() or sid,
            eff_ctx,
        )
        fam_name = sanitize_text(
            str(fam_cfg.get("family_name") or rec.get("family_name") or smeta.get("family_name") or dname).strip()
            or dname,
            eff_ctx,
        )
        fam_desc = sanitize_text(
            str(fam_cfg.get("family_desc") or rec.get("family_desc") or smeta.get("family_desc") or "").strip(),
            eff_ctx,
        )
        var_label = sanitize_text(
            str(fam_cfg.get("variant_label") or rec.get("variant_label") or smeta.get("variant_label") or dname).strip()
            or dname,
            eff_ctx,
        )
        is_ext = _coerce_bool_opt(fam_cfg.get("is_extension"))
        if is_ext is None:
            is_ext = _coerce_bool_opt(rec.get("is_extension"))
        if is_ext is None:
            is_ext = _coerce_bool_opt(smeta.get("is_extension"))
        if is_ext is None:
            is_ext = False

        var_order = _opt_int(fam_cfg.get("variant_order"))
        if var_order is None:
            var_order = _opt_int(rec.get("variant_order"))
        if var_order is None:
            var_order = _opt_int(smeta.get("variant_order"))

        cat_raw = _resolve_strategy_category(
            explicit_category=fam_cfg.get("category") or rec.get("strategy_category"),
            strategy_meta=smeta,
            strategy_id=sid,
        )
        cat_code, cat_label, _ = resolve_category_display(cat_raw, custom_labels=custom_labels)
        cat_label = sanitize_text(cat_label, eff_ctx)

        sver = rec.get("strategy_version") or smeta.get("version")
        mode_raw = str(rec.get("mode") or "")
        mode_lbl = _MODE_LABELS.get(mode_raw, mode_raw)
        exec_price_mode = str(rec.get("execution_price_mode") or "")
        sub_parts = [sid]
        if sver:
            sub_parts.append(f"v{sver}")
        if mode_lbl:
            sub_parts.append(mode_lbl)

        rec_params = dict(rec.get("params")) if isinstance(rec.get("params"), Mapping) else {}
        meta_params = dict(smeta.get("params")) if isinstance(smeta.get("params"), Mapping) else {}
        merged_params = {**meta_params, **rec_params}
        pref_bench = _extract_preferred_benchmark_code(rec_params, meta_params)

        pb = _pick_primary_benchmark(rec.get("benchmarks") or (), preferred_code=pref_bench)
        ex_ann = _opt_float(pb.get("excess_annualized_return_pct")) if pb else None
        pb_name = sanitize_text(str(pb.get("name") or pb.get("board_code") or ""), eff_ctx) if pb else None
        pb_ir = _opt_float(pb.get("information_ratio")) if pb else None
        ex_sub = ""
        if pb is not None:
            ir_s = _fmt_num(pb_ir, 2, signed=True)
            ex_sub = f"相对 {pb_name} · IR {ir_s}"

        st_rec = stress_map.get(raw_bid or bid)
        slip_bps = _extract_slippage_bps(rec)
        st_val: float | None = None
        st_tot: float | None = None
        st_slip: float | None = None
        st_href: str | None = None
        st_fn: str | None = None
        st_bid: str | None = None
        if st_rec is not None:
            st_ann = _extract_metric_float(st_rec, "annualized_return_pct")
            st_tot = _extract_metric_float(st_rec, "total_return_pct")
            st_slip = _extract_slippage_bps(st_rec)
            st_bid_raw = str(st_rec.get("backtest_id") or "").strip()
            st_bid = sanitize_text(st_bid_raw, eff_ctx) if st_bid_raw else None
            if st_bid_raw:
                st_rep_fn = _match_report_filename(st_bid_raw, bt_exact, bt_all_html)
                if st_rep_fn is not None:
                    st_fn = st_rep_fn
                    st_href = rel_href(eff_hub_dir, bt_rep_dir / st_rep_fn)
            if st_ann is not None:
                st_val = st_ann
                st_disp = f"年化 {_fmt_num(st_val, 2, signed=True, suffix='%')}"
                st_sub = (
                    f"2×滑点({_fmt_num(st_slip, 0)}bp) · 累计 {_fmt_num(st_tot, 1, signed=True, suffix='%')}"
                )
            else:
                st_disp = f"{slip_bps:.0f}bp 单倍" if slip_bps is not None else "单倍口径"
                st_sub = "未单独 2× 压测"
        else:
            st_disp = f"{slip_bps:.0f}bp 单倍" if slip_bps is not None else "单倍口径"
            st_sub = "未单独 2× 压测"

        rep_fn = _match_report_filename(bid, bt_exact, bt_all_html)
        rep_href: str | None = None
        if rep_fn is not None:
            rep_href = rel_href(eff_hub_dir, bt_rep_dir / rep_fn)
            if rep_href is not None:
                with_report += 1

        # 兼容旧 bt_*.json 缺少或为空的 max_drawdown_recovery_days 字段时的零重算推导
        mdd_pct = _extract_metric_float(rec, "max_drawdown_pct")
        mdd_start = _extract_metric_str(rec, "max_drawdown_start")
        mdd_end = _extract_metric_str(rec, "max_drawdown_end")
        mdd_rec_days = _extract_metric_int(rec, "max_drawdown_recovery_days")
        max_uw_days = _extract_metric_int(rec, "max_underwater_days")
        raw_nav_for_dd = raw.get("nav_series")
        if (
            (mdd_rec_days is None or max_uw_days is None)
            and isinstance(raw_nav_for_dd, Sequence)
            and raw_nav_for_dd
        ):
            raw_init_cash = _opt_float(raw.get("initial_cash_cents")) or (
                _opt_float(raw["metrics"].get("initial_cash_cents"))
                if isinstance(raw.get("metrics"), Mapping)
                else None
            )
            d_s, d_e, d_rec, d_uw, _d_rec_date = _derive_drawdown_stats_from_nav(
                raw_nav_for_dd,
                raw_init_cash,
            )
            if mdd_start is None:
                mdd_start = d_s
            if mdd_end is None:
                mdd_end = d_e
            if mdd_rec_days is None:
                mdd_rec_days = d_rec
            if max_uw_days is None:
                max_uw_days = d_uw

        ann_ret = _extract_metric_float(rec, "annualized_return_pct")
        tot_ret = _extract_metric_float(rec, "total_return_pct")
        sharpe_v = _extract_metric_float(rec, "sharpe_ratio")
        turnover_pct = _extract_metric_float(rec, "bilateral_annualized_turnover_pct")
        tdays = _opt_int(rec.get("trading_days"))

        row_metrics_sum = {
            "ann_return_pct": ann_ret,
            "max_drawdown_pct": mdd_pct,
            "sharpe_ratio": sharpe_v,
            "excess_ann_pct": ex_ann,
            "information_ratio": pb_ir,
            "bilateral_annualized_turnover_pct": turnover_pct,
            "stress_2x_ann_pct": st_val,
            "max_drawdown_recovery_days": mdd_rec_days,
            "max_underwater_days": max_uw_days,
            "has_recovery_info": mdd_pct is not None,
        }
        row_spec = build_strategy_spec_card(
            subject_label=f"{fam_name} · {var_label}" if fam_name != var_label else var_label,
            params=rec_params,
            strategy_meta=smeta,
            family_config=fam_cfg,
            metrics_summary=row_metrics_sum,
            execution_price_mode=exec_price_mode,
            mode=mode_raw,
            source_kind="backtest",
            is_extension=is_ext,
            ctx=eff_ctx,
        )
        v_diffs = tuple(
            dict.fromkeys(
                (
                    *_extract_note_tuple(fam_cfg.get("variant_diff"), eff_ctx),
                    *_extract_note_tuple(fam_cfg.get("research_note"), eff_ctx),
                    *_extract_note_tuple(smeta.get("research_note"), eff_ctx),
                )
            )
        )
        man_cons_row = tuple(
            dict.fromkeys(
                (
                    *_extract_note_tuple(fam_cfg.get("cons"), eff_ctx),
                    *_extract_note_tuple(smeta.get("cons"), eff_ctx),
                    *_extract_note_tuple(fam_cfg.get("banned_scope"), eff_ctx),
                    *_extract_note_tuple(smeta.get("banned_scope"), eff_ctx),
                )
            )
        )
        if not man_cons_row:
            _, fb_c = _fallback_pros_cons_from_metrics(row_metrics_sum)
            man_cons_row = tuple(sanitize_text(x, eff_ctx) for x in fb_c)

        s_desc = sanitize_text(str(smeta.get("description") or "").strip(), eff_ctx)
        s_factors = tuple(
            sanitize_text(str(f).strip(), eff_ctx)
            for f in (smeta.get("factors") or ())
            if isinstance(f, str) and str(f).strip()
        )

        raw_rows.append(
            BacktestHubRow(
                record_id=bid,
                source_kind="backtest",
                strategy_id=sid,
                display_name=dname,
                subtitle=" · ".join(sub_parts),
                category_code=cat_code,
                category_label=cat_label,
                date_range=f"{rec.get('start_date') or '—'} ~ {rec.get('end_date') or '—'}",
                date_sub=f"{tdays} 交易日" if tdays else exec_price_mode,
                ann_return_pct=ann_ret,
                ann_return_sub=f"换手 {_fmt_num(turnover_pct, 0, suffix='%')}"
                if turnover_pct is not None
                else "",
                total_return_pct=tot_ret,
                sharpe_ratio=sharpe_v,
                max_drawdown_pct=mdd_pct,
                excess_ann_pct=ex_ann,
                excess_sub=ex_sub,
                stress_2x_value=st_val,
                stress_2x_display=st_disp,
                stress_2x_sub=st_sub,
                verdict_badge=None,
                created_at=str(rec.get("generated_at") or ""),
                report_href=rep_href,
                report_filename=rep_fn,
                family_id=fam_id,
                family_name=fam_name,
                family_desc=fam_desc,
                variant_label=var_label,
                is_extension=is_ext,
                variant_order=var_order,
                sortino_ratio=_extract_metric_float(rec, "sortino_ratio"),
                calmar_ratio=_extract_metric_float(rec, "calmar_ratio"),
                max_drawdown_start=mdd_start,
                max_drawdown_end=mdd_end,
                max_drawdown_recovery_days=mdd_rec_days,
                max_underwater_days=max_uw_days,
                bilateral_annualized_turnover_pct=turnover_pct,
                slippage_bps=slip_bps,
                stress_2x_total_return_pct=st_tot,
                stress_2x_slippage_bps=st_slip,
                stress_2x_href=st_href,
                stress_2x_record_id=st_bid,
                primary_benchmark_name=pb_name or None,
                information_ratio=pb_ir,
                mode=mode_raw,
                mode_label=mode_lbl,
                execution_price_mode=exec_price_mode,
                params=merged_params,
                verdict_status=row_spec.verdict_status,
                verdict_badge_cls=row_spec.verdict_badge_cls,
                spec_card=row_spec,
                variant_diff_notes=v_diffs,
                variant_cons_notes=man_cons_row,
                strategy_desc=s_desc,
                strategy_factors=s_factors,
                trading_days=tdays,
                stress_2x_filename=st_fn,
            )
        )

    # 2. 多因子合成研究方案（mfstudy_*.json，原生归属 multifactor 下的「多因子合成研究方案」家族）
    mf_cat_code, mf_cat_label, _ = resolve_category_display(
        NATIVE_MULTIFACTOR_CATEGORY,
        custom_labels=custom_labels,
    )
    mf_cat_label = sanitize_text(mf_cat_label, eff_ctx)
    for raw in multifactor_studies:
        if not isinstance(raw, Mapping):
            continue
        rec = sanitize_data(_strip_sensitive_keys(dict(raw)), eff_ctx)
        study_id = str(rec.get("study_id") or "").strip()
        scheme_id = str(rec.get("scheme_id") or "").strip()
        if not study_id or not scheme_id:
            continue
        mf_count += 1
        scheme_name = sanitize_text(str(rec.get("scheme_name") or scheme_id), eff_ctx)
        verdict = str(rec.get("verdict") or "").strip().lower()
        v_badge = _MF_VERDICT_BADGES.get(verdict)

        fam_cfg = _resolve_family_config_for_record(
            family_cfgs,
            record_id=study_id,
            strategy_id=scheme_id,
            explicit_family_id="multifactor_studies",
        )
        fam_cfg_by_rid[study_id] = fam_cfg
        fam_id = sanitize_text(str(fam_cfg.get("family_id") or "multifactor_studies").strip(), eff_ctx)
        fam_name = sanitize_text(str(fam_cfg.get("family_name") or "多因子合成研究方案").strip(), eff_ctx)
        fam_desc = sanitize_text(
            str(fam_cfg.get("family_desc") or "隔离研究通道的多因子合成与消融验证草案").strip(),
            eff_ctx,
        )
        var_label = sanitize_text(str(fam_cfg.get("variant_label") or scheme_name).strip(), eff_ctx)
        is_ext = _coerce_bool_opt(fam_cfg.get("is_extension")) or False
        var_order = _opt_int(fam_cfg.get("variant_order"))

        reb_n = _opt_int(rec.get("rebalance_every_n_days")) or 1
        top_n = _opt_int(rec.get("top_n")) or 50
        buf_n = _opt_int(rec.get("buffer_size"))
        max_ind = _opt_int(rec.get("max_per_industry"))
        sub_txt = f"{scheme_id} · 每 {reb_n} 日 · Top {top_n}"

        t_start = str(rec.get("train_start") or "")
        te_start = str(rec.get("test_start") or "")
        te_end = str(rec.get("test_end") or "")
        date_range = f"{t_start or te_start or '—'} ~ {te_end or '—'}"
        date_sub = f"OOS: {te_start} ~ {te_end}" if (te_start and te_end) else "样本外验证"

        oos_ann = _opt_float(rec.get("oos_1x_ann_ret_pct"))
        full_ann = _opt_float(rec.get("full_1x_ann_ret_pct"))
        eff_ann = oos_ann if oos_ann is not None else full_ann
        ann_sub_parts: list[str] = []
        if oos_ann is not None and full_ann is not None:
            ann_sub_parts.append(f"全周期 {full_ann:+.2f}%")
        elif oos_ann is not None:
            ann_sub_parts.append("OOS 1x")
        elif full_ann is not None:
            ann_sub_parts.append("全周期 1x")

        full_tot = _opt_float(rec.get("full_1x_total_ret_pct"))
        oos_tot = _opt_float(rec.get("oos_1x_total_ret_pct"))
        eff_tot = full_tot if full_tot is not None else oos_tot

        ex1 = _opt_float(rec.get("oos_1x_excess_ann_pct"))
        ir1 = _opt_float(rec.get("oos_1x_ir"))
        ex_sub = f"OOS 1x · IR {_fmt_num(ir1, 2, signed=True)}" if (ex1 is not None or ir1 is not None) else ""

        ex2 = _opt_float(rec.get("oos_2x_excess_ann_pct"))
        ir2 = _opt_float(rec.get("oos_2x_ir"))
        if ex2 is not None:
            st_disp = f"超额 {ex2:+.2f}%"
            st_sub = f"OOS 2x · IR {_fmt_num(ir2, 2, signed=True)}"
        else:
            st_disp = "—"
            st_sub = "无 2x 压测"

        rep_fn = _match_report_filename(study_id, mf_exact, mf_all_html)
        rep_href = None
        if rep_fn is not None:
            rep_href = rel_href(eff_hub_dir, mf_rep_dir / rep_fn)
            if rep_href is not None:
                with_report += 1

        mf_params: dict[str, Any] = {
            "top_n": top_n,
            "rebalance_every_n_days": reb_n,
        }
        if buf_n is not None:
            mf_params["buffer_size"] = buf_n
        if max_ind is not None:
            mf_params["max_per_industry"] = max_ind
        mf_mdd = _opt_float(rec.get("oos_1x_mdd_pct"))
        mf_sharpe = _opt_float(rec.get("oos_1x_sharpe"))
        mf_turn = _opt_float(rec.get("oos_bilateral_turnover_pct"))
        mf_uw = _opt_int(rec.get("oos_1x_underwater_days"))
        mf_metrics_sum = {
            "ann_return_pct": eff_ann,
            "max_drawdown_pct": mf_mdd,
            "sharpe_ratio": mf_sharpe,
            "excess_ann_pct": ex1,
            "information_ratio": ir1,
            "bilateral_annualized_turnover_pct": mf_turn,
            "max_underwater_days": mf_uw,
            "has_recovery_info": False,
        }
        mf_spec = build_strategy_spec_card(
            subject_label=f"{fam_name} · {var_label}",
            params=mf_params,
            family_config=fam_cfg,
            metrics_summary=mf_metrics_sum,
            execution_price_mode=str(rec.get("execution_price_mode") or "open"),
            mode="panel_buffered",
            source_kind="multifactor_study",
            verdict_code=verdict,
            is_extension=is_ext,
            ctx=eff_ctx,
        )
        mf_cons = tuple(
            dict.fromkeys(
                (
                    *_extract_note_tuple(fam_cfg.get("cons"), eff_ctx),
                    *_extract_note_tuple(fam_cfg.get("banned_scope"), eff_ctx),
                )
            )
        )
        if not mf_cons:
            _, fb_c = _fallback_pros_cons_from_metrics(mf_metrics_sum)
            mf_cons = tuple(sanitize_text(x, eff_ctx) for x in fb_c)

        raw_rows.append(
            BacktestHubRow(
                record_id=study_id,
                source_kind="multifactor_study",
                strategy_id=scheme_id,
                display_name=scheme_name,
                subtitle=sub_txt,
                category_code=mf_cat_code,
                category_label=mf_cat_label,
                date_range=date_range,
                date_sub=date_sub,
                ann_return_pct=eff_ann,
                ann_return_sub=" · ".join(ann_sub_parts),
                total_return_pct=eff_tot,
                sharpe_ratio=mf_sharpe,
                max_drawdown_pct=mf_mdd,
                excess_ann_pct=ex1,
                excess_sub=ex_sub,
                stress_2x_value=ex2,
                stress_2x_display=st_disp,
                stress_2x_sub=st_sub,
                verdict_badge=v_badge,
                created_at=str(rec.get("created_at") or ""),
                report_href=rep_href,
                report_filename=rep_fn,
                family_id=fam_id,
                family_name=fam_name,
                family_desc=fam_desc,
                variant_label=var_label,
                is_extension=is_ext,
                variant_order=var_order,
                sortino_ratio=_opt_float(rec.get("oos_1x_sortino")),
                calmar_ratio=_opt_float(rec.get("oos_1x_calmar")),
                max_underwater_days=mf_uw,
                bilateral_annualized_turnover_pct=mf_turn,
                primary_benchmark_name="全收益基准" if (ex1 is not None or ir1 is not None) else None,
                information_ratio=ir1,
                mode="panel_buffered",
                mode_label="多因子研究",
                execution_price_mode=str(rec.get("execution_price_mode") or "open"),
                params=mf_params,
                verdict_status=mf_spec.verdict_status,
                verdict_badge_cls=mf_spec.verdict_badge_cls,
                spec_card=mf_spec,
                variant_diff_notes=tuple(
                    dict.fromkeys(
                        (
                            *_extract_note_tuple(fam_cfg.get("variant_diff"), eff_ctx),
                            *_extract_note_tuple(fam_cfg.get("research_note"), eff_ctx),
                        )
                    )
                ),
                variant_cons_notes=mf_cons,
                strategy_desc=sanitize_text(str(rec.get("verdict_summary") or "").strip(), eff_ctx),
            )
        )

    # 3. 按策略家族分组，统一每家族唯一主分类与家族标题/副标题，家族内按 variant_order 排定核心与拓展行
    grouped_map: dict[str, list[BacktestHubRow]] = defaultdict(list)
    for row in raw_rows:
        fid = row.family_id or row.strategy_id or row.record_id
        grouped_map[fid].append(row)

    family_groups: list[BacktestHubFamilyGroup] = []
    unified_rows: list[BacktestHubRow] = []

    for fid, f_rows in grouped_map.items():
        fam_cat_code, fam_cat_label = _resolve_family_unified_category(
            fid,
            f_rows,
            family_cfgs=family_cfgs,
            custom_labels=custom_labels,
            ctx=eff_ctx,
        )
        fam_direct = family_cfgs.get(fid) if isinstance(family_cfgs.get(fid), Mapping) else {}
        core_first = [r for r in f_rows if not r.is_extension] or f_rows
        fam_name = sanitize_text(
            str(fam_direct.get("family_name") or "").strip()
            or next((r.family_name for r in core_first if r.family_name), "")
            or core_first[0].display_name,
            eff_ctx,
        )
        fam_desc = sanitize_text(
            str(fam_direct.get("family_desc") or "").strip()
            or next((r.family_desc for r in core_first if r.family_desc), "")
            or next((r.family_desc for r in f_rows if r.family_desc), ""),
            eff_ctx,
        )

        norm_rows = [
            replace(
                r,
                family_id=fid,
                family_name=fam_name,
                family_desc=fam_desc,
                category_code=fam_cat_code,
                category_label=fam_cat_label,
                variant_label=r.variant_label or r.display_name,
            )
            for r in f_rows
        ]

        def _sort_variants(items: list[BacktestHubRow]) -> list[BacktestHubRow]:
            items.sort(key=lambda r: (r.created_at, r.record_id), reverse=True)
            items.sort(key=lambda r: (r.variant_order is None, r.variant_order if r.variant_order is not None else 0))
            return items

        core_rows = _sort_variants([r for r in norm_rows if not r.is_extension])
        ext_rows = _sort_variants([r for r in norm_rows if r.is_extension])
        all_norm = core_rows + ext_rows
        unified_rows.extend(all_norm)

        metric_pool = core_rows or ext_rows
        ann_vals = [r.ann_return_pct for r in metric_pool if r.ann_return_pct is not None]
        sh_vals = [r.sharpe_ratio for r in metric_pool if r.sharpe_ratio is not None]
        ex_vals = [r.excess_ann_pct for r in metric_pool if r.excess_ann_pct is not None]
        mdd_vals = [abs(r.max_drawdown_pct) for r in metric_pool if r.max_drawdown_pct is not None]
        latest_ts_grp = max((r.created_at for r in all_norm if r.created_at), default="")

        # 选取家族代表主力记录，用于汇总家族级标准化名片与大分类卡片摘要
        rep_row = core_rows[0] if core_rows else (ext_rows[0] if ext_rows else None)
        rep_meta = (
            meta_by_sid.get(rep_row.strategy_id)
            if (rep_row is not None and isinstance(meta_by_sid.get(rep_row.strategy_id), Mapping))
            else {}
        )
        rep_cfg = fam_cfg_by_rid.get(rep_row.record_id, {}) if rep_row is not None else {}
        fam_card_cfg = {**rep_cfg, **fam_direct}
        fam_spec_card = build_strategy_spec_card(
            subject_label=f"{fam_name} · 策略家族统一规格",
            params=rep_row.params if rep_row is not None else {},
            strategy_meta=rep_meta,
            family_config=fam_card_cfg,
            metrics_summary=_extract_row_metrics_summary(rep_row) if rep_row is not None else None,
            execution_price_mode=rep_row.execution_price_mode if rep_row is not None else None,
            mode=rep_row.mode if rep_row is not None else None,
            source_kind=rep_row.source_kind if rep_row is not None else "backtest",
            is_extension=rep_row.is_extension if rep_row is not None else False,
            is_primary_in_family=bool(rep_row is not None and not rep_row.is_extension),
            ctx=eff_ctx,
        )

        # 提取同家族共用因子（优先核心变体交集，退化取有序并集）
        factor_lists = [r.strategy_factors for r in (core_rows or all_norm) if r.strategy_factors]
        shared_factors: tuple[str, ...] = ()
        if factor_lists:
            common = [f for f in factor_lists[0] if all(f in fl for fl in factor_lists[1:])]
            if common:
                shared_factors = tuple(dict.fromkeys(common))
            else:
                union_f = [f for fl in factor_lists for f in fl]
                shared_factors = tuple(dict.fromkeys(union_f))[:12]

        fam_page_fn = family_page_filename(fid)
        cat_page_fn = category_page_filename(fam_cat_code)
        family_groups.append(
            BacktestHubFamilyGroup(
                family_id=fid,
                family_name=fam_name,
                family_desc=fam_desc,
                category_code=fam_cat_code,
                category_label=fam_cat_label,
                core_rows=tuple(core_rows),
                extension_rows=tuple(ext_rows),
                has_backtest=any(r.source_kind == "backtest" for r in all_norm),
                has_multifactor_study=any(r.source_kind == "multifactor_study" for r in all_norm),
                best_ann_return_pct=max(ann_vals) if ann_vals else None,
                best_sharpe_ratio=max(sh_vals) if sh_vals else None,
                best_excess_ann_pct=max(ex_vals) if ex_vals else None,
                best_max_drawdown_pct=min(mdd_vals) if mdd_vals else None,
                latest_created_at=latest_ts_grp,
                family_page_filename=fam_page_fn,
                family_page_href=f"families/{fam_page_fn}",
                category_page_filename=cat_page_fn,
                spec_card=fam_spec_card,
                shared_factors=shared_factors,
                representative_row=rep_row,
            )
        )

    # 策略回测家族排在纯多因子草案家族之前，同组按最新时间倒序
    family_groups.sort(key=lambda g: g.family_id)
    family_groups.sort(key=lambda g: g.latest_created_at, reverse=True)
    family_groups.sort(key=lambda g: 0 if g.has_backtest else 1)

    unified_rows.sort(key=lambda r: (r.created_at, r.record_id), reverse=True)

    # 4. 动态聚合非空策略分类标签：严格隐藏 0 条记录的空分类（如未跑回测的内置示例分类）
    counts_by_cat: dict[str, int] = defaultdict(int)
    bt_counts_by_cat: dict[str, int] = defaultdict(int)
    for r in unified_rows:
        counts_by_cat[r.category_code] += 1
        if r.source_kind == "backtest":
            bt_counts_by_cat[r.category_code] += 1

    ordered_cats: list[str] = []
    if counts_by_cat.get(NATIVE_MULTIFACTOR_CATEGORY, 0) > 0:
        ordered_cats.append(NATIVE_MULTIFACTOR_CATEGORY)
    for cfg_cat in custom_labels.keys():
        norm_c = cfg_cat.lower() if cfg_cat.lower() in (NATIVE_MULTIFACTOR_CATEGORY, DEFAULT_STRATEGY_CATEGORY) else cfg_cat
        if norm_c not in ordered_cats and norm_c != DEFAULT_STRATEGY_CATEGORY and counts_by_cat.get(norm_c, 0) > 0:
            ordered_cats.append(norm_c)
    for c in sorted(counts_by_cat.keys()):
        if c not in ordered_cats and c != DEFAULT_STRATEGY_CATEGORY and counts_by_cat.get(c, 0) > 0:
            ordered_cats.append(c)
    if counts_by_cat.get(DEFAULT_STRATEGY_CATEGORY, 0) > 0:
        ordered_cats.append(DEFAULT_STRATEGY_CATEGORY)

    # 组装各策略分类分页与挂接其下的附属研究子页（零断链校验：目标文件存在才渲染可点击链接）
    sf_stats = factor_index_stats if isinstance(factor_index_stats, Mapping) else {}
    category_tabs: list[BacktestHubCategoryTab] = []
    for cat_key in ordered_cats:
        c_code, c_lbl, c_desc = resolve_category_display(cat_key, custom_labels=custom_labels)
        sp_cards: list[BacktestHubSubpageCard] = []
        for sp in get_category_subpages(c_code, extra_subpages=extra_subpages):
            target_file = sp.resolve_path(settings)
            href = rel_href(eff_hub_dir, target_file) if target_file.is_file() else None
            stats_txt = ""
            if sp.key == "single_factor_index" and sf_stats:
                tot_f = _opt_int(sf_stats.get("total_factors"))
                tested_f = _opt_int(sf_stats.get("tested_count"))
                rep_f = _opt_int(sf_stats.get("with_report_count"))
                if tot_f is not None:
                    stats_txt = f"因子 {tot_f} 个 · 已测 {tested_f or 0} 个 · 报告 {rep_f or 0} 份"
            elif sp.key == "multifactor_index":
                stats_txt = f"多因子研究方案 {mf_count} 份"
            sp_cards.append(
                BacktestHubSubpageCard(
                    category=c_code,
                    key=sp.key,
                    title=sanitize_text(sp.title, eff_ctx),
                    description=sanitize_text(sp.description, eff_ctx),
                    badge=sanitize_text(sp.badge, eff_ctx),
                    href=href,
                    status_note="点击进入子页" if href else "尚未生成（运行对应报告导出后自动就绪）",
                    stats_text=stats_txt,
                )
            )
        cat_page_fn = category_page_filename(c_code)
        category_tabs.append(
            BacktestHubCategoryTab(
                code=c_code,
                slug=category_slug(c_code),
                label=sanitize_text(c_lbl, eff_ctx),
                description=sanitize_text(c_desc, eff_ctx),
                count=counts_by_cat.get(c_code, 0),
                subpages=tuple(sp_cards),
                bt_count=bt_counts_by_cat.get(c_code, 0),
                category_page_filename=cat_page_fn,
                category_page_href=f"categories/{cat_page_fn}",
            )
        )

    latest_ts = max((r.created_at for r in unified_rows if r.created_at), default=None)
    return BacktestHubView(
        generated_at=gen_at,
        rows=tuple(unified_rows),
        category_tabs=tuple(category_tabs),
        total_records=len(unified_rows),
        backtest_records_count=bt_count,
        multifactor_records_count=mf_count,
        with_report_count=with_report,
        latest_created_at=latest_ts,
        family_groups=tuple(family_groups),
        folded_2x_count=folded_2x_count,
    )


# ---------------------------------------------------------------------------
# 策略家族专页（data/backtests/families/<family_id>.html）
# ---------------------------------------------------------------------------

_DIFF_SKIP_PARAM_KEYS = frozenset({"strategy_id", "backtest_id", "family_id", "variant_label"})
_RETIRED_TOKENS = ("淘汰", "归档", "停用", "废弃", "下线", "reject")


def _is_retired_status(status_text: str) -> bool:
    low = (status_text or "").strip().lower()
    return any(tok in low for tok in _RETIRED_TOKENS)


def _select_representative_variants(
    rows: Sequence[BacktestHubRow],
) -> list[tuple[BacktestHubRow, int]]:
    """按变体身份 (source_kind, strategy_id, variant_label) 去重，每个变体选最具代表性的 1 条主回测记录。"""
    buckets: dict[tuple[str, str, str], list[BacktestHubRow]] = {}
    order_keys: list[tuple[str, str, str]] = []
    for row in rows:
        key = (row.source_kind, row.strategy_id, row.variant_label or row.display_name)
        if key not in buckets:
            buckets[key] = []
            order_keys.append(key)
        buckets[key].append(row)

    selected: list[tuple[BacktestHubRow, int]] = []
    for key in order_keys:
        cands = buckets[key]
        best = max(
            cands,
            key=lambda r: (
                1 if r.report_filename else 0,
                r.trading_days or 0,
                r.created_at,
                r.record_id,
            ),
        )
        selected.append((best, max(0, len(cands) - 1)))
    return selected


def _compute_sibling_param_diffs(
    variants: Sequence[BacktestHubRow],
    ctx: SanitizeContext,
) -> dict[str, tuple[str, ...]]:
    """提取同家族多变体间存在显著差异的策略参数，自动翻译为可读中文差异条目。"""
    if len(variants) < 2:
        return {}
    all_keys: list[str] = []
    for r in variants:
        for k in r.params.keys():
            if k not in _DIFF_SKIP_PARAM_KEYS and k not in all_keys:
                all_keys.append(k)

    diff_keys: list[str] = []
    for k in all_keys:
        serialized = {
            json.dumps(r.params.get(k), ensure_ascii=False, sort_keys=True, default=str)
            for r in variants
        }
        if len(serialized) > 1:
            diff_keys.append(k)

    out: dict[str, tuple[str, ...]] = {}
    for r in variants:
        notes: list[str] = []
        for k in diff_keys:
            if k not in r.params:
                continue
            lbl, val_txt = _format_bt_param_row(k, r.params[k])
            short_lbl = lbl.split("（", 1)[0].strip() or k
            notes.append(sanitize_text(f"{short_lbl}：{val_txt}", ctx))
            if len(notes) >= 4:
                break
        if notes:
            out[r.record_id] = tuple(notes)
    return out


def _build_family_overlay_curves(
    variant_rows: Sequence[BacktestFamilyVariantRow],
    nav_curves_by_record_id: Mapping[str, Sequence[tuple[str, float]]] | None,
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], str]:
    """为同家族多变体构建同区间对齐的归一化净值与动态回撤叠加序列（离线零外链 SVG）。"""
    if not isinstance(nav_curves_by_record_id, Mapping) or len(variant_rows) < 2:
        return (), (), ""

    candidates: list[tuple[BacktestFamilyVariantRow, dict[str, float], list[str]]] = []
    for vr in variant_rows:
        raw_pts = nav_curves_by_record_id.get(vr.record_id)
        if not raw_pts:
            continue
        day_map: dict[str, float] = {}
        for item in raw_pts:
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                continue
            d = str(item[0] or "").strip()
            v = _opt_float(item[1])
            if d and v is not None and v > 1e-12:
                day_map[d] = v
        if len(day_map) >= 2:
            candidates.append((vr, day_map, sorted(day_map.keys())))
        if len(candidates) >= 6:
            break

    if len(candidates) < 2:
        return (), (), ""

    # 优先取全部可用变体的公共交易日；若公共日期不足 2 天，回退至与首位主力变体共享最多重叠日的子集
    common_days = set(candidates[0][2])
    for _, _, days in candidates[1:]:
        common_days &= set(days)

    active_cands = candidates
    if len(common_days) < 2:
        anchor_days = set(candidates[0][2])
        paired = [candidates[0]]
        for c in candidates[1:]:
            if len(anchor_days & set(c[2])) >= 2:
                paired.append(c)
        if len(paired) < 2:
            return (), (), ""
        active_cands = paired
        common_days = set(active_cands[0][2])
        for _, _, days in active_cands[1:]:
            common_days &= set(days)

    ordered_days = sorted(common_days)
    if len(ordered_days) < 2:
        return (), (), ""

    # 统一下采样索引，保证所有叠加曲线 x 轴交易日完全一致以支持同步十字线
    n_days = len(ordered_days)
    max_pts = 280
    if n_days > max_pts:
        step = max(1, (n_days - 2) // (max_pts - 2))
        sel_idx = {0, n_days - 1}
        for i in range(0, n_days, step):
            sel_idx.add(i)
        sampled_indices = sorted(sel_idx)
    else:
        sampled_indices = list(range(n_days))

    nav_series_cfg: list[dict[str, Any]] = []
    dd_series_cfg: list[dict[str, Any]] = []
    for idx, (vr, day_map, _) in enumerate(active_cands):
        base_v = day_map[ordered_days[0]]
        if base_v <= 1e-12:
            continue
        full_nav: list[tuple[str, float]] = []
        full_dd: list[tuple[str, float]] = []
        peak = 1.0
        for d in ordered_days:
            norm_v = day_map[d] / base_v
            if norm_v > peak:
                peak = norm_v
            dd_pct = ((norm_v / peak) - 1.0) * 100.0 if peak > 1e-12 else 0.0
            full_nav.append((d, round(norm_v, 6)))
            full_dd.append((d, round(dd_pct, 4)))

        ds_nav = [full_nav[i] for i in sampled_indices]
        ds_dd = [full_dd[i] for i in sampled_indices]
        color = PALETTE[idx % len(PALETTE)]
        lbl = vr.variant_label or vr.display_name
        nav_series_cfg.append(
            {
                "label": lbl,
                "short_label": lbl[:18],
                "points": ds_nav,
                "color": color,
                "dashed": vr.is_extension,
                "stroke_width": 2.3 if vr.is_primary else (1.5 if vr.is_extension else 1.9),
                "show_cum_return": True,
            }
        )
        dd_series_cfg.append(
            {
                "label": lbl,
                "short_label": lbl[:18],
                "points": ds_dd,
                "color": color,
                "dashed": vr.is_extension,
                "stroke_width": 2.0 if vr.is_primary else 1.5,
                "tooltip_format": "{:+.2f}%",
            }
        )

    if len(nav_series_cfg) < 2:
        return (), (), ""
    date_rng = f"{ordered_days[0]} ~ {ordered_days[-1]}（共同覆盖 {len(ordered_days)} 交易日）"
    return tuple(nav_series_cfg), tuple(dd_series_cfg), date_rng


def build_backtest_family_page_view(
    settings: Settings,
    group: BacktestHubFamilyGroup,
    *,
    nav_curves_by_record_id: Mapping[str, Sequence[tuple[str, float]]] | None = None,
    factor_labels: Mapping[str, str] | None = None,
    families_dir: Path | None = None,
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> BacktestFamilyPageView:
    """构建策略家族独立专页（data/backtests/families/<family_id>.html）只读脱敏视图。"""
    eff_ctx = ctx or build_sanitize_context(settings, include_account_amounts=False)
    gen_at = now or now_shanghai()
    if gen_at.tzinfo is None:
        gen_at = gen_at.replace(tzinfo=SHANGHAI)

    eff_fam_dir = (families_dir or default_backtest_families_dir(settings)).expanduser().resolve()
    bt_rep_dir = default_backtest_reports_dir(settings)
    mf_rep_dir = (settings.path("data") / "research" / "multifactor_reports").expanduser().resolve()

    core_selected = _select_representative_variants(group.core_rows)
    ext_selected = _select_representative_variants(group.extension_rows)
    all_selected = core_selected + ext_selected
    selected_rows_only = [r for r, _ in all_selected]
    param_diff_map = _compute_sibling_param_diffs(selected_rows_only, eff_ctx)

    # 基准同族标杆用于单变体相对短板提示
    best_sharpe = max((r.sharpe_ratio for r in selected_rows_only if r.sharpe_ratio is not None), default=None)
    min_mdd = min((abs(r.max_drawdown_pct) for r in selected_rows_only if r.max_drawdown_pct is not None), default=None)

    variant_rows: list[BacktestFamilyVariantRow] = []
    for idx, (row, other_cnt) in enumerate(all_selected):
        is_primary = idx == 0 and not row.is_extension
        rep_href_from_fam: str | None = None
        if row.report_filename:
            target = (
                (mf_rep_dir / row.report_filename)
                if row.source_kind == "multifactor_study"
                else (bt_rep_dir / row.report_filename)
            )
            if target.is_file():
                rep_href_from_fam = rel_href(eff_fam_dir, target)
            elif row.report_href:
                rep_href_from_fam = (
                    f"../../research/multifactor_reports/{row.report_filename}"
                    if row.source_kind == "multifactor_study"
                    else f"../reports/{row.report_filename}"
                )

        st2_href_from_fam: str | None = None
        if row.stress_2x_filename:
            st_target = bt_rep_dir / row.stress_2x_filename
            if st_target.is_file():
                st2_href_from_fam = rel_href(eff_fam_dir, st_target)
            elif row.stress_2x_href:
                st2_href_from_fam = f"../reports/{row.stress_2x_filename}"

        # 定位标签：优先人工配置，缺失时对家族首位核心变体标明主力定位
        v_status = row.verdict_status or ("衍生对照" if row.is_extension else "常规候选")
        v_badge_cls = row.verdict_badge_cls or _classify_verdict_badge(v_status)
        if is_primary and v_status.startswith("常规候选"):
            v_status = "系列核心主力（待人工确认）"
            v_badge_cls = "b-gold"
        elif row.is_extension and v_status == "衍生对照":
            v_badge_cls = "b-ext"

        # 核心差异条目（人工 variant_diff > 兄弟参数 diff > 变体独立 description）
        diff_list: list[str] = list(row.variant_diff_notes)
        p_diffs = param_diff_map.get(row.record_id) or ()
        for pd in p_diffs:
            if pd not in diff_list:
                diff_list.append(pd)
        if row.strategy_desc and row.strategy_desc != group.family_desc:
            short_sd = row.strategy_desc if len(row.strategy_desc) <= 90 else (row.strategy_desc[:87] + "…")
            if short_sd not in diff_list:
                diff_list.append(short_sd)
        if not diff_list:
            diff_list.append("家族基线版本" if len(all_selected) == 1 else f"策略标识 {row.strategy_id}")

        # 单变体缺点条目（人工 cons/banned_scope > 自动指标硬伤 > 相对同族标杆差距）
        cons_list: list[str] = list(row.variant_cons_notes)
        if len(all_selected) >= 2:
            if (
                row.max_drawdown_pct is not None
                and min_mdd is not None
                and (abs(row.max_drawdown_pct) - min_mdd) >= 8.0
                and not any("回撤" in c for c in cons_list)
            ):
                cons_list.append(
                    f"最大回撤 -{abs(row.max_drawdown_pct):.1f}%（较同族最低回撤深 {abs(row.max_drawdown_pct) - min_mdd:.1f}pp）"
                )
            if (
                row.sharpe_ratio is not None
                and best_sharpe is not None
                and (best_sharpe - row.sharpe_ratio) >= 0.3
                and not any("夏普" in c for c in cons_list)
            ):
                cons_list.append(
                    f"夏普 {row.sharpe_ratio:+.2f}（低于同族最优 {best_sharpe:+.2f}）"
                )
        if not cons_list:
            cons_list.append("未触发自动硬伤阈值（仍须结合跨周期与前向模拟核验）")

        variant_rows.append(
            BacktestFamilyVariantRow(
                record_id=row.record_id,
                source_kind=row.source_kind,
                strategy_id=row.strategy_id,
                variant_label=row.variant_label or row.display_name,
                display_name=row.display_name,
                is_extension=row.is_extension,
                is_primary=is_primary,
                verdict_status=sanitize_text(v_status, eff_ctx),
                verdict_badge_cls=v_badge_cls,
                is_retired=_is_retired_status(v_status),
                date_range=row.date_range,
                date_sub=row.date_sub,
                mode_label=row.mode_label or ("多因子研究" if row.source_kind == "multifactor_study" else "历史回测"),
                ann_return_pct=row.ann_return_pct,
                total_return_pct=row.total_return_pct,
                stress_2x_ann_pct=row.stress_2x_value,
                stress_2x_total_pct=row.stress_2x_total_return_pct,
                stress_2x_slippage_bps=row.stress_2x_slippage_bps,
                stress_2x_href=st2_href_from_fam,
                slippage_bps=row.slippage_bps,
                max_drawdown_pct=row.max_drawdown_pct,
                max_drawdown_recovery_days=row.max_drawdown_recovery_days,
                max_underwater_days=row.max_underwater_days,
                sharpe_ratio=row.sharpe_ratio,
                sortino_ratio=row.sortino_ratio,
                calmar_ratio=row.calmar_ratio,
                excess_ann_pct=row.excess_ann_pct,
                primary_benchmark_name=row.primary_benchmark_name,
                information_ratio=row.information_ratio,
                bilateral_annualized_turnover_pct=row.bilateral_annualized_turnover_pct,
                diff_notes=tuple(diff_list[:4]),
                cons_notes=tuple(cons_list[:3]),
                report_href=rep_href_from_fam,
                report_filename=row.report_filename,
                other_runs_count=other_cnt,
            )
        )

    fl_map = factor_labels if isinstance(factor_labels, Mapping) else {}
    factor_items = tuple(
        (fid_f, sanitize_text(str(fl_map.get(fid_f) or _BUILTIN_FACTOR_LABELS.get(fid_f) or fid_f), eff_ctx))
        for fid_f in group.shared_factors
    )
    nav_ov, dd_ov, ov_rng = _build_family_overlay_curves(variant_rows, nav_curves_by_record_id)
    cat_fn = group.category_page_filename or category_page_filename(group.category_code)
    fam_spec = group.spec_card or build_strategy_spec_card(
        subject_label=f"{group.family_name} · 策略家族统一规格",
        ctx=eff_ctx,
    )

    return BacktestFamilyPageView(
        family_id=group.family_id,
        family_name=group.family_name,
        family_desc=group.family_desc,
        category_code=group.category_code,
        category_label=group.category_label,
        category_page_href=f"../categories/{cat_fn}",
        generated_at=gen_at,
        spec_card=fam_spec,
        shared_factors=group.shared_factors,
        factor_display_items=factor_items,
        core_count=len(core_selected),
        extension_count=len(ext_selected),
        total_runs_count=len(group.all_rows),
        variants=tuple(variant_rows),
        nav_overlay_series=nav_ov,
        dd_overlay_series=dd_ov,
        overlay_date_range=ov_rng,
    )


def render_backtest_family_page_html(
    view: BacktestFamilyPageView,
    *,
    include_site_nav: bool = True,
    home_href: str | None = None,
    backtest_href: str | None = None,
    paper_href: str | None = None,
) -> str:
    """渲染策略家族独立专页 HTML（统一标准化名片 + 全变体优缺点横评总表 + 可选净值/回撤叠加 SVG）。"""
    eff_home = home_href or "../../../index.html"
    eff_bt = backtest_href or "../index.html"
    nav_html = (
        render_site_nav(
            "../../../",
            active="backtest",
            breadcrumbs=(
                ("总览入口", eff_home),
                ("历史回测中心", eff_bt),
                (view.category_label, view.category_page_href),
                (view.family_name, None),
            ),
            extra_links=(
                (f"← 返回大分类：{view.category_label}", view.category_page_href),
                ("历史回测中心", eff_bt),
            ),
            home_href=home_href,
            backtest_href=backtest_href,
            paper_href=paper_href,
        )
        if include_site_nav
        else ""
    )

    spec_card_html = render_strategy_spec_card(view.spec_card)

    # 家族共享核心原理 + 共用因子
    principle_parts: list[str] = []
    if view.family_desc:
        principle_parts.append(f'<div class="family-principles"><b>家族核心原理：</b>{_esc(view.family_desc)}</div>')
    else:
        principle_parts.append(
            '<div class="family-principles"><b>家族核心原理：</b>暂未在 <code>config.toml [strategy_families]</code> '
            '中补充家族总述，以下直接展示各变体的客观回测指标与参数差异对照。</div>'
        )
    if view.factor_display_items:
        f_badges = "".join(
            f'<span class="badge b-pub" title="{_esc(fid_f)}">{_esc(lbl)} '
            f'<code style="background:transparent;border:none;padding:0;color:inherit;font-size:.85em">({_esc(fid_f)})</code></span>'
            if lbl != fid_f
            else f'<span class="badge b-pub">{_esc(fid_f)}</span>'
            for fid_f, lbl in view.factor_display_items
        )
        principle_parts.append(
            '<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:6px">'
            '<span class="small muted"><b>共用因子框架：</b></span>'
            f'{f_badges}</div>'
        )

    # 同家族全变体横向对比总表（核心 + 衍生对照 + 淘汰全部可见）
    tr_html_list: list[str] = []
    for vr in view.variants:
        row_cls = "row-retired" if vr.is_retired else ("ext-row" if vr.is_extension else "core-row")
        name_el = (
            f'<a class="variant-link" href="{_esc(vr.report_href)}">{_esc(vr.variant_label)}</a>'
            if vr.report_href
            else f"<b>{_esc(vr.variant_label)}</b>"
        )
        badges: list[str] = [
            f'<span class="badge {_esc(vr.verdict_badge_cls)}">{_esc(vr.verdict_status)}</span>'
        ]
        if vr.is_extension and "衍生" not in vr.verdict_status and "对照" not in vr.verdict_status:
            badges.append('<span class="badge b-ext">衍生对照</span>')
        if vr.source_kind == "multifactor_study":
            badges.append('<span class="badge b-pub">多因子草案</span>')
        other_note = f" · 另有 {vr.other_runs_count} 份历史归档" if vr.other_runs_count > 0 else ""
        c1 = (
            f'<td class="cell-variant" title="{_esc(vr.record_id)}">'
            f'{name_el} {" ".join(badges)}'
            f'<div class="sub-note"><code>{_esc(vr.strategy_id)}</code>{_esc(other_note)}</div>'
            '</td>'
        )
        c2 = (
            f'<td class="small"><b>{_esc(vr.date_range)}</b>'
            f'<div class="sub-note">{_esc(vr.mode_label)}'
            + (f" · {_esc(vr.date_sub)}" if vr.date_sub else "")
            + '</div></td>'
        )

        # 收益率（1× / 2×）
        if vr.source_kind == "multifactor_study":
            ret_main = f"OOS年化 <b>{_fmt_pct_span(vr.ann_return_pct)}</b> · 累计 {_fmt_pct_span(vr.total_return_pct, 1)}"
            ret_sub = (
                f'<div class="sub-note">2×压测: OOS超额 {_esc(_fmt_num(vr.stress_2x_ann_pct, 2, signed=True, suffix="%"))}</div>'
                if vr.stress_2x_ann_pct is not None
                else '<div class="sub-note">无 2× 压测</div>'
            )
        else:
            ret_main = f"年化 <b>{_fmt_pct_span(vr.ann_return_pct)}</b> · 累计 {_fmt_pct_span(vr.total_return_pct, 1)}"
            if vr.stress_2x_ann_pct is not None:
                slip2 = f"{vr.stress_2x_slippage_bps:.0f}bp" if vr.stress_2x_slippage_bps is not None else "2×"
                tot2 = (
                    f" · 累计 {_fmt_num(vr.stress_2x_total_pct, 1, signed=True, suffix='%')}"
                    if vr.stress_2x_total_pct is not None
                    else ""
                )
                st_txt = f"2×滑点({slip2}): 年化 {_fmt_num(vr.stress_2x_ann_pct, 2, signed=True, suffix='%')}{tot2}"
                if vr.stress_2x_href:
                    ret_sub = (
                        f'<div class="sub-note"><a class="stress-link" href="{_esc(vr.stress_2x_href)}">'
                        f'{_esc(st_txt)}</a></div>'
                    )
                else:
                    ret_sub = f'<div class="sub-note">{_esc(st_txt)}</div>'
            else:
                slip1 = f"1×({vr.slippage_bps:.0f}bp)" if vr.slippage_bps is not None else "1×口径"
                ret_sub = f'<div class="sub-note">{_esc(slip1)} · 未单独 2× 压测</div>'
        c3 = f'<td class="num">{ret_main}{ret_sub}</td>'

        # 最大回撤（含修复 / 最长水下）
        dd_parts: list[str] = []
        if vr.source_kind == "backtest" and vr.max_drawdown_pct is not None:
            if vr.max_drawdown_recovery_days is not None:
                dd_parts.append(
                    "无回撤"
                    if vr.max_drawdown_recovery_days == 0 and abs(vr.max_drawdown_pct) < 1e-9
                    else f"修复 {vr.max_drawdown_recovery_days} 日"
                )
            else:
                dd_parts.append("期末未修复")
        if vr.max_underwater_days is not None:
            dd_parts.append(f"最长水下 {vr.max_underwater_days} 日")
        dd_sub = f'<div class="sub-note">{_esc(" · ".join(dd_parts))}</div>' if dd_parts else ""
        c4 = f'<td class="num"><b>{_esc(_fmt_drawdown_pct(vr.max_drawdown_pct))}</b>{dd_sub}</td>'

        # 夏普 / 索提诺 / 卡玛
        c5 = (
            f'<td class="num"><b>夏普 {_esc(_fmt_num(vr.sharpe_ratio, 2, signed=True))}</b>'
            f'<div class="sub-note">索提诺 {_esc(_fmt_num(vr.sortino_ratio, 2, signed=True))} · '
            f'卡玛 {_esc(_fmt_num(vr.calmar_ratio, 2, signed=True))}</div></td>'
        )

        # 相对基准超额 / IR / 双边换手
        ex_parts: list[str] = []
        if vr.primary_benchmark_name:
            ex_parts.append(vr.primary_benchmark_name)
        if vr.information_ratio is not None:
            ex_parts.append(f"IR {_fmt_num(vr.information_ratio, 2, signed=True)}")
        if vr.bilateral_annualized_turnover_pct is not None:
            ex_parts.append(f"换手 {_fmt_num(vr.bilateral_annualized_turnover_pct, 0, suffix='%')}")
        c6 = (
            f'<td class="num"><b>{_fmt_pct_span(vr.excess_ann_pct)}</b>'
            + (f'<div class="sub-note">{_esc(" · ".join(ex_parts))}</div>' if ex_parts else "")
            + '</td>'
        )

        # 核心差异与单变体缺点
        diff_txt = "；".join(vr.diff_notes)
        cons_txt = "；".join(vr.cons_notes)
        c7 = (
            '<td class="variant-diff-list">'
            f'<div><span class="variant-diff-tag">差异：</span>{_esc(diff_txt)}</div>'
            f'<div style="margin-top:3px"><span class="variant-con-tag">短板：</span>{_esc(cons_txt)}</div>'
            '</td>'
        )

        # 操作链接
        c8 = (
            f'<td><a class="report-link" href="{_esc(vr.report_href)}">查看详报 →</a></td>'
            if vr.report_href
            else '<td><span class="badge b-muted">未导出</span></td>'
        )
        tr_html_list.append(f'<tr class="{row_cls}" data-variant-id="{_esc(vr.strategy_id)}">{c1}{c2}{c3}{c4}{c5}{c6}{c7}{c8}</tr>')

    # 可选同家族净值/回撤叠加 SVG 对比图
    overlay_section = ""
    has_overlay = len(view.nav_overlay_series) >= 2
    if has_overlay:
        nav_svg = render_line_chart_svg(
            list(view.nav_overlay_series),
            width=920,
            height=295,
            title=f"同家族多变体归一化净值叠加对比（{view.overlay_date_range}，共同起点 = 1.000）",
            y_format="{:.3f}",
            ref_line=1.0,
            ref_label="共同起点 1.000",
            y_floor=0.0,
            sync_group="fam-nav-dd",
            interactive=True,
        )
        dd_svg = render_line_chart_svg(
            list(view.dd_overlay_series),
            width=920,
            height=215,
            title="同家族多变体动态水下回撤叠加对比（共同区间重新起算）",
            y_format="{:+.1f}%",
            ref_line=0.0,
            ref_label="高点 0.0%",
            sync_group="fam-nav-dd",
            interactive=True,
        )
        overlay_section = (
            '<section id="sec-family-overlay">\n'
            '  <h2><span class="num">3</span>同家族净值与动态回撤叠加对比</h2>\n'
            f'  <p class="lead">将同家族多变体对齐至共同交易日区间（{_esc(view.overlay_date_range)}）并重新归一化至 1.000，直观对比收益弹性与熊市回撤差异；虚线为衍生对照变体。</p>\n'
            f'  {nav_svg}\n'
            f'  {dd_svg}\n'
            '</section>\n'
        )

    sync_script_tag = f"<script>\n{CHART_SYNC_SCRIPT}\n</script>\n" if has_overlay else ""

    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        f"<title>{_esc(view.family_name)} · 策略家族专页</title>\n"
        f"<style>\n{_BT_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        f"{nav_html}\n"
        '<header class="hero">\n'
        '  <div class="brand">QUANT LOCAL · STRATEGY FAMILY '
        f'<span class="pill pill-cat">{_esc(view.category_label)}</span> '
        '<span class="pill pill-safe">策略家族对比专页 · 离线零外链</span></div>\n'
        f'  <h1>{_esc(view.family_name)}（<code>{_esc(view.family_id)}</code>）</h1>\n'
        '  <div class="meta">'
        f'归属大分类：<b>{_esc(view.category_label)}</b>　|　'
        f'全量变体：<b>{len(view.variants)}</b> 项（核心 <b>{view.core_count}</b> · 衍生对照 <b>{view.extension_count}</b>）　|　'
        f'纳入归档记录：<b>{view.total_runs_count}</b> 条　|　'
        f'刷新时间：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>'
        '</div>\n'
        "</header>\n"
        f"{spec_card_html}\n"
        '<section id="sec-family-principles">\n'
        '  <h2><span class="num">1</span>家族总体原理与共用框架</h2>\n'
        f'  {"".join(principle_parts)}\n'
        '</section>\n'
        '<section id="sec-family-variants">\n'
        '  <h2><span class="num">2</span>同家族全变体横向对比总表（核心变体 + 衍生对照 / 淘汰全部可见）</h2>\n'
        '  <p class="lead">每个变体选取代表性主回测记录并附带 2× 滑点压测结果，直接横向暴露参数差异、收益回撤权衡与单变体核心短板；点击右侧按钮进入对应单份因果诊断详报。</p>\n'
        '  <div class="table-wrap">\n'
        '    <table id="family-variants-table">\n'
        '      <thead><tr>\n'
        '        <th>变体名称 &amp; 定位状态</th>\n'
        '        <th>区间与口径</th>\n'
        '        <th class="num">收益率（1× / 2×）</th>\n'
        '        <th class="num">最大回撤（修复 / 水下）</th>\n'
        '        <th class="num">夏普 / 索提诺 / 卡玛</th>\n'
        '        <th class="num">超额 / IR / 双边换手</th>\n'
        '        <th>核心差异与单变体缺点</th>\n'
        '        <th>操作</th>\n'
        '      </tr></thead>\n'
        f'      <tbody>{"".join(tr_html_list)}</tbody>\n'
        '    </table>\n'
        '  </div>\n'
        '</section>\n'
        f"{overlay_section}"
        "<footer>"
        "本策略家族专页为纯单文件离线脱敏 HTML（零外链），仅聚合已落盘历史回测与公开配置元数据；不含本机绝对路径、凭据密钥与个人账户绝对资金额。<br>"
        f"家族专页 <code>{_esc(view.family_id)}</code> · 刷新时间 {_esc(_fmt_dt_str(view.generated_at))}"
        "</footer>\n"
        "</main>\n"
        f"{sync_script_tag}"
        "</body>\n"
        "</html>\n"
    )


# ---------------------------------------------------------------------------
# 策略大分类独立总览页（data/backtests/categories/<category_code>.html）
# ---------------------------------------------------------------------------


def build_backtest_category_page_view(
    settings: Settings,
    tab: BacktestHubCategoryTab,
    hub_view: BacktestHubView,
    *,
    factor_index_stats: Mapping[str, Any] | None = None,
    extra_subpages: Sequence[CategorySubpage] = (),
    categories_dir: Path | None = None,
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> BacktestCategoryPageView:
    """构建策略大分类独立总览页（data/backtests/categories/<category_code>.html）只读脱敏视图。"""
    eff_ctx = ctx or build_sanitize_context(settings, include_account_amounts=False)
    gen_at = now or hub_view.generated_at or now_shanghai()
    if gen_at.tzinfo is None:
        gen_at = gen_at.replace(tzinfo=SHANGHAI)

    eff_cat_dir = (categories_dir or default_backtest_categories_dir(settings)).expanduser().resolve()
    cat_families = tuple(g for g in hub_view.family_groups if g.category_code == tab.code)

    # 重新基于 categories/ 目录计算附属研究子页相对路径，确保零断链
    sf_stats = factor_index_stats if isinstance(factor_index_stats, Mapping) else {}
    sp_cards: list[BacktestHubSubpageCard] = []
    for sp in get_category_subpages(tab.code, extra_subpages=extra_subpages):
        target_file = sp.resolve_path(settings)
        href = rel_href(eff_cat_dir, target_file) if target_file.is_file() else None
        stats_txt = ""
        if sp.key == "single_factor_index" and sf_stats:
            tot_f = _opt_int(sf_stats.get("total_factors"))
            tested_f = _opt_int(sf_stats.get("tested_count"))
            rep_f = _opt_int(sf_stats.get("with_report_count"))
            if tot_f is not None:
                stats_txt = f"因子 {tot_f} 个 · 已测 {tested_f or 0} 个 · 报告 {rep_f or 0} 份"
        elif sp.key == "multifactor_index":
            stats_txt = f"多因子研究方案 {hub_view.multifactor_records_count} 份"
        sp_cards.append(
            BacktestHubSubpageCard(
                category=tab.code,
                key=sp.key,
                title=sanitize_text(sp.title, eff_ctx),
                description=sanitize_text(sp.description, eff_ctx),
                badge=sanitize_text(sp.badge, eff_ctx),
                href=href,
                status_note="点击进入子页" if href else "尚未生成（运行对应报告导出后自动就绪）",
                stats_text=stats_txt,
            )
        )

    fam_card_pairs = [(g.family_name, g.spec_card) for g in cat_families if g.spec_card is not None]
    cat_spec = build_category_summary_spec_card(
        tab.label,
        tab.description,
        fam_card_pairs,
        ctx=eff_ctx,
    )

    cat_rows = [r for g in cat_families for r in g.all_rows]
    bt_cnt = sum(1 for r in cat_rows if r.source_kind == "backtest")
    mf_cnt = sum(1 for r in cat_rows if r.source_kind == "multifactor_study")
    rep_cnt = sum(1 for r in cat_rows if r.report_filename)

    return BacktestCategoryPageView(
        category_code=tab.code,
        category_slug=tab.slug,
        category_label=tab.label,
        category_desc=tab.description,
        generated_at=gen_at,
        spec_card=cat_spec,
        families=cat_families,
        subpages=tuple(sp_cards),
        total_records=len(cat_rows),
        backtest_records_count=bt_cnt,
        multifactor_records_count=mf_cnt,
        with_report_count=rep_cnt,
    )


def render_backtest_category_page_html(
    view: BacktestCategoryPageView,
    *,
    include_site_nav: bool = True,
    home_href: str | None = None,
    backtest_href: str | None = None,
    paper_href: str | None = None,
) -> str:
    """渲染策略大分类独立总览页 HTML（简要统一名片 + 附属子页入口 + 策略家族卡片网格）。"""
    eff_home = home_href or "../../../index.html"
    eff_bt = backtest_href or "../index.html"
    nav_html = (
        render_site_nav(
            "../../../",
            active="backtest",
            breadcrumbs=(
                ("总览入口", eff_home),
                ("历史回测中心", eff_bt),
                (view.category_label, None),
            ),
            extra_links=(
                ("← 返回历史回测中心", eff_bt),
                ("展开本分类历史总表 →", f"{eff_bt}#{view.category_slug}"),
            ),
            home_href=home_href,
            backtest_href=backtest_href,
            paper_href=paper_href,
        )
        if include_site_nav
        else ""
    )

    spec_card_html = render_strategy_spec_card(view.spec_card, compact=True)

    # 附属研究子页入口
    subpages_html = ""
    if view.subpages:
        sp_items: list[str] = []
        for sp in view.subpages:
            action_html = (
                f'<a class="report-link" href="{_esc(sp.href)}">进入子页 →</a>'
                if sp.href
                else f'<span class="badge b-muted">{_esc(sp.status_note)}</span>'
            )
            stats_html = f'<span class="small muted">{_esc(sp.stats_text)}</span>' if sp.stats_text else "<span></span>"
            sp_items.append(
                '<div class="subpage-card">'
                f'<div class="subpage-card-title">{_esc(sp.title)} <span class="badge b-pub">{_esc(sp.badge)}</span></div>'
                f'<div class="subpage-card-desc">{_esc(sp.description)}</div>'
                f'<div class="subpage-card-foot">{stats_html}{action_html}</div>'
                '</div>'
            )
        subpages_html = (
            '<div class="subpage-panel" style="margin-bottom:16px">'
            f'<div class="subpage-head">{_esc(view.category_label)} · 附属研究子页入口</div>'
            f'<div class="subpage-grid">{"".join(sp_items)}</div>'
            '</div>\n'
        )

    # 策略家族卡片网格
    fam_cards_html: list[str] = []
    for grp in view.families:
        fam_href = f"../families/{grp.family_page_filename or family_page_filename(grp.family_id)}"
        rep = grp.representative_row
        f_card = grp.spec_card
        verdict_txt = f_card.verdict_status if f_card is not None else "策略家族"
        verdict_cls = f_card.verdict_badge_cls if f_card is not None else "b-muted"
        pool_item = f_card.item_by_key("pool_scope") if f_card is not None else None
        cons_item = f_card.item_by_key("cons_banned_scope") if f_card is not None else None
        pool_txt = pool_item.text if pool_item is not None else "未配置适用池子范围（待补充）"
        cons_txt = cons_item.text if cons_item is not None else "待补充实测容量边界与禁用边界"

        rep_ann = rep.ann_return_pct if rep is not None else grp.best_ann_return_pct
        rep_mdd = rep.max_drawdown_pct if rep is not None else grp.best_max_drawdown_pct
        rep_sh = rep.sharpe_ratio if rep is not None else grp.best_sharpe_ratio
        rep_ex = rep.excess_ann_pct if rep is not None else grp.best_excess_ann_pct
        rep_var_lbl = (rep.variant_label or rep.display_name) if rep is not None else "代表变体"
        st2_sub = (
            f"2×: {_fmt_num(rep.stress_2x_value, 1, signed=True, suffix='%')}"
            if (rep is not None and rep.source_kind == "backtest" and rep.stress_2x_value is not None)
            else "主变体年化"
        )
        rep_link_html = ""
        if rep is not None and rep.report_filename:
            rep_rel = (
                f"../../research/multifactor_reports/{rep.report_filename}"
                if rep.source_kind == "multifactor_study"
                else f"../reports/{rep.report_filename}"
            )
            rep_link_html = (
                f'<a class="small" style="color:#475569;text-decoration:none" href="{_esc(rep_rel)}">'
                f'主力详报：{_esc(rep_var_lbl)} ↗</a>'
            )
        else:
            rep_link_html = f'<span class="small muted">代表主力：{_esc(rep_var_lbl)}</span>'

        fam_desc_block = (
            f'<div class="family-card-desc">{_esc(grp.family_desc)}</div>'
            if grp.family_desc
            else f'<div class="family-card-desc muted">代表策略：{_esc(rep_var_lbl)}</div>'
        )
        fam_cards_html.append(
            f'<article class="family-card" data-family-card="{_esc(grp.family_id)}">\n'
            '  <div>\n'
            '    <div class="family-card-head">\n'
            f'      <div class="family-card-title"><a href="{_esc(fam_href)}">{_esc(grp.family_name)}</a></div>\n'
            '      <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center">'
            f'<span class="badge {_esc(verdict_cls)}">{_esc(verdict_txt)}</span>'
            f'<span class="badge b-muted">核心 {len(grp.core_rows)} · 对照 {len(grp.extension_rows)}</span>'
            '</div>\n'
            '    </div>\n'
            f'    {fam_desc_block}\n'
            '  </div>\n'
            '  <div class="family-card-metrics">\n'
            f'    <div class="fcm-item"><div class="fcm-v">{_fmt_pct_span(rep_ann)}</div><div class="fcm-k">{_esc(st2_sub)}</div></div>\n'
            f'    <div class="fcm-item"><div class="fcm-v"><span class="down">{_esc(_fmt_drawdown_pct(rep_mdd))}</span></div><div class="fcm-k">最大回撤</div></div>\n'
            f'    <div class="fcm-item"><div class="fcm-v">{_esc(_fmt_num(rep_sh, 2, signed=True))}</div><div class="fcm-k">夏普比率</div></div>\n'
            f'    <div class="fcm-item"><div class="fcm-v">{_fmt_pct_span(rep_ex)}</div><div class="fcm-k">年化超额</div></div>\n'
            '  </div>\n'
            '  <div class="family-card-spec">\n'
            f'    <div class="fcs-row"><b>1. 适用池子：</b>{_esc(pool_txt)}</div>\n'
            f'    <div class="fcs-row fcs-risk"><b>5. 核心缺点与禁用边界：</b>{_esc(cons_txt)}</div>\n'
            '  </div>\n'
            '  <div class="family-card-foot">\n'
            f'    {rep_link_html}\n'
            f'    <a class="fam-cta-primary" href="{_esc(fam_href)}">进入策略家族专页 →</a>\n'
            '  </div>\n'
            '</article>'
        )

    cards_body = (
        f'<div class="family-card-grid">{"".join(fam_cards_html)}</div>'
        if fam_cards_html
        else '<div class="empty">当前策略大分类下暂无已落盘历史回测家族。</div>'
    )

    desc_html = (
        f'<div class="meta" style="margin-top:4px;color:#e2e8f0">{_esc(view.category_desc)}</div>\n'
        if view.category_desc
        else ""
    )

    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        f"<title>{_esc(view.category_label)} · 策略大分类总览</title>\n"
        f"<style>\n{_BT_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        f"{nav_html}\n"
        '<header class="hero">\n'
        '  <div class="brand">QUANT LOCAL · STRATEGY CATEGORY '
        f'<span class="pill pill-cat">{_esc(view.category_label)}</span> '
        '<span class="pill pill-safe">大分类独立总览 · 离线零外链</span></div>\n'
        f'  <h1>{_esc(view.category_label)} · 策略大分类总览</h1>\n'
        f"{desc_html}"
        '  <div class="meta">'
        f'策略家族：<b>{len(view.families)}</b> 组　|　'
        f'策略回测记录：<b>{view.backtest_records_count}</b> 份　|　'
        f'多因子研究草案：<b>{view.multifactor_records_count}</b> 份　|　'
        f'已关联详报：<b>{view.with_report_count}</b> 份　|　'
        f'刷新时间：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>'
        '</div>\n'
        "</header>\n"
        f"{spec_card_html}\n"
        '<div class="env-grid">'
        f'<div class="env gold"><div class="v">{len(view.families)}</div><div class="k">本分类下策略家族总数</div></div>'
        f'<div class="env"><div class="v">{view.backtest_records_count}</div><div class="k">完整策略历史回测（bt_*）</div></div>'
        f'<div class="env"><div class="v">{view.with_report_count}</div><div class="k">已导出脱敏复盘详报</div></div>'
        f'<div class="env"><div class="v">{len(view.subpages)}</div><div class="k">挂接附属研究子页</div></div>'
        '</div>\n'
        f"{subpages_html}"
        '<section id="sec-category-families">\n'
        f'  <h2><span class="num">1</span>{_esc(view.category_label)} · 策略家族导览与核心优缺点对比</h2>\n'
        '  <p class="lead">每张卡片汇总该策略家族的代表主力变体关键指标、适用股票池范围及核心缺点/禁用边界；点击按钮进入策略家族专页查看全部变体横向对比。</p>\n'
        f'  {cards_body}\n'
        '</section>\n'
        "<footer>"
        "本策略大分类总览页为纯单文件离线脱敏 HTML（零外链），自动与历史回测中心、策略家族专页及单份复盘报告同步刷新。<br>"
        f"分类代码 <code>{_esc(view.category_code)}</code> · 刷新时间 {_esc(_fmt_dt_str(view.generated_at))}"
        "</footer>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


_BT_HUB_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  const tbl = document.getElementById('bt-hub-table');
  if (!tbl) return;
  const groups = Array.from(tbl.querySelectorAll('tbody.family-group'));
  const emptyTbody = document.getElementById('hub-empty-tbody');
  const emptyHint = document.getElementById('hub-empty-hint');
  const tabs = Array.from(document.querySelectorAll('[data-cat-tab]'));
  const subPanels = Array.from(document.querySelectorAll('[data-subpage-panel]'));
  const catOverviewBtns = Array.from(document.querySelectorAll('[data-cat-overview-btn]'));
  const catPageBarLbl = document.getElementById('hub-cat-page-lbl');
  const qInput = document.getElementById('hub-search');
  const includeMfChk = document.getElementById('hub-include-mf');
  const resetBtn = document.getElementById('hub-reset');
  const counter = document.getElementById('hub-count');
  const catDescEl = document.getElementById('hub-cat-desc');

  let activeCat = '';

  const groupStates = groups.map((tb) => {
    const famCell = tb.querySelector('td.cell-family');
    const catCell = tb.querySelector('td.cell-category');
    const coreRows = Array.from(tb.querySelectorAll('tr.core-row'));
    const extRows = Array.from(tb.querySelectorAll('tr.ext-row'));
    const toggleRow = tb.querySelector('tr.ext-toggle-row');
    const toggleBtn = toggleRow ? toggleRow.querySelector('.btn-ext-toggle') : null;
    return { tb, famCell, catCell, coreRows, extRows, toggleRow, toggleBtn };
  });

  const syncTabCounts = () => {
    const includeMf = !!(includeMfChk && includeMfChk.checked);
    for (const t of tabs) {
      const cntEl = t.querySelector('.tab-cnt');
      if (!cntEl) continue;
      const val = includeMf ? t.dataset.allCount : t.dataset.btCount;
      if (val !== undefined) cntEl.textContent = val;
    }
  };

  const recalcGroup = (st, q, includeMf) => {
    const tb = st.tb;
    const okCat = activeCat === '' || (tb.dataset.category || '') === activeCat;
    if (!okCat) {
      tb.hidden = true;
      return { families: 0, visibleRows: 0, collapsedExt: 0 };
    }
    const famSearch = (tb.dataset.familySearch || '').toLocaleLowerCase();
    const rowMatches = (tr) => {
      const okSrc = includeMf || tr.dataset.source === 'backtest';
      if (!okSrc) return false;
      if (!q) return true;
      const rowSearch = (tr.dataset.search || '').toLocaleLowerCase();
      return rowSearch.includes(q) || famSearch.includes(q);
    };

    const matchedCore = st.coreRows.filter(rowMatches);
    const matchedExt = st.extRows.filter(rowMatches);
    if (matchedCore.length === 0 && matchedExt.length === 0) {
      tb.hidden = true;
      return { families: 0, visibleRows: 0, collapsedExt: 0 };
    }

    tb.hidden = false;
    const coreSet = new Set(matchedCore);
    const extSet = new Set(matchedExt);
    for (const tr of st.coreRows) tr.hidden = !coreSet.has(tr);

    let isExpanded = false;
    if (st.toggleRow) {
      if (matchedExt.length === 0) {
        st.toggleRow.hidden = true;
        for (const tr of st.extRows) tr.hidden = true;
      } else {
        isExpanded = tb.dataset.extExpanded === 'true' || q !== '';
        st.toggleRow.hidden = false;
        if (st.toggleBtn) {
          const icon = isExpanded ? '▼' : '▶';
          const action = isExpanded ? '收起微调与对照拓展' : '展开微调与对照拓展';
          st.toggleBtn.textContent = icon + ' ' + action + '（' + matchedExt.length + ' 项）';
          st.toggleBtn.setAttribute('aria-expanded', isExpanded ? 'true' : 'false');
        }
        for (const tr of st.extRows) tr.hidden = !(isExpanded && extSet.has(tr));
      }
    } else {
      for (const tr of st.extRows) tr.hidden = !extSet.has(tr);
    }

    const visibleTrs = Array.from(tb.children).filter((el) => el.tagName === 'TR' && !el.hidden);
    if (visibleTrs.length > 0 && st.famCell && st.catCell) {
      const anchor = visibleTrs[0];
      if (st.famCell.parentElement !== anchor) {
        anchor.insertBefore(st.catCell, anchor.firstChild);
        anchor.insertBefore(st.famCell, anchor.firstChild);
      }
      st.famCell.rowSpan = visibleTrs.length;
      st.catCell.rowSpan = visibleTrs.length;
    }

    const visDataRows = matchedCore.length + (isExpanded ? matchedExt.length : 0);
    const collapsedExt = isExpanded ? 0 : matchedExt.length;
    return { families: 1, visibleRows: visDataRows, collapsedExt };
  };

  const applyFilter = () => {
    const q = qInput ? qInput.value.trim().toLocaleLowerCase() : '';
    const includeMf = !!(includeMfChk && includeMfChk.checked);
    syncTabCounts();
    let shownFamilies = 0;
    let shownRows = 0;
    let hiddenExt = 0;
    for (const st of groupStates) {
      const res = recalcGroup(st, q, includeMf);
      shownFamilies += res.families;
      shownRows += res.visibleRows;
      hiddenExt += res.collapsedExt;
    }
    if (emptyTbody) emptyTbody.hidden = shownFamilies > 0;
    if (emptyHint && shownFamilies === 0) {
      emptyHint.textContent = !includeMf && includeMfChk
        ? '当前筛选条件下无策略回测（bt_*）记录；可切换分类、重置检索，或勾选上方「含多因子研究草案」查看多因子消融研究方案。'
        : '当前分类或检索条件下无匹配策略记录，可点击“重置筛选”查看全部。';
    }
    if (counter) {
      let txt = '显示 ' + shownFamilies + ' 个家族 · ' + shownRows + ' 条版本';
      if (hiddenExt > 0) txt += '（另 ' + hiddenExt + ' 项拓展已折叠）';
      counter.textContent = txt;
    }
    for (const panel of subPanels) {
      const pCat = panel.dataset.subpagePanel || '';
      panel.hidden = activeCat === '' || pCat !== activeCat;
    }
    for (const btn of catOverviewBtns) {
      const bCat = btn.dataset.catOverviewBtn || '';
      const showBtn = activeCat === '' || bCat === activeCat;
      btn.hidden = !showBtn;
      btn.classList.toggle('secondary', activeCat === '');
    }
    if (catPageBarLbl) {
      catPageBarLbl.textContent = activeCat === ''
        ? '大分类独立总览页（按流派查看家族卡片与核心优缺点）：'
        : '当前分类独立总览页：';
    }
  };

  for (const st of groupStates) {
    if (!st.toggleBtn) continue;
    st.toggleBtn.addEventListener('click', () => {
      st.tb.dataset.extExpanded = st.tb.dataset.extExpanded === 'true' ? 'false' : 'true';
      applyFilter();
    });
  }

  const selectCategory = (catCode, updateHash) => {
    activeCat = catCode || '';
    let descText = '按策略家族合并大格展示所有策略回测与多版本对照，2× 滑点压测自动折叠入收益率单元格；点击左侧家族标题或按钮可进入策略家族专页对比全部变体，点击上方分类入口可进入大分类独立总览页。';
    for (const t of tabs) {
      const isAct = (t.dataset.catTab || '') === activeCat;
      t.classList.toggle('active', isAct);
      t.setAttribute('aria-selected', isAct ? 'true' : 'false');
      if (isAct && t.dataset.catDesc) descText = t.dataset.catDesc;
    }
    if (catDescEl) catDescEl.textContent = descText;
    if (updateHash && history.replaceState) {
      const targetTab = tabs.find((t) => (t.dataset.catTab || '') === activeCat);
      const slug = targetTab ? (targetTab.dataset.catSlug || 'cat-all') : 'cat-all';
      history.replaceState(null, '', '#' + slug);
    }
    applyFilter();
  };

  for (const tab of tabs) {
    tab.addEventListener('click', (ev) => {
      ev.preventDefault();
      selectCategory(tab.dataset.catTab || '', true);
    });
  }
  if (qInput) qInput.addEventListener('input', applyFilter);
  if (includeMfChk) includeMfChk.addEventListener('change', applyFilter);
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      if (qInput) qInput.value = '';
      if (includeMfChk) includeMfChk.checked = false;
      for (const st of groupStates) st.tb.dataset.extExpanded = 'false';
      selectCategory('', true);
    });
  }

  let curKey = '';
  let curDir = 'desc';
  const headers = Array.from(tbl.querySelectorAll('th.sortable'));
  const sortByHeader = (th) => {
    const key = th.dataset.sortKey || '';
    const typ = th.dataset.sortType || 'num';
    const defDir = th.dataset.defaultDir || 'desc';
    if (!key) return;
    if (curKey === key) curDir = curDir === 'desc' ? 'asc' : 'desc';
    else { curKey = key; curDir = defDir; }
    const attr = 'data-sort-' + key;
    const mult = curDir === 'asc' ? 1 : -1;
    groups.sort((a, b) => {
      const va = a.getAttribute(attr) || '';
      const vb = b.getAttribute(attr) || '';
      if (va === '' && vb === '') return 0;
      if (va === '') return 1;
      if (vb === '') return -1;
      if (typ === 'num') {
        const na = Number(va), nb = Number(vb);
        if (Number.isNaN(na) && Number.isNaN(nb)) return 0;
        if (Number.isNaN(na)) return 1;
        if (Number.isNaN(nb)) return -1;
        return (na - nb) * mult;
      }
      return va.localeCompare(vb) * mult;
    });
    for (const tb of groups) tbl.appendChild(tb);
    if (emptyTbody) tbl.appendChild(emptyTbody);
    for (const h of headers) {
      const ind = h.querySelector('.sort-ind');
      if (h === th) {
        h.setAttribute('aria-sort', curDir === 'asc' ? 'ascending' : 'descending');
        if (ind) ind.textContent = curDir === 'asc' ? '↑' : '↓';
      } else {
        h.setAttribute('aria-sort', 'none');
        if (ind) ind.textContent = '↕';
      }
    }
  };
  for (const th of headers) {
    th.addEventListener('click', () => sortByHeader(th));
    th.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); sortByHeader(th); }
    });
  }

  const syncFromHash = () => {
    const hash = decodeURIComponent((window.location.hash || '').replace(/^#/, ''));
    if (!hash || hash === 'cat-all') {
      selectCategory('', false);
      return;
    }
    const matched = tabs.find((t) => (t.dataset.catSlug || '') === hash || (t.dataset.catTab || '') === hash);
    selectCategory(matched ? (matched.dataset.catTab || '') : '', false);
  };
  window.addEventListener('hashchange', syncFromHash);
  syncFromHash();
})();
""".strip()


def _render_hub_row_cells(row: BacktestHubRow) -> str:
    """渲染历史回测中心主表第 3~8 列（版本/变体、收益率、最大回撤、风险收益、相对基准超额、报告）。"""
    # 列 3：版本 / 变体
    var_name = row.variant_label or row.display_name
    title_html = (
        f'<a class="variant-link" href="{_esc(row.report_href)}">{_esc(var_name)}</a>'
        if row.report_href
        else f"<b>{_esc(var_name)}</b>"
    )
    badges: list[str] = []
    if row.source_kind == "multifactor_study":
        badges.append('<span class="badge b-pub">多因子草案</span>')
        if row.verdict_badge:
            badges.append(f'<span class="badge {_esc(row.verdict_badge[1])}">{_esc(row.verdict_badge[0])}</span>')
    elif row.is_extension:
        badges.append('<span class="badge b-ext">拓展</span>')
    badge_html = (" " + " ".join(badges)) if badges else ""
    date_meta = f"{row.date_range} · {row.date_sub}" if row.date_sub else row.date_range
    col3 = (
        f'<td class="cell-variant" title="{_esc(row.record_id)}">'
        f"{title_html}{badge_html}"
        f'<div class="sub-note">{_esc(date_meta)}</div>'
        f"</td>"
    )

    # 列 4：收益率（1× / 2×）
    if row.source_kind == "multifactor_study":
        ret_main = f"OOS年化 <b>{_fmt_pct_span(row.ann_return_pct)}</b> · 累计 {_fmt_pct_span(row.total_return_pct, 1)}"
        if row.stress_2x_value is not None:
            ret_sub = (
                f'<div class="sub-note">2×压测: OOS超额 '
                f'{_esc(_fmt_num(row.stress_2x_value, 2, signed=True, suffix="%"))}</div>'
            )
        else:
            ret_sub = '<div class="sub-note">无 2× 压测</div>'
    else:
        ret_main = f"年化 <b>{_fmt_pct_span(row.ann_return_pct)}</b> · 累计 {_fmt_pct_span(row.total_return_pct, 1)}"
        if row.stress_2x_value is not None:
            slip2_txt = f"{row.stress_2x_slippage_bps:.0f}bp" if row.stress_2x_slippage_bps is not None else "2×"
            tot2_part = (
                f" · 累计 {_fmt_num(row.stress_2x_total_return_pct, 1, signed=True, suffix='%')}"
                if row.stress_2x_total_return_pct is not None
                else ""
            )
            st_txt = (
                f"2×滑点({slip2_txt}): 年化 "
                f"{_fmt_num(row.stress_2x_value, 2, signed=True, suffix='%')}{tot2_part}"
            )
            if row.stress_2x_href:
                ret_sub = (
                    f'<div class="sub-note"><a class="stress-link" href="{_esc(row.stress_2x_href)}" '
                    f'title="查看 2× 滑点压测详报">{_esc(st_txt)}</a></div>'
                )
            else:
                ret_sub = f'<div class="sub-note">{_esc(st_txt)}</div>'
        else:
            slip1_txt = f"1×({row.slippage_bps:.0f}bp)" if row.slippage_bps is not None else "1×口径"
            ret_sub = f'<div class="sub-note">{_esc(slip1_txt)} · 未单独 2× 压测</div>'
    col4 = f'<td class="num">{ret_main}{ret_sub}</td>'

    # 列 5：最大回撤（含修复）
    dd_main = f"<b>{_esc(_fmt_drawdown_pct(row.max_drawdown_pct))}</b>"
    dd_parts: list[str] = []
    if row.source_kind == "backtest":
        if row.max_drawdown_pct is not None:
            if row.max_drawdown_recovery_days is not None:
                if row.max_drawdown_recovery_days == 0 and abs(row.max_drawdown_pct) < 1e-9:
                    dd_parts.append("无回撤")
                else:
                    dd_parts.append(f"修复 {row.max_drawdown_recovery_days} 交易日")
            else:
                dd_parts.append("截至期末未修复")
        if row.max_underwater_days is not None:
            dd_parts.append(f"最长水下 {row.max_underwater_days} 日")
    else:
        if row.max_underwater_days is not None:
            dd_parts.append(f"最长水下 {row.max_underwater_days} 日")
        else:
            dd_parts.append("OOS 最大回撤")
    dd_sub = f'<div class="sub-note">{_esc(" · ".join(dd_parts))}</div>' if dd_parts else ""
    col5 = f'<td class="num">{dd_main}{dd_sub}</td>'

    # 列 6：风险收益指标（夏普 / 索提诺 / 卡玛）
    sh_main = f"<b>夏普 {_esc(_fmt_num(row.sharpe_ratio, 2, signed=True))}</b>"
    sh_sub = (
        f'<div class="sub-note">索提诺 {_esc(_fmt_num(row.sortino_ratio, 2, signed=True))} · '
        f'卡玛 {_esc(_fmt_num(row.calmar_ratio, 2, signed=True))}</div>'
    )
    col6 = f'<td class="num">{sh_main}{sh_sub}</td>'

    # 列 7：相对基准超额（主基准 + IR + 双边换手）
    ex_main = f"<b>{_fmt_pct_span(row.excess_ann_pct)}</b>"
    ex_parts: list[str] = []
    if row.primary_benchmark_name:
        ex_parts.append(row.primary_benchmark_name)
    if row.information_ratio is not None:
        ex_parts.append(f"IR {_fmt_num(row.information_ratio, 2, signed=True)}")
    if row.bilateral_annualized_turnover_pct is not None:
        ex_parts.append(f"换手 {_fmt_num(row.bilateral_annualized_turnover_pct, 0, suffix='%')}")
    ex_sub_txt = " · ".join(ex_parts) if ex_parts else row.excess_sub
    ex_sub = f'<div class="sub-note">{_esc(ex_sub_txt)}</div>' if ex_sub_txt else ""
    col7 = f'<td class="num">{ex_main}{ex_sub}</td>'

    # 列 8：报告入口
    col8 = (
        f'<td><a class="report-link" href="{_esc(row.report_href)}">查看详报</a></td>'
        if row.report_href
        else '<td><span class="badge b-muted">未导出</span></td>'
    )
    return col3 + col4 + col5 + col6 + col7 + col8


def render_backtest_hub_html(
    view: BacktestHubView,
    *,
    include_site_nav: bool = True,
    home_href: str | None = None,
    backtest_href: str | None = None,
    paper_href: str | None = None,
) -> str:
    """渲染主入口一「历史回测中心」（Excel 合并大格家族表 + 独立大分类入口 + 家族专页直达 + 零外链）。"""
    eff_home = home_href or "../../index.html"
    nav_html = (
        render_site_nav(
            "../../",
            active="backtest",
            breadcrumbs=(("总览入口", eff_home), ("历史回测中心", None)),
            home_href=home_href,
            backtest_href=backtest_href,
            paper_href=paper_href,
        )
        if include_site_nav
        else ""
    )

    tab_buttons: list[str] = [
        f'<a href="#cat-all" class="cat-tab active" role="tab" aria-selected="true" '
        f'data-cat-tab="" data-cat-slug="cat-all" '
        f'data-bt-count="{view.backtest_records_count}" data-all-count="{view.total_records}" '
        f'data-cat-desc="按策略家族合并大格展示所有策略回测与多版本对照，2× 滑点压测自动折叠入收益率单元格；点击左侧家族标题或按钮可进入策略家族专页对比全部变体，点击上方分类入口可进入大分类独立总览页。">'
        f'全部策略总览 <span class="tab-cnt">{view.backtest_records_count}</span></a>'
    ]
    cat_overview_btns: list[str] = []
    subpage_panels_html: list[str] = []

    for tab in view.category_tabs:
        if tab.count <= 0:
            continue
        desc_text = tab.description or f"当前分类「{tab.label}」下的全部策略历史回测记录。"
        cat_href = tab.category_page_href or f"categories/{category_page_filename(tab.code)}"
        tab_buttons.append(
            f'<a href="#{_esc(tab.slug)}" class="cat-tab" role="tab" aria-selected="false" '
            f'data-cat-tab="{_esc(tab.code)}" data-cat-slug="{_esc(tab.slug)}" '
            f'data-cat-page-href="{_esc(cat_href)}" data-cat-label="{_esc(tab.label)}" '
            f'data-bt-count="{tab.bt_count}" data-all-count="{tab.count}" '
            f'data-cat-desc="{_esc(desc_text)}">'
            f'{_esc(tab.label)} <span class="tab-cnt">{tab.bt_count}</span></a>'
        )
        cat_overview_btns.append(
            f'<a class="cat-overview-cta secondary" data-cat-overview-btn="{_esc(tab.code)}" '
            f'href="{_esc(cat_href)}">进入「{_esc(tab.label)}」独立总览页 →</a>'
        )
        if tab.subpages:
            cards: list[str] = []
            for sp in tab.subpages:
                action_html = (
                    f'<a class="report-link" href="{_esc(sp.href)}">进入子页 →</a>'
                    if sp.href
                    else f'<span class="badge b-muted">{_esc(sp.status_note)}</span>'
                )
                stats_html = f'<span class="small muted">{_esc(sp.stats_text)}</span>' if sp.stats_text else "<span></span>"
                cards.append(
                    '<div class="subpage-card">'
                    f'<div class="subpage-card-title">{_esc(sp.title)} <span class="badge b-pub">{_esc(sp.badge)}</span></div>'
                    f'<div class="subpage-card-desc">{_esc(sp.description)}</div>'
                    f'<div class="subpage-card-foot">{stats_html}{action_html}</div>'
                    '</div>'
                )
            subpage_panels_html.append(
                f'<div class="subpage-panel" data-subpage-panel="{_esc(tab.code)}" id="subpages-{_esc(tab.slug)}">'
                f'<div class="subpage-head">{_esc(tab.label)} · 附属研究子页</div>'
                f'<div class="subpage-grid">{"".join(cards)}</div>'
                '</div>'
            )

    cat_page_bar_html = (
        '<div class="cat-page-bar" id="hub-cat-page-bar">\n'
        '  <span class="cat-page-bar-lbl" id="hub-cat-page-lbl">大分类独立总览页（按流派查看家族卡片与核心优缺点）：</span>\n'
        f'  <div class="cat-page-links">{"".join(cat_overview_btns)}</div>\n'
        '</div>\n'
        if cat_overview_btns
        else ""
    )

    # 渲染按策略家族分组的 <tbody class="family-group">
    tbodies_html: list[str] = []
    for grp in view.family_groups:
        core_rows = grp.core_rows
        ext_rows = grp.extension_rows
        has_ext = len(ext_rows) > 0
        init_visible_rows = len(core_rows) + (1 if has_ext else 0)
        if init_visible_rows <= 0:
            continue

        fam_href = grp.family_page_href or f"families/{family_page_filename(grp.family_id)}"
        fam_desc_html = f'<div class="fam-desc">{_esc(grp.family_desc)}</div>' if grp.family_desc else ""
        fam_cell_html = (
            f'<td class="cell-family" rowspan="{init_visible_rows}">'
            f'<div class="fam-name"><a class="fam-link" href="{_esc(fam_href)}">{_esc(grp.family_name)}</a></div>'
            f'{fam_desc_html}'
            f'<div class="fam-actions"><a class="fam-page-btn" href="{_esc(fam_href)}">家族专页（对比全部变体）→</a></div>'
            '</td>'
        )
        cat_cell_html = (
            f'<td class="cell-category" rowspan="{init_visible_rows}">'
            f'<span class="badge b-cat">{_esc(grp.category_label)}</span></td>'
        )

        fam_search = " ".join(
            part
            for part in (grp.family_name, grp.family_id, grp.family_desc, grp.category_code, grp.category_label)
            if part
        )
        sort_ann = f"{grp.best_ann_return_pct:.8f}" if grp.best_ann_return_pct is not None else ""
        sort_mdd = f"{grp.best_max_drawdown_pct:.8f}" if grp.best_max_drawdown_pct is not None else ""
        sort_sh = f"{grp.best_sharpe_ratio:.8f}" if grp.best_sharpe_ratio is not None else ""
        sort_ex = f"{grp.best_excess_ann_pct:.8f}" if grp.best_excess_ann_pct is not None else ""

        tr_parts: list[str] = []
        merged_placed = False

        def _row_attrs(row: BacktestHubRow, row_cls: str, *, is_hidden: bool = False) -> str:
            s_blob = " ".join(
                part
                for part in (
                    grp.family_name,
                    grp.family_id,
                    row.variant_label,
                    row.display_name,
                    row.strategy_id,
                    row.record_id,
                    row.subtitle,
                    row.category_code,
                    row.category_label,
                    row.date_range,
                )
                if part
            )
            hid_attr = " hidden" if is_hidden else ""
            return (
                f'<tr class="{row_cls}" data-hub-row="1" data-record-id="{_esc(row.record_id)}" '
                f'data-strategy-id="{_esc(row.strategy_id)}" data-category="{_esc(grp.category_code)}" '
                f'data-source="{_esc(row.source_kind)}" data-extension="{"1" if row.is_extension else "0"}" '
                f'data-search="{_esc(s_blob)}"{hid_attr}>'
            )

        for row in core_rows:
            prefix = ""
            if not merged_placed:
                prefix = fam_cell_html + cat_cell_html
                merged_placed = True
            tr_parts.append(f'{_row_attrs(row, "core-row")}{prefix}{_render_hub_row_cells(row)}</tr>')

        if has_ext:
            prefix = ""
            if not merged_placed:
                prefix = fam_cell_html + cat_cell_html
                merged_placed = True
            tr_parts.append(
                f'<tr class="ext-toggle-row" data-ext-toggle-row="1">{prefix}'
                f'<td class="ext-toggle-cell" colspan="6">'
                f'<button type="button" class="btn-ext-toggle" aria-expanded="false">'
                f'▶ 展开微调与对照拓展（{len(ext_rows)} 项）</button>'
                f'</td></tr>'
            )
            for row in ext_rows:
                tr_parts.append(f'{_row_attrs(row, "ext-row", is_hidden=True)}{_render_hub_row_cells(row)}</tr>')

        tbodies_html.append(
            f'<tbody class="family-group" data-family="{_esc(grp.family_id)}" '
            f'data-category="{_esc(grp.category_code)}" data-ext-expanded="false" '
            f'data-family-search="{_esc(fam_search)}" '
            f'data-sort-family="{_esc(grp.family_name)}" '
            f'data-sort-ann="{sort_ann}" data-sort-mdd="{sort_mdd}" '
            f'data-sort-sharpe="{sort_sh}" data-sort-excess="{sort_ex}">\n'
            + "\n".join(tr_parts)
            + "\n</tbody>"
        )

    folded_note = f"（已自动折叠 {view.folded_2x_count} 份 2× 滑点伴生压测至 1× 收益率栏）" if view.folded_2x_count > 0 else ""
    bt_families_count = sum(1 for g in view.family_groups if g.has_backtest)
    mf_chk_html = (
        '    <label class="toggle-chk" title="主表默认仅展示完整策略回测（bt_*）；勾选后同表并列展示多因子合成消融草案（mfstudy_*）">'
        '<input type="checkbox" id="hub-include-mf"> '
        f'含多因子研究草案（{view.multifactor_records_count} 份）</label>\n'
        if view.multifactor_records_count > 0
        else ""
    )

    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        "<title>历史回测中心 · 离线脱敏版</title>\n"
        f"<style>\n{_BT_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        f"{nav_html}\n"
        '<header class="hero">\n'
        '  <div class="brand">QUANT LOCAL · BACKTEST CENTER '
        '<span class="pill pill-cat">主入口一 · 历史回测中心</span> '
        '<span class="pill pill-safe">离线零外链 · 已脱敏</span></div>\n'
        '  <h1>历史回测中心</h1>\n'
        '  <div class="meta">'
        f'策略家族：<b>{bt_families_count}</b> 组　|　'
        f'策略回测：<b>{view.backtest_records_count}</b> 份{_esc(folded_note)}　|　'
        f'多因子合成草案：<b>{view.multifactor_records_count}</b> 份　|　'
        f'已关联复盘报告：<b>{view.with_report_count}</b> 份<br>'
        f'最新研究时间：<b>{_esc(_fmt_dt_str(view.latest_created_at))}</b>　|　'
        f'中心刷新时间：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>'
        "</div>\n"
        "</header>\n"
        '<div class="env-grid">'
        f'<div class="env gold"><div class="v">{view.backtest_records_count}</div><div class="k">策略历史回测主记录（{bt_families_count} 个策略家族）</div></div>'
        f'<div class="env"><div class="v">{view.with_report_count}</div><div class="k">已导出可点击离线复盘报告</div></div>'
        f'<div class="env"><div class="v">{view.multifactor_records_count}</div><div class="k">多因子合成研究草案（mfstudy_*）</div></div>'
        f'<div class="env"><div class="v">{len(view.category_tabs)}</div><div class="k">有效策略分类（各含独立总览页）</div></div>'
        '</div>\n'
        f'<div class="cat-tabs" role="tablist" aria-label="策略类型分页">{"".join(tab_buttons)}</div>\n'
        f"{cat_page_bar_html}"
        f'{"".join(subpage_panels_html)}\n'
        '<section id="sec-bt-hub">\n'
        '  <h2><span class="num">1</span>策略家族历史回测横向对比总表</h2>\n'
        '  <p class="lead" id="hub-cat-desc">按策略家族合并大格展示所有策略回测与多版本对照，2× 滑点压测自动折叠入收益率单元格；点击左侧家族标题或按钮可进入策略家族专页对比全部变体，点击上方分类入口可进入大分类独立总览页。</p>\n'
        '  <div class="toolbar">\n'
        '    <label class="filter-lbl" for="hub-search">检索</label>\n'
        '    <input id="hub-search" type="search" placeholder="输入家族名、版本名、策略 ID、分类或档案号">\n'
        f'{mf_chk_html}'
        '    <button type="button" class="btn-reset" id="hub-reset">重置筛选</button>\n'
        f'    <span class="count-pill" id="hub-count">显示 {bt_families_count} 个家族 · {view.backtest_records_count} 条版本</span>\n'
        '  </div>\n'
        '  <div class="table-wrap">\n'
        '    <table id="bt-hub-table" class="hub-table">\n'
        '      <thead><tr>\n'
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="family" data-sort-type="str" data-default-dir="asc">策略家族 <span class="sort-ind">↕</span></th>\n'
        '        <th>策略类型</th>\n'
        '        <th>版本 / 变体</th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="ann" data-sort-type="num" data-default-dir="desc">收益率（1× / 2×） <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="mdd" data-sort-type="num" data-default-dir="asc">最大回撤（含修复） <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="sharpe" data-sort-type="num" data-default-dir="desc">风险收益指标 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="excess" data-sort-type="num" data-default-dir="desc">相对基准超额 <span class="sort-ind">↕</span></th>\n'
        '        <th>报告</th>\n'
        '      </tr></thead>\n'
        f'      {"".join(tbodies_html)}\n'
        '      <tbody id="hub-empty-tbody" hidden><tr id="hub-empty-row">'
        '<td colspan="8"><div class="empty" id="hub-empty-hint">当前分类或检索条件下无匹配策略回测记录，可点击“重置筛选”查看全部。</div></td>'
        '</tr></tbody>\n'
        '    </table>\n'
        '  </div>\n'
        '</section>\n'
        "<footer>"
        "本页面为纯单文件离线脱敏 HTML（零外链），按策略家族汇总本机全部历史回测与多因子研究方案；不含本机绝对路径、凭据密钥与个人账户绝对资金额。<br>"
        f"历史回测中心 <code>{DEFAULT_BACKTEST_HUB_FILENAME}</code> · 刷新时间 {_esc(_fmt_dt_str(view.generated_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_BT_HUB_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def _extract_inline_nav_curves(
    backtests: Sequence[Mapping[str, Any]],
) -> dict[str, list[tuple[str, float]]]:
    """从调用方直接传入的完整 bt_*.json 字典中提取归一化逐日净值曲线（若存在）。"""
    out: dict[str, list[tuple[str, float]]] = {}
    for raw in backtests:
        if not isinstance(raw, Mapping):
            continue
        bid = str(raw.get("backtest_id") or "").strip()
        if not bid or bid in out:
            continue
        nav_series = raw.get("nav_series")
        if isinstance(nav_series, Sequence) and len(nav_series) >= 2:
            ordered = sorted(
                (p for p in nav_series if isinstance(p, Mapping) and p.get("trading_day")),
                key=lambda p: str(p["trading_day"]),
            )
            init_cash = _opt_float(raw.get("initial_cash_cents")) or (
                _opt_float(raw["metrics"].get("initial_cash_cents"))
                if isinstance(raw.get("metrics"), Mapping)
                else None
            )
            norm = extract_normalized_nav(ordered, init_cash)
            if len(norm) >= 2:
                out[bid] = norm
    return out


def export_backtest_hub(
    settings: Settings,
    *,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    strategy_meta: Mapping[str, Mapping[str, Any]] | None = None,
    factor_index_stats: Mapping[str, Any] | None = None,
    extra_subpages: Sequence[CategorySubpage] = (),
    nav_curves_by_record_id: Mapping[str, Sequence[tuple[str, float]]] | None = None,
    output_path: str | Path | None = None,
    now: datetime | None = None,
) -> ExportedBacktestHub:
    """聚合全部历史回测与多因子研究，脱敏自检并原子写入回测中心及全部策略家族专页与大分类总览页。"""
    default_dir = default_backtests_dir(settings)
    if output_path is not None:
        dest = _assert_backtest_report_dest(settings, Path(output_path))
    else:
        dest = _assert_backtest_report_dest(settings, default_dir / DEFAULT_BACKTEST_HUB_FILENAME)

    eff_bt = backtests
    eff_mf = multifactor_studies
    eff_meta = strategy_meta
    eff_sf = factor_index_stats
    if (eff_bt is None or eff_mf is None) and _BACKTEST_HUB_PROVIDER is not None:
        prov = _BACKTEST_HUB_PROVIDER(settings)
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

    ctx = build_sanitize_context(settings, include_account_amounts=False)
    is_default_dir = dest.parent.resolve() == default_dir.resolve()
    view = build_backtest_hub_view(
        settings,
        backtests=eff_bt or (),
        multifactor_studies=eff_mf or (),
        strategy_meta=eff_meta,
        factor_index_stats=eff_sf,
        extra_subpages=extra_subpages,
        hub_dir=dest.parent,
        ctx=ctx,
        now=now,
    )

    fam_rel_paths: list[str] = []
    cat_rel_paths: list[str] = []

    if is_default_dir and (view.family_groups or view.category_tabs):
        # 1) 汇总多变体家族的归一化净值曲线（优先显式参数/内联 nav_series，缺失时调用只读 nav provider）
        eff_nav_curves: dict[str, Sequence[tuple[str, float]]] = {}
        if isinstance(nav_curves_by_record_id, Mapping):
            eff_nav_curves.update(nav_curves_by_record_id)
        for bid, pts in _extract_inline_nav_curves(eff_bt or ()).items():
            eff_nav_curves.setdefault(bid, pts)

        if _BACKTEST_NAV_PROVIDER is not None:
            missing_nav_ids: list[str] = []
            for grp in view.family_groups:
                rep_vars = [r for r, _ in _select_representative_variants(grp.all_rows)]
                bt_vars = [r for r in rep_vars if r.source_kind == "backtest"]
                if len(bt_vars) < 2:
                    continue
                for r in bt_vars[:6]:
                    if r.record_id not in eff_nav_curves and r.record_id not in missing_nav_ids:
                        missing_nav_ids.append(r.record_id)
            if missing_nav_ids:
                try:
                    loaded_curves = _BACKTEST_NAV_PROVIDER(settings, missing_nav_ids)
                except Exception:  # noqa: BLE001
                    loaded_curves = {}
                if isinstance(loaded_curves, Mapping):
                    for k, v in loaded_curves.items():
                        if k not in eff_nav_curves and v:
                            eff_nav_curves[str(k)] = v

        # 2) 加载可选因子中文名映射（仅在有家族需渲染时）
        factor_labels: Mapping[str, str] = {}
        if view.family_groups and _BACKTEST_AUX_PROVIDER is not None:
            try:
                aux_data = _BACKTEST_AUX_PROVIDER(settings)
                if isinstance(aux_data, Mapping) and isinstance(aux_data.get("factor_labels"), Mapping):
                    factor_labels = aux_data["factor_labels"]
            except Exception:  # noqa: BLE001
                factor_labels = {}

        # 3) 渲染并原子写入全部策略家族专页（<data>/backtests/families/<family_id>.html）
        resolved_root = settings.root.expanduser().resolve()
        families_dir = default_backtest_families_dir(settings)
        fam_nav_hrefs = site_nav_hrefs(settings, families_dir)
        for grp in view.family_groups:
            fam_fn = grp.family_page_filename or family_page_filename(grp.family_id)
            fam_dest = _assert_backtest_report_dest(settings, families_dir / fam_fn)
            fam_view = build_backtest_family_page_view(
                settings,
                grp,
                nav_curves_by_record_id=eff_nav_curves,
                factor_labels=factor_labels,
                families_dir=families_dir,
                ctx=ctx,
                now=view.generated_at,
            )
            fam_html = render_backtest_family_page_html(
                fam_view,
                include_site_nav=True,
                home_href=fam_nav_hrefs["home_href"],
                backtest_href=fam_nav_hrefs["backtest_href"],
                paper_href=fam_nav_hrefs["paper_href"],
            )
            fam_leaks = find_leaks(fam_html, ctx)
            if fam_leaks:
                raise ReportError(
                    f"策略家族专页（{grp.family_id}）脱敏自检未通过，已中止导出: " + "；".join(fam_leaks)
                )
            _atomic_write_text(fam_dest, fam_html)
            fam_rel_paths.append(
                rel_href(resolved_root, fam_dest.resolve()) or f"data/backtests/families/{fam_fn}"
            )

        # 4) 渲染并原子写入全部策略大分类独立总览页（<data>/backtests/categories/<category_code>.html）
        categories_dir = default_backtest_categories_dir(settings)
        cat_nav_hrefs = site_nav_hrefs(settings, categories_dir)
        for tab in view.category_tabs:
            if tab.count <= 0:
                continue
            cat_fn = tab.category_page_filename or category_page_filename(tab.code)
            cat_dest = _assert_backtest_report_dest(settings, categories_dir / cat_fn)
            cat_view = build_backtest_category_page_view(
                settings,
                tab,
                view,
                factor_index_stats=eff_sf,
                extra_subpages=extra_subpages,
                categories_dir=categories_dir,
                ctx=ctx,
                now=view.generated_at,
            )
            cat_html = render_backtest_category_page_html(
                cat_view,
                include_site_nav=True,
                home_href=cat_nav_hrefs["home_href"],
                backtest_href=cat_nav_hrefs["backtest_href"],
                paper_href=cat_nav_hrefs["paper_href"],
            )
            cat_leaks = find_leaks(cat_html, ctx)
            if cat_leaks:
                raise ReportError(
                    f"策略大分类页（{tab.code}）脱敏自检未通过，已中止导出: " + "；".join(cat_leaks)
                )
            _atomic_write_text(cat_dest, cat_html)
            cat_rel_paths.append(
                rel_href(resolved_root, cat_dest.resolve()) or f"data/backtests/categories/{cat_fn}"
            )

    hub_nav_hrefs = site_nav_hrefs(settings, dest.parent) if is_default_dir else {}
    html_text = render_backtest_hub_html(
        view,
        include_site_nav=is_default_dir,
        home_href=hub_nav_hrefs.get("home_href"),
        backtest_href=hub_nav_hrefs.get("backtest_href"),
        paper_href=hub_nav_hrefs.get("paper_href"),
    )
    html_leaks = find_leaks(html_text, ctx)
    if html_leaks:
        raise ReportError("历史回测中心脱敏自检未通过，已中止导出: " + "；".join(html_leaks))

    _atomic_write_text(dest, html_text)
    resolved_root_out = settings.root.expanduser().resolve()
    hub_rel_out = (
        rel_href(resolved_root_out, dest.resolve())
        if resolved_root_out in dest.resolve().parents
        else None
    )
    return ExportedBacktestHub(
        html_path=dest,
        html_filename=dest.name,
        generated_at=view.generated_at,
        total_records=view.total_records,
        backtest_records_count=view.backtest_records_count,
        multifactor_records_count=view.multifactor_records_count,
        with_report_count=view.with_report_count,
        categories=tuple(t.code for t in view.category_tabs),
        view=view,
        leaks=(),
        family_pages_count=len(fam_rel_paths),
        category_pages_count=len(cat_rel_paths),
        family_page_rel_paths=tuple(fam_rel_paths),
        category_page_rel_paths=tuple(cat_rel_paths),
        hub_rel_path=hub_rel_out,
    )


def get_strategy_meta_from_provider(settings: Settings) -> dict[str, dict[str, Any]]:
    """优先通过独立的只读策略元信息提供者读取策略元信息映射（不触发回测扫描；未单独注册时回退至回测中心提供者）。"""
    if _STRATEGY_META_PROVIDER is not None:
        try:
            raw = _STRATEGY_META_PROVIDER(settings)
        except Exception:  # noqa: BLE001
            return {}
        if not isinstance(raw, Mapping):
            return {}
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}
    if _BACKTEST_HUB_PROVIDER is None:
        return {}
    try:
        prov = _BACKTEST_HUB_PROVIDER(settings)
    except Exception:  # noqa: BLE001
        return {}
    raw = prov.get("strategy_meta") if isinstance(prov, Mapping) else None
    if not isinstance(raw, Mapping):
        return {}
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}


def find_latest_backtest_links_by_strategy(
    settings: Settings,
    *,
    from_dir: Path,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """查找各策略最新一份已导出历史回测（或同名多因子方案）报告的相对路径链接与指标摘要。"""
    eff_bt = backtests
    eff_mf = multifactor_studies
    if (eff_bt is None or eff_mf is None) and _BACKTEST_HUB_PROVIDER is not None:
        try:
            prov = _BACKTEST_HUB_PROVIDER(settings)
        except Exception:  # noqa: BLE001
            prov = {}
        if isinstance(prov, Mapping):
            if eff_bt is None:
                eff_bt = prov.get("backtests") or ()
            if eff_mf is None:
                eff_mf = prov.get("multifactor_studies") or ()

    bt_rep_dir = default_backtest_reports_dir(settings)
    mf_rep_dir = (settings.path("data") / "research" / "multifactor_reports").expanduser().resolve()
    bt_exact, bt_all = _scan_html_entries(bt_rep_dir)
    mf_exact, mf_all = _scan_html_entries(mf_rep_dir, skip_names=("index.html",))

    stress_map = _find_bt_2x_stress_map(eff_bt or ())
    folded_2x = _collect_folded_2x_ids(stress_map)

    best: dict[str, dict[str, Any]] = {}

    for raw in eff_bt or ():
        if not isinstance(raw, Mapping):
            continue
        bid = str(raw.get("backtest_id") or "").strip()
        sid = str(raw.get("strategy_id") or "").strip()
        if not bid or not sid:
            continue
        fn = _match_report_filename(bid, bt_exact, bt_all)
        if fn is None:
            continue
        href = rel_href(from_dir, bt_rep_dir / fn)
        if href is None:
            continue
        ts = str(raw.get("generated_at") or "")
        is_main = bid not in folded_2x
        prev = best.get(sid)
        prev_key = (bool(prev.get("_is_main", True)), str(prev.get("created_at") or "")) if prev else None
        if prev_key is None or (is_main, ts) > prev_key:
            pref_bench = _extract_preferred_benchmark_code(
                raw.get("params") if isinstance(raw.get("params"), Mapping) else None
            )
            pb = _pick_primary_benchmark(raw.get("benchmarks") or (), preferred_code=pref_bench)
            best[sid] = {
                "record_id": bid,
                "source_kind": "backtest",
                "href": href,
                "report_filename": fn,
                "date_range": f"{raw.get('start_date') or '—'} ~ {raw.get('end_date') or '—'}",
                "ann_return_pct": _extract_metric_float(raw, "annualized_return_pct"),
                "total_return_pct": _extract_metric_float(raw, "total_return_pct"),
                "sharpe_ratio": _extract_metric_float(raw, "sharpe_ratio"),
                "max_drawdown_pct": _extract_metric_float(raw, "max_drawdown_pct"),
                "excess_ann_pct": _opt_float(pb.get("excess_annualized_return_pct")) if pb else None,
                "benchmark_name": str(pb.get("name") or pb.get("board_code") or "") if pb else None,
                "created_at": ts,
                "_is_main": is_main,
            }

    for item in best.values():
        item.pop("_is_main", None)

    for raw in eff_mf or ():
        if not isinstance(raw, Mapping):
            continue
        study_id = str(raw.get("study_id") or "").strip()
        scheme_id = str(raw.get("scheme_id") or "").strip()
        if not study_id or not scheme_id or scheme_id in best:
            continue
        fn = _match_report_filename(study_id, mf_exact, mf_all)
        if fn is None:
            continue
        href = rel_href(from_dir, mf_rep_dir / fn)
        if href is None:
            continue
        ts = str(raw.get("created_at") or "")
        te_s = str(raw.get("test_start") or "")
        te_e = str(raw.get("test_end") or "")
        tr_s = str(raw.get("train_start") or "")
        best[scheme_id] = {
            "record_id": study_id,
            "source_kind": "multifactor_study",
            "href": href,
            "report_filename": fn,
            "date_range": f"{tr_s or te_s or '—'} ~ {te_e or '—'}",
            "ann_return_pct": _opt_float(raw.get("oos_1x_ann_ret_pct")) or _opt_float(raw.get("full_1x_ann_ret_pct")),
            "total_return_pct": _opt_float(raw.get("full_1x_total_ret_pct")) or _opt_float(raw.get("oos_1x_total_ret_pct")),
            "sharpe_ratio": _opt_float(raw.get("oos_1x_sharpe")),
            "max_drawdown_pct": _opt_float(raw.get("oos_1x_mdd_pct")),
            "excess_ann_pct": _opt_float(raw.get("oos_1x_excess_ann_pct")),
            "benchmark_name": "全收益基准",
            "created_at": ts,
        }

    return best



