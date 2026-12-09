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
from dataclasses import dataclass, field
from datetime import datetime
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
)
from report.charts import render_line_chart_svg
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
    "LIMIT_DOWN_BLOCKED": "跌停无法卖出",
    "SUSPENDED": "停牌不可交易",
    "T1_LOCKED": "T+1 当日锁仓限卖",
    "INSUFFICIENT_CASH": "可用资金不足",
    "INSUFFICIENT_SHARES": "可卖持仓不足",
    "INVALID_LOT_SIZE": "不符合 A 股整手规则",
    "MAX_PRICE_EXCEEDED": "超过最高可接受限价",
    "NO_PRICE": "缺少有效撮合行情",
    "RESTATEMENT_COOLDOWN": "财报重述冷静期拦截",
}

_MF_VERDICT_BADGES: dict[str, tuple[str, str]] = {
    "pass": ("合格候选", "b-pass"),
    "watch": ("观察待定", "b-watch"),
    "reject": ("淘汰", "b-no"),
}

BacktestHubDataProvider = Callable[[Settings], Mapping[str, Any]]
_BACKTEST_HUB_PROVIDER: BacktestHubDataProvider | None = None


def register_backtest_hub_provider(provider: BacktestHubDataProvider) -> None:
    """由上层入口装配注册只读历史回测中心数据提供者，严守 report/ 单向依赖红线。"""
    global _BACKTEST_HUB_PROVIDER
    _BACKTEST_HUB_PROVIDER = provider


def get_backtest_hub_provider() -> BacktestHubDataProvider | None:
    """返回已注册的只读历史回测中心数据提供者（未注册返回 None）。"""
    return _BACKTEST_HUB_PROVIDER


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


def _pick_primary_benchmark(benchmarks: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    valid = [
        b
        for b in benchmarks
        if isinstance(b, Mapping)
        and not b.get("missing_reason")
        and _is_finite(b.get("annualized_return_pct"))
    ]
    if not valid:
        return None
    for preferred_code in ("H00852.CSI", "H00300.CSI", "000852.SH", "000300.SH"):
        for b in valid:
            if str(b.get("board_code") or "") == preferred_code:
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


def _compute_nav_breakdowns(
    nav_series: Sequence[Mapping[str, Any]],
    initial_cash_cents: float,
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
    if not nav_series or initial_cash_cents <= 0.0:
        return [], [], [], [], None

    ordered = sorted(
        (p for p in nav_series if isinstance(p, Mapping) and p.get("trading_day")),
        key=lambda p: str(p["trading_day"]),
    )
    if not ordered:
        return [], [], [], [], None

    rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    nav_pts: list[tuple[str, float]] = []
    dd_pts: list[tuple[str, float]] = []

    peak_nav = 1.0
    prev_nav = 1.0
    daily_records: list[dict[str, Any]] = []
    pos_counts: list[int] = []

    for pt in ordered:
        d = str(pt["trading_day"])
        eq = _opt_float(pt.get("equity_cents"))
        tot_ret = _opt_float(pt.get("total_return_pct"))
        if eq is not None and eq >= 0.0:
            nav = eq / initial_cash_cents
        elif tot_ret is not None:
            nav = 1.0 + tot_ret / 100.0
        else:
            continue
        if not math.isfinite(nav):
            continue
        if nav > peak_nav:
            peak_nav = nav
        dd_pct = ((nav / peak_nav) - 1.0) * 100.0 if peak_nav > 1e-12 else 0.0
        daily_ret = (nav / prev_nav - 1.0) if prev_nav > 1e-12 else 0.0
        pos_cnt = _opt_int(pt.get("positions_count"))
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
    return (
        _downsample_curve(nav_pts),
        _downsample_curve(dd_pts),
        yearly_breakdown,
        monthly_breakdown,
        overall_avg_pos,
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

    def to_dict(self) -> dict[str, Any]:
        """序列化为摘要字典。"""
        return {
            "backtest_id": self.backtest_id,
            "strategy_id": self.strategy_id,
            "category_code": self.category_code,
            "html_path": str(self.html_path),
            "html_filename": self.html_filename,
            "report_rel_path": f"data/backtests/reports/{self.html_filename}",
            "chat_summary": self.chat_summary,
        }


def build_backtest_report_view(
    payload: Mapping[str, Any],
    *,
    strategy_meta: Mapping[str, Any] | None = None,
    custom_category_labels: Mapping[str, tuple[str, str]] | None = None,
    stress_2x_summary: Mapping[str, Any] | None = None,
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> BacktestReportView:
    """从 bt_*.json 字典组装脱敏策略历史回测复盘视图（兼容无 category/name 旧档案）。"""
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
    raw_sname = (
        payload.get("strategy_name")
        or meta_map.get("name")
        or sid
    )
    sname = sanitize_text(str(raw_sname).strip() or sid, eff_ctx)
    sver_raw = payload.get("strategy_version") or meta_map.get("version")
    sver = str(sver_raw).strip() if sver_raw else None

    cat_raw = _resolve_strategy_category(
        explicit_category=payload.get("strategy_category"),
        strategy_meta=meta_map,
        strategy_id=sid,
    )
    cat_code, cat_label, cat_desc = resolve_category_display(
        cat_raw,
        custom_labels=custom_category_labels,
    )
    cat_label = sanitize_text(cat_label, eff_ctx)
    cat_desc = sanitize_text(cat_desc, eff_ctx)

    raw_metrics = payload.get("metrics") if isinstance(payload.get("metrics"), Mapping) else {}
    init_cents = _opt_float(payload.get("initial_cash_cents")) or _opt_float(raw_metrics.get("initial_cash_cents")) or 100_000_000.0
    if init_cents <= 0.0:
        init_cents = 100_000_000.0
    init_wan = init_cents / 1_000_000.0

    def _ratio_pct(cents_val: Any) -> float | None:
        v = _opt_float(cents_val)
        if v is None or init_cents <= 0.0:
            return None
        return round(v / init_cents * 100.0, 4)

    rf_annual = _opt_float(raw_metrics.get("risk_free_rate_annual"))
    if rf_annual is None:
        rf_annual = 0.02

    raw_nav = payload.get("nav_series") if isinstance(payload.get("nav_series"), Sequence) else ()
    nav_curve, dd_curve, yearly_bd, monthly_bd, avg_pos = _compute_nav_breakdowns(
        raw_nav,
        init_cents,
        rf_annual=rf_annual,
    )

    ann_ret = _opt_float(raw_metrics.get("annualized_return_pct"))
    mdd_pct = _opt_float(raw_metrics.get("max_drawdown_pct"))
    calmar = _opt_float(raw_metrics.get("calmar_ratio"))
    if calmar is None and ann_ret is not None and mdd_pct is not None and mdd_pct > 1e-9:
        calmar = round(ann_ret / mdd_pct, 4)

    raw_benchmarks = payload.get("benchmarks") if isinstance(payload.get("benchmarks"), Sequence) else ()
    clean_benchmarks: list[dict[str, Any]] = []
    for b in raw_benchmarks:
        if isinstance(b, Mapping):
            clean_benchmarks.append(dict(sanitize_data(_strip_sensitive_keys(dict(b)), eff_ctx)))
    primary_bench = _pick_primary_benchmark(clean_benchmarks)

    raw_trades = payload.get("trades") if isinstance(payload.get("trades"), Sequence) else ()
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

    clean_fees = dict(sanitize_data(_strip_sensitive_keys(dict(payload.get("fees") or {})), eff_ctx))
    clean_params = dict(sanitize_data(_strip_sensitive_keys(dict(payload.get("params") or {})), eff_ctx))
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
        trading_days=_opt_int(raw_metrics.get("trading_days")) or len(raw_nav),
        universe_count=_opt_int(payload.get("universe_count")) or 0,
        has_delisted_stocks=bool(payload.get("has_delisted_stocks")),
        delisted_symbol_count=_opt_int(payload.get("delisted_symbol_count")) or 0,
        generated_at=str(payload.get("generated_at") or ""),
        exported_at=exp_at,
        initial_cash_wan=init_wan,
        total_return_pct=_opt_float(raw_metrics.get("total_return_pct")),
        annualized_return_pct=ann_ret,
        max_drawdown_pct=mdd_pct,
        max_drawdown_start=str(raw_metrics["max_drawdown_start"]) if raw_metrics.get("max_drawdown_start") else None,
        max_drawdown_end=str(raw_metrics["max_drawdown_end"]) if raw_metrics.get("max_drawdown_end") else None,
        annualized_volatility_pct=_opt_float(raw_metrics.get("annualized_volatility_pct")),
        sharpe_ratio=_opt_float(raw_metrics.get("sharpe_ratio")),
        sortino_ratio=_opt_float(raw_metrics.get("sortino_ratio")),
        calmar_ratio=calmar,
        risk_free_rate_annual=rf_annual,
        max_underwater_days=_opt_int(raw_metrics.get("max_underwater_days")),
        filled_orders_count=_opt_int(raw_metrics.get("filled_orders_count")) or 0,
        rejected_orders_count=_opt_int(raw_metrics.get("rejected_orders_count")) or 0,
        buy_count=_opt_int(raw_metrics.get("buy_count")) or 0,
        sell_count=_opt_int(raw_metrics.get("sell_count")) or 0,
        win_count=_opt_int(raw_metrics.get("win_count")) or 0,
        loss_count=_opt_int(raw_metrics.get("loss_count")) or 0,
        breakeven_count=_opt_int(raw_metrics.get("breakeven_count")) or 0,
        win_rate_pct=_opt_float(raw_metrics.get("win_rate_pct")),
        profit_loss_ratio=_opt_float(raw_metrics.get("profit_loss_ratio")),
        annualized_turnover_pct=one_way_to,
        bilateral_annualized_turnover_pct=bi_to,
        total_fees_ratio_pct=_ratio_pct(raw_metrics.get("total_fees_cents")),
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
.jump-bar{{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;flex-wrap:wrap;margin:0 0 16px}}
.jump-links{{display:flex;gap:7px;flex-wrap:wrap;flex:1 1 auto}}
.jump-links a{{border:1px solid var(--line);background:#fff;color:var(--ink2);border-radius:7px;padding:5px 11px;font-size:12.3px;text-decoration:none;font-weight:600}}
.jump-links a.primary-jump{{background:#0f172a;color:#fff;border-color:#0f172a}}
.jump-links a:hover{{border-color:#94a3b8;color:var(--ink)}}
.jump-links a.primary-jump:hover{{background:#1e293b;color:#fff}}
.btn-toggle-audit{{flex:0 0 auto;font:inherit;font-size:12.4px;font-weight:700;padding:6px 13px;border-radius:7px;border:1px solid #94a3b8;background:#f8fafc;color:var(--ink);cursor:pointer;white-space:nowrap}}
.btn-toggle-audit:hover{{background:#e2e8f0}}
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
.toolbar{{display:none;align-items:center;gap:8px;flex-wrap:wrap;margin:10px 0;font-size:12.5px}}
.js .toolbar{{display:flex}}
.filter-lbl{{color:var(--ink2);font-weight:600}}
.toolbar input,.toolbar select{{font:inherit;padding:6px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:var(--ink)}}
.toolbar input{{min-width:220px}}
.btn-reset{{font:inherit;padding:5px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;color:var(--ink2);cursor:pointer}}
.btn-reset:hover{{background:#e2e8f0}}
.count-pill{{color:var(--ink3);margin-left:auto}}
[hidden]{{display:none!important}}
.archive{{border:1px solid var(--line);border-radius:9px;margin:14px 0 0;background:#fff}}
summary{{cursor:pointer;padding:12px 16px;font-size:13.5px;font-weight:700;color:var(--ink)}}
.archive-body{{padding:0 16px 16px}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:11.8px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#f8fafc;padding:12px;border-radius:6px;border:1px solid var(--line);margin-top:6px;max-height:460px;overflow:auto}}
footer{{text-align:center;font-size:12px;color:var(--ink3);padding:20px 14px 0;border-top:1px solid var(--line);margin-top:18px;line-height:1.8}}
@media(max-width:960px){{.profit-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:640px){{.wrap{{padding:14px 10px 0}}header.hero{{padding:20px 16px}}section{{padding:16px 12px}}.profit-grid{{grid-template-columns:1fr}}.sr-item{{border-right:none;border-bottom:1px solid #eef2f7}}.sr-item:last-child{{border-bottom:none}}.toolbar input{{min-width:0;width:100%}}.count-pill{{margin-left:0}}}}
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
        '<h3>2.2 年度 × 月度收益热力矩阵（红涨绿跌）</h3>'
        '<div class="table-wrap"><table class="hm-tbl">'
        f"<thead><tr><th>年份</th>{head}<th>全年</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def render_backtest_report_html(
    view: BacktestReportView,
    *,
    include_site_nav: bool = True,
    account_report_href: str | None = None,
) -> str:
    """将单份策略历史回测视图渲染为离线单文件脱敏 HTML 复盘报告（零外链）。"""
    title = f"历史回测复盘报告 · {view.strategy_name}（{view.strategy_id}）"
    hero_cls = ""
    if view.total_return_pct is not None:
        hero_cls = " hero-pos" if view.total_return_pct >= 0 else " hero-neg"

    cat_anchor = f"../index.html#{category_slug(view.category_code)}"
    extra_links: list[tuple[str, str]] = [("← 返回历史回测中心", "../index.html")]
    if account_report_href:
        extra_links.append(("对照前向模拟报告 →", account_report_href))
    nav_html = (
        render_site_nav(
            "../../../",
            active="backtest",
            breadcrumbs=(
                ("历史回测中心", "../index.html"),
                (view.category_label, cat_anchor),
                (view.strategy_name, None),
            ),
            extra_links=extra_links,
        )
        if include_site_nav
        else ""
    )

    alerts: list[str] = []
    if not view.has_delisted_stocks:
        alerts.append("本次回测样本池未含已退市标的，可能存在幸存者偏差，长周期收益需审慎折算。")
    alerts.extend(f"覆盖提醒：{w}" for w in view.coverage_warnings)
    if view.gaps:
        alerts.append(f"回测过程记录 {len(view.gaps)} 条数据缺口（明细见底部审计抽屉）。")
    flaws_html = ""
    if alerts:
        li = "".join(f"<li>{_esc(x)}</li>" for x in alerts[:8])
        flaws_html = f'<div class="hero-flaws"><b>覆盖提醒与边界告警（共 {len(alerts)} 条）</b><ul>{li}</ul></div>'

    init_wan_s = _fmt_wan(view.initial_cash_wan)
    end_wan = _calc_end_wan(view.initial_cash_wan, view.total_return_pct)
    pb = view.primary_benchmark
    pb_tot = _opt_float(pb.get("total_return_pct")) if pb else None
    pb_ann = _opt_float(pb.get("annualized_return_pct")) if pb else None
    pb_ex_ann = _opt_float(pb.get("excess_annualized_return_pct")) if pb else None
    pb_ex_tot = _opt_float(pb.get("excess_return_pct")) if pb else None
    pb_ir = _opt_float(pb.get("information_ratio")) if pb else None
    pb_ex_mdd = _opt_float(pb.get("excess_max_drawdown_pct")) if pb else None
    pb_name = str(pb.get("name") or pb.get("board_code") or "基准") if pb else None

    c1_sub1_parts: list[str] = []
    if end_wan is not None:
        c1_sub1_parts.append(f"<b>{_esc(init_wan_s)} → {_esc(_fmt_wan(end_wan))}</b>（按初始口径折算）")
    if pb_tot is not None and pb_name:
        c1_sub1_parts.append(f"同期 {_esc(pb_name)} {_fmt_pct_span(pb_tot)}")
    slip_bps = _opt_float(view.fees.get("slippage_bps"))
    if view.stress_2x_summary and _is_finite(view.stress_2x_summary.get("total_return_pct")):
        st_tot = _opt_float(view.stress_2x_summary.get("total_return_pct"))
        st_ann = _opt_float(view.stress_2x_summary.get("annualized_return_pct"))
        c1_sub2 = f"2× 滑点压测累计 {_fmt_pct_span(st_tot)}（年化 {_fmt_pct_span(st_ann)}）"
    else:
        slip_txt = f"双边滑点 {slip_bps:.1f}bp" if slip_bps is not None else "默认费率口径"
        c1_sub2 = f"{_esc(slip_txt)} · 累计总费用占初始资金 {_esc(_fmt_num(view.total_fees_ratio_pct, 2, suffix='%'))}"

    dd_rng = (
        f"{view.max_drawdown_start} 至 {view.max_drawdown_end}"
        if (view.max_drawdown_start and view.max_drawdown_end)
        else "起止日未采集"
    )
    c2_sub1 = f"最大回撤 <b>{_esc(_fmt_drawdown_pct(view.max_drawdown_pct))}</b> · 夏普 <b>{_esc(_fmt_num(view.sharpe_ratio, 2, signed=True))}</b>"
    c2_sub2 = f"卡玛 {_esc(_fmt_num(view.calmar_ratio, 2, signed=True))} · 回撤区间 {_esc(dd_rng)}"

    if pb is not None:
        c3_title = f"相对主基准超额（{pb_name}）"
        c3_val = f"年化 {_fmt_pct_span(pb_ex_ann)}"
        c3_sub1 = f"累计超额 {_fmt_pct_span(pb_ex_tot)} · 信息比率 IR <b>{_esc(_fmt_num(pb_ir, 3, signed=True))}</b>"
        c3_sub2 = f"超额最大回撤 <b>{_esc(_fmt_drawdown_pct(pb_ex_mdd))}</b> · 基准年化 {_fmt_pct_span(pb_ann)}"
    else:
        c3_title = "相对宽基基准超额"
        c3_val = '<span class="muted">—</span>'
        c3_sub1 = "本次回测未覆盖有效基准对比数据"
        c3_sub2 = "详见第 3 节基准覆盖明细（绝不填零）"

    total_orders = view.filled_orders_count + view.rejected_orders_count
    rej_rate = (view.rejected_orders_count / total_orders * 100.0) if total_orders > 0 else 0.0
    c4_val = f"换手 {_esc(_fmt_num(view.bilateral_annualized_turnover_pct, 1, suffix='%'))}"
    c4_sub1 = (
        f"成交 <b>{view.filled_orders_count}</b> 笔（买 {view.buy_count} / 卖 {view.sell_count}） · "
        f"拒单 {view.rejected_orders_count} 笔（{rej_rate:.1f}%）"
    )
    c4_sub2 = (
        f"平仓胜率 {_esc(_fmt_num(view.win_rate_pct, 1, suffix='%'))} · "
        f"盈亏比 {_esc(_fmt_num(view.profit_loss_ratio, 2))} · "
        f"最长水下 {_esc(_fmt_days(view.max_underwater_days))}"
    )

    kpis_html = (
        '<div class="profit-grid" id="sec-overview">'
        '<div class="profit-card accent">'
        '<div class="pc-k">策略累计收益（扣费与滑点后）</div>'
        f'<div class="pc-v">{_fmt_pct_span(view.total_return_pct)}</div>'
        f'<div class="pc-sub">{" · ".join(c1_sub1_parts) if c1_sub1_parts else "—"}</div>'
        f'<div class="pc-sub2">{c1_sub2}</div>'
        '</div>'
        '<div class="profit-card gold-top">'
        '<div class="pc-k">策略年化收益 &amp; 最大回撤</div>'
        f'<div class="pc-v">{_fmt_pct_span(view.annualized_return_pct)}</div>'
        f'<div class="pc-sub">{c2_sub1}</div>'
        f'<div class="pc-sub2">{c2_sub2}</div>'
        '</div>'
        '<div class="profit-card blue-top">'
        f'<div class="pc-k">{_esc(c3_title)}</div>'
        f'<div class="pc-v">{c3_val}</div>'
        f'<div class="pc-sub">{c3_sub1}</div>'
        f'<div class="pc-sub2">{c3_sub2}</div>'
        '</div>'
        '<div class="profit-card gold-top">'
        '<div class="pc-k">双边年化换手与成交纪律</div>'
        f'<div class="pc-v">{c4_val}</div>'
        f'<div class="pc-sub">{c4_sub1}</div>'
        f'<div class="pc-sub2">{c4_sub2}</div>'
        '</div>'
        '</div>'
        '<div class="stats-ribbon" aria-label="核心风险与成本速览">'
        f'<div class="sr-item"><div class="sr-k">索提诺比率 / 年化波动</div>'
        f'<div class="sr-v">{_esc(_fmt_num(view.sortino_ratio, 2, signed=True))} / {_esc(_fmt_num(view.annualized_volatility_pct, 2, suffix="%"))}</div>'
        f'<div class="sr-sub">无风险利率 {view.risk_free_rate_annual * 100:.1f}%</div></div>'
        f'<div class="sr-item"><div class="sr-k">总费用占初始资金比</div>'
        f'<div class="sr-v">{_esc(_fmt_num(view.total_fees_ratio_pct, 2, suffix="%"))}</div>'
        f'<div class="sr-sub">佣金 {_esc(_fmt_num(view.commission_ratio_pct, 2, suffix="%"))} · 税 {_esc(_fmt_num(view.stamp_tax_ratio_pct, 2, suffix="%"))} · 滑点 {_esc(_fmt_num(view.slippage_ratio_pct, 2, suffix="%"))}</div></div>'
        f'<div class="sr-item"><div class="sr-k">单边 / 双边年化换手</div>'
        f'<div class="sr-v">{_esc(_fmt_num(view.annualized_turnover_pct, 1, suffix="%"))} / {_esc(_fmt_num(view.bilateral_annualized_turnover_pct, 1, suffix="%"))}</div>'
        f'<div class="sr-sub">日均持仓 {_esc(_fmt_num(view.avg_positions, 1, suffix=" 只"))}</div></div>'
        f'<div class="sr-item"><div class="sr-k">分红除权与现金红利</div>'
        f'<div class="sr-v">{view.corp_actions_applied} 次</div>'
        f'<div class="sr-sub">红利占初始资金 {_esc(_fmt_num(view.dividend_ratio_pct, 2, suffix="%"))}</div></div>'
        f'<div class="sr-item"><div class="sr-k">幸存者偏差覆盖</div>'
        f'<div class="sr-v">{"含退市股（" + str(view.delisted_symbol_count) + " 只）" if view.has_delisted_stocks else "未含退市股"}</div>'
        f'<div class="sr-sub">股票池规模 {view.universe_count:,} 只</div></div>'
        '</div>'
    )

    # 第 1 节：归一化净值与回撤曲线
    sec1_parts: list[str] = []
    if len(view.nav_curve) >= 2:
        sec1_parts.append(
            render_line_chart_svg(
                [
                    {
                        "label": f"{view.strategy_name}（归一化净值）",
                        "points": list(view.nav_curve),
                        "color": "#e11d48",
                        "fill_rgba": "rgba(225,29,72,0.08)",
                        "stroke_width": 2.3,
                    }
                ],
                height=290,
                title=f"图 1A：策略扣费归一化净值曲线（{view.start_date} 至 {view.end_date}，基准 1.000）",
                y_format="{:.3f}",
                ref_line=1.0,
                ref_label="初始净值 1.000",
                y_floor=0.0,
            )
        )
        sec1_parts.append(
            render_line_chart_svg(
                [
                    {
                        "label": "动态水下回撤 (%)",
                        "points": list(view.drawdown_curve),
                        "color": "#16a34a",
                        "fill_rgba": "rgba(22,163,74,0.12)",
                        "stroke_width": 1.8,
                    }
                ],
                height=210,
                title="图 1B：历史动态水下回撤曲线（直观展示回撤深度与修复周期）",
                y_format="{:+.1f}%",
                ref_line=0.0,
                ref_label="高点 0.0%",
            )
        )
    else:
        sec1_parts.append('<div class="empty">有效净值采样点不足 2 个交易日，无法绘制净值与回撤曲线。</div>')

    # 第 2 节：逐年盈亏与月度收益热力矩阵
    sec2_parts: list[str] = []
    if view.yearly_breakdown:
        y_rows = "".join(
            f'<tr><td class="num"><b>{_esc(r["year"])}</b></td>'
            f'<td class="num"><b>{_fmt_pct_span(r["ret_pct"])}</b></td>'
            f'<td class="num">{_esc(_fmt_drawdown_pct(r["max_dd_pct"]))}</td>'
            f'<td class="num">{_esc(_fmt_num(r["sharpe"], 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(r["calmar"], 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(r["ann_vol_pct"], 1, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(r["monthly_win_rate_pct"], 1, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(r["avg_positions"], 1, suffix=" 只"))}</td>'
            f'<td class="num">{int(r["days"])}</td></tr>'
            for r in view.yearly_breakdown
        )
        sec2_parts.append(
            '<h3>2.1 逐年盈亏与风控拆解表</h3>'
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="num">年份</th><th class="num">当年收益</th><th class="num">当年最大回撤</th>'
            '<th class="num">当年夏普</th><th class="num">当年卡玛</th><th class="num">年化波动</th>'
            '<th class="num">月度胜率</th><th class="num">日均持仓</th><th class="num">交易日</th>'
            f'</tr></thead><tbody>{y_rows}</tbody></table></div>'
        )
    else:
        sec2_parts.append('<div class="empty">无逐年净值拆解数据。</div>')
    sec2_parts.append(_render_monthly_return_heatmap(view.monthly_breakdown, view.yearly_breakdown))

    # 第 3 节：5 宽基基准横向对比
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
        sec3_html = (
            '<p class="lead">同步对比沪深300 / 中证1000 / 科创50 及全收益宽基指数（含分红再投资的全收益指数与策略账户口径完全一致）。</p>'
            '<div class="table-wrap"><table><thead><tr>'
            '<th>基准指数</th><th class="num">基准累计 / 年化</th><th class="num">基准回撤 / 夏普</th>'
            '<th class="num">年化 / 累计超额</th><th class="num">信息比率 IR / 跟踪误差</th>'
            '<th class="num">超额回撤 / 超额卡玛</th><th class="num">超额水下天数</th>'
            '<th class="num">月/日超额胜率</th><th class="num">日超额盈亏比</th>'
            f'</tr></thead><tbody>{"".join(b_rows)}</tbody></table></div>'
        )
    else:
        sec3_html = '<div class="empty">本次历史回测归档未包含宽基基准对比明细。</div>'

    # 第 4 节：交易行为、费用占比与风控拒单分布
    rej_rows_html: list[str] = []
    for code, cnt in sorted(view.reject_counts_by_code.items(), key=lambda kv: (-kv[1], kv[0])):
        lbl = _REJECT_CODE_LABELS.get(code, code)
        share = (cnt / view.rejected_orders_count * 100.0) if view.rejected_orders_count > 0 else 0.0
        rej_rows_html.append(
            f'<tr><td><code>{_esc(code)}</code></td><td>{_esc(lbl)}</td>'
            f'<td class="num"><b>{cnt}</b></td><td class="num">{share:.1f}%</td></tr>'
        )
    rej_table_html = (
        '<h3>4.2 风控与撮合拒单分类统计</h3>'
        '<div class="table-wrap"><table><thead><tr><th>拒单代码</th><th>中文原因</th>'
        f'<th class="num">笔数</th><th class="num">占比</th></tr></thead><tbody>{"".join(rej_rows_html)}</tbody></table></div>'
        if rej_rows_html
        else '<div class="empty">本次回测无风控或撮合拒单记录。</div>'
    )
    sec4_html = (
        '<div class="env-grid">'
        f'<div class="env gold"><div class="v">{view.filled_orders_count}</div><div class="k">累计成交笔数（买 {view.buy_count} / 卖 {view.sell_count}）</div></div>'
        f'<div class="env"><div class="v">{view.win_count} / {view.loss_count} / {view.breakeven_count}</div><div class="k">已实现平仓：盈 / 亏 / 平（胜率 {_esc(_fmt_num(view.win_rate_pct, 1, suffix="%"))}）</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(view.profit_loss_ratio, 2))}</div><div class="k">平仓盈亏比（均盈 / 均亏）</div></div>'
        f'<div class="env"><div class="v">{view.rejected_orders_count}</div><div class="k">风控 / 涨跌停 / 停牌拒单笔数（{rej_rate:.1f}%）</div></div>'
        '</div>'
        f"{rej_table_html}"
    )

    # 审计抽屉 1：策略参数与费率口径
    param_rows = "".join(
        f'<tr><td><code>{_esc(k)}</code></td><td class="num">{_esc(json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)}</td></tr>'
        for k, v in sorted(view.params.items())
    )
    fee_rows = "".join(
        f'<tr><td><code>{_esc(k)}</code></td><td class="num">{_esc(v)}</td></tr>'
        for k, v in sorted(view.fees.items())
    )
    audit1_html = (
        '<h3>策略参数快照</h3>'
        + (
            f'<div class="table-wrap"><table><thead><tr><th>参数键</th><th class="num">参数值</th></tr></thead><tbody>{param_rows}</tbody></table></div>'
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
            '<h3>口径与边界声明</h3><ul>'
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
        f'  <h1>{_esc(view.strategy_name)}（<code>{_esc(view.strategy_id)}</code>）</h1>\n'
        '  <div class="meta">'
        f'回测区间：<b>{_esc(view.start_date)} 至 {_esc(view.end_date)}</b>（<b>{view.trading_days}</b> 个交易日）　|　'
        f'策略版本：<b>{_esc(ver_part)}</b>　|　撮合口径：<b>{_esc(view.execution_price_label)}</b><br>'
        f'归档号：<code>{_esc(view.backtest_id)}</code>　|　'
        f'回测完成：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>　|　'
        f'报告导出：<b>{_esc(_fmt_dt_str(view.exported_at))}</b>'
        "</div>\n"
        f"{flaws_html}\n"
        "</header>\n"
        f"{kpis_html}\n"
        '<div class="jump-bar">'
        '<nav class="jump-links" aria-label="章节导航">'
        '<a class="primary-jump" href="#sec-curves">1. 净值与回撤曲线</a>'
        '<a class="primary-jump" href="#sec-calendar">2. 逐年与月度热力图</a>'
        '<a class="primary-jump" href="#sec-benchmarks">3. 宽基基准对比</a>'
        '<a class="primary-jump" href="#sec-trades-stat">4. 成交与拒单统计</a>'
        '<a href="#audit-params">策略参数</a>'
        '<a href="#audit-warnings">告警与缺口</a>'
        '<a href="#audit-trades">脱敏流水</a>'
        '<a href="#sec-appendix">脱敏附录</a>'
        '</nav>'
        '<button type="button" class="btn-toggle-audit" id="btn-toggle-all-audit" data-expanded="false">展开全部审计细节</button>'
        '</div>\n'
        f'<section id="sec-curves"><h2><span class="num">1</span>归一化净值与动态回撤曲线</h2>{"".join(sec1_parts)}</section>\n'
        f'<section id="sec-calendar"><h2><span class="num">2</span>逐年盈亏与月度收益热力矩阵</h2>{"".join(sec2_parts)}</section>\n'
        f'<section id="sec-benchmarks"><h2><span class="num">3</span>宽基指数与全收益基准横向对比</h2>{sec3_html}</section>\n'
        f'<section id="sec-trades-stat"><h2><span class="num">4</span>交易活跃度、费用与风控拒单分布</h2>{sec4_html}</section>\n'
        '<div class="audit-group-title">参数、缺口与脱敏流水审计（默认折叠 · 点击单项或右上角按钮展开）</div>\n'
        f'<details class="audit-drawer" id="audit-params"><summary>审计 1：策略参数与撮合费用口径<span class="drawer-tag">{len(view.params)} 项参数 · 点击展开</span></summary><div class="drawer-body">{audit1_html}</div></details>\n'
        f'<details class="audit-drawer" id="audit-warnings"><summary>审计 2：覆盖告警、数据缺口与边界声明<span class="drawer-tag">{len(view.coverage_warnings)} 条告警 / {len(view.gaps)} 项缺口</span></summary><div class="drawer-body">{audit2_html}</div></details>\n'
        f'<details class="audit-drawer" id="audit-trades"><summary>审计 3：脱敏成交与拒单流水样本<span class="drawer-tag">最近 {len(view.trades_sample)} / {view.total_trades_records} 条</span></summary><div class="drawer-body">{audit3_html}</div></details>\n'
        f'<details class="archive" id="sec-appendix"><summary>完整脱敏回测摘要附录（归档号 {_esc(view.backtest_id)} · 点击展开）</summary><div class="archive-body"><pre>{_esc(appendix_json)}</pre></div></details>\n'
        "<footer>"
        "本报告为纯单文件离线脱敏 HTML（零外链），仅只读历史回测归档生成，不含本机路径、凭据密钥与个人账户绝对资金额；历史回测不构成投资建议，且不能替代前向模拟验证。<br>"
        f"归档 <code>{_esc(view.backtest_id)}</code> · 导出时间 {_esc(_fmt_dt_str(view.exported_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_BT_REPORT_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def render_backtest_chat_summary(
    view: BacktestReportView,
    *,
    report_filename: str | None = None,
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
    if report_filename:
        lines.append(f"- 离线脱敏报告：data/backtests/reports/{report_filename}")
    lines.append("- 历史回测中心：data/backtests/index.html")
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


def export_backtest_report(
    settings: Settings,
    payload: Mapping[str, Any],
    *,
    strategy_meta: Mapping[str, Any] | None = None,
    stress_2x_summary: Mapping[str, Any] | None = None,
    account_report_href: str | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    now: datetime | None = None,
) -> ExportedBacktestReport:
    """渲染、执行零泄漏自检并原子落盘单份策略历史回测离线脱敏 HTML 报告。"""
    ctx = build_sanitize_context(settings, include_account_amounts=False)
    custom_labels = settings.strategy_category_labels()
    view = build_backtest_report_view(
        payload,
        strategy_meta=strategy_meta,
        custom_category_labels=custom_labels,
        stress_2x_summary=stress_2x_summary,
        ctx=ctx,
        now=now,
    )
    dest = _allocate_backtest_report_path(
        settings,
        view.backtest_id,
        output_path=output_path,
        overwrite=overwrite,
    )
    default_dir = default_backtest_reports_dir(settings)
    is_default_dir = dest.parent.resolve() == default_dir.resolve()

    eff_acc_href = account_report_href if is_default_dir else None
    if eff_acc_href is None and is_default_dir and view.strategy_version:
        acc_html = settings.path("reports") / "accounts" / f"{view.strategy_id}__v{view.strategy_version}.html"
        if acc_html.is_file():
            eff_acc_href = rel_href(dest.parent, acc_html)

    html_text = render_backtest_report_html(
        view,
        include_site_nav=is_default_dir,
        account_report_href=eff_acc_href,
    )
    chat_summary = render_backtest_chat_summary(view, report_filename=dest.name)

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


@dataclass(frozen=True)
class ExportedBacktestHub:
    """导出的主入口一「历史回测中心」结果。"""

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

    def to_dict(self) -> dict[str, Any]:
        """序列化为摘要字典。"""
        return {
            "html_path": str(self.html_path),
            "html_filename": self.html_filename,
            "hub_rel_path": f"data/backtests/{self.html_filename}",
            "generated_at": self.generated_at.isoformat(),
            "total_records": self.total_records,
            "backtest_records_count": self.backtest_records_count,
            "multifactor_records_count": self.multifactor_records_count,
            "with_report_count": self.with_report_count,
            "categories": list(self.categories),
        }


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
            s1 = _opt_float(item.get("slippage_bps"))
            bid = str(item.get("backtest_id") or "")
            if s1 is None or s1 <= 0.0 or not bid:
                continue
            matches = [
                other
                for other in items
                if str(other.get("backtest_id") or "") != bid
                and (_opt_float(other.get("slippage_bps")) or 0.0) >= s1 * 1.8
            ]
            if matches:
                matches.sort(key=lambda x: str(x.get("generated_at") or ""), reverse=True)
                paired[bid] = matches[0]
    return paired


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
    meta_by_sid = strategy_meta if isinstance(strategy_meta, Mapping) else {}
    stress_map = _find_bt_2x_stress_map(backtests)

    rows: list[BacktestHubRow] = []
    bt_count = 0
    mf_count = 0
    with_report = 0

    # 1. 各类完整策略历史回测（bt_*.json）
    for raw in backtests:
        if not isinstance(raw, Mapping):
            continue
        rec = sanitize_data(_strip_sensitive_keys(dict(raw)), eff_ctx)
        bid = str(rec.get("backtest_id") or "").strip()
        sid = str(rec.get("strategy_id") or "").strip()
        if not bid or not sid:
            continue
        bt_count += 1
        smeta = meta_by_sid.get(sid) if isinstance(meta_by_sid.get(sid), Mapping) else {}
        dname = sanitize_text(str(rec.get("strategy_name") or smeta.get("name") or sid), eff_ctx)
        cat_raw = _resolve_strategy_category(
            explicit_category=rec.get("strategy_category"),
            strategy_meta=smeta,
            strategy_id=sid,
        )
        cat_code, cat_label, _ = resolve_category_display(cat_raw, custom_labels=custom_labels)
        cat_label = sanitize_text(cat_label, eff_ctx)

        sver = rec.get("strategy_version") or smeta.get("version")
        mode_lbl = _MODE_LABELS.get(str(rec.get("mode") or ""), str(rec.get("mode") or ""))
        sub_parts = [sid]
        if sver:
            sub_parts.append(f"v{sver}")
        if mode_lbl:
            sub_parts.append(mode_lbl)

        pb = _pick_primary_benchmark(rec.get("benchmarks") or ())
        ex_ann = _opt_float(pb.get("excess_annualized_return_pct")) if pb else None
        ex_sub = ""
        if pb is not None:
            bname = str(pb.get("name") or pb.get("board_code") or "")
            ir_s = _fmt_num(pb.get("information_ratio"), 2, signed=True)
            ex_sub = f"相对 {bname} · IR {ir_s}"

        st_rec = stress_map.get(bid)
        slip_bps = _opt_float(rec.get("slippage_bps"))
        if st_rec is not None and _is_finite(st_rec.get("annualized_return_pct")):
            st_val = _opt_float(st_rec.get("annualized_return_pct"))
            st_disp = f"年化 {_fmt_num(st_val, 2, signed=True, suffix='%')}"
            st_sub = f"2×滑点({_fmt_num(st_rec.get('slippage_bps'), 0)}bp) · 累计 {_fmt_num(st_rec.get('total_return_pct'), 1, signed=True, suffix='%')}"
        else:
            st_val = None
            st_disp = f"{slip_bps:.0f}bp 单倍" if slip_bps is not None else "单倍口径"
            st_sub = "未单独 2× 压测"

        rep_fn = _match_report_filename(bid, bt_exact, bt_all_html)
        rep_href: str | None = None
        if rep_fn is not None:
            rep_href = rel_href(eff_hub_dir, bt_rep_dir / rep_fn)
            if rep_href is not None:
                with_report += 1

        tdays = _opt_int(rec.get("trading_days"))
        rows.append(
            BacktestHubRow(
                record_id=bid,
                source_kind="backtest",
                strategy_id=sid,
                display_name=dname,
                subtitle=" · ".join(sub_parts),
                category_code=cat_code,
                category_label=cat_label,
                date_range=f"{rec.get('start_date') or '—'} ~ {rec.get('end_date') or '—'}",
                date_sub=f"{tdays} 交易日" if tdays else str(rec.get("execution_price_mode") or ""),
                ann_return_pct=_opt_float(rec.get("annualized_return_pct")),
                ann_return_sub=f"换手 {_fmt_num(rec.get('bilateral_annualized_turnover_pct'), 0, suffix='%')}"
                if _is_finite(rec.get("bilateral_annualized_turnover_pct"))
                else "",
                total_return_pct=_opt_float(rec.get("total_return_pct")),
                sharpe_ratio=_opt_float(rec.get("sharpe_ratio")),
                max_drawdown_pct=_opt_float(rec.get("max_drawdown_pct")),
                excess_ann_pct=ex_ann,
                excess_sub=ex_sub,
                stress_2x_value=st_val,
                stress_2x_display=st_disp,
                stress_2x_sub=st_sub,
                verdict_badge=None,
                created_at=str(rec.get("generated_at") or ""),
                report_href=rep_href,
                report_filename=rep_fn,
            )
        )

    # 2. 多因子合成研究方案（mfstudy_*.json，原生归属 multifactor 分类）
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

        reb_n = _opt_int(rec.get("rebalance_every_n_days")) or 1
        top_n = _opt_int(rec.get("top_n")) or 50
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

        rows.append(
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
                sharpe_ratio=_opt_float(rec.get("oos_1x_sharpe")),
                max_drawdown_pct=_opt_float(rec.get("oos_1x_mdd_pct")),
                excess_ann_pct=ex1,
                excess_sub=ex_sub,
                stress_2x_value=ex2,
                stress_2x_display=st_disp,
                stress_2x_sub=st_sub,
                verdict_badge=v_badge,
                created_at=str(rec.get("created_at") or ""),
                report_href=rep_href,
                report_filename=rep_fn,
            )
        )

    rows.sort(key=lambda r: (r.created_at, r.record_id), reverse=True)

    # 动态聚合策略分类顺序：引擎原生 multifactor 始终置顶，其次按 config.toml 配置顺序，其余按字母序，other 置末
    counts_by_cat: dict[str, int] = defaultdict(int)
    for r in rows:
        counts_by_cat[r.category_code] += 1

    ordered_cats: list[str] = [NATIVE_MULTIFACTOR_CATEGORY]
    for cfg_cat in custom_labels.keys():
        norm_c = cfg_cat.lower() if cfg_cat.lower() in (NATIVE_MULTIFACTOR_CATEGORY, DEFAULT_STRATEGY_CATEGORY) else cfg_cat
        if norm_c not in ordered_cats and norm_c != DEFAULT_STRATEGY_CATEGORY:
            if counts_by_cat.get(norm_c, 0) > 0:
                ordered_cats.append(norm_c)
    for meta_item in meta_by_sid.values():
        if isinstance(meta_item, Mapping) and meta_item.get("category"):
            c = str(meta_item["category"]).strip()
            norm_c = c.lower() if c.lower() in (NATIVE_MULTIFACTOR_CATEGORY, DEFAULT_STRATEGY_CATEGORY) else c
            if norm_c and norm_c not in ordered_cats and norm_c != DEFAULT_STRATEGY_CATEGORY:
                ordered_cats.append(norm_c)
    for c in sorted(counts_by_cat.keys()):
        if c not in ordered_cats and c != DEFAULT_STRATEGY_CATEGORY:
            ordered_cats.append(c)
    all_subpages = get_category_subpages(extra_subpages=extra_subpages)
    for sp in all_subpages:
        if sp.category not in ordered_cats and sp.category != DEFAULT_STRATEGY_CATEGORY:
            ordered_cats.append(sp.category)
    if counts_by_cat.get(DEFAULT_STRATEGY_CATEGORY, 0) > 0 or len(ordered_cats) == 1:
        ordered_cats.append(DEFAULT_STRATEGY_CATEGORY)

    # 组装各策略分类分页与挂接其下的附属研究子页（零断链校验：目标文件存在才渲染可点击链接）
    sf_stats = factor_index_stats if isinstance(factor_index_stats, Mapping) else {}
    category_tabs: list[BacktestHubCategoryTab] = []
    for cat_key in ordered_cats:
        c_code, c_lbl, c_desc = resolve_category_display(cat_key, custom_labels=custom_labels)
        sp_cards: list[BacktestHubSubpageCard] = []
        for sp in get_category_subpages(c_code, extra_subpages=extra_subpages):
            target_file = (settings.root / sp.rel_path_from_root).expanduser().resolve()
            # 兼容 data_root 与 root 分离覆盖场景
            if sp.rel_path_from_root.startswith("data/"):
                target_file = (settings.path("data") / sp.rel_path_from_root[len("data/"):]).expanduser().resolve()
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
        category_tabs.append(
            BacktestHubCategoryTab(
                code=c_code,
                slug=category_slug(c_code),
                label=sanitize_text(c_lbl, eff_ctx),
                description=sanitize_text(c_desc, eff_ctx),
                count=counts_by_cat.get(c_code, 0),
                subpages=tuple(sp_cards),
            )
        )

    latest_ts = max((r.created_at for r in rows if r.created_at), default=None)
    return BacktestHubView(
        generated_at=gen_at,
        rows=tuple(rows),
        category_tabs=tuple(category_tabs),
        total_records=len(rows),
        backtest_records_count=bt_count,
        multifactor_records_count=mf_count,
        with_report_count=with_report,
        latest_created_at=latest_ts,
    )


_BT_HUB_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  const tbl = document.getElementById('bt-hub-table');
  if (!tbl || !tbl.tBodies.length) return;
  const tbody = tbl.tBodies[0];
  const rows = Array.from(tbody.querySelectorAll('tr[data-hub-row]'));
  const emptyRow = document.getElementById('hub-empty-row');
  const tabs = Array.from(document.querySelectorAll('[data-cat-tab]'));
  const subPanels = Array.from(document.querySelectorAll('[data-subpage-panel]'));
  const qInput = document.getElementById('hub-search');
  const srcSel = document.getElementById('hub-source');
  const resetBtn = document.getElementById('hub-reset');
  const counter = document.getElementById('hub-count');
  const catDescEl = document.getElementById('hub-cat-desc');

  let activeCat = '';

  const applyFilter = () => {
    const q = qInput ? qInput.value.trim().toLocaleLowerCase() : '';
    const src = srcSel ? srcSel.value : '';
    let shown = 0;
    for (const tr of rows) {
      const okCat = activeCat === '' || tr.dataset.category === activeCat;
      const okSrc = src === '' || tr.dataset.source === src;
      const okQ = q === '' || (tr.dataset.search || '').toLocaleLowerCase().includes(q);
      const vis = okCat && okSrc && okQ;
      tr.hidden = !vis;
      if (vis) shown += 1;
    }
    if (emptyRow) emptyRow.hidden = shown > 0;
    if (counter) counter.textContent = '显示 ' + shown + ' / ' + rows.length + ' 条策略回测';
    for (const panel of subPanels) {
      const pCat = panel.dataset.subpagePanel || '';
      panel.hidden = activeCat === '' || pCat !== activeCat;
    }
  };

  const selectCategory = (catCode, updateHash) => {
    activeCat = catCode || '';
    let descText = '汇总全部完整策略历史回测与多因子合成方案，支持跨类型检索对比；点击上方策略类型分页可按流派查看并访问该类专属附属研究子页。';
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
  if (srcSel) srcSel.addEventListener('change', applyFilter);
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      if (qInput) qInput.value = '';
      if (srcSel) srcSel.value = '';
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
    rows.sort((a, b) => {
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
    for (const tr of rows) tbody.appendChild(tr);
    if (emptyRow) tbody.appendChild(emptyRow);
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


def render_backtest_hub_html(
    view: BacktestHubView,
    *,
    include_site_nav: bool = True,
) -> str:
    """渲染主入口一「历史回测中心」（总页导览 + 同级策略类型分页 + 策略分类下属研究子页挂接）。"""
    nav_html = (
        render_site_nav(
            "../../",
            active="backtest",
            breadcrumbs=(("总览入口", "../../index.html"), ("历史回测中心", None)),
        )
        if include_site_nav
        else ""
    )

    tab_buttons: list[str] = [
        f'<a href="#cat-all" class="cat-tab active" role="tab" aria-selected="true" '
        f'data-cat-tab="" data-cat-slug="cat-all" '
        f'data-cat-desc="汇总全部完整策略历史回测与多因子合成方案，支持跨类型检索对比；点击上方策略类型分页可按流派查看并访问该类专属附属研究子页。">'
        f'全部策略总览 <span class="tab-cnt">{view.total_records}</span></a>'
    ]
    subpage_panels_html: list[str] = []

    for tab in view.category_tabs:
        desc_text = tab.description or f"当前分类「{tab.label}」下的全部策略历史回测记录。"
        tab_buttons.append(
            f'<a href="#{_esc(tab.slug)}" class="cat-tab" role="tab" aria-selected="false" '
            f'data-cat-tab="{_esc(tab.code)}" data-cat-slug="{_esc(tab.slug)}" '
            f'data-cat-desc="{_esc(desc_text)}">'
            f'{_esc(tab.label)} <span class="tab-cnt">{tab.count}</span></a>'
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

    tr_list: list[str] = []
    for row in view.rows:
        src_badge = (
            '<span class="badge b-pub">多因子研究</span>'
            if row.source_kind == "multifactor_study"
            else '<span class="badge b-gold">策略回测</span>'
        )
        verdict_html = (
            f' <span class="badge {_esc(row.verdict_badge[1])}">{_esc(row.verdict_badge[0])}</span>'
            if row.verdict_badge
            else ""
        )
        rep_cell = (
            f'<td><a class="report-link" href="{_esc(row.report_href)}">查看报告</a>'
            f'<div class="sub-note"><code>{_esc(row.report_filename)}</code></div></td>'
            if row.report_href
            else '<td><span class="badge b-muted">未导出</span></td>'
        )
        search_blob = " ".join(
            part
            for part in (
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
        sort_ann = f"{row.ann_return_pct:.8f}" if row.ann_return_pct is not None else ""
        sort_tot = f"{row.total_return_pct:.8f}" if row.total_return_pct is not None else ""
        sort_sh = f"{row.sharpe_ratio:.8f}" if row.sharpe_ratio is not None else ""
        sort_mdd = f"{row.max_drawdown_pct:.8f}" if row.max_drawdown_pct is not None else ""
        sort_ex = f"{row.excess_ann_pct:.8f}" if row.excess_ann_pct is not None else ""
        sort_st2 = f"{row.stress_2x_value:.8f}" if row.stress_2x_value is not None else ""
        ann_sub = f'<div class="sub-note">{_esc(row.ann_return_sub)}</div>' if row.ann_return_sub else ""
        ex_sub = f'<div class="sub-note">{_esc(row.excess_sub)}</div>' if row.excess_sub else ""
        st2_sub = f'<div class="sub-note">{_esc(row.stress_2x_sub)}</div>' if row.stress_2x_sub else ""
        st2_main = (
            _fmt_pct_span(row.stress_2x_value)
            if row.stress_2x_value is not None
            else f'<span class="small muted">{_esc(row.stress_2x_display)}</span>'
        )
        if row.stress_2x_value is not None and row.source_kind == "multifactor_study":
            st2_main = f"超额 {_fmt_pct_span(row.stress_2x_value)}"
        elif row.stress_2x_value is not None:
            st2_main = f"年化 {_fmt_pct_span(row.stress_2x_value)}"

        tr_list.append(
            f'<tr data-hub-row="1" data-category="{_esc(row.category_code)}" '
            f'data-source="{_esc(row.source_kind)}" data-search="{_esc(search_blob)}" '
            f'data-sort-name="{_esc(row.display_name)}" '
            f'data-sort-ann="{sort_ann}" data-sort-tot="{sort_tot}" '
            f'data-sort-sharpe="{sort_sh}" data-sort-mdd="{sort_mdd}" '
            f'data-sort-excess="{sort_ex}" data-sort-stress2x="{sort_st2}" '
            f'data-sort-created="{_esc(row.created_at)}">'
            f'<td><b>{_esc(row.display_name)}</b> {src_badge}{verdict_html}'
            f'<div class="sub-note"><code>{_esc(row.subtitle)}</code></div></td>'
            f'<td><span class="badge b-cat">{_esc(row.category_label)}</span></td>'
            f'<td class="small">{_esc(row.date_range)}<div class="sub-note">{_esc(row.date_sub)}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(row.ann_return_pct)}</b>{ann_sub}</td>'
            f'<td class="num">{_fmt_pct_span(row.total_return_pct)}</td>'
            f'<td class="num">{_esc(_fmt_num(row.sharpe_ratio, 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_drawdown_pct(row.max_drawdown_pct))}</td>'
            f'<td class="num"><b>{_fmt_pct_span(row.excess_ann_pct)}</b>{ex_sub}</td>'
            f'<td class="num">{st2_main}{st2_sub}</td>'
            f'<td class="small">{_esc(_fmt_short_dt(row.created_at))}'
            f'<div class="sub-note"><code>{_esc(row.record_id)}</code></div></td>'
            f"{rep_cell}</tr>"
        )

    tr_list.append(
        '<tr id="hub-empty-row" hidden>'
        '<td colspan="11"><div class="empty">当前分类或检索条件下无匹配策略回测记录，可点击“重置筛选”查看全部。</div></td>'
        '</tr>'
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
        f'完整策略记录：<b>{view.total_records}</b> 条（策略回测 <b>{view.backtest_records_count}</b> 份 · 多因子合成方案 <b>{view.multifactor_records_count}</b> 份）　|　'
        f'已关联复盘报告：<b>{view.with_report_count}</b> 份　|　'
        f'策略分类：<b>{len(view.category_tabs)}</b> 类<br>'
        f'最新研究时间：<b>{_esc(_fmt_dt_str(view.latest_created_at))}</b>　|　'
        f'中心刷新时间：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>'
        "</div>\n"
        "</header>\n"
        '<div class="env-grid">'
        f'<div class="env gold"><div class="v">{view.total_records}</div><div class="k">完整策略回测 / 方案总计</div></div>'
        f'<div class="env"><div class="v">{view.backtest_records_count}</div><div class="k">策略引擎历史回测（bt_*.json）</div></div>'
        f'<div class="env"><div class="v">{view.multifactor_records_count}</div><div class="k">多因子合成研究方案（mfstudy_*.json）</div></div>'
        f'<div class="env"><div class="v">{view.with_report_count}</div><div class="k">已导出可点击复盘报告</div></div>'
        '</div>\n'
        f'<div class="cat-tabs" role="tablist" aria-label="策略类型分页">{"".join(tab_buttons)}</div>\n'
        f'{"".join(subpage_panels_html)}\n'
        '<section id="sec-bt-hub">\n'
        '  <h2><span class="num">1</span>全策略历史回测横向对比总表</h2>\n'
        '  <p class="lead" id="hub-cat-desc">汇总全部完整策略历史回测与多因子合成方案，支持跨类型检索对比；点击上方策略类型分页可按流派查看并访问该类专属附属研究子页。</p>\n'
        '  <div class="toolbar">\n'
        '    <label class="filter-lbl" for="hub-search">检索</label>\n'
        '    <input id="hub-search" type="search" placeholder="输入策略名、ID、分类、区间或档案号">\n'
        '    <select id="hub-source" aria-label="来源筛选">\n'
        '      <option value="">全部来源</option>\n'
        '      <option value="backtest">策略引擎回测 (bt_*)</option>\n'
        '      <option value="multifactor_study">多因子合成研究 (mfstudy_*)</option>\n'
        '    </select>\n'
        '    <button type="button" class="btn-reset" id="hub-reset">重置筛选</button>\n'
        f'    <span class="count-pill" id="hub-count">显示 {view.total_records} / {view.total_records} 条策略回测</span>\n'
        '  </div>\n'
        '  <div class="table-wrap">\n'
        '    <table id="bt-hub-table">\n'
        '      <thead><tr>\n'
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="name" data-sort-type="str" data-default-dir="asc">策略 / 方案名 <span class="sort-ind">↕</span></th>\n'
        '        <th>策略类型</th>\n'
        '        <th>回测区间</th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="ann" data-sort-type="num" data-default-dir="desc">年化收益 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="tot" data-sort-type="num" data-default-dir="desc">累计收益 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="sharpe" data-sort-type="num" data-default-dir="desc">夏普 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="mdd" data-sort-type="num" data-default-dir="asc">最大回撤 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="excess" data-sort-type="num" data-default-dir="desc">相对基准超额 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="stress2x" data-sort-type="num" data-default-dir="desc">2× 滑点 / 压测 <span class="sort-ind">↕</span></th>\n'
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="created" data-sort-type="str" data-default-dir="desc">研究时间 <span class="sort-ind">↕</span></th>\n'
        '        <th>复盘报告</th>\n'
        '      </tr></thead>\n'
        f'      <tbody>{"".join(tr_list)}</tbody>\n'
        '    </table>\n'
        '  </div>\n'
        '</section>\n'
        "<footer>"
        "本页面为纯单文件离线脱敏 HTML（零外链），统一汇总本机全部历史回测与多因子合成方案；不含本机绝对路径、凭据密钥与个人账户绝对资金额。<br>"
        f"历史回测中心 <code>{DEFAULT_BACKTEST_HUB_FILENAME}</code> · 刷新时间 {_esc(_fmt_dt_str(view.generated_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_BT_HUB_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def export_backtest_hub(
    settings: Settings,
    *,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    strategy_meta: Mapping[str, Mapping[str, Any]] | None = None,
    factor_index_stats: Mapping[str, Any] | None = None,
    extra_subpages: Sequence[CategorySubpage] = (),
    output_path: str | Path | None = None,
    now: datetime | None = None,
) -> ExportedBacktestHub:
    """聚合全部历史回测与多因子研究，脱敏自检并原子写入 `<private>/data/backtests/index.html`。"""
    default_dir = default_backtests_dir(settings)
    if output_path is not None:
        dest = _assert_backtest_report_dest(settings, Path(output_path))
    else:
        dest = _assert_backtest_report_dest(settings, default_dir / DEFAULT_BACKTEST_HUB_FILENAME)

    eff_bt = backtests
    eff_mf = multifactor_studies
    eff_meta = strategy_meta
    eff_sf = factor_index_stats
    if (eff_bt is None or eff_mf is None or eff_meta is None) and _BACKTEST_HUB_PROVIDER is not None:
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
    html_text = render_backtest_hub_html(view, include_site_nav=is_default_dir)
    html_leaks = find_leaks(html_text, ctx)
    if html_leaks:
        raise ReportError("历史回测中心脱敏自检未通过，已中止导出: " + "；".join(html_leaks))

    _atomic_write_text(dest, html_text)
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
    )


def get_strategy_meta_from_provider(settings: Settings) -> dict[str, dict[str, Any]]:
    """通过已注册的只读回测中心提供者读取策略元信息映射（无提供者时返回空字典）。"""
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
        prev = best.get(sid)
        if prev is None or ts > str(prev.get("created_at") or ""):
            pb = _pick_primary_benchmark(raw.get("benchmarks") or ())
            best[sid] = {
                "record_id": bid,
                "source_kind": "backtest",
                "href": href,
                "report_filename": fn,
                "date_range": f"{raw.get('start_date') or '—'} ~ {raw.get('end_date') or '—'}",
                "ann_return_pct": _opt_float(raw.get("annualized_return_pct")),
                "total_return_pct": _opt_float(raw.get("total_return_pct")),
                "sharpe_ratio": _opt_float(raw.get("sharpe_ratio")),
                "max_drawdown_pct": _opt_float(raw.get("max_drawdown_pct")),
                "excess_ann_pct": _opt_float(pb.get("excess_annualized_return_pct")) if pb else None,
                "benchmark_name": str(pb.get("name") or pb.get("board_code") or "") if pb else None,
                "created_at": ts,
            }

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

