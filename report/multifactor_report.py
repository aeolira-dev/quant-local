"""离线单文件脱敏多因子合成研究 HTML 报告与可检索总索引渲染器（纯标准库，零 research/polars/外链依赖）。

设计约束：
- 严格遵循 `report/` 单向依赖红线：仅导入标准库、`core`、`report.charts`、`report.sanitize`，
  严禁导入 `research`、`backtest`、`data`、`factors`、`strategies`、`entry`、`polars`、`pandas`、`sqlite3`、`urllib`；
- 索引数据采集沿用 `register_multifactor_index_provider` 回调注入，零重算、零本机绝对路径；
- 默认隔离落盘于 `<private>/data/research/multifactor_reports/`，强制剥离绝对金额与本机路径并通过 `find_leaks` 零泄漏闸门；
- 与单因子总索引 `../reports/index.html` 双向互跳，零外链 CDN/JS/CSS，打印友好。
"""

from __future__ import annotations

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
from report.charts import (
    render_bar_chart_svg,
    render_corr_bar_svg,
    render_line_chart_svg,
)
from report.sanitize import (
    ReportError,
    SanitizeContext,
    build_sanitize_context,
    find_leaks,
    sanitize_data,
)
from report.site_nav import SITE_NAV_CSS, rel_href, render_site_nav, site_nav_hrefs

DEFAULT_MULTIFACTOR_INDEX_FILENAME = "index.html"
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.\-]+")
_REPORT_REV_RE = re.compile(r"^(?P<report_id>.+?)(?:_r(?P<rev>\d+))?\.html$")

_AMOUNT_KEYS_TO_STRIP = frozenset(
    {
        "initial_cash_cents",
        "initial_cash_yuan",
        "cash_cents",
        "market_value_cents",
        "equity_cents",
        "cost_basis_cents",
        "gross_cents",
        "net_cash_delta_cents",
        "realized_pnl_cents",
        "unrealized_pnl_cents",
        "total_fees_cents",
    }
)

VERDICT_META: dict[str, tuple[str, str, str, int]] = {
    "pass": ("合格候选（可进入人工复核与前向模拟验收）", "v-pass", "b-pass", 0),
    "watch": ("观察待定（方向与统计成立但存在局部短板）", "v-watch", "b-watch", 1),
    "reject": ("淘汰（未达样本外显著或实战门槛）", "v-reject", "b-no", 2),
}

_INDEX_VERDICT_SHORT: dict[str, tuple[str, str, int]] = {
    "pass": ("合格候选", "b-pass", 0),
    "watch": ("观察待定", "b-watch", 1),
    "reject": ("淘汰", "b-no", 2),
}

_ROLE_LABELS: dict[str, tuple[str, str]] = {
    "score": ("综合打分", "b-pub"),
    "filter_drop": ("前端硬踢排雷", "b-no"),
    "penalty": ("单边尾部扣分", "b-gold"),
}

_SCORING_LABELS: dict[str, str] = {
    "rank": "Rank [0,100] 截面百分位",
    "zscore": "Z-Score 截面标准化",
}

_SPLIT_LABELS: dict[str, str] = {
    "train": "训练集",
    "valid": "验证集",
    "test": "样本外（测试集）",
    "is": "样本内",
    "oos": "样本外",
    "full": "全周期",
}

_GATE_META: dict[str, tuple[str, str, int, str]] = {
    "coverage_train": ("训练集综合分覆盖率", "ratio_pct", 1, "≥"),
    "coverage_valid": ("验证集综合分覆盖率", "ratio_pct", 1, "≥"),
    "coverage_test": ("样本外综合分覆盖率", "ratio_pct", 1, "≥"),
    "train_test_sign_match": ("训练集与样本外正向一致", "raw", 0, ""),
    "oos_rank_ic": ("样本外正向 RankIC", "signed_float", 4, "≥"),
    "oos_icir": ("样本外正向 ICIR", "signed_float", 3, "≥"),
    "multiple_testing_t_nw": ("多重检验校正显著性（t）", "signed_float", 2, "≥"),
    "yearly_direction_consistency": ("分年度正向一致率", "ratio_pct", 1, "≥"),
    "oos_monotonicity_5": ("样本外五分组单调性", "signed_float", 3, "≥"),
    "oos_long_alpha_vs_ew": ("样本外做多顶组相对初池超额", "signed_pct", 3, ">"),
    "oos_1x_excess_ann": ("样本外 1 倍滑点年化超额", "signed_pct", 2, ">"),
    "oos_1x_ir": ("样本外 1 倍滑点超额信息比率", "signed_float", 3, "≥"),
    "oos_2x_excess_ann": ("样本外 2 倍滑点年化超额", "signed_pct", 2, ">"),
    "top1_industry_pct_cap": ("样本外日均第一大行业占比上限", "plain_pct", 1, "≤"),
    "oos_bilateral_turnover_cap": ("样本外双边年化换手上限", "plain_pct", 1, "≤"),
}

PUBLIC_FACTOR_NAMES: dict[str, str] = {
    "amount_mean_20d": "20日均成交额",
    "book_to_market": "账面市值比(1/PB)",
    "debt_to_assets": "资产负债率",
    "deducted_ep_ttm": "扣非盈利收益率(E/P)",
    "earnings_cash_content_ttm": "盈利现金含量(TTM)",
    "equity_pledge_ratio": "股权质押占总股本比",
    "holder_net_trade_ratio_90d": "近90日股东净增减持占比",
    "holder_num_change_pct": "股东户数环比变化率",
    "log_market_cap": "对数总市值",
    "ma10_bias": "10日复权均线乖离率",
    "ma20_bias": "20日复权均线乖离率",
    "ma60_bias": "60日均线乖离率",
    "momentum_12_1": "12-1月中期动量",
    "moneyflow_net_inflow_rate": "主力资金净流入占比",
    "pullback_high_10d": "距10日高点回撤",
    "ret_5d": "5日复权收益率",
    "ret_20d": "20日复权收益率",
    "revenue_growth_ttm": "营业收入同比增速",
    "roe_ttm": "净资产收益率(ROE TTM)",
    "top10_float_ratio": "前十大流通股东合计占比",
    "turnover_mean_20d": "20日平均换手率",
    "upcoming_float_unlock_ratio_90d": "未来90日限售解禁占总股本比",
    "volatility_20d": "20日收益波动率",
    "volume_ratio_5d": "5日量比",
}

MultiFactorIndexDataProvider = Callable[
    [Settings],
    tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
]

_MULTIFACTOR_INDEX_DATA_PROVIDER: MultiFactorIndexDataProvider | None = None


def register_multifactor_index_provider(provider: MultiFactorIndexDataProvider) -> None:
    """由上层只读数据模块（如 research）注册多因子研究列表与样本内网格提供者，严守 report/ 单向依赖红线。"""
    global _MULTIFACTOR_INDEX_DATA_PROVIDER
    _MULTIFACTOR_INDEX_DATA_PROVIDER = provider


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


def _fmt_num(val: Any, digits: int = 3, *, signed: bool = False, suffix: str = "") -> str:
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


def _fmt_ratio_pct(val: Any, digits: int = 1) -> str:
    if not _is_finite(val):
        return "—"
    return f"{float(val) * 100.0:.{digits}f}%"


def _fmt_p_value(val: Any) -> str:
    if not _is_finite(val):
        return "—"
    p = float(val)
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _resolve_calmar(ann_ret: Any, mdd: Any, explicit: Any) -> float | None:
    val = _opt_float(explicit)
    if val is not None:
        return val
    a = _opt_float(ann_ret)
    d = _opt_float(mdd)
    if a is not None and d is not None and d > 1e-9:
        return round(a / d, 4)
    return None


def _compute_reject_rate_pct(bt: Mapping[str, Any]) -> float | None:
    filled = _opt_int(bt.get("filled_orders_count"))
    rejected = _opt_int(bt.get("rejected_orders_count"))
    if filled is None or rejected is None:
        return None
    total = filled + rejected
    if total <= 0:
        return 0.0
    return round(rejected / total * 100.0, 2)


def _fmt_days(val: Any) -> str:
    iv = _opt_int(val)
    return f"{iv}日" if iv is not None else "—"


def _extract_initial_cash_wan(raw_payload: Mapping[str, Any]) -> tuple[float, bool]:
    """从脱敏前原始多因子研究字典提取回测本金（单位：万元）及是否为缺省折算口径。"""
    if not isinstance(raw_payload, Mapping):
        return 100.0, True

    candidates: list[Mapping[str, Any]] = []
    bt_spec = raw_payload.get("backtest_spec")
    if isinstance(bt_spec, Mapping):
        candidates.append(bt_spec)
    candidates.append(raw_payload)
    bts = raw_payload.get("backtests")
    if isinstance(bts, Sequence) and not isinstance(bts, (str, bytes)):
        for item in bts:
            if isinstance(item, Mapping):
                candidates.append(item)
                break

    for src in candidates:
        yuan = _opt_float(src.get("initial_cash_yuan"))
        if yuan is not None and yuan > 0.0:
            return yuan / 10_000.0, False
        cents = _opt_float(src.get("initial_cash_cents"))
        if cents is not None and cents > 0.0:
            return cents / 1_000_000.0, False

    return 100.0, True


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


def _fmt_drawdown_pct(val: Any, digits: int = 2) -> str:
    num = _opt_float(val)
    if num is None:
        return "—"
    mag = abs(num)
    if mag < 1e-9:
        return f"0.{'0' * digits}%"
    return f"-{mag:.{digits}f}%"


def _heatmap_cell_style(ex: float) -> str:
    if ex > 1e-9:
        alpha = min(0.42, 0.08 + min(abs(ex), 12.0) / 12.0 * 0.34)
        return f"background:rgba(225,29,72,{alpha:.2f});color:#9f1239;font-weight:700"
    if ex < -1e-9:
        alpha = min(0.42, 0.08 + min(abs(ex), 12.0) / 12.0 * 0.34)
        return f"background:rgba(22,163,74,{alpha:.2f});color:#14532d;font-weight:700"
    return "background:#f8fafc;color:#475569"


def _matrix_bg_value(val: float | None) -> str:
    if val is None:
        return ""
    if val > 1e-9:
        return "rgba(225,29,72,0.07)"
    if val < -1e-9:
        return "rgba(22,163,74,0.07)"
    return ""


def _matrix_cell_bg(val: float | None) -> str:
    bg = _matrix_bg_value(val)
    return f' style="background:{bg}"' if bg else ""


def _short_scheme_header(sc: Mapping[str, Any]) -> tuple[str, str]:
    """返回矩阵精简列头 `(短标题, 完整悬停说明)`，避免冗长 scheme_id 挤占横向列宽。"""
    sid = str(sc.get("scheme_id") or "").strip()
    sname = str(sc.get("scheme_name") or "").strip()
    stage = str(sc.get("stage") or "").strip()
    method = str(sc.get("scoring_method") or "").strip()
    comp_cnt = sc.get("components_count")

    code = ""
    m = re.match(r"^([A-Za-z]{1,2}\d+)(?:[_\-\s]|$)", sid)
    if m:
        code = m.group(1).upper()
    elif re.match(r"^([A-Za-z]{1,2}\d+)(?:[_\-\s·:：]|$)", sname):
        code = re.match(r"^([A-Za-z]{1,2}\d+)", sname).group(1).upper()  # type: ignore[union-attr]

    clean_name = sname
    if code and clean_name:
        clean_name = re.sub(rf"^{re.escape(code)}[\s·_\-:：]+", "", clean_name, flags=re.IGNORECASE).strip()
    if len(clean_name) > 10:
        clean_name = clean_name[:9] + "…"

    if code and clean_name:
        short_lbl = f"{code} · {clean_name}"
    elif code:
        short_lbl = code
    elif clean_name:
        short_lbl = clean_name
    else:
        short_lbl = sid if len(sid) <= 14 else (sid[:13] + "…")

    tip_parts = [sid]
    if sname and sname != sid:
        tip_parts.append(sname)
    meta_bits = []
    if stage:
        meta_bits.append(f"阶段:{stage}")
    if method:
        meta_bits.append(f"合成:{method}")
    if _is_finite(comp_cnt):
        meta_bits.append(f"{int(comp_cnt)}个组分")
    if meta_bits:
        tip_parts.append("（" + " · ".join(meta_bits) + "）")
    return short_lbl, "｜".join(tip_parts)


def _estimate_full_from_yearly(
    yearly_rows: Sequence[Mapping[str, Any]],
) -> tuple[float | None, float | None, float | None]:
    """当历史旧版消融档案缺少全周期精确字段时，按逐年策略收益率连乘估算 `(累计%, 终值倍数, 年化%)`。"""
    valid: list[tuple[float, int]] = []
    for row in yearly_rows:
        if not isinstance(row, Mapping):
            continue
        r = _opt_float(row.get("strat_ret_pct"))
        if r is None:
            continue
        days = int(row.get("days") or 0)
        valid.append((r, days))
    if not valid:
        return None, None, None
    nav = 1.0
    total_days = 0
    for r, d in valid:
        nav *= max(0.0, 1.0 + r / 100.0)
        total_days += max(0, d)
    tot_ret = round((nav - 1.0) * 100.0, 2)
    end_mult = round(nav, 4)
    ann_ret: float | None = None
    if nav > 0.0:
        if total_days >= 20:
            ann_ret = round((nav ** (252.0 / float(total_days)) - 1.0) * 100.0, 2)
        elif len(valid) >= 1:
            ann_ret = round((nav ** (1.0 / float(len(valid))) - 1.0) * 100.0, 2)
    return tot_ret, end_mult, ann_ret


def _render_monthly_excess_heatmap(
    monthly_rows: Sequence[Mapping[str, Any]],
    yearly_rows: Sequence[Mapping[str, Any]] = (),
    *,
    title: str = "年度 × 月度超额收益热力矩阵（冻结主方案全周期 1x 滑点 · 红正绿负）",
) -> str:
    if not monthly_rows:
        return (
            '<div class="empty">当前历史档案未采集逐月超额明细（不补零）；'
            "重新运行多因子研究后将自动呈现年度 × 月度超额热力矩阵。</div>"
        )
    by_yr_mo: dict[str, dict[int, Mapping[str, Any]]] = {}
    for item in monthly_rows:
        if not isinstance(item, Mapping):
            continue
        ym = str(item.get("ym") or "").strip()
        yr = str(item.get("year") or ym[:4]).strip()
        mo = _opt_int(item.get("month"))
        if mo is None and len(ym) >= 7:
            mo = _opt_int(ym[5:7])
        if yr and mo is not None and 1 <= mo <= 12:
            by_yr_mo.setdefault(yr, {})[mo] = item
    if not by_yr_mo:
        return '<div class="empty">逐月超额明细格式为空，暂无法绘制年度 × 月度热力矩阵。</div>'

    yr_map = {str(r.get("year") or ""): r for r in yearly_rows if isinstance(r, Mapping)}
    years = sorted(by_yr_mo.keys())
    total_months = 0
    pos_months = 0
    body_rows: list[str] = []
    for yr in years:
        mo_map = by_yr_mo[yr]
        yr_pos = 0
        yr_cnt = 0
        cells: list[str] = [f"<td><b>{_esc(yr)}</b></td>"]
        for m in range(1, 13):
            rec = mo_map.get(m)
            ex = _opt_float(rec.get("excess_pct")) if rec is not None else None
            if ex is None:
                cells.append('<td class="hm-empty">—</td>')
                continue
            yr_cnt += 1
            total_months += 1
            if ex > 0.0:
                yr_pos += 1
                pos_months += 1
            st_s = _fmt_num(rec.get("strat_ret_pct"), 2, signed=True, suffix="%") if rec else "—"
            bn_s = _fmt_num(rec.get("bench_ret_pct"), 2, signed=True, suffix="%") if rec else "—"
            tip = f"{yr}-{m:02d}｜策略 {st_s}｜基准 {bn_s}｜超额 {ex:+.2f}%"
            cells.append(
                f'<td style="{_heatmap_cell_style(ex)}" title="{_esc(tip)}">{ex:+.1f}%</td>'
            )
        yr_rec = yr_map.get(yr)
        yr_ex = _opt_float(yr_rec.get("excess_pct")) if yr_rec else None
        yr_win = (yr_pos / yr_cnt * 100.0) if yr_cnt > 0 else None
        cells.append(f'<td class="num"><b>{_fmt_pct_span(yr_ex, 2)}</b></td>')
        cells.append(
            f'<td class="num">{f"{yr_win:.0f}%" if yr_win is not None else "—"}'
            f'<span class="sub-note"> ({yr_pos}/{yr_cnt})</span></td>'
        )
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    all_win_s = f"{pos_months / total_months * 100.0:.1f}%" if total_months > 0 else "—"
    m_headers = "".join(f'<th class="num">{m}月</th>' for m in range(1, 13))
    return (
        '<details class="archive" open>'
        f"<summary>{_esc(title)} · 共 {total_months} 个月（月度超额胜率 {all_win_s} · 点击折叠/展开）</summary>"
        '<div class="archive-body"><div class="table-wrap">'
        '<table class="hm-tbl"><thead><tr><th>年份</th>'
        f'{m_headers}<th class="num">全年超额</th><th class="num">月度胜率</th></tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody></table></div></div></details>'
    )


def _fmt_dt_str(raw: str | datetime | None) -> str:
    if raw is None:
        return "—"
    if isinstance(raw, datetime):
        dt = raw.astimezone(SHANGHAI) if raw.tzinfo is not None else raw.replace(tzinfo=SHANGHAI)
        return f"{dt.strftime('%Y-%m-%d %H:%M:%S')}（UTC+08:00）"
    txt = str(raw).strip()
    if not txt:
        return "—"
    try:
        dt = datetime.fromisoformat(txt)
        aware = dt.astimezone(SHANGHAI) if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)
        return f"{aware.strftime('%Y-%m-%d %H:%M:%S')}（UTC+08:00）"
    except ValueError:
        return txt


def _fmt_short_dt(raw: str) -> str:
    if not raw:
        return "—"
    try:
        dt = datetime.fromisoformat(raw)
        aware = dt.astimezone(SHANGHAI) if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)
        return aware.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return raw[:16]


def _fmt_factor_ref(fid: Any, factor_names: Mapping[str, str]) -> str:
    raw = str(fid or "").strip()
    if not raw:
        return "—"
    cn = str(factor_names.get(raw) or PUBLIC_FACTOR_NAMES.get(raw) or "").strip()
    return f"{cn}（{raw}）" if (cn and cn != raw) else raw


def _strip_sensitive_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _strip_sensitive_keys(v)
            for k, v in obj.items()
            if str(k) not in _AMOUNT_KEYS_TO_STRIP
        }
    if isinstance(obj, list):
        return [_strip_sensitive_keys(x) for x in obj]
    if isinstance(obj, tuple):
        return [_strip_sensitive_keys(x) for x in obj]
    return obj


def _split_regions_from_dict(split: Mapping[str, Any]) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    for key, label, fill in (
        ("train", "训练集", "rgba(37,99,235,0.06)"),
        ("valid", "验证集", "rgba(217,119,6,0.08)"),
        ("test", "样本外（测试集）", "rgba(225,29,72,0.08)"),
    ):
        win = split.get(key)
        if isinstance(win, dict) and win.get("start_date") and win.get("end_date"):
            regions.append(
                {
                    "label": label,
                    "start_x": str(win["start_date"]),
                    "end_x": str(win["end_date"]),
                    "fill": fill,
                }
            )
    return regions


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    a = path_a.expanduser().resolve()
    b = path_b.expanduser().resolve()
    return a == b or a in b.parents or b in a.parents


def _default_multifactor_reports_dir(settings: Settings) -> Path:
    rep_dir = (settings.path("data") / "research" / "multifactor_reports").expanduser().resolve()
    if _paths_overlap(rep_dir, SOURCE_ROOT):
        raise ReportError("隔离红线拦截：多因子研究报告目录不能与源码仓库重叠")
    return rep_dir


def _assert_isolated_report_dest(settings: Settings, dest: Path) -> Path:
    resolved = dest.expanduser().resolve()
    if _paths_overlap(resolved, SOURCE_ROOT):
        raise ReportError(f"隔离红线拦截：严禁将多因子研究报告写入源码仓库: {resolved.name}")
    allowed_root = (settings.path("data") / "research").expanduser().resolve()
    for forbidden in (
        settings.path("factors"),
        settings.path("strategies"),
        settings.path("runs"),
        settings.path("accounts"),
        settings.path("reports"),
    ):
        if _paths_overlap(resolved, forbidden):
            raise ReportError(f"隔离红线拦截：严禁将多因子研究报告写入受保护目录 {forbidden.name}/")
    if resolved != allowed_root and allowed_root not in resolved.parents:
        raise ReportError("隔离红线拦截：多因子研究报告必须写入 <private>/data/research/ 目录内")
    return resolved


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


# ---------------------------------------------------------------------------
# 视图与导出数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiFactorReportView:
    """多因子合成研究报告统一只读脱敏视图。"""

    study_id: str
    scheme_id: str
    scheme_name: str
    stage: str
    scoring_method: str
    requested_primary_scheme_id: str
    frozen_primary_scheme_id: str
    frozen_primary_rebalance_days: int
    is_frozen_primary: bool
    selection_audit: dict[str, Any]
    primary_spec: dict[str, Any]
    all_specs: tuple[dict[str, Any], ...]
    universe_spec: dict[str, Any]
    preprocess_spec: dict[str, Any]
    backtest_spec: dict[str, Any]
    split: dict[str, Any]
    universe_rows: int
    universe_trading_days: int
    has_delisted_stocks: bool
    component_diagnostics: dict[str, Any]
    coverage_by_split: dict[str, float]
    ic_decay_by_split: dict[str, Any]
    yearly_ic_by_horizon: dict[str, list[dict[str, Any]]]
    daily_ic_series: dict[str, list[dict[str, Any]]]
    quantiles_5: dict[str, dict[str, Any]]
    quantiles_10: dict[str, dict[str, Any]]
    quantile_nav_series: dict[str, Any]
    long_short_attribution: dict[str, Any]
    signal_turnover: dict[str, Any]
    backtests: tuple[dict[str, Any], ...]
    ablation_results: tuple[dict[str, Any], ...]
    rebalance_freq_results: tuple[dict[str, Any], ...]
    in_sample_grid: tuple[dict[str, Any], ...]
    uncapped_industry_comparison: dict[str, Any] | None
    neighbor_backtests: tuple[dict[str, Any], ...]
    stress_windows: tuple[dict[str, Any], ...]
    random_baseline: dict[str, Any] | None
    primary_horizon: int
    n_trials: int
    multiple_testing_method: str
    adjusted_p_value: float | None
    required_abs_t_stat: float
    gate_checks: tuple[dict[str, Any], ...]
    verdict: str
    verdict_label: str
    verdict_summary: str
    limitations: tuple[str, ...]
    warnings: tuple[str, ...]
    created_at: str
    generated_at: datetime
    elapsed_sec: float | None
    factor_names: dict[str, str] = field(default_factory=dict)
    raw_appendix: dict[str, Any] = field(default_factory=dict)
    initial_cash_wan: float = 100.0
    initial_cash_is_default: bool = True


@dataclass(frozen=True)
class ExportedMultiFactorReport:
    """一次多因子合成研究报告离线导出结果。"""

    study_id: str
    scheme_id: str
    verdict: str
    verdict_label: str
    html_path: Path
    html_filename: str
    chat_summary: str
    view: MultiFactorReportView
    leaks: tuple[str, ...] = ()
    index_html_path: Path | None = None
    index_html_filename: str | None = None


@dataclass(frozen=True)
class MultiFactorIndexRow:
    """多因子总索引表中的单行聚合视图。"""

    study_id: str
    scheme_id: str
    scheme_name: str
    stage: str
    scoring_method: str
    components_summary: str
    top_n: int
    buffer_size: int
    rebalance_every_n_days: int
    max_per_industry: int
    is_frozen_primary: bool
    verdict: str
    verdict_short_label: str
    verdict_label: str
    test_rank_ic: float | None
    test_icir: float | None
    test_t_nw: float | None
    is_2x_excess_ann_pct: float | None
    is_2x_ir: float | None
    oos_1x_excess_ann_pct: float | None
    oos_1x_ir: float | None
    oos_2x_excess_ann_pct: float | None
    oos_2x_ir: float | None
    oos_bilateral_turnover_pct: float | None
    mean_top1_industry_pct: float | None
    created_at: str
    report_filename: str | None
    oos_1x_sharpe: float | None = None
    oos_1x_calmar: float | None = None
    oos_1x_mdd_pct: float | None = None
    oos_1x_excess_mdd_pct: float | None = None
    oos_1x_excess_calmar: float | None = None
    oos_1x_underwater_days: int | None = None
    oos_1x_ann_ret_pct: float | None = None
    oos_1x_total_ret_pct: float | None = None
    full_1x_ann_ret_pct: float | None = None
    full_1x_total_ret_pct: float | None = None


@dataclass(frozen=True)
class MultiFactorIndexView:
    """多因子研究总索引只读脱敏视图。"""

    generated_at: datetime
    rows: tuple[MultiFactorIndexRow, ...]
    in_sample_grid_rows: tuple[dict[str, Any], ...]
    total_schemes: int
    with_report_count: int
    verdict_counts: dict[str, int]
    stages: tuple[str, ...]


@dataclass(frozen=True)
class ExportedMultiFactorIndex:
    """多因子研究总索引页导出结果。"""

    html_path: Path
    html_filename: str
    generated_at: datetime
    total_schemes: int
    with_report_count: int
    verdict_counts: dict[str, int]
    in_sample_grid_count: int
    view: MultiFactorIndexView
    leaks: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 视图构建
# ---------------------------------------------------------------------------


def build_multifactor_report_view(
    payload: Mapping[str, Any],
    *,
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> MultiFactorReportView:
    """将已落盘多因子研究字典脱敏并组装为只读报告视图。"""
    initial_cash_wan, initial_cash_is_default = _extract_initial_cash_wan(payload)
    eff_ctx = ctx or build_sanitize_context(None, include_account_amounts=False)
    clean = sanitize_data(_strip_sensitive_keys(dict(payload)), eff_ctx)
    gen_at = now or now_shanghai()
    if gen_at.tzinfo is None:
        gen_at = gen_at.replace(tzinfo=SHANGHAI)

    ic_decay = clean.get("ic_decay_by_split") if isinstance(clean.get("ic_decay_by_split"), dict) else {}
    te_dec = ic_decay.get("test") if isinstance(ic_decay.get("test"), dict) else {}
    te_pts = te_dec.get("points") if isinstance(te_dec.get("points"), list) else []
    horizons = sorted({int(p["horizon"]) for p in te_pts if isinstance(p, dict) and p.get("horizon")})
    primary_h = 20 if 20 in horizons else (horizons[-1] if horizons else 20)

    verdict = str(clean.get("verdict") or "reject").strip().lower()
    if verdict not in VERDICT_META:
        verdict = "reject"
    verdict_label = str(clean.get("verdict_label") or VERDICT_META[verdict][0])

    primary_spec = clean.get("primary_spec") if isinstance(clean.get("primary_spec"), dict) else {}
    scheme_id = str(clean.get("scheme_id") or primary_spec.get("scheme_id") or "scheme")
    scheme_name = str(clean.get("scheme_name") or primary_spec.get("name") or scheme_id)

    factor_names = {
        **PUBLIC_FACTOR_NAMES,
        **{
            str(k): str(v)
            for k, v in (clean.get("factor_names") or {}).items()
            if str(k).strip() and str(v).strip()
        },
    }

    return MultiFactorReportView(
        study_id=str(clean.get("study_id") or "mfstudy"),
        scheme_id=scheme_id,
        scheme_name=scheme_name,
        stage=str(clean.get("stage") or primary_spec.get("stage") or "primary"),
        scoring_method=str(clean.get("scoring_method") or primary_spec.get("scoring_method") or "rank"),
        requested_primary_scheme_id=str(clean.get("requested_primary_scheme_id") or scheme_id),
        frozen_primary_scheme_id=str(clean.get("frozen_primary_scheme_id") or scheme_id),
        frozen_primary_rebalance_days=int(clean.get("frozen_primary_rebalance_days") or 1),
        is_frozen_primary=bool(clean.get("is_frozen_primary", True)),
        selection_audit=dict(clean.get("selection_audit") or {}),
        primary_spec=dict(primary_spec),
        all_specs=tuple(dict(s) for s in (clean.get("all_specs") or ()) if isinstance(s, dict)),
        universe_spec=dict(clean.get("universe_spec") or {}),
        preprocess_spec=dict(clean.get("preprocess_spec") or {}),
        backtest_spec=dict(clean.get("backtest_spec") or {}),
        split=dict(clean.get("split") or {}),
        universe_rows=int(clean.get("universe_rows") or 0),
        universe_trading_days=int(clean.get("universe_trading_days") or 0),
        has_delisted_stocks=bool(clean.get("has_delisted_stocks", False)),
        component_diagnostics=dict(clean.get("component_diagnostics") or {}),
        coverage_by_split={
            str(k): float(v)
            for k, v in (clean.get("coverage_by_split") or {}).items()
            if _is_finite(v)
        },
        ic_decay_by_split=dict(ic_decay),
        yearly_ic_by_horizon={
            str(k): [dict(r) for r in v if isinstance(r, dict)]
            for k, v in (clean.get("yearly_ic_by_horizon") or {}).items()
            if isinstance(v, list)
        },
        daily_ic_series={
            str(k): [dict(p) for p in v if isinstance(p, dict)]
            for k, v in (clean.get("daily_ic_series") or {}).items()
            if isinstance(v, list)
        },
        quantiles_5={
            str(sp): {str(h): dict(q) for h, q in hm.items() if isinstance(q, dict)}
            for sp, hm in (clean.get("quantiles_5") or {}).items()
            if isinstance(hm, dict)
        },
        quantiles_10={
            str(sp): {str(h): dict(q) for h, q in hm.items() if isinstance(q, dict)}
            for sp, hm in (clean.get("quantiles_10") or {}).items()
            if isinstance(hm, dict)
        },
        quantile_nav_series=dict(clean.get("quantile_nav_series") or {}),
        long_short_attribution=dict(clean.get("long_short_attribution") or {}),
        signal_turnover=dict(clean.get("signal_turnover") or {}),
        backtests=tuple(dict(b) for b in (clean.get("backtests") or ()) if isinstance(b, dict)),
        ablation_results=tuple(dict(r) for r in (clean.get("ablation_results") or ()) if isinstance(r, dict)),
        rebalance_freq_results=tuple(
            dict(r) for r in (clean.get("rebalance_freq_results") or ()) if isinstance(r, dict)
        ),
        in_sample_grid=tuple(dict(r) for r in (clean.get("in_sample_grid") or ()) if isinstance(r, dict)),
        uncapped_industry_comparison=(
            dict(clean["uncapped_industry_comparison"])
            if isinstance(clean.get("uncapped_industry_comparison"), dict)
            else None
        ),
        neighbor_backtests=tuple(dict(r) for r in (clean.get("neighbor_backtests") or ()) if isinstance(r, dict)),
        stress_windows=tuple(dict(r) for r in (clean.get("stress_windows") or ()) if isinstance(r, dict)),
        random_baseline=(
            dict(clean["random_baseline"])
            if isinstance(clean.get("random_baseline"), dict)
            else None
        ),
        primary_horizon=primary_h,
        n_trials=max(1, int(clean.get("n_trials") or 1)),
        multiple_testing_method=str(clean.get("multiple_testing_method") or "bonferroni"),
        adjusted_p_value=_opt_float(clean.get("adjusted_p_value")),
        required_abs_t_stat=float(clean.get("required_abs_t_stat") or 2.0),
        gate_checks=tuple(dict(c) for c in (clean.get("gate_checks") or ()) if isinstance(c, dict)),
        verdict=verdict,
        verdict_label=verdict_label,
        verdict_summary=str(clean.get("verdict_summary") or ""),
        limitations=tuple(str(x) for x in (clean.get("limitations") or ())),
        warnings=tuple(str(w) for w in (clean.get("warnings") or ())),
        created_at=str(clean.get("created_at") or ""),
        generated_at=gen_at,
        elapsed_sec=_opt_float(clean.get("elapsed_sec")),
        factor_names=factor_names,
        raw_appendix=dict(clean),
        initial_cash_wan=initial_cash_wan,
        initial_cash_is_default=initial_cash_is_default,
    )


def _pick_split_pt(view: MultiFactorReportView, sp_key: str) -> dict[str, Any] | None:
    dec = view.ic_decay_by_split.get(sp_key)
    if not isinstance(dec, dict):
        return None
    pts = dec.get("points") or []
    for pt in pts:
        if isinstance(pt, dict) and int(pt.get("horizon") or 0) == view.primary_horizon:
            return pt
    return pts[-1] if (pts and isinstance(pts[-1], dict)) else None


def _pick_bt(view: MultiFactorReportView, window_name: str, slippage_mult: float) -> dict[str, Any] | None:
    for bt in view.backtests:
        if (
            str(bt.get("window_name") or "") == window_name
            and abs(float(bt.get("slippage_mult") or 1.0) - slippage_mult) < 1e-6
        ):
            return bt
    return None


# ---------------------------------------------------------------------------
# 6 大固定板块渲染
# ---------------------------------------------------------------------------


def _render_sec1_recipe_and_verdict(view: MultiFactorReportView) -> str:
    """默认展开第 2 节：合成配方、因子权重/封顶/排雷简表、盲选审计与最终定性结论。"""
    parts: list[str] = []
    v_cls = VERDICT_META.get(view.verdict, ("", "", "b-watch", 1))[2]
    req = [c for c in view.gate_checks if c.get("required", True)]
    req_pass = sum(1 for c in req if c.get("passed"))
    gate_phrase = f"核心必过项 <b>{req_pass}/{len(req)}</b> 通过 · <a href=\"#sec-6\">查看完整门禁清单 →</a>" if req else ""
    parts.append(
        f'<p class="lead"><span class="badge {v_cls}">{_esc(view.verdict_label)}</span>'
        f'{(" · " + gate_phrase) if gate_phrase else ""}</p>'
        f'<div class="cond"><div class="t">最终定性结论</div><div>{_esc(view.verdict_summary)}</div></div>'
    )

    scoring_cn = _SCORING_LABELS.get(view.scoring_method, view.scoring_method)
    preproc_cn = (
        "3×MAD 去极值 + 申万一级行业 + ln(total_mv) OLS 中性化"
        if bool(view.primary_spec.get("preprocess", True))
        else "原始截面（未做行业市值中性化）"
    )
    sa = view.selection_audit
    used_oos = bool(sa.get("used_oos_data", False))
    audit_badge = (
        '<span class="badge b-pass">严格仅用样本内（未偷看 OOS）</span>'
        if not used_oos
        else '<span class="badge b-no">警告：检测到 OOS 参与选择</span>'
    )
    parts.append(
        '<dl class="facts">'
        f'<div><dt>冻结主方案</dt><dd>{_esc(view.scheme_name)}（<code>{_esc(view.scheme_id)}</code>）</dd></div>'
        f'<div><dt>方案阶段 / 合成口径</dt><dd>{_esc(view.stage)} ｜ {_esc(scoring_cn)}</dd></div>'
        f'<div><dt>样本内盲选冻结</dt><dd>{audit_badge} · 每 <b>{view.frozen_primary_rebalance_days}</b> 日调仓（{int(sa.get("candidates_evaluated") or len(view.in_sample_grid))} 组网格）</dd></div>'
        f'<div><dt>基础因子截面预处理</dt><dd>{_esc(preproc_cn)}</dd></div>'
        f'<div><dt>标准初池规模</dt><dd>{view.universe_rows:,} 行 / {view.universe_trading_days:,} 交易日</dd></div>'
        f'<div><dt>退市股覆盖审计</dt><dd>{"已含退市股（无幸存者偏差）" if view.has_delisted_stocks else "未检出退市股（存在幸存者偏差风险）"}</dd></div>'
        '</dl>'
    )

    # 组分分工与规则表
    diag = view.component_diagnostics
    diag_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for bucket in ("score_components", "filter_components", "penalty_components"):
        for item in diag.get(bucket) or ():
            if isinstance(item, dict):
                diag_by_key[(str(item.get("factor_id") or ""), str(item.get("role") or ""))] = item

    comp_rows: list[str] = []
    for comp in view.primary_spec.get("components") or ():
        if not isinstance(comp, dict):
            continue
        fid = str(comp.get("factor_id") or "")
        role = str(comp.get("role") or "score")
        role_lbl, role_cls = _ROLE_LABELS.get(role, (role, "b-muted"))
        d = int(comp.get("direction") or 1)
        dir_lbl = "+1（高值优先）" if d >= 0 else "-1（低值优先）"
        stat = diag_by_key.get((fid, role)) or {}
        if role == "score":
            nw = stat.get("normalized_weight")
            rule_s = f'权重 {float(comp.get("weight") or 1.0):g}' + (f'（占比 {float(nw)*100:.1f}%）' if _is_finite(nw) else "")
            if comp.get("cap_quantile") is not None:
                rule_s += f'；头部封顶 P{float(comp["cap_quantile"]):g}'
            trig_s = f'封顶率 {_fmt_ratio_pct(stat.get("capped_rate"))}' if comp.get("cap_quantile") is not None else "无封顶"
        elif role == "filter_drop":
            tq = float(comp.get("tail_quantile") or 90.0)
            rule_s = f'前端硬踢最差 {100.0 - tq:g}%（尾部 ≥ P{tq:g}）'
            trig_s = f'剔除率 {_fmt_ratio_pct(stat.get("triggered_rate"))}'
        else:
            tq = float(comp.get("tail_quantile") or 90.0)
            pts = float(comp.get("penalty_points") or 10.0)
            rule_s = f'最差 {100.0 - tq:g}%（≥ P{tq:g}）扣 -{pts:g} 分，其余 0 分'
            trig_s = f'触发率 {_fmt_ratio_pct(stat.get("triggered_rate"))}'
        comp_rows.append(
            f'<tr><td><b>{_esc(_fmt_factor_ref(fid, view.factor_names))}</b></td>'
            f'<td><span class="badge {role_cls}">{_esc(role_lbl)}</span></td>'
            f'<td class="num">{_esc(dir_lbl)}</td>'
            f'<td>{_esc(rule_s)}</td>'
            f'<td class="num">{_esc(_fmt_ratio_pct(stat.get("valid_coverage")))}</td>'
            f'<td class="num">{_esc(trig_s)}</td></tr>'
        )
    parts.append(
        '<h3>2.1 因子权重、封顶与排雷规则简表</h3>'
        '<div class="table-wrap"><table><thead><tr><th>因子</th><th>角色分工</th><th class="num">方向</th>'
        '<th>合成 / 封顶 / 排雷规则</th><th class="num">有效覆盖率</th><th class="num">触发 / 封顶比例</th></tr></thead>'
        f'<tbody>{"".join(comp_rows)}</tbody></table></div>'
    )

    # 组分样本内相关性矩阵
    pw = diag.get("pairwise_in_sample_corr")
    if isinstance(pw, dict) and len(pw) >= 2:
        cols = list(pw.keys())
        corr_items: list[tuple[str, float, str]] = []
        for i, ca in enumerate(cols):
            row_m = pw.get(ca) or {}
            for cb in cols[i + 1 :]:
                v = row_m.get(cb)
                if _is_finite(v):
                    lbl = f"{ca.removesuffix('_clean')} × {cb.removesuffix('_clean')}"
                    corr_items.append((lbl, float(v), "组分两两相关"))
        if corr_items:
            parts.append(
                render_corr_bar_svg(
                    corr_items,
                    threshold=0.70,
                    title="图 1：配方组分样本内（Train + Valid）两两截面秩相关性",
                )
            )
    return "".join(parts)


def _render_sec1_universe_audit(view: MultiFactorReportView) -> str:
    """折叠审计抽屉 1：样本内盲选规则、标准 PIT 初池口径与三段严格隔离切分。"""
    sa = view.selection_audit
    used_oos = bool(sa.get("used_oos_data", False))
    audit_badge = (
        '<span class="badge b-pass">严格仅用样本内（未偷看 OOS）</span>'
        if not used_oos
        else '<span class="badge b-no">警告：检测到 OOS 参与选择</span>'
    )
    u_map = view.universe_spec
    sp = view.split
    tr = sp.get("train") or {}
    va = sp.get("valid") or {}
    te = sp.get("test") or {}
    boards_s = "/".join(str(b) for b in (u_map.get("boards") or ())) or "主板+双创"
    amt_m = u_map.get("min_amount_mean_20d")
    fmv_m = u_map.get("min_float_mv")
    fmv_q = u_map.get("max_float_mv_quantile")
    return (
        '<div class="cond">'
        f'<div class="t">样本内盲选冻结审计 {audit_badge}</div>'
        f'<p class="small">样本内盲选区间：<code>{_esc(sa.get("in_sample_scope") or "—")}</code>　|　'
        f'候选网格总数：<b>{int(sa.get("candidates_evaluated") or len(view.in_sample_grid))}</b> 组　|　'
        f'冻结主方案：<code>{_esc(view.frozen_primary_scheme_id)}</code>（每 <b>{view.frozen_primary_rebalance_days}</b> 交易日调仓）</p>'
        f'<p class="small muted">{_esc(sa.get("rule_description") or "仅依据 Train + Valid 样本内指标按确定性规则盲选冻结，严禁偷看 Test(OOS)。")}</p>'
        '</div>'
        '<h3>标准 PIT 初池口径与三段严格隔离切分</h3>'
        '<div class="table-wrap"><table><thead><tr><th>分段</th><th>起止日期</th><th class="num">交易日数</th>'
        '<th class="num">综合分有效覆盖率</th><th>用途纪律</th></tr></thead><tbody>'
        f'<tr><td><b>训练集 (Train)</b></td><td>{_esc(tr.get("start_date"))} 至 {_esc(tr.get("end_date"))}</td>'
        f'<td class="num">{int(tr.get("count") or 0)}</td><td class="num">{_esc(_fmt_ratio_pct(view.coverage_by_split.get("train")))}</td>'
        '<td>样本内评估与主方案盲选</td></tr>'
        f'<tr><td><b>验证集 (Valid)</b></td><td>{_esc(va.get("start_date"))} 至 {_esc(va.get("end_date"))}</td>'
        f'<td class="num">{int(va.get("count") or 0)}</td><td class="num">{_esc(_fmt_ratio_pct(view.coverage_by_split.get("valid")))}</td>'
        '<td>与训练集共同组成样本内盲选窗口</td></tr>'
        f'<tr><td><b>样本外 (Test / OOS)</b></td><td>{_esc(te.get("start_date"))} 至 {_esc(te.get("end_date"))}</td>'
        f'<td class="num">{int(te.get("count") or 0)}</td><td class="num">{_esc(_fmt_ratio_pct(view.coverage_by_split.get("test")))}</td>'
        '<td>严格盲测验收（不参与主方案与调仓频率选择）</td></tr>'
        '</tbody></table></div>'
        f'<p class="small muted">标准初池：板块({boards_s}) · 上市 ≥ {int(u_map.get("min_listed_days") or 180)} 天 · '
        f'PIT 非 ST / 非停牌 · 20 日均额去后 {int(round(float(u_map.get("liquidity_bottom_quantile") or 0.2) * 100))}%'
        f'{f" 且 ≥ {float(amt_m)/1e4:.0f} 万" if _is_finite(amt_m) else ""} · '
        f'流通市值{f" ≥ {float(fmv_m)/1e8:g} 亿" if _is_finite(fmv_m) else ""}'
        f'{f" 且 ≤ P{int(round(float(fmv_q)*100))}" if _is_finite(fmv_q) else ""} · '
        f'三项硬排雷（重述冷静期 {int(u_map.get("restatement_cooldown_days") or 0)}d / 质押 / 解禁） · '
        f'净化隔离带 embargo = {int(sp.get("embargo_days") or 0)} 交易日 · 缺数全程保持 null（严禁静默填零）。</p>'
    )


def _render_sec2_ic_and_quantiles(view: MultiFactorReportView) -> str:
    parts: list[str] = [
        '<p class="lead">综合分已按各组分方向对齐（值越高越看多），全部前向收益均在各切分内部按次日开盘（next_open）口径独立计算，'
        '多日持有期自动启用 Newey-West HAC 自相关校正。</p>'
    ]

    te_pt = _pick_split_pt(view, "test")
    t_nw = _opt_float(te_pt.get("rank_ic_t_stat")) if te_pt else None
    t_iid = _opt_float(te_pt.get("rank_ic_t_stat_iid")) if te_pt else None
    te_dec = view.ic_decay_by_split.get("test") if isinstance(view.ic_decay_by_split, dict) else {}
    peak_h = (te_dec or {}).get("peak_horizon") or view.primary_horizon
    half_h = (te_dec or {}).get("half_life_horizon")

    parts.append(
        '<div class="env-grid">'
        f'<div class="env"><div class="v">{view.n_trials} 次</div><div class="k">累计试错记账（含本次消融×调仓网格）</div></div>'
        f'<div class="env gold"><div class="v">{("t = " + _fmt_num(t_nw, 2, signed=True)) if t_nw is not None else "—"}</div>'
        f'<div class="k">样本外 {view.primary_horizon}日 校正 t 值（要求 ≥ {view.required_abs_t_stat:.2f}，普通 t = {_esc(_fmt_num(t_iid, 2, signed=True))}）</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_p_value(view.adjusted_p_value))}</div><div class="k">Bonferroni 多重检验校正 p 值（α = 0.05）</div></div>'
        f'<div class="env"><div class="v">{int(peak_h)}日</div><div class="k">样本外峰值持有期（半衰期：{f"{int(half_h)}日" if half_h else "未衰减过半"}）</div></div>'
        '</div>'
    )

    # 三段 × H1/H5/H10/H20 IC 衰减表
    ic_rows: list[str] = []
    for sp_lbl, sp_key in (("训练集", "train"), ("验证集", "valid"), ("样本外（测试集）", "test")):
        dec = view.ic_decay_by_split.get(sp_key)
        if not isinstance(dec, dict):
            continue
        for pt in dec.get("points") or ():
            if not isinstance(pt, dict):
                continue
            h = int(pt.get("horizon") or 0)
            ic_rows.append(
                f'<tr><td><b>{sp_lbl}</b></td><td class="num">H{h}（{h}日）</td>'
                f'<td class="num">{int(pt.get("evaluated_days") or 0)}</td>'
                f'<td class="num"><b>{_esc(_fmt_num(pt.get("rank_ic_mean"), 4, signed=True))}</b></td>'
                f'<td class="num">{_esc(_fmt_num(pt.get("rank_ic_std"), 4))}</td>'
                f'<td class="num">{_esc(_fmt_num(pt.get("icir"), 3, signed=True))}</td>'
                f'<td class="num"><b>{_esc(_fmt_num(pt.get("rank_ic_t_stat"), 2, signed=True))}</b></td>'
                f'<td class="num muted">{_esc(_fmt_num(pt.get("rank_ic_t_stat_iid"), 2, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_ratio_pct(pt.get("rank_ic_win_rate")))}</td></tr>'
            )
    if ic_rows:
        parts.append(
            '<h3>2.1 综合分三段 IC 衰减表（H1 / H5 / H10 / H20）</h3>'
            '<div class="table-wrap"><table><thead><tr><th>分段</th><th class="num">持有期</th>'
            '<th class="num">有效交易日</th><th class="num">RankIC 均值</th><th class="num">RankIC 标准差</th>'
            '<th class="num">ICIR</th><th class="num">校正 t 值</th><th class="num">普通 t 值</th>'
            '<th class="num">正向胜率</th></tr></thead>'
            f'<tbody>{"".join(ic_rows)}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">暂无综合分 IC 衰减记录。</div>')

    # 累计 RankIC 与 60 日滚动稳定性 SVG 折线图
    h_key = str(view.primary_horizon)
    ic_pts = view.daily_ic_series.get(h_key) or (next(iter(view.daily_ic_series.values())) if view.daily_ic_series else [])
    regions = _split_regions_from_dict(view.split)
    if ic_pts:
        cum_pts = [(str(p["d"]), float(p["cum_ic"])) for p in ic_pts if _is_finite(p.get("cum_ic"))]
        roll_pts = [(str(p["d"]), float(p["roll60_ic"])) for p in ic_pts if _is_finite(p.get("roll60_ic"))]
        parts.append(
            render_line_chart_svg(
                [
                    {
                        "label": f"综合分累计 RankIC（H{view.primary_horizon}）",
                        "points": cum_pts,
                        "color": "#e11d48",
                        "fill_rgba": "rgba(225,29,72,0.08)",
                        "stroke_width": 2.3,
                    }
                ],
                title=f"图 2A：综合分全周期累计 RankIC 曲线（H{view.primary_horizon}，标出训练 / 验证 / 样本外边界）",
                y_format="{:+.2f}",
                ref_line=0.0,
                ref_label="零轴",
                regions=regions,
            )
        )
        if len(roll_pts) >= 2:
            parts.append(
                render_line_chart_svg(
                    [
                        {
                            "label": f"60 日滚动 RankIC（H{view.primary_horizon}）",
                            "points": roll_pts,
                            "color": "#2563eb",
                            "fill_rgba": "rgba(37,99,235,0.08)",
                            "stroke_width": 1.9,
                        }
                    ],
                    height=220,
                    title="图 2B：60 日滚动 RankIC 稳定性（检验近期是否失效或反转）",
                    y_format="{:+.3f}",
                    ref_line=0.0,
                    ref_label="零轴",
                    regions=regions,
                )
            )
    else:
        parts.append('<div class="empty">暂无每日 RankIC 序列，无法绘制累计与 60 日滚动曲线。</div>')

    # 多空归因 + 5 分组表 + 样本外十分组柱状图
    te_attr5 = (view.long_short_attribution.get("test") or {}).get("q5") if isinstance(view.long_short_attribution, dict) else None
    te_attr10 = (view.long_short_attribution.get("test") or {}).get("q10") if isinstance(view.long_short_attribution, dict) else None
    if isinstance(te_attr5, dict):
        parts.append(
            '<div class="env-grid">'
            f'<div class="env gold"><div class="v">{_fmt_pct_span(te_attr5.get("long_excess_ew_pct"), 3)}</div>'
            f'<div class="k">样本外 Q5 做多顶组超初池等权（胜率 {_esc(_fmt_ratio_pct(te_attr5.get("long_beat_ew_rate")))}）</div></div>'
            f'<div class="env"><div class="v">{_fmt_pct_span(te_attr5.get("short_excess_ew_pct"), 3)}</div>'
            '<div class="k">样本外 Q1 做空底组超初池等权</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_ratio_pct(te_attr5.get("long_contribution_share"), 0))}</div>'
            '<div class="k">多头端贡献占比（防空头驱动假多头）</div></div>'
            f'<div class="env"><div class="v">{_fmt_pct_span((te_attr10 or {}).get("long_excess_ew_pct"), 3)}</div>'
            f'<div class="k">样本外 D10 顶组超初池等权（胜率 {_esc(_fmt_ratio_pct((te_attr10 or {}).get("long_beat_ew_rate")))}）</div></div>'
            '</div>'
        )

    q5_rows: list[str] = []
    for sp_lbl, sp_key in (("训练集", "train"), ("验证集", "valid"), ("样本外（测试集）", "test")):
        hm = view.quantiles_5.get(sp_key) or {}
        for h_str in sorted(hm.keys(), key=lambda x: int(x)):
            q = hm[h_str]
            means = q.get("group_mean_returns_pct") or []
            if len(means) < 5:
                continue
            q5_rows.append(
                f'<tr><td><b>{sp_lbl}</b></td><td class="num">H{h_str}</td>'
                + "".join(f'<td class="num">{_fmt_pct_span(means[i], 3)}</td>' for i in range(5))
                + f'<td class="num"><b>{_fmt_pct_span(q.get("directional_spread_pct"), 3)}</b></td>'
                + f'<td class="num"><b>{_esc(_fmt_num(q.get("directional_monotonicity"), 3, signed=True))}</b></td></tr>'
            )
    if q5_rows:
        parts.append(
            '<h3>2.2 五分组期均收益与样本外十分组单调性</h3>'
            '<div class="table-wrap"><table><thead><tr><th>分段</th><th class="num">持有期</th>'
            '<th class="num">Q1（最低）</th><th class="num">Q2</th><th class="num">Q3</th><th class="num">Q4</th>'
            '<th class="num">Q5（做多顶组）</th><th class="num">Q5−Q1 差</th><th class="num">单调性</th></tr></thead>'
            f'<tbody>{"".join(q5_rows)}</tbody></table></div>'
        )

    q10_te = view.quantiles_10.get("test") or {}
    if q10_te:
        h_sel = h_key if h_key in q10_te else sorted(q10_te.keys(), key=lambda x: int(x))[-1]
        q10 = q10_te[h_sel]
        exs = q10.get("group_excess_ew_pct") if isinstance(q10, dict) else None
        if isinstance(exs, list) and len(exs) == 10:
            parts.append(
                render_bar_chart_svg(
                    [f"D{i:02d}" for i in range(1, 11)],
                    [
                        {
                            "label": f"样本外 H{h_sel} 相对初池超额",
                            "values": [float(v) for v in exs],
                            "pos_color": "#e11d48",
                            "neg_color": "#16a34a",
                            "pos_label": "跑赢初池",
                            "neg_label": "跑输初池",
                        }
                    ],
                    title=f"图 2C：样本外十分组 D01→D10 相对初池等权期均超额（H{h_sel}，单调性 {_fmt_num(q10.get('directional_monotonicity'), 3, signed=True)}）",
                    y_format="{:+.2f}%",
                )
            )
    return "".join(parts)


def _render_multi_scheme_comparison_matrices(view: MultiFactorReportView) -> str:
    """渲染《多方案逐年 & 压力区间横向对比矩阵》（精简表头 + [实际收益 | 超额收益 | 详细模式] 纯前端一键切换，兼容旧档案）。"""
    parts: list[str] = [
        '<div class="matrix-head" id="sec-3-matrix">'
        '<div><h3>1.3 多方案逐年 &amp; 压力区间横向对比矩阵</h3>'
        '<p class="lead">默认以<b>实际收益</b>大字展示各方案真实盈亏（副行标超额收益），可一键切换至超额收益视角或详细风控模式；悬停表头查看完整方案 ID 与配方。</p></div>'
        '<div class="mode-switch" role="group" aria-label="矩阵视图模式切换" data-matrix-switch="mf-scheme-matrices">'
        '<button type="button" class="mode-btn active" data-mode="actual" aria-pressed="true">实际收益</button>'
        '<button type="button" class="mode-btn" data-mode="excess" aria-pressed="false">超额收益</button>'
        '<button type="button" class="mode-btn" data-mode="detail" aria-pressed="false">详细模式</button>'
        '</div></div>'
    ]
    schemes = [r for r in view.ablation_results if isinstance(r, Mapping)]
    if not schemes:
        parts.append('<div class="empty">本次运行未包含消融对照方案，无法绘制多方案横向对比矩阵。</div>')
        return "".join(parts)

    def _build_scheme_headers() -> str:
        ths: list[str] = []
        for sc in schemes:
            sid = str(sc.get("scheme_id") or "")
            short_lbl, full_tip = _short_scheme_header(sc)
            frozen_badge = ' <span class="badge b-pass">冻结</span>' if sc.get("is_frozen_primary") else ""
            ths.append(
                f'<th class="num" data-scheme-id="{_esc(sid)}" title="{_esc(full_tip)}">'
                f'<b>{_esc(short_lbl)}</b>{frozen_badge}</th>'
            )
        return "".join(ths)

    sc_headers = _build_scheme_headers()
    matrix_blocks: list[str] = []

    # 3.3A 逐年收益与超额横向对比矩阵
    yr_by_scheme: list[dict[str, Mapping[str, Any]]] = []
    all_years_set: set[str] = set()
    bench_by_year: dict[str, float | None] = {}
    for sc in schemes:
        ymap: dict[str, Mapping[str, Any]] = {}
        for item in sc.get("yearly_breakdown") or ():
            if not isinstance(item, Mapping):
                continue
            yk = str(item.get("year") or "").strip()
            if not yk:
                continue
            ymap[yk] = item
            all_years_set.add(yk)
            if yk not in bench_by_year or bench_by_year[yk] is None:
                bench_by_year[yk] = _opt_float(item.get("bench_ret_pct"))
        yr_by_scheme.append(ymap)

    if all_years_set:
        years_sorted = sorted(all_years_set)
        pos_cnts = [0] * len(schemes)
        pos_abs_cnts = [0] * len(schemes)
        tot_cnts = [0] * len(schemes)
        yr_tr_list: list[str] = []
        for yr in years_sorted:
            tds = [
                f'<td class="num"><b>{_esc(yr)}</b></td>',
                f'<td class="num">{_fmt_pct_span(bench_by_year.get(yr), 1)}</td>',
            ]
            for s_idx, ymap in enumerate(yr_by_scheme):
                rec = ymap.get(yr)
                if rec is None:
                    tds.append('<td class="num muted">—</td>')
                    continue
                ex = _opt_float(rec.get("excess_pct"))
                st = _opt_float(rec.get("strat_ret_pct"))
                ir_v = _opt_float(rec.get("ir"))
                smdd = _opt_float(rec.get("strat_mdd_pct"))
                if ex is not None or st is not None:
                    tot_cnts[s_idx] += 1
                if ex is not None and ex > 0.0:
                    pos_cnts[s_idx] += 1
                if st is not None and st > 0.0:
                    pos_abs_cnts[s_idx] += 1
                bg_act = _matrix_bg_value(st)
                bg_ex = _matrix_bg_value(ex)
                style_attr = f' style="background:{bg_act}"' if bg_act else ""
                tip = (
                    f"{yr}｜策略 {_fmt_num(st, 2, signed=True, suffix='%')}｜"
                    f"超额 {_fmt_num(ex, 2, signed=True, suffix='%')}｜"
                    f"IR {_fmt_num(ir_v, 2, signed=True)}｜绝对回撤 {_fmt_num(smdd, 2, suffix='%')}"
                )
                tds.append(
                    f'<td class="num mx-cell" data-bg-actual="{_esc(bg_act)}" data-bg-excess="{_esc(bg_ex)}" '
                    f'title="{_esc(tip)}"{style_attr}>'
                    f'<div class="m-actual"><div class="mx-main">{_fmt_pct_span(st, 1)}</div>'
                    f'<div class="sub-note">超额 {_esc(_fmt_num(ex, 1, signed=True, suffix="%"))}</div></div>'
                    f'<div class="m-excess"><div class="mx-main">{_fmt_pct_span(ex, 1)}</div>'
                    f'<div class="sub-note">策略 {_esc(_fmt_num(st, 1, signed=True, suffix="%"))}</div></div>'
                    f'<div class="m-detail sub-note">IR {_esc(_fmt_num(ir_v, 2, signed=True))} · 回撤 {_esc(_fmt_num(smdd, 1, suffix="%"))}</div>'
                    "</td>"
                )
            yr_tr_list.append(f"<tr>{''.join(tds)}</tr>")

        sum_tds = ['<td class="num"><b>盈利 / 正超额年</b></td>', '<td class="num muted">—</td>']
        for s_idx, sc in enumerate(schemes):
            cnt = tot_cnts[s_idx]
            pos = pos_cnts[s_idx]
            pos_abs = pos_abs_cnts[s_idx]
            rate_ex = f"{pos / cnt * 100.0:.0f}%" if cnt > 0 else "—"
            rate_abs = f"{pos_abs / cnt * 100.0:.0f}%" if cnt > 0 else "—"
            oos_ann = _opt_float(sc.get("oos_1x_ann_ret_pct"))
            oos_ex = _opt_float(sc.get("oos_1x_excess_ann_pct"))
            sum_tds.append(
                f'<td class="num">'
                f'<div class="m-actual"><b>{pos_abs}/{cnt} 年盈利（{rate_abs}）</b>'
                f'<div class="sub-note">OOS 1x 年化 {_fmt_pct_span(oos_ann, 1)}</div></div>'
                f'<div class="m-excess"><b>{pos}/{cnt} 年正超额（{rate_ex}）</b>'
                f'<div class="sub-note">OOS 1x 超额 {_fmt_pct_span(oos_ex, 1)}</div></div>'
                f'<div class="m-detail sub-note">正超额 {pos}/{cnt} 年（{rate_ex}）</div></td>'
            )
        yr_tr_list.append(f'<tr class="row-hl">{"".join(sum_tds)}</tr>')

        matrix_blocks.append(
            '<h4>3.3A 全周期分年度收益与超额横向对比（1x 滑点）</h4>'
            '<div class="table-wrap"><table class="mx-tbl"><thead><tr><th class="num">年份</th><th class="num">基准收益</th>'
            f'{sc_headers}</tr></thead><tbody>{"".join(yr_tr_list)}</tbody></table></div>'
        )
    else:
        matrix_blocks.append(
            '<div class="empty">当前历史档案未采集各消融方案的逐年明细（历史旧版档案）；'
            "重新运行多因子研究后将自动呈现多方案逐年超额横向对比矩阵。</div>"
        )

    # 3.3B 压力区间横向对比矩阵
    sw_order: list[tuple[str, str, str]] = []
    seen_sw: set[str] = set()
    sw_by_scheme: list[dict[str, Mapping[str, Any]]] = []
    sw_bench: dict[str, tuple[float | None, int]] = {}
    for sc in schemes:
        smap: dict[str, Mapping[str, Any]] = {}
        for item in sc.get("stress_windows") or ():
            if not isinstance(item, Mapping):
                continue
            nm = str(item.get("name") or "").strip()
            if not nm:
                continue
            smap[nm] = item
            if nm not in seen_sw:
                seen_sw.add(nm)
                sw_order.append(
                    (
                        nm,
                        str(item.get("actual_start") or item.get("start_date") or ""),
                        str(item.get("actual_end") or item.get("end_date") or ""),
                    )
                )
            b_v = _opt_float(item.get("bench_ret_pct"))
            d_cnt = int(item.get("days") or 0)
            prev_b, prev_d = sw_bench.get(nm, (None, 0))
            if prev_b is None and b_v is not None:
                sw_bench[nm] = (b_v, max(prev_d, d_cnt))
            elif nm not in sw_bench:
                sw_bench[nm] = (b_v, d_cnt)
        sw_by_scheme.append(smap)

    if sw_order:
        sw_tr_list: list[str] = []
        for nm, ws, we in sw_order:
            b_ret, d_cnt = sw_bench.get(nm, (None, 0))
            tds = [
                f'<td><b>{_esc(nm)}</b><div class="sub-note">{_esc(ws)} 至 {_esc(we)} · {d_cnt} 日</div></td>',
                f'<td class="num">{_fmt_pct_span(b_ret, 1)}</td>',
            ]
            for smap in sw_by_scheme:
                sw = smap.get(nm)
                if sw is None or not sw.get("covered"):
                    tds.append('<td class="num muted">未覆盖</td>')
                    continue
                ex1 = _opt_float(sw.get("excess_1x_pct"))
                s1 = _opt_float(sw.get("strat_ret_1x_pct"))
                ex2 = _opt_float(sw.get("excess_2x_pct"))
                smdd = _opt_float(sw.get("mdd_1x_pct"))
                ex_mdd = _opt_float(sw.get("excess_mdd_1x_pct"))
                bg_act = _matrix_bg_value(s1)
                bg_ex = _matrix_bg_value(ex1)
                style_attr = f' style="background:{bg_act}"' if bg_act else ""
                tip = (
                    f"{nm}｜策略 {_fmt_num(s1, 2, signed=True, suffix='%')}｜"
                    f"1x超额 {_fmt_num(ex1, 2, signed=True, suffix='%')}｜"
                    f"2x超额 {_fmt_num(ex2, 2, signed=True, suffix='%')}｜"
                    f"绝对回撤 {_fmt_num(smdd, 2, suffix='%')}｜超额回撤 {_fmt_num(ex_mdd, 2, suffix='%')}"
                )
                tds.append(
                    f'<td class="num mx-cell" data-bg-actual="{_esc(bg_act)}" data-bg-excess="{_esc(bg_ex)}" '
                    f'title="{_esc(tip)}"{style_attr}>'
                    f'<div class="m-actual"><div class="mx-main">{_fmt_pct_span(s1, 1)}</div>'
                    f'<div class="sub-note">超额 {_esc(_fmt_num(ex1, 1, signed=True, suffix="%"))}</div></div>'
                    f'<div class="m-excess"><div class="mx-main">{_fmt_pct_span(ex1, 1)}</div>'
                    f'<div class="sub-note">策略 {_esc(_fmt_num(s1, 1, signed=True, suffix="%"))}</div></div>'
                    f'<div class="m-detail sub-note">2x超额 {_esc(_fmt_num(ex2, 1, signed=True, suffix="%"))} · 回撤 {_esc(_fmt_num(smdd, 1, suffix="%"))}/{_esc(_fmt_num(ex_mdd, 1, suffix="%"))}</div>'
                    "</td>"
                )
            sw_tr_list.append(f"<tr>{''.join(tds)}</tr>")

        matrix_blocks.append(
            '<h4>3.3B 极端压力区间收益与超额横向对比（1x / 2x 滑点）</h4>'
            '<div class="table-wrap"><table class="mx-tbl"><thead><tr><th>压力区间</th><th class="num">基准收益</th>'
            f'{sc_headers}</tr></thead><tbody>{"".join(sw_tr_list)}</tbody></table></div>'
        )
    else:
        matrix_blocks.append(
            '<div class="empty">当前档案未采集各消融方案的极端压力窗口对比数据（历史旧版档案或未配置压力窗）。</div>'
        )

    parts.append(f'<div class="matrix-view mode-actual" id="mf-scheme-matrices">{"".join(matrix_blocks)}</div>')
    return "".join(parts)


def _render_sec3_scheme_summary(view: MultiFactorReportView) -> str:
    """渲染默认展开区《各方案核心收益对比简表》（含全周期累计/终值倍数、OOS 1x/2x 收益与旧档案复利估算回退）。"""
    parts: list[str] = [
        f'<h3 id="sec-3">1.2 各方案核心收益对比简表（统一每 {view.frozen_primary_rebalance_days} 日调仓）</h3>',
        '<p class="lead">将全周期累计/年化实际收益与样本外 1x/2x 表现同表对齐，直接对比各方案真实赚钱效率与回撤代价。</p>',
    ]
    if not view.ablation_results:
        parts.append('<div class="empty">本次运行仅含单一方案，无多组消融对照记录。</div>')
        return "".join(parts)

    frozen_full_1x = _pick_bt(view, "full", 1.0)
    frozen_full_2x = _pick_bt(view, "full", 2.0)
    frozen_oos_1x = _pick_bt(view, "oos", 1.0)
    frozen_oos_2x = _pick_bt(view, "oos", 2.0)
    has_any_estimated = False

    ab_rows: list[str] = []
    for r in view.ablation_results:
        is_frozen = bool(r.get("is_frozen_primary")) or (str(r.get("scheme_id") or "") == view.frozen_primary_scheme_id)
        badges = ""
        if r.get("is_frozen_primary"):
            badges += ' <span class="badge b-pass">IS 冻结</span>'
        if r.get("is_requested_primary"):
            badges += ' <span class="badge b-gold">主规格</span>'
        row_cls = ' class="row-hl"' if r.get("is_frozen_primary") else ""

        # 解析全周期 1x 累计/终值/年化/回撤（优先精确字段，冻结方案兜底取 backtests，旧档案非主方案用逐年复利估算并显式标注）
        full_tot = _opt_float(r.get("full_1x_total_ret_pct"))
        full_mult = _opt_float(r.get("full_1x_end_nav_mult"))
        full_ann = _opt_float(r.get("full_1x_ann_ret_pct"))
        full_mdd = _opt_float(r.get("full_1x_mdd_pct"))
        full_2x_tot = _opt_float(r.get("full_2x_total_ret_pct"))
        is_est = False

        if full_tot is None and is_frozen and frozen_full_1x is not None:
            full_tot = _opt_float(frozen_full_1x.get("total_return_pct"))
            full_ann = _opt_float(frozen_full_1x.get("annualized_return_pct"))
            full_mdd = _opt_float(frozen_full_1x.get("max_drawdown_pct"))
            if full_tot is not None:
                full_mult = round(1.0 + full_tot / 100.0, 4)
            if full_2x_tot is None and frozen_full_2x is not None:
                full_2x_tot = _opt_float(frozen_full_2x.get("total_return_pct"))
        if full_tot is None and r.get("yearly_breakdown"):
            est_tot, est_mult, est_ann = _estimate_full_from_yearly(r.get("yearly_breakdown") or ())
            if est_tot is not None:
                full_tot, full_mult, full_ann = est_tot, est_mult, est_ann
                is_est = True
                has_any_estimated = True
        elif full_tot is not None and full_mult is None:
            full_mult = round(1.0 + full_tot / 100.0, 4)

        oos_1x_tot = _opt_float(r.get("oos_1x_total_ret_pct"))
        if oos_1x_tot is None and is_frozen and frozen_oos_1x is not None:
            oos_1x_tot = _opt_float(frozen_oos_1x.get("total_return_pct"))
        oos_2x_tot = _opt_float(r.get("oos_2x_total_ret_pct"))
        if oos_2x_tot is None and is_frozen and frozen_oos_2x is not None:
            oos_2x_tot = _opt_float(frozen_oos_2x.get("total_return_pct"))

        ab_ex_calmar = _resolve_calmar(
            r.get("oos_1x_excess_ann_pct"),
            r.get("oos_1x_excess_mdd_pct"),
            r.get("oos_1x_excess_calmar_ratio"),
        )
        ab_calmar = _resolve_calmar(
            r.get("oos_1x_ann_ret_pct"),
            r.get("oos_1x_mdd_pct"),
            r.get("oos_1x_calmar_ratio"),
        )
        est_badge = (
            ' <span class="est-tag" title="旧版档案未存全周期精确值，由各年度 1x 收益连乘复利估算">*年复利估算</span>'
            if is_est
            else ""
        )
        mult_sub = f"终值 {full_mult:.2f}x" if full_mult is not None else ""
        if full_2x_tot is not None:
            mult_sub = (mult_sub + " · " if mult_sub else "") + f"2x {_fmt_num(full_2x_tot, 1, signed=True, suffix='%')}"
        full_mdd_sub = f"最大回撤 {_fmt_drawdown_pct(full_mdd)}" if full_mdd is not None else ""

        mult_sub_html = f'<div class="sub-note">{_esc(mult_sub)}</div>' if mult_sub else ""
        full_mdd_sub_html = (
            f'<div class="sub-note">{_esc(full_mdd_sub)}</div>' if full_mdd_sub else ""
        )
        oos_2x_tot_txt = (
            f" · 累计 {_fmt_num(oos_2x_tot, 1, signed=True, suffix='%')}"
            if oos_2x_tot is not None
            else ""
        )

        ab_rows.append(
            f'<tr{row_cls}><td><code>{_esc(r.get("scheme_id"))}</code>{badges}'
            f'<div class="sub-note">{_esc(r.get("scheme_name") or "")}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(full_tot, 1)}</b>{est_badge}'
            f'{mult_sub_html}</td>'
            f'<td class="num"><b>{_fmt_pct_span(full_ann, 2)}</b>'
            f'{full_mdd_sub_html}</td>'
            f'<td class="num"><b>{_fmt_pct_span(r.get("oos_1x_ann_ret_pct"), 2)}</b>'
            f'<div class="sub-note">累计 {_fmt_pct_span(oos_1x_tot, 1)}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(r.get("oos_1x_excess_ann_pct"), 2)}</b>'
            f'<div class="sub-note">IR {_esc(_fmt_num(r.get("oos_1x_ir"), 3, signed=True))}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(r.get("oos_2x_excess_ann_pct"), 2)}</b>'
            f'<div class="sub-note">IR {_esc(_fmt_num(r.get("oos_2x_ir"), 3, signed=True))}'
            f'{_esc(oos_2x_tot_txt)}</div></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("oos_1x_sharpe_ratio"), 2, signed=True))}'
            f'<div class="sub-note">卡玛 {_esc(_fmt_num(ab_calmar, 2, signed=True))} · 索提诺 {_esc(_fmt_num(r.get("oos_1x_sortino_ratio"), 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("oos_1x_mdd_pct"), 2, suffix="%"))}'
            f'<div class="sub-note">超额回撤 {_esc(_fmt_num(r.get("oos_1x_excess_mdd_pct"), 2, suffix="%"))} · 超额卡玛 {_esc(_fmt_num(ab_ex_calmar, 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("oos_bilateral_turnover_pct"), 1, suffix="%"))}'
            f'<div class="sub-note">头行业 {_esc(_fmt_num(r.get("oos_mean_top1_industry_pct"), 1, suffix="%"))} · IC {_esc(_fmt_num(r.get("test_rank_ic_20"), 3, signed=True))}</div></td></tr>'
        )
    parts.append(
        '<div class="table-wrap"><table><thead><tr><th>方案</th>'
        '<th class="num">全周期 1x 累计 / 终值</th><th class="num">全周期 1x 年化 / 回撤</th>'
        '<th class="num">OOS 1x 年化 / 累计</th><th class="num">OOS 1x 超额 / IR</th>'
        '<th class="num">OOS 2x 超额 / IR</th><th class="num">OOS 夏普 / 卡玛</th>'
        '<th class="num">OOS 回撤 / 超额回撤</th><th class="num">OOS 换手 / 头行业</th></tr></thead>'
        f'<tbody>{"".join(ab_rows)}</tbody></table></div>'
    )
    if has_any_estimated:
        parts.append(
            '<p class="small muted">注：标有 <b>*年复利估算</b> 的行来自历史旧版档案（未单独存储非主方案全周期精确值），由逐年 1x 策略收益连乘复利推算；重新运行多因子研究后将自动替换为精确值。</p>'
        )
    if len(view.ablation_results) >= 2 and any(
        _is_finite(r.get("oos_1x_excess_ann_pct")) for r in view.ablation_results
    ):
        parts.append(
            render_bar_chart_svg(
                [_short_scheme_header(r)[0] for r in view.ablation_results],
                [
                    {
                        "label": "OOS 1x 滑点年化超额 (%)",
                        "values": [r.get("oos_1x_excess_ann_pct") for r in view.ablation_results],
                        "color": "#e11d48",
                    },
                    {
                        "label": "OOS 2x 滑点年化超额 (%)",
                        "values": [r.get("oos_2x_excess_ann_pct") for r in view.ablation_results],
                        "color": "#2563eb",
                    },
                ],
                title="图 3：消融方案样本外 1x vs 2x 滑点年化超额对照",
                y_format="{:+.1f}%",
            )
        )
    return "".join(parts)


def _render_sec3_uncapped_water_audit(view: MultiFactorReportView) -> str:
    """折叠审计抽屉 3：无行业上限水分对照表（量化行业集中度虚增）。"""
    parts: list[str] = ['<h3>无行业上限水分对照表（量化行业集中度虚增）</h3>']
    uc = view.uncapped_industry_comparison
    if isinstance(uc, dict):
        cap = uc.get("capped") or {}
        uncap = uc.get("uncapped") or {}
        dlt = uc.get("delta_uncapped_minus_capped") or {}
        lim_n = int(uc.get("capped_max_per_industry") or 0)
        lim_pct = uc.get("capped_pct_limit")
        cap_ex_cal = _resolve_calmar(
            cap.get("oos_1x_excess_ann_pct"), cap.get("oos_1x_excess_mdd_pct"), cap.get("oos_1x_excess_calmar_ratio")
        )
        uncap_ex_cal = _resolve_calmar(
            uncap.get("oos_1x_excess_ann_pct"),
            uncap.get("oos_1x_excess_mdd_pct"),
            uncap.get("oos_1x_excess_calmar_ratio"),
        )
        dlt_ex_cal = _opt_float(dlt.get("oos_1x_excess_calmar_ratio"))
        if dlt_ex_cal is None and cap_ex_cal is not None and uncap_ex_cal is not None:
            dlt_ex_cal = round(uncap_ex_cal - cap_ex_cal, 4)
        parts.append(
            f'<p class="small muted">对比冻结主方案 <code>{_esc(uc.get("scheme_id"))}</code> 在施加单行业上限 '
            f'<b>{lim_n} 只（{lim_pct}%）</b> 与放开行业上限（<code>max_per_industry=0</code>）下的表现差值，防止行业押注冒充纯选股 Alpha。</p>'
            '<div class="table-wrap"><table><thead><tr><th>配置</th>'
            '<th class="num">IS 2x 超额 / IR</th><th class="num">OOS 1x 超额 / IR</th>'
            '<th class="num">OOS 2x 超额 / IR</th><th class="num">OOS 夏普</th>'
            '<th class="num">OOS 最大回撤</th><th class="num">OOS 超额回撤 / 超额卡玛</th>'
            '<th class="num">最长超额水下 / 月胜率</th>'
            '<th class="num">OOS 双边换手</th><th class="num">日均头行业 / 峰值</th></tr></thead><tbody>'
            f'<tr><td><b>限行业上限（≤ {lim_n} 只）</b> <span class="badge b-pass">冻结约束</span></td>'
            f'<td class="num">{_fmt_pct_span(cap.get("is_2x_excess_ann_pct"))} / {_esc(_fmt_num(cap.get("is_2x_ir"), 3, signed=True))}</td>'
            f'<td class="num"><b>{_fmt_pct_span(cap.get("oos_1x_excess_ann_pct"))}</b> / {_esc(_fmt_num(cap.get("oos_1x_ir"), 3, signed=True))}</td>'
            f'<td class="num"><b>{_fmt_pct_span(cap.get("oos_2x_excess_ann_pct"))}</b> / {_esc(_fmt_num(cap.get("oos_2x_ir"), 3, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(cap.get("oos_1x_sharpe_ratio"), 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(cap.get("oos_1x_mdd_pct"), 2, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(cap.get("oos_1x_excess_mdd_pct"), 2, suffix="%"))}'
            f'<div class="sub-note">超额卡玛 {_esc(_fmt_num(cap_ex_cal, 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_days(cap.get("oos_1x_excess_max_underwater_days")))}'
            f'<div class="sub-note">月胜率 {_esc(_fmt_num(cap.get("oos_1x_monthly_excess_win_rate_pct"), 1, suffix="%"))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(cap.get("oos_bilateral_turnover_pct"), 1, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(cap.get("oos_mean_top1_industry_pct"), 1, suffix="%"))} / {_esc(str(cap.get("oos_max_industry_count") if cap.get("oos_max_industry_count") is not None else "—"))}</td></tr>'
            f'<tr><td><b>无行业上限（max_per_industry=0）</b></td>'
            f'<td class="num">{_fmt_pct_span(uncap.get("is_2x_excess_ann_pct"))} / {_esc(_fmt_num(uncap.get("is_2x_ir"), 3, signed=True))}</td>'
            f'<td class="num">{_fmt_pct_span(uncap.get("oos_1x_excess_ann_pct"))} / {_esc(_fmt_num(uncap.get("oos_1x_ir"), 3, signed=True))}</td>'
            f'<td class="num">{_fmt_pct_span(uncap.get("oos_2x_excess_ann_pct"))} / {_esc(_fmt_num(uncap.get("oos_2x_ir"), 3, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(uncap.get("oos_1x_sharpe_ratio"), 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(uncap.get("oos_1x_mdd_pct"), 2, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(uncap.get("oos_1x_excess_mdd_pct"), 2, suffix="%"))}'
            f'<div class="sub-note">超额卡玛 {_esc(_fmt_num(uncap_ex_cal, 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_days(uncap.get("oos_1x_excess_max_underwater_days")))}'
            f'<div class="sub-note">月胜率 {_esc(_fmt_num(uncap.get("oos_1x_monthly_excess_win_rate_pct"), 1, suffix="%"))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(uncap.get("oos_bilateral_turnover_pct"), 1, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(uncap.get("oos_mean_top1_industry_pct"), 1, suffix="%"))} / {_esc(str(uncap.get("oos_max_industry_count") if uncap.get("oos_max_industry_count") is not None else "—"))}</td></tr>'
            f'<tr><td><b>集中度水分（无上限 − 限行业）</b></td>'
            f'<td class="num">{_fmt_pct_span(dlt.get("is_2x_excess_ann_pct"))} / {_esc(_fmt_num(dlt.get("is_2x_ir"), 3, signed=True))}</td>'
            f'<td class="num">{_fmt_pct_span(dlt.get("oos_1x_excess_ann_pct"))} / {_esc(_fmt_num(dlt.get("oos_1x_ir"), 3, signed=True))}</td>'
            f'<td class="num">{_fmt_pct_span(dlt.get("oos_2x_excess_ann_pct"))} / {_esc(_fmt_num(dlt.get("oos_2x_ir"), 3, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(dlt.get("oos_1x_sharpe_ratio"), 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(dlt.get("oos_1x_mdd_pct"), 2, signed=True, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(dlt.get("oos_1x_excess_mdd_pct"), 2, signed=True, suffix="%"))}'
            f'<div class="sub-note">超额卡玛 {_esc(_fmt_num(dlt_ex_cal, 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(dlt.get("oos_1x_excess_max_underwater_days"), 0, signed=True, suffix="日"))}'
            f'<div class="sub-note">月胜率 {_esc(_fmt_num(dlt.get("oos_1x_monthly_excess_win_rate_pct"), 1, signed=True, suffix="%"))}</div></td>'
            f'<td class="num muted">—</td>'
            f'<td class="num">{_fmt_pct_span(dlt.get("oos_mean_top1_industry_pct"), 1)}</td></tr>'
            '</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">本次未启用单行业上限或未附跑无行业上限对照（max_per_industry=0 或已关闭对照）。</div>')
    return "".join(parts)


def _render_sec4_rebalance_freqs(view: MultiFactorReportView) -> str:
    parts: list[str] = [
        f'<p class="lead">在冻结主方案 <code>{_esc(view.frozen_primary_scheme_id)}</code> 上横向比较日频+宽缓冲与多档定期调仓的收益、摩擦、回撤与换手权衡。</p>'
    ]
    if not view.rebalance_freq_results:
        parts.append('<div class="empty">本次未采集调仓频率横评数据（可能关闭了组合回测）。</div>')
        return "".join(parts)

    f_rows: list[str] = []
    for r in view.rebalance_freq_results:
        is_f = bool(r.get("is_frozen_primary"))
        badge = ' <span class="badge b-pass">IS 冻结频率</span>' if is_f else ""
        row_cls = ' class="row-hl"' if is_f else ""
        lbl = r.get("label") or f"每 {r.get('rebalance_every_n_days')} 日"
        f_cal = _resolve_calmar(
            r.get("oos_1x_ann_ret_pct"), r.get("oos_1x_mdd_pct"), r.get("oos_1x_calmar_ratio")
        )
        f_ex_cal = _resolve_calmar(
            r.get("oos_1x_excess_ann_pct"),
            r.get("oos_1x_excess_mdd_pct"),
            r.get("oos_1x_excess_calmar_ratio"),
        )
        f_rows.append(
            f'<tr{row_cls}><td><b>{_esc(lbl)}</b>{badge}'
            f'<div class="sub-note">间隔 {int(r.get("rebalance_every_n_days") or 1)} 交易日 · Top {r.get("top_n")} / Buffer {r.get("buffer_size")}</div></td>'
            f'<td class="num">{_fmt_pct_span(r.get("is_1x_excess_ann_pct"))}<div class="sub-note">IR {_esc(_fmt_num(r.get("is_1x_ir"), 3, signed=True))}</div></td>'
            f'<td class="num">{_fmt_pct_span(r.get("is_2x_excess_ann_pct"))}<div class="sub-note">IR {_esc(_fmt_num(r.get("is_2x_ir"), 3, signed=True))}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(r.get("oos_1x_excess_ann_pct"))}</b><div class="sub-note">IR {_esc(_fmt_num(r.get("oos_1x_ir"), 3, signed=True))}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(r.get("oos_2x_excess_ann_pct"))}</b><div class="sub-note">IR {_esc(_fmt_num(r.get("oos_2x_ir"), 3, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("oos_1x_sharpe_ratio"), 2, signed=True))}<div class="sub-note">卡玛 {_esc(_fmt_num(f_cal, 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("oos_1x_mdd_pct"), 2, suffix="%"))}<div class="sub-note">水下 {_esc(_fmt_days(r.get("oos_1x_max_underwater_days")))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("oos_1x_excess_mdd_pct"), 2, suffix="%"))}<div class="sub-note">超额卡玛 {_esc(_fmt_num(f_ex_cal, 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_days(r.get("oos_1x_excess_max_underwater_days")))}<div class="sub-note">月胜率 {_esc(_fmt_num(r.get("oos_1x_monthly_excess_win_rate_pct"), 1, suffix="%"))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("oos_bilateral_turnover_pct"), 1, suffix="%"))}<div class="sub-note">费率 {_esc(_fmt_num(r.get("oos_total_fees_ratio_pct"), 2, suffix="%"))} / 2x {_esc(_fmt_num(r.get("oos_2x_total_fees_ratio_pct"), 2, suffix="%"))}</div></td></tr>'
        )
    parts.append(
        '<div class="table-wrap"><table><thead><tr><th>调仓频率档位</th>'
        '<th class="num">IS 1x 超额 / IR</th><th class="num">IS 2x 超额 / IR</th>'
        '<th class="num">OOS 1x 超额 / IR</th><th class="num">OOS 2x 超额 / IR</th>'
        '<th class="num">OOS 夏普 / 卡玛</th><th class="num">OOS 最大回撤</th>'
        '<th class="num">OOS 超额回撤 / 超额卡玛</th><th class="num">最长超额水下 / 月胜率</th>'
        '<th class="num">OOS 双边换手 / 费率</th></tr></thead>'
        f'<tbody>{"".join(f_rows)}</tbody></table></div>'
    )

    if len(view.rebalance_freq_results) >= 2:
        parts.append(
            render_bar_chart_svg(
                [f"{int(r.get('rebalance_every_n_days') or 1)}日" for r in view.rebalance_freq_results],
                [
                    {
                        "label": "OOS 1x 年化超额 (%)",
                        "values": [r.get("oos_1x_excess_ann_pct") for r in view.rebalance_freq_results],
                        "color": "#e11d48",
                    },
                    {
                        "label": "OOS 2x 年化超额 (%)",
                        "values": [r.get("oos_2x_excess_ann_pct") for r in view.rebalance_freq_results],
                        "color": "#2563eb",
                    },
                ],
                title="图 4：调仓频率横评 — 样本外 1x vs 2x 滑点年化超额",
                y_format="{:+.1f}%",
            )
        )
    return "".join(parts)


def _render_sec5_core_profit_and_comparison(view: MultiFactorReportView) -> str:
    """默认展开第 1 节：核心净值曲线、IS/OOS/Full 收益风控表、多方案横评简表、可切换逐年/压力矩阵与月度热力图。"""
    parts: list[str] = []
    if not view.backtests:
        parts.append('<div class="empty">本次运行未开启扣费组合回测，无净值曲线与逐年盈亏数据；统计与分组明细已收纳在下方审计抽屉中。</div>')
        if view.ablation_results:
            parts.append(_render_sec3_scheme_summary(view))
        return "".join(parts)

    # 1.0 全周期 1x/2x 扣费净值与超额 SVG 曲线置顶
    full_1x = _pick_bt(view, "full", 1.0) or _pick_bt(view, "oos", 1.0) or view.backtests[0]
    full_2x = _pick_bt(view, "full", 2.0) or _pick_bt(view, "oos", 2.0)
    curve_1x = full_1x.get("nav_curve") or []
    curve_2x = (full_2x.get("nav_curve") or []) if full_2x else []
    regions = _split_regions_from_dict(view.split)
    if len(curve_1x) >= 2:
        bench_code = str(full_1x.get("benchmark_code") or "H00852.CSI")
        nav_series = [
            {
                "label": "冻结主方案净值（1x 滑点）",
                "color": "#e11d48",
                "stroke_width": 2.3,
                "points": [(str(p["d"]), float(p["nav"])) for p in curve_1x if _is_finite(p.get("nav"))],
            },
            {
                "label": f"全收益基准（{bench_code}）",
                "color": "#475569",
                "dashed": True,
                "stroke_width": 1.8,
                "points": [(str(p["d"]), float(p["bench"])) for p in curve_1x if _is_finite(p.get("bench"))],
            },
        ]
        if len(curve_2x) >= 2:
            nav_series.append(
                {
                    "label": "冻结主方案净值（2x 滑点压测）",
                    "color": "#d97706",
                    "stroke_width": 1.8,
                    "points": [(str(p["d"]), float(p["nav"])) for p in curve_2x if _is_finite(p.get("nav"))],
                }
            )
        parts.append(
            render_line_chart_svg(
                nav_series,
                height=300,
                title=f"图 1A：冻结主方案全周期 1x / 2x 扣费归一化净值对比 {bench_code}（初始 1.00）",
                y_format="{:.2f}",
                ref_line=1.0,
                ref_label="初始净值 1.00",
                y_floor=0.0,
                regions=regions,
            )
        )
        ex_1x_pts = [(str(p["d"]), float(p["excess"])) for p in curve_1x if _is_finite(p.get("excess"))]
        if len(ex_1x_pts) >= 2:
            ex_series = [
                {
                    "label": "相对全收益超额净值（1x 滑点）",
                    "color": "#e11d48",
                    "fill_rgba": "rgba(225,29,72,0.09)",
                    "stroke_width": 2.3,
                    "points": ex_1x_pts,
                }
            ]
            ex_2x_pts = [(str(p["d"]), float(p["excess"])) for p in curve_2x if _is_finite(p.get("excess"))]
            if len(ex_2x_pts) >= 2:
                ex_series.append(
                    {
                        "label": "相对全收益超额净值（2x 滑点）",
                        "color": "#2563eb",
                        "dashed": True,
                        "stroke_width": 1.9,
                        "points": ex_2x_pts,
                    }
                )
            parts.append(
                render_line_chart_svg(
                    ex_series,
                    height=240,
                    title="图 1B：全周期相对全收益基准累计超额净值曲线（1x vs 2x 滑点）",
                    y_format="{:.2f}",
                    ref_line=1.0,
                    ref_label="超额基准 1.00",
                    y_floor=0.0,
                    regions=regions,
                )
            )

    # 1.1 冻结主方案 IS / OOS / Full 收益风控总表
    parts.append('<h3>1.1 冻结主方案 IS / OOS / Full 收益与风控总表</h3>')
    bt_rows: list[str] = []
    for bt in view.backtests:
        win_lbl = _SPLIT_LABELS.get(str(bt.get("window_name") or ""), str(bt.get("window_name") or ""))
        slip_s = f"{float(bt.get('slippage_mult') or 1.0):.0f}x（{float(bt.get('slippage_bps') or 10.0):.0f}bp）"
        dd_s = str(bt.get("max_drawdown_start") or "").strip()
        dd_e = str(bt.get("max_drawdown_end") or "").strip()
        dd_rng = f'<div class="sub-note">{_esc(dd_s)} 至 {_esc(dd_e)}</div>' if (dd_s or dd_e) else ""
        ex_dd_s = str(bt.get("excess_max_drawdown_start") or "").strip()
        ex_dd_e = str(bt.get("excess_max_drawdown_end") or "").strip()
        ex_dd_rng = f'<div class="sub-note">{_esc(ex_dd_s)} 至 {_esc(ex_dd_e)}</div>' if (ex_dd_s or ex_dd_e) else ""
        calmar_v = _resolve_calmar(bt.get("annualized_return_pct"), bt.get("max_drawdown_pct"), bt.get("calmar_ratio"))
        ex_calmar_v = _resolve_calmar(
            bt.get("excess_annualized_return_pct"),
            bt.get("excess_max_drawdown_pct"),
            bt.get("excess_calmar_ratio"),
        )
        rej_rate = _compute_reject_rate_pct(bt)
        bt_rows.append(
            f'<tr><td><b>{_esc(win_lbl)}</b><div class="sub-note">{_esc(bt.get("start_date"))} 至 {_esc(bt.get("end_date"))}</div></td>'
            f'<td class="num">{slip_s}</td>'
            f'<td class="num"><b>{_fmt_pct_span(bt.get("total_return_pct"))}</b>'
            f'<div class="sub-note">年化 {_fmt_pct_span(bt.get("annualized_return_pct"))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("sharpe_ratio"), 2, signed=True))}'
            f'<div class="sub-note">索提诺 {_esc(_fmt_num(bt.get("sortino_ratio"), 2, signed=True))} · 波动 {_esc(_fmt_num(bt.get("annualized_volatility_pct"), 1, suffix="%"))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("max_drawdown_pct"), 2, suffix="%"))}{dd_rng}'
            f'<div class="sub-note">卡玛 {_esc(_fmt_num(calmar_v, 2, signed=True))} · 水下 {_esc(_fmt_days(bt.get("max_underwater_days")))}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(bt.get("excess_annualized_return_pct"))}</b>'
            f'<div class="sub-note">累计 {_fmt_pct_span(bt.get("excess_total_return_pct"))}</div></td>'
            f'<td class="num"><b>{_esc(_fmt_num(bt.get("information_ratio"), 3, signed=True))}</b>'
            f'<div class="sub-note">跟踪误差 {_esc(_fmt_num(bt.get("tracking_error_pct"), 2, suffix="%"))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("excess_max_drawdown_pct"), 2, suffix="%"))}{ex_dd_rng}'
            f'<div class="sub-note">超额卡玛 {_esc(_fmt_num(ex_calmar_v, 2, signed=True))} · 水下 {_esc(_fmt_days(bt.get("excess_max_underwater_days")))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("monthly_excess_win_rate_pct"), 1, suffix="%"))}'
            f'<div class="sub-note">日胜率 {_esc(_fmt_num(bt.get("excess_win_rate_pct"), 1, suffix="%"))} · 盈亏比 {_esc(_fmt_num(bt.get("excess_profit_loss_ratio"), 2))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("bilateral_annualized_turnover_pct"), 1, suffix="%"))}'
            f'<div class="sub-note">费率 {_esc(_fmt_num(bt.get("total_fees_ratio_pct"), 2, suffix="%"))} · 拒单 {_esc(_fmt_num(rej_rate, 1, suffix="%"))}</div>'
            f'<div class="sub-note">交易胜率 {_esc(_fmt_num(bt.get("win_rate_pct"), 1, suffix="%"))} · 盈亏比 {_esc(_fmt_num(bt.get("profit_loss_ratio"), 2))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("mean_top1_industry_pct"), 1, suffix="%"))}</td></tr>'
        )
    parts.append(
        '<div class="table-wrap"><table><thead><tr><th>回测窗口</th><th class="num">滑点</th>'
        '<th class="num">累计 / 年化收益</th><th class="num">夏普 / 索提诺 / 波动</th>'
        '<th class="num">最大回撤 / 卡玛 / 水下</th><th class="num">年化 / 累计超额</th>'
        '<th class="num">超额 IR / 跟踪误差</th><th class="num">超额最大回撤 / 超额卡玛</th>'
        '<th class="num">超额胜率（月/日）与盈亏比</th><th class="num">双边换手 / 费率 / 交易胜率与拒单</th>'
        '<th class="num">日均头行业占比</th></tr></thead>'
        f'<tbody>{"".join(bt_rows)}</tbody></table></div>'
    )

    # 冻结主方案详细风控归因卡（默认折叠保持决策主屏整洁，展开一键查看全部风控小指标）
    bt_focus = _pick_bt(view, "oos", 1.0) or _pick_bt(view, "full", 1.0) or view.backtests[0]
    focus_win_lbl = _SPLIT_LABELS.get(str(bt_focus.get("window_name") or ""), str(bt_focus.get("window_name") or ""))
    focus_calmar = _resolve_calmar(
        bt_focus.get("annualized_return_pct"),
        bt_focus.get("max_drawdown_pct"),
        bt_focus.get("calmar_ratio"),
    )
    focus_ex_calmar = _resolve_calmar(
        bt_focus.get("excess_annualized_return_pct"),
        bt_focus.get("excess_max_drawdown_pct"),
        bt_focus.get("excess_calmar_ratio"),
    )
    focus_rej_rate = _compute_reject_rate_pct(bt_focus)
    focus_dd_s = str(bt_focus.get("max_drawdown_start") or "").strip()
    focus_dd_e = str(bt_focus.get("max_drawdown_end") or "").strip()
    focus_dd_rng = f"{focus_dd_s} 至 {focus_dd_e}" if (focus_dd_s or focus_dd_e) else "起止日未采集"
    focus_ex_dd_s = str(bt_focus.get("excess_max_drawdown_start") or "").strip()
    focus_ex_dd_e = str(bt_focus.get("excess_max_drawdown_end") or "").strip()
    focus_ex_dd_rng = f"{focus_ex_dd_s} 至 {focus_ex_dd_e}" if (focus_ex_dd_s or focus_ex_dd_e) else "起止日未采集"
    parts.append(
        '<details class="archive audit-drawer">'
        f'<summary>冻结主方案 {_esc(focus_win_lbl)} · 1x 滑点详细风控归因卡（索提诺 / 卡玛 / 水下天数 / 胜率盈亏比 · 点击展开）</summary>'
        '<div class="archive-body"><div class="kpi-grid">'
        f'<div class="env gold"><div class="v">{_fmt_pct_span(bt_focus.get("total_return_pct"))}</div>'
        f'<div class="kpi-sub">累计超额 {_fmt_pct_span(bt_focus.get("excess_total_return_pct"))}</div>'
        '<div class="k">累计收益与累计超额</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(bt_focus.get("sharpe_ratio"), 2, signed=True))}</div>'
        f'<div class="kpi-sub">索提诺 {_esc(_fmt_num(bt_focus.get("sortino_ratio"), 2, signed=True))} · 卡玛 {_esc(_fmt_num(focus_calmar, 2, signed=True))}</div>'
        '<div class="k">夏普 / 索提诺 / 卡玛（无风险 2%）</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(bt_focus.get("annualized_volatility_pct"), 2, suffix="%"))}</div>'
        f'<div class="kpi-sub">跟踪误差 {_esc(_fmt_num(bt_focus.get("tracking_error_pct"), 2, suffix="%"))}</div>'
        '<div class="k">年化波动率与跟踪误差</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(bt_focus.get("max_drawdown_pct"), 2, suffix="%"))}</div>'
        f'<div class="kpi-sub">{_esc(focus_dd_rng)}</div>'
        '<div class="k">最大回撤（含起止日）</div></div>'
        f'<div class="env gold"><div class="v">{_esc(_fmt_num(bt_focus.get("excess_max_drawdown_pct"), 2, suffix="%"))}</div>'
        f'<div class="kpi-sub">超额卡玛 {_esc(_fmt_num(focus_ex_calmar, 2, signed=True))} · {_esc(focus_ex_dd_rng)}</div>'
        '<div class="k">超额最大回撤与超额卡玛</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_days(bt_focus.get("max_underwater_days")))} / {_esc(_fmt_days(bt_focus.get("excess_max_underwater_days")))}</div>'
        '<div class="kpi-sub">绝对净值 / 相对超额净值</div>'
        '<div class="k">最长水下修复交易日数</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(bt_focus.get("monthly_excess_win_rate_pct"), 1, suffix="%"))}</div>'
        f'<div class="kpi-sub">日超额胜率 {_esc(_fmt_num(bt_focus.get("excess_win_rate_pct"), 1, suffix="%"))} · 日超额盈亏比 {_esc(_fmt_num(bt_focus.get("excess_profit_loss_ratio"), 2))}</div>'
        '<div class="k">月度 / 逐日超额胜率与盈亏比</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(bt_focus.get("win_rate_pct"), 1, suffix="%"))}</div>'
        f'<div class="kpi-sub">交易盈亏比 {_esc(_fmt_num(bt_focus.get("profit_loss_ratio"), 2))} · 费率 {_esc(_fmt_num(bt_focus.get("total_fees_ratio_pct"), 2, suffix="%"))} · 拒单率 {_esc(_fmt_num(focus_rej_rate, 2, suffix="%"))}</div>'
        '<div class="k">平仓交易胜率、费率占比与拒单率</div></div>'
        '</div></div></details>'
    )

    # 1.2 各方案核心收益对比简表 + 1.3 可一键切换的多方案逐年与压力区间矩阵
    parts.append(_render_sec3_scheme_summary(view))
    parts.append(_render_multi_scheme_comparison_matrices(view))

    # 1.4 冻结主方案逐年盈亏与风控拆解表（前 4 列固定为：年份 | 策略收益 | 基准收益 | 超额收益）
    yr_bt = full_1x.get("yearly_breakdown") or []
    if yr_bt:
        yrows = "".join(
            f'<tr><td class="num"><b>{_esc(r["year"])}</b></td>'
            f'<td class="num"><b>{_fmt_pct_span(r.get("strat_ret_pct"))}</b></td>'
            f'<td class="num">{_fmt_pct_span(r.get("bench_ret_pct"))}</td>'
            f'<td class="num"><b>{_fmt_pct_span(r.get("excess_pct"))}</b></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("strat_mdd_pct"), 2, suffix="%"))}'
            f'<div class="sub-note">卡玛 {_esc(_fmt_num(r.get("calmar_ratio"), 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("sharpe_ratio"), 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(r.get("annualized_volatility_pct"), 1, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(r.get("ir"), 3, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(r.get("excess_mdd_pct"), 2, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(r.get("monthly_excess_win_rate_pct"), 1, suffix="%"))}</td>'
            f'<td class="num">{int(r.get("days") or 0)}</td></tr>'
            for r in yr_bt
        )
        parts.append(
            '<h3>1.4 冻结主方案逐年盈亏与风控拆解（全周期 1x 滑点）</h3>'
            '<div class="table-wrap"><table><thead><tr><th class="num">年份</th>'
            '<th class="num">策略收益</th><th class="num">基准收益</th><th class="num">超额收益</th>'
            '<th class="num">当年绝对最大回撤</th><th class="num">当年夏普</th><th class="num">当年波动率</th>'
            '<th class="num">年度超额 IR</th><th class="num">年度超额最大回撤</th>'
            '<th class="num">月度超额胜率</th><th class="num">交易日</th></tr></thead>'
            f'<tbody>{yrows}</tbody></table></div>'
        )

    # 1.5 年度 × 月度超额收益热力矩阵（旧档案优雅隐藏/标未采集）
    parts.append(_render_monthly_excess_heatmap(full_1x.get("monthly_breakdown") or [], yr_bt))
    return "".join(parts)


def _render_sec5_robustness_audit(view: MultiFactorReportView) -> str:
    """折叠审计抽屉 5：冻结主方案压力窗详表、持仓只数邻域对照与同初池随机选股对照基线。"""
    parts: list[str] = []
    if view.stress_windows:
        srows: list[str] = []
        for sw in view.stress_windows:
            if sw.get("covered"):
                srows.append(
                    f'<tr><td><b>{_esc(sw.get("name"))}</b><div class="sub-note">{_esc(sw.get("actual_start") or sw.get("start_date"))} 至 {_esc(sw.get("actual_end") or sw.get("end_date"))}</div></td>'
                    f'<td class="num">{int(sw.get("days") or 0)}</td>'
                    f'<td class="num">{_fmt_pct_span(sw.get("strat_ret_1x_pct"))}</td>'
                    f'<td class="num">{_fmt_pct_span(sw.get("bench_ret_pct"))}</td>'
                    f'<td class="num"><b>{_fmt_pct_span(sw.get("excess_1x_pct"))}</b></td>'
                    f'<td class="num">{_fmt_pct_span(sw.get("excess_2x_pct"))}</td>'
                    f'<td class="num">{_esc(_fmt_num(sw.get("mdd_1x_pct"), 2, suffix="%"))}</td>'
                    f'<td class="num">{_esc(_fmt_num(sw.get("excess_mdd_1x_pct"), 2, suffix="%"))}</td></tr>'
                )
            else:
                srows.append(
                    f'<tr><td><b>{_esc(sw.get("name"))}</b><div class="sub-note">{_esc(sw.get("start_date"))} 至 {_esc(sw.get("end_date"))}</div></td>'
                    '<td class="num muted">0</td><td colspan="6" class="muted">当前回测日期区间未覆盖该压力窗口（证据不足，不填零）</td></tr>'
                )
        parts.append(
            '<h3>指定极端压力窗口明细（冻结主方案）</h3>'
            '<div class="table-wrap"><table><thead><tr><th>压力窗口</th><th class="num">交易日</th>'
            '<th class="num">1x 策略收益</th><th class="num">基准收益</th>'
            '<th class="num">1x 超额</th><th class="num">2x 超额</th>'
            '<th class="num">1x 绝对回撤</th><th class="num">1x 超额回撤</th></tr></thead>'
            f'<tbody>{"".join(srows)}</tbody></table></div>'
        )

    parts.append('<h3>持仓只数邻域稳健性对照（同步缩放 Buffer 与行业上限）</h3>')
    if view.neighbor_backtests:
        nrows_list: list[str] = []
        for nb in view.neighbor_backtests:
            nb_row_cls = ' class="row-hl"' if nb.get("is_primary_config") else ""
            nb_badge = ' <span class="badge b-gold">主配置</span>' if nb.get("is_primary_config") else ""
            nb_cal = _resolve_calmar(
                nb.get("oos_1x_ann_ret_pct"), nb.get("oos_1x_mdd_pct"), nb.get("oos_1x_calmar_ratio")
            )
            nb_ex_cal = _resolve_calmar(
                nb.get("oos_1x_excess_ann_pct"),
                nb.get("oos_1x_excess_mdd_pct"),
                nb.get("oos_1x_excess_calmar_ratio"),
            )
            nrows_list.append(
                f'<tr{nb_row_cls}>'
                f'<td><b>Top {int(nb.get("top_n") or 0)} / Buffer {int(nb.get("buffer_size") or 0)}</b>{nb_badge}'
                f'<div class="sub-note">单行业上限 {int(nb.get("max_per_industry") or 0)} 只 · 每 {int(nb.get("rebalance_every_n_days") or 1)} 日</div></td>'
                f'<td class="num">{_fmt_pct_span(nb.get("is_2x_excess_ann_pct"))}<div class="sub-note">IR {_esc(_fmt_num(nb.get("is_2x_ir"), 3, signed=True))}</div></td>'
                f'<td class="num"><b>{_fmt_pct_span(nb.get("oos_1x_excess_ann_pct"))}</b><div class="sub-note">IR {_esc(_fmt_num(nb.get("oos_1x_ir"), 3, signed=True))}</div></td>'
                f'<td class="num"><b>{_fmt_pct_span(nb.get("oos_2x_excess_ann_pct"))}</b><div class="sub-note">IR {_esc(_fmt_num(nb.get("oos_2x_ir"), 3, signed=True))}</div></td>'
                f'<td class="num">{_esc(_fmt_num(nb.get("oos_1x_sharpe_ratio"), 2, signed=True))}<div class="sub-note">卡玛 {_esc(_fmt_num(nb_cal, 2, signed=True))}</div></td>'
                f'<td class="num">{_esc(_fmt_num(nb.get("oos_1x_mdd_pct"), 2, suffix="%"))}<div class="sub-note">水下 {_esc(_fmt_days(nb.get("oos_1x_max_underwater_days")))}</div></td>'
                f'<td class="num">{_esc(_fmt_num(nb.get("oos_1x_excess_mdd_pct"), 2, suffix="%"))}<div class="sub-note">超额卡玛 {_esc(_fmt_num(nb_ex_cal, 2, signed=True))}</div></td>'
                f'<td class="num">{_esc(_fmt_days(nb.get("oos_1x_excess_max_underwater_days")))}<div class="sub-note">月胜率 {_esc(_fmt_num(nb.get("oos_1x_monthly_excess_win_rate_pct"), 1, suffix="%"))}</div></td>'
                f'<td class="num">{_esc(_fmt_num(nb.get("oos_bilateral_turnover_pct"), 1, suffix="%"))}<div class="sub-note">头行业 {_esc(_fmt_num(nb.get("oos_mean_top1_industry_pct"), 1, suffix="%"))}</div></td></tr>'
            )
        nrows = "".join(nrows_list)
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>持仓档位配置</th><th class="num">IS 2x 超额 / IR</th>'
            '<th class="num">OOS 1x 超额 / IR</th><th class="num">OOS 2x 超额 / IR</th>'
            '<th class="num">OOS 夏普 / 卡玛</th><th class="num">OOS 最大回撤</th>'
            '<th class="num">OOS 超额回撤 / 超额卡玛</th><th class="num">最长超额水下 / 月胜率</th>'
            '<th class="num">OOS 双边换手 / 头行业</th></tr></thead>'
            f'<tbody>{nrows}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">本次未运行多档持仓只数邻域对照（可传 neighbor_top_ns=[20, 30, 50] 启用）。</div>')

    parts.append('<h3>同初池固定规则随机选股对照基线</h3>')
    rb = view.random_baseline
    if isinstance(rb, dict) and rb.get("metrics"):
        m_map = rb["metrics"]
        parts.append(
            '<div class="cond">'
            f'<div class="t">同初池固定规则随机选股检验（{int(rb.get("n_trials") or 0)} 次试验 · 种子 {rb.get("seed")}）</div>'
            '<div class="env-grid">'
            f'<div class="env gold"><div class="v">{_fmt_pct_span(rb.get("net_selection_excess_ann_pct"))}</div><div class="k">相对随机中位数的净选股年化超额</div></div>'
            f'<div class="env"><div class="v">{_fmt_pct_span(rb.get("net_selection_excess_total_pct"))}</div><div class="k">相对随机中位数的净选股累计超额</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_num(rb.get("target_percentile_rank"), 1, suffix="%"))}</div><div class="k">目标组合在随机分布中的经验分位</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_p_value(rb.get("empirical_p_value")))}</div><div class="k">单侧经验 p 值（越小越显著跑赢随机）</div></div>'
            '</div>'
        )
        rb_rows: list[str] = []
        for mk, mlbl in (
            ("total_return_pct", "累计收益率 (%)"),
            ("annualized_return_pct", "年化收益率 (%)"),
            ("sharpe_ratio", "夏普比率"),
            ("max_drawdown_pct", "最大回撤 (%)"),
        ):
            item = m_map.get(mk)
            if not isinstance(item, dict):
                continue
            rb_rows.append(
                f'<tr><td><b>{mlbl}</b></td>'
                f'<td class="num"><b>{_esc(_fmt_num(item.get("target_value"), 2))}</b></td>'
                f'<td class="num">{_esc(_fmt_num(item.get("median"), 2))}</td>'
                f'<td class="num">{_esc(_fmt_num(item.get("p95"), 2))}</td>'
                f'<td class="num">{_esc(_fmt_num(item.get("target_percentile_rank"), 1, suffix="%"))}</td>'
                f'<td class="num">{_esc(_fmt_p_value(item.get("empirical_p_value")))}</td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>指标</th><th class="num">冻结主方案</th>'
            '<th class="num">随机中位数</th><th class="num">随机 95% 分位</th><th class="num">经验分位</th>'
            '<th class="num">单侧经验 p 值</th></tr></thead>'
            f'<tbody>{"".join(rb_rows)}</tbody></table></div></div>'
        )
    else:
        parts.append('<div class="empty">本次未运行同初池固定规则随机选股对照基线（可设 run_random_baseline=True 启用）。</div>')
    return "".join(parts)


def _format_gate_vals(name: str, actual: Any, threshold: Any) -> tuple[str, str]:
    spec = _GATE_META.get(name)
    if spec is None:
        return (
            _fmt_num(actual, 4) if _is_finite(actual) else (str(actual) if actual is not None else "—"),
            _fmt_num(threshold, 4) if _is_finite(threshold) else (str(threshold) if threshold is not None else "—"),
        )
    _, kind, digits, op = spec
    if kind == "raw":
        return (str(actual or "—"), str(threshold or "—"))
    if kind == "ratio_pct":
        a_s = f"{float(actual) * 100.0:.{digits}f}%" if _is_finite(actual) else "—"
        t_s = f"{op} {float(threshold) * 100.0:.{digits}f}%" if _is_finite(threshold) else str(threshold or "—")
        return a_s, t_s
    if kind == "signed_pct":
        a_s = f"{float(actual):+.{digits}f}%" if _is_finite(actual) else "—"
        t_s = f"{op} {float(threshold):+.{digits}f}%" if _is_finite(threshold) else str(threshold or "—")
        return a_s, t_s
    if kind == "plain_pct":
        a_s = f"{float(actual):.{digits}f}%" if _is_finite(actual) else "—"
        t_s = f"{op} {float(threshold):.{digits}f}%" if _is_finite(threshold) else str(threshold or "—")
        return a_s, t_s
    a_s = f"{float(actual):+.{digits}f}" if _is_finite(actual) else "—"
    t_s = f"{op} {float(threshold):+.{digits}f}" if _is_finite(threshold) else str(threshold or "—")
    return a_s, t_s


def _render_sec6_gates_and_limitations(view: MultiFactorReportView) -> str:
    parts: list[str] = []
    if view.gate_checks:
        req = [c for c in view.gate_checks if c.get("required", True)]
        req_pass = sum(1 for c in req if c.get("passed"))
        parts.append(
            f'<p class="lead">多因子专属门禁（含 Bonferroni 多重检验校正与单行业占比上限检查）：核心必过项 <b>{req_pass}/{len(req)}</b> 通过。</p>'
            '<div class="toolbar">'
            '<label class="filter-lbl" for="search-mf-gates">筛选门禁</label>'
            '<input id="search-mf-gates" type="search" data-filter="mf-gates-table" placeholder="输入指标或依据关键词">'
            '<select id="status-mf-gates" data-status-filter="mf-gates-table">'
            '<option value="">全部</option><option value="passed">通过</option><option value="failed">未通过</option>'
            '</select>'
            '<button type="button" class="btn-reset" data-reset-filter="mf-gates-table">清空</button>'
            '<span class="count-pill" data-count="mf-gates-table"></span>'
            '</div>'
        )
        g_rows: list[str] = []
        for c in view.gate_checks:
            ok = bool(c.get("passed"))
            key = str(c.get("name") or "")
            cn = _GATE_META[key][0] if key in _GATE_META else key
            a_s, t_s = _format_gate_vals(key, c.get("actual"), c.get("threshold"))
            reason_s = str(c.get("reason") or "—")
            badge = '<span class="badge b-pass">通过</span>' if ok else '<span class="badge b-no">未通过</span>'
            blob = f"{cn} {key} {a_s} {t_s} {reason_s}"
            g_rows.append(
                f'<tr data-search="{_esc(blob)}" data-state="{"passed" if ok else "failed"}">'
                f'<td title="{_esc(key)}"><b>{_esc(cn)}</b></td>'
                f'<td>{badge}</td>'
                f'<td class="num">{_esc(a_s)}</td>'
                f'<td class="num">{_esc(t_s)}</td>'
                f'<td class="reason">{_esc(reason_s)}</td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table id="mf-gates-table"><thead><tr><th>门禁项</th><th>结论</th>'
            '<th class="num">实测值</th><th class="num">门槛</th><th>核验依据</th></tr></thead>'
            f'<tbody>{"".join(g_rows)}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">未附带结构化门禁核验清单。</div>')

    parts.append('<h3>6.1 局限性与验证边界（Limitations）</h3>')
    lim_items = "".join(f"<li>{_esc(x)}</li>" for x in view.limitations)
    parts.append(f'<ul class="bullet-list">{lim_items}</ul>')
    parts.append(
        '<p class="note"><strong>物理隔离与脱敏声明</strong>：本报告为纯单文件离线 HTML（零外链 CDN/JS/CSS），'
        '严格只读隔离研究目录档案生成，不联网拉数、不触碰现役公开/私人因子与策略库，已通过自动脱敏与零泄漏校验。</p>'
    )
    return "".join(parts)


_CSS = """
:root{color-scheme:light;--ink:#0f172a;--ink2:#334155;--ink3:#64748b;--line:#e2e8f0;--bg:#f5f7fa;--card:#ffffff;--up:#e11d48;--down:#16a34a;--gold:#b45309;--goldbg:#fffbeb;--blue:#2563eb;--amber:#d97706}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);line-height:1.7;font-size:14.2px;padding:0 0 56px}
.wrap{max-width:1280px;margin:0 auto;padding:20px 18px 0}
header.hero{background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 100%);color:#fff;border-radius:16px;padding:24px 28px;box-shadow:0 10px 28px rgba(15,23,42,.18);margin-bottom:16px}
header.hero.v-pass{background:linear-gradient(135deg,#0f172a 0%,#064e3b 100%)}
header.hero.v-watch{background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 100%)}
header.hero.v-reject{background:linear-gradient(135deg,#0f172a 0%,#7f1d1d 100%)}
header.hero .brand{font-size:12.5px;letter-spacing:1.4px;color:#cbd5e1;font-weight:700;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header.hero h1{margin:8px 0 6px;font-size:24px;font-weight:800;color:#fff;line-height:1.35}
header.hero .meta{font-size:13px;color:#cbd5e1;margin-top:8px;line-height:1.85}
header.hero .meta b{color:#fff}
header.hero code{background:rgba(255,255,255,.12);color:#fef3c7;border:1px solid rgba(255,255,255,.18)}
.hero-verdict{margin-top:14px;background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.26);border-radius:12px;padding:13px 16px;font-size:14px;line-height:1.7;color:#f8fafc}
.hero-verdict .v-title{color:#fde68a;font-weight:800;font-size:15.5px;margin-bottom:5px}
.hero-flaws{margin-top:12px;background:rgba(220,38,38,.22);border:1px solid rgba(252,165,165,.45);border-radius:10px;padding:10px 14px;font-size:13px;color:#fee2e2}
.hero-flaws b{color:#fecaca}
.hero-flaws ul{margin:4px 0 0 18px}
.pill{display:inline-block;font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px}
.pill-cat{background:#dbeafe;color:#1e3a8a}
.pill-safe{background:rgba(255,255,255,.16);color:#fef3c7}
.pill-verdict{background:#fef08a;color:#111827}
.profit-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:0 0 12px}
.profit-card{background:var(--card);border:1px solid var(--line);border-top:3px solid #cbd5e1;border-radius:12px;padding:15px 16px;box-shadow:0 2px 8px rgba(15,23,42,.04);display:flex;flex-direction:column;justify-content:space-between}
.profit-card.accent{border-top-color:#e11d48;background:linear-gradient(180deg,#fffdfd,#ffffff)}
.profit-card.gold-top{border-top-color:#d97706;background:linear-gradient(180deg,#fffdf5,#ffffff)}
.profit-card.blue-top{border-top-color:#2563eb;background:linear-gradient(180deg,#f8fbff,#ffffff)}
.profit-card .pc-k{font-size:12px;font-weight:700;color:var(--ink3);margin-bottom:6px;line-height:1.4}
.profit-card .pc-v{font-size:24px;font-weight:800;letter-spacing:-.4px;line-height:1.2;color:var(--ink);display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.profit-card .pc-v .pc-sub-badge{font-size:12px;font-weight:700;padding:2px 7px;border-radius:5px;background:#f1f5f9;color:var(--ink2)}
.profit-card .pc-sub{font-size:12.2px;color:var(--ink2);margin-top:8px;line-height:1.55;overflow-wrap:anywhere}
.profit-card .pc-sub2{font-size:11.6px;color:var(--ink3);margin-top:3px;line-height:1.45;overflow-wrap:anywhere}
.stats-ribbon{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:9px 12px;margin:0 0 14px}
.sr-item{flex:1 1 155px;min-width:140px;padding:4px 10px;border-right:1px solid #eef2f7;display:flex;flex-direction:column;justify-content:center}
.sr-item:last-child{border-right:none}
.sr-k{font-size:11.3px;color:var(--ink3);line-height:1.35}
.sr-v{font-size:13.2px;font-weight:700;color:var(--ink);margin-top:2px;line-height:1.35;overflow-wrap:anywhere}
.sr-sub{font-size:11.2px;color:var(--ink3);margin-top:1px;line-height:1.35;overflow-wrap:anywhere}
.jump-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin:0 0 14px}
.jump-links{display:flex;align-items:center;gap:6px;flex-wrap:wrap;flex:1 1 auto;min-width:0}
.jump-links a,.btn-toggle-audit{display:inline-flex;align-items:center;justify-content:center;height:31px;padding:0 11px;border-radius:7px;font-family:inherit;font-size:12.3px;font-weight:600;line-height:1;white-space:nowrap;text-decoration:none;border:1px solid var(--line);background:#fff;color:var(--ink2);transition:background .12s,border-color .12s,color .12s}
.jump-links a:hover{border-color:#94a3b8;background:#f8fafc;color:var(--ink)}
.btn-toggle-audit{flex:0 0 auto;cursor:pointer;background:#f8fafc;border-color:#cbd5e1;color:var(--ink);font-weight:700}
.btn-toggle-audit:hover{background:#e2e8f0;border-color:#94a3b8}
.btn-toggle-audit[data-expanded="true"]{background:#0f172a;border-color:#0f172a;color:#fff}
.audit-group-title{font-size:13px;font-weight:800;color:var(--ink3);letter-spacing:.6px;margin:22px 0 10px;padding-left:4px;display:flex;align-items:center;gap:8px}
.audit-group-title::after{content:"";flex:1;height:1px;background:var(--line)}
details.audit-drawer{border:1px solid var(--line);border-radius:10px;margin:0 0 10px;background:var(--card);box-shadow:0 1px 3px rgba(15,23,42,.03)}
details.audit-drawer>summary{cursor:pointer;padding:12px 18px;font-size:14px;font-weight:700;color:var(--ink);list-style:none;display:flex;align-items:center;gap:10px}
details.audit-drawer>summary::-webkit-details-marker{display:none}
details.audit-drawer>summary::before{content:"▸";display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;font-size:12px;color:var(--ink3);transition:transform .15s}
details.audit-drawer[open]>summary::before{transform:rotate(90deg);color:var(--ink)}
details.audit-drawer>summary .drawer-tag{margin-left:auto;font-size:11.5px;font-weight:600;color:var(--ink3);background:#f1f5f9;padding:2px 8px;border-radius:999px}
details.audit-drawer .drawer-body{padding:4px 22px 20px;border-top:1px solid #eef2f7}
.matrix-head{display:flex;align-items:flex-end;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:18px 0 6px}
.matrix-head h3{margin:0 0 4px}
.matrix-head .lead{margin-bottom:0}
.mode-switch{display:inline-flex;border:1px solid #cbd5e1;border-radius:8px;background:#f1f5f9;padding:3px;gap:2px;flex:0 0 auto}
.mode-btn{font:inherit;font-size:12.2px;font-weight:700;padding:5px 12px;border:none;border-radius:6px;background:transparent;color:var(--ink2);cursor:pointer;transition:background .12s,color .12s}
.mode-btn:hover{color:var(--ink)}
.mode-btn.active{background:#0f172a;color:#fff;box-shadow:0 1px 2px rgba(15,23,42,.15)}
.mx-tbl .mx-main{font-size:13.8px;font-weight:800;line-height:1.3}
.matrix-view.mode-actual .m-excess,.matrix-view.mode-actual .m-detail{display:none}
.matrix-view.mode-excess .m-actual,.matrix-view.mode-excess .m-detail{display:none}
.matrix-view.mode-detail .m-excess{display:none}
.est-tag{display:inline-block;font-size:10.5px;font-weight:700;padding:1px 5px;border-radius:4px;background:#fef3c7;color:#92400e;margin-left:3px;vertical-align:middle}
section{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:22px 24px;margin-bottom:16px}
section h2{font-size:18px;font-weight:800;margin-bottom:10px;display:flex;align-items:center;gap:10px;color:var(--ink)}
section h2 .num{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:6px;background:var(--ink);color:#fff;font-size:13px;font-weight:700;flex:0 0 auto}
section h3,details.audit-drawer h3{font-size:15px;font-weight:700;margin:16px 0 8px;color:var(--ink)}
section h4,details.audit-drawer h4{font-size:13.8px;font-weight:700;margin:14px 0 7px;color:var(--ink2)}
.lead{color:var(--ink3);font-size:13.3px;margin-bottom:12px}
p{margin-bottom:10px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;background:#f1f5f9;color:var(--ink);padding:1px 6px;border-radius:4px;border:1px solid var(--line)}
.up{color:var(--up);font-weight:700}
.down{color:var(--down);font-weight:700}
.muted{color:var(--ink3)}
.small{font-size:12.3px}
.sub-note{font-size:11.6px;color:var(--ink3);margin-top:2px;line-height:1.4}
.notice-bar{border:1px solid #f5d08a;background:linear-gradient(180deg,#fffdf7,#fffbeb);border-radius:8px;padding:10px 14px;font-size:13px;color:var(--ink2);margin:10px 0 14px}
.note,.empty{font-size:13px;color:var(--ink3);background:#f8fafc;border:1px dashed #cbd5e1;border-radius:8px;padding:10px 14px;margin:10px 0}
.cond{background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:12px 16px;margin:10px 0}
.cond .t{font-weight:700;color:#1e40af;font-size:14px;margin-bottom:5px}
.bullet-list{margin:8px 0 12px 20px;font-size:13.3px;color:var(--ink2)}
.bullet-list li{margin-bottom:5px}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px 18px;margin:10px 0 14px;padding:12px 14px;background:#f8fafc;border:1px solid var(--line);border-radius:8px}
.facts dt{color:var(--ink3);font-size:12px}
.facts dd{margin-top:2px;font-weight:600;color:var(--ink);overflow-wrap:anywhere}
.env-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0 14px}
.kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:12px 0 16px}
.env{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:11px 13px}
.env.gold{background:var(--goldbg);border-color:#fcd34d}
.env .v{font-size:19px;font-weight:800;letter-spacing:-.2px;color:var(--ink);line-height:1.3}
.env .v small{font-size:11.8px;font-weight:500;color:var(--ink3)}
.env .kpi-sub{font-size:12px;font-weight:600;color:var(--ink2);margin-top:4px;line-height:1.4;overflow-wrap:anywhere}
.env .k{font-size:11.8px;color:var(--ink3);margin-top:3px;line-height:1.4}
.kpi-tag{display:inline-block;font-size:11.2px;font-weight:700;padding:1px 6px;border-radius:4px}
.kpi-tag.pass{background:#dcfce7;color:#166534}
.kpi-tag.fail{background:#fee2e2;color:#b91c1c}
.table-wrap{overflow-x:auto;margin:10px 0 8px}
table{width:100%;border-collapse:collapse;font-size:13px}
th{background:#f1f5f9;color:var(--ink2);font-weight:700;text-align:left;padding:8px 10px;border-bottom:2px solid var(--line);white-space:nowrap;font-size:12.2px}
td{padding:8px 10px;border-bottom:1px solid #eef2f7;vertical-align:top}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:#fafbfd}
tbody tr.row-hl{background:#f0fdf4}
tbody tr.row-hl:hover{background:#dcfce7}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.hm-tbl th,.hm-tbl td{padding:5px 7px;font-size:11.8px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;border:1px solid #eef2f7}
.hm-tbl th:first-child,.hm-tbl td:first-child{text-align:left;font-weight:700;background:#f8fafc}
.hm-empty{color:#cbd5e1;text-align:center!important;background:#fafafa}
.reason{min-width:200px;max-width:420px;font-size:12.6px}
.badge{display:inline-block;font-size:11.5px;padding:1px 7px;border-radius:4px;font-weight:700;white-space:nowrap;background:#f1f5f9;color:#475569}
.b-pass{background:#dcfce7;color:#166534}
.b-gold{background:#fef3c7;color:#92400e}
.b-watch{background:#dbeafe;color:#1e40af}
.b-no{background:#fee2e2;color:#b91c1c}
.b-muted{background:#f1f5f9;color:#64748b}
.b-pub{background:#e0f2fe;color:#075985}
.top-nav{margin:0 0 12px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.top-nav a{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:#fff;color:var(--ink2);font-size:12.8px;font-weight:700;text-decoration:none;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.top-nav a:hover{border-color:#94a3b8;color:var(--ink);background:#f8fafc}
.env.pass{background:#f0fdf4;border-color:#86efac}
.env.watch{background:#eff6ff;border-color:#93c5fd}
.env.reject{background:#fef2f2;border-color:#fca5a5}
.env[data-verdict-card]{cursor:pointer;transition:border-color .15s,box-shadow .15s}
.env[data-verdict-card]:hover{border-color:#64748b;box-shadow:0 2px 8px rgba(15,23,42,.08)}
.env[data-verdict-card].active-card{outline:2px solid var(--ink);outline-offset:1px}
th.sortable{cursor:pointer;user-select:none}
th.sortable:hover{background:#e2e8f0;color:var(--ink)}
.sort-ind{display:inline-block;margin-left:4px;font-size:11px;color:var(--ink3)}
th[aria-sort="ascending"] .sort-ind,th[aria-sort="descending"] .sort-ind{color:var(--ink);font-weight:800}
.report-link{display:inline-block;padding:3px 9px;border-radius:6px;border:1px solid #bfdbfe;background:#eff6ff;color:#1d4ed8;font-weight:700;font-size:12px;text-decoration:none;white-space:nowrap}
.report-link:hover{background:#dbeafe;border-color:#93c5fd}
.svg-box{border:1px solid var(--line);border-radius:10px;background:#fff;padding:12px 14px;margin:14px 0}
.svg-head{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.svg-title{font-weight:700;font-size:13.5px;color:var(--ink)}
.svg-legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--ink2)}
.lg-item{display:inline-flex;align-items:center;gap:5px}
.lg-swatch{display:inline-block;width:14px;height:3px;border-radius:2px}
.chart-svg{width:100%;height:auto;display:block}
.toolbar{display:none;align-items:center;gap:8px;flex-wrap:wrap;margin:10px 0;font-size:12.5px}
.js .toolbar{display:flex}
.filter-lbl{color:var(--ink2);font-weight:600}
.toolbar input,.toolbar select{font:inherit;padding:6px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:var(--ink)}
.toolbar input{min-width:220px}
.btn-reset{font:inherit;padding:5px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;color:var(--ink2);cursor:pointer}
.btn-reset:hover{background:#e2e8f0}
.count-pill{color:var(--ink3);margin-left:auto}
[hidden]{display:none!important}
.archive{border:1px solid var(--line);border-radius:9px;margin:14px 0 0;background:#fff}
summary{cursor:pointer;padding:12px 16px;font-size:13.5px;font-weight:700;color:var(--ink)}
.archive-body{padding:0 16px 16px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:11.8px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#f8fafc;padding:12px;border-radius:6px;border:1px solid var(--line);margin-top:6px;max-height:460px;overflow:auto}
footer{text-align:center;font-size:12px;color:var(--ink3);padding:20px 14px 0;border-top:1px solid var(--line);margin-top:18px;line-height:1.8}
@media(max-width:960px){.kpi-grid,.profit-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:640px){.wrap{padding:14px 10px 0}header.hero{padding:20px 16px}section{padding:16px 12px}.kpi-grid,.profit-grid{grid-template-columns:1fr}.sr-item{border-right:none;border-bottom:1px solid #eef2f7}.sr-item:last-child{border-bottom:none}.toolbar input{min-width:0;width:100%}.count-pill{margin-left:0}}
@media print{body{background:#fff;padding:0}.wrap{max-width:none;padding:0}header.hero{box-shadow:none;print-color-adjust:exact;-webkit-print-color-adjust:exact}.top-nav,.toolbar,.jump-bar,.mode-switch{display:none!important}.table-wrap{overflow:visible}thead{display:table-header-group}tr{break-inside:avoid}pre{max-height:none;overflow:visible}[hidden]{display:revert!important}}
""".strip()

_REPORT_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  for (const input of document.querySelectorAll('[data-filter]')) {
    const targetId = input.dataset.filter;
    const root = document.getElementById(targetId);
    if (!root) continue;
    const entries = Array.from(root.querySelectorAll('[data-search]'), (el) => ({
      el,
      text: (el.dataset.search || '').toLocaleLowerCase(),
      state: el.dataset.state || '',
    }));
    const statusSel = document.querySelector('[data-status-filter="' + targetId + '"]');
    const resetBtn = document.querySelector('[data-reset-filter="' + targetId + '"]');
    const counter = document.querySelector('[data-count="' + targetId + '"]');
    const apply = () => {
      const q = input.value.trim().toLocaleLowerCase();
      const st = statusSel ? statusSel.value : '';
      let shown = 0;
      for (const item of entries) {
        const visible = (q === '' || item.text.includes(q)) && (st === '' || item.state === st);
        item.el.hidden = !visible;
        if (visible) shown += 1;
      }
      if (counter) counter.textContent = '显示 ' + shown + ' / ' + entries.length + ' 条';
    };
    input.addEventListener('input', apply);
    if (statusSel) statusSel.addEventListener('change', apply);
    if (resetBtn) resetBtn.addEventListener('click', () => { input.value = ''; if (statusSel) statusSel.value = ''; apply(); });
    apply();
  }

  for (const group of document.querySelectorAll('[data-matrix-switch]')) {
    const target = document.getElementById(group.dataset.matrixSwitch || '');
    if (!target) continue;
    const btns = Array.from(group.querySelectorAll('[data-mode]'));
    const cells = Array.from(target.querySelectorAll('td.mx-cell'));
    const applyMode = (mode) => {
      target.classList.remove('mode-actual', 'mode-excess', 'mode-detail');
      target.classList.add('mode-' + mode);
      for (const b of btns) {
        const active = b.dataset.mode === mode;
        b.classList.toggle('active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      }
      for (const cell of cells) {
        cell.style.background = mode === 'excess' ? (cell.dataset.bgExcess || '') : (cell.dataset.bgActual || '');
      }
    };
    for (const b of btns) {
      b.addEventListener('click', () => applyMode(b.dataset.mode || 'actual'));
    }
  }

  const toggleAllBtn = document.getElementById('btn-toggle-all-audit');
  const drawers = Array.from(document.querySelectorAll('details.audit-drawer'));
  const syncToggleLabel = () => {
    if (!toggleAllBtn) return;
    const allOpen = drawers.length > 0 && drawers.every((d) => d.open);
    toggleAllBtn.dataset.expanded = allOpen ? 'true' : 'false';
    toggleAllBtn.textContent = allOpen ? '仅看收益与结论' : '展开全部审计细节';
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


def render_multifactor_report_html(
    view: MultiFactorReportView,
    *,
    include_site_nav: bool = True,
    home_href: str | None = None,
    backtest_href: str | None = None,
    paper_href: str | None = None,
) -> str:
    """渲染单份离线脱敏多因子研究复盘 HTML 报告（决策主屏置顶 + 审计抽屉折叠，纯内联 SVG，零外链）。"""
    hero_cls = VERDICT_META.get(view.verdict, ("", "v-watch", "b-watch", 1))[1]
    title = f"多因子合成研究报告 · {view.scheme_id}（{view.scheme_name}）"

    # 置顶硬伤与告警（不报喜不报忧）
    flaws = [
        str(c.get("reason") or "")
        for c in view.gate_checks
        if c.get("required", True) and not c.get("passed")
    ]
    flaws.extend(f"告警：{w}" for w in view.warnings)
    flaws_html = ""
    if flaws:
        li = "".join(f"<li>{_esc(x)}</li>" for x in flaws[:8])
        flaws_html = f'<div class="hero-flaws"><b>核心硬伤与风险告警（置顶曝光，共 {len(flaws)} 条）</b><ul>{li}</ul></div>'

    te_pt = _pick_split_pt(view, "test")
    q5_te = view.quantiles_5.get("test") or {}
    q5_obj = q5_te.get(str(view.primary_horizon)) or (
        q5_te[sorted(q5_te.keys(), key=lambda x: int(x))[-1]] if q5_te else None
    )
    full_1x = _pick_bt(view, "full", 1.0)
    full_2x = _pick_bt(view, "full", 2.0)
    oos_1x = _pick_bt(view, "oos", 1.0)
    oos_2x = _pick_bt(view, "oos", 2.0)

    te_ic = _opt_float(te_pt.get("rank_ic_mean")) if te_pt else None
    te_icir = _opt_float(te_pt.get("icir")) if te_pt else None
    te_t = _opt_float(te_pt.get("rank_ic_t_stat")) if te_pt else None
    t_ok = te_t is not None and te_t >= view.required_abs_t_stat
    t_sub = (
        f'<span class="kpi-tag pass">t ≥ {view.required_abs_t_stat:.2f} 通过</span>'
        if t_ok
        else f'<span class="kpi-tag fail">需 t ≥ {view.required_abs_t_stat:.2f}</span>'
    )
    mono5 = _opt_float(q5_obj.get("directional_monotonicity")) if isinstance(q5_obj, dict) else None
    max_ind_lim = int(view.backtest_spec.get("max_per_industry") or 0)
    ind_lim_s = f"上限 {max_ind_lim} 只" if max_ind_lim > 0 else "无行业上限"

    init_wan = view.initial_cash_wan
    init_wan_s = _fmt_wan(init_wan)
    default_wan_note = f"（按 {init_wan_s} 本金折算）" if view.initial_cash_is_default else ""

    if view.backtests:
        p_bt = full_1x or oos_1x or view.backtests[0]
        p_bt_2x = full_2x if full_1x is not None else oos_2x
        has_full = full_1x is not None
        p_prefix = "全周期" if has_full else _SPLIT_LABELS.get(str(p_bt.get("window_name") or ""), "回测")

        p_tot = _opt_float(p_bt.get("total_return_pct"))
        p_ann = _opt_float(p_bt.get("annualized_return_pct"))
        p_bench_tot = _opt_float(p_bt.get("benchmark_total_return_pct"))
        p_bench_ann = _opt_float(p_bt.get("benchmark_annualized_return_pct"))
        p_end_wan = _calc_end_wan(init_wan, p_tot)
        p_bench_end_wan = _calc_end_wan(init_wan, p_bench_tot)
        p_2x_tot = _opt_float(p_bt_2x.get("total_return_pct")) if p_bt_2x else None

        c1_sub1_parts: list[str] = []
        if p_end_wan is not None:
            c1_sub1_parts.append(f"<b>{_esc(init_wan_s)} → {_esc(_fmt_wan(p_end_wan))}</b>{_esc(default_wan_note)}")
        if p_bench_tot is not None:
            b_wan_txt = f"（{_fmt_wan(p_bench_end_wan)}）" if p_bench_end_wan is not None else ""
            c1_sub1_parts.append(f"同期基准 {_fmt_pct_span(p_bench_tot)}{_esc(b_wan_txt)}")
        c1_sub2 = (
            f"2x 严苛滑点 {_fmt_pct_span(p_2x_tot)}（{_esc(_fmt_wan(_calc_end_wan(init_wan, p_2x_tot)))}）"
            if p_2x_tot is not None
            else f"{_esc(p_bt.get('start_date') or '')} 至 {_esc(p_bt.get('end_date') or '')}"
        )

        p_mdd = _opt_float(p_bt.get("max_drawdown_pct"))
        p_sharpe = _opt_float(p_bt.get("sharpe_ratio"))
        p_calmar = _resolve_calmar(p_ann, p_mdd, p_bt.get("calmar_ratio"))
        c2_sub1 = f"最大回撤 <b>{_esc(_fmt_drawdown_pct(p_mdd))}</b> · 夏普 <b>{_esc(_fmt_num(p_sharpe, 2, signed=True))}</b>"
        c2_sub2_parts: list[str] = []
        if p_bench_ann is not None:
            c2_sub2_parts.append(f"基准年化 {_fmt_pct_span(p_bench_ann)}")
        if p_calmar is not None:
            c2_sub2_parts.append(f"卡玛 {_esc(_fmt_num(p_calmar, 2, signed=True))}")
        c2_sub2 = " · ".join(c2_sub2_parts) or f"{_esc(p_bt.get('start_date') or '')} 至 {_esc(p_bt.get('end_date') or '')}"

        if oos_1x is not None:
            o_tot = _opt_float(oos_1x.get("total_return_pct"))
            o_ann = _opt_float(oos_1x.get("annualized_return_pct"))
            o_bench_tot = _opt_float(oos_1x.get("benchmark_total_return_pct"))
            o_end_wan = _calc_end_wan(init_wan, o_tot)
            c3_val = _fmt_pct_span(o_tot)
            c3_sub1_parts: list[str] = []
            if o_end_wan is not None:
                c3_sub1_parts.append(f"<b>{_esc(init_wan_s)} → {_esc(_fmt_wan(o_end_wan))}</b>")
            if o_ann is not None:
                c3_sub1_parts.append(f"样本外年化 {_fmt_pct_span(o_ann)}")
            c3_sub1 = " · ".join(c3_sub1_parts) or "—"
            c3_sub2_parts: list[str] = []
            if o_bench_tot is not None:
                c3_sub2_parts.append(f"同期基准 {_fmt_pct_span(o_bench_tot)}")
            if oos_2x and _is_finite(oos_2x.get("total_return_pct")):
                c3_sub2_parts.append(f"2x 累计 {_fmt_pct_span(oos_2x.get('total_return_pct'))}")
            c3_sub2 = " · ".join(c3_sub2_parts) or f"{_esc(oos_1x.get('start_date') or '')} 至 {_esc(oos_1x.get('end_date') or '')}"
            c3_label = f"样本外累计收益（样本外 1x · {oos_1x.get('start_date') or ''} 至 {oos_1x.get('end_date') or ''}）"
        else:
            c3_val = '<span class="muted">—</span>'
            c3_sub1 = "未采集样本外窗口回测"
            c3_sub2 = ""
            c3_label = "近 3 年样本外累计收益（样本外 1x）"

        ex1_v = oos_1x.get("excess_annualized_return_pct") if oos_1x else None
        ex2_v = oos_2x.get("excess_annualized_return_pct") if oos_2x else None
        ir1_v = oos_1x.get("information_ratio") if oos_1x else None
        ir2_v = oos_2x.get("information_ratio") if oos_2x else None
        c4_badge = f'<span class="pc-sub-badge">2x {_fmt_pct_span(ex2_v)}</span>' if ex2_v is not None else ""
        c4_sub1_parts = [f"IR <b>{_esc(_fmt_num(ir1_v, 3, signed=True))}</b>"]
        if ir2_v is not None:
            c4_sub1_parts.append(f"2x IR {_esc(_fmt_num(ir2_v, 3, signed=True))}")
        o_mdd = _opt_float(oos_1x.get("max_drawdown_pct")) if oos_1x else None
        o_ex_mdd = _opt_float(oos_1x.get("excess_max_drawdown_pct")) if oos_1x else None
        c4_sub2 = f"最大回撤 <b>{_esc(_fmt_drawdown_pct(o_mdd))}</b> · 超额回撤 <b>{_esc(_fmt_drawdown_pct(o_ex_mdd))}</b>"

        kpis_html = (
            '<div class="profit-grid" id="sec-profit-overview">'
            '<div class="profit-card accent">'
            f'<div class="pc-k">{_esc(p_prefix)}累计收益（1x 正常滑点）</div>'
            f'<div class="pc-v">{_fmt_pct_span(p_tot)}</div>'
            f'<div class="pc-sub">{" · ".join(c1_sub1_parts) if c1_sub1_parts else "—"}</div>'
            f'<div class="pc-sub2">{c1_sub2}</div>'
            '</div>'
            '<div class="profit-card gold-top">'
            f'<div class="pc-k">{_esc(p_prefix)}年化收益 &amp; 最大回撤</div>'
            f'<div class="pc-v">{_fmt_pct_span(p_ann)}</div>'
            f'<div class="pc-sub">{c2_sub1}</div>'
            f'<div class="pc-sub2">{c2_sub2}</div>'
            '</div>'
            '<div class="profit-card blue-top">'
            f'<div class="pc-k">{_esc(c3_label)}</div>'
            f'<div class="pc-v">{c3_val}</div>'
            f'<div class="pc-sub">{c3_sub1}</div>'
            f'<div class="pc-sub2">{c3_sub2}</div>'
            '</div>'
            '<div class="profit-card gold-top">'
            '<div class="pc-k">样本外超额与风控（OOS 1x / 2x）</div>'
            f'<div class="pc-v">年化超额 {_fmt_pct_span(ex1_v)} {c4_badge}</div>'
            f'<div class="pc-sub">{" · ".join(c4_sub1_parts)}</div>'
            f'<div class="pc-sub2">{c4_sub2}</div>'
            '</div>'
            '</div>'
            '<div class="stats-ribbon" aria-label="统计与纪律速览">'
            f'<div class="sr-item"><div class="sr-k">OOS RankIC（H{view.primary_horizon}）</div>'
            f'<div class="sr-v">{_esc(_fmt_num(te_ic, 4, signed=True))}</div>'
            f'<div class="sr-sub">ICIR {_esc(_fmt_num(te_icir, 3, signed=True))}</div></div>'
            f'<div class="sr-item"><div class="sr-k">校正 t 值（第 {view.n_trials} 次试错）</div>'
            f'<div class="sr-v">{("t = " + _fmt_num(te_t, 2, signed=True)) if te_t is not None else "—"} {t_sub}</div>'
            f'<div class="sr-sub">校正 p 值 {_esc(_fmt_p_value(view.adjusted_p_value))}</div></div>'
            f'<div class="sr-item"><div class="sr-k">五分组单调性</div>'
            f'<div class="sr-v">{_esc(_fmt_num(mono5, 3, signed=True))}</div>'
            '<div class="sr-sub">样本外综合分分层</div></div>'
            f'<div class="sr-item"><div class="sr-k">双边 / 单边换手</div>'
            f'<div class="sr-v">{_esc(_fmt_num(oos_1x.get("bilateral_annualized_turnover_pct") if oos_1x else None, 1, suffix="%"))} / '
            f'{_esc(_fmt_num(oos_1x.get("annualized_turnover_pct") if oos_1x else None, 1, suffix="%"))}</div>'
            f'<div class="sr-sub">费率 {_esc(_fmt_num(oos_1x.get("total_fees_ratio_pct") if oos_1x else None, 2, suffix="%"))}</div></div>'
            f'<div class="sr-item"><div class="sr-k">第一大行业占比 &amp; 调仓周期</div>'
            f'<div class="sr-v">{_esc(_fmt_num(oos_1x.get("mean_top1_industry_pct") if oos_1x else None, 1, suffix="%"))} · 每 {view.frozen_primary_rebalance_days} 日</div>'
            f'<div class="sr-sub">峰值 {oos_1x.get("max_industry_count") if oos_1x else "—"} 只（{_esc(ind_lim_s)}）</div></div>'
            '</div>'
        )
    else:
        kpis_html = (
            '<div class="notice-bar"><strong>未执行扣费组合回测</strong>：本次多因子研究未开启扣费组合回测，以下置顶展示综合分样本外统计预测指标，不编造或填零收益。</div>'
            '<div class="profit-grid" id="sec-profit-overview">'
            '<div class="profit-card gold-top">'
            f'<div class="pc-k">样本外综合分 RankIC（H{view.primary_horizon}）</div>'
            f'<div class="pc-v">{_esc(_fmt_num(te_ic, 4, signed=True))}</div>'
            f'<div class="pc-sub">ICIR {_esc(_fmt_num(te_icir, 3, signed=True))}</div></div>'
            '<div class="profit-card blue-top">'
            f'<div class="pc-k">自相关校正显著性 · 第 {view.n_trials} 次试错</div>'
            f'<div class="pc-v">{("t = " + _fmt_num(te_t, 2, signed=True)) if te_t is not None else "—"}</div>'
            f'<div class="pc-sub">{t_sub} · 校正 p 值 {_esc(_fmt_p_value(view.adjusted_p_value))}</div></div>'
            '<div class="profit-card">'
            '<div class="pc-k">样本外五分组单调性</div>'
            f'<div class="pc-v">{_esc(_fmt_num(mono5, 3, signed=True))}</div>'
            f'<div class="pc-sub">每 {view.frozen_primary_rebalance_days} 日调仓</div></div>'
            '<div class="profit-card">'
            '<div class="pc-k">样本外综合分覆盖率</div>'
            f'<div class="pc-v">{_esc(_fmt_ratio_pct(view.coverage_by_split.get("test")))}</div>'
            f'<div class="pc-sub">{_esc(ind_lim_s)}</div></div>'
            '</div>'
        )

    # 默认展开决策主屏（2 节：5 秒看完净值曲线、多方案横评、逐年/压力矩阵与合成配方定性）
    primary_sections = (
        ("sec-5", "1", "核心收益曲线与多方案横评", _render_sec5_core_profit_and_comparison(view)),
        ("sec-1", "2", "合成配方与最终定性", _render_sec1_recipe_and_verdict(view)),
    )

    # 默认折叠研究过程与审计抽屉（零数据丢失，全部原图表/表/门禁完整保留）
    audit_drawers = (
        ("sec-1-universe", "审计 1：标准 PIT 初池口径、盲选冻结审计与三段隔离明细", "初池与切分", _render_sec1_universe_audit(view)),
        ("sec-2", "审计 2：综合分三段 IC 衰减、累计/60日滚动稳定性与十分组", "IC 与十分组", _render_sec2_ic_and_quantiles(view)),
        ("sec-3-water", "审计 3：无行业上限水分对照（量化行业集中度虚增）", "行业水分", _render_sec3_uncapped_water_audit(view)),
        ("sec-4", "审计 4：调仓频率全网格横评（日频+宽缓冲 vs 定期调仓）", "调仓频率", _render_sec4_rebalance_freqs(view)),
        ("sec-5-robust", "审计 5：极端压力窗详表、持仓只数邻域与随机选股对照基线", "邻域与随机基线", _render_sec5_robustness_audit(view)),
        ("sec-6", "审计 6：完整多因子门禁核验清单、局限性与验证边界", "门禁全表", _render_sec6_gates_and_limitations(view)),
    )

    jump_links = (
        "".join(f'<a href="#{cid}">{num}. {_esc(ctitle)}</a>' for cid, num, ctitle, _ in primary_sections)
        + '<a href="#sec-3-matrix">多方案区间对比矩阵</a>'
        + '<a href="#sec-audit-group">审计过程与门禁证据</a>'
        + '<a href="#sec-appendix">脱敏参数附录</a>'
    )

    primary_html = "".join(
        f'<section id="{cid}"><h2><span class="num">{num}</span>{_esc(ctitle)}</h2>{body}</section>'
        for cid, num, ctitle, body in primary_sections
    )
    drawers_html = "".join(
        f'<details class="audit-drawer" id="{cid}">'
        f'<summary>{_esc(ctitle)}<span class="drawer-tag">{_esc(tag)} · 点击展开</span></summary>'
        f'<div class="drawer-body">{body}</div></details>'
        for cid, ctitle, tag, body in audit_drawers
    )

    appendix_slim = dict(view.raw_appendix)
    if isinstance(appendix_slim.get("daily_ic_series"), dict):
        appendix_slim["daily_ic_series"] = {
            k: f"[{len(v)} sampled points omitted in appendix]"
            for k, v in appendix_slim["daily_ic_series"].items()
            if isinstance(v, list)
        }
    if isinstance(appendix_slim.get("quantile_nav_series"), dict) and "points" in appendix_slim["quantile_nav_series"]:
        qn = dict(appendix_slim["quantile_nav_series"])
        qn["points"] = f"[{len(qn.get('points') or ())} sampled points omitted in appendix]"
        appendix_slim["quantile_nav_series"] = qn
    if isinstance(appendix_slim.get("backtests"), list):
        bts = []
        for b in appendix_slim["backtests"]:
            if isinstance(b, dict) and "nav_curve" in b:
                bc = dict(b)
                bc["nav_curve"] = f"[{len(bc.get('nav_curve') or ())} sampled points omitted in appendix]"
                bts.append(bc)
            else:
                bts.append(b)
        appendix_slim["backtests"] = bts
    appendix_json = json.dumps(appendix_slim, ensure_ascii=False, indent=2)

    eff_bt = backtest_href or "../../backtests/index.html"
    site_nav_html = (
        render_site_nav(
            "../../../",
            active="backtest",
            breadcrumbs=(
                ("历史回测中心", eff_bt),
                ("多因子策略", f"{eff_bt}#cat-multifactor"),
                (view.scheme_name, None),
            ),
            extra_links=(
                ("← 返回历史回测中心", eff_bt),
                ("多因子独立总索引", "index.html"),
                ("切换单因子研究总索引 →", "../reports/index.html"),
            ),
            home_href=home_href,
            backtest_href=backtest_href,
            paper_href=paper_href,
        )
        + "\n"
        if include_site_nav
        else '<nav class="top-nav" aria-label="索引导航">'
        '<a href="index.html">← 返回多因子研究总索引</a>'
        '<a href="../reports/index.html">切换单因子研究总索引 →</a>'
        "</nav>\n"
    )
    scoring_cn = _SCORING_LABELS.get(view.scoring_method, view.scoring_method)
    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>\n{_CSS}\n{SITE_NAV_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        f"{site_nav_html}"
        f'<header class="hero {hero_cls}">\n'
        '  <div class="brand">多因子合成研究复盘报告 '
        f'<span class="pill pill-verdict">{_esc(view.verdict_label)}</span> '
        '<span class="pill pill-safe">离线零外链 · 已脱敏 · IS 盲选冻结</span></div>\n'
        f'  <h1>{_esc(view.scheme_name)}（<code>{_esc(view.scheme_id)}</code>）</h1>\n'
        f'  <div class="meta">'
        f'档案号：<code>{_esc(view.study_id)}</code>　|　阶段：<b>{_esc(view.stage)}</b>　|　'
        f'合成口径：<b>{_esc(scoring_cn)}</b>　|　冻结调仓：<b>每 {view.frozen_primary_rebalance_days} 交易日</b><br>'
        f'研究完成：<b>{_esc(_fmt_dt_str(view.created_at))}</b>　|　导出时间：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>'
        f'{("　|　耗时：<b>" + f"{view.elapsed_sec:.1f} 秒</b>") if view.elapsed_sec is not None else ""}'
        "</div>\n"
        '  <div class="hero-verdict">\n'
        f'    <div class="v-title">最终定性：{_esc(view.verdict_label)}</div>\n'
        f'    <div>{_esc(view.verdict_summary)}</div>\n'
        "  </div>\n"
        f"{flaws_html}\n"
        "</header>\n"
        '<div class="jump-bar">'
        f'<nav class="jump-links" aria-label="章节导航">{jump_links}</nav>'
        '<button type="button" class="btn-toggle-audit" id="btn-toggle-all-audit" data-expanded="false">展开全部审计细节</button>'
        '</div>\n'
        f"{kpis_html}\n"
        f"{primary_html}\n"
        '<div class="audit-group-title" id="sec-audit-group">研究过程与审计证据（默认折叠 · 零数据删减 · 点击单项或右上角按钮展开）</div>\n'
        f"{drawers_html}\n"
        '<details class="archive" id="sec-appendix">'
        f'<summary>完整脱敏研究参数与摘要附录（档案号 {_esc(view.study_id)} · 点击展开）</summary>'
        f'<div class="archive-body"><pre>{_esc(appendix_json)}</pre></div>'
        "</details>\n"
        "<footer>"
        "本报告为纯单文件离线 HTML（零外链），严格只读隔离多因子研究档案生成；不构成投资建议，严禁自动写入现役因子/策略库。<br>"
        f"档案 <code>{_esc(view.study_id)}</code> · 导出时间 {_esc(_fmt_dt_str(view.generated_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_REPORT_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def render_multifactor_chat_summary(
    view: MultiFactorReportView,
    *,
    report_filename: str | None = None,
    index_filename: str | None = None,
    report_rel_path: str | None = None,
    index_rel_path: str | None = None,
) -> str:
    """渲染多因子研究对话框脱敏中文结论。"""
    te_pt = _pick_split_pt(view, "test")
    oos_1x = _pick_bt(view, "oos", 1.0)
    oos_2x = _pick_bt(view, "oos", 2.0)
    failed = [str(c.get("reason") or "") for c in view.gate_checks if c.get("required", True) and not c.get("passed")]
    lines = [
        f"【多因子研究结论】{view.scheme_id}（{view.scheme_name}）：{view.verdict_label}",
        f"- IS 盲选冻结：方案 {view.frozen_primary_scheme_id} @ 每 {view.frozen_primary_rebalance_days} 交易日调仓（未偷看 OOS）",
        f"- 综合判定：{view.verdict_summary}",
    ]
    if failed:
        lines.append(f"- 关键短板（{len(failed)} 项未通过）：" + "；".join(failed[:3]))
    lines.append(
        f"- 样本外统计（H{view.primary_horizon}）：RankIC={_fmt_num(te_pt.get('rank_ic_mean') if te_pt else None, 4, signed=True)} | "
        f"ICIR={_fmt_num(te_pt.get('icir') if te_pt else None, 3, signed=True)} | "
        f"校正 t={_fmt_num(te_pt.get('rank_ic_t_stat') if te_pt else None, 2, signed=True)}（n_trials={view.n_trials}，要求 ≥ {view.required_abs_t_stat:.2f}）"
    )
    if oos_1x is not None:
        lines.append(
            f"- 样本外扣费回测：1x 年化超额={_fmt_num(oos_1x.get('excess_annualized_return_pct'), 2, signed=True, suffix='%')} "
            f"(IR {_fmt_num(oos_1x.get('information_ratio'), 3, signed=True)}) | "
            f"2x 年化超额={_fmt_num(oos_2x.get('excess_annualized_return_pct') if oos_2x else None, 2, signed=True, suffix='%')} "
            f"(IR {_fmt_num(oos_2x.get('information_ratio') if oos_2x else None, 3, signed=True)}) | "
            f"双边换手={_fmt_num(oos_1x.get('bilateral_annualized_turnover_pct'), 1, suffix='%')} | "
            f"头行业占比={_fmt_num(oos_1x.get('mean_top1_industry_pct'), 1, suffix='%')}"
        )
    if report_rel_path:
        lines.append(f"- 离线脱敏报告：{report_rel_path}")
    elif report_filename:
        lines.append(f"- 离线脱敏报告：data/research/multifactor_reports/{report_filename}")
    if index_rel_path:
        lines.append(f"- 多因子总索引：{index_rel_path}")
    elif index_filename:
        lines.append(f"- 多因子总索引：data/research/multifactor_reports/{index_filename}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 多因子可检索总索引（含可折叠样本内全量 消融×调仓频率 网格表）
# ---------------------------------------------------------------------------


def _scan_multifactor_html_entries(reports_dir: Path) -> tuple[dict[str, str], list[str]]:
    if not reports_dir.is_dir():
        return {}, []
    best: dict[str, tuple[int, str]] = {}
    all_html: list[str] = []
    for entry in sorted(reports_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        if entry.suffix.lower() != ".html" or entry.name == DEFAULT_MULTIFACTOR_INDEX_FILENAME:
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
    return {k: fname for k, (_, fname) in best.items()}, all_html


def scan_multifactor_report_files(reports_dir: Path) -> dict[str, str]:
    """扫描 `<private>/data/research/multifactor_reports/`，返回 `study_id -> 最新修订版相对文件名`。"""
    exact, _ = _scan_multifactor_html_entries(reports_dir)
    return exact


def _match_report_filename(study_id: str, exact_map: Mapping[str, str], all_html: Sequence[str]) -> str | None:
    sid = str(study_id or "").strip()
    if not sid:
        return None
    if sid in exact_map:
        return exact_map[sid]
    safe = _SAFE_ID_RE.sub("_", sid)[:80]
    if safe in exact_map:
        return exact_map[safe]
    for fn in sorted(all_html, reverse=True):
        if fn.startswith(f"{sid}_") or fn.startswith(f"{safe}_"):
            return fn
    return None


def build_multifactor_index_view(
    studies: Sequence[Mapping[str, Any]],
    in_sample_grid_rows: Sequence[Mapping[str, Any]],
    reports_dir: Path,
    *,
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> MultiFactorIndexView:
    """组装多因子研究总索引只读脱敏视图。"""
    eff_ctx = ctx or build_sanitize_context(None, include_account_amounts=False)
    gen_at = now or now_shanghai()
    if gen_at.tzinfo is None:
        gen_at = gen_at.replace(tzinfo=SHANGHAI)

    exact_map, all_html = _scan_multifactor_html_entries(reports_dir)
    verdict_counts: dict[str, int] = {"pass": 0, "watch": 0, "reject": 0}
    stages_set: set[str] = set()
    rows: list[MultiFactorIndexRow] = []
    with_report = 0

    for raw in studies:
        if not isinstance(raw, Mapping):
            continue
        rec = sanitize_data(_strip_sensitive_keys(dict(raw)), eff_ctx)
        sid = str(rec.get("study_id") or "").strip()
        sc_id = str(rec.get("scheme_id") or "").strip()
        if not sid or not sc_id:
            continue
        verdict = str(rec.get("verdict") or "reject").strip().lower()
        if verdict not in _INDEX_VERDICT_SHORT:
            verdict = "reject"
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        v_short, _, _ = _INDEX_VERDICT_SHORT[verdict]
        v_label = VERDICT_META[verdict][0]

        stage = str(rec.get("stage") or "primary").strip() or "primary"
        stages_set.add(stage)

        comps = rec.get("components") if isinstance(rec.get("components"), list) else []
        comp_parts = []
        for c in comps:
            if not isinstance(c, Mapping):
                continue
            fid = str(c.get("factor_id") or "")
            role = str(c.get("role") or "score")
            tag = "" if role == "score" else (" [踢]" if role == "filter_drop" else " [扣]")
            comp_parts.append(f"{fid}{tag}")
        comp_summary = " + ".join(comp_parts) if comp_parts else "—"

        rep_fn = _match_report_filename(sid, exact_map, all_html)
        if rep_fn is not None:
            with_report += 1

        oos_1x_ex = _opt_float(rec.get("oos_1x_excess_ann_pct"))
        oos_1x_mdd = _opt_float(rec.get("oos_1x_mdd_pct"))
        oos_1x_ex_mdd = _opt_float(rec.get("oos_1x_excess_mdd_pct"))
        oos_1x_ex_cal = _resolve_calmar(oos_1x_ex, oos_1x_ex_mdd, rec.get("oos_1x_excess_calmar"))
        rows.append(
            MultiFactorIndexRow(
                study_id=sid,
                scheme_id=sc_id,
                scheme_name=str(rec.get("scheme_name") or sc_id),
                stage=stage,
                scoring_method=str(rec.get("scoring_method") or "rank"),
                components_summary=comp_summary,
                top_n=int(rec.get("top_n") or 50),
                buffer_size=int(rec.get("buffer_size") or 150),
                rebalance_every_n_days=int(rec.get("rebalance_every_n_days") or 1),
                max_per_industry=int(rec.get("max_per_industry") or 0),
                is_frozen_primary=bool(rec.get("is_frozen_primary", True)),
                verdict=verdict,
                verdict_short_label=v_short,
                verdict_label=v_label,
                test_rank_ic=_opt_float(rec.get("test_rank_ic")),
                test_icir=_opt_float(rec.get("test_icir")),
                test_t_nw=_opt_float(rec.get("test_t_nw")),
                is_2x_excess_ann_pct=_opt_float(rec.get("is_2x_excess_ann_pct")),
                is_2x_ir=_opt_float(rec.get("is_2x_ir")),
                oos_1x_excess_ann_pct=oos_1x_ex,
                oos_1x_ir=_opt_float(rec.get("oos_1x_ir")),
                oos_2x_excess_ann_pct=_opt_float(rec.get("oos_2x_excess_ann_pct")),
                oos_2x_ir=_opt_float(rec.get("oos_2x_ir")),
                oos_bilateral_turnover_pct=_opt_float(rec.get("oos_bilateral_turnover_pct")),
                mean_top1_industry_pct=_opt_float(rec.get("mean_top1_industry_pct")),
                created_at=str(rec.get("created_at") or ""),
                report_filename=rep_fn,
                oos_1x_sharpe=_opt_float(rec.get("oos_1x_sharpe")),
                oos_1x_calmar=_opt_float(rec.get("oos_1x_calmar")),
                oos_1x_mdd_pct=oos_1x_mdd,
                oos_1x_excess_mdd_pct=oos_1x_ex_mdd,
                oos_1x_excess_calmar=oos_1x_ex_cal,
                oos_1x_underwater_days=_opt_int(rec.get("oos_1x_underwater_days")),
                oos_1x_ann_ret_pct=_opt_float(rec.get("oos_1x_ann_ret_pct")),
                oos_1x_total_ret_pct=_opt_float(rec.get("oos_1x_total_ret_pct")),
                full_1x_ann_ret_pct=_opt_float(rec.get("full_1x_ann_ret_pct")),
                full_1x_total_ret_pct=_opt_float(rec.get("full_1x_total_ret_pct")),
            )
        )

    rows.sort(
        key=lambda r: (
            _INDEX_VERDICT_SHORT[r.verdict][2],
            -(r.oos_2x_excess_ann_pct if r.oos_2x_excess_ann_pct is not None else -1e9),
            r.created_at,
        )
    )

    clean_grid: list[dict[str, Any]] = []
    for raw_g in in_sample_grid_rows:
        if not isinstance(raw_g, Mapping):
            continue
        # 严格过滤掉任何 OOS 字段，保证总索引网格仅展示样本内指标
        g_clean = sanitize_data(
            _strip_sensitive_keys(
                {k: v for k, v in raw_g.items() if not str(k).lower().startswith(("oos_", "test_"))}
            ),
            eff_ctx,
        )
        clean_grid.append(dict(g_clean))

    return MultiFactorIndexView(
        generated_at=gen_at,
        rows=tuple(rows),
        in_sample_grid_rows=tuple(clean_grid),
        total_schemes=len(rows),
        with_report_count=with_report,
        verdict_counts=verdict_counts,
        stages=tuple(sorted(stages_set)),
    )


_MF_INDEX_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  const tbl = document.getElementById('multifactor-index-table');
  if (!tbl || !tbl.tBodies.length) return;
  const tbody = tbl.tBodies[0];
  const rows = Array.from(tbody.querySelectorAll('tr[data-mf-row]'));
  const emptyRow = document.getElementById('mf-index-empty-row');
  const qInput = document.getElementById('mf-index-search');
  const stageSel = document.getElementById('mf-index-stage');
  const verdSel = document.getElementById('mf-index-verdict');
  const resetBtn = document.getElementById('mf-index-reset');
  const counter = document.getElementById('mf-index-count');
  const cards = Array.from(document.querySelectorAll('[data-verdict-card]'));

  const syncCards = () => {
    const active = verdSel ? verdSel.value : '';
    for (const c of cards) {
      const target = c.dataset.verdictCard || '';
      c.classList.toggle('active-card', (target === '' && active === '') || (target !== '' && target === active));
    }
  };

  const applyFilter = () => {
    const q = qInput ? qInput.value.trim().toLocaleLowerCase() : '';
    const stg = stageSel ? stageSel.value : '';
    const verd = verdSel ? verdSel.value : '';
    let shown = 0;
    for (const tr of rows) {
      const text = (tr.dataset.search || '').toLocaleLowerCase();
      const okQ = q === '' || text.includes(q);
      const okS = stg === '' || tr.dataset.stage === stg;
      const okV = verd === '' || tr.dataset.verdict === verd;
      const vis = okQ && okS && okV;
      tr.hidden = !vis;
      if (vis) shown += 1;
    }
    if (emptyRow) emptyRow.hidden = shown > 0;
    if (counter) counter.textContent = '显示 ' + shown + ' / ' + rows.length + ' 个方案';
    syncCards();
  };

  if (qInput) qInput.addEventListener('input', applyFilter);
  if (stageSel) stageSel.addEventListener('change', applyFilter);
  if (verdSel) verdSel.addEventListener('change', applyFilter);
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      if (qInput) qInput.value = '';
      if (stageSel) stageSel.value = '';
      if (verdSel) verdSel.value = '';
      applyFilter();
    });
  }
  for (const card of cards) {
    card.addEventListener('click', () => {
      if (!verdSel) return;
      const v = card.dataset.verdictCard || '';
      verdSel.value = (v === '' || verdSel.value === v) ? '' : v;
      applyFilter();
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
    if (curKey === key) {
      curDir = curDir === 'desc' ? 'asc' : 'desc';
    } else {
      curKey = key;
      curDir = defDir;
    }
    const attr = 'data-sort-' + key;
    const mult = curDir === 'asc' ? 1 : -1;
    rows.sort((a, b) => {
      const va = a.getAttribute(attr) || '';
      const vb = b.getAttribute(attr) || '';
      const ea = va === '';
      const eb = vb === '';
      if (ea && eb) return (a.getAttribute('data-sort-scheme_id') || '').localeCompare(b.getAttribute('data-sort-scheme_id') || '');
      if (ea) return 1;
      if (eb) return -1;
      let cmp = 0;
      if (typ === 'num') {
        const na = Number(va);
        const nb = Number(vb);
        if (Number.isNaN(na) && Number.isNaN(nb)) cmp = 0;
        else if (Number.isNaN(na)) return 1;
        else if (Number.isNaN(nb)) return -1;
        else cmp = (na - nb) * mult;
      } else {
        cmp = va.localeCompare(vb) * mult;
      }
      return cmp !== 0 ? cmp : (a.getAttribute('data-sort-scheme_id') || '').localeCompare(b.getAttribute('data-sort-scheme_id') || '');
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
  applyFilter();
})();
""".strip()


def render_multifactor_index_html(
    view: MultiFactorIndexView,
    *,
    include_site_nav: bool = True,
    home_href: str | None = None,
    backtest_href: str | None = None,
    paper_href: str | None = None,
) -> str:
    """渲染离线可检索多因子研究总索引 HTML（含点击评级卡片、筛选排序、折叠样本内全量网格与单因子双向互跳）。"""
    vc = view.verdict_counts
    cards_html = (
        '<div class="env-grid">'
        f'<div class="env gold" data-verdict-card="" title="点击显示全部方案"><div class="v">{view.total_schemes}</div>'
        f'<div class="k">总方案（已导报告 {view.with_report_count} 份）</div></div>'
        f'<div class="env pass" data-verdict-card="pass" title="点击筛选“合格候选”"><div class="v">{vc.get("pass", 0)}</div>'
        '<div class="k">合格候选</div></div>'
        f'<div class="env watch" data-verdict-card="watch" title="点击筛选“观察待定”"><div class="v">{vc.get("watch", 0)}</div>'
        '<div class="k">观察待定</div></div>'
        f'<div class="env reject" data-verdict-card="reject" title="点击筛选“淘汰”"><div class="v">{vc.get("reject", 0)}</div>'
        '<div class="k">淘汰</div></div>'
        '</div>'
    )

    tr_list: list[str] = []
    for row in view.rows:
        v_short, v_cls, v_rank = _INDEX_VERDICT_SHORT[row.verdict]
        frozen_tag = ' <span class="badge b-pass">IS 冻结</span>' if row.is_frozen_primary else ""
        ind_s = f"限行 {row.max_per_industry} 只" if row.max_per_industry > 0 else "不限行业"
        cfg_sub = f"{'Rank[0,100]' if row.scoring_method == 'rank' else 'Z-Score'} · 每 {row.rebalance_every_n_days} 日 · Top {row.top_n} · {ind_s}"

        if row.report_filename is not None:
            rep_cell = (
                f'<td><a class="report-link" href="{_esc(row.report_filename)}">查看报告</a>'
                f'<div class="sub-note"><code>{_esc(row.report_filename)}</code></div></td>'
            )
        else:
            rep_cell = '<td><span class="badge b-muted">未导出报告</span></td>'

        search_blob = " ".join(
            part
            for part in (
                row.study_id,
                row.scheme_id,
                row.scheme_name,
                row.stage,
                row.scoring_method,
                row.components_summary,
                row.verdict,
                row.verdict_short_label,
            )
            if part
        )
        ann_sub_parts: list[str] = []
        if row.full_1x_ann_ret_pct is not None:
            ann_sub_parts.append(f"全周期 {row.full_1x_ann_ret_pct:+.2f}%")
        if row.full_1x_total_ret_pct is not None:
            ann_sub_parts.append(f"累计 {row.full_1x_total_ret_pct:+.1f}%")
        elif row.oos_1x_total_ret_pct is not None:
            ann_sub_parts.append(f"OOS累计 {row.oos_1x_total_ret_pct:+.1f}%")
        ann_tip_parts: list[str] = []
        if row.oos_1x_ann_ret_pct is not None:
            ann_tip_parts.append(f"OOS 1x 年化 {row.oos_1x_ann_ret_pct:+.2f}%")
        if row.oos_1x_total_ret_pct is not None:
            ann_tip_parts.append(f"OOS 1x 累计 {row.oos_1x_total_ret_pct:+.2f}%")
        if row.full_1x_ann_ret_pct is not None:
            ann_tip_parts.append(f"全周期 1x 年化 {row.full_1x_ann_ret_pct:+.2f}%")
        if row.full_1x_total_ret_pct is not None:
            ann_tip_parts.append(f"全周期 1x 累计 {row.full_1x_total_ret_pct:+.2f}%")
        ann_sub_html = f'<div class="sub-note">{_esc(" · ".join(ann_sub_parts))}</div>' if ann_sub_parts else ""
        ann_title_attr = f' title="{_esc(" ｜ ".join(ann_tip_parts))}"' if ann_tip_parts else ""
        ann_ret_cell = f'<td class="num"{ann_title_attr}><b>{_fmt_pct_span(row.oos_1x_ann_ret_pct, 2)}</b>{ann_sub_html}</td>'

        sort_oos_ann_ret = f"{row.oos_1x_ann_ret_pct:.8f}" if row.oos_1x_ann_ret_pct is not None else ""
        sort_ic = f"{row.test_rank_ic:.8f}" if row.test_rank_ic is not None else ""
        sort_ex1 = f"{row.oos_1x_excess_ann_pct:.8f}" if row.oos_1x_excess_ann_pct is not None else ""
        sort_ex2 = f"{row.oos_2x_excess_ann_pct:.8f}" if row.oos_2x_excess_ann_pct is not None else ""
        sort_sharpe = f"{row.oos_1x_sharpe:.8f}" if row.oos_1x_sharpe is not None else ""
        sort_mdd = f"{row.oos_1x_mdd_pct:.8f}" if row.oos_1x_mdd_pct is not None else ""
        sort_ex_mdd = f"{row.oos_1x_excess_mdd_pct:.8f}" if row.oos_1x_excess_mdd_pct is not None else ""
        sort_ex_cal = f"{row.oos_1x_excess_calmar:.8f}" if row.oos_1x_excess_calmar is not None else ""
        sort_to = f"{row.oos_bilateral_turnover_pct:.8f}" if row.oos_bilateral_turnover_pct is not None else ""

        tr_list.append(
            f'<tr data-mf-row="1" '
            f'data-search="{_esc(search_blob)}" '
            f'data-stage="{_esc(row.stage)}" '
            f'data-verdict="{_esc(row.verdict)}" '
            f'data-sort-scheme_id="{_esc(row.scheme_id)}" '
            f'data-sort-verdict_rank="{v_rank}" '
            f'data-sort-oos_ann_ret="{sort_oos_ann_ret}" '
            f'data-sort-test_ic="{sort_ic}" '
            f'data-sort-oos_1x_excess="{sort_ex1}" '
            f'data-sort-oos_2x_excess="{sort_ex2}" '
            f'data-sort-oos_sharpe="{sort_sharpe}" '
            f'data-sort-oos_mdd="{sort_mdd}" '
            f'data-sort-oos_excess_mdd="{sort_ex_mdd}" '
            f'data-sort-oos_excess_calmar="{sort_ex_cal}" '
            f'data-sort-turnover="{sort_to}" '
            f'data-sort-created_at="{_esc(row.created_at)}">'
            f'<td><code>{_esc(row.scheme_id)}</code>{frozen_tag}'
            f'<div class="sub-note"><b>{_esc(row.scheme_name)}</b></div>'
            f'<div class="sub-note">{_esc(row.components_summary)}</div></td>'
            f'<td><span class="badge b-pub">{_esc(row.stage)}</span>'
            f'<div class="sub-note">{_esc(cfg_sub)}</div></td>'
            f'<td><span class="badge {v_cls}" title="{_esc(row.verdict_label)}">{_esc(v_short)}</span></td>'
            f'{ann_ret_cell}'
            f'<td class="num"><b>{_esc(_fmt_num(row.test_rank_ic, 4, signed=True))}</b>'
            f'<div class="sub-note">t={_esc(_fmt_num(row.test_t_nw, 2, signed=True))}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(row.oos_1x_excess_ann_pct)}</b>'
            f'<div class="sub-note">IR {_esc(_fmt_num(row.oos_1x_ir, 3, signed=True))}</div></td>'
            f'<td class="num"><b>{_fmt_pct_span(row.oos_2x_excess_ann_pct)}</b>'
            f'<div class="sub-note">IR {_esc(_fmt_num(row.oos_2x_ir, 3, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(row.oos_1x_sharpe, 2, signed=True))}'
            f'<div class="sub-note">卡玛 {_esc(_fmt_num(row.oos_1x_calmar, 2, signed=True))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(row.oos_1x_mdd_pct, 2, suffix="%"))}'
            f'<div class="sub-note">水下 {_esc(_fmt_days(row.oos_1x_underwater_days))}</div></td>'
            f'<td class="num">{_esc(_fmt_num(row.oos_1x_excess_mdd_pct, 2, suffix="%"))}</td>'
            f'<td class="num">{_esc(_fmt_num(row.oos_1x_excess_calmar, 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(row.oos_bilateral_turnover_pct, 1, suffix="%"))}'
            f'<div class="sub-note">头行业 {_esc(_fmt_num(row.mean_top1_industry_pct, 1, suffix="%"))}</div></td>'
            f'<td><span class="small">{_esc(_fmt_short_dt(row.created_at))}</span>'
            f'<div class="sub-note"><code>{_esc(row.study_id)}</code></div></td>'
            f"{rep_cell}</tr>"
        )

    tr_list.append(
        '<tr id="mf-index-empty-row" hidden>'
        '<td colspan="14"><div class="empty">当前筛选条件下无匹配多因子方案，点击“重置筛选”恢复全部列表。</div></td>'
        "</tr>"
    )

    stage_opts = "".join(f'<option value="{_esc(st)}">{_esc(st)}</option>' for st in view.stages)

    # 可折叠“样本内全量 消融×调仓频率 网格表”
    if view.in_sample_grid_rows:
        g_rows_list: list[str] = []
        for g in view.in_sample_grid_rows:
            g_row_cls = ' class="row-hl"' if g.get("is_frozen_primary") else ""
            g_badge = ' <span class="badge b-pass">IS 冻结</span>' if g.get("is_frozen_primary") else ""
            g_rows_list.append(
                f'<tr{g_row_cls}>'
                f'<td><code>{_esc(g.get("study_id"))}</code></td>'
                f'<td><code>{_esc(g.get("scheme_id"))}</code>{g_badge}'
                f'<div class="sub-note">{_esc(g.get("scheme_name") or "")}</div></td>'
                f'<td>{_esc(g.get("stage") or "—")}</td>'
                f'<td class="num">每 {int(g.get("rebalance_every_n_days") or 1)} 日</td>'
                f'<td class="num">{_esc(_fmt_num(g.get("is_rank_ic_20"), 4, signed=True))}</td>'
                f'<td class="num">{_fmt_pct_span(g.get("is_1x_excess_ann_pct"))}'
                f'<div class="sub-note">IR {_esc(_fmt_num(g.get("is_1x_ir"), 3, signed=True))}</div></td>'
                f'<td class="num"><b>{_fmt_pct_span(g.get("is_2x_excess_ann_pct"))}</b>'
                f'<div class="sub-note">IR {_esc(_fmt_num(g.get("is_2x_ir"), 3, signed=True))}</div></td>'
                f'<td class="num">{_esc(_fmt_num(g.get("is_1x_sharpe_ratio"), 2, signed=True))}'
                f'<div class="sub-note">回撤 {_esc(_fmt_num(g.get("is_1x_mdd_pct"), 1, suffix="%"))} / 超额 {_esc(_fmt_num(g.get("is_1x_excess_mdd_pct"), 1, suffix="%"))}</div></td>'
                f'<td class="num">{_esc(_fmt_num(g.get("is_bilateral_turnover_pct"), 1, suffix="%"))}</td>'
                f'<td class="num">{_esc(_fmt_num(g.get("is_mean_top1_industry_pct"), 1, suffix="%"))}</td></tr>'
            )
        g_rows = "".join(g_rows_list)
        grid_details_html = (
            '<details class="archive" id="sec-is-grid">'
            f'<summary>样本内全量 消融×调仓频率 网格表（严格仅含 Train+Valid 指标 · 共 {len(view.in_sample_grid_rows)} 组 · 点击展开）</summary>'
            '<div class="archive-body"><div class="table-wrap"><table><thead><tr>'
            '<th>研究档案</th><th>方案</th><th>阶段</th><th class="num">调仓间隔</th>'
            '<th class="num">IS IC20</th><th class="num">IS 1x 超额 / IR</th>'
            '<th class="num">IS 2x 超额 / IR</th><th class="num">IS 夏普 / 回撤</th>'
            '<th class="num">IS 双边换手</th><th class="num">IS 头部行业占比</th></tr></thead>'
            f'<tbody>{g_rows}</tbody></table></div></div>'
            "</details>"
        )
    else:
        grid_details_html = (
            '<details class="archive" id="sec-is-grid">'
            "<summary>样本内全量 消融×调仓频率 网格表（暂无记录）</summary>"
            '<div class="archive-body"><div class="empty">尚未记录样本内消融×调仓频率网格。</div></div>'
            "</details>"
        )

    eff_bt = backtest_href or "../../backtests/index.html"
    site_nav_html = (
        render_site_nav(
            "../../../",
            active="backtest",
            breadcrumbs=(
                ("历史回测中心", eff_bt),
                ("多因子策略", f"{eff_bt}#cat-multifactor"),
                ("多因子研究独立总索引", None),
            ),
            extra_links=(
                ("← 返回历史回测中心", f"{eff_bt}#cat-multifactor"),
                ("← 切换单因子研究总索引", "../reports/index.html"),
            ),
            home_href=home_href,
            backtest_href=backtest_href,
            paper_href=paper_href,
        )
        + "\n"
        if include_site_nav
        else '<nav class="top-nav" aria-label="研究总索引双向导航">'
        '<a href="../reports/index.html">← 切换单因子研究总索引</a>'
        '<span class="small muted">多因子研究总索引（data/research/multifactor_reports/index.html）</span>'
        "</nav>\n"
    )
    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        "<title>多因子合成研究总索引 · 离线脱敏版</title>\n"
        f"<style>\n{_CSS}\n{SITE_NAV_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        f"{site_nav_html}"
        '<header class="hero v-watch">\n'
        '  <div class="brand">多因子合成研究体系 '
        '<span class="pill pill-verdict">总索引 · 自动同步</span> '
        '<span class="pill pill-safe">离线零外链 · 已脱敏 · 隔离研究区</span></div>\n'
        "  <h1>多因子合成研究总索引</h1>\n"
        f'  <div class="meta">'
        f'总方案记录：<b>{view.total_schemes}</b> 条　|　已关联复盘报告：<b>{view.with_report_count}</b> 份　|　'
        f'样本内网格累计：<b>{len(view.in_sample_grid_rows)}</b> 组<br>'
        f'索引刷新时间：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>'
        "</div>\n"
        "</header>\n"
        f"{cards_html}\n"
        '<section id="sec-mf-index">\n'
        '  <h2><span class="num">1</span>多因子合成研究方案总表</h2>\n'
        '  <p class="lead">汇总全部已落盘多因子合成研究（展示样本内盲选冻结主方案的核心收益、样本外检验与扣费实战指标）；'
        "点击上方评级卡片、关键词或表头可即时检索排序。</p>\n"
        '  <div class="toolbar">\n'
        '    <label class="filter-lbl" for="mf-index-search">检索</label>\n'
        '    <input id="mf-index-search" type="search" placeholder="输入方案 ID、名称、因子或档案号">\n'
        '    <select id="mf-index-stage" aria-label="阶段筛选">\n'
        '      <option value="">全部阶段</option>\n'
        f"      {stage_opts}\n"
        "    </select>\n"
        '    <select id="mf-index-verdict" aria-label="评级筛选">\n'
        '      <option value="">全部评级</option>\n'
        '      <option value="pass">合格候选</option>\n'
        '      <option value="watch">观察待定</option>\n'
        '      <option value="reject">淘汰</option>\n'
        "    </select>\n"
        '    <button type="button" class="btn-reset" id="mf-index-reset">重置筛选</button>\n'
        f'    <span class="count-pill" id="mf-index-count">显示 {view.total_schemes} / {view.total_schemes} 个方案</span>\n'
        "  </div>\n"
        '  <div class="table-wrap">\n'
        '    <table id="multifactor-index-table">\n'
        "      <thead><tr>\n"
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="scheme_id" data-sort-type="str" data-default-dir="asc">方案与配方 <span class="sort-ind">↕</span></th>\n'
        "        <th>阶段 / 执行配置</th>\n"
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="verdict_rank" data-sort-type="num" data-default-dir="asc">定性评级 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="oos_ann_ret" data-sort-type="num" data-default-dir="desc" title="点击按 OOS 1 倍滑点实际年化收益排序（副行展示全周期年化与累计收益）">OOS 1x 年化收益 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="test_ic" data-sort-type="num" data-default-dir="desc">Test IC20 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="oos_1x_excess" data-sort-type="num" data-default-dir="desc">OOS 1x 超额 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="oos_2x_excess" data-sort-type="num" data-default-dir="desc">OOS 2x 超额 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="oos_sharpe" data-sort-type="num" data-default-dir="desc">OOS 1x 夏普 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="oos_mdd" data-sort-type="num" data-default-dir="asc">OOS 最大回撤 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="oos_excess_mdd" data-sort-type="num" data-default-dir="asc">OOS 超额回撤 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="oos_excess_calmar" data-sort-type="num" data-default-dir="desc">OOS 超额卡玛 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="turnover" data-sort-type="num" data-default-dir="asc">换手率 <span class="sort-ind">↕</span></th>\n'
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="created_at" data-sort-type="str" data-default-dir="desc">研究时间 <span class="sort-ind">↕</span></th>\n'
        "        <th>复盘报告</th>\n"
        "      </tr></thead>\n"
        f'      <tbody>{"".join(tr_list)}</tbody>\n'
        "    </table>\n"
        "  </div>\n"
        "</section>\n"
        f"{grid_details_html}\n"
        "<footer>"
        "本索引页为纯单文件离线 HTML（零外链），严格只读多因子隔离研究库生成，不含本机路径、凭据与账本绝对金额。<br>"
        f"索引文件 <code>{DEFAULT_MULTIFACTOR_INDEX_FILENAME}</code> · 刷新时间 {_esc(_fmt_dt_str(view.generated_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_MF_INDEX_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


# ---------------------------------------------------------------------------
# 导出与零泄漏闸门
# ---------------------------------------------------------------------------


def export_multifactor_index(
    settings: Settings,
    *,
    studies: Sequence[Mapping[str, Any]] | None = None,
    in_sample_grid_rows: Sequence[Mapping[str, Any]] | None = None,
    output_path: str | Path | None = None,
    now: datetime | None = None,
) -> ExportedMultiFactorIndex:
    """脱敏自检并原子重写 `<private>/data/research/multifactor_reports/index.html`。"""
    default_rep_dir = _default_multifactor_reports_dir(settings)
    if output_path is not None:
        dest = _assert_isolated_report_dest(settings, Path(output_path))
    else:
        dest = _assert_isolated_report_dest(settings, default_rep_dir / DEFAULT_MULTIFACTOR_INDEX_FILENAME)

    eff_studies = studies
    eff_grid = in_sample_grid_rows
    if eff_studies is None or eff_grid is None:
        if _MULTIFACTOR_INDEX_DATA_PROVIDER is None:
            raise ReportError(
                "未提供多因子研究列表且未注册索引数据提供者，请传入 studies/in_sample_grid_rows 或先导入 research 模块"
            )
        prov_studies, prov_grid = _MULTIFACTOR_INDEX_DATA_PROVIDER(settings)
        if eff_studies is None:
            eff_studies = prov_studies
        if eff_grid is None:
            eff_grid = prov_grid

    ctx = build_sanitize_context(settings, include_account_amounts=False)
    view = build_multifactor_index_view(
        eff_studies,
        eff_grid,
        default_rep_dir,
        ctx=ctx,
        now=now,
    )
    is_default_idx_dir = dest.parent.resolve() == default_rep_dir.resolve()
    idx_nav_hrefs = site_nav_hrefs(settings, dest.parent) if is_default_idx_dir else {}
    html_text = render_multifactor_index_html(
        view,
        include_site_nav=is_default_idx_dir,
        home_href=idx_nav_hrefs.get("home_href"),
        backtest_href=idx_nav_hrefs.get("backtest_href"),
        paper_href=idx_nav_hrefs.get("paper_href"),
    )
    html_leaks = find_leaks(html_text, ctx)
    if html_leaks:
        raise ReportError("多因子研究总索引脱敏自检未通过，已中止导出: " + "；".join(html_leaks))

    _atomic_write_text(dest, html_text)
    return ExportedMultiFactorIndex(
        html_path=dest,
        html_filename=dest.name,
        generated_at=view.generated_at,
        total_schemes=view.total_schemes,
        with_report_count=view.with_report_count,
        verdict_counts=dict(view.verdict_counts),
        in_sample_grid_count=len(view.in_sample_grid_rows),
        view=view,
        leaks=(),
    )


def _allocate_report_path(
    settings: Settings,
    study_id: str,
    *,
    output_path: str | Path | None,
    overwrite: bool,
) -> Path:
    if output_path is not None:
        dest = _assert_isolated_report_dest(settings, Path(output_path))
        if dest.exists() and not overwrite:
            raise ReportError(f"目标多因子报告已存在，拒绝覆盖: {dest.name}")
        return dest

    safe_id = _SAFE_ID_RE.sub("_", str(study_id or "mfstudy"))[:80]
    rep_dir = _default_multifactor_reports_dir(settings)
    rep_dir.mkdir(parents=True, exist_ok=True)
    base = _assert_isolated_report_dest(settings, rep_dir / f"{safe_id}.html")
    if overwrite or not base.exists():
        return base
    rev = 2
    while True:
        cand = _assert_isolated_report_dest(settings, rep_dir / f"{safe_id}_r{rev}.html")
        if not cand.exists():
            return cand
        rev += 1


def export_multifactor_report(
    settings: Settings,
    payload: Mapping[str, Any],
    *,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    now: datetime | None = None,
    refresh_index: bool = True,
    index_studies: Sequence[Mapping[str, Any]] | None = None,
    index_grid_rows: Sequence[Mapping[str, Any]] | None = None,
) -> ExportedMultiFactorReport:
    """渲染、执行零泄漏自检并原子落盘多因子合成研究离线 HTML 报告，默认自动刷新多因子总索引。"""
    ctx = build_sanitize_context(settings, include_account_amounts=False)
    view = build_multifactor_report_view(payload, ctx=ctx, now=now)
    dest = _allocate_report_path(
        settings,
        view.study_id,
        output_path=output_path,
        overwrite=overwrite,
    )
    will_refresh_index = bool(
        refresh_index
        and (
            index_studies is not None
            or index_grid_rows is not None
            or _MULTIFACTOR_INDEX_DATA_PROVIDER is not None
        )
    )
    default_rep_dir = _default_multifactor_reports_dir(settings).resolve()
    is_default_rep_dir = dest.parent.resolve() == default_rep_dir
    rep_nav_hrefs = site_nav_hrefs(settings, dest.parent) if is_default_rep_dir else {}
    html_text = render_multifactor_report_html(
        view,
        include_site_nav=is_default_rep_dir,
        home_href=rep_nav_hrefs.get("home_href"),
        backtest_href=rep_nav_hrefs.get("backtest_href"),
        paper_href=rep_nav_hrefs.get("paper_href"),
    )
    resolved_root = settings.root.expanduser().resolve()
    rep_rel = rel_href(resolved_root, dest.resolve()) if resolved_root in dest.resolve().parents else None
    idx_file = default_rep_dir / DEFAULT_MULTIFACTOR_INDEX_FILENAME
    idx_rel = (
        rel_href(resolved_root, idx_file)
        if (will_refresh_index and resolved_root in idx_file.parents)
        else None
    )
    chat_summary = render_multifactor_chat_summary(
        view,
        report_filename=dest.name,
        index_filename=DEFAULT_MULTIFACTOR_INDEX_FILENAME if will_refresh_index else None,
        report_rel_path=rep_rel,
        index_rel_path=idx_rel,
    )

    html_leaks = find_leaks(html_text, ctx)
    summary_leaks = find_leaks(chat_summary, ctx)
    all_leaks = [*(f"HTML: {m}" for m in html_leaks), *(f"摘要: {m}" for m in summary_leaks)]
    if all_leaks:
        raise ReportError("多因子复盘报告脱敏自检未通过，已中止导出: " + "；".join(all_leaks))

    _atomic_write_text(dest, html_text)

    idx_exported: ExportedMultiFactorIndex | None = None
    if will_refresh_index:
        idx_exported = export_multifactor_index(
            settings,
            studies=index_studies,
            in_sample_grid_rows=index_grid_rows,
            now=now,
        )

    return ExportedMultiFactorReport(
        study_id=view.study_id,
        scheme_id=view.scheme_id,
        verdict=view.verdict,
        verdict_label=view.verdict_label,
        html_path=dest,
        html_filename=dest.name,
        chat_summary=chat_summary,
        view=view,
        leaks=(),
        index_html_path=idx_exported.html_path if idx_exported is not None else None,
        index_html_filename=idx_exported.html_filename if idx_exported is not None else None,
    )
