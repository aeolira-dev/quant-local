"""离线单文件脱敏单因子研究复盘 HTML 报告与对话摘要渲染器（纯标准库，零 research/polars/外链依赖）。

设计约束：
- 严格遵循 `report/` 单向依赖红线：仅导入标准库、`core`、`report.charts`、`report.sanitize`，
  严禁导入 `research`、`backtest`、`data`、`factors`、`strategies`、`entry`、`polars`、`sqlite3`；
- 同时兼容两种标准化只读字典输入：`SingleFactorStudyResult`（七步正规研究）与
  `FactorEvaluationResult`（自动挖掘实验），未采集项如实标明“未运行/未采集”，绝不编造或填零；
- 默认隔离落盘于 `<private>/data/research/reports/`，强制剥离本机路径、凭据与绝对金额键并通过 `find_leaks` 零泄漏闸门。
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
    sanitize_text,
)

DEFAULT_FACTOR_INDEX_FILENAME = "index.html"
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.\-]+")
_FACTOR_REPORT_REV_RE = re.compile(r"^(?P<report_id>.+?)(?:_r(?P<rev>\d+))?\.html$")

_AMOUNT_KEYS_TO_STRIP = frozenset(
    {
        "initial_cash_cents",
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

VERDICT_META: dict[str, tuple[str, str, str]] = {
    "pass": ("合格留存（可入主因子候选池）", "v-pass", "b-pass"),
    "filter_only": ("仅适合作排雷过滤（空头有效 / 多头偏弱）", "v-filter", "b-gold"),
    "watch": ("观察待定（统计显著但存在局部短板）", "v-watch", "b-watch"),
    "reject": ("淘汰（未达样本外显著或实战门槛）", "v-reject", "b-no"),
    "unrated": ("历史档案（未附带自动定级）", "v-watch", "b-watch"),
}

_INDEX_VERDICT_BADGE: dict[str, tuple[str, str, int]] = {
    "pass": ("合格留存", "b-pass", 0),
    "watch": ("观察待定", "b-watch", 1),
    "filter_only": ("仅作排雷", "b-gold", 2),
    "unrated": ("历史未定级", "b-watch", 3),
    "reject": ("淘汰", "b-no", 4),
    "untested": ("未测试", "b-muted", 5),
}

_INDEX_VERDICT_LABELS: dict[str, str] = {
    **{k: v[0] for k, v in VERDICT_META.items()},
    "untested": "未测试（尚未运行单因子七步研究）",
}

_SOURCE_META: dict[str, tuple[str, str]] = {
    "private": ("私有", "b-priv"),
    "public": ("公开", "b-pub"),
    "archived": ("已归档/未注册", "b-arch"),
}

FactorIndexDataProvider = Callable[
    [Settings],
    tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
]

_FACTOR_INDEX_DATA_PROVIDER: FactorIndexDataProvider | None = None


def register_factor_index_provider(provider: FactorIndexDataProvider) -> None:
    """由上层只读数据模块（如 research）注册标准因子与研究列表提供者，严格维持 report/ 单向依赖红线。"""
    global _FACTOR_INDEX_DATA_PROVIDER
    _FACTOR_INDEX_DATA_PROVIDER = provider

REJECT_REASON_LABELS: dict[str, str] = {
    "LIMIT_UP_BLOCKED": "一字涨停无法买入",
    "LIMIT_DOWN_BLOCKED": "跌停无法卖出",
    "SUSPENDED": "停牌不可交易",
    "INSUFFICIENT_CASH": "可用资金不足",
    "INSUFFICIENT_CASH_LOCKED_BY_SELL": "卖单被阻导致现金锁定不足",
    "T1_LOCKED": "A股 T+1 当日锁仓限卖",
    "INVALID_LOT_SIZE": "不足整手门槛（主板100股/科创200股）",
    "MAX_PRICE_EXCEEDED": "超过最高可接受限价",
    "MISSING_PRICE": "缺有效撮合价",
    "RESTATEMENT_COOLDOWN": "财报重述冷静期拦截",
    "UNKNOWN": "其他风控拦截",
}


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


def _strip_sensitive_keys(obj: Any) -> Any:
    """递归剥离个人资金绝对分/元字段，确保单因子报告零绝对资金泄漏。"""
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
    specs = (
        ("train", "Train 训练集", "rgba(37,99,235,0.06)"),
        ("valid", "Valid 验证集", "rgba(217,119,6,0.08)"),
        ("test", "Test 样本外(OOS)", "rgba(225,29,72,0.08)"),
    )
    for key, label, fill in specs:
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


def _extract_primary_study_row(study: Mapping[str, Any]) -> dict[str, Any]:
    """从一份研究字典提取单行横向对比摘要（用于参数邻域对比表）。"""
    fid = str(study.get("factor_id") or "")
    meta = study.get("factor_meta") if isinstance(study.get("factor_meta"), dict) else {}
    ic_decay = study.get("ic_decay_by_split") if isinstance(study.get("ic_decay_by_split"), dict) else {}
    te_dec = ic_decay.get("test") if isinstance(ic_decay.get("test"), dict) else {}
    te_pts = te_dec.get("points") if isinstance(te_dec.get("points"), list) else []
    pt = next((p for p in te_pts if isinstance(p, dict) and int(p.get("horizon") or 0) == 20), None)
    if pt is None and te_pts and isinstance(te_pts[-1], dict):
        pt = te_pts[-1]
    tr_dec = ic_decay.get("train") if isinstance(ic_decay.get("train"), dict) else {}
    tr_pts = tr_dec.get("points") if isinstance(tr_dec.get("points"), list) else []
    tr_pt = next(
        (p for p in tr_pts if isinstance(p, dict) and pt is not None and int(p.get("horizon") or 0) == int(pt.get("horizon") or 0)),
        tr_pts[-1] if (tr_pts and isinstance(tr_pts[-1], dict)) else None,
    )

    q5_te = (study.get("quantiles_5") or {}).get("test") if isinstance(study.get("quantiles_5"), dict) else {}
    q5_obj = None
    if isinstance(q5_te, dict) and q5_te:
        q5_obj = q5_te.get("20") or q5_te.get(20) or q5_te[sorted(q5_te.keys(), key=lambda k: int(k))[-1]]

    oos_1x = None
    oos_2x = None
    for bt in study.get("backtests") or ():
        if not isinstance(bt, dict):
            continue
        if str(bt.get("window_name") or "") == "oos":
            m = float(bt.get("slippage_mult") or 1.0)
            if abs(m - 1.0) < 1e-6 and oos_1x is None:
                oos_1x = bt
            elif abs(m - 2.0) < 1e-6 and oos_2x is None:
                oos_2x = bt

    verdict = str(study.get("verdict") or "unrated")
    return {
        "study_id": str(study.get("study_id") or ""),
        "factor_id": fid,
        "factor_name": str(meta.get("name") or fid),
        "direction": int(study.get("direction") or 1),
        "horizon": int(pt.get("horizon") or 0) if pt else None,
        "train_ic": _opt_float(tr_pt.get("rank_ic_mean")) if tr_pt else None,
        "test_ic": _opt_float(pt.get("rank_ic_mean")) if pt else None,
        "test_icir": _opt_float(pt.get("icir")) if pt else None,
        "test_t_nw": _opt_float(pt.get("rank_ic_t_stat")) if pt else None,
        "test_mono_5": _opt_float(q5_obj.get("directional_monotonicity")) if isinstance(q5_obj, dict) else None,
        "oos_1x_excess_ann": _opt_float(oos_1x.get("excess_annualized_return_pct")) if oos_1x else None,
        "oos_1x_ir": _opt_float(oos_1x.get("information_ratio")) if oos_1x else None,
        "oos_2x_excess_ann": _opt_float(oos_2x.get("excess_annualized_return_pct")) if oos_2x else None,
        "oos_1x_turnover": _opt_float(oos_1x.get("annualized_turnover_pct")) if oos_1x else None,
        "verdict": verdict,
        "verdict_label": str(study.get("verdict_label") or VERDICT_META.get(verdict, ("未定级", "", ""))[0]),
    }


@dataclass(frozen=True)
class FactorReportView:
    """单因子复盘报告统一只读视图（兼容 SingleFactorStudyResult 与 FactorEvaluationResult）。"""

    report_id: str
    source_kind: str  # study | experiment
    factor_id: str
    factor_name: str
    evaluated_col: str
    direction: int
    preprocessed: bool
    created_at: str
    generated_at: datetime
    elapsed_sec: float | None
    primary_horizon: int
    forward_entry_mode: str
    has_delisted_stocks: bool
    universe_rows: int | None
    universe_trading_days: int | None
    factor_meta: dict[str, Any]
    universe_spec: dict[str, Any]
    preprocess_spec: dict[str, Any]
    backtest_spec: dict[str, Any]
    split: dict[str, Any]
    raw_coverage_by_split: dict[str, float]
    clean_coverage_by_split: dict[str, float]
    preprocess_diagnostics: dict[str, Any]
    ic_decay_by_split: dict[str, Any]
    yearly_ic_by_horizon: dict[str, list[dict[str, Any]]]
    daily_ic_series: dict[str, list[dict[str, Any]]]
    quantiles_5: dict[str, dict[str, Any]]
    quantiles_10: dict[str, dict[str, Any]]
    quantile_nav_series: dict[str, Any]
    long_short_attribution: dict[str, Any]
    signal_turnover: dict[str, Any]
    correlations: dict[str, Any]
    backtests: tuple[dict[str, Any], ...]
    neighbor_backtests: tuple[dict[str, Any], ...]
    compare_rows: tuple[dict[str, Any], ...]
    random_baseline: dict[str, Any] | None
    n_trials: int
    multiple_testing_method: str
    adjusted_p_value: float | None
    required_abs_t_stat: float
    gate_checks: tuple[dict[str, Any], ...]
    verdict: str
    verdict_label: str
    verdict_summary: str
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    raw_appendix: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExportedFactorReport:
    """一次单因子复盘报告离线导出结果。"""

    report_id: str
    source_kind: str
    factor_id: str
    verdict: str
    verdict_label: str
    html_path: Path
    html_filename: str
    chat_summary: str
    view: FactorReportView
    leaks: tuple[str, ...] = ()
    index_html_path: Path | None = None
    index_html_filename: str | None = None


@dataclass(frozen=True)
class FactorIndexRow:
    """单因子总索引表中的单行聚合视图。"""

    factor_id: str
    factor_name: str
    version: str
    visibility: str  # private | public | archived
    source_label: str
    is_registered: bool
    unit: str
    warmup_days: int | None
    description: str
    tested: bool
    study_count: int
    latest_study_id: str | None
    latest_created_at: str
    direction: int | None
    test_rank_ic: float | None
    test_icir: float | None
    test_t_nw: float | None
    test_monotonicity_5: float | None
    oos_1x_excess_ann_pct: float | None
    oos_1x_ir: float | None
    oos_2x_excess_ann_pct: float | None
    oos_1x_turnover_pct: float | None
    verdict: str  # pass | watch | filter_only | reject | unrated | untested
    verdict_short_label: str
    verdict_label: str
    report_filename: str | None


@dataclass(frozen=True)
class FactorIndexView:
    """单因子研究总索引页只读汇总视图。"""

    generated_at: datetime
    rows: tuple[FactorIndexRow, ...]
    total_factors: int
    public_count: int
    private_count: int
    archived_count: int
    tested_count: int
    untested_count: int
    with_report_count: int
    total_studies_count: int
    verdict_counts: dict[str, int]


@dataclass(frozen=True)
class ExportedFactorIndex:
    """一次单因子总索引页离线导出结果。"""

    html_path: Path
    html_filename: str
    generated_at: datetime
    total_factors: int
    public_count: int
    private_count: int
    archived_count: int
    tested_count: int
    untested_count: int
    with_report_count: int
    total_studies_count: int
    verdict_counts: dict[str, int]
    view: FactorIndexView
    leaks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """序列化为摘要字典（供工作区与 CLI 消费）。"""
        return {
            "html_path": str(self.html_path),
            "html_filename": self.html_filename,
            "generated_at": self.generated_at.isoformat(),
            "total_factors": self.total_factors,
            "public_count": self.public_count,
            "private_count": self.private_count,
            "archived_count": self.archived_count,
            "tested_count": self.tested_count,
            "untested_count": self.untested_count,
            "with_report_count": self.with_report_count,
            "total_studies_count": self.total_studies_count,
            "verdict_counts": dict(self.verdict_counts),
        }


def build_factor_report_view_from_study(
    study_dict: Mapping[str, Any],
    *,
    compare_studies: Sequence[Mapping[str, Any]] = (),
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> FactorReportView:
    """从 `SingleFactorStudyResult.to_dict()` 组装脱敏后的 `FactorReportView`。"""
    eff_ctx = ctx or build_sanitize_context(None, include_account_amounts=False)
    clean_study = sanitize_data(_strip_sensitive_keys(dict(study_dict)), eff_ctx)
    clean_compares = [
        sanitize_data(_strip_sensitive_keys(dict(c)), eff_ctx)
        for c in compare_studies
        if isinstance(c, Mapping)
    ]

    study_id = str(clean_study.get("study_id") or "study_unknown")
    factor_id = str(clean_study.get("factor_id") or "unknown_factor")
    meta = dict(clean_study.get("factor_meta") or {})
    factor_name = str(meta.get("name") or factor_id)
    ic_decay = dict(clean_study.get("ic_decay_by_split") or {})
    te_pts = ((ic_decay.get("test") or {}).get("points") or []) if isinstance(ic_decay.get("test"), dict) else []
    horizons_found = [int(p["horizon"]) for p in te_pts if isinstance(p, dict) and p.get("horizon") is not None]
    primary_h = 20 if 20 in horizons_found else (max(horizons_found) if horizons_found else 5)

    compare_rows: list[dict[str, Any]] = []
    if clean_compares:
        compare_rows.append({**_extract_primary_study_row(clean_study), "is_primary": True})
        seen_ids = {study_id}
        for c in clean_compares:
            cid = str(c.get("study_id") or "")
            if cid and cid in seen_ids:
                continue
            if cid:
                seen_ids.add(cid)
            compare_rows.append({**_extract_primary_study_row(c), "is_primary": False})

    verdict = str(clean_study.get("verdict") or "unrated")
    verdict_label = str(
        clean_study.get("verdict_label") or VERDICT_META.get(verdict, ("未定级", "", ""))[0]
    )
    verdict_summary = str(clean_study.get("verdict_summary") or "")
    if not verdict_summary:
        verdict_summary = f"该研究档案为历史版本落盘，已完整保留统计、分组与回测指标，未附带自动规则评级。"

    limitations = list(clean_study.get("limitations") or ())
    if not limitations:
        limitations.append("该档案为早期格式，未自动生成验证边界清单；部分图表或辅助诊断如未采集已如实留空。")

    return FactorReportView(
        report_id=study_id,
        source_kind="study",
        factor_id=factor_id,
        factor_name=factor_name,
        evaluated_col=str(clean_study.get("evaluated_col") or factor_id),
        direction=int(clean_study.get("direction") or 1),
        preprocessed=bool(clean_study.get("preprocessed", True)),
        created_at=str(clean_study.get("created_at") or ""),
        generated_at=now or now_shanghai(),
        elapsed_sec=_opt_float(clean_study.get("elapsed_sec")),
        primary_horizon=primary_h,
        forward_entry_mode="next_open",
        has_delisted_stocks=bool(clean_study.get("has_delisted_stocks", False)),
        universe_rows=int(clean_study["universe_rows"]) if clean_study.get("universe_rows") is not None else None,
        universe_trading_days=(
            int(clean_study["universe_trading_days"])
            if clean_study.get("universe_trading_days") is not None
            else None
        ),
        factor_meta=meta,
        universe_spec=dict(clean_study.get("universe_spec") or {}),
        preprocess_spec=dict(clean_study.get("preprocess_spec") or {}),
        backtest_spec=dict(clean_study.get("backtest_spec") or {}),
        split=dict(clean_study.get("split") or {}),
        raw_coverage_by_split=dict(clean_study.get("raw_coverage_by_split") or {}),
        clean_coverage_by_split=dict(clean_study.get("clean_coverage_by_split") or {}),
        preprocess_diagnostics=dict(clean_study.get("preprocess_diagnostics") or {}),
        ic_decay_by_split=ic_decay,
        yearly_ic_by_horizon={
            str(k): list(v) for k, v in (clean_study.get("yearly_ic_by_horizon") or {}).items()
        },
        daily_ic_series={
            str(k): list(v) for k, v in (clean_study.get("daily_ic_series") or {}).items()
        },
        quantiles_5=dict(clean_study.get("quantiles_5") or {}),
        quantiles_10=dict(clean_study.get("quantiles_10") or {}),
        quantile_nav_series=dict(clean_study.get("quantile_nav_series") or {}),
        long_short_attribution=dict(clean_study.get("long_short_attribution") or {}),
        signal_turnover=dict(clean_study.get("signal_turnover") or {}),
        correlations=dict(clean_study.get("correlations") or {}),
        backtests=tuple(dict(b) for b in (clean_study.get("backtests") or ())),
        neighbor_backtests=tuple(dict(b) for b in (clean_study.get("neighbor_backtests") or ())),
        compare_rows=tuple(compare_rows),
        random_baseline=(
            dict(clean_study["random_baseline"])
            if isinstance(clean_study.get("random_baseline"), dict)
            else None
        ),
        n_trials=max(1, int(clean_study.get("n_trials") or 1)),
        multiple_testing_method=str(clean_study.get("multiple_testing_method") or "bonferroni"),
        adjusted_p_value=_opt_float(clean_study.get("adjusted_p_value")),
        required_abs_t_stat=float(clean_study.get("required_abs_t_stat") or 2.0),
        gate_checks=tuple(dict(c) for c in (clean_study.get("gate_checks") or ())),
        verdict=verdict,
        verdict_label=verdict_label,
        verdict_summary=verdict_summary,
        warnings=tuple(str(w) for w in (clean_study.get("warnings") or ())),
        limitations=tuple(str(x) for x in limitations),
        raw_appendix=clean_study,
    )


def build_factor_report_view_from_experiment(
    exp_dict: Mapping[str, Any],
    *,
    compare_studies: Sequence[Mapping[str, Any]] = (),
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> FactorReportView:
    """从自动挖掘档案 `FactorEvaluationResult.to_dict()` 组装脱敏后的 `FactorReportView`（缺失项如实标未采集）。"""
    eff_ctx = ctx or build_sanitize_context(None, include_account_amounts=False)
    clean_exp = sanitize_data(_strip_sensitive_keys(dict(exp_dict)), eff_ctx)

    exp_id = str(clean_exp.get("experiment_id") or "exp_unknown")
    factor_id = str(clean_exp.get("factor_id") or "unknown_factor")
    factor_name = str(clean_exp.get("name") or factor_id)
    h = int(clean_exp.get("forward_horizon") or 5)
    entry_mode = str(clean_exp.get("forward_entry_mode") or "next_open")
    direction = int(clean_exp.get("direction") or 1)
    split = dict(clean_exp.get("split") or {})

    # 适配三段 SplitMetrics 到 ic_decay_by_split / quantiles_5 / yearly_ic
    ic_decay_map: dict[str, Any] = {}
    q5_map: dict[str, dict[str, Any]] = {}
    raw_cov: dict[str, float] = {}
    yearly_rows: list[dict[str, Any]] = []
    for sp_key, field_key in (("train", "train_metrics"), ("valid", "valid_metrics"), ("test", "test_metrics")):
        sm = clean_exp.get(field_key)
        if not isinstance(sm, dict):
            continue
        raw_cov[sp_key] = float(sm.get("coverage_ratio") or 0.0)
        ic_decay_map[sp_key] = {
            "factor_col": factor_id,
            "split_name": sp_key,
            "start_date": sm.get("start_date", ""),
            "end_date": sm.get("end_date", ""),
            "entry_mode": entry_mode,
            "direction": direction,
            "horizons": [h],
            "points": [
                {
                    "horizon": h,
                    "entry_mode": entry_mode,
                    "evaluated_days": int(sm.get("evaluated_days") or 0),
                    "paired_rows": int(sm.get("paired_rows") or 0),
                    "coverage_ratio": float(sm.get("coverage_ratio") or 0.0),
                    "rank_ic_mean": _opt_float(sm.get("rank_ic_mean")),
                    "rank_ic_std": _opt_float(sm.get("rank_ic_std")),
                    "icir": _opt_float(sm.get("icir")),
                    "rank_ic_t_stat": _opt_float(sm.get("rank_ic_t_stat")),
                    "rank_ic_t_stat_iid": _opt_float(sm.get("rank_ic_t_stat_iid")),
                    "newey_west_lag": int(sm.get("newey_west_lag") or 0),
                    "rank_ic_p_value": _opt_float(sm.get("rank_ic_p_value")),
                    "rank_ic_win_rate": _opt_float(sm.get("rank_ic_win_rate")),
                    "rank_ic_positive_rate": _opt_float(sm.get("rank_ic_positive_rate")),
                    "long_short_spread_pct": _opt_float(sm.get("long_short_spread_pct")),
                    "directional_spread_pct": _opt_float(sm.get("directional_spread_pct")),
                    "monotonicity": _opt_float(sm.get("monotonicity")),
                    "directional_monotonicity": _opt_float(sm.get("directional_monotonicity")),
                }
            ],
            "peak_horizon": h,
            "half_life_horizon": None,
        }
        q_dict = sm.get("quantile_returns") if isinstance(sm.get("quantile_returns"), dict) else {}
        q_vals = [_opt_float(q_dict.get(f"Q{i}")) for i in range(1, 6)]
        if all(v is not None for v in q_vals):
            q5_map[sp_key] = {
                str(h): {
                    "split_name": sp_key,
                    "horizon": h,
                    "n_groups": 5,
                    "days": int(sm.get("evaluated_days") or 0),
                    "direction": direction,
                    "group_mean_returns_pct": [float(v) for v in q_vals if v is not None],
                    "group_excess_ew_pct": [],
                    "group_beat_ew_rates": [],
                    "monotonicity": _opt_float(sm.get("monotonicity")),
                    "directional_monotonicity": _opt_float(sm.get("directional_monotonicity")),
                    "long_short_spread_pct": _opt_float(sm.get("long_short_spread_pct")),
                    "directional_spread_pct": _opt_float(sm.get("directional_spread_pct")),
                }
            }
        for sub_k, sub_v in sorted((sm.get("subperiod_ics") or {}).items()):
            if _is_finite(sub_v):
                yearly_rows.append(
                    {
                        "year": str(sub_k),
                        "days": None,
                        "rank_ic_mean": round(float(sub_v), 4),
                        "icir": None,
                        "win_rate": None,
                        "split_tag": sp_key.upper(),
                    }
                )

    bt_list: list[dict[str, Any]] = []
    oos_bt = clean_exp.get("oos_backtest")
    has_delisted = False
    warnings: list[str] = []
    if isinstance(oos_bt, dict):
        has_delisted = bool(oos_bt.get("has_delisted_stocks", False))
        warnings.extend(str(w) for w in (oos_bt.get("coverage_warnings") or ()))
        bt_list.append(
            {
                "window_name": "oos",
                "slippage_mult": 1.0,
                "slippage_bps": 10.0,
                "start_date": str(oos_bt.get("start_date") or ""),
                "end_date": str(oos_bt.get("end_date") or ""),
                "trading_days": int((split.get("test") or {}).get("count") or 0),
                "total_return_pct": float(oos_bt.get("total_return_pct") or 0.0),
                "annualized_return_pct": float(oos_bt.get("annualized_return_pct") or 0.0),
                "max_drawdown_pct": float(oos_bt.get("max_drawdown_pct") or 0.0),
                "sharpe_ratio": _opt_float(oos_bt.get("sharpe_ratio")),
                "annualized_turnover_pct": float(oos_bt.get("annualized_turnover_pct") or 0.0),
                "bilateral_annualized_turnover_pct": float(oos_bt.get("bilateral_annualized_turnover_pct") or 0.0),
                "filled_orders_count": int(oos_bt.get("filled_orders_count") or 0),
                "rejected_orders_count": int(oos_bt.get("rejected_orders_count") or 0),
                "total_fees_ratio_pct": float(oos_bt.get("total_fees_ratio_pct") or 0.0),
                "rejected_by_reason": {},
                "benchmark_code": "全市场等权(EW)",
                "benchmark_total_return_pct": _opt_float(oos_bt.get("benchmark_return_pct")),
                "benchmark_annualized_return_pct": None,
                "excess_total_return_pct": _opt_float(oos_bt.get("excess_return_pct")),
                "excess_annualized_return_pct": None,
                "information_ratio": None,
                "tracking_error_pct": None,
                "excess_max_drawdown_pct": None,
                "excess_win_rate_pct": None,
                "mean_max_industry_count": None,
                "max_industry_count": None,
                "mean_top1_industry_pct": None,
                "yearly_breakdown": [],
                "nav_curve": [],
                "top_n": int(oos_bt.get("top_k") or 10),
                "buffer_size": None,
            }
        )

    passed = bool(clean_exp.get("passed", False))
    status = str(clean_exp.get("status") or ("passed" if passed else "rejected"))
    verdict = "pass" if passed else ("reject" if status in ("rejected", "error") else "watch")
    verdict_label = VERDICT_META[verdict][0]
    verdict_summary = str(clean_exp.get("summary") or "")
    if clean_exp.get("error_message"):
        warnings.append(f"运行错误：{clean_exp['error_message']}")

    corrs = dict(clean_exp.get("existing_factor_corrs") or {})
    corr_summary = {
        "in_sample_scope": f"{(split.get('train') or {}).get('start_date', '')}..{(split.get('valid') or {}).get('end_date', '')}",
        "anchor_factors": list(corrs.keys()),
        "anchor_corrs": corrs,
        "max_abs_corr_with_anchors": _opt_float(clean_exp.get("max_abs_corr_with_existing")),
        "most_correlated_anchor": clean_exp.get("most_correlated_factor"),
        "style_corrs": {},
        "max_abs_corr_with_styles": None,
        "most_correlated_style": None,
        "orthogonalize_incremental": None,
    }

    gate_checks = tuple(
        {
            "name": str(c.get("name") or ""),
            "passed": bool(c.get("passed", False)),
            "required": True,
            "actual": c.get("actual"),
            "threshold": c.get("threshold"),
            "reason": str(c.get("reason") or ""),
        }
        for c in (clean_exp.get("gate_checks") or ())
        if isinstance(c, dict)
    )

    limitations = (
        "该档案来自自动因子挖掘流水线（FactorEvaluationResult），未执行标准初池三项硬排雷与申万行业+市值中性化。",
        "自动挖掘记录未采集多持有期 IC 衰减、十分组单调性、日频累计 IC/净值曲线、2x 双倍滑点压测与中证1000全收益(H00852.CSI)对照；如需完整七步复盘请运行 factor-study。",
        str(clean_exp.get("disclaimer") or "隔离研究结果严禁未经人工审阅自动写入现役因子或策略库。"),
    )

    compare_rows = tuple(
        {**_extract_primary_study_row(sanitize_data(_strip_sensitive_keys(dict(c)), eff_ctx)), "is_primary": False}
        for c in compare_studies
        if isinstance(c, Mapping)
    )

    return FactorReportView(
        report_id=exp_id,
        source_kind="experiment",
        factor_id=factor_id,
        factor_name=factor_name,
        evaluated_col=factor_id,
        direction=direction,
        preprocessed=False,
        created_at=str(clean_exp.get("evaluated_at") or ""),
        generated_at=now or now_shanghai(),
        elapsed_sec=None,
        primary_horizon=h,
        forward_entry_mode=entry_mode,
        has_delisted_stocks=has_delisted,
        universe_rows=None,
        universe_trading_days=int(split.get("total_trading_days") or 0) or None,
        factor_meta={
            "id": factor_id,
            "name": factor_name,
            "description": str(clean_exp.get("hypothesis") or ""),
            "formula_desc": str(clean_exp.get("formula_desc") or ""),
            "visibility": "research_draft",
        },
        universe_spec={},
        preprocess_spec={},
        backtest_spec={},
        split=split,
        raw_coverage_by_split=raw_cov,
        clean_coverage_by_split=raw_cov,
        preprocess_diagnostics={},
        ic_decay_by_split=ic_decay_map,
        yearly_ic_by_horizon={str(h): yearly_rows} if yearly_rows else {},
        daily_ic_series={},
        quantiles_5=q5_map,
        quantiles_10={},
        quantile_nav_series={},
        long_short_attribution={},
        signal_turnover={},
        correlations=corr_summary,
        backtests=tuple(bt_list),
        neighbor_backtests=(),
        compare_rows=compare_rows,
        random_baseline=None,
        n_trials=max(1, int(clean_exp.get("n_trials") or 1)),
        multiple_testing_method=str(clean_exp.get("multiple_testing_method") or "bonferroni"),
        adjusted_p_value=_opt_float(clean_exp.get("adjusted_p_value")),
        required_abs_t_stat=float(clean_exp.get("required_abs_t_stat") or 2.0),
        gate_checks=gate_checks,
        verdict=verdict,
        verdict_label=verdict_label,
        verdict_summary=verdict_summary,
        warnings=tuple(dict.fromkeys(w for w in warnings if w)),
        limitations=limitations,
        raw_appendix=clean_exp,
    )


def _pick_split_pt(view: FactorReportView, sp_key: str) -> dict[str, Any] | None:
    dec = view.ic_decay_by_split.get(sp_key)
    if not isinstance(dec, dict):
        return None
    pts = dec.get("points") or []
    for p in pts:
        if isinstance(p, dict) and int(p.get("horizon") or 0) == view.primary_horizon:
            return p
    return pts[-1] if (pts and isinstance(pts[-1], dict)) else None


def _pick_bt(view: FactorReportView, window_name: str, slippage_mult: float) -> dict[str, Any] | None:
    for bt in view.backtests:
        if str(bt.get("window_name") or "") == window_name and abs(float(bt.get("slippage_mult") or 1.0) - slippage_mult) < 1e-6:
            return bt
    return None


def _render_sec1_definition_and_pit(view: FactorReportView) -> str:
    meta = view.factor_meta
    u = view.universe_spec
    sp = view.split
    dir_txt = "正向做多（因子值越高越看多）" if view.direction >= 0 else "负向做多（因子值越低越看多）"
    source_txt = "单因子七步正规研究（factor_lab）" if view.source_kind == "study" else "自动挖掘实验档案（miner）"

    parts: list[str] = [
        '<dl class="facts">'
        f'<div><dt>因子代码 / 评估列</dt><dd><code>{_esc(view.factor_id)}</code> → <code>{_esc(view.evaluated_col)}</code></dd></div>'
        f'<div><dt>因子名称 / 版本</dt><dd>{_esc(view.factor_name)} {("v" + _esc(meta["version"])) if meta.get("version") else ""}</dd></div>'
        f'<div><dt>数据来源流程</dt><dd>{_esc(source_txt)}</dd></div>'
        f'<div><dt>Train 盲定方向</dt><dd><b>{view.direction:+d}</b> · {_esc(dir_txt)}</dd></div>'
        f'<div><dt>前向收益口径</dt><dd><code>{_esc(view.forward_entry_mode)}</code>（杜绝当日收盘成交未来函数）</dd></div>'
        f'<div><dt>代码指纹 / 单位 / 预热</dt><dd>{_esc(meta.get("sha256") or "—")} · {_esc(meta.get("unit") or "—")} · {_esc(str(meta.get("warmup_days")) + "日" if meta.get("warmup_days") is not None else "—")}</dd></div>'
        '</dl>'
    ]
    desc = str(meta.get("description") or "").strip()
    formula = str(meta.get("formula_desc") or "").strip()
    if desc or formula:
        parts.append('<div class="cond"><div class="t">经济假设与定义说明</div>')
        if desc:
            parts.append(f'<p>{_esc(desc)}</p>')
        if formula:
            parts.append(f'<p class="small">公式：<code>{_esc(formula)}</code></p>')
        parts.append('</div>')

    if meta.get("required_datasets"):
        ds_str = "、".join(str(d) for d in meta["required_datasets"])
        parts.append(f'<p class="note"><strong>依赖数据集与 PIT 口径</strong>：{_esc(ds_str)}（财报严格按公告日次交易日起可见，质押周报按截止日+4自然日滞后生效）。</p>')

    parts.append('<h3>1.1 样本初池与防幸存者偏差口径</h3>')
    if u:
        boards = "/".join(str(b) for b in (u.get("boards") or ()))
        amt_floor = f"且 ≥ {float(u['min_amount_mean_20d']) / 1e4:.0f} 万元" if u.get("min_amount_mean_20d") else ""
        mv_lo = f"≥ {float(u['min_float_mv']) / 1e8:g} 亿元" if u.get("min_float_mv") else "不限"
        mv_hi = f"≤ P{int(round(float(u['max_float_mv_quantile']) * 100))}" if u.get("max_float_mv_quantile") else "不限"
        avg_n = view.preprocess_diagnostics.get("avg_daily_universe_size")
        parts.append(
            '<dl class="facts">'
            f'<div><dt>板块范围</dt><dd>{_esc(boards or "全A")}（{"剔除北交所" if u.get("exclude_bj") else "含北交所"}）</dd></div>'
            f'<div><dt>合规与次新过滤</dt><dd>{"严格 PIT 剔除 ST/退市整理" if u.get("exclude_st") else "未剔ST"} · 上市 ≥ {int(u.get("min_listed_days") or 0)} 自然日</dd></div>'
            f'<div><dt>流动性门槛</dt><dd>{int(u.get("liquidity_window_days") or 20)}日均额剔除后 {int(round(float(u.get("liquidity_bottom_quantile") or 0)*100))}% {_esc(amt_floor)}</dd></div>'
            f'<div><dt>流通市值范围</dt><dd>{_esc(mv_lo)} 且 {_esc(mv_hi)}</dd></div>'
            f'<div><dt>三项 PIT 硬排雷</dt><dd>重述冷却 {int(u.get("restatement_cooldown_days") or 0)}d · 质押 ≥ {u.get("max_pledge_ratio_pct")}% · 90d解禁 ≥ {u.get("max_unlock_ratio_90d_pct")}%</dd></div>'
            f'<div><dt>退市股与初池规模</dt><dd>{"已含退市股（无幸存者偏差）" if view.has_delisted_stocks else "未检测到退市股"} · 日均 {_esc(str(avg_n) if avg_n is not None else "—")} 只 / 共 {_esc(f"{view.universe_rows:,}" if view.universe_rows is not None else "—")} 行</dd></div>'
            '</dl>'
        )
    else:
        parts.append('<div class="empty">该实验档案未记录标准初池参数（来自自动挖掘流程）。</div>')

    parts.append('<h3>1.2 严格时序三段切分与隔离带（防标签跨界泄漏）</h3>')
    if sp:
        emb_days = int(sp.get("embargo_days") or 0)
        emb_tv = sp.get("train_valid_embargo") or []
        emb_vt = sp.get("valid_test_embargo") or []
        rows_html: list[str] = []
        for lbl, key, role in (
            ("Train（训练集）", "train", "唯一允许用于盲定因子方向的样本区"),
            ("Train→Valid 隔离带", "_emb_tv", f"强制隔离 {len(emb_tv)} 个交易日，阻断前向收益跨界泄漏"),
            ("Valid（验证集）", "valid", "样本内稳定性复核与过拟合初筛（不用于定方向）"),
            ("Valid→Test 隔离带", "_emb_vt", f"强制隔离 {len(emb_vt)} 个交易日，阻断验证与测试边界泄漏"),
            ("Test（样本外 OOS）", "test", "最终定性验收区（严禁偷看后回头调参）"),
        ):
            if key == "_emb_tv":
                s_d = emb_tv[0] if emb_tv else "—"
                e_d = emb_tv[-1] if emb_tv else "—"
                cnt = len(emb_tv)
            elif key == "_emb_vt":
                s_d = emb_vt[0] if emb_vt else "—"
                e_d = emb_vt[-1] if emb_vt else "—"
                cnt = len(emb_vt)
            else:
                w = sp.get(key) or {}
                s_d = str(w.get("start_date") or "—")
                e_d = str(w.get("end_date") or "—")
                cnt = int(w.get("count") or 0)
            rows_html.append(
                f'<tr><td><b>{_esc(lbl)}</b></td><td class="num">{_esc(s_d)}</td>'
                f'<td class="num">{_esc(e_d)}</td><td class="num">{cnt}</td><td>{_esc(role)}</td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>切分区间</th><th class="num">起始日</th>'
            '<th class="num">结束日</th><th class="num">交易日数</th><th>防泄漏职责</th></tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table></div>'
            f'<p class="small muted">前向最大持有期 = {int(sp.get("forward_horizon") or view.primary_horizon)} 日，隔离带 embargo_days = {emb_days} 日（强制 embargo_days ≥ H）。</p>'
        )
    else:
        parts.append('<div class="empty">未记录时序切分结构。</div>')
    return "".join(parts)


def _render_sec2_quality_and_preprocess(view: FactorReportView) -> str:
    pd = view.preprocess_diagnostics
    ps = view.preprocess_spec
    parts: list[str] = [
        '<p class="lead">严格执行缺数留空（绝不静默填零）与逐日独立截面清洗，拆穿伪装成选股 Alpha 的行业/市值风格暴露。</p>'
    ]

    # 覆盖率卡片
    cov_cards: list[str] = []
    for lbl, key in (("Train", "train"), ("Valid", "valid"), ("Test(OOS)", "test")):
        r_c = view.raw_coverage_by_split.get(key)
        c_c = view.clean_coverage_by_split.get(key)
        cov_cards.append(
            f'<div class="env"><div class="v">{_esc(_fmt_ratio_pct(r_c))} → {_esc(_fmt_ratio_pct(c_c))}</div>'
            f'<div class="k">{lbl} 有效覆盖率（原始 → 预处理后）</div></div>'
        )
    if pd.get("mean_r2_industry_size") is not None:
        cov_cards.append(
            f'<div class="env gold"><div class="v">{_esc(_fmt_ratio_pct(pd["mean_r2_industry_size"]))}</div>'
            f'<div class="k">行业+市值 OLS 平均解释方差 R²（中性化剥离比例）</div></div>'
        )
    if pd.get("raw_size_rank_corr") is not None:
        cov_cards.append(
            f'<div class="env"><div class="v">{_esc(_fmt_num(pd["raw_size_rank_corr"], 3, signed=True))}</div>'
            f'<div class="k">原始因子与 ln(总市值) 样本内秩相关</div></div>'
        )
    if pd.get("mad_clipped_ratio") is not None:
        z_days = int(pd.get("mad_zero_fallback_days") or 0)
        t_days = int(pd.get("mad_total_days") or 0)
        cov_cards.append(
            f'<div class="env"><div class="v">{_esc(_fmt_ratio_pct(pd["mad_clipped_ratio"], 2))}</div>'
            f'<div class="k">3×MAD 缩尾截断样本占比（MAD=0 回退 {z_days}/{t_days} 日）</div></div>'
        )
    parts.append(f'<div class="env-grid">{"".join(cov_cards)}</div>')

    if view.preprocessed and ps:
        parts.append(
            '<p class="notice-bar"><strong>截面预处理口径</strong>：每一交易日横截面独立执行 '
            f'① {ps.get("winsorize_mad_n", 3.0)}×MAD（比例系数 {ps.get("mad_scale", 1.4826)}）缩尾截断 → '
            f'② {"申万一级行业" if ps.get("neutralize_industry") else "不限行业"} + '
            f'{"ln(总市值)" if ps.get("neutralize_size") else "不限市值"} FWL 精确 OLS 取残差 → '
            '③ 样本标准差（ddof=1）Z-Score 标准化。</p>'
        )
    else:
        parts.append('<div class="note">本次评估基于原始未中性化截面（未执行行业/市值 OLS 中性化），需警惕风格 Beta 混入。</div>')

    # Raw vs Clean IC 对照表
    rvc = pd.get("raw_vs_clean_ic")
    if isinstance(rvc, dict) and rvc:
        parts.append('<h3>2.1 中性化前后预测力对照（Raw 原始截面 vs Clean 纯净残差）</h3>')
        rows: list[str] = []
        for lbl, key in (("Train", "train"), ("Valid", "valid"), ("Test(OOS)", "test")):
            rv = rvc.get(key) or {}
            cln_pt = _pick_split_pt(view, key)
            r_ic = _opt_float(rv.get("raw_rank_ic"))
            c_ic = _opt_float(cln_pt.get("rank_ic_mean")) if cln_pt else None
            diff_ic = (abs(c_ic) - abs(r_ic)) if (r_ic is not None and c_ic is not None) else None
            rows.append(
                f'<tr><td><b>{lbl}</b></td>'
                f'<td class="num">{_esc(_fmt_num(r_ic, 4, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_num(rv.get("raw_icir"), 3, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_num(rv.get("raw_t_nw"), 2, signed=True))}</td>'
                f'<td class="num"><b>{_esc(_fmt_num(c_ic, 4, signed=True))}</b></td>'
                f'<td class="num">{_esc(_fmt_num(cln_pt.get("icir") if cln_pt else None, 3, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_num(cln_pt.get("rank_ic_t_stat") if cln_pt else None, 2, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_num(diff_ic, 4, signed=True))}</td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>分段</th><th class="num">Raw RankIC</th>'
            '<th class="num">Raw ICIR</th><th class="num">Raw t_nw</th><th class="num">Clean RankIC</th>'
            '<th class="num">Clean ICIR</th><th class="num">Clean t_nw</th><th class="num">|IC|净变化</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )

    # 分年覆盖率
    yr_cov = pd.get("yearly_coverage")
    if isinstance(yr_cov, list) and yr_cov:
        parts.append('<h3>2.2 分年度有效覆盖率核查</h3>')
        yrows = "".join(
            f'<tr><td class="num"><b>{_esc(r["year"])}</b></td>'
            f'<td class="num">{int(r.get("rows") or 0):,}</td>'
            f'<td class="num">{_esc(_fmt_ratio_pct(r.get("raw_coverage")))}</td>'
            f'<td class="num">{_esc(_fmt_ratio_pct(r.get("clean_coverage")))}</td></tr>'
            for r in yr_cov
        )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th class="num">年份</th><th class="num">初池样本行</th>'
            '<th class="num">原始有效覆盖率</th><th class="num">清洗后有效覆盖率</th></tr></thead>'
            f'<tbody>{yrows}</tbody></table></div>'
        )
    return "".join(parts)


def _render_sec3_ic_and_decay(view: FactorReportView) -> str:
    parts: list[str] = [
        f'<p class="lead">全部前向收益均在各切分内部独立计算（<code>{_esc(view.forward_entry_mode)}</code> 口径），'
        '多日持有期（H &gt; 1）自动应用 lag = H - 1 的 Newey-West HAC 标准误校正自相关虚高。</p>'
    ]

    # 多重检验试错卡
    adj_p_s = f"{view.adjusted_p_value:.4g}" if view.adjusted_p_value is not None else "—"
    te_pt = _pick_split_pt(view, "test")
    t_nw_s = _fmt_num(te_pt.get("rank_ic_t_stat") if te_pt else None, 2, signed=True)
    t_iid_s = _fmt_num(te_pt.get("rank_ic_t_stat_iid") if te_pt else None, 2, signed=True)
    parts.append(
        '<div class="env-grid">'
        f'<div class="env"><div class="v">{view.n_trials}</div><div class="k">累计研究试错次数（n_trials，防数据窥探记账）</div></div>'
        f'<div class="env gold"><div class="v">{_esc(t_nw_s)} <small>/ 要求 ≥ {view.required_abs_t_stat:.2f}</small></div><div class="k">Test H{view.primary_horizon} Newey-West t_nw（未校正 t_iid={_esc(t_iid_s)}）</div></div>'
        f'<div class="env"><div class="v">{_esc(adj_p_s)}</div><div class="k">{_esc(view.multiple_testing_method)} 多重检验校正 p_adj（α=0.05）</div></div>'
        f'<div class="env"><div class="v">H{_esc(str((view.ic_decay_by_split.get("test") or {}).get("peak_horizon") or view.primary_horizon))}</div><div class="k">Test 峰值持有期（半衰期：{_esc("H" + str((view.ic_decay_by_split.get("test") or {}).get("half_life_horizon")) if (view.ic_decay_by_split.get("test") or {}).get("half_life_horizon") else "未衰减过半")}）</div></div>'
        '</div>'
    )

    # 三段 × 多持有期衰减表
    rows: list[str] = []
    horizons_all: list[int] = []
    decay_by_sp: dict[str, dict[int, float | None]] = {}
    for sp_lbl, sp_key in (("Train", "train"), ("Valid", "valid"), ("Test(OOS)", "test")):
        dec = view.ic_decay_by_split.get(sp_key)
        if not isinstance(dec, dict):
            continue
        decay_by_sp[sp_lbl] = {}
        for pt in dec.get("points") or []:
            if not isinstance(pt, dict):
                continue
            h = int(pt.get("horizon") or 0)
            if h not in horizons_all:
                horizons_all.append(h)
            ic_m = _opt_float(pt.get("rank_ic_mean"))
            decay_by_sp[sp_lbl][h] = (ic_m * view.direction) if ic_m is not None else None
            rows.append(
                f'<tr><td><b>{sp_lbl}</b></td><td class="num">H{h:02d}</td>'
                f'<td class="num">{int(pt.get("evaluated_days") or 0)}</td>'
                f'<td class="num"><b>{_esc(_fmt_num(ic_m, 4, signed=True))}</b></td>'
                f'<td class="num">{_esc(_fmt_num(pt.get("rank_ic_std"), 4))}</td>'
                f'<td class="num">{_esc(_fmt_num(pt.get("icir"), 3, signed=True))}</td>'
                f'<td class="num"><b>{_esc(_fmt_num(pt.get("rank_ic_t_stat"), 2, signed=True))}</b></td>'
                f'<td class="num muted">{_esc(_fmt_num(pt.get("rank_ic_t_stat_iid"), 2, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_ratio_pct(pt.get("rank_ic_win_rate")))}</td></tr>'
            )
    if rows:
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>分段</th><th class="num">持有期</th>'
            '<th class="num">有效日</th><th class="num">RankIC 均值</th><th class="num">IC 标准差</th>'
            '<th class="num">ICIR</th><th class="num">Newey-West t_nw</th><th class="num">未校正 t_iid</th>'
            '<th class="num">同向胜率</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">暂无 IC 评估指标记录。</div>')

    # 图 1：累计同向 RankIC 曲线（+ 60日滚动 IC 独立小图）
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
                        "label": f"同向累计 RankIC（H{h_key}, 方向{view.direction:+d}）",
                        "points": cum_pts,
                        "color": "#e11d48",
                        "fill_rgba": "rgba(225,29,72,0.08)",
                        "stroke_width": 2.3,
                    }
                ],
                title=f"图 1A：全周期同向累计 RankIC 曲线（H{h_key}，标出 Train/Valid/Test 边界）",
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
                            "label": f"60 日滚动同向 RankIC（H{h_key}）",
                            "points": roll_pts,
                            "color": "#2563eb",
                            "fill_rgba": "rgba(37,99,235,0.08)",
                            "stroke_width": 1.9,
                        }
                    ],
                    height=220,
                    title=f"图 1B：60 日滚动同向 RankIC 稳定性（检验近期是否衰减或反转）",
                    y_format="{:+.3f}",
                    ref_line=0.0,
                    ref_label="零轴",
                    regions=regions,
                )
            )
    else:
        parts.append('<div class="empty">该档案未留存每日 RankIC 时序（如历史挖掘记录或早期档案），无法绘制累计 IC 曲线。</div>')

    # 图 2：多持有期同向 IC 衰减分组柱图
    horizons_all.sort()
    if len(horizons_all) >= 2:
        cats = [f"H{h:02d}d" for h in horizons_all]
        ser = [
            {
                "label": sp_lbl,
                "values": [decay_by_sp.get(sp_lbl, {}).get(h) for h in horizons_all],
                "color": col,
            }
            for sp_lbl, col in (("Train", "#2563eb"), ("Valid", "#d97706"), ("Test(OOS)", "#e11d48"))
            if sp_lbl in decay_by_sp
        ]
        parts.append(
            render_bar_chart_svg(
                cats,
                ser,
                title=f"图 2：多持有期同向 RankIC 衰减剖面（方向 {view.direction:+d}，越高越强）",
                y_format="{:+.3f}",
            )
        )
    return "".join(parts)


def _render_sec4_yearly_ic(view: FactorReportView) -> str:
    h_key = str(view.primary_horizon)
    yr_rows = view.yearly_ic_by_horizon.get(h_key) or (
        next(iter(view.yearly_ic_by_horizon.values())) if view.yearly_ic_by_horizon else []
    )
    if not yr_rows:
        return '<div class="empty">该档案未采集分年度 RankIC 拆解记录。</div>'

    tr_end_yr = str((view.split.get("train") or {}).get("end_date") or "")[:4]
    va_end_yr = str((view.split.get("valid") or {}).get("end_date") or "")[:4]

    def _infer_split_tag(row: Mapping[str, Any]) -> str:
        if row.get("split_tag"):
            return str(row["split_tag"])
        yr = str(row.get("year") or "")[:4]
        if tr_end_yr and yr <= tr_end_yr:
            return "Train"
        if va_end_yr and yr <= va_end_yr:
            return "Valid"
        return "Test(OOS)"

    consistent_cnt = sum(1 for r in yr_rows if (_opt_float(r.get("rank_ic_mean")) or 0.0) * view.direction > 0)
    cons_rate = consistent_cnt / float(len(yr_rows))

    parts: list[str] = [
        f'<p class="lead">按自然年逐年拆解 H{h_key} RankIC 与 ICIR：全期 {len(yr_rows)} 个子期中，'
        f'与 Train 方向（{view.direction:+d}）一致的有 <b>{consistent_cnt}</b> 期（一致率 <b>{cons_rate:.1%}</b>）。</p>'
    ]

    cats = [str(r["year"]) for r in yr_rows]
    dir_vals = [
        (float(r["rank_ic_mean"]) * view.direction) if _is_finite(r.get("rank_ic_mean")) else None
        for r in yr_rows
    ]
    parts.append(
        render_bar_chart_svg(
            cats,
            [
                {
                    "label": f"分年同向 RankIC（H{h_key}）",
                    "values": dir_vals,
                    "pos_color": "#e11d48",
                    "neg_color": "#16a34a",
                }
            ],
            title=f"图 3：分年度同向 RankIC 稳定性（红=同向有效，绿=当年反转）",
            y_format="{:+.3f}",
        )
    )

    tbl_rows: list[str] = []
    for r in yr_rows:
        ic_v = _opt_float(r.get("rank_ic_mean"))
        same = ic_v is not None and (ic_v * view.direction > 0)
        badge = '<span class="badge b-pass">同向</span>' if same else '<span class="badge b-no">反转/零</span>'
        tbl_rows.append(
            f'<tr><td class="num"><b>{_esc(r["year"])}</b></td>'
            f'<td>{_esc(_infer_split_tag(r))}</td>'
            f'<td class="num">{_esc(str(r["days"]) if r.get("days") is not None else "—")}</td>'
            f'<td class="num"><b>{_esc(_fmt_num(ic_v, 4, signed=True))}</b></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("icir"), 3, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_ratio_pct(r.get("win_rate")))}</td>'
            f'<td>{badge}</td></tr>'
        )
    parts.append(
        '<div class="table-wrap"><table><thead><tr><th class="num">年份/子期</th><th>所属分段</th>'
        '<th class="num">有效交易日</th><th class="num">RankIC 均值</th><th class="num">ICIR</th>'
        '<th class="num">同向胜率</th><th>方向一致性</th></tr></thead>'
        f'<tbody>{"".join(tbl_rows)}</tbody></table></div>'
    )
    return "".join(parts)


def _render_sec5_quantiles_and_nav(view: FactorReportView) -> str:
    parts: list[str] = [
        f'<p class="lead">按纯净因子值升序切分为 Q1/D01（低值）→ Q5/D10（高值），结合 Train 方向（{view.direction:+d}）'
        '检验单调阶梯与纯多头顶组锐度，杜绝只靠做空暴跌撑起 IC 的假多头陷阱。</p>'
    ]

    # 多空归因卡
    te_attr = (view.long_short_attribution.get("test") or {}).get("q5") if isinstance(view.long_short_attribution, dict) else None
    te_attr10 = (view.long_short_attribution.get("test") or {}).get("q10") if isinstance(view.long_short_attribution, dict) else None
    if isinstance(te_attr, dict):
        l_ex = _opt_float(te_attr.get("long_excess_ew_pct"))
        s_ex = _opt_float(te_attr.get("short_excess_ew_pct"))
        l_share = _opt_float(te_attr.get("long_contribution_share"))
        cards = [
            f'<div class="env gold"><div class="v">{_fmt_pct_span(l_ex, 3)}</div>'
            f'<div class="k">Test 做多顶组（{_esc(te_attr.get("long_group"))}）期均超初池等权（胜率 {_esc(_fmt_ratio_pct(te_attr.get("long_beat_ew_rate")))}）</div></div>',
            f'<div class="env"><div class="v">{_fmt_pct_span(s_ex, 3)}</div>'
            f'<div class="k">Test 做空底组（{_esc(te_attr.get("short_group"))}）期均相对初池等权</div></div>',
            f'<div class="env"><div class="v">{_esc(_fmt_ratio_pct(l_share, 0))}</div>'
            f'<div class="k">多头端贡献占比（&lt;30% 则警惕空头驱动型排雷因子）</div></div>',
        ]
        if isinstance(te_attr10, dict):
            cards.append(
                f'<div class="env"><div class="v">{_fmt_pct_span(te_attr10.get("long_excess_ew_pct"), 3)}</div>'
                f'<div class="k">Test 十分组顶组（{_esc(te_attr10.get("long_group"))}）期均超初池（胜率 {_esc(_fmt_ratio_pct(te_attr10.get("long_beat_ew_rate")))}）</div></div>'
            )
        parts.append(f'<div class="env-grid">{"".join(cards)}</div>')

    # 五分组明细表
    q5_rows: list[str] = []
    for sp_lbl, sp_key in (("Train", "train"), ("Valid", "valid"), ("Test(OOS)", "test")):
        hm = view.quantiles_5.get(sp_key)
        if not isinstance(hm, dict):
            continue
        for h_str in sorted(hm.keys(), key=lambda x: int(x)):
            q = hm[h_str]
            if not isinstance(q, dict):
                continue
            means = q.get("group_mean_returns_pct") or []
            if len(means) < 5:
                continue
            q5_rows.append(
                f'<tr><td><b>{sp_lbl}</b></td><td class="num">H{int(h_str):02d}</td>'
                + "".join(f'<td class="num">{_fmt_pct_span(means[i], 3)}</td>' for i in range(5))
                + f'<td class="num"><b>{_fmt_pct_span(q.get("directional_spread_pct"), 3)}</b></td>'
                + f'<td class="num"><b>{_esc(_fmt_num(q.get("directional_monotonicity"), 3, signed=True))}</b></td></tr>'
            )
    if q5_rows:
        parts.append(
            '<h3>5.1 五分组期均收益与单调性明细</h3>'
            '<div class="table-wrap"><table><thead><tr><th>分段</th><th class="num">持有期</th>'
            '<th class="num">Q1(最低)</th><th class="num">Q2</th><th class="num">Q3</th>'
            '<th class="num">Q4</th><th class="num">Q5(最高)</th><th class="num">同向多空差</th>'
            '<th class="num">同向单调性</th></tr></thead>'
            f'<tbody>{"".join(q5_rows)}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">暂无五分组评估数据。</div>')

    # 图 4：五分组日频 H=1 next_open 无摩擦累计净值曲线
    qnav = view.quantile_nav_series
    qnav_pts = qnav.get("points") if isinstance(qnav, dict) else None
    if isinstance(qnav_pts, list) and len(qnav_pts) >= 2:
        regions = _split_regions_from_dict(view.split)
        long_g = str(qnav.get("long_group") or ("Q5" if view.direction >= 0 else "Q1"))
        short_g = str(qnav.get("short_group") or ("Q1" if view.direction >= 0 else "Q5"))
        q_colors = {"Q1": "#16a34a", "Q2": "#0d9488", "Q3": "#94a3b8", "Q4": "#2563eb", "Q5": "#e11d48"}
        if view.direction < 0:
            q_colors = {"Q1": "#e11d48", "Q2": "#2563eb", "Q3": "#94a3b8", "Q4": "#0d9488", "Q5": "#16a34a"}
        series: list[dict[str, Any]] = []
        for gi in range(1, 6):
            gk = f"Q{gi}"
            tag = "（做多顶组）" if gk == long_g else ("（做空底组）" if gk == short_g else "")
            series.append(
                {
                    "label": f"{gk}{tag}",
                    "color": q_colors[gk],
                    "stroke_width": 2.4 if gk in (long_g, short_g) else 1.5,
                    "points": [(str(p["d"]), float(p[gk])) for p in qnav_pts if _is_finite(p.get(gk))],
                }
            )
        series.append(
            {
                "label": "初池等权(EW)",
                "color": "#475569",
                "dashed": True,
                "stroke_width": 1.7,
                "points": [(str(p["d"]), float(p["ew"])) for p in qnav_pts if _is_finite(p.get("ew"))],
            }
        )
        parts.append(
            render_line_chart_svg(
                series,
                height=310,
                title="图 4：五分组（Q1–Q5）与初池等权无摩擦累计净值曲线（H=1 日频 next_open 复利）",
                y_format="{:.2f}",
                ref_line=1.0,
                ref_label="初始净值 1.00",
                regions=regions,
            )
        )
        if qnav.get("note"):
            parts.append(f'<p class="small muted">口径说明：{_esc(qnav["note"])}（无摩擦理论净值，扣费实盘撮合见第 6 章）。</p>')
    else:
        parts.append('<div class="empty">该档案未采集日频分组净值时序，无法绘制分组净值曲线。</div>')

    # 图 5：Test(OOS) 十分组相对初池等权超额阶梯柱图
    q10_te = view.quantiles_10.get("test") if isinstance(view.quantiles_10, dict) else None
    if isinstance(q10_te, dict) and q10_te:
        h_sel = str(view.primary_horizon) if str(view.primary_horizon) in q10_te else sorted(q10_te.keys(), key=lambda x: int(x))[-1]
        q10 = q10_te[h_sel]
        exs = q10.get("group_excess_ew_pct") if isinstance(q10, dict) else None
        if isinstance(exs, list) and len(exs) == 10:
            parts.append(
                render_bar_chart_svg(
                    [f"D{i:02d}" for i in range(1, 11)],
                    [
                        {
                            "label": f"Test H{h_sel} 超初池等权 (%)",
                            "values": [float(v) for v in exs],
                            "pos_color": "#e11d48",
                            "neg_color": "#16a34a",
                        }
                    ],
                    title=f"图 5：样本外（Test）十分组 D01→D10 相对初池等权期均超额（H{h_sel}d，单调性 {_fmt_num(q10.get('directional_monotonicity'), 3, signed=True)}）",
                    y_format="{:+.2f}%",
                )
            )
    return "".join(parts)


def _render_sec6_backtest_and_turnover(view: FactorReportView) -> str:
    parts: list[str] = [
        '<p class="lead">真实撮合终极验真：严格计入印花税、佣金、1x/2x 双边滑点、A股 T+1、主板 100 股/科创板 200 股整手、'
        '涨跌停拒单与跨日顺延卖出，并对标含分红再投资的中证 1000 全收益基准（H00852.CSI）。</p>'
    ]

    # 信号自相关与纯信号换手卡
    st = view.signal_turnover
    if isinstance(st, dict) and st:
        ac = st.get("rank_autocorr") or {}
        parts.append(
            '<div class="env-grid">'
            f'<div class="env"><div class="v">{_esc(_fmt_num(ac.get("lag_1"), 3))}</div><div class="k">纯信号截面秩自相关 Lag-1（越接近 1 信号越稳定）</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_num(ac.get("lag_5"), 3))}</div><div class="k">纯信号截面秩自相关 Lag-5</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_num(ac.get("lag_20"), 3))}</div><div class="k">纯信号截面秩自相关 Lag-20</div></div>'
            f'<div class="env"><div class="v">{_esc(_fmt_num(st.get("mean_top_n_daily_turnover_pct"), 1, suffix="%"))}</div><div class="k">无 Buffer 每日 Top-{int(st.get("top_n_ref") or 50)} 纯信号单边替换率</div></div>'
            '</div>'
        )

    if not view.backtests:
        parts.append('<div class="empty">本次运行未包含扣费组合回测结果（run_backtest=False 或档案缺失）。</div>')
        return "".join(parts)

    # 汇总表
    bt_rows: list[str] = []
    for bt in view.backtests:
        win_lbl = {"is": "IS 样本内", "oos": "OOS 样本外", "full": "Full 全周期"}.get(str(bt.get("window_name") or ""), str(bt.get("window_name") or ""))
        ex_dd = (
            f'{float(bt["excess_max_drawdown_pct"]):.2f}%<div class="sub-note">{_esc(bt.get("excess_max_drawdown_start") or "")}..{_esc(bt.get("excess_max_drawdown_end") or "")}</div>'
            if _is_finite(bt.get("excess_max_drawdown_pct"))
            else "—"
        )
        ind_str = (
            f'{bt.get("mean_max_industry_count")} 只（峰值 {bt.get("max_industry_count")} 只 / {bt.get("mean_top1_industry_pct")}%）'
            if bt.get("mean_max_industry_count") is not None
            else "—"
        )
        bt_rows.append(
            f'<tr><td><b>{_esc(win_lbl)}</b><div class="sub-note">{_esc(bt.get("start_date"))}..{_esc(bt.get("end_date"))}</div></td>'
            f'<td class="num">{float(bt.get("slippage_mult") or 1.0):.0f}x ({float(bt.get("slippage_bps") or 10.0):.0f}bp)</td>'
            f'<td class="num">{_fmt_pct_span(bt.get("annualized_return_pct"))}</td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("sharpe_ratio"), 2, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("max_drawdown_pct"), 2, suffix="%"))}</td>'
            f'<td class="num"><b>{_fmt_pct_span(bt.get("excess_annualized_return_pct") if bt.get("excess_annualized_return_pct") is not None else bt.get("excess_total_return_pct"))}</b></td>'
            f'<td class="num"><b>{_esc(_fmt_num(bt.get("information_ratio"), 3, signed=True))}</b></td>'
            f'<td class="num">{ex_dd}</td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("annualized_turnover_pct"), 1, suffix="%"))}<div class="sub-note">双边 {_esc(_fmt_num(bt.get("bilateral_annualized_turnover_pct"), 1, suffix="%"))}</div></td>'
            f'<td class="small">{ind_str}</td></tr>'
        )
    parts.append(
        '<h3>6.1 IS / OOS / Full 扣费回测与双倍滑点压测</h3>'
        '<div class="table-wrap"><table><thead><tr><th>回测窗口</th><th class="num">滑点压测</th>'
        '<th class="num">年化收益</th><th class="num">夏普(Rf=2%)</th><th class="num">最大回撤</th>'
        '<th class="num">超额年化</th><th class="num">超额 IR</th><th class="num">超额最大回撤</th>'
        '<th class="num">单边/双边年化换手</th><th>头部行业集中度</th></tr></thead>'
        f'<tbody>{"".join(bt_rows)}</tbody></table></div>'
    )

    # 全收益 vs 价格指数分红差说明 + 拒单明细
    full_1x = _pick_bt(view, "full", 1.0) or _pick_bt(view, "oos", 1.0) or view.backtests[0]
    full_2x = _pick_bt(view, "full", 2.0) or _pick_bt(view, "oos", 2.0)
    if full_1x.get("price_benchmark_code") and _is_finite(full_1x.get("price_benchmark_annualized_return_pct")) and _is_finite(full_1x.get("benchmark_annualized_return_pct")):
        tr_ann = float(full_1x["benchmark_annualized_return_pct"])
        px_ann = float(full_1x["price_benchmark_annualized_return_pct"])
        div_diff = tr_ann - px_ann
        parts.append(
            f'<p class="notice-bar"><strong>全收益基准核对</strong>：主对标 <code>{_esc(full_1x["benchmark_code"])}</code> '
            f'年化 {tr_ann:+.2f}% vs 不含分红价格指数 <code>{_esc(full_1x["price_benchmark_code"])}</code> 年化 {px_ann:+.2f}%'
            f'（年化分红再投资差 <b>{div_diff:+.2f}%</b>，严禁用价格指数虚增超额）。</p>'
        )

    # 净值与超额曲线图
    curve_1x = full_1x.get("nav_curve") or []
    curve_2x = (full_2x.get("nav_curve") or []) if full_2x else []
    regions = _split_regions_from_dict(view.split)
    if len(curve_1x) >= 2:
        nav_series = [
            {
                "label": f"组合净值 ({full_1x.get('window_name', '').upper()} 1x滑点)",
                "color": "#e11d48",
                "stroke_width": 2.3,
                "points": [(str(p["d"]), float(p["nav"])) for p in curve_1x if _is_finite(p.get("nav"))],
            },
            {
                "label": f"基准净值 ({full_1x.get('benchmark_code', '基准')})",
                "color": "#475569",
                "dashed": True,
                "stroke_width": 1.8,
                "points": [(str(p["d"]), float(p["bench"])) for p in curve_1x if _is_finite(p.get("bench"))],
            },
        ]
        if len(curve_2x) >= 2:
            nav_series.append(
                {
                    "label": "组合净值 (2x双倍滑点压测)",
                    "color": "#d97706",
                    "stroke_width": 1.8,
                    "points": [(str(p["d"]), float(p["nav"])) for p in curve_2x if _is_finite(p.get("nav"))],
                }
            )
        parts.append(
            render_line_chart_svg(
                nav_series,
                height=300,
                title=f"图 6A：纯多头扣费归一化净值 vs {full_1x.get('benchmark_code', '基准')} 曲线（基准 1.00）",
                y_format="{:.2f}",
                ref_line=1.0,
                ref_label="初始净值 1.00",
                regions=regions,
            )
        )
        ex_pts_1x = [(str(p["d"]), float(p["excess"])) for p in curve_1x if _is_finite(p.get("excess"))]
        if len(ex_pts_1x) >= 2:
            ex_series = [
                {
                    "label": "相对全收益超额净值 (1x滑点)",
                    "color": "#e11d48",
                    "fill_rgba": "rgba(225,29,72,0.09)",
                    "stroke_width": 2.3,
                    "points": ex_pts_1x,
                }
            ]
            ex_pts_2x = [(str(p["d"]), float(p["excess"])) for p in curve_2x if _is_finite(p.get("excess"))]
            if len(ex_pts_2x) >= 2:
                ex_series.append(
                    {
                        "label": "相对全收益超额净值 (2x双倍滑点)",
                        "color": "#2563eb",
                        "dashed": True,
                        "stroke_width": 1.9,
                        "points": ex_pts_2x,
                    }
                )
            parts.append(
                render_line_chart_svg(
                    ex_series,
                    height=250,
                    title="图 6B：相对全收益基准累计超额净值曲线（检验 1x / 2x 滑点下超额持续性）",
                    y_format="{:.2f}",
                    ref_line=1.0,
                    ref_label="超额基准 1.00",
                    regions=regions,
                )
            )
    else:
        parts.append('<div class="empty">该档案未留存回测归一化净值曲线（如早期档案或简化挖掘记录）。</div>')

    # 分年超额明细
    yr_bt = full_1x.get("yearly_breakdown") or []
    if yr_bt:
        parts.append('<h3>6.2 全周期分年度扣费超额拆解（1x 滑点）</h3>')
        yrows = "".join(
            f'<tr><td class="num"><b>{_esc(r["year"])}</b></td>'
            f'<td class="num">{int(r.get("days") or 0)}</td>'
            f'<td class="num">{_fmt_pct_span(r.get("strat_ret_pct"))}</td>'
            f'<td class="num">{_fmt_pct_span(r.get("bench_ret_pct"))}</td>'
            f'<td class="num"><b>{_fmt_pct_span(r.get("excess_pct"))}</b></td>'
            f'<td class="num">{_esc(_fmt_num(r.get("ir"), 3, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(r.get("excess_mdd_pct"), 2, suffix="%"))}</td></tr>'
            for r in yr_bt
        )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th class="num">年份</th><th class="num">交易日</th>'
            '<th class="num">策略收益</th><th class="num">基准收益</th><th class="num">超额收益</th>'
            '<th class="num">年度 IR</th><th class="num">年度超额最大回撤</th></tr></thead>'
            f'<tbody>{yrows}</tbody></table></div>'
        )

    # 拒单原因分类统计
    rej_map = full_1x.get("rejected_by_reason") or {}
    if rej_map:
        parts.append('<h3>6.3 真实交易约束与拒单原因拆解</h3>')
        rrows = "".join(
            f'<tr><td><b>{_esc(REJECT_REASON_LABELS.get(k, k))}</b> <code>{_esc(k)}</code></td><td class="num">{int(v):,}</td></tr>'
            for k, v in rej_map.items()
        )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>拒单原因</th><th class="num">笔数</th></tr></thead>'
            f'<tbody>{rrows}</tbody></table></div>'
            f'<p class="small muted">全周期累计成交 {int(full_1x.get("filled_orders_count") or 0):,} 笔、风控拒单 {int(full_1x.get("rejected_orders_count") or 0):,} 笔，总费用占初始资金 {_fmt_num(full_1x.get("total_fees_ratio_pct"), 2, suffix="%")}。</p>'
        )

    # 可选随机选股对照基线
    rb = view.random_baseline
    if isinstance(rb, dict) and rb.get("metrics"):
        parts.append('<h3>6.4 固定风控下的随机选股对照基线</h3>')
        m_map = rb["metrics"]
        rb_rows = []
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
                f'<td class="num">{_esc(_fmt_num(item.get("empirical_p_value"), 4))}</td></tr>'
            )
        parts.append(
            f'<p class="note">同一初池与撮合风控下运行 {int(rb.get("n_trials") or 0)} 次等权随机选股（seed={rb.get("seed")}），验证超额确实来自选股核而非初池红利：</p>'
            '<div class="table-wrap"><table><thead><tr><th>指标</th><th class="num">目标因子</th>'
            '<th class="num">随机中位</th><th class="num">随机 P95</th><th class="num">经验分位排名</th>'
            '<th class="num">单侧经验 p 值</th></tr></thead>'
            f'<tbody>{"".join(rb_rows)}</tbody></table></div>'
        )
    return "".join(parts)


def _render_sec7_neighborhood_and_corr(view: FactorReportView) -> str:
    parts: list[str] = ['<h3>7.1 参数邻域稳健性对比（防单点过拟合）</h3>']

    has_any_nb = False
    if view.compare_rows:
        has_any_nb = True
        c_rows: list[str] = []
        for r in view.compare_rows:
            tag = ' <span class="badge b-gold">主报告</span>' if r.get("is_primary") else ""
            v_cls = VERDICT_META.get(str(r.get("verdict") or "unrated"), ("", "", "b-watch"))[2]
            c_rows.append(
                f'<tr><td><b>{_esc(r["factor_id"])}</b>{tag}<div class="sub-note">{_esc(r.get("factor_name") or "")}</div></td>'
                f'<td class="num">{int(r.get("direction") or 1):+d}</td>'
                f'<td class="num">{_esc(_fmt_num(r.get("train_ic"), 4, signed=True))}</td>'
                f'<td class="num"><b>{_esc(_fmt_num(r.get("test_ic"), 4, signed=True))}</b></td>'
                f'<td class="num">{_esc(_fmt_num(r.get("test_t_nw"), 2, signed=True))}</td>'
                f'<td class="num">{_esc(_fmt_num(r.get("test_mono_5"), 3, signed=True))}</td>'
                f'<td class="num">{_fmt_pct_span(r.get("oos_1x_excess_ann"))}</td>'
                f'<td class="num">{_fmt_pct_span(r.get("oos_2x_excess_ann"))}</td>'
                f'<td class="num">{_esc(_fmt_num(r.get("oos_1x_turnover"), 1, suffix="%"))}</td>'
                f'<td><span class="badge {v_cls}">{_esc(r.get("verdict_label") or r.get("verdict"))}</span></td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>对照因子 / 参数档</th><th class="num">方向</th>'
            '<th class="num">Train IC</th><th class="num">Test IC</th><th class="num">Test t_nw</th>'
            '<th class="num">5组单调</th><th class="num">OOS 1x超额</th><th class="num">OOS 2x超额</th>'
            '<th class="num">单边换手</th><th>定性评级</th></tr></thead>'
            f'<tbody>{"".join(c_rows)}</tbody></table></div>'
        )
        if len(view.compare_rows) >= 2:
            parts.append(
                render_bar_chart_svg(
                    [str(r["factor_id"]) for r in view.compare_rows],
                    [
                        {
                            "label": "OOS 1x 年化超额 (%)",
                            "values": [r.get("oos_1x_excess_ann") for r in view.compare_rows],
                            "color": "#e11d48",
                        },
                        {
                            "label": "OOS 2x 年化超额 (%)",
                            "values": [r.get("oos_2x_excess_ann") for r in view.compare_rows],
                            "color": "#2563eb",
                        },
                    ],
                    title="参数邻域 / 同族对照：OOS 1x vs 2x 年化超额（检验参数高原）",
                    y_format="{:+.1f}%",
                )
            )

    if view.neighbor_backtests:
        has_any_nb = True
        nb_rows = "".join(
            f'<tr><td><b>Top-{bt.get("top_n")} / Buffer-{bt.get("buffer_size")}</b> ({_esc(str(bt.get("window_name") or "").upper())} {float(bt.get("slippage_mult") or 1):.0f}x)</td>'
            f'<td class="num">{_fmt_pct_span(bt.get("annualized_return_pct"))}</td>'
            f'<td class="num"><b>{_fmt_pct_span(bt.get("excess_annualized_return_pct"))}</b></td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("information_ratio"), 3, signed=True))}</td>'
            f'<td class="num">{_esc(_fmt_num(bt.get("annualized_turnover_pct"), 1, suffix="%"))}</td></tr>'
            for bt in view.neighbor_backtests
        )
        parts.append(
            '<h4>组合执行档位邻域对照</h4>'
            '<div class="table-wrap"><table><thead><tr><th>档位与窗口</th><th class="num">年化收益</th>'
            '<th class="num">年化超额</th><th class="num">超额 IR</th><th class="num">单边换手</th></tr></thead>'
            f'<tbody>{nb_rows}</tbody></table></div>'
        )

    if not has_any_nb:
        parts.append(
            '<div class="empty">本次未附带参数邻域对照（未运行组合对照档位，导出时亦未传入 compare_study_ids）。'
            '复核拟入库候选因子时建议传入同族不同窗口档案核验参数高原。</div>'
        )

    # 7.2 相关性排重
    parts.append('<h3>7.2 样本内相关性排重与正交增量诊断（防重复堆料）</h3>')
    corr = view.correlations
    if isinstance(corr, dict) and (corr.get("anchor_corrs") or corr.get("style_corrs")):
        scope = str(corr.get("in_sample_scope") or "Train+Valid")
        anc_corrs = corr.get("anchor_corrs") or {}
        sty_corrs = corr.get("style_corrs") or {}
        items: list[tuple[str, float, str]] = []
        for k, v in anc_corrs.items():
            if _is_finite(v):
                items.append((str(k), float(v), "主因子"))
        for k, v in sty_corrs.items():
            if _is_finite(v):
                items.append((str(k), float(v), "基础风格"))
        parts.append(
            f'<p class="note">仅在样本内（<code>{_esc(scope)}</code>）计算截面 Spearman 秩相关均值，避免利用样本外挑选相关性。'
            f'与主因子池最大 |相关| = <b>{_esc(_fmt_num(corr.get("max_abs_corr_with_anchors"), 3))}</b>（{_esc(corr.get("most_correlated_anchor") or "—")}）；'
            f'与基础风格池最大 |相关| = <b>{_esc(_fmt_num(corr.get("max_abs_corr_with_styles"), 3))}</b>（{_esc(corr.get("most_correlated_style") or "—")}）。</p>'
        )
        parts.append(
            render_corr_bar_svg(
                items,
                threshold=0.70,
                title="图 7：样本内（Train+Valid）截面秩相关性排重（红色虚线 = ±0.70 共线警戒）",
            )
        )
        orth = corr.get("orthogonalize_incremental")
        if isinstance(orth, dict):
            parts.append(
                '<h4>相对主因子池顺序正交化后的残差增量表现</h4>'
                '<div class="env-grid">'
                f'<div class="env"><div class="v">{_esc(_fmt_ratio_pct(orth.get("mean_variance_retained")))}</div><div class="k">正交化后独立方差保留率（对 {_esc(", ".join(orth.get("anchors_used") or ()))} 正交）</div></div>'
                f'<div class="env gold"><div class="v">{_esc(_fmt_num(orth.get("oos_resid_rank_ic"), 4, signed=True))}</div><div class="k">正交残差 Test(OOS) H{orth.get("horizon")} RankIC</div></div>'
                f'<div class="env"><div class="v">{_esc(_fmt_num(orth.get("oos_resid_icir"), 3, signed=True))}</div><div class="k">正交残差 Test(OOS) ICIR</div></div>'
                f'<div class="env"><div class="v">{_esc(_fmt_num(orth.get("oos_resid_t_nw"), 2, signed=True))}</div><div class="k">正交残差 Test(OOS) t_nw</div></div>'
                '</div>'
            )
    else:
        parts.append('<div class="empty">该档案未记录与既有因子池的相关性排重数据。</div>')
    return "".join(parts)


def _render_sec8_verdict_and_limitations(view: FactorReportView) -> str:
    parts: list[str] = []
    if view.gate_checks:
        passed_cnt = sum(1 for c in view.gate_checks if c.get("passed"))
        failed_cnt = len(view.gate_checks) - passed_cnt
        parts.append(
            f'<p class="lead">共核验 {len(view.gate_checks)} 项样本外与实战闸门：通过 <b>{passed_cnt}</b> 项，未通过 <b>{failed_cnt}</b> 项。</p>'
        )
        parts.append(
            '<div class="toolbar">'
            '<label class="filter-lbl" for="search-gates-table">筛选闸门明细</label>'
            '<input id="search-gates-table" type="search" data-filter="gates-table" placeholder="输入指标名或原因关键词">'
            '<select id="status-gates-table" data-status-filter="gates-table">'
            '<option value="">全部</option><option value="passed">通过</option><option value="failed">未通过</option>'
            '</select>'
            '<button type="button" class="btn-reset" data-reset-filter="gates-table">清空</button>'
            '<span class="count-pill" data-count="gates-table"></span>'
            '</div>'
        )
        g_rows: list[str] = []
        for c in view.gate_checks:
            ok = bool(c.get("passed"))
            state = "passed" if ok else "failed"
            badge = '<span class="badge b-pass">通过</span>' if ok else '<span class="badge b-no">未通过</span>'
            req_tag = "" if c.get("required", True) else ' <span class="badge b-watch">参考项</span>'
            blob = f"{c.get('name', '')} {c.get('actual', '')} {c.get('threshold', '')} {c.get('reason', '')}"
            g_rows.append(
                f'<tr data-search="{_esc(blob)}" data-state="{state}">'
                f'<td><code>{_esc(c.get("name"))}</code>{req_tag}</td>'
                f'<td>{badge}</td>'
                f'<td class="num">{_esc(c.get("actual") if c.get("actual") is not None else "—")}</td>'
                f'<td class="num">{_esc(c.get("threshold") if c.get("threshold") is not None else "—")}</td>'
                f'<td class="reason">{_esc(c.get("reason"))}</td></tr>'
            )
        parts.append(
            '<div class="table-wrap"><table id="gates-table"><thead><tr><th>闸门项</th><th>结论</th>'
            '<th class="num">实测值</th><th class="num">门槛</th><th>核验依据</th></tr></thead>'
            f'<tbody>{"".join(g_rows)}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">该档案未附带结构化闸门核验清单。</div>')

    parts.append('<h3>8.1 局限性与验证边界（Limitations）</h3>')
    lim_items = "".join(f"<li>{_esc(x)}</li>" for x in view.limitations)
    parts.append(f'<ul class="bullet-list">{lim_items}</ul>')
    parts.append(
        '<p class="note"><strong>物理隔离与脱敏声明</strong>：本报告严格只读隔离研究归档渲染，'
        '不联网拉取行情、不改写现役公开/私人因子与策略库，导出前已通过自动脱敏与零泄漏校验（剥离全部本机路径、凭据密钥与个人绝对资金额）。</p>'
    )
    return "".join(parts)


_CSS = """
:root{color-scheme:light;--ink:#0f172a;--ink2:#334155;--ink3:#64748b;--line:#e2e8f0;--bg:#f5f7fa;--card:#ffffff;--up:#e11d48;--down:#16a34a;--gold:#b45309;--goldbg:#fffbeb;--blue:#2563eb}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);line-height:1.7;font-size:14.2px;padding:0 0 56px}
.wrap{max-width:1120px;margin:0 auto;padding:24px 18px 0}
header.hero{background:linear-gradient(135deg,#0f172a 0%,#1e293b 55%,#7f1d1d 100%);color:#fff;border-radius:16px;padding:28px 30px;box-shadow:0 10px 28px rgba(15,23,42,.18);margin-bottom:18px}
header.hero.v-pass{background:linear-gradient(135deg,#0f172a 0%,#064e3b 100%)}
header.hero.v-filter{background:linear-gradient(135deg,#0f172a 0%,#78350f 100%)}
header.hero.v-watch{background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 100%)}
header.hero.v-reject{background:linear-gradient(135deg,#0f172a 0%,#7f1d1d 100%)}
header.hero .brand{font-size:12.5px;letter-spacing:1.5px;color:#cbd5e1;font-weight:700;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header.hero h1{margin:8px 0 6px;font-size:24px;font-weight:800;color:#fff;line-height:1.35}
header.hero .meta{font-size:13px;color:#cbd5e1;margin-top:8px;line-height:1.85}
header.hero .meta b{color:#fff}
header.hero code{background:rgba(255,255,255,.12);color:#fef3c7;border:1px solid rgba(255,255,255,.18)}
.hero-verdict{margin-top:16px;background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.26);border-radius:12px;padding:14px 18px;font-size:14px;line-height:1.75;color:#f8fafc}
.hero-verdict .v-title{color:#fde68a;font-weight:800;font-size:15.5px;margin-bottom:6px}
.hero-flaws{margin-top:12px;background:rgba(220,38,38,.22);border:1px solid rgba(252,165,165,.45);border-radius:10px;padding:10px 14px;font-size:13px;color:#fee2e2}
.hero-flaws b{color:#fecaca}
.hero-flaws ul{margin:4px 0 0 18px}
.pill{display:inline-block;font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px}
.pill-safe{background:rgba(255,255,255,.16);color:#fef3c7}
.pill-verdict{background:#fef08a;color:#111827}
.jump-links{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 18px}
.jump-links a{border:1px solid var(--line);background:#fff;color:var(--ink2);border-radius:7px;padding:6px 12px;font-size:12.5px;text-decoration:none;font-weight:600}
.jump-links a:hover{border-color:#94a3b8;color:var(--ink)}
section{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:22px 24px;margin-bottom:18px}
section h2{font-size:18px;font-weight:800;margin-bottom:10px;display:flex;align-items:center;gap:10px;color:var(--ink)}
section h2 .num{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:6px;background:var(--ink);color:#fff;font-size:13px;font-weight:700;flex:0 0 auto}
section h3{font-size:15px;font-weight:700;margin:18px 0 9px;color:var(--ink)}
h4{font-size:13.5px;font-weight:700;margin:14px 0 8px;color:var(--ink2)}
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
.env{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:11px 13px}
.env.gold{background:var(--goldbg);border-color:#fcd34d}
.env .v{font-size:19px;font-weight:800;letter-spacing:-.2px;color:var(--ink)}
.env .v small{font-size:11.8px;font-weight:500;color:var(--ink3)}
.env .k{font-size:11.8px;color:var(--ink3);margin-top:3px;line-height:1.4}
.table-wrap{overflow-x:auto;margin:10px 0 8px}
table{width:100%;border-collapse:collapse;font-size:13px}
th{background:#f1f5f9;color:var(--ink2);font-weight:700;text-align:left;padding:8px 10px;border-bottom:2px solid var(--line);white-space:nowrap;font-size:12.2px}
td{padding:8px 10px;border-bottom:1px solid #eef2f7;vertical-align:top}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:#fafbfd}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.reason{min-width:200px;max-width:420px;font-size:12.6px}
.badge{display:inline-block;font-size:11.5px;padding:1px 7px;border-radius:4px;font-weight:700;white-space:nowrap;background:#f1f5f9;color:#475569}
.b-pass{background:#dcfce7;color:#166534}
.b-gold{background:#fef3c7;color:#92400e}
.b-watch{background:#dbeafe;color:#1e40af}
.b-no{background:#fee2e2;color:#b91c1c}
.b-muted{background:#f1f5f9;color:#64748b}
.b-priv{background:#ede9fe;color:#5b21b6}
.b-pub{background:#e0f2fe;color:#075985}
.b-arch{background:#f3f4f6;color:#4b5563;border:1px dashed #9ca3af}
.top-nav{margin:0 0 12px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.top-nav a{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:#fff;color:var(--ink2);font-size:12.8px;font-weight:700;text-decoration:none;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.top-nav a:hover{border-color:#94a3b8;color:var(--ink);background:#f8fafc}
.env.pass{background:#f0fdf4;border-color:#86efac}
.env.watch{background:#eff6ff;border-color:#93c5fd}
.env.reject{background:#fef2f2;border-color:#fca5a5}
.env.muted-card{background:#f8fafc;border-color:#cbd5e1}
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
.archive{border:1px solid var(--line);border-radius:9px;margin:18px 0 0;background:#fff}
summary{cursor:pointer;padding:12px 16px;font-size:13.5px;font-weight:700;color:var(--ink)}
.archive-body{padding:0 16px 16px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:11.8px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#f8fafc;padding:12px;border-radius:6px;border:1px solid var(--line);margin-top:6px;max-height:460px;overflow:auto}
footer{text-align:center;font-size:12px;color:var(--ink3);padding:20px 14px 0;border-top:1px solid var(--line);margin-top:14px;line-height:1.8}
@media(max-width:640px){.wrap{padding:14px 10px 0}header.hero{padding:20px 16px}section{padding:16px 12px}.toolbar input{min-width:0;width:100%}.count-pill{margin-left:0}}
@media print{body{background:#fff;padding:0}.wrap{max-width:none;padding:0}header.hero{box-shadow:none;print-color-adjust:exact;-webkit-print-color-adjust:exact}.top-nav,.toolbar,.jump-links{display:none!important}.table-wrap{overflow:visible}thead{display:table-header-group}tr{break-inside:avoid}pre{max-height:none;overflow:visible}[hidden]{display:revert!important}}
""".strip()

_SCRIPT = """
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
})();
""".strip()


def render_factor_report_html(view: FactorReportView) -> str:
    """将统一只读视图渲染为离线单文件脱敏 HTML 单因子研究复盘报告（零外部依赖）。"""
    hero_cls = VERDICT_META.get(view.verdict, ("", "v-watch", "b-watch"))[1]
    title = f"单因子研究复盘报告 · {view.factor_id}（{view.factor_name}）"

    # 置顶硬伤与告警（不报喜不报忧）
    flaws = [str(c.get("reason")) for c in view.gate_checks if c.get("required", True) and not c.get("passed")]
    flaws.extend(f"告警：{w}" for w in view.warnings)
    flaws_html = ""
    if flaws:
        li = "".join(f"<li>{_esc(x)}</li>" for x in flaws[:8])
        flaws_html = f'<div class="hero-flaws"><b>核心硬伤与风险告警（置顶曝光，共 {len(flaws)} 条）</b><ul>{li}</ul></div>'

    # 顶部 6 张 KPI 卡片
    te_pt = _pick_split_pt(view, "test")
    q5_te = (view.quantiles_5.get("test") or {}) if isinstance(view.quantiles_5, dict) else {}
    q5_obj = q5_te.get(str(view.primary_horizon)) or (q5_te[sorted(q5_te.keys(), key=lambda x: int(x))[-1]] if q5_te else None)
    oos_1x = _pick_bt(view, "oos", 1.0)
    oos_2x = _pick_bt(view, "oos", 2.0)
    max_corr = view.correlations.get("max_abs_corr_with_anchors")
    most_corr = view.correlations.get("most_correlated_anchor")
    if max_corr is None:
        max_corr = view.correlations.get("max_abs_corr_with_styles")
        most_corr = view.correlations.get("most_correlated_style")

    kpis_html = (
        '<div class="env-grid">'
        f'<div class="env gold"><div class="v">{_esc(_fmt_num(te_pt.get("rank_ic_mean") if te_pt else None, 4, signed=True))} <small>/ IR {_esc(_fmt_num(te_pt.get("icir") if te_pt else None, 3, signed=True))}</small></div>'
        f'<div class="k">Test(OOS) H{view.primary_horizon} RankIC / ICIR（{_esc(view.forward_entry_mode)}）</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(te_pt.get("rank_ic_t_stat") if te_pt else None, 2, signed=True))} <small>(门槛 ≥ {view.required_abs_t_stat:.2f})</small></div>'
        f'<div class="k">Newey-West t_nw（n_trials={view.n_trials} 多重检验）</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(q5_obj.get("directional_monotonicity") if isinstance(q5_obj, dict) else None, 3, signed=True))}</div>'
        f'<div class="k">Test 五分组同向单调性（方向 {view.direction:+d}）</div></div>'
        f'<div class="env gold"><div class="v">{_fmt_pct_span(oos_1x.get("excess_annualized_return_pct") if oos_1x else None)} <small>/ 2x {_esc(_fmt_num(oos_2x.get("excess_annualized_return_pct") if oos_2x else None, 2, signed=True, suffix="%"))}</small></div>'
        f'<div class="k">OOS 1x / 2x 滑点年化超额（IR={_esc(_fmt_num(oos_1x.get("information_ratio") if oos_1x else None, 3, signed=True))}）</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(oos_1x.get("annualized_turnover_pct") if oos_1x else None, 1, suffix="%"))}</div>'
        f'<div class="k">OOS 单边年化换手（双边 {_esc(_fmt_num(oos_1x.get("bilateral_annualized_turnover_pct") if oos_1x else None, 1, suffix="%"))}）</div></div>'
        f'<div class="env"><div class="v">{_esc(_fmt_num(max_corr, 3))}</div>'
        f'<div class="k">样本内最大 |相关|（{_esc(most_corr or "无对照")}）</div></div>'
        '</div>'
    )

    chapters = (
        ("sec-1", "1", "因子定义、初池口径与防泄漏审计", _render_sec1_definition_and_pit(view)),
        ("sec-2", "2", "数据覆盖率与截面预处理诊断（MAD + 行业/市值中性化）", _render_sec2_quality_and_preprocess(view)),
        ("sec-3", "3", "样本内外预测力、IC 衰减与累计 IC 图表", _render_sec3_ic_and_decay(view)),
        ("sec-4", "4", "分年度 RankIC / ICIR 稳定性拆解", _render_sec4_yearly_ic(view)),
        ("sec-5", "5", "五分组 / 十分组单调性与分组净值图表", _render_sec5_quantiles_and_nav(view)),
        ("sec-6", "6", "纯多头扣费实战回测、换手率与摩擦压测", _render_sec6_backtest_and_turnover(view)),
        ("sec-7", "7", "参数邻域对比与相关性排重", _render_sec7_neighborhood_and_corr(view)),
        ("sec-8", "8", "闸门核验清单、最终定性与局限性", _render_sec8_verdict_and_limitations(view)),
    )

    jump_links = "".join(
        f'<a href="#{cid}">{num}. {_esc(ctitle)}</a>' for cid, num, ctitle, _ in chapters
    ) + '<a href="#sec-appendix">原始档案附录</a>'

    sections_html = "".join(
        f'<section id="{cid}"><h2><span class="num">{num}</span>{_esc(ctitle)}</h2>{body}</section>'
        for cid, num, ctitle, body in chapters
    )

    # 附录隐藏过长的点位数组（仅保留核心结构与点位计数），避免折叠区把 HTML 撑大 2 倍
    appendix_slim = dict(view.raw_appendix)
    if isinstance(appendix_slim.get("daily_ic_series"), dict):
        appendix_slim["daily_ic_series"] = {
            k: f"[{len(v)} sampled points omitted in appendix]" for k, v in appendix_slim["daily_ic_series"].items()
        }
    if isinstance(appendix_slim.get("quantile_nav_series"), dict) and "points" in appendix_slim["quantile_nav_series"]:
        qn_copy = dict(appendix_slim["quantile_nav_series"])
        qn_copy["points"] = f"[{len(qn_copy.get('points') or ())} sampled points omitted in appendix]"
        appendix_slim["quantile_nav_series"] = qn_copy
    if isinstance(appendix_slim.get("backtests"), list):
        bt_slim = []
        for b in appendix_slim["backtests"]:
            if isinstance(b, dict) and "nav_curve" in b:
                bc = dict(b)
                bc["nav_curve"] = f"[{len(bc.get('nav_curve') or ())} sampled points omitted in appendix]"
                bt_slim.append(bc)
            else:
                bt_slim.append(b)
        appendix_slim["backtests"] = bt_slim

    appendix_json = json.dumps(appendix_slim, ensure_ascii=False, indent=2)
    appendix_html = (
        '<details class="archive" id="sec-appendix">'
        f'<summary>完整原始研究档案与参数附录（默认折叠 · 已脱敏 · 档案号 {_esc(view.report_id)} · 点击展开）</summary>'
        f'<div class="archive-body"><pre>{_esc(appendix_json)}</pre></div>'
        '</details>'
    )

    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>\n{_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        '<nav class="top-nav" aria-label="返回总索引"><a href="index.html">← 返回因子总索引</a></nav>\n'
        f'<header class="hero {hero_cls}">\n'
        '  <div class="brand">单因子研究复盘报告 '
        f'<span class="pill pill-verdict">{_esc(view.verdict_label)}</span> '
        '<span class="pill pill-safe">离线零外链 · 已脱敏 · 隔离研究区</span></div>\n'
        f'  <h1>{_esc(view.factor_name)}（<code>{_esc(view.factor_id)}</code>）</h1>\n'
        f'  <div class="meta">'
        f'档案号：<code>{_esc(view.report_id)}</code>　|　'
        f'Train 盲定方向：<b>{view.direction:+d}</b>　|　'
        f'预处理：<b>{"3×MAD+申万行业+市值OLS+ZScore" if view.preprocessed else "原始截面"}</b><br>'
        f'研究完成：<b>{_esc(_fmt_dt_str(view.created_at))}</b>　|　'
        f'报告导出：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>'
        f'{("　|　耗时：<b>" + f"{view.elapsed_sec:.1f}s</b>") if view.elapsed_sec is not None else ""}'
        '</div>\n'
        '  <div class="hero-verdict">\n'
        f'    <div class="v-title">最终定性：{_esc(view.verdict_label)}</div>\n'
        f'    <div>{_esc(view.verdict_summary)}</div>\n'
        '  </div>\n'
        f'{flaws_html}\n'
        "</header>\n"
        f"{kpis_html}\n"
        f'<nav class="jump-links" aria-label="章节导航">{jump_links}</nav>\n'
        f"{sections_html}\n"
        f"{appendix_html}\n"
        "<footer>"
        "本报告为纯单文件离线 HTML（零外链），严格只读隔离研究档案生成；不构成投资建议，严禁未经人工审阅自动写入现役因子或策略库。<br>"
        f"档案 <code>{_esc(view.report_id)}</code> · 导出时间 {_esc(_fmt_dt_str(view.generated_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def render_factor_chat_summary(
    view: FactorReportView,
    *,
    report_filename: str | None = None,
    index_filename: str | None = None,
) -> str:
    """渲染对话框中文复盘结论（首句定性 + 置顶硬伤 + 核心指标速览 + 文件名）。"""
    te_pt = _pick_split_pt(view, "test")
    oos_1x = _pick_bt(view, "oos", 1.0)
    oos_2x = _pick_bt(view, "oos", 2.0)
    q5_te = (view.quantiles_5.get("test") or {}) if isinstance(view.quantiles_5, dict) else {}
    q5_obj = q5_te.get(str(view.primary_horizon)) or (q5_te[sorted(q5_te.keys(), key=lambda x: int(x))[-1]] if q5_te else None)
    failed = [str(c.get("reason")) for c in view.gate_checks if c.get("required", True) and not c.get("passed")]

    lines = [
        f"【单因子复盘结论】{view.factor_id}（{view.factor_name}）：{view.verdict_label}",
        f"- 综合判定：{view.verdict_summary}",
    ]
    if failed:
        lines.append(f"- 关键硬伤（{len(failed)}项未过闸门）：" + "；".join(failed[:3]))
    if view.warnings:
        lines.append("- 运行告警：" + "；".join(view.warnings[:2]))
    lines.append(
        f"- 样本外统计（Test H{view.primary_horizon}, {view.forward_entry_mode}）："
        f"RankIC={_fmt_num(te_pt.get('rank_ic_mean') if te_pt else None, 4, signed=True)} | "
        f"ICIR={_fmt_num(te_pt.get('icir') if te_pt else None, 3, signed=True)} | "
        f"t_nw={_fmt_num(te_pt.get('rank_ic_t_stat') if te_pt else None, 2, signed=True)}（n_trials={view.n_trials}, 门槛≥{view.required_abs_t_stat:.2f}） | "
        f"5组单调性={_fmt_num(q5_obj.get('directional_monotonicity') if isinstance(q5_obj, dict) else None, 3, signed=True)}"
    )
    if oos_1x is not None:
        lines.append(
            f"- 样本外扣费回测（对标 {oos_1x.get('benchmark_code', '基准')}）："
            f"1x超额年化={_fmt_num(oos_1x.get('excess_annualized_return_pct'), 2, signed=True, suffix='%')}（IR={_fmt_num(oos_1x.get('information_ratio'), 3, signed=True)}） | "
            f"2x压测={_fmt_num(oos_2x.get('excess_annualized_return_pct') if oos_2x else None, 2, signed=True, suffix='%')} | "
            f"单边换手={_fmt_num(oos_1x.get('annualized_turnover_pct'), 1, suffix='%')}"
        )
    max_anc = view.correlations.get("max_abs_corr_with_anchors")
    most_anc = view.correlations.get("most_correlated_anchor")
    if max_anc is not None:
        lines.append(f"- 相关性排重（样本内）：与主因子 {most_anc} 最大 |相关|={float(max_anc):.3f}")
    if view.compare_rows:
        lines.append(f"- 参数邻域横向对比：已纳入 {len(view.compare_rows)} 份档案对照")
    if report_filename:
        lines.append(f"- 离线脱敏报告：data/research/reports/{report_filename}")
    if index_filename:
        lines.append(f"- 因子总索引：data/research/reports/{index_filename}")
    return "\n".join(lines)


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    a = path_a.expanduser().resolve()
    b = path_b.expanduser().resolve()
    return a == b or a in b.parents or b in a.parents


def _default_factor_reports_dir(settings: Settings) -> Path:
    rep_dir = (settings.path("data") / "research" / "reports").expanduser().resolve()
    if _paths_overlap(rep_dir, SOURCE_ROOT):
        raise ReportError("隔离红线拦截：研究报告目录不能与源码仓库重叠")
    return rep_dir


def _allocate_factor_report_path(
    settings: Settings,
    report_id: str,
    *,
    output_path: str | Path | None,
    overwrite: bool,
) -> Path:
    if output_path is not None:
        dest = Path(output_path).expanduser().resolve()
        if _paths_overlap(dest, SOURCE_ROOT):
            raise ReportError(f"隔离红线拦截：严禁将单因子研究报告写入源码仓库: {dest.name}")
        if dest.exists() and not overwrite:
            raise ReportError(f"目标单因子报告已存在，拒绝覆盖: {dest.name}")
        return dest

    safe_id = _SAFE_ID_RE.sub("_", str(report_id or "factor_report"))[:80]
    rep_dir = _default_factor_reports_dir(settings)
    rep_dir.mkdir(parents=True, exist_ok=True)
    base = rep_dir / f"{safe_id}.html"
    if overwrite or not base.exists():
        return base
    rev = 2
    while True:
        cand = rep_dir / f"{safe_id}_r{rev}.html"
        if not cand.exists():
            return cand
        rev += 1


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


def _scan_report_html_entries(reports_dir: Path) -> tuple[dict[str, str], list[str]]:
    """扫描单因子研究报告目录，返回 `{base_id: 最新修订版相对文件名}` 与全部候选 `.html` 文件名。"""
    if not reports_dir.is_dir():
        return {}, []
    best: dict[str, tuple[int, str]] = {}
    all_html_names: list[str] = []
    for entry in sorted(reports_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        if entry.suffix.lower() != ".html":
            continue
        if entry.name == DEFAULT_FACTOR_INDEX_FILENAME:
            continue
        all_html_names.append(entry.name)
        m = _FACTOR_REPORT_REV_RE.match(entry.name)
        if not m:
            continue
        rep_id = m.group("report_id")
        rev = int(m.group("rev")) if m.group("rev") else 1
        prev = best.get(rep_id)
        if prev is None or rev > prev[0] or (rev == prev[0] and entry.name > prev[1]):
            best[rep_id] = (rev, entry.name)
    return {k: fname for k, (_, fname) in best.items()}, all_html_names


def scan_factor_report_files(reports_dir: Path) -> dict[str, str]:
    """扫描 `<private>/data/research/reports/`，返回 `study_id -> 最新修订版相对文件名` 映射。"""
    exact_map, _ = _scan_report_html_entries(reports_dir)
    return exact_map


def _match_study_report_filename(
    study_id: str,
    exact_map: Mapping[str, str],
    all_html_names: Sequence[str],
) -> str | None:
    """按 `{study_id}*.html` 规则匹配单条研究的最新修订版相对文件名（优先 `_rN.html` 最高修订号）。"""
    sid = str(study_id or "").strip()
    if not sid:
        return None
    if sid in exact_map:
        return exact_map[sid]
    safe_sid = _SAFE_ID_RE.sub("_", sid)[:80]
    if safe_sid in exact_map:
        return exact_map[safe_sid]

    prefixes = tuple(dict.fromkeys((f"{sid}_", f"{safe_sid}_")))
    best: tuple[int, str] | None = None
    for fname in all_html_names:
        if not any(fname.startswith(pref) for pref in prefixes):
            continue
        m = _FACTOR_REPORT_REV_RE.match(fname)
        rev = int(m.group("rev")) if (m and m.group("rev")) else 1
        if best is None or rev > best[0] or (rev == best[0] and fname > best[1]):
            best = (rev, fname)
    return best[1] if best is not None else None


def _strip_index_record(raw: Mapping[str, Any], ctx: SanitizeContext) -> dict[str, Any]:
    cleaned = _strip_sensitive_keys(dict(raw))
    cleaned.pop("source_path", None)
    return dict(sanitize_data(cleaned, ctx))


def build_factor_index_view(
    registered_factors: Sequence[Mapping[str, Any]],
    studies: Sequence[Mapping[str, Any]],
    reports_dir: Path,
    *,
    ctx: SanitizeContext | None = None,
    now: datetime | None = None,
) -> FactorIndexView:
    """只读聚合标准因子注册表、全部已落盘单因子研究记录与本地 HTML 报告链接，组装脱敏总索引视图。"""
    eff_ctx = ctx or build_sanitize_context(None, include_account_amounts=False)
    gen_at = now or now_shanghai()
    if gen_at.tzinfo is None:
        gen_at = gen_at.replace(tzinfo=SHANGHAI)

    reg_by_id: dict[str, dict[str, Any]] = {}
    for item in registered_factors:
        if not isinstance(item, Mapping):
            continue
        rec = _strip_index_record(item, eff_ctx)
        fid = str(rec.get("id") or rec.get("factor_id") or "").strip()
        if not fid:
            continue
        reg_by_id[fid] = rec

    studies_by_factor: dict[str, list[dict[str, Any]]] = {}
    seen_study_ids: set[str] = set()
    for item in studies:
        if not isinstance(item, Mapping):
            continue
        rec = _strip_index_record(item, eff_ctx)
        fid = str(rec.get("factor_id") or "").strip()
        sid = str(rec.get("study_id") or "").strip()
        if not fid:
            continue
        if sid:
            if sid in seen_study_ids:
                continue
            seen_study_ids.add(sid)
        studies_by_factor.setdefault(fid, []).append(rec)

    for grp in studies_by_factor.values():
        grp.sort(
            key=lambda x: (str(x.get("created_at") or ""), str(x.get("study_id") or "")),
            reverse=True,
        )

    exact_map, all_html_names = _scan_report_html_entries(reports_dir)
    all_factor_ids = sorted(set(reg_by_id.keys()) | set(studies_by_factor.keys()))

    rows: list[FactorIndexRow] = []
    verdict_counts: dict[str, int] = {
        "pass": 0,
        "watch": 0,
        "filter_only": 0,
        "reject": 0,
        "unrated": 0,
        "untested": 0,
    }
    public_count = 0
    private_count = 0
    archived_count = 0
    tested_count = 0
    untested_count = 0
    with_report_count = 0
    total_studies_count = 0

    for fid in all_factor_ids:
        reg = reg_by_id.get(fid)
        grp = studies_by_factor.get(fid) or []
        study_cnt = len(grp)
        total_studies_count += study_cnt
        latest = grp[0] if grp else None

        if reg is not None:
            raw_vis = str(reg.get("visibility") or "public").strip().lower()
            visibility = "private" if raw_vis == "private" else "public"
            is_registered = True
            if visibility == "private":
                private_count += 1
            else:
                public_count += 1
            factor_name = str(reg.get("name") or (latest.get("factor_name") if latest else "") or fid)
            version = str(reg.get("version") or "")
            unit = str(reg.get("unit") or "")
            warmup_raw = reg.get("warmup_days")
            warmup_days = int(warmup_raw) if isinstance(warmup_raw, int) and not isinstance(warmup_raw, bool) else None
            description = str(reg.get("description") or "")
        else:
            visibility = "archived"
            is_registered = False
            archived_count += 1
            factor_name = str((latest.get("factor_name") if latest else "") or fid)
            version = ""
            unit = ""
            warmup_days = None
            description = ""

        source_label = _SOURCE_META[visibility][0]

        if latest is not None:
            tested = True
            tested_count += 1
            raw_verdict = str(latest.get("verdict") or "unrated").strip().lower()
            verdict = raw_verdict if raw_verdict in _INDEX_VERDICT_BADGE and raw_verdict != "untested" else "unrated"
            latest_sid = str(latest.get("study_id") or "") or None
            latest_created_at = str(latest.get("created_at") or "")
            dir_raw = latest.get("direction")
            direction = int(dir_raw) if isinstance(dir_raw, (int, float)) and not isinstance(dir_raw, bool) else None
            test_rank_ic = _opt_float(latest.get("test_rank_ic"))
            test_icir = _opt_float(latest.get("test_icir"))
            test_t_nw = _opt_float(latest.get("test_t_nw"))
            test_mono_5 = _opt_float(latest.get("test_monotonicity_5"))
            oos_1x_ex = _opt_float(latest.get("oos_1x_excess_ann_pct"))
            oos_1x_ir = _opt_float(latest.get("oos_1x_ir"))
            oos_2x_ex = _opt_float(latest.get("oos_2x_excess_ann_pct"))
            oos_1x_to = _opt_float(latest.get("oos_1x_turnover_pct"))
            report_filename = (
                _match_study_report_filename(latest_sid, exact_map, all_html_names)
                if latest_sid
                else None
            )
            if report_filename is not None:
                with_report_count += 1
        else:
            tested = False
            untested_count += 1
            verdict = "untested"
            latest_sid = None
            latest_created_at = ""
            direction = None
            test_rank_ic = None
            test_icir = None
            test_t_nw = None
            test_mono_5 = None
            oos_1x_ex = None
            oos_1x_ir = None
            oos_2x_ex = None
            oos_1x_to = None
            report_filename = None

        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        verdict_short_label = _INDEX_VERDICT_BADGE[verdict][0]
        verdict_label = _INDEX_VERDICT_LABELS.get(verdict, verdict_short_label)

        rows.append(
            FactorIndexRow(
                factor_id=fid,
                factor_name=factor_name,
                version=version,
                visibility=visibility,
                source_label=source_label,
                is_registered=is_registered,
                unit=unit,
                warmup_days=warmup_days,
                description=description,
                tested=tested,
                study_count=study_cnt,
                latest_study_id=latest_sid,
                latest_created_at=latest_created_at,
                direction=direction,
                test_rank_ic=test_rank_ic,
                test_icir=test_icir,
                test_t_nw=test_t_nw,
                test_monotonicity_5=test_mono_5,
                oos_1x_excess_ann_pct=oos_1x_ex,
                oos_1x_ir=oos_1x_ir,
                oos_2x_excess_ann_pct=oos_2x_ex,
                oos_1x_turnover_pct=oos_1x_to,
                verdict=verdict,
                verdict_short_label=verdict_short_label,
                verdict_label=verdict_label,
                report_filename=report_filename,
            )
        )

    def _row_sort_key(row: FactorIndexRow) -> tuple[Any, ...]:
        v_rank = _INDEX_VERDICT_BADGE.get(row.verdict, ("", "", 4))[2]
        if row.tested:
            abs_ic = abs(row.test_rank_ic) if row.test_rank_ic is not None else -1.0
            return (v_rank, 0, -abs_ic, row.factor_id)
        src_rank = 0 if row.visibility == "private" else (1 if row.visibility == "public" else 2)
        return (v_rank, src_rank, 0.0, row.factor_id)

    rows.sort(key=_row_sort_key)

    return FactorIndexView(
        generated_at=gen_at,
        rows=tuple(rows),
        total_factors=len(rows),
        public_count=public_count,
        private_count=private_count,
        archived_count=archived_count,
        tested_count=tested_count,
        untested_count=untested_count,
        with_report_count=with_report_count,
        total_studies_count=total_studies_count,
        verdict_counts=verdict_counts,
    )


_INDEX_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  const tbl = document.getElementById('factor-index-table');
  if (!tbl || !tbl.tBodies.length) return;
  const tbody = tbl.tBodies[0];
  const rows = Array.from(tbody.querySelectorAll('tr[data-factor-row]'));
  const emptyRow = document.getElementById('index-empty-row');
  const qInput = document.getElementById('index-search');
  const srcSel = document.getElementById('index-source');
  const verdSel = document.getElementById('index-verdict');
  const testedSel = document.getElementById('index-tested');
  const resetBtn = document.getElementById('index-reset');
  const counter = document.getElementById('index-count');
  const cards = Array.from(document.querySelectorAll('[data-verdict-card]'));

  const syncCards = () => {
    const active = verdSel ? verdSel.value : '';
    for (const c of cards) {
      c.classList.toggle('active-card', active !== '' && c.dataset.verdictCard === active);
    }
  };

  const applyFilter = () => {
    const q = qInput ? qInput.value.trim().toLocaleLowerCase() : '';
    const src = srcSel ? srcSel.value : '';
    const verd = verdSel ? verdSel.value : '';
    const tst = testedSel ? testedSel.value : '';
    let shown = 0;
    for (const tr of rows) {
      const text = (tr.dataset.search || '').toLocaleLowerCase();
      const okQ = q === '' || text.includes(q);
      const okS = src === '' || tr.dataset.source === src;
      const okV = verd === '' || tr.dataset.verdict === verd;
      const okT = tst === '' || tr.dataset.tested === tst;
      const vis = okQ && okS && okV && okT;
      tr.hidden = !vis;
      if (vis) shown += 1;
    }
    if (emptyRow) emptyRow.hidden = shown > 0;
    if (counter) counter.textContent = '显示 ' + shown + ' / ' + rows.length + ' 个因子';
    syncCards();
  };

  if (qInput) qInput.addEventListener('input', applyFilter);
  if (srcSel) srcSel.addEventListener('change', applyFilter);
  if (verdSel) verdSel.addEventListener('change', applyFilter);
  if (testedSel) testedSel.addEventListener('change', applyFilter);
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      if (qInput) qInput.value = '';
      if (srcSel) srcSel.value = '';
      if (verdSel) verdSel.value = '';
      if (testedSel) testedSel.value = '';
      applyFilter();
    });
  }
  for (const card of cards) {
    card.addEventListener('click', () => {
      if (!verdSel) return;
      const v = card.dataset.verdictCard || '';
      verdSel.value = verdSel.value === v ? '' : v;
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
      if (ea && eb) {
        return (a.getAttribute('data-sort-factor_id') || '').localeCompare(b.getAttribute('data-sort-factor_id') || '');
      }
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
      if (cmp !== 0) return cmp;
      return (a.getAttribute('data-sort-factor_id') || '').localeCompare(b.getAttribute('data-sort-factor_id') || '');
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
      if (ev.key === 'Enter' || ev.key === ' ') {
        ev.preventDefault();
        sortByHeader(th);
      }
    });
  }

  applyFilter();
})();
""".strip()


def _fmt_short_dt(raw: str) -> str:
    if not raw:
        return "—"
    try:
        dt = datetime.fromisoformat(raw)
        aware = dt.astimezone(SHANGHAI) if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)
        return aware.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return raw[:16]


def render_factor_index_html(view: FactorIndexView) -> str:
    """将单因子研究总索引只读视图渲染为离线单文件脱敏 HTML（零外链，内联筛选与表头排序）。"""
    vc = view.verdict_counts
    src_breakdown = f"私有 {view.private_count} · 公开 {view.public_count}"
    if view.archived_count > 0:
        src_breakdown += f" · 已归档 {view.archived_count}"

    untested_sub = "已注册待研究"
    if vc.get("unrated", 0) > 0:
        untested_sub += f"（另含历史未定级 {vc['unrated']}）"

    summary_cards_html = (
        '<div class="env-grid">'
        f'<div class="env"><div class="v">{view.total_factors}</div>'
        f'<div class="k">总因子数（{_esc(src_breakdown)}）</div></div>'
        f'<div class="env gold"><div class="v">{view.tested_count} <small>/ {view.total_factors}</small></div>'
        f'<div class="k">已完成单因子回测（共 {view.total_studies_count} 次记录 · 已导报告 {view.with_report_count} 份）</div></div>'
        f'<div class="env pass" data-verdict-card="pass" title="点击按 pass 筛选"><div class="v">{vc.get("pass", 0)}</div>'
        '<div class="k">合格留存（pass）</div></div>'
        f'<div class="env watch" data-verdict-card="watch" title="点击按 watch 筛选"><div class="v">{vc.get("watch", 0)}</div>'
        '<div class="k">观察待定（watch）</div></div>'
        f'<div class="env gold" data-verdict-card="filter_only" title="点击按 filter_only 筛选"><div class="v">{vc.get("filter_only", 0)}</div>'
        '<div class="k">仅作排雷（filter_only）</div></div>'
        f'<div class="env reject" data-verdict-card="reject" title="点击按 reject 筛选"><div class="v">{vc.get("reject", 0)}</div>'
        '<div class="k">淘汰（reject）</div></div>'
        f'<div class="env muted-card" data-verdict-card="untested" title="点击按未测试筛选"><div class="v">{vc.get("untested", 0)}</div>'
        f'<div class="k">未测试（{_esc(untested_sub)}）</div></div>'
        '</div>'
    )

    tr_list: list[str] = []
    for row in view.rows:
        src_lbl, src_cls = _SOURCE_META[row.visibility]
        v_short, v_cls, v_rank = _INDEX_VERDICT_BADGE[row.verdict]
        ver_unit = " · ".join(
            part
            for part in (
                f"v{row.version}" if row.version else "",
                row.unit,
                f"预热{row.warmup_days}日" if row.warmup_days is not None else "",
            )
            if part
        )
        factor_cell = (
            f'<td><code>{_esc(row.factor_id)}</code>'
            f'<div class="sub-note"><b>{_esc(row.factor_name)}</b>'
            f'{(" · " + _esc(ver_unit)) if ver_unit else ""}</div></td>'
        )
        source_cell = f'<td><span class="badge {src_cls}">{_esc(src_lbl)}</span></td>'
        verdict_cell = (
            f'<td><span class="badge {v_cls}" title="{_esc(row.verdict_label)}">{_esc(v_short)}</span>'
            f'<div class="sub-note">{_esc(row.verdict)}</div></td>'
        )
        dir_cell = (
            f'<td class="num"><b>{row.direction:+d}</b></td>'
            if row.direction is not None
            else '<td class="num muted">—</td>'
        )
        ic_sub = (
            f'<div class="sub-note">ICIR {_esc(_fmt_num(row.test_icir, 3, signed=True))}</div>'
            if row.test_icir is not None
            else ""
        )
        ic_cell = f'<td class="num"><b>{_esc(_fmt_num(row.test_rank_ic, 4, signed=True))}</b>{ic_sub}</td>'
        t_cell = f'<td class="num"><b>{_esc(_fmt_num(row.test_t_nw, 2, signed=True))}</b></td>'

        ex_sub_parts: list[str] = []
        if row.oos_1x_ir is not None:
            ex_sub_parts.append(f"IR {_fmt_num(row.oos_1x_ir, 2, signed=True)}")
        if row.oos_2x_excess_ann_pct is not None:
            ex_sub_parts.append(f"2x {_fmt_num(row.oos_2x_excess_ann_pct, 1, signed=True, suffix='%')}")
        ex_sub = f'<div class="sub-note">{_esc(" · ".join(ex_sub_parts))}</div>' if ex_sub_parts else ""
        ex_cell = f'<td class="num">{_fmt_pct_span(row.oos_1x_excess_ann_pct)}{ex_sub}</td>'

        if row.tested:
            sid_short = row.latest_study_id or "—"
            time_cell = (
                f'<td><span class="small">{_esc(_fmt_short_dt(row.latest_created_at))}</span>'
                f'<div class="sub-note"><code>{_esc(sid_short)}</code> · 共 {row.study_count} 次</div></td>'
            )
        else:
            time_cell = '<td class="muted">—<div class="sub-note">尚无研究记录</div></td>'

        if row.report_filename is not None:
            rep_cell = (
                f'<td><a class="report-link" href="{_esc(row.report_filename)}">查看报告</a>'
                f'<div class="sub-note"><code>{_esc(row.report_filename)}</code></div></td>'
            )
        elif row.tested:
            rep_cell = '<td><span class="badge b-muted">未导出报告</span></td>'
        else:
            rep_cell = '<td class="muted">—</td>'

        search_blob = " ".join(
            part
            for part in (
                row.factor_id,
                row.factor_name,
                row.latest_study_id or "",
                row.verdict,
                row.verdict_short_label,
                row.verdict_label,
                row.source_label,
                row.visibility,
                row.description,
            )
            if part
        )
        sort_abs_ic = f"{abs(row.test_rank_ic):.8f}" if row.test_rank_ic is not None else ""
        sort_abs_t = f"{abs(row.test_t_nw):.8f}" if row.test_t_nw is not None else ""
        sort_oos_ex = f"{row.oos_1x_excess_ann_pct:.8f}" if row.oos_1x_excess_ann_pct is not None else ""

        tr_list.append(
            f'<tr data-factor-row="1" '
            f'data-search="{_esc(search_blob)}" '
            f'data-source="{_esc(row.visibility)}" '
            f'data-verdict="{_esc(row.verdict)}" '
            f'data-tested="{"tested" if row.tested else "untested"}" '
            f'data-sort-factor_id="{_esc(row.factor_id)}" '
            f'data-sort-verdict_rank="{v_rank}" '
            f'data-sort-abs_ic="{sort_abs_ic}" '
            f'data-sort-abs_t_nw="{sort_abs_t}" '
            f'data-sort-oos_excess="{sort_oos_ex}" '
            f'data-sort-tested_at="{_esc(row.latest_created_at)}" '
            f'data-sort-study_count="{row.study_count}">'
            f'{factor_cell}{source_cell}{verdict_cell}{dir_cell}{ic_cell}{t_cell}{ex_cell}{time_cell}{rep_cell}'
            "</tr>"
        )

    tr_list.append(
        '<tr id="index-empty-row" hidden>'
        '<td colspan="9"><div class="empty">当前筛选条件下无匹配因子，可点击“清空筛选”恢复全部列表。</div></td>'
        "</tr>"
    )

    unrated_opt = (
        '<option value="unrated">历史未定级 (unrated)</option>'
        if vc.get("unrated", 0) > 0
        else ""
    )
    archived_opt = (
        '<option value="archived">已归档/未注册</option>'
        if view.archived_count > 0
        else ""
    )

    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        "<title>单因子研究总索引 · 离线脱敏版</title>\n"
        f"<style>\n{_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        '<header class="hero v-watch">\n'
        '  <div class="brand">单因子研究报告体系 '
        '<span class="pill pill-verdict">总索引 · 自动同步</span> '
        '<span class="pill pill-safe">离线零外链 · 已脱敏 · 隔离研究区</span></div>\n'
        "  <h1>单因子研究总索引</h1>\n"
        f'  <div class="meta">'
        f'数据来源：标准因子注册表（{_esc(src_breakdown)}） + 标准研究库 <code>factor_studies</code>（共 <b>{view.total_studies_count}</b> 条记录）<br>'
        f'索引刷新时间：<b>{_esc(_fmt_dt_str(view.generated_at))}</b>　|　'
        f'已完成研究：<b>{view.tested_count} / {view.total_factors}</b>　|　'
        f'已关联复盘报告：<b>{view.with_report_count}</b> 份'
        "</div>\n"
        "</header>\n"
        f"{summary_cards_html}\n"
        '<section id="sec-factor-index">\n'
        '  <h2><span class="num">1</span>全部因子研究状态与复盘报告总表</h2>\n'
        '  <p class="lead">按因子聚合展示最新一次七步单因子研究的核心样本外（Test）指标与定性评级；'
        '已注册但尚未回测的因子明确标注为“未测试”，已从注册表移除的历史研究保留标注为“已归档/未注册”。点击表头可按指标排序。</p>\n'
        '  <div class="toolbar">\n'
        '    <label class="filter-lbl" for="index-search">检索</label>\n'
        '    <input id="index-search" type="search" placeholder="输入 factor_id / 中文名 / study_id">\n'
        '    <select id="index-source" aria-label="来源筛选">\n'
        '      <option value="">全部来源</option>\n'
        '      <option value="private">私有因子</option>\n'
        '      <option value="public">公开因子</option>\n'
        f'      {archived_opt}\n'
        '    </select>\n'
        '    <select id="index-verdict" aria-label="评级筛选">\n'
        '      <option value="">全部评级</option>\n'
        '      <option value="pass">合格留存 (pass)</option>\n'
        '      <option value="watch">观察待定 (watch)</option>\n'
        '      <option value="filter_only">仅作排雷 (filter_only)</option>\n'
        '      <option value="reject">淘汰 (reject)</option>\n'
        f'      {unrated_opt}\n'
        '      <option value="untested">未测试 (untested)</option>\n'
        '    </select>\n'
        '    <select id="index-tested" aria-label="回测状态筛选">\n'
        '      <option value="">全部回测状态</option>\n'
        '      <option value="tested">已回测</option>\n'
        '      <option value="untested">未测试</option>\n'
        '    </select>\n'
        '    <button type="button" class="btn-reset" id="index-reset">清空筛选</button>\n'
        f'    <span class="count-pill" id="index-count">显示 {view.total_factors} / {view.total_factors} 个因子</span>\n'
        '  </div>\n'
        '  <div class="table-wrap">\n'
        '    <table id="factor-index-table">\n'
        '      <thead><tr>\n'
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="factor_id" data-sort-type="str" data-default-dir="asc">因子 <span class="sort-ind">↕</span></th>\n'
        '        <th>来源</th>\n'
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="verdict_rank" data-sort-type="num" data-default-dir="asc">定性评级 <span class="sort-ind">↕</span></th>\n'
        '        <th class="num">方向</th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="abs_ic" data-sort-type="num" data-default-dir="desc" title="点击按 |OOS RankIC| 排序">OOS RankIC (H20) <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="abs_t_nw" data-sort-type="num" data-default-dir="desc" title="点击按 |Newey-West t_nw| 排序">OOS t_nw <span class="sort-ind">↕</span></th>\n'
        '        <th class="num sortable" tabindex="0" aria-sort="none" data-sort-key="oos_excess" data-sort-type="num" data-default-dir="desc" title="点击按 OOS 1x 年化超额排序">OOS 1x 年化超额 <span class="sort-ind">↕</span></th>\n'
        '        <th class="sortable" tabindex="0" aria-sort="none" data-sort-key="tested_at" data-sort-type="str" data-default-dir="desc" title="点击按最新研究时间排序">最新研究 / 次数 <span class="sort-ind">↕</span></th>\n'
        '        <th>复盘报告</th>\n'
        '      </tr></thead>\n'
        f'      <tbody>{"".join(tr_list)}</tbody>\n'
        '    </table>\n'
        '  </div>\n'
        "</section>\n"
        "<footer>"
        "本索引页为纯单文件离线 HTML（零外链），严格只读标准因子注册表与隔离研究库自动生成；"
        "不联网拉取行情、不重算因子、不包含本机绝对路径/凭据密钥与账本绝对金额。<br>"
        f"索引文件 <code>{DEFAULT_FACTOR_INDEX_FILENAME}</code> · 刷新时间 {_esc(_fmt_dt_str(view.generated_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_INDEX_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def export_factor_index(
    settings: Settings,
    *,
    registered_factors: Sequence[Mapping[str, Any]] | None = None,
    studies: Sequence[Mapping[str, Any]] | None = None,
    output_path: str | Path | None = None,
    now: datetime | None = None,
) -> ExportedFactorIndex:
    """聚合标准因子注册表与已落盘研究库，脱敏自检并原子重写 `data/research/reports/index.html`。"""
    default_rep_dir = _default_factor_reports_dir(settings)
    if output_path is not None:
        dest = Path(output_path).expanduser().resolve()
        if _paths_overlap(dest, SOURCE_ROOT):
            raise ReportError(f"隔离红线拦截：严禁将因子总索引写入源码仓库: {dest.name}")
    else:
        dest = default_rep_dir / DEFAULT_FACTOR_INDEX_FILENAME

    eff_factors = registered_factors
    eff_studies = studies
    if eff_factors is None or eff_studies is None:
        if _FACTOR_INDEX_DATA_PROVIDER is None:
            raise ReportError(
                "未提供因子或研究列表且未注册索引数据提供者，请传入 registered_factors/studies 或先导入 research 模块"
            )
        prov_factors, prov_studies = _FACTOR_INDEX_DATA_PROVIDER(settings)
        if eff_factors is None:
            eff_factors = prov_factors
        if eff_studies is None:
            eff_studies = prov_studies

    ctx = build_sanitize_context(settings, include_account_amounts=False)
    view = build_factor_index_view(
        eff_factors,
        eff_studies,
        default_rep_dir,
        ctx=ctx,
        now=now,
    )
    html_text = render_factor_index_html(view)
    html_leaks = find_leaks(html_text, ctx)
    if html_leaks:
        raise ReportError("因子总索引脱敏自检未通过，已中止导出: " + "；".join(html_leaks))

    _atomic_write_text(dest, html_text)
    return ExportedFactorIndex(
        html_path=dest,
        html_filename=dest.name,
        generated_at=view.generated_at,
        total_factors=view.total_factors,
        public_count=view.public_count,
        private_count=view.private_count,
        archived_count=view.archived_count,
        tested_count=view.tested_count,
        untested_count=view.untested_count,
        with_report_count=view.with_report_count,
        total_studies_count=view.total_studies_count,
        verdict_counts=dict(view.verdict_counts),
        view=view,
        leaks=(),
    )


def export_factor_report(
    settings: Settings,
    payload: Mapping[str, Any],
    *,
    source_kind: str = "study",
    compare_payloads: Sequence[Mapping[str, Any]] = (),
    output_path: str | Path | None = None,
    overwrite: bool = False,
    now: datetime | None = None,
    refresh_index: bool = True,
    index_registered_factors: Sequence[Mapping[str, Any]] | None = None,
    index_studies: Sequence[Mapping[str, Any]] | None = None,
) -> ExportedFactorReport:
    """渲染、执行强制零泄漏自检并原子落盘单因子研究复盘 HTML 报告，默认自动刷新总索引 `index.html`。"""
    if source_kind not in ("study", "experiment"):
        raise ReportError(f"source_kind 必须为 'study' 或 'experiment': {source_kind!r}")

    ctx = build_sanitize_context(settings, include_account_amounts=False)
    if source_kind == "study":
        view = build_factor_report_view_from_study(
            payload,
            compare_studies=compare_payloads,
            ctx=ctx,
            now=now,
        )
    else:
        view = build_factor_report_view_from_experiment(
            payload,
            compare_studies=compare_payloads,
            ctx=ctx,
            now=now,
        )

    dest = _allocate_factor_report_path(
        settings,
        view.report_id,
        output_path=output_path,
        overwrite=overwrite,
    )
    will_refresh_index = bool(
        refresh_index
        and (
            index_registered_factors is not None
            or index_studies is not None
            or _FACTOR_INDEX_DATA_PROVIDER is not None
        )
    )
    html_text = render_factor_report_html(view)
    chat_summary = render_factor_chat_summary(
        view,
        report_filename=dest.name,
        index_filename=DEFAULT_FACTOR_INDEX_FILENAME if will_refresh_index else None,
    )

    html_leaks = find_leaks(html_text, ctx)
    summary_leaks = find_leaks(chat_summary, ctx)
    all_leaks = [*(f"HTML: {m}" for m in html_leaks), *(f"摘要: {m}" for m in summary_leaks)]
    if all_leaks:
        raise ReportError("单因子复盘报告脱敏自检未通过，已中止导出: " + "；".join(all_leaks))

    _atomic_write_text(dest, html_text)

    index_exported: ExportedFactorIndex | None = None
    if will_refresh_index:
        # 无论 output_path 是否在外部路径，总索引始终只刷新默认 data/research/reports/index.html，不污染外部目录
        index_exported = export_factor_index(
            settings,
            registered_factors=index_registered_factors,
            studies=index_studies,
            now=now,
        )

    return ExportedFactorReport(
        report_id=view.report_id,
        source_kind=view.source_kind,
        factor_id=view.factor_id,
        verdict=view.verdict,
        verdict_label=view.verdict_label,
        html_path=dest,
        html_filename=dest.name,
        chat_summary=chat_summary,
        view=view,
        leaks=(),
        index_html_path=index_exported.html_path if index_exported is not None else None,
        index_html_filename=index_exported.html_filename if index_exported is not None else None,
    )
