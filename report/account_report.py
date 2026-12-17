"""主入口二·第二层：单策略累计前向模拟盘报告生成器（纯标准库单文件离线 HTML，零外链）。

设计约束：
- 严格遵守 report/ 单向依赖红线：仅依赖 core、ledger（只读接口）与 report 内部模块；
- 落盘于 `<private>/reports/accounts/<strategy_id>__v<version>.html`，绝不触碰对外公开静态站边界；
- 明确标注「本机自查版 · 含绝对资金与持仓明细 · 严禁直接对外发布」，仍严格执行零密钥与零本机路径泄漏自检。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import html
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI, now_shanghai
from ledger import (
    OBSERVATION_DISCLAIMER,
    AccountSnapshot,
    AccountState,
    LedgerEvent,
    ObservationRecord,
    account_id_for,
    get_all_latest_observations,
    list_accounts,
    list_runs,
    load_account,
    load_account_events,
    load_nav_history,
    load_run,
)
from report.backtest_report import (
    find_latest_backtest_links_by_strategy,
    get_benchmark_bars_provider,
    get_strategy_meta_from_provider,
)
from report.builder import ACCOUNT_DISCLAIMER, STAGE_LABELS
from report.charts import (
    CHART_INTERACTIVE_CSS,
    CHART_SYNC_SCRIPT,
    render_line_chart_svg,
)
from report.html_renderer import EVENT_TYPE_LABELS
from report.report_index import (
    META_ACCOUNT_ID_NAME,
    extract_html_meta,
    load_report_index,
    record_account_report,
    resolve_account_report_target_path,
    scan_account_report_paths,
    scan_account_reports,
    scan_run_reports,
    short_batch_id,
)
from report.sanitize import (
    ReportError,
    build_sanitize_context,
    find_leaks,
    sanitize_account_event_text,
    sanitize_text,
)
from report.site_export import (
    _SITE_CSS,
    STANDARD_OBSERVATION_HORIZONS,
    _aggregate_observations,
    _atomic_write_text,
    _render_bucket_bars,
    compute_max_drawdown_pct,
)
from report.site_nav import (
    SITE_NAV_CSS,
    rel_href,
    render_site_nav,
    resolve_category_display,
    site_nav_hrefs,
)

PRIVATE_ACCOUNT_REPORT_DISCLAIMER = (
    "本机自查版 · 含绝对资金与持仓明细 · 严禁直接对外发布。"
    "全部账本数据均为本地前向模拟扣费记录，非真实券商资金，系统永不自动实盘下单。"
)
_REPORT_REV_RE = re.compile(r"^(?P<run_id>.+?)(?:_r(?P<rev>\d+))?\.html$")

# 模拟盘默认叠加宽基价格指数（与当日日线同步更新，不依赖常滞后 1 日的 .CSI 全收益指数）
PAPER_BENCHMARK_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    # (board_code, short_name, color, default_visible_on_dashboard)
    ("000852.SH", "中证1000", "#2563eb", True),
    ("000300.SH", "沪深300", "#64748b", False),
)


def _opt_pos_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if (math.isfinite(fv) and fv > 0.0) else None


def _resolve_paper_primary_benchmark_code(meta_map: Mapping[str, Any] | None) -> str:
    if isinstance(meta_map, Mapping):
        params = meta_map.get("params")
        if isinstance(params, Mapping):
            raw = str(params.get("benchmark_index") or "").strip().upper()
            if raw.startswith(("000300", "H00300")):
                return "000300.SH"
    return "000852.SH"


def align_paper_benchmark_curves(
    settings: Settings,
    target_days: Sequence[str],
    *,
    strategy_nav_by_day: Mapping[str, float] | None = None,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    primary_code: str = "000852.SH",
    specs: Sequence[tuple[str, str, str, bool]] = PAPER_BENCHMARK_SPECS,
) -> dict[str, Any]:
    """按目标交易日序列对齐并归一化本地宽基基准收盘价（严格只读回调，缺数绝不填零）。

    - 仅当 `target_days` 满 2 个交易日时尝试对齐基准；
    - 优先使用调用方显式传入的 `benchmark_bars_by_code`，否则复用 `get_benchmark_bars_provider()`；
    - 若本地缺失指数日线或有效对齐点数不足 2 日，优雅降级不画并在 `missing_benchmarks` 中显式登记。
    """
    ordered_days = sorted({str(d).strip() for d in target_days if str(d).strip()})
    if len(ordered_days) < 2:
        return {
            "status": "insufficient_days",
            "primary_code": primary_code,
            "timeline_start": ordered_days[0] if ordered_days else None,
            "timeline_end": ordered_days[-1] if ordered_days else None,
            "curves": [],
            "missing_benchmarks": [],
        }

    start_d = ordered_days[0]
    end_d = ordered_days[-1]
    raw_bars: Mapping[str, Sequence[Mapping[str, Any]]] | None = benchmark_bars_by_code
    if raw_bars is None:
        provider = get_benchmark_bars_provider()
        if provider is not None:
            codes = [code for code, _, _, _ in specs]
            try:
                raw_bars = provider(settings, codes, start_d, end_d)
            except Exception:  # noqa: BLE001
                raw_bars = None

    bars_upper: dict[str, Sequence[Mapping[str, Any]]] = {}
    if isinstance(raw_bars, Mapping):
        for k, v in raw_bars.items():
            key_u = str(k).strip().upper()
            if key_u and isinstance(v, Sequence):
                bars_upper[key_u] = v

    ordered_specs = list(specs)
    # 主基准排首位，便于摘要卡与 Tooltip 首行展示
    ordered_specs.sort(key=lambda item: 0 if item[0].upper() == primary_code.upper() else 1)

    curves: list[dict[str, Any]] = []
    missing_benchmarks: list[dict[str, str]] = []
    for code, short_name, color, default_vis_dash in ordered_specs:
        rows = bars_upper.get(code.upper())
        close_by_day: dict[str, float] = {}
        if rows:
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                td = str(row.get("trade_date") or "").strip()
                fv = _opt_pos_float(row.get("close"))
                if td and fv is not None:
                    close_by_day[td] = fv
        aligned_days = [d for d in ordered_days if d in close_by_day]
        if len(aligned_days) < 2:
            missing_benchmarks.append({"board_code": code, "name": short_name})
            continue
        base_day = aligned_days[0]
        last_day = aligned_days[-1]
        base_close = close_by_day[base_day]
        norm_pts = [(d, round(close_by_day[d] / base_close, 6)) for d in aligned_days]
        bench_ret_pct = round((norm_pts[-1][1] - 1.0) * 100.0, 2)
        is_start_aligned = base_day == start_d
        is_end_aligned = last_day == end_d

        strat_period_ret_pct: float | None = None
        excess_ret_pct: float | None = None
        if strategy_nav_by_day is not None:
            strat_end = strategy_nav_by_day.get(last_day)
            strat_start = strategy_nav_by_day.get(base_day)
            if strat_end is not None:
                if is_start_aligned:
                    strat_period_ret_pct = round((strat_end - 1.0) * 100.0, 2)
                    excess_ret_pct = round((strat_end - norm_pts[-1][1]) * 100.0, 2)
                elif strat_start is not None and strat_start > 0.0:
                    strat_period_ret_pct = round((strat_end / strat_start - 1.0) * 100.0, 2)
                    excess_ret_pct = round(strat_period_ret_pct - bench_ret_pct, 2)

        curves.append(
            {
                "board_code": code,
                "name": short_name,
                "color": color,
                "is_primary": code.upper() == primary_code.upper(),
                "default_visible_dashboard": default_vis_dash,
                "start_day": base_day,
                "end_day": last_day,
                "is_start_aligned": is_start_aligned,
                "is_end_aligned": is_end_aligned,
                "bench_return_pct": bench_ret_pct,
                "strat_period_return_pct": strat_period_ret_pct,
                "excess_return_pct": excess_ret_pct,
                "points": norm_pts,
            }
        )

    if curves and not missing_benchmarks:
        status = "ok"
    elif curves and missing_benchmarks:
        status = "partial"
    else:
        status = "missing"

    return {
        "status": status,
        "primary_code": primary_code,
        "timeline_start": start_d,
        "timeline_end": end_d,
        "curves": curves,
        "missing_benchmarks": missing_benchmarks,
    }


def default_account_reports_dir(settings: Settings) -> Path:
    """返回默认单策略累计模拟盘报告目录 `<reports_dir>/<accounts_subdir>`。"""
    cfg = settings.report_display_config()
    return (settings.path("reports") / Path(*cfg.accounts_subdir.split("/"))).expanduser().resolve()


def scan_account_report_files(
    accounts_dir: Path,
    *,
    reports_dir: Path | None = None,
) -> dict[str, str]:
    """扫描账户累计报告目录，优先读取 `.report_index.json`，缺失时回退 `<meta>` 与传统 `{account_id}.html`。"""
    res_acc = accounts_dir.expanduser().resolve()
    eff_reports = (reports_dir or res_acc.parent).expanduser().resolve()
    out: dict[str, str] = {}
    if eff_reports.is_dir():
        rel_from_reports = scan_account_reports(eff_reports, accounts_dir=res_acc)
        for aid, rel_r in rel_from_reports.items():
            target = (eff_reports / rel_r).resolve()
            if res_acc in target.parents:
                rel_a = rel_href(res_acc, target)
                if rel_a and not rel_a.startswith("../"):
                    out[aid] = rel_a
    if res_acc.is_dir():
        for entry in sorted(res_acc.iterdir(), key=lambda p: p.name):
            if not entry.is_file() or entry.name.startswith(".") or entry.suffix.lower() != ".html":
                continue
            meta_aid = extract_html_meta(entry, META_ACCOUNT_ID_NAME)
            aid = meta_aid or entry.stem
            if aid and aid not in out:
                out[aid] = entry.name
    return out


def _scan_run_report_filenames(
    reports_dir: Path,
    *,
    accounts_dir: Path | None = None,
) -> dict[str, str]:
    return scan_run_reports(reports_dir, accounts_dir=accounts_dir)


def _ensure_tz(dt: datetime | None) -> datetime:
    cur = dt or now_shanghai()
    return cur if cur.tzinfo is not None else cur.replace(tzinfo=SHANGHAI)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_yuan(cents: int | None, *, signed: bool = False) -> str:
    if cents is None:
        return "—"
    yuan = cents / 100.0
    return f"{yuan:+,.2f} 元" if signed else f"{yuan:,.2f} 元"


def _fmt_price(val: float | None) -> str:
    return "—" if val is None else f"{val:.2f}"


def _fmt_pct_span(val: float | None, *, digits: int = 2, signed: bool = True) -> str:
    if val is None:
        return '<span class="muted">—</span>'
    cls = "up" if val > 0 else ("down" if val < 0 else "muted")
    fmt = f"{val:+.{digits}f}%" if signed else f"{val:.{digits}f}%"
    return f'<span class="{cls}">{fmt}</span>'


def _fmt_dt(dt_str: str | None) -> str:
    if not dt_str:
        return "—"
    try:
        dt = datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=SHANGHAI)
        return dt.astimezone(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return dt_str[:19]


@dataclass(frozen=True)
class ExportedAccountReport:
    """导出的单策略累计模拟盘离线 HTML 报告结果。"""

    account_id: str
    strategy_id: str
    strategy_version: str
    html_path: Path
    html_filename: str
    generated_at: datetime
    positions_count: int
    trades_count: int
    runs_count: int
    rel_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为摘要字典。"""
        return {
            "account_id": self.account_id,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "html_path": str(self.html_path),
            "html_filename": self.html_filename,
            "rel_path": self.rel_path or f"reports/accounts/{self.html_filename}",
            "generated_at": self.generated_at.isoformat(),
            "positions_count": self.positions_count,
            "trades_count": self.trades_count,
            "runs_count": self.runs_count,
        }


def build_account_report_data(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    *,
    now: datetime | None = None,
    strategy_meta: Mapping[str, Any] | None = None,
    latest_backtest: Mapping[str, Any] | None = None,
    latest_backtest_resolved: bool = False,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    run_report_map: Mapping[str, str] | None = None,
    report_dir: Path | None = None,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """只读聚合单个策略版本自上线以来的完整前向模拟档案、持仓、成交、观察复盘与历史操作单。"""
    now_dt = _ensure_tz(now)
    ctx = build_sanitize_context(settings, include_account_amounts=True)
    state: AccountState = load_account(settings, strategy_id, strategy_version)
    nav_snaps: list[AccountSnapshot] = sorted(
        load_nav_history(settings, strategy_id, strategy_version),
        key=lambda s: s.trading_day,
    )
    events: list[LedgerEvent] = load_account_events(settings, strategy_id, strategy_version)

    reports_dir = settings.path("reports").expanduser().resolve()
    default_acc_dir = default_account_reports_dir(settings)
    eff_acc_dir = (report_dir or default_acc_dir).expanduser().resolve()
    eff_run_report_map = (
        run_report_map
        if run_report_map is not None
        else _scan_run_report_filenames(reports_dir, accounts_dir=default_acc_dir)
    )

    all_runs = [
        r
        for r in list_runs(settings, strategy_id=strategy_id)
        if str(r.get("strategy_version") or "") == str(strategy_version)
    ]
    obs_by_run = get_all_latest_observations(
        settings,
        run_ids=[str(r["run_id"]) for r in all_runs],
    )

    prov_meta = strategy_meta
    if prov_meta is None:
        all_meta = get_strategy_meta_from_provider(settings)
        prov_meta = all_meta.get(strategy_id) if isinstance(all_meta, Mapping) else None
    meta_map = prov_meta if isinstance(prov_meta, Mapping) else {}

    strategy_name = sanitize_text(str(meta_map.get("name") or strategy_id), ctx)
    stock_names: dict[str, str] = {}
    run_rows: list[dict[str, Any]] = []
    obs_all: list[ObservationRecord] = []
    obs_run_ids: set[str] = set()

    for row in all_runs:
        rid = str(row["run_id"])
        stage = str(row["stage"])
        obs_recs = obs_by_run.get(rid, ())
        if obs_recs:
            obs_all.extend(obs_recs)
            obs_run_ids.add(rid)
        plan_loaded = None
        try:
            plan_loaded = load_run(settings, rid).plan
        except Exception:  # noqa: BLE001
            plan_loaded = None
        if plan_loaded is not None:
            if plan_loaded.strategy_name and strategy_name == strategy_id:
                strategy_name = sanitize_text(plan_loaded.strategy_name, ctx)
            for cand in plan_loaded.candidates:
                if cand.name and cand.symbol not in stock_names:
                    stock_names[cand.symbol] = sanitize_text(cand.name, ctx)
        cands = plan_loaded.candidates if plan_loaded is not None else []
        rep_fn = eff_run_report_map.get(rid)
        rep_href = rel_href(eff_acc_dir, reports_dir / rep_fn) if rep_fn else None
        run_rows.append(
            {
                "run_id": rid,
                "stage": stage,
                "stage_label": STAGE_LABELS.get(stage, stage),
                "as_of_date": str(row["as_of_date"]),
                "archived_at": str(row["archived_at"]),
                "retrospective": bool(row.get("retrospective")),
                "candidates_count": len(cands),
                "consider_count": sum(1 for c in cands if c.action == "consider"),
                "watch_count": sum(1 for c in cands if c.action == "watch"),
                "skip_count": sum(1 for c in cands if c.action == "skip"),
                "insufficient_count": sum(1 for c in cands if c.action == "insufficient_evidence"),
                "gap_count": len(plan_loaded.gaps) if plan_loaded is not None else 0,
                "report_filename": rep_fn,
                "report_href": rep_href,
            }
        )

    cat_code, cat_label, _ = resolve_category_display(
        meta_map.get("category"),
        custom_labels=settings.strategy_category_labels(),
    )
    cat_label = sanitize_text(cat_label, ctx)

    bt_info = latest_backtest
    if bt_info is None and not latest_backtest_resolved:
        bt_links = find_latest_backtest_links_by_strategy(
            settings,
            from_dir=eff_acc_dir,
            backtests=backtests,
            multifactor_studies=multifactor_studies,
        )
        bt_info = bt_links.get(strategy_id)

    total_comm_cents = sum(ev.commission_cents for ev in events)
    total_tax_cents = sum(ev.stamp_tax_cents for ev in events)
    total_slip_cents = sum(ev.slippage_cents for ev in events)
    total_fees_cents = total_comm_cents + total_tax_cents + total_slip_cents
    filled_buys = sum(1 for ev in events if ev.event_type == "order_filled" and ev.side == "buy")
    filled_sells = sum(1 for ev in events if ev.event_type == "order_filled" and ev.side == "sell")
    rejected_count = sum(1 for ev in events if ev.event_type == "order_rejected")
    cost_basis_total_cents = sum(pos.cost_basis_cents for pos in state.positions.values())
    locked_positions_count = sum(1 for pos in state.positions.values() if pos.locked_today_shares > 0)

    latest_nav = nav_snaps[-1] if nav_snaps else None
    has_unsettled = bool(
        state.last_trading_day
        and (latest_nav is None or state.last_trading_day > latest_nav.trading_day)
        and (filled_buys > 0 or filled_sells > 0)
    )
    launch_days = [d for d in (*(s.trading_day for s in nav_snaps), *(ev.trading_day for ev in events if ev.trading_day)) if d]
    launch_day = min(launch_days) if launch_days else None

    if len(state.positions) > 0:
        activity_status = ("active_holding", "持仓运行中")
    elif (filled_buys + filled_sells) > 0:
        activity_status = ("active_traded", "有成交 · 当前空仓")
    else:
        activity_status = ("idle", "空仓观察归档")

    positions_rows: list[dict[str, Any]] = []
    for sym, pos in sorted(state.positions.items()):
        weight_pct = (
            round(pos.cost_basis_cents * 100.0 / state.initial_cash_cents, 2)
            if state.initial_cash_cents > 0
            else None
        )
        positions_rows.append(
            {
                "symbol": sym,
                "stock_name": stock_names.get(sym, "—"),
                "total_shares": pos.total_shares,
                "sellable_shares": pos.sellable_shares,
                "locked_today_shares": pos.locked_today_shares,
                "avg_cost_yuan": round(pos.avg_cost_cents / 100.0, 2),
                "cost_basis_cents": pos.cost_basis_cents,
                "cost_weight_pct": weight_pct,
                "first_buy_day": pos.first_buy_day,
                "last_buy_day": pos.last_buy_day,
            }
        )

    trade_rows: list[dict[str, Any]] = []
    for ev in reversed(events):
        if ev.event_type not in ("order_filled", "order_rejected"):
            continue
        fees_cents = ev.commission_cents + ev.stamp_tax_cents + ev.slippage_cents
        raw_detail = ev.reject_reason if ev.event_type == "order_rejected" else ev.note
        detail = sanitize_account_event_text(ev.event_type, ev.reject_code, raw_detail, ctx) or ""
        rep_fn = eff_run_report_map.get(ev.run_id) if ev.run_id else None
        rep_href = rel_href(eff_acc_dir, reports_dir / rep_fn) if rep_fn else None
        trade_rows.append(
            {
                "trading_day": ev.trading_day,
                "timestamp": ev.timestamp.isoformat(),
                "event_type": ev.event_type,
                "event_label": EVENT_TYPE_LABELS.get(ev.event_type, ev.event_type),
                "side": ev.side or "",
                "symbol": ev.symbol or "—",
                "stock_name": stock_names.get(ev.symbol or "", "—") if ev.symbol else "—",
                "requested_shares": ev.requested_shares,
                "filled_shares": ev.filled_shares,
                "raw_price": ev.raw_price,
                "gross_cents": ev.gross_cents,
                "fees_cents": fees_cents,
                "net_cash_delta_cents": ev.net_cash_delta_cents,
                "realized_pnl_delta_cents": ev.realized_pnl_delta_cents,
                "reject_code": ev.reject_code,
                "detail": detail,
                "run_id": ev.run_id,
                "report_href": rep_href,
            }
        )

    nav_points = [
        {
            "trading_day": snap.trading_day,
            "total_return_pct": snap.total_return_pct,
            "equity_cents": snap.equity_cents,
            "cash_cents": snap.cash_cents,
            "market_value_cents": snap.market_value_cents,
            "realized_pnl_cents": snap.realized_pnl_cents,
            "unrealized_pnl_cents": snap.unrealized_pnl_cents,
            "missing_price_symbols": list(snap.missing_price_symbols),
        }
        for snap in nav_snaps
    ]

    obs_summary = _aggregate_observations(
        obs_all,
        runs_with_obs_count=len(obs_run_ids),
        total_runs_count=len(all_runs),
    )

    nav_days = [p["trading_day"] for p in nav_points]
    strat_nav_by_day = {
        p["trading_day"]: round(1.0 + float(p["total_return_pct"]) / 100.0, 6)
        for p in nav_points
    }
    primary_bench_code = _resolve_paper_primary_benchmark_code(meta_map)
    benchmarks = align_paper_benchmark_curves(
        settings,
        nav_days,
        strategy_nav_by_day=strat_nav_by_day,
        benchmark_bars_by_code=benchmark_bars_by_code,
        primary_code=primary_bench_code,
    )

    nav_hrefs = site_nav_hrefs(settings, eff_acc_dir)
    display_cfg = settings.report_display_config()

    return {
        "account_id": state.account_id,
        "strategy_id": state.strategy_id,
        "strategy_name": strategy_name,
        "strategy_version": state.strategy_version,
        "category_code": cat_code,
        "category_label": cat_label,
        "activity_code": activity_status[0],
        "activity_label": activity_status[1],
        "generated_at": now_dt.isoformat(),
        "launch_day": launch_day,
        "last_trading_day": state.last_trading_day,
        "latest_nav_day": latest_nav.trading_day if latest_nav else None,
        "has_unsettled_activity": has_unsettled,
        "initial_cash_cents": state.initial_cash_cents,
        "cash_cents": state.cash_cents,
        "cost_basis_total_cents": cost_basis_total_cents,
        "realized_pnl_cents": state.realized_pnl_cents,
        "latest_equity_cents": latest_nav.equity_cents if latest_nav else None,
        "latest_market_value_cents": latest_nav.market_value_cents if latest_nav else None,
        "latest_unrealized_pnl_cents": latest_nav.unrealized_pnl_cents if latest_nav else None,
        "total_return_pct": latest_nav.total_return_pct if latest_nav else None,
        "max_drawdown_pct": compute_max_drawdown_pct(nav_snaps),
        "total_fees_cents": total_fees_cents,
        "total_commission_cents": total_comm_cents,
        "total_stamp_tax_cents": total_tax_cents,
        "total_slippage_cents": total_slip_cents,
        "positions_count": len(positions_rows),
        "locked_positions_count": locked_positions_count,
        "filled_buys": filled_buys,
        "filled_sells": filled_sells,
        "rejected_count": rejected_count,
        "nav_history": nav_points,
        "benchmarks": benchmarks,
        "positions": positions_rows,
        "trades": trade_rows,
        "observations": obs_summary,
        "runs": run_rows,
        "latest_backtest": dict(bt_info) if isinstance(bt_info, Mapping) else None,
        "nav_hrefs": nav_hrefs,
        "hide_technical_ids": display_cfg.hide_technical_ids,
    }


_ACCOUNT_EXTRA_CSS = f"""
{SITE_NAV_CSS}
.svg-box{{border:1px solid var(--line);border-radius:10px;background:#fff;padding:12px 14px;margin:14px 0}}
.svg-head{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:8px}}
.svg-title{{font-weight:700;font-size:13.5px;color:var(--ink)}}
.svg-legend{{display:flex;gap:8px;flex-wrap:wrap;font-size:12px;color:var(--ink2)}}
.lg-item{{display:inline-flex;align-items:center;gap:5px}}
.lg-swatch{{display:inline-block;width:14px;height:3px;border-radius:2px}}
.chart-svg{{width:100%;height:auto;display:block}}
{CHART_INTERACTIVE_CSS}
.pill-local{{display:inline-block;background:rgba(251,191,36,.22);color:#fef3c7;border:1px solid rgba(251,191,36,.45);font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px}}
.b-cat{{background:#ede9fe;color:#5b21b6}}
.b-lock{{background:#fef3c7;color:#92400e}}
.b-sellable{{background:#dcfce7;color:#166534}}
.b-buy{{background:#ffe4e6;color:#be123c}}
.b-sell{{background:#dcfce7;color:#166534}}
.b-rej{{background:#fee2e2;color:#991b1b}}
.sub-line{{font-size:11.8px;color:var(--ink3);margin-top:2px}}
.bench-strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin:10px 0 12px}}
.bench-card{{background:#f8fafc;border:1px solid var(--line);border-radius:9px;padding:10px 13px}}
.bench-card .bv{{font-size:16px;font-weight:800;font-variant-numeric:tabular-nums}}
.bench-card .bk{{font-size:12px;color:var(--ink3);margin-top:2px;line-height:1.45}}
.notice-missing{{border:1px dashed #cbd5e1;background:#f8fafc;border-radius:8px;padding:9px 13px;font-size:12.5px;color:var(--ink2);margin:8px 0 12px}}
.bt-compare-box{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:10px 0}}
.bt-compare-card{{background:#f8fbff;border:1px solid #bfdbfe;border-radius:9px;padding:11px 13px}}
.bt-compare-card .v{{font-size:18px;font-weight:800;color:var(--ink)}}
.bt-compare-card .k{{font-size:11.8px;color:var(--ink3);margin-top:2px}}
details.nav-detail{{border:1px solid var(--line);border-radius:9px;margin-top:12px;background:#fff}}
details.nav-detail>summary{{cursor:pointer;padding:10px 14px;font-size:13px;font-weight:700;color:var(--ink)}}
details.nav-detail .detail-body{{padding:0 14px 14px}}
""".strip()

_ACCOUNT_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  const bind = (rootId) => {
    const root = document.getElementById(rootId);
    if (!root) return;
    const input = document.querySelector('[data-filter="' + rootId + '"]');
    const kindSel = document.querySelector('[data-kind-filter="' + rootId + '"]');
    const resetBtn = document.querySelector('[data-reset-filter="' + rootId + '"]');
    const counter = document.querySelector('[data-count="' + rootId + '"]');
    const items = Array.from(root.querySelectorAll('[data-item]'), (el) => ({
      el,
      text: (el.dataset.search || '').toLocaleLowerCase(),
      kind: el.dataset.kind || '',
    }));
    const apply = () => {
      const q = input ? input.value.trim().toLocaleLowerCase() : '';
      const kd = kindSel ? kindSel.value : '';
      let shown = 0;
      for (const item of items) {
        const vis = (q === '' || item.text.includes(q)) && (kd === '' || item.kind === kd);
        item.el.hidden = !vis;
        if (vis) shown += 1;
      }
      if (counter) counter.textContent = '显示 ' + shown + ' / ' + items.length + ' 条';
    };
    if (input) input.addEventListener('input', apply);
    if (kindSel) kindSel.addEventListener('change', apply);
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        if (input) input.value = '';
        if (kindSel) kindSel.value = '';
        apply();
      });
    }
    apply();
  };
  bind('acc-trades-table');
  bind('acc-runs-table');
})();
""".strip()


def render_account_report_html(
    data: Mapping[str, Any],
    *,
    include_site_nav: bool = True,
    hide_technical_ids: bool | None = None,
) -> str:
    """将单策略累计模拟盘数据渲染为单文件离线 HTML（零外链，本机自查版）。"""
    sname = str(data["strategy_name"])
    sid = str(data["strategy_id"])
    sver = str(data["strategy_version"])
    account_id = str(data.get("account_id") or f"{sid}__v{sver}")
    title = f"单策略累计模拟盘报告 · {sname} v{sver}"
    bt = data.get("latest_backtest") if isinstance(data.get("latest_backtest"), Mapping) else None
    hide_ids = (
        bool(data.get("hide_technical_ids"))
        if hide_technical_ids is None
        else bool(hide_technical_ids)
    )
    raw_nav = data.get("nav_hrefs") if isinstance(data.get("nav_hrefs"), Mapping) else {}
    home_href = str(raw_nav.get("home_href") or "../../index.html")
    backtest_href = str(raw_nav.get("backtest_href") or "../../data/backtests/index.html")
    paper_href = str(raw_nav.get("paper_href") or "../dashboard.html")

    extra_links: list[tuple[str, str]] = [("← 返回模拟盘总览", paper_href)]
    if bt and bt.get("href"):
        extra_links.append(("对照最新历史回测报告 →", str(bt["href"])))
    nav_html = (
        render_site_nav(
            "",
            active="paper",
            breadcrumbs=(
                ("模拟盘中心", paper_href),
                (f"{sname} v{sver}", None),
            ),
            extra_links=extra_links,
            home_href=home_href,
            backtest_href=backtest_href,
            paper_href=paper_href,
        )
        if include_site_nav
        else ""
    )

    # 1. 独立归一化净值曲线（含宽基基准叠加与超额对比）
    nav_history = data.get("nav_history") or []
    bench_info = data.get("benchmarks") if isinstance(data.get("benchmarks"), Mapping) else {}
    bench_curves = list(bench_info.get("curves") or ())
    missing_benches = list(bench_info.get("missing_benchmarks") or ())
    has_unsettled = bool(data.get("has_unsettled_activity"))

    nav_parts: list[str] = [
        f'<p class="notice-bar"><strong>扣费模拟账本口径</strong>：{_esc(ACCOUNT_DISCLAIMER)}。'
        + (
            " <strong>含今日新成交·待盘后盯市</strong>：当前账户存在当日尚未日终盯市的新成交，收盘净值将在盘后盯市后更新。"
            if has_unsettled
            else ""
        )
        + "</p>"
    ]
    if nav_history:
        latest_ret = float(nav_history[-1]["total_return_pct"])
        latest_nav_idx = round(1.0 + latest_ret / 100.0, 4)
        strat_pts = [
            (str(p["trading_day"]), round(1.0 + float(p["total_return_pct"]) / 100.0, 6))
            for p in nav_history
        ]
        strat_color = "#e11d48" if latest_ret >= 0 else "#16a34a"
        strat_fill = "rgba(225,29,72,0.08)" if latest_ret >= 0 else "rgba(22,163,74,0.08)"
        legend_badge = (
            "含今日新成交·待盘后盯市"
            if has_unsettled
            else ("仅 1 日快照" if len(nav_history) == 1 else None)
        )
        legend_badge_cls = "lg-badge-warn" if has_unsettled else "lg-badge-muted"
        chart_series: list[dict[str, Any]] = [
            {
                "label": f"{sname} v{sver}",
                "points": strat_pts,
                "color": strat_color,
                "fill_rgba": strat_fill if len(strat_pts) >= 2 else None,
                "stroke_width": 2.3,
                "role": "strategy",
                "show_cum_return": True,
                "visible": True,
                "legend_value": f"{latest_nav_idx:.4f} ({latest_ret:+.2f}%)",
                "legend_badge": legend_badge,
                "legend_badge_class": legend_badge_cls,
                "tooltip_note": "含今日新成交·待盘后盯市" if has_unsettled else None,
                "series_key": f"account:{data.get('account_id') or sid}",
                "group": "strategy",
            }
        ]
        for bc in bench_curves:
            bc_pts = list(bc.get("points") or ())
            if len(bc_pts) < 2:
                continue
            bc_code = str(bc["board_code"])
            bc_name = str(bc["name"])
            bc_start = str(bc["start_day"])
            bc_ret = float(bc["bench_return_pct"])
            chart_series.append(
                {
                    "label": f"{bc_name} {bc_code}",
                    "short_label": bc_name,
                    "points": bc_pts,
                    "color": str(bc.get("color") or "#2563eb"),
                    "dashed": True,
                    "stroke_width": 1.8 if bc.get("is_primary") else 1.5,
                    "role": "benchmark",
                    "is_primary_benchmark": bool(bc.get("is_primary")),
                    "show_cum_return": True,
                    "visible": True,
                    "legend_value": f"(自 {bc_start} 起 {bc_ret:+.2f}%)",
                    "series_key": f"bench:{bc_code}",
                    "group": "benchmark",
                }
            )

        first_day = str(nav_history[0]["trading_day"])
        last_day = str(nav_history[-1]["trading_day"])
        if bench_curves:
            chart_title = f"{sname} v{sver} 归一化净值与宽基基准对比（{first_day} 至 {last_day}，起点 1.0000）"
            chart_caption = (
                f"各宽基指数按本策略首条有效净值日（{first_day}）收盘价归一化为 1.0000；"
                "鼠标悬停查看逐日净值与相对可见基准超额，点击上方图例可独立显隐任意曲线。"
            )
        elif len(nav_history) == 1:
            chart_title = f"{sname} v{sver} 归一化净值首日快照（{first_day}）"
            chart_caption = "当前仅 1 个日终盯市交易日，满 2 个交易日后自动绘制折线并叠加中证1000 / 沪深300 宽基基准。"
        else:
            chart_title = f"{sname} v{sver} 归一化净值曲线（{first_day} 至 {last_day}，参考线 1.0000）"
            chart_caption = "鼠标悬停查看逐日净值，点击图例可切换曲线显隐。"

        nav_parts.append(
            render_line_chart_svg(
                chart_series,
                width=1040,
                height=280,
                title=chart_title,
                y_format="{:.4f}",
                ref_line=1.0,
                ref_label="1.0000 参考线",
                interactive=True,
                allow_single_point=True,
                toggleable_legend=True,
                caption=chart_caption,
            )
        )

        # 同期宽基基准累计超额条 / 缺失显式提示（严禁静默填零）
        if bench_curves:
            b_cards: list[str] = []
            for bc in bench_curves:
                bc_name = str(bc["name"])
                bc_code = str(bc["board_code"])
                ex_pct = bc.get("excess_return_pct")
                b_ret = float(bc["bench_return_pct"])
                range_note = f"{bc['start_day']} ~ {bc['end_day']}"
                if not bc.get("is_end_aligned", True):
                    range_note += f"（基准尾部暂止于 {bc['end_day']}）"
                b_cards.append(
                    '<div class="bench-card">'
                    f'<div class="bv">{_fmt_pct_span(ex_pct)}</div>'
                    f'<div class="bk">相对 <b>{_esc(bc_name)}</b>（<code>{_esc(bc_code)}</code>）累计超额 · '
                    f'同期基准 {_fmt_pct_span(b_ret)} · 对齐区间 {_esc(range_note)}</div>'
                    '</div>'
                )
            nav_parts.append(f'<div class="bench-strip">{"".join(b_cards)}</div>')
        if len(nav_history) >= 2 and missing_benches:
            miss_txt = "、".join(f"{m['name']}（{m['board_code']}）" for m in missing_benches)
            nav_parts.append(
                f'<p class="notice-missing"><strong>宽基基准缺数提示</strong>：本地 <code>board_index_bars</code> 缺少 '
                f'{_esc(miss_txt)} 覆盖当前区间的有效日线，已优雅降级不绘制对应基准曲线与超额，绝不静默填零。</p>'
            )

        nav_rows = "".join(
            f'<tr><td>{_esc(p["trading_day"])}</td>'
            f'<td class="num">{_esc(_fmt_yuan(p["equity_cents"]))}</td>'
            f'<td class="num">{_esc(_fmt_yuan(p["cash_cents"]))}</td>'
            f'<td class="num">{_esc(_fmt_yuan(p["market_value_cents"]))}</td>'
            f'<td class="num">{_fmt_pct_span(p["total_return_pct"])}</td>'
            f'<td class="small muted">{_esc(", ".join(p.get("missing_price_symbols") or ()) or "完整")}</td></tr>'
            for p in reversed(nav_history)
        )
        nav_parts.append(
            f'<details class="nav-detail"><summary>逐日盯市净值明细（共 {len(nav_history)} 个交易日 · 点击展开）</summary>'
            '<div class="detail-body"><div class="table-wrap"><table><thead><tr>'
            '<th>交易日</th><th class="num">收盘总资产</th><th class="num">可用现金</th>'
            '<th class="num">持仓市值</th><th class="num">累计收益率</th><th>盯市缺价提示</th>'
            f'</tr></thead><tbody>{nav_rows}</tbody></table></div></div></details>'
        )
    else:
        nav_parts.append('<div class="empty">尚无日终盯市净值快照，待首个交易日盘后盯市后自动绘制归一化净值曲线。</div>')

    # 2. 当前持仓与 T+1 解锁状态
    positions = data.get("positions") or []
    if positions:
        pos_rows = []
        for p in positions:
            t1_badge = (
                '<span class="badge b-lock">T+1 锁定</span>'
                if p["locked_today_shares"] > 0 and p["sellable_shares"] == 0
                else (
                    '<span class="badge b-warn">部分锁定</span>'
                    if p["locked_today_shares"] > 0
                    else '<span class="badge b-sellable">已解锁可卖</span>'
                )
            )
            wt_s = f"{p['cost_weight_pct']:.2f}%" if p["cost_weight_pct"] is not None else "—"
            pos_rows.append(
                f'<tr><td><code>{_esc(p["symbol"])}</code> {_esc(p["stock_name"])}</td>'
                f'<td class="num">{p["total_shares"]:,} 股<div class="sub-line">可卖 {p["sellable_shares"]:,} · 锁 {p["locked_today_shares"]:,}</div></td>'
                f'<td>{t1_badge}</td>'
                f'<td class="num">{_esc(_fmt_price(p["avg_cost_yuan"]))}</td>'
                f'<td class="num">{_esc(_fmt_yuan(p["cost_basis_cents"]))}<div class="sub-line">占初始资金 {_esc(wt_s)}</div></td>'
                f'<td class="small">{_esc(p["first_buy_day"])}<div class="sub-line">近买：{_esc(p["last_buy_day"])}</div></td></tr>'
            )
        positions_html = (
            '<div class="table-wrap"><table><thead><tr>'
            '<th>标的</th><th class="num">持股数量</th><th>T+1 状态</th>'
            '<th class="num">成本均价</th><th class="num">持仓成本</th><th>建仓日期</th>'
            f'</tr></thead><tbody>{"".join(pos_rows)}</tbody></table></div>'
        )
    else:
        positions_html = '<div class="empty">该策略模拟账户当前为空仓。</div>'

    # 3. 全部历史成交与拒单流水
    trades = data.get("trades") or []
    if trades:
        tr_rows = []
        for t in trades:
            if t["event_type"] == "order_rejected":
                kind_v = "rejected"
                act_badge = '<span class="badge b-rej">风控拒单</span>'
                sh_txt = f"申 {t['requested_shares']:,} 股"
            elif t["side"] == "buy":
                kind_v = "buy"
                act_badge = '<span class="badge b-buy">模拟买入</span>'
                sh_txt = f"{t['filled_shares']:,} 股"
            else:
                kind_v = "sell"
                act_badge = '<span class="badge b-sell">模拟卖出</span>'
                sh_txt = f"{t['filled_shares']:,} 股"
            pnl_txt = _fmt_yuan(t["realized_pnl_delta_cents"], signed=True) if t["realized_pnl_delta_cents"] else "—"
            rep_cell = (
                f'<a class="btn-link" href="{_esc(t["report_href"])}">单日操作单</a>'
                if t.get("report_href")
                else '<span class="muted small">—</span>'
            )
            search_s = f"{t['trading_day']} {t['symbol']} {t['stock_name']} {t['detail']}"
            tr_rows.append(
                f'<tr data-item="1" data-kind="{kind_v}" data-search="{_esc(search_s)}">'
                f'<td class="small">{_esc(t["trading_day"])}<div class="sub-line">{_esc(_fmt_dt(t["timestamp"])[11:])}</div></td>'
                f'<td>{act_badge}</td>'
                f'<td><code>{_esc(t["symbol"])}</code> {_esc(t["stock_name"])}</td>'
                f'<td class="num">{_esc(sh_txt)}<div class="sub-line">原价：{_esc(_fmt_price(t["raw_price"]))}</div></td>'
                f'<td class="num">{_esc(_fmt_yuan(t["gross_cents"]))}<div class="sub-line">费/滑点：{_esc(_fmt_yuan(t["fees_cents"]))}</div></td>'
                f'<td class="num small">{_esc(pnl_txt)}</td>'
                f'<td class="small">{_esc(t["detail"] or "—")}</td>'
                f'<td>{rep_cell}</td></tr>'
            )
        trades_html = (
            '<div class="toolbar">'
            '<label class="filter-lbl" for="acc-trade-q">检索</label>'
            '<input id="acc-trade-q" type="search" data-filter="acc-trades-table" placeholder="日期、代码、名称或理由...">'
            '<select data-kind-filter="acc-trades-table"><option value="">全部动作</option><option value="buy">模拟买入</option><option value="sell">模拟卖出</option><option value="rejected">风控拒单</option></select>'
            '<button type="button" class="btn-reset" data-reset-filter="acc-trades-table">清空</button>'
            '<span class="count-pill" data-count="acc-trades-table"></span>'
            '</div>'
            '<div class="table-wrap" id="acc-trades-table"><table><thead><tr>'
            '<th>日期/时刻</th><th>动作</th><th>标的</th><th class="num">股数/原价</th>'
            '<th class="num">成交额/费用</th><th class="num">已实现盈亏</th><th>明细/拒单原因</th><th>关联操作单</th>'
            f'</tr></thead><tbody>{"".join(tr_rows)}</tbody></table></div>'
        )
    else:
        trades_html = '<div class="empty">该策略尚无历史成交或风控拒单流水。</div>'

    # 4. 原名单观察复盘汇总（独立账本）
    obs = data.get("observations") or {}
    by_h = obs.get("by_horizon") or {}
    has_obs = any(int((by_h.get(str(h)) or {}).get("total_count", 0)) > 0 for h in STANDARD_OBSERVATION_HORIZONS)
    obs_parts: list[str] = [
        f'<p class="notice-obs"><strong>原名单观察口径（独立于扣费模拟账户）</strong>：{_esc(OBSERVATION_DISCLAIMER)}。</p>'
    ]
    if has_obs:
        bars = [
            _render_bucket_bars(f"T+{h} 原名单收益分布", by_h[str(h)])
            for h in STANDARD_OBSERVATION_HORIZONS
            if str(h) in by_h
        ]
        obs_parts.append(f'<div class="chart-grid">{"".join(bars)}</div>')
        trig_s = f"{obs['trigger_rate_pct']:.1f}%" if obs.get("trigger_rate_pct") is not None else "—"
        h_cells = []
        for h in STANDARD_OBSERVATION_HORIZONS:
            hs = by_h.get(str(h)) or {}
            cnt = int(hs.get("observed_count", 0))
            if cnt > 0:
                h_cells.append(
                    f'<td class="num">{_fmt_pct_span(hs.get("mean_return_pct"))}'
                    f'<div class="sub-line">胜率 {hs.get("win_rate_pct", 0):.1f}% · {cnt} 条</div></td>'
                )
            else:
                h_cells.append(f'<td class="num muted small">待到达 {int(hs.get("pending_count", 0))}</td>')
        obs_parts.append(
            '<div class="table-wrap"><table><thead><tr>'
            '<th class="num">已复盘/总归档</th><th class="num">T+1 限价触发率</th>'
            '<th class="num">T+1 均值/红盘率</th><th class="num">T+3 均值/红盘率</th><th class="num">T+5 均值/红盘率</th>'
            f'</tr></thead><tbody><tr><td class="num">{obs.get("reviewed_runs_count", 0)} / {obs.get("total_runs_count", 0)}</td>'
            f'<td class="num">{_esc(trig_s)}</td>{"".join(h_cells)}</tr></tbody></table></div>'
        )
    else:
        obs_parts.append('<div class="empty">该策略尚无已归档的原名单 T+1 / T+3 / T+5 观察复盘记录。</div>')

    # 5. 该策略历次单日操作单列表
    runs = data.get("runs") or []
    if runs:
        run_rows_html = []
        for r in runs:
            stg_badge = '<span class="badge b-pass">交易前复核</span>' if r["stage"] == "confirm" else '<span class="badge">盘后初选</span>'
            if r["retrospective"]:
                stg_badge += ' <span class="badge b-warn">事后补查</span>'
            cand_s = f"可考虑 {r['consider_count']} / 观察 {r['watch_count']} / 放弃 {r['skip_count']}"
            if r["insufficient_count"] > 0:
                cand_s += f" / 缺证 {r['insufficient_count']}"
            rep_cell = (
                f'<a class="btn-link" href="{_esc(r["report_href"])}">打开操作单</a>'
                if r.get("report_href")
                else '<span class="muted small">未导出</span>'
            )
            search_s = f"{r['as_of_date']} {r['run_id']} {r['stage_label']}"
            run_id_cell = (
                f'<code title="完整归档编号：{_esc(r["run_id"])}">{_esc(short_batch_id(r["run_id"]))}</code>'
                if hide_ids
                else f'<code>{_esc(r["run_id"])}</code>'
            )
            run_rows_html.append(
                f'<tr data-item="1" data-kind="{_esc(r["stage"])}" data-search="{_esc(search_s)}">'
                f'<td class="small">{_esc(r["as_of_date"])}<div class="sub-line">{_esc(_fmt_dt(r["archived_at"])[11:])}</div></td>'
                f'<td>{stg_badge}</td>'
                f'<td class="small">{_esc(cand_s)}<div class="sub-line">共 {r["candidates_count"]} 只 · 缺口 {r["gap_count"]} 项</div></td>'
                f'<td class="small">{run_id_cell}</td>'
                f'<td>{rep_cell}</td></tr>'
            )
        run_search_placeholder = "日期或批次码..." if hide_ids else "日期或 run_id..."
        runs_html = (
            '<div class="toolbar">'
            '<label class="filter-lbl" for="acc-run-q">检索</label>'
            f'<input id="acc-run-q" type="search" data-filter="acc-runs-table" placeholder="{_esc(run_search_placeholder)}">'
            '<select data-kind-filter="acc-runs-table"><option value="">全部阶段</option><option value="confirm">交易前复核</option><option value="draft">盘后初选</option></select>'
            '<button type="button" class="btn-reset" data-reset-filter="acc-runs-table">清空</button>'
            '<span class="count-pill" data-count="acc-runs-table"></span>'
            '</div>'
            '<div class="table-wrap" id="acc-runs-table"><table><thead><tr>'
            '<th>业务日/归档时间</th><th>阶段</th><th>候选分布</th><th>归档编号</th><th>单日操作单</th>'
            f'</tr></thead><tbody>{"".join(run_rows_html)}</tbody></table></div>'
        )
    else:
        runs_html = '<div class="empty">该策略尚无运行归档记录。</div>'

    # 6. 关联历史回测对照
    if bt and bt.get("href"):
        bt_ann = bt.get("ann_return_pct")
        bt_tot = bt.get("total_return_pct")
        bt_sh = bt.get("sharpe_ratio")
        bt_mdd = bt.get("max_drawdown_pct")
        bt_ex = bt.get("excess_ann_pct")
        bt_html = (
            f'<p class="lead">对照该策略在「历史回测中心」的最新离线复盘报告（归档 <code>{_esc(bt.get("record_id"))}</code> · 区间 <b>{_esc(bt.get("date_range"))}</b>），检验前向模拟与历史回测表现是否一致。</p>'
            '<div class="bt-compare-box">'
            f'<div class="bt-compare-card"><div class="v">{_fmt_pct_span(bt_ann)}</div><div class="k">历史回测年化收益</div></div>'
            f'<div class="bt-compare-card"><div class="v">{_fmt_pct_span(bt_tot)}</div><div class="k">历史回测累计收益</div></div>'
            f'<div class="bt-compare-card"><div class="v">{_esc(f"{bt_sh:+.2f}" if bt_sh is not None else "—")}</div><div class="k">历史回测夏普比率</div></div>'
            f'<div class="bt-compare-card"><div class="v">{_esc(f"-{abs(bt_mdd):.2f}%" if bt_mdd is not None else "—")}</div><div class="k">历史回测最大回撤</div></div>'
            f'<div class="bt-compare-card"><div class="v">{_fmt_pct_span(bt_ex)}</div><div class="k">相对 {_esc(bt.get("benchmark_name") or "基准")} 年化超额</div></div>'
            '</div>'
            f'<p style="margin-top:10px"><a class="btn-link" href="{_esc(bt["href"])}">打开该策略最新历史回测报告 →</a>'
            + (f' <a class="btn-link" href="{_esc(backtest_href)}" style="margin-left:8px">前往历史回测中心</a>' if include_site_nav else "")
            + "</p>"
        )
    else:
        hub_hint = (
            f'或前往 <a href="{_esc(backtest_href)}">历史回测中心</a> 查看全部策略。'
            if include_site_nav
            else "。"
        )
        sid_ref_html = f"<b>{_esc(sname)}</b>" if hide_ids else f"<code>{_esc(sid)}</code>"
        bt_html = (
            f'<div class="empty">当前尚未检索到与 {sid_ref_html} 匹配的已导出历史回测报告；'
            f'可通过 <code>backtest report --backfill-missing</code> 补导{hub_hint}</div>'
        )

    dd_txt = f"-{data['max_drawdown_pct']:.2f}%" if data.get("max_drawdown_pct") is not None else "—"
    if bench_curves:
        primary_bc = bench_curves[0]
        ex_val_html = _fmt_pct_span(primary_bc.get("excess_return_pct"))
        sub_bits = [f"同期基准 {float(primary_bc['bench_return_pct']):+.2f}%"]
        for sec_bc in bench_curves[1:]:
            sec_ex = sec_bc.get("excess_return_pct")
            if sec_ex is not None:
                sub_bits.append(f"相对{sec_bc['name']} {float(sec_ex):+.2f}%")
        bench_env_card = (
            f'<div class="env"><div class="v">{ex_val_html}</div>'
            f'<div class="k">相对 {_esc(primary_bc["name"])} 累计超额（{_esc(" · ".join(sub_bits))}）</div></div>'
        )
    elif len(nav_history) == 1:
        bench_env_card = (
            '<div class="env"><div class="v"><span class="muted">待满 2 日</span></div>'
            '<div class="k">相对中证1000 / 沪深300 累计超额（满 2 个盯市日自动核算）</div></div>'
        )
    elif len(nav_history) >= 2:
        bench_env_card = (
            '<div class="env"><div class="v"><span class="muted">缺基准数据</span></div>'
            '<div class="k">本地缺少 000852.SH / 000300.SH 日线（board_index_bars），未填零</div></div>'
        )
    else:
        bench_env_card = (
            '<div class="env"><div class="v"><span class="muted">—</span></div>'
            '<div class="k">相对中证1000 / 沪深300 累计超额（尚无日终盯市快照）</div></div>'
        )

    hero_h1_title = f' title="策略编号：{_esc(sid)} · 账户：{_esc(account_id)}"' if hide_ids else ""
    hero_sid_prefix = "" if hide_ids else f'策略编号：<code>{_esc(sid)}</code> ｜ '

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="{META_ACCOUNT_ID_NAME}" content="{_esc(account_id)}">
<title>{_esc(title)}</title>
<style>
{_SITE_CSS}
{_ACCOUNT_EXTRA_CSS}
</style>
</head>
<body>
<div class="wrap">
  {nav_html}
  <header class="hero">
    <div class="brand">
      <span>QUANT LOCAL · STRATEGY PAPER ARCHIVE</span>
      <span class="pill-local">本机自查版 · 含绝对资金与持仓明细 · 严禁直接对外发布</span>
      <span class="pill-safe">{_esc(data['activity_label'])}</span>
    </div>
    <h1{hero_h1_title}>{_esc(sname)} <span class="small" style="font-weight:600;opacity:.85">v{_esc(sver)}</span></h1>
    <div class="meta">
      {hero_sid_prefix}分类：<b>{_esc(data['category_label'])}</b> ｜ 上线首日：<b>{_esc(data.get('launch_day') or '—')}</b> ｜ 最近活动：<b>{_esc(data.get('last_trading_day') or '—')}</b> ｜ 最新盯市：<b>{_esc(data.get('latest_nav_day') or '未盯市')}</b> ｜ 刷新时刻：<b>{_esc(_fmt_dt(str(data['generated_at'])))}</b>
    </div>
    <div class="hero-banner">
      <strong>隐私与实盘边界声明：</strong>{_esc(PRIVATE_ACCOUNT_REPORT_DISCLAIMER)}
    </div>
  </header>

  <nav class="jump-links" aria-label="板块快捷跳转">
    <a href="#sec-nav">1. 净值曲线 ({len(nav_history)} 日)</a>
    <a href="#sec-pos">2. 当前持仓 ({data['positions_count']})</a>
    <a href="#sec-trades">3. 全部成交与拒单 ({len(trades)})</a>
    <a href="#sec-obs">4. 原名单观察复盘</a>
    <a href="#sec-runs">5. 历次单日操作单 ({len(runs)})</a>
    <a href="#sec-bt">6. 历史回测对照</a>
  </nav>

  <div class="env-grid">
    <div class="env gold"><div class="v">{_fmt_pct_span(data.get('total_return_pct'))}</div><div class="k">累计收盘收益率（最新总资产 {_esc(_fmt_yuan(data.get('latest_equity_cents')))} / 初始 {_esc(_fmt_yuan(data['initial_cash_cents']))}）</div></div>
    {bench_env_card}
    <div class="env"><div class="v">{_esc(dd_txt)}</div><div class="k">前向最大回撤（已实现 {_esc(_fmt_yuan(data['realized_pnl_cents'], signed=True))} / 浮盈亏 {_esc(_fmt_yuan(data.get('latest_unrealized_pnl_cents'), signed=True))}）</div></div>
    <div class="env"><div class="v">{data['positions_count']} 只</div><div class="k">当前持仓（T+1 锁 {data['locked_positions_count']} 只 · 成本 {_esc(_fmt_yuan(data['cost_basis_total_cents']))} · 现金 {_esc(_fmt_yuan(data['cash_cents']))}）</div></div>
    <div class="env"><div class="v">{data['filled_buys']}买 / {data['filled_sells']}卖</div><div class="k">累计成交与拒单 {data['rejected_count']} 笔（累计费用 {_esc(_fmt_yuan(data['total_fees_cents']))}：佣 {_esc(_fmt_yuan(data['total_commission_cents']))} / 税 {_esc(_fmt_yuan(data['total_stamp_tax_cents']))} / 滑 {_esc(_fmt_yuan(data['total_slippage_cents']))}）</div></div>
  </div>

  <section id="sec-nav">
    <h2><span class="num">1</span>独立前向模拟归一化净值曲线</h2>
    {''.join(nav_parts)}
  </section>

  <section id="sec-pos">
    <h2><span class="num">2</span>当前持仓与 T+1 解锁状态</h2>
    {positions_html}
  </section>

  <section id="sec-trades">
    <h2><span class="num">3</span>全部历史成交与风控拒单流水</h2>
    <p class="lead">按时间倒序完整展示该策略自上线以来的全部 {len(trades)} 条成交与拒单记录（含佣金、印花税与双边滑点）。</p>
    {trades_html}
  </section>

  <section id="sec-obs">
    <h2><span class="num">4</span>原名单 T+1 / T+3 / T+5 观察复盘汇总</h2>
    {''.join(obs_parts)}
  </section>

  <section id="sec-runs">
    <h2><span class="num">5</span>历次单日选股操作单归档</h2>
    <p class="lead">汇总该策略 v{_esc(sver)} 共 {len(runs)} 次不可变运行档案，点击右侧按钮直接查阅对应单日操作单（第三层）。</p>
    {runs_html}
  </section>

  <section id="sec-bt">
    <h2><span class="num">6</span>对照历史回测中心</h2>
    {bt_html}
  </section>

  <footer>
    本页面为单策略累计模拟盘本机自查版（零外链，不含本机绝对路径或 API 密钥），含个人模拟绝对资金与持仓明细，严禁直接对外发布。
  </footer>
</div>
<script>
{CHART_SYNC_SCRIPT}
{_ACCOUNT_SCRIPT}
</script>
</body>
</html>
"""


def _collect_account_strategy_names(
    settings: Settings,
    raw_accounts: Sequence[Mapping[str, Any]],
    strategy_meta_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, str]:
    names: dict[str, str] = {}
    if isinstance(strategy_meta_map, Mapping):
        for sid_k, sm in strategy_meta_map.items():
            if isinstance(sm, Mapping) and sm.get("name"):
                names[str(sid_k)] = str(sm["name"])
    for item in raw_accounts:
        sid = str(item.get("strategy_id") or "").strip()
        if not sid or sid in names:
            continue
        runs = list_runs(settings, strategy_id=sid)
        for row in runs:
            try:
                plan = load_run(settings, str(row["run_id"])).plan
                if plan.strategy_name:
                    names[sid] = plan.strategy_name
                    break
            except Exception:  # noqa: BLE001
                continue
        names.setdefault(sid, sid)
    return names


def export_account_report(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    *,
    output_path: str | Path | None = None,
    now: datetime | None = None,
    strategy_meta: Mapping[str, Any] | None = None,
    latest_backtest: Mapping[str, Any] | None = None,
    latest_backtest_resolved: bool = False,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    run_report_map: Mapping[str, str] | None = None,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    all_accounts: Sequence[Mapping[str, Any]] | None = None,
    strategy_names_map: Mapping[str, str] | None = None,
) -> ExportedAccountReport:
    """生成并原子落盘单策略累计模拟盘离线 HTML 报告（支持易读文件名与 `.report_index.json` 登记）。"""
    now_dt = _ensure_tz(now)
    acc_id = account_id_for(strategy_id, strategy_version)
    reports_dir = settings.path("reports").expanduser().resolve()
    default_dir = default_account_reports_dir(settings)
    if output_path is not None:
        explicit_dest = Path(output_path).expanduser().resolve()
        if explicit_dest == SOURCE_ROOT or SOURCE_ROOT in explicit_dest.parents:
            raise ReportError(f"隔离红线拦截：严禁将模拟盘报告写入源码仓库: {explicit_dest.name}")
        target_parent = explicit_dest.parent
    else:
        explicit_dest = None
        target_parent = default_dir

    data = build_account_report_data(
        settings,
        strategy_id,
        strategy_version,
        now=now_dt,
        strategy_meta=strategy_meta,
        latest_backtest=latest_backtest,
        latest_backtest_resolved=latest_backtest_resolved,
        backtests=backtests,
        multifactor_studies=multifactor_studies,
        run_report_map=run_report_map,
        report_dir=target_parent,
        benchmark_bars_by_code=benchmark_bars_by_code,
    )

    if explicit_dest is not None:
        dest = explicit_dest
    else:
        eff_all_accounts = all_accounts
        eff_names_map = strategy_names_map
        if settings.report_display_config().filename_style == "readable":
            if eff_all_accounts is None:
                eff_all_accounts = list_accounts(settings)
            if eff_names_map is None:
                all_meta = get_strategy_meta_from_provider(settings)
                eff_names_map = _collect_account_strategy_names(
                    settings,
                    eff_all_accounts,
                    strategy_meta_map=all_meta if isinstance(all_meta, Mapping) else None,
                )
        dest = resolve_account_report_target_path(
            settings,
            strategy_id,
            strategy_version,
            strategy_name=str(data["strategy_name"]),
            all_accounts=eff_all_accounts,
            strategy_names_map=eff_names_map,
        )

    is_default_dir = dest.parent.resolve() == default_dir.resolve()
    in_reports_tree = dest.parent.resolve() == reports_dir or reports_dir in dest.resolve().parents
    html_text = render_account_report_html(data, include_site_nav=is_default_dir)

    ctx = build_sanitize_context(settings, include_account_amounts=True)
    leaks = find_leaks(html_text, ctx)
    if leaks:
        raise ReportError(f"单策略模拟盘报告 ({acc_id}) 防泄漏自检未通过，已中止导出: " + "；".join(leaks))

    prev_indexed_path: Path | None = None
    if in_reports_tree:
        idx = load_report_index(reports_dir)
        prev_rel = idx["accounts"].get(acc_id)
        if prev_rel:
            prev_cand = (reports_dir / prev_rel).resolve()
            if prev_cand != dest.resolve() and prev_cand.is_file() and prev_cand.parent == default_dir:
                if extract_html_meta(prev_cand, META_ACCOUNT_ID_NAME) == acc_id:
                    prev_indexed_path = prev_cand

    _atomic_write_text(dest, html_text)
    if in_reports_tree:
        record_account_report(reports_dir, acc_id, dest)
        if prev_indexed_path is not None:
            try:
                prev_indexed_path.unlink()
            except OSError:
                pass

    resolved_root = settings.root.expanduser().resolve()
    rel_from_root = (
        rel_href(resolved_root, dest.resolve())
        if resolved_root in dest.resolve().parents
        else None
    )
    return ExportedAccountReport(
        account_id=acc_id,
        strategy_id=strategy_id,
        strategy_version=strategy_version,
        html_path=dest,
        html_filename=dest.name,
        generated_at=now_dt,
        positions_count=int(data["positions_count"]),
        trades_count=len(data["trades"]),
        runs_count=len(data["runs"]),
        rel_path=rel_from_root,
    )


def export_all_account_reports(
    settings: Settings,
    *,
    now: datetime | None = None,
    strategy_meta_map: Mapping[str, Mapping[str, Any]] | None = None,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    account_keys: Sequence[tuple[str, str]] | None = None,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> list[ExportedAccountReport]:
    """批量或增量只读刷新前向模拟账户的单策略累计模拟盘报告（account_keys 非空时仅重绘命中账户及缺失/改名 HTML）。"""
    now_dt = _ensure_tz(now)
    acc_dir = default_account_reports_dir(settings)
    raw_accounts = list_accounts(settings)
    if not raw_accounts:
        return []

    eff_meta = strategy_meta_map if strategy_meta_map is not None else get_strategy_meta_from_provider(settings)
    names_map = _collect_account_strategy_names(
        settings,
        raw_accounts,
        strategy_meta_map=eff_meta if isinstance(eff_meta, Mapping) else None,
    )
    if account_keys is None:
        targets = raw_accounts
    else:
        key_set = {(str(s), str(v)) for s, v in account_keys}
        existing_paths = scan_account_report_paths(settings)
        targets = []
        for item in raw_accounts:
            sid = str(item["strategy_id"])
            sver = str(item["strategy_version"])
            aid = account_id_for(sid, sver)
            expected_dest = resolve_account_report_target_path(
                settings,
                sid,
                sver,
                strategy_name=names_map.get(sid, sid),
                all_accounts=raw_accounts,
                strategy_names_map=names_map,
            ).resolve()
            cur_path = existing_paths.get(aid)
            if (sid, sver) in key_set or cur_path is None or cur_path != expected_dest or not expected_dest.is_file():
                targets.append(item)
    if not targets:
        return []

    bt_links = find_latest_backtest_links_by_strategy(
        settings,
        from_dir=acc_dir,
        backtests=backtests,
        multifactor_studies=multifactor_studies,
    )
    run_report_map = _scan_run_report_filenames(
        settings.path("reports").expanduser().resolve(),
        accounts_dir=acc_dir,
    )

    exported: list[ExportedAccountReport] = []
    for item in targets:
        sid = str(item["strategy_id"])
        sver = str(item["strategy_version"])
        raw_meta = eff_meta.get(sid) if isinstance(eff_meta, Mapping) else None
        smeta = raw_meta if isinstance(raw_meta, Mapping) else {}
        exported.append(
            export_account_report(
                settings,
                sid,
                sver,
                now=now_dt,
                strategy_meta=smeta,
                latest_backtest=bt_links.get(sid),
                latest_backtest_resolved=True,
                run_report_map=run_report_map,
                benchmark_bars_by_code=benchmark_bars_by_code,
                all_accounts=raw_accounts,
                strategy_names_map=names_map,
            )
        )
    return exported
