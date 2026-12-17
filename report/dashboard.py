"""本机私人多策略总览看板生成器（纯标准库单文件离线 HTML，零外链，只读 ledger 公开接口）。"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
import html
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from core.config import Settings
from core.market import SHANGHAI, now_shanghai
from ledger import (
    OBSERVATION_DISCLAIMER,
    AccountSnapshot,
    AccountState,
    LedgerEvent,
    ObservationRecord,
    get_all_latest_observations,
    list_accounts,
    list_runs,
    load_account,
    load_account_events,
    load_nav_history,
    load_run,
)
from report.account_report import (
    align_paper_benchmark_curves,
    default_account_reports_dir,
    export_all_account_reports,
    scan_account_report_files,
)
from report.backtest_report import (
    find_latest_backtest_links_by_strategy,
    get_backtest_hub_provider,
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
    scan_account_report_paths,
    scan_run_reports,
    short_batch_id,
)
from report.sanitize import (
    ReportError,
    SanitizeContext,
    build_sanitize_context,
    find_leaks,
    sanitize_account_event_text,
    sanitize_text,
)
from report.site_export import (
    _SERIES_COLORS,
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

DEFAULT_DASHBOARD_FILENAME = "dashboard.html"
DEFAULT_DASHBOARD_TITLE = "模拟盘中心 · 全策略前向模拟对比"
PRIVATE_DASHBOARD_DISCLAIMER = (
    "本机自查版（含模拟账户绝对资金与持仓明细，严禁直接对外发布）。"
    "全部账本数据均为本地前向模拟扣费记录，非真实券商资金，系统永不自动实盘下单。"
)
_REPORT_REV_RE = re.compile(r"^(?P<run_id>.+?)(?:_r(?P<rev>\d+))?\.html$")


def _resolve_featured_strategy_id(settings: Settings, explicit: str | None = None) -> str | None:
    if explicit is not None:
        cleaned = str(explicit).strip()
        return cleaned or None
    dash_cfg = settings.config.get("dashboard")
    if isinstance(dash_cfg, dict):
        raw = dash_cfg.get("featured_strategy_id")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


@dataclass(frozen=True)
class ExportedDashboard:
    """导出的本机多策略总览看板结果。"""

    html_path: Path
    html_filename: str
    generated_at: datetime
    accounts_count: int
    active_positions_count: int
    trades_count: int
    runs_count: int
    reports_linked_count: int
    dashboard_data: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)
    rel_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（供 CLI 与工作区调用方消费）。"""
        return {
            "html_path": str(self.html_path),
            "html_filename": self.html_filename,
            "rel_path": self.rel_path or f"reports/{self.html_filename}",
            "generated_at": self.generated_at.isoformat(),
            "accounts_count": self.accounts_count,
            "active_positions_count": self.active_positions_count,
            "trades_count": self.trades_count,
            "runs_count": self.runs_count,
            "reports_linked_count": self.reports_linked_count,
        }


def _ensure_tz(dt: datetime | None) -> datetime:
    cur = dt or now_shanghai()
    return cur if cur.tzinfo is not None else cur.replace(tzinfo=SHANGHAI)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_yuan(cents: int | None, *, signed: bool = False) -> str:
    if cents is None:
        return "—"
    yuan = cents / 100.0
    if signed:
        return f"{yuan:+,.2f} 元"
    return f"{yuan:,.2f} 元"


def _fmt_price(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.2f}"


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
        return dt.astimezone(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return dt_str[:19]


def _scan_report_html_index(
    reports_dir: Path,
    *,
    accounts_dir: Path | None = None,
) -> dict[str, str]:
    """扫描 reports/ 目录（优先 `.report_index.json`，回退 `<meta>` 与传统文件名），返回 run_id -> 相对路径映射。"""
    return scan_run_reports(reports_dir, accounts_dir=accounts_dir)


def _build_account_record(
    state: AccountState,
    nav_snaps: list[AccountSnapshot],
    events: list[LedgerEvent],
    *,
    strategy_name: str,
    latest_report_filename: str | None,
    featured_strategy_id: str | None = None,
    category_code: str = "other",
    category_label: str = "其他 / 未分类",
    account_report_href: str | None = None,
    latest_backtest_href: str | None = None,
    latest_backtest_id: str | None = None,
) -> dict[str, Any]:
    ordered_nav = sorted(nav_snaps, key=lambda s: s.trading_day)
    latest_nav = ordered_nav[-1] if ordered_nav else None

    total_fees_cents = sum(ev.commission_cents + ev.stamp_tax_cents + ev.slippage_cents for ev in events)
    filled_buys = sum(1 for ev in events if ev.event_type == "order_filled" and ev.side == "buy")
    filled_sells = sum(1 for ev in events if ev.event_type == "order_filled" and ev.side == "sell")
    rejected_count = sum(1 for ev in events if ev.event_type == "order_rejected")
    cost_basis_total_cents = sum(pos.cost_basis_cents for pos in state.positions.values())
    locked_positions_count = sum(1 for pos in state.positions.values() if pos.locked_today_shares > 0)

    has_unsettled_activity = bool(
        state.last_trading_day
        and (latest_nav is None or state.last_trading_day > latest_nav.trading_day)
        and (filled_buys > 0 or filled_sells > 0)
    )
    is_active = bool(len(state.positions) > 0 or filled_buys > 0 or filled_sells > 0)

    nav_points = [
        {
            "trading_day": snap.trading_day,
            "total_return_pct": snap.total_return_pct,
            "equity_cents": snap.equity_cents,
            "cash_cents": snap.cash_cents,
            "market_value_cents": snap.market_value_cents,
            "missing_price_symbols": list(snap.missing_price_symbols),
        }
        for snap in ordered_nav
    ]

    return {
        "account_id": state.account_id,
        "strategy_id": state.strategy_id,
        "strategy_name": strategy_name,
        "strategy_version": state.strategy_version,
        "category_code": category_code,
        "category_label": category_label,
        "is_active": is_active,
        "activity_state": "active" if is_active else "idle",
        "is_leader": bool(featured_strategy_id and state.strategy_id == featured_strategy_id),
        "initial_cash_cents": state.initial_cash_cents,
        "cash_cents": state.cash_cents,
        "cost_basis_total_cents": cost_basis_total_cents,
        "realized_pnl_cents": state.realized_pnl_cents,
        "total_fees_cents": total_fees_cents,
        "positions_count": len(state.positions),
        "locked_positions_count": locked_positions_count,
        "filled_buys": filled_buys,
        "filled_sells": filled_sells,
        "rejected_count": rejected_count,
        "last_trading_day": state.last_trading_day,
        "latest_nav_day": latest_nav.trading_day if latest_nav else None,
        "latest_equity_cents": latest_nav.equity_cents if latest_nav else None,
        "latest_market_value_cents": latest_nav.market_value_cents if latest_nav else None,
        "latest_unrealized_pnl_cents": latest_nav.unrealized_pnl_cents if latest_nav else None,
        "total_return_pct": latest_nav.total_return_pct if latest_nav else None,
        "max_drawdown_pct": compute_max_drawdown_pct(ordered_nav),
        "has_unsettled_activity": has_unsettled_activity,
        "nav_history": nav_points,
        "latest_report_filename": latest_report_filename,
        "account_report_href": account_report_href,
        "latest_backtest_href": latest_backtest_href,
        "latest_backtest_id": latest_backtest_id,
    }


def build_dashboard_data(
    settings: Settings,
    *,
    title: str | None = None,
    now: datetime | None = None,
    recent_trades_limit: int = 120,
    recent_runs_limit: int = 80,
    featured_strategy_id: str | None = None,
    strategy_meta: Mapping[str, Mapping[str, Any]] | None = None,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """仅从 ledger 公开只读接口与 reports/ 目录聚合本机私人多策略看板数据。"""
    now_dt = _ensure_tz(now)
    featured_sid = _resolve_featured_strategy_id(settings, featured_strategy_id)
    ctx = build_sanitize_context(settings, include_account_amounts=True)
    reports_dir = settings.path("reports").expanduser().resolve()
    acc_dir = default_account_reports_dir(settings)
    report_index = _scan_report_html_index(reports_dir, accounts_dir=acc_dir)
    account_report_paths = scan_account_report_paths(settings)
    strategy_meta_map = (
        strategy_meta
        if strategy_meta is not None
        else get_strategy_meta_from_provider(settings)
    )
    custom_cat_labels = settings.strategy_category_labels()
    backtest_links = find_latest_backtest_links_by_strategy(
        settings,
        from_dir=reports_dir,
        backtests=backtests,
        multifactor_studies=multifactor_studies,
    )

    all_run_rows = list_runs(settings)
    obs_by_run = get_all_latest_observations(settings) if all_run_rows else {}
    strategy_names: dict[str, str] = {}
    for sid_k, sm in strategy_meta_map.items():
        if isinstance(sm, Mapping) and sm.get("name"):
            strategy_names[sid_k] = sanitize_text(str(sm["name"]), ctx)
    stock_names: dict[str, str] = {}
    latest_report_by_strategy_ver: dict[tuple[str, str], str] = {}

    run_cards: list[dict[str, Any]] = []
    obs_all: list[ObservationRecord] = []
    obs_by_strategy: dict[str, list[ObservationRecord]] = defaultdict(list)
    obs_runs_all: set[str] = set()
    obs_runs_by_strategy: dict[str, set[str]] = defaultdict(set)
    total_runs_by_strategy: Counter[str] = Counter()

    for idx, row in enumerate(all_run_rows):
        run_id = str(row["run_id"])
        sid = str(row["strategy_id"])
        sver = str(row["strategy_version"])
        stage = str(row["stage"])
        total_runs_by_strategy[sid] += 1

        rep_fname = report_index.get(run_id)
        if rep_fname and (sid, sver) not in latest_report_by_strategy_ver:
            latest_report_by_strategy_ver[(sid, sver)] = rep_fname

        obs_recs = obs_by_run.get(run_id, ())
        if obs_recs:
            obs_all.extend(obs_recs)
            obs_by_strategy[sid].extend(obs_recs)
            obs_runs_all.add(run_id)
            obs_runs_by_strategy[sid].add(run_id)

        plan_loaded = None
        if idx < recent_runs_limit or sid not in strategy_names:
            try:
                plan_loaded = load_run(settings, run_id).plan
            except Exception:  # noqa: BLE001
                plan_loaded = None

        if plan_loaded is not None:
            if plan_loaded.strategy_name:
                strategy_names.setdefault(sid, sanitize_text(plan_loaded.strategy_name, ctx))
            for cand in plan_loaded.candidates:
                if cand.name and cand.symbol not in stock_names:
                    stock_names[cand.symbol] = sanitize_text(cand.name, ctx)

        if idx < recent_runs_limit:
            cands = plan_loaded.candidates if plan_loaded is not None else []
            consider_cnt = sum(1 for c in cands if c.action == "consider")
            watch_cnt = sum(1 for c in cands if c.action == "watch")
            skip_cnt = sum(1 for c in cands if c.action == "skip")
            insuff_cnt = sum(1 for c in cands if c.action == "insufficient_evidence")
            gap_cnt = len(plan_loaded.gaps) if plan_loaded is not None else 0
            run_cards.append(
                {
                    "run_id": run_id,
                    "strategy_id": sid,
                    "strategy_name": strategy_names.get(sid, sid),
                    "strategy_version": sver,
                    "stage": stage,
                    "stage_label": STAGE_LABELS.get(stage, stage),
                    "as_of_date": str(row["as_of_date"]),
                    "archived_at": str(row["archived_at"]),
                    "retrospective": bool(row.get("retrospective")),
                    "source_run_id": row.get("source_run_id"),
                    "candidates_count": len(cands),
                    "consider_count": consider_cnt,
                    "watch_count": watch_cnt,
                    "skip_count": skip_cnt,
                    "insufficient_count": insuff_cnt,
                    "gap_count": gap_cnt,
                    "report_filename": rep_fname,
                }
            )

    raw_accounts = list_accounts(settings)
    accounts: list[dict[str, Any]] = []
    positions_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    symbol_holder_strategies: dict[str, set[str]] = defaultdict(set)

    for item in raw_accounts:
        sid = str(item["strategy_id"])
        sver = str(item["strategy_version"])
        state = load_account(settings, sid, sver)
        nav_snaps = load_nav_history(settings, sid, sver)
        events = load_account_events(settings, sid, sver)
        sname = strategy_names.get(sid, sid)
        raw_smeta = strategy_meta_map.get(sid)
        smeta = raw_smeta if isinstance(raw_smeta, Mapping) else {}
        cat_code, cat_label, _ = resolve_category_display(
            smeta.get("category"),
            custom_labels=custom_cat_labels,
        )
        cat_label = sanitize_text(cat_label, ctx)
        acc_path = account_report_paths.get(state.account_id)
        acc_href = rel_href(reports_dir, acc_path) if acc_path else None
        bt_info = backtest_links.get(sid)
        bt_href = str(bt_info["href"]) if isinstance(bt_info, dict) and bt_info.get("href") else None
        bt_id = str(bt_info["record_id"]) if isinstance(bt_info, dict) and bt_info.get("record_id") else None

        acc_rec = _build_account_record(
            state,
            nav_snaps,
            events,
            strategy_name=sname,
            latest_report_filename=latest_report_by_strategy_ver.get((sid, sver)),
            featured_strategy_id=featured_sid,
            category_code=cat_code,
            category_label=cat_label,
            account_report_href=acc_href,
            latest_backtest_href=bt_href,
            latest_backtest_id=bt_id,
        )
        accounts.append(acc_rec)

        for sym, pos in sorted(state.positions.items()):
            symbol_holder_strategies[sym].add(sid)
            weight_pct = (
                round(pos.cost_basis_cents * 100.0 / state.initial_cash_cents, 2)
                if state.initial_cash_cents > 0
                else None
            )
            positions_rows.append(
                {
                    "account_id": state.account_id,
                    "strategy_id": sid,
                    "strategy_name": sname,
                    "strategy_version": sver,
                    "is_leader": bool(featured_sid and sid == featured_sid),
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

        for ev in events:
            if ev.event_type not in ("order_filled", "order_rejected"):
                continue
            fees_cents = ev.commission_cents + ev.stamp_tax_cents + ev.slippage_cents
            raw_detail = ev.reject_reason if ev.event_type == "order_rejected" else ev.note
            detail = sanitize_account_event_text(ev.event_type, ev.reject_code, raw_detail, ctx) or ""
            trade_rows.append(
                {
                    "account_id": state.account_id,
                    "strategy_id": sid,
                    "strategy_name": sname,
                    "strategy_version": sver,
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
                    "report_filename": report_index.get(ev.run_id) if ev.run_id else None,
                }
            )

    accounts.sort(
        key=lambda a: (
            0 if a["is_leader"] else 1,
            0 if a["positions_count"] > 0 else 1,
            -(int((a["last_trading_day"] or "0000-00-00").replace("-", ""))),
            a["account_id"],
        )
    )

    for prow in positions_rows:
        holders = sorted(symbol_holder_strategies.get(prow["symbol"], set()))
        prow["resonance_count"] = len(holders)
        prow["resonance_strategies"] = holders

    positions_rows.sort(
        key=lambda p: (
            0 if p["is_leader"] else 1,
            -p["resonance_count"],
            p["strategy_id"],
            p["symbol"],
        )
    )

    trade_rows.sort(key=lambda t: (t["timestamp"], t["account_id"], t["symbol"]), reverse=True)
    total_trades_count = len(trade_rows)
    total_filled_count = sum(1 for t in trade_rows if t["event_type"] == "order_filled")
    total_rejected_count = sum(1 for t in trade_rows if t["event_type"] == "order_rejected")
    recent_trades = trade_rows[: max(1, int(recent_trades_limit))]

    obs_overall = _aggregate_observations(
        obs_all,
        runs_with_obs_count=len(obs_runs_all),
        total_runs_count=len(all_run_rows),
    )
    obs_strategy_rows: list[dict[str, Any]] = []
    for sid in sorted(obs_by_strategy.keys()):
        agg = _aggregate_observations(
            obs_by_strategy[sid],
            runs_with_obs_count=len(obs_runs_by_strategy[sid]),
            total_runs_count=total_runs_by_strategy[sid],
        )
        obs_strategy_rows.append(
            {
                "strategy_id": sid,
                "strategy_name": strategy_names.get(sid, sid),
                **agg,
            }
        )

    all_days = [
        d
        for d in (
            *(a["last_trading_day"] for a in accounts),
            *(a["latest_nav_day"] for a in accounts),
            *(r["as_of_date"] for r in run_cards),
        )
        if d
    ]
    latest_day = max(all_days) if all_days else None

    strategy_catalog: dict[str, str] = {}
    for a in accounts:
        strategy_catalog.setdefault(a["strategy_id"], a["strategy_name"])
    for r in run_cards:
        strategy_catalog.setdefault(r["strategy_id"], r["strategy_name"])

    all_nav_days = sorted(
        {
            str(p["trading_day"])
            for a in accounts
            for p in (a.get("nav_history") or ())
            if p.get("trading_day")
        }
    )
    benchmarks = align_paper_benchmark_curves(
        settings,
        all_nav_days,
        strategy_nav_by_day=None,
        benchmark_bars_by_code=benchmark_bars_by_code,
        primary_code="000852.SH",
    )

    nav_hrefs = site_nav_hrefs(settings, reports_dir)
    display_cfg = settings.report_display_config()

    return {
        "title": sanitize_text(title or DEFAULT_DASHBOARD_TITLE, ctx),
        "generated_at": now_dt.isoformat(),
        "latest_day": latest_day,
        "nav_hrefs": nav_hrefs,
        "hide_technical_ids": display_cfg.hide_technical_ids,
        "summary": {
            "accounts_count": len(accounts),
            "active_accounts_count": sum(1 for a in accounts if a["is_active"]),
            "idle_accounts_count": sum(1 for a in accounts if not a["is_active"]),
            "accounts_with_positions": sum(1 for a in accounts if a["positions_count"] > 0),
            "active_positions_count": len(positions_rows),
            "unique_held_symbols_count": len(symbol_holder_strategies),
            "resonance_symbols_count": sum(1 for s in symbol_holder_strategies.values() if len(s) >= 2),
            "total_trades_count": total_trades_count,
            "filled_trades_count": total_filled_count,
            "rejected_trades_count": total_rejected_count,
            "total_runs_count": len(all_run_rows),
            "shown_runs_count": len(run_cards),
            "reports_linked_count": sum(1 for r in run_cards if r["report_filename"]),
        },
        "strategy_catalog": [
            {"strategy_id": sid, "strategy_name": sname}
            for sid, sname in sorted(
                strategy_catalog.items(),
                key=lambda kv: (0 if (featured_sid and kv[0] == featured_sid) else 1, kv[0]),
            )
        ],
        "benchmarks": benchmarks,
        "accounts": accounts,
        "positions": positions_rows,
        "recent_trades": recent_trades,
        "observation_reviews": {
            "overall": obs_overall,
            "by_strategy": obs_strategy_rows,
        },
        "runs": run_cards,
    }


_DASHBOARD_EXTRA_CSS = f"""
{SITE_NAV_CSS}
.svg-box{{border:1px solid var(--line);border-radius:10px;background:#fff;padding:12px 14px;margin:14px 0}}
.svg-head{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:8px}}
.svg-title{{font-weight:700;font-size:13.5px;color:var(--ink)}}
.svg-legend{{display:flex;gap:7px;flex-wrap:wrap;font-size:12px;color:var(--ink2)}}
.lg-item{{display:inline-flex;align-items:center;gap:5px}}
.lg-swatch{{display:inline-block;width:14px;height:3px;border-radius:2px}}
.chart-svg{{width:100%;height:auto;display:block}}
{CHART_INTERACTIVE_CSS}
.notice-unsettled{{border:1px solid #f59e0b;background:#fffbeb;border-radius:8px;padding:9px 13px;font-size:12.8px;color:#92400e;margin:8px 0 12px}}
.notice-missing{{border:1px dashed #cbd5e1;background:#f8fafc;border-radius:8px;padding:9px 13px;font-size:12.5px;color:var(--ink2);margin:8px 0 12px}}
.pill-local{{display:inline-block;background:rgba(251,191,36,.22);color:#fef3c7;border:1px solid rgba(251,191,36,.45);font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px}}
.b-leader{{background:#fef3c7;color:#92400e;border:1px solid #f59e0b}}
.b-cat{{background:#ede9fe;color:#5b21b6}}
.b-idle{{background:#f1f5f9;color:#64748b}}
.b-lock{{background:#fef3c7;color:#92400e}}
.b-sellable{{background:#dcfce7;color:#166534}}
.b-buy{{background:#ffe4e6;color:#be123c}}
.b-sell{{background:#dcfce7;color:#166534}}
.b-rej{{background:#fee2e2;color:#991b1b}}
.b-res{{background:#e0e7ff;color:#3730a3}}
tr.leader-row{{background:#fffdf5}}
tr.leader-row:hover{{background:#fef9e7}}
.sub-line{{font-size:11.8px;color:var(--ink3);margin-top:2px}}
.strat-link{{color:var(--ink);font-weight:800;text-decoration:none;border-bottom:1px dashed #94a3b8}}
.strat-link:hover{{color:#1d4ed8;border-bottom-color:#1d4ed8}}
.action-links{{display:flex;gap:6px;flex-wrap:wrap;align-items:center}}
.btn-link-bt{{display:inline-block;padding:3px 8px;border-radius:6px;border:1px solid #fde68a;background:#fffbeb;color:#92400e;font-weight:700;font-size:11.8px;text-decoration:none;white-space:nowrap}}
.btn-link-bt:hover{{background:#fef3c7;border-color:#f59e0b}}
.view-switch{{display:inline-flex;border:1px solid #cbd5e1;border-radius:8px;background:#f1f5f9;padding:3px;gap:2px;flex-wrap:wrap}}
.view-btn{{font:inherit;font-size:12.2px;font-weight:700;padding:5px 11px;border:none;border-radius:6px;background:transparent;color:var(--ink2);cursor:pointer;white-space:nowrap}}
.view-btn:hover{{color:var(--ink)}}
.view-btn.active{{background:#0f172a;color:#fff;box-shadow:0 1px 2px rgba(15,23,42,.15)}}
""".strip()

_DASHBOARD_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');

  const navBox = document.getElementById('paper-nav-chart');
  const chartViewBtns = Array.from(document.querySelectorAll('[data-chart-view]'));
  const applyChartPreset = (mode) => {
    if (!navBox || typeof navBox.__setChartVisibility !== 'function') return;
    const ctrl = navBox.querySelector('.chart-controls');
    const hasMultiActive = Boolean(ctrl && ctrl.dataset.hasMultiActive === '1');
    const hasAnyActive = Boolean(ctrl && ctrl.dataset.hasAnyActive === '1');
    const hasAnyMulti = Boolean(ctrl && ctrl.dataset.hasAnyMulti === '1');
    navBox.__setChartVisibility((s) => {
      const grp = (s && s.group) || '';
      if (grp === 'benchmark') return undefined;
      if (mode === 'all') return true;
      if (mode === 'idle') return grp === 'idle';
      if (hasMultiActive) return grp === 'active_multi';
      if (hasAnyActive) return grp === 'active_multi' || grp === 'active_single';
      if (hasAnyMulti) return grp !== 'active_single';
      return true;
    });
    for (const cb of chartViewBtns) {
      const isAct = (cb.dataset.chartView || '') === mode;
      cb.classList.toggle('active', isAct);
      cb.setAttribute('aria-pressed', isAct ? 'true' : 'false');
    }
  };
  for (const cb of chartViewBtns) {
    cb.addEventListener('click', () => {
      applyChartPreset(cb.dataset.chartView || 'focus');
    });
  }

  const accRoot = document.getElementById('accounts-table');
  if (accRoot) {
    const viewBtns = Array.from(document.querySelectorAll('[data-acc-view]'));
    const accSearch = document.getElementById('acc-search');
    const accCatSel = document.getElementById('acc-cat-filter');
    const accReset = document.getElementById('acc-reset');
    const accCounter = document.getElementById('acc-count');
    const accEmpty = document.getElementById('acc-empty-row');
    const accItems = Array.from(accRoot.querySelectorAll('tr[data-acc-row]'), (el) => ({
      el,
      state: el.dataset.activity || 'idle',
      cat: el.dataset.category || '',
      text: (el.dataset.search || '').toLocaleLowerCase(),
    }));
    const activeCnt = accItems.filter((x) => x.state === 'active').length;
    const idleCnt = accItems.filter((x) => x.state === 'idle').length;
    let curView = (activeCnt > 0 && idleCnt > 0) ? 'active' : 'all';

    const applyAcc = () => {
      const q = accSearch ? accSearch.value.trim().toLocaleLowerCase() : '';
      const cat = accCatSel ? accCatSel.value : '';
      let shown = 0;
      for (const item of accItems) {
        const okView = curView === 'all' || item.state === curView;
        const okCat = cat === '' || item.cat === cat;
        const okText = q === '' || item.text.includes(q);
        const vis = okView && okCat && okText;
        item.el.hidden = !vis;
        if (vis) shown += 1;
      }
      if (accEmpty) accEmpty.hidden = shown > 0;
      for (const b of viewBtns) {
        const isAct = (b.dataset.accView || 'all') === curView;
        b.classList.toggle('active', isAct);
        b.setAttribute('aria-pressed', isAct ? 'true' : 'false');
      }
      if (accCounter) {
        accCounter.textContent = '显示 ' + shown + ' / ' + accItems.length + ' 个账户（活跃 ' + activeCnt + ' · 空仓归档 ' + idleCnt + '）';
      }
    };
    for (const b of viewBtns) {
      b.addEventListener('click', () => {
        curView = b.dataset.accView || 'all';
        applyAcc();
        applyChartPreset(curView === 'active' ? 'focus' : curView);
      });
    }
    if (accSearch) accSearch.addEventListener('input', applyAcc);
    if (accCatSel) accCatSel.addEventListener('change', applyAcc);
    if (accReset) {
      accReset.addEventListener('click', () => {
        curView = 'all';
        if (accSearch) accSearch.value = '';
        if (accCatSel) accCatSel.value = '';
        applyAcc();
        applyChartPreset('all');
      });
    }
    applyAcc();
  }

  const bindTable = (rootId) => {
    const root = document.getElementById(rootId);
    if (!root) return;
    const input = document.querySelector('[data-filter="' + rootId + '"]');
    const stratSel = document.querySelector('[data-strategy-filter="' + rootId + '"]');
    const kindSel = document.querySelector('[data-kind-filter="' + rootId + '"]');
    const resetBtn = document.querySelector('[data-reset-filter="' + rootId + '"]');
    const counter = document.querySelector('[data-count="' + rootId + '"]');
    const items = Array.from(root.querySelectorAll('[data-item]'), (el) => ({
      el,
      text: (el.dataset.search || '').toLocaleLowerCase(),
      strategy: el.dataset.strategy || '',
      kind: el.dataset.kind || '',
    }));
    const apply = () => {
      const q = input ? input.value.trim().toLocaleLowerCase() : '';
      const st = stratSel ? stratSel.value : '';
      const kd = kindSel ? kindSel.value : '';
      let shown = 0;
      for (const item of items) {
        const okText = q === '' || item.text.includes(q);
        const okStrat = st === '' || item.strategy === st;
        const okKind = kd === '' || item.kind === kd;
        const vis = okText && okStrat && okKind;
        item.el.hidden = !vis;
        if (vis) shown += 1;
      }
      if (counter) counter.textContent = '显示 ' + shown + ' / ' + items.length + ' 条';
    };
    if (input) input.addEventListener('input', apply);
    if (stratSel) stratSel.addEventListener('change', apply);
    if (kindSel) kindSel.addEventListener('change', apply);
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        if (input) input.value = '';
        if (stratSel) stratSel.value = '';
        if (kindSel) kindSel.value = '';
        apply();
      });
    }
    apply();
  };
  bindTable('positions-table');
  bindTable('trades-table');
  bindTable('runs-table');
})();
""".strip()


def _report_link_html(filename: str | None, *, allow_href: bool, label: str = "打开研报") -> str:
    if not filename:
        return '<span class="muted small">未导出</span>'
    if allow_href:
        return f'<a class="btn-link" href="{_esc(filename)}">{_esc(label)}</a>'
    return f'<span class="badge">{_esc(filename)}</span>'


def render_dashboard_html(
    data: dict[str, Any],
    *,
    allow_report_links: bool = True,
    hide_technical_ids: bool | None = None,
) -> str:
    """将聚合后的私人看板数据渲染为单文件离线 HTML（零外链，禁用 JS 仍完整可读）。"""
    title = str(data["title"])
    generated_at = _fmt_dt(str(data["generated_at"]))
    latest_day = data.get("latest_day") or "尚无记录"
    summary = data["summary"]
    accounts = data["accounts"]
    positions = data["positions"]
    trades = data["recent_trades"]
    obs = data["observation_reviews"]
    runs = data["runs"]
    catalog = data["strategy_catalog"]
    hide_ids = (
        bool(data.get("hide_technical_ids"))
        if hide_technical_ids is None
        else bool(hide_technical_ids)
    )
    raw_nav = data.get("nav_hrefs") if isinstance(data.get("nav_hrefs"), Mapping) else {}
    home_href = str(raw_nav.get("home_href") or "../index.html")
    backtest_href = str(raw_nav.get("backtest_href") or "../data/backtests/index.html")
    paper_href = str(raw_nav.get("paper_href") or DEFAULT_DASHBOARD_FILENAME)

    site_nav_html = (
        render_site_nav(
            "",
            active="paper",
            breadcrumbs=(("总览入口", home_href), ("模拟盘中心", None)),
            home_href=home_href,
            backtest_href=backtest_href,
            paper_href=paper_href,
        )
        if allow_report_links
        else ""
    )

    if hide_ids:
        strat_options = "".join(
            f'<option value="{_esc(c["strategy_id"])}">{_esc(c["strategy_name"])}</option>'
            for c in catalog
        )
    else:
        strat_options = "".join(
            f'<option value="{_esc(c["strategy_id"])}">{_esc(c["strategy_name"])} ({_esc(c["strategy_id"])})</option>'
            for c in catalog
        )

    # 1. 多策略归一化净值对比曲线（可交互 SVG + 宽基基准叠加 + 默认聚焦活跃≥2日策略）
    nav_accounts = [a for a in accounts if a.get("nav_history")]
    unsettled_accounts = [a for a in accounts if a.get("has_unsettled_activity")]
    bench_info = data.get("benchmarks") if isinstance(data.get("benchmarks"), Mapping) else {}
    bench_curves = list(bench_info.get("curves") or ())
    missing_benches = list(bench_info.get("missing_benchmarks") or ())

    nav_parts: list[str] = [
        f'<p class="notice-bar"><strong>扣费模拟账本口径</strong>：{_esc(ACCOUNT_DISCLAIMER)}。'
        '各策略资金完全独立核算，不跨策略合并虚构总资金；每条策略严格从自身首条有效净值日开始绘制，建账前留空不拉线。</p>'
    ]
    if unsettled_accounts:
        unsettled_labels = "、".join(
            f"{a['strategy_name']} v{a['strategy_version']}" for a in unsettled_accounts
        )
        nav_parts.append(
            f'<p class="notice-unsettled"><strong>盘中未结算提醒（含今日新成交·待盘后盯市）</strong>：'
            f'{_esc(unsettled_labels)} 今日盘中已有新成交；下方净值曲线仅反映截至最近盯市日的收盘净值，待今日盘后盯市后更新最新净值。</p>'
        )

    if nav_accounts:
        has_multi_active = any(
            bool(a.get("is_active")) and len(a.get("nav_history") or ()) >= 2 for a in nav_accounts
        )
        has_any_active = any(bool(a.get("is_active")) for a in nav_accounts)
        has_any_multi = any(len(a.get("nav_history") or ()) >= 2 for a in nav_accounts)
        idle_nav_cnt = sum(1 for a in nav_accounts if not a.get("is_active"))
        focus_cnt = sum(
            1
            for a in nav_accounts
            if (
                (bool(a.get("is_active")) and len(a.get("nav_history") or ()) >= 2)
                if has_multi_active
                else (
                    bool(a.get("is_active"))
                    if has_any_active
                    else (len(a.get("nav_history") or ()) >= 2 if has_any_multi else True)
                )
            )
        )

        chart_series: list[dict[str, Any]] = []
        for idx, a in enumerate(nav_accounts):
            hist = a["nav_history"]
            pts = [
                (str(p["trading_day"]), round(1.0 + float(p["total_return_pct"]) / 100.0, 6))
                for p in hist
            ]
            n_days = len(pts)
            is_active = bool(a.get("is_active"))
            is_unsettled = bool(a.get("has_unsettled_activity"))
            if is_active and n_days >= 2:
                grp = "active_multi"
            elif is_active:
                grp = "active_single"
            else:
                grp = "idle"

            if has_multi_active:
                default_vis = is_active and n_days >= 2
            elif has_any_active:
                default_vis = is_active
            elif has_any_multi:
                default_vis = n_days >= 2
            else:
                default_vis = True

            if is_unsettled:
                lg_badge = "含今日新成交·待盘后盯市"
                lg_badge_cls = "lg-badge-warn"
            elif not is_active:
                lg_badge = "空仓归档"
                lg_badge_cls = "lg-badge-muted"
            elif n_days < 2:
                lg_badge = "仅1日快照"
                lg_badge_cls = "lg-badge-muted"
            else:
                lg_badge = None
                lg_badge_cls = ""

            ret_str = f"{a['total_return_pct']:+.2f}%" if a["total_return_pct"] is not None else "—"
            chart_series.append(
                {
                    "label": f"{a['strategy_name']} v{a['strategy_version']}",
                    "points": pts,
                    "color": _SERIES_COLORS[idx % len(_SERIES_COLORS)],
                    "stroke_width": 2.2 if is_active else 1.6,
                    "show_cum_return": True,
                    "visible": default_vis,
                    "legend_value": f"({ret_str})",
                    "legend_badge": lg_badge,
                    "legend_badge_class": lg_badge_cls,
                    "tooltip_note": "含今日新成交·待盘后盯市" if is_unsettled else None,
                    "series_key": f"account:{a['account_id']}",
                    "group": grp,
                }
            )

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
                    "stroke_width": 1.8 if bc.get("default_visible_dashboard", True) else 1.5,
                    "show_cum_return": True,
                    "visible": bool(bc.get("default_visible_dashboard", True)),
                    "legend_value": f"(自 {bc_start} 起 {bc_ret:+.2f}%)",
                    "legend_badge": "宽基基准",
                    "legend_badge_class": "lg-badge-bench",
                    "series_key": f"bench:{bc_code}",
                    "group": "benchmark",
                }
            )

        idle_chart_btn = (
            f'<button type="button" class="view-btn" data-chart-view="idle" aria-pressed="false">仅看空仓归档 ({idle_nav_cnt})</button>'
            if idle_nav_cnt > 0
            else ""
        )
        focus_label = (
            f"活跃≥2日 ({focus_cnt})"
            if has_multi_active
            else (f"活跃账户 ({focus_cnt})" if has_any_active else f"默认聚焦 ({focus_cnt})")
        )
        controls_html = (
            f'<div class="chart-controls" data-has-multi-active="{1 if has_multi_active else 0}" '
            f'data-has-any-active="{1 if has_any_active else 0}" '
            f'data-has-any-multi="{1 if has_any_multi else 0}">'
            '<div class="view-switch" role="group" aria-label="净值曲线快速聚焦">'
            f'<button type="button" class="view-btn active" data-chart-view="focus" aria-pressed="true">{_esc(focus_label)}</button>'
            f'<button type="button" class="view-btn" data-chart-view="all" aria-pressed="false">全部账户 ({len(nav_accounts)})</button>'
            f'{idle_chart_btn}'
            '</div>'
            '<span class="small muted">点击图例胶囊可单独显隐任意策略或宽基基准曲线，悬停查看逐日详情（建账前自动跳过）。</span>'
            '</div>'
        )

        timeline_start = bench_info.get("timeline_start")
        timeline_end = bench_info.get("timeline_end")
        if bench_curves and timeline_start and timeline_end:
            chart_title = f"多策略前向模拟归一化净值与宽基基准对比（{timeline_start} 至 {timeline_end}）"
            chart_caption = (
                f"宽基基准按主时间轴起始交易日（{timeline_start}）收盘价归一化为 1.0000；"
                "各策略曲线严格从自身首条有效净值日开始绘制，建账前不拉线；"
                "跨策略因上线日期不同，精确超额以各单策略累计报告为准。"
            )
        else:
            chart_title = "多策略前向模拟归一化净值对比（参考线 1.0000）"
            chart_caption = (
                "各策略曲线严格从自身首条有效净值日开始绘制，建账前不拉线；"
                "跨策略因上线日期不同，精确超额以各单策略累计报告为准。"
            )

        nav_parts.append(
            render_line_chart_svg(
                chart_series,
                width=1040,
                height=295,
                title=chart_title,
                y_format="{:.4f}",
                ref_line=1.0,
                ref_label="1.0000 参考线",
                interactive=True,
                allow_single_point=True,
                toggleable_legend=True,
                box_id="paper-nav-chart",
                controls_html=controls_html,
                caption=chart_caption,
            )
        )
        all_nav_days_count = len({str(p["trading_day"]) for a in nav_accounts for p in a["nav_history"]})
        if all_nav_days_count >= 2 and missing_benches:
            miss_txt = "、".join(f"{m['name']}（{m['board_code']}）" for m in missing_benches)
            nav_parts.append(
                f'<p class="notice-missing"><strong>宽基基准缺数提示</strong>：本地 <code>board_index_bars</code> 缺少 '
                f'{_esc(miss_txt)} 覆盖当前区间的有效日线，已优雅降级不绘制对应基准曲线，绝不静默填零。</p>'
            )
    else:
        nav_parts.append('<div class="empty">尚无日终盯市净值快照，待首个交易日盘后盯市后自动绘制归一化净值对比曲线。</div>')

    # 2. 各独立模拟账户总览表（支持活跃/全部视图切换 + 钻取单策略累计模拟报告 + 快捷跳历史回测/单日操作单）
    acc_cats: dict[str, str] = {}
    acc_rows_html: list[str] = []
    for a in accounts:
        cat_code = str(a.get("category_code") or "other")
        cat_label = str(a.get("category_label") or "其他 / 未分类")
        acc_cats.setdefault(cat_code, cat_label)
        row_cls = ' class="leader-row"' if a["is_leader"] else ""
        badges: list[str] = []
        if a["is_leader"]:
            badges.append('<span class="badge b-leader">对外精选</span>')
        if cat_code != "other":
            badges.append(f'<span class="badge b-cat">{_esc(cat_label)}</span>')
        if not a.get("is_active", True):
            badges.append('<span class="badge b-idle">空仓归档</span>')
        if a["has_unsettled_activity"]:
            badges.append('<span class="badge b-warn">含当日未结算新成交</span>')
        badge_html = (" " + " ".join(badges)) if badges else ""
        pos_txt = f"{a['positions_count']} 只"
        if a["locked_positions_count"] > 0:
            pos_txt += f"（{a['locked_positions_count']} 只 T+1 锁）"
        dd_txt = f"-{a['max_drawdown_pct']:.2f}%" if a["max_drawdown_pct"] is not None else "—"
        trade_stat = f"买 {a['filled_buys']} / 卖 {a['filled_sells']}"
        if a["rejected_count"] > 0:
            trade_stat += f" / 拒 {a['rejected_count']}"

        acc_href = a.get("account_report_href") if allow_report_links else None
        bt_href = a.get("latest_backtest_href") if allow_report_links else None
        acc_tech_tip = f"{a['strategy_id']} · v{a['strategy_version']}"
        if acc_href:
            link_tip = f"进入单策略累计模拟盘报告（{acc_tech_tip}）" if hide_ids else "进入单策略累计模拟盘报告"
            name_html = f'<a class="strat-link" href="{_esc(acc_href)}" title="{_esc(link_tip)}">{_esc(a["strategy_name"])}</a>'
        else:
            name_html = f'<strong title="{_esc(acc_tech_tip)}">{_esc(a["strategy_name"])}</strong>' if hide_ids else f'<strong>{_esc(a["strategy_name"])}</strong>'

        action_parts: list[str] = []
        if acc_href:
            action_parts.append(f'<a class="btn-link" href="{_esc(acc_href)}">累计模拟</a>')
        if a["latest_report_filename"]:
            action_parts.append(_report_link_html(a["latest_report_filename"], allow_href=allow_report_links, label="最新操作单"))
        if bt_href:
            action_parts.append(f'<a class="btn-link-bt" href="{_esc(bt_href)}">历史回测</a>')
        actions_cell = (
            f'<div class="action-links">{"".join(action_parts)}</div>'
            if action_parts
            else '<span class="muted small">未导出</span>'
        )
        search_txt = f"{a['strategy_id']} {a['strategy_name']} {a['strategy_version']} {cat_code} {cat_label}"
        acc_name_cell = (
            f'<td title="{_esc(acc_tech_tip)}">{name_html}{badge_html}</td>'
            if hide_ids
            else f'<td>{name_html}{badge_html}<div class="sub-line"><code>{_esc(a["strategy_id"])}</code> · v{_esc(a["strategy_version"])}</div></td>'
        )
        acc_rows_html.append(
            f'<tr{row_cls} data-acc-row="1" data-activity="{_esc(a.get("activity_state") or "idle")}" '
            f'data-category="{_esc(cat_code)}" data-search="{_esc(search_txt)}">'
            f'{acc_name_cell}'
            f'<td>{_esc(a["last_trading_day"] or "—")}<div class="sub-line">盯市：{_esc(a["latest_nav_day"] or "未盯市")}</div></td>'
            f'<td class="num">{_esc(_fmt_yuan(a["cash_cents"]))}<div class="sub-line">初始：{_esc(_fmt_yuan(a["initial_cash_cents"]))}</div></td>'
            f'<td class="num">{_esc(_fmt_yuan(a["cost_basis_total_cents"]))}<div class="sub-line">{_esc(pos_txt)}</div></td>'
            f'<td class="num">{_esc(_fmt_yuan(a["latest_equity_cents"]))}<div class="sub-line">累计费用：{_esc(_fmt_yuan(a["total_fees_cents"]))}</div></td>'
            f'<td class="num">{_fmt_pct_span(a["total_return_pct"])}<div class="sub-line">最大回撤：{_esc(dd_txt)}</div></td>'
            f'<td class="small">{_esc(trade_stat)}</td>'
            f'<td>{actions_cell}</td>'
            "</tr>"
        )
    if acc_rows_html:
        active_cnt = int(summary.get("active_accounts_count", len(accounts)))
        idle_cnt = int(summary.get("idle_accounts_count", 0))
        cat_opts = "".join(
            f'<option value="{_esc(k)}">{_esc(v)}</option>'
            for k, v in sorted(acc_cats.items(), key=lambda kv: (kv[0] == "other", kv[0]))
        )
        idle_btn = (
            f'<button type="button" class="view-btn" data-acc-view="idle" aria-pressed="false">仅看空仓归档 ({idle_cnt})</button>'
            if idle_cnt > 0
            else ""
        )
        acc_search_placeholder = "搜索策略名或分类..." if hide_ids else "搜索策略名、ID 或分类..."
        accounts_table_html = (
            '<div class="toolbar">'
            '<div class="view-switch" role="group" aria-label="模拟账户活跃视图筛选">'
            f'<button type="button" class="view-btn" data-acc-view="active" aria-pressed="false">活跃 · 有持仓/有成交 ({active_cnt})</button>'
            f'<button type="button" class="view-btn active" data-acc-view="all" aria-pressed="true">全部 · 含空仓归档 ({len(accounts)})</button>'
            f'{idle_btn}'
            '</div>'
            f'<input id="acc-search" type="search" placeholder="{_esc(acc_search_placeholder)}">'
            + (f'<select id="acc-cat-filter" aria-label="策略分类筛选"><option value="">全部分类</option>{cat_opts}</select>' if len(acc_cats) > 1 else "")
            + '<button type="button" class="btn-reset" id="acc-reset">重置</button>'
            '<span class="count-pill" id="acc-count" role="status" aria-live="polite"></span>'
            '</div>'
            '<div class="table-wrap" id="accounts-table"><table>'
            "<thead><tr>"
            "<th>策略账户（点击进单策略模拟报告）</th><th>最近活动 / 盯市日</th><th class=\"num\">可用现金</th>"
            "<th class=\"num\">当前持仓成本</th><th class=\"num\">最新收盘总资产</th>"
            "<th class=\"num\">收盘累计收益</th><th>成交/拒单</th><th>快捷钻取</th>"
            "</tr></thead>"
            f"<tbody>{''.join(acc_rows_html)}"
            '<tr id="acc-empty-row" hidden><td colspan="8"><div class="empty">当前视图下无匹配账户，点击「全部」或「重置」恢复展示。</div></td></tr>'
            "</tbody></table></div>"
        )
    else:
        accounts_table_html = '<div class="empty">当前尚未初始化任何前向模拟账户。</div>'

    # 3. 当前持仓明细
    pos_rows_html: list[str] = []
    for p in positions:
        row_cls = ' class="leader-row"' if p["is_leader"] else ""
        badges = []
        if p["is_leader"]:
            badges.append('<span class="badge b-leader">对外精选</span>')
        if p["resonance_count"] >= 2:
            badges.append(f'<span class="badge b-res">共振 ×{p["resonance_count"]}</span>')
        badge_str = (" " + " ".join(badges)) if badges else ""
        t1_badge = (
            '<span class="badge b-lock">T+1 锁定</span>'
            if p["locked_today_shares"] > 0 and p["sellable_shares"] == 0
            else (
                '<span class="badge b-warn">部分锁定</span>'
                if p["locked_today_shares"] > 0
                else '<span class="badge b-sellable">已解锁可卖</span>'
            )
        )
        kind_val = "locked" if p["locked_today_shares"] > 0 else "sellable"
        wt_str = f"{p['cost_weight_pct']:.2f}%" if p["cost_weight_pct"] is not None else "—"
        search_txt = f"{p['strategy_id']} {p['strategy_name']} {p['symbol']} {p['stock_name']}"
        pos_strat_cell = (
            f'<td title="{_esc(p["strategy_id"])} · v{_esc(p["strategy_version"])}"><strong>{_esc(p["strategy_name"])}</strong>{badge_str}</td>'
            if hide_ids
            else f'<td><strong>{_esc(p["strategy_name"])}</strong>{badge_str}<div class="sub-line"><code>{_esc(p["strategy_id"])}</code></div></td>'
        )
        pos_rows_html.append(
            f'<tr{row_cls} data-item="1" data-strategy="{_esc(p["strategy_id"])}" data-kind="{kind_val}" data-search="{_esc(search_txt)}">'
            f'{pos_strat_cell}'
            f'<td><code>{_esc(p["symbol"])}</code> {_esc(p["stock_name"])}</td>'
            f'<td class="num">{p["total_shares"]:,} 股<div class="sub-line">可卖 {p["sellable_shares"]:,} · 锁 {p["locked_today_shares"]:,}</div></td>'
            f'<td>{t1_badge}</td>'
            f'<td class="num">{_esc(_fmt_price(p["avg_cost_yuan"]))}</td>'
            f'<td class="num">{_esc(_fmt_yuan(p["cost_basis_cents"]))}<div class="sub-line">占初始资金 {_esc(wt_str)}</div></td>'
            f'<td class="small">{_esc(p["first_buy_day"])}<div class="sub-line">最近：{_esc(p["last_buy_day"])}</div></td>'
            "</tr>"
        )
    if pos_rows_html:
        positions_html = (
            '<div class="toolbar">'
            '<label class="filter-lbl" for="pos-search">搜索</label>'
            '<input id="pos-search" type="search" data-filter="positions-table" placeholder="代码、名称或策略...">'
            f'<select data-strategy-filter="positions-table"><option value="">全部策略</option>{strat_options}</select>'
            '<select data-kind-filter="positions-table"><option value="">全部状态</option><option value="sellable">已解锁可卖</option><option value="locked">T+1 锁定</option></select>'
            '<button type="button" class="btn-reset" data-reset-filter="positions-table">清空</button>'
            '<span class="count-pill" data-count="positions-table" role="status" aria-live="polite"></span>'
            "</div>"
            '<div class="table-wrap" id="positions-table"><table>'
            "<thead><tr>"
            "<th>所属策略</th><th>股票</th><th class=\"num\">持股数量</th><th>T+1 状态</th>"
            "<th class=\"num\">成本均价</th><th class=\"num\">持仓成本</th><th>建仓日期</th>"
            "</tr></thead>"
            f"<tbody>{''.join(pos_rows_html)}</tbody></table></div>"
        )
    else:
        positions_html = '<div class="empty">全部前向模拟账户当前均为空仓。</div>'

    # 4. 近期模拟成交与拒单流水
    trade_rows_html: list[str] = []
    for t in trades:
        if t["event_type"] == "order_rejected":
            kind_val = "rejected"
            act_badge = '<span class="badge b-rej">风控拒单</span>'
            shares_txt = f"申 {t['requested_shares']:,} 股"
        elif t["side"] == "buy":
            kind_val = "buy"
            act_badge = '<span class="badge b-buy">模拟买入</span>'
            shares_txt = f"{t['filled_shares']:,} 股"
        else:
            kind_val = "sell"
            act_badge = '<span class="badge b-sell">模拟卖出</span>'
            shares_txt = f"{t['filled_shares']:,} 股"
        pnl_txt = _fmt_yuan(t["realized_pnl_delta_cents"], signed=True) if t["realized_pnl_delta_cents"] else "—"
        search_txt = f"{t['trading_day']} {t['strategy_id']} {t['strategy_name']} {t['symbol']} {t['stock_name']} {t['detail']}"
        trade_strat_cell = (
            f'<td title="{_esc(t["strategy_id"])} · v{_esc(t["strategy_version"])}"><strong>{_esc(t["strategy_name"])}</strong></td>'
            if hide_ids
            else f'<td><strong>{_esc(t["strategy_name"])}</strong><div class="sub-line"><code>{_esc(t["strategy_id"])}</code></div></td>'
        )
        trade_rows_html.append(
            f'<tr data-item="1" data-strategy="{_esc(t["strategy_id"])}" data-kind="{kind_val}" data-search="{_esc(search_txt)}">'
            f'<td class="small">{_esc(t["trading_day"])}<div class="sub-line">{_esc(_fmt_dt(t["timestamp"])[11:])}</div></td>'
            f'{trade_strat_cell}'
            f'<td>{act_badge}</td>'
            f'<td><code>{_esc(t["symbol"])}</code> {_esc(t["stock_name"])}</td>'
            f'<td class="num">{_esc(shares_txt)}<div class="sub-line">原价：{_esc(_fmt_price(t["raw_price"]))}</div></td>'
            f'<td class="num">{_esc(_fmt_yuan(t["gross_cents"]))}<div class="sub-line">费/滑点：{_esc(_fmt_yuan(t["fees_cents"]))}</div></td>'
            f'<td class="num small">{_esc(pnl_txt)}</td>'
            f'<td class="small">{_esc(t["detail"] or "—")}</td>'
            f'<td>{_report_link_html(t["report_filename"], allow_href=allow_report_links, label="研报")}</td>'
            "</tr>"
        )
    if trade_rows_html:
        trades_html = (
            '<div class="toolbar">'
            '<label class="filter-lbl" for="trade-search">搜索</label>'
            '<input id="trade-search" type="search" data-filter="trades-table" placeholder="日期、代码、名称或理由...">'
            f'<select data-strategy-filter="trades-table"><option value="">全部策略</option>{strat_options}</select>'
            '<select data-kind-filter="trades-table"><option value="">全部动作</option><option value="buy">模拟买入</option><option value="sell">模拟卖出</option><option value="rejected">风控拒单</option></select>'
            '<button type="button" class="btn-reset" data-reset-filter="trades-table">清空</button>'
            '<span class="count-pill" data-count="trades-table" role="status" aria-live="polite"></span>'
            "</div>"
            '<div class="table-wrap" id="trades-table"><table>'
            "<thead><tr>"
            "<th>日期/时刻</th><th>策略</th><th>动作</th><th>标的</th>"
            "<th class=\"num\">股数/原价</th><th class=\"num\">成交额/费用</th><th class=\"num\">已实现盈亏</th><th>明细/拒单原因</th><th>研报</th>"
            "</tr></thead>"
            f"<tbody>{''.join(trade_rows_html)}</tbody></table></div>"
        )
    else:
        trades_html = '<div class="empty">尚无模拟成交或风控拒单流水。</div>'

    # 5. 原名单观察复盘（物理分栏）
    obs_overall = obs["overall"]
    obs_parts: list[str] = [
        f'<p class="notice-obs"><strong>原名单观察口径（独立账本）</strong>：{_esc(OBSERVATION_DISCLAIMER)}。</p>'
    ]
    by_h = obs_overall.get("by_horizon") or {}
    has_any_obs = any(int((by_h.get(str(h)) or {}).get("total_count", 0)) > 0 for h in STANDARD_OBSERVATION_HORIZONS)
    if has_any_obs:
        bars = [
            _render_bucket_bars(f"T+{h} 原名单收益分布", by_h[str(h)])
            for h in STANDARD_OBSERVATION_HORIZONS
            if str(h) in by_h
        ]
        obs_parts.append(f'<div class="chart-grid">{"".join(bars)}</div>')
        strat_obs_rows: list[str] = []
        for s_obs in obs["by_strategy"]:
            sh = s_obs.get("by_horizon") or {}
            cells: list[str] = []
            for h in STANDARD_OBSERVATION_HORIZONS:
                hs = sh.get(str(h)) or {}
                cnt = int(hs.get("observed_count", 0))
                if cnt > 0:
                    cells.append(
                        f'<td class="num">{_fmt_pct_span(hs.get("mean_return_pct"))}'
                        f'<div class="sub-line">胜率 {hs.get("win_rate_pct", 0):.1f}% · {cnt} 条</div></td>'
                    )
                else:
                    pend = int(hs.get("pending_count", 0))
                    cells.append(f'<td class="num muted small">待到达 {pend}</td>')
            trig = f"{s_obs['trigger_rate_pct']:.1f}%" if s_obs.get("trigger_rate_pct") is not None else "—"
            obs_strat_cell = (
                f'<td title="{_esc(s_obs["strategy_id"])}"><strong>{_esc(s_obs["strategy_name"])}</strong></td>'
                if hide_ids
                else f'<td><strong>{_esc(s_obs["strategy_name"])}</strong><div class="sub-line"><code>{_esc(s_obs["strategy_id"])}</code></div></td>'
            )
            strat_obs_rows.append(
                "<tr>"
                f'{obs_strat_cell}'
                f'<td class="num">{s_obs["reviewed_runs_count"]} / {s_obs["total_runs_count"]}</td>'
                f'<td class="num">{_esc(trig)}</td>'
                f'{"".join(cells)}'
                "</tr>"
            )
        if strat_obs_rows:
            obs_parts.append(
                '<div class="table-wrap"><table>'
                "<thead><tr><th>策略</th><th class=\"num\">已复盘/总归档</th><th class=\"num\">T+1 限价触发率</th>"
                "<th class=\"num\">T+1 均值/红盘率</th><th class=\"num\">T+3 均值/红盘率</th><th class=\"num\">T+5 均值/红盘率</th></tr></thead>"
                f"<tbody>{''.join(strat_obs_rows)}</tbody></table></div>"
            )
    else:
        obs_parts.append('<div class="empty">尚无已归档的原名单 T+1 / T+3 / T+5 观察复盘记录，待盘后复盘运行后自动展示。</div>')

    # 6. 运行归档与离线研报入口
    run_rows_html: list[str] = []
    for r in runs:
        stage_badge = '<span class="badge b-pass">交易前复核</span>' if r["stage"] == "confirm" else '<span class="badge">盘后初选</span>'
        if r["retrospective"]:
            stage_badge += ' <span class="badge b-warn">事后补查</span>'
        cand_summary = f"可考虑 {r['consider_count']} / 观察 {r['watch_count']} / 放弃 {r['skip_count']}"
        if r["insufficient_count"] > 0:
            cand_summary += f" / 缺证 {r['insufficient_count']}"
        search_txt = f"{r['as_of_date']} {r['strategy_id']} {r['strategy_name']} {r['run_id']} {r['stage_label']}"
        run_strat_cell = (
            f'<td title="{_esc(r["strategy_id"])} · v{_esc(r["strategy_version"])}"><strong>{_esc(r["strategy_name"])}</strong></td>'
            if hide_ids
            else f'<td><strong>{_esc(r["strategy_name"])}</strong><div class="sub-line"><code>{_esc(r["strategy_id"])}</code> · v{_esc(r["strategy_version"])}</div></td>'
        )
        run_id_cell = (
            f'<code title="完整归档编号：{_esc(r["run_id"])}">{_esc(short_batch_id(r["run_id"]))}</code>'
            if hide_ids
            else f'<code>{_esc(r["run_id"])}</code>'
        )
        run_rows_html.append(
            f'<tr data-item="1" data-strategy="{_esc(r["strategy_id"])}" data-kind="{_esc(r["stage"])}" data-search="{_esc(search_txt)}">'
            f'<td class="small">{_esc(r["as_of_date"])}<div class="sub-line">{_esc(_fmt_dt(r["archived_at"])[11:])}</div></td>'
            f'<td>{stage_badge}</td>'
            f'{run_strat_cell}'
            f'<td class="small">{_esc(cand_summary)}<div class="sub-line">共 {r["candidates_count"]} 只 · 缺口 {r["gap_count"]} 项</div></td>'
            f'<td class="small">{run_id_cell}</td>'
            f'<td>{_report_link_html(r["report_filename"], allow_href=allow_report_links, label="打开研报")}</td>'
            "</tr>"
        )
    if run_rows_html:
        runs_search_placeholder = "日期、策略或批次码..." if hide_ids else "日期、策略或 run_id..."
        runs_html = (
            '<div class="toolbar">'
            '<label class="filter-lbl" for="runs-search">搜索</label>'
            f'<input id="runs-search" type="search" data-filter="runs-table" placeholder="{_esc(runs_search_placeholder)}">'
            f'<select data-strategy-filter="runs-table"><option value="">全部策略</option>{strat_options}</select>'
            '<select data-kind-filter="runs-table"><option value="">全部阶段</option><option value="confirm">交易前复核</option><option value="draft">盘后初选</option></select>'
            '<button type="button" class="btn-reset" data-reset-filter="runs-table">清空</button>'
            '<span class="count-pill" data-count="runs-table" role="status" aria-live="polite"></span>'
            "</div>"
            '<div class="table-wrap" id="runs-table"><table>'
            "<thead><tr><th>业务日/归档时间</th><th>阶段</th><th>策略</th><th>候选分布</th><th>归档编号</th><th>离线研报</th></tr></thead>"
            f"<tbody>{''.join(run_rows_html)}</tbody></table></div>"
        )
    else:
        runs_html = '<div class="empty">尚无运行归档记录。</div>'

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title>
<style>
{_SITE_CSS}
{_DASHBOARD_EXTRA_CSS}
</style>
</head>
<body>
<div class="wrap">
  {site_nav_html}
  <header class="hero">
    <div class="brand">
      <span>QUANT LOCAL · PAPER TRADING CENTER</span>
      <span class="pill-local">本机自查版 · 仅限本地阅读</span>
      <span class="pill-safe">主入口二 · 离线单文件 · 零外链</span>
    </div>
    <h1>{_esc(title)}</h1>
    <div class="meta">
      最近数据日：<b>{_esc(latest_day)}</b> ｜ 刷新时刻：<b>{_esc(generated_at)}</b> ｜ 独立模拟账户：<b>{summary['accounts_count']}</b> 个（活跃 <b>{summary.get('active_accounts_count', summary['accounts_count'])}</b>） ｜ 累计运行归档：<b>{summary['total_runs_count']}</b> 次
    </div>
    <div class="hero-banner">
      <strong>边界声明：</strong>{_esc(PRIVATE_DASHBOARD_DISCLAIMER)}
    </div>
  </header>

  <nav class="jump-links" aria-label="板块快捷跳转">
    <a href="#sec-nav">1. 净值曲线</a>
    <a href="#sec-accounts">2. 模拟账户总览 ({summary['accounts_count']})</a>
    <a href="#sec-positions">3. 当前持仓 ({summary['active_positions_count']})</a>
    <a href="#sec-trades">4. 近期成交与拒单 ({summary['total_trades_count']})</a>
    <a href="#sec-obs">5. 原名单观察复盘</a>
    <a href="#sec-runs">6. 归档与单日操作单 ({summary['reports_linked_count']})</a>
  </nav>

  <div class="env-grid">
    <div class="env gold"><div class="v">{summary['accounts_count']}</div><div class="k">独立模拟账户（活跃 {summary.get('active_accounts_count', summary['accounts_count'])} · 有持仓 {summary['accounts_with_positions']} 个）</div></div>
    <div class="env"><div class="v">{summary['active_positions_count']}</div><div class="k">当前持仓笔数（去重 {summary['unique_held_symbols_count']} 只，跨策略共振 {summary['resonance_symbols_count']} 只）</div></div>
    <div class="env"><div class="v">{summary['filled_trades_count']}</div><div class="k">累计模拟成交笔数（风控拒单 {summary['rejected_trades_count']} 笔）</div></div>
    <div class="env"><div class="v">{summary['reports_linked_count']} / {summary['shown_runs_count']}</div><div class="k">近期归档已关联离线 HTML 操作单</div></div>
  </div>

  <section id="sec-nav">
    <h2><span class="num">1</span>多策略归一化净值对比曲线</h2>
    {''.join(nav_parts)}
  </section>

  <section id="sec-accounts">
    <h2><span class="num">2</span>独立前向模拟账户总览（第一层 · 全策略横向对比）</h2>
    <p class="lead">点击策略名进入「第二层 · 单策略累计模拟盘报告」；右侧提供最新单日操作单与对应历史回测报告快捷入口；支持在活跃账户与全部（含空仓归档）间一键切换，绝不删除任何账本数据。</p>
    {accounts_table_html}
  </section>

  <section id="sec-positions">
    <h2><span class="num">3</span>当前全部持仓明细</h2>
    <p class="lead">支持按策略、T+1 锁定状态与股票代码/名称筛选；跨策略同时持有的标的自动标注“共振 ×N”。</p>
    {positions_html}
  </section>

  <section id="sec-trades">
    <h2><span class="num">4</span>近期模拟成交与风控拒单流水</h2>
    <p class="lead">按时间倒序展示最近 {len(trades)} 条成交/拒单记录（总计 {summary['total_trades_count']} 条），含佣金、印花税与双边滑点。</p>
    {trades_html}
  </section>

  <section id="sec-obs">
    <h2><span class="num">5</span>原名单 T+N 观察复盘（独立于扣费模拟账户）</h2>
    {''.join(obs_parts)}
  </section>

  <section id="sec-runs">
    <h2><span class="num">6</span>近期运行归档与单日操作单入口（第三层）</h2>
    <p class="lead">展示最近 {summary['shown_runs_count']} 条不可变归档（总计 {summary['total_runs_count']} 条），可直接点开对应单日脱敏 HTML 操作单。</p>
    {runs_html}
  </section>

  <footer>
    本页面由本地量化系统离线生成，不含任何外部网络请求、本机绝对路径或 API 密钥；请勿将含个人资金明细的自查看板直接公开发布。
  </footer>
</div>
<script>
{CHART_SYNC_SCRIPT}
{_DASHBOARD_SCRIPT}
</script>
</body>
</html>
"""


def export_dashboard(
    settings: Settings,
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
    now: datetime | None = None,
    recent_trades_limit: int = 120,
    recent_runs_limit: int = 80,
    featured_strategy_id: str | None = None,
    sync_account_reports: bool = True,
    account_keys: Sequence[tuple[str, str]] | None = None,
    strategy_meta: Mapping[str, Mapping[str, Any]] | None = None,
    backtests: Sequence[Mapping[str, Any]] | None = None,
    multifactor_studies: Sequence[Mapping[str, Any]] | None = None,
    dashboard_data: Mapping[str, Any] | None = None,
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> ExportedDashboard:
    """聚合全部前向模拟账户、持仓、成交、观察复盘与研报索引，原子导出单文件离线看板 HTML。"""
    now_dt = _ensure_tz(now)
    reports_dir = settings.path("reports")
    dest = Path(output_path).expanduser().resolve() if output_path is not None else (reports_dir / DEFAULT_DASHBOARD_FILENAME)
    allow_links = dest.parent.resolve() == reports_dir.resolve()

    eff_meta = strategy_meta
    eff_bt = backtests
    eff_mf = multifactor_studies
    need_sync_accounts = allow_links and sync_account_reports
    if (need_sync_accounts or dashboard_data is None) and (eff_bt is None or eff_mf is None):
        prov_fn = get_backtest_hub_provider()
        if prov_fn is not None:
            try:
                prov = prov_fn(settings)
            except Exception:  # noqa: BLE001
                prov = {}
            if isinstance(prov, Mapping):
                if eff_bt is None:
                    eff_bt = prov.get("backtests") or ()
                if eff_mf is None:
                    eff_mf = prov.get("multifactor_studies") or ()
                if eff_meta is None and isinstance(prov.get("strategy_meta"), Mapping):
                    eff_meta = prov.get("strategy_meta")
    if (need_sync_accounts or dashboard_data is None) and eff_meta is None:
        eff_meta = get_strategy_meta_from_provider(settings)

    if need_sync_accounts:
        export_all_account_reports(
            settings,
            now=now_dt,
            strategy_meta_map=eff_meta,
            backtests=eff_bt,
            multifactor_studies=eff_mf,
            account_keys=account_keys,
            benchmark_bars_by_code=benchmark_bars_by_code,
        )

    data = (
        dict(dashboard_data)
        if dashboard_data is not None
        else build_dashboard_data(
            settings,
            title=title,
            now=now_dt,
            recent_trades_limit=recent_trades_limit,
            recent_runs_limit=recent_runs_limit,
            featured_strategy_id=featured_strategy_id,
            strategy_meta=eff_meta,
            backtests=eff_bt,
            multifactor_studies=eff_mf,
            benchmark_bars_by_code=benchmark_bars_by_code,
        )
    )
    html_text = render_dashboard_html(data, allow_report_links=allow_links)

    ctx = build_sanitize_context(settings, include_account_amounts=True)
    leaks = find_leaks(html_text, ctx)
    if leaks:
        raise ReportError("本机总览看板防泄漏自检未通过，已中止导出: " + "；".join(leaks))

    _atomic_write_text(dest, html_text)
    resolved_root = settings.root.expanduser().resolve()
    rel_from_root = (
        rel_href(resolved_root, dest.resolve())
        if resolved_root in dest.resolve().parents
        else None
    )
    summary = data["summary"]
    return ExportedDashboard(
        html_path=dest,
        html_filename=dest.name,
        generated_at=now_dt,
        accounts_count=int(summary["accounts_count"]),
        active_positions_count=int(summary["active_positions_count"]),
        trades_count=int(summary["total_trades_count"]),
        runs_count=int(summary["total_runs_count"]),
        reports_linked_count=int(summary["reports_linked_count"]),
        dashboard_data=data,
        rel_path=rel_from_root,
    )
