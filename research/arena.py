"""多策略 / AI 独立账户同场赛马对比（前向模拟赛马 + 离线回测赛马）。

红线与契约：
- 前向赛马严格只读 `<private>/accounts/` 与 `<private>/runs/`，严禁写入账本或归档；
- 严格分栏核算两本账：`account_ledger`（扣费前向模拟账户）与 `observation_ledger`（原名单 T+1/T+3/T+5 观察）；
- 全量输出经 `report/sanitize.py` 强制 `include_account_amounts=False` 脱敏与 `find_leaks` 零泄漏校验，
  严禁暴露个人本金绝对额、持仓股数、本机路径或密钥；
- 离线回测赛马基于同一份 `HistoryPanel`、同一日期窗口、统一资金与费率，自动透传幸存者偏差告警；
- 赛马报告仅允许落盘至 `<private>/data/research/arenas/`，模块顶层零 `polars` 加载。
"""

from __future__ import annotations

import ast
from datetime import date
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

from backtest.data_feed import (
    SURVIVORSHIP_BIAS_WARNING,
    HistoryPanel,
    load_history_panel,
)
from backtest.engine import run_panel_backtest, run_strategy_backtest
from backtest.metrics import BacktestResult
from backtest.polars_kernel import compute_price_volume_panel
from backtest.rust_bridge import RebalanceRules
from core.config import DEFAULT_ACCOUNT_INITIAL_CASH_CENTS, SOURCE_ROOT, Settings
from core.market import now_shanghai
from data.fields import parse_iso_date
from ledger import (
    OBSERVATION_DISCLAIMER,
    AccountSnapshot,
    AccountState,
    FeeConfig,
    LedgerEvent,
    ObservationRecord,
    get_observations,
    list_accounts,
    list_runs,
    load_account,
    load_account_events,
    load_nav_history,
)
from report.sanitize import (
    SanitizeContext,
    build_sanitize_context,
    find_leaks,
    sanitize_data,
    sanitize_text,
)
from research.evaluator import build_factor_top_k_signals
from research.models import (
    BACKTEST_ARENA_DISCLAIMER,
    FORWARD_ARENA_DISCLAIMER,
    BacktestCompetitor,
    ResearchError,
)
from research.store import make_arena_id, save_arena_report

TRADING_DAYS_PER_YEAR = 252
STANDARD_OBSERVATION_HORIZONS = (1, 3, 5)
ACCOUNT_LEDGER_DISCLAIMER = "前向模拟账户扣费撮合收益（含佣金、印花税、滑点、T+1 与涨跌停约束）"


def _extract_strategy_meta_ast(file_path: Path) -> dict[str, Any] | None:
    """纯 AST 静态读取策略元信息（名称与是否启用 AI 证据），绝不执行策略代码。"""
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8-sig"), filename=file_path.name)
    except (OSError, UnicodeDecodeError, SyntaxError):
        return None
    meta_node: ast.AST | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "META":
                    meta_node = node.value
                    break
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "META":
                meta_node = node.value
        if meta_node is not None:
            break
    if not isinstance(meta_node, ast.Dict):
        return None
    out: dict[str, Any] = {}
    for k_node, v_node in zip(meta_node.keys, meta_node.values):
        if k_node is None:
            continue
        try:
            key = ast.literal_eval(k_node)
        except (ValueError, SyntaxError):
            continue
        if key in ("id", "name", "version", "visibility", "uses_ai_evidence"):
            try:
                out[key] = ast.literal_eval(v_node)
            except (ValueError, SyntaxError):
                continue
    return out


def _scan_strategy_catalog(settings: Settings) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for directory, vis in (
        (SOURCE_ROOT / "strategies" / "public", "public"),
        (settings.path("strategies"), "private"),
    ):
        if not directory.is_dir():
            continue
        for py_file in sorted(directory.glob("*.py"), key=lambda p: p.name):
            if py_file.name.startswith("_"):
                continue
            meta = _extract_strategy_meta_ast(py_file)
            if not meta or not meta.get("id"):
                continue
            sid = str(meta["id"]).strip()
            catalog[sid] = {
                "name": str(meta.get("name") or sid).strip(),
                "visibility": vis,
                "uses_ai_evidence": bool(meta.get("uses_ai_evidence", False)),
            }
    return catalog


def _infer_strategy_kind(strategy_id: str, catalog: dict[str, dict[str, Any]]) -> str:
    info = catalog.get(strategy_id)
    if info is not None:
        return "ai_assisted_strategy" if info["uses_ai_evidence"] else "code_strategy"
    lowered = strategy_id.lower()
    if "ai" in lowered or "llm" in lowered or "agent" in lowered:
        return "ai_autonomous"
    return "independent_account"


def _compute_nav_risk_metrics(nav_values: Sequence[float]) -> tuple[float, float | None]:
    """基于归一化净值序列（基准 1.0000）计算最大回撤（%）与年化波动率（%）。"""
    if not nav_values:
        return 0.0, None
    peak = 1.0
    max_dd = 0.0
    for nav in nav_values:
        if nav > peak:
            peak = nav
        if peak > 0:
            dd = (1.0 - nav / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    daily_rets: list[float] = []
    for i in range(1, len(nav_values)):
        prev_v = nav_values[i - 1]
        if prev_v > 0:
            daily_rets.append(nav_values[i] / prev_v - 1.0)
    ann_vol: float | None = None
    if len(daily_rets) >= 2:
        mean_r = sum(daily_rets) / len(daily_rets)
        var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
        ann_vol = round(math.sqrt(max(0.0, var_r)) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0, 4)
    return round(max_dd, 4), ann_vol


def _aggregate_observations_for_strategy(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """只读聚合单个策略版本的原名单 T+1 / T+3 / T+5 观察统计（严禁混入模拟账户收益）。"""
    runs_dir = settings.path("runs")
    if not (runs_dir / "ledger.sqlite").is_file():
        return _empty_observation_ledger()

    all_runs = list_runs(settings, strategy_id=strategy_id)
    matched_runs = [
        r
        for r in all_runs
        if str(r.get("strategy_version")) == strategy_version
        and (start_date is None or str(r.get("as_of_date")) >= start_date)
        and (end_date is None or str(r.get("as_of_date")) <= end_date)
    ]
    if not matched_runs:
        return _empty_observation_ledger()

    obs_records: list[ObservationRecord] = []
    runs_with_obs = 0
    for run in matched_runs:
        recs = get_observations(settings, str(run["run_id"]), latest_only=True)
        if recs:
            runs_with_obs += 1
            obs_records.extend(recs)

    horizons = sorted({*STANDARD_OBSERVATION_HORIZONS, *(r.horizon for r in obs_records)})

    # 按 (run_id, symbol) 去重统计 T+1 入场条件触发率
    trigger_map: dict[tuple[str, str], bool | None] = {}
    for rec in obs_records:
        key = (rec.run_id, rec.symbol)
        prev = trigger_map.get(key)
        if key not in trigger_map or (prev is None and rec.entry_triggered is not None):
            trigger_map[key] = rec.entry_triggered
    trig_true = sum(1 for v in trigger_map.values() if v is True)
    trig_false = sum(1 for v in trigger_map.values() if v is False)
    trig_eval = trig_true + trig_false
    trigger_rate = round(trig_true * 100.0 / trig_eval, 2) if trig_eval > 0 else None

    by_horizon: dict[str, dict[str, Any]] = {}
    for h in horizons:
        h_recs = [r for r in obs_records if r.horizon == h]
        observed = [r for r in h_recs if r.status == "observed" and r.return_pct is not None]
        pending = sum(1 for r in h_recs if r.status == "pending")
        missing = sum(1 for r in h_recs if r.status == "missing")
        rets = [float(r.return_pct) for r in observed if r.return_pct is not None]
        by_horizon[f"T+{h}"] = {
            "horizon": h,
            "observed_count": len(rets),
            "pending_count": pending,
            "missing_count": missing,
            "mean_return_pct": round(sum(rets) / len(rets), 4) if rets else None,
            "median_return_pct": round(float(median(rets)), 4) if rets else None,
            "win_rate_pct": (
                round(sum(1 for x in rets if x > 0) * 100.0 / len(rets), 2) if rets else None
            ),
        }

    return {
        "ledger_type": "original_list_observations",
        "disclaimer": OBSERVATION_DISCLAIMER,
        "runs_count": len(matched_runs),
        "runs_with_observations_count": runs_with_obs,
        "entry_trigger_rate_pct": trigger_rate,
        "horizons": by_horizon,
    }


def _empty_observation_ledger() -> dict[str, Any]:
    return {
        "ledger_type": "original_list_observations",
        "disclaimer": OBSERVATION_DISCLAIMER,
        "runs_count": 0,
        "runs_with_observations_count": 0,
        "entry_trigger_rate_pct": None,
        "horizons": {
            f"T+{h}": {
                "horizon": h,
                "observed_count": 0,
                "pending_count": 0,
                "missing_count": 0,
                "mean_return_pct": None,
                "median_return_pct": None,
                "win_rate_pct": None,
            }
            for h in STANDARD_OBSERVATION_HORIZONS
        },
    }


def _enforce_zero_leaks(payload: dict[str, Any], ctx: SanitizeContext) -> dict[str, Any]:
    sanitized = sanitize_data(payload, ctx)
    serialized = json.dumps(sanitized, ensure_ascii=False, indent=2)
    leaks = find_leaks(serialized, ctx)
    if leaks:
        raise ResearchError("赛马对照报告未通过脱敏零泄漏自检: " + "；".join(leaks))
    return sanitized


def compare_forward_accounts(
    settings: Settings,
    *,
    account_ids: Sequence[str] | None = None,
    strategy_ids: Sequence[str] | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    strategy_labels: dict[str, str] | None = None,
    strategy_kinds: dict[str, str] | None = None,
    output_settings: Settings | None = None,
    save: bool = False,
) -> dict[str, Any]:
    """前向模拟同场赛马：只读读取 `<private>/accounts/` 与 `<private>/runs/`，按共同重叠窗口对齐。

    特性：
    - 同时支持纯代码策略与 AI 自主选股独立账户同场对比；
    - 按全部有效参赛账户的共同重叠交易日窗口对齐归一化净值（基准 `1.0000`）；
    - 两本账严格分栏（`account_ledger` 扣费模拟账户 vs `observation_ledger` 原名单 T+1/T+3/T+5 观察）；
    - 通过 `report/sanitize.py` 强制 `include_account_amounts=False` 脱敏个人本金绝对额与本机路径。
    """
    start_iso = parse_iso_date(start_date, "start_date").isoformat() if start_date is not None else None
    end_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None
    if start_iso and end_iso and start_iso > end_iso:
        raise ResearchError(f"start_date ({start_iso}) 不能晚于 end_date ({end_iso})")

    raw_accounts = list_accounts(settings)
    if not raw_accounts:
        raise ResearchError("当前私人工作区尚未初始化任何前向模拟账户，无法开展前向同场赛马")

    acc_filter = set(account_ids) if account_ids is not None else None
    strat_filter = set(strategy_ids) if strategy_ids is not None else None

    selected_meta = [
        item
        for item in raw_accounts
        if (acc_filter is None or item["account_id"] in acc_filter)
        and (strat_filter is None or item["strategy_id"] in strat_filter)
    ]
    if not selected_meta:
        raise ResearchError("未匹配到符合筛选条件的前向模拟账户")

    catalog = _scan_strategy_catalog(settings)
    loaded: list[tuple[AccountState, dict[str, AccountSnapshot], list[LedgerEvent]]] = []

    for meta in selected_meta:
        sid = str(meta["strategy_id"])
        ver = str(meta["strategy_version"])
        state = load_account(settings, sid, ver)
        snaps = load_nav_history(settings, sid, ver)
        events = load_account_events(settings, sid, ver)
        nav_by_day: dict[str, AccountSnapshot] = {}
        for snap in snaps:
            if start_iso is not None and snap.trading_day < start_iso:
                continue
            if end_iso is not None and snap.trading_day > end_iso:
                continue
            nav_by_day[snap.trading_day] = snap
        loaded.append((state, nav_by_day, events))

    # 计算有净值记录的账户之间的共同重叠交易日窗口
    day_sets = [set(nav_map.keys()) for _, nav_map, _ in loaded if nav_map]
    common_days: list[str] = sorted(set.intersection(*day_sets)) if day_sets else []
    warnings: list[str] = []
    if len(day_sets) < len(loaded):
        missing_nav_ids = [st.account_id for st, nm, _ in loaded if not nm]
        warnings.append(
            f"部分账户尚无日终盯市净值记录（{', '.join(missing_nav_ids)}），净值对比仅纳入已盯市账户。"
        )
    if day_sets and not common_days:
        warnings.append("参赛账户之间当前无共同重叠的盯市交易日，无法按共同窗口对齐归一化净值。")

    out_target = output_settings if output_settings is not None else settings
    extra_paths = [out_target.root] if output_settings is not None else []
    sanitize_ctx = build_sanitize_context(
        settings,
        extra_paths=extra_paths,
        include_account_amounts=False,
    )

    participants: list[dict[str, Any]] = []
    for state, nav_by_day, events in loaded:
        sid = state.strategy_id
        ver = state.strategy_version
        label = (
            (strategy_labels or {}).get(state.account_id)
            or (strategy_labels or {}).get(sid)
            or (catalog.get(sid) or {}).get("name")
            or sid
        )
        kind = (
            (strategy_kinds or {}).get(state.account_id)
            or (strategy_kinds or {}).get(sid)
            or _infer_strategy_kind(sid, catalog)
        )

        # 1. 前向模拟账户账本（严格无个人本金绝对额/股数）
        all_days_sorted = sorted(nav_by_day.keys())
        latest_snap = nav_by_day[all_days_sorted[-1]] if all_days_sorted else None
        since_inc_ret = round(float(latest_snap.total_return_pct), 4) if latest_snap is not None else None

        aligned_series: list[dict[str, Any]] = []
        window_ret_pct: float | None = None
        max_dd_pct: float | None = None
        ann_vol_pct: float | None = None
        window_start = common_days[0] if common_days else None
        window_end = common_days[-1] if common_days else None

        if common_days and all(d in nav_by_day for d in common_days):
            base_nav = 1.0 + float(nav_by_day[common_days[0]].total_return_pct) / 100.0
            if base_nav <= 0:
                base_nav = 1.0
            nav_vals: list[float] = []
            for d in common_days:
                raw_nav = 1.0 + float(nav_by_day[d].total_return_pct) / 100.0
                norm_nav = round(raw_nav / base_nav, 4)
                nav_vals.append(norm_nav)
                aligned_series.append(
                    {
                        "trading_day": d,
                        "normalized_nav": norm_nav,
                        "window_return_pct": round((norm_nav - 1.0) * 100.0, 4),
                    }
                )
            window_ret_pct = round((nav_vals[-1] - 1.0) * 100.0, 4)
            max_dd_pct, ann_vol_pct = _compute_nav_risk_metrics(nav_vals)

        # 统计窗口内（若有共同窗口）与全周期交易笔数及费率消耗占比
        window_events = [
            ev
            for ev in events
            if (window_start is None or ev.trading_day >= window_start)
            and (window_end is None or ev.trading_day <= window_end)
        ]
        filled_window = [ev for ev in window_events if ev.event_type == "order_filled"]
        rejected_window = [ev for ev in window_events if ev.event_type == "order_rejected"]
        filled_all = [ev for ev in events if ev.event_type == "order_filled"]
        total_filled_all = len(filled_all)
        total_rejected_all = sum(1 for ev in events if ev.event_type == "order_rejected")

        fee_cents_win = sum(
            ev.commission_cents + ev.stamp_tax_cents + ev.slippage_cents for ev in filled_window
        )
        fee_cents_all = sum(
            ev.commission_cents + ev.stamp_tax_cents + ev.slippage_cents for ev in filled_all
        )
        comm_cents_win = sum(ev.commission_cents for ev in filled_window)
        tax_cents_win = sum(ev.stamp_tax_cents for ev in filled_window)
        slip_cents_win = sum(ev.slippage_cents for ev in filled_window)

        denom_cents = state.initial_cash_cents if state.initial_cash_cents > 0 else 1
        fee_drag_pct = round(fee_cents_win / denom_cents * 100.0, 4)
        total_fee_drag_pct = round(fee_cents_all / denom_cents * 100.0, 4)
        comm_drag_pct = round(comm_cents_win / denom_cents * 100.0, 4)
        tax_drag_pct = round(tax_cents_win / denom_cents * 100.0, 4)
        slip_drag_pct = round(slip_cents_win / denom_cents * 100.0, 4)

        account_ledger = {
            "ledger_type": "forward_simulated_account",
            "disclaimer": ACCOUNT_LEDGER_DISCLAIMER,
            "amounts_redacted": True,
            "aligned_window_days": len(aligned_series),
            "window_return_pct": window_ret_pct,
            "since_inception_return_pct": since_inc_ret,
            "latest_normalized_nav": aligned_series[-1]["normalized_nav"] if aligned_series else None,
            "max_drawdown_pct": max_dd_pct,
            "annualized_volatility_pct": ann_vol_pct,
            "filled_orders_count": len(filled_window),
            "buy_count": sum(1 for ev in filled_window if ev.side == "buy"),
            "sell_count": sum(1 for ev in filled_window if ev.side == "sell"),
            "rejected_orders_count": len(rejected_window),
            "total_filled_orders_count": total_filled_all,
            "total_rejected_orders_count": total_rejected_all,
            "fee_drag_pct": fee_drag_pct,
            "total_fee_drag_pct": total_fee_drag_pct,
            "fee_breakdown_pct": {
                "commission_pct": comm_drag_pct,
                "stamp_tax_pct": tax_drag_pct,
                "slippage_pct": slip_drag_pct,
            },
            "fee_schedule": {
                "commission_rate_bps": state.fees.commission_rate_bps,
                "stamp_tax_sell_bps": state.fees.stamp_tax_sell_bps,
                "slippage_bps": state.fees.slippage_bps,
            },
            "positions_count": len(state.positions),
            "aligned_nav_series": aligned_series,
        }

        # 2. 原名单观察账本（严格分栏，绝不混入扣费账户收益）
        obs_ledger = _aggregate_observations_for_strategy(
            settings,
            sid,
            ver,
            start_date=window_start or start_iso,
            end_date=window_end or end_iso,
        )

        participants.append(
            {
                "account_id": state.account_id,
                "strategy_id": sid,
                "strategy_version": ver,
                "label": sanitize_text(str(label), sanitize_ctx),
                "strategy_kind": kind,
                "account_ledger": account_ledger,
                "observation_ledger": obs_ledger,
            }
        )

    # 按共同窗口扣费收益率降序排列排行榜（缺失放末尾）
    participants.sort(
        key=lambda p: (
            p["account_ledger"]["window_return_pct"] is None,
            -(p["account_ledger"]["window_return_pct"] or 0.0),
            p["account_id"],
        )
    )
    for rank, item in enumerate(participants, start=1):
        item["rank_by_account_return"] = rank

    arena_id = make_arena_id("forward")
    raw_report: dict[str, Any] = {
        "arena_id": arena_id,
        "arena_type": "forward_accounts",
        "generated_at": now_shanghai().isoformat(),
        "start_date": common_days[0] if common_days else start_iso,
        "end_date": common_days[-1] if common_days else end_iso,
        "common_trading_days": common_days,
        "common_trading_days_count": len(common_days),
        "nav_base": 1.0,
        "amounts_redacted": True,
        "two_ledgers_separated": True,
        "warnings": warnings,
        "disclaimer": FORWARD_ARENA_DISCLAIMER,
        "participants": participants,
    }
    report = _enforce_zero_leaks(raw_report, sanitize_ctx)
    if save:
        saved = save_arena_report(out_target, arena_id, report)
        report["saved_rel_path"] = f"arenas/{saved.name}"
    return report


def compare_backtests(
    settings: Settings | None,
    competitors: Sequence[BacktestCompetitor],
    *,
    panel: HistoryPanel | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    initial_cash_cents: int | None = None,
    fees: FeeConfig | None = None,
    execution_price_mode: str = "open",
    backend: str = "auto",
    symbols: Iterable[str] | None = None,
    output_settings: Settings | None = None,
    save: bool = False,
) -> dict[str, Any]:
    """离线回测同场赛马：统一使用同一份 HistoryPanel、日期窗、初始资金与费率并行对比。

    自动透传幸存者偏差告警（0 退市股时强制附带 `SURVIVORSHIP_BIAS_WARNING`），
    输出脱敏横向对照表（剥离个人绝对本金分/元与路径）并可选落盘至 `<private>/data/research/arenas/`。
    """
    if not competitors:
        raise ResearchError("competitors 不能为空，至少需提供 1 组回测参赛配置")
    comp_ids = [c.competitor_id for c in competitors]
    if len(set(comp_ids)) != len(comp_ids):
        raise ResearchError("competitor_id 存在重复，同场赛马要求每个参赛者标识唯一")
    if panel is None and settings is None:
        raise ResearchError("未传入 panel 时必须提供 settings")

    if settings is not None:
        defaults = settings.account_defaults()
        eff_cash = defaults.initial_cash_cents if initial_cash_cents is None else int(initial_cash_cents)
        eff_fees = fees if fees is not None else FeeConfig.from_account_defaults(defaults)
    else:
        eff_cash = (
            DEFAULT_ACCOUNT_INITIAL_CASH_CENTS
            if initial_cash_cents is None
            else int(initial_cash_cents)
        )
        eff_fees = fees if fees is not None else FeeConfig()

    hist_panel = (
        panel
        if panel is not None
        else load_history_panel(
            settings,  # type: ignore[arg-type]
            start_date=start_date,
            end_date=end_date,
            warmup_calendar_days=180,
            symbols=symbols,
        )
    )

    trading_days = list(hist_panel.trading_days)
    if start_date is not None:
        s_iso = parse_iso_date(start_date, "start_date").isoformat()
        trading_days = [d for d in trading_days if d >= s_iso]
    if end_date is not None:
        e_iso = parse_iso_date(end_date, "end_date").isoformat()
        trading_days = [d for d in trading_days if d <= e_iso]
    if not trading_days:
        raise ResearchError("指定回测区间内无可用交易日")

    eff_start, eff_end = trading_days[0], trading_days[-1]
    factor_panel_cache: Any | None = None
    signal_warnings: list[str] = []

    results_by_comp: list[tuple[BacktestCompetitor, BacktestResult]] = []
    for comp in competitors:
        if comp.mode == "strategy_reuse":
            if settings is None or not comp.strategy_id:
                raise ResearchError(
                    f"参赛者 {comp.competitor_id} 为 strategy_reuse 模式，必须提供 settings 与 strategy_id"
                )
            bt = run_strategy_backtest(
                settings,
                comp.strategy_id,
                eff_start,
                eff_end,
                initial_cash_cents=eff_cash,
                fees=eff_fees,
                param_overrides=comp.param_overrides,
                execution_price_mode=execution_price_mode,
                universe=symbols,
                rebalance_every_n_days=comp.rebalance_every_n_days,
                panel=hist_panel,
                save=False,
            )
        elif comp.mode == "factor_top_k":
            if not comp.factor_col:
                raise ResearchError(
                    f"参赛者 {comp.competitor_id} 为 factor_top_k 模式，必须提供 factor_col"
                )
            src_df = hist_panel.bars_df
            if comp.factor_col not in src_df.columns:
                if factor_panel_cache is None:
                    factor_panel_cache = compute_price_volume_panel(hist_panel.bars_df)
                src_df = factor_panel_cache
            if comp.factor_col not in src_df.columns:
                raise ResearchError(
                    f"参赛者 {comp.competitor_id} 引用的因子列 {comp.factor_col!r} 不在面板中"
                )
            sigs = build_factor_top_k_signals(
                src_df,
                comp.factor_col,
                trading_days,
                direction=comp.factor_direction,
                top_k=comp.top_k,
                rebalance_every_n_days=comp.rebalance_every_n_days,
                stock_metadata=hist_panel.stock_metadata,
                aux_stock_st_df=hist_panel.aux_tables.get("stock_st"),
                warnings_out=signal_warnings,
            )
            rules = comp.rules or RebalanceRules(
                max_positions=max(1, int(comp.top_k)),
                sell_not_in_target=True,
            )
            bt = run_panel_backtest(
                settings=None,
                panel=hist_panel,
                start_date=eff_start,
                end_date=eff_end,
                signals_df=sigs,
                rules=rules,
                execution_price_mode=execution_price_mode,
                initial_cash_cents=eff_cash,
                fees=eff_fees,
                backend=backend,
                strategy_id=comp.competitor_id,
                save=False,
            )
        elif comp.mode == "panel":
            bt = run_panel_backtest(
                settings=None,
                panel=hist_panel,
                start_date=eff_start,
                end_date=eff_end,
                signals_df=comp.signals_df,
                signal_builder=comp.signal_builder,
                signal_params=comp.signal_params,
                rules=comp.rules,
                execution_price_mode=execution_price_mode,
                initial_cash_cents=eff_cash,
                fees=eff_fees,
                backend=backend,
                rebalance_every_n_days=comp.rebalance_every_n_days,
                strategy_id=comp.competitor_id,
                save=False,
            )
        else:
            raise ResearchError(
                f"参赛者 {comp.competitor_id} 的 mode 必须为 'panel' / 'strategy_reuse' / 'factor_top_k': {comp.mode!r}"
            )
        results_by_comp.append((comp, bt))

    # 汇总幸存者偏差与数据覆盖告警
    coverage_warnings: list[str] = []
    if not hist_panel.coverage.has_delisted_stocks:
        coverage_warnings.append(SURVIVORSHIP_BIAS_WARNING)
    for w in hist_panel.coverage.coverage_warnings:
        if w and w not in coverage_warnings:
            coverage_warnings.append(w)
    for _, bt in results_by_comp:
        for w in bt.coverage_warnings:
            if w and w not in coverage_warnings:
                coverage_warnings.append(w)
    for w in signal_warnings:
        if w and w not in coverage_warnings:
            coverage_warnings.append(w)

    out_target = output_settings if output_settings is not None else settings
    extra_paths = [out_target.root] if out_target is not None else []
    sanitize_ctx = build_sanitize_context(
        settings,
        extra_paths=extra_paths,
        include_account_amounts=False,
    )

    participants: list[dict[str, Any]] = []
    for comp, bt in results_by_comp:
        nav_series = [
            {
                "trading_day": pt.trading_day,
                "normalized_nav": round(1.0 + pt.total_return_pct / 100.0, 4),
                "total_return_pct": round(pt.total_return_pct, 4),
            }
            for pt in bt.nav_series
        ]
        fee_drag_pct = (
            round(bt.metrics.total_fees_cents / bt.metrics.initial_cash_cents * 100.0, 4)
            if bt.metrics.initial_cash_cents > 0
            else 0.0
        )
        participants.append(
            {
                "competitor_id": comp.competitor_id,
                "label": sanitize_text(comp.label, sanitize_ctx),
                "mode": comp.mode,
                "strategy_kind": comp.strategy_kind,
                "backend": bt.backend,
                "backtest_id": bt.backtest_id,
                "amounts_redacted": True,
                "total_return_pct": bt.metrics.total_return_pct,
                "annualized_return_pct": bt.metrics.annualized_return_pct,
                "max_drawdown_pct": bt.metrics.max_drawdown_pct,
                "annualized_volatility_pct": bt.metrics.annualized_volatility_pct,
                "sharpe_ratio": bt.metrics.sharpe_ratio,
                "risk_free_rate_annual": bt.metrics.risk_free_rate_annual,
                "calmar_ratio": bt.metrics.calmar_ratio,
                "annualized_turnover_pct": bt.metrics.annualized_turnover_pct,
                "bilateral_annualized_turnover_pct": bt.metrics.bilateral_annualized_turnover_pct,
                "filled_orders_count": bt.metrics.filled_orders_count,
                "rejected_orders_count": bt.metrics.rejected_orders_count,
                "win_rate_pct": bt.metrics.win_rate_pct,
                "profit_loss_ratio": bt.metrics.profit_loss_ratio,
                "fee_drag_pct": fee_drag_pct,
                "latest_normalized_nav": nav_series[-1]["normalized_nav"] if nav_series else 1.0,
                "aligned_nav_series": nav_series,
            }
        )

    participants.sort(key=lambda item: (-float(item["total_return_pct"]), item["competitor_id"]))
    for rank, item in enumerate(participants, start=1):
        item["rank_by_return"] = rank

    arena_id = make_arena_id("backtest")
    raw_report: dict[str, Any] = {
        "arena_id": arena_id,
        "arena_type": "offline_backtests",
        "generated_at": now_shanghai().isoformat(),
        "start_date": eff_start,
        "end_date": eff_end,
        "trading_days_count": len(trading_days),
        "execution_price_mode": execution_price_mode,
        "nav_base": 1.0,
        "amounts_redacted": True,
        "fee_schedule": {
            "commission_rate_bps": eff_fees.commission_rate_bps,
            "stamp_tax_sell_bps": eff_fees.stamp_tax_sell_bps,
            "slippage_bps": eff_fees.slippage_bps,
        },
        "universe_count": hist_panel.coverage.active_symbols_in_window,
        "has_delisted_stocks": hist_panel.coverage.has_delisted_stocks,
        "delisted_symbol_count": hist_panel.coverage.delisted_symbol_count,
        "coverage_warnings": coverage_warnings,
        "disclaimer": BACKTEST_ARENA_DISCLAIMER,
        "participants": participants,
    }
    report = _enforce_zero_leaks(raw_report, sanitize_ctx)
    if save:
        if out_target is None:
            raise ResearchError("save=True 需要提供 settings 或 output_settings")
        saved = save_arena_report(out_target, arena_id, report)
        report["saved_rel_path"] = f"arenas/{saved.name}"
    return report
