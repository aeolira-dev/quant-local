"""双模式历史回测运行器（精确策略复用模式 + Polars/Rust 向量化高速核）与账本对账。"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time, timedelta
import importlib.util
import inspect
import math
from pathlib import Path
import sys
import time as time_mod
from typing import Any, Callable, Iterable, Sequence

from backtest import polars_kernel as _polars_kernel
from backtest import rust_bridge as _rust_bridge
from backtest import symbol_continuity as _symbol_continuity

from backtest.corporate_actions import (
    CorporateActionEvent,
    apply_corporate_action,
    apply_corporate_actions_for_day,
)
from backtest.data_feed import (
    DAILY_APPROX_EXECUTION_WARNING,
    HistoryPanel,
    PITMemoryFetcher,
    extract_corp_action_events,
    load_history_panel,
)
from backtest.metrics import (
    DEFAULT_COMPARISON_BENCHMARKS,
    DEFAULT_RISK_FREE_RATE_ANNUAL,
    BacktestNavPoint,
    BacktestResult,
    BacktestTradeRecord,
    BenchmarkComparison,
    compute_backtest_metrics,
    compute_benchmark_comparisons,
    make_backtest_id,
    save_backtest_result,
)
from backtest.polars_kernel import (
    DEFAULT_BUFFERED_PANEL_PARAMS,
    DEFAULT_MOMENTUM_LIQUID_PARAMS,
    BufferedSignalItem,
    attach_daily_metrics_and_turnover_20d,
    build_buffered_panel_signals,
    build_kernel_market_data,
    build_momentum_liquid_signals,
    compute_price_volume_panel,
    join_pit_financial_events,
    join_pit_stock_st,
    join_pit_sw_industry,
    run_buffered_rebalance_kernel,
    signals_df_to_kernel_specs,
)
from backtest.rust_bridge import (
    KernelCorpActionSpec,
    KernelMarketData,
    KernelOrderSpec,
    KernelRunOutput,
    PRICE_SCALE,
    RebalanceRules,
    run_orders_kernel,
    run_rebalance_kernel,
)
from core.config import DEFAULT_ACCOUNT_INITIAL_CASH_CENTS, Settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import (
    FactorValue,
    Gap,
    PlanResult,
    PositionInput,
    ordered_buffered_buy_candidates,
    resolve_plan_max_positions,
    resolve_plan_rebalance_config,
    select_buffered_rebalance_exits,
)
from data.fields import parse_iso_date
from factors.registry import FactorRegistry, discover_factors
from ledger.account import (
    AccountState,
    FeeConfig,
    MarketQuote,
    OrderRequest,
    apply_order,
    compute_snapshot,
    compute_target_buy_shares,
    min_buy_shares,
    rollover_day,
    validate_participation_pct,
)
from strategies.registry import StrategyRegistry, StrategySpec, discover_strategies
from strategies.runner import run_check_exit, run_confirm_before_trade, run_post_close


class BacktestCancelledError(Exception):
    """历史回测在执行过程中收到外部取消信号而中止。"""


BUILTIN_MOMENTUM_PANEL_IDS: tuple[str, ...] = ("panel_momentum_liquid", "demo_momentum_liquid")
BUILTIN_BUFFERED_PANEL_IDS: tuple[str, ...] = ("buffered_panel",)
BUILTIN_VECTORIZED_STRATEGY_IDS: tuple[str, ...] = BUILTIN_MOMENTUM_PANEL_IDS + BUILTIN_BUFFERED_PANEL_IDS


def _check_cancelled(
    cancel_check: Callable[[], bool] | None,
    *,
    phase: str = "",
) -> None:
    if cancel_check is not None and cancel_check():
        suffix = f"（阶段：{phase}）" if phase else ""
        raise BacktestCancelledError(f"历史回测已被取消{suffix}")


def _emit_progress(
    progress_callback: Callable[[dict[str, Any]], None] | None,
    *,
    phase: str,
    message: str,
    started_at: float,
    day_index: int = 0,
    total_days: int = 0,
    current_date: str | None = None,
    eta_sec: float | None = None,
) -> None:
    if progress_callback is None:
        return
    elapsed = round(max(0.0, time_mod.monotonic() - started_at), 2)
    if total_days > 0:
        pct = round(min(100.0, max(0.0, day_index / total_days * 100.0)), 1)
    else:
        pct = 100.0 if phase == "done" else 0.0
    progress_callback(
        {
            "phase": phase,
            "message": message,
            "day_index": int(day_index),
            "total_days": int(total_days),
            "pct": pct,
            "current_date": current_date,
            "elapsed_sec": elapsed,
            "eta_sec": round(max(0.0, float(eta_sec)), 1) if eta_sec is not None else None,
        }
    )


def _dedup_gaps(gaps: Iterable[Gap]) -> list[Gap]:
    seen: set[tuple[str, str | None, str | None, str | None, str]] = set()
    out: list[Gap] = []
    for g in gaps:
        key = (g.code, g.source, g.field, g.symbol, g.message)
        if key not in seen:
            seen.add(key)
            out.append(g)
    return out


def _dedup_texts(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    for s in items:
        if s and s not in out:
            out.append(s)
    return out


def _infer_exec_mode_for_strategy(spec: StrategySpec) -> str:
    confirm_win = str(spec.confirm_window or "").lower()
    if "close" in confirm_win or "1450" in confirm_win or "1448" in confirm_win:
        return "close"
    return "open"


def _inspect_strategy_degradations(
    spec: StrategySpec,
    panel: HistoryPanel,
    execution_price_mode: str,
) -> tuple[list[Gap], list[str], list[str]]:
    """诚实识别策略对盘中实时快照、09:26 集合竞价与静态概念成分的依赖并输出降级声明。"""
    gaps: list[Gap] = []
    warnings: list[str] = []
    disclaimers: list[str] = []

    ds_set = set(spec.datasets)
    confirm_win = str(spec.confirm_window or "")

    if "realtime_quote" in ds_set or "board_index_snapshot" in ds_set or "market_snapshot" in ds_set:
        msg = (
            f"{DAILY_APPROX_EXECUTION_WARNING}"
            f"（策略 {spec.id} 当前按 {'开盘价' if execution_price_mode == 'open' else '收盘价'} 近似撮合）"
        )
        warnings.append(msg)
        disclaimers.append(DAILY_APPROX_EXECUTION_WARNING)
        gaps.append(
            Gap(
                code="CAPABILITY_UNAVAILABLE",
                message=msg,
                source="backtest_daily_approx",
            )
        )

    if "auction_snapshot" in ds_set or confirm_win == "post_auction_0926":
        auc_msg = (
            f"策略 {spec.id} 强依赖 09:26 集合竞价终态快照（auction_snapshot），"
            "离线历史库无多年集合竞价归档且回测严禁伪造历史竞价数据，相关复核条件将诚实返回证据不足。"
        )
        warnings.append(auc_msg)
        disclaimers.append(auc_msg)
        gaps.append(
            Gap(
                code="CAPABILITY_UNAVAILABLE",
                message=auc_msg,
                source="backtest_pit",
            )
        )

    if "concept_members" in ds_set or "concept_list" in ds_set:
        if "concept_members" not in panel.aux_tables:
            c_msg = (
                f"策略 {spec.id} 依赖板块成分映射（concept_members），本地历史辅助库未回填历史时点成分表；"
                "严禁拿当前静态概念成分回溯历史，涉及概念主线的条件将诚实标为缺数。"
            )
            warnings.append(c_msg)
            disclaimers.append(c_msg)
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message=c_msg,
                    source="backtest_pit",
                )
            )
        else:
            warnings.append(
                f"策略 {spec.id} 使用了本地辅助板块成分表，请确认该表按历史交易日切片以避免静态概念事后归因偏差。"
            )

    return gaps, warnings, disclaimers


def _resolve_cash_and_fees(
    settings: Settings | None,
    initial_cash_cents: int | None,
    fees: FeeConfig | None,
) -> tuple[int, FeeConfig]:
    if settings is not None:
        defaults = settings.account_defaults()
        cash = defaults.initial_cash_cents if initial_cash_cents is None else int(initial_cash_cents)
        fee_cfg = fees if fees is not None else FeeConfig.from_account_defaults(defaults)
    else:
        cash = DEFAULT_ACCOUNT_INITIAL_CASH_CENTS if initial_cash_cents is None else int(initial_cash_cents)
        fee_cfg = fees if fees is not None else FeeConfig()
    if cash <= 0:
        raise ValueError(f"initial_cash_cents 必须为正整数分: {cash!r}")
    return cash, fee_cfg


_PURE_DAILY_BAR_FACTOR_UNITS: dict[str, str] = {
    "ret_5d": "%",
    "ret_20d": "%",
    "amount_mean_20d": "CNY",
    "ma10_bias": "%",
    "ma20_bias": "%",
    "ma60_bias": "%",
    "volatility_20d": "%",
    "pullback_high_10d": "%",
    "volume_ratio_5d": "ratio",
}

_ALL_PRECOMPUTABLE_FACTOR_UNITS: dict[str, str] = {
    **_PURE_DAILY_BAR_FACTOR_UNITS,
    "turnover_mean_20d": "%",
    "book_to_market": "ratio",
    "log_market_cap": "ratio",
    "deducted_ep_ttm": "%",
    "roe_ttm": "%",
    "earnings_cash_content_ttm": "ratio",
    "revenue_growth_ttm": "%",
    "debt_to_assets": "%",
}


def _get_polars_precompute_support() -> tuple[Callable[..., dict[str, dict[str, dict[str, float]]]] | None, dict[str, str]]:
    """探测 polars_kernel 提供的向量化公开因子预计算函数及支持因子单位表。"""
    precomp_fn = getattr(_polars_kernel, "precompute_public_factors_panel", None)
    if callable(precomp_fn):
        raw_units = getattr(_polars_kernel, "PRECOMPUTABLE_PUBLIC_FACTORS", None)
        if isinstance(raw_units, dict) and raw_units:
            units = {**_ALL_PRECOMPUTABLE_FACTOR_UNITS, **raw_units}
        else:
            units = dict(_ALL_PRECOMPUTABLE_FACTOR_UNITS)
        return precomp_fn, units
    return None, dict(_PURE_DAILY_BAR_FACTOR_UNITS)


def _build_daily_factor_float_cache(
    pit_fetcher: PITMemoryFetcher,
    draft_days: Sequence[str],
    factor_ids: Sequence[str],
    total_warmup: int,
) -> dict[str, dict[str, dict[str, float]]]:
    """一次按标的遍历预计算纯日线公开因子数值表（与 factors/public/*.py 逐位等价，零前视偏差）。"""
    active_fids = [fid for fid in factor_ids if fid in _PURE_DAILY_BAR_FACTOR_UNITS]
    if not active_fids or not draft_days:
        return {}

    fid_set = set(active_fids)
    need_adj_c = bool(fid_set & {"ret_5d", "ret_20d", "ma10_bias", "ma20_bias", "ma60_bias", "volatility_20d", "pullback_high_10d"})
    need_adj_h = "pullback_high_10d" in fid_set
    need_amt = "amount_mean_20d" in fid_set
    need_vol = "volume_ratio_5d" in fid_set

    win_back_days = total_warmup * 2 + 20
    min_start_by_day: dict[str, str] = {
        d: (date.fromisoformat(d) - timedelta(days=win_back_days)).isoformat()
        for d in draft_days
    }
    first_day = draft_days[0]
    last_day = draft_days[-1]
    out: dict[str, dict[str, dict[str, float]]] = {
        d: {fid: {} for fid in active_fids}
        for d in draft_days
    }

    sym_dates_map = pit_fetcher._sym_active_dates
    sym_bars_map = pit_fetcher._sym_active_bars
    for sym, bars in sym_bars_map.items():
        dates = sym_dates_map.get(sym)
        if not dates or dates[-1] < first_day or dates[0] > last_day:
            continue

        n = len(bars)
        adj_c: list[float | None] | None = None
        if need_adj_c:
            adj_c = [None] * n
            for i, b in enumerate(bars):
                c, af = b.get("close"), b.get("adj_factor")
                if c is not None and af is not None:
                    cf, aff = float(c), float(af)
                    if cf > 0.0 and aff > 0.0:
                        adj_c[i] = cf * aff

        adj_h: list[float | None] | None = None
        if need_adj_h:
            assert adj_c is not None
            adj_h = [None] * n
            for i, b in enumerate(bars):
                if adj_c[i] is None:
                    continue
                h = b.get("high")
                if h is not None:
                    hf = float(h)
                    if hf > 0.0:
                        adj_h[i] = hf * float(b["adj_factor"])

        amts: list[float | None] | None = None
        if need_amt:
            amts = [float(b["amount"]) if b.get("amount") is not None else None for b in bars]

        vols: list[float | None] | None = None
        if need_vol:
            vols = [float(b["volume"]) if b.get("volume") is not None else None for b in bars]

        for k, td in enumerate(dates):
            min_start = min_start_by_day.get(td)
            if min_start is None:
                continue
            day_out = out[td]

            if "ret_5d" in fid_set and k >= 5 and dates[k - 5] >= min_start:
                assert adj_c is not None
                v0, v1 = adj_c[k - 5], adj_c[k]
                if v0 is not None and v1 is not None:
                    day_out["ret_5d"][sym] = (v1 / v0 - 1.0) * 100.0

            if "ret_20d" in fid_set and k >= 20 and dates[k - 20] >= min_start:
                assert adj_c is not None
                v0, v1 = adj_c[k - 20], adj_c[k]
                if v0 is not None and v1 is not None:
                    day_out["ret_20d"][sym] = (v1 / v0 - 1.0) * 100.0

            if "ma10_bias" in fid_set and k >= 9 and dates[k - 9] >= min_start:
                assert adj_c is not None
                win = adj_c[k - 9 : k + 1]
                if None not in win:
                    ma10 = sum(win) / 10.0  # type: ignore[arg-type]
                    day_out["ma10_bias"][sym] = (adj_c[k] / ma10 - 1.0) * 100.0  # type: ignore[operator]

            if "ma20_bias" in fid_set and k >= 19 and dates[k - 19] >= min_start:
                assert adj_c is not None
                win = adj_c[k - 19 : k + 1]
                if None not in win:
                    ma20 = sum(win) / 20.0  # type: ignore[arg-type]
                    day_out["ma20_bias"][sym] = (adj_c[k] / ma20 - 1.0) * 100.0  # type: ignore[operator]

            if "ma60_bias" in fid_set and k >= 59 and dates[k - 59] >= min_start:
                assert adj_c is not None
                win = adj_c[k - 59 : k + 1]
                if None not in win:
                    ma60 = sum(win) / 60.0  # type: ignore[arg-type]
                    day_out["ma60_bias"][sym] = round((adj_c[k] / ma60 - 1.0) * 100.0, 6)  # type: ignore[operator]

            if "volatility_20d" in fid_set and k >= 20 and dates[k - 20] >= min_start:
                assert adj_c is not None
                win = adj_c[k - 20 : k + 1]
                if None not in win:
                    rets = [(win[i] / win[i - 1] - 1.0) * 100.0 for i in range(1, 21)]  # type: ignore[operator]
                    mean_r = sum(rets) / 20.0
                    var = sum((r - mean_r) ** 2 for r in rets) / 19.0
                    day_out["volatility_20d"][sym] = round(math.sqrt(var), 6)

            if "amount_mean_20d" in fid_set and k >= 19 and dates[k - 19] >= min_start:
                assert amts is not None
                win = amts[k - 19 : k + 1]
                if None not in win:
                    day_out["amount_mean_20d"][sym] = sum(win) / 20.0  # type: ignore[arg-type]

            if "pullback_high_10d" in fid_set and k >= 9 and dates[k - 9] >= min_start:
                assert adj_h is not None and adj_c is not None
                win_h = adj_h[k - 9 : k + 1]
                if None not in win_h and adj_c[k] is not None:
                    peak_adj = max(win_h)  # type: ignore[type-var]
                    day_out["pullback_high_10d"][sym] = round((adj_c[k] / peak_adj - 1.0) * 100.0, 6)  # type: ignore[operator]

            if "volume_ratio_5d" in fid_set and k >= 5 and dates[k - 5] >= min_start:
                assert vols is not None
                win_v = vols[k - 5 : k + 1]
                if None not in win_v:
                    cur_vol = win_v[-1]
                    prior_mean = sum(win_v[:5]) / 5.0  # type: ignore[arg-type]
                    if cur_vol is not None and cur_vol >= 0.0 and prior_mean > 0.0:
                        day_out["volume_ratio_5d"][sym] = cur_vol / prior_mean

    return out


def _wrap_day_precomputed_factors(
    day_iso: str,
    day_floats: dict[str, dict[str, float]] | None,
    *,
    factor_units: dict[str, str] | None = None,
) -> dict[str, dict[str, FactorValue]] | None:
    if not day_floats:
        return None
    as_of_dt = datetime.combine(date.fromisoformat(day_iso), time(15, 0), tzinfo=SHANGHAI)
    units_map = factor_units if factor_units is not None else _ALL_PRECOMPUTABLE_FACTOR_UNITS
    from_trusted = getattr(FactorValue, "from_trusted", None)
    out: dict[str, dict[str, FactorValue]] = {}
    for fid, sym_map in day_floats.items():
        unit = units_map.get(fid) or _ALL_PRECOMPUTABLE_FACTOR_UNITS[fid]
        if fid == "log_market_cap":
            if callable(from_trusted):
                out[fid] = {
                    sym: from_trusted(
                        val,
                        unit,
                        as_of=as_of_dt,
                        source="backtest_pit",
                        details={"total_mv_cny": round(math.exp(val), 2), "trade_date": day_iso},
                    )
                    for sym, val in sym_map.items()
                }
            else:
                out[fid] = {
                    sym: FactorValue(
                        value=val,
                        unit=unit,
                        as_of=as_of_dt,
                        source="backtest_pit",
                        details={"total_mv_cny": round(math.exp(val), 2), "trade_date": day_iso},
                    )
                    for sym, val in sym_map.items()
                }
        elif fid == "book_to_market":
            if callable(from_trusted):
                out[fid] = {
                    sym: from_trusted(
                        val,
                        unit,
                        as_of=as_of_dt,
                        source="backtest_pit",
                        details={"pb": round(1.0 / val, 4) if val > 0.0 else None, "trade_date": day_iso},
                    )
                    for sym, val in sym_map.items()
                }
            else:
                out[fid] = {
                    sym: FactorValue(
                        value=val,
                        unit=unit,
                        as_of=as_of_dt,
                        source="backtest_pit",
                        details={"pb": round(1.0 / val, 4) if val > 0.0 else None, "trade_date": day_iso},
                    )
                    for sym, val in sym_map.items()
                }
        elif callable(from_trusted):
            out[fid] = {
                sym: from_trusted(val, unit, as_of=as_of_dt, source="backtest_pit")
                for sym, val in sym_map.items()
            }
        else:
            out[fid] = {
                sym: FactorValue(value=val, unit=unit, as_of=as_of_dt, source="backtest_pit")
                for sym, val in sym_map.items()
            }
    return out


def _extract_benchmark_bars_map(
    settings: Settings | None,
    hist_panel: HistoryPanel,
    start_iso: str,
    end_iso: str,
    benchmarks: Sequence[tuple[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    """收集基准指数在回测窗口（含前期锚定收盘）内的日线记录，零副作用且不污染策略缺口。"""
    codes = [str(code).strip().upper() for code, _ in benchmarks if str(code).strip()]
    if not codes or not start_iso or not end_iso:
        return {}

    import polars as pl

    warmup_iso = (date.fromisoformat(start_iso) - timedelta(days=90)).isoformat()
    out: dict[str, list[dict[str, Any]]] = {}

    def _collect_from_lf(lf: Any, target_codes: list[str]) -> None:
        if not target_codes:
            return
        schema_names = lf.collect_schema().names()
        if "board_code" not in schema_names or "trade_date" not in schema_names or "close" not in schema_names:
            return
        sel_cols = [c for c in ("board_code", "trade_date", "open", "close", "prev_close") if c in schema_names]
        sub = (
            lf.filter(
                pl.col("board_code").cast(pl.String).str.to_uppercase().is_in(target_codes)
                & (pl.col("trade_date").cast(pl.String) >= warmup_iso)
                & (pl.col("trade_date").cast(pl.String) <= end_iso)
            )
            .select(sel_cols)
            .collect()
        )
        for row in sub.iter_rows(named=True):
            bc = str(row["board_code"]).strip().upper()
            out.setdefault(bc, []).append(
                {
                    "board_code": bc,
                    "trade_date": str(row["trade_date"]),
                    "open": row.get("open"),
                    "close": row.get("close"),
                    "prev_close": row.get("prev_close"),
                }
            )

    aux_bb = hist_panel.aux_tables.get("board_index_bars")
    if aux_bb is not None and aux_bb.height > 0:
        _collect_from_lf(aux_bb.lazy(), codes)

    missing_codes = [c for c in codes if c not in out]
    if missing_codes and settings is not None:
        bb_dir = settings.path("data") / "history" / "aux" / "board_index_bars"
        part_files = sorted(bb_dir.glob("year=*.parquet")) if bb_dir.is_dir() else []
        if part_files:
            start_yr = int(warmup_iso[:4])
            end_yr = int(end_iso[:4])
            chosen = [
                str(p)
                for p in part_files
                if p.stem.split("=", 1)[1].isdigit() and start_yr <= int(p.stem.split("=", 1)[1]) <= end_yr
            ]
            if chosen:
                _collect_from_lf(pl.scan_parquet(chosen), missing_codes)

    return out


def _validate_restatement_cooldown_days(days: int) -> int:
    if isinstance(days, bool) or not isinstance(days, int) or days < 0:
        raise ValueError(f"financial_restatement_cooldown_days 必须为非负整数: {days!r}")
    return int(days)


def _resolve_restatement_cooldown_days(
    explicit: int | None,
    params: Mapping[str, Any] | None = None,
) -> int:
    if explicit is not None:
        return _validate_restatement_cooldown_days(explicit)
    if params is not None and params.get("financial_restatement_cooldown_days") is not None:
        return _validate_restatement_cooldown_days(params["financial_restatement_cooldown_days"])
    return 0


def _resolve_symbol_migrations(
    hist_panel: HistoryPanel,
    start_iso: str,
    end_iso: str,
    settings: Any | None = None,
) -> list[Any]:
    if hist_panel.symbol_migrations:
        rules = list(hist_panel.symbol_migrations)
    else:
        all_rules = _symbol_continuity.resolve_symbol_migrations(settings)
        rules = list(_symbol_continuity.active_symbol_migrations(start_iso or None, end_iso or None, rules=all_rules))
    if start_iso and end_iso:
        return [r for r in rules if start_iso <= str(r.effective_date) <= end_iso]
    return rules


def _expand_active_symbols_for_migrations(
    active_syms: set[str] | None,
    migration_rules: Sequence[Any],
    trading_days: Sequence[str],
) -> set[str] | None:
    if active_syms is None or not active_syms or not migration_rules or not trading_days:
        return active_syms
    win_start, win_end = trading_days[0], trading_days[-1]
    expanded = set(active_syms)
    changed = True
    while changed:
        changed = False
        for rule in migration_rules:
            eff_d = str(rule.effective_date)
            if win_start <= eff_d <= win_end and str(rule.old_symbol) in expanded:
                new_s = str(rule.new_symbol)
                if new_s not in expanded:
                    expanded.add(new_s)
                    changed = True
    return expanded


def _pack_kernel_symbol_migrations(
    migration_rules: Sequence[Any],
    day_to_idx: dict[str, int],
    sym_to_idx: dict[str, int],
) -> list[Any]:
    if not migration_rules:
        return []
    spec_cls = _rust_bridge.KernelSymbolMigrationSpec
    out: list[Any] = []
    for rule in migration_rules:
        d_i = day_to_idx.get(str(rule.effective_date))
        old_i = sym_to_idx.get(str(rule.old_symbol))
        new_i = sym_to_idx.get(str(rule.new_symbol))
        if d_i is not None and old_i is not None and new_i is not None and old_i != new_i:
            out.append(spec_cls(day_idx=d_i, old_sym_idx=old_i, new_sym_idx=new_i))
    out.sort(key=lambda item: (int(item.day_idx), int(item.old_sym_idx), int(item.new_sym_idx)))
    return out


def _compute_restatement_cooldowns(
    hist_panel: HistoryPanel,
    cooldown_days: int,
) -> Any | None:
    if cooldown_days <= 0:
        return None
    fin_events_df = hist_panel.aux_tables.get("financial_events")
    if fin_events_df is None or getattr(fin_events_df, "height", 0) == 0:
        return None
    cd_df = _symbol_continuity.detect_financial_restatement_cooldowns(
        fin_events_df, cooldown_days=int(cooldown_days)
    )
    if cd_df is None or getattr(cd_df, "height", 0) == 0:
        return None
    return cd_df


def _exclude_restatement_cooldown_rows(
    df: Any,
    cooldowns_df: Any,
    *,
    date_col: str = "trade_date",
) -> Any:
    """剔除处于财务重述冷静期 `[cooldown_start, cooldown_end]` 内的候选行。"""
    return _symbol_continuity.exclude_financial_restatement_cooldown_rows(
        df,
        cooldowns_df,
        date_col=date_col,
    )


def _build_rebalance_rules(
    rules: RebalanceRules | None,
    eff_params: dict[str, Any],
    *,
    carry_pending_sells: bool,
    max_daily_amount_participation_pct: float | None = None,
) -> RebalanceRules:
    eff_cap = validate_participation_pct(
        max_daily_amount_participation_pct
        if max_daily_amount_participation_pct is not None
        else eff_params.get("max_daily_amount_participation_pct")
    )
    if rules is not None:
        return replace(
            rules,
            carry_pending_sells=bool(carry_pending_sells),
            max_daily_amount_participation_pct=(
                eff_cap if max_daily_amount_participation_pct is not None else rules.max_daily_amount_participation_pct
            ),
        )
    return _rust_bridge.RebalanceRules(
        max_positions=int(eff_params.get("max_positions", 5)),
        sell_not_in_target=True,
        stop_loss_pct=eff_params.get("stop_loss_pct"),
        take_profit_pct=eff_params.get("take_profit_pct"),
        carry_pending_sells=bool(carry_pending_sells),
        max_daily_amount_participation_pct=eff_cap,
    )


class _StrategySimScenario:
    """多滑点共享信号回测中的单个独立账本状态机。"""

    __slots__ = (
        "fee_cfg",
        "state",
        "peak_prices",
        "pending_sells",
        "nav_series",
        "trades",
        "ca_records",
        "exited_today",
        "attempted_exit_today",
        "had_blocked_sell_today",
        "day_ca_applied",
        "day_div_cash",
    )

    def __init__(self, spec: StrategySpec, cash_cents: int, fee_cfg: FeeConfig) -> None:
        self.fee_cfg = fee_cfg
        self.state = AccountState(
            account_id=f"bt_{spec.id}__v{spec.version}",
            strategy_id=spec.id,
            strategy_version=spec.version,
            initial_cash_cents=cash_cents,
            cash_cents=cash_cents,
            realized_pnl_cents=0,
            fees=fee_cfg,
            last_trading_day=None,
            positions={},
            order_seq=0,
        )
        self.peak_prices: dict[str, float] = {}
        self.pending_sells: dict[str, str] = {}
        self.nav_series: list[BacktestNavPoint] = []
        self.trades: list[BacktestTradeRecord] = []
        self.ca_records: list[dict[str, Any]] = []
        self.exited_today: set[str] = set()
        self.attempted_exit_today: set[str] = set()
        self.had_blocked_sell_today: bool = False
        self.day_ca_applied: int = 0
        self.day_div_cash: int = 0


def run_strategy_backtest_multi_fees(
    settings: Settings,
    strategy_id: str,
    start_date: str | date,
    end_date: str | date,
    *,
    fees_list: Sequence[FeeConfig],
    initial_cash_cents: int | None = None,
    param_overrides: dict[str, Any] | None = None,
    execution_price_mode: str | None = None,
    universe: Iterable[str] | None = None,
    rebalance_every_n_days: int = 1,
    strategy_registry: StrategyRegistry | None = None,
    factor_registry: FactorRegistry | None = None,
    panel: HistoryPanel | None = None,
    save: bool = False,
    allow_last_good_names: bool = True,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
    benchmarks: Sequence[tuple[str, str]] = DEFAULT_COMPARISON_BENCHMARKS,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> list[BacktestResult]:
    """多滑点/费率共享每日初选与复核信号的精确策略复用回测（与单次 run_strategy_backtest 0 分一致）。

    同一策略、同一时间窗传入多组 `FeeConfig`（如 1× 10bp 与 2× 20bp）时，仅计算一次每日
    `screen_post_close` 初选单与 `confirm_before_trade` 复核单，分别驱动各自独立账本状态机。
    """
    fee_cfgs = list(fees_list)
    if not fee_cfgs:
        raise ValueError("fees_list 不能为空")
    cap_pct = validate_participation_pct(max_daily_amount_participation_pct)

    t_total_start = time_mod.monotonic()
    start_iso = parse_iso_date(start_date, "start_date").isoformat()
    end_iso = parse_iso_date(end_date, "end_date").isoformat()
    if start_iso > end_iso:
        raise ValueError(f"start_date ({start_iso}) 不能晚于 end_date ({end_iso})")

    prev_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        s_reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
        f_reg = factor_registry if factor_registry is not None else discover_factors(settings)
    finally:
        sys.dont_write_bytecode = prev_bytecode
    spec = s_reg.require(strategy_id)
    eff_params = dict(spec.params)
    if param_overrides:
        unknown = sorted(set(param_overrides) - set(spec.params))
        if unknown:
            raise ValueError(f"策略 {spec.id} 不存在参数: {', '.join(unknown)}")
        eff_params.update(param_overrides)

    exec_mode = execution_price_mode or _infer_exec_mode_for_strategy(spec)
    if exec_mode not in ("open", "close"):
        raise ValueError(f"execution_price_mode 必须为 'open' 或 'close': {exec_mode!r}")

    carry_pending = bool(carry_pending_sells)
    restatement_cd = _resolve_restatement_cooldown_days(financial_restatement_cooldown_days, eff_params)
    cash_cents, _ = _resolve_cash_and_fees(settings, initial_cash_cents, fee_cfgs[0])

    req_aux = [
        ds
        for ds in spec.datasets
        if ds
        not in (
            "stock_list",
            "daily_bars",
            "realtime_quote",
            "auction_snapshot",
            "market_snapshot",
            "board_index_snapshot",
            "trade_calendar",
        )
    ]
    if restatement_cd > 0 and "financial_events" not in req_aux and "financial_ttm" not in req_aux:
        req_aux.append("financial_events")

    _check_cancelled(cancel_check, phase="load_panel")
    _emit_progress(
        progress_callback,
        phase="load_panel",
        message="加载历史行情与辅助面板",
        started_at=t_total_start,
    )
    t0 = time_mod.monotonic()
    hist_panel = (
        panel
        if panel is not None
        else load_history_panel(
            settings,
            start_date=start_iso,
            end_date=end_iso,
            warmup_calendar_days=180,
            symbols=universe,
            load_aux=req_aux,
            allow_last_good_names=allow_last_good_names,
        )
    )
    t_load = round(time_mod.monotonic() - t0, 4)

    trading_days = [d for d in hist_panel.trading_days if start_iso <= d <= end_iso]
    total_days = len(trading_days)
    deg_gaps, deg_warnings, deg_disclaimers = _inspect_strategy_degradations(spec, hist_panel, exec_mode)

    _check_cancelled(cancel_check, phase="index_memory")
    _emit_progress(
        progress_callback,
        phase="index_memory",
        message="构建严格 PIT 内存索引",
        total_days=total_days,
        started_at=t_total_start,
    )
    t_idx_start = time_mod.monotonic()
    pit_fetcher = PITMemoryFetcher(hist_panel, execution_price_mode=exec_mode, strict_future_error=True)
    corp_by_day = extract_corp_action_events(hist_panel.events_df)
    t_index = round(time_mod.monotonic() - t_idx_start, 4)

    norm_universe = (
        list(dict.fromkeys(normalize_symbol(s) for s in universe)) if universe is not None else None
    )

    scenarios = [_StrategySimScenario(spec, cash_cents, fc) for fc in fee_cfgs]
    symbol_migrations_by_day: dict[str, list[Any]] = {}
    for mig_rule in _resolve_symbol_migrations(hist_panel, start_iso, end_iso, settings=settings):
        symbol_migrations_by_day.setdefault(str(mig_rule.effective_date), []).append(mig_rule)
    runtime_gaps: list[Gap] = list(hist_panel.coverage.gaps) + list(deg_gaps)

    pending_draft: PlanResult | None = None
    step = max(1, int(rebalance_every_n_days))

    _check_cancelled(cancel_check, phase="precompute_factors")
    _emit_progress(
        progress_callback,
        phase="precompute_factors",
        message="预计算公开基础因子",
        total_days=total_days,
        started_at=t_total_start,
    )
    t_precomp_start = time_mod.monotonic()
    polars_precomp_fn, precomp_units = _get_polars_precompute_support()
    precomp_float_cache: Any = {}
    if spec.factors and callable(spec.screen_post_close) and total_days >= 2:
        order = f_reg.calculation_order(spec.factors)
        total_warmup = f_reg.warmup_days(spec.factors)
        eligible_fids = [
            fid
            for fid in order
            if fid in precomp_units
            and f_reg.require(fid).visibility == "public"
            and f_reg.require(fid).version == "1.0.0"
            and not f_reg.require(fid).depends_on
        ]
        if eligible_fids:
            draft_days = [trading_days[i] for i in range(0, total_days - 1, step)]
            if callable(polars_precomp_fn):
                precomp_float_cache = polars_precomp_fn(hist_panel, eligible_fids, draft_days)
            else:
                precomp_float_cache = _build_daily_factor_float_cache(
                    pit_fetcher,
                    draft_days,
                    eligible_fids,
                    total_warmup,
                )
    t_precomp = round(time_mod.monotonic() - t_precomp_start, 4)

    _check_cancelled(cancel_check, phase="strategy_loop")
    _emit_progress(
        progress_callback,
        phase="strategy_loop",
        message="开始逐日策略回测",
        day_index=0,
        total_days=total_days,
        current_date=trading_days[0] if trading_days else None,
        started_at=t_total_start,
    )
    t_sim_start = time_mod.monotonic()
    last_prog_t = t_sim_start
    for day_i, day_iso in enumerate(trading_days):
        _check_cancelled(cancel_check, phase="strategy_loop")
        day_dt = datetime.combine(
            date.fromisoformat(day_iso),
            time(9, 30) if exec_mode == "open" else time(14, 50),
            tzinfo=SHANGHAI,
        )
        day_mig_rules = symbol_migrations_by_day.get(day_iso, [])
        day_ca_pairs = corp_by_day.get(day_iso, [])

        def _exec_quote_for(sym: str) -> MarketQuote:
            bar = pit_fetcher.get_bar(day_iso, sym)
            if bar is None or bar["suspended"]:
                return MarketQuote(price=None, suspended=True)
            px = (bar["open"] if bar["open"] is not None else bar["close"]) if exec_mode == "open" else bar["close"]
            if px is None:
                return MarketQuote(price=None, suspended=True)
            raw_amt = bar.get("amount")
            return MarketQuote(
                price=float(px),
                limit_up=float(bar["limit_up"]) if bar.get("limit_up") is not None else None,
                limit_down=float(bar["limit_down"]) if bar.get("limit_down") is not None else None,
                suspended=False,
                volume=float(bar["volume"]) if bar.get("volume") is not None else None,
                amount=float(raw_amt) if raw_amt is not None else None,
            )

        # 1-4. 各场景独立执行日切、换码、除权、顺延卖出重试与持仓退出检查
        for sc in scenarios:
            sc.state = rollover_day(sc.state, day_iso)
            sc.exited_today = set()
            sc.attempted_exit_today = set()
            sc.had_blocked_sell_today = False
            sc.day_ca_applied = 0
            sc.day_div_cash = 0

            if day_mig_rules and sc.state.positions:
                for mig_rule in day_mig_rules:
                    if mig_rule.old_symbol not in sc.state.positions:
                        continue
                    sc.state, mig_rec, sc.peak_prices, sc.pending_sells = _symbol_continuity.migrate_account_position(
                        sc.state,
                        mig_rule,
                        peak_prices=sc.peak_prices,
                        pending_sells=sc.pending_sells,
                    )
                    if mig_rec is not None:
                        sc.ca_records.append(mig_rec)

            if day_ca_pairs and sc.state.positions:
                events_only = [ev for ev, _ in day_ca_pairs]
                prev_closes = {ev.symbol: pc for ev, pc in day_ca_pairs}
                sc.state, settlements, sc.peak_prices = apply_corporate_actions_for_day(
                    sc.state, events_only, prev_closes=prev_closes, peak_prices=sc.peak_prices
                )
                for st in settlements:
                    sc.day_ca_applied += 1
                    sc.day_div_cash += st.dividend_cash_cents + st.fractional_cash_cents
                    sc.ca_records.append(st.to_dict())

            if carry_pending and sc.pending_sells:
                pit_fetcher.set_clock(day_iso, "exit")
                for p_sym in sorted(list(sc.pending_sells.keys())):
                    orig_reason = sc.pending_sells[p_sym]
                    pos = sc.state.positions.get(p_sym)
                    if pos is None or pos.total_shares <= 0:
                        sc.pending_sells.pop(p_sym, None)
                        continue
                    if pos.sellable_shares <= 0:
                        continue
                    q = _exec_quote_for(p_sym)
                    req = OrderRequest(
                        symbol=p_sym,
                        side="sell",
                        shares=pos.sellable_shares,
                        trading_day=day_iso,
                        reason=f"跌停/停牌顺延卖出(原:{orig_reason})",
                    )
                    sc.state, ev = apply_order(sc.state, req, q, timestamp=day_dt)
                    sc.trades.append(
                        BacktestTradeRecord(
                            trading_day=day_iso,
                            symbol=p_sym,
                            side="sell",
                            requested_shares=ev.requested_shares,
                            filled_shares=ev.filled_shares,
                            raw_price=ev.raw_price,
                            gross_cents=ev.gross_cents,
                            slippage_cents=ev.slippage_cents,
                            commission_cents=ev.commission_cents,
                            stamp_tax_cents=ev.stamp_tax_cents,
                            net_cash_delta_cents=ev.net_cash_delta_cents,
                            realized_pnl_delta_cents=ev.realized_pnl_delta_cents,
                            reject_code=ev.reject_code,
                            reject_reason=ev.reject_reason,
                            note=ev.note,
                        )
                    )
                    if ev.event_type == "order_filled":
                        sc.exited_today.add(p_sym)
                        sc.attempted_exit_today.add(p_sym)
                        remaining = sc.state.positions.get(p_sym)
                        if remaining is None or remaining.total_shares <= 0:
                            sc.pending_sells.pop(p_sym, None)
                            sc.peak_prices.pop(p_sym, None)
                    elif ev.reject_code in ("LIMIT_DOWN_NO_SELL", "SUSPENDED_OR_NO_PRICE"):
                        sc.had_blocked_sell_today = True
                        sc.attempted_exit_today.add(p_sym)

            if sc.state.positions and callable(spec.check_exit):
                pit_fetcher.set_clock(day_iso, "exit")
                pos_inputs = [
                    PositionInput(
                        symbol=pos.symbol,
                        entry_date=pos.last_buy_day,
                        entry_price=max(0.0001, round(pos.avg_cost_cents / 100.0, 4)),
                        shares=pos.total_shares,
                        highest_price=sc.peak_prices.get(pos.symbol),
                        name=(hist_panel.stock_metadata.get(pos.symbol) or {}).get("name"),
                    )
                    for _, pos in sorted(sc.state.positions.items())
                    if pos.total_shares > 0
                ]
                if pos_inputs:
                    advices = run_check_exit(
                        spec.id,
                        pos_inputs,
                        day_iso,
                        settings=None,
                        param_overrides=param_overrides,
                        strategy_registry=s_reg,
                        fetcher=pit_fetcher,
                    )
                    for adv in advices:
                        if adv.action != "exit":
                            continue
                        if adv.symbol in sc.attempted_exit_today:
                            continue
                        pos = sc.state.positions.get(adv.symbol)
                        if pos is None or pos.sellable_shares <= 0:
                            continue
                        q = _exec_quote_for(adv.symbol)
                        req = OrderRequest(
                            symbol=adv.symbol,
                            side="sell",
                            shares=pos.sellable_shares,
                            trading_day=day_iso,
                            reason=adv.reason,
                        )
                        sc.state, ev = apply_order(sc.state, req, q, timestamp=day_dt)
                        sc.trades.append(
                            BacktestTradeRecord(
                                trading_day=day_iso,
                                symbol=adv.symbol,
                                side="sell",
                                requested_shares=ev.requested_shares,
                                filled_shares=ev.filled_shares,
                                raw_price=ev.raw_price,
                                gross_cents=ev.gross_cents,
                                slippage_cents=ev.slippage_cents,
                                commission_cents=ev.commission_cents,
                                stamp_tax_cents=ev.stamp_tax_cents,
                                net_cash_delta_cents=ev.net_cash_delta_cents,
                                realized_pnl_delta_cents=ev.realized_pnl_delta_cents,
                                reject_code=ev.reject_code,
                                reject_reason=ev.reject_reason,
                                note=ev.note,
                            )
                        )
                        if ev.event_type == "order_filled":
                            sc.exited_today.add(adv.symbol)
                            sc.attempted_exit_today.add(adv.symbol)
                            if adv.symbol not in sc.state.positions:
                                sc.peak_prices.pop(adv.symbol, None)
                                sc.pending_sells.pop(adv.symbol, None)
                        elif ev.reject_code in ("LIMIT_DOWN_NO_SELL", "SUSPENDED_OR_NO_PRICE"):
                            sc.had_blocked_sell_today = True
                            if carry_pending:
                                sc.pending_sells[adv.symbol] = adv.reason or "退出信号"
                                sc.attempted_exit_today.add(adv.symbol)

        # 5. 共享交易前复核一次，再分别驱动各场景缓冲区调仓卖出与买入
        is_buffered_spec = (
            spec.rebalance_mode == "buffered_top_n"
            or (pending_draft is not None and pending_draft.rebalance_mode == "buffered_top_n")
            or str(eff_params.get("rebalance_mode") or "") == "buffered_top_n"
        )
        if pending_draft is not None and (pending_draft.candidates or is_buffered_spec):
            pit_fetcher.set_clock(day_iso, "confirm")
            if callable(spec.confirm_before_trade):
                confirm_plan = run_confirm_before_trade(
                    spec.id,
                    pending_draft,
                    day_iso,
                    settings=None,
                    param_overrides=param_overrides,
                    strategy_registry=s_reg,
                    fetcher=pit_fetcher,
                )
            else:
                confirm_plan = pending_draft
            runtime_gaps.extend(confirm_plan.gaps)

            rebal_cfg = resolve_plan_rebalance_config(
                confirm_plan,
                eff_params,
                spec_rebalance_mode=spec.rebalance_mode,
            )
            is_buffered = rebal_cfg["rebalance_mode"] == "buffered_top_n"
            day_max_positions = rebal_cfg["max_positions"]
            buf_size = int(rebal_cfg["buffer_size"] or 30)
            day_max_per_ind = rebal_cfg["max_per_industry"]

            base_ind_map: dict[str, str | None] = {}
            if is_buffered:
                for c in confirm_plan.candidates:
                    if c.industry:
                        base_ind_map[c.symbol] = c.industry
                buy_queue = ordered_buffered_buy_candidates(confirm_plan, buffer_size=buf_size)
            else:
                buy_queue = [c for c in confirm_plan.candidates if c.action == "consider"]

            for sc in scenarios:
                held_ind_map: dict[str, str | None] = dict(base_ind_map) if is_buffered else {}
                if is_buffered:
                    for held_sym in sc.state.positions:
                        if held_sym not in held_ind_map or held_ind_map[held_sym] is None:
                            sw_info = pit_fetcher.get_pit_sw_industry(held_sym, day_iso)
                            if sw_info and sw_info.get("industry_name"):
                                held_ind_map[held_sym] = str(sw_info["industry_name"])
                            else:
                                meta_ind = (hist_panel.stock_metadata.get(held_sym) or {}).get("industry")
                                held_ind_map[held_sym] = str(meta_ind) if meta_ind else None

                    if sc.state.positions:
                        buf_exits = select_buffered_rebalance_exits(
                            sorted(sc.state.positions.keys()),
                            confirm_plan,
                            buffer_size=buf_size,
                            max_per_industry=day_max_per_ind,
                            held_industries=held_ind_map,
                        )
                        for sym_out, reason_out in buf_exits:
                            if sym_out in sc.attempted_exit_today:
                                continue
                            pos = sc.state.positions.get(sym_out)
                            if pos is None or pos.sellable_shares <= 0:
                                continue
                            q = _exec_quote_for(sym_out)
                            req = OrderRequest(
                                symbol=sym_out,
                                side="sell",
                                shares=pos.sellable_shares,
                                trading_day=day_iso,
                                reason=reason_out,
                            )
                            sc.state, ev = apply_order(sc.state, req, q, timestamp=day_dt)
                            sc.trades.append(
                                BacktestTradeRecord(
                                    trading_day=day_iso,
                                    symbol=sym_out,
                                    side="sell",
                                    requested_shares=ev.requested_shares,
                                    filled_shares=ev.filled_shares,
                                    raw_price=ev.raw_price,
                                    gross_cents=ev.gross_cents,
                                    slippage_cents=ev.slippage_cents,
                                    commission_cents=ev.commission_cents,
                                    stamp_tax_cents=ev.stamp_tax_cents,
                                    net_cash_delta_cents=ev.net_cash_delta_cents,
                                    realized_pnl_delta_cents=ev.realized_pnl_delta_cents,
                                    reject_code=ev.reject_code,
                                    reject_reason=ev.reject_reason,
                                    note=ev.note,
                                )
                            )
                            if ev.event_type == "order_filled":
                                sc.exited_today.add(sym_out)
                                sc.attempted_exit_today.add(sym_out)
                                if sym_out not in sc.state.positions:
                                    sc.peak_prices.pop(sym_out, None)
                                    sc.pending_sells.pop(sym_out, None)
                            elif ev.reject_code in ("LIMIT_DOWN_NO_SELL", "SUSPENDED_OR_NO_PRICE"):
                                sc.had_blocked_sell_today = True
                                if carry_pending:
                                    sc.pending_sells[sym_out] = reason_out or "缓冲区调仓退出"
                                    sc.attempted_exit_today.add(sym_out)

                    ind_counts_now: dict[str, int] = {}
                    for held_sym, pos in sc.state.positions.items():
                        if pos.total_shares > 0:
                            ind_v = held_ind_map.get(held_sym)
                            if ind_v:
                                ind_counts_now[ind_v] = ind_counts_now.get(ind_v, 0) + 1
                else:
                    ind_counts_now = {}

                for cand in buy_queue:
                    if cand.symbol in sc.state.positions or cand.symbol in sc.exited_today:
                        continue
                    if restatement_cd > 0 and pit_fetcher.is_in_financial_restatement_cooldown(
                        cand.symbol, day_iso, cooldown_days=restatement_cd
                    ):
                        continue
                    if day_max_positions is not None and len(sc.state.positions) >= day_max_positions:
                        break
                    cand_ind = cand.industry or held_ind_map.get(cand.symbol)
                    if is_buffered and day_max_per_ind is not None and day_max_per_ind > 0 and cand_ind:
                        if ind_counts_now.get(cand_ind, 0) >= day_max_per_ind:
                            continue
                    weight_pct = cand.target_weight_pct or float(eff_params.get("single_weight_pct") or 0.0)
                    if weight_pct <= 0:
                        continue
                    q = _exec_quote_for(cand.symbol)
                    min_sh = min_buy_shares(cand.symbol)
                    if q.suspended or q.price is None or q.price <= 0:
                        shares = min_sh
                    else:
                        mark_exec: dict[str, float | None] = {}
                        for held_sym in sc.state.positions:
                            hq = _exec_quote_for(held_sym)
                            mark_exec[held_sym] = hq.price if not hq.suspended else None
                        snap_now = compute_snapshot(sc.state, day_iso, mark_exec)
                        shares = compute_target_buy_shares(
                            snap_now.equity_cents, weight_pct, q.price, symbol=cand.symbol
                        )
                        if shares < min_sh:
                            continue
                    req = OrderRequest(
                        symbol=cand.symbol,
                        side="buy",
                        shares=shares,
                        trading_day=day_iso,
                        reason=cand.summary,
                        max_price=cand.max_entry_price,
                    )
                    sc.state, ev = apply_order(
                        sc.state,
                        req,
                        q,
                        timestamp=day_dt,
                        max_daily_amount_participation_pct=cap_pct,
                    )
                    rec_reject_code = ev.reject_code
                    rec_reject_reason = ev.reject_reason
                    if rec_reject_code == "INSUFFICIENT_CASH" and sc.had_blocked_sell_today:
                        rec_reject_code = "INSUFFICIENT_CASH_LOCKED_BY_SELL"
                        rec_reject_reason = _rust_bridge.REJECT_REASON_MAP["INSUFFICIENT_CASH_LOCKED_BY_SELL"]
                    sc.trades.append(
                        BacktestTradeRecord(
                            trading_day=day_iso,
                            symbol=cand.symbol,
                            side="buy",
                            requested_shares=ev.requested_shares,
                            filled_shares=ev.filled_shares,
                            raw_price=ev.raw_price,
                            gross_cents=ev.gross_cents,
                            slippage_cents=ev.slippage_cents,
                            commission_cents=ev.commission_cents,
                            stamp_tax_cents=ev.stamp_tax_cents,
                            net_cash_delta_cents=ev.net_cash_delta_cents,
                            realized_pnl_delta_cents=ev.realized_pnl_delta_cents,
                            reject_code=rec_reject_code,
                            reject_reason=rec_reject_reason,
                            note=ev.note,
                        )
                    )
                    if ev.event_type == "order_filled":
                        if ev.raw_price is not None:
                            sc.peak_prices[cand.symbol] = max(sc.peak_prices.get(cand.symbol, 0.0), float(ev.raw_price))
                        if is_buffered and cand_ind:
                            ind_counts_now[cand_ind] = ind_counts_now.get(cand_ind, 0) + 1
            pending_draft = None

        # 6. 收盘后更新各场景持仓最高价并计算日终净值快照
        pit_fetcher.set_clock(day_iso, "draft")
        for sc in scenarios:
            eod_prices: dict[str, float | None] = {}
            for held_sym, pos in sc.state.positions.items():
                bar = pit_fetcher.get_bar(day_iso, held_sym)
                if bar is not None and not bar["suspended"] and bar.get("close") is not None:
                    c_px = float(bar["close"])
                    h_px = float(bar["high"]) if bar.get("high") is not None else c_px
                    eod_prices[held_sym] = c_px
                    if pos.last_buy_day == day_iso and exec_mode == "close":
                        sc.peak_prices[held_sym] = max(sc.peak_prices.get(held_sym, pos.avg_cost_cents / 100.0), c_px)
                    else:
                        sc.peak_prices[held_sym] = max(sc.peak_prices.get(held_sym, pos.avg_cost_cents / 100.0), h_px, c_px)
                else:
                    eod_prices[held_sym] = None

            snap = compute_snapshot(sc.state, day_iso, eod_prices)
            sc.nav_series.append(
                BacktestNavPoint(
                    trading_day=day_iso,
                    cash_cents=snap.cash_cents,
                    market_value_cents=snap.market_value_cents,
                    equity_cents=snap.equity_cents,
                    realized_pnl_cents=snap.realized_pnl_cents,
                    unrealized_pnl_cents=snap.unrealized_pnl_cents,
                    total_return_pct=snap.total_return_pct,
                    positions_count=len(sc.state.positions),
                    missing_price_count=len(snap.missing_price_symbols),
                    corp_actions_applied=sc.day_ca_applied,
                    dividend_cash_cents=sc.day_div_cash,
                )
            )

        # 7. 运行 T 日盘后初选一次，冻结供 T+1 日所有场景复核共享
        if day_i < total_days - 1 and (day_i % step == 0) and callable(spec.screen_post_close):
            day_precomp = _wrap_day_precomputed_factors(
                day_iso,
                precomp_float_cache.pop(day_iso, None),
                factor_units=precomp_units,
            )
            draft = run_post_close(
                spec.id,
                day_iso,
                settings=None,
                universe=norm_universe,
                param_overrides=param_overrides,
                strategy_registry=s_reg,
                factor_registry=f_reg,
                fetcher=pit_fetcher,
                precomputed_factors=day_precomp,
            )
            runtime_gaps.extend(draft.gaps)
            pending_draft = draft

        done_days = day_i + 1
        if progress_callback is not None:
            now_t = time_mod.monotonic()
            if done_days == total_days or done_days % 20 == 0 or (now_t - last_prog_t) >= 1.5:
                loop_elapsed = now_t - t_sim_start
                eta = (
                    (total_days - done_days) * loop_elapsed / done_days
                    if done_days < total_days
                    else 0.0
                )
                _emit_progress(
                    progress_callback,
                    phase="strategy_loop",
                    message="策略逐日回测中",
                    day_index=done_days,
                    total_days=total_days,
                    current_date=day_iso,
                    started_at=t_total_start,
                    eta_sec=eta,
                )
                last_prog_t = now_t

    precomp_float_cache.clear()
    t_sim = round(time_mod.monotonic() - t_sim_start, 4)
    eff_start = trading_days[0] if trading_days else start_iso
    eff_end = trading_days[-1] if trading_days else end_iso
    bench_bars_map = _extract_benchmark_bars_map(settings, hist_panel, eff_start, eff_end, benchmarks)
    warnings = _dedup_texts(list(hist_panel.coverage.coverage_warnings) + list(deg_warnings))
    disclaimers = _dedup_texts(list(hist_panel.coverage.disclaimers) + list(deg_disclaimers))
    deduped_gaps = _dedup_gaps(runtime_gaps)
    eff_params_out = dict(eff_params)
    if cap_pct is not None:
        eff_params_out["max_daily_amount_participation_pct"] = cap_pct
    total_elapsed = round(time_mod.monotonic() - t_total_start, 4)

    results: list[BacktestResult] = []
    for sc in scenarios:
        metrics = compute_backtest_metrics(
            cash_cents,
            sc.nav_series,
            sc.trades,
            risk_free_rate_annual=risk_free_rate_annual,
        )
        bench_comparisons = compute_benchmark_comparisons(
            trading_days,
            metrics,
            bench_bars_map,
            benchmarks=benchmarks,
            nav_series=sc.nav_series,
            initial_cash_cents=cash_cents,
        )
        result = BacktestResult(
            backtest_id=make_backtest_id(spec.id, "strategy_reuse"),
            mode="strategy_reuse",
            backend="python",
            strategy_id=spec.id,
            strategy_version=spec.version,
            strategy_name=spec.name,
            strategy_category=spec.category,
            family_id=spec.family_id,
            family_name=spec.family_name,
            family_desc=spec.family_desc,
            variant_label=spec.variant_label,
            is_extension=spec.is_extension,
            variant_order=spec.variant_order,
            start_date=eff_start,
            end_date=eff_end,
            execution_price_mode=exec_mode,
            generated_at=now_shanghai(),
            initial_cash_cents=cash_cents,
            fees=sc.fee_cfg.to_dict(),
            params=eff_params_out,
            universe_count=len(norm_universe) if norm_universe is not None else hist_panel.coverage.active_symbols_in_window,
            has_delisted_stocks=hist_panel.coverage.has_delisted_stocks,
            delisted_symbol_count=hist_panel.coverage.delisted_symbol_count,
            metrics=metrics,
            benchmarks=bench_comparisons,
            nav_series=sc.nav_series,
            trades=sc.trades,
            corporate_actions=sc.ca_records,
            gaps=list(deduped_gaps),
            coverage_warnings=list(warnings),
            disclaimers=list(disclaimers),
            timing_sec={
                "load_panel": t_load,
                "index_memory": t_index,
                "precompute_factors": t_precomp,
                "strategy_loop": t_sim,
                "total": total_elapsed,
            },
        )
        if save:
            save_backtest_result(settings, result)
        results.append(result)

    _emit_progress(
        progress_callback,
        phase="done",
        message="策略回测完成",
        day_index=total_days,
        total_days=total_days,
        current_date=eff_end or None,
        started_at=t_total_start,
        eta_sec=0.0,
    )
    return results


def run_strategy_backtest(
    settings: Settings,
    strategy_id: str,
    start_date: str | date,
    end_date: str | date,
    *,
    initial_cash_cents: int | None = None,
    fees: FeeConfig | None = None,
    param_overrides: dict[str, Any] | None = None,
    execution_price_mode: str | None = None,
    universe: Iterable[str] | None = None,
    rebalance_every_n_days: int = 1,
    strategy_registry: StrategyRegistry | None = None,
    factor_registry: FactorRegistry | None = None,
    panel: HistoryPanel | None = None,
    save: bool = False,
    allow_last_good_names: bool = True,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
    benchmarks: Sequence[tuple[str, str]] = DEFAULT_COMPARISON_BENCHMARKS,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> BacktestResult:
    """精确策略复用模式：构造严格 PIT 内存 fetcher 直接复用现役 strategies/ 与 factors/ 钩子。

    关键保证：
    - 拦截任何 `> as_of_date` 的未来日期查询；
    - 逐日维护持仓 `peak_price`（含除权换算）透传至 `PositionInput.highest_price`；
    - 直接复用 `ledger/account.py` 确定性状态机（`rollover_day`/`apply_order`/`compute_snapshot`）
      与 `backtest/corporate_actions.py` 除权结算，确保与前向模拟账本 0 分口径一致。
    """
    _, fee_cfg = _resolve_cash_and_fees(settings, initial_cash_cents, fees)
    return run_strategy_backtest_multi_fees(
        settings,
        strategy_id,
        start_date,
        end_date,
        fees_list=[fee_cfg],
        initial_cash_cents=initial_cash_cents,
        param_overrides=param_overrides,
        execution_price_mode=execution_price_mode,
        universe=universe,
        rebalance_every_n_days=rebalance_every_n_days,
        strategy_registry=strategy_registry,
        factor_registry=factor_registry,
        panel=panel,
        save=save,
        allow_last_good_names=allow_last_good_names,
        risk_free_rate_annual=risk_free_rate_annual,
        benchmarks=benchmarks,
        carry_pending_sells=carry_pending_sells,
        financial_restatement_cooldown_days=financial_restatement_cooldown_days,
        max_daily_amount_participation_pct=max_daily_amount_participation_pct,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )[0]


def run_panel_backtest(
    settings: Settings | None = None,
    *,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    panel: HistoryPanel | None = None,
    signals_df: Any | None = None,
    orders: Sequence[dict[str, Any]] | None = None,
    signal_builder: Callable[[Any, Sequence[str], dict[str, Any]], Any] | None = None,
    signal_params: dict[str, Any] | None = None,
    rules: RebalanceRules | None = None,
    execution_price_mode: str = "open",
    initial_cash_cents: int | None = None,
    fees: FeeConfig | None = None,
    backend: str = "auto",
    rebalance_every_n_days: int = 1,
    strategy_id: str = "panel_momentum_liquid",
    symbols: Iterable[str] | None = None,
    save: bool = False,
    allow_last_good_names: bool = True,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
    benchmarks: Sequence[tuple[str, str]] = DEFAULT_COMPARISON_BENCHMARKS,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> BacktestResult:
    """Polars 向量化信号面板 + Rust C-ABI（或纯 Python 回退）高速整数分回测引擎。"""
    t_total = time_mod.monotonic()
    if panel is None and settings is None:
        raise ValueError("未传入 panel 时必须提供 settings")
    if execution_price_mode not in ("open", "close"):
        raise ValueError(f"execution_price_mode 必须为 'open' 或 'close': {execution_price_mode!r}")

    carry_pending = bool(carry_pending_sells)
    cap_pct = validate_participation_pct(max_daily_amount_participation_pct)
    restatement_cd = _resolve_restatement_cooldown_days(financial_restatement_cooldown_days, signal_params)
    cash_cents, fee_cfg = _resolve_cash_and_fees(settings, initial_cash_cents, fees)

    _check_cancelled(cancel_check, phase="load_panel")
    _emit_progress(
        progress_callback,
        phase="load_panel",
        message="加载历史行情面板",
        started_at=t_total,
    )
    t0 = time_mod.monotonic()
    if panel is not None:
        hist_panel = panel
    else:
        assert settings is not None
        load_aux_p: Sequence[str] = ("financial_events",) if restatement_cd > 0 else ()
        hist_panel = load_history_panel(
            settings,
            start_date=start_date,
            end_date=end_date,
            warmup_calendar_days=180,
            symbols=symbols,
            load_aux=load_aux_p,
            allow_last_good_names=allow_last_good_names,
        )
    t_load = round(time_mod.monotonic() - t0, 4)

    trading_days = list(hist_panel.trading_days)
    if start_date is not None:
        s_iso = parse_iso_date(start_date, "start_date").isoformat()
        trading_days = [d for d in trading_days if d >= s_iso]
    if end_date is not None:
        e_iso = parse_iso_date(end_date, "end_date").isoformat()
        trading_days = [d for d in trading_days if d <= e_iso]
    total_days = len(trading_days)

    eff_params = {**DEFAULT_MOMENTUM_LIQUID_PARAMS, **(signal_params or {})}
    if cap_pct is not None:
        eff_params["max_daily_amount_participation_pct"] = cap_pct
    eff_rules = _build_rebalance_rules(
        rules,
        eff_params,
        carry_pending_sells=carry_pending,
        max_daily_amount_participation_pct=cap_pct,
    )

    _check_cancelled(cancel_check, phase="polars_signals")
    _emit_progress(
        progress_callback,
        phase="polars_signals",
        message="计算 Polars 向量化信号面板",
        total_days=total_days,
        started_at=t_total,
    )
    t_sig_start = time_mod.monotonic()
    active_syms: set[str] | None = None
    sig_df_used = signals_df

    if orders is not None:
        active_syms = {
            normalize_symbol(str(o["symbol"]))
            for o in orders
            if o.get("symbol")
            and _is_valid_symbol_str(str(o["symbol"]))
        }
        t_sig = round(time_mod.monotonic() - t_sig_start, 4)
    else:
        cooldowns_df = _compute_restatement_cooldowns(hist_panel, restatement_cd) if restatement_cd > 0 else None
        if sig_df_used is None:
            factor_panel = compute_price_volume_panel(hist_panel.bars_df)
            if signal_builder is not None:
                sig_df_used = signal_builder(factor_panel, trading_days, eff_params)
                if cooldowns_df is not None and sig_df_used is not None and sig_df_used.height > 0:
                    d_col = "signal_date" if "signal_date" in sig_df_used.columns else "exec_date"
                    sig_df_used = _exclude_restatement_cooldown_rows(sig_df_used, cooldowns_df, date_col=d_col)
            else:
                if cooldowns_df is not None:
                    factor_panel = _exclude_restatement_cooldown_rows(
                        factor_panel, cooldowns_df, date_col="trade_date"
                    )
                sig_df_used = build_momentum_liquid_signals(
                    factor_panel,
                    trading_days,
                    params=eff_params,
                    stock_metadata=hist_panel.stock_metadata,
                    rebalance_every_n_days=rebalance_every_n_days,
                )
        elif cooldowns_df is not None and sig_df_used.height > 0:
            d_col = "signal_date" if "signal_date" in sig_df_used.columns else "exec_date"
            sig_df_used = _exclude_restatement_cooldown_rows(sig_df_used, cooldowns_df, date_col=d_col)
        if sig_df_used is not None and sig_df_used.height > 0:
            active_syms = {str(s) for s in sig_df_used["symbol"].unique().to_list()}
        else:
            active_syms = set()
        t_sig = round(time_mod.monotonic() - t_sig_start, 4)

    migration_rules = _resolve_symbol_migrations(
        hist_panel,
        trading_days[0] if trading_days else "",
        trading_days[-1] if trading_days else "",
        settings=settings,
    )
    active_syms = _expand_active_symbols_for_migrations(active_syms, migration_rules, trading_days)

    _check_cancelled(cancel_check, phase="csr_pack")
    _emit_progress(
        progress_callback,
        phase="csr_pack",
        message="打包 CSR 撮合行情矩阵",
        total_days=total_days,
        started_at=t_total,
    )
    t_csr_start = time_mod.monotonic()
    market_data, corp_specs, day_to_idx, sym_to_idx = build_kernel_market_data(
        hist_panel,
        execution_price_mode=execution_price_mode,
        active_symbols=active_syms,
        calendar_days=trading_days,
    )
    mig_specs = _pack_kernel_symbol_migrations(migration_rules, day_to_idx, sym_to_idx)
    t_csr = round(time_mod.monotonic() - t_csr_start, 4)

    _check_cancelled(cancel_check, phase="kernel_exec")
    _emit_progress(
        progress_callback,
        phase="kernel_exec",
        message="执行整数分撮合核",
        total_days=total_days,
        started_at=t_total,
    )
    if orders is not None:
        order_specs: list[KernelOrderSpec] = []
        for item in orders:
            d_i = day_to_idx.get(str(item["trading_day"]), -1)
            raw_sym = str(item.get("symbol") or "")
            try:
                norm_s = normalize_symbol(raw_sym)
                s_i = sym_to_idx.get(norm_s, -1)
            except ValueError:
                s_i = -1
            order_specs.append(
                KernelOrderSpec(
                    day_idx=d_i,
                    sym_idx=s_i,
                    side=str(item["side"]),
                    shares=int(item["shares"]),
                    max_price=float(item["max_price"]) if item.get("max_price") is not None else None,
                    note=str(item.get("note", "")),
                )
            )
        run_out = _rust_bridge.run_orders_kernel(
            market_data,
            order_specs,
            initial_cash_cents=cash_cents,
            fees=fee_cfg,
            corp_actions=corp_specs,
            symbol_migrations=mig_specs,
            backend=backend,
            max_daily_amount_participation_pct=eff_rules.max_daily_amount_participation_pct,
        )
    else:
        sig_specs = signals_df_to_kernel_specs(sig_df_used, day_to_idx, sym_to_idx)
        run_out = _rust_bridge.run_rebalance_kernel(
            market_data,
            sig_specs,
            eff_rules,
            initial_cash_cents=cash_cents,
            fees=fee_cfg,
            corp_actions=corp_specs,
            symbol_migrations=mig_specs,
            backend=backend,
        )

    metrics = compute_backtest_metrics(
        cash_cents,
        run_out.nav_points,
        run_out.trades,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    eff_start_p = trading_days[0] if trading_days else (str(start_date or ""))
    eff_end_p = trading_days[-1] if trading_days else (str(end_date or ""))
    bench_bars_map_p = _extract_benchmark_bars_map(settings, hist_panel, eff_start_p, eff_end_p, benchmarks)
    bench_comparisons_p = compute_benchmark_comparisons(
        trading_days,
        metrics,
        bench_bars_map_p,
        benchmarks=benchmarks,
        nav_series=run_out.nav_points,
        initial_cash_cents=cash_cents,
    )
    warnings = _dedup_texts(list(hist_panel.coverage.coverage_warnings) + [DAILY_APPROX_EXECUTION_WARNING])
    disclaimers = _dedup_texts(list(hist_panel.coverage.disclaimers) + [DAILY_APPROX_EXECUTION_WARNING])

    result = BacktestResult(
        backtest_id=make_backtest_id(strategy_id, "panel_vectorized"),
        mode="panel_vectorized",
        backend=run_out.backend,
        strategy_id=strategy_id,
        strategy_version=None,
        start_date=eff_start_p,
        end_date=eff_end_p,
        execution_price_mode=execution_price_mode,
        generated_at=now_shanghai(),
        initial_cash_cents=cash_cents,
        fees=fee_cfg.to_dict(),
        params=eff_params,
        universe_count=hist_panel.coverage.active_symbols_in_window,
        has_delisted_stocks=hist_panel.coverage.has_delisted_stocks,
        delisted_symbol_count=hist_panel.coverage.delisted_symbol_count,
        metrics=metrics,
        benchmarks=bench_comparisons_p,
        nav_series=run_out.nav_points,
        trades=run_out.trades,
        corporate_actions=[],
        gaps=_dedup_gaps(hist_panel.coverage.gaps),
        coverage_warnings=warnings,
        disclaimers=disclaimers,
        timing_sec={
            "load_panel": t_load,
            "polars_signals": t_sig,
            "csr_pack": t_csr,
            "kernel_exec": run_out.elapsed_sec,
            "total": round(time_mod.monotonic() - t_total, 4),
        },
    )
    if save:
        if settings is None:
            raise ValueError("save=True 需要提供 settings")
        save_backtest_result(settings, result)
    _emit_progress(
        progress_callback,
        phase="done",
        message="面板回测完成",
        day_index=total_days,
        total_days=total_days,
        current_date=eff_end_p or None,
        started_at=t_total,
        eta_sec=0.0,
    )
    return result


def build_enriched_factor_panel(hist_panel: HistoryPanel) -> Any:
    """一次性将日线量价因子、daily_metrics(含20日换手均值)、PIT ST、PIT 申万行业与 PIT 财报合成为宽面板。"""
    p_df = compute_price_volume_panel(hist_panel.bars_df)
    if "daily_metrics" in hist_panel.aux_tables:
        p_df = attach_daily_metrics_and_turnover_20d(
            p_df, hist_panel.aux_tables["daily_metrics"], hist_panel.all_loaded_days
        )
    if "stock_st" in hist_panel.aux_tables:
        p_df = join_pit_stock_st(p_df, hist_panel.aux_tables["stock_st"])
    if "sw_industry" in hist_panel.aux_tables:
        p_df = join_pit_sw_industry(p_df, hist_panel.aux_tables["sw_industry"])
    if "financial_events" in hist_panel.aux_tables:
        p_df = join_pit_financial_events(p_df, hist_panel.aux_tables["financial_events"])
    return p_df


def run_buffered_panel_backtest(
    settings: Settings | None = None,
    *,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    panel: HistoryPanel | None = None,
    enriched_panel_df: Any | None = None,
    signals_df: Any | None = None,
    exec_day_caps: dict[str, int] | None = None,
    signal_builder: Callable[[Any, Sequence[str], dict[str, Any]], tuple[Any, dict[str, int]]] | None = None,
    params: dict[str, Any] | None = None,
    execution_price_mode: str = "close",
    initial_cash_cents: int | None = None,
    fees: FeeConfig | None = None,
    backend: str = "auto",
    rebalance_every_n_days: int = 20,
    signal_dates: Sequence[str] | None = None,
    strategy_id: str = "buffered_panel",
    symbols: Iterable[str] | None = None,
    extra_exit_predicate_factory: Callable[[Any, dict[str, int], dict[str, int]], Callable[[int, int, int, int], str | None]] | None = None,
    save: bool = False,
    allow_last_good_names: bool = True,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
    benchmarks: Sequence[tuple[str, str]] = DEFAULT_COMPARISON_BENCHMARKS,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> BacktestResult:
    """多年高速研究用 Polars 面板 + 整数分 Top-N 缓冲区调仓回测引擎（0 分口径对齐 strategy_reuse 与 ledger）。"""
    import polars as pl

    t_total = time_mod.monotonic()
    if panel is None and settings is None:
        raise ValueError("未传入 panel 时必须提供 settings")
    if execution_price_mode not in ("open", "close"):
        raise ValueError(f"execution_price_mode 必须为 'open' 或 'close': {execution_price_mode!r}")
    if backend not in ("auto", "rust", "python"):
        raise ValueError(f"backend 必须为 'auto' / 'rust' / 'python': {backend!r}")

    carry_pending = bool(carry_pending_sells)
    eff_params = {**DEFAULT_BUFFERED_PANEL_PARAMS, **(params or {})}
    cap_pct = validate_participation_pct(
        max_daily_amount_participation_pct
        if max_daily_amount_participation_pct is not None
        else eff_params.get("max_daily_amount_participation_pct")
    )
    if cap_pct is not None:
        eff_params["max_daily_amount_participation_pct"] = cap_pct
    restatement_cd = _resolve_restatement_cooldown_days(financial_restatement_cooldown_days, eff_params)
    cash_cents, fee_cfg = _resolve_cash_and_fees(settings, initial_cash_cents, fees)

    _check_cancelled(cancel_check, phase="load_panel")
    _emit_progress(
        progress_callback,
        phase="load_panel",
        message="加载历史行情与辅助面板",
        started_at=t_total,
    )
    t0 = time_mod.monotonic()
    if panel is not None:
        hist_panel = panel
    else:
        assert settings is not None
        load_aux_list = ["daily_metrics", "financial_ttm"]
        if eff_params.get("benchmark_index"):
            load_aux_list.append("board_index_bars")
        hist_panel = load_history_panel(
            settings,
            start_date=start_date,
            end_date=end_date,
            warmup_calendar_days=180,
            symbols=symbols,
            load_aux=load_aux_list,
            allow_last_good_names=allow_last_good_names,
        )
    t_load = round(time_mod.monotonic() - t0, 4)

    trading_days = list(hist_panel.trading_days)
    if start_date is not None:
        s_iso = parse_iso_date(start_date, "start_date").isoformat()
        trading_days = [d for d in trading_days if d >= s_iso]
    if end_date is not None:
        e_iso = parse_iso_date(end_date, "end_date").isoformat()
        trading_days = [d for d in trading_days if d <= e_iso]
    total_days = len(trading_days)

    _check_cancelled(cancel_check, phase="polars_signals")
    _emit_progress(
        progress_callback,
        phase="polars_signals",
        message="计算 Polars 缓冲区向量信号",
        total_days=total_days,
        started_at=t_total,
    )
    t_sig_start = time_mod.monotonic()
    factor_panel = enriched_panel_df
    sig_df_used = signals_df
    day_caps_used = dict(exec_day_caps) if exec_day_caps is not None else {}

    cooldowns_df = _compute_restatement_cooldowns(hist_panel, restatement_cd) if restatement_cd > 0 else None

    if sig_df_used is None:
        step_buf = max(1, int(rebalance_every_n_days))
        td_pos_buf = {d: i for i, d in enumerate(trading_days)}
        if signal_dates is not None:
            resolved_sig_dates = [
                trading_days[td_pos_buf[str(sd)]]
                for sd in signal_dates
                if str(sd) in td_pos_buf and td_pos_buf[str(sd)] < len(trading_days) - 1
            ]
        else:
            resolved_sig_dates = [
                trading_days[idx]
                for idx in range(0, len(trading_days) - 1, step_buf)
            ]

        if factor_panel is None:
            if signal_builder is None and extra_exit_predicate_factory is None:
                factor_panel = _polars_kernel.build_buffered_signal_panel(
                    hist_panel, resolved_sig_dates, params=eff_params
                )
            else:
                factor_panel = build_enriched_factor_panel(hist_panel)

        if signal_builder is not None:
            sig_df_used, day_caps_used = signal_builder(factor_panel, trading_days, eff_params)
            if cooldowns_df is not None and sig_df_used is not None and sig_df_used.height > 0:
                d_col = "signal_date" if "signal_date" in sig_df_used.columns else "exec_date"
                sig_df_used = _exclude_restatement_cooldown_rows(sig_df_used, cooldowns_df, date_col=d_col)
        else:
            sig_df_used, day_caps_used = _polars_kernel.build_buffered_panel_signals(
                factor_panel,
                trading_days,
                params=eff_params,
                rebalance_every_n_days=rebalance_every_n_days,
                signal_dates=signal_dates,
                benchmark_df=hist_panel.aux_tables.get("board_index_bars"),
                restatement_cooldowns_df=cooldowns_df,
            )

        if enriched_panel_df is None and extra_exit_predicate_factory is None:
            factor_panel = None
    elif cooldowns_df is not None and sig_df_used.height > 0:
        d_col = "signal_date" if "signal_date" in sig_df_used.columns else "exec_date"
        sig_df_used = _exclude_restatement_cooldown_rows(sig_df_used, cooldowns_df, date_col=d_col)

    active_syms = (
        {str(s) for s in sig_df_used["symbol"].unique().to_list()}
        if (sig_df_used is not None and sig_df_used.height > 0)
        else set()
    )
    t_sig = round(time_mod.monotonic() - t_sig_start, 4)

    migration_rules = _resolve_symbol_migrations(
        hist_panel,
        trading_days[0] if trading_days else "",
        trading_days[-1] if trading_days else "",
        settings=settings,
    )
    active_syms = _expand_active_symbols_for_migrations(active_syms, migration_rules, trading_days) or set()

    _check_cancelled(cancel_check, phase="csr_pack")
    _emit_progress(
        progress_callback,
        phase="csr_pack",
        message="打包 CSR 行情与缓冲区信号",
        total_days=total_days,
        started_at=t_total,
    )
    t_csr_start = time_mod.monotonic()
    market_data, corp_specs, day_to_idx, sym_to_idx = build_kernel_market_data(
        hist_panel,
        execution_price_mode=execution_price_mode,
        active_symbols=active_syms,
        calendar_days=trading_days,
    )
    mig_specs = _pack_kernel_symbol_migrations(migration_rules, day_to_idx, sym_to_idx)

    # 提取活跃标的在执行日的精确 prev_close（含除权校准），确保 T+1 涨跌幅复核与 strategy_reuse 完全一致
    prev_close_map: dict[tuple[int, int], float] = {}
    if active_syms and trading_days and hist_panel.bars_df is not None and hist_panel.bars_df.height > 0:
        pc_sub = hist_panel.bars_df.filter(
            (pl.col("trade_date") >= trading_days[0])
            & (pl.col("trade_date") <= trading_days[-1])
            & pl.col("symbol").is_in(list(active_syms))
            & pl.col("prev_close").is_not_null()
            & (pl.col("prev_close") > 0)
        ).select(["trade_date", "symbol", "prev_close"])
        for td_s, sym_s, pc_v in pc_sub.iter_rows():
            d_i = day_to_idx.get(str(td_s))
            s_i = sym_to_idx.get(str(sym_s))
            if d_i is not None and s_i is not None:
                prev_close_map[(d_i, s_i)] = float(pc_v)

    buf_signals: list[BufferedSignalItem] = []
    if sig_df_used is not None and sig_df_used.height > 0:
        for row in sig_df_used.iter_rows(named=True):
            d_i = day_to_idx.get(str(row["exec_date"]))
            s_i = sym_to_idx.get(str(row["symbol"]))
            if d_i is None or s_i is None:
                continue
            buf_signals.append(
                BufferedSignalItem(
                    day_idx=d_i,
                    sym_idx=s_i,
                    rank=int(row["rank"]),
                    industry=str(row["industry"]) if row.get("industry") else None,
                    target_weight_pct=float(row["target_weight_pct"]),
                    ref_close=float(row["ref_close"]) if row.get("ref_close") is not None else None,
                    max_price=float(row["max_price"]) if row.get("max_price") is not None else None,
                )
            )

    rebal_caps_by_idx: dict[int, int] = {}
    for ed_iso, cap_v in day_caps_used.items():
        d_i = day_to_idx.get(ed_iso)
        if d_i is not None:
            rebal_caps_by_idx[d_i] = int(cap_v)

    extra_exit_fn = (
        extra_exit_predicate_factory(factor_panel, day_to_idx, sym_to_idx)
        if extra_exit_predicate_factory is not None
        else None
    )
    t_csr = round(time_mod.monotonic() - t_csr_start, 4)

    min_cg = eff_params.get("min_confirm_gain_pct")
    max_cg = eff_params.get("max_confirm_gain_pct")
    # 默认 [-100, +100] 仅做涨跌停与不买停牌拦截；显式设置合理范围则启用复核区间
    use_min_cg = float(min_cg) if (min_cg is not None and float(min_cg) > -99.0) else None
    use_max_cg = float(max_cg) if (max_cg is not None and float(max_cg) < 99.0) else None

    _check_cancelled(cancel_check, phase="kernel_exec")
    _emit_progress(
        progress_callback,
        phase="kernel_exec",
        message="执行缓冲区整数分撮合核",
        total_days=total_days,
        started_at=t_total,
    )
    run_out = _polars_kernel.run_buffered_rebalance_kernel(
        market_data,
        buf_signals,
        rebal_caps_by_idx,
        buffer_size=int(eff_params.get("buffer_size", 30)),
        max_per_industry=int(eff_params.get("max_per_industry", 3)),
        min_confirm_gain_pct=use_min_cg,
        max_confirm_gain_pct=use_max_cg,
        stop_loss_pct=eff_params.get("stop_loss_pct"),
        trailing_activate_pct=eff_params.get("trailing_activate_pct"),
        trailing_drawdown_pct=eff_params.get("trailing_drawdown_pct"),
        prev_close_by_day_sym=prev_close_map,
        extra_exit_predicate=extra_exit_fn,
        initial_cash_cents=cash_cents,
        fees=fee_cfg,
        corp_actions=corp_specs,
        carry_pending_sells=carry_pending,
        symbol_migrations=mig_specs,
        backend=backend,
        max_daily_amount_participation_pct=cap_pct,
    )

    metrics = compute_backtest_metrics(
        cash_cents,
        run_out.nav_points,
        run_out.trades,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    eff_start_b = trading_days[0] if trading_days else (str(start_date or ""))
    eff_end_b = trading_days[-1] if trading_days else (str(end_date or ""))
    bench_bars_map_b = _extract_benchmark_bars_map(settings, hist_panel, eff_start_b, eff_end_b, benchmarks)
    bench_comparisons_b = compute_benchmark_comparisons(
        trading_days,
        metrics,
        bench_bars_map_b,
        benchmarks=benchmarks,
        nav_series=run_out.nav_points,
        initial_cash_cents=cash_cents,
    )
    warnings = _dedup_texts(list(hist_panel.coverage.coverage_warnings) + [DAILY_APPROX_EXECUTION_WARNING])
    disclaimers = _dedup_texts(list(hist_panel.coverage.disclaimers) + [DAILY_APPROX_EXECUTION_WARNING])

    result = BacktestResult(
        backtest_id=make_backtest_id(strategy_id, "panel_buffered"),
        mode="panel_vectorized",
        backend=run_out.backend,
        strategy_id=strategy_id,
        strategy_version=None,
        start_date=eff_start_b,
        end_date=eff_end_b,
        execution_price_mode=execution_price_mode,
        generated_at=now_shanghai(),
        initial_cash_cents=cash_cents,
        fees=fee_cfg.to_dict(),
        params=eff_params,
        universe_count=hist_panel.coverage.active_symbols_in_window,
        has_delisted_stocks=hist_panel.coverage.has_delisted_stocks,
        delisted_symbol_count=hist_panel.coverage.delisted_symbol_count,
        metrics=metrics,
        benchmarks=bench_comparisons_b,
        nav_series=run_out.nav_points,
        trades=run_out.trades,
        corporate_actions=[],
        gaps=_dedup_gaps(hist_panel.coverage.gaps),
        coverage_warnings=warnings,
        disclaimers=disclaimers,
        timing_sec={
            "load_panel": t_load,
            "polars_signals": t_sig,
            "csr_pack": t_csr,
            "kernel_exec": run_out.elapsed_sec,
            "total": round(time_mod.monotonic() - t_total, 4),
        },
    )
    if save:
        if settings is None:
            raise ValueError("save=True 需要提供 settings")
        save_backtest_result(settings, result)
    _emit_progress(
        progress_callback,
        phase="done",
        message="缓冲区面板回测完成",
        day_index=total_days,
        total_days=total_days,
        current_date=eff_end_b or None,
        started_at=t_total,
        eta_sec=0.0,
    )
    return result


def _resolve_strategy_module(spec: StrategySpec) -> Any | None:
    """获取策略对应的已加载 Python 模块（用于探测可选向量化构建钩子）。"""
    for hook in (spec.screen_post_close, spec.confirm_before_trade, spec.check_exit):
        if hook is None:
            continue
        mod_name = getattr(hook, "__module__", None)
        if not mod_name or mod_name not in sys.modules:
            continue
        mod = sys.modules[mod_name]
        if spec.source_path is not None:
            mod_file = getattr(mod, "__file__", None)
            if mod_file:
                try:
                    if Path(mod_file).resolve() == spec.source_path.resolve():
                        return mod
                except OSError:
                    pass
        else:
            meta = getattr(mod, "META", None)
            if isinstance(meta, dict) and meta.get("id") == spec.id:
                return mod

    if spec.source_path is not None and spec.source_path.is_file():
        mod_name = f"_quant_vec_strategy_{spec.visibility}_{spec.id}"
        mod_spec = importlib.util.spec_from_file_location(mod_name, spec.source_path)
        if mod_spec is not None and mod_spec.loader is not None:
            prev_bytecode = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                module = importlib.util.module_from_spec(mod_spec)
                sys.modules[mod_name] = module
                mod_spec.loader.exec_module(module)
                return module
            except Exception:
                sys.modules.pop(mod_name, None)
            finally:
                sys.dont_write_bytecode = prev_bytecode
    return None


def _get_vectorized_hooks(spec: StrategySpec) -> tuple[Callable[..., Any] | None, Callable[..., Any] | None]:
    """返回策略模块上可选定义的 `(run_vectorized_backtest, build_vectorized_signals)`。"""
    mod = _resolve_strategy_module(spec)
    if mod is None:
        return None, None
    runner = getattr(mod, "run_vectorized_backtest", None)
    builder = getattr(mod, "build_vectorized_signals", None)
    return (runner if callable(runner) else None), (builder if callable(builder) else None)


def list_vectorized_strategies(
    settings: Settings | None = None,
    *,
    strategy_registry: StrategyRegistry | None = None,
) -> list[str]:
    """列举当前支持 panel 向量化高速回测的全部策略 ID（含内置与自定义公开/私仓策略）。"""
    supported: list[str] = list(BUILTIN_VECTORIZED_STRATEGY_IDS)
    s_reg = strategy_registry
    if s_reg is None:
        prev_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            s_reg = discover_strategies(settings)
        except Exception:
            s_reg = None
        finally:
            sys.dont_write_bytecode = prev_bytecode
    if s_reg is not None:
        for spec in s_reg.list_strategies():
            runner, builder = _get_vectorized_hooks(spec)
            if (runner is not None or builder is not None) and spec.id not in supported:
                supported.append(spec.id)
    return supported


def _invoke_with_accepted_kwargs(
    fn: Callable[..., Any],
    pos_args: tuple[Any, ...],
    candidate_kwargs: dict[str, Any],
) -> Any:
    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*pos_args, **candidate_kwargs)
    accepted = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    return fn(*pos_args, **accepted)


def run_fast_strategy_backtest(
    settings: Settings | None = None,
    *,
    strategy_id: str | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    panel: HistoryPanel | None = None,
    param_overrides: dict[str, Any] | None = None,
    execution_price_mode: str | None = None,
    initial_cash_cents: int | None = None,
    fees: FeeConfig | None = None,
    backend: str = "auto",
    rebalance_every_n_days: int | None = None,
    symbols: Iterable[str] | None = None,
    save: bool = False,
    allow_last_good_names: bool = True,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
    benchmarks: Sequence[tuple[str, str]] = DEFAULT_COMPARISON_BENCHMARKS,
    strategy_registry: StrategyRegistry | None = None,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> BacktestResult:
    """统一向量化高速回测调度器：按 strategy_id 路由至内置或自定义向量化/Rust 快路径。"""
    sid = (strategy_id or "panel_momentum_liquid").strip() or "panel_momentum_liquid"
    carry_pending = bool(carry_pending_sells)
    cap_pct = validate_participation_pct(max_daily_amount_participation_pct)
    if financial_restatement_cooldown_days is not None:
        _validate_restatement_cooldown_days(financial_restatement_cooldown_days)

    s_reg = strategy_registry
    if s_reg is None:
        prev_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            s_reg = discover_strategies(settings)
        except Exception:
            s_reg = None
        finally:
            sys.dont_write_bytecode = prev_bytecode

    spec = s_reg.get(sid) if s_reg is not None else None
    restatement_cd = _resolve_restatement_cooldown_days(
        financial_restatement_cooldown_days,
        ({**spec.params, **(param_overrides or {})} if spec is not None else param_overrides),
    )
    if spec is not None:
        custom_runner, custom_builder = _get_vectorized_hooks(spec)
        if custom_runner is not None:
            eff_params = {**spec.params, **(param_overrides or {})}
            eff_exec = execution_price_mode or _infer_exec_mode_for_strategy(spec)
            eff_rebal = (
                rebalance_every_n_days
                if rebalance_every_n_days is not None
                else (20 if spec.rebalance_mode == "buffered_top_n" else 5)
            )
            res = _invoke_with_accepted_kwargs(
                custom_runner,
                (),
                {
                    "settings": settings,
                    "strategy_id": spec.id,
                    "strategy_version": spec.version,
                    "start_date": start_date,
                    "end_date": end_date,
                    "panel": panel,
                    "params": eff_params,
                    "param_overrides": param_overrides,
                    "execution_price_mode": eff_exec,
                    "initial_cash_cents": initial_cash_cents,
                    "fees": fees,
                    "backend": backend,
                    "rebalance_every_n_days": eff_rebal,
                    "symbols": symbols,
                    "save": save,
                    "allow_last_good_names": allow_last_good_names,
                    "risk_free_rate_annual": risk_free_rate_annual,
                    "benchmarks": benchmarks,
                    "carry_pending_sells": carry_pending,
                    "financial_restatement_cooldown_days": restatement_cd,
                    "max_daily_amount_participation_pct": cap_pct,
                    "progress_callback": progress_callback,
                    "cancel_check": cancel_check,
                },
            )
            if not isinstance(res, BacktestResult):
                raise TypeError(
                    f"策略 {spec.id} 的 run_vectorized_backtest 必须返回 BacktestResult，收到 {type(res).__name__}"
                )
            return res

        if custom_builder is not None:
            t_outer_start = time_mod.monotonic()
            if panel is None and settings is None:
                raise ValueError("未传入 panel 时必须提供 settings")
            eff_params = {**spec.params, **(param_overrides or {})}
            eff_exec = execution_price_mode or _infer_exec_mode_for_strategy(spec)
            eff_rebal = (
                rebalance_every_n_days
                if rebalance_every_n_days is not None
                else (20 if spec.rebalance_mode == "buffered_top_n" else 5)
            )

            _check_cancelled(cancel_check, phase="load_panel")
            _emit_progress(
                progress_callback,
                phase="load_panel",
                message="加载历史行情与辅助面板",
                started_at=t_outer_start,
            )
            t_load_s = time_mod.monotonic()
            if panel is not None:
                hist_panel = panel
            else:
                assert settings is not None
                req_aux = [
                    ds
                    for ds in spec.datasets
                    if ds
                    not in (
                        "stock_list",
                        "daily_bars",
                        "realtime_quote",
                        "auction_snapshot",
                        "market_snapshot",
                        "board_index_snapshot",
                        "trade_calendar",
                    )
                ]
                if restatement_cd > 0 and "financial_events" not in req_aux and "financial_ttm" not in req_aux:
                    req_aux.append("financial_events")
                hist_panel = load_history_panel(
                    settings,
                    start_date=start_date,
                    end_date=end_date,
                    warmup_calendar_days=180,
                    symbols=symbols,
                    load_aux=req_aux,
                    allow_last_good_names=allow_last_good_names,
                )
            t_load = round(time_mod.monotonic() - t_load_s, 4)

            trading_days = list(hist_panel.trading_days)
            if start_date is not None:
                s_iso = parse_iso_date(start_date, "start_date").isoformat()
                trading_days = [d for d in trading_days if d >= s_iso]
            if end_date is not None:
                e_iso = parse_iso_date(end_date, "end_date").isoformat()
                trading_days = [d for d in trading_days if d <= e_iso]
            total_days = len(trading_days)

            _check_cancelled(cancel_check, phase="polars_signals")
            _emit_progress(
                progress_callback,
                phase="polars_signals",
                message=f"构建策略 {spec.id} 向量化信号",
                total_days=total_days,
                started_at=t_outer_start,
            )
            t_sig_s = time_mod.monotonic()
            enriched_df = build_enriched_factor_panel(hist_panel)
            built = _invoke_with_accepted_kwargs(
                custom_builder,
                (enriched_df, trading_days, eff_params),
                {
                    "rebalance_every_n_days": eff_rebal,
                    "hist_panel": hist_panel,
                    "benchmark_df": hist_panel.aux_tables.get("board_index_bars"),
                    "financial_restatement_cooldown_days": restatement_cd,
                },
            )
            t_sig = round(time_mod.monotonic() - t_sig_s, 4)

            def _inner_progress(evt: dict[str, Any]) -> None:
                if progress_callback is None:
                    return
                if evt.get("phase") in ("load_panel", "polars_signals", "done"):
                    return
                progress_callback(evt)

            if isinstance(built, tuple) and len(built) == 2 and isinstance(built[1], dict):
                sig_df_built, caps_built = built
                inner_res = run_buffered_panel_backtest(
                    settings,
                    start_date=start_date,
                    end_date=end_date,
                    panel=hist_panel,
                    enriched_panel_df=enriched_df,
                    signals_df=sig_df_built,
                    exec_day_caps=caps_built,
                    params=eff_params,
                    execution_price_mode=eff_exec,
                    initial_cash_cents=initial_cash_cents,
                    fees=fees,
                    backend=backend,
                    rebalance_every_n_days=eff_rebal,
                    strategy_id=spec.id,
                    symbols=symbols,
                    save=False,
                    allow_last_good_names=allow_last_good_names,
                    risk_free_rate_annual=risk_free_rate_annual,
                    benchmarks=benchmarks,
                    carry_pending_sells=carry_pending,
                    financial_restatement_cooldown_days=restatement_cd,
                    max_daily_amount_participation_pct=cap_pct,
                    progress_callback=_inner_progress if progress_callback is not None else None,
                    cancel_check=cancel_check,
                )
            else:
                eff_rules = _build_rebalance_rules(
                    None,
                    eff_params,
                    carry_pending_sells=carry_pending,
                    max_daily_amount_participation_pct=cap_pct,
                )
                inner_res = run_panel_backtest(
                    settings,
                    start_date=start_date,
                    end_date=end_date,
                    panel=hist_panel,
                    signals_df=built,
                    signal_params=eff_params,
                    rules=eff_rules,
                    execution_price_mode=eff_exec,
                    initial_cash_cents=initial_cash_cents,
                    fees=fees,
                    backend=backend,
                    rebalance_every_n_days=eff_rebal,
                    strategy_id=spec.id,
                    symbols=symbols,
                    save=False,
                    allow_last_good_names=allow_last_good_names,
                    risk_free_rate_annual=risk_free_rate_annual,
                    benchmarks=benchmarks,
                    carry_pending_sells=carry_pending,
                    financial_restatement_cooldown_days=restatement_cd,
                    max_daily_amount_participation_pct=cap_pct,
                    progress_callback=_inner_progress if progress_callback is not None else None,
                    cancel_check=cancel_check,
                )

            merged_timing = dict(inner_res.timing_sec)
            merged_timing["load_panel"] = t_load
            merged_timing["polars_signals"] = t_sig
            merged_timing["total"] = round(time_mod.monotonic() - t_outer_start, 4)
            final_res = replace(
                inner_res,
                strategy_version=spec.version,
                strategy_name=spec.name,
                strategy_category=spec.category,
                family_id=spec.family_id,
                family_name=spec.family_name,
                family_desc=spec.family_desc,
                variant_label=spec.variant_label,
                is_extension=spec.is_extension,
                variant_order=spec.variant_order,
                timing_sec=merged_timing,
            )
            if save:
                if settings is None:
                    raise ValueError("save=True 需要提供 settings")
                save_backtest_result(settings, final_res)
            _emit_progress(
                progress_callback,
                phase="done",
                message="策略面板回测完成",
                day_index=total_days,
                total_days=total_days,
                current_date=final_res.end_date or None,
                started_at=t_outer_start,
                eta_sec=0.0,
            )
            return final_res

    if sid in BUILTIN_MOMENTUM_PANEL_IDS:
        eff_exec = execution_price_mode or "open"
        eff_rebal = 5 if rebalance_every_n_days is None else int(rebalance_every_n_days)
        res = run_panel_backtest(
            settings,
            start_date=start_date,
            end_date=end_date,
            panel=panel,
            signal_params=param_overrides,
            execution_price_mode=eff_exec,
            initial_cash_cents=initial_cash_cents,
            fees=fees,
            backend=backend,
            rebalance_every_n_days=eff_rebal,
            strategy_id=sid,
            symbols=symbols,
            save=save,
            allow_last_good_names=allow_last_good_names,
            risk_free_rate_annual=risk_free_rate_annual,
            benchmarks=benchmarks,
            carry_pending_sells=carry_pending,
            financial_restatement_cooldown_days=restatement_cd,
            max_daily_amount_participation_pct=cap_pct,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        return res

    if sid in BUILTIN_BUFFERED_PANEL_IDS:
        eff_exec = execution_price_mode or "close"
        eff_rebal = 20 if rebalance_every_n_days is None else int(rebalance_every_n_days)
        res = run_buffered_panel_backtest(
            settings,
            start_date=start_date,
            end_date=end_date,
            panel=panel,
            params=param_overrides,
            execution_price_mode=eff_exec,
            initial_cash_cents=initial_cash_cents,
            fees=fees,
            backend=backend,
            rebalance_every_n_days=eff_rebal,
            strategy_id=sid,
            symbols=symbols,
            save=save,
            allow_last_good_names=allow_last_good_names,
            risk_free_rate_annual=risk_free_rate_annual,
            benchmarks=benchmarks,
            carry_pending_sells=carry_pending,
            financial_restatement_cooldown_days=restatement_cd,
            max_daily_amount_participation_pct=cap_pct,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        return res

    supported = list_vectorized_strategies(settings, strategy_registry=s_reg)
    raise ValueError(
        f"策略 {sid!r} 未定义向量化信号构建器（build_vectorized_signals / run_vectorized_backtest），"
        f"不支持 panel 高速模式。当前支持 panel 模式的策略：{', '.join(supported)}；"
        f"如需回测该策略，请改用 mode='strategy'（或 CLI: backtest strategy {sid}）。"
    )


def _is_valid_symbol_str(raw: str) -> bool:
    try:
        normalize_symbol(raw)
        return True
    except ValueError:
        return False


def reconcile_orders_with_ledger(
    market: KernelMarketData,
    orders: Sequence[KernelOrderSpec],
    *,
    initial_cash_cents: int,
    fees: FeeConfig,
    corp_actions: Sequence[KernelCorpActionSpec] = (),
    kernel_output: KernelRunOutput | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """将撮合核（Rust 或 Python）的逐笔订单与逐日净值直接与 `ledger/account.py` 逐分对账。

    验证目标：逐日 `cash_cents`、`market_value_cents`、`equity_cents`、`realized_pnl_cents`
    及逐笔成交的 `gross_cents`、`slippage_cents`、`commission_cents`、`stamp_tax_cents`、
    `net_cash_delta_cents`、`realized_pnl_delta_cents` 全程 0 分误差。
    """
    k_out = (
        kernel_output
        if kernel_output is not None
        else run_orders_kernel(
            market,
            orders,
            initial_cash_cents=initial_cash_cents,
            fees=fees,
            corp_actions=corp_actions,
            backend=backend,
        )
    )

    state = AccountState(
        account_id="reconcile_ledger_ref",
        strategy_id="reconcile",
        strategy_version="1.0.0",
        initial_cash_cents=initial_cash_cents,
        cash_cents=initial_cash_cents,
        realized_pnl_cents=0,
        fees=fees,
        last_trading_day=None,
        positions={},
        order_seq=0,
    )

    ca_by_day: dict[int, list[KernelCorpActionSpec]] = {}
    for ca in corp_actions:
        ca_by_day.setdefault(ca.day_idx, []).append(ca)

    orders_by_day: dict[int, list[tuple[int, KernelOrderSpec]]] = {}
    for idx, ord_spec in enumerate(orders):
        orders_by_day.setdefault(ord_spec.day_idx, []).append((idx, ord_spec))

    ref_trades: dict[int, dict[str, Any]] = {}
    ref_navs: list[dict[str, Any]] = []
    sym_to_idx = {s: i for i, s in enumerate(market.symbols)}

    for d in range(market.n_days):
        day_iso = market.dates[d]
        is_trading = market.day_is_trading[d] != 0
        if is_trading:
            state = rollover_day(state, day_iso)
            for ca in ca_by_day.get(d, []):
                if 0 <= ca.sym_idx < market.n_symbols:
                    sym = market.symbols[ca.sym_idx]
                    ev = CorporateActionEvent(
                        symbol=sym,
                        ex_date=day_iso,
                        dividend_per_share=ca.dividend_per_share,
                        per_share_bonus=ca.per_share_bonus,
                        allotment_ratio=ca.allotment_ratio,
                        allotment_price=ca.allotment_price,
                    )
                    state, _, _ = apply_corporate_action(state, ev, prev_close=ca.prev_close)

        for ord_i, ord_spec in orders_by_day.get(d, []):
            if not is_trading or ord_spec.sym_idx < 0 or ord_spec.sym_idx >= market.n_symbols:
                ref_trades[ord_i] = {
                    "filled_shares": 0,
                    "gross_cents": 0,
                    "slippage_cents": 0,
                    "commission_cents": 0,
                    "stamp_tax_cents": 0,
                    "net_cash_delta_cents": 0,
                    "realized_pnl_delta_cents": 0,
                    "rejected": True,
                }
                continue
            sym = market.symbols[ord_spec.sym_idx]
            b_idx = market.get_bar_idx(d, ord_spec.sym_idx)
            if b_idx < 0 or market.bar_suspended[b_idx] != 0 or market.bar_exec_price_micro[b_idx] <= 0:
                mq = MarketQuote(price=None, suspended=True)
            else:
                px = market.bar_exec_price_micro[b_idx] / PRICE_SCALE
                lu = market.bar_limit_up_micro[b_idx] / PRICE_SCALE if market.bar_limit_up_micro[b_idx] > 0 else None
                ld = market.bar_limit_down_micro[b_idx] / PRICE_SCALE if market.bar_limit_down_micro[b_idx] > 0 else None
                mq = MarketQuote(price=px, limit_up=lu, limit_down=ld, suspended=False)

            req = OrderRequest(
                symbol=sym,
                side=ord_spec.side,
                shares=ord_spec.shares,
                trading_day=day_iso,
                max_price=ord_spec.max_price,
                reason=ord_spec.note,
            )
            state, ev = apply_order(state, req, mq)
            ref_trades[ord_i] = {
                "filled_shares": ev.filled_shares,
                "gross_cents": ev.gross_cents,
                "slippage_cents": ev.slippage_cents,
                "commission_cents": ev.commission_cents,
                "stamp_tax_cents": ev.stamp_tax_cents,
                "net_cash_delta_cents": ev.net_cash_delta_cents,
                "realized_pnl_delta_cents": ev.realized_pnl_delta_cents,
                "rejected": ev.event_type == "order_rejected",
            }

        eod_prices: dict[str, float | None] = {}
        for held_sym in state.positions:
            s_i = sym_to_idx[held_sym]
            b_idx = market.get_bar_idx(d, s_i)
            if b_idx >= 0 and market.bar_suspended[b_idx] == 0 and market.bar_close_price_micro[b_idx] > 0:
                eod_prices[held_sym] = market.bar_close_price_micro[b_idx] / PRICE_SCALE
            else:
                eod_prices[held_sym] = None
        snap = compute_snapshot(state, day_iso, eod_prices)
        ref_navs.append(
            {
                "trading_day": day_iso,
                "cash_cents": snap.cash_cents,
                "market_value_cents": snap.market_value_cents,
                "equity_cents": snap.equity_cents,
                "realized_pnl_cents": snap.realized_pnl_cents,
            }
        )

    mismatches: list[str] = []
    max_nav_diff = 0
    max_cash_diff = 0
    max_trade_diff = 0

    for d, (k_nav, r_nav) in enumerate(zip(k_out.nav_points, ref_navs)):
        c_diff = abs(k_nav.cash_cents - r_nav["cash_cents"])
        mv_diff = abs(k_nav.market_value_cents - r_nav["market_value_cents"])
        eq_diff = abs(k_nav.equity_cents - r_nav["equity_cents"])
        rp_diff = abs(k_nav.realized_pnl_cents - r_nav["realized_pnl_cents"])
        max_cash_diff = max(max_cash_diff, c_diff)
        max_nav_diff = max(max_nav_diff, eq_diff, mv_diff, rp_diff)
        if c_diff or mv_diff or eq_diff or rp_diff:
            mismatches.append(
                f"day={r_nav['trading_day']} nav mismatch: kernel=({k_nav.cash_cents},{k_nav.market_value_cents},{k_nav.equity_cents},{k_nav.realized_pnl_cents}) "
                f"vs ledger=({r_nav['cash_cents']},{r_nav['market_value_cents']},{r_nav['equity_cents']},{r_nav['realized_pnl_cents']})"
            )

    for ord_i, k_tr in enumerate(k_out.trades):
        r_tr = ref_trades.get(ord_i)
        if r_tr is None:
            # Out-of-range day_idx
            if k_tr.is_filled:
                mismatches.append(f"order={ord_i} expected rejected out-of-range day")
            continue
        if k_tr.is_filled == r_tr["rejected"]:
            mismatches.append(f"order={ord_i} fill/reject mismatch: kernel_filled={k_tr.is_filled} ledger_rejected={r_tr['rejected']}")
        for field_name in (
            "filled_shares",
            "gross_cents",
            "slippage_cents",
            "commission_cents",
            "stamp_tax_cents",
            "net_cash_delta_cents",
            "realized_pnl_delta_cents",
        ):
            diff = abs(getattr(k_tr, field_name) - r_tr[field_name])
            max_trade_diff = max(max_trade_diff, diff)
            if diff != 0:
                mismatches.append(
                    f"order={ord_i} field={field_name}: kernel={getattr(k_tr, field_name)} vs ledger={r_tr[field_name]}"
                )

    return {
        "ok": len(mismatches) == 0,
        "backend": k_out.backend,
        "days_checked": len(ref_navs),
        "orders_checked": len(k_out.trades),
        "max_nav_diff_cents": max_nav_diff,
        "max_cash_diff_cents": max_cash_diff,
        "max_trade_diff_cents": max_trade_diff,
        "mismatches": mismatches,
    }
