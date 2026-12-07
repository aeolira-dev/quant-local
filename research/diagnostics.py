"""Qlib 启发式轻量化因子研究诊断工具：IC 衰减剖面、可解释等权多因子合成与固定风控随机对照。

红线与契约：
- 模块顶层保持纯标准库与轻契约导入，严禁顶层加载 `polars`（所有 `import polars as pl` 均在函数体内惰性导入）；
- 严禁静默填零：`null` / `NaN` / `±Inf` 保持缺失并诚实剔除统计；
- 严禁黑盒拟合小数权重：多因子合成仅允许等权截面排名（`rank_equal`）或等权 Z-Score（`zscore_equal`），
  且未显式指定方向时严格仅由 Train 窗口确定方向，绝不偷看 Valid / Test(OOS)；
- 组合回测与随机对照中 `exclude_st=True` 严格消费 PIT `stock_st`，严禁静态股票名称快照倒滤历史。
"""

from __future__ import annotations

from datetime import date
import math
import random
from typing import Any, Callable, Mapping, Sequence

from backtest.data_feed import HistoryPanel
from backtest.engine import run_panel_backtest
from backtest.polars_kernel import join_pit_sw_industry
from backtest.rust_bridge import RebalanceRules
from core.config import DEFAULT_ACCOUNT_INITIAL_CASH_CENTS
from data.fields import parse_iso_date
from factors.preprocess import (
    preprocess_cross_section,
    sequential_orthogonalize_maps,
    zscore_map,
)
from ledger.account import FeeConfig
from research.evaluator import (
    VALID_FORWARD_ENTRY_MODES,
    _average_ranks,
    compute_existing_factor_correlations,
    compute_split_forward_returns,
    compute_split_metrics,
    filter_pit_st_rows,
    run_oos_factor_backtest,
)
from research.models import (
    CompositeFactorResult,
    IcDecayPoint,
    IcDecayResult,
    OosBacktestSummary,
    RandomBaselineMetricSummary,
    RandomBaselineResult,
    ResearchError,
    SplitMetrics,
    SplitWindow,
    TemporalSplit,
)
from research.splits import validate_temporal_split

VALID_COMBINE_METHODS: tuple[str, ...] = ("rank_equal", "zscore_equal")


def _is_finite_float(value: Any) -> bool:
    return (
        value is not None
        and not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _rank_normalize_map(values: Mapping[str, float | None]) -> dict[str, float]:
    """将单日截面有效值按平均秩映射至 `(0, 1)` 均匀分位（零方差或样本 < 2 返回空字典）。"""
    items = [(str(k), float(v)) for k, v in values.items() if _is_finite_float(v)]
    n = len(items)
    if n < 2:
        return {}
    nums = [v for _, v in items]
    if max(nums) - min(nums) <= 1e-12:
        return {}
    ranks = _average_ranks(nums)
    inv_n = 1.0 / float(n)
    return {sym: (r - 0.5) * inv_n for (sym, _), r in zip(items, ranks)}


def _percentile(sorted_vals: Sequence[float], q: float) -> float | None:
    """线性插值经验分位数（与 Type-7 分位口径一致）。"""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = (float(q) / 100.0) * float(n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


# ---------------------------------------------------------------------------
# 1. 多持有期 IC 衰减剖面（IC Decay Profile）
# ---------------------------------------------------------------------------


def compute_ic_decay(
    factor_df: Any,
    factor_col: str,
    window: SplitWindow,
    *,
    horizons: Sequence[int] = (1, 5, 10, 20),
    entry_mode: str = "next_open",
    direction: int | None = None,
    min_cross_section: int = 10,
) -> IcDecayResult:
    """评估单因子在多前向持有期（默认 H=1/5/10/20 日）下的 IC 衰减剖面。

    每个持有期均严格在 `window` 内部计算前向收益（默认可交易 `next_open` 口径），
    并在 `H > 1` 时自动启用 `lag = H - 1` 的 Newey-West HAC 显著性检验。
    """
    if entry_mode not in VALID_FORWARD_ENTRY_MODES:
        raise ResearchError(
            f"entry_mode 必须为 {VALID_FORWARD_ENTRY_MODES} 之一: {entry_mode!r}"
        )
    if direction is not None and direction not in (-1, 1):
        raise ResearchError(f"direction 必须为 -1、1 或 None: {direction!r}")
    if not horizons:
        raise ResearchError("horizons 不能为空，至少须指定 1 个正整数持有期")
    parsed_horizons: list[int] = []
    for raw_h in horizons:
        if isinstance(raw_h, bool) or not isinstance(raw_h, int) or raw_h < 1:
            raise ResearchError(f"horizons 中的持有期必须为 >= 1 的整数: {raw_h!r}")
        parsed_horizons.append(int(raw_h))
    sorted_horizons = tuple(sorted(set(parsed_horizons)))

    if factor_df is None or factor_col not in factor_df.columns:
        raise ResearchError(f"评估面板缺少因子列: {factor_col!r}")

    locked_dir: int | None = direction if direction in (-1, 1) else None
    points: list[IcDecayPoint] = []
    for h in sorted_horizons:
        labeled = compute_split_forward_returns(
            factor_df, window, h, entry_mode=entry_mode
        )
        metrics, eff_dir = compute_split_metrics(
            labeled,
            window,
            factor_col,
            direction=locked_dir,
            min_cross_section=min_cross_section,
            forward_horizon=h,
        )
        if locked_dir is None and metrics.rank_ic_mean is not None:
            locked_dir = eff_dir
        points.append(
            IcDecayPoint(
                horizon=h,
                entry_mode=entry_mode,
                evaluated_days=metrics.evaluated_days,
                paired_rows=metrics.paired_rows,
                dropped_fwd_return_rows=metrics.dropped_fwd_return_rows,
                coverage_ratio=metrics.coverage_ratio,
                rank_ic_mean=metrics.rank_ic_mean,
                rank_ic_std=metrics.rank_ic_std,
                icir=metrics.icir,
                rank_ic_t_stat=metrics.rank_ic_t_stat,
                rank_ic_t_stat_iid=metrics.rank_ic_t_stat_iid,
                newey_west_lag=metrics.newey_west_lag,
                rank_ic_p_value=metrics.rank_ic_p_value,
                rank_ic_win_rate=metrics.rank_ic_win_rate,
                rank_ic_positive_rate=metrics.rank_ic_positive_rate,
                long_short_spread_pct=metrics.long_short_spread_pct,
                directional_spread_pct=metrics.directional_spread_pct,
                monotonicity=metrics.monotonicity,
                directional_monotonicity=metrics.directional_monotonicity,
            )
        )

    final_dir = locked_dir if locked_dir in (-1, 1) else 1
    valid_pts = [p for p in points if p.rank_ic_mean is not None]
    peak_horizon: int | None = None
    half_life_horizon: int | None = None
    if valid_pts:
        peak_pt = max(valid_pts, key=lambda p: (abs(float(p.rank_ic_mean)), -p.horizon))
        peak_horizon = peak_pt.horizon
        peak_ic = float(peak_pt.rank_ic_mean)
        peak_abs = abs(peak_ic)
        peak_sign = 1.0 if peak_ic >= 0.0 else -1.0
        if peak_abs > 1e-12:
            for pt in valid_pts:
                if pt.horizon > peak_horizon and (float(pt.rank_ic_mean) * peak_sign) <= 0.5 * peak_abs:
                    half_life_horizon = pt.horizon
                    break

    return IcDecayResult(
        factor_col=factor_col,
        split_name=window.name,
        start_date=window.start_date,
        end_date=window.end_date,
        entry_mode=entry_mode,
        direction=final_dir,
        horizons=sorted_horizons,
        points=tuple(points),
        peak_horizon=peak_horizon,
        half_life_horizon=half_life_horizon,
    )


# ---------------------------------------------------------------------------
# 2. 可解释等权多因子合成评估器（Explainable Multi-Factor Composite Evaluator）
# ---------------------------------------------------------------------------


def _attach_preprocessing_aux_columns(
    work_df: Any,
    panel: HistoryPanel,
    *,
    neutralize_industry: bool,
    neutralize_size: bool,
) -> tuple[Any, str | None, str | None, bool]:
    """按需为多因子截面预处理挂载严格 PIT 行业列与市值列（绝不使用静态名称快照）。"""
    import polars as pl

    df = work_df
    ind_col: str | None = None
    size_col: str | None = None
    size_is_log = False

    if neutralize_industry:
        if "sw_industry_code" in df.columns:
            ind_col = "sw_industry_code"
        elif "industry" in df.columns:
            ind_col = "industry"
        else:
            aux_sw = panel.aux_tables.get("sw_industry")
            if aux_sw is None or getattr(aux_sw, "height", 0) == 0:
                raise ResearchError(
                    "neutralize_industry=True 需要面板包含 'sw_industry_code'/'industry' 列"
                    "或 panel.aux_tables['sw_industry'] PIT 行业表"
                )
            df = join_pit_sw_industry(df, aux_sw)
            ind_col = "sw_industry_code"

    if neutralize_size:
        if "log_market_cap" in df.columns:
            size_col = "log_market_cap"
            size_is_log = True
        elif "log_mv" in df.columns:
            size_col = "log_mv"
            size_is_log = True
        elif "total_mv" in df.columns:
            size_col = "total_mv"
            size_is_log = False
        else:
            aux_dm = panel.aux_tables.get("daily_metrics")
            if aux_dm is None or getattr(aux_dm, "height", 0) == 0 or "total_mv" not in aux_dm.columns:
                raise ResearchError(
                    "neutralize_size=True 需要面板包含 'log_market_cap'/'total_mv' 列"
                    "或 panel.aux_tables['daily_metrics'] 市值表"
                )
            dm_mv = (
                aux_dm.select(
                    [
                        pl.col("symbol").cast(pl.String),
                        pl.col("trade_date").cast(pl.String),
                        pl.col("total_mv").cast(pl.Float64),
                    ]
                )
                .unique(subset=["symbol", "trade_date"], keep="last")
            )
            df = df.join(dm_mv, on=["symbol", "trade_date"], how="left")
            size_col = "total_mv"
            size_is_log = False

    return df, ind_col, size_col, size_is_log


def _build_composite_factor_column(
    panel: HistoryPanel,
    factor_df: Any,
    factor_cols: Sequence[str],
    resolved_directions: Mapping[str, int],
    target_dates: Sequence[str],
    *,
    composite_col: str,
    combine_method: str,
    winsorize_mad_n: float | None,
    neutralize_industry: bool,
    neutralize_size: bool,
    orthogonalize: bool,
    orthogonalize_use_rust: bool,
    min_valid_factors: int | None,
) -> tuple[Any, dict[str, dict[str, float]]]:
    """按交易日独立执行截面预处理与等权多因子合成（严禁跨日信息流与静默填零）。"""
    import polars as pl

    cols = list(factor_cols)
    need_preproc = (
        (winsorize_mad_n is not None and float(winsorize_mad_n) > 0.0)
        or neutralize_industry
        or neutralize_size
    )
    eff_min_valid = len(cols) if min_valid_factors is None else int(min_valid_factors)

    sub_df = factor_df.filter(pl.col("trade_date").is_in(list(target_dates)))
    if "suspended" not in sub_df.columns:
        sub_df = sub_df.with_columns(
            (
                pl.col("close").is_null() | (pl.col("close").cast(pl.Float64) <= 0)
            ).alias("suspended")
        )
    active_sub = sub_df.filter(~pl.col("suspended").fill_null(False))
    if active_sub.height == 0:
        out_df = factor_df.with_columns(pl.lit(None, dtype=pl.Float64).alias(composite_col))
        return out_df, {}

    active_sub, ind_col, size_col, size_is_log = _attach_preprocessing_aux_columns(
        active_sub,
        panel,
        neutralize_industry=neutralize_industry,
        neutralize_size=neutralize_size,
    )

    select_cols = ["symbol", "trade_date", *cols]
    if ind_col and ind_col not in select_cols:
        select_cols.append(ind_col)
    if size_col and size_col not in select_cols:
        select_cols.append(size_col)
    slim = active_sub.select(select_cols).sort(["trade_date", "symbol"])

    orth_ret_accum: dict[str, list[float]] = {c: [] for c in cols}
    orth_collinear_cnt: dict[str, int] = {c: 0 for c in cols}
    orth_total_days = 0

    out_syms: list[str] = []
    out_dates: list[str] = []
    out_vals: list[float] = []

    for day_df in slim.partition_by("trade_date", maintain_order=True):
        td = str(day_df["trade_date"][0])
        syms = [str(s) for s in day_df["symbol"].to_list()]
        ind_map: dict[str, str | None] | None = None
        total_mv_map: dict[str, float | None] | None = None
        log_mv_map: dict[str, float | None] | None = None

        if ind_col is not None:
            ind_vals = day_df[ind_col].to_list()
            ind_map = {s: (str(v) if v is not None else None) for s, v in zip(syms, ind_vals)}
        if size_col is not None:
            sz_vals = day_df[size_col].to_list()
            sz_dict = {s: (float(v) if _is_finite_float(v) else None) for s, v in zip(syms, sz_vals)}
            if size_is_log:
                log_mv_map = sz_dict
            else:
                total_mv_map = sz_dict

        proc_maps: dict[str, dict[str, float]] = {}
        for col in cols:
            sign = 1.0 if resolved_directions[col] >= 0 else -1.0
            col_vals = day_df[col].to_list()
            raw_map: dict[str, float | None] = {
                s: (float(v) * sign if _is_finite_float(v) else None)
                for s, v in zip(syms, col_vals)
            }
            if need_preproc:
                proc_maps[col] = preprocess_cross_section(
                    raw_map,
                    industries=ind_map,
                    total_mv=total_mv_map,
                    log_mv=log_mv_map,
                    winsorize_mad_n=winsorize_mad_n,
                    neutralize_industry=neutralize_industry,
                    neutralize_size=neutralize_size,
                )
            else:
                proc_maps[col] = {s: float(v) for s, v in raw_map.items() if v is not None}

        active_cols = list(cols)
        if orthogonalize:
            orth_maps, diags = sequential_orthogonalize_maps(
                [(col, proc_maps[col]) for col in cols],
                use_rust=orthogonalize_use_rust,
            )
            sample_cnt = int(diags[0].get("sample_count", 0)) if diags else 0
            if sample_cnt >= 2:
                orth_total_days += 1
            active_cols = []
            for diag in diags:
                cname = str(diag["name"])
                if sample_cnt >= 2:
                    orth_ret_accum[cname].append(float(diag["variance_retained"]))
                if bool(diag["is_collinear"]):
                    if sample_cnt >= 2:
                        orth_collinear_cnt[cname] += 1
                    proc_maps[cname] = {}
                else:
                    proc_maps[cname] = orth_maps[cname]
                    active_cols.append(cname)

        norm_maps: dict[str, dict[str, float]] = {}
        for col in active_cols:
            if combine_method == "zscore_equal":
                norm_maps[col] = zscore_map(proc_maps[col])
            else:
                norm_maps[col] = _rank_normalize_map(proc_maps[col])

        if not norm_maps:
            continue

        day_min_required = (
            len(active_cols)
            if (orthogonalize and min_valid_factors is None)
            else min(eff_min_valid, len(active_cols)) if orthogonalize else eff_min_valid
        )
        if day_min_required < 1:
            continue

        for sym in syms:
            vals = [norm_maps[col][sym] for col in active_cols if sym in norm_maps[col]]
            if len(vals) >= day_min_required:
                out_syms.append(sym)
                out_dates.append(td)
                out_vals.append(sum(vals) / float(len(vals)))

    if out_vals:
        comp_tbl = pl.DataFrame(
            {
                "symbol": out_syms,
                "trade_date": out_dates,
                composite_col: out_vals,
            },
            schema={"symbol": pl.String, "trade_date": pl.String, composite_col: pl.Float64},
        ).unique(subset=["symbol", "trade_date"], keep="last")
        base_df = factor_df.drop([composite_col]) if composite_col in factor_df.columns else factor_df
        out_df = base_df.join(comp_tbl, on=["symbol", "trade_date"], how="left")
    else:
        base_df = factor_df.drop([composite_col]) if composite_col in factor_df.columns else factor_df
        out_df = base_df.with_columns(pl.lit(None, dtype=pl.Float64).alias(composite_col))

    orth_summary: dict[str, dict[str, float]] = {}
    if orthogonalize and orth_total_days > 0:
        for col in cols:
            rets = orth_ret_accum[col]
            orth_summary[col] = {
                "mean_variance_retained": round(sum(rets) / len(rets), 6) if rets else 0.0,
                "collinear_days_ratio": round(orth_collinear_cnt[col] / orth_total_days, 6),
            }
    return out_df, orth_summary


def evaluate_composite_factors(
    panel: HistoryPanel,
    factor_df: Any,
    factor_cols: Sequence[str],
    split: TemporalSplit,
    *,
    composite_col: str = "composite_factor",
    directions: Mapping[str, int] | None = None,
    combine_method: str = "rank_equal",
    winsorize_mad_n: float | None = None,
    neutralize_industry: bool = False,
    neutralize_size: bool = False,
    orthogonalize: bool = False,
    orthogonalize_use_rust: bool = False,
    min_valid_factors_per_stock: int | None = None,
    forward_entry_mode: str = "next_open",
    min_cross_section: int = 10,
    run_oos_backtest: bool = True,
    portfolio_top_k: int = 10,
    rebalance_every_n_days: int | None = None,
    initial_cash_cents: int = DEFAULT_ACCOUNT_INITIAL_CASH_CENTS,
    fees: FeeConfig | None = None,
    execution_price_mode: str = "open",
    backend: str = "auto",
    exclude_st: bool = True,
) -> CompositeFactorResult:
    """可解释多因子等权合成评估器（仅支持等权排名 / 等权 Z-Score，严禁拟合黑盒权重）。

    防泄漏与风控保证：
    - 若未显式指定某因子的 `directions[col]`，其方向严格仅由 Train 切分 RankIC 符号决定，
      绝不读取 Valid 或 Test(OOS)；
    - 因子两两截面秩相关性矩阵仅在样本内（Train + Valid）计算；
    - 截面去极值、申万行业/市值中性化与顺序正交化复用 `factors/preprocess.py`，逐日独立计算，绝不填零；
    - 汇总单因子 vs 合成因子在 Test(OOS) 上的 RankIC、ICIR 与扣费回测收益增量。
    """
    validate_temporal_split(split, panel.trading_days if panel.trading_days else None)
    if combine_method not in VALID_COMBINE_METHODS:
        raise ResearchError(
            f"combine_method 必须为 {VALID_COMBINE_METHODS} 之一: {combine_method!r}"
        )
    if forward_entry_mode not in VALID_FORWARD_ENTRY_MODES:
        raise ResearchError(
            f"forward_entry_mode 必须为 {VALID_FORWARD_ENTRY_MODES} 之一: {forward_entry_mode!r}"
        )
    if not isinstance(composite_col, str) or not composite_col.strip():
        raise ResearchError(f"composite_col 必须为非空字符串: {composite_col!r}")
    if winsorize_mad_n is not None and (
        isinstance(winsorize_mad_n, bool)
        or not isinstance(winsorize_mad_n, (int, float))
        or not math.isfinite(float(winsorize_mad_n))
        or float(winsorize_mad_n) < 0.0
    ):
        raise ResearchError(f"winsorize_mad_n 必须为非负有限数值或 None: {winsorize_mad_n!r}")

    cols = [str(c).strip() for c in factor_cols if str(c).strip()]
    if len(cols) < 2:
        raise ResearchError("多因子合成评估至少需要 2 个因子列")
    if len(set(cols)) != len(cols):
        raise ResearchError(f"factor_cols 存在重复列名: {cols!r}")
    if composite_col in cols:
        raise ResearchError(f"composite_col ({composite_col!r}) 不能与输入因子列同名")
    if factor_df is None:
        raise ResearchError("factor_df 不能为空")
    missing_cols = [c for c in cols if c not in factor_df.columns]
    if missing_cols:
        raise ResearchError(f"factor_df 缺少因子列: {missing_cols}")

    if min_valid_factors_per_stock is not None:
        if (
            isinstance(min_valid_factors_per_stock, bool)
            or not isinstance(min_valid_factors_per_stock, int)
            or not (1 <= min_valid_factors_per_stock <= len(cols))
        ):
            raise ResearchError(
                f"min_valid_factors_per_stock 必须位于 [1, {len(cols)}] 内: {min_valid_factors_per_stock!r}"
            )

    preset_dirs: dict[str, int] = {}
    if directions is not None:
        for k, v in directions.items():
            if v not in (-1, 1):
                raise ResearchError(f"directions[{k!r}] 必须为 -1 或 1: {v!r}")
            preset_dirs[str(k)] = int(v)

    # 1. 严格在各切分内部独立计算前向收益标签
    tr_labeled = compute_split_forward_returns(
        factor_df, split.train, split.forward_horizon, entry_mode=forward_entry_mode
    )
    va_labeled = compute_split_forward_returns(
        factor_df, split.valid, split.forward_horizon, entry_mode=forward_entry_mode
    )
    te_labeled = compute_split_forward_returns(
        factor_df, split.test, split.forward_horizon, entry_mode=forward_entry_mode
    )

    # 2. 单因子评估与严格仅基于 Train 的方向判定
    resolved_dirs: dict[str, int] = {}
    single_metrics: dict[str, dict[str, SplitMetrics]] = {}
    for col in cols:
        preset = preset_dirs.get(col)
        tr_m, inferred_dir = compute_split_metrics(
            tr_labeled,
            split.train,
            col,
            direction=preset,
            min_cross_section=min_cross_section,
            forward_horizon=split.forward_horizon,
        )
        eff_dir = preset if preset in (-1, 1) else inferred_dir
        resolved_dirs[col] = eff_dir
        va_m, _ = compute_split_metrics(
            va_labeled,
            split.valid,
            col,
            direction=eff_dir,
            min_cross_section=min_cross_section,
            forward_horizon=split.forward_horizon,
        )
        te_m, _ = compute_split_metrics(
            te_labeled,
            split.test,
            col,
            direction=eff_dir,
            min_cross_section=min_cross_section,
            forward_horizon=split.forward_horizon,
        )
        single_metrics[col] = {"train": tr_m, "valid": va_m, "test": te_m}

    # 3. 样本内（Train + Valid）两两截面秩相关性矩阵
    in_sample_days = list(split.train.trading_days) + list(split.valid.trading_days)
    pairwise_corr: dict[str, dict[str, float | None]] = {
        col: {other: (1.0 if other == col else None) for other in cols} for col in cols
    }
    for i, col_a in enumerate(cols):
        others = cols[i + 1 :]
        if not others:
            continue
        _, _, corrs = compute_existing_factor_correlations(
            factor_df,
            col_a,
            factor_df,
            others,
            in_sample_dates=in_sample_days,
            min_cross_section=min_cross_section,
        )
        for col_b in others:
            val = corrs.get(col_b)
            pairwise_corr[col_a][col_b] = val
            pairwise_corr[col_b][col_a] = val

    # 4. 逐日独立截面预处理与等权合成
    all_split_days = (
        list(split.train.trading_days)
        + list(split.valid.trading_days)
        + list(split.test.trading_days)
    )
    comp_df, orth_summary = _build_composite_factor_column(
        panel,
        factor_df,
        cols,
        resolved_dirs,
        all_split_days,
        composite_col=composite_col,
        combine_method=combine_method,
        winsorize_mad_n=winsorize_mad_n,
        neutralize_industry=neutralize_industry,
        neutralize_size=neutralize_size,
        orthogonalize=orthogonalize,
        orthogonalize_use_rust=orthogonalize_use_rust,
        min_valid_factors=min_valid_factors_per_stock,
    )

    # 5. 合成因子 Train / Valid / Test(OOS) 评估（方向固定为 +1，因各分量已按 Train 方向对齐）
    comp_tr_lab = compute_split_forward_returns(
        comp_df, split.train, split.forward_horizon, entry_mode=forward_entry_mode
    )
    comp_va_lab = compute_split_forward_returns(
        comp_df, split.valid, split.forward_horizon, entry_mode=forward_entry_mode
    )
    comp_te_lab = compute_split_forward_returns(
        comp_df, split.test, split.forward_horizon, entry_mode=forward_entry_mode
    )
    comp_train_m, _ = compute_split_metrics(
        comp_tr_lab,
        split.train,
        composite_col,
        direction=1,
        min_cross_section=min_cross_section,
        forward_horizon=split.forward_horizon,
    )
    comp_valid_m, _ = compute_split_metrics(
        comp_va_lab,
        split.valid,
        composite_col,
        direction=1,
        min_cross_section=min_cross_section,
        forward_horizon=split.forward_horizon,
    )
    comp_test_m, _ = compute_split_metrics(
        comp_te_lab,
        split.test,
        composite_col,
        direction=1,
        min_cross_section=min_cross_section,
        forward_horizon=split.forward_horizon,
    )

    # 6. 可选 OOS 扣费组合回测对照（合成因子 vs 各单因子）
    single_oos_bts: dict[str, OosBacktestSummary] = {}
    comp_oos_bt: OosBacktestSummary | None = None
    warnings: list[str] = list(panel.coverage.coverage_warnings)

    if run_oos_backtest:
        reb_step = (
            max(1, int(rebalance_every_n_days))
            if rebalance_every_n_days is not None
            else split.forward_horizon
        )
        comp_oos_bt = run_oos_factor_backtest(
            panel,
            comp_df,
            composite_col,
            split.test,
            direction=1,
            top_k=portfolio_top_k,
            rebalance_every_n_days=reb_step,
            initial_cash_cents=initial_cash_cents,
            fees=fees,
            execution_price_mode=execution_price_mode,
            backend=backend,
            exclude_st=exclude_st,
        )
        for w in comp_oos_bt.coverage_warnings:
            if w and w not in warnings:
                warnings.append(w)

        for col in cols:
            s_bt = run_oos_factor_backtest(
                panel,
                factor_df,
                col,
                split.test,
                direction=resolved_dirs[col],
                top_k=portfolio_top_k,
                rebalance_every_n_days=reb_step,
                initial_cash_cents=initial_cash_cents,
                fees=fees,
                execution_price_mode=execution_price_mode,
                backend=backend,
                exclude_st=exclude_st,
            )
            single_oos_bts[col] = s_bt
            for w in s_bt.coverage_warnings:
                if w and w not in warnings:
                    warnings.append(w)

    # 7. 相对最优单因子的 OOS 增量指标（按 Train 方向对齐口径）
    best_ic_factor: str | None = None
    best_single_ic: float | None = None
    best_single_icir: float | None = None
    for col in cols:
        te_m = single_metrics[col]["test"]
        sgn = float(resolved_dirs[col])
        if te_m.rank_ic_mean is not None:
            dir_ic = round(te_m.rank_ic_mean * sgn, 6)
            if best_single_ic is None or dir_ic > best_single_ic:
                best_single_ic = dir_ic
                best_ic_factor = col
        if te_m.icir is not None:
            dir_icir = round(te_m.icir * sgn, 6)
            if best_single_icir is None or dir_icir > best_single_icir:
                best_single_icir = dir_icir

    best_single_ret: float | None = None
    if single_oos_bts:
        best_single_ret = round(
            max(bt.total_return_pct for bt in single_oos_bts.values()), 4
        )

    inc_ic = (
        round(comp_test_m.rank_ic_mean - best_single_ic, 6)
        if (comp_test_m.rank_ic_mean is not None and best_single_ic is not None)
        else None
    )
    inc_icir = (
        round(comp_test_m.icir - best_single_icir, 6)
        if (comp_test_m.icir is not None and best_single_icir is not None)
        else None
    )
    inc_ret = (
        round(comp_oos_bt.total_return_pct - best_single_ret, 4)
        if (comp_oos_bt is not None and best_single_ret is not None)
        else None
    )

    return CompositeFactorResult(
        composite_col=composite_col,
        factor_cols=tuple(cols),
        directions=resolved_dirs,
        combine_method=combine_method,
        forward_entry_mode=forward_entry_mode,
        preprocessing={
            "winsorize_mad_n": winsorize_mad_n,
            "neutralize_industry": bool(neutralize_industry),
            "neutralize_size": bool(neutralize_size),
            "orthogonalize": bool(orthogonalize),
            "min_valid_factors_per_stock": (
                len(cols) if min_valid_factors_per_stock is None else int(min_valid_factors_per_stock)
            ),
        },
        split=split,
        single_factor_metrics=single_metrics,
        single_factor_oos_backtests=single_oos_bts,
        pairwise_in_sample_corr=pairwise_corr,
        composite_train_metrics=comp_train_m,
        composite_valid_metrics=comp_valid_m,
        composite_test_metrics=comp_test_m,
        composite_oos_backtest=comp_oos_bt,
        best_single_factor_by_oos_ic=best_ic_factor,
        best_single_oos_rank_ic=best_single_ic,
        best_single_oos_icir=best_single_icir,
        best_single_oos_return_pct=best_single_ret,
        incremental_oos_rank_ic=inc_ic,
        incremental_oos_icir=inc_icir,
        incremental_oos_return_pct=inc_ret,
        orthogonalize_summary=orth_summary,
        coverage_warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# 3. 固定择时与风控下的随机选股对照基线（Fixed-Risk-Control Random Baseline）
# ---------------------------------------------------------------------------


def _extract_target_metric_map(target_metrics: Any | None) -> dict[str, float | None]:
    keys = ("total_return_pct", "annualized_return_pct", "sharpe_ratio", "max_drawdown_pct")
    if target_metrics is None:
        return {k: None for k in keys}

    source = getattr(target_metrics, "metrics", target_metrics)
    out: dict[str, float | None] = {}
    if isinstance(source, Mapping):
        for k in keys:
            raw = source.get(k)
            out[k] = float(raw) if _is_finite_float(raw) else None
        return out

    for k in keys:
        raw = getattr(source, k, None)
        out[k] = float(raw) if _is_finite_float(raw) else None
    return out


def _summarize_empirical_metric(
    metric_name: str,
    values: Sequence[float | None],
    *,
    higher_is_better: bool,
    target_value: float | None,
) -> RandomBaselineMetricSummary:
    valid = sorted(float(v) for v in values if _is_finite_float(v))
    n = len(valid)
    if n == 0:
        return RandomBaselineMetricSummary(
            metric=metric_name,
            higher_is_better=higher_is_better,
            valid_trials=0,
            mean=None,
            median=None,
            std=None,
            p5=None,
            p25=None,
            p75=None,
            p95=None,
            target_value=round(target_value, 6) if target_value is not None else None,
            target_percentile_rank=None,
            empirical_p_value=None,
        )

    mean_v = sum(valid) / float(n)
    med_v = _percentile(valid, 50.0)
    if n >= 2:
        var_v = sum((x - mean_v) ** 2 for x in valid) / float(n - 1)
        std_v = math.sqrt(max(0.0, var_v))
    else:
        std_v = 0.0

    p5 = _percentile(valid, 5.0)
    p25 = _percentile(valid, 25.0)
    p75 = _percentile(valid, 75.0)
    p95 = _percentile(valid, 95.0)

    pct_rank: float | None = None
    emp_p: float | None = None
    if target_value is not None and _is_finite_float(target_value):
        t_val = float(target_value)
        if higher_is_better:
            better_or_eq = sum(1 for x in valid if x >= t_val)
            worse = sum(1 for x in valid if x < t_val)
        else:
            better_or_eq = sum(1 for x in valid if x <= t_val)
            worse = sum(1 for x in valid if x > t_val)
        equal = sum(1 for x in valid if x == t_val)
        emp_p = round((1.0 + float(better_or_eq)) / float(n + 1), 6)
        pct_rank = round(((float(worse) + 0.5 * float(equal)) / float(n)) * 100.0, 4)

    return RandomBaselineMetricSummary(
        metric=metric_name,
        higher_is_better=higher_is_better,
        valid_trials=n,
        mean=round(mean_v, 6),
        median=round(med_v, 6) if med_v is not None else None,
        std=round(std_v, 6),
        p5=round(p5, 6) if p5 is not None else None,
        p25=round(p25, 6) if p25 is not None else None,
        p75=round(p75, 6) if p75 is not None else None,
        p95=round(p95, 6) if p95 is not None else None,
        target_value=round(float(target_value), 6) if _is_finite_float(target_value) else None,
        target_percentile_rank=pct_rank,
        empirical_p_value=emp_p,
    )


def run_random_selection_baseline(
    panel: HistoryPanel,
    *,
    window: SplitWindow | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    target_metrics: Any | None = None,
    top_k: int = 10,
    rebalance_every_n_days: int = 5,
    n_trials: int = 50,
    seed: int = 42,
    rules: RebalanceRules | None = None,
    initial_cash_cents: int = DEFAULT_ACCOUNT_INITIAL_CASH_CENTS,
    fees: FeeConfig | None = None,
    execution_price_mode: str = "open",
    backend: str = "auto",
    exclude_st: bool = True,
    eligible_pool_df: Any | None = None,
    eligible_pool_fn: Callable[[str, list[str]], Sequence[str]] | None = None,
    carry_pending_sells: bool | None = None,
) -> RandomBaselineResult:
    """固定择时、仓位上限与止盈止损风控下的随机等权选股对照试验。

    遵循防过度调参底线原则：保持调仓频率、持仓上限、`RebalanceRules`、费率、撮合价口径
    及可选择时/可投池过滤完全一致，仅将选股替换为可投池内等权随机抽样 `n_trials` 次，
    输出收益/年化/夏普/最大回撤的经验分位分布，以及目标策略的经验分位排名与单侧经验 p 值
    `p = (1 + count(rand >= target)) / (n_trials + 1)`（最大回撤按越小越优统计 `rand <= target`）。
    """
    import polars as pl

    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ResearchError(f"n_trials 必须为 >= 1 的整数: {n_trials!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ResearchError(f"top_k 必须为 >= 1 的整数: {top_k!r}")
    if (
        isinstance(rebalance_every_n_days, bool)
        or not isinstance(rebalance_every_n_days, int)
        or rebalance_every_n_days < 1
    ):
        raise ResearchError(
            f"rebalance_every_n_days 必须为 >= 1 的整数: {rebalance_every_n_days!r}"
        )
    if execution_price_mode not in ("open", "close"):
        raise ResearchError(
            f"execution_price_mode 必须为 'open' 或 'close': {execution_price_mode!r}"
        )
    if panel is None or panel.bars_df is None or panel.bars_df.height == 0:
        raise ResearchError("历史面板为空，无法运行随机选股对照")

    if window is not None:
        trading_days = list(window.trading_days)
    else:
        trading_days = list(panel.trading_days)
        if start_date is not None:
            s_iso = parse_iso_date(start_date, "start_date").isoformat()
            trading_days = [d for d in trading_days if d >= s_iso]
        if end_date is not None:
            e_iso = parse_iso_date(end_date, "end_date").isoformat()
            trading_days = [d for d in trading_days if d <= e_iso]

    if len(trading_days) < 2:
        raise ResearchError("随机选股对照区间内至少需要 2 个交易日")

    eff_start, eff_end = trading_days[0], trading_days[-1]
    step = int(rebalance_every_n_days)
    k = int(top_k)

    sig_days: list[str] = []
    exec_days: list[str] = []
    for idx in range(0, len(trading_days) - 1, step):
        sig_days.append(trading_days[idx])
        exec_days.append(trading_days[idx + 1])

    warnings: list[str] = list(panel.coverage.coverage_warnings)
    bars_sig = panel.bars_df.filter(pl.col("trade_date").is_in(sig_days))
    if "suspended" not in bars_sig.columns:
        bars_sig = bars_sig.with_columns(
            (
                pl.col("close").is_null() | (pl.col("close").cast(pl.Float64) <= 0)
            ).alias("suspended")
        )
    tradable_sig = bars_sig.filter(
        (~pl.col("suspended").fill_null(False))
        & pl.col("close").is_not_null()
        & (pl.col("close").cast(pl.Float64) > 0)
    )
    tradable_sig = filter_pit_st_rows(
        tradable_sig,
        aux_stock_st_df=panel.aux_tables.get("stock_st"),
        exclude_st=exclude_st,
        warnings_out=warnings,
    )

    if eligible_pool_df is not None:
        date_col = (
            "trade_date"
            if "trade_date" in eligible_pool_df.columns
            else ("signal_date" if "signal_date" in eligible_pool_df.columns else None)
        )
        if date_col is None or "symbol" not in eligible_pool_df.columns:
            raise ResearchError(
                "eligible_pool_df 必须包含 'symbol' 及 'trade_date'（或 'signal_date'）列"
            )
        ep = eligible_pool_df
        if "eligible" in ep.columns:
            ep = ep.filter(pl.col("eligible").cast(pl.Boolean).fill_null(False))
        ep_keys = (
            ep.select(
                [
                    pl.col(date_col).cast(pl.String).alias("trade_date"),
                    pl.col("symbol").cast(pl.String),
                ]
            )
            .unique(subset=["trade_date", "symbol"])
        )
        tradable_sig = tradable_sig.join(ep_keys, on=["trade_date", "symbol"], how="inner")

    eligible_by_day: dict[str, list[str]] = {d: [] for d in sig_days}
    if tradable_sig.height > 0:
        grouped = (
            tradable_sig.select(["trade_date", "symbol"])
            .unique(subset=["trade_date", "symbol"])
            .sort(["trade_date", "symbol"])
        )
        for day_part in grouped.partition_by("trade_date", maintain_order=True):
            td = str(day_part["trade_date"][0])
            eligible_by_day[td] = [str(s) for s in day_part["symbol"].to_list()]

    if eligible_pool_fn is not None:
        for td in sig_days:
            base_pool = eligible_by_day.get(td, [])
            base_set = set(base_pool)
            chosen_pool = eligible_pool_fn(td, list(base_pool))
            eligible_by_day[td] = sorted({str(s) for s in chosen_pool if str(s) in base_set})

    pool_sizes = [len(eligible_by_day[d]) for d in sig_days]
    avg_pool_size = round(sum(pool_sizes) / float(len(pool_sizes)), 4) if pool_sizes else 0.0
    empty_reb_days = sum(1 for sz in pool_sizes if sz == 0)

    eff_carry = (
        bool(carry_pending_sells)
        if carry_pending_sells is not None
        else (bool(rules.carry_pending_sells) if rules is not None else True)
    )
    eff_rules = (
        rules
        if rules is not None
        else RebalanceRules(
            max_positions=k,
            sell_not_in_target=True,
            carry_pending_sells=eff_carry,
        )
    )
    eff_fees = fees if fees is not None else FeeConfig()
    weight_pct = round(100.0 / float(k), 4)
    sig_schema = {
        "signal_date": pl.String,
        "exec_date": pl.String,
        "symbol": pl.String,
        "score": pl.Float64,
        "target_weight_pct": pl.Float64,
        "max_price": pl.Float64,
    }

    rng = random.Random(int(seed))
    trial_tot: list[float] = []
    trial_ann: list[float] = []
    trial_sharpe: list[float | None] = []
    trial_mdd: list[float] = []
    used_backend = backend

    for trial_idx in range(n_trials):
        s_dates: list[str] = []
        e_dates: list[str] = []
        s_syms: list[str] = []
        s_scores: list[float] = []
        s_weights: list[float] = []
        s_max_px: list[float | None] = []

        for sig_d, exec_d in zip(sig_days, exec_days):
            pool = eligible_by_day.get(sig_d, [])
            if not pool:
                continue
            k_pick = min(k, len(pool))
            picked = rng.sample(pool, k_pick)
            for rank_i, sym in enumerate(picked):
                s_dates.append(sig_d)
                e_dates.append(exec_d)
                s_syms.append(sym)
                s_scores.append(float(k_pick - rank_i))
                s_weights.append(weight_pct)
                s_max_px.append(None)

        if s_syms:
            sig_df = pl.DataFrame(
                {
                    "signal_date": s_dates,
                    "exec_date": e_dates,
                    "symbol": s_syms,
                    "score": s_scores,
                    "target_weight_pct": s_weights,
                    "max_price": s_max_px,
                },
                schema=sig_schema,
            )
        else:
            sig_df = pl.DataFrame(schema=sig_schema)

        bt = run_panel_backtest(
            settings=None,
            panel=panel,
            start_date=eff_start,
            end_date=eff_end,
            signals_df=sig_df,
            rules=eff_rules,
            execution_price_mode=execution_price_mode,
            initial_cash_cents=initial_cash_cents,
            fees=eff_fees,
            backend=backend,
            strategy_id=f"random_baseline_t{trial_idx}",
            save=False,
            benchmarks=(),
            carry_pending_sells=eff_carry,
        )
        used_backend = bt.backend
        trial_tot.append(float(bt.metrics.total_return_pct))
        trial_ann.append(float(bt.metrics.annualized_return_pct))
        trial_sharpe.append(
            float(bt.metrics.sharpe_ratio)
            if _is_finite_float(bt.metrics.sharpe_ratio)
            else None
        )
        trial_mdd.append(float(bt.metrics.max_drawdown_pct))
        if trial_idx == 0:
            for w in bt.coverage_warnings:
                if w and w not in warnings:
                    warnings.append(w)

    target_map = _extract_target_metric_map(target_metrics)
    metrics_summary: dict[str, RandomBaselineMetricSummary] = {
        "total_return_pct": _summarize_empirical_metric(
            "total_return_pct",
            trial_tot,
            higher_is_better=True,
            target_value=target_map["total_return_pct"],
        ),
        "annualized_return_pct": _summarize_empirical_metric(
            "annualized_return_pct",
            trial_ann,
            higher_is_better=True,
            target_value=target_map["annualized_return_pct"],
        ),
        "sharpe_ratio": _summarize_empirical_metric(
            "sharpe_ratio",
            trial_sharpe,
            higher_is_better=True,
            target_value=target_map["sharpe_ratio"],
        ),
        "max_drawdown_pct": _summarize_empirical_metric(
            "max_drawdown_pct",
            trial_mdd,
            higher_is_better=False,
            target_value=target_map["max_drawdown_pct"],
        ),
    }

    return RandomBaselineResult(
        start_date=eff_start,
        end_date=eff_end,
        trading_days_count=len(trading_days),
        rebalance_dates_count=len(sig_days),
        top_k=k,
        rebalance_every_n_days=step,
        n_trials=n_trials,
        seed=int(seed),
        execution_price_mode=execution_price_mode,
        backend=used_backend,
        exclude_st=bool(exclude_st),
        metrics=metrics_summary,
        trial_total_returns_pct=tuple(trial_tot),
        trial_annualized_returns_pct=tuple(trial_ann),
        trial_sharpe_ratios=tuple(trial_sharpe),
        trial_max_drawdowns_pct=tuple(trial_mdd),
        avg_eligible_pool_size=avg_pool_size,
        empty_rebalance_days=empty_reb_days,
        coverage_warnings=tuple(warnings),
    )
