"""多维因子评估引擎、OOS 扣费组合回测与多重检验防过拟合晋级闸门。

隔离约定：
- `import research.evaluator` 严禁加载 `polars`（所有 `import polars as pl` 均位于函数体内惰性导入）；
- 严禁静默填零：`null` / `NaN` / `±Inf` 统一清洗为 `null` 并如实统计有效覆盖率 `coverage_ratio`；
- 前向收益标签严格限定在各自切分窗口内部计算，绝不跨 `embargo_days` 边界读取未来行情。
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Sequence

from backtest.data_feed import HistoryPanel
from backtest.engine import run_panel_backtest
from backtest.polars_kernel import compute_price_volume_panel, join_pit_stock_st
from backtest.rust_bridge import RebalanceRules
from core.config import DEFAULT_ACCOUNT_INITIAL_CASH_CENTS
from core.market import now_shanghai
from ledger.account import FeeConfig
from research.models import (
    FactorEvaluationResult,
    GateCheck,
    GateConfig,
    OosBacktestSummary,
    ResearchError,
    SplitMetrics,
    SplitWindow,
    TemporalSplit,
)
from research.splits import validate_temporal_split
from research.store import make_experiment_id

BASELINE_PRICE_VOLUME_FACTORS: tuple[str, ...] = (
    "ret_5d",
    "ret_20d",
    "amount_mean_20d",
    "ma10_bias",
    "ma20_bias",
    "ma60_bias",
    "volatility_20d",
    "volume_ratio_5d",
    "pullback_high_10d",
)

VALID_FORWARD_ENTRY_MODES: tuple[str, ...] = ("next_open", "next_close", "close")
_PIT_ST_COLS: tuple[str, ...] = ("is_st", "is_delisting_period", "is_risk_warning")
PIT_ST_SKIPPED_WARNING = (
    "缺少历史 PIT aux/stock_st 表，已跳过因子回测 ST/退市期剔除"
    "（严禁以最新股票名称快照倒滤历史年份，防止引入未来函数与幸存者偏差）。"
)


# ---------------------------------------------------------------------------
# 纯标准库统计函数（精确 Student-t 双侧 p 值、临界值、多重检验与 Spearman 秩相关）
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz 连续分数法计算不完全 Beta 函数核心因子。"""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """正则化不完全 Beta 函数 I_x(a, b)，精度优于 1e-10。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """精确 Student-t 分布双侧 p 值（纯标准库）。"""
    if df <= 0 or not math.isfinite(t_stat):
        return 1.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    p = _reg_incomplete_beta(df * 0.5, 0.5, x)
    return min(1.0, max(0.0, p))


def student_t_critical(alpha: float, df: int) -> float:
    """精确 Student-t 双侧临界值 t_{alpha/2, df}（二分法求解，纯标准库）。"""
    if df <= 0 or not (0.0 < alpha < 1.0):
        raise ResearchError(f"无效的 Student-t 临界值参数: alpha={alpha!r}, df={df!r}")
    lo = 0.0
    hi = 4.0
    while student_t_two_sided_p(hi, df) > alpha and hi < 1.0e6:
        hi *= 2.0
    for _ in range(72):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def bonferroni_adjust(p_value: float | None, n_trials: int) -> float | None:
    """Bonferroni 多重检验校正 p 值。"""
    if p_value is None or not math.isfinite(p_value):
        return None
    return min(1.0, max(0.0, float(p_value) * max(1, int(n_trials))))


def holm_bonferroni_adjust(
    p_values: Sequence[float | None],
    *,
    total_trials: int | None = None,
) -> list[float | None]:
    """Holm-Bonferroni 逐步下降多重检验校正（失败/缺失试验亦计入总尝试数 M）。"""
    m = max(len(p_values), int(total_trials or 0))
    if m == 0:
        return []
    indexed = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and math.isfinite(float(p))
    ]
    indexed.sort(key=lambda pair: pair[1])
    adjusted: list[float | None] = [None] * len(p_values)
    running_max = 0.0
    for rank, (orig_idx, raw_p) in enumerate(indexed):
        factor = max(1, m - rank)
        val = min(1.0, max(0.0, raw_p * factor))
        if val < running_max:
            val = running_max
        else:
            running_max = val
        adjusted[orig_idx] = val
    return adjusted


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """纯标准库 Spearman 秩相关系数（平均秩处理并列，零方差返回 None）。"""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    denom = math.sqrt(vx * vy)
    if denom <= 1e-12:
        return None
    return max(-1.0, min(1.0, cov / denom))


def newey_west_mean_se(values: Sequence[float], max_lag: int) -> float | None:
    """纯标准库 Newey-West HAC 均值标准误（Bartlett 核权重 w_k = 1 - k / (L + 1)）。

    采用小样本自由度校正 T / (T - 1)：
    - 当 `max_lag <= 0` 时与经典样本均值标准误 `s / sqrt(T)` 完全一致；
    - 当 `max_lag > 0`（如多日重叠前向收益 `L = forward_horizon - 1`）时校正正自相关；
    - 对极短序列按 `L_eff = min(L, T - 1)` 截断，并防护浮点抵消导致的负方差或异常坍缩。
    """
    clean = [
        float(v)
        for v in values
        if v is not None and not isinstance(v, bool) and math.isfinite(float(v))
    ]
    n = len(clean)
    if n < 2:
        return None

    mean_v = sum(clean) / n
    centered = [x - mean_v for x in clean]
    gamma_0 = sum(e * e for e in centered) / n
    if not math.isfinite(gamma_0) or gamma_0 <= 0.0:
        return 0.0

    eff_lag = min(max(0, int(max_lag)), n - 1)
    omega = gamma_0
    if eff_lag > 0:
        denom_w = float(eff_lag + 1)
        for lag in range(1, eff_lag + 1):
            weight = 1.0 - lag / denom_w
            gamma_k = sum(centered[t] * centered[t - lag] for t in range(lag, n)) / n
            omega += 2.0 * weight * gamma_k

    # 非常数序列若因极端数值抵消出现非正 HAC 方差，保守回退至 i.i.d. 样本方差
    if not math.isfinite(omega) or omega <= 1e-24 * gamma_0:
        omega = gamma_0

    var_mean = omega / (n - 1)
    return math.sqrt(max(0.0, var_mean))


# ---------------------------------------------------------------------------
# 切分内前向收益标签与横截面多维评估（函数内惰性导入 Polars）
# ---------------------------------------------------------------------------


def compute_split_forward_returns(
    bars_df: Any,
    window: SplitWindow,
    forward_horizon: int,
    *,
    entry_mode: str = "close",
) -> Any:
    """在单个切分窗口内按全局后复权价计算 H 日前向收益标签（%），物理阻断跨界泄漏。

    支持三种显式入场/出场时点口径（`entry_mode`）：
    - `"next_open"`：可交易口径 `adj_open[T+1]` -> `adj_open[T+1+H]`（与次日开盘撮合对齐）；
    - `"next_close"`：Qlib 约定 `adj_close[T+1]` -> `adj_close[T+1+H]`；
    - `"close"`：传统收盘口径 `adj_close[T]` -> `adj_close[T+H]`。

    关键防泄漏保证：
    - 先将 `bars_df` 严格截断至 `[window.start_date, window.end_date]`，
      因此任何超过 `window.end_date`（含隔离带与下一窗口）的行在物理上均不可见；
    - 窗口末尾不足前向持有期（`"close"` 为末尾 `H` 日，`"next_open"` / `"next_close"` 为末尾 `H+1` 日）
      的行 `_fwd_ret_pct` 为 `null` 且 `_fwd_evaluable` 为 `False`；
    - 停牌、退市、缺价、非正或非有限价格一律保持 `null`，绝不静默填零。
    """
    import polars as pl

    if isinstance(forward_horizon, bool) or not isinstance(forward_horizon, int) or forward_horizon < 1:
        raise ResearchError(f"forward_horizon 必须为 >= 1 的整数: {forward_horizon!r}")
    if entry_mode not in VALID_FORWARD_ENTRY_MODES:
        raise ResearchError(
            f"entry_mode 必须为 {VALID_FORWARD_ENTRY_MODES} 之一: {entry_mode!r}"
        )

    split_bars = bars_df.filter(
        (pl.col("trade_date") >= window.start_date) & (pl.col("trade_date") <= window.end_date)
    )
    if split_bars.height == 0:
        return split_bars.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("_fwd_ret_pct"),
            pl.lit(False, dtype=pl.Boolean).alias("_fwd_evaluable"),
        )

    if "suspended" not in split_bars.columns:
        split_bars = split_bars.with_columns(
            (
                pl.col("close").is_null()
                | (pl.col("close").cast(pl.Float64) <= 0)
            ).alias("suspended")
        )

    temp_px_col: str | None = None
    if entry_mode == "next_open":
        if "adj_open" in split_bars.columns:
            px_col = "adj_open"
        else:
            if "open" not in split_bars.columns or "adj_factor" not in split_bars.columns:
                raise ResearchError(
                    "entry_mode='next_open' 需要面板包含 'adj_open' 列或同时包含 'open' 与 'adj_factor' 列"
                )
            temp_px_col = "_tmp_adj_open"
            px_col = temp_px_col
            split_bars = split_bars.with_columns(
                pl.when(
                    pl.col("open").is_not_null()
                    & pl.col("open").cast(pl.Float64).is_finite()
                    & (pl.col("open").cast(pl.Float64) > 0)
                    & pl.col("adj_factor").is_not_null()
                    & pl.col("adj_factor").cast(pl.Float64).is_finite()
                    & (pl.col("adj_factor").cast(pl.Float64) > 0)
                )
                .then(pl.col("open").cast(pl.Float64) * pl.col("adj_factor").cast(pl.Float64))
                .otherwise(None)
                .alias(temp_px_col)
            )
    else:
        if "adj_close" not in split_bars.columns:
            if "close" not in split_bars.columns or "adj_factor" not in split_bars.columns:
                raise ResearchError(
                    f"entry_mode={entry_mode!r} 需要面板包含 'adj_close' 列或同时包含 'close' 与 'adj_factor' 列"
                )
            split_bars = split_bars.with_columns(
                pl.when(
                    pl.col("close").is_not_null()
                    & pl.col("close").cast(pl.Float64).is_finite()
                    & (pl.col("close").cast(pl.Float64) > 0)
                    & pl.col("adj_factor").is_not_null()
                    & pl.col("adj_factor").cast(pl.Float64).is_finite()
                    & (pl.col("adj_factor").cast(pl.Float64) > 0)
                )
                .then(pl.col("close").cast(pl.Float64) * pl.col("adj_factor").cast(pl.Float64))
                .otherwise(None)
                .alias("adj_close")
            )
        px_col = "adj_close"

    days = list(window.trading_days)
    min_days_needed = forward_horizon if entry_mode == "close" else forward_horizon + 1
    if len(days) <= min_days_needed:
        out = split_bars.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("_fwd_ret_pct"),
            pl.lit(False, dtype=pl.Boolean).alias("_fwd_evaluable"),
        )
        return out.drop([temp_px_col]) if temp_px_col else out

    if entry_mode == "close":
        day_map = pl.DataFrame(
            {
                "trade_date": days[:-forward_horizon],
                "_entry_date": days[:-forward_horizon],
                "_exit_date": days[forward_horizon:],
            },
            schema={"trade_date": pl.String, "_entry_date": pl.String, "_exit_date": pl.String},
        )
    else:
        day_map = pl.DataFrame(
            {
                "trade_date": days[: -(forward_horizon + 1)],
                "_entry_date": days[1 : len(days) - forward_horizon],
                "_exit_date": days[forward_horizon + 1 :],
            },
            schema={"trade_date": pl.String, "_entry_date": pl.String, "_exit_date": pl.String},
        )

    clean_px_expr = (
        pl.when(
            (~pl.col("suspended").fill_null(False))
            & pl.col(px_col).is_not_null()
            & pl.col(px_col).cast(pl.Float64).is_finite()
            & (pl.col(px_col).cast(pl.Float64) > 0)
        )
        .then(pl.col(px_col).cast(pl.Float64))
        .otherwise(None)
    )

    px_lookup = (
        split_bars.with_columns(clean_px_expr.alias("_clean_px"))
        .filter(pl.col("_clean_px").is_not_null())
        .select(["symbol", "trade_date", "_clean_px"])
        .unique(subset=["symbol", "trade_date"], keep="last")
    )
    entry_lookup = px_lookup.rename({"trade_date": "_entry_date", "_clean_px": "_entry_px"})
    exit_lookup = px_lookup.rename({"trade_date": "_exit_date", "_clean_px": "_exit_px"})

    drop_cols = ["_entry_date", "_exit_date", "_entry_px", "_exit_px"]
    if temp_px_col:
        drop_cols.append(temp_px_col)

    labeled = (
        split_bars.join(day_map, on="trade_date", how="left")
        .join(entry_lookup, on=["symbol", "_entry_date"], how="left")
        .join(exit_lookup, on=["symbol", "_exit_date"], how="left")
        .with_columns(
            pl.col("_exit_date").is_not_null().alias("_fwd_evaluable"),
            pl.when(
                (~pl.col("suspended").fill_null(False))
                & pl.col("_entry_px").is_not_null()
                & pl.col("_exit_px").is_not_null()
                & (pl.col("_entry_px") > 0)
            )
            .then((pl.col("_exit_px") / pl.col("_entry_px") - 1.0) * 100.0)
            .otherwise(None)
            .alias("_fwd_ret_pct"),
        )
        .drop(drop_cols)
    )
    return labeled


def _compute_subperiod_consistency(
    daily_dates: list[str],
    daily_ics: list[float],
    direction: int,
) -> tuple[float | None, dict[str, float | None]]:
    if not daily_dates or not daily_ics:
        return None, {}

    by_year: dict[str, list[float]] = {}
    for d, ic in zip(daily_dates, daily_ics):
        yr = d[:4]
        by_year.setdefault(yr, []).append(ic)

    sub_means: dict[str, float | None] = {}
    if len(by_year) >= 2:
        for yr in sorted(by_year):
            vals = by_year[yr]
            sub_means[yr] = round(sum(vals) / len(vals), 6) if vals else None
    else:
        yr = next(iter(by_year))
        n = len(daily_ics)
        k = 4 if n >= 16 else (2 if n >= 4 else 1)
        for idx in range(k):
            s = (idx * n) // k
            e = ((idx + 1) * n) // k
            chunk = daily_ics[s:e]
            sub_means[f"{yr}-P{idx + 1}"] = round(sum(chunk) / len(chunk), 6) if chunk else None

    valid_means = [v for v in sub_means.values() if v is not None]
    if not valid_means:
        return None, sub_means
    consistent = sum(1 for v in valid_means if v * direction > 0)
    return round(consistent / len(valid_means), 6), sub_means


def compute_split_metrics(
    labeled_df: Any,
    window: SplitWindow,
    factor_col: str,
    *,
    direction: int | None = None,
    min_cross_section: int = 10,
    forward_horizon: int = 1,
) -> tuple[SplitMetrics, int]:
    """在单个切分窗口内计算覆盖率、RankIC/ICIR/Newey-West t-stat、五分组单调性与子期一致率。

    严格保留 `null`/`NaN`/`±Inf`（转化为 `null` 剔除计算并计入缺数统计，绝不填零）。
    当 `forward_horizon > 1` 时采用 `lag = forward_horizon - 1` 的 Newey-West HAC 标准误校正
    重叠多日前向收益引发的自相关，并同步保留 `rank_ic_t_stat_iid` 供审计核对。
    返回 `(SplitMetrics, effective_direction)`。
    """
    import polars as pl

    if isinstance(forward_horizon, bool) or not isinstance(forward_horizon, int) or forward_horizon < 1:
        raise ResearchError(f"forward_horizon 必须为 >= 1 的整数: {forward_horizon!r}")
    if factor_col not in labeled_df.columns:
        raise ResearchError(f"评估面板缺少因子列: {factor_col!r}")

    nw_lag = max(0, int(forward_horizon) - 1)
    active_df = labeled_df.filter(~pl.col("suspended").fill_null(False)).with_columns(
        pl.when(
            pl.col(factor_col).is_not_null()
            & pl.col(factor_col).cast(pl.Float64).is_finite()
        )
        .then(pl.col(factor_col).cast(pl.Float64))
        .otherwise(None)
        .alias("_f_clean")
    )

    active_rows = int(active_df.height)
    valid_factor_rows = int(active_df.filter(pl.col("_f_clean").is_not_null()).height)
    missing_factor_rows = active_rows - valid_factor_rows
    coverage_ratio = round(valid_factor_rows / active_rows, 6) if active_rows > 0 else 0.0

    paired = active_df.filter(
        pl.col("_f_clean").is_not_null()
        & pl.col("_fwd_ret_pct").is_not_null()
        & pl.col("_fwd_ret_pct").cast(pl.Float64).is_finite()
    )
    paired_rows = int(paired.height)
    missing_fwd_return_rows = max(0, valid_factor_rows - paired_rows)

    if "_fwd_evaluable" in active_df.columns:
        evaluable_valid_rows = int(
            active_df.filter(
                pl.col("_f_clean").is_not_null() & pl.col("_fwd_evaluable").fill_null(False)
            ).height
        )
    else:
        eval_days = (
            list(window.trading_days[:-forward_horizon])
            if len(window.trading_days) > forward_horizon
            else []
        )
        evaluable_valid_rows = (
            int(
                active_df.filter(
                    pl.col("_f_clean").is_not_null() & pl.col("trade_date").is_in(eval_days)
                ).height
            )
            if eval_days
            else 0
        )
    dropped_fwd_return_rows = max(0, evaluable_valid_rows - paired_rows)
    if evaluable_valid_rows > 0:
        fwd_cov: float | None = round(min(1.0, paired_rows / evaluable_valid_rows), 6)
    elif valid_factor_rows > 0:
        fwd_cov = round(paired_rows / valid_factor_rows, 6)
    else:
        fwd_cov = None

    empty_quantiles: dict[str, float | None] = {f"Q{q}": None for q in range(1, 6)}
    if paired_rows == 0:
        eff_dir = direction if direction in (-1, 1) else 1
        return (
            SplitMetrics(
                split_name=window.name,
                start_date=window.start_date,
                end_date=window.end_date,
                trading_days=window.count,
                evaluated_days=0,
                active_rows=active_rows,
                valid_factor_rows=valid_factor_rows,
                missing_factor_rows=missing_factor_rows,
                paired_rows=0,
                coverage_ratio=coverage_ratio,
                rank_ic_mean=None,
                rank_ic_std=None,
                icir=None,
                rank_ic_win_rate=None,
                rank_ic_positive_rate=None,
                rank_ic_t_stat=None,
                rank_ic_p_value=None,
                quantile_returns=empty_quantiles,
                long_short_spread_pct=None,
                directional_spread_pct=None,
                monotonicity=None,
                directional_monotonicity=None,
                yearly_direction_consistency=None,
                subperiod_ics={},
                rank_ic_t_stat_iid=None,
                newey_west_lag=nw_lag,
                missing_fwd_return_rows=missing_fwd_return_rows,
                dropped_fwd_return_rows=dropped_fwd_return_rows,
                forward_return_coverage_ratio=fwd_cov,
            ),
            eff_dir,
        )

    # 横截面平均秩 + Pearson 相关即精确 Spearman RankIC（过滤零方差退化截面）
    ranked = paired.with_columns(
        pl.col("_f_clean").rank(method="average").over("trade_date").alias("_rf"),
        pl.col("_fwd_ret_pct").rank(method="average").over("trade_date").alias("_ry"),
    )
    daily_ic_df = (
        ranked.group_by("trade_date")
        .agg(
            pl.len().alias("_n"),
            pl.col("_f_clean").std().alias("_f_std"),
            pl.col("_fwd_ret_pct").std().alias("_y_std"),
            pl.corr("_rf", "_ry", method="pearson").alias("_ic"),
        )
        .filter(
            (pl.col("_n") >= int(min_cross_section))
            & pl.col("_f_std").is_not_null()
            & (pl.col("_f_std") > 1e-12)
            & pl.col("_y_std").is_not_null()
            & (pl.col("_y_std") > 1e-12)
            & pl.col("_ic").is_not_null()
            & pl.col("_ic").is_finite()
        )
        .sort("trade_date")
    )

    daily_dates = [str(d) for d in daily_ic_df["trade_date"].to_list()]
    daily_ics = [float(v) for v in daily_ic_df["_ic"].to_list()]
    evaluated_days = len(daily_ics)

    if evaluated_days == 0:
        eff_dir = direction if direction in (-1, 1) else 1
        return (
            SplitMetrics(
                split_name=window.name,
                start_date=window.start_date,
                end_date=window.end_date,
                trading_days=window.count,
                evaluated_days=0,
                active_rows=active_rows,
                valid_factor_rows=valid_factor_rows,
                missing_factor_rows=missing_factor_rows,
                paired_rows=paired_rows,
                coverage_ratio=coverage_ratio,
                rank_ic_mean=None,
                rank_ic_std=None,
                icir=None,
                rank_ic_win_rate=None,
                rank_ic_positive_rate=None,
                rank_ic_t_stat=None,
                rank_ic_p_value=None,
                quantile_returns=empty_quantiles,
                long_short_spread_pct=None,
                directional_spread_pct=None,
                monotonicity=None,
                directional_monotonicity=None,
                yearly_direction_consistency=None,
                subperiod_ics={},
                rank_ic_t_stat_iid=None,
                newey_west_lag=nw_lag,
                missing_fwd_return_rows=missing_fwd_return_rows,
                dropped_fwd_return_rows=dropped_fwd_return_rows,
                forward_return_coverage_ratio=fwd_cov,
            ),
            eff_dir,
        )

    ic_mean = sum(daily_ics) / evaluated_days
    eff_dir = direction if direction in (-1, 1) else (1 if ic_mean >= 0 else -1)

    ic_std: float | None = None
    icir: float | None = None
    t_stat: float | None = None
    t_stat_iid: float | None = None
    p_val: float | None = None
    if evaluated_days >= 2:
        var = sum((x - ic_mean) ** 2 for x in daily_ics) / (evaluated_days - 1)
        std = math.sqrt(max(0.0, var))
        ic_std = round(std, 6)
        if std > 1e-12:
            icir_raw = ic_mean / std
            t_iid_raw = ic_mean / (std / math.sqrt(evaluated_days))
            icir = round(icir_raw, 6)
            t_stat_iid = round(t_iid_raw, 6)
            if nw_lag == 0:
                t_stat = t_stat_iid
                p_val = round(student_t_two_sided_p(t_iid_raw, evaluated_days - 1), 8)
            else:
                se_nw = newey_west_mean_se(daily_ics, nw_lag)
                if se_nw is not None and se_nw > 1e-12:
                    t_nw_raw = ic_mean / se_nw
                    t_stat = round(t_nw_raw, 6)
                    p_val = round(student_t_two_sided_p(t_nw_raw, evaluated_days - 1), 8)
                elif abs(ic_mean) > 1e-12:
                    t_stat = round(math.copysign(1e6, ic_mean), 6)
                    p_val = 0.0
        elif abs(ic_mean) > 1e-12:
            # 极端合成场景：每日 RankIC 恒定非零（零方差）
            icir = round(math.copysign(1e6, ic_mean), 6)
            t_stat_iid = round(math.copysign(1e6, ic_mean), 6)
            t_stat = t_stat_iid
            p_val = 0.0

    pos_rate = round(sum(1 for x in daily_ics if x > 0) / evaluated_days, 6)
    win_rate = round(sum(1 for x in daily_ics if x * eff_dir > 0) / evaluated_days, 6)

    # 五分组 Q1..Q5 收益、多空价差与 Spearman 单调性（严格在有效评估日内计算）
    q_df = (
        ranked.filter(pl.col("trade_date").is_in(daily_dates))
        .with_columns(pl.len().over("trade_date").alias("_n_day"))
        .with_columns(
            (((pl.col("_rf") - 1.0) * 5.0 / pl.col("_n_day")).floor().cast(pl.Int32))
            .clip(0, 4)
            .alias("_q")
        )
        .group_by(["trade_date", "_q"])
        .agg(pl.col("_fwd_ret_pct").mean().alias("_q_ret"))
        .group_by("_q")
        .agg(pl.col("_q_ret").mean().alias("_mean_ret"))
        .sort("_q")
    )

    quantiles = dict(empty_quantiles)
    for row in q_df.iter_rows(named=True):
        q_idx = int(row["_q"])
        val = row["_mean_ret"]
        if val is not None and math.isfinite(float(val)):
            quantiles[f"Q{q_idx + 1}"] = round(float(val), 6)

    q1, q5 = quantiles["Q1"], quantiles["Q5"]
    ls_spread = round(q5 - q1, 6) if (q1 is not None and q5 is not None) else None
    dir_spread = round(ls_spread * eff_dir, 6) if ls_spread is not None else None

    q_vals = [quantiles[f"Q{i}"] for i in range(1, 6)]
    mono: float | None = None
    dir_mono: float | None = None
    if all(v is not None for v in q_vals):
        mono_raw = spearman_rank_corr([1.0, 2.0, 3.0, 4.0, 5.0], [float(v) for v in q_vals])
        if mono_raw is not None:
            mono = round(mono_raw, 6)
            dir_mono = round(mono_raw * eff_dir, 6)

    consistency, sub_ics = _compute_subperiod_consistency(daily_dates, daily_ics, eff_dir)

    return (
        SplitMetrics(
            split_name=window.name,
            start_date=window.start_date,
            end_date=window.end_date,
            trading_days=window.count,
            evaluated_days=evaluated_days,
            active_rows=active_rows,
            valid_factor_rows=valid_factor_rows,
            missing_factor_rows=missing_factor_rows,
            paired_rows=paired_rows,
            coverage_ratio=coverage_ratio,
            rank_ic_mean=round(ic_mean, 6),
            rank_ic_std=ic_std,
            icir=icir,
            rank_ic_win_rate=win_rate,
            rank_ic_positive_rate=pos_rate,
            rank_ic_t_stat=t_stat,
            rank_ic_p_value=p_val,
            quantile_returns=quantiles,
            long_short_spread_pct=ls_spread,
            directional_spread_pct=dir_spread,
            monotonicity=mono,
            directional_monotonicity=dir_mono,
            yearly_direction_consistency=consistency,
            subperiod_ics=sub_ics,
            rank_ic_t_stat_iid=t_stat_iid,
            newey_west_lag=nw_lag,
            missing_fwd_return_rows=missing_fwd_return_rows,
            dropped_fwd_return_rows=dropped_fwd_return_rows,
            forward_return_coverage_ratio=fwd_cov,
        ),
        eff_dir,
    )


def compute_existing_factor_correlations(
    factor_df: Any,
    factor_col: str,
    baseline_df: Any,
    baseline_cols: Sequence[str],
    *,
    in_sample_dates: Sequence[str],
    min_cross_section: int = 10,
) -> tuple[float | None, str | None, dict[str, float]]:
    """计算候选因子与既有基线因子池在样本内（Train+Valid）的平均绝对截面秩相关性。"""
    import polars as pl

    usable_cols = [c for c in baseline_cols if c != factor_col and c in baseline_df.columns]
    if not usable_cols or not in_sample_dates:
        return None, None, {}

    cand = (
        factor_df.filter(
            pl.col("trade_date").is_in(list(in_sample_dates))
            & (~pl.col("suspended").fill_null(False))
        )
        .select(
            [
                "symbol",
                "trade_date",
                pl.when(
                    pl.col(factor_col).is_not_null()
                    & pl.col(factor_col).cast(pl.Float64).is_finite()
                )
                .then(pl.col(factor_col).cast(pl.Float64))
                .otherwise(None)
                .alias("_cand_f"),
            ]
        )
        .filter(pl.col("_cand_f").is_not_null())
    )
    if cand.height == 0:
        return None, None, {}

    base_sub = baseline_df.filter(pl.col("trade_date").is_in(list(in_sample_dates))).select(
        ["symbol", "trade_date", *usable_cols]
    )
    joined = cand.join(base_sub, on=["symbol", "trade_date"], how="inner")
    if joined.height == 0:
        return None, None, {}

    corrs: dict[str, float] = {}
    for bcol in usable_cols:
        pair = (
            joined.select(
                [
                    "trade_date",
                    "_cand_f",
                    pl.when(
                        pl.col(bcol).is_not_null() & pl.col(bcol).cast(pl.Float64).is_finite()
                    )
                    .then(pl.col(bcol).cast(pl.Float64))
                    .otherwise(None)
                    .alias("_base_f"),
                ]
            )
            .filter(pl.col("_base_f").is_not_null())
            .with_columns(
                pl.col("_cand_f").rank(method="average").over("trade_date").alias("_rc"),
                pl.col("_base_f").rank(method="average").over("trade_date").alias("_rb"),
            )
        )
        if pair.height == 0:
            continue
        daily = (
            pair.group_by("trade_date")
            .agg(
                pl.len().alias("_n"),
                pl.col("_cand_f").std().alias("_sc"),
                pl.col("_base_f").std().alias("_sb"),
                pl.corr("_rc", "_rb", method="pearson").alias("_corr"),
            )
            .filter(
                (pl.col("_n") >= int(min_cross_section))
                & pl.col("_sc").is_not_null()
                & (pl.col("_sc") > 1e-12)
                & pl.col("_sb").is_not_null()
                & (pl.col("_sb") > 1e-12)
                & pl.col("_corr").is_not_null()
                & pl.col("_corr").is_finite()
            )
        )
        if daily.height == 0:
            continue
        mean_c = float(daily["_corr"].mean())
        if math.isfinite(mean_c):
            corrs[bcol] = round(mean_c, 6)

    if not corrs:
        return None, None, {}
    most_corr_name = max(corrs, key=lambda k: abs(corrs[k]))
    max_abs = round(abs(corrs[most_corr_name]), 6)
    return max_abs, most_corr_name, corrs


def filter_pit_st_rows(
    df: Any,
    *,
    aux_stock_st_df: Any | None = None,
    exclude_st: bool = True,
    warnings_out: list[str] | None = None,
) -> Any:
    """按交易日严格 PIT 剔除 ST / 退市整理期 / 风险警示标的。

    绝不拿最新股票名称快照倒滤历史年份：
    - 若 `df` 已含 PIT 列（`is_st` / `is_delisting_period` / `is_risk_warning`），直接按日过滤；
    - 否则若提供非空 `aux_stock_st_df`，通过 `join_pit_stock_st` 按日挂载后过滤；
    - 两者均缺失时跳过 ST 剔除，并在 `warnings_out` 中写入显式中文告警。
    """
    import polars as pl

    if not exclude_st or df is None:
        return df

    present_pit = [c for c in _PIT_ST_COLS if c in df.columns]
    has_aux_st = aux_stock_st_df is not None and getattr(aux_stock_st_df, "height", 0) > 0
    if not present_pit and not has_aux_st:
        if warnings_out is not None and PIT_ST_SKIPPED_WARNING not in warnings_out:
            warnings_out.append(PIT_ST_SKIPPED_WARNING)
        return df

    if df.height == 0:
        return df

    if present_pit:
        keep_expr = pl.lit(True)
        for col_name in present_pit:
            keep_expr = keep_expr & (~pl.col(col_name).cast(pl.Boolean).fill_null(False))
        return df.filter(keep_expr)

    joined = join_pit_stock_st(df, aux_stock_st_df)
    return joined.filter(
        (~pl.col("is_st").cast(pl.Boolean).fill_null(False))
        & (~pl.col("is_delisting_period").cast(pl.Boolean).fill_null(False))
        & (~pl.col("is_risk_warning").cast(pl.Boolean).fill_null(False))
    )


def build_factor_top_k_signals(
    factor_df: Any,
    factor_col: str,
    trading_days: Sequence[str],
    *,
    direction: int = 1,
    top_k: int = 10,
    rebalance_every_n_days: int = 5,
    stock_metadata: dict[str, dict[str, Any]] | None = None,
    aux_stock_st_df: Any | None = None,
    exclude_st: bool = True,
    warnings_out: list[str] | None = None,
) -> Any:
    """按候选因子方向构建严格 T 日盘后打分 -> T+1 执行的 Top-K 等权调仓信号表。

    防未来函数约束：
    - `exclude_st=True` 严格仅使用按日 PIT `is_st` / `is_delisting_period` / `is_risk_warning`
      或 `aux_stock_st_df`（经 `join_pit_stock_st`）；
    - `stock_metadata` 参数仅为保持调用签名向后兼容而保留，绝不用于回溯过滤历史年份 ST/退市股；
    - 缺失 PIT `stock_st` 时跳过 ST 剔除并通过 `warnings_out` 输出显式中文告警。
    """
    import polars as pl

    _ = stock_metadata
    empty_schema = {
        "signal_date": pl.String,
        "exec_date": pl.String,
        "symbol": pl.String,
        "score": pl.Float64,
        "target_weight_pct": pl.Float64,
        "max_price": pl.Float64,
    }
    if factor_df is None or factor_df.height == 0 or len(trading_days) < 2:
        return pl.DataFrame(schema=empty_schema)

    step = max(1, int(rebalance_every_n_days))
    k = max(1, int(top_k))
    dir_sign = 1.0 if int(direction) >= 0 else -1.0

    sig_days: list[str] = []
    exec_days: list[str] = []
    for idx in range(0, len(trading_days) - 1, step):
        sig_days.append(trading_days[idx])
        exec_days.append(trading_days[idx + 1])
    if not sig_days:
        return pl.DataFrame(schema=empty_schema)

    day_map = pl.DataFrame({"trade_date": sig_days, "exec_date": exec_days})
    cond = (
        (~pl.col("suspended").fill_null(False))
        & pl.col("close").is_not_null()
        & (pl.col("close") > 0)
        & pl.col(factor_col).is_not_null()
        & pl.col(factor_col).cast(pl.Float64).is_finite()
    )

    candidates = factor_df.join(day_map, on="trade_date", how="inner").filter(cond)
    candidates = filter_pit_st_rows(
        candidates,
        aux_stock_st_df=aux_stock_st_df,
        exclude_st=exclude_st,
        warnings_out=warnings_out,
    )
    if candidates.height == 0:
        return pl.DataFrame(schema=empty_schema)

    weight_pct = round(100.0 / k, 4)
    signals = (
        candidates.with_columns((pl.col(factor_col).cast(pl.Float64) * dir_sign).alias("score"))
        .sort(["exec_date", "score", "symbol"], descending=[False, True, False])
        .with_columns(pl.col("symbol").cum_count().over("exec_date").alias("_rank"))
        .filter(pl.col("_rank") <= k)
        .with_columns(
            pl.lit(weight_pct).alias("target_weight_pct"),
            pl.lit(None, dtype=pl.Float64).alias("max_price"),
        )
        .select(
            [
                pl.col("trade_date").alias("signal_date"),
                "exec_date",
                "symbol",
                "score",
                "target_weight_pct",
                "max_price",
            ]
        )
    )
    return signals


def _compute_equal_weight_benchmark_return(
    bars_df: Any,
    trading_days: Sequence[str],
) -> float | None:
    """基于后复权日收益率计算窗口内等权全市场基准累计收益率（%）。"""
    import polars as pl

    if bars_df is None or bars_df.height == 0 or len(trading_days) < 2:
        return None
    sub = (
        bars_df.filter(
            (pl.col("trade_date") >= trading_days[0])
            & (pl.col("trade_date") <= trading_days[-1])
        )
        .sort(["symbol", "trade_date"])
        .with_columns(
            pl.when(
                (~pl.col("suspended").fill_null(False))
                & pl.col("adj_close").is_not_null()
                & pl.col("adj_close").cast(pl.Float64).is_finite()
                & (pl.col("adj_close").cast(pl.Float64) > 0)
            )
            .then(pl.col("adj_close").cast(pl.Float64))
            .otherwise(None)
            .alias("_ac")
        )
        .with_columns(pl.col("_ac").shift(1).over("symbol").alias("_prev_ac"))
        .with_columns(
            pl.when(pl.col("_ac").is_not_null() & pl.col("_prev_ac").is_not_null() & (pl.col("_prev_ac") > 0))
            .then(pl.col("_ac") / pl.col("_prev_ac") - 1.0)
            .otherwise(None)
            .alias("_dret")
        )
        .filter(pl.col("_dret").is_not_null() & (pl.col("trade_date") > trading_days[0]))
        .group_by("trade_date")
        .agg(pl.col("_dret").mean().alias("_mkt_ret"))
        .sort("trade_date")
    )
    if sub.height == 0:
        return None
    nav = 1.0
    for r in sub["_mkt_ret"].to_list():
        if r is not None and math.isfinite(float(r)):
            nav *= 1.0 + float(r)
    return round((nav - 1.0) * 100.0, 4)


def run_oos_factor_backtest(
    panel: HistoryPanel,
    factor_df: Any,
    factor_col: str,
    window: SplitWindow,
    *,
    direction: int,
    top_k: int = 10,
    rebalance_every_n_days: int = 5,
    initial_cash_cents: int = DEFAULT_ACCOUNT_INITIAL_CASH_CENTS,
    fees: FeeConfig | None = None,
    execution_price_mode: str = "open",
    backend: str = "auto",
    exclude_st: bool = True,
) -> OosBacktestSummary:
    """复用 `backtest.run_panel_backtest` 在 Test(OOS) 窗口执行扣费组合回测验证。"""
    st_warnings: list[str] = []
    signals_df = build_factor_top_k_signals(
        factor_df,
        factor_col,
        window.trading_days,
        direction=direction,
        top_k=top_k,
        rebalance_every_n_days=rebalance_every_n_days,
        stock_metadata=panel.stock_metadata,
        aux_stock_st_df=panel.aux_tables.get("stock_st"),
        exclude_st=exclude_st,
        warnings_out=st_warnings,
    )
    fee_cfg = fees if fees is not None else FeeConfig()
    bt = run_panel_backtest(
        settings=None,
        panel=panel,
        start_date=window.start_date,
        end_date=window.end_date,
        signals_df=signals_df,
        rules=RebalanceRules(max_positions=max(1, int(top_k)), sell_not_in_target=True),
        execution_price_mode=execution_price_mode,
        initial_cash_cents=initial_cash_cents,
        fees=fee_cfg,
        backend=backend,
        strategy_id=f"research_{factor_col}",
        save=False,
    )
    bench_ret = _compute_equal_weight_benchmark_return(panel.bars_df, window.trading_days)
    excess_ret = (
        round(bt.metrics.total_return_pct - bench_ret, 4) if bench_ret is not None else None
    )
    fees_ratio_pct = (
        round(bt.metrics.total_fees_cents / bt.metrics.initial_cash_cents * 100.0, 4)
        if bt.metrics.initial_cash_cents > 0
        else 0.0
    )
    merged_warnings: list[str] = list(bt.coverage_warnings)
    for w in st_warnings:
        if w and w not in merged_warnings:
            merged_warnings.append(w)
    return OosBacktestSummary(
        backtest_id=bt.backtest_id,
        backend=bt.backend,
        start_date=bt.start_date,
        end_date=bt.end_date,
        top_k=max(1, int(top_k)),
        rebalance_every_n_days=max(1, int(rebalance_every_n_days)),
        total_return_pct=bt.metrics.total_return_pct,
        annualized_return_pct=bt.metrics.annualized_return_pct,
        benchmark_return_pct=bench_ret,
        excess_return_pct=excess_ret,
        max_drawdown_pct=bt.metrics.max_drawdown_pct,
        annualized_volatility_pct=bt.metrics.annualized_volatility_pct,
        sharpe_ratio=bt.metrics.sharpe_ratio,
        annualized_turnover_pct=bt.metrics.annualized_turnover_pct,
        filled_orders_count=bt.metrics.filled_orders_count,
        rejected_orders_count=bt.metrics.rejected_orders_count,
        total_fees_ratio_pct=fees_ratio_pct,
        has_delisted_stocks=bt.has_delisted_stocks,
        coverage_warnings=tuple(merged_warnings),
        bilateral_annualized_turnover_pct=bt.metrics.bilateral_annualized_turnover_pct,
        risk_free_rate_annual=bt.metrics.risk_free_rate_annual,
    )


def apply_oos_gates(
    train_metrics: SplitMetrics,
    valid_metrics: SplitMetrics,
    test_metrics: SplitMetrics,
    *,
    max_abs_corr_with_existing: float | None,
    most_correlated_factor: str | None,
    oos_backtest: OosBacktestSummary | None,
    gate: GateConfig,
    n_trials: int = 1,
    adjusted_p_override: float | None = None,
    effective_alpha_denom: int | None = None,
) -> tuple[list[GateCheck], bool, list[str], float | None, float, str]:
    """执行完整 OOS 防过拟合与多重检验晋级闸门，逐项产出清晰中文理由。"""
    trials = max(1, int(n_trials))
    checks: list[GateCheck] = []

    # 1. 三段有效覆盖率（绝不静默填零）
    for label, sp_m in (("Train", train_metrics), ("Valid", valid_metrics), ("Test(OOS)", test_metrics)):
        ok_cov = sp_m.coverage_ratio >= gate.min_coverage_ratio
        checks.append(
            GateCheck(
                name=f"coverage_{sp_m.split_name}",
                passed=ok_cov,
                actual=round(sp_m.coverage_ratio, 4),
                threshold=gate.min_coverage_ratio,
                reason=(
                    f"{label} 有效覆盖率 {sp_m.coverage_ratio:.2%}（有效 {sp_m.valid_factor_rows}/{sp_m.active_rows}，缺失 {sp_m.missing_factor_rows}）达到门槛 {gate.min_coverage_ratio:.2%}"
                    if ok_cov
                    else f"{label} 有效覆盖率仅 {sp_m.coverage_ratio:.2%}（缺失 {sp_m.missing_factor_rows}/{sp_m.active_rows}），低于最低覆盖率门槛 {gate.min_coverage_ratio:.2%}（严禁填零凑数）"
                ),
            )
        )

    # 2. Test(OOS) 有效评估交易日数
    ok_days = test_metrics.evaluated_days >= gate.min_evaluated_days
    checks.append(
        GateCheck(
            name="oos_evaluated_days",
            passed=ok_days,
            actual=test_metrics.evaluated_days,
            threshold=gate.min_evaluated_days,
            reason=(
                f"Test(OOS) 有效评估日 {test_metrics.evaluated_days} 日 >= 最低要求 {gate.min_evaluated_days} 日"
                if ok_days
                else f"Test(OOS) 有效评估日仅 {test_metrics.evaluated_days} 日，不足最低样本要求 {gate.min_evaluated_days} 日"
            ),
        )
    )

    # 3. Train 与 Test(OOS) 方向符号一致（防反转过拟合）
    tr_ic = train_metrics.rank_ic_mean
    va_ic = valid_metrics.rank_ic_mean
    te_ic = test_metrics.rank_ic_mean
    if gate.require_train_oos_sign_match:
        sign_ok = (
            tr_ic is not None
            and te_ic is not None
            and abs(tr_ic) > 1e-12
            and abs(te_ic) > 1e-12
            and (tr_ic * te_ic > 0)
        )
        checks.append(
            GateCheck(
                name="train_oos_sign_match",
                passed=sign_ok,
                actual=f"train={tr_ic}, test={te_ic}",
                threshold="same_sign",
                reason=(
                    f"Train RankIC({tr_ic:+.4f}) 与 Test(OOS) RankIC({te_ic:+.4f}) 方向一致"
                    if sign_ok and tr_ic is not None and te_ic is not None
                    else f"Train RankIC({tr_ic}) 与 Test(OOS) RankIC({te_ic}) 符号反转或缺失，判定存在样本外反转过拟合"
                ),
            )
        )

    if gate.require_valid_oos_sign_match:
        v_sign_ok = (
            va_ic is not None
            and te_ic is not None
            and abs(va_ic) > 1e-12
            and abs(te_ic) > 1e-12
            and (va_ic * te_ic > 0)
        )
        checks.append(
            GateCheck(
                name="valid_oos_sign_match",
                passed=v_sign_ok,
                actual=f"valid={va_ic}, test={te_ic}",
                threshold="same_sign",
                reason=(
                    f"Valid RankIC({va_ic:+.4f}) 与 Test(OOS) RankIC({te_ic:+.4f}) 方向一致"
                    if v_sign_ok and va_ic is not None and te_ic is not None
                    else f"Valid RankIC({va_ic}) 与 Test(OOS) RankIC({te_ic}) 方向不一致或缺失"
                ),
            )
        )

    # 4. OOS |RankIC|
    abs_ic = abs(te_ic) if te_ic is not None else None
    ok_ic = abs_ic is not None and abs_ic >= gate.min_oos_abs_rank_ic
    checks.append(
        GateCheck(
            name="oos_abs_rank_ic",
            passed=ok_ic,
            actual=round(abs_ic, 6) if abs_ic is not None else None,
            threshold=gate.min_oos_abs_rank_ic,
            reason=(
                f"Test(OOS) |RankIC|={abs_ic:.4f} >= 门槛 {gate.min_oos_abs_rank_ic:.4f}"
                if ok_ic and abs_ic is not None
                else f"Test(OOS) |RankIC|={abs_ic} 未达到门槛 {gate.min_oos_abs_rank_ic:.4f}"
            ),
        )
    )

    # 5. OOS |ICIR|
    abs_icir = abs(test_metrics.icir) if test_metrics.icir is not None else None
    ok_icir = abs_icir is not None and abs_icir >= gate.min_oos_abs_icir
    checks.append(
        GateCheck(
            name="oos_abs_icir",
            passed=ok_icir,
            actual=round(abs_icir, 6) if abs_icir is not None else None,
            threshold=gate.min_oos_abs_icir,
            reason=(
                f"Test(OOS) |ICIR|={abs_icir:.4f} >= 门槛 {gate.min_oos_abs_icir:.4f}"
                if ok_icir and abs_icir is not None
                else f"Test(OOS) |ICIR|={abs_icir} 未达到门槛 {gate.min_oos_abs_icir:.4f}"
            ),
        )
    )

    # 6. 多重检验 t-stat 惩罚（Bonferroni / Holm）
    df = max(1, test_metrics.evaluated_days - 1)
    denom = max(1, int(effective_alpha_denom if effective_alpha_denom is not None else trials))
    alpha_adj = gate.multiple_testing_alpha / denom
    t_crit_mt = student_t_critical(alpha_adj, df) if test_metrics.evaluated_days >= 2 else float("inf")
    req_t = round(max(gate.min_oos_t_stat_base, t_crit_mt), 4) if math.isfinite(t_crit_mt) else gate.min_oos_t_stat_base

    adj_p = (
        adjusted_p_override
        if adjusted_p_override is not None
        else bonferroni_adjust(test_metrics.rank_ic_p_value, trials)
    )
    abs_t = abs(test_metrics.rank_ic_t_stat) if test_metrics.rank_ic_t_stat is not None else None
    ok_mt = (
        abs_t is not None
        and adj_p is not None
        and abs_t >= req_t
        and adj_p <= gate.multiple_testing_alpha
    )
    nw_note = (
        f"（Newey-West HAC lag={test_metrics.newey_west_lag}）"
        if test_metrics.newey_west_lag > 0
        else ""
    )
    checks.append(
        GateCheck(
            name="multiple_testing_t_stat",
            passed=ok_mt,
            actual=round(abs_t, 4) if abs_t is not None else None,
            threshold=req_t,
            reason=(
                f"经 {gate.multiple_testing_method}（n_trials={trials}）多重检验校正后，"
                f"Test(OOS) |t|{nw_note}={abs_t:.3f} >= 校正门槛 {req_t:.3f} 且 p_adj={adj_p:.4g} <= {gate.multiple_testing_alpha}"
                if ok_mt and abs_t is not None and adj_p is not None
                else f"经 {gate.multiple_testing_method}（n_trials={trials}）多重检验惩罚后，"
                f"Test(OOS) |t|{nw_note}={abs_t}、p_adj={adj_p} 未满足 |t|>={req_t:.3f} 且 p_adj<={gate.multiple_testing_alpha}（过滤数据窥探假阳性）"
            ),
        )
    )

    # 7. 五分组单调性（按 Train 方向对齐）
    dir_mono = test_metrics.directional_monotonicity
    ok_mono = dir_mono is not None and dir_mono >= gate.min_abs_monotonicity
    checks.append(
        GateCheck(
            name="oos_monotonicity",
            passed=ok_mono,
            actual=dir_mono,
            threshold=gate.min_abs_monotonicity,
            reason=(
                f"Test(OOS) 同向五分组单调性 {dir_mono:+.4f} >= 门槛 {gate.min_abs_monotonicity:.2f}"
                if ok_mono and dir_mono is not None
                else f"Test(OOS) 同向五分组单调性 {dir_mono} 低于门槛 {gate.min_abs_monotonicity:.2f}"
            ),
        )
    )

    # 8. 跨年份 / 子期方向一致率
    cons = test_metrics.yearly_direction_consistency
    ok_cons = cons is not None and cons >= gate.min_yearly_consistency
    checks.append(
        GateCheck(
            name="oos_subperiod_consistency",
            passed=ok_cons,
            actual=cons,
            threshold=gate.min_yearly_consistency,
            reason=(
                f"Test(OOS) 跨年份/子期方向一致率 {cons:.2%} >= 门槛 {gate.min_yearly_consistency:.2%}"
                if ok_cons and cons is not None
                else f"Test(OOS) 跨年份/子期方向一致率 {cons} 低于门槛 {gate.min_yearly_consistency:.2%}"
            ),
        )
    )

    # 9. 与既有基线因子池最大绝对相关性上限（防重复堆料）
    if max_abs_corr_with_existing is not None:
        ok_corr = max_abs_corr_with_existing <= gate.max_abs_corr_with_existing
        checks.append(
            GateCheck(
                name="max_existing_correlation",
                passed=ok_corr,
                actual=max_abs_corr_with_existing,
                threshold=gate.max_abs_corr_with_existing,
                reason=(
                    f"与既有因子池最大绝对截面秩相关 {max_abs_corr_with_existing:.4f}（最相近: {most_correlated_factor}）<= 上限 {gate.max_abs_corr_with_existing:.2f}"
                    if ok_corr
                    else f"与既有因子 {most_correlated_factor} 绝对截面秩相关达 {max_abs_corr_with_existing:.4f}，超过上限 {gate.max_abs_corr_with_existing:.2f}（判定重复堆料）"
                ),
            )
        )
    else:
        checks.append(
            GateCheck(
                name="max_existing_correlation",
                passed=True,
                actual=None,
                threshold=gate.max_abs_corr_with_existing,
                reason="未配置或无可比对既有基线因子，相关性上限默认放行",
            )
        )

    # 10. OOS 扣费组合回测净收益 / 超额收益 / 换手率
    if oos_backtest is not None:
        ok_ret = oos_backtest.total_return_pct >= gate.min_oos_net_return_pct
        checks.append(
            GateCheck(
                name="oos_net_return",
                passed=ok_ret,
                actual=oos_backtest.total_return_pct,
                threshold=gate.min_oos_net_return_pct,
                reason=(
                    f"Test(OOS) 扣费回测净收益 {oos_backtest.total_return_pct:+.2f}%（超额 {oos_backtest.excess_return_pct}%，双边年化换手 {oos_backtest.bilateral_annualized_turnover_pct:.1f}% / 单边 {oos_backtest.annualized_turnover_pct:.1f}%）>= 门槛 {gate.min_oos_net_return_pct:+.2f}%"
                    if ok_ret
                    else f"Test(OOS) 扣费回测净收益 {oos_backtest.total_return_pct:+.2f}% 低于门槛 {gate.min_oos_net_return_pct:+.2f}%"
                ),
            )
        )
        if gate.min_oos_excess_return_pct is not None:
            ex_ret = oos_backtest.excess_return_pct
            ok_ex = ex_ret is not None and ex_ret >= gate.min_oos_excess_return_pct
            checks.append(
                GateCheck(
                    name="oos_excess_return",
                    passed=ok_ex,
                    actual=ex_ret,
                    threshold=gate.min_oos_excess_return_pct,
                    reason=(
                        f"Test(OOS) 扣费组合超额收益 {ex_ret:+.2f}% >= 门槛 {gate.min_oos_excess_return_pct:+.2f}%"
                        if ok_ex and ex_ret is not None
                        else f"Test(OOS) 扣费组合超额收益 {ex_ret} 低于门槛 {gate.min_oos_excess_return_pct:+.2f}%"
                    ),
                )
            )
        if gate.max_oos_annualized_turnover_pct is not None:
            ok_turn = oos_backtest.annualized_turnover_pct <= gate.max_oos_annualized_turnover_pct
            checks.append(
                GateCheck(
                    name="oos_turnover_cap",
                    passed=ok_turn,
                    actual=oos_backtest.annualized_turnover_pct,
                    threshold=gate.max_oos_annualized_turnover_pct,
                    reason=(
                        f"Test(OOS) 单边年化换手率 {oos_backtest.annualized_turnover_pct:.1f}%（双边 {oos_backtest.bilateral_annualized_turnover_pct:.1f}%）<= 上限 {gate.max_oos_annualized_turnover_pct:.1f}%"
                        if ok_turn
                        else f"Test(OOS) 单边年化换手率 {oos_backtest.annualized_turnover_pct:.1f}%（双边 {oos_backtest.bilateral_annualized_turnover_pct:.1f}%）超过上限 {gate.max_oos_annualized_turnover_pct:.1f}%"
                    ),
                )
            )

    passed = all(c.passed for c in checks)
    rejection_reasons = [c.reason for c in checks if not c.passed]
    if passed:
        summary = (
            f"通过全部 {len(checks)} 项样本外 OOS 防过拟合闸门："
            f"OOS RankIC={te_ic:+.4f}, ICIR={test_metrics.icir:+.4f}, "
            f"|t|={abs_t:.3f} (要求>={req_t:.3f}, n_trials={trials}), "
            f"单调性={dir_mono:+.2f}"
            + (
                f", 扣费净收益={oos_backtest.total_return_pct:+.2f}%"
                if oos_backtest is not None
                else ""
            )
        )
    else:
        summary = f"未通过样本外 OOS 闸门（淘汰项 {len(rejection_reasons)}/{len(checks)}）：" + "；".join(
            rejection_reasons[:3]
        )

    return checks, passed, rejection_reasons, adj_p, req_t, summary


def evaluate_factor_panel(
    panel: HistoryPanel,
    factor_df: Any,
    factor_col: str,
    split: TemporalSplit,
    *,
    name: str | None = None,
    hypothesis: str = "",
    formula_desc: str = "",
    gate: GateConfig | None = None,
    n_trials: int = 1,
    expected_direction: int | None = None,
    baseline_panel_df: Any | None = None,
    baseline_factor_cols: Sequence[str] | None = BASELINE_PRICE_VOLUME_FACTORS,
    forward_entry_mode: str = "next_open",
    run_oos_backtest: bool = True,
    portfolio_top_k: int = 10,
    rebalance_every_n_days: int | None = None,
    initial_cash_cents: int = DEFAULT_ACCOUNT_INITIAL_CASH_CENTS,
    fees: FeeConfig | None = None,
    execution_price_mode: str = "open",
    backend: str = "auto",
    exclude_st: bool = True,
    experiment_id: str | None = None,
    evaluated_at: datetime | None = None,
) -> FactorEvaluationResult:
    """对单个候选因子列执行完整 Train / Valid / Test(OOS) 多维评估与防过拟合判别。

    方向判定防泄漏：若未显式指定 `expected_direction`，方向严格仅由 Train 窗口 RankIC 符号决定，
    绝不偷看 Valid 或 Test(OOS) 决定方向！
    默认采用可交易次日开盘前向收益口径（`forward_entry_mode="next_open"`）与
    `lag = forward_horizon - 1` 的 Newey-West HAC 显著性检验。
    """
    validate_temporal_split(split, panel.trading_days if panel.trading_days else None)
    if forward_entry_mode not in VALID_FORWARD_ENTRY_MODES:
        raise ResearchError(
            f"forward_entry_mode 必须为 {VALID_FORWARD_ENTRY_MODES} 之一: {forward_entry_mode!r}"
        )
    eff_gate = gate if gate is not None else GateConfig()
    exp_id = experiment_id or make_experiment_id(factor_col)

    # 1. 严格在各切分内部独立计算前向收益标签，物理阻断跨界与跨 embargo 泄漏
    tr_labeled = compute_split_forward_returns(
        factor_df, split.train, split.forward_horizon, entry_mode=forward_entry_mode
    )
    va_labeled = compute_split_forward_returns(
        factor_df, split.valid, split.forward_horizon, entry_mode=forward_entry_mode
    )
    te_labeled = compute_split_forward_returns(
        factor_df, split.test, split.forward_horizon, entry_mode=forward_entry_mode
    )

    # 2. 方向严格仅由 Train 决定（或显式预设），再固定传入 Valid 与 Test(OOS)
    preset_dir = expected_direction if expected_direction in (-1, 1) else None
    train_metrics, train_dir = compute_split_metrics(
        tr_labeled,
        split.train,
        factor_col,
        direction=preset_dir,
        min_cross_section=eff_gate.min_cross_section,
        forward_horizon=split.forward_horizon,
    )
    valid_metrics, _ = compute_split_metrics(
        va_labeled,
        split.valid,
        factor_col,
        direction=train_dir,
        min_cross_section=eff_gate.min_cross_section,
        forward_horizon=split.forward_horizon,
    )
    test_metrics, _ = compute_split_metrics(
        te_labeled,
        split.test,
        factor_col,
        direction=train_dir,
        min_cross_section=eff_gate.min_cross_section,
        forward_horizon=split.forward_horizon,
    )

    # 3. 样本内（Train + Valid）与既有基线因子池最大绝对相关性
    max_corr: float | None = None
    most_corr_name: str | None = None
    existing_corrs: dict[str, float] = {}
    if baseline_factor_cols:
        base_df = (
            baseline_panel_df
            if baseline_panel_df is not None
            else compute_price_volume_panel(panel.bars_df)
        )
        in_sample_days = list(split.train.trading_days) + list(split.valid.trading_days)
        max_corr, most_corr_name, existing_corrs = compute_existing_factor_correlations(
            factor_df,
            factor_col,
            base_df,
            baseline_factor_cols,
            in_sample_dates=in_sample_days,
            min_cross_section=eff_gate.min_cross_section,
        )

    # 4. OOS 扣费组合回测验证（复用 Batch 2 Polars + Rust/Python 核）
    oos_bt: OosBacktestSummary | None = None
    if run_oos_backtest:
        reb_step = (
            max(1, int(rebalance_every_n_days))
            if rebalance_every_n_days is not None
            else split.forward_horizon
        )
        oos_bt = run_oos_factor_backtest(
            panel,
            factor_df,
            factor_col,
            split.test,
            direction=train_dir,
            top_k=portfolio_top_k,
            rebalance_every_n_days=reb_step,
            initial_cash_cents=initial_cash_cents,
            fees=fees,
            execution_price_mode=execution_price_mode,
            backend=backend,
            exclude_st=exclude_st,
        )

    # 5. 多重检验与 OOS 防过拟合晋级闸门
    checks, passed, rej_reasons, adj_p, req_t, summary = apply_oos_gates(
        train_metrics,
        valid_metrics,
        test_metrics,
        max_abs_corr_with_existing=max_corr,
        most_correlated_factor=most_corr_name,
        oos_backtest=oos_bt,
        gate=eff_gate,
        n_trials=n_trials,
    )

    return FactorEvaluationResult(
        experiment_id=exp_id,
        factor_id=factor_col,
        name=name or factor_col,
        hypothesis=hypothesis,
        formula_desc=formula_desc,
        forward_horizon=split.forward_horizon,
        embargo_days=split.embargo_days,
        n_trials=max(1, int(n_trials)),
        direction=train_dir,
        split=split,
        train_metrics=train_metrics,
        valid_metrics=valid_metrics,
        test_metrics=test_metrics,
        max_abs_corr_with_existing=max_corr,
        most_correlated_factor=most_corr_name,
        existing_factor_corrs=existing_corrs,
        multiple_testing_method=eff_gate.multiple_testing_method,
        adjusted_p_value=adj_p,
        required_abs_t_stat=req_t,
        oos_backtest=oos_bt,
        gate_checks=checks,
        passed=passed,
        status="passed" if passed else "rejected",
        rejection_reasons=rej_reasons,
        summary=summary,
        evaluated_at=evaluated_at or now_shanghai(),
        forward_entry_mode=forward_entry_mode,
    )
