"""正规单因子七步研究、正交化合成与 Top-N/Buffer 扣费回测流水线。

隔离与口径约束：
- 模块顶层严格零 `polars` / `pandas` 导入，所有 `import polars as pl` 均置于函数体内惰性加载；
- 标准初池默认锁死确认版口径（沪深主板+双创、PIT 非 ST、上市>=180日、非停牌、20日均额剔除后20%且>=3,000万、流通市值>=15亿且<=P90、三项硬排雷：180日重述冷却/质押>=50%/90日解禁>=20%）；
- 严禁静默填零：缺失值、停牌、零方差、零分母一律保持 `null` 并如实统计有效覆盖率；
- 仅由 Train 窗口盲定因子方向，绝不偷看 Valid / Test(OOS)；
- 默认复用 `backtest.engine.run_buffered_panel_backtest`（Top 50 / Buffer 150、不限行业 `max_per_industry=0`、1x/2x 滑点、对标 `H00852.CSI`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
import gc
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time as time_mod
from typing import Any, Callable, Mapping, Sequence

from backtest.data_feed import HistoryPanel, PITMemoryFetcher, load_history_panel
from backtest.engine import run_buffered_panel_backtest
from backtest.metrics import DEFAULT_RISK_FREE_RATE_ANNUAL
from backtest.polars_kernel import (
    attach_daily_metrics_and_turnover_20d,
    compute_price_volume_panel,
    join_pit_block_trades,
    join_pit_dragon_tiger,
    join_pit_equity_pledge,
    join_pit_financial_events,
    join_pit_holder_trade,
    join_pit_margin_trading,
    join_pit_market_flow,
    join_pit_share_float,
    join_pit_shareholder_count,
    join_pit_stock_st,
    join_pit_sw_industry,
    join_pit_top10_holders,
)
from backtest.rust_bridge import sequential_orthogonalize
from backtest.symbol_continuity import (
    detect_financial_restatement_cooldowns,
    exclude_financial_restatement_cooldown_rows,
)
from core.config import (
    DEFAULT_ACCOUNT_INITIAL_CASH_CENTS,
    DEFAULT_ACCOUNT_SLIPPAGE_BPS,
    Settings,
)
from core.market import SHANGHAI, now_shanghai
from factors.engine import compute_factors as compute_python_factors
from factors.preprocess import DEFAULT_MAD_N, DEFAULT_MAD_SCALE, _sequential_orthogonalize_py
from factors.registry import FactorRegistry, discover_factors
from ledger.account import FeeConfig
from research.diagnostics import compute_ic_decay, run_random_selection_baseline
from research.evaluator import (
    bonferroni_adjust,
    compute_existing_factor_correlations,
    compute_split_forward_returns,
    compute_split_metrics,
    spearman_rank_corr,
    student_t_critical,
)
from research.models import (
    IcDecayResult,
    ResearchError,
    SplitWindow,
    TemporalSplit,
)
from research.splits import build_temporal_split, validate_temporal_split
from research.store import (
    assert_isolated_research_path,
    count_total_trials,
    research_root,
    save_factor_study_record,
)

ALL_EXTENDED_AUX_DATASETS: tuple[str, ...] = (
    "daily_metrics",
    "financial_events",
    "shareholder_count",
    "top10_holders",
    "holder_trade",
    "equity_pledge",
    "share_float",
    "dragon_tiger",
    "margin_trading",
    "block_trades",
    "northbound_flow",
    "southbound_flow",
)

DEFAULT_ANCHOR_FACTORS: tuple[str, ...] = ("turnover_mean_20d",)
DEFAULT_STYLE_FACTORS: tuple[str, ...] = (
    "ret_5d",
    "ret_20d",
    "ma60_bias",
    "volatility_20d",
    "amount_mean_20d",
    "log_market_cap",
    "book_to_market",
    "momentum_12_1",
)
VERDICT_LABELS: dict[str, str] = {
    "pass": "合格留存（可入主因子候选池）",
    "filter_only": "仅适合作排雷过滤（空头有效 / 多头偏弱）",
    "watch": "观察待定（统计显著但存在摩擦/相关性或局部短板）",
    "reject": "淘汰（未达样本外显著或实战门槛）",
}

_SAFE_STUDY_ID_RE = re.compile(r"[^A-Za-z0-9_.\-]+")


def _is_finite(val: Any) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


@dataclass(frozen=True)
class UniverseSpec:
    """标准初池过滤规格（沪深主板+双创、非ST、上市>=180日、流动性/市值双门槛与三项硬排雷）。"""

    boards: tuple[str, ...] = ("60", "00", "30", "68")
    exclude_bj: bool = True
    min_listed_days: int = 180
    exclude_st: bool = True
    exclude_suspended: bool = True
    liquidity_window_days: int = 20
    liquidity_bottom_quantile: float = 0.20
    min_amount_mean_20d: float | None = 30_000_000.0
    min_float_mv: float | None = 1_500_000_000.0
    max_float_mv_quantile: float | None = 0.90
    restatement_cooldown_days: int = 180
    max_pledge_ratio_pct: float | None = 50.0
    max_unlock_ratio_90d_pct: float | None = 20.0

    def __post_init__(self) -> None:
        if isinstance(self.min_listed_days, bool) or int(self.min_listed_days) < 0:
            raise ResearchError(f"min_listed_days 必须为非负整数: {self.min_listed_days!r}")
        if isinstance(self.liquidity_window_days, bool) or int(self.liquidity_window_days) < 1:
            raise ResearchError(f"liquidity_window_days 必须 >= 1: {self.liquidity_window_days!r}")
        q_liq = float(self.liquidity_bottom_quantile)
        if not math.isfinite(q_liq) or q_liq < 0.0 or q_liq >= 1.0:
            raise ResearchError(f"liquidity_bottom_quantile 必须在 [0, 1) 内: {self.liquidity_bottom_quantile!r}")
        if self.min_amount_mean_20d is not None and (
            not _is_finite(self.min_amount_mean_20d) or float(self.min_amount_mean_20d) < 0.0
        ):
            raise ResearchError(f"min_amount_mean_20d 必须为非负有限数或 None: {self.min_amount_mean_20d!r}")
        if self.min_float_mv is not None and (not _is_finite(self.min_float_mv) or float(self.min_float_mv) < 0.0):
            raise ResearchError(f"min_float_mv 必须为非负有限数或 None: {self.min_float_mv!r}")
        if self.max_float_mv_quantile is not None:
            q_mv = float(self.max_float_mv_quantile)
            if not _is_finite(self.max_float_mv_quantile) or q_mv <= 0.0 or q_mv > 1.0:
                raise ResearchError(f"max_float_mv_quantile 必须在 (0, 1] 内或为 None: {self.max_float_mv_quantile!r}")
        if isinstance(self.restatement_cooldown_days, bool) or int(self.restatement_cooldown_days) < 0:
            raise ResearchError(f"restatement_cooldown_days 必须为非负整数: {self.restatement_cooldown_days!r}")
        if self.max_pledge_ratio_pct is not None and (
            not _is_finite(self.max_pledge_ratio_pct) or float(self.max_pledge_ratio_pct) <= 0.0
        ):
            raise ResearchError(f"max_pledge_ratio_pct 必须为正有限数或 None: {self.max_pledge_ratio_pct!r}")
        if self.max_unlock_ratio_90d_pct is not None and (
            not _is_finite(self.max_unlock_ratio_90d_pct) or float(self.max_unlock_ratio_90d_pct) <= 0.0
        ):
            raise ResearchError(f"max_unlock_ratio_90d_pct 必须为正有限数或 None: {self.max_unlock_ratio_90d_pct!r}")

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "boards": list(self.boards),
            "exclude_bj": self.exclude_bj,
            "min_listed_days": self.min_listed_days,
            "exclude_st": self.exclude_st,
            "exclude_suspended": self.exclude_suspended,
            "liquidity_window_days": self.liquidity_window_days,
            "liquidity_bottom_quantile": self.liquidity_bottom_quantile,
            "min_amount_mean_20d": self.min_amount_mean_20d,
            "min_float_mv": self.min_float_mv,
            "max_float_mv_quantile": self.max_float_mv_quantile,
            "restatement_cooldown_days": self.restatement_cooldown_days,
            "max_pledge_ratio_pct": self.max_pledge_ratio_pct,
            "max_unlock_ratio_90d_pct": self.max_unlock_ratio_90d_pct,
        }


@dataclass(frozen=True)
class PreprocessSpec:
    """每日横截面三步预处理规格（3×MAD -> 申万一级行业 + ln(total_mv) -> Z-Score）。"""

    winsorize_mad_n: float | None = DEFAULT_MAD_N
    mad_scale: float = DEFAULT_MAD_SCALE
    neutralize_industry: bool = True
    neutralize_size: bool = True
    industry_col: str = "sw_industry_code"
    mv_col: str = "total_mv"

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "winsorize_mad_n": self.winsorize_mad_n,
            "mad_scale": self.mad_scale,
            "neutralize_industry": self.neutralize_industry,
            "neutralize_size": self.neutralize_size,
            "industry_col": self.industry_col,
            "mv_col": self.mv_col,
        }


@dataclass(frozen=True)
class BufferedBacktestSpec:
    """纯多头扣费缓冲区回测规格（默认 Top 50 / Buffer 150、不限行业、对标 H00852.CSI）。"""

    top_n: int = 50
    buffer_size: int = 150
    max_per_industry: int = 0
    rebalance_every_n_days: int = 1
    execution_price_mode: str = "open"
    initial_cash_cents: int = DEFAULT_ACCOUNT_INITIAL_CASH_CENTS
    carry_pending_sells: bool = True
    backend: str = "auto"
    benchmarks: tuple[tuple[str, str], ...] = (
        ("H00852.CSI", "中证1000全收益"),
        ("000852.SH", "中证1000"),
    )
    slippage_multipliers: tuple[float, ...] = (1.0, 2.0)

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "top_n": self.top_n,
            "buffer_size": self.buffer_size,
            "max_per_industry": self.max_per_industry,
            "rebalance_every_n_days": self.rebalance_every_n_days,
            "execution_price_mode": self.execution_price_mode,
            "initial_cash_cents": self.initial_cash_cents,
            "carry_pending_sells": self.carry_pending_sells,
            "backend": self.backend,
            "benchmarks": [list(b) for b in self.benchmarks],
            "slippage_multipliers": list(self.slippage_multipliers),
        }


@dataclass(frozen=True)
class StudyGateConfig:
    """单因子七步复盘定性闸门配置（对齐单因子研究手册与防过度调参底线）。"""

    min_coverage_ratio: float = 0.60
    min_oos_abs_rank_ic: float = 0.02
    min_oos_abs_icir: float = 0.20
    min_oos_t_stat_base: float = 2.0
    multiple_testing_alpha: float = 0.05
    min_monotonicity_5: float = 0.60
    min_yearly_consistency: float = 0.50
    max_abs_corr_with_anchors: float = 0.70
    min_oos_1x_excess_ann_pct: float = 0.0
    min_oos_2x_excess_ann_pct: float = 0.0
    min_oos_1x_ir: float = 0.30
    max_oos_annualized_turnover_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "min_coverage_ratio": self.min_coverage_ratio,
            "min_oos_abs_rank_ic": self.min_oos_abs_rank_ic,
            "min_oos_abs_icir": self.min_oos_abs_icir,
            "min_oos_t_stat_base": self.min_oos_t_stat_base,
            "multiple_testing_alpha": self.multiple_testing_alpha,
            "min_monotonicity_5": self.min_monotonicity_5,
            "min_yearly_consistency": self.min_yearly_consistency,
            "max_abs_corr_with_anchors": self.max_abs_corr_with_anchors,
            "min_oos_1x_excess_ann_pct": self.min_oos_1x_excess_ann_pct,
            "min_oos_2x_excess_ann_pct": self.min_oos_2x_excess_ann_pct,
            "min_oos_1x_ir": self.min_oos_1x_ir,
            "max_oos_annualized_turnover_pct": self.max_oos_annualized_turnover_pct,
        }


@dataclass(frozen=True)
class QuantileGroupResult:
    """5 分组或 10 分组单调性与超初池收益检验结果。"""

    split_name: str
    horizon: int
    n_groups: int
    days: int
    direction: int
    group_mean_returns_pct: tuple[float, ...]
    group_excess_ew_pct: tuple[float, ...]
    group_beat_ew_rates: tuple[float, ...]
    monotonicity: float | None
    directional_monotonicity: float | None
    long_short_spread_pct: float | None
    directional_spread_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "split_name": self.split_name,
            "horizon": self.horizon,
            "n_groups": self.n_groups,
            "days": self.days,
            "direction": self.direction,
            "group_mean_returns_pct": list(self.group_mean_returns_pct),
            "group_excess_ew_pct": list(self.group_excess_ew_pct),
            "group_beat_ew_rates": list(self.group_beat_ew_rates),
            "monotonicity": self.monotonicity,
            "directional_monotonicity": self.directional_monotonicity,
            "long_short_spread_pct": self.long_short_spread_pct,
            "directional_spread_pct": self.directional_spread_pct,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantileGroupResult:
        """从字典还原 QuantileGroupResult。"""
        return cls(
            split_name=str(data["split_name"]),
            horizon=int(data["horizon"]),
            n_groups=int(data["n_groups"]),
            days=int(data.get("days", 0)),
            direction=int(data.get("direction", 1)),
            group_mean_returns_pct=tuple(float(v) for v in (data.get("group_mean_returns_pct") or ())),
            group_excess_ew_pct=tuple(float(v) for v in (data.get("group_excess_ew_pct") or ())),
            group_beat_ew_rates=tuple(float(v) for v in (data.get("group_beat_ew_rates") or ())),
            monotonicity=float(data["monotonicity"]) if _is_finite(data.get("monotonicity")) else None,
            directional_monotonicity=(
                float(data["directional_monotonicity"]) if _is_finite(data.get("directional_monotonicity")) else None
            ),
            long_short_spread_pct=(
                float(data["long_short_spread_pct"]) if _is_finite(data.get("long_short_spread_pct")) else None
            ),
            directional_spread_pct=(
                float(data["directional_spread_pct"]) if _is_finite(data.get("directional_spread_pct")) else None
            ),
        )


@dataclass(frozen=True)
class BufferedBacktestSummary:
    """单次 Top-N / Buffer-M 扣费回测脱敏摘要与行业集中度诊断。"""

    window_name: str
    slippage_mult: float
    slippage_bps: float
    start_date: str
    end_date: str
    trading_days: int
    total_return_pct: float
    annualized_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float | None
    annualized_turnover_pct: float
    bilateral_annualized_turnover_pct: float
    filled_orders_count: int
    rejected_orders_count: int
    benchmark_code: str
    benchmark_total_return_pct: float | None
    benchmark_annualized_return_pct: float | None
    excess_total_return_pct: float | None
    excess_annualized_return_pct: float | None
    information_ratio: float | None
    tracking_error_pct: float | None
    excess_max_drawdown_pct: float | None
    excess_max_drawdown_start: str | None
    excess_max_drawdown_end: str | None
    excess_win_rate_pct: float | None
    mean_max_industry_count: float
    p95_max_industry_count: int
    max_industry_count: int
    mean_top1_industry_pct: float
    yearly_breakdown: tuple[dict[str, Any], ...] = ()
    total_fees_ratio_pct: float = 0.0
    rejected_by_reason: dict[str, int] = field(default_factory=dict)
    price_benchmark_code: str | None = None
    price_benchmark_annualized_return_pct: float | None = None
    nav_curve: tuple[dict[str, Any], ...] = ()
    top_n: int | None = None
    buffer_size: int | None = None
    max_drawdown_start: str | None = None
    max_drawdown_end: str | None = None
    annualized_volatility_pct: float | None = None
    calmar_ratio: float | None = None
    win_rate_pct: float | None = None
    profit_loss_ratio: float | None = None
    sortino_ratio: float | None = None
    max_underwater_days: int | None = None
    excess_calmar_ratio: float | None = None
    excess_max_underwater_days: int | None = None
    excess_profit_loss_ratio: float | None = None
    monthly_excess_win_rate_pct: float | None = None
    monthly_breakdown: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "window_name": self.window_name,
            "slippage_mult": self.slippage_mult,
            "slippage_bps": self.slippage_bps,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "trading_days": self.trading_days,
            "total_return_pct": self.total_return_pct,
            "annualized_return_pct": self.annualized_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "max_drawdown_start": self.max_drawdown_start,
            "max_drawdown_end": self.max_drawdown_end,
            "annualized_volatility_pct": self.annualized_volatility_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "max_underwater_days": self.max_underwater_days,
            "win_rate_pct": self.win_rate_pct,
            "profit_loss_ratio": self.profit_loss_ratio,
            "annualized_turnover_pct": self.annualized_turnover_pct,
            "bilateral_annualized_turnover_pct": self.bilateral_annualized_turnover_pct,
            "filled_orders_count": self.filled_orders_count,
            "rejected_orders_count": self.rejected_orders_count,
            "total_fees_ratio_pct": self.total_fees_ratio_pct,
            "rejected_by_reason": dict(self.rejected_by_reason),
            "benchmark_code": self.benchmark_code,
            "benchmark_total_return_pct": self.benchmark_total_return_pct,
            "benchmark_annualized_return_pct": self.benchmark_annualized_return_pct,
            "price_benchmark_code": self.price_benchmark_code,
            "price_benchmark_annualized_return_pct": self.price_benchmark_annualized_return_pct,
            "excess_total_return_pct": self.excess_total_return_pct,
            "excess_annualized_return_pct": self.excess_annualized_return_pct,
            "information_ratio": self.information_ratio,
            "tracking_error_pct": self.tracking_error_pct,
            "excess_max_drawdown_pct": self.excess_max_drawdown_pct,
            "excess_max_drawdown_start": self.excess_max_drawdown_start,
            "excess_max_drawdown_end": self.excess_max_drawdown_end,
            "excess_calmar_ratio": self.excess_calmar_ratio,
            "excess_max_underwater_days": self.excess_max_underwater_days,
            "excess_win_rate_pct": self.excess_win_rate_pct,
            "excess_profit_loss_ratio": self.excess_profit_loss_ratio,
            "monthly_excess_win_rate_pct": self.monthly_excess_win_rate_pct,
            "mean_max_industry_count": self.mean_max_industry_count,
            "p95_max_industry_count": self.p95_max_industry_count,
            "max_industry_count": self.max_industry_count,
            "mean_top1_industry_pct": self.mean_top1_industry_pct,
            "yearly_breakdown": list(self.yearly_breakdown),
            "monthly_breakdown": list(self.monthly_breakdown),
            "nav_curve": list(self.nav_curve),
            "top_n": self.top_n,
            "buffer_size": self.buffer_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BufferedBacktestSummary:
        """从字典还原 BufferedBacktestSummary（兼容历史缺新字段 JSON）。"""
        return cls(
            window_name=str(data["window_name"]),
            slippage_mult=float(data["slippage_mult"]),
            slippage_bps=float(data["slippage_bps"]),
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            trading_days=int(data["trading_days"]),
            total_return_pct=float(data["total_return_pct"]),
            annualized_return_pct=float(data["annualized_return_pct"]),
            max_drawdown_pct=float(data["max_drawdown_pct"]),
            sharpe_ratio=float(data["sharpe_ratio"]) if _is_finite(data.get("sharpe_ratio")) else None,
            annualized_turnover_pct=float(data["annualized_turnover_pct"]),
            bilateral_annualized_turnover_pct=float(data["bilateral_annualized_turnover_pct"]),
            filled_orders_count=int(data["filled_orders_count"]),
            rejected_orders_count=int(data["rejected_orders_count"]),
            benchmark_code=str(data["benchmark_code"]),
            benchmark_total_return_pct=(
                float(data["benchmark_total_return_pct"]) if _is_finite(data.get("benchmark_total_return_pct")) else None
            ),
            benchmark_annualized_return_pct=(
                float(data["benchmark_annualized_return_pct"])
                if _is_finite(data.get("benchmark_annualized_return_pct"))
                else None
            ),
            excess_total_return_pct=(
                float(data["excess_total_return_pct"]) if _is_finite(data.get("excess_total_return_pct")) else None
            ),
            excess_annualized_return_pct=(
                float(data["excess_annualized_return_pct"])
                if _is_finite(data.get("excess_annualized_return_pct"))
                else None
            ),
            information_ratio=float(data["information_ratio"]) if _is_finite(data.get("information_ratio")) else None,
            tracking_error_pct=(
                float(data["tracking_error_pct"]) if _is_finite(data.get("tracking_error_pct")) else None
            ),
            excess_max_drawdown_pct=(
                float(data["excess_max_drawdown_pct"]) if _is_finite(data.get("excess_max_drawdown_pct")) else None
            ),
            excess_max_drawdown_start=data.get("excess_max_drawdown_start"),
            excess_max_drawdown_end=data.get("excess_max_drawdown_end"),
            excess_win_rate_pct=(
                float(data["excess_win_rate_pct"]) if _is_finite(data.get("excess_win_rate_pct")) else None
            ),
            mean_max_industry_count=float(data.get("mean_max_industry_count", 0.0)),
            p95_max_industry_count=int(data.get("p95_max_industry_count", 0)),
            max_industry_count=int(data.get("max_industry_count", 0)),
            mean_top1_industry_pct=float(data.get("mean_top1_industry_pct", 0.0)),
            yearly_breakdown=tuple(dict(r) for r in (data.get("yearly_breakdown") or ())),
            total_fees_ratio_pct=float(data.get("total_fees_ratio_pct", 0.0)),
            rejected_by_reason={
                str(k): int(v) for k, v in (data.get("rejected_by_reason") or {}).items()
            },
            price_benchmark_code=data.get("price_benchmark_code"),
            price_benchmark_annualized_return_pct=(
                float(data["price_benchmark_annualized_return_pct"])
                if _is_finite(data.get("price_benchmark_annualized_return_pct"))
                else None
            ),
            nav_curve=tuple(dict(p) for p in (data.get("nav_curve") or ())),
            top_n=int(data["top_n"]) if data.get("top_n") is not None else None,
            buffer_size=int(data["buffer_size"]) if data.get("buffer_size") is not None else None,
            max_drawdown_start=data.get("max_drawdown_start"),
            max_drawdown_end=data.get("max_drawdown_end"),
            annualized_volatility_pct=(
                float(data["annualized_volatility_pct"])
                if _is_finite(data.get("annualized_volatility_pct"))
                else None
            ),
            calmar_ratio=float(data["calmar_ratio"]) if _is_finite(data.get("calmar_ratio")) else None,
            win_rate_pct=float(data["win_rate_pct"]) if _is_finite(data.get("win_rate_pct")) else None,
            profit_loss_ratio=(
                float(data["profit_loss_ratio"]) if _is_finite(data.get("profit_loss_ratio")) else None
            ),
            sortino_ratio=float(data["sortino_ratio"]) if _is_finite(data.get("sortino_ratio")) else None,
            max_underwater_days=(
                int(data["max_underwater_days"])
                if data.get("max_underwater_days") is not None and not isinstance(data.get("max_underwater_days"), bool)
                else None
            ),
            excess_calmar_ratio=(
                float(data["excess_calmar_ratio"]) if _is_finite(data.get("excess_calmar_ratio")) else None
            ),
            excess_max_underwater_days=(
                int(data["excess_max_underwater_days"])
                if data.get("excess_max_underwater_days") is not None
                and not isinstance(data.get("excess_max_underwater_days"), bool)
                else None
            ),
            excess_profit_loss_ratio=(
                float(data["excess_profit_loss_ratio"])
                if _is_finite(data.get("excess_profit_loss_ratio"))
                else None
            ),
            monthly_excess_win_rate_pct=(
                float(data["monthly_excess_win_rate_pct"])
                if _is_finite(data.get("monthly_excess_win_rate_pct"))
                else None
            ),
            monthly_breakdown=tuple(dict(r) for r in (data.get("monthly_breakdown") or ())),
        )


@dataclass(frozen=True)
class SingleFactorStudyResult:
    """完整单因子 7 步研究报告对象。"""

    study_id: str
    factor_id: str
    evaluated_col: str
    direction: int
    direction_h5: int
    preprocessed: bool
    universe_spec: dict[str, Any]
    preprocess_spec: dict[str, Any]
    backtest_spec: dict[str, Any]
    split: TemporalSplit
    universe_rows: int
    universe_trading_days: int
    raw_coverage_by_split: dict[str, float]
    clean_coverage_by_split: dict[str, float]
    ic_decay_by_split: dict[str, IcDecayResult]
    yearly_ic_by_horizon: dict[int, list[dict[str, Any]]]
    quantiles_5: dict[str, dict[int, QuantileGroupResult]]
    quantiles_10: dict[str, dict[int, QuantileGroupResult]]
    backtests: tuple[BufferedBacktestSummary, ...]
    warnings: tuple[str, ...]
    created_at: datetime
    elapsed_sec: float
    factor_meta: dict[str, Any] = field(default_factory=dict)
    preprocess_diagnostics: dict[str, Any] = field(default_factory=dict)
    signal_turnover: dict[str, Any] = field(default_factory=dict)
    correlations: dict[str, Any] = field(default_factory=dict)
    daily_ic_series: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    quantile_nav_series: dict[str, Any] = field(default_factory=dict)
    long_short_attribution: dict[str, Any] = field(default_factory=dict)
    neighbor_backtests: tuple[BufferedBacktestSummary, ...] = ()
    random_baseline: dict[str, Any] | None = None
    n_trials: int = 1
    multiple_testing_method: str = "bonferroni"
    adjusted_p_value: float | None = None
    required_abs_t_stat: float = 2.0
    gate_checks: tuple[dict[str, Any], ...] = ()
    verdict: str = "reject"
    verdict_label: str = VERDICT_LABELS["reject"]
    verdict_summary: str = ""
    limitations: tuple[str, ...] = ()
    has_delisted_stocks: bool = False

    def to_dict(self) -> dict[str, Any]:
        """序列化为脱敏 JSON 字典。"""
        return {
            "study_id": self.study_id,
            "factor_id": self.factor_id,
            "evaluated_col": self.evaluated_col,
            "direction": self.direction,
            "direction_h5": self.direction_h5,
            "preprocessed": self.preprocessed,
            "factor_meta": dict(self.factor_meta),
            "universe_spec": dict(self.universe_spec),
            "preprocess_spec": dict(self.preprocess_spec),
            "backtest_spec": dict(self.backtest_spec),
            "split": self.split.to_dict(),
            "universe_rows": self.universe_rows,
            "universe_trading_days": self.universe_trading_days,
            "has_delisted_stocks": self.has_delisted_stocks,
            "raw_coverage_by_split": dict(self.raw_coverage_by_split),
            "clean_coverage_by_split": dict(self.clean_coverage_by_split),
            "preprocess_diagnostics": dict(self.preprocess_diagnostics),
            "signal_turnover": dict(self.signal_turnover),
            "correlations": dict(self.correlations),
            "ic_decay_by_split": {k: v.to_dict() for k, v in self.ic_decay_by_split.items()},
            "yearly_ic_by_horizon": {str(h): rows for h, rows in self.yearly_ic_by_horizon.items()},
            "daily_ic_series": {str(k): list(v) for k, v in self.daily_ic_series.items()},
            "quantiles_5": {
                sp: {str(h): q.to_dict() for h, q in hm.items()} for sp, hm in self.quantiles_5.items()
            },
            "quantiles_10": {
                sp: {str(h): q.to_dict() for h, q in hm.items()} for sp, hm in self.quantiles_10.items()
            },
            "quantile_nav_series": dict(self.quantile_nav_series),
            "long_short_attribution": dict(self.long_short_attribution),
            "backtests": [b.to_dict() for b in self.backtests],
            "neighbor_backtests": [b.to_dict() for b in self.neighbor_backtests],
            "random_baseline": dict(self.random_baseline) if self.random_baseline is not None else None,
            "n_trials": self.n_trials,
            "multiple_testing_method": self.multiple_testing_method,
            "adjusted_p_value": self.adjusted_p_value,
            "required_abs_t_stat": self.required_abs_t_stat,
            "gate_checks": [dict(c) for c in self.gate_checks],
            "verdict": self.verdict,
            "verdict_label": self.verdict_label,
            "verdict_summary": self.verdict_summary,
            "limitations": list(self.limitations),
            "warnings": list(self.warnings),
            "created_at": self.created_at.isoformat(),
            "elapsed_sec": self.elapsed_sec,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SingleFactorStudyResult:
        """从字典还原 SingleFactorStudyResult（完全兼容历史旧版 JSON）。"""
        ic_decay = {
            str(k): IcDecayResult.from_dict(v)
            for k, v in (data.get("ic_decay_by_split") or {}).items()
            if isinstance(v, dict)
        }
        yearly_ic = {
            int(k): [dict(r) for r in rows]
            for k, rows in (data.get("yearly_ic_by_horizon") or {}).items()
            if isinstance(rows, list)
        }
        q5 = {
            str(sp): {int(h): QuantileGroupResult.from_dict(qd) for h, qd in hm.items()}
            for sp, hm in (data.get("quantiles_5") or {}).items()
            if isinstance(hm, dict)
        }
        q10 = {
            str(sp): {int(h): QuantileGroupResult.from_dict(qd) for h, qd in hm.items()}
            for sp, hm in (data.get("quantiles_10") or {}).items()
            if isinstance(hm, dict)
        }
        raw_created = data.get("created_at")
        created_dt = (
            datetime.fromisoformat(str(raw_created))
            if raw_created
            else now_shanghai()
        )
        verdict = str(data.get("verdict") or "unrated")
        verdict_label = str(data.get("verdict_label") or VERDICT_LABELS.get(verdict, "未定级"))
        return cls(
            study_id=str(data["study_id"]),
            factor_id=str(data["factor_id"]),
            evaluated_col=str(data.get("evaluated_col") or data["factor_id"]),
            direction=int(data.get("direction", 1)),
            direction_h5=int(data.get("direction_h5", data.get("direction", 1))),
            preprocessed=bool(data.get("preprocessed", True)),
            universe_spec=dict(data.get("universe_spec") or {}),
            preprocess_spec=dict(data.get("preprocess_spec") or {}),
            backtest_spec=dict(data.get("backtest_spec") or {}),
            split=TemporalSplit.from_dict(data["split"]),
            universe_rows=int(data.get("universe_rows", 0)),
            universe_trading_days=int(data.get("universe_trading_days", 0)),
            raw_coverage_by_split={
                str(k): float(v) for k, v in (data.get("raw_coverage_by_split") or {}).items()
            },
            clean_coverage_by_split={
                str(k): float(v) for k, v in (data.get("clean_coverage_by_split") or {}).items()
            },
            ic_decay_by_split=ic_decay,
            yearly_ic_by_horizon=yearly_ic,
            quantiles_5=q5,
            quantiles_10=q10,
            backtests=tuple(BufferedBacktestSummary.from_dict(b) for b in (data.get("backtests") or ())),
            warnings=tuple(str(w) for w in (data.get("warnings") or ())),
            created_at=created_dt,
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
            factor_meta=dict(data.get("factor_meta") or {}),
            preprocess_diagnostics=dict(data.get("preprocess_diagnostics") or {}),
            signal_turnover=dict(data.get("signal_turnover") or {}),
            correlations=dict(data.get("correlations") or {}),
            daily_ic_series={
                str(k): [dict(p) for p in v]
                for k, v in (data.get("daily_ic_series") or {}).items()
                if isinstance(v, list)
            },
            quantile_nav_series=dict(data.get("quantile_nav_series") or {}),
            long_short_attribution=dict(data.get("long_short_attribution") or {}),
            neighbor_backtests=tuple(
                BufferedBacktestSummary.from_dict(b) for b in (data.get("neighbor_backtests") or ())
            ),
            random_baseline=(
                dict(data["random_baseline"]) if isinstance(data.get("random_baseline"), dict) else None
            ),
            n_trials=max(1, int(data.get("n_trials", 1))),
            multiple_testing_method=str(data.get("multiple_testing_method", "bonferroni")),
            adjusted_p_value=(
                float(data["adjusted_p_value"]) if _is_finite(data.get("adjusted_p_value")) else None
            ),
            required_abs_t_stat=float(data.get("required_abs_t_stat", 2.0)),
            gate_checks=tuple(dict(c) for c in (data.get("gate_checks") or ())),
            verdict=verdict,
            verdict_label=verdict_label,
            verdict_summary=str(data.get("verdict_summary") or ""),
            limitations=tuple(str(x) for x in (data.get("limitations") or ())),
            has_delisted_stocks=bool(data.get("has_delisted_stocks", False)),
        )

    def format_summary(self) -> str:
        """渲染中文单因子七步研究简报。"""
        u_map = self.universe_spec or {}
        amt_floor = u_map.get("min_amount_mean_20d")
        amt_part = f"且>={float(amt_floor) / 1e4:.0f}万" if amt_floor else ""
        fmv_lo = u_map.get("min_float_mv")
        fmv_hi_q = u_map.get("max_float_mv_quantile")
        mv_parts: list[str] = []
        if fmv_lo:
            mv_parts.append(f">={float(fmv_lo) / 1e8:g}亿")
        if fmv_hi_q is not None and 0.0 < float(fmv_hi_q) < 1.0:
            mv_parts.append(f"<=P{int(round(float(fmv_hi_q) * 100))}")
        mv_str = f"流通市值{''.join(mv_parts)}" if mv_parts else "流通市值不限"
        blk_parts: list[str] = []
        if int(u_map.get("restatement_cooldown_days", 0) or 0) > 0:
            blk_parts.append(f"重述{int(u_map['restatement_cooldown_days'])}d")
        if u_map.get("max_pledge_ratio_pct") is not None:
            blk_parts.append(f"质押>={float(u_map['max_pledge_ratio_pct']):g}%")
        if u_map.get("max_unlock_ratio_90d_pct") is not None:
            blk_parts.append(f"90d解禁>={float(u_map['max_unlock_ratio_90d_pct']):g}%")
        blk_str = "/".join(blk_parts) if blk_parts else "无"
        boards_str = "/".join(str(b) for b in u_map.get("boards", ()))
        liq_w_val = int(u_map.get("liquidity_window_days", 20))
        liq_q_pct = int(round(float(u_map.get("liquidity_bottom_quantile", 0.0)) * 100))
        lines = [
            f"=== 单因子七步研究报告: {self.factor_id} ({self.evaluated_col}) ===",
            f"- 样本初池: {self.universe_rows:,} 行 / {self.universe_trading_days} 个交易日 | 耗时: {self.elapsed_sec:.2f}s",
            f"- 初池口径: 板块({boards_str}) | 上市>={int(u_map.get('min_listed_days', 0))}d | "
            f"{liq_w_val}d均额去后{liq_q_pct}%{amt_part} | {mv_str} | 排雷({blk_str})",
            f"- Train 盲定方向: H20={self.direction:+d} (H5={self.direction_h5:+d}) | "
            f"预处理: {'3×MAD+申万一级行业+ln(总市值)+ZScore' if self.preprocessed else '原始截面'}",
            f"- 有效覆盖率(raw -> clean): Train {self.raw_coverage_by_split.get('train', 0):.1%}->{self.clean_coverage_by_split.get('train', 0):.1%} | "
            f"Valid {self.raw_coverage_by_split.get('valid', 0):.1%}->{self.clean_coverage_by_split.get('valid', 0):.1%} | "
            f"Test {self.raw_coverage_by_split.get('test', 0):.1%}->{self.clean_coverage_by_split.get('test', 0):.1%}",
            "",
            "[第 4–5 步] RankIC / ICIR / Newey-West t_nw / IC 衰减 (next_open 口径):",
        ]
        for sp_name in ("train", "valid", "test"):
            dec = self.ic_decay_by_split.get(sp_name)
            if dec is None:
                continue
            pts = " | ".join(
                f"H{p.horizon:02d}: IC={p.rank_ic_mean:+.4f} IR={p.icir:+.3f} t_nw={p.rank_ic_t_stat:+.2f}"
                if (p.rank_ic_mean is not None and p.icir is not None and p.rank_ic_t_stat is not None)
                else f"H{p.horizon:02d}: N/A"
                for p in dec.points
            )
            lines.append(f"  [{sp_name.upper():5s} {dec.start_date}..{dec.end_date}] {pts}")

        lines.append("")
        lines.append(f"[第 6 步] 五分组与十分组单调性 (按纯净因子升序分Q1/D01低值→Q5/D10高值，做多方向={self.direction:+d}，期均收益 %):")
        for sp_name in ("train", "valid", "test"):
            q5_map = self.quantiles_5.get(sp_name, {})
            for h in sorted(q5_map):
                q5 = q5_map[h]
                g_str = " ".join(f"Q{i+1}={v:+.3f}%" for i, v in enumerate(q5.group_mean_returns_pct))
                sp_s = f"{q5.directional_spread_pct:+.3f}%" if q5.directional_spread_pct is not None else "N/A"
                mo_s = f"{q5.directional_monotonicity:+.3f}" if q5.directional_monotonicity is not None else "N/A"
                lines.append(f"  [{sp_name.upper():5s} H{h:02d}d 5组] {g_str} | 多空={sp_s} | 单调性={mo_s}")
            q10_map = self.quantiles_10.get(sp_name, {})
            for h in sorted(q10_map):
                q10 = q10_map[h]
                if len(q10.group_excess_ew_pct) >= 10:
                    mo10 = f"{q10.directional_monotonicity:+.3f}" if q10.directional_monotonicity is not None else "N/A"
                    lines.append(
                        f"  [{sp_name.upper():5s} H{h:02d}d 10组超初池] "
                        f"D01={q10.group_excess_ew_pct[0]:+.3f}%({q10.group_beat_ew_rates[0]*100:.0f}%赢) "
                        f"D02={q10.group_excess_ew_pct[1]:+.3f}% ... "
                        f"D09={q10.group_excess_ew_pct[8]:+.3f}% "
                        f"D10={q10.group_excess_ew_pct[9]:+.3f}%({q10.group_beat_ew_rates[9]*100:.0f}%赢) | 单调性={mo10}"
                    )

        if self.backtests:
            lines.append("")
            lines.append("[第 7 步] 纯多头扣费回测 (Top N / Buffer M, 对标中证1000全收益 H00852.CSI):")
            for bt in self.backtests:
                ex_ann = f"{bt.excess_annualized_return_pct:+.2f}%" if bt.excess_annualized_return_pct is not None else "N/A"
                ir_s = f"{bt.information_ratio:+.3f}" if bt.information_ratio is not None else "N/A"
                ex_dd = (
                    f"{bt.excess_max_drawdown_pct:.2f}%({bt.excess_max_drawdown_start}..{bt.excess_max_drawdown_end})"
                    if bt.excess_max_drawdown_pct is not None
                    else "N/A"
                )
                sh_s = f"{bt.sharpe_ratio:+.2f}" if bt.sharpe_ratio is not None else "N/A"
                lines.append(
                    f"  [{bt.window_name:<4s} {bt.slippage_mult:.0f}x滑点 {bt.start_date}..{bt.end_date}] "
                    f"年化={bt.annualized_return_pct:+.2f}% 夏普={sh_s} 回撤={bt.max_drawdown_pct:.2f}% "
                    f"单边换手={bt.annualized_turnover_pct:.1f}% | 超额年化={ex_ann} IR={ir_s} 超额回撤={ex_dd} | "
                    f"单行业均值={bt.mean_max_industry_count}只(最高{bt.max_industry_count}只, 占{bt.mean_top1_industry_pct:.1f}%)"
                )
                if bt.yearly_breakdown:
                    yr_s = " | ".join(
                        f"{yr['year']}:{yr['excess_pct']:+.1f}%(IR{yr['ir']:+.2f})" for yr in bt.yearly_breakdown
                    )
                    lines.append(f"    分年超额: {yr_s}")

        if self.correlations:
            max_anc = self.correlations.get("max_abs_corr_with_anchors")
            most_anc = self.correlations.get("most_correlated_anchor")
            max_sty = self.correlations.get("max_abs_corr_with_styles")
            most_sty = self.correlations.get("most_correlated_style")
            corr_parts: list[str] = []
            if max_anc is not None:
                corr_parts.append(f"主因子最大|相关|={float(max_anc):.3f}({most_anc})")
            if max_sty is not None:
                corr_parts.append(f"基础风格最大|相关|={float(max_sty):.3f}({most_sty})")
            if corr_parts:
                lines.append("")
                lines.append("[相关性排重] " + " | ".join(corr_parts))

        if self.verdict_summary:
            lines.append("")
            lines.append(f"[定性结论] {self.verdict_label} (n_trials={self.n_trials}): {self.verdict_summary}")

        if self.warnings:
            lines.append("")
            lines.append("告警:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        return "\n".join(lines)


def _resolve_aux_list(attach_datasets: str | Sequence[str] | None, *, include_daily_metrics: bool = True) -> list[str]:
    base = ["stock_st", "sw_industry", "stock_list_full", "board_index_bars"]
    if attach_datasets is None:
        extras: list[str] = []
    elif isinstance(attach_datasets, str):
        norm = attach_datasets.strip().lower()
        if norm == "all":
            extras = list(ALL_EXTENDED_AUX_DATASETS)
        elif norm:
            extras = [seg.strip() for seg in attach_datasets.split(",") if seg.strip()]
        else:
            extras = []
    else:
        extras = [str(ds).strip() for ds in attach_datasets if str(ds).strip()]

    normed_extras: list[str] = []
    for ds in extras:
        if ds == "financial_ttm":
            normed_extras.append("financial_events")
        else:
            normed_extras.append(ds)
    if include_daily_metrics and "daily_metrics" not in normed_extras:
        normed_extras.insert(0, "daily_metrics")
    return list(dict.fromkeys([*base, *normed_extras]))


def build_standard_universe(
    settings: Settings | None = None,
    *,
    panel: HistoryPanel | None = None,
    start_date: str | date | None = "2015-01-01",
    end_date: str | date | None = None,
    spec: UniverseSpec | None = None,
    attach_datasets: str | Sequence[str] | None = ("daily_metrics",),
    include_public_pv: bool = True,
) -> tuple[HistoryPanel, Any]:
    """构建标准研究初池（流动性/流通市值双门槛 + 三项极粗颗粒度硬排雷 + 按需挂载扩展 PIT 表）。"""
    import polars as pl
    from data.fields import parse_iso_date

    s_iso = parse_iso_date(start_date, "start_date").isoformat() if start_date is not None else None
    e_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None

    eff_spec = spec or UniverseSpec()
    req_aux = _resolve_aux_list(attach_datasets, include_daily_metrics=True)
    load_aux_list = list(req_aux)
    if int(eff_spec.restatement_cooldown_days) > 0 and "financial_events" not in load_aux_list:
        load_aux_list.append("financial_events")
    if eff_spec.max_pledge_ratio_pct is not None and "equity_pledge" not in load_aux_list:
        load_aux_list.append("equity_pledge")
    if eff_spec.max_unlock_ratio_90d_pct is not None and "share_float" not in load_aux_list:
        load_aux_list.append("share_float")

    if panel is not None:
        hist_panel = panel
    else:
        if settings is None:
            raise ResearchError("未传入 panel 时必须提供 settings")
        hist_panel = load_history_panel(
            settings,
            start_date=s_iso,
            end_date=e_iso,
            warmup_calendar_days=400,
            load_aux=load_aux_list,
        )

    bars_df = hist_panel.bars_df
    if bars_df is None or bars_df.height == 0:
        raise ResearchError("历史日线面板为空，无法构建标准初池")

    # 1. 板块筛选（沪深主板+创业板+科创板，排除北交所）
    cond = pl.lit(True)
    if eff_spec.exclude_bj:
        cond = cond & (~pl.col("symbol").cast(pl.String).str.ends_with(".BJ"))
    if eff_spec.boards:
        cond = cond & pl.col("symbol").cast(pl.String).str.slice(0, 2).is_in(list(eff_spec.boards))
    df = bars_df.filter(cond)

    if eff_spec.exclude_suspended:
        df = df.filter(
            (~pl.col("suspended").fill_null(False))
            & pl.col("close").is_not_null()
            & (pl.col("close").cast(pl.Float64) > 0.0)
        )
    df = df.sort(["symbol", "trade_date"])

    # 2. 先在连续活跃日线上算滚动成交额与公开量价因子，再按日期与上市时长过滤
    liq_w = max(1, int(eff_spec.liquidity_window_days))
    if include_public_pv:
        df = compute_price_volume_panel(df)
    if liq_w != 20 or "amount_mean_20d" not in df.columns:
        amt_col = f"_liq_amt_mean_{liq_w}"
        df = df.with_columns(
            pl.col("amount").cast(pl.Float64).rolling_mean(window_size=liq_w, min_samples=liq_w).over("symbol").alias(amt_col)
        )
    else:
        amt_col = "amount_mean_20d"

    if s_iso is not None:
        df = df.filter(pl.col("trade_date") >= s_iso)
    if e_iso is not None:
        df = df.filter(pl.col("trade_date") <= e_iso)

    # 3. 严格 PIT ST / 退市整理期过滤与 PIT 申万一级行业挂载
    if eff_spec.exclude_st:
        st_df = hist_panel.aux_tables.get("stock_st")
        if st_df is not None and st_df.height > 0:
            df = join_pit_stock_st(df, st_df)
            df = df.filter(
                (~pl.col("is_st").fill_null(False))
                & (~pl.col("is_delisting_period").fill_null(False))
                & (~pl.col("is_risk_warning").fill_null(False))
            )

    sw_df = hist_panel.aux_tables.get("sw_industry")
    if sw_df is not None and sw_df.height > 0:
        df = join_pit_sw_industry(df, sw_df)

    # 4. 上市时长过滤（基于 stock_metadata.list_date）
    if eff_spec.min_listed_days > 0 and hist_panel.stock_metadata:
        list_rows = [
            {"symbol": sym, "_list_date": str(meta["list_date"])}
            for sym, meta in hist_panel.stock_metadata.items()
            if meta.get("list_date")
        ]
        if list_rows:
            ld_df = pl.DataFrame(list_rows, schema={"symbol": pl.String, "_list_date": pl.String})
            df = (
                df.join(ld_df, on="symbol", how="left")
                .filter(
                    pl.col("_list_date").is_not_null()
                    & (
                        (
                            pl.col("trade_date").str.to_date("%Y-%m-%d", strict=False)
                            - pl.col("_list_date").str.to_date("%Y-%m-%d", strict=False)
                        ).dt.total_days()
                        >= int(eff_spec.min_listed_days)
                    )
                )
                .drop("_list_date")
            )

    # 5. 流动性过滤：先剔除 20 日均额后分位（后 20%），再叠加绝对成交额门槛（>= 3,000 万）
    df = df.filter(pl.col(amt_col).is_not_null() & (pl.col(amt_col).cast(pl.Float64) > 0.0))
    q_cut = float(eff_spec.liquidity_bottom_quantile)
    if 0.0 < q_cut < 1.0:
        df = (
            df.with_columns(
                pl.col(amt_col).quantile(q_cut, interpolation="linear").over("trade_date").alias("_amt_q_cut")
            )
            .filter(pl.col(amt_col) >= pl.col("_amt_q_cut"))
            .drop("_amt_q_cut")
        )
    if eff_spec.min_amount_mean_20d is not None and float(eff_spec.min_amount_mean_20d) > 0.0:
        df = df.filter(pl.col(amt_col).cast(pl.Float64) >= float(eff_spec.min_amount_mean_20d))
    if amt_col != "amount_mean_20d" and amt_col in df.columns:
        df = df.drop(amt_col)

    # 6. 挂载 daily_metrics（含流通市值/总市值/换手率）并施加流通市值下限（>= 15 亿）
    aux = hist_panel.aux_tables
    if "daily_metrics" in req_aux and "daily_metrics" in aux:
        cal_days = hist_panel.all_loaded_days or hist_panel.trading_days
        warmup_dm_start = (date.fromisoformat(start_date) - timedelta(days=90)).isoformat()
        dm_sub = aux["daily_metrics"].filter(pl.col("trade_date") >= warmup_dm_start)
        df = attach_daily_metrics_and_turnover_20d(df, dm_sub, cal_days)
        extra_dm_exprs: list[Any] = []
        if "total_mv" in df.columns:
            extra_dm_exprs.append(
                pl.when(pl.col("total_mv").is_not_null() & (pl.col("total_mv") > 0.0))
                .then(pl.col("total_mv").cast(pl.Float64).log())
                .otherwise(None)
                .alias("log_market_cap")
            )
        if "pb" in df.columns:
            extra_dm_exprs.append(
                pl.when(pl.col("pb").is_not_null() & pl.col("pb").is_finite() & (pl.col("pb") > 0.0))
                .then(1.0 / pl.col("pb").cast(pl.Float64))
                .otherwise(None)
                .alias("book_to_market")
            )
        if extra_dm_exprs:
            df = df.with_columns(extra_dm_exprs)

    if eff_spec.min_float_mv is not None and float(eff_spec.min_float_mv) > 0.0:
        if "float_mv" not in df.columns:
            raise ResearchError("启用流通市值下限过滤需要 daily_metrics.float_mv 列")
        fmv = pl.col("float_mv").cast(pl.Float64)
        df = df.filter(fmv.is_not_null() & fmv.is_finite() & (fmv >= float(eff_spec.min_float_mv)))

    # 7. 三项极粗颗粒度硬排雷（严格 PIT，缺数保持保留不误删）
    if int(eff_spec.restatement_cooldown_days) > 0 and "financial_events" in aux:
        fe_df = aux["financial_events"]
        if fe_df is not None and fe_df.height > 0:
            cd_df = detect_financial_restatement_cooldowns(
                fe_df,
                cooldown_days=int(eff_spec.restatement_cooldown_days),
            )
            df = exclude_financial_restatement_cooldown_rows(df, cd_df, date_col="trade_date")

    ep_joined = False
    if eff_spec.max_pledge_ratio_pct is not None and "equity_pledge" in aux:
        df = join_pit_equity_pledge(df, aux["equity_pledge"])
        ep_joined = True
        max_p = float(eff_spec.max_pledge_ratio_pct)
        pr = pl.col("equity_pledge_ratio").cast(pl.Float64)
        df = df.filter(~(pr.is_not_null() & pr.is_finite() & (pr >= max_p)))
        if "equity_pledge" not in req_aux:
            ep_drop = [c for c in ("equity_pledge_ratio", "pledge_count", "unrest_pledge", "rest_pledge") if c in df.columns]
            if ep_drop:
                df = df.drop(ep_drop)

    sf_joined = False
    if eff_spec.max_unlock_ratio_90d_pct is not None and "share_float" in aux:
        df = join_pit_share_float(df, aux["share_float"])
        sf_joined = True
        max_u = float(eff_spec.max_unlock_ratio_90d_pct)
        ur = pl.col("upcoming_float_unlock_ratio_90d").cast(pl.Float64)
        df = df.filter(~(ur.is_not_null() & ur.is_finite() & (ur >= max_u)))
        if "share_float" not in req_aux:
            sf_drop = [
                c
                for c in ("upcoming_float_shares_90d", "upcoming_float_unlock_ratio_90d", "unlock_event_count_90d")
                if c in df.columns
            ]
            if sf_drop:
                df = df.drop(sf_drop)

    # 8. 流通市值分位上限（默认 <= P90，即剔除当日初池前 10% 大市值）
    if eff_spec.max_float_mv_quantile is not None:
        q_mv_hi = float(eff_spec.max_float_mv_quantile)
        if 0.0 < q_mv_hi < 1.0:
            if "float_mv" not in df.columns:
                raise ResearchError("启用流通市值分位上限过滤需要 daily_metrics.float_mv 列")
            fmv = pl.col("float_mv").cast(pl.Float64)
            df = (
                df.filter(fmv.is_not_null() & fmv.is_finite() & (fmv > 0.0))
                .with_columns(fmv.quantile(q_mv_hi, interpolation="linear").over("trade_date").alias("_fmv_q_hi"))
                .filter(pl.col("float_mv").cast(pl.Float64) <= pl.col("_fmv_q_hi"))
                .drop("_fmv_q_hi")
            )

    # 9. 按需挂载其余扩展 PIT 辅助数据集（严格保持 1 行/(symbol, trade_date)）
    if "financial_events" in req_aux and "financial_events" in aux:
        df = join_pit_financial_events(df, aux["financial_events"])
        if "revenue_yoy" in df.columns:
            df = df.with_columns(pl.col("revenue_yoy").alias("revenue_growth_ttm"))

    if "shareholder_count" in req_aux and "shareholder_count" in aux:
        df = join_pit_shareholder_count(df, aux["shareholder_count"])
    if "top10_holders" in req_aux and "top10_holders" in aux:
        df = join_pit_top10_holders(df, aux["top10_holders"])
    if "holder_trade" in req_aux and "holder_trade" in aux:
        df = join_pit_holder_trade(df, aux["holder_trade"])
    if not ep_joined and "equity_pledge" in req_aux and "equity_pledge" in aux:
        df = join_pit_equity_pledge(df, aux["equity_pledge"])
    if not sf_joined and "share_float" in req_aux and "share_float" in aux:
        df = join_pit_share_float(df, aux["share_float"])
    if "dragon_tiger" in req_aux and "dragon_tiger" in aux:
        df = join_pit_dragon_tiger(df, aux["dragon_tiger"])
    if "margin_trading" in req_aux and "margin_trading" in aux:
        df = join_pit_margin_trading(df, aux["margin_trading"])
    if "block_trades" in req_aux and "block_trades" in aux:
        df = join_pit_block_trades(df, aux["block_trades"])
    if "northbound_flow" in req_aux and "northbound_flow" in aux:
        df = join_pit_market_flow(df, aux["northbound_flow"], prefix="nb_")
    if "southbound_flow" in req_aux and "southbound_flow" in aux:
        df = join_pit_market_flow(df, aux["southbound_flow"], prefix="sb_")

    return hist_panel, df.sort(["symbol", "trade_date"])


def preprocess_factor_columns(
    df: Any,
    raw_cols: Sequence[str],
    *,
    suffix: str = "_clean",
    spec: PreprocessSpec | None = None,
) -> Any:
    """对指定因子列逐日独立执行 3×MAD 去极值 -> 申万一级行业 + ln(total_mv) OLS 中性化 -> Z-Score。

    数学口径与 `factors/preprocess.py::preprocess_cross_section` 完全一致（误差 < 1e-12），
    逐列在瘦身视图上独立预处理后回拼，防止高维列宽占用过多内存。
    """
    import polars as pl

    if df is None or df.height == 0 or not raw_cols:
        return df
    p_spec = spec or PreprocessSpec()
    cols = [str(c).strip() for c in raw_cols if str(c).strip()]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ResearchError(f"面板缺少待预处理因子列: {missing}")

    if p_spec.neutralize_industry and p_spec.industry_col not in df.columns:
        raise ResearchError(f"行业中性化需要列 {p_spec.industry_col!r}")
    if p_spec.neutralize_size and p_spec.mv_col not in df.columns:
        raise ResearchError(f"市值中性化需要列 {p_spec.mv_col!r}")

    mad_n = p_spec.winsorize_mad_n
    mad_mult = float(mad_n) * float(p_spec.mad_scale) if (mad_n is not None and float(mad_n) > 0.0) else 0.0

    base_cols = ["symbol", "trade_date"]
    if p_spec.neutralize_industry:
        base_cols.append(p_spec.industry_col)
    if p_spec.neutralize_size:
        base_cols.append(p_spec.mv_col)

    out_df = df
    for col in cols:
        out_col = f"{col}{suffix}" if suffix else col
        elig_expr = pl.col(col).is_not_null() & pl.col(col).cast(pl.Float64).is_finite()
        sel_exprs: list[Any] = [
            pl.col("symbol").cast(pl.String).alias("symbol"),
            pl.col("trade_date").cast(pl.String).alias("trade_date"),
            pl.col(col).cast(pl.Float64).alias("_raw"),
        ]
        if p_spec.neutralize_industry:
            ind_clean = pl.col(p_spec.industry_col).cast(pl.String).str.strip_chars()
            elig_expr = elig_expr & ind_clean.is_not_null() & (ind_clean.str.len_chars() > 0)
            sel_exprs.append(ind_clean.alias("_ind"))
        if p_spec.neutralize_size:
            mv_f = pl.col(p_spec.mv_col).cast(pl.Float64)
            elig_expr = elig_expr & mv_f.is_not_null() & mv_f.is_finite() & (mv_f > 0.0)
            sel_exprs.append(mv_f.log().alias("_log_mv"))

        sub = (
            out_df.select([*base_cols, col] if col not in base_cols else base_cols)
            .filter(elig_expr)
            .select(sel_exprs)
            .filter(pl.len().over("trade_date") >= 2)
        )
        if sub.height == 0:
            if out_col in out_df.columns:
                out_df = out_df.drop(out_col)
            out_df = out_df.with_columns(pl.lit(None, dtype=pl.Float64).alias(out_col))
            continue

        # 1. 3×MAD 去极值（MAD=0 回退平均绝对偏差）
        if mad_mult > 0.0:
            sub = (
                sub.with_columns(pl.col("_raw").median().over("trade_date").alias("_med"))
                .with_columns((pl.col("_raw") - pl.col("_med")).abs().alias("_ad"))
                .with_columns(
                    pl.col("_ad").median().over("trade_date").alias("_mad"),
                    pl.col("_ad").mean().over("trade_date").alias("_mean_ad"),
                )
                .with_columns(
                    pl.when(pl.col("_mad") > 0.0).then(pl.col("_mad")).otherwise(pl.col("_mean_ad")).alias("_sp")
                )
                .with_columns(
                    pl.when(pl.col("_sp") > 0.0)
                    .then(
                        pl.col("_raw").clip(
                            pl.col("_med") - mad_mult * pl.col("_sp"),
                            pl.col("_med") + mad_mult * pl.col("_sp"),
                        )
                    )
                    .otherwise(pl.col("_raw"))
                    .alias("_w")
                )
            )
        else:
            sub = sub.with_columns(pl.col("_raw").alias("_w"))

        # 2. FWL OLS 行业 + ln(total_mv) 中性化
        if p_spec.neutralize_industry or p_spec.neutralize_size:
            grp_keys: Any = ["trade_date", "_ind"] if p_spec.neutralize_industry else "trade_date"
            demean_exprs: list[Any] = [(pl.col("_w") - pl.col("_w").mean().over(grp_keys)).alias("_y_tilde")]
            if p_spec.neutralize_size:
                demean_exprs.append(
                    (pl.col("_log_mv") - pl.col("_log_mv").mean().over(grp_keys)).alias("_s_tilde")
                )
            sub = sub.with_columns(demean_exprs)
            if p_spec.neutralize_size:
                sub = (
                    sub.with_columns(
                        (pl.col("_s_tilde") * pl.col("_s_tilde")).sum().over("trade_date").alias("_ss_s"),
                        (pl.col("_s_tilde") * pl.col("_y_tilde")).sum().over("trade_date").alias("_sp_sy"),
                    )
                    .with_columns(
                        pl.when(pl.col("_ss_s") > 1e-12)
                        .then(pl.col("_y_tilde") - (pl.col("_sp_sy") / pl.col("_ss_s")) * pl.col("_s_tilde"))
                        .otherwise(pl.col("_y_tilde"))
                        .alias("_neu")
                    )
                )
            else:
                sub = sub.with_columns(pl.col("_y_tilde").alias("_neu"))
        else:
            sub = sub.with_columns(pl.col("_w").alias("_neu"))

        # 3. 样本标准差 (ddof=1) Z-Score 标准化
        sub = (
            sub.with_columns(
                pl.col("_neu").mean().over("trade_date").alias("_zm"),
                pl.len().over("trade_date").cast(pl.Float64).alias("_z_cnt"),
            )
            .with_columns(
                (((pl.col("_neu") - pl.col("_zm")) ** 2).sum().over("trade_date") / (pl.col("_z_cnt") - 1.0)).alias("_zv")
            )
            .with_columns(
                pl.when(pl.col("_zv").is_not_null() & pl.col("_zv").is_finite() & (pl.col("_zv") > 1e-24))
                .then((pl.col("_neu") - pl.col("_zm")) / pl.col("_zv").sqrt())
                .otherwise(None)
                .alias(out_col)
            )
            .select(["symbol", "trade_date", out_col])
        )
        if out_col in out_df.columns:
            out_df = out_df.drop(out_col)
        out_df = out_df.join(sub, on=["symbol", "trade_date"], how="left")

    return out_df


def build_orthogonalized_composite(
    df: Any,
    factor_cols: Sequence[str],
    *,
    directions: Mapping[str, int] | None = None,
    out_col: str = "orth_composite",
    orth_prefix: str = "_orth_",
    tolerance: float = 1e-10,
    use_rust: bool = True,
    keep_orth_columns: bool = False,
) -> tuple[Any, dict[str, dict[str, Any]]]:
    """按给定顺序对多因子执行逐日改进 Gram-Schmidt 正交化、再标准化并等权合成（绝不填零）。"""
    import polars as pl

    cols = [str(c).strip() for c in factor_cols if str(c).strip()]
    if not cols:
        raise ResearchError("factor_cols 不能为空")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ResearchError(f"面板缺少正交化因子列: {missing}")

    dirs: dict[str, float] = {}
    for c in cols:
        d = int(directions.get(c, 1)) if directions else 1
        if d not in (-1, 1):
            raise ResearchError(f"方向必须为 -1 或 +1: {c}={d}")
        dirs[c] = float(d)

    cond = pl.lit(True)
    for c in cols:
        cond = cond & pl.col(c).is_not_null() & pl.col(c).cast(pl.Float64).is_finite()
    sub = df.filter(cond).select(["symbol", "trade_date", *cols]).sort(["trade_date", "symbol"])

    out_syms: list[str] = []
    out_dates: list[str] = []
    comp_vals: list[float] = []
    orth_col_lists: dict[str, list[float]] = {f"{orth_prefix}{c}": [] for c in cols}

    k = len(cols)
    var_ret_sum = [0.0] * k
    r2_sum = [0.0] * k
    collinear_days = [0] * k
    total_days = 0

    for day_df in sub.partition_by("trade_date", maintain_order=True):
        if day_df.height < max(2, k + 2):
            continue
        td = str(day_df["trade_date"][0])
        syms = [str(s) for s in day_df["symbol"].to_list()]
        raw_rows = day_df.select(cols).rows()
        aligned_mat = [[float(row[j]) * dirs[cols[j]] for j in range(k)] for row in raw_rows]

        if use_rust:
            orth_mat, diags, _ = sequential_orthogonalize(aligned_mat, tolerance=tolerance)
        else:
            orth_mat, diags = _sequential_orthogonalize_py(aligned_mat, tolerance=tolerance)
        total_days += 1
        n = len(syms)

        z_cols: list[list[float]] = []
        active_indices: list[int] = []
        for j in range(k):
            var_ret_sum[j] += float(diags[j]["variance_retained"])
            r2_sum[j] += float(diags[j]["r_squared"])
            if bool(diags[j]["is_collinear"]):
                collinear_days[j] += 1
                z_cols.append([float("nan")] * n)
                continue
            col_vals = [float(row[j]) for row in orth_mat]
            m = sum(col_vals) / n
            v = sum((x - m) ** 2 for x in col_vals) / (n - 1)
            if not math.isfinite(v) or v <= 1e-24:
                collinear_days[j] += 1
                z_cols.append([float("nan")] * n)
                continue
            s = math.sqrt(v)
            z_cols.append([(x - m) / s for x in col_vals])
            active_indices.append(j)

        if len(active_indices) < k:
            # 若存在完全共线列则仅基于非共线正交残差等权，仍不填零
            if not active_indices:
                continue

        day_comp = [
            sum(z_cols[j][i] for j in active_indices) / float(len(active_indices))
            for i in range(n)
        ]
        cm = sum(day_comp) / n
        cv = sum((x - cm) ** 2 for x in day_comp) / (n - 1)
        if not math.isfinite(cv) or cv <= 1e-24:
            continue
        cs = math.sqrt(cv)
        day_comp_z = [(x - cm) / cs for x in day_comp]

        out_syms.extend(syms)
        out_dates.extend([td] * n)
        comp_vals.extend(day_comp_z)
        if keep_orth_columns:
            for j, c in enumerate(cols):
                orth_col_lists[f"{orth_prefix}{c}"].extend(
                    [None if math.isnan(v) else v for v in z_cols[j]]  # type: ignore[arg-type]
                )

    summary = {
        c: {
            "mean_variance_retained": round(var_ret_sum[j] / total_days, 6) if total_days else 0.0,
            "mean_r_squared": round(r2_sum[j] / total_days, 6) if total_days else 0.0,
            "collinear_days": collinear_days[j],
            "total_days": total_days,
        }
        for j, c in enumerate(cols)
    }

    drop_c = [out_col] if out_col in df.columns else []
    if keep_orth_columns:
        drop_c.extend(c for c in orth_col_lists if c in df.columns)
    base = df.drop(drop_c) if drop_c else df

    if not out_syms:
        out_df = base.with_columns(pl.lit(None, dtype=pl.Float64).alias(out_col))
        if keep_orth_columns:
            out_df = out_df.with_columns([pl.lit(None, dtype=pl.Float64).alias(k_c) for k_c in orth_col_lists])
        return out_df, summary

    payload: dict[str, Any] = {"symbol": out_syms, "trade_date": out_dates, out_col: comp_vals}
    schema: dict[str, Any] = {"symbol": pl.String, "trade_date": pl.String, out_col: pl.Float64}
    if keep_orth_columns:
        for k_c, vals in orth_col_lists.items():
            payload[k_c] = vals
            schema[k_c] = pl.Float64
    res_tbl = pl.DataFrame(payload, schema=schema)
    return base.join(res_tbl, on=["symbol", "trade_date"], how="left"), summary


def _call_compute_panel(panel_fn: Callable[..., Any], universe_df: Any, panel: HistoryPanel) -> Any:
    """向后兼容调用因子模块的 compute_panel：支持 `(universe_df, panel)` 与旧 `(universe_df,)` 签名。"""
    sig = inspect.signature(panel_fn)
    params = list(sig.parameters.values())
    if "panel" in sig.parameters:
        return panel_fn(universe_df, panel=panel)
    pos_count = sum(
        1 for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if pos_count >= 2 or has_var_pos:
        return panel_fn(universe_df, panel)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if has_var_kw:
        return panel_fn(universe_df, panel=panel)
    return panel_fn(universe_df)


def _compute_factor_via_registry(
    settings: Settings | None,
    panel: HistoryPanel,
    universe_df: Any,
    factor_id: str,
    reg: FactorRegistry,
) -> tuple[Any, bool]:
    """按 FactorSpec 计算并挂载因子列：优先模块可选向量化 `compute_panel`，否则回退逐日 `FactorContext`。"""
    import importlib.util
    import polars as pl

    spec = reg.require(factor_id)
    if spec.source_path is not None and spec.source_path.is_file():
        mod_name = f"_quant_lab_factor_{spec.visibility}_{spec.id}"
        mod_spec = importlib.util.spec_from_file_location(mod_name, spec.source_path)
        if mod_spec is not None and mod_spec.loader is not None:
            prev_bc = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                module = importlib.util.module_from_spec(mod_spec)
                sys.modules[mod_name] = module
                mod_spec.loader.exec_module(module)
                panel_fn = getattr(module, "compute_panel", None)
                if callable(panel_fn):
                    out_df = _call_compute_panel(panel_fn, universe_df, panel)
                    if out_df is not None and factor_id in out_df.columns:
                        return out_df, True
            finally:
                sys.dont_write_bytecode = prev_bc

    # 回退严格 PIT FactorContext 逐日计算
    fetcher = PITMemoryFetcher(panel, strict_future_error=True)
    td_syms: dict[str, list[str]] = {}
    for sym, td in universe_df.select(["symbol", "trade_date"]).iter_rows():
        td_syms.setdefault(str(td), []).append(str(sym))

    rows_sym: list[str] = []
    rows_td: list[str] = []
    rows_val: list[float | None] = []
    for td in sorted(td_syms):
        syms = td_syms[td]
        fetcher.set_clock(td, "draft")
        run_res = compute_python_factors(
            (factor_id,),
            syms,
            td,
            settings=settings,
            registry=reg,
            fetcher=fetcher,
        )
        fmap = run_res.values.get(factor_id, {})
        for sym in syms:
            fv = fmap.get(sym)
            val = float(fv.value) if (fv is not None and _is_finite(fv.value)) else None
            rows_sym.append(sym)
            rows_td.append(td)
            rows_val.append(val)

    tbl = pl.DataFrame(
        {"symbol": rows_sym, "trade_date": rows_td, factor_id: rows_val},
        schema={"symbol": pl.String, "trade_date": pl.String, factor_id: pl.Float64},
    )
    base = universe_df.drop(factor_id) if factor_id in universe_df.columns else universe_df
    return base.join(tbl, on=["symbol", "trade_date"], how="left"), False


def resolve_factor_column(
    settings: Settings | None,
    panel: HistoryPanel,
    universe_df: Any,
    factor_id: str,
    *,
    factor_fn: Callable[[Any], Any] | None = None,
    factor_registry: FactorRegistry | None = None,
) -> tuple[Any, list[str]]:
    """确保 `factor_id` 列存在于 `universe_df` 中，并给出相关提示警告。"""
    warnings: list[str] = []
    if factor_fn is not None:
        out_df = factor_fn(universe_df)
        if out_df is None or factor_id not in out_df.columns:
            raise ResearchError(f"自定义 factor_fn 未产出目标列 {factor_id!r}")
        return out_df, warnings

    if factor_id in universe_df.columns:
        return universe_df, warnings

    reg = factor_registry if factor_registry is not None else discover_factors(settings)
    if reg.get(factor_id) is None:
        raise ResearchError(
            f"因子 {factor_id!r} 既不在初池面板列中，也未在 factors/public 或私人 factors/ 注册"
        )
    out_df, used_panel = _compute_factor_via_registry(settings, panel, universe_df, factor_id, reg)
    if not used_panel:
        warnings.append(f"因子 {factor_id} 未预计算向量列，已通过 FactorContext 严格 PIT 回放计算。")
    return out_df, warnings


def _compute_quantile_groups(
    labeled_df: Any,
    factor_col: str,
    split_name: str,
    horizon: int,
    direction: int,
    *,
    n_groups: int,
    min_cross_section: int | None = None,
) -> QuantileGroupResult:
    import polars as pl

    eff_min_cs = max(int(n_groups) * 2, 10) if min_cross_section is None else max(int(min_cross_section), int(n_groups))
    sub = (
        labeled_df.filter(
            (~pl.col("suspended").fill_null(False))
            & pl.col(factor_col).is_not_null()
            & pl.col(factor_col).cast(pl.Float64).is_finite()
            & pl.col("_fwd_ret_pct").is_not_null()
            & pl.col("_fwd_ret_pct").cast(pl.Float64).is_finite()
        )
        .with_columns(
            pl.col(factor_col).cast(pl.Float64).rank(method="average").over("trade_date").alias("_rf"),
            pl.len().over("trade_date").alias("_n_day"),
            pl.col("_fwd_ret_pct").cast(pl.Float64).mean().over("trade_date").alias("_ew_ret"),
        )
        .filter(pl.col("_n_day") >= eff_min_cs)
        .with_columns(
            (((pl.col("_rf") - 1.0) * float(n_groups) / pl.col("_n_day")).floor().cast(pl.Int32))
            .clip(0, int(n_groups) - 1)
            .alias("_g")
        )
    )
    if sub.height == 0:
        return QuantileGroupResult(
            split_name=split_name,
            horizon=horizon,
            n_groups=n_groups,
            days=0,
            direction=direction,
            group_mean_returns_pct=(),
            group_excess_ew_pct=(),
            group_beat_ew_rates=(),
            monotonicity=None,
            directional_monotonicity=None,
            long_short_spread_pct=None,
            directional_spread_pct=None,
        )

    g_daily = sub.group_by(["trade_date", "_g"]).agg(
        pl.col("_fwd_ret_pct").mean().alias("_ret"),
        (pl.col("_fwd_ret_pct") - pl.col("_ew_ret")).mean().alias("_ex"),
    )
    n_days = int(g_daily["trade_date"].n_unique())
    g_sum = (
        g_daily.group_by("_g")
        .agg(
            pl.col("_ret").mean().alias("mean_ret"),
            pl.col("_ex").mean().alias("mean_ex"),
            (pl.col("_ex") > 0.0).mean().alias("beat_ew"),
        )
        .sort("_g")
    )
    means: list[float] = []
    exs: list[float] = []
    beats: list[float] = []
    for row in g_sum.iter_rows(named=True):
        means.append(round(float(row["mean_ret"]), 4))
        exs.append(round(float(row["mean_ex"]), 4))
        beats.append(round(float(row["beat_ew"]), 4))

    mono: float | None = None
    dir_mono: float | None = None
    if len(means) == n_groups:
        mono_raw = spearman_rank_corr([float(i + 1) for i in range(n_groups)], means)
        if mono_raw is not None:
            mono = round(mono_raw, 4)
            dir_mono = round(mono_raw * direction, 4)
    ls = round(means[-1] - means[0], 4) if len(means) == n_groups else None
    dir_ls = round(ls * direction, 4) if ls is not None else None

    return QuantileGroupResult(
        split_name=split_name,
        horizon=horizon,
        n_groups=n_groups,
        days=n_days,
        direction=direction,
        group_mean_returns_pct=tuple(means),
        group_excess_ew_pct=tuple(exs),
        group_beat_ew_rates=tuple(beats),
        monotonicity=mono,
        directional_monotonicity=dir_mono,
        long_short_spread_pct=ls,
        directional_spread_pct=dir_ls,
    )


def _compute_yearly_ic(labeled_df: Any, factor_col: str, direction: int, *, min_cross_section: int = 10) -> list[dict[str, Any]]:
    import polars as pl

    sub = (
        labeled_df.filter(
            (~pl.col("suspended").fill_null(False))
            & pl.col(factor_col).is_not_null()
            & pl.col(factor_col).cast(pl.Float64).is_finite()
            & pl.col("_fwd_ret_pct").is_not_null()
            & pl.col("_fwd_ret_pct").cast(pl.Float64).is_finite()
        )
        .with_columns(
            pl.col(factor_col).rank(method="average").over("trade_date").alias("_rf"),
            pl.col("_fwd_ret_pct").rank(method="average").over("trade_date").alias("_ry"),
        )
        .group_by("trade_date")
        .agg(
            pl.len().alias("_n"),
            pl.col(factor_col).std().alias("_fs"),
            pl.col("_fwd_ret_pct").std().alias("_ys"),
            pl.corr("_rf", "_ry", method="pearson").alias("_ic"),
        )
        .filter(
            (pl.col("_n") >= int(min_cross_section))
            & pl.col("_fs").is_not_null()
            & (pl.col("_fs") > 1e-12)
            & pl.col("_ys").is_not_null()
            & (pl.col("_ys") > 1e-12)
            & pl.col("_ic").is_not_null()
            & pl.col("_ic").is_finite()
        )
        .with_columns(pl.col("trade_date").str.slice(0, 4).alias("_year"))
    )
    if sub.height == 0:
        return []
    yr_df = (
        sub.group_by("_year")
        .agg(
            pl.len().alias("days"),
            pl.col("_ic").mean().alias("ic_mean"),
            pl.col("_ic").std().alias("ic_std"),
            ((pl.col("_ic") * float(direction)) > 0.0).mean().alias("win_rate"),
        )
        .sort("_year")
    )
    out: list[dict[str, Any]] = []
    for row in yr_df.iter_rows(named=True):
        ic_m = float(row["ic_mean"])
        ic_s = float(row["ic_std"]) if row["ic_std"] is not None else 0.0
        ir = round(ic_m / ic_s, 3) if ic_s > 1e-12 else 0.0
        out.append(
            {
                "year": str(row["_year"]),
                "days": int(row["days"]),
                "rank_ic_mean": round(ic_m, 4),
                "icir": ir,
                "win_rate": round(float(row["win_rate"]), 4),
            }
        )
    return out


def _build_buffered_signals(
    df: Any,
    score_col: str,
    panel_trading_days: Sequence[str],
    start_date: str,
    end_date: str,
    *,
    direction: int,
    top_n: int,
    buffer_size: int,
    rebalance_every_n_days: int,
    include_prior_day_signal: bool,
    industry_col: str = "sw_industry_code",
) -> tuple[Any, dict[str, int]]:
    import polars as pl

    all_days = list(panel_trading_days)
    win_days = [d for d in all_days if start_date <= d <= end_date]
    if len(win_days) < 2:
        raise ResearchError(f"回测窗口 {start_date}..{end_date} 交易日不足 2 天")

    step = max(1, int(rebalance_every_n_days))
    sig_to_exec: list[tuple[str, str]] = []
    if include_prior_day_signal:
        first_idx = all_days.index(win_days[0])
        if first_idx > 0:
            sig_to_exec.append((all_days[first_idx - 1], win_days[0]))
        start_k = (step - 1) if step > 1 else 0
        for idx in range(start_k, len(win_days) - 1, step):
            sig_to_exec.append((win_days[idx], win_days[idx + 1]))
    else:
        for idx in range(0, len(win_days) - 1, step):
            sig_to_exec.append((win_days[idx], win_days[idx + 1]))

    day_map = pl.DataFrame(
        {"trade_date": [s for s, _ in sig_to_exec], "exec_date": [e for _, e in sig_to_exec]},
        schema={"trade_date": pl.String, "exec_date": pl.String},
    )
    sign = 1.0 if direction >= 0 else -1.0
    w_pct = round(100.0 / float(max(1, top_n)), 4)
    ind_expr = (
        pl.col(industry_col).cast(pl.String).fill_null("").alias("industry")
        if industry_col in df.columns
        else pl.lit("", dtype=pl.String).alias("industry")
    )

    sig = (
        df.join(day_map, on="trade_date", how="inner")
        .filter(pl.col(score_col).is_not_null() & pl.col(score_col).cast(pl.Float64).is_finite())
        .with_columns((pl.col(score_col).cast(pl.Float64) * sign).alias("score"))
        .sort(["trade_date", "score", "symbol"], descending=[False, True, False])
        .with_columns(pl.col("symbol").cum_count().over("trade_date").cast(pl.Int32).alias("rank"))
        .filter(pl.col("rank") <= int(buffer_size))
        .with_columns(pl.lit(w_pct, dtype=pl.Float64).alias("target_weight_pct"))
        .select(
            [
                pl.col("trade_date").alias("signal_date"),
                pl.col("exec_date"),
                pl.col("symbol").cast(pl.String),
                pl.col("rank"),
                pl.col("score"),
                ind_expr,
                pl.col("target_weight_pct"),
                pl.col("close").cast(pl.Float64).alias("ref_close"),
                pl.lit(None, dtype=pl.Float64).alias("max_price"),
            ]
        )
        .sort(["signal_date", "rank"])
    )
    caps = {ed: int(top_n) for _, ed in sig_to_exec}
    return sig, caps


def _extract_industry_concentration(universe_df: Any, bt_res: Any, industry_col: str) -> tuple[float, int, int, float]:
    import polars as pl

    if industry_col not in universe_df.columns:
        return 0.0, 0, 0, 0.0
    traded_syms = sorted({tr.symbol for tr in bt_res.trades if tr.is_filled})
    ind_lookup: dict[tuple[str, str], str] = {}
    if traded_syms:
        sub_ind = universe_df.filter(pl.col("symbol").is_in(traded_syms)).select(["symbol", "trade_date", industry_col])
        for sym, td, ind in sub_ind.iter_rows():
            if ind:
                ind_lookup[(str(sym), str(td))] = str(ind)
    last_ind: dict[str, str] = {}
    shares: dict[str, int] = {}
    trades_by_day: dict[str, list[Any]] = {}
    for tr in bt_res.trades:
        if tr.is_filled:
            trades_by_day.setdefault(tr.trading_day, []).append(tr)

    max_counts: list[int] = []
    top1_pcts: list[float] = []
    for pt in bt_res.nav_series:
        td = pt.trading_day
        for tr in trades_by_day.get(td, []):
            if tr.side == "buy":
                shares[tr.symbol] = shares.get(tr.symbol, 0) + tr.filled_shares
            elif tr.side == "sell":
                rem = max(0, shares.get(tr.symbol, 0) - tr.filled_shares)
                if rem == 0:
                    shares.pop(tr.symbol, None)
                else:
                    shares[tr.symbol] = rem
        if not shares:
            continue
        ind_cnt: dict[str, int] = {}
        tot = len(shares)
        for s in shares:
            ind = ind_lookup.get((s, td)) or last_ind.get(s) or "UNKNOWN"
            if ind != "UNKNOWN":
                last_ind[s] = ind
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        mx = max(ind_cnt.values())
        max_counts.append(mx)
        top1_pcts.append(mx / tot * 100.0)

    if not max_counts:
        return 0.0, 0, 0, 0.0
    s_cnt = sorted(max_counts)
    p95 = s_cnt[min(len(s_cnt) - 1, int(0.95 * (len(s_cnt) - 1)))]
    return round(sum(max_counts) / len(max_counts), 2), int(p95), int(max(max_counts)), round(sum(top1_pcts) / len(top1_pcts), 1)


def _extract_bench_price_maps(
    panel: HistoryPanel,
    bench_code: str,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    import polars as pl

    aux_bb = panel.aux_tables.get("board_index_bars")
    if aux_bb is None or aux_bb.height == 0:
        return {}, {}, {}
    bb = aux_bb.filter(pl.col("board_code") == bench_code).sort("trade_date")
    if bb.height == 0:
        return {}, {}, {}

    cols = set(bb.columns)
    has_prev = "prev_close" in cols
    has_open = "open" in cols
    sel = ["trade_date", "close"]
    if has_prev:
        sel.append("prev_close")
    if has_open:
        sel.append("open")

    bench_close: dict[str, float] = {}
    bench_prev: dict[str, float] = {}
    bench_open: dict[str, float] = {}
    for row in bb.select(sel).iter_rows():
        td = str(row[0])
        c = row[1]
        if c is None or not math.isfinite(float(c)) or float(c) <= 0.0:
            continue
        bench_close[td] = float(c)
        idx = 2
        if has_prev:
            pv = row[idx]
            idx += 1
            if pv is not None and math.isfinite(float(pv)) and float(pv) > 0.0:
                bench_prev[td] = float(pv)
        if has_open:
            ov = row[idx]
            if ov is not None and math.isfinite(float(ov)) and float(ov) > 0.0:
                bench_open[td] = float(ov)
    return bench_close, bench_prev, bench_open


def _resolve_initial_bench_anchor(
    first_day: str,
    bench_close: Mapping[str, float],
    bench_prev: Mapping[str, float],
    bench_open: Mapping[str, float],
) -> tuple[float, bool]:
    prior_days = [td for td in bench_close if td < first_day]
    if prior_days:
        return bench_close[max(prior_days)], True
    if first_day in bench_prev:
        return bench_prev[first_day], True
    if first_day in bench_open:
        return bench_open[first_day], True
    return bench_close[first_day], False


def _compute_monthly_bt_excess(
    res: Any,
    panel: HistoryPanel,
    bench_code: str,
) -> tuple[dict[str, Any], ...]:
    """按自然月（YYYY-MM）计算全周期策略收益、基准收益与超额收益（供热力矩阵与月度胜率使用）。"""
    bench_close, bench_prev, bench_open = _extract_bench_price_maps(panel, bench_code)
    if not bench_close:
        return ()
    nav_by_day = {pt.trading_day: pt.equity_cents for pt in res.nav_series}
    all_days = sorted(d for d in nav_by_day if d in bench_close)
    if not all_days:
        return ()

    init_bc, day0_anchored = _resolve_initial_bench_anchor(
        all_days[0], bench_close, bench_prev, bench_open
    )

    by_month: dict[str, list[str]] = {}
    for d in all_days:
        by_month.setdefault(d[:7], []).append(d)

    out: list[dict[str, Any]] = []
    prev_eq = float(res.initial_cash_cents)
    prev_bc = init_bc
    for m_idx, ym in enumerate(sorted(by_month.keys())):
        m_days = by_month[ym]
        if m_idx == 0 and not day0_anchored:
            if len(m_days) < 2:
                prev_eq = float(nav_by_day[m_days[-1]])
                prev_bc = bench_close[m_days[-1]]
                continue
            s_anchor = float(nav_by_day[m_days[0]])
            b_anchor = bench_close[m_days[0]]
        else:
            s_anchor = prev_eq
            b_anchor = prev_bc

        end_eq = float(nav_by_day[m_days[-1]])
        end_bc = bench_close[m_days[-1]]
        if s_anchor > 0.0 and b_anchor > 0.0:
            s_ret = (end_eq / s_anchor - 1.0) * 100.0
            b_ret = (end_bc / b_anchor - 1.0) * 100.0
            ex_ret = s_ret - b_ret
            out.append(
                {
                    "ym": ym,
                    "year": ym[:4],
                    "month": int(ym[5:7]),
                    "days": len(m_days),
                    "strat_ret_pct": round(s_ret, 2),
                    "bench_ret_pct": round(b_ret, 2),
                    "excess_pct": round(ex_ret, 2),
                }
            )
        prev_eq = end_eq
        prev_bc = end_bc
    return tuple(out)


def _compute_yearly_bt_excess(
    res: Any,
    panel: HistoryPanel,
    bench_code: str,
    *,
    monthly_rows: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], ...]:
    bench_close, bench_prev, bench_open = _extract_bench_price_maps(panel, bench_code)
    if not bench_close:
        return ()
    nav_by_day = {pt.trading_day: pt.equity_cents for pt in res.nav_series}
    all_days = sorted(d for d in nav_by_day if d in bench_close)
    if not all_days:
        return ()

    eff_monthly = (
        tuple(monthly_rows)
        if monthly_rows is not None
        else _compute_monthly_bt_excess(res, panel, bench_code)
    )
    monthly_by_year: dict[str, list[Mapping[str, Any]]] = {}
    for mrow in eff_monthly:
        yr_k = str(mrow.get("year") or str(mrow.get("ym") or "")[:4])
        if yr_k:
            monthly_by_year.setdefault(yr_k, []).append(mrow)

    rf_annual = float(
        getattr(getattr(res, "metrics", None), "risk_free_rate_annual", DEFAULT_RISK_FREE_RATE_ANNUAL)
    )
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0

    years = sorted({d[:4] for d in all_days})
    out: list[dict[str, Any]] = []
    for yr in years:
        yr_days = [d for d in all_days if d[:4] == yr]
        if len(yr_days) < 2:
            continue
        prev_days = [d for d in all_days if d < yr_days[0]]
        if prev_days:
            prev_eq = float(nav_by_day[prev_days[-1]])
            prev_bc = bench_close[prev_days[-1]]
            start_idx = 0
        else:
            prev_eq = float(res.initial_cash_cents)
            prev_bc, anchored = _resolve_initial_bench_anchor(
                yr_days[0], bench_close, bench_prev, bench_open
            )
            start_idx = 0 if anchored else 1

        end_eq = float(nav_by_day[yr_days[-1]])
        s_ret = (end_eq / prev_eq - 1.0) * 100.0 if prev_eq > 0.0 else 0.0
        b_ret = (bench_close[yr_days[-1]] / prev_bc - 1.0) * 100.0 if prev_bc > 0.0 else 0.0

        strat_rets: list[float] = []
        peak_s = prev_eq
        strat_mdd = 0.0
        p_s = prev_eq
        for d in yr_days:
            eq = float(nav_by_day[d])
            if p_s > 0.0:
                strat_rets.append(eq / p_s - 1.0)
            p_s = eq
            if eq > peak_s:
                peak_s = eq
            elif peak_s > 0.0:
                dd_s = (1.0 - eq / peak_s) * 100.0
                if dd_s > strat_mdd:
                    strat_mdd = dd_s

        ann_vol = 0.0
        sharpe: float | None = None
        if len(strat_rets) >= 2:
            mean_s = sum(strat_rets) / len(strat_rets)
            var_s = sum((x - mean_s) ** 2 for x in strat_rets) / (len(strat_rets) - 1)
            std_s = math.sqrt(max(0.0, var_s))
            ann_vol = std_s * math.sqrt(252.0) * 100.0
            if std_s > 1e-12:
                sharpe = round(((mean_s - rf_daily) / std_s) * math.sqrt(252.0), 3)

        if prev_eq > 0.0 and end_eq > 0.0:
            ann_s_ret = ((end_eq / prev_eq) ** (252.0 / len(yr_days)) - 1.0) * 100.0
        elif end_eq <= 0.0:
            ann_s_ret = -100.0
        else:
            ann_s_ret = 0.0
        calmar = round(ann_s_ret / strat_mdd, 3) if strat_mdd > 1e-9 else None

        ex_rets: list[float] = []
        p_eq, p_bc = prev_eq, prev_bc
        for idx, d in enumerate(yr_days):
            if idx == 0 and start_idx == 1:
                p_eq, p_bc = float(nav_by_day[d]), bench_close[d]
                continue
            if p_eq > 0.0 and p_bc > 0.0:
                ex_rets.append((float(nav_by_day[d]) / p_eq - 1.0) - (bench_close[d] / p_bc - 1.0))
            p_eq, p_bc = float(nav_by_day[d]), bench_close[d]

        n = len(ex_rets)
        mean_ex = sum(ex_rets) / n if n else 0.0
        var_ex = sum((x - mean_ex) ** 2 for x in ex_rets) / (n - 1) if n >= 2 else 0.0
        std_ex = math.sqrt(max(0.0, var_ex))
        ir = (mean_ex / std_ex) * math.sqrt(252.0) if std_ex > 1e-12 else 0.0
        wealth, peak, ex_mdd = 1.0, 1.0, 0.0
        for r_ex in ex_rets:
            factor = 1.0 + r_ex
            wealth = wealth * factor if factor > 0.0 else 0.0
            if wealth > peak:
                peak = wealth
            elif peak > 0.0:
                dd = (1.0 - wealth / peak) * 100.0
                if dd > ex_mdd:
                    ex_mdd = dd

        yr_months = monthly_by_year.get(yr) or []
        mo_win_rate: float | None = None
        if yr_months:
            win_m = sum(1 for m in yr_months if float(m.get("excess_pct") or 0.0) > 0.0)
            mo_win_rate = round(win_m / len(yr_months) * 100.0, 2)

        out.append(
            {
                "year": yr,
                "days": len(yr_days),
                "strat_ret_pct": round(s_ret, 2),
                "bench_ret_pct": round(b_ret, 2),
                "excess_pct": round(s_ret - b_ret, 2),
                "ir": round(ir, 3),
                "excess_mdd_pct": round(ex_mdd, 2),
                "strat_mdd_pct": round(strat_mdd, 2),
                "sharpe_ratio": sharpe,
                "annualized_volatility_pct": round(ann_vol, 2),
                "calmar_ratio": calmar,
                "monthly_excess_win_rate_pct": mo_win_rate,
            }
        )
    return tuple(out)


class FactorStudyCancelledError(ResearchError):
    """单因子研究任务被取消时抛出的中断异常。"""


def _downsample_series(
    points: Sequence[dict[str, Any]],
    *,
    max_points: int = 360,
    date_key: str = "d",
    keep_dates: Sequence[str] = (),
    value_keys: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """保首尾、保切分点、保桶内极值的轻量时序降采样，避免大跨度曲线被抹平极值或撑爆 JSON/HTML。"""
    n = len(points)
    if n <= max_points or max_points < 4:
        return [dict(p) for p in points]

    keep_set = {str(d) for d in keep_dates if d}
    selected: set[int] = {0, n - 1}
    for idx, pt in enumerate(points):
        if str(pt.get(date_key) or "") in keep_set:
            selected.add(idx)

    # 按桶均匀采样，每桶保留首点与主指标的 min / max 极值点
    primary_key = value_keys[0] if value_keys else None
    slots = max(2, (max_points - len(selected)) // (2 if primary_key else 1))
    step = (n - 2) / float(max(1, slots))
    for b in range(slots):
        lo = 1 + int(b * step)
        hi = min(n - 1, 1 + int((b + 1) * step))
        if lo >= hi:
            continue
        if primary_key is None:
            selected.add((lo + hi) // 2)
            continue
        min_i = lo
        max_i = lo
        min_v: float | None = None
        max_v: float | None = None
        for i in range(lo, hi):
            raw = points[i].get(primary_key)
            if not _is_finite(raw):
                continue
            val = float(raw)
            if min_v is None or val < min_v:
                min_v = val
                min_i = i
            if max_v is None or val > max_v:
                max_v = val
                max_i = i
        if min_v is None:
            selected.add((lo + hi) // 2)
        else:
            selected.add(min_i)
            selected.add(max_i)

    return [dict(points[i]) for i in sorted(selected)]


def _collect_factor_meta(
    settings: Settings | None,
    factor_id: str,
    factor_registry: FactorRegistry | None,
) -> dict[str, Any]:
    """只读提取因子中文名、版本、描述、依赖数据集与源码 SHA-256（不含本机路径）。"""
    import hashlib

    reg = factor_registry if factor_registry is not None else discover_factors(settings)
    spec = reg.get(factor_id)
    if spec is None:
        return {
            "id": factor_id,
            "name": factor_id,
            "version": None,
            "visibility": "custom",
            "unit": "",
            "warmup_days": None,
            "required_datasets": [],
            "required_fields": [],
            "depends_on": [],
            "description": "",
            "sha256": None,
        }
    sha256: str | None = None
    if spec.source_path is not None and spec.source_path.is_file():
        try:
            sha256 = hashlib.sha256(spec.source_path.read_bytes()).hexdigest()[:16]
        except OSError:
            sha256 = None
    return {
        "id": spec.id,
        "name": spec.name,
        "version": spec.version,
        "visibility": spec.visibility,
        "unit": spec.unit,
        "warmup_days": spec.warmup_days,
        "required_datasets": list(spec.required_datasets),
        "required_fields": list(spec.required_fields),
        "depends_on": list(spec.depends_on),
        "description": spec.description,
        "sha256": sha256,
    }


def _compute_yearly_and_daily_ic(
    labeled_df: Any,
    factor_col: str,
    direction: int,
    *,
    min_cross_section: int = 10,
    split_markers: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """一次计算每日 RankIC，同步产出分年度统计表与保极值降采样的累计/滚动 IC 曲线。"""
    import polars as pl

    sub = (
        labeled_df.filter(
            (~pl.col("suspended").fill_null(False))
            & pl.col(factor_col).is_not_null()
            & pl.col(factor_col).cast(pl.Float64).is_finite()
            & pl.col("_fwd_ret_pct").is_not_null()
            & pl.col("_fwd_ret_pct").cast(pl.Float64).is_finite()
        )
        .with_columns(
            pl.col(factor_col).rank(method="average").over("trade_date").alias("_rf"),
            pl.col("_fwd_ret_pct").rank(method="average").over("trade_date").alias("_ry"),
        )
        .group_by("trade_date")
        .agg(
            pl.len().alias("_n"),
            pl.col(factor_col).std().alias("_fs"),
            pl.col("_fwd_ret_pct").std().alias("_ys"),
            pl.corr("_rf", "_ry", method="pearson").alias("_ic"),
        )
        .filter(
            (pl.col("_n") >= int(min_cross_section))
            & pl.col("_fs").is_not_null()
            & (pl.col("_fs") > 1e-12)
            & pl.col("_ys").is_not_null()
            & (pl.col("_ys") > 1e-12)
            & pl.col("_ic").is_not_null()
            & pl.col("_ic").is_finite()
        )
        .sort("trade_date")
        .with_columns(pl.col("trade_date").str.slice(0, 4).alias("_year"))
    )
    if sub.height == 0:
        return [], []

    yr_df = (
        sub.group_by("_year")
        .agg(
            pl.len().alias("days"),
            pl.col("_ic").mean().alias("ic_mean"),
            pl.col("_ic").std().alias("ic_std"),
            ((pl.col("_ic") * float(direction)) > 0.0).mean().alias("win_rate"),
        )
        .sort("_year")
    )
    yearly_out: list[dict[str, Any]] = []
    for row in yr_df.iter_rows(named=True):
        ic_m = float(row["ic_mean"])
        ic_s = float(row["ic_std"]) if row["ic_std"] is not None else 0.0
        ir = round(ic_m / ic_s, 3) if ic_s > 1e-12 else 0.0
        yearly_out.append(
            {
                "year": str(row["_year"]),
                "days": int(row["days"]),
                "rank_ic_mean": round(ic_m, 4),
                "icir": ir,
                "win_rate": round(float(row["win_rate"]), 4),
            }
        )

    sign = 1.0 if direction >= 0 else -1.0
    dates = [str(d) for d in sub["trade_date"].to_list()]
    ics = [float(v) for v in sub["_ic"].to_list()]
    cum_dir = 0.0
    roll_buf: list[float] = []
    roll_sum = 0.0
    raw_series: list[dict[str, Any]] = []
    for d, ic_v in zip(dates, ics):
        dir_ic = ic_v * sign
        cum_dir += dir_ic
        roll_buf.append(dir_ic)
        roll_sum += dir_ic
        if len(roll_buf) > 60:
            roll_sum -= roll_buf.pop(0)
        roll60 = roll_sum / len(roll_buf) if len(roll_buf) >= 20 else None
        raw_series.append(
            {
                "d": d,
                "ic": round(ic_v, 5),
                "dir_ic": round(dir_ic, 5),
                "cum_ic": round(cum_dir, 4),
                "roll60_ic": round(roll60, 5) if roll60 is not None else None,
            }
        )
    sampled = _downsample_series(
        raw_series,
        max_points=360,
        keep_dates=split_markers,
        value_keys=("cum_ic",),
    )
    return yearly_out, sampled


def _compute_quantile_daily_nav(
    slim_ic: Any,
    eval_col: str,
    all_win: SplitWindow,
    direction: int,
    *,
    n_groups: int = 5,
    min_cross_section: int = 10,
    split_markers: Sequence[str] = (),
) -> dict[str, Any]:
    """严格基于 H=1 日频 next_open 无摩擦等权收益计算 5 分组与等权基准归一化累计净值曲线。"""
    import polars as pl

    lab_1d = compute_split_forward_returns(slim_ic, all_win, 1, entry_mode="next_open")
    eff_min_cs = max(int(n_groups) * 2, int(min_cross_section))
    sub = (
        lab_1d.filter(
            (~pl.col("suspended").fill_null(False))
            & pl.col(eval_col).is_not_null()
            & pl.col(eval_col).cast(pl.Float64).is_finite()
            & pl.col("_fwd_ret_pct").is_not_null()
            & pl.col("_fwd_ret_pct").cast(pl.Float64).is_finite()
        )
        .with_columns(
            pl.col(eval_col).cast(pl.Float64).rank(method="average").over("trade_date").alias("_rf"),
            pl.len().over("trade_date").alias("_n_day"),
        )
        .filter(pl.col("_n_day") >= eff_min_cs)
        .with_columns(
            (((pl.col("_rf") - 1.0) * float(n_groups) / pl.col("_n_day")).floor().cast(pl.Int32))
            .clip(0, int(n_groups) - 1)
            .alias("_g")
        )
    )
    if sub.height == 0:
        return {}

    g_daily = (
        sub.group_by(["trade_date", "_g"])
        .agg(pl.col("_fwd_ret_pct").mean().alias("_ret"))
        .sort(["trade_date", "_g"])
    )
    ew_daily = (
        sub.group_by("trade_date")
        .agg(pl.col("_fwd_ret_pct").mean().alias("_ew"))
        .sort("trade_date")
    )
    ew_map = {str(d): float(r) for d, r in ew_daily.iter_rows() if r is not None and math.isfinite(float(r))}
    by_day: dict[str, dict[int, float]] = {}
    for d, g, r in g_daily.iter_rows():
        if r is not None and math.isfinite(float(r)):
            by_day.setdefault(str(d), {})[int(g)] = float(r)

    valid_days = sorted(d for d, gm in by_day.items() if len(gm) == n_groups and d in ew_map)
    if not valid_days:
        return {}

    nav_q = [1.0] * n_groups
    nav_ew = 1.0
    nav_ls = 1.0
    sign = 1.0 if direction >= 0 else -1.0
    points: list[dict[str, Any]] = []
    for d in valid_days:
        gm = by_day[d]
        for gi in range(n_groups):
            r_dec = max(-0.95, gm[gi] / 100.0)
            nav_q[gi] *= 1.0 + r_dec
        ew_dec = max(-0.95, ew_map[d] / 100.0)
        nav_ew *= 1.0 + ew_dec
        ls_pct = (gm[n_groups - 1] - gm[0]) * sign
        ls_dec = max(-0.95, ls_pct / 100.0)
        nav_ls *= 1.0 + ls_dec
        row: dict[str, Any] = {
            "d": d,
            "ew": round(nav_ew, 4),
            "ls": round(nav_ls, 4),
        }
        for gi in range(n_groups):
            row[f"Q{gi + 1}"] = round(nav_q[gi], 4)
        points.append(row)

    long_key = f"Q{n_groups}" if direction >= 0 else "Q1"
    sampled = _downsample_series(
        points,
        max_points=360,
        keep_dates=split_markers,
        value_keys=(long_key,),
    )
    return {
        "n_groups": n_groups,
        "direction": direction,
        "long_group": long_key,
        "short_group": "Q1" if direction >= 0 else f"Q{n_groups}",
        "days": len(valid_days),
        "method": "daily_h1_next_open_compounded",
        "note": "基于次日开盘(next_open)持仓1日无摩擦等权复利净值，严禁多日重叠收益逐日连乘。",
        "points": sampled,
    }


def _compute_long_short_attribution(
    quantiles_5: Mapping[str, Mapping[int, QuantileGroupResult]],
    quantiles_10: Mapping[str, Mapping[int, QuantileGroupResult]],
    direction: int,
) -> dict[str, Any]:
    """拆解多头顶组与空头底组相对初池等权的贡献，识破只靠做空暴跌撑起 IC 的假多头陷阱。"""
    out: dict[str, Any] = {}
    for sp_name in ("train", "valid", "test"):
        sp_out: dict[str, Any] = {}
        for label, q_src in (("q5", quantiles_5), ("q10", quantiles_10)):
            hm = q_src.get(sp_name) or {}
            if not hm:
                continue
            h_primary = max(hm.keys())
            qr = hm[h_primary]
            if not qr.group_excess_ew_pct or len(qr.group_excess_ew_pct) < qr.n_groups:
                continue
            long_idx = qr.n_groups - 1 if direction >= 0 else 0
            short_idx = 0 if direction >= 0 else qr.n_groups - 1
            long_ex = float(qr.group_excess_ew_pct[long_idx])
            short_ex = float(qr.group_excess_ew_pct[short_idx])
            long_beat = float(qr.group_beat_ew_rates[long_idx]) if qr.group_beat_ew_rates else None
            short_beat = float(qr.group_beat_ew_rates[short_idx]) if qr.group_beat_ew_rates else None
            pos_long = max(0.0, long_ex)
            pos_short = max(0.0, -short_ex)
            denom = pos_long + pos_short
            long_share = round(pos_long / denom, 4) if denom > 1e-12 else None
            prefix = "Q" if qr.n_groups == 5 else "D"
            fmt = "{:d}" if qr.n_groups == 5 else "{:02d}"
            sp_out[label] = {
                "horizon": h_primary,
                "long_group": f"{prefix}{fmt.format(long_idx + 1)}",
                "short_group": f"{prefix}{fmt.format(short_idx + 1)}",
                "long_excess_ew_pct": round(long_ex, 4),
                "short_excess_ew_pct": round(short_ex, 4),
                "long_beat_ew_rate": round(long_beat, 4) if long_beat is not None else None,
                "short_beat_ew_rate": round(short_beat, 4) if short_beat is not None else None,
                "long_contribution_share": long_share,
            }
        if sp_out:
            out[sp_name] = sp_out
    return out


def _compute_preprocess_diagnostics(
    u_df: Any,
    fid: str,
    eval_col: str,
    split: TemporalSplit,
    *,
    dir_h: int,
    direction: int,
    preprocess: bool,
    p_spec: PreprocessSpec,
    min_cross_section: int = 10,
) -> dict[str, Any]:
    """计算分年覆盖率、日均初池宽度、MAD 截断与 FWL OLS 中性化 R² 及 Raw vs Clean IC 对照。"""
    import polars as pl

    daily_cnt_df = u_df.group_by("trade_date").agg(pl.len().alias("_n"))
    avg_daily_n = round(float(daily_cnt_df["_n"].mean()), 1) if daily_cnt_df.height > 0 else 0.0

    # 分年覆盖率
    yr_cov_df = (
        u_df.select(["trade_date", fid, eval_col])
        .with_columns(
            pl.col("trade_date").str.slice(0, 4).alias("_year"),
            (pl.col(fid).is_not_null() & pl.col(fid).cast(pl.Float64).is_finite()).alias("_raw_ok"),
            (pl.col(eval_col).is_not_null() & pl.col(eval_col).cast(pl.Float64).is_finite()).alias("_cln_ok"),
        )
        .group_by("_year")
        .agg(
            pl.len().alias("rows"),
            pl.col("_raw_ok").mean().alias("raw_cov"),
            pl.col("_cln_ok").mean().alias("clean_cov"),
        )
        .sort("_year")
    )
    yearly_coverage = [
        {
            "year": str(r["_year"]),
            "rows": int(r["rows"]),
            "raw_coverage": round(float(r["raw_cov"]), 6),
            "clean_coverage": round(float(r["clean_cov"]), 6),
        }
        for r in yr_cov_df.iter_rows(named=True)
    ]

    # Raw 原始因子与 ln(total_mv) 样本内平均截面秩相关
    in_sample_days = list(split.train.trading_days) + list(split.valid.trading_days)
    raw_size_corr: float | None = None
    if p_spec.mv_col in u_df.columns and in_sample_days:
        mv_sub = (
            u_df.filter(pl.col("trade_date").is_in(in_sample_days))
            .select(
                [
                    "trade_date",
                    pl.when(pl.col(fid).is_not_null() & pl.col(fid).cast(pl.Float64).is_finite())
                    .then(pl.col(fid).cast(pl.Float64))
                    .otherwise(None)
                    .alias("_raw"),
                    pl.when(
                        pl.col(p_spec.mv_col).is_not_null()
                        & pl.col(p_spec.mv_col).cast(pl.Float64).is_finite()
                        & (pl.col(p_spec.mv_col).cast(pl.Float64) > 0.0)
                    )
                    .then(pl.col(p_spec.mv_col).cast(pl.Float64).log())
                    .otherwise(None)
                    .alias("_lmv"),
                ]
            )
            .filter(pl.col("_raw").is_not_null() & pl.col("_lmv").is_not_null())
            .with_columns(
                pl.col("_raw").rank(method="average").over("trade_date").alias("_r1"),
                pl.col("_lmv").rank(method="average").over("trade_date").alias("_r2"),
            )
            .group_by("trade_date")
            .agg(
                pl.len().alias("_n"),
                pl.col("_raw").std().alias("_s1"),
                pl.col("_lmv").std().alias("_s2"),
                pl.corr("_r1", "_r2", method="pearson").alias("_c"),
            )
            .filter(
                (pl.col("_n") >= int(min_cross_section))
                & (pl.col("_s1") > 1e-12)
                & (pl.col("_s2") > 1e-12)
                & pl.col("_c").is_not_null()
                & pl.col("_c").is_finite()
            )
        )
        if mv_sub.height > 0:
            mc = float(mv_sub["_c"].mean())
            if math.isfinite(mc):
                raw_size_corr = round(mc, 4)

    mad_clipped_ratio: float | None = None
    mad_zero_days = 0
    mad_total_days = 0
    mean_r2_ind_size: float | None = None
    raw_vs_clean_ic: dict[str, dict[str, Any]] = {}

    if preprocess and eval_col != fid:
        # 轻量计算 MAD 截断比例、MAD=0 回退天数以及 FWL OLS 平均 R²
        elig_expr = pl.col(fid).is_not_null() & pl.col(fid).cast(pl.Float64).is_finite()
        sel_cols = ["trade_date", fid]
        if p_spec.neutralize_industry and p_spec.industry_col in u_df.columns:
            sel_cols.append(p_spec.industry_col)
            ind_c = pl.col(p_spec.industry_col).cast(pl.String).str.strip_chars()
            elig_expr = elig_expr & ind_c.is_not_null() & (ind_c.str.len_chars() > 0)
        if p_spec.neutralize_size and p_spec.mv_col in u_df.columns:
            sel_cols.append(p_spec.mv_col)
            mv_f = pl.col(p_spec.mv_col).cast(pl.Float64)
            elig_expr = elig_expr & mv_f.is_not_null() & mv_f.is_finite() & (mv_f > 0.0)

        diag_sub = (
            u_df.select(list(dict.fromkeys(sel_cols)))
            .filter(elig_expr)
            .with_columns(pl.col(fid).cast(pl.Float64).alias("_raw"))
            .filter(pl.len().over("trade_date") >= 2)
        )
        if diag_sub.height > 0:
            mad_n = p_spec.winsorize_mad_n
            mad_mult = float(mad_n) * float(p_spec.mad_scale) if (mad_n is not None and float(mad_n) > 0.0) else 0.0
            if mad_mult > 0.0:
                diag_sub = (
                    diag_sub.with_columns(pl.col("_raw").median().over("trade_date").alias("_med"))
                    .with_columns((pl.col("_raw") - pl.col("_med")).abs().alias("_ad"))
                    .with_columns(
                        pl.col("_ad").median().over("trade_date").alias("_mad"),
                        pl.col("_ad").mean().over("trade_date").alias("_mean_ad"),
                    )
                    .with_columns(
                        pl.when(pl.col("_mad") > 0.0).then(pl.col("_mad")).otherwise(pl.col("_mean_ad")).alias("_sp")
                    )
                    .with_columns(
                        pl.when(pl.col("_sp") > 0.0)
                        .then(
                            pl.col("_raw").clip(
                                pl.col("_med") - mad_mult * pl.col("_sp"),
                                pl.col("_med") + mad_mult * pl.col("_sp"),
                            )
                        )
                        .otherwise(pl.col("_raw"))
                        .alias("_w")
                    )
                )
                clip_cnt = diag_sub.filter((pl.col("_w") - pl.col("_raw")).abs() > 1e-12).height
                mad_clipped_ratio = round(clip_cnt / diag_sub.height, 6)
                day_mad = diag_sub.group_by("trade_date").agg(pl.col("_mad").first().alias("_m0"))
                mad_total_days = int(day_mad.height)
                mad_zero_days = int(day_mad.filter(pl.col("_m0") <= 0.0).height)
            else:
                diag_sub = diag_sub.with_columns(pl.col("_raw").alias("_w"))

            if (p_spec.neutralize_industry and p_spec.industry_col in diag_sub.columns) or (
                p_spec.neutralize_size and p_spec.mv_col in diag_sub.columns
            ):
                use_ind = p_spec.neutralize_industry and p_spec.industry_col in diag_sub.columns
                use_sz = p_spec.neutralize_size and p_spec.mv_col in diag_sub.columns
                if use_ind:
                    diag_sub = diag_sub.with_columns(
                        pl.col(p_spec.industry_col).cast(pl.String).str.strip_chars().alias("_ind")
                    )
                if use_sz:
                    diag_sub = diag_sub.with_columns(pl.col(p_spec.mv_col).cast(pl.Float64).log().alias("_lmv"))
                grp_keys: Any = ["trade_date", "_ind"] if use_ind else "trade_date"
                exprs: list[Any] = [(pl.col("_w") - pl.col("_w").mean().over(grp_keys)).alias("_yt")]
                if use_sz:
                    exprs.append((pl.col("_lmv") - pl.col("_lmv").mean().over(grp_keys)).alias("_st"))
                diag_sub = diag_sub.with_columns(exprs)
                if use_sz:
                    diag_sub = (
                        diag_sub.with_columns(
                            (pl.col("_st") * pl.col("_st")).sum().over("trade_date").alias("_sss"),
                            (pl.col("_st") * pl.col("_yt")).sum().over("trade_date").alias("_spsy"),
                        )
                        .with_columns(
                            pl.when(pl.col("_sss") > 1e-12)
                            .then(pl.col("_yt") - (pl.col("_spsy") / pl.col("_sss")) * pl.col("_st"))
                            .otherwise(pl.col("_yt"))
                            .alias("_neu")
                        )
                    )
                else:
                    diag_sub = diag_sub.with_columns(pl.col("_yt").alias("_neu"))

                r2_df = (
                    diag_sub.group_by("trade_date")
                    .agg(
                        pl.col("_w").var().alias("_vw"),
                        pl.col("_neu").var().alias("_vn"),
                    )
                    .filter(pl.col("_vw").is_not_null() & (pl.col("_vw") > 1e-18) & pl.col("_vn").is_not_null())
                    .with_columns((1.0 - pl.col("_vn") / pl.col("_vw")).clip(0.0, 1.0).alias("_r2"))
                )
                if r2_df.height > 0:
                    mr2 = float(r2_df["_r2"].mean())
                    if math.isfinite(mr2):
                        mean_r2_ind_size = round(mr2, 4)

        # Raw vs Clean 主持有期三段 RankIC 对照
        raw_slim = u_df.select(["symbol", "trade_date", "open", "close", "adj_factor", fid]).with_columns(
            pl.lit(False).alias("suspended")
        )
        for sp_name, win in (("train", split.train), ("valid", split.valid), ("test", split.test)):
            lab_r = compute_split_forward_returns(raw_slim, win, dir_h, entry_mode="next_open")
            rm, _ = compute_split_metrics(
                lab_r,
                win,
                fid,
                direction=direction,
                min_cross_section=min_cross_section,
                forward_horizon=dir_h,
            )
            raw_vs_clean_ic[sp_name] = {
                "horizon": dir_h,
                "raw_rank_ic": rm.rank_ic_mean,
                "raw_icir": rm.icir,
                "raw_t_nw": rm.rank_ic_t_stat,
            }
            del lab_r
        del raw_slim

    return {
        "avg_daily_universe_size": avg_daily_n,
        "yearly_coverage": yearly_coverage,
        "raw_size_rank_corr": raw_size_corr,
        "mad_clipped_ratio": mad_clipped_ratio,
        "mad_zero_fallback_days": mad_zero_days,
        "mad_total_days": mad_total_days,
        "mean_r2_industry_size": mean_r2_ind_size,
        "raw_vs_clean_ic": raw_vs_clean_ic,
    }


def _compute_signal_turnover(
    u_df: Any,
    eval_col: str,
    direction: int,
    *,
    top_n: int = 50,
    min_cross_section: int = 10,
) -> dict[str, Any]:
    """计算纯信号截面 Rank 自相关（Lag-1/5/20）与日均 Top-N 替换率。"""
    import polars as pl

    base = (
        u_df.select(["symbol", "trade_date", eval_col])
        .filter(pl.col(eval_col).is_not_null() & pl.col(eval_col).cast(pl.Float64).is_finite())
        .with_columns(
            pl.col(eval_col).cast(pl.Float64).rank(method="average").over("trade_date").alias("_rk")
        )
        .sort(["symbol", "trade_date"])
    )
    if base.height == 0:
        return {"rank_autocorr": {"lag_1": None, "lag_5": None, "lag_20": None}, "mean_top_n_daily_turnover_pct": None}

    autocorr: dict[str, float | None] = {}
    for lag in (1, 5, 20):
        lag_df = (
            base.with_columns(pl.col("_rk").shift(lag).over("symbol").alias("_rk_prev"))
            .filter(pl.col("_rk_prev").is_not_null())
            .group_by("trade_date")
            .agg(
                pl.len().alias("_n"),
                pl.col("_rk").std().alias("_s1"),
                pl.col("_rk_prev").std().alias("_s2"),
                pl.corr("_rk", "_rk_prev", method="pearson").alias("_ac"),
            )
            .filter(
                (pl.col("_n") >= int(min_cross_section))
                & (pl.col("_s1") > 1e-12)
                & (pl.col("_s2") > 1e-12)
                & pl.col("_ac").is_not_null()
                & pl.col("_ac").is_finite()
            )
        )
        if lag_df.height > 0:
            mv = float(lag_df["_ac"].mean())
            autocorr[f"lag_{lag}"] = round(mv, 4) if math.isfinite(mv) else None
        else:
            autocorr[f"lag_{lag}"] = None

    # 纯信号每日 Top-N 替换率
    sign = 1.0 if direction >= 0 else -1.0
    k = max(1, int(top_n))
    top_df = (
        u_df.select(["symbol", "trade_date", eval_col])
        .filter(pl.col(eval_col).is_not_null() & pl.col(eval_col).cast(pl.Float64).is_finite())
        .with_columns((pl.col(eval_col).cast(pl.Float64) * sign).alias("_sc"))
        .sort(["trade_date", "_sc", "symbol"], descending=[False, True, False])
        .with_columns(pl.col("symbol").cum_count().over("trade_date").alias("_ord"))
        .filter(pl.col("_ord") <= k)
        .select(["trade_date", "symbol"])
    )
    by_day: dict[str, set[str]] = {}
    for td, sym in top_df.iter_rows():
        by_day.setdefault(str(td), set()).add(str(sym))
    days_sorted = sorted(by_day)
    turns: list[float] = []
    for i in range(1, len(days_sorted)):
        prev_set = by_day[days_sorted[i - 1]]
        cur_set = by_day[days_sorted[i]]
        if not cur_set:
            continue
        changed = len(cur_set - prev_set)
        turns.append(changed / float(len(cur_set)) * 100.0)
    mean_top_turn = round(sum(turns) / len(turns), 2) if turns else None
    return {
        "rank_autocorr": autocorr,
        "top_n_ref": k,
        "mean_top_n_daily_turnover_pct": mean_top_turn,
    }


def _compute_factor_correlations(
    u_df: Any,
    fid: str,
    eval_col: str,
    split: TemporalSplit,
    *,
    anchor_factors: Sequence[str],
    style_factors: Sequence[str],
    orth_against_anchors: bool,
    dir_h: int,
    direction: int,
    min_cross_section: int = 10,
    factor_names: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """在样本内（训练集+验证集）计算与已留存主因子池和公开基础风格池的截面秩相关性，可选计算正交增量样本外 IC。"""
    import polars as pl

    in_sample_days = list(split.train.trading_days) + list(split.valid.trading_days)
    exclude_set = {fid, eval_col}
    avail_anchors = [c for c in anchor_factors if c not in exclude_set and c in u_df.columns]
    avail_styles = [c for c in style_factors if c not in exclude_set and c not in avail_anchors and c in u_df.columns]

    base_view = u_df.with_columns(pl.lit(False).alias("suspended"))
    max_anc, most_anc, anc_corrs = compute_existing_factor_correlations(
        base_view,
        eval_col,
        base_view,
        avail_anchors,
        in_sample_dates=in_sample_days,
        min_cross_section=min_cross_section,
    )
    max_sty, most_sty, sty_corrs = compute_existing_factor_correlations(
        base_view,
        eval_col,
        base_view,
        avail_styles,
        in_sample_dates=in_sample_days,
        min_cross_section=min_cross_section,
    )

    orth_info: dict[str, Any] | None = None
    if orth_against_anchors and avail_anchors:
        cols_order = [*avail_anchors, eval_col]
        orth_df, orth_sum = build_orthogonalized_composite(
            u_df,
            cols_order,
            out_col="_tmp_orth_comp",
            orth_prefix="_orth_",
            use_rust=False,
            keep_orth_columns=True,
        )
        resid_col = f"_orth_{eval_col}"
        if resid_col in orth_df.columns:
            slim_orth = orth_df.select(["symbol", "trade_date", "open", "close", "adj_factor", resid_col]).with_columns(
                pl.lit(False).alias("suspended")
            )
            te_lab = compute_split_forward_returns(slim_orth, split.test, dir_h, entry_mode="next_open")
            te_m, _ = compute_split_metrics(
                te_lab,
                split.test,
                resid_col,
                direction=direction,
                min_cross_section=min_cross_section,
                forward_horizon=dir_h,
            )
            diag_self = orth_sum.get(eval_col) or {}
            orth_info = {
                "anchors_used": list(avail_anchors),
                "horizon": dir_h,
                "mean_variance_retained": diag_self.get("mean_variance_retained"),
                "mean_r_squared": diag_self.get("mean_r_squared"),
                "oos_resid_rank_ic": te_m.rank_ic_mean,
                "oos_resid_icir": te_m.icir,
                "oos_resid_t_nw": te_m.rank_ic_t_stat,
            }

    name_lookup = dict(factor_names or {})
    used_fids = [*avail_anchors, *avail_styles]
    corr_factor_names = {
        k: str(name_lookup[k])
        for k in used_fids
        if k in name_lookup and str(name_lookup[k]).strip()
    }

    return {
        "in_sample_scope": f"{split.train.start_date}..{split.valid.end_date}",
        "anchor_factors": list(avail_anchors),
        "anchor_corrs": dict(anc_corrs),
        "max_abs_corr_with_anchors": max_anc,
        "most_correlated_anchor": most_anc,
        "style_corrs": dict(sty_corrs),
        "max_abs_corr_with_styles": max_sty,
        "most_correlated_style": most_sty,
        "factor_names": corr_factor_names,
        "orthogonalize_incremental": orth_info,
    }


def _extract_bt_nav_curve(
    res: Any,
    panel: HistoryPanel,
    bench_code: str,
    *,
    split_markers: Sequence[str] = (),
) -> tuple[dict[str, Any], ...]:
    """提取脱敏归一化组合净值、全收益基准净值与相对超额净值曲线（绝不含绝对资金分/元）。"""
    import polars as pl

    if not res.nav_series or res.initial_cash_cents <= 0:
        return ()
    bench_map: dict[str, float] = {}
    aux_bb = panel.aux_tables.get("board_index_bars")
    if aux_bb is not None and aux_bb.height > 0:
        bb = aux_bb.filter(pl.col("board_code") == bench_code).sort("trade_date")
        bench_map = {
            str(td): float(c)
            for td, c in bb.select(["trade_date", "close"]).iter_rows()
            if c is not None and math.isfinite(float(c)) and float(c) > 0.0
        }

    base_bench: float | None = None
    for pt in res.nav_series:
        bc = bench_map.get(pt.trading_day)
        if bc is not None and bc > 0.0:
            base_bench = bc
            break

    init_cash = float(res.initial_cash_cents)
    raw_pts: list[dict[str, Any]] = []
    for pt in res.nav_series:
        nav = pt.equity_cents / init_cash
        bc = bench_map.get(pt.trading_day)
        b_nav = (bc / base_bench) if (bc is not None and base_bench is not None and base_bench > 0.0) else None
        ex_nav = (nav / b_nav) if (b_nav is not None and b_nav > 0.0) else None
        raw_pts.append(
            {
                "d": pt.trading_day,
                "nav": round(nav, 4),
                "bench": round(b_nav, 4) if b_nav is not None else None,
                "excess": round(ex_nav, 4) if ex_nav is not None else None,
            }
        )
    sampled = _downsample_series(
        raw_pts,
        max_points=360,
        keep_dates=split_markers,
        value_keys=("excess" if base_bench is not None else "nav",),
    )
    return tuple(sampled)


def _extract_rejected_by_reason(res: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tr in res.trades:
        if not tr.is_filled:
            code = str(tr.reject_code or "UNKNOWN")
            counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _evaluate_study_gates(
    *,
    factor_id: str,
    dir_h: int,
    direction: int,
    clean_cov: Mapping[str, float],
    ic_decay_map: Mapping[str, IcDecayResult],
    yearly_ic_map: Mapping[int, list[dict[str, Any]]],
    quantiles_5: Mapping[str, Mapping[int, QuantileGroupResult]],
    long_short_attr: Mapping[str, Any],
    correlations: Mapping[str, Any],
    backtests: Sequence[BufferedBacktestSummary],
    gate: StudyGateConfig,
    n_trials: int,
    has_delisted_stocks: bool,
    warnings: Sequence[str],
    run_backtest: bool,
    ran_neighbor_backtest: bool,
    ran_random_baseline: bool,
    ran_orth: bool,
) -> tuple[tuple[dict[str, Any], ...], str, str, str, float | None, float, tuple[str, ...]]:
    """执行单因子七步复盘定性闸门并产出四档评级与诚实验证边界。"""
    trials = max(1, int(n_trials))
    checks: list[dict[str, Any]] = []
    corr_names = correlations.get("factor_names") if isinstance(correlations.get("factor_names"), Mapping) else {}

    def _fmt_opt(val: Any, spec: str, *, suffix: str = "") -> str:
        if not _is_finite(val):
            return "缺失"
        return f"{format(float(val), spec)}{suffix}"

    def _fmt_p(val: Any) -> str:
        if not _is_finite(val):
            return "缺失"
        p = float(val)
        return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

    def _fmt_dir(d: int) -> str:
        return "+1（高值做多）" if int(d) >= 0 else "-1（低值做多）"

    def _fmt_factor_ref(fid_ref: Any) -> str:
        raw_id = str(fid_ref or "").strip()
        if not raw_id:
            return "—"
        cn = str(corr_names.get(raw_id) or "").strip()
        return f"{cn}（{raw_id}）" if (cn and cn != raw_id) else raw_id

    def _add(name: str, passed: bool, actual: Any, threshold: Any, reason: str, *, required: bool = True) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "required": bool(required),
                "actual": actual,
                "threshold": threshold,
                "reason": reason,
            }
        )

    # 1. 三段有效覆盖率
    for sp_lbl, sp_key in (("训练集", "train"), ("验证集", "valid"), ("样本外（测试集）", "test")):
        cov = float(clean_cov.get(sp_key, 0.0))
        ok = cov >= gate.min_coverage_ratio
        _add(
            f"coverage_{sp_key}",
            ok,
            round(cov, 4),
            gate.min_coverage_ratio,
            f"{sp_lbl}中性化后有效覆盖率 {cov:.1%} {'达到' if ok else '低于'}门槛 {gate.min_coverage_ratio:.1%}",
        )

    def _pick_pt(sp_key: str) -> Any | None:
        dec = ic_decay_map.get(sp_key)
        if dec is None:
            return None
        for pt in dec.points:
            if pt.horizon == dir_h:
                return pt
        return dec.points[-1] if dec.points else None

    tr_pt = _pick_pt("train")
    te_pt = _pick_pt("test")
    tr_ic = tr_pt.rank_ic_mean if tr_pt else None
    te_ic = te_pt.rank_ic_mean if te_pt else None
    te_icir = te_pt.icir if te_pt else None
    te_t = te_pt.rank_ic_t_stat if te_pt else None
    te_p = te_pt.rank_ic_p_value if te_pt else None
    te_days = te_pt.evaluated_days if te_pt else 0

    # 2. 训练集 / 样本外方向一致
    sign_ok = (
        tr_ic is not None
        and te_ic is not None
        and abs(tr_ic) > 1e-12
        and abs(te_ic) > 1e-12
        and (tr_ic * te_ic > 0)
    )
    _add(
        "train_test_sign_match",
        sign_ok,
        f"训练集 {_fmt_opt(tr_ic, '+.4f')} / 样本外 {_fmt_opt(te_ic, '+.4f')}",
        "方向一致",
        (
            f"训练集 RankIC（{tr_ic:+.4f}）与样本外 RankIC（{te_ic:+.4f}）方向一致（{_fmt_dir(direction)}）"
            if sign_ok and tr_ic is not None and te_ic is not None
            else f"训练集 RankIC（{_fmt_opt(tr_ic, '+.4f')}）与样本外 RankIC（{_fmt_opt(te_ic, '+.4f')}）符号反转或缺失，存在样本外反转风险"
        ),
    )

    # 3. 样本外 |RankIC| 与 |ICIR|
    abs_ic = abs(te_ic) if te_ic is not None else None
    ok_ic = abs_ic is not None and abs_ic >= gate.min_oos_abs_rank_ic
    _add(
        "oos_abs_rank_ic",
        ok_ic,
        round(abs_ic, 4) if abs_ic is not None else None,
        gate.min_oos_abs_rank_ic,
        (
            f"样本外 {dir_h}日 |RankIC| = {abs_ic:.4f} ≥ 门槛 {gate.min_oos_abs_rank_ic:.4f}"
            if ok_ic and abs_ic is not None
            else f"样本外 {dir_h}日 |RankIC| = {_fmt_opt(abs_ic, '.4f')}，未达到门槛 {gate.min_oos_abs_rank_ic:.4f}"
        ),
    )

    abs_icir = abs(te_icir) if te_icir is not None else None
    ok_icir = abs_icir is not None and abs_icir >= gate.min_oos_abs_icir
    _add(
        "oos_abs_icir",
        ok_icir,
        round(abs_icir, 4) if abs_icir is not None else None,
        gate.min_oos_abs_icir,
        (
            f"样本外 {dir_h}日 |ICIR| = {abs_icir:.3f} ≥ 门槛 {gate.min_oos_abs_icir:.3f}"
            if ok_icir and abs_icir is not None
            else f"样本外 {dir_h}日 |ICIR| = {_fmt_opt(abs_icir, '.3f')}，未达到门槛 {gate.min_oos_abs_icir:.3f}"
        ),
    )

    # 4. Newey-West HAC + Bonferroni 多重检验
    df = max(1, te_days - 1)
    alpha_adj = gate.multiple_testing_alpha / trials
    t_crit = student_t_critical(alpha_adj, df) if te_days >= 2 else float("inf")
    req_t = round(max(gate.min_oos_t_stat_base, t_crit), 4) if math.isfinite(t_crit) else gate.min_oos_t_stat_base
    adj_p = bonferroni_adjust(te_p, trials)
    abs_t = abs(te_t) if te_t is not None else None
    ok_mt = abs_t is not None and adj_p is not None and abs_t >= req_t and adj_p <= gate.multiple_testing_alpha
    _add(
        "multiple_testing_t_nw",
        ok_mt,
        round(abs_t, 3) if abs_t is not None else None,
        req_t,
        (
            f"Bonferroni 多重检验校正（累计试错 {trials} 次）后，样本外校正 |t| = {abs_t:.2f} ≥ {req_t:.2f}，校正 p 值 {_fmt_p(adj_p)}"
            if ok_mt and abs_t is not None and adj_p is not None
            else f"Bonferroni 多重检验校正（累计试错 {trials} 次）后，样本外校正 |t| = {_fmt_opt(abs_t, '.2f')}、校正 p 值 {_fmt_p(adj_p)}，未满足 |t| ≥ {req_t:.2f}（防数据窥探假阳性）"
        ),
    )

    # 5. 分年 RankIC 方向一致率
    yr_rows = yearly_ic_map.get(dir_h) or (next(iter(yearly_ic_map.values())) if yearly_ic_map else [])
    yr_cons: float | None = None
    if yr_rows:
        same_cnt = sum(1 for r in yr_rows if float(r.get("rank_ic_mean") or 0.0) * direction > 0)
        yr_cons = round(same_cnt / len(yr_rows), 4)
    ok_yr = yr_cons is not None and yr_cons >= gate.min_yearly_consistency
    _add(
        "yearly_direction_consistency",
        ok_yr,
        yr_cons,
        gate.min_yearly_consistency,
        (
            f"全周期 {len(yr_rows)} 个自然年中，方向一致率 {yr_cons:.1%} ≥ 门槛 {gate.min_yearly_consistency:.1%}"
            if ok_yr and yr_cons is not None
            else f"分年度 RankIC 方向一致率 {(f'{yr_cons:.1%}' if yr_cons is not None else '缺失')}，低于门槛 {gate.min_yearly_consistency:.1%}"
        ),
    )

    # 6. 样本外五分组单调性与做多顶组超初池
    q5_te = quantiles_5.get("test") or {}
    q5_obj = q5_te.get(dir_h) or (q5_te[max(q5_te.keys())] if q5_te else None)
    mono5 = q5_obj.directional_monotonicity if q5_obj else None
    ok_mono = mono5 is not None and mono5 >= gate.min_monotonicity_5
    _add(
        "oos_monotonicity_5",
        ok_mono,
        round(mono5, 4) if mono5 is not None else None,
        gate.min_monotonicity_5,
        (
            f"样本外五分组同向单调性 {mono5:+.3f} ≥ 门槛 {gate.min_monotonicity_5:.3f}"
            if ok_mono and mono5 is not None
            else f"样本外五分组同向单调性 {_fmt_opt(mono5, '+.3f')}，低于门槛 {gate.min_monotonicity_5:.3f}"
        ),
    )

    te_attr_q5 = (long_short_attr.get("test") or {}).get("q5") or {}
    long_ex = te_attr_q5.get("long_excess_ew_pct")
    short_ex = te_attr_q5.get("short_excess_ew_pct")
    long_share = te_attr_q5.get("long_contribution_share")
    ok_long = long_ex is not None and float(long_ex) > 0.0
    _add(
        "oos_long_alpha_vs_ew",
        ok_long,
        round(float(long_ex), 4) if _is_finite(long_ex) else None,
        "> +0.000%",
        (
            f"样本外做多顶组（{te_attr_q5.get('long_group')}）相对初池等权期均超额 {float(long_ex):+.3f}%（多头贡献占比 {float(long_share or 0)*100:.0f}%）"
            if ok_long and _is_finite(long_ex)
            else f"样本外做多顶组相对初池等权期均超额 {_fmt_opt(long_ex, '+.3f', suffix='%')} ≤ 0%，多头端无显著正超额（警惕空头驱动假多头）"
        ),
    )

    # 7. 与已留存主因子相关性上限
    max_anc_corr = correlations.get("max_abs_corr_with_anchors")
    most_anc = correlations.get("most_correlated_anchor")
    if max_anc_corr is not None:
        ok_corr = float(max_anc_corr) <= gate.max_abs_corr_with_anchors
        anc_ref = _fmt_factor_ref(most_anc)
        _add(
            "anchor_correlation_cap",
            ok_corr,
            round(float(max_anc_corr), 4),
            gate.max_abs_corr_with_anchors,
            (
                f"样本内与主因子池最大 |相关| = {float(max_anc_corr):.3f}（{anc_ref}）≤ 上限 {gate.max_abs_corr_with_anchors:.3f}"
                if ok_corr
                else f"样本内与主因子池 {anc_ref} 相关性达 {float(max_anc_corr):.3f} > 上限 {gate.max_abs_corr_with_anchors:.3f}（高共线重复堆料）"
            ),
        )
    else:
        _add(
            "anchor_correlation_cap",
            True,
            None,
            gate.max_abs_corr_with_anchors,
            "无可比对的外部主因子（自身即主因子或对照池为空），本项仅作参考放行",
            required=False,
        )

    # 8. 样本外纯多头扣费回测 1 倍 / 2 倍滑点压测
    oos_1x = next((b for b in backtests if b.window_name == "oos" and abs(b.slippage_mult - 1.0) < 1e-6), None)
    oos_2x = next((b for b in backtests if b.window_name == "oos" and abs(b.slippage_mult - 2.0) < 1e-6), None)
    if oos_1x is not None:
        ex1 = oos_1x.excess_annualized_return_pct
        ir1 = oos_1x.information_ratio
        ok_ex1 = ex1 is not None and ex1 > gate.min_oos_1x_excess_ann_pct
        ok_ir1 = ir1 is not None and ir1 >= gate.min_oos_1x_ir
        _add(
            "oos_1x_excess_ann",
            ok_ex1,
            round(float(ex1), 4) if _is_finite(ex1) else None,
            f"> {gate.min_oos_1x_excess_ann_pct:+.2f}%",
            (
                f"样本外 1 倍滑点对标 {oos_1x.benchmark_code} 年化超额 {ex1:+.2f}% > 门槛 {gate.min_oos_1x_excess_ann_pct:+.2f}%"
                if ok_ex1 and ex1 is not None
                else f"样本外 1 倍滑点对标 {oos_1x.benchmark_code} 年化超额 {_fmt_opt(ex1, '+.2f', suffix='%')}，未跑赢全收益基准"
            ),
        )
        _add(
            "oos_1x_ir",
            ok_ir1,
            round(float(ir1), 4) if _is_finite(ir1) else None,
            gate.min_oos_1x_ir,
            (
                f"样本外 1 倍滑点超额信息比率 {ir1:+.3f} ≥ 门槛 {gate.min_oos_1x_ir:.3f}"
                if ok_ir1 and ir1 is not None
                else f"样本外 1 倍滑点超额信息比率 {_fmt_opt(ir1, '+.3f')}，低于门槛 {gate.min_oos_1x_ir:.3f}"
            ),
        )
        if gate.max_oos_annualized_turnover_pct is not None:
            ok_turn = oos_1x.annualized_turnover_pct <= gate.max_oos_annualized_turnover_pct
            _add(
                "oos_turnover_cap",
                ok_turn,
                round(float(oos_1x.annualized_turnover_pct), 2),
                gate.max_oos_annualized_turnover_pct,
                f"样本外单边年化换手 {oos_1x.annualized_turnover_pct:.1f}% {'≤' if ok_turn else '>'} 上限 {gate.max_oos_annualized_turnover_pct:.1f}%",
            )
    if oos_2x is not None:
        ex2 = oos_2x.excess_annualized_return_pct
        ok_ex2 = ex2 is not None and ex2 > gate.min_oos_2x_excess_ann_pct
        _add(
            "oos_2x_excess_ann",
            ok_ex2,
            round(float(ex2), 4) if _is_finite(ex2) else None,
            f"> {gate.min_oos_2x_excess_ann_pct:+.2f}%",
            (
                f"样本外 2 倍滑点压测年化超额 {ex2:+.2f}%，仍保持正超额"
                if ok_ex2 and ex2 is not None
                else f"样本外 2 倍滑点压测年化超额 {_fmt_opt(ex2, '+.2f', suffix='%')}，已被交易摩擦吞噬"
            ),
        )

    # 四档定性归类
    req_checks = [c for c in checks if c["required"]]
    opt_checks = [c for c in checks if not c["required"]]
    req_passed = sum(1 for c in req_checks if c["passed"])
    opt_note = f"（另含 {len(opt_checks)} 项参考项）" if opt_checks else ""
    all_passed = all(c["passed"] for c in req_checks) and (oos_1x is not None or not run_backtest)
    stat_ok = sign_ok and ok_ic and (abs_t is not None and abs_t >= gate.min_oos_t_stat_base)
    short_driven = (
        stat_ok
        and (not ok_long or (oos_1x is not None and (oos_1x.excess_annualized_return_pct or 0.0) <= 0.0))
        and short_ex is not None
        and float(short_ex) < -0.20
        and (long_share is None or float(long_share) <= 0.30)
    )

    if all_passed and run_backtest:
        verdict = "pass"
    elif short_driven:
        verdict = "filter_only"
    elif stat_ok and ok_long:
        verdict = "watch"
    else:
        verdict = "reject"

    verdict_label = VERDICT_LABELS[verdict]
    failed_reasons = [c["reason"] for c in checks if c["required"] and not c["passed"]]
    if verdict == "pass":
        ex1_s = f"{oos_1x.excess_annualized_return_pct:+.2f}%" if (oos_1x and oos_1x.excess_annualized_return_pct is not None) else "—"
        ir1_s = f"{oos_1x.information_ratio:+.3f}" if (oos_1x and oos_1x.information_ratio is not None) else "—"
        ex2_part = ""
        if oos_2x and oos_2x.excess_annualized_return_pct is not None:
            ir2_s = f"{oos_2x.information_ratio:+.3f}" if oos_2x.information_ratio is not None else "—"
            ex2_part = f"、2 倍滑点年化超额 {oos_2x.excess_annualized_return_pct:+.2f}%（超额信息比率 {ir2_s}）"
        verdict_summary = (
            f"核心必过项 {req_passed}/{len(req_checks)} 通过{opt_note}："
            f"样本外 {dir_h}日 RankIC = {_fmt_opt(te_ic, '+.4f')}、校正 t 值 = {_fmt_opt(te_t, '+.2f')}"
            f"（累计试错 {trials} 次，要求 |t| ≥ {req_t:.2f}）、1 倍滑点年化超额 {ex1_s}（超额信息比率 {ir1_s}）{ex2_part}，"
            f"可作为合格主因子候选（须人工审阅后手动入库）。"
        )
    elif verdict == "filter_only":
        verdict_summary = (
            f"样本外统计预测显著（{dir_h}日 RankIC = {_fmt_opt(te_ic, '+.4f')}、校正 t 值 = {_fmt_opt(te_t, '+.2f')}），"
            f"但超额主要由规避底组暴跌驱动（做空底组超初池 {_fmt_opt(short_ex, '+.3f', suffix='%')}、做多顶组 {_fmt_opt(long_ex, '+.3f', suffix='%')}），"
            f"纯多头选股效率不足（核心必过项 {req_passed}/{len(req_checks)} 通过{opt_note}），建议降级为排雷黑名单过滤器。"
        )
    elif verdict == "watch":
        if failed_reasons:
            verdict_summary = (
                f"样本外统计方向与多头端成立（{dir_h}日 RankIC = {_fmt_opt(te_ic, '+.4f')}、校正 t 值 = {_fmt_opt(te_t, '+.2f')}），"
                f"核心必过项 {req_passed}/{len(req_checks)} 通过{opt_note}，仍有 {len(failed_reasons)} 项待复核短板："
                + "；".join(failed_reasons[:3])
            )
        else:
            verdict_summary = (
                f"样本外统计方向与多头端成立（{dir_h}日 RankIC = {_fmt_opt(te_ic, '+.4f')}、校正 t 值 = {_fmt_opt(te_t, '+.2f')}），"
                f"核心必过项 {req_passed}/{len(req_checks)} 通过{opt_note}，但尚未运行第 7 步纯多头扣费回测验证交易摩擦与实盘约束，暂定观察待定。"
            )
    else:
        verdict_summary = (
            f"核心必过项 {req_passed}/{len(req_checks)} 通过{opt_note}，未达入库门槛（{len(failed_reasons)} 项未通过）："
            + ("；".join(failed_reasons[:3]) if failed_reasons else "缺少有效样本外回测或统计证据。")
        )

    limitations: list[str] = [
        "离线回测按固定双边滑点与公开历史日线撮合，未模拟大资金冲击成本、盘口深度与集合竞价流动性约束。",
        "研究产物严格隔离于研究目录，即使定性为合格留存也严禁自动覆盖现役公开或私人因子/策略库，须经人工审阅与前向模拟验收。",
    ]
    if not has_delisted_stocks:
        limitations.append("本次历史面板未检测到已退市标的，历史样本可能存在一定幸存者偏差。")
    if not run_backtest:
        limitations.append("本次运行未开启第 7 步纯多头扣费回测，尚未验证交易费用、涨跌停与 T+1 实盘撮合损耗。")
    if not ran_neighbor_backtest:
        limitations.append("本次未附跑多档持股数与缓冲区邻域回测，如需核验参数高原建议补充同族不同窗口参数横向对比。")
    if not ran_random_baseline:
        limitations.append("本次未运行固定风控下的随机选股对照基线，终审入库前建议补充随机对照检验。")
    if not ran_orth:
        limitations.append("本次未运行相对已留存主因子的顺序正交化增量检验，多因子组合前建议核查残差样本外贡献。")
    for w in warnings:
        if w and w not in limitations:
            limitations.append(f"运行告警：{w}")

    return (
        tuple(checks),
        verdict,
        verdict_label,
        verdict_summary,
        adj_p,
        req_t,
        tuple(limitations),
    )


def run_buffered_factor_backtest(
    panel: HistoryPanel,
    universe_df: Any,
    score_col: str,
    *,
    direction: int = 1,
    windows: Sequence[tuple[str, str, str, bool]] | None = None,
    spec: BufferedBacktestSpec | None = None,
    industry_col: str = "sw_industry_code",
    split_markers: Sequence[str] = (),
    include_curves: bool = True,
    on_raw_result: Callable[[str, float, Any], None] | None = None,
) -> tuple[BufferedBacktestSummary, ...]:
    """在标准初池打分列上执行 Top-N / Buffer-M 扣费回测（默认不限行业、1x/2x 滑点、对标 H00852.CSI）。"""
    bt_spec = spec or BufferedBacktestSpec()
    td_all = list(panel.trading_days)
    if not td_all:
        raise ResearchError("历史面板交易日列表为空")
    win_list = (
        list(windows)
        if windows is not None
        else [("full", td_all[0], td_all[-1], False)]
    )
    primary_bench = bt_spec.benchmarks[0][0] if bt_spec.benchmarks else "H00852.CSI"
    summaries: list[BufferedBacktestSummary] = []

    for win_name, s_d, e_d, inc_prior in win_list:
        sig_df, caps = _build_buffered_signals(
            universe_df,
            score_col,
            td_all,
            s_d,
            e_d,
            direction=direction,
            top_n=bt_spec.top_n,
            buffer_size=bt_spec.buffer_size,
            rebalance_every_n_days=bt_spec.rebalance_every_n_days,
            include_prior_day_signal=inc_prior,
            industry_col=industry_col,
        )
        for mult in bt_spec.slippage_multipliers:
            slip_bps = float(DEFAULT_ACCOUNT_SLIPPAGE_BPS) * float(mult)
            fees = FeeConfig(slippage_bps=slip_bps)
            res = run_buffered_panel_backtest(
                panel=panel,
                start_date=s_d,
                end_date=e_d,
                signals_df=sig_df,
                exec_day_caps=caps,
                params={
                    "max_positions": bt_spec.top_n,
                    "buffer_size": bt_spec.buffer_size,
                    "max_per_industry": bt_spec.max_per_industry,
                    "single_weight_pct": round(100.0 / float(max(1, bt_spec.top_n)), 4),
                },
                execution_price_mode=bt_spec.execution_price_mode,
                initial_cash_cents=bt_spec.initial_cash_cents,
                fees=fees,
                backend=bt_spec.backend,
                rebalance_every_n_days=bt_spec.rebalance_every_n_days,
                benchmarks=bt_spec.benchmarks,
                carry_pending_sells=bt_spec.carry_pending_sells,
                save=False,
            )
            if on_raw_result is not None:
                on_raw_result(win_name, float(mult), res)
            m = res.metrics
            b_cmp = next((b for b in res.benchmarks if b.board_code == primary_bench), None)
            p_cmp = next((b for b in res.benchmarks if b.board_code != primary_bench), None)
            mean_mx, p95_mx, true_max_mx, mean_pct = _extract_industry_concentration(universe_df, res, industry_col)
            is_full_primary_slip = (
                win_name == "full"
                and bool(bt_spec.slippage_multipliers)
                and abs(float(mult) - float(bt_spec.slippage_multipliers[0])) < 1e-6
            )
            mo_rows = (
                _compute_monthly_bt_excess(res, panel, primary_bench)
                if is_full_primary_slip
                else ()
            )
            yr_rows = (
                _compute_yearly_bt_excess(res, panel, primary_bench, monthly_rows=mo_rows)
                if is_full_primary_slip
                else ()
            )
            fees_ratio_pct = (
                round(m.total_fees_cents / m.initial_cash_cents * 100.0, 4)
                if m.initial_cash_cents > 0
                else 0.0
            )
            rej_map = _extract_rejected_by_reason(res)
            nav_curve = (
                _extract_bt_nav_curve(res, panel, primary_bench, split_markers=split_markers)
                if (include_curves and win_name in ("full", "oos"))
                else ()
            )
            summaries.append(
                BufferedBacktestSummary(
                    window_name=win_name,
                    slippage_mult=float(mult),
                    slippage_bps=slip_bps,
                    start_date=res.start_date,
                    end_date=res.end_date,
                    trading_days=m.trading_days,
                    total_return_pct=m.total_return_pct,
                    annualized_return_pct=m.annualized_return_pct,
                    max_drawdown_pct=m.max_drawdown_pct,
                    sharpe_ratio=m.sharpe_ratio,
                    annualized_turnover_pct=m.annualized_turnover_pct,
                    bilateral_annualized_turnover_pct=m.bilateral_annualized_turnover_pct,
                    filled_orders_count=m.filled_orders_count,
                    rejected_orders_count=m.rejected_orders_count,
                    benchmark_code=primary_bench,
                    benchmark_total_return_pct=b_cmp.total_return_pct if b_cmp else None,
                    benchmark_annualized_return_pct=b_cmp.annualized_return_pct if b_cmp else None,
                    excess_total_return_pct=b_cmp.excess_return_pct if b_cmp else None,
                    excess_annualized_return_pct=b_cmp.excess_annualized_return_pct if b_cmp else None,
                    information_ratio=b_cmp.information_ratio if b_cmp else None,
                    tracking_error_pct=b_cmp.tracking_error_pct if b_cmp else None,
                    excess_max_drawdown_pct=b_cmp.excess_max_drawdown_pct if b_cmp else None,
                    excess_max_drawdown_start=b_cmp.excess_max_drawdown_start if b_cmp else None,
                    excess_max_drawdown_end=b_cmp.excess_max_drawdown_end if b_cmp else None,
                    excess_win_rate_pct=b_cmp.excess_win_rate_pct if b_cmp else None,
                    mean_max_industry_count=mean_mx,
                    p95_max_industry_count=p95_mx,
                    max_industry_count=true_max_mx,
                    mean_top1_industry_pct=mean_pct,
                    yearly_breakdown=yr_rows,
                    total_fees_ratio_pct=fees_ratio_pct,
                    rejected_by_reason=rej_map,
                    price_benchmark_code=p_cmp.board_code if p_cmp else None,
                    price_benchmark_annualized_return_pct=p_cmp.annualized_return_pct if p_cmp else None,
                    nav_curve=nav_curve,
                    top_n=bt_spec.top_n,
                    buffer_size=bt_spec.buffer_size,
                    max_drawdown_start=m.max_drawdown_start,
                    max_drawdown_end=m.max_drawdown_end,
                    annualized_volatility_pct=m.annualized_volatility_pct,
                    calmar_ratio=m.calmar_ratio,
                    win_rate_pct=m.win_rate_pct,
                    profit_loss_ratio=m.profit_loss_ratio,
                    sortino_ratio=m.sortino_ratio,
                    max_underwater_days=m.max_underwater_days,
                    excess_calmar_ratio=b_cmp.excess_calmar_ratio if b_cmp else None,
                    excess_max_underwater_days=b_cmp.excess_max_underwater_days if b_cmp else None,
                    excess_profit_loss_ratio=b_cmp.excess_profit_loss_ratio if b_cmp else None,
                    monthly_excess_win_rate_pct=b_cmp.monthly_excess_win_rate_pct if b_cmp else None,
                    monthly_breakdown=mo_rows,
                )
            )
    return tuple(summaries)


def _save_factor_study(settings: Settings, result: SingleFactorStudyResult) -> Path:
    return save_factor_study_record(settings, result.to_dict())


_FACTOR_COL_TO_AUX: dict[str, tuple[str, ...]] = {
    "pead_profit_accel": ("financial_events",),
    "pead_rev_accel": ("financial_events",),
    "deducted_ep_ttm": ("daily_metrics", "financial_events"),
    "deducted_profit_ttm": ("financial_events",),
    "prev_deducted_profit_ttm": ("financial_events",),
    "roe_ttm": ("financial_events",),
    "prev_roe_ttm": ("financial_events",),
    "earnings_cash_content_ttm": ("financial_events",),
    "prev_earnings_cash_content_ttm": ("financial_events",),
    "revenue_growth_ttm": ("financial_events",),
    "revenue_yoy": ("financial_events",),
    "prev_revenue_yoy": ("financial_events",),
    "debt_to_assets": ("financial_events",),
    "holder_num_change_pct": ("shareholder_count",),
    "holder_num": ("shareholder_count",),
    "top10_float_ratio": ("top10_holders",),
    "top10_hold_ratio": ("top10_holders",),
    "holder_net_trade_ratio_90d": ("holder_trade",),
    "holder_net_trade_shares_90d": ("holder_trade",),
    "equity_pledge_ratio": ("equity_pledge",),
    "upcoming_float_unlock_ratio_90d": ("share_float",),
    "dt_billboard_net_amount": ("dragon_tiger",),
    "dt_billboard_net_ratio_pct": ("dragon_tiger",),
    "dt_inst_net_amount": ("dragon_tiger",),
    "financing_balance": ("margin_trading",),
    "financing_net_buy": ("margin_trading",),
    "financing_mv_ratio_pct": ("margin_trading",),
    "bt_vwap_premium_pct": ("block_trades",),
    "bt_amount_sum": ("block_trades",),
    "nb_total_net_buy": ("northbound_flow",),
    "sb_total_net_buy": ("southbound_flow",),
}


def _infer_attach_datasets_for_factor(
    settings: Settings | None,
    factor_id: str,
    factor_registry: FactorRegistry | None,
) -> tuple[str, ...]:
    inferred: list[str] = ["daily_metrics"]
    if factor_id in _FACTOR_COL_TO_AUX:
        for ds in _FACTOR_COL_TO_AUX[factor_id]:
            if ds not in inferred:
                inferred.append(ds)
    reg = factor_registry if factor_registry is not None else discover_factors(settings)
    spec = reg.get(factor_id)
    if spec is not None:
        try:
            req_datasets = tuple(reg.required_data((factor_id,)).keys())
        except Exception:
            req_datasets = spec.required_datasets
        for ds in req_datasets:
            mapped = "financial_events" if ds == "financial_ttm" else ds
            if mapped in ALL_EXTENDED_AUX_DATASETS and mapped not in inferred:
                inferred.append(mapped)
    return tuple(inferred)


def run_single_factor_study(
    settings: Settings | None,
    factor_id: str,
    *,
    panel: HistoryPanel | None = None,
    universe_df: Any | None = None,
    factor_fn: Callable[[Any], Any] | None = None,
    factor_registry: FactorRegistry | None = None,
    start_date: str | date | None = "2015-01-01",
    end_date: str | date | None = None,
    train_end: str | date | None = "2020-12-31",
    valid_end: str | date | None = "2023-12-31",
    horizons: Sequence[int] = (1, 5, 10, 20),
    direction_horizon: int = 20,
    embargo_days: int | None = None,
    preprocess: bool = True,
    universe_spec: UniverseSpec | None = None,
    preprocess_spec: PreprocessSpec | None = None,
    backtest_spec: BufferedBacktestSpec | None = None,
    attach_datasets: str | Sequence[str] | None = None,
    run_backtest: bool = True,
    direction_override: int | None = None,
    anchor_factors: Sequence[str] | None = DEFAULT_ANCHOR_FACTORS,
    style_factors: Sequence[str] | None = DEFAULT_STYLE_FACTORS,
    gate_config: StudyGateConfig | None = None,
    n_trials_override: int | None = None,
    compare_backtest_specs: Sequence[BufferedBacktestSpec] = (),
    orth_against_anchors: bool = False,
    run_random_baseline: bool = False,
    random_baseline_trials: int = 20,
    random_baseline_seed: int = 42,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    save: bool = False,
) -> SingleFactorStudyResult:
    """执行完整单因子 7 步正规研究流水线（含预处理诊断、相关性排重、曲线留痕与闸门定性）并可选保存隔离档案。"""
    import polars as pl

    t0 = time_mod.monotonic()

    def _check_cancel() -> None:
        if cancel_check is not None and cancel_check():
            raise FactorStudyCancelledError("单因子研究任务已取消")

    def _emit(phase: str, message: str, pct: float) -> None:
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": phase,
                    "message": message,
                    "pct": round(float(pct), 1),
                    "elapsed_sec": round(time_mod.monotonic() - t0, 2),
                }
            )

    fid = str(factor_id).strip()
    if not fid:
        raise ResearchError("factor_id 不能为空")
    if direction_override is not None and direction_override not in (-1, 1):
        raise ResearchError(f"direction_override 必须为 -1 或 +1: {direction_override!r}")

    eff_u_spec = universe_spec or UniverseSpec()
    eff_p_spec = preprocess_spec or PreprocessSpec()
    eff_b_spec = backtest_spec or BufferedBacktestSpec()
    eff_gate = gate_config or StudyGateConfig()
    eff_anchors = tuple(str(a).strip() for a in (anchor_factors or ()) if str(a).strip())
    eff_styles = tuple(str(s).strip() for s in (style_factors or ()) if str(s).strip())
    sorted_h = tuple(sorted({int(h) for h in horizons}))
    if not sorted_h or sorted_h[0] < 1:
        raise ResearchError(f"horizons 必须包含 >= 1 的正整数: {horizons!r}")
    eff_embargo = max(sorted_h) if embargo_days is None else max(int(embargo_days), max(sorted_h))

    _check_cancel()
    _emit("universe", f"正在构建标准初池并加载 {fid} 所需 PIT 数据...", 5.0)
    factor_meta = _collect_factor_meta(settings, fid, factor_registry)
    eff_attach = (
        _infer_attach_datasets_for_factor(settings, fid, factor_registry)
        if attach_datasets is None
        else attach_datasets
    )

    owns_panel = panel is None
    if universe_df is None:
        hist_panel, u_df = build_standard_universe(
            settings,
            panel=panel,
            start_date=start_date,
            end_date=end_date,
            spec=eff_u_spec,
            attach_datasets=eff_attach,
            include_public_pv=True,
        )
        if owns_panel:
            hist_panel.aux_tables.pop("daily_metrics", None)
    else:
        if panel is None:
            raise ResearchError("传入 universe_df 时必须同时提供 panel")
        hist_panel = panel
        u_df = universe_df

    _check_cancel()
    _emit("factor", f"正在计算因子 {fid} 与截面预处理...", 20.0)
    u_df, res_warnings = resolve_factor_column(
        settings,
        hist_panel,
        u_df,
        fid,
        factor_fn=factor_fn,
        factor_registry=factor_registry,
    )
    warnings: list[str] = list(hist_panel.coverage.coverage_warnings) + list(res_warnings)

    if preprocess:
        eval_col = f"{fid}_clean"
        u_df = preprocess_factor_columns(u_df, (fid,), suffix="_clean", spec=eff_p_spec)
    else:
        eval_col = fid

    eval_days = sorted(str(d) for d in u_df["trade_date"].unique().to_list())
    use_explicit_split = train_end is not None or valid_end is not None
    split = build_temporal_split(
        eval_days,
        forward_horizon=max(sorted_h),
        embargo_days=eff_embargo,
        train_start=start_date if use_explicit_split else None,
        train_end=train_end,
        valid_end=valid_end,
        test_end=end_date if use_explicit_split else None,
    )
    validate_temporal_split(split, eval_days)
    split_markers = (
        split.train.start_date,
        split.train.end_date,
        split.valid.start_date,
        split.valid.end_date,
        split.test.start_date,
        split.test.end_date,
    )

    # 覆盖率统计（绝不填零）
    raw_cov: dict[str, float] = {}
    clean_cov: dict[str, float] = {}
    for sp_name, win in (("train", split.train), ("valid", split.valid), ("test", split.test)):
        sp_sub = u_df.filter(pl.col("trade_date").is_in(list(win.trading_days))).select([fid, eval_col])
        n_sp = sp_sub.height
        raw_ok = sp_sub.filter(pl.col(fid).is_not_null() & pl.col(fid).cast(pl.Float64).is_finite()).height
        cln_ok = sp_sub.filter(pl.col(eval_col).is_not_null() & pl.col(eval_col).cast(pl.Float64).is_finite()).height
        raw_cov[sp_name] = round(raw_ok / n_sp, 6) if n_sp > 0 else 0.0
        clean_cov[sp_name] = round(cln_ok / n_sp, 6) if n_sp > 0 else 0.0

    # 流式逐窗口、逐持有期计算 RankIC / IC 衰减 / 5 & 10 分组（避免多副本占满内存）
    slim_ic = u_df.select(["symbol", "trade_date", "open", "close", "adj_factor", eval_col]).with_columns(
        pl.lit(False).alias("suspended")
    )
    dir_h = direction_horizon if direction_horizon in sorted_h else sorted_h[-1]

    # 先基于 Train 窗口盲定方向
    if direction_override is not None:
        locked_dir = int(direction_override)
        dir_h5 = locked_dir
    else:
        tr_dir_lab = compute_split_forward_returns(slim_ic, split.train, dir_h, entry_mode="next_open")
        _, locked_dir = compute_split_metrics(tr_dir_lab, split.train, eval_col, direction=None, forward_horizon=dir_h)
        del tr_dir_lab
        if 5 in sorted_h and dir_h != 5:
            tr_dir5_lab = compute_split_forward_returns(slim_ic, split.train, 5, entry_mode="next_open")
            _, dir_h5 = compute_split_metrics(tr_dir5_lab, split.train, eval_col, direction=None, forward_horizon=5)
            del tr_dir5_lab
        else:
            dir_h5 = locked_dir
        gc.collect()

    _check_cancel()
    _emit("ic_quantiles", "正在评估三段 IC 衰减、分年稳定性与 5/10 分组单调性...", 38.0)
    ic_decay_map: dict[str, IcDecayResult] = {}
    q5_map: dict[str, dict[int, QuantileGroupResult]] = {"train": {}, "valid": {}, "test": {}}
    q10_map: dict[str, dict[int, QuantileGroupResult]] = {"train": {}, "valid": {}, "test": {}}
    yearly_ic_map: dict[int, list[dict[str, Any]]] = {}
    daily_ic_series: dict[str, list[dict[str, Any]]] = {}
    q_horizons = tuple(h for h in (5, 20) if h in sorted_h) or (sorted_h[-1],)

    for sp_name, win in (("train", split.train), ("valid", split.valid), ("test", split.test)):
        ic_decay_map[sp_name] = compute_ic_decay(
            slim_ic,
            eval_col,
            win,
            horizons=sorted_h,
            entry_mode="next_open",
            direction=locked_dir,
        )
        for h_q in q_horizons:
            lab_q = compute_split_forward_returns(slim_ic, win, h_q, entry_mode="next_open")
            q5_map[sp_name][h_q] = _compute_quantile_groups(lab_q, eval_col, sp_name, h_q, locked_dir, n_groups=5)
            q10_map[sp_name][h_q] = _compute_quantile_groups(lab_q, eval_col, sp_name, h_q, locked_dir, n_groups=10)
            del lab_q
        gc.collect()

    all_win = SplitWindow("all", eval_days[0], eval_days[-1], tuple(eval_days))
    for h_y in q_horizons:
        lab_all = compute_split_forward_returns(slim_ic, all_win, h_y, entry_mode="next_open")
        yr_rows, d_series = _compute_yearly_and_daily_ic(
            lab_all,
            eval_col,
            locked_dir,
            split_markers=split_markers,
        )
        yearly_ic_map[h_y] = yr_rows
        daily_ic_series[str(h_y)] = d_series
        del lab_all

    # 5 分组 H=1 next_open 无摩擦日频净值曲线与多空归因
    quantile_nav_series = _compute_quantile_daily_nav(
        slim_ic,
        eval_col,
        all_win,
        locked_dir,
        n_groups=5,
        split_markers=split_markers,
    )
    long_short_attr = _compute_long_short_attribution(q5_map, q10_map, locked_dir)
    del slim_ic
    gc.collect()

    _check_cancel()
    _emit("diagnostics", "正在计算预处理暴露对照、信号自相关与样本内相关性排重...", 58.0)
    preproc_diag = _compute_preprocess_diagnostics(
        u_df,
        fid,
        eval_col,
        split,
        dir_h=dir_h,
        direction=locked_dir,
        preprocess=preprocess,
        p_spec=eff_p_spec,
    )
    signal_turn = _compute_signal_turnover(u_df, eval_col, locked_dir, top_n=eff_b_spec.top_n)
    eff_reg = factor_registry if factor_registry is not None else discover_factors(settings)
    reg_factor_names = {spec.id: spec.name for spec in eff_reg.list_factors()}
    corr_summary = _compute_factor_correlations(
        u_df,
        fid,
        eval_col,
        split,
        anchor_factors=eff_anchors,
        style_factors=eff_styles,
        orth_against_anchors=orth_against_anchors,
        dir_h=dir_h,
        direction=locked_dir,
        factor_names=reg_factor_names,
    )

    backtest_results: tuple[BufferedBacktestSummary, ...] = ()
    neighbor_bt_results: list[BufferedBacktestSummary] = []
    random_baseline_dict: dict[str, Any] | None = None
    if run_backtest:
        _check_cancel()
        _emit("backtest", "正在执行纯多头 Top-N/Buffer 扣费回测与 1x/2x 滑点压测...", 72.0)
        # 构造 IS / OOS / Full 回测窗：OOS 从 valid_end 下一交易日起无缝进入，避免漏掉 2024 年 1 月极端行情
        td_all = list(hist_panel.trading_days)
        after_valid = [d for d in td_all if d > split.valid.end_date and d <= split.test.end_date]
        oos_start = after_valid[0] if after_valid else split.test.start_date
        bt_windows = [
            ("is", split.train.start_date, split.valid.end_date, False),
            ("oos", oos_start, split.test.end_date, bool(after_valid)),
            ("full", split.train.start_date, split.test.end_date, False),
        ]
        backtest_results = run_buffered_factor_backtest(
            hist_panel,
            u_df,
            eval_col,
            direction=locked_dir,
            windows=bt_windows,
            spec=eff_b_spec,
            industry_col=eff_p_spec.industry_col,
            split_markers=split_markers,
            include_curves=True,
        )
        for nb_spec in compare_backtest_specs:
            _check_cancel()
            nb_res = run_buffered_factor_backtest(
                hist_panel,
                u_df,
                eval_col,
                direction=locked_dir,
                windows=[("oos", oos_start, split.test.end_date, bool(after_valid)), ("full", split.train.start_date, split.test.end_date, False)],
                spec=nb_spec,
                industry_col=eff_p_spec.industry_col,
                split_markers=split_markers,
                include_curves=False,
            )
            neighbor_bt_results.extend(nb_res)

        if run_random_baseline:
            _check_cancel()
            _emit("random_baseline", f"正在运行 {random_baseline_trials} 次固定风控随机选股对照基线...", 88.0)
            oos_1x = next((b for b in backtest_results if b.window_name == "oos" and abs(b.slippage_mult - 1.0) < 1e-6), None)
            target_map = (
                {
                    "total_return_pct": oos_1x.total_return_pct,
                    "annualized_return_pct": oos_1x.annualized_return_pct,
                    "sharpe_ratio": oos_1x.sharpe_ratio,
                    "max_drawdown_pct": oos_1x.max_drawdown_pct,
                }
                if oos_1x is not None
                else None
            )
            rb_res = run_random_selection_baseline(
                hist_panel,
                start_date=oos_start,
                end_date=split.test.end_date,
                target_metrics=target_map,
                top_k=eff_b_spec.top_n,
                rebalance_every_n_days=max(5, eff_b_spec.rebalance_every_n_days),
                n_trials=max(1, int(random_baseline_trials)),
                seed=int(random_baseline_seed),
                execution_price_mode=eff_b_spec.execution_price_mode,
                backend=eff_b_spec.backend,
                exclude_st=eff_u_spec.exclude_st,
                eligible_pool_df=u_df.select(["trade_date", "symbol"]),
                carry_pending_sells=eff_b_spec.carry_pending_sells,
            )
            random_baseline_dict = rb_res.to_dict()

    # 统计累计试错次数（防数据窥探记账）
    if n_trials_override is not None:
        eff_n_trials = max(1, int(n_trials_override))
    elif settings is not None:
        eff_n_trials = max(1, count_total_trials(settings) + 1)
    else:
        eff_n_trials = 1

    has_delisted = bool(getattr(hist_panel.coverage, "has_delisted_stocks", False))
    dedup_warnings = tuple(dict.fromkeys(w for w in warnings if w))
    gate_checks, verdict, verdict_label, verdict_summary, adj_p, req_t, limitations = _evaluate_study_gates(
        factor_id=fid,
        dir_h=dir_h,
        direction=locked_dir,
        clean_cov=clean_cov,
        ic_decay_map=ic_decay_map,
        yearly_ic_map=yearly_ic_map,
        quantiles_5=q5_map,
        long_short_attr=long_short_attr,
        correlations=corr_summary,
        backtests=backtest_results,
        gate=eff_gate,
        n_trials=eff_n_trials,
        has_delisted_stocks=has_delisted,
        warnings=dedup_warnings,
        run_backtest=run_backtest,
        ran_neighbor_backtest=bool(neighbor_bt_results),
        ran_random_baseline=random_baseline_dict is not None,
        ran_orth=bool(corr_summary.get("orthogonalize_incremental")),
    )

    now_dt = now_shanghai()
    study_id = f"study_{now_dt.strftime('%Y%m%d_%H%M%S')}_{time_mod.time_ns() % 1_000_000:06d}"
    result = SingleFactorStudyResult(
        study_id=study_id,
        factor_id=fid,
        evaluated_col=eval_col,
        direction=locked_dir,
        direction_h5=dir_h5,
        preprocessed=preprocess,
        universe_spec=eff_u_spec.to_dict(),
        preprocess_spec=eff_p_spec.to_dict(),
        backtest_spec=eff_b_spec.to_dict(),
        split=split,
        universe_rows=u_df.height,
        universe_trading_days=len(eval_days),
        raw_coverage_by_split=raw_cov,
        clean_coverage_by_split=clean_cov,
        ic_decay_by_split=ic_decay_map,
        yearly_ic_by_horizon=yearly_ic_map,
        quantiles_5=q5_map,
        quantiles_10=q10_map,
        backtests=backtest_results,
        warnings=dedup_warnings,
        created_at=now_dt,
        elapsed_sec=round(time_mod.monotonic() - t0, 3),
        factor_meta=factor_meta,
        preprocess_diagnostics=preproc_diag,
        signal_turnover=signal_turn,
        correlations=corr_summary,
        daily_ic_series=daily_ic_series,
        quantile_nav_series=quantile_nav_series,
        long_short_attribution=long_short_attr,
        neighbor_backtests=tuple(neighbor_bt_results),
        random_baseline=random_baseline_dict,
        n_trials=eff_n_trials,
        multiple_testing_method="bonferroni",
        adjusted_p_value=adj_p,
        required_abs_t_stat=req_t,
        gate_checks=gate_checks,
        verdict=verdict,
        verdict_label=verdict_label,
        verdict_summary=verdict_summary,
        limitations=limitations,
        has_delisted_stocks=has_delisted,
    )
    if save:
        if settings is None:
            raise ResearchError("save=True 需要提供 settings")
        _save_factor_study(settings, result)
    _emit("done", f"单因子研究完成：{fid} -> {verdict_label}", 100.0)
    return result
