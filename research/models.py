"""平级 research/ 模块核心数据契约、异常与统一免责声明（纯标准库，零 polars 导入）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Any, Callable

from core.market import SHANGHAI

RESEARCH_DISCLAIMER = (
    "自动因子挖掘与样本外 OOS 检验结果仅用于隔离研究与人工复核，"
    "不构成投资建议，严禁未经人工审阅自动写入现役公开或私人因子/策略库。"
)
FORWARD_ARENA_DISCLAIMER = (
    "前向同场赛马严格分栏核算两本账：模拟账户净值为扣费撮合收益，"
    "原名单观察统计为事后价格变动观察，二者严禁混为一谈，且不构成实盘业绩承诺。"
)
BACKTEST_ARENA_DISCLAIMER = (
    "离线回测同场赛马基于同一历史面板与统一费率口径对照，"
    "仅用于研发横向评估，不能替代前向模拟跟踪或真实交易表现。"
)


class ResearchError(Exception):
    """因子挖掘、时序切分、样本外评估或同场赛马异常。"""


class ResearchIsolationError(ResearchError):
    """违反 research/ 绝对物理隔离红线（企图写入受保护目录或逃逸研究目录）。"""


def _ensure_tz(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    num = float(value)
    return num if math.isfinite(num) else None


@dataclass(frozen=True)
class SplitWindow:
    """单个严格升序交易日切分窗口（Train / Valid / Test）。"""

    name: str
    start_date: str
    end_date: str
    trading_days: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.trading_days)

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "name": self.name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "count": self.count,
            "trading_days": list(self.trading_days),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SplitWindow:
        """从字典还原 SplitWindow。"""
        return cls(
            name=str(data["name"]),
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            trading_days=tuple(str(d) for d in (data.get("trading_days") or ())),
        )


@dataclass(frozen=True)
class TemporalSplit:
    """严格升序、互不重叠、带净化隔离带的 Train / Valid / Test(OOS) 时序切分。"""

    train: SplitWindow
    valid: SplitWindow
    test: SplitWindow
    forward_horizon: int
    embargo_days: int
    train_valid_embargo: tuple[str, ...]
    valid_test_embargo: tuple[str, ...]
    total_trading_days: int

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "train": self.train.to_dict(),
            "valid": self.valid.to_dict(),
            "test": self.test.to_dict(),
            "forward_horizon": self.forward_horizon,
            "embargo_days": self.embargo_days,
            "train_valid_embargo": list(self.train_valid_embargo),
            "valid_test_embargo": list(self.valid_test_embargo),
            "total_trading_days": self.total_trading_days,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TemporalSplit:
        """从字典还原 TemporalSplit。"""
        return cls(
            train=SplitWindow.from_dict(data["train"]),
            valid=SplitWindow.from_dict(data["valid"]),
            test=SplitWindow.from_dict(data["test"]),
            forward_horizon=int(data["forward_horizon"]),
            embargo_days=int(data["embargo_days"]),
            train_valid_embargo=tuple(str(d) for d in (data.get("train_valid_embargo") or ())),
            valid_test_embargo=tuple(str(d) for d in (data.get("valid_test_embargo") or ())),
            total_trading_days=int(data["total_trading_days"]),
        )


@dataclass(frozen=True)
class SplitMetrics:
    """单个切分窗口内的多维横截面因子评估指标。"""

    split_name: str
    start_date: str
    end_date: str
    trading_days: int
    evaluated_days: int
    active_rows: int
    valid_factor_rows: int
    missing_factor_rows: int
    paired_rows: int
    coverage_ratio: float
    rank_ic_mean: float | None
    rank_ic_std: float | None
    icir: float | None
    rank_ic_win_rate: float | None
    rank_ic_positive_rate: float | None
    rank_ic_t_stat: float | None
    rank_ic_p_value: float | None
    quantile_returns: dict[str, float | None]
    long_short_spread_pct: float | None
    directional_spread_pct: float | None
    monotonicity: float | None
    directional_monotonicity: float | None
    yearly_direction_consistency: float | None
    subperiod_ics: dict[str, float | None] = field(default_factory=dict)
    rank_ic_t_stat_iid: float | None = None
    newey_west_lag: int = 0
    missing_fwd_return_rows: int = 0
    dropped_fwd_return_rows: int = 0
    forward_return_coverage_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "split_name": self.split_name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "trading_days": self.trading_days,
            "evaluated_days": self.evaluated_days,
            "active_rows": self.active_rows,
            "valid_factor_rows": self.valid_factor_rows,
            "missing_factor_rows": self.missing_factor_rows,
            "paired_rows": self.paired_rows,
            "coverage_ratio": self.coverage_ratio,
            "rank_ic_mean": self.rank_ic_mean,
            "rank_ic_std": self.rank_ic_std,
            "icir": self.icir,
            "rank_ic_win_rate": self.rank_ic_win_rate,
            "rank_ic_positive_rate": self.rank_ic_positive_rate,
            "rank_ic_t_stat": self.rank_ic_t_stat,
            "rank_ic_t_stat_iid": self.rank_ic_t_stat_iid,
            "newey_west_lag": self.newey_west_lag,
            "rank_ic_p_value": self.rank_ic_p_value,
            "quantile_returns": dict(self.quantile_returns),
            "long_short_spread_pct": self.long_short_spread_pct,
            "directional_spread_pct": self.directional_spread_pct,
            "monotonicity": self.monotonicity,
            "directional_monotonicity": self.directional_monotonicity,
            "yearly_direction_consistency": self.yearly_direction_consistency,
            "subperiod_ics": dict(self.subperiod_ics),
            "missing_fwd_return_rows": self.missing_fwd_return_rows,
            "dropped_fwd_return_rows": self.dropped_fwd_return_rows,
            "forward_return_coverage_ratio": self.forward_return_coverage_ratio,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SplitMetrics:
        """从字典还原 SplitMetrics。"""
        valid_rows = int(data["valid_factor_rows"])
        paired = int(data["paired_rows"])
        raw_t = _opt_float(data.get("rank_ic_t_stat"))
        raw_t_iid = (
            _opt_float(data.get("rank_ic_t_stat_iid"))
            if "rank_ic_t_stat_iid" in data
            else raw_t
        )
        raw_missing_fwd = data.get("missing_fwd_return_rows")
        return cls(
            split_name=str(data["split_name"]),
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            trading_days=int(data["trading_days"]),
            evaluated_days=int(data["evaluated_days"]),
            active_rows=int(data["active_rows"]),
            valid_factor_rows=valid_rows,
            missing_factor_rows=int(data["missing_factor_rows"]),
            paired_rows=paired,
            coverage_ratio=float(data["coverage_ratio"]),
            rank_ic_mean=_opt_float(data.get("rank_ic_mean")),
            rank_ic_std=_opt_float(data.get("rank_ic_std")),
            icir=_opt_float(data.get("icir")),
            rank_ic_win_rate=_opt_float(data.get("rank_ic_win_rate")),
            rank_ic_positive_rate=_opt_float(data.get("rank_ic_positive_rate")),
            rank_ic_t_stat=raw_t,
            rank_ic_p_value=_opt_float(data.get("rank_ic_p_value")),
            quantile_returns={
                str(k): _opt_float(v) for k, v in (data.get("quantile_returns") or {}).items()
            },
            long_short_spread_pct=_opt_float(data.get("long_short_spread_pct")),
            directional_spread_pct=_opt_float(data.get("directional_spread_pct")),
            monotonicity=_opt_float(data.get("monotonicity")),
            directional_monotonicity=_opt_float(data.get("directional_monotonicity")),
            yearly_direction_consistency=_opt_float(data.get("yearly_direction_consistency")),
            subperiod_ics={
                str(k): _opt_float(v) for k, v in (data.get("subperiod_ics") or {}).items()
            },
            rank_ic_t_stat_iid=raw_t_iid,
            newey_west_lag=int(data.get("newey_west_lag", 0)),
            missing_fwd_return_rows=(
                int(raw_missing_fwd)
                if raw_missing_fwd is not None
                else max(0, valid_rows - paired)
            ),
            dropped_fwd_return_rows=int(data.get("dropped_fwd_return_rows", 0)),
            forward_return_coverage_ratio=_opt_float(data.get("forward_return_coverage_ratio")),
        )


@dataclass(frozen=True)
class OosBacktestSummary:
    """样本外 Test(OOS) 扣费组合回测脱敏摘要（不含个人资金绝对分/元字段）。"""

    backtest_id: str
    backend: str
    start_date: str
    end_date: str
    top_k: int
    rebalance_every_n_days: int
    total_return_pct: float
    annualized_return_pct: float
    benchmark_return_pct: float | None
    excess_return_pct: float | None
    max_drawdown_pct: float
    annualized_volatility_pct: float
    sharpe_ratio: float | None
    annualized_turnover_pct: float
    filled_orders_count: int
    rejected_orders_count: int
    total_fees_ratio_pct: float
    has_delisted_stocks: bool
    coverage_warnings: tuple[str, ...] = ()
    bilateral_annualized_turnover_pct: float = 0.0
    risk_free_rate_annual: float = 0.02

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "backtest_id": self.backtest_id,
            "backend": self.backend,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "top_k": self.top_k,
            "rebalance_every_n_days": self.rebalance_every_n_days,
            "total_return_pct": self.total_return_pct,
            "annualized_return_pct": self.annualized_return_pct,
            "benchmark_return_pct": self.benchmark_return_pct,
            "excess_return_pct": self.excess_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "annualized_volatility_pct": self.annualized_volatility_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "risk_free_rate_annual": self.risk_free_rate_annual,
            "annualized_turnover_pct": self.annualized_turnover_pct,
            "bilateral_annualized_turnover_pct": self.bilateral_annualized_turnover_pct,
            "filled_orders_count": self.filled_orders_count,
            "rejected_orders_count": self.rejected_orders_count,
            "total_fees_ratio_pct": self.total_fees_ratio_pct,
            "has_delisted_stocks": self.has_delisted_stocks,
            "coverage_warnings": list(self.coverage_warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OosBacktestSummary:
        """从字典还原 OosBacktestSummary。"""
        one_way = float(data["annualized_turnover_pct"])
        raw_bi = data.get("bilateral_annualized_turnover_pct")
        raw_rf = data.get("risk_free_rate_annual")
        return cls(
            backtest_id=str(data["backtest_id"]),
            backend=str(data["backend"]),
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            top_k=int(data["top_k"]),
            rebalance_every_n_days=int(data["rebalance_every_n_days"]),
            total_return_pct=float(data["total_return_pct"]),
            annualized_return_pct=float(data["annualized_return_pct"]),
            benchmark_return_pct=_opt_float(data.get("benchmark_return_pct")),
            excess_return_pct=_opt_float(data.get("excess_return_pct")),
            max_drawdown_pct=float(data["max_drawdown_pct"]),
            annualized_volatility_pct=float(data["annualized_volatility_pct"]),
            sharpe_ratio=_opt_float(data.get("sharpe_ratio")),
            annualized_turnover_pct=one_way,
            filled_orders_count=int(data["filled_orders_count"]),
            rejected_orders_count=int(data["rejected_orders_count"]),
            total_fees_ratio_pct=float(data["total_fees_ratio_pct"]),
            has_delisted_stocks=bool(data["has_delisted_stocks"]),
            coverage_warnings=tuple(str(w) for w in (data.get("coverage_warnings") or ())),
            bilateral_annualized_turnover_pct=(
                float(raw_bi) if raw_bi is not None else round(one_way * 2.0, 4)
            ),
            risk_free_rate_annual=float(raw_rf) if raw_rf is not None else 0.0,
        )


@dataclass(frozen=True)
class GateConfig:
    """样本外 OOS 防过拟合晋级闸门配置。"""

    min_coverage_ratio: float = 0.60
    min_oos_abs_rank_ic: float = 0.015
    min_oos_abs_icir: float = 0.15
    min_oos_t_stat_base: float = 2.0
    multiple_testing_alpha: float = 0.05
    multiple_testing_method: str = "bonferroni"
    require_train_oos_sign_match: bool = True
    require_valid_oos_sign_match: bool = False
    min_abs_monotonicity: float = 0.60
    min_yearly_consistency: float = 0.50
    max_abs_corr_with_existing: float = 0.70
    min_oos_net_return_pct: float = 0.0
    min_oos_excess_return_pct: float | None = None
    max_oos_annualized_turnover_pct: float | None = None
    min_cross_section: int = 10
    min_evaluated_days: int = 10

    def __post_init__(self) -> None:
        if not (0.0 < self.min_coverage_ratio <= 1.0):
            raise ResearchError(f"min_coverage_ratio 必须在 (0, 1] 内: {self.min_coverage_ratio!r}")
        if self.min_oos_abs_rank_ic < 0:
            raise ResearchError(f"min_oos_abs_rank_ic 不能为负: {self.min_oos_abs_rank_ic!r}")
        if self.min_oos_abs_icir < 0:
            raise ResearchError(f"min_oos_abs_icir 不能为负: {self.min_oos_abs_icir!r}")
        if self.min_oos_t_stat_base < 0:
            raise ResearchError(f"min_oos_t_stat_base 不能为负: {self.min_oos_t_stat_base!r}")
        if not (0.0 < self.multiple_testing_alpha < 1.0):
            raise ResearchError(
                f"multiple_testing_alpha 必须在 (0, 1) 内: {self.multiple_testing_alpha!r}"
            )
        if self.multiple_testing_method not in ("bonferroni", "holm"):
            raise ResearchError(
                f"multiple_testing_method 必须为 'bonferroni' 或 'holm': {self.multiple_testing_method!r}"
            )
        if not (0.0 <= self.min_abs_monotonicity <= 1.0):
            raise ResearchError(f"min_abs_monotonicity 必须在 [0, 1] 内: {self.min_abs_monotonicity!r}")
        if not (0.0 <= self.min_yearly_consistency <= 1.0):
            raise ResearchError(f"min_yearly_consistency 必须在 [0, 1] 内: {self.min_yearly_consistency!r}")
        if not (0.0 < self.max_abs_corr_with_existing <= 1.0):
            raise ResearchError(
                f"max_abs_corr_with_existing 必须在 (0, 1] 内: {self.max_abs_corr_with_existing!r}"
            )
        if self.min_cross_section < 5:
            raise ResearchError(f"min_cross_section 必须 >= 5（五分组评估下限）: {self.min_cross_section!r}")
        if self.min_evaluated_days < 2:
            raise ResearchError(f"min_evaluated_days 必须 >= 2: {self.min_evaluated_days!r}")

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "min_coverage_ratio": self.min_coverage_ratio,
            "min_oos_abs_rank_ic": self.min_oos_abs_rank_ic,
            "min_oos_abs_icir": self.min_oos_abs_icir,
            "min_oos_t_stat_base": self.min_oos_t_stat_base,
            "multiple_testing_alpha": self.multiple_testing_alpha,
            "multiple_testing_method": self.multiple_testing_method,
            "require_train_oos_sign_match": self.require_train_oos_sign_match,
            "require_valid_oos_sign_match": self.require_valid_oos_sign_match,
            "min_abs_monotonicity": self.min_abs_monotonicity,
            "min_yearly_consistency": self.min_yearly_consistency,
            "max_abs_corr_with_existing": self.max_abs_corr_with_existing,
            "min_oos_net_return_pct": self.min_oos_net_return_pct,
            "min_oos_excess_return_pct": self.min_oos_excess_return_pct,
            "max_oos_annualized_turnover_pct": self.max_oos_annualized_turnover_pct,
            "min_cross_section": self.min_cross_section,
            "min_evaluated_days": self.min_evaluated_days,
        }


@dataclass(frozen=True)
class GateCheck:
    """单项 OOS 晋级闸门校验结论。"""

    name: str
    passed: bool
    actual: float | str | None
    threshold: float | str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "name": self.name,
            "passed": self.passed,
            "actual": self.actual,
            "threshold": self.threshold,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GateCheck:
        """从字典还原 GateCheck。"""
        return cls(
            name=str(data["name"]),
            passed=bool(data["passed"]),
            actual=data.get("actual"),
            threshold=data.get("threshold"),
            reason=str(data["reason"]),
        )


@dataclass(frozen=True)
class FactorHypothesis:
    """可解释因子假设与确定性算子描述（支持内置算子库与外部大模型回调生成）。"""

    factor_id: str
    name: str
    hypothesis: str
    formula_desc: str
    unit: str
    warmup_days: int
    required_fields: tuple[str, ...]
    operator_spec: dict[str, Any] = field(default_factory=dict)
    expected_direction: int | None = None
    version: str = "0.1.0"
    source: str = "builtin_grid"
    panel_builder: Callable[[Any], Any] | None = field(default=None, repr=False, compare=False)
    code_template: str | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可持久化字典（剥离不可序列化回调）。"""
        return {
            "factor_id": self.factor_id,
            "name": self.name,
            "hypothesis": self.hypothesis,
            "formula_desc": self.formula_desc,
            "unit": self.unit,
            "warmup_days": self.warmup_days,
            "required_fields": list(self.required_fields),
            "operator_spec": dict(self.operator_spec),
            "expected_direction": self.expected_direction,
            "version": self.version,
            "source": self.source,
        }


@dataclass
class FactorEvaluationResult:
    """单次候选因子实验的完整 Train / Valid / Test(OOS) 评估与闸门判决。"""

    experiment_id: str
    factor_id: str
    name: str
    hypothesis: str
    formula_desc: str
    forward_horizon: int
    embargo_days: int
    n_trials: int
    direction: int
    split: TemporalSplit
    train_metrics: SplitMetrics | None
    valid_metrics: SplitMetrics | None
    test_metrics: SplitMetrics | None
    max_abs_corr_with_existing: float | None
    most_correlated_factor: str | None
    existing_factor_corrs: dict[str, float]
    multiple_testing_method: str
    adjusted_p_value: float | None
    required_abs_t_stat: float
    oos_backtest: OosBacktestSummary | None
    gate_checks: list[GateCheck]
    passed: bool
    status: str  # passed | rejected | error
    rejection_reasons: list[str]
    summary: str
    evaluated_at: datetime
    draft_path: str | None = None
    error_message: str | None = None
    disclaimer: str = RESEARCH_DISCLAIMER
    forward_entry_mode: str = "next_open"

    def to_dict(self) -> dict[str, Any]:
        """序列化为可落盘字典。"""
        return {
            "experiment_id": self.experiment_id,
            "factor_id": self.factor_id,
            "name": self.name,
            "hypothesis": self.hypothesis,
            "formula_desc": self.formula_desc,
            "forward_horizon": self.forward_horizon,
            "forward_entry_mode": self.forward_entry_mode,
            "embargo_days": self.embargo_days,
            "n_trials": self.n_trials,
            "direction": self.direction,
            "split": self.split.to_dict(),
            "train_metrics": self.train_metrics.to_dict() if self.train_metrics else None,
            "valid_metrics": self.valid_metrics.to_dict() if self.valid_metrics else None,
            "test_metrics": self.test_metrics.to_dict() if self.test_metrics else None,
            "max_abs_corr_with_existing": self.max_abs_corr_with_existing,
            "most_correlated_factor": self.most_correlated_factor,
            "existing_factor_corrs": dict(self.existing_factor_corrs),
            "multiple_testing_method": self.multiple_testing_method,
            "adjusted_p_value": self.adjusted_p_value,
            "required_abs_t_stat": self.required_abs_t_stat,
            "oos_backtest": self.oos_backtest.to_dict() if self.oos_backtest else None,
            "gate_checks": [c.to_dict() for c in self.gate_checks],
            "passed": self.passed,
            "status": self.status,
            "rejection_reasons": list(self.rejection_reasons),
            "summary": self.summary,
            "evaluated_at": _ensure_tz(self.evaluated_at).isoformat(),
            "draft_path": self.draft_path,
            "error_message": self.error_message,
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorEvaluationResult:
        """从字典还原 FactorEvaluationResult。"""
        return cls(
            experiment_id=str(data["experiment_id"]),
            factor_id=str(data["factor_id"]),
            name=str(data["name"]),
            hypothesis=str(data["hypothesis"]),
            formula_desc=str(data["formula_desc"]),
            forward_horizon=int(data["forward_horizon"]),
            embargo_days=int(data["embargo_days"]),
            n_trials=int(data["n_trials"]),
            direction=int(data["direction"]),
            split=TemporalSplit.from_dict(data["split"]),
            train_metrics=(
                SplitMetrics.from_dict(data["train_metrics"]) if data.get("train_metrics") else None
            ),
            valid_metrics=(
                SplitMetrics.from_dict(data["valid_metrics"]) if data.get("valid_metrics") else None
            ),
            test_metrics=(
                SplitMetrics.from_dict(data["test_metrics"]) if data.get("test_metrics") else None
            ),
            max_abs_corr_with_existing=_opt_float(data.get("max_abs_corr_with_existing")),
            most_correlated_factor=data.get("most_correlated_factor"),
            existing_factor_corrs={
                str(k): float(v) for k, v in (data.get("existing_factor_corrs") or {}).items()
            },
            multiple_testing_method=str(data.get("multiple_testing_method", "bonferroni")),
            adjusted_p_value=_opt_float(data.get("adjusted_p_value")),
            required_abs_t_stat=float(data.get("required_abs_t_stat", 2.0)),
            oos_backtest=(
                OosBacktestSummary.from_dict(data["oos_backtest"])
                if data.get("oos_backtest")
                else None
            ),
            gate_checks=[GateCheck.from_dict(c) for c in (data.get("gate_checks") or ())],
            passed=bool(data["passed"]),
            status=str(data["status"]),
            rejection_reasons=[str(r) for r in (data.get("rejection_reasons") or ())],
            summary=str(data.get("summary", "")),
            evaluated_at=datetime.fromisoformat(str(data["evaluated_at"])),
            draft_path=data.get("draft_path"),
            error_message=data.get("error_message"),
            disclaimer=str(data.get("disclaimer") or RESEARCH_DISCLAIMER),
            forward_entry_mode=str(data.get("forward_entry_mode") or "close"),
        )


@dataclass
class MiningRunResult:
    """一次隔离式自动因子挖掘闭环的汇总结果。"""

    run_id: str
    started_at: datetime
    finished_at: datetime
    elapsed_sec: float
    split: TemporalSplit
    gate_config: GateConfig
    total_trials: int
    passed_count: int
    rejected_count: int
    error_count: int
    experiments: list[FactorEvaluationResult]
    passed_factor_ids: list[str]
    draft_files: list[str]
    coverage_warnings: list[str] = field(default_factory=list)
    disclaimer: str = RESEARCH_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """序列化为可落盘字典。"""
        return {
            "run_id": self.run_id,
            "started_at": _ensure_tz(self.started_at).isoformat(),
            "finished_at": _ensure_tz(self.finished_at).isoformat(),
            "elapsed_sec": self.elapsed_sec,
            "split": self.split.to_dict(),
            "gate_config": self.gate_config.to_dict(),
            "total_trials": self.total_trials,
            "passed_count": self.passed_count,
            "rejected_count": self.rejected_count,
            "error_count": self.error_count,
            "passed_factor_ids": list(self.passed_factor_ids),
            "draft_files": list(self.draft_files),
            "coverage_warnings": list(self.coverage_warnings),
            "experiments": [exp.to_dict() for exp in self.experiments],
            "disclaimer": self.disclaimer,
        }


@dataclass(frozen=True)
class BacktestCompetitor:
    """离线回测同场赛马参赛配置（统一基于同一 HistoryPanel、日期窗与费率运行）。"""

    competitor_id: str
    label: str
    mode: str = "panel"  # panel | strategy_reuse | factor_top_k
    strategy_id: str | None = None
    strategy_kind: str = "code_strategy"  # code_strategy | ai_strategy | factor_portfolio
    signal_params: dict[str, Any] | None = None
    signal_builder: Callable[[Any, list[str], dict[str, Any]], Any] | None = field(
        default=None, repr=False, compare=False
    )
    signals_df: Any | None = field(default=None, repr=False, compare=False)
    factor_col: str | None = None
    factor_direction: int = 1
    top_k: int = 10
    rebalance_every_n_days: int = 5
    param_overrides: dict[str, Any] | None = None
    rules: Any | None = None


@dataclass(frozen=True)
class IcDecayPoint:
    """单个前向持仓期 H 的 IC 衰减剖面评估点。"""

    horizon: int
    entry_mode: str
    evaluated_days: int
    paired_rows: int
    dropped_fwd_return_rows: int
    coverage_ratio: float
    rank_ic_mean: float | None
    rank_ic_std: float | None
    icir: float | None
    rank_ic_t_stat: float | None
    rank_ic_t_stat_iid: float | None
    newey_west_lag: int
    rank_ic_p_value: float | None
    rank_ic_win_rate: float | None
    rank_ic_positive_rate: float | None
    long_short_spread_pct: float | None
    directional_spread_pct: float | None
    monotonicity: float | None
    directional_monotonicity: float | None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "horizon": self.horizon,
            "entry_mode": self.entry_mode,
            "evaluated_days": self.evaluated_days,
            "paired_rows": self.paired_rows,
            "dropped_fwd_return_rows": self.dropped_fwd_return_rows,
            "coverage_ratio": self.coverage_ratio,
            "rank_ic_mean": self.rank_ic_mean,
            "rank_ic_std": self.rank_ic_std,
            "icir": self.icir,
            "rank_ic_t_stat": self.rank_ic_t_stat,
            "rank_ic_t_stat_iid": self.rank_ic_t_stat_iid,
            "newey_west_lag": self.newey_west_lag,
            "rank_ic_p_value": self.rank_ic_p_value,
            "rank_ic_win_rate": self.rank_ic_win_rate,
            "rank_ic_positive_rate": self.rank_ic_positive_rate,
            "long_short_spread_pct": self.long_short_spread_pct,
            "directional_spread_pct": self.directional_spread_pct,
            "monotonicity": self.monotonicity,
            "directional_monotonicity": self.directional_monotonicity,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IcDecayPoint:
        """从字典还原 IcDecayPoint。"""
        return cls(
            horizon=int(data["horizon"]),
            entry_mode=str(data.get("entry_mode", "next_open")),
            evaluated_days=int(data["evaluated_days"]),
            paired_rows=int(data["paired_rows"]),
            dropped_fwd_return_rows=int(data.get("dropped_fwd_return_rows", 0)),
            coverage_ratio=float(data["coverage_ratio"]),
            rank_ic_mean=_opt_float(data.get("rank_ic_mean")),
            rank_ic_std=_opt_float(data.get("rank_ic_std")),
            icir=_opt_float(data.get("icir")),
            rank_ic_t_stat=_opt_float(data.get("rank_ic_t_stat")),
            rank_ic_t_stat_iid=_opt_float(data.get("rank_ic_t_stat_iid")),
            newey_west_lag=int(data.get("newey_west_lag", 0)),
            rank_ic_p_value=_opt_float(data.get("rank_ic_p_value")),
            rank_ic_win_rate=_opt_float(data.get("rank_ic_win_rate")),
            rank_ic_positive_rate=_opt_float(data.get("rank_ic_positive_rate")),
            long_short_spread_pct=_opt_float(data.get("long_short_spread_pct")),
            directional_spread_pct=_opt_float(data.get("directional_spread_pct")),
            monotonicity=_opt_float(data.get("monotonicity")),
            directional_monotonicity=_opt_float(data.get("directional_monotonicity")),
        )


@dataclass(frozen=True)
class IcDecayResult:
    """单因子多持有期 IC 衰减剖面结果。"""

    factor_col: str
    split_name: str
    start_date: str
    end_date: str
    entry_mode: str
    direction: int
    horizons: tuple[int, ...]
    points: tuple[IcDecayPoint, ...]
    peak_horizon: int | None
    half_life_horizon: int | None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "factor_col": self.factor_col,
            "split_name": self.split_name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "entry_mode": self.entry_mode,
            "direction": self.direction,
            "horizons": list(self.horizons),
            "points": [p.to_dict() for p in self.points],
            "peak_horizon": self.peak_horizon,
            "half_life_horizon": self.half_life_horizon,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IcDecayResult:
        """从字典还原 IcDecayResult。"""
        return cls(
            factor_col=str(data["factor_col"]),
            split_name=str(data["split_name"]),
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            entry_mode=str(data.get("entry_mode", "next_open")),
            direction=int(data["direction"]),
            horizons=tuple(int(h) for h in (data.get("horizons") or ())),
            points=tuple(IcDecayPoint.from_dict(p) for p in (data.get("points") or ())),
            peak_horizon=(
                int(data["peak_horizon"]) if data.get("peak_horizon") is not None else None
            ),
            half_life_horizon=(
                int(data["half_life_horizon"])
                if data.get("half_life_horizon") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class CompositeFactorResult:
    """可解释等权多因子合成评估结果（严禁黑盒拟合小数权重，方向仅由 Train 确定）。"""

    composite_col: str
    factor_cols: tuple[str, ...]
    directions: dict[str, int]
    combine_method: str
    forward_entry_mode: str
    preprocessing: dict[str, Any]
    split: TemporalSplit
    single_factor_metrics: dict[str, dict[str, SplitMetrics]]
    single_factor_oos_backtests: dict[str, OosBacktestSummary]
    pairwise_in_sample_corr: dict[str, dict[str, float | None]]
    composite_train_metrics: SplitMetrics
    composite_valid_metrics: SplitMetrics
    composite_test_metrics: SplitMetrics
    composite_oos_backtest: OosBacktestSummary | None
    best_single_factor_by_oos_ic: str | None
    best_single_oos_rank_ic: float | None
    best_single_oos_icir: float | None
    best_single_oos_return_pct: float | None
    incremental_oos_rank_ic: float | None
    incremental_oos_icir: float | None
    incremental_oos_return_pct: float | None
    orthogonalize_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    coverage_warnings: tuple[str, ...] = ()
    disclaimer: str = RESEARCH_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "composite_col": self.composite_col,
            "factor_cols": list(self.factor_cols),
            "directions": dict(self.directions),
            "combine_method": self.combine_method,
            "forward_entry_mode": self.forward_entry_mode,
            "preprocessing": dict(self.preprocessing),
            "split": self.split.to_dict(),
            "single_factor_metrics": {
                col: {sp_name: sm.to_dict() for sp_name, sm in splits_map.items()}
                for col, splits_map in self.single_factor_metrics.items()
            },
            "single_factor_oos_backtests": {
                col: bt.to_dict() for col, bt in self.single_factor_oos_backtests.items()
            },
            "pairwise_in_sample_corr": {
                col: dict(row) for col, row in self.pairwise_in_sample_corr.items()
            },
            "composite_train_metrics": self.composite_train_metrics.to_dict(),
            "composite_valid_metrics": self.composite_valid_metrics.to_dict(),
            "composite_test_metrics": self.composite_test_metrics.to_dict(),
            "composite_oos_backtest": (
                self.composite_oos_backtest.to_dict()
                if self.composite_oos_backtest is not None
                else None
            ),
            "best_single_factor_by_oos_ic": self.best_single_factor_by_oos_ic,
            "best_single_oos_rank_ic": self.best_single_oos_rank_ic,
            "best_single_oos_icir": self.best_single_oos_icir,
            "best_single_oos_return_pct": self.best_single_oos_return_pct,
            "incremental_oos_rank_ic": self.incremental_oos_rank_ic,
            "incremental_oos_icir": self.incremental_oos_icir,
            "incremental_oos_return_pct": self.incremental_oos_return_pct,
            "orthogonalize_summary": {
                col: dict(v) for col, v in self.orthogonalize_summary.items()
            },
            "coverage_warnings": list(self.coverage_warnings),
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompositeFactorResult:
        """从字典还原 CompositeFactorResult。"""
        return cls(
            composite_col=str(data["composite_col"]),
            factor_cols=tuple(str(c) for c in (data.get("factor_cols") or ())),
            directions={str(k): int(v) for k, v in (data.get("directions") or {}).items()},
            combine_method=str(data["combine_method"]),
            forward_entry_mode=str(data.get("forward_entry_mode", "next_open")),
            preprocessing=dict(data.get("preprocessing") or {}),
            split=TemporalSplit.from_dict(data["split"]),
            single_factor_metrics={
                str(col): {
                    str(sp_name): SplitMetrics.from_dict(sm_dict)
                    for sp_name, sm_dict in splits_map.items()
                }
                for col, splits_map in (data.get("single_factor_metrics") or {}).items()
            },
            single_factor_oos_backtests={
                str(col): OosBacktestSummary.from_dict(bt_dict)
                for col, bt_dict in (data.get("single_factor_oos_backtests") or {}).items()
            },
            pairwise_in_sample_corr={
                str(col): {str(k): _opt_float(v) for k, v in row.items()}
                for col, row in (data.get("pairwise_in_sample_corr") or {}).items()
            },
            composite_train_metrics=SplitMetrics.from_dict(data["composite_train_metrics"]),
            composite_valid_metrics=SplitMetrics.from_dict(data["composite_valid_metrics"]),
            composite_test_metrics=SplitMetrics.from_dict(data["composite_test_metrics"]),
            composite_oos_backtest=(
                OosBacktestSummary.from_dict(data["composite_oos_backtest"])
                if data.get("composite_oos_backtest")
                else None
            ),
            best_single_factor_by_oos_ic=data.get("best_single_factor_by_oos_ic"),
            best_single_oos_rank_ic=_opt_float(data.get("best_single_oos_rank_ic")),
            best_single_oos_icir=_opt_float(data.get("best_single_oos_icir")),
            best_single_oos_return_pct=_opt_float(data.get("best_single_oos_return_pct")),
            incremental_oos_rank_ic=_opt_float(data.get("incremental_oos_rank_ic")),
            incremental_oos_icir=_opt_float(data.get("incremental_oos_icir")),
            incremental_oos_return_pct=_opt_float(data.get("incremental_oos_return_pct")),
            orthogonalize_summary={
                str(col): {str(k): float(v) for k, v in row.items()}
                for col, row in (data.get("orthogonalize_summary") or {}).items()
            },
            coverage_warnings=tuple(str(w) for w in (data.get("coverage_warnings") or ())),
            disclaimer=str(data.get("disclaimer") or RESEARCH_DISCLAIMER),
        )


@dataclass(frozen=True)
class RandomBaselineMetricSummary:
    """单项指标在随机选股经验分布中的分位统计及目标策略检验结果。"""

    metric: str
    higher_is_better: bool
    valid_trials: int
    mean: float | None
    median: float | None
    std: float | None
    p5: float | None
    p25: float | None
    p75: float | None
    p95: float | None
    target_value: float | None = None
    target_percentile_rank: float | None = None
    empirical_p_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "metric": self.metric,
            "higher_is_better": self.higher_is_better,
            "valid_trials": self.valid_trials,
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "p5": self.p5,
            "p25": self.p25,
            "p75": self.p75,
            "p95": self.p95,
            "target_value": self.target_value,
            "target_percentile_rank": self.target_percentile_rank,
            "empirical_p_value": self.empirical_p_value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RandomBaselineMetricSummary:
        """从字典还原 RandomBaselineMetricSummary。"""
        return cls(
            metric=str(data["metric"]),
            higher_is_better=bool(data.get("higher_is_better", True)),
            valid_trials=int(data["valid_trials"]),
            mean=_opt_float(data.get("mean")),
            median=_opt_float(data.get("median")),
            std=_opt_float(data.get("std")),
            p5=_opt_float(data.get("p5")),
            p25=_opt_float(data.get("p25")),
            p75=_opt_float(data.get("p75")),
            p95=_opt_float(data.get("p95")),
            target_value=_opt_float(data.get("target_value")),
            target_percentile_rank=_opt_float(data.get("target_percentile_rank")),
            empirical_p_value=_opt_float(data.get("empirical_p_value")),
        )


@dataclass(frozen=True)
class RandomBaselineResult:
    """固定择时与风控下的随机选股对照分布及目标策略显著性检验结果。"""

    start_date: str
    end_date: str
    trading_days_count: int
    rebalance_dates_count: int
    top_k: int
    rebalance_every_n_days: int
    n_trials: int
    seed: int
    execution_price_mode: str
    backend: str
    exclude_st: bool
    metrics: dict[str, RandomBaselineMetricSummary]
    trial_total_returns_pct: tuple[float, ...]
    trial_annualized_returns_pct: tuple[float, ...]
    trial_sharpe_ratios: tuple[float | None, ...]
    trial_max_drawdowns_pct: tuple[float, ...]
    avg_eligible_pool_size: float
    empty_rebalance_days: int
    coverage_warnings: tuple[str, ...] = ()
    disclaimer: str = RESEARCH_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "trading_days_count": self.trading_days_count,
            "rebalance_dates_count": self.rebalance_dates_count,
            "top_k": self.top_k,
            "rebalance_every_n_days": self.rebalance_every_n_days,
            "n_trials": self.n_trials,
            "seed": self.seed,
            "execution_price_mode": self.execution_price_mode,
            "backend": self.backend,
            "exclude_st": self.exclude_st,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "trial_total_returns_pct": list(self.trial_total_returns_pct),
            "trial_annualized_returns_pct": list(self.trial_annualized_returns_pct),
            "trial_sharpe_ratios": list(self.trial_sharpe_ratios),
            "trial_max_drawdowns_pct": list(self.trial_max_drawdowns_pct),
            "avg_eligible_pool_size": self.avg_eligible_pool_size,
            "empty_rebalance_days": self.empty_rebalance_days,
            "coverage_warnings": list(self.coverage_warnings),
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RandomBaselineResult:
        """从字典还原 RandomBaselineResult。"""
        return cls(
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            trading_days_count=int(data["trading_days_count"]),
            rebalance_dates_count=int(data["rebalance_dates_count"]),
            top_k=int(data["top_k"]),
            rebalance_every_n_days=int(data["rebalance_every_n_days"]),
            n_trials=int(data["n_trials"]),
            seed=int(data["seed"]),
            execution_price_mode=str(data.get("execution_price_mode", "open")),
            backend=str(data.get("backend", "python")),
            exclude_st=bool(data.get("exclude_st", True)),
            metrics={
                str(k): RandomBaselineMetricSummary.from_dict(v)
                for k, v in (data.get("metrics") or {}).items()
            },
            trial_total_returns_pct=tuple(
                float(x) for x in (data.get("trial_total_returns_pct") or ())
            ),
            trial_annualized_returns_pct=tuple(
                float(x) for x in (data.get("trial_annualized_returns_pct") or ())
            ),
            trial_sharpe_ratios=tuple(
                _opt_float(x) for x in (data.get("trial_sharpe_ratios") or ())
            ),
            trial_max_drawdowns_pct=tuple(
                float(x) for x in (data.get("trial_max_drawdowns_pct") or ())
            ),
            avg_eligible_pool_size=float(data.get("avg_eligible_pool_size", 0.0)),
            empty_rebalance_days=int(data.get("empty_rebalance_days", 0)),
            coverage_warnings=tuple(str(w) for w in (data.get("coverage_warnings") or ())),
            disclaimer=str(data.get("disclaimer") or RESEARCH_DISCLAIMER),
        )
