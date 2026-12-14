"""原生多因子合成研究、三级消融/调仓频率横评与样本内盲选冻结流水线。

隔离与口径约束：
- 模块顶层严格零 `polars` / `pandas` 导入，所有 `import polars as pl` 均置于函数体内惰性加载；
- 复用 `research/factor_lab.py` 的标准 PIT 初池构建、因子列解析、3×MAD + 申万一级行业 + ln(总市值) OLS 预处理、
  Top-N/Buffer 扣费回测与 `compute_ic_decay`，以及 `research/diagnostics.py` 的固定风控随机选股对照基线；
- 缺失值、NaN 与 ±Inf 全程保持 `null`，严禁静默填零；
- 消融方案与调仓频率的“冻结主方案选择”严格仅使用样本内（Train + Valid）指标按确定性规则盲选，严禁偷看 Test(OOS)；
- 全部研究档案严格隔离落盘于 `<private>/data/research/multifactor_studies/` 与 `experiments.sqlite` `multifactor_studies` 表。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import gc
import math
import re
import time as time_mod
from typing import Any, Callable, Mapping, Sequence

from backtest.data_feed import HistoryPanel
from core.config import DEFAULT_ACCOUNT_INITIAL_CASH_CENTS, Settings
from core.market import now_shanghai
from factors.registry import FactorRegistry, discover_factors
from research.diagnostics import compute_ic_decay, run_random_selection_baseline
from research.evaluator import (
    bonferroni_adjust,
    compute_existing_factor_correlations,
    compute_split_forward_returns,
    compute_split_metrics,
    student_t_critical,
)
from research.factor_lab import (
    BufferedBacktestSpec,
    BufferedBacktestSummary,
    FactorStudyCancelledError,
    PreprocessSpec,
    QuantileGroupResult,
    UniverseSpec,
    _compute_long_short_attribution,
    _compute_quantile_daily_nav,
    _compute_quantile_groups,
    _compute_signal_turnover,
    _compute_yearly_and_daily_ic,
    _infer_attach_datasets_for_factor,
    build_standard_universe,
    preprocess_factor_columns,
    resolve_factor_column,
    run_buffered_factor_backtest,
)
from research.models import (
    IcDecayResult,
    ResearchError,
    SplitWindow,
    TemporalSplit,
)
from research.splits import build_temporal_split, validate_temporal_split
from research.store import (
    count_total_trials,
    save_multifactor_study_record,
)

VALID_COMPONENT_ROLES: tuple[str, ...] = ("score", "filter_drop", "penalty")
VALID_SCORING_METHODS: tuple[str, ...] = ("rank", "zscore")

MULTIFACTOR_VERDICT_LABELS: dict[str, str] = {
    "pass": "合格候选（可进入人工复核与前向模拟验收）",
    "watch": "观察待定（方向与统计成立但存在摩擦/集中度或局部短板）",
    "reject": "淘汰（未达样本外显著或实战门槛）",
}

DEFAULT_STRESS_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2024年初微盘流动性踩踏", "2024-01-01", "2024-02-29"),
)

_SAFE_SCHEME_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _is_finite(val: Any) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _opt_float(val: Any) -> float | None:
    return float(val) if _is_finite(val) else None


@dataclass(frozen=True)
class FactorComponentSpec:
    """多因子配方中的单个因子组分规格（支持打分、前端硬踢排雷、单边扣分与头部封顶）。"""

    factor_id: str
    direction: int = 1
    weight: float = 1.0
    role: str = "score"
    cap_quantile: float | None = None
    tail_quantile: float | None = None
    penalty_points: float = 10.0
    preprocess: bool | None = None
    drop_on_missing: bool = False

    def __post_init__(self) -> None:
        fid = str(self.factor_id or "").strip()
        if not fid:
            raise ResearchError("组分 factor_id 不能为空")
        object.__setattr__(self, "factor_id", fid)

        if isinstance(self.direction, bool) or int(self.direction) not in (-1, 1):
            raise ResearchError(f"组分 {fid} 的 direction 必须为 -1 或 +1: {self.direction!r}")
        object.__setattr__(self, "direction", int(self.direction))

        role_s = str(self.role or "").strip().lower()
        if role_s not in VALID_COMPONENT_ROLES:
            raise ResearchError(
                f"组分 {fid} 的 role 必须为 {VALID_COMPONENT_ROLES} 之一: {self.role!r}"
            )
        object.__setattr__(self, "role", role_s)

        if not _is_finite(self.weight):
            raise ResearchError(f"组分 {fid} 的 weight 必须为有限数值: {self.weight!r}")
        w = float(self.weight)
        if role_s == "score" and w <= 0.0:
            raise ResearchError(f"打分组分 {fid} 的 weight 必须 > 0: {self.weight!r}")
        if role_s != "score" and w < 0.0:
            raise ResearchError(f"组分 {fid} 的 weight 不能为负: {self.weight!r}")
        object.__setattr__(self, "weight", w)

        if self.cap_quantile is not None:
            if not _is_finite(self.cap_quantile):
                raise ResearchError(f"组分 {fid} 的 cap_quantile 必须为有限数: {self.cap_quantile!r}")
            cq = float(self.cap_quantile)
            if not (0.0 < cq < 100.0):
                raise ResearchError(f"组分 {fid} 的 cap_quantile 必须在 (0, 100) 内: {cq!r}")
            object.__setattr__(self, "cap_quantile", cq)

        eff_tail = self.tail_quantile
        if role_s in ("filter_drop", "penalty") and eff_tail is None:
            eff_tail = 90.0
        if eff_tail is not None:
            if not _is_finite(eff_tail):
                raise ResearchError(f"组分 {fid} 的 tail_quantile 必须为有限数: {eff_tail!r}")
            tq = float(eff_tail)
            if not (0.0 < tq < 100.0):
                raise ResearchError(f"组分 {fid} 的 tail_quantile 必须在 (0, 100) 内: {tq!r}")
            object.__setattr__(self, "tail_quantile", tq)

        if not _is_finite(self.penalty_points) or float(self.penalty_points) < 0.0:
            raise ResearchError(f"组分 {fid} 的 penalty_points 必须为非负有限数: {self.penalty_points!r}")
        object.__setattr__(self, "penalty_points", float(self.penalty_points))

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "factor_id": self.factor_id,
            "direction": self.direction,
            "weight": self.weight,
            "role": self.role,
            "cap_quantile": self.cap_quantile,
            "tail_quantile": self.tail_quantile,
            "penalty_points": self.penalty_points,
            "preprocess": self.preprocess,
            "drop_on_missing": self.drop_on_missing,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FactorComponentSpec:
        """从字典还原 FactorComponentSpec。"""
        return cls(
            factor_id=str(data["factor_id"]),
            direction=int(data.get("direction", 1)),
            weight=float(data.get("weight", 1.0)),
            role=str(data.get("role", "score")),
            cap_quantile=_opt_float(data.get("cap_quantile")),
            tail_quantile=_opt_float(data.get("tail_quantile")),
            penalty_points=float(data.get("penalty_points", 10.0)),
            preprocess=(
                bool(data["preprocess"]) if data.get("preprocess") is not None else None
            ),
            drop_on_missing=bool(data.get("drop_on_missing", False)),
        )


@dataclass(frozen=True)
class MultiFactorSpec:
    """单个多因子合成方案规格（支持 Rank [0, 100] 与 Z-Score 对照）。"""

    scheme_id: str
    name: str
    components: tuple[FactorComponentSpec, ...]
    stage: str = "primary"
    scoring_method: str = "rank"
    preprocess: bool = True
    min_valid_score_factors: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        sid = str(self.scheme_id or "").strip()
        if not sid or ".." in sid or "/" in sid or "\\" in sid or not _SAFE_SCHEME_ID_RE.match(sid):
            raise ResearchError(f"非法 scheme_id: {self.scheme_id!r}")
        object.__setattr__(self, "scheme_id", sid)

        nm = str(self.name or sid).strip() or sid
        object.__setattr__(self, "name", nm)

        st = str(self.stage or "primary").strip() or "primary"
        object.__setattr__(self, "stage", st)

        sm = str(self.scoring_method or "rank").strip().lower()
        if sm not in VALID_SCORING_METHODS:
            raise ResearchError(
                f"scheme {sid} 的 scoring_method 必须为 {VALID_SCORING_METHODS} 之一: {self.scoring_method!r}"
            )
        object.__setattr__(self, "scoring_method", sm)

        comps = tuple(
            c if isinstance(c, FactorComponentSpec) else FactorComponentSpec.from_dict(c)
            for c in self.components
        )
        if not comps:
            raise ResearchError(f"scheme {sid} 至少需要 1 个因子组分")
        score_comps = [c for c in comps if c.role == "score"]
        if not score_comps:
            raise ResearchError(f"scheme {sid} 至少需要 1 个 role='score' 的打分组分")
        object.__setattr__(self, "components", comps)

        if self.min_valid_score_factors is not None:
            if (
                isinstance(self.min_valid_score_factors, bool)
                or not isinstance(self.min_valid_score_factors, int)
                or not (1 <= self.min_valid_score_factors <= len(score_comps))
            ):
                raise ResearchError(
                    f"min_valid_score_factors 必须在 [1, {len(score_comps)}] 内: {self.min_valid_score_factors!r}"
                )

    @property
    def score_components(self) -> tuple[FactorComponentSpec, ...]:
        return tuple(c for c in self.components if c.role == "score")

    @property
    def filter_components(self) -> tuple[FactorComponentSpec, ...]:
        return tuple(c for c in self.components if c.role == "filter_drop")

    @property
    def penalty_components(self) -> tuple[FactorComponentSpec, ...]:
        return tuple(c for c in self.components if c.role == "penalty")

    @property
    def factor_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c.factor_id for c in self.components))

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "scheme_id": self.scheme_id,
            "name": self.name,
            "stage": self.stage,
            "scoring_method": self.scoring_method,
            "preprocess": self.preprocess,
            "min_valid_score_factors": self.min_valid_score_factors,
            "description": self.description,
            "components": [c.to_dict() for c in self.components],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MultiFactorSpec:
        """从字典还原 MultiFactorSpec。"""
        raw_comps = data.get("components")
        if not isinstance(raw_comps, (list, tuple)) or not raw_comps:
            raise ResearchError("MultiFactorSpec.components 必须为非空数组")
        comps = tuple(
            c if isinstance(c, FactorComponentSpec) else FactorComponentSpec.from_dict(c)
            for c in raw_comps
        )
        raw_min_v = data.get("min_valid_score_factors")
        return cls(
            scheme_id=str(data["scheme_id"]),
            name=str(data.get("name") or data["scheme_id"]),
            components=comps,
            stage=str(data.get("stage") or "primary"),
            scoring_method=str(data.get("scoring_method") or "rank"),
            preprocess=bool(data.get("preprocess", True)),
            min_valid_score_factors=int(raw_min_v) if raw_min_v is not None else None,
            description=str(data.get("description") or ""),
        )


@dataclass(frozen=True)
class MultiFactorGateConfig:
    """多因子合成研究专属门禁配置（含多重检验校正与单行业占比上限检查）。"""

    min_coverage_ratio: float = 0.60
    min_oos_rank_ic: float = 0.02
    min_oos_icir: float = 0.20
    min_oos_t_stat_base: float = 2.0
    multiple_testing_alpha: float = 0.05
    min_monotonicity_5: float = 0.60
    min_yearly_consistency: float = 0.50
    min_oos_1x_excess_ann_pct: float = 0.0
    min_oos_2x_excess_ann_pct: float = 0.0
    min_oos_1x_ir: float = 0.30
    max_top1_industry_pct: float = 25.0
    max_oos_bilateral_turnover_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "min_coverage_ratio": self.min_coverage_ratio,
            "min_oos_rank_ic": self.min_oos_rank_ic,
            "min_oos_icir": self.min_oos_icir,
            "min_oos_t_stat_base": self.min_oos_t_stat_base,
            "multiple_testing_alpha": self.multiple_testing_alpha,
            "min_monotonicity_5": self.min_monotonicity_5,
            "min_yearly_consistency": self.min_yearly_consistency,
            "min_oos_1x_excess_ann_pct": self.min_oos_1x_excess_ann_pct,
            "min_oos_2x_excess_ann_pct": self.min_oos_2x_excess_ann_pct,
            "min_oos_1x_ir": self.min_oos_1x_ir,
            "max_top1_industry_pct": self.max_top1_industry_pct,
            "max_oos_bilateral_turnover_pct": self.max_oos_bilateral_turnover_pct,
        }


@dataclass(frozen=True)
class MultiFactorStudyResult:
    """多因子合成研究、消融/调仓频率横评与样本内冻结主方案完整归档对象。"""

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
    split: TemporalSplit
    universe_rows: int
    universe_trading_days: int
    has_delisted_stocks: bool
    component_diagnostics: dict[str, Any]
    coverage_by_split: dict[str, float]
    ic_decay_by_split: dict[str, IcDecayResult]
    yearly_ic_by_horizon: dict[int, list[dict[str, Any]]]
    daily_ic_series: dict[str, list[dict[str, Any]]]
    quantiles_5: dict[str, dict[int, QuantileGroupResult]]
    quantiles_10: dict[str, dict[int, QuantileGroupResult]]
    quantile_nav_series: dict[str, Any]
    long_short_attribution: dict[str, Any]
    signal_turnover: dict[str, Any]
    backtests: tuple[BufferedBacktestSummary, ...]
    ablation_results: tuple[dict[str, Any], ...]
    rebalance_freq_results: tuple[dict[str, Any], ...]
    in_sample_grid: tuple[dict[str, Any], ...]
    uncapped_industry_comparison: dict[str, Any] | None
    neighbor_backtests: tuple[dict[str, Any], ...]
    stress_windows: tuple[dict[str, Any], ...]
    random_baseline: dict[str, Any] | None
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
    created_at: datetime
    elapsed_sec: float
    factor_names: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """序列化为脱敏 JSON 字典。"""
        return {
            "study_id": self.study_id,
            "scheme_id": self.scheme_id,
            "scheme_name": self.scheme_name,
            "stage": self.stage,
            "scoring_method": self.scoring_method,
            "requested_primary_scheme_id": self.requested_primary_scheme_id,
            "frozen_primary_scheme_id": self.frozen_primary_scheme_id,
            "frozen_primary_rebalance_days": self.frozen_primary_rebalance_days,
            "is_frozen_primary": self.is_frozen_primary,
            "selection_audit": dict(self.selection_audit),
            "primary_spec": dict(self.primary_spec),
            "all_specs": [dict(s) for s in self.all_specs],
            "universe_spec": dict(self.universe_spec),
            "preprocess_spec": dict(self.preprocess_spec),
            "backtest_spec": dict(self.backtest_spec),
            "split": self.split.to_dict(),
            "universe_rows": self.universe_rows,
            "universe_trading_days": self.universe_trading_days,
            "has_delisted_stocks": self.has_delisted_stocks,
            "component_diagnostics": dict(self.component_diagnostics),
            "coverage_by_split": dict(self.coverage_by_split),
            "ic_decay_by_split": {k: v.to_dict() for k, v in self.ic_decay_by_split.items()},
            "yearly_ic_by_horizon": {str(h): list(rows) for h, rows in self.yearly_ic_by_horizon.items()},
            "daily_ic_series": {str(k): list(v) for k, v in self.daily_ic_series.items()},
            "quantiles_5": {
                sp: {str(h): q.to_dict() for h, q in hm.items()} for sp, hm in self.quantiles_5.items()
            },
            "quantiles_10": {
                sp: {str(h): q.to_dict() for h, q in hm.items()} for sp, hm in self.quantiles_10.items()
            },
            "quantile_nav_series": dict(self.quantile_nav_series),
            "long_short_attribution": dict(self.long_short_attribution),
            "signal_turnover": dict(self.signal_turnover),
            "backtests": [b.to_dict() for b in self.backtests],
            "ablation_results": [dict(r) for r in self.ablation_results],
            "rebalance_freq_results": [dict(r) for r in self.rebalance_freq_results],
            "in_sample_grid": [dict(r) for r in self.in_sample_grid],
            "uncapped_industry_comparison": (
                dict(self.uncapped_industry_comparison)
                if self.uncapped_industry_comparison is not None
                else None
            ),
            "neighbor_backtests": [dict(r) for r in self.neighbor_backtests],
            "stress_windows": [dict(r) for r in self.stress_windows],
            "random_baseline": (
                dict(self.random_baseline) if self.random_baseline is not None else None
            ),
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
            "factor_names": dict(self.factor_names),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MultiFactorStudyResult:
        """从字典还原 MultiFactorStudyResult。"""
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
            datetime.fromisoformat(str(raw_created)) if raw_created else now_shanghai()
        )
        verdict = str(data.get("verdict") or "reject")
        return cls(
            study_id=str(data["study_id"]),
            scheme_id=str(data["scheme_id"]),
            scheme_name=str(data.get("scheme_name") or data["scheme_id"]),
            stage=str(data.get("stage") or "primary"),
            scoring_method=str(data.get("scoring_method") or "rank"),
            requested_primary_scheme_id=str(
                data.get("requested_primary_scheme_id") or data["scheme_id"]
            ),
            frozen_primary_scheme_id=str(
                data.get("frozen_primary_scheme_id") or data["scheme_id"]
            ),
            frozen_primary_rebalance_days=int(data.get("frozen_primary_rebalance_days") or 1),
            is_frozen_primary=bool(data.get("is_frozen_primary", True)),
            selection_audit=dict(data.get("selection_audit") or {}),
            primary_spec=dict(data.get("primary_spec") or {}),
            all_specs=tuple(dict(s) for s in (data.get("all_specs") or ())),
            universe_spec=dict(data.get("universe_spec") or {}),
            preprocess_spec=dict(data.get("preprocess_spec") or {}),
            backtest_spec=dict(data.get("backtest_spec") or {}),
            split=TemporalSplit.from_dict(data["split"]),
            universe_rows=int(data.get("universe_rows", 0)),
            universe_trading_days=int(data.get("universe_trading_days", 0)),
            has_delisted_stocks=bool(data.get("has_delisted_stocks", False)),
            component_diagnostics=dict(data.get("component_diagnostics") or {}),
            coverage_by_split={
                str(k): float(v) for k, v in (data.get("coverage_by_split") or {}).items()
            },
            ic_decay_by_split=ic_decay,
            yearly_ic_by_horizon=yearly_ic,
            daily_ic_series={
                str(k): [dict(p) for p in v]
                for k, v in (data.get("daily_ic_series") or {}).items()
                if isinstance(v, list)
            },
            quantiles_5=q5,
            quantiles_10=q10,
            quantile_nav_series=dict(data.get("quantile_nav_series") or {}),
            long_short_attribution=dict(data.get("long_short_attribution") or {}),
            signal_turnover=dict(data.get("signal_turnover") or {}),
            backtests=tuple(
                BufferedBacktestSummary.from_dict(b) for b in (data.get("backtests") or ())
            ),
            ablation_results=tuple(dict(r) for r in (data.get("ablation_results") or ())),
            rebalance_freq_results=tuple(
                dict(r) for r in (data.get("rebalance_freq_results") or ())
            ),
            in_sample_grid=tuple(dict(r) for r in (data.get("in_sample_grid") or ())),
            uncapped_industry_comparison=(
                dict(data["uncapped_industry_comparison"])
                if isinstance(data.get("uncapped_industry_comparison"), dict)
                else None
            ),
            neighbor_backtests=tuple(dict(r) for r in (data.get("neighbor_backtests") or ())),
            stress_windows=tuple(dict(r) for r in (data.get("stress_windows") or ())),
            random_baseline=(
                dict(data["random_baseline"])
                if isinstance(data.get("random_baseline"), dict)
                else None
            ),
            n_trials=max(1, int(data.get("n_trials", 1))),
            multiple_testing_method=str(data.get("multiple_testing_method", "bonferroni")),
            adjusted_p_value=_opt_float(data.get("adjusted_p_value")),
            required_abs_t_stat=float(data.get("required_abs_t_stat", 2.0)),
            gate_checks=tuple(dict(c) for c in (data.get("gate_checks") or ())),
            verdict=verdict,
            verdict_label=str(
                data.get("verdict_label")
                or MULTIFACTOR_VERDICT_LABELS.get(verdict, "未定级")
            ),
            verdict_summary=str(data.get("verdict_summary") or ""),
            limitations=tuple(str(x) for x in (data.get("limitations") or ())),
            warnings=tuple(str(w) for w in (data.get("warnings") or ())),
            created_at=created_dt,
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
            factor_names={
                str(k): str(v) for k, v in (data.get("factor_names") or {}).items()
            },
        )

    def format_summary(self) -> str:
        """渲染中文多因子合成研究简报。"""
        lines = [
            f"=== 多因子合成研究报告: {self.scheme_name} ({self.scheme_id}) ===",
            f"- 档案号: {self.study_id} | 阶段: {self.stage} | 合成口径: "
            f"{'Rank [0,100] 截面百分位' if self.scoring_method == 'rank' else 'Z-Score 标准化'} | 耗时: {self.elapsed_sec:.2f}s",
            f"- 样本内盲选冻结主方案: {self.frozen_primary_scheme_id} @ 每 {self.frozen_primary_rebalance_days} 交易日调仓"
            f"（仅用 Train+Valid 样本内指标，未偷看 OOS）",
            f"- 样本初池: {self.universe_rows:,} 行 / {self.universe_trading_days} 个交易日 | "
            f"综合分覆盖率: Train {self.coverage_by_split.get('train', 0):.1%} | "
            f"Valid {self.coverage_by_split.get('valid', 0):.1%} | "
            f"Test {self.coverage_by_split.get('test', 0):.1%}",
        ]
        te_dec = self.ic_decay_by_split.get("test")
        if te_dec is not None:
            pts = " | ".join(
                f"H{p.horizon:02d}: IC={p.rank_ic_mean:+.4f} IR={p.icir:+.3f} t_nw={p.rank_ic_t_stat:+.2f}"
                if (p.rank_ic_mean is not None and p.icir is not None and p.rank_ic_t_stat is not None)
                else f"H{p.horizon:02d}: N/A"
                for p in te_dec.points
            )
            lines.append(f"- Test(OOS) IC 衰减: {pts}")

        if self.backtests:
            lines.append("- 冻结主方案扣费回测:")
            for bt in self.backtests:
                ex_s = f"{bt.excess_annualized_return_pct:+.2f}%" if bt.excess_annualized_return_pct is not None else "N/A"
                ir_s = f"{bt.information_ratio:+.3f}" if bt.information_ratio is not None else "N/A"
                lines.append(
                    f"  [{bt.window_name:<4s} {bt.slippage_mult:.0f}x] 年化超额={ex_s} IR={ir_s} "
                    f"双边换手={bt.bilateral_annualized_turnover_pct:.1f}% 头部行业={bt.mean_top1_industry_pct:.1f}%"
                )

        if self.ablation_results:
            lines.append(f"- 消融横评方案数: {len(self.ablation_results)} 套")
        if self.rebalance_freq_results:
            freqs_s = "/".join(str(r.get("rebalance_every_n_days")) for r in self.rebalance_freq_results)
            lines.append(f"- 调仓频率横评: {freqs_s} 日")
        lines.append(f"- 定性结论: {self.verdict_label} (n_trials={self.n_trials}) — {self.verdict_summary}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 核心截面合成算子：Rank [0,100] / Z-Score + cap_quantile + filter_drop + penalty
# ---------------------------------------------------------------------------


def build_multifactor_score_column(
    df: Any,
    spec: MultiFactorSpec,
    *,
    out_col: str = "mf_score",
    use_clean_columns: bool = True,
    clean_suffix: str = "_clean",
) -> tuple[Any, dict[str, Any]]:
    """逐日独立执行多因子合成（前端硬踢排雷 -> 截面 Rank [0,100]/Z-Score 与封顶 -> 加权 -> 单边扣分）。

    严格不变量：
    - 缺失值、NaN 与 ±Inf 全程保持 `null`，严禁静默填零；
    - `filter_drop` 在打分前前端硬踢最差尾部（`bad_rank_pct >= tail_quantile`），被踢标的综合分为 `null`；
    - `cap_quantile` 对打分组分正向头部截断，防止价值陷阱 `D10` 折返主导打分；
    - `penalty` 单边只扣不加：仅最差尾部扣除 `penalty_points`，其余正常标的记 `0.0` 分。
    """
    import polars as pl

    if df is None or df.height == 0:
        raise ResearchError("输入研究面板为空，无法计算多因子综合分")

    def _resolve_src_col(comp: FactorComponentSpec) -> str:
        eff_pre = spec.preprocess if comp.preprocess is None else bool(comp.preprocess)
        if use_clean_columns and eff_pre and clean_suffix:
            cand = f"{comp.factor_id}{clean_suffix}"
            if cand in df.columns:
                return cand
            if comp.factor_id in df.columns:
                raise ResearchError(
                    f"组分 {comp.factor_id!r} 启用了预处理但面板缺少 {cand!r} 列，请先调用 preprocess_factor_columns"
                )
        if comp.factor_id in df.columns:
            return comp.factor_id
        raise ResearchError(f"面板缺少多因子组分列: {comp.factor_id!r}")

    src_cols = [(idx, comp, _resolve_src_col(comp)) for idx, comp in enumerate(spec.components)]
    needed_cols = list(dict.fromkeys(["symbol", "trade_date", *(sc for _, _, sc in src_cols)]))
    work = df.select(needed_cols)
    total_rows = work.height

    # 1. 前端硬踢排雷（filter_drop）：在全截面有效值上定位最差尾部，缺失值默认不误杀
    drop_exprs: list[Any] = []
    filter_stats: list[dict[str, Any]] = []
    for idx, comp, sc in src_cols:
        if comp.role != "filter_drop":
            continue
        tq = float(comp.tail_quantile if comp.tail_quantile is not None else 90.0)
        val_c = f"_mf_fv_{idx}"
        bad_rk_c = f"_mf_fbrk_{idx}"
        trig_c = f"_mf_fdrop_{idx}"
        # aligned = val * direction 越大越好 -> badness = -aligned 越大越差
        bad_expr = (
            pl.when(pl.col(sc).is_not_null() & pl.col(sc).cast(pl.Float64).is_finite())
            .then(-pl.col(sc).cast(pl.Float64) * float(comp.direction))
            .otherwise(None)
            .alias(val_c)
        )
        work = work.with_columns(bad_expr)
        work = work.with_columns(
            pl.col(val_c).count().over("trade_date").alias("_tmp_cnt"),
            (pl.col(val_c).max().over("trade_date") - pl.col(val_c).min().over("trade_date")).alias("_tmp_span"),
            pl.col(val_c).rank(method="average").over("trade_date").alias("_tmp_rk"),
        ).with_columns(
            pl.when(
                pl.col(val_c).is_not_null()
                & (pl.col("_tmp_cnt") >= 2)
                & pl.col("_tmp_span").is_not_null()
                & (pl.col("_tmp_span") > 1e-12)
            )
            .then((pl.col("_tmp_rk") - 1.0) / (pl.col("_tmp_cnt").cast(pl.Float64) - 1.0) * 100.0)
            .otherwise(None)
            .alias(bad_rk_c)
        ).drop(["_tmp_cnt", "_tmp_span", "_tmp_rk"])

        if comp.drop_on_missing:
            trig_expr = (
                pl.col(bad_rk_c).is_null() | (pl.col(bad_rk_c) >= tq)
            ).alias(trig_c)
        else:
            trig_expr = (
                pl.col(bad_rk_c).is_not_null() & (pl.col(bad_rk_c) >= tq)
            ).alias(trig_c)
        work = work.with_columns(trig_expr)
        valid_n = work.filter(pl.col(val_c).is_not_null()).height
        drop_n = work.filter(pl.col(trig_c)).height
        filter_stats.append(
            {
                "factor_id": comp.factor_id,
                "source_col": sc,
                "role": comp.role,
                "direction": comp.direction,
                "tail_quantile": tq,
                "valid_coverage": round(valid_n / total_rows, 6) if total_rows else 0.0,
                "missing_rate": round(1.0 - valid_n / total_rows, 6) if total_rows else 0.0,
                "triggered_rows": drop_n,
                "triggered_rate": round(drop_n / total_rows, 6) if total_rows else 0.0,
            }
        )
        drop_exprs.append(pl.col(trig_c))

    if drop_exprs:
        combined_drop = drop_exprs[0]
        for de in drop_exprs[1:]:
            combined_drop = combined_drop | de
        work = work.with_columns(combined_drop.alias("_mf_dropped"))
    else:
        work = work.with_columns(pl.lit(False).alias("_mf_dropped"))

    total_dropped_rows = work.filter(pl.col("_mf_dropped")).height

    # 2. 打分组分（score）：仅在通过前端排雷的存活池上每日独立计算 Rank [0,100] 或 Z-Score，并支持 cap_quantile 封顶
    score_entries: list[tuple[int, FactorComponentSpec, str, str]] = []
    score_stats: list[dict[str, Any]] = []
    score_weight_total = sum(c.weight for _, c, _ in src_cols if c.role == "score")

    for idx, comp, sc in src_cols:
        if comp.role != "score":
            continue
        aln_c = f"_mf_saln_{idx}"
        sc_c = f"_mf_sval_{idx}"
        aln_expr = (
            pl.when(
                (~pl.col("_mf_dropped"))
                & pl.col(sc).is_not_null()
                & pl.col(sc).cast(pl.Float64).is_finite()
            )
            .then(pl.col(sc).cast(pl.Float64) * float(comp.direction))
            .otherwise(None)
            .alias(aln_c)
        )
        work = work.with_columns(aln_expr)

        if spec.scoring_method == "rank":
            work = work.with_columns(
                pl.col(aln_c).count().over("trade_date").alias("_tmp_cnt"),
                (pl.col(aln_c).max().over("trade_date") - pl.col(aln_c).min().over("trade_date")).alias("_tmp_span"),
                pl.col(aln_c).rank(method="average").over("trade_date").alias("_tmp_rk"),
            ).with_columns(
                pl.when(
                    pl.col(aln_c).is_not_null()
                    & (pl.col("_tmp_cnt") >= 2)
                    & pl.col("_tmp_span").is_not_null()
                    & (pl.col("_tmp_span") > 1e-12)
                )
                .then((pl.col("_tmp_rk") - 1.0) / (pl.col("_tmp_cnt").cast(pl.Float64) - 1.0) * 100.0)
                .otherwise(None)
                .alias(sc_c)
            ).drop(["_tmp_cnt", "_tmp_span", "_tmp_rk"])
            capped_rows = 0
            if comp.cap_quantile is not None:
                cq = float(comp.cap_quantile)
                capped_rows = work.filter(pl.col(sc_c).is_not_null() & (pl.col(sc_c) > cq)).height
                work = work.with_columns(
                    pl.when(pl.col(sc_c).is_not_null())
                    .then(pl.min_horizontal(pl.col(sc_c), pl.lit(cq)))
                    .otherwise(None)
                    .alias(sc_c)
                )
        else:
            # zscore 对照口径：按日横截面样本标准差 (ddof=1) 标准化，零方差置 null
            work = work.with_columns(
                pl.col(aln_c).mean().over("trade_date").alias("_tmp_m"),
                pl.col(aln_c).count().over("trade_date").cast(pl.Float64).alias("_tmp_n"),
            ).with_columns(
                (
                    ((pl.col(aln_c) - pl.col("_tmp_m")) ** 2).sum().over("trade_date")
                    / (pl.col("_tmp_n") - 1.0)
                ).alias("_tmp_v")
            ).with_columns(
                pl.when(
                    pl.col(aln_c).is_not_null()
                    & (pl.col("_tmp_n") >= 2.0)
                    & pl.col("_tmp_v").is_not_null()
                    & pl.col("_tmp_v").is_finite()
                    & (pl.col("_tmp_v") > 1e-24)
                )
                .then((pl.col(aln_c) - pl.col("_tmp_m")) / pl.col("_tmp_v").sqrt())
                .otherwise(None)
                .alias(sc_c)
            ).drop(["_tmp_m", "_tmp_n", "_tmp_v"])
            capped_rows = 0
            if comp.cap_quantile is not None:
                cq_prob = float(comp.cap_quantile) / 100.0
                work = work.with_columns(
                    pl.col(sc_c).quantile(cq_prob, interpolation="linear").over("trade_date").alias("_tmp_qcap")
                )
                capped_rows = work.filter(
                    pl.col(sc_c).is_not_null()
                    & pl.col("_tmp_qcap").is_not_null()
                    & (pl.col(sc_c) > pl.col("_tmp_qcap"))
                ).height
                work = work.with_columns(
                    pl.when(pl.col(sc_c).is_not_null() & pl.col("_tmp_qcap").is_not_null())
                    .then(pl.min_horizontal(pl.col(sc_c), pl.col("_tmp_qcap")))
                    .otherwise(pl.col(sc_c))
                    .alias(sc_c)
                ).drop("_tmp_qcap")

        valid_n = work.filter(pl.col(sc_c).is_not_null()).height
        score_entries.append((idx, comp, sc, sc_c))
        score_stats.append(
            {
                "factor_id": comp.factor_id,
                "source_col": sc,
                "role": comp.role,
                "direction": comp.direction,
                "weight": comp.weight,
                "normalized_weight": round(comp.weight / score_weight_total, 6) if score_weight_total > 0 else 0.0,
                "cap_quantile": comp.cap_quantile,
                "valid_coverage": round(valid_n / total_rows, 6) if total_rows else 0.0,
                "capped_rows": capped_rows,
                "capped_rate": round(capped_rows / valid_n, 6) if valid_n > 0 else 0.0,
            }
        )

    eff_min_valid = (
        len(score_entries)
        if spec.min_valid_score_factors is None
        else int(spec.min_valid_score_factors)
    )
    valid_cnt_expr = pl.sum_horizontal(
        [pl.when(pl.col(sc_c).is_not_null()).then(1).otherwise(0) for _, _, _, sc_c in score_entries]
    )
    weight_sum_expr = pl.sum_horizontal(
        [
            pl.when(pl.col(sc_c).is_not_null()).then(float(comp.weight)).otherwise(0.0)
            for _, comp, _, sc_c in score_entries
        ]
    )
    weighted_sum_expr = pl.sum_horizontal(
        [
            pl.when(pl.col(sc_c).is_not_null()).then(pl.col(sc_c) * float(comp.weight)).otherwise(0.0)
            for _, comp, _, sc_c in score_entries
        ]
    )
    work = work.with_columns(
        pl.when(
            (~pl.col("_mf_dropped"))
            & (valid_cnt_expr >= eff_min_valid)
            & (weight_sum_expr > 0.0)
        )
        .then(weighted_sum_expr / weight_sum_expr)
        .otherwise(None)
        .alias("_mf_base_score")
    )

    # 3. 单边扣分（penalty）：最差尾部扣除 penalty_points，其余正常标的记 0.0 分，缺数不误罚不填零
    pen_cols: list[str] = []
    penalty_stats: list[dict[str, Any]] = []
    for idx, comp, sc in src_cols:
        if comp.role != "penalty":
            continue
        tq = float(comp.tail_quantile if comp.tail_quantile is not None else 90.0)
        pts = float(comp.penalty_points)
        val_c = f"_mf_pv_{idx}"
        bad_rk_c = f"_mf_pbrk_{idx}"
        pen_c = f"_mf_pen_{idx}"
        bad_expr = (
            pl.when(
                (~pl.col("_mf_dropped"))
                & pl.col(sc).is_not_null()
                & pl.col(sc).cast(pl.Float64).is_finite()
            )
            .then(-pl.col(sc).cast(pl.Float64) * float(comp.direction))
            .otherwise(None)
            .alias(val_c)
        )
        work = work.with_columns(bad_expr)
        work = work.with_columns(
            pl.col(val_c).count().over("trade_date").alias("_tmp_cnt"),
            (pl.col(val_c).max().over("trade_date") - pl.col(val_c).min().over("trade_date")).alias("_tmp_span"),
            pl.col(val_c).rank(method="average").over("trade_date").alias("_tmp_rk"),
        ).with_columns(
            pl.when(
                pl.col(val_c).is_not_null()
                & (pl.col("_tmp_cnt") >= 2)
                & pl.col("_tmp_span").is_not_null()
                & (pl.col("_tmp_span") > 1e-12)
            )
            .then((pl.col("_tmp_rk") - 1.0) / (pl.col("_tmp_cnt").cast(pl.Float64) - 1.0) * 100.0)
            .otherwise(None)
            .alias(bad_rk_c)
        ).drop(["_tmp_cnt", "_tmp_span", "_tmp_rk"]).with_columns(
            pl.when(pl.col(bad_rk_c).is_not_null() & (pl.col(bad_rk_c) >= tq))
            .then(pts)
            .otherwise(0.0)
            .alias(pen_c)
        )
        valid_n = work.filter(pl.col(val_c).is_not_null()).height
        trig_n = work.filter(pl.col(pen_c) > 0.0).height
        pen_cols.append(pen_c)
        penalty_stats.append(
            {
                "factor_id": comp.factor_id,
                "source_col": sc,
                "role": comp.role,
                "direction": comp.direction,
                "tail_quantile": tq,
                "penalty_points": pts,
                "valid_coverage": round(valid_n / total_rows, 6) if total_rows else 0.0,
                "missing_rate": round(1.0 - valid_n / total_rows, 6) if total_rows else 0.0,
                "triggered_rows": trig_n,
                "triggered_rate": round(trig_n / total_rows, 6) if total_rows else 0.0,
            }
        )

    if pen_cols:
        total_pen_expr = pl.sum_horizontal([pl.col(pc) for pc in pen_cols])
        work = work.with_columns(
            pl.when(pl.col("_mf_base_score").is_not_null())
            .then(pl.col("_mf_base_score") - total_pen_expr)
            .otherwise(None)
            .alias(out_col)
        )
    else:
        work = work.with_columns(pl.col("_mf_base_score").alias(out_col))

    valid_final = work.filter(pl.col(out_col).is_not_null() & pl.col(out_col).is_finite()).height
    score_tbl = work.select(["symbol", "trade_date", out_col])
    base = df.drop([out_col]) if out_col in df.columns else df
    out_df = base.join(score_tbl, on=["symbol", "trade_date"], how="left")

    diag = {
        "scheme_id": spec.scheme_id,
        "scoring_method": spec.scoring_method,
        "total_rows": total_rows,
        "valid_score_rows": valid_final,
        "valid_score_coverage": round(valid_final / total_rows, 6) if total_rows else 0.0,
        "filter_dropped_rows": total_dropped_rows,
        "filter_dropped_rate": round(total_dropped_rows / total_rows, 6) if total_rows else 0.0,
        "min_valid_score_factors": eff_min_valid,
        "score_components": score_stats,
        "filter_components": filter_stats,
        "penalty_components": penalty_stats,
    }
    return out_df, diag


# ---------------------------------------------------------------------------
# 严格样本内盲选（严禁偷看 Test(OOS)）
# ---------------------------------------------------------------------------


def select_frozen_primary_in_sample(
    in_sample_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """严格仅使用样本内（Train + Valid）指标按确定性规则盲选冻结主方案与调仓频率。

    排序优先级（从高到低，完全忽略任何 `oos_*` / `test_*` 字段）：
    1. 样本内 2 倍滑点超额信息比率 `is_2x_ir`（存在且有限优先）；
    2. 样本内 2 倍滑点年化超额 `is_2x_excess_ann_pct`；
    3. 样本内 1 倍滑点超额信息比率 `is_1x_ir`；
    4. 样本内 1 倍滑点年化超额 `is_1x_excess_ann_pct`；
    5. 样本内 20 日同向 RankIC `is_rank_ic_20`（无回测模式回退依据）；
    6. 同分下优先更低样本内双边换手 `is_bilateral_turnover_pct`；
    7. 确定性顺序兜底（输入顺序与调仓间隔升序）。
    """
    if not in_sample_rows:
        raise ResearchError("样本内候选网格为空，无法执行盲选冻结")

    # 显式剥离任何样本外键，确保代码级绝不触碰 OOS
    sanitized: list[dict[str, Any]] = []
    for idx, raw in enumerate(in_sample_rows):
        row = {
            k: v
            for k, v in raw.items()
            if not str(k).lower().startswith(("oos_", "test_"))
        }
        row["_order"] = idx
        sanitized.append(row)

    def _score_key(r: Mapping[str, Any]) -> tuple[Any, ...]:
        ir2 = _opt_float(r.get("is_2x_ir"))
        ex2 = _opt_float(r.get("is_2x_excess_ann_pct"))
        ir1 = _opt_float(r.get("is_1x_ir"))
        ex1 = _opt_float(r.get("is_1x_excess_ann_pct"))
        ic20 = _opt_float(r.get("is_rank_ic_20"))
        icir20 = _opt_float(r.get("is_icir_20"))
        to_bi = _opt_float(r.get("is_bilateral_turnover_pct"))
        reb = int(r.get("rebalance_every_n_days") or 1)
        order = int(r.get("_order") or 0)
        return (
            1 if ir2 is not None else 0,
            round(ir2, 6) if ir2 is not None else -1e9,
            1 if ex2 is not None else 0,
            round(ex2, 6) if ex2 is not None else -1e9,
            1 if ir1 is not None else 0,
            round(ir1, 6) if ir1 is not None else -1e9,
            1 if ex1 is not None else 0,
            round(ex1, 6) if ex1 is not None else -1e9,
            1 if ic20 is not None else 0,
            round(ic20, 6) if ic20 is not None else -1e9,
            round(icir20, 6) if icir20 is not None else -1e9,
            -(round(to_bi, 4) if to_bi is not None else 1e9),
            -reb,
            -order,
        )

    winner = max(sanitized, key=_score_key)
    winner.pop("_order", None)
    return winner


# ---------------------------------------------------------------------------
# 压力窗口、相关性与多因子门禁定性
# ---------------------------------------------------------------------------


def _compute_stress_window_stats(
    raw_bt_results: Mapping[tuple[str, float], Any],
    panel: HistoryPanel,
    bench_code: str,
    stress_windows: Sequence[tuple[str, str, str]],
) -> tuple[dict[str, Any], ...]:
    """基于原始逐日净值序列计算指定压力窗口（如 2024.01–02 踩踏期）的 1x/2x 超额与回撤统计。"""
    import polars as pl

    if not stress_windows:
        return ()

    aux_bb = panel.aux_tables.get("board_index_bars")
    bench_map: dict[str, float] = {}
    if aux_bb is not None and aux_bb.height > 0:
        bb = aux_bb.filter(pl.col("board_code") == bench_code).sort("trade_date")
        bench_map = {
            str(td): float(c)
            for td, c in bb.select(["trade_date", "close"]).iter_rows()
            if c is not None and math.isfinite(float(c)) and float(c) > 0.0
        }

    def _pick_res(mult: float) -> Any | None:
        for wn in ("full", "oos", "is"):
            for (k_wn, k_m), res in raw_bt_results.items():
                if k_wn == wn and abs(k_m - mult) < 1e-6:
                    return res
        return None

    def _window_metrics(res: Any | None, w_start: str, w_end: str) -> dict[str, Any]:
        if res is None or not getattr(res, "nav_series", None):
            return {
                "covered": False,
                "days": 0,
                "strat_ret_pct": None,
                "bench_ret_pct": None,
                "excess_ret_pct": None,
                "max_drawdown_pct": None,
                "excess_mdd_pct": None,
            }
        nav_by_day = {pt.trading_day: pt.equity_cents for pt in res.nav_series}
        all_days = sorted(nav_by_day.keys())
        win_days = [d for d in all_days if w_start <= d <= w_end]
        if len(win_days) < 2:
            return {
                "covered": False,
                "days": len(win_days),
                "strat_ret_pct": None,
                "bench_ret_pct": None,
                "excess_ret_pct": None,
                "max_drawdown_pct": None,
                "excess_mdd_pct": None,
            }
        prev_days = [d for d in all_days if d < win_days[0]]
        if prev_days:
            prev_eq = nav_by_day[prev_days[-1]]
            prev_bc = bench_map.get(prev_days[-1])
            start_idx = 0
        else:
            prev_eq = nav_by_day[win_days[0]]
            prev_bc = bench_map.get(win_days[0])
            start_idx = 1

        s_ret = (nav_by_day[win_days[-1]] / prev_eq - 1.0) * 100.0 if prev_eq > 0 else None
        end_bc = bench_map.get(win_days[-1])
        b_ret = (
            (end_bc / prev_bc - 1.0) * 100.0
            if (end_bc is not None and prev_bc is not None and prev_bc > 0)
            else None
        )
        ex_ret = (s_ret - b_ret) if (s_ret is not None and b_ret is not None) else None

        # 策略与相对超额最大回撤
        peak_eq = prev_eq
        s_mdd = 0.0
        for d in win_days:
            eq = nav_by_day[d]
            if eq > peak_eq:
                peak_eq = eq
            if peak_eq > 0:
                dd = (1.0 - eq / peak_eq) * 100.0
                if dd > s_mdd:
                    s_mdd = dd

        ex_mdd: float | None = None
        if prev_bc is not None and prev_bc > 0:
            wealth, peak_w, m_ex_dd = 1.0, 1.0, 0.0
            p_eq, p_bc = prev_eq, prev_bc
            for idx, d in enumerate(win_days):
                bc = bench_map.get(d)
                if bc is None or bc <= 0:
                    continue
                if idx == 0 and start_idx == 1:
                    p_eq, p_bc = nav_by_day[d], bc
                    continue
                if p_eq > 0 and p_bc > 0:
                    r_ex = (nav_by_day[d] / p_eq - 1.0) - (bc / p_bc - 1.0)
                    wealth *= 1.0 + r_ex
                    if wealth > peak_w:
                        peak_w = wealth
                    dd = (1.0 - wealth / peak_w) * 100.0
                    if dd > m_ex_dd:
                        m_ex_dd = dd
                p_eq, p_bc = nav_by_day[d], bc
            ex_mdd = round(m_ex_dd, 2)

        return {
            "covered": True,
            "days": len(win_days),
            "actual_start": win_days[0],
            "actual_end": win_days[-1],
            "strat_ret_pct": round(s_ret, 2) if s_ret is not None else None,
            "bench_ret_pct": round(b_ret, 2) if b_ret is not None else None,
            "excess_ret_pct": round(ex_ret, 2) if ex_ret is not None else None,
            "max_drawdown_pct": round(s_mdd, 2),
            "excess_mdd_pct": ex_mdd,
        }

    res_1x = _pick_res(1.0)
    res_2x = _pick_res(2.0)
    out: list[dict[str, Any]] = []
    for name, ws, we in stress_windows:
        m1 = _window_metrics(res_1x, str(ws), str(we))
        m2 = _window_metrics(res_2x, str(ws), str(we))
        out.append(
            {
                "name": str(name),
                "start_date": str(ws),
                "end_date": str(we),
                "benchmark_code": bench_code,
                "covered": bool(m1["covered"] or m2["covered"]),
                "days": max(int(m1["days"]), int(m2["days"])),
                "actual_start": m1.get("actual_start") or m2.get("actual_start"),
                "actual_end": m1.get("actual_end") or m2.get("actual_end"),
                "strat_ret_1x_pct": m1["strat_ret_pct"],
                "bench_ret_pct": m1["bench_ret_pct"] if m1["bench_ret_pct"] is not None else m2["bench_ret_pct"],
                "excess_1x_pct": m1["excess_ret_pct"],
                "mdd_1x_pct": m1["max_drawdown_pct"],
                "excess_mdd_1x_pct": m1["excess_mdd_pct"],
                "strat_ret_2x_pct": m2["strat_ret_pct"],
                "excess_2x_pct": m2["excess_ret_pct"],
                "mdd_2x_pct": m2["max_drawdown_pct"],
                "excess_mdd_2x_pct": m2["excess_mdd_pct"],
            }
        )
    return tuple(out)


def _compute_component_pairwise_corr(
    u_df: Any,
    factor_cols: Sequence[str],
    split: TemporalSplit,
    *,
    min_cross_section: int = 10,
) -> dict[str, dict[str, float | None]]:
    """计算配方组分在样本内（Train + Valid）的两两横截面 Spearman 秩相关矩阵。"""
    import polars as pl

    cols = [c for c in dict.fromkeys(factor_cols) if c in u_df.columns]
    matrix: dict[str, dict[str, float | None]] = {
        c: {o: (1.0 if o == c else None) for o in cols} for c in cols
    }
    if len(cols) < 2:
        return matrix

    in_sample_days = list(split.train.trading_days) + list(split.valid.trading_days)
    base_view = u_df.select(["symbol", "trade_date", *cols]).with_columns(pl.lit(False).alias("suspended"))
    for i, col_a in enumerate(cols):
        others = cols[i + 1 :]
        if not others:
            continue
        _, _, corrs = compute_existing_factor_correlations(
            base_view,
            col_a,
            base_view,
            others,
            in_sample_dates=in_sample_days,
            min_cross_section=min_cross_section,
        )
        for col_b in others:
            val = corrs.get(col_b)
            matrix[col_a][col_b] = val
            matrix[col_b][col_a] = val
    return matrix


def _evaluate_multifactor_gates(
    *,
    dir_h: int,
    coverage_by_split: Mapping[str, float],
    ic_decay_map: Mapping[str, IcDecayResult],
    yearly_ic_map: Mapping[int, list[dict[str, Any]]],
    quantiles_5: Mapping[str, Mapping[int, QuantileGroupResult]],
    long_short_attr: Mapping[str, Any],
    backtests: Sequence[BufferedBacktestSummary],
    gate: MultiFactorGateConfig,
    n_trials: int,
    has_delisted_stocks: bool,
    warnings: Sequence[str],
    run_backtest: bool,
    ran_uncapped_compare: bool,
    ran_neighbors: bool,
    ran_random_baseline: bool,
) -> tuple[tuple[dict[str, Any], ...], str, str, str, float | None, float, tuple[str, ...]]:
    """执行多因子专属定性闸门（pass / watch / reject，含多重检验校正与单行业占比上限检查）。"""
    trials = max(1, int(n_trials))
    checks: list[dict[str, Any]] = []

    def _fmt_opt(val: Any, spec: str, *, suffix: str = "") -> str:
        if not _is_finite(val):
            return "缺失"
        return f"{format(float(val), spec)}{suffix}"

    def _fmt_p(val: Any) -> str:
        if not _is_finite(val):
            return "缺失"
        p = float(val)
        return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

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

    # 1. 三段综合分有效覆盖率
    for sp_lbl, sp_key in (("训练集", "train"), ("验证集", "valid"), ("样本外（测试集）", "test")):
        cov = float(coverage_by_split.get(sp_key, 0.0))
        ok = cov >= gate.min_coverage_ratio
        _add(
            f"coverage_{sp_key}",
            ok,
            round(cov, 4),
            gate.min_coverage_ratio,
            f"{sp_lbl}综合分有效覆盖率 {cov:.1%} {'达到' if ok else '低于'}门槛 {gate.min_coverage_ratio:.1%}",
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

    # 2. 综合分方向一致性（因各组分已对齐正向做多，要求训练集与样本外 RankIC 同为正）
    sign_ok = tr_ic is not None and te_ic is not None and tr_ic > 0.0 and te_ic > 0.0
    _add(
        "train_test_sign_match",
        sign_ok,
        f"训练集 {_fmt_opt(tr_ic, '+.4f')} / 样本外 {_fmt_opt(te_ic, '+.4f')}",
        "双正同向",
        (
            f"训练集 RankIC（{tr_ic:+.4f}）与样本外 RankIC（{te_ic:+.4f}）均保持正向做多一致"
            if sign_ok and tr_ic is not None and te_ic is not None
            else f"训练集 RankIC（{_fmt_opt(tr_ic, '+.4f')}）与样本外 RankIC（{_fmt_opt(te_ic, '+.4f')}）未保持双正同向，存在反转或方向失灵风险"
        ),
    )

    # 3. 样本外正向 RankIC 与 ICIR
    ok_ic = te_ic is not None and te_ic >= gate.min_oos_rank_ic
    _add(
        "oos_rank_ic",
        ok_ic,
        round(te_ic, 4) if te_ic is not None else None,
        gate.min_oos_rank_ic,
        (
            f"样本外 {dir_h}日 RankIC = {te_ic:+.4f} ≥ 门槛 {gate.min_oos_rank_ic:+.4f}"
            if ok_ic and te_ic is not None
            else f"样本外 {dir_h}日 RankIC = {_fmt_opt(te_ic, '+.4f')}，未达到门槛 {gate.min_oos_rank_ic:+.4f}"
        ),
    )

    ok_icir = te_icir is not None and te_icir >= gate.min_oos_icir
    _add(
        "oos_icir",
        ok_icir,
        round(te_icir, 4) if te_icir is not None else None,
        gate.min_oos_icir,
        (
            f"样本外 {dir_h}日 ICIR = {te_icir:+.3f} ≥ 门槛 {gate.min_oos_icir:+.3f}"
            if ok_icir and te_icir is not None
            else f"样本外 {dir_h}日 ICIR = {_fmt_opt(te_icir, '+.3f')}，未达到门槛 {gate.min_oos_icir:+.3f}"
        ),
    )

    # 4. Newey-West HAC + Bonferroni 多重检验（计入本次全部消融×频率尝试）
    df_t = max(1, te_days - 1)
    alpha_adj = gate.multiple_testing_alpha / trials
    t_crit = student_t_critical(alpha_adj, df_t) if te_days >= 2 else float("inf")
    req_t = round(max(gate.min_oos_t_stat_base, t_crit), 4) if math.isfinite(t_crit) else gate.min_oos_t_stat_base
    adj_p = bonferroni_adjust(te_p, trials)
    ok_mt = te_t is not None and adj_p is not None and te_t >= req_t and adj_p <= gate.multiple_testing_alpha
    _add(
        "multiple_testing_t_nw",
        ok_mt,
        round(te_t, 3) if te_t is not None else None,
        req_t,
        (
            f"Bonferroni 多重检验校正（累计试错 {trials} 次）后，样本外正向校正 t = {te_t:+.2f} ≥ {req_t:.2f}，校正 p 值 {_fmt_p(adj_p)}"
            if ok_mt and te_t is not None and adj_p is not None
            else f"Bonferroni 多重检验校正（累计试错 {trials} 次）后，样本外校正 t = {_fmt_opt(te_t, '+.2f')}、校正 p 值 {_fmt_p(adj_p)}，未满足 t ≥ {req_t:.2f}"
        ),
    )

    # 5. 分年度方向一致率
    yr_rows = yearly_ic_map.get(dir_h) or (next(iter(yearly_ic_map.values())) if yearly_ic_map else [])
    yr_cons: float | None = None
    if yr_rows:
        pos_cnt = sum(1 for r in yr_rows if float(r.get("rank_ic_mean") or 0.0) > 0.0)
        yr_cons = round(pos_cnt / len(yr_rows), 4)
    ok_yr = yr_cons is not None and yr_cons >= gate.min_yearly_consistency
    _add(
        "yearly_direction_consistency",
        ok_yr,
        yr_cons,
        gate.min_yearly_consistency,
        (
            f"全周期 {len(yr_rows)} 个自然年中，正向一致率 {yr_cons:.1%} ≥ 门槛 {gate.min_yearly_consistency:.1%}"
            if ok_yr and yr_cons is not None
            else f"分年度正向一致率 {(f'{yr_cons:.1%}' if yr_cons is not None else '缺失')}，低于门槛 {gate.min_yearly_consistency:.1%}"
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
            f"样本外五分组单调性 {mono5:+.3f} ≥ 门槛 {gate.min_monotonicity_5:.3f}"
            if ok_mono and mono5 is not None
            else f"样本外五分组单调性 {_fmt_opt(mono5, '+.3f')}，低于门槛 {gate.min_monotonicity_5:.3f}"
        ),
    )

    te_attr_q5 = (long_short_attr.get("test") or {}).get("q5") or {}
    long_ex = te_attr_q5.get("long_excess_ew_pct")
    long_share = te_attr_q5.get("long_contribution_share")
    ok_long = long_ex is not None and float(long_ex) > 0.0
    _add(
        "oos_long_alpha_vs_ew",
        ok_long,
        round(float(long_ex), 4) if _is_finite(long_ex) else None,
        "> +0.000%",
        (
            f"样本外做多顶组（Q5）相对初池等权期均超额 {float(long_ex):+.3f}%（多头贡献占比 {float(long_share or 0)*100:.0f}%）"
            if ok_long and _is_finite(long_ex)
            else f"样本外做多顶组相对初池等权期均超额 {_fmt_opt(long_ex, '+.3f', suffix='%')} ≤ 0%，多头端未形成有效正超额"
        ),
    )

    # 7. 样本外 1x/2x 扣费回测、单行业占比上限与可选换手上限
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
        # 单行业占比上限检查
        top1_ind = oos_1x.mean_top1_industry_pct
        ok_ind = top1_ind <= gate.max_top1_industry_pct
        _add(
            "top1_industry_pct_cap",
            ok_ind,
            round(float(top1_ind), 2),
            gate.max_top1_industry_pct,
            (
                f"样本外日均第一大申万行业占比 {top1_ind:.1f}% ≤ 上限 {gate.max_top1_industry_pct:.1f}%（最高 {oos_1x.max_industry_count} 只）"
                if ok_ind
                else f"样本外日均第一大申万行业占比 {top1_ind:.1f}% > 上限 {gate.max_top1_industry_pct:.1f}%（存在单一行业过度押注风险）"
            ),
        )
        if gate.max_oos_bilateral_turnover_pct is not None:
            bi_to = oos_1x.bilateral_annualized_turnover_pct
            ok_to = bi_to <= gate.max_oos_bilateral_turnover_pct
            _add(
                "oos_bilateral_turnover_cap",
                ok_to,
                round(float(bi_to), 2),
                gate.max_oos_bilateral_turnover_pct,
                f"样本外双边年化换手 {bi_to:.1f}% {'≤' if ok_to else '>'} 上限 {gate.max_oos_bilateral_turnover_pct:.1f}%",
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

    # 三档定性归类：pass / watch / reject
    req_checks = [c for c in checks if c["required"]]
    req_passed = sum(1 for c in req_checks if c["passed"])
    all_passed = all(c["passed"] for c in req_checks) and (oos_1x is not None or not run_backtest)
    stat_ok = sign_ok and ok_ic and (te_t is not None and te_t >= gate.min_oos_t_stat_base)

    if all_passed and run_backtest:
        verdict = "pass"
    elif stat_ok and ok_long:
        verdict = "watch"
    else:
        verdict = "reject"

    verdict_label = MULTIFACTOR_VERDICT_LABELS[verdict]
    failed_reasons = [c["reason"] for c in req_checks if not c["passed"]]
    if verdict == "pass":
        ex1_s = _fmt_opt(oos_1x.excess_annualized_return_pct if oos_1x else None, "+.2f", suffix="%")
        ir1_s = _fmt_opt(oos_1x.information_ratio if oos_1x else None, "+.3f")
        ex2_s = _fmt_opt(oos_2x.excess_annualized_return_pct if oos_2x else None, "+.2f", suffix="%")
        ir2_s = _fmt_opt(oos_2x.information_ratio if oos_2x else None, "+.3f")
        verdict_summary = (
            f"核心必过项 {req_passed}/{len(req_checks)} 通过："
            f"样本外 {dir_h}日 RankIC = {_fmt_opt(te_ic, '+.4f')}、校正 t = {_fmt_opt(te_t, '+.2f')}"
            f"（累计试错 {trials} 次，要求 t ≥ {req_t:.2f}），"
            f"样本外 1 倍滑点年化超额 {ex1_s}（IR {ir1_s}）、2 倍滑点年化超额 {ex2_s}（IR {ir2_s}），"
            f"行业集中度受控，可作为合格候选进入人工审阅与前向模拟验收。"
        )
    elif verdict == "watch":
        if failed_reasons:
            verdict_summary = (
                f"样本外方向与多头统计成立（{dir_h}日 RankIC = {_fmt_opt(te_ic, '+.4f')}、校正 t = {_fmt_opt(te_t, '+.2f')}），"
                f"核心必过项 {req_passed}/{len(req_checks)} 通过，存在 {len(failed_reasons)} 项待复核短板："
                + "；".join(failed_reasons[:3])
            )
        else:
            verdict_summary = (
                f"样本外方向与多头统计成立（{dir_h}日 RankIC = {_fmt_opt(te_ic, '+.4f')}、校正 t = {_fmt_opt(te_t, '+.2f')}），"
                f"但未运行扣费组合回测验证交易摩擦与行业集中度，暂定观察待定。"
            )
    else:
        verdict_summary = (
            f"核心必过项 {req_passed}/{len(req_checks)} 通过，未达多因子候选门槛（{len(failed_reasons)} 项未通过）："
            + ("；".join(failed_reasons[:3]) if failed_reasons else "缺少有效样本外统计或扣费回测证据。")
        )

    limitations: list[str] = [
        "离线回测采用固定双边滑点与公开历史日线撮合，未模拟大资金市场冲击成本、盘口深度与集合竞价流动性约束。",
        "研究结果严格隔离落盘于研究目录，绝不自动写入现役公开/私人因子库、策略库、运行归档或前向模拟账本，须人工审阅后手动封箱并由未来前向模拟验证。",
    ]
    if not has_delisted_stocks:
        limitations.append("本次历史面板未检测到已退市标的，历史样本可能存在一定幸存者偏差。")
    if not run_backtest:
        limitations.append("本次未开启扣费组合回测，尚未验证交易摩擦、涨跌停拒单、T+1 与单行业上限约束。")
    if not ran_uncapped_compare:
        limitations.append("本次未附跑无行业上限（max_per_industry=0）对照，无法直接量化行业集中度水分。")
    if not ran_neighbors:
        limitations.append("本次未附跑多档持仓只数邻域对照（如 Top 20/30/50），终审封箱前建议补查持仓容量高原。")
    if not ran_random_baseline:
        limitations.append("本次未运行同初池固定风控随机选股对照基线，终审封箱前建议验证选股核相对随机分布的净超额与经验 p 值。")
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


# ---------------------------------------------------------------------------
# 核心多因子合成与消融研究流水线
# ---------------------------------------------------------------------------


def _pick_summary(
    summaries: Sequence[BufferedBacktestSummary],
    window_name: str,
    slippage_mult: float,
) -> BufferedBacktestSummary | None:
    for b in summaries:
        if b.window_name == window_name and abs(b.slippage_mult - slippage_mult) < 1e-6:
            return b
    return None


def _summarize_bt_pair(
    summaries: Sequence[BufferedBacktestSummary],
    window_name: str,
) -> dict[str, Any]:
    b1 = _pick_summary(summaries, window_name, 1.0)
    b2 = _pick_summary(summaries, window_name, 2.0)
    b1_tot = _opt_float(b1.total_return_pct) if b1 else None
    b2_tot = _opt_float(b2.total_return_pct) if b2 else None
    return {
        f"{window_name}_1x_total_ret_pct": b1_tot,
        f"{window_name}_1x_end_nav_mult": round(1.0 + b1_tot / 100.0, 4) if b1_tot is not None else None,
        f"{window_name}_1x_ann_ret_pct": b1.annualized_return_pct if b1 else None,
        f"{window_name}_1x_excess_ann_pct": b1.excess_annualized_return_pct if b1 else None,
        f"{window_name}_1x_ir": b1.information_ratio if b1 else None,
        f"{window_name}_1x_sharpe_ratio": b1.sharpe_ratio if b1 else None,
        f"{window_name}_1x_calmar_ratio": b1.calmar_ratio if b1 else None,
        f"{window_name}_1x_sortino_ratio": b1.sortino_ratio if b1 else None,
        f"{window_name}_1x_annualized_volatility_pct": b1.annualized_volatility_pct if b1 else None,
        f"{window_name}_1x_mdd_pct": b1.max_drawdown_pct if b1 else None,
        f"{window_name}_1x_excess_mdd_pct": b1.excess_max_drawdown_pct if b1 else None,
        f"{window_name}_1x_excess_calmar_ratio": b1.excess_calmar_ratio if b1 else None,
        f"{window_name}_1x_max_underwater_days": b1.max_underwater_days if b1 else None,
        f"{window_name}_1x_excess_max_underwater_days": b1.excess_max_underwater_days if b1 else None,
        f"{window_name}_1x_tracking_error_pct": b1.tracking_error_pct if b1 else None,
        f"{window_name}_1x_excess_win_rate_pct": b1.excess_win_rate_pct if b1 else None,
        f"{window_name}_1x_monthly_excess_win_rate_pct": b1.monthly_excess_win_rate_pct if b1 else None,
        f"{window_name}_2x_total_ret_pct": b2_tot,
        f"{window_name}_2x_end_nav_mult": round(1.0 + b2_tot / 100.0, 4) if b2_tot is not None else None,
        f"{window_name}_2x_ann_ret_pct": b2.annualized_return_pct if b2 else None,
        f"{window_name}_2x_excess_ann_pct": b2.excess_annualized_return_pct if b2 else None,
        f"{window_name}_2x_ir": b2.information_ratio if b2 else None,
        f"{window_name}_2x_sharpe_ratio": b2.sharpe_ratio if b2 else None,
        f"{window_name}_2x_calmar_ratio": b2.calmar_ratio if b2 else None,
        f"{window_name}_2x_sortino_ratio": b2.sortino_ratio if b2 else None,
        f"{window_name}_2x_annualized_volatility_pct": b2.annualized_volatility_pct if b2 else None,
        f"{window_name}_2x_mdd_pct": b2.max_drawdown_pct if b2 else None,
        f"{window_name}_2x_excess_mdd_pct": b2.excess_max_drawdown_pct if b2 else None,
        f"{window_name}_2x_excess_calmar_ratio": b2.excess_calmar_ratio if b2 else None,
        f"{window_name}_2x_max_underwater_days": b2.max_underwater_days if b2 else None,
        f"{window_name}_2x_excess_max_underwater_days": b2.excess_max_underwater_days if b2 else None,
        f"{window_name}_2x_tracking_error_pct": b2.tracking_error_pct if b2 else None,
        f"{window_name}_2x_excess_win_rate_pct": b2.excess_win_rate_pct if b2 else None,
        f"{window_name}_2x_monthly_excess_win_rate_pct": b2.monthly_excess_win_rate_pct if b2 else None,
        f"{window_name}_1x_turnover_pct": b1.annualized_turnover_pct if b1 else None,
        f"{window_name}_bilateral_turnover_pct": b1.bilateral_annualized_turnover_pct if b1 else None,
        f"{window_name}_total_fees_ratio_pct": b1.total_fees_ratio_pct if b1 else None,
        f"{window_name}_2x_total_fees_ratio_pct": b2.total_fees_ratio_pct if b2 else None,
        f"{window_name}_mean_top1_industry_pct": b1.mean_top1_industry_pct if b1 else None,
        f"{window_name}_max_industry_count": b1.max_industry_count if b1 else None,
    }


def _summarize_full_bt(summaries: Sequence[BufferedBacktestSummary]) -> dict[str, Any]:
    """提取全周期 1x/2x 轻量绝对与超额收益风控指标，供消融方案全量横评（不含大体积净值曲线）。"""
    f1 = _pick_summary(summaries, "full", 1.0)
    f2 = _pick_summary(summaries, "full", 2.0)
    f1_tot = _opt_float(f1.total_return_pct) if f1 else None
    f2_tot = _opt_float(f2.total_return_pct) if f2 else None
    return {
        "full_1x_total_ret_pct": f1_tot,
        "full_1x_end_nav_mult": round(1.0 + f1_tot / 100.0, 4) if f1_tot is not None else None,
        "full_1x_ann_ret_pct": f1.annualized_return_pct if f1 else None,
        "full_1x_excess_ann_pct": f1.excess_annualized_return_pct if f1 else None,
        "full_1x_ir": f1.information_ratio if f1 else None,
        "full_1x_sharpe_ratio": f1.sharpe_ratio if f1 else None,
        "full_1x_calmar_ratio": f1.calmar_ratio if f1 else None,
        "full_1x_mdd_pct": f1.max_drawdown_pct if f1 else None,
        "full_1x_excess_mdd_pct": f1.excess_max_drawdown_pct if f1 else None,
        "full_2x_total_ret_pct": f2_tot,
        "full_2x_end_nav_mult": round(1.0 + f2_tot / 100.0, 4) if f2_tot is not None else None,
        "full_2x_ann_ret_pct": f2.annualized_return_pct if f2 else None,
        "full_2x_excess_ann_pct": f2.excess_annualized_return_pct if f2 else None,
        "full_bench_total_ret_pct": f1.benchmark_total_return_pct if f1 else None,
        "full_bench_ann_ret_pct": f1.benchmark_annualized_return_pct if f1 else None,
    }


def _resolve_initial_cash_cents(
    settings: Settings | None,
    initial_cash_yuan: float | None,
) -> int:
    """解析多因子研究回测初始资金（整数分）：显式元 > settings.account_defaults > 全局默认 100 万元。"""
    if initial_cash_yuan is not None:
        if isinstance(initial_cash_yuan, bool) or not isinstance(initial_cash_yuan, (int, float)):
            raise ResearchError(f"initial_cash_yuan 必须为正有限数值，收到: {initial_cash_yuan!r}")
        val = float(initial_cash_yuan)
        if not math.isfinite(val) or val <= 0.0:
            raise ResearchError(f"initial_cash_yuan 必须为正有限数值，收到: {initial_cash_yuan!r}")
        cents = int((Decimal(str(val)) * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        if cents <= 0:
            raise ResearchError(f"换算后的初始资金（分）必须 > 0，收到: {initial_cash_yuan!r}")
        return cents
    if settings is not None:
        acc_attr = getattr(settings, "account_defaults", None)
        acc_obj = acc_attr() if callable(acc_attr) else acc_attr
        if isinstance(acc_obj, Mapping):
            raw_cents = acc_obj.get("initial_cash_cents")
            if isinstance(raw_cents, int) and not isinstance(raw_cents, bool) and raw_cents > 0:
                return raw_cents
        elif acc_obj is not None:
            raw_cents = getattr(acc_obj, "initial_cash_cents", None)
            if isinstance(raw_cents, int) and not isinstance(raw_cents, bool) and raw_cents > 0:
                return raw_cents
    return DEFAULT_ACCOUNT_INITIAL_CASH_CENTS


def run_multifactor_study(
    settings: Settings | None,
    primary_spec: MultiFactorSpec | Mapping[str, Any],
    *,
    ablation_specs: Sequence[MultiFactorSpec | Mapping[str, Any]] = (),
    panel: HistoryPanel | None = None,
    universe_df: Any | None = None,
    factor_fns: Mapping[str, Callable[[Any], Any]] | None = None,
    factor_registry: FactorRegistry | None = None,
    start_date: str | Any = "2015-01-01",
    end_date: str | Any | None = None,
    train_end: str | Any | None = "2020-12-31",
    valid_end: str | Any | None = "2023-12-31",
    horizons: Sequence[int] = (1, 5, 10, 20),
    primary_horizon: int = 20,
    embargo_days: int | None = None,
    universe_spec: UniverseSpec | None = None,
    preprocess_spec: PreprocessSpec | None = None,
    top_n: int = 50,
    buffer_size: int = 150,
    max_per_industry: int = 10,
    rebalance_freqs: Sequence[int] = (1, 5, 10, 20),
    execution_price_mode: str = "open",
    backend: str = "auto",
    initial_cash_yuan: float | None = None,
    compare_uncapped_industry: bool = True,
    neighbor_top_ns: Sequence[int] = (),
    stress_windows: Sequence[tuple[str, str, str]] = DEFAULT_STRESS_WINDOWS,
    attach_datasets: str | Sequence[str] | None = None,
    run_backtest: bool = True,
    run_random_baseline: bool = False,
    random_baseline_trials: int = 20,
    random_baseline_seed: int = 42,
    gate_config: MultiFactorGateConfig | None = None,
    n_trials_override: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    save: bool = False,
) -> MultiFactorStudyResult:
    """运行原生多因子合成研究、三级消融/调仓频率横评与样本内盲选冻结流水线。"""
    import polars as pl

    t0 = time_mod.monotonic()

    def _check_cancel() -> None:
        if cancel_check is not None and cancel_check():
            raise FactorStudyCancelledError("多因子研究任务已取消")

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

    p_spec_obj = (
        primary_spec
        if isinstance(primary_spec, MultiFactorSpec)
        else MultiFactorSpec.from_dict(primary_spec)
    )
    all_spec_objs: list[MultiFactorSpec] = [p_spec_obj]
    seen_sids = {p_spec_obj.scheme_id}
    for raw_ab in ablation_specs:
        ab_obj = raw_ab if isinstance(raw_ab, MultiFactorSpec) else MultiFactorSpec.from_dict(raw_ab)
        if ab_obj.scheme_id in seen_sids:
            raise ResearchError(f"消融方案中存在重复 scheme_id: {ab_obj.scheme_id!r}")
        seen_sids.add(ab_obj.scheme_id)
        all_spec_objs.append(ab_obj)

    norm_freqs: list[int] = []
    for raw_f in rebalance_freqs:
        if isinstance(raw_f, bool) or not isinstance(raw_f, int) or raw_f < 1 or raw_f > 60:
            raise ResearchError(f"rebalance_freqs 元素必须为 1..60 的整数: {raw_f!r}")
        if raw_f not in norm_freqs:
            norm_freqs.append(int(raw_f))
    if not norm_freqs:
        raise ResearchError("rebalance_freqs 不能为空")

    eff_top_n = int(top_n)
    eff_buffer = int(buffer_size)
    eff_max_ind = int(max_per_industry)
    if eff_top_n < 1:
        raise ResearchError(f"top_n 必须 >= 1: {top_n!r}")
    if eff_buffer < eff_top_n:
        eff_buffer = eff_top_n
    if eff_max_ind < 0:
        raise ResearchError(f"max_per_industry 必须 >= 0: {max_per_industry!r}")
    eff_initial_cash_cents = _resolve_initial_cash_cents(settings, initial_cash_yuan)

    sorted_h = tuple(sorted({int(h) for h in horizons}))
    if not sorted_h or sorted_h[0] < 1:
        raise ResearchError(f"horizons 必须包含 >= 1 的正整数: {horizons!r}")
    dir_h = primary_horizon if primary_horizon in sorted_h else sorted_h[-1]
    eff_embargo = max(sorted_h) if embargo_days is None else max(int(embargo_days), max(sorted_h))

    eff_u_spec = universe_spec or UniverseSpec()
    eff_p_spec = preprocess_spec or PreprocessSpec()
    eff_gate = gate_config or MultiFactorGateConfig()
    eff_reg = factor_registry if factor_registry is not None else discover_factors(settings)
    reg_factor_names = {spec.id: spec.name for spec in eff_reg.list_factors()}

    # 收集全部方案涉及的唯一因子 ID 及预处理需求（仅构建一次初池 + 仅预处理一次基础因子）
    all_factor_ids: list[str] = []
    preproc_needed_ids: list[str] = []
    for sp in all_spec_objs:
        for comp in sp.components:
            if comp.factor_id not in all_factor_ids:
                all_factor_ids.append(comp.factor_id)
            eff_pre = sp.preprocess if comp.preprocess is None else bool(comp.preprocess)
            if eff_pre and comp.factor_id not in preproc_needed_ids:
                preproc_needed_ids.append(comp.factor_id)

    _check_cancel()
    _emit("universe", f"正在构建标准 PIT 初池（涉及 {len(all_factor_ids)} 个基础因子）...", 5.0)

    if attach_datasets is None:
        inferred_aux: list[str] = ["daily_metrics"]
        for fid in all_factor_ids:
            for ds in _infer_attach_datasets_for_factor(settings, fid, eff_reg):
                if ds not in inferred_aux:
                    inferred_aux.append(ds)
        eff_attach: str | Sequence[str] = tuple(inferred_aux)
    else:
        eff_attach = attach_datasets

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
    _emit("factors", f"正在解析 {len(all_factor_ids)} 个基础因子并执行一次截面预处理...", 16.0)
    warnings: list[str] = list(hist_panel.coverage.coverage_warnings)
    f_fns = dict(factor_fns or {})
    for fid in all_factor_ids:
        u_df, f_warns = resolve_factor_column(
            settings,
            hist_panel,
            u_df,
            fid,
            factor_fn=f_fns.get(fid),
            factor_registry=eff_reg,
        )
        warnings.extend(f_warns)

    if preproc_needed_ids:
        u_df = preprocess_factor_columns(
            u_df,
            preproc_needed_ids,
            suffix="_clean",
            spec=eff_p_spec,
        )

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

    td_all = list(hist_panel.trading_days)
    after_valid = [d for d in td_all if d > split.valid.end_date and d <= split.test.end_date]
    oos_start = after_valid[0] if after_valid else split.test.start_date

    # 1. 为全部消融方案一次性计算综合分列（严格逐日独立、缺失不填零）
    _check_cancel()
    _emit("synthesize", f"正在按配置合成 {len(all_spec_objs)} 套消融方案综合分...", 26.0)
    scheme_score_cols: dict[str, str] = {}
    scheme_diags: dict[str, dict[str, Any]] = {}
    for idx, sp in enumerate(all_spec_objs):
        sc_col = f"_mf_score_{idx}"
        u_df, diag = build_multifactor_score_column(
            u_df,
            sp,
            out_col=sc_col,
            use_clean_columns=True,
            clean_suffix="_clean",
        )
        scheme_score_cols[sp.scheme_id] = sc_col
        scheme_diags[sp.scheme_id] = diag

    # 2. 样本内（Train + Valid）统计与全量 消融×调仓频率 网格回测，随后严格盲选冻结主方案
    _check_cancel()
    _emit("in_sample_grid", f"正在评估样本内 {len(all_spec_objs)}×{len(norm_freqs)} 消融与调仓频率网格...", 36.0)

    is_win_days = sorted(list(split.train.trading_days) + list(split.valid.trading_days))
    is_stat_win = SplitWindow("in_sample", is_win_days[0], is_win_days[-1], tuple(is_win_days))

    # 每个方案计算样本内 H20 RankIC（供无回测盲选回退与网格展示）
    is_ic_by_scheme: dict[str, dict[str, float | None]] = {}
    for sp in all_spec_objs:
        sc_col = scheme_score_cols[sp.scheme_id]
        slim_s = u_df.select(["symbol", "trade_date", "open", "close", "adj_factor", sc_col]).with_columns(
            pl.lit(False).alias("suspended")
        )
        lab_is = compute_split_forward_returns(slim_s, is_stat_win, dir_h, entry_mode="next_open")
        is_m, _ = compute_split_metrics(
            lab_is,
            is_stat_win,
            sc_col,
            direction=1,
            forward_horizon=dir_h,
        )
        is_ic_by_scheme[sp.scheme_id] = {
            "is_rank_ic_20": is_m.rank_ic_mean,
            "is_icir_20": is_m.icir,
        }
        del lab_is, slim_s

    in_sample_grid_rows: list[dict[str, Any]] = []
    is_bt_cache: dict[tuple[str, int], tuple[BufferedBacktestSummary, ...]] = {}
    is_window = [("is", split.train.start_date, split.valid.end_date, False)]

    for sp in all_spec_objs:
        sc_col = scheme_score_cols[sp.scheme_id]
        for freq in norm_freqs:
            _check_cancel()
            bt_summaries: tuple[BufferedBacktestSummary, ...] = ()
            if run_backtest:
                bt_spec_cell = BufferedBacktestSpec(
                    top_n=eff_top_n,
                    buffer_size=eff_buffer,
                    max_per_industry=eff_max_ind,
                    rebalance_every_n_days=freq,
                    initial_cash_cents=eff_initial_cash_cents,
                    execution_price_mode=execution_price_mode,
                    backend=backend,
                )
                bt_summaries = run_buffered_factor_backtest(
                    hist_panel,
                    u_df,
                    sc_col,
                    direction=1,
                    windows=is_window,
                    spec=bt_spec_cell,
                    industry_col=eff_p_spec.industry_col,
                    split_markers=split_markers,
                    include_curves=False,
                )
                is_bt_cache[(sp.scheme_id, freq)] = bt_summaries

            is_pair = _summarize_bt_pair(bt_summaries, "is")
            in_sample_grid_rows.append(
                {
                    "scheme_id": sp.scheme_id,
                    "scheme_name": sp.name,
                    "stage": sp.stage,
                    "scoring_method": sp.scoring_method,
                    "rebalance_every_n_days": freq,
                    "top_n": eff_top_n,
                    "buffer_size": eff_buffer,
                    "max_per_industry": eff_max_ind,
                    "is_rank_ic_20": is_ic_by_scheme[sp.scheme_id]["is_rank_ic_20"],
                    "is_icir_20": is_ic_by_scheme[sp.scheme_id]["is_icir_20"],
                    **is_pair,
                    "is_frozen_primary": False,
                }
            )

    # 严格仅凭样本内指标盲选冻结主方案与调仓频率（此时尚未触碰任何 Test(OOS) 数据）
    winner_cell = select_frozen_primary_in_sample(in_sample_grid_rows)
    frozen_scheme_id = str(winner_cell["scheme_id"])
    frozen_rebalance_days = int(winner_cell["rebalance_every_n_days"])
    frozen_spec = next(sp for sp in all_spec_objs if sp.scheme_id == frozen_scheme_id)
    frozen_score_col = scheme_score_cols[frozen_scheme_id]

    for row in in_sample_grid_rows:
        if row["scheme_id"] == frozen_scheme_id and int(row["rebalance_every_n_days"]) == frozen_rebalance_days:
            row["is_frozen_primary"] = True

    selection_audit = {
        "method": "in_sample_deterministic_blind_select",
        "used_oos_data": False,
        "in_sample_scope": f"{split.train.start_date}..{split.valid.end_date}",
        "rule_description": (
            "严格仅使用样本内（Train + Valid）指标确定性盲选：优先最大化 2 倍滑点超额信息比率 (IS 2x IR)，"
            "其次 2 倍滑点年化超额、1 倍滑点 IR/超额，无回测时按样本内 20 日 RankIC；同分下优先更低双边换手。"
        ),
        "candidates_evaluated": len(in_sample_grid_rows),
        "requested_primary_scheme_id": p_spec_obj.scheme_id,
        "selected_scheme_id": frozen_scheme_id,
        "selected_scheme_name": frozen_spec.name,
        "selected_rebalance_days": frozen_rebalance_days,
        "selected_is_2x_ir": winner_cell.get("is_2x_ir"),
        "selected_is_2x_excess_ann_pct": winner_cell.get("is_2x_excess_ann_pct"),
        "selected_is_1x_ir": winner_cell.get("is_1x_ir"),
        "selected_is_1x_excess_ann_pct": winner_cell.get("is_1x_excess_ann_pct"),
        "selected_is_rank_ic_20": winner_cell.get("is_rank_ic_20"),
    }

    # 3. 冻结主方案的完整三段 IC 衰减、60 日滚动稳定性、5/10 分组与多空归因
    _check_cancel()
    _emit("frozen_stats", f"正在评估冻结主方案 {frozen_scheme_id} 的三段 IC 衰减与 5/10 分组单调性...", 54.0)

    cov_by_split: dict[str, float] = {}
    for sp_name, win in (("train", split.train), ("valid", split.valid), ("test", split.test)):
        sp_sub = u_df.filter(pl.col("trade_date").is_in(list(win.trading_days))).select([frozen_score_col])
        n_sp = sp_sub.height
        ok_sp = sp_sub.filter(
            pl.col(frozen_score_col).is_not_null() & pl.col(frozen_score_col).cast(pl.Float64).is_finite()
        ).height
        cov_by_split[sp_name] = round(ok_sp / n_sp, 6) if n_sp > 0 else 0.0

    slim_frozen = u_df.select(["symbol", "trade_date", "open", "close", "adj_factor", frozen_score_col]).with_columns(
        pl.lit(False).alias("suspended")
    )
    ic_decay_map: dict[str, IcDecayResult] = {}
    q5_map: dict[str, dict[int, QuantileGroupResult]] = {"train": {}, "valid": {}, "test": {}}
    q10_map: dict[str, dict[int, QuantileGroupResult]] = {"train": {}, "valid": {}, "test": {}}
    q_horizons = tuple(h for h in (5, 20) if h in sorted_h) or (sorted_h[-1],)

    for sp_name, win in (("train", split.train), ("valid", split.valid), ("test", split.test)):
        ic_decay_map[sp_name] = compute_ic_decay(
            slim_frozen,
            frozen_score_col,
            win,
            horizons=sorted_h,
            entry_mode="next_open",
            direction=1,
        )
        for h_q in q_horizons:
            lab_q = compute_split_forward_returns(slim_frozen, win, h_q, entry_mode="next_open")
            q5_map[sp_name][h_q] = _compute_quantile_groups(lab_q, frozen_score_col, sp_name, h_q, 1, n_groups=5)
            q10_map[sp_name][h_q] = _compute_quantile_groups(lab_q, frozen_score_col, sp_name, h_q, 1, n_groups=10)
            del lab_q
        gc.collect()

    all_win = SplitWindow("all", eval_days[0], eval_days[-1], tuple(eval_days))
    yearly_ic_map: dict[int, list[dict[str, Any]]] = {}
    daily_ic_series: dict[str, list[dict[str, Any]]] = {}
    for h_y in q_horizons:
        lab_all = compute_split_forward_returns(slim_frozen, all_win, h_y, entry_mode="next_open")
        yr_rows, d_series = _compute_yearly_and_daily_ic(
            lab_all,
            frozen_score_col,
            1,
            split_markers=split_markers,
        )
        yearly_ic_map[h_y] = yr_rows
        daily_ic_series[str(h_y)] = d_series
        del lab_all

    quantile_nav_series = _compute_quantile_daily_nav(
        slim_frozen,
        frozen_score_col,
        all_win,
        1,
        n_groups=5,
        split_markers=split_markers,
    )
    long_short_attr = _compute_long_short_attribution(q5_map, q10_map, 1)
    del slim_frozen
    gc.collect()

    signal_turn = _compute_signal_turnover(u_df, frozen_score_col, 1, top_n=eff_top_n)

    # 组分样本内两两相关性矩阵
    frozen_comp_cols: list[str] = []
    for comp in frozen_spec.components:
        eff_pre = frozen_spec.preprocess if comp.preprocess is None else bool(comp.preprocess)
        c_col = f"{comp.factor_id}_clean" if (eff_pre and f"{comp.factor_id}_clean" in u_df.columns) else comp.factor_id
        if c_col not in frozen_comp_cols:
            frozen_comp_cols.append(c_col)
    pairwise_corr = _compute_component_pairwise_corr(u_df, frozen_comp_cols, split)
    comp_diag = dict(scheme_diags[frozen_scheme_id])
    comp_diag["pairwise_in_sample_corr"] = pairwise_corr

    # 4. 冻结主方案 IS/OOS/Full 1x/2x 扣费回测、压力窗口、消融横评、调仓频率横评、无行业上限对照、邻域与随机基线
    frozen_bt_spec = BufferedBacktestSpec(
        top_n=eff_top_n,
        buffer_size=eff_buffer,
        max_per_industry=eff_max_ind,
        rebalance_every_n_days=frozen_rebalance_days,
        initial_cash_cents=eff_initial_cash_cents,
        execution_price_mode=execution_price_mode,
        backend=backend,
    )
    primary_bench = frozen_bt_spec.benchmarks[0][0] if frozen_bt_spec.benchmarks else "H00852.CSI"

    frozen_backtests: tuple[BufferedBacktestSummary, ...] = ()
    raw_frozen_bt: dict[tuple[str, float], Any] = {}
    stress_results: tuple[dict[str, Any], ...] = ()
    ablation_rows: list[dict[str, Any]] = []
    freq_rows: list[dict[str, Any]] = []
    uncapped_comp: dict[str, Any] | None = None
    neighbor_rows: list[dict[str, Any]] = []
    random_baseline_dict: dict[str, Any] | None = None

    if run_backtest:
        _check_cancel()
        _emit("frozen_backtest", f"正在执行冻结主方案 {frozen_scheme_id} 12 年全周期与 OOS 1x/2x 扣费回测...", 66.0)

        def _capture_raw(wn: str, mult: float, res: Any) -> None:
            raw_frozen_bt[(wn, mult)] = res

        oos_and_full = [
            ("oos", oos_start, split.test.end_date, bool(after_valid)),
            ("full", split.train.start_date, split.test.end_date, False),
        ]
        oos_full_bts = run_buffered_factor_backtest(
            hist_panel,
            u_df,
            frozen_score_col,
            direction=1,
            windows=oos_and_full,
            spec=frozen_bt_spec,
            industry_col=eff_p_spec.industry_col,
            split_markers=split_markers,
            include_curves=True,
            on_raw_result=_capture_raw,
        )
        frozen_is_bts = is_bt_cache.get((frozen_scheme_id, frozen_rebalance_days), ())
        frozen_backtests = (*frozen_is_bts, *oos_full_bts)
        stress_results = _compute_stress_window_stats(
            raw_frozen_bt,
            hist_panel,
            primary_bench,
            stress_windows,
        )
        raw_frozen_bt.clear()

        # 4A. A/B/C 消融方案横评（统一使用冻结调仓频率，并为全部方案保留轻量全周期逐年收益与压力区间）
        _check_cancel()
        _emit("ablation_oos", f"正在横向对比 {len(all_spec_objs)} 套消融方案（统一 {frozen_rebalance_days} 日调仓）...", 74.0)
        frozen_full_1x = _pick_summary(oos_full_bts, "full", 1.0)
        for sp in all_spec_objs:
            sc_col = scheme_score_cols[sp.scheme_id]
            if sp.scheme_id == frozen_scheme_id:
                te_pt = next(
                    (p for p in ic_decay_map["test"].points if p.horizon == dir_h),
                    ic_decay_map["test"].points[-1] if ic_decay_map["test"].points else None,
                )
                q5_te_obj = q5_map["test"].get(dir_h) or (
                    q5_map["test"][max(q5_map["test"].keys())] if q5_map["test"] else None
                )
                sp_oos_bts = tuple(b for b in oos_full_bts if b.window_name == "oos")
                sp_full_summary = _summarize_full_bt(oos_full_bts)
                sp_yearly_bd = [dict(r) for r in (frozen_full_1x.yearly_breakdown if frozen_full_1x else ())]
                sp_stress_ws = [dict(r) for r in stress_results]
            else:
                slim_sp = u_df.select(["symbol", "trade_date", "open", "close", "adj_factor", sc_col]).with_columns(
                    pl.lit(False).alias("suspended")
                )
                te_lab = compute_split_forward_returns(slim_sp, split.test, dir_h, entry_mode="next_open")
                te_m, _ = compute_split_metrics(te_lab, split.test, sc_col, direction=1, forward_horizon=dir_h)
                q5_te_obj = _compute_quantile_groups(te_lab, sc_col, "test", dir_h, 1, n_groups=5)
                te_pt = te_m
                del te_lab, slim_sp

                sp_raw_bt: dict[tuple[str, float], Any] = {}

                def _capture_sp_raw(wn: str, mult: float, res: Any) -> None:
                    sp_raw_bt[(wn, mult)] = res

                sp_oos_full_bts = run_buffered_factor_backtest(
                    hist_panel,
                    u_df,
                    sc_col,
                    direction=1,
                    windows=oos_and_full,
                    spec=frozen_bt_spec,
                    industry_col=eff_p_spec.industry_col,
                    split_markers=split_markers,
                    include_curves=False,
                    on_raw_result=_capture_sp_raw,
                )
                sp_oos_bts = tuple(b for b in sp_oos_full_bts if b.window_name == "oos")
                sp_full_summary = _summarize_full_bt(sp_oos_full_bts)
                sp_full_1x = _pick_summary(sp_oos_full_bts, "full", 1.0)
                sp_yearly_bd = [dict(r) for r in (sp_full_1x.yearly_breakdown if sp_full_1x else ())]
                sp_stress_ws = [
                    dict(r)
                    for r in _compute_stress_window_stats(
                        sp_raw_bt,
                        hist_panel,
                        primary_bench,
                        stress_windows,
                    )
                ]
                sp_raw_bt.clear()

            sp_is_bts = is_bt_cache.get((sp.scheme_id, frozen_rebalance_days), ())
            ab_row = {
                "scheme_id": sp.scheme_id,
                "scheme_name": sp.name,
                "stage": sp.stage,
                "scoring_method": sp.scoring_method,
                "components_count": len(sp.components),
                "rebalance_every_n_days": frozen_rebalance_days,
                "is_requested_primary": sp.scheme_id == p_spec_obj.scheme_id,
                "is_frozen_primary": sp.scheme_id == frozen_scheme_id,
                "is_rank_ic_20": is_ic_by_scheme[sp.scheme_id]["is_rank_ic_20"],
                "test_rank_ic_20": te_pt.rank_ic_mean if te_pt else None,
                "test_icir_20": te_pt.icir if te_pt else None,
                "test_t_nw_20": te_pt.rank_ic_t_stat if te_pt else None,
                "test_monotonicity_5": q5_te_obj.directional_monotonicity if q5_te_obj else None,
                "valid_score_coverage": scheme_diags[sp.scheme_id]["valid_score_coverage"],
                "filter_dropped_rate": scheme_diags[sp.scheme_id]["filter_dropped_rate"],
                **_summarize_bt_pair(sp_is_bts, "is"),
                **_summarize_bt_pair(sp_oos_bts, "oos"),
                **sp_full_summary,
                "yearly_breakdown": sp_yearly_bd,
                "stress_windows": sp_stress_ws,
            }
            ablation_rows.append(ab_row)

        # 4B. 调仓频率横评（冻结主方案覆盖所有 rebalance_freqs）
        _check_cancel()
        _emit("rebalance_freqs", f"正在对比调仓频率网格 {norm_freqs}...", 80.0)
        for freq in norm_freqs:
            if freq == frozen_rebalance_days:
                f_oos_bts = tuple(b for b in oos_full_bts if b.window_name == "oos")
            else:
                f_spec = BufferedBacktestSpec(
                    top_n=eff_top_n,
                    buffer_size=eff_buffer,
                    max_per_industry=eff_max_ind,
                    rebalance_every_n_days=freq,
                    initial_cash_cents=eff_initial_cash_cents,
                    execution_price_mode=execution_price_mode,
                    backend=backend,
                )
                f_oos_bts = run_buffered_factor_backtest(
                    hist_panel,
                    u_df,
                    frozen_score_col,
                    direction=1,
                    windows=[("oos", oos_start, split.test.end_date, bool(after_valid))],
                    spec=f_spec,
                    industry_col=eff_p_spec.industry_col,
                    split_markers=split_markers,
                    include_curves=False,
                )
            f_is_bts = is_bt_cache.get((frozen_scheme_id, freq), ())
            freq_rows.append(
                {
                    "scheme_id": frozen_scheme_id,
                    "rebalance_every_n_days": freq,
                    "label": "日频+宽缓冲" if freq == 1 else f"每 {freq} 交易日定期调仓",
                    "top_n": eff_top_n,
                    "buffer_size": eff_buffer,
                    "max_per_industry": eff_max_ind,
                    "is_frozen_primary": freq == frozen_rebalance_days,
                    **_summarize_bt_pair(f_is_bts, "is"),
                    **_summarize_bt_pair(f_oos_bts, "oos"),
                }
            )

        # 4C. 无行业上限水分对照（当 max_per_industry > 0 且开启对照时）
        if compare_uncapped_industry and eff_max_ind > 0:
            _check_cancel()
            _emit("uncapped_compare", "正在附跑无行业上限 (max_per_industry=0) 对照以量化行业集中度水分...", 85.0)
            uncapped_spec = BufferedBacktestSpec(
                top_n=eff_top_n,
                buffer_size=eff_buffer,
                max_per_industry=0,
                rebalance_every_n_days=frozen_rebalance_days,
                initial_cash_cents=eff_initial_cash_cents,
                execution_price_mode=execution_price_mode,
                backend=backend,
            )
            uncapped_bts = run_buffered_factor_backtest(
                hist_panel,
                u_df,
                frozen_score_col,
                direction=1,
                windows=[
                    ("is", split.train.start_date, split.valid.end_date, False),
                    ("oos", oos_start, split.test.end_date, bool(after_valid)),
                ],
                spec=uncapped_spec,
                industry_col=eff_p_spec.industry_col,
                split_markers=split_markers,
                include_curves=False,
            )
            capped_is = _summarize_bt_pair(frozen_is_bts, "is")
            capped_oos = _summarize_bt_pair(oos_full_bts, "oos")
            uncap_is = _summarize_bt_pair(uncapped_bts, "is")
            uncap_oos = _summarize_bt_pair(uncapped_bts, "oos")

            def _delta(a: Any, b: Any) -> float | None:
                return round(float(a) - float(b), 4) if (_is_finite(a) and _is_finite(b)) else None

            uncapped_comp = {
                "scheme_id": frozen_scheme_id,
                "rebalance_every_n_days": frozen_rebalance_days,
                "capped_max_per_industry": eff_max_ind,
                "capped_pct_limit": round(eff_max_ind / float(eff_top_n) * 100.0, 1),
                "capped": {**capped_is, **capped_oos},
                "uncapped": {**uncap_is, **uncap_oos},
                "delta_uncapped_minus_capped": {
                    "is_2x_excess_ann_pct": _delta(uncap_is["is_2x_excess_ann_pct"], capped_is["is_2x_excess_ann_pct"]),
                    "is_2x_ir": _delta(uncap_is["is_2x_ir"], capped_is["is_2x_ir"]),
                    "oos_1x_excess_ann_pct": _delta(uncap_oos["oos_1x_excess_ann_pct"], capped_oos["oos_1x_excess_ann_pct"]),
                    "oos_1x_ir": _delta(uncap_oos["oos_1x_ir"], capped_oos["oos_1x_ir"]),
                    "oos_1x_sharpe_ratio": _delta(uncap_oos["oos_1x_sharpe_ratio"], capped_oos["oos_1x_sharpe_ratio"]),
                    "oos_1x_calmar_ratio": _delta(uncap_oos["oos_1x_calmar_ratio"], capped_oos["oos_1x_calmar_ratio"]),
                    "oos_1x_mdd_pct": _delta(uncap_oos["oos_1x_mdd_pct"], capped_oos["oos_1x_mdd_pct"]),
                    "oos_1x_excess_mdd_pct": _delta(uncap_oos["oos_1x_excess_mdd_pct"], capped_oos["oos_1x_excess_mdd_pct"]),
                    "oos_1x_excess_calmar_ratio": _delta(
                        uncap_oos["oos_1x_excess_calmar_ratio"], capped_oos["oos_1x_excess_calmar_ratio"]
                    ),
                    "oos_1x_excess_max_underwater_days": _delta(
                        uncap_oos["oos_1x_excess_max_underwater_days"],
                        capped_oos["oos_1x_excess_max_underwater_days"],
                    ),
                    "oos_1x_monthly_excess_win_rate_pct": _delta(
                        uncap_oos["oos_1x_monthly_excess_win_rate_pct"],
                        capped_oos["oos_1x_monthly_excess_win_rate_pct"],
                    ),
                    "oos_2x_excess_ann_pct": _delta(uncap_oos["oos_2x_excess_ann_pct"], capped_oos["oos_2x_excess_ann_pct"]),
                    "oos_2x_ir": _delta(uncap_oos["oos_2x_ir"], capped_oos["oos_2x_ir"]),
                    "oos_mean_top1_industry_pct": _delta(
                        uncap_oos["oos_mean_top1_industry_pct"],
                        capped_oos["oos_mean_top1_industry_pct"],
                    ),
                },
            }

        # 4D. 持仓只数邻域检查（按比例缩放 Buffer 与 max_per_industry）
        clean_neighbors: list[int] = []
        for raw_k in neighbor_top_ns:
            if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k < 1:
                raise ResearchError(f"neighbor_top_ns 必须为正整数: {raw_k!r}")
            if raw_k not in clean_neighbors:
                clean_neighbors.append(int(raw_k))
        if clean_neighbors:
            _check_cancel()
            _emit("neighbors", f"正在运行持仓只数邻域对照 {clean_neighbors}...", 89.0)
            for nb_top_n in clean_neighbors:
                ratio = float(nb_top_n) / float(eff_top_n)
                nb_buf = max(nb_top_n, int(round(eff_buffer * ratio)))
                nb_ind = max(1, int(round(eff_max_ind * ratio))) if eff_max_ind > 0 else 0
                if nb_top_n == eff_top_n and nb_buf == eff_buffer and nb_ind == eff_max_ind:
                    nb_is_pair = _summarize_bt_pair(frozen_is_bts, "is")
                    nb_oos_pair = _summarize_bt_pair(oos_full_bts, "oos")
                else:
                    nb_spec = BufferedBacktestSpec(
                        top_n=nb_top_n,
                        buffer_size=nb_buf,
                        max_per_industry=nb_ind,
                        rebalance_every_n_days=frozen_rebalance_days,
                        initial_cash_cents=eff_initial_cash_cents,
                        execution_price_mode=execution_price_mode,
                        backend=backend,
                    )
                    nb_bts = run_buffered_factor_backtest(
                        hist_panel,
                        u_df,
                        frozen_score_col,
                        direction=1,
                        windows=[
                            ("is", split.train.start_date, split.valid.end_date, False),
                            ("oos", oos_start, split.test.end_date, bool(after_valid)),
                        ],
                        spec=nb_spec,
                        industry_col=eff_p_spec.industry_col,
                        split_markers=split_markers,
                        include_curves=False,
                    )
                    nb_is_pair = _summarize_bt_pair(nb_bts, "is")
                    nb_oos_pair = _summarize_bt_pair(nb_bts, "oos")
                neighbor_rows.append(
                    {
                        "top_n": nb_top_n,
                        "buffer_size": nb_buf,
                        "max_per_industry": nb_ind,
                        "rebalance_every_n_days": frozen_rebalance_days,
                        "is_primary_config": (nb_top_n == eff_top_n and nb_buf == eff_buffer and nb_ind == eff_max_ind),
                        **nb_is_pair,
                        **nb_oos_pair,
                    }
                )

        # 4E. 同初池固定规则随机选股对照基线
        if run_random_baseline:
            _check_cancel()
            _emit("random_baseline", f"正在运行 {random_baseline_trials} 次同初池随机选股对照基线...", 93.0)
            oos_1x = _pick_summary(frozen_backtests, "oos", 1.0)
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
                top_k=eff_top_n,
                rebalance_every_n_days=max(1, frozen_rebalance_days),
                n_trials=max(1, int(random_baseline_trials)),
                seed=int(random_baseline_seed),
                initial_cash_cents=eff_initial_cash_cents,
                execution_price_mode=execution_price_mode,
                backend=backend,
                exclude_st=eff_u_spec.exclude_st,
                eligible_pool_df=u_df.select(["trade_date", "symbol"]),
                carry_pending_sells=frozen_bt_spec.carry_pending_sells,
            )
            rb_dict = rb_res.to_dict()
            m_ann = (rb_dict.get("metrics") or {}).get("annualized_return_pct") or {}
            m_tot = (rb_dict.get("metrics") or {}).get("total_return_pct") or {}
            net_ann = (
                round(float(m_ann["target_value"]) - float(m_ann["median"]), 4)
                if (_is_finite(m_ann.get("target_value")) and _is_finite(m_ann.get("median")))
                else None
            )
            net_tot = (
                round(float(m_tot["target_value"]) - float(m_tot["median"]), 4)
                if (_is_finite(m_tot.get("target_value")) and _is_finite(m_tot.get("median")))
                else None
            )
            rb_dict["net_selection_excess_ann_pct"] = net_ann
            rb_dict["net_selection_excess_total_pct"] = net_tot
            rb_dict["target_percentile_rank"] = m_ann.get("target_percentile_rank")
            rb_dict["empirical_p_value"] = m_ann.get("empirical_p_value")
            random_baseline_dict = rb_dict
    else:
        # run_backtest=False 时仍产出不含回测指标的消融对照表
        for sp in all_spec_objs:
            sc_col = scheme_score_cols[sp.scheme_id]
            if sp.scheme_id == frozen_scheme_id:
                te_pt = next(
                    (p for p in ic_decay_map["test"].points if p.horizon == dir_h),
                    ic_decay_map["test"].points[-1] if ic_decay_map["test"].points else None,
                )
                q5_te_obj = q5_map["test"].get(dir_h)
            else:
                slim_sp = u_df.select(["symbol", "trade_date", "open", "close", "adj_factor", sc_col]).with_columns(
                    pl.lit(False).alias("suspended")
                )
                te_lab = compute_split_forward_returns(slim_sp, split.test, dir_h, entry_mode="next_open")
                te_m, _ = compute_split_metrics(te_lab, split.test, sc_col, direction=1, forward_horizon=dir_h)
                q5_te_obj = _compute_quantile_groups(te_lab, sc_col, "test", dir_h, 1, n_groups=5)
                te_pt = te_m
                del te_lab, slim_sp
            ablation_rows.append(
                {
                    "scheme_id": sp.scheme_id,
                    "scheme_name": sp.name,
                    "stage": sp.stage,
                    "scoring_method": sp.scoring_method,
                    "components_count": len(sp.components),
                    "rebalance_every_n_days": frozen_rebalance_days,
                    "is_requested_primary": sp.scheme_id == p_spec_obj.scheme_id,
                    "is_frozen_primary": sp.scheme_id == frozen_scheme_id,
                    "is_rank_ic_20": is_ic_by_scheme[sp.scheme_id]["is_rank_ic_20"],
                    "test_rank_ic_20": te_pt.rank_ic_mean if te_pt else None,
                    "test_icir_20": te_pt.icir if te_pt else None,
                    "test_t_nw_20": te_pt.rank_ic_t_stat if te_pt else None,
                    "test_monotonicity_5": q5_te_obj.directional_monotonicity if q5_te_obj else None,
                    "valid_score_coverage": scheme_diags[sp.scheme_id]["valid_score_coverage"],
                    "filter_dropped_rate": scheme_diags[sp.scheme_id]["filter_dropped_rate"],
                    "yearly_breakdown": [],
                    "stress_windows": [],
                }
            )

    # 5. 多重检验计数与多因子专属门禁定性
    grid_trials = max(1, len(all_spec_objs) * len(norm_freqs))
    if n_trials_override is not None:
        eff_n_trials = max(1, int(n_trials_override))
    elif settings is not None:
        eff_n_trials = max(grid_trials, count_total_trials(settings) + grid_trials)
    else:
        eff_n_trials = grid_trials

    has_delisted = bool(getattr(hist_panel.coverage, "has_delisted_stocks", False))
    dedup_warnings = tuple(dict.fromkeys(w for w in warnings if w))
    gate_checks, verdict, verdict_label, verdict_summary, adj_p, req_t, limitations = _evaluate_multifactor_gates(
        dir_h=dir_h,
        coverage_by_split=cov_by_split,
        ic_decay_map=ic_decay_map,
        yearly_ic_map=yearly_ic_map,
        quantiles_5=q5_map,
        long_short_attr=long_short_attr,
        backtests=frozen_backtests,
        gate=eff_gate,
        n_trials=eff_n_trials,
        has_delisted_stocks=has_delisted,
        warnings=dedup_warnings,
        run_backtest=run_backtest,
        ran_uncapped_compare=uncapped_comp is not None,
        ran_neighbors=bool(neighbor_rows),
        ran_random_baseline=random_baseline_dict is not None,
    )

    now_dt = now_shanghai()
    study_id = f"mfstudy_{now_dt.strftime('%Y%m%d_%H%M%S')}_{time_mod.time_ns() % 1_000_000:06d}"
    used_factor_names = {
        fid: reg_factor_names[fid]
        for fid in all_factor_ids
        if fid in reg_factor_names and reg_factor_names[fid]
    }
    result = MultiFactorStudyResult(
        study_id=study_id,
        scheme_id=frozen_spec.scheme_id,
        scheme_name=frozen_spec.name,
        stage=frozen_spec.stage,
        scoring_method=frozen_spec.scoring_method,
        requested_primary_scheme_id=p_spec_obj.scheme_id,
        frozen_primary_scheme_id=frozen_spec.scheme_id,
        frozen_primary_rebalance_days=frozen_rebalance_days,
        is_frozen_primary=True,
        selection_audit=selection_audit,
        primary_spec=frozen_spec.to_dict(),
        all_specs=tuple(sp.to_dict() for sp in all_spec_objs),
        universe_spec=eff_u_spec.to_dict(),
        preprocess_spec=eff_p_spec.to_dict(),
        backtest_spec=frozen_bt_spec.to_dict(),
        split=split,
        universe_rows=u_df.height,
        universe_trading_days=len(eval_days),
        has_delisted_stocks=has_delisted,
        component_diagnostics=comp_diag,
        coverage_by_split=cov_by_split,
        ic_decay_by_split=ic_decay_map,
        yearly_ic_by_horizon=yearly_ic_map,
        daily_ic_series=daily_ic_series,
        quantiles_5=q5_map,
        quantiles_10=q10_map,
        quantile_nav_series=quantile_nav_series,
        long_short_attribution=long_short_attr,
        signal_turnover=signal_turn,
        backtests=frozen_backtests,
        ablation_results=tuple(ablation_rows),
        rebalance_freq_results=tuple(freq_rows),
        in_sample_grid=tuple(in_sample_grid_rows),
        uncapped_industry_comparison=uncapped_comp,
        neighbor_backtests=tuple(neighbor_rows),
        stress_windows=stress_results,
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
        warnings=dedup_warnings,
        created_at=now_dt,
        elapsed_sec=round(time_mod.monotonic() - t0, 3),
        factor_names=used_factor_names,
    )

    if save:
        if settings is None:
            raise ResearchError("save=True 需要提供 settings")
        save_multifactor_study_record(settings, result.to_dict())

    _emit("done", f"多因子研究完成：{frozen_spec.scheme_id} -> {verdict_label}", 100.0)
    return result
