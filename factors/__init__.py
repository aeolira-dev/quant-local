"""独立因子库、依赖拓扑引擎与公开基础因子。"""

from factors.engine import (
    FactorContext,
    FactorExecutionError,
    FactorRunResult,
    compute_factors,
)
from factors.preprocess import (
    DEFAULT_MAD_N,
    DEFAULT_MAD_SCALE,
    mad_winsorize_map,
    ols_neutralize_map,
    preprocess_cross_section,
    zscore_map,
)
from factors.registry import (
    FactorRegistry,
    FactorRegistryError,
    FactorSpec,
    discover_factors,
)

__all__ = [
    "DEFAULT_MAD_N",
    "DEFAULT_MAD_SCALE",
    "FactorContext",
    "FactorExecutionError",
    "FactorRegistry",
    "FactorRegistryError",
    "FactorRunResult",
    "FactorSpec",
    "compute_factors",
    "discover_factors",
    "mad_winsorize_map",
    "ols_neutralize_map",
    "preprocess_cross_section",
    "zscore_map",
]
