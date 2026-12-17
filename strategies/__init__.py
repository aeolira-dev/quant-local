"""可解释策略库、注册表与两段式运行器。"""

from strategies.registry import (
    CONFIRM_WINDOWS,
    DRAFT_WINDOWS,
    StrategyRegistry,
    StrategyRegistryError,
    StrategySpec,
    discover_strategies,
)
from strategies.runner import (
    StrategyContext,
    StrategyExecutionError,
    run_check_exit,
    run_confirm_before_trade,
    run_post_close,
)

__all__ = [
    "CONFIRM_WINDOWS",
    "DRAFT_WINDOWS",
    "StrategyContext",
    "StrategyExecutionError",
    "StrategyRegistry",
    "StrategyRegistryError",
    "StrategySpec",
    "discover_strategies",
    "run_check_exit",
    "run_confirm_before_trade",
    "run_post_close",
]
