"""纯标准库零依赖 STDIO JSON-RPC 2.0 MCP 服务端（支持 Content-Length 与按行 JSON 双协议）。"""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date, datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, BinaryIO, Callable, Sequence

from core.config import SOURCE_ROOT, ConfigError, Settings, load_settings
from core.models import DataResult
from data.fields import (
    AUCTION_STAGES,
    BOARD_TYPES,
    DATASETS,
    LIMIT_POOL_TYPES,
    TAXONOMIES,
    TOP10_SCOPES,
    parse_iso_date,
)
from entry.scheduler import (
    build_schedule_specs,
    render_linux_cron_schedule,
    render_windows_schedule_script,
)
from entry.workspace import (
    execute_account_init,
    execute_account_list,
    execute_account_mark,
    execute_account_show,
    execute_backtest_job_cancel,
    execute_backtest_job_get,
    execute_backtest_job_start,
    execute_backtest_list,
    execute_backtest_panel,
    execute_backtest_report,
    execute_backtest_strategy,
    execute_channels_doctor,
    execute_check_exit,
    execute_confirm,
    execute_draft,
    execute_export_public_site,
    execute_export_report,
    execute_fetch_data,
    execute_history_update,
    execute_news_brief,
    execute_news_collect,
    execute_notify,
    execute_refresh_portal,
    execute_research_arena_forward,
    execute_research_experiments,
    execute_research_factor_report,
    execute_research_factor_study,
    execute_research_factor_study_job_cancel,
    execute_research_factor_study_job_get,
    execute_research_factor_study_job_start,
    execute_research_mine,
    execute_research_multifactor_report,
    execute_research_multifactor_study,
    execute_research_multifactor_study_job_start,
    execute_review,
    list_strategy_summaries,
    run_data_doctor,
)
from ledger import list_runs
from report import SanitizeContext, build_sanitize_context, sanitize_data, sanitize_text
from strategies import CONFIRM_WINDOWS, StrategyRegistry

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "quant-local"
SERVER_VERSION = "0.2.7"

_MAX_CONTENT_LENGTH = 16 * 1024 * 1024
_MAX_HEADER_LINES = 32
_MAX_HEADER_BYTES = 8192

_WATCHED_SOURCE_PACKAGES: tuple[str, ...] = (
    "core",
    "data",
    "factors",
    "strategies",
    "ledger",
    "report",
    "entry",
    "backtest",
    "news",
    "research",
)
_MAX_STALE_FILES_REPORTED = 8


def _snapshot_source_tree(source_root: Path) -> dict[str, tuple[int, int]]:
    """采集源码仓库运行时 Python 模块的轻量 (mtime_ns, size) 快照（仅记录相对路径）。"""
    snap: dict[str, tuple[int, int]] = {}
    root = Path(source_root)
    for pkg in _WATCHED_SOURCE_PACKAGES:
        pkg_dir = root / pkg
        if not pkg_dir.is_dir():
            continue
        stack: list[Path] = [pkg_dir]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    entries = list(it)
            except OSError:
                continue
            for entry in entries:
                name = entry.name
                if name == "__pycache__" or name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False) and name.endswith(".py"):
                        st = entry.stat(follow_symlinks=False)
                        rel = Path(entry.path).relative_to(root).as_posix()
                        snap[rel] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue
    return snap


def _diff_source_snapshot(
    baseline: dict[str, tuple[int, int]],
    current: dict[str, tuple[int, int]],
) -> list[str]:
    """返回新增、删除或 (mtime_ns, size) 变化的相对 POSIX 路径列表（已排序）。"""
    return [
        rel
        for rel in sorted(set(baseline.keys()) | set(current.keys()))
        if baseline.get(rel) != current.get(rel)
    ]


class _RPCParamError(Exception):
    """JSON-RPC 2.0 协议或参数校验异常（-32600 / -32601 / -32602）。"""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _FramingError(ValueError):
    """STDIO 帧解码错误，保留已识别的协议帧格式以按同格式返回 -32700。"""

    def __init__(self, message: str, *, framing: str = "line") -> None:
        super().__init__(message)
        self.framing = framing


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _optional_bool(args: dict[str, Any], key: str, default: bool) -> bool:
    if key not in args or args[key] is None:
        return default
    val = args[key]
    if not isinstance(val, bool):
        raise ValueError(f"参数 {key!r} 必须为布尔值")
    return val


def _optional_tribool(args: dict[str, Any], key: str) -> bool | None:
    if key not in args or args[key] is None:
        return None
    val = args[key]
    if not isinstance(val, bool):
        raise ValueError(f"参数 {key!r} 必须为布尔值")
    return val


def _optional_str(args: dict[str, Any], key: str) -> str | None:
    if key not in args or args[key] is None:
        return None
    val = args[key]
    if not isinstance(val, str):
        raise ValueError(f"参数 {key!r} 必须为字符串")
    cleaned = val.strip()
    return cleaned or None


def _require_str(args: dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"缺少或无效的必填字符串参数: {key!r}")
    return val.strip()


def _optional_iso_date(args: dict[str, Any], key: str) -> str | None:
    val = _optional_str(args, key)
    if val is None:
        return None
    return parse_iso_date(val, key).isoformat()


def _clamp_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"参数必须为整数，收到 {type(value).__name__}")
    return max(minimum, min(value, maximum))


def _optional_int(args: dict[str, Any], key: str, *, minimum: int | None = None) -> int | None:
    if key not in args or args[key] is None:
        return None
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"参数 {key!r} 必须为整数")
    if minimum is not None and val < minimum:
        raise ValueError(f"参数 {key!r} 必须 >= {minimum}")
    return val


def _optional_number(args: dict[str, Any], key: str, *, minimum: float | None = None) -> float | None:
    if key not in args or args[key] is None:
        return None
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"参数 {key!r} 必须为有限数值")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"参数 {key!r} 必须为有限数值")
    if minimum is not None and num < minimum:
        raise ValueError(f"参数 {key!r} 必须 >= {minimum}")
    return num


def _optional_dict(args: dict[str, Any], key: str) -> dict[str, Any] | None:
    if key not in args or args[key] is None:
        return None
    val = args[key]
    if not isinstance(val, dict):
        raise ValueError(f"参数 {key!r} 必须为 JSON 对象")
    return dict(val)


def _optional_str_list(args: dict[str, Any], key: str) -> list[str] | None:
    if key not in args or args[key] is None:
        return None
    raw = args[key]
    if not isinstance(raw, list):
        raise ValueError(f"参数 {key!r} 必须为字符串数组")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"参数 {key!r} 数组元素必须为非空字符串")
        cleaned = item.strip()
        if cleaned not in out:
            out.append(cleaned)
    return out


def _optional_horizons(args: dict[str, Any], key: str = "horizons") -> tuple[int, ...]:
    if key not in args or args[key] is None:
        return (1, 3, 5)
    raw = args[key]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"参数 {key!r} 必须为非空正整数数组")
    if len(raw) > 10:
        raise ValueError(f"参数 {key!r} 最多允许 10 项")
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1 or item > 30:
            raise ValueError(f"参数 {key!r} 元素必须为 1..30 之间的整数: {item!r}")
        if item not in out:
            out.append(item)
    return tuple(out)


def _optional_int_list(
    args: dict[str, Any],
    key: str,
    *,
    minimum: int,
    maximum: int,
    max_len: int = 16,
    allow_empty: bool = False,
) -> tuple[int, ...] | None:
    if key not in args or args[key] is None:
        return None
    raw = args[key]
    if not isinstance(raw, list):
        raise ValueError(f"参数 {key!r} 必须为整数数组")
    if not raw and not allow_empty:
        raise ValueError(f"参数 {key!r} 不能为空数组")
    if len(raw) > max_len:
        raise ValueError(f"参数 {key!r} 最多允许 {max_len} 项")
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < minimum or item > maximum:
            raise ValueError(f"参数 {key!r} 元素必须为 {minimum}..{maximum} 的整数: {item!r}")
        if item not in out:
            out.append(item)
    return tuple(out)


def _optional_dict_list(args: dict[str, Any], key: str) -> list[dict[str, Any]] | None:
    if key not in args or args[key] is None:
        return None
    raw = args[key]
    if not isinstance(raw, list):
        raise ValueError(f"参数 {key!r} 必须为对象数组")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"参数 {key!r} 数组元素必须为 JSON 对象")
        out.append(dict(item))
    return out


def _optional_stress_windows(args: dict[str, Any], key: str = "stress_windows") -> list[Any] | None:
    if key not in args or args[key] is None:
        return None
    raw = args[key]
    if not isinstance(raw, list):
        raise ValueError(f"参数 {key!r} 必须为压力窗口数组")
    return list(raw)


def _multifactor_spec_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "scheme_id": {"type": "string", "description": "方案唯一标识（如 mf_b2_capped_ew）。"},
            "name": {"type": "string", "description": "方案中文名称。"},
            "stage": {"type": "string", "default": "A", "description": "消融阶段标签（如 A/B/C）。"},
            "scoring_method": {
                "type": "string",
                "enum": ["rank", "zscore"],
                "default": "rank",
                "description": "横截面合成口径（默认 rank=[0,100] 百分位；可选 zscore 对照）。",
            },
            "components": {
                "type": "array",
                "minItems": 1,
                "description": "因子组分清单（打分/前端硬踢/单边扣分）。",
                "items": {
                    "type": "object",
                    "properties": {
                        "factor_id": {"type": "string", "description": "因子 ID。"},
                        "direction": {"type": "integer", "enum": [-1, 1], "default": 1, "description": "方向（+1 越大越好 / -1 越小越好）。"},
                        "weight": {"type": "number", "default": 1.0, "description": "简单比例权重（score 角色必填 > 0）。"},
                        "role": {
                            "type": "string",
                            "enum": ["score", "filter_drop", "penalty"],
                            "default": "score",
                            "description": "因子分工：score（参与打分）/ filter_drop（前端硬踢）/ penalty（单边只扣不加）。",
                        },
                        "cap_quantile": {"type": "number", "description": "可选头部截断分位（如 90.0 防价值陷阱 D10 折返）。"},
                        "tail_quantile": {"type": "number", "description": "排雷/扣分触发尾部分位（如 90.0 表示踢出/惩罚最差 10%）。"},
                        "penalty_points": {"type": "number", "default": 0.0, "description": "单边扣分值（penalty 角色生效，其余正常标的记 0 分）。"},
                        "label": {"type": "string", "description": "可选组分中文说明。"},
                    },
                    "required": ["factor_id"],
                },
            },
            "preprocess": {"type": "boolean", "default": True, "description": "是否对组分因子执行 3×MAD + 申万行业 + ln(总市值) OLS 中性化。"},
            "min_valid_score_factors": {"type": "integer", "minimum": 1, "description": "最少有效打分因子数（缺数保持 null 不填零）。"},
            "description": {"type": "string", "description": "可选方案中文说明与研究备注。"},
        },
        "required": ["scheme_id", "components"],
    }


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "quant_data_doctor",
            "description": "检查各标准化数据集的可用渠道、不可用原因、健康度与可选实时探测结果。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "probe": {
                        "type": "boolean",
                        "default": False,
                        "description": "是否对可用渠道执行轻量实时接口探测。",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_fetch_data",
            "description": "按 28 个标准化数据集只读查询 A 股行情、板块、资金流、龙虎榜、两融、大宗、财报及股东筹码数据（自动多源路由与健康降级，结果受条数上限保护并强制脱敏）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dataset": {
                        "type": "string",
                        "enum": list(DATASETS.keys()),
                        "description": "标准化数据集 ID（共 28 个，如 daily_bars、dragon_tiger、margin_trading、northbound_flow、southbound_flow、block_trades 等）。",
                    },
                    "shape": {
                        "type": "string",
                        "description": "可选查询方式校验（如 by_date、by_symbol、by_symbols、range、all、by_concept、dc_by_date）。",
                    },
                    "symbol": {"type": "string", "description": "可选单只证券或板块代码（如 600519.SH、886042.TI）。"},
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选证券或板块代码列表。",
                    },
                    "trade_date": {"type": "string", "description": "可选单日查询交易日 YYYY-MM-DD。"},
                    "start": {"type": "string", "description": "可选区间起始日 YYYY-MM-DD。"},
                    "end": {"type": "string", "description": "可选区间结束日 YYYY-MM-DD。"},
                    "fields": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选返回字段裁剪列表。",
                    },
                    "required_fields": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选渠道能力必需字段，用于自动跳过不提供该字段的源。",
                    },
                    "include_seats": {
                        "type": "boolean",
                        "description": "可选龙虎榜是否包含营业部买卖前五席位明细。",
                    },
                    "board_code": {"type": "string", "description": "可选板块代码（用于 concept_members）。"},
                    "board_type": {
                        "type": "string",
                        "enum": list(BOARD_TYPES),
                        "description": "可选板块类型：concept / industry / region / feature。",
                    },
                    "taxonomy": {
                        "type": "string",
                        "enum": list(TAXONOMIES),
                        "description": "可选板块分类体系：ths 或 dc。",
                    },
                    "pool_type": {
                        "type": "string",
                        "enum": list(LIMIT_POOL_TYPES),
                        "description": "可选涨跌停池类型：all / limit_up / limit_down / limit_break。",
                    },
                    "stage": {
                        "type": "string",
                        "enum": list(AUCTION_STAGES),
                        "description": "可选集合竞价阶段：final 或 live。",
                    },
                    "scope": {
                        "type": "string",
                        "enum": list(TOP10_SCOPES),
                        "description": "可选前十大股东范围：float 或 all。",
                    },
                    "window_days": {"type": "integer", "minimum": 1, "description": "可选回看/前瞻窗口天数。"},
                    "lookback_days": {"type": "integer", "minimum": 1, "description": "可选股东户数回看天数。"},
                    "max_wait_sec": {"type": "number", "minimum": 0, "description": "可选集合竞价轮询最大等待秒数。"},
                    "params": {"type": "object", "description": "可选额外数据集参数字典。"},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 50,
                        "description": "返回最大记录条数（1-200，默认 50）。",
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                        "description": "分页起始偏移（默认 0）。",
                    },
                },
                "required": ["dataset"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_list_strategies",
            "description": "列出已发现并校验通过的公开与私人可解释策略元信息及执行窗口。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "visibility": {
                        "type": "string",
                        "enum": ["public", "private"],
                        "description": "可选过滤：public 或 private。",
                    },
                    "confirm_window": {
                        "type": "string",
                        "enum": list(CONFIRM_WINDOWS),
                        "description": "可选按交易前复核窗口过滤（如 pre_open_auction、post_auction_0926、pre_close_1450、none）。",
                    },
                    "compact": {
                        "type": "boolean",
                        "default": False,
                        "description": "是否返回精简摘要（省略超长 params/description/factors/datasets，避免多策略列表被截断；默认 false）。",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_list_runs",
            "description": "只读列举不可变运行档案摘要（按归档时间降序）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string", "description": "可选策略编号过滤。"},
                    "stage": {
                        "type": "string",
                        "enum": ["draft", "confirm"],
                        "description": "可选阶段过滤：draft 或 confirm。",
                    },
                    "as_of_date": {"type": "string", "description": "可选业务日期 YYYY-MM-DD。"},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20,
                        "description": "返回最大条数（1-100）。",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_run_draft",
            "description": "执行策略 T 日盘后初选（draft）、不可变归档并可选导出离线脱敏研报（永不自动下单）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string", "description": "策略编号。"},
                    "as_of_date": {"type": "string", "description": "目标交易日 YYYY-MM-DD（默认当日）。"},
                    "params": {"type": "object", "description": "可选策略参数覆盖字典。"},
                    "retrospective": {"type": "boolean", "description": "可选显式指定是否为事后补查。"},
                    "scheduled": {"type": "boolean", "default": False, "description": "是否启用交易日历检查与定时防重认领。"},
                    "mark_account": {"type": "boolean", "default": True, "description": "若该策略版本已建前向模拟账户，是否用当日收盘日线执行盘后日切盯市。"},
                    "export_report": {"type": "boolean", "default": True, "description": "是否同时导出脱敏 HTML 研报与对话摘要。"},
                    "refresh_portal": {"type": "boolean", "default": True, "description": "完成后是否刷新模拟盘中心与全站根入口（默认 true；批量串行跑多策略时可传 false，全部结束后统一调用 quant_refresh_portal）。"},
                },
                "required": ["strategy_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_run_confirm",
            "description": "基于冻结初选名单执行交易前实时复核（confirm）、不可变归档、可选自动前向模拟推进并可选导出离线脱敏研报。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string", "description": "策略编号。"},
                    "as_of_date": {"type": "string", "description": "目标交易日 YYYY-MM-DD（默认当日）。"},
                    "draft_run_id": {"type": "string", "description": "可选显式指定的初选归档 run_id。"},
                    "params": {"type": "object", "description": "可选策略参数覆盖字典。"},
                    "retrospective": {"type": "boolean", "description": "可选显式指定是否为事后补查。"},
                    "scheduled": {"type": "boolean", "default": False, "description": "是否启用交易日历检查与定时防重认领。"},
                    "auto_sim": {"type": "boolean", "default": False, "description": "是否自动按策略退出检查卖出并按复核结果买入推进前向模拟账户（同 run_id 防重）。"},
                    "export_report": {"type": "boolean", "default": True, "description": "是否同时导出脱敏 HTML 研报与对话摘要。"},
                    "refresh_portal": {"type": "boolean", "default": True, "description": "完成后是否刷新模拟盘中心与全站根入口（默认 true；批量串行跑多策略时可传 false，全部结束后统一调用 quant_refresh_portal）。"},
                    "compact": {"type": "boolean", "default": False, "description": "是否返回精简载荷（仅裁剪返回体：sim.exit_advices 仅保留非 hold 明细并附 hold_count、sim.skipped_buys 摘要与原因计数、report 使用精简摘要，离线 HTML 研报与不可变 runs/ 归档保持完整不变；默认 false）。"},
                },
                "required": ["strategy_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_check_exit",
            "description": "对指定策略模拟账户当前持仓执行退出条件与 A 股 T+1 限卖检查（纯只读检查，不改写账本）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string", "description": "策略编号。"},
                    "strategy_version": {"type": "string", "description": "可选策略版本（默认取已注册当前版本）。"},
                    "as_of_date": {"type": "string", "description": "检查交易日 YYYY-MM-DD（默认当日）。"},
                    "params": {"type": "object", "description": "可选策略参数覆盖字典。"},
                },
                "required": ["strategy_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_list_accounts",
            "description": "列举全部已初始化的前向模拟账户摘要、最新净值收益率与工作区 [account] 默认配置。",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_show_account",
            "description": "查看指定策略版本前向模拟账户状态、持仓、净值曲线与最近事件流水。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string", "description": "策略编号。"},
                    "strategy_version": {"type": "string", "description": "可选策略版本（默认取当前版本）。"},
                    "events_limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20,
                        "description": "返回最近流水最大条数（1-100）。",
                    },
                },
                "required": ["strategy_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_init_account",
            "description": "为指定策略版本初始化专属前向模拟账户，支持覆盖 [account] 默认资金与费率；禁止覆盖已有老账户。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string", "description": "策略编号。"},
                    "strategy_version": {"type": "string", "description": "可选策略版本（默认取当前版本）。"},
                    "initial_cash_cents": {"type": "integer", "minimum": 1, "description": "覆盖初始本金（整数分）。"},
                    "initial_cash_yuan": {"type": "number", "exclusiveMinimum": 0, "description": "覆盖初始本金（元，与 initial_cash_cents 互斥）。"},
                    "commission_rate_bps": {"type": "number", "minimum": 0, "description": "覆盖双边佣金费率（bps，默认 1.0）。"},
                    "min_commission_cents": {"type": "integer", "minimum": 0, "description": "覆盖最低佣金（整数分，默认 500）。"},
                    "stamp_tax_sell_bps": {"type": "number", "minimum": 0, "description": "覆盖卖出印花税（bps，默认 5.0）。"},
                    "slippage_bps": {"type": "number", "minimum": 0, "description": "覆盖双边滑点（bps，默认 10.0）。"},
                    "trading_day": {"type": "string", "description": "可选初始建账交易日 YYYY-MM-DD。"},
                },
                "required": ["strategy_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_mark_account",
            "description": "使用当日正式收盘日线对模拟账户执行盘后日切盯市，解锁 T+1 并写入 nav_history.jsonl。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string", "description": "策略编号。"},
                    "strategy_version": {"type": "string", "description": "可选策略版本（默认取当前版本）。"},
                    "as_of_date": {"type": "string", "description": "盯市交易日 YYYY-MM-DD（默认当日）。"},
                    "refresh_portal": {"type": "boolean", "default": True, "description": "盯市后是否刷新模拟盘中心与全站根入口（默认 true）。"},
                },
                "required": ["strategy_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_update_history",
            "description": "盘后拉取扶摇 10 日增量日线与复权事件更新本地 Parquet 历史库（盘中禁止写入未收盘数据，支持定时日历跳过与防重认领）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "as_of_date": {"type": "string", "description": "目标交易日 YYYY-MM-DD（默认当日）。"},
                    "scheduled": {"type": "boolean", "default": False, "description": "是否启用交易日历检查与防重认领。"},
                    "check_calendar": {"type": "boolean", "default": True, "description": "定时模式下是否核验 A 股交易日历。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_review_run",
            "description": "对冻结原名单归档执行 T+N 价格与买入条件触发观察复盘（不改写原名单、不混入扣费模拟账户）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string", "description": "原运行归档 run_id。"},
                    "as_of_date": {"type": "string", "description": "复盘截止日 YYYY-MM-DD（默认当日）。"},
                    "horizons": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "观察窗口交易日数，默认 [1, 3, 5]。",
                    },
                },
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_export_report",
            "description": "仅从已保存归档与账本快照导出离线单文件脱敏 HTML 研报与对话框中文结论。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string", "description": "目标归档 run_id。"},
                    "prior_run_id": {"type": "string", "description": "可选显式指定关联的原名单复盘 run_id。"},
                    "include_account": {"type": "boolean", "default": True, "description": "是否关联模拟账本收益摘要（默认脱敏绝对资金额）。"},
                },
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_export_public_site",
            "description": "将多期脱敏战绩与公开单期研报导出至独立静态展示站目录（默认仅导出公开策略，强制隐藏个人资金绝对额与凭据路径，可选本地提交绝不推送）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "可选静态站标题。"},
                    "include_private_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选私仓策略白名单（仅导出脱敏收益曲线与汇总，严格隐藏源码、参数与绝对金额）。",
                    },
                    "base_url": {"type": "string", "description": "可选静态站点基址路径。"},
                    "commit": {
                        "type": "boolean",
                        "default": False,
                        "description": "是否在独立静态站仓库执行本地 Git 提交（绝不推送远程）。",
                    },
                    "commit_message": {"type": "string", "description": "可选本地提交说明。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_generate_schedule",
            "description": "枚举各策略声明的定时执行窗口与盘后增量/云端同步规格，并生成可移植的 Windows PowerShell 或 Linux/macOS crontab 脚本（仅返回内容，不自动修改系统计划任务）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string", "description": "可选指定策略编号。"},
                    "include_history_update": {"type": "boolean", "description": "是否包含 16:05 本地日线增量更新任务（未指定 strategy_id 时默认包含）。"},
                    "auto_sim": {"type": "boolean", "default": True, "description": "confirm 定时任务是否附带 --auto-sim 开关。"},
                    "platform": {"type": "string", "enum": ["windows", "linux"], "default": "windows", "description": "目标定时任务平台：windows（任务计划程序 PowerShell）或 linux（crontab）。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_run_backtest",
            "description": "运行严格 PIT 历史回测（strategy 精确复用现役策略钩子，或 panel 使用 Polars + Rust C-ABI 高速核；支持 async_job=true 非阻塞后台运行，绝不污染前向模拟账本）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["strategy", "panel"], "default": "panel", "description": "回测模式：strategy 或 panel。"},
                    "strategy_id": {"type": "string", "description": "strategy 模式下必填的策略编号；panel 模式下可选指定支持向量化的策略编号（如 demo_momentum_liquid、buffered_panel 或自定义含 build_vectorized_signals 的策略）。"},
                    "start_date": {"type": "string", "description": "回测起始日 YYYY-MM-DD。"},
                    "end_date": {"type": "string", "description": "回测结束日 YYYY-MM-DD。"},
                    "backend": {"type": "string", "enum": ["auto", "rust", "python"], "default": "auto", "description": "panel 模式撮合核后端。"},
                    "execution_price_mode": {"type": "string", "enum": ["open", "close"], "description": "撮合价口径。"},
                    "rebalance_every_n_days": {"type": "integer", "minimum": 1, "maximum": 60, "description": "调仓间隔交易日数。"},
                    "params": {"type": "object", "description": "可选参数覆盖字典。"},
                    "carry_pending_sells": {"type": "boolean", "default": True, "description": "是否启用跌停/停牌卖单跨日顺延自动重挂（默认 true）。"},
                    "financial_restatement_cooldown_days": {"type": "integer", "minimum": 0, "maximum": 3650, "description": "财务重述公告后禁止新开仓冷静期自然日数（未传时读取策略配置，未配置为 0；传 0 显式关闭；不影响持有与卖出）。"},
                    "max_daily_amount_participation_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100, "description": "可选单笔买入金额占标的当日成交额上限百分比（如 2.0 表示 2%；超出按整手缩量，不足最低股数拒单；默认不启用）。"},
                    "save": {"type": "boolean", "default": False, "description": "是否保存结果至回测目录。"},
                    "async_job": {"type": "boolean", "default": False, "description": "是否作为独立后台子进程异步启动并立即返回 job_id（避免长回测阻塞 STDIO MCP；后续通过 quant_list_backtests 查询进度或取消）。"},
                },
                "required": ["start_date", "end_date"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_list_backtests",
            "description": "列举已保存的历史回测归档摘要及 Rust C-ABI 加速核就绪状态；同时支持按 job_id 查询、列举或取消后台异步回测任务。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20, "description": "返回最大条数。"},
                    "job_id": {"type": "string", "description": "可选查询单个后台异步回测任务的状态、实时进度与结果摘要。"},
                    "include_jobs": {"type": "boolean", "default": False, "description": "是否在返回列表中附带后台异步回测任务清单。"},
                    "cancel_job_id": {"type": "string", "description": "可选取消指定运行中的后台异步回测任务 ID。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_collect_news",
            "description": "增量采集巨潮公告/扶摇快讯专题/Tushare长文并执行规则情绪打分与本地 SQLite 归档。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sources": {"type": "array", "items": {"type": "string"}, "description": "新闻来源列表，默认 cninfo/fuyao_flash/fuyao_topic。"},
                    "symbol": {"type": "string", "description": "可选股票代码过滤。"},
                    "start_date": {"type": "string", "description": "可选起始日 YYYY-MM-DD。"},
                    "end_date": {"type": "string", "description": "可选结束日 YYYY-MM-DD。"},
                    "persist": {"type": "boolean", "default": True, "description": "是否写入本地 SQLite 归档。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_news_brief",
            "description": "从本地新闻/公告归档查询（支持严格 PIT 过滤）并生成脱敏中文情绪简报。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "可选股票代码。"},
                    "as_of_date": {"type": "string", "description": "可选 PIT 截止交易日 YYYY-MM-DD。"},
                    "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral", "unknown"], "description": "可选情绪过滤。"},
                    "keyword": {"type": "string", "description": "可选关键词过滤。"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 30, "description": "最多返回条数。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_channels_doctor",
            "description": "检查 Telegram / 企业微信 / Apprise 消息通道配置与凭据就绪状态（绝不泄露凭据）。",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_send_notification",
            "description": "通过指定消息通道发送强制脱敏与 SQLite 幂等防重通知（支持 dry_run 预检）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "enum": ["telegram", "wecom_webhook", "wecom_app", "apprise"], "description": "目标通道。"},
                    "text": {"type": "string", "description": "正文内容（与 run_id 互斥）。"},
                    "run_id": {"type": "string", "description": "从已归档运行生成脱敏摘要发送。"},
                    "title": {"type": "string", "description": "可选标题。"},
                    "trading_day": {"type": "string", "description": "防重账本交易日 YYYY-MM-DD。"},
                    "stage": {"type": "string", "description": "防重账本阶段键。"},
                    "dry_run": {"type": "boolean", "default": False, "description": "仅脱敏预检与防重查重，不实际外发。"},
                    "force": {"type": "boolean", "default": False, "description": "强制覆盖已有防重记录重发。"},
                },
                "required": ["channel"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_research_mine",
            "description": "在隔离研究目录运行严格时序 Train/Valid/Test(OOS) 自动因子挖掘与多重检验防过拟合筛选（绝不自动覆写公开/私人因子与策略）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "可选历史窗口起始日 YYYY-MM-DD。"},
                    "end_date": {"type": "string", "description": "可选历史窗口结束日 YYYY-MM-DD。"},
                    "forward_horizon": {"type": "integer", "minimum": 1, "maximum": 60, "default": 5, "description": "前向收益评估周期（交易日）。"},
                    "max_trials": {"type": "integer", "minimum": 1, "maximum": 50, "default": 12, "description": "最大尝试候选因子数量。"},
                    "backend": {"type": "string", "enum": ["auto", "rust", "python"], "default": "auto", "description": "OOS 扣费回测核后端。"},
                    "save": {"type": "boolean", "default": True, "description": "是否落盘全部实验日志与通过闸门草稿至研究隔离区。"},
                    "export_drafts": {"type": "boolean", "default": True, "description": "是否为通过全部 OOS 闸门的因子导出人类可审阅草稿。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_research_experiments",
            "description": "只读列举自动因子挖掘全量实验留痕（含失败记录）、单因子七步研究档案、多因子合成研究档案、挖掘轮次、赛马报告，以及可选查询/取消后台单因子（fsjob_）或多因子（mfjob_）研究任务。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["all", "single", "multifactor"],
                        "default": "all",
                        "description": "研究类别过滤（all=全部 / single=单因子与挖掘 / multifactor=多因子合成研究，默认 all 保持向后兼容）。",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20, "description": "返回最大条数。"},
                    "factor_id": {"type": "string", "description": "可选按因子 ID 过滤单因子研究、实验记录及包含该因子的多因子方案。"},
                    "scheme_id": {"type": "string", "description": "可选按方案 ID 过滤多因子研究档案。"},
                    "stage": {"type": "string", "description": "可选按消融阶段（如 A/B/C）过滤多因子研究档案。"},
                    "verdict": {
                        "type": "string",
                        "enum": ["pass", "filter_only", "watch", "reject", "unrated"],
                        "description": "可选按定性评级过滤单因子或多因子研究档案。",
                    },
                    "job_id": {"type": "string", "description": "可选查询单个后台异步研究任务（支持 fsjob_ 与 mfjob_）的状态、实时进度与结果摘要。"},
                    "include_jobs": {"type": "boolean", "default": False, "description": "是否在返回中附带后台单因子/多因子研究任务清单。"},
                    "cancel_job_id": {"type": "string", "description": "可选取消指定运行中的后台研究任务 ID（支持 fsjob_ 与 mfjob_）。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_research_arena_forward",
            "description": "只读执行多策略与 AI 独立前向模拟账户同场赛马对比（共同窗口对齐、两本账分栏、强制脱敏个人资金绝对额）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_ids": {"type": "array", "items": {"type": "string"}, "description": "可选策略编号过滤列表。"},
                    "start_date": {"type": "string", "description": "可选对比起始日 YYYY-MM-DD。"},
                    "end_date": {"type": "string", "description": "可选对比结束日 YYYY-MM-DD。"},
                    "save": {"type": "boolean", "default": False, "description": "是否保存脱敏赛马报告至研究隔离区。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_research_factor_study",
            "description": "按标准初池与严格防泄漏口径运行单因子七步研究（3×MAD+申万行业/市值中性化、IC衰减与分年拆解、5/10分组单调性、Top-N/Buffer 1x/2x滑点扣费回测、相关性排重与四档定性），默认自动导出单文件离线 HTML 复盘报告并刷新总索引 data/research/reports/index.html；12年全库约需3分钟，建议设 async_job=true 后台运行并用 quant_research_experiments(job_id=...) 追踪。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "factor_id": {"type": "string", "description": "待评估因子 ID（如 turnover_mean_20d、ma60_bias、pead_profit_accel 等）。"},
                    "start_date": {"type": "string", "default": "2015-01-01", "description": "研究起始日 YYYY-MM-DD。"},
                    "end_date": {"type": "string", "description": "研究结束日 YYYY-MM-DD（省略时自动对齐本地历史库最新交易日）。"},
                    "train_end": {"type": "string", "default": "2020-12-31", "description": "Train 结束日 YYYY-MM-DD。"},
                    "valid_end": {"type": "string", "default": "2023-12-31", "description": "Valid 结束日 YYYY-MM-DD。"},
                    "top_n": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50, "description": "目标持仓数 Top N（默认 50）。"},
                    "buffer_size": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 150, "description": "缓冲区大小 Buffer M（默认 150）。"},
                    "max_per_industry": {"type": "integer", "minimum": 0, "maximum": 500, "default": 0, "description": "单行业上限只数（0=不限行业）。"},
                    "rebalance_every_n_days": {"type": "integer", "minimum": 1, "maximum": 60, "default": 1, "description": "调仓信号间隔交易日数。"},
                    "attach_datasets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选显式附加扩展 PIT 辅助表（默认按因子依赖自动挂载）。",
                    },
                    "preprocess": {"type": "boolean", "default": True, "description": "是否执行 3×MAD + 申万一级行业 + ln(总市值) 中性化与 Z-Score。"},
                    "run_backtest": {"type": "boolean", "default": True, "description": "是否运行第 7 步 Top-N/Buffer 扣费回测。"},
                    "direction_override": {"type": "integer", "enum": [-1, 1], "description": "可选固定方向（默认由 Train 盲定）。"},
                    "backend": {"type": "string", "enum": ["auto", "rust", "python"], "default": "auto", "description": "回测核后端。"},
                    "anchor_factors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选已留存主因子对照池（默认 ['turnover_mean_20d']）。",
                    },
                    "compare_top_n": {"type": "integer", "minimum": 1, "maximum": 500, "description": "可选附跑组合执行档位邻域对照 Top N（如 30）。"},
                    "compare_buffer_size": {"type": "integer", "minimum": 1, "maximum": 1000, "description": "可选对照档位 Buffer M（如 100）。"},
                    "orth_against_anchors": {"type": "boolean", "default": False, "description": "是否计算相对主因子池顺序正交化后的残差增量 OOS IC。"},
                    "run_random_baseline": {"type": "boolean", "default": False, "description": "是否附跑固定风控随机选股对照基线。"},
                    "random_baseline_trials": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20, "description": "随机选股对照试验次数。"},
                    "save": {"type": "boolean", "default": True, "description": "是否不可变落盘至隔离研究区并登记 SQLite。"},
                    "export_report": {"type": "boolean", "default": True, "description": "研究完成后是否自动导出离线脱敏单因子复盘 HTML 报告并刷新总索引 index.html。"},
                    "compare_study_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "导出报告时可选附带的参数邻域对照 study_id 列表。",
                    },
                    "async_job": {"type": "boolean", "default": False, "description": "是否作为独立后台子进程异步启动并立即返回 job_id（防长周期研究阻塞超时）。"},
                },
                "required": ["factor_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_research_factor_report",
            "description": "只读加载已落盘的单因子研究档案（study_id）或自动挖掘实验（experiment_id）或指定因子的最新研究记录（factor_id），秒级导出零外链离线脱敏 HTML 单因子复盘报告并自动刷新总索引页 data/research/reports/index.html；不传 study_id/experiment_id/factor_id（或设 rebuild_index=true）时无参数一键重刷总索引页，支持 backfill_missing=true 零重算补导历史缺失的 HTML 报告。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "study_id": {"type": "string", "description": "已落盘单因子七步研究档案 ID（study_...）。"},
                    "experiment_id": {"type": "string", "description": "已落盘自动挖掘实验档案 ID（exp_...）。"},
                    "factor_id": {"type": "string", "description": "可选按因子 ID 自动选取最新一条已落盘档案（未传 study_id/experiment_id 时生效）。"},
                    "compare_study_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选同族参数邻域对照 study_id 列表（零重算横向对比）。",
                    },
                    "overwrite": {"type": "boolean", "default": False, "description": "是否允许覆盖同名报告文件（默认自动递增 _r2.html；与 backfill_missing=true 联用时按最新模板批量原位重导全部历史报告）。"},
                    "rebuild_index": {"type": "boolean", "default": False, "description": "是否一键重刷因子总索引页 data/research/reports/index.html（无目标 ID 时默认执行）。"},
                    "backfill_missing": {"type": "boolean", "default": False, "description": "刷新总索引前是否为研究库中已有 JSON 零重算补导离线复盘报告（与 overwrite=true 联用时一并原位覆盖重导全部既有历史报告）。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_research_multifactor_study",
            "description": "按标准 PIT 初池运行原生多因子合成研究（Rank [0,100] / Z-Score 合成、cap_quantile 头部截断、filter_drop 前端硬踢与 penalty 单边扣分、A/B/C 消融×调仓频率网格、严格样本内盲选冻结主方案、无行业上限水分对照、持仓只数邻域与同初池随机选股基线），自动隔离落盘 JSON、登记 SQLite 并导出离线 HTML 报告与总索引；长周期建议设 async_job=true 后台运行并用 quant_research_experiments(job_id=...) 追踪。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "primary_spec": _multifactor_spec_schema(),
                    "ablation_specs": {
                        "type": "array",
                        "items": _multifactor_spec_schema(),
                        "description": "可选多组消融对照方案规格（共享同一次 12 年初池与基础因子预处理，样本内按确定性规则盲选冻结主方案）。",
                    },
                    "start_date": {"type": "string", "default": "2015-01-01", "description": "研究起始日 YYYY-MM-DD。"},
                    "end_date": {"type": "string", "description": "研究结束日 YYYY-MM-DD（省略时自动对齐本地历史库最新交易日）。"},
                    "train_end": {"type": "string", "default": "2020-12-31", "description": "Train 结束日 YYYY-MM-DD。"},
                    "valid_end": {"type": "string", "default": "2023-12-31", "description": "Valid 结束日 YYYY-MM-DD。"},
                    "rebalance_freqs": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": 60},
                        "default": [1, 5, 10, 20],
                        "description": "调仓频率网格（交易日间隔列表，默认 [1, 5, 10, 20]）。",
                    },
                    "top_n": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50, "description": "目标持仓只数 Top N（默认 50）。"},
                    "buffer_size": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 150, "description": "缓冲区大小 Buffer M（默认 150）。"},
                    "max_per_industry": {"type": "integer", "minimum": 0, "maximum": 500, "default": 10, "description": "单申万一级行业只数上限（默认 10 即 20%；0=不限）。"},
                    "execution_price_mode": {"type": "string", "enum": ["open", "close"], "default": "open", "description": "撮合价口径（默认 open 次日开盘价）。"},
                    "compare_uncapped_industry": {"type": "boolean", "default": True, "description": "是否附跑 max_per_industry=0 无行业上限对照以量化行业集中度水分。"},
                    "neighbor_top_ns": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": 500},
                        "description": "可选持仓只数邻域对照列表（如 [20, 30, 50]，同步按比例缩放 Buffer 与单行业上限）。",
                    },
                    "stress_windows": {
                        "type": "array",
                        "description": "可选极端压力窗口列表（每项为 {name, start_date, end_date} 或 [name, start_date, end_date]，默认含 2024.01-02 踩踏期等）。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "start_date": {"type": "string"},
                                "end_date": {"type": "string"},
                            },
                            "required": ["name", "start_date", "end_date"],
                        },
                    },
                    "attach_datasets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选显式附加扩展 PIT 辅助表（默认按全部组分因子依赖自动挂载）。",
                    },
                    "run_backtest": {"type": "boolean", "default": True, "description": "是否运行扣费组合回测与消融/调仓频率横评。"},
                    "backend": {"type": "string", "enum": ["auto", "rust", "python"], "default": "auto", "description": "回测核后端。"},
                    "initial_cash_yuan": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "可选覆盖组合回测初始资金（元，默认读取工作区 [account].initial_cash_cents，未配置时回退 100 万元；脱敏报告自动剥离绝对金额）。",
                    },
                    "run_random_baseline": {"type": "boolean", "default": False, "description": "是否对冻结主方案运行同初池固定规则随机选股对照基线。"},
                    "random_baseline_trials": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20, "description": "随机选股对照试验次数。"},
                    "save": {"type": "boolean", "default": True, "description": "是否不可变落盘至隔离研究区并登记 SQLite multifactor_studies 表。"},
                    "export_report": {"type": "boolean", "default": True, "description": "研究完成后是否自动导出离线脱敏多因子 HTML 报告并刷新总索引。"},
                    "async_job": {"type": "boolean", "default": False, "description": "是否作为独立后台子进程（mfjob_...）异步启动并立即返回 job_id。"},
                },
                "required": ["primary_spec"],
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_research_multifactor_report",
            "description": "只读加载已落盘多因子研究档案（study_id 或 scheme_id），秒级导出零外链离线脱敏 HTML 多因子报告并自动刷新总索引 data/research/multifactor_reports/index.html；不传 study_id/scheme_id（或设 rebuild_index=true）时一键重刷总索引，支持 backfill_missing=true 零重算补导缺失报告。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "study_id": {"type": "string", "description": "已落盘多因子研究档案 ID（mfstudy_...）。"},
                    "scheme_id": {"type": "string", "description": "可选按多因子方案 ID 自动选取最新一条已落盘档案（未传 study_id 时生效）。"},
                    "overwrite": {"type": "boolean", "default": False, "description": "是否允许覆盖同名报告文件（默认自动递增 _r2.html；与 backfill_missing=true 联用时原位重导全部存量报告）。"},
                    "rebuild_index": {"type": "boolean", "default": False, "description": "是否一键重刷多因子总索引页 data/research/multifactor_reports/index.html（无目标 ID 时默认执行）。"},
                    "backfill_missing": {"type": "boolean", "default": False, "description": "刷新总索引前是否为多因子研究库中已有 JSON 零重算补导离线 HTML 报告。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_backtest_report",
            "description": "只读加载已落盘策略历史回测 bt_*.json，秒级导出零外链离线脱敏 HTML 复盘报告并自动刷新主入口一「历史回测中心」data/backtests/index.html 与根入口 index.html；不传 backtest_id/strategy_id 时一键刷新历史回测中心，支持 backfill_missing=true 零重算批量补导全部历史 bt_*.json。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "backtest_id": {"type": "string", "description": "已落盘历史回测 ID（bt_...）。"},
                    "strategy_id": {"type": "string", "description": "可选按策略编号自动选取最新一份已落盘历史回测（与 backtest_id 互斥）。"},
                    "overwrite": {"type": "boolean", "default": False, "description": "是否允许原位覆盖既有 HTML 报告（与 backfill_missing=true 联用时按最新模板批量重导全部 bt_*.json）。"},
                    "backfill_missing": {"type": "boolean", "default": False, "description": "是否为历史回测库中缺失 HTML 的全部 bt_*.json 执行零重算批量补导。"},
                    "rebuild_hub": {"type": "boolean", "default": True, "description": "导出单份报告后是否自动刷新历史回测中心与根入口（默认 true）。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "quant_refresh_portal",
            "description": "零重算一键重建全站双主入口离线报告体系：补导历史 bt_*.json 复盘报告、同步多因子分类下挂的单因子/多因子子索引、刷新全部现役账户的第二层单策略累计模拟盘报告、刷新主入口一（历史回测中心）、主入口二（模拟盘中心）与根目录总入口 index.html。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "backfill_backtests": {"type": "boolean", "default": True, "description": "是否为缺失 HTML 的历史 bt_*.json 自动零重算补导复盘报告（默认 true）。"},
                    "overwrite_backtests": {"type": "boolean", "default": False, "description": "是否对既有策略回测 HTML 执行原位重导（默认 false）。"},
                    "refresh_research_indexes": {"type": "boolean", "default": True, "description": "是否同步刷新单因子体检总索引与多因子研究总索引（默认 true）。"},
                },
                "additionalProperties": False,
            },
        },
    ]


class QuantMCPServer:
    """无状态 JSON-RPC 2.0 MCP 调度器（工具输出自动剥离本机路径与凭据）。"""

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        settings: Settings | None = None,
        fetcher: Callable[..., DataResult] | None = None,
        history_downloader: Callable[[str, Path], int | None] | None = None,
        strategy_registry: StrategyRegistry | None = None,
        now_provider: Callable[[], datetime] | None = None,
        source_root: str | Path | None = None,
    ) -> None:
        self._root = root
        self._settings = settings
        self._fetcher = fetcher
        self._history_downloader = history_downloader
        self._strategy_registry = strategy_registry
        self._now_provider = now_provider
        self._source_root = Path(source_root).resolve() if source_root is not None else SOURCE_ROOT
        self._source_snapshot = _snapshot_source_tree(self._source_root)
        self._tools = _tool_definitions()
        self._tool_props: dict[str, set[str]] = {
            t["name"]: set((t.get("inputSchema") or {}).get("properties", {}).keys())
            for t in self._tools
        }
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "quant_data_doctor": self._handle_data_doctor,
            "quant_fetch_data": self._handle_fetch_data,
            "quant_list_strategies": self._handle_list_strategies,
            "quant_list_runs": self._handle_list_runs,
            "quant_run_draft": self._handle_run_draft,
            "quant_run_confirm": self._handle_run_confirm,
            "quant_check_exit": self._handle_check_exit,
            "quant_list_accounts": self._handle_list_accounts,
            "quant_show_account": self._handle_show_account,
            "quant_init_account": self._handle_init_account,
            "quant_mark_account": self._handle_mark_account,
            "quant_update_history": self._handle_update_history,
            "quant_review_run": self._handle_review_run,
            "quant_export_report": self._handle_export_report,
            "quant_export_public_site": self._handle_export_public_site,
            "quant_generate_schedule": self._handle_generate_schedule,
            "quant_run_backtest": self._handle_run_backtest,
            "quant_list_backtests": self._handle_list_backtests,
            "quant_backtest_report": self._handle_backtest_report,
            "quant_refresh_portal": self._handle_refresh_portal,
            "quant_collect_news": self._handle_collect_news,
            "quant_news_brief": self._handle_news_brief,
            "quant_channels_doctor": self._handle_channels_doctor,
            "quant_send_notification": self._handle_send_notification,
            "quant_research_mine": self._handle_research_mine,
            "quant_research_experiments": self._handle_research_experiments,
            "quant_research_arena_forward": self._handle_research_arena_forward,
            "quant_research_factor_study": self._handle_research_factor_study,
            "quant_research_factor_report": self._handle_research_factor_report,
            "quant_research_multifactor_study": self._handle_research_multifactor_study,
            "quant_research_multifactor_report": self._handle_research_multifactor_report,
        }

    def _current_now(self) -> datetime | None:
        return self._now_provider() if self._now_provider is not None else None

    def _resolve_settings(self) -> Settings:
        if self._settings is not None:
            return self._settings
        return load_settings(self._root)

    def _sanitize_ctx(self, settings: Settings | None) -> SanitizeContext:
        return build_sanitize_context(settings)

    def _build_stale_warning(self) -> dict[str, Any] | None:
        if not self._source_root.is_dir():
            return None
        current = _snapshot_source_tree(self._source_root)
        changed = _diff_source_snapshot(self._source_snapshot, current)
        if not changed:
            return None
        shown = changed[:_MAX_STALE_FILES_REPORTED]
        suffix = f" 等共 {len(changed)} 个文件" if len(changed) > len(shown) else f"（共 {len(changed)} 个文件）"
        return {
            "stale": True,
            "changed_files_count": len(changed),
            "changed_files": shown,
            "message": (
                f"检测到源码仓库自 quant-local MCP 启动后已变更：{', '.join(shown)}{suffix}。"
                "当前常驻进程仍运行旧版内存代码，请重载 quant-local MCP 或重启宿主后再执行依赖新代码的任务。"
            ),
        }

    def _clean_mcp_payload(self, payload: Any, settings: Settings | None) -> Any:
        safe = _json_safe(payload)
        if isinstance(safe, dict):
            for k in (
                "health_file",
                "html_path",
                "index_html_path",
                "hub_html_path",
                "portal_html_path",
                "backtest_hub_html_path",
                "dashboard_html_path",
            ):
                safe.pop(k, None)
            rep = safe.get("report")
            if isinstance(rep, dict):
                rep.pop("html_path", None)
                rep.pop("index_html_path", None)
                rep.pop("hub_html_path", None)
        return sanitize_data(safe, self._sanitize_ctx(settings))

    def _handle_data_doctor(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        probe = _optional_bool(args, "probe", False)
        return run_data_doctor(settings, probe=probe), settings

    def _handle_fetch_data(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        dataset = _require_str(args, "dataset")
        shape = _optional_str(args, "shape")
        symbol = _optional_str(args, "symbol")
        symbols = _optional_str_list(args, "symbols")
        trade_date = _optional_iso_date(args, "trade_date")
        start = _optional_iso_date(args, "start")
        end = _optional_iso_date(args, "end")
        fields = _optional_str_list(args, "fields")
        required_fields = _optional_str_list(args, "required_fields")
        include_seats = _optional_tribool(args, "include_seats")
        board_code = _optional_str(args, "board_code")
        board_type = _optional_str(args, "board_type")
        taxonomy = _optional_str(args, "taxonomy")
        pool_type = _optional_str(args, "pool_type")
        stage = _optional_str(args, "stage")
        scope = _optional_str(args, "scope")
        window_days = _optional_int(args, "window_days", minimum=1)
        lookback_days = _optional_int(args, "lookback_days", minimum=1)
        max_wait_sec = _optional_number(args, "max_wait_sec", minimum=0.0)
        extra_params = _optional_dict(args, "params")
        limit = _clamp_int(args.get("limit"), default=50, minimum=1, maximum=200)
        offset = _optional_int(args, "offset", minimum=0) or 0
        res = execute_fetch_data(
            settings,
            dataset,
            shape=shape,
            symbol=symbol,
            symbols=symbols,
            trade_date=trade_date,
            start=start,
            end=end,
            fields=fields,
            required_fields=required_fields,
            include_seats=include_seats,
            board_code=board_code,
            board_type=board_type,
            taxonomy=taxonomy,
            pool_type=pool_type,
            stage=stage,
            scope=scope,
            window_days=window_days,
            lookback_days=lookback_days,
            max_wait_sec=max_wait_sec,
            extra_params=extra_params,
            limit=limit,
            offset=offset,
            fetcher=self._fetcher,
        )
        return res, settings

    def _handle_list_strategies(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        vis = _optional_str(args, "visibility")
        if vis is not None and vis not in ("public", "private"):
            raise ValueError(f"visibility 必须为 'public' 或 'private': {vis!r}")
        confirm_window = _optional_str(args, "confirm_window")
        if confirm_window is not None and confirm_window not in CONFIRM_WINDOWS:
            raise ValueError(f"confirm_window 必须为 {CONFIRM_WINDOWS} 之一: {confirm_window!r}")
        compact = _optional_bool(args, "compact", False)
        items = list_strategy_summaries(
            settings,
            visibility=vis,
            confirm_window=confirm_window,
            compact=compact,
            include_path=False,
            strategy_registry=self._strategy_registry,
        )
        return {"strategies": items, "count": len(items)}, settings

    def _handle_list_runs(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_id = _optional_str(args, "strategy_id")
        stage = _optional_str(args, "stage")
        as_of_date = _optional_iso_date(args, "as_of_date")
        limit = _clamp_int(args.get("limit"), default=20, minimum=1, maximum=100)
        runs = list_runs(settings, strategy_id=strategy_id, stage=stage, as_of_date=as_of_date)
        return {"runs": runs[:limit], "total_matched": len(runs)}, settings

    def _handle_run_draft(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_id = _require_str(args, "strategy_id")
        as_of_date = _optional_iso_date(args, "as_of_date")
        params = _optional_dict(args, "params")
        retrospective = _optional_tribool(args, "retrospective")
        scheduled = _optional_bool(args, "scheduled", False)
        mark_account = _optional_bool(args, "mark_account", True)
        do_export = _optional_bool(args, "export_report", True)
        refresh_portal = _optional_bool(args, "refresh_portal", True)
        res = execute_draft(
            settings,
            strategy_id,
            as_of_date,
            param_overrides=params,
            retrospective=retrospective,
            scheduled=scheduled,
            mark_account=mark_account,
            export_html=do_export,
            refresh_portal=refresh_portal,
            strategy_registry=self._strategy_registry,
            fetcher=self._fetcher,
            now=self._current_now(),
        )
        return res, settings

    def _handle_run_confirm(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_id = _require_str(args, "strategy_id")
        as_of_date = _optional_iso_date(args, "as_of_date")
        draft_run_id = _optional_str(args, "draft_run_id")
        params = _optional_dict(args, "params")
        retrospective = _optional_tribool(args, "retrospective")
        scheduled = _optional_bool(args, "scheduled", False)
        auto_sim = _optional_bool(args, "auto_sim", False)
        do_export = _optional_bool(args, "export_report", True)
        refresh_portal = _optional_bool(args, "refresh_portal", True)
        compact = _optional_bool(args, "compact", False)
        res = execute_confirm(
            settings,
            strategy_id,
            as_of_date,
            draft_run_id=draft_run_id,
            param_overrides=params,
            retrospective=retrospective,
            scheduled=scheduled,
            auto_sim=auto_sim,
            export_html=do_export,
            refresh_portal=refresh_portal,
            compact=compact,
            strategy_registry=self._strategy_registry,
            fetcher=self._fetcher,
            now=self._current_now(),
        )
        return res, settings

    def _handle_check_exit(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_id = _require_str(args, "strategy_id")
        strategy_version = _optional_str(args, "strategy_version")
        as_of_date = _optional_iso_date(args, "as_of_date")
        params = _optional_dict(args, "params")
        res = execute_check_exit(
            settings,
            strategy_id,
            as_of_date,
            strategy_version=strategy_version,
            param_overrides=params,
            strategy_registry=self._strategy_registry,
            fetcher=self._fetcher,
            now=self._current_now(),
        )
        return res, settings

    def _handle_list_accounts(self, _args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        return execute_account_list(settings), settings

    def _handle_show_account(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_id = _require_str(args, "strategy_id")
        strategy_version = _optional_str(args, "strategy_version")
        events_limit = _clamp_int(args.get("events_limit"), default=20, minimum=1, maximum=100)
        res = execute_account_show(
            settings,
            strategy_id,
            strategy_version=strategy_version,
            events_limit=events_limit,
            strategy_registry=self._strategy_registry,
        )
        return res, settings

    def _handle_init_account(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_id = _require_str(args, "strategy_id")
        strategy_version = _optional_str(args, "strategy_version")
        initial_cash_cents = _optional_int(args, "initial_cash_cents", minimum=1)
        initial_cash_yuan = _optional_number(args, "initial_cash_yuan")
        commission_rate_bps = _optional_number(args, "commission_rate_bps", minimum=0.0)
        min_commission_cents = _optional_int(args, "min_commission_cents", minimum=0)
        stamp_tax_sell_bps = _optional_number(args, "stamp_tax_sell_bps", minimum=0.0)
        slippage_bps = _optional_number(args, "slippage_bps", minimum=0.0)
        trading_day = _optional_iso_date(args, "trading_day")
        res = execute_account_init(
            settings,
            strategy_id,
            strategy_version=strategy_version,
            initial_cash_cents=initial_cash_cents,
            initial_cash_yuan=initial_cash_yuan,
            commission_rate_bps=commission_rate_bps,
            min_commission_cents=min_commission_cents,
            stamp_tax_sell_bps=stamp_tax_sell_bps,
            slippage_bps=slippage_bps,
            trading_day=trading_day,
            strategy_registry=self._strategy_registry,
            now=self._current_now(),
        )
        return res, settings

    def _handle_mark_account(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_id = _require_str(args, "strategy_id")
        strategy_version = _optional_str(args, "strategy_version")
        as_of_date = _optional_iso_date(args, "as_of_date")
        refresh_portal = _optional_bool(args, "refresh_portal", True)
        res = execute_account_mark(
            settings,
            strategy_id,
            as_of_date,
            strategy_version=strategy_version,
            refresh_portal=refresh_portal,
            strategy_registry=self._strategy_registry,
            fetcher=self._fetcher,
            now=self._current_now(),
        )
        return res, settings

    def _handle_update_history(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        as_of_date = _optional_iso_date(args, "as_of_date")
        scheduled = _optional_bool(args, "scheduled", False)
        check_calendar = _optional_bool(args, "check_calendar", True)
        res = execute_history_update(
            settings,
            as_of_date,
            scheduled=scheduled,
            check_calendar=check_calendar,
            fetcher=self._fetcher,
            download=self._history_downloader,
            now=self._current_now(),
        )
        return res, settings

    def _handle_review_run(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        run_id = _require_str(args, "run_id")
        as_of_date = _optional_iso_date(args, "as_of_date")
        horizons = _optional_horizons(args, "horizons")
        res = execute_review(
            settings,
            run_id,
            as_of_date,
            horizons=horizons,
            fetcher=self._fetcher,
            now=self._current_now(),
        )
        return res, settings

    def _handle_export_report(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        run_id = _require_str(args, "run_id")
        prior_run_id = _optional_str(args, "prior_run_id")
        include_account = _optional_bool(args, "include_account", True)
        exported = execute_export_report(
            settings,
            run_id,
            prior_run_id=prior_run_id,
            include_account=include_account,
            include_account_amounts=False,
            now=self._current_now(),
        )
        return {
            "run_id": exported.run_id,
            "html_filename": exported.html_filename,
            "chat_summary": exported.chat_summary,
            "stats": exported.bundle.stats.to_dict(),
        }, settings

    def _handle_export_public_site(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        title = _optional_str(args, "title")
        include_private_ids = _optional_str_list(args, "include_private_ids")
        base_url = _optional_str(args, "base_url")
        commit = _optional_bool(args, "commit", False)
        commit_message = _optional_str(args, "commit_message")
        res = execute_export_public_site(
            settings,
            title=title,
            include_private_ids=include_private_ids,
            base_url=base_url,
            commit=commit,
            commit_message=commit_message,
            now=self._current_now(),
        )
        # MCP 返回严格剥离独立站点本机绝对路径，仅保留脱敏摘要
        out: dict[str, Any] = {
            "title": res["title"],
            "generated_at": res["generated_at"],
            "reports_count": res["reports_count"],
            "exported_strategy_ids": res["exported_strategy_ids"],
            "public_strategy_ids": res["public_strategy_ids"],
            "whitelisted_private_ids": res["whitelisted_private_ids"],
            "excluded_strategy_ids": res["excluded_strategy_ids"],
            "summary": res["summary"],
        }
        git_commit = res.get("git_commit")
        if isinstance(git_commit, dict):
            out["git_commit"] = {
                "initialized": git_commit["initialized"],
                "committed": git_commit["committed"],
                "commit_sha": git_commit["commit_sha"],
                "message": git_commit["message"],
                "changed_files": git_commit["changed_files"],
            }
        return out, settings

    def _handle_generate_schedule(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_id = _optional_str(args, "strategy_id")
        include_history_update = _optional_tribool(args, "include_history_update")
        auto_sim = _optional_bool(args, "auto_sim", True)
        platform_name = (_optional_str(args, "platform") or "windows").strip().lower()
        if platform_name not in ("windows", "linux"):
            raise ValueError(f"platform 必须为 'windows' 或 'linux': {platform_name!r}")
        specs = build_schedule_specs(
            settings,
            strategy_id=strategy_id,
            include_history_update=include_history_update,
            auto_sim=auto_sim,
            strategy_registry=self._strategy_registry,
        )
        ps_script = render_windows_schedule_script(specs, private_dir=settings.root)
        cron_script = render_linux_cron_schedule(specs, private_dir=settings.root)
        cli_hint = (
            "uv run python -m entry schedule generate --platform linux --output quant_local.cron"
            if platform_name == "linux"
            else "uv run python -m entry schedule generate --output register_tasks.ps1"
        )
        return {
            "platform": platform_name,
            "tasks": [t.to_dict() for t in specs],
            "task_count": len(specs),
            "script": cron_script if platform_name == "linux" else ps_script,
            "powershell_script": ps_script,
            "cron_script": cron_script,
            "cli_hint": cli_hint,
        }, settings

    def _handle_run_backtest(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        mode = _optional_str(args, "mode") or "panel"
        if mode not in ("strategy", "panel"):
            raise ValueError(f"mode 必须为 'strategy' 或 'panel': {mode!r}")
        start_date = _require_str(args, "start_date")
        end_date = _require_str(args, "end_date")
        parse_iso_date(start_date, "start_date")
        parse_iso_date(end_date, "end_date")
        strategy_id = _optional_str(args, "strategy_id")
        backend = _optional_str(args, "backend") or "auto"
        exec_mode = _optional_str(args, "execution_price_mode")
        rebalance_n = _optional_int(args, "rebalance_every_n_days", minimum=1)
        params = _optional_dict(args, "params")
        carry_pending_sells = _optional_bool(args, "carry_pending_sells", True)
        restatement_cd = _optional_int(args, "financial_restatement_cooldown_days", minimum=0)
        if restatement_cd is not None and restatement_cd > 3650:
            raise ValueError("参数 'financial_restatement_cooldown_days' 必须 <= 3650")
        max_part_pct = _optional_number(args, "max_daily_amount_participation_pct", minimum=0.0)
        if max_part_pct is not None and (max_part_pct <= 0.0 or max_part_pct > 100.0):
            raise ValueError("参数 'max_daily_amount_participation_pct' 必须位于 (0, 100]")
        save = _optional_bool(args, "save", False)
        async_job = _optional_bool(args, "async_job", False)

        if mode == "strategy":
            strategy_id = _require_str(args, "strategy_id")

        if async_job:
            job = execute_backtest_job_start(
                settings,
                mode=mode,
                start_date=start_date,
                end_date=end_date,
                strategy_id=strategy_id,
                backend=backend,
                execution_price_mode=exec_mode,
                rebalance_every_n_days=rebalance_n,
                params=params,
                carry_pending_sells=carry_pending_sells,
                financial_restatement_cooldown_days=restatement_cd,
                max_daily_amount_participation_pct=max_part_pct,
                save=save,
            )
            return job, settings

        if mode == "strategy":
            assert strategy_id is not None
            res = execute_backtest_strategy(
                settings,
                strategy_id,
                start_date,
                end_date,
                execution_price_mode=exec_mode,
                param_overrides=params,
                rebalance_every_n_days=rebalance_n or 1,
                carry_pending_sells=carry_pending_sells,
                financial_restatement_cooldown_days=restatement_cd,
                max_daily_amount_participation_pct=max_part_pct,
                save=save,
                strategy_registry=self._strategy_registry,
            )
            return res, settings
        res = execute_backtest_panel(
            settings,
            start_date,
            end_date,
            strategy_id=strategy_id,
            backend=backend,
            execution_price_mode=exec_mode,
            rebalance_every_n_days=rebalance_n,
            signal_params=params,
            carry_pending_sells=carry_pending_sells,
            financial_restatement_cooldown_days=restatement_cd,
            max_daily_amount_participation_pct=max_part_pct,
            save=save,
            strategy_registry=self._strategy_registry,
        )
        return res, settings

    def _handle_list_backtests(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        limit = _clamp_int(args.get("limit"), default=20, minimum=1, maximum=100)
        job_id = _optional_str(args, "job_id")
        include_jobs = _optional_bool(args, "include_jobs", False)
        cancel_job_id = _optional_str(args, "cancel_job_id")
        if job_id is not None and cancel_job_id is not None:
            raise ValueError("job_id 与 cancel_job_id 不能同时指定")
        if cancel_job_id is not None:
            cancelled = execute_backtest_job_cancel(settings, cancel_job_id)
            return {"action": "cancel", "job": cancelled}, settings
        if job_id is not None:
            job = execute_backtest_job_get(settings, job_id)
            return {"job": job}, settings
        return execute_backtest_list(settings, limit=limit, include_jobs=include_jobs), settings

    def _handle_backtest_report(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        backtest_id = _optional_str(args, "backtest_id")
        strategy_id = _optional_str(args, "strategy_id")
        overwrite = _optional_bool(args, "overwrite", False)
        backfill_missing = _optional_bool(args, "backfill_missing", False)
        rebuild_hub = _optional_bool(args, "rebuild_hub", True)
        res = execute_backtest_report(
            settings,
            backtest_id=backtest_id,
            strategy_id=strategy_id,
            overwrite=overwrite,
            backfill_missing=backfill_missing,
            rebuild_hub=rebuild_hub,
            strategy_registry=self._strategy_registry,
            now=self._current_now(),
        )
        if res.get("mode") == "hub_only":
            return {
                "mode": "hub_only",
                "hub_html_filename": res["hub_html_filename"],
                "hub_rel_path": res["hub_rel_path"],
                "portal_rel_path": res.get("portal_rel_path"),
                "total_records": res["total_records"],
                "backtest_records_count": res["backtest_records_count"],
                "multifactor_records_count": res["multifactor_records_count"],
                "with_report_count": res["with_report_count"],
                "categories": res["categories"],
                "family_pages_count": res.get("family_pages_count", 0),
                "category_pages_count": res.get("category_pages_count", 0),
                "family_page_rel_paths": res.get("family_page_rel_paths", []),
                "category_page_rel_paths": res.get("category_page_rel_paths", []),
                "backfilled_count": res["backfilled_count"],
                "backfilled_backtest_ids": res["backfilled_backtest_ids"],
                "chat_summary": res["chat_summary"],
            }, settings

        out: dict[str, Any] = {
            "backtest_id": res["backtest_id"],
            "strategy_id": res["strategy_id"],
            "category_code": res["category_code"],
            "html_filename": res["html_filename"],
            "report_rel_path": res["report_rel_path"],
            "hub_rel_path": res.get("hub_rel_path"),
            "portal_rel_path": res.get("portal_rel_path"),
            "chat_summary": res["chat_summary"],
        }
        if "backfilled_count" in res:
            out["backfilled_count"] = res["backfilled_count"]
            out["backfilled_backtest_ids"] = res["backfilled_backtest_ids"]
        return out, settings

    def _handle_refresh_portal(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        backfill_backtests = _optional_bool(args, "backfill_backtests", True)
        overwrite_backtests = _optional_bool(args, "overwrite_backtests", False)
        refresh_research_indexes = _optional_bool(args, "refresh_research_indexes", True)
        res = execute_refresh_portal(
            settings,
            backfill_backtests=backfill_backtests,
            overwrite_backtests=overwrite_backtests,
            refresh_research_indexes=refresh_research_indexes,
            now=self._current_now(),
        )
        return {
            "generated_at": res["generated_at"],
            "portal_rel_path": res["portal_rel_path"],
            "backtest_hub_rel_path": res["backtest_hub_rel_path"],
            "dashboard_rel_path": res["dashboard_rel_path"],
            "backtest_total_records": res["backtest_total_records"],
            "backtest_records_count": res["backtest_records_count"],
            "multifactor_records_count": res["multifactor_records_count"],
            "backtest_with_report_count": res["backtest_with_report_count"],
            "categories": res["categories"],
            "family_pages_count": res.get("family_pages_count", 0),
            "category_pages_count": res.get("category_pages_count", 0),
            "family_page_rel_paths": res.get("family_page_rel_paths", []),
            "category_page_rel_paths": res.get("category_page_rel_paths", []),
            "backfilled_backtests_count": res["backfilled_backtests_count"],
            "backfilled_backtest_ids": res["backfilled_backtest_ids"],
            "paper_accounts_count": res["paper_accounts_count"],
            "paper_active_accounts_count": res["paper_active_accounts_count"],
            "account_reports_count": res["account_reports_count"],
            "account_report_rel_paths": res["account_report_rel_paths"],
            "factor_index_rel_path": res.get("factor_index_rel_path"),
            "multifactor_index_rel_path": res.get("multifactor_index_rel_path"),
            "chat_summary": res["chat_summary"],
        }, settings

    def _handle_collect_news(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        sources = _optional_str_list(args, "sources") or ["cninfo", "fuyao_flash", "fuyao_topic"]
        symbol = _optional_str(args, "symbol")
        start_date = _optional_iso_date(args, "start_date")
        end_date = _optional_iso_date(args, "end_date")
        persist = _optional_bool(args, "persist", True)
        res = execute_news_collect(
            settings,
            sources=sources,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            persist=persist,
        )
        return res, settings

    def _handle_news_brief(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        symbol = _optional_str(args, "symbol")
        as_of_date = _optional_iso_date(args, "as_of_date")
        sentiment = _optional_str(args, "sentiment")
        keyword = _optional_str(args, "keyword")
        limit = _clamp_int(args.get("limit"), default=30, minimum=1, maximum=100)
        res = execute_news_brief(
            settings,
            symbol=symbol,
            as_of_date=as_of_date,
            sentiment=sentiment,
            keyword=keyword,
            limit=limit,
        )
        return res, settings

    def _handle_channels_doctor(self, _args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        return execute_channels_doctor(settings), settings

    def _handle_send_notification(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        channel = _require_str(args, "channel")
        text = _optional_str(args, "text")
        run_id = _optional_str(args, "run_id")
        title = _optional_str(args, "title") or ""
        trading_day = _optional_iso_date(args, "trading_day")
        stage = _optional_str(args, "stage")
        dry_run = _optional_bool(args, "dry_run", False)
        force = _optional_bool(args, "force", False)
        res = execute_notify(
            settings,
            channel,
            text=text,
            run_id=run_id,
            title=title,
            trading_day=trading_day,
            stage=stage,
            dry_run=dry_run,
            force=force,
            now=self._current_now(),
        )
        return res, settings

    def _handle_research_mine(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        start_date = _optional_iso_date(args, "start_date")
        end_date = _optional_iso_date(args, "end_date")
        forward_horizon = _clamp_int(args.get("forward_horizon"), default=5, minimum=1, maximum=60)
        max_trials = _clamp_int(args.get("max_trials"), default=12, minimum=1, maximum=50)
        backend = _optional_str(args, "backend") or "auto"
        save = _optional_bool(args, "save", True)
        export_drafts = _optional_bool(args, "export_drafts", True)
        res = execute_research_mine(
            settings,
            start_date=start_date,
            end_date=end_date,
            forward_horizon=forward_horizon,
            max_trials=max_trials,
            backend=backend,
            save=save,
            export_drafts=export_drafts,
        )
        return res, settings

    def _handle_research_experiments(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        kind = _optional_str(args, "kind") or "all"
        if kind not in ("all", "single", "multifactor"):
            raise ValueError(f"kind 必须为 'all' / 'single' / 'multifactor': {kind!r}")
        limit = _clamp_int(args.get("limit"), default=20, minimum=1, maximum=100)
        factor_id = _optional_str(args, "factor_id")
        scheme_id = _optional_str(args, "scheme_id")
        stage = _optional_str(args, "stage")
        verdict = _optional_str(args, "verdict")
        job_id = _optional_str(args, "job_id")
        include_jobs = _optional_bool(args, "include_jobs", False)
        cancel_job_id = _optional_str(args, "cancel_job_id")
        if job_id is not None and cancel_job_id is not None:
            raise ValueError("job_id 与 cancel_job_id 不能同时指定")
        if cancel_job_id is not None:
            cancelled = execute_research_factor_study_job_cancel(settings, cancel_job_id)
            return {"action": "cancel", "job": cancelled}, settings
        if job_id is not None:
            job = execute_research_factor_study_job_get(settings, job_id)
            return {"job": job}, settings
        return (
            execute_research_experiments(
                settings,
                limit=limit,
                factor_id=factor_id,
                verdict=verdict,
                include_jobs=include_jobs,
                kind=kind,
                scheme_id=scheme_id,
                stage=stage,
            ),
            settings,
        )

    def _handle_research_arena_forward(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        strategy_ids = _optional_str_list(args, "strategy_ids")
        start_date = _optional_iso_date(args, "start_date")
        end_date = _optional_iso_date(args, "end_date")
        save = _optional_bool(args, "save", False)
        res = execute_research_arena_forward(
            settings,
            strategy_ids=strategy_ids,
            start_date=start_date,
            end_date=end_date,
            save=save,
        )
        return res, settings

    def _handle_research_factor_study(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        factor_id = _require_str(args, "factor_id")
        start_date = _optional_iso_date(args, "start_date") or "2015-01-01"
        end_date = _optional_iso_date(args, "end_date")
        train_end = _optional_iso_date(args, "train_end") or "2020-12-31"
        valid_end = _optional_iso_date(args, "valid_end") or "2023-12-31"
        top_n = _clamp_int(args.get("top_n"), default=50, minimum=1, maximum=500)
        buffer_size = _clamp_int(args.get("buffer_size"), default=150, minimum=1, maximum=1000)
        max_per_ind = _clamp_int(args.get("max_per_industry"), default=0, minimum=0, maximum=500)
        rebal_n = _clamp_int(args.get("rebalance_every_n_days"), default=1, minimum=1, maximum=60)
        attach_datasets = _optional_str_list(args, "attach_datasets")
        preprocess = _optional_bool(args, "preprocess", True)
        run_backtest = _optional_bool(args, "run_backtest", True)
        dir_override = _optional_int(args, "direction_override")
        if dir_override is not None and dir_override not in (-1, 1):
            raise ValueError("direction_override 必须为 -1 或 1")
        backend = _optional_str(args, "backend") or "auto"
        anchor_factors = _optional_str_list(args, "anchor_factors")
        compare_top_n = _optional_int(args, "compare_top_n", minimum=1)
        compare_buffer_size = _optional_int(args, "compare_buffer_size", minimum=1)
        orth_against_anchors = _optional_bool(args, "orth_against_anchors", False)
        run_random_baseline = _optional_bool(args, "run_random_baseline", False)
        random_trials = _clamp_int(args.get("random_baseline_trials"), default=20, minimum=1, maximum=100)
        save = _optional_bool(args, "save", True)
        export_report = _optional_bool(args, "export_report", True)
        compare_study_ids = _optional_str_list(args, "compare_study_ids")
        async_job = _optional_bool(args, "async_job", False)

        if async_job:
            job = execute_research_factor_study_job_start(
                settings,
                factor_id,
                start_date=start_date,
                end_date=end_date,
                train_end=train_end,
                valid_end=valid_end,
                top_n=top_n,
                buffer_size=buffer_size,
                max_per_industry=max_per_ind,
                rebalance_every_n_days=rebal_n,
                attach_datasets=attach_datasets,
                preprocess=preprocess,
                run_backtest=run_backtest,
                direction_override=dir_override,
                backend=backend,
                anchor_factors=anchor_factors,
                compare_top_n=compare_top_n,
                compare_buffer_size=compare_buffer_size,
                orth_against_anchors=orth_against_anchors,
                run_random_baseline=run_random_baseline,
                random_baseline_trials=random_trials,
                save=save,
                export_report=export_report,
                compare_study_ids=compare_study_ids,
            )
            return job, settings

        raw = execute_research_factor_study(
            settings,
            factor_id,
            start_date=start_date,
            end_date=end_date,
            train_end=train_end,
            valid_end=valid_end,
            top_n=top_n,
            buffer_size=buffer_size,
            max_per_industry=max_per_ind,
            rebalance_every_n_days=rebal_n,
            attach_datasets=attach_datasets,
            preprocess=preprocess,
            run_backtest=run_backtest,
            direction_override=dir_override,
            backend=backend,
            anchor_factors=anchor_factors,
            compare_top_n=compare_top_n,
            compare_buffer_size=compare_buffer_size,
            orth_against_anchors=orth_against_anchors,
            run_random_baseline=run_random_baseline,
            random_baseline_trials=random_trials,
            save=save,
            export_report=export_report,
            compare_study_ids=compare_study_ids,
        )
        # MCP 返回紧凑结构（完整曲线已落盘 JSON 与 HTML，避免响应体过大）
        compact_bts = [
            {k: v for k, v in b.items() if k != "nav_curve"}
            for b in (raw.get("backtests") or ())
        ]
        rep = raw.get("report") if isinstance(raw.get("report"), dict) else None
        out = {
            "study_id": raw["study_id"],
            "factor_id": raw["factor_id"],
            "evaluated_col": raw["evaluated_col"],
            "direction": raw["direction"],
            "verdict": raw.get("verdict"),
            "verdict_label": raw.get("verdict_label"),
            "verdict_summary": raw.get("verdict_summary"),
            "n_trials": raw.get("n_trials"),
            "required_abs_t_stat": raw.get("required_abs_t_stat"),
            "adjusted_p_value": raw.get("adjusted_p_value"),
            "raw_coverage_by_split": raw.get("raw_coverage_by_split"),
            "clean_coverage_by_split": raw.get("clean_coverage_by_split"),
            "correlations": raw.get("correlations"),
            "signal_turnover": raw.get("signal_turnover"),
            "backtests": compact_bts,
            "gate_checks": raw.get("gate_checks"),
            "warnings": raw.get("warnings"),
            "elapsed_sec": raw.get("elapsed_sec"),
            "summary_text": raw.get("summary_text"),
            "report": (
                {
                    "html_filename": rep["html_filename"],
                    "report_rel_path": rep["report_rel_path"],
                    "index_html_filename": rep.get("index_html_filename"),
                    "index_rel_path": rep.get("index_rel_path"),
                    "compare_count": rep["compare_count"],
                    "chat_summary": rep["chat_summary"],
                }
                if rep is not None
                else None
            ),
        }
        return out, settings

    def _handle_research_factor_report(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        study_id = _optional_str(args, "study_id")
        experiment_id = _optional_str(args, "experiment_id")
        factor_id = _optional_str(args, "factor_id")
        compare_study_ids = _optional_str_list(args, "compare_study_ids")
        overwrite = _optional_bool(args, "overwrite", False)
        rebuild_index = _optional_bool(args, "rebuild_index", False)
        backfill_missing = _optional_bool(args, "backfill_missing", False)
        res = execute_research_factor_report(
            settings,
            study_id=study_id,
            experiment_id=experiment_id,
            factor_id=factor_id,
            compare_study_ids=compare_study_ids,
            overwrite=overwrite,
            rebuild_index=rebuild_index,
            backfill_missing=backfill_missing,
            now=self._current_now(),
        )
        # MCP 响应严禁包含本机绝对路径 html_path / index_html_path，只返回文件名与隔离相对路径
        if res.get("mode") == "index_only":
            return {
                "mode": "index_only",
                "index_html_filename": res["index_html_filename"],
                "index_rel_path": res["index_rel_path"],
                "total_factors": res["total_factors"],
                "public_count": res["public_count"],
                "private_count": res["private_count"],
                "archived_count": res["archived_count"],
                "tested_count": res["tested_count"],
                "untested_count": res["untested_count"],
                "with_report_count": res["with_report_count"],
                "total_studies_count": res["total_studies_count"],
                "verdict_counts": res["verdict_counts"],
                "backfilled_count": res["backfilled_count"],
                "backfilled_study_ids": res["backfilled_study_ids"],
                "chat_summary": res["chat_summary"],
            }, settings

        out: dict[str, Any] = {
            "report_id": res["report_id"],
            "source_kind": res["source_kind"],
            "factor_id": res["factor_id"],
            "verdict": res["verdict"],
            "verdict_label": res["verdict_label"],
            "verdict_summary": res["verdict_summary"],
            "html_filename": res["html_filename"],
            "report_rel_path": res["report_rel_path"],
            "index_html_filename": res.get("index_html_filename"),
            "index_rel_path": res.get("index_rel_path"),
            "compare_count": res["compare_count"],
            "chat_summary": res["chat_summary"],
        }
        if "backfilled_count" in res:
            out["backfilled_count"] = res["backfilled_count"]
            out["backfilled_study_ids"] = res["backfilled_study_ids"]
        return out, settings

    def _handle_research_multifactor_study(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        primary_spec = _optional_dict(args, "primary_spec")
        if primary_spec is None:
            raise ValueError("缺少必填对象参数: 'primary_spec'")
        ablation_specs = _optional_dict_list(args, "ablation_specs") or []
        start_date = _optional_iso_date(args, "start_date") or "2015-01-01"
        end_date = _optional_iso_date(args, "end_date")
        train_end = _optional_iso_date(args, "train_end") or "2020-12-31"
        valid_end = _optional_iso_date(args, "valid_end") or "2023-12-31"
        rebalance_freqs = _optional_int_list(
            args,
            "rebalance_freqs",
            minimum=1,
            maximum=60,
            max_len=12,
        ) or (1, 5, 10, 20)
        top_n = _clamp_int(args.get("top_n"), default=50, minimum=1, maximum=500)
        buffer_size = _clamp_int(args.get("buffer_size"), default=150, minimum=1, maximum=1000)
        max_per_ind = _clamp_int(args.get("max_per_industry"), default=10, minimum=0, maximum=500)
        exec_mode = _optional_str(args, "execution_price_mode") or "open"
        if exec_mode not in ("open", "close"):
            raise ValueError(f"execution_price_mode 必须为 'open' 或 'close': {exec_mode!r}")
        compare_uncapped = _optional_bool(args, "compare_uncapped_industry", True)
        neighbor_top_ns = (
            _optional_int_list(
                args,
                "neighbor_top_ns",
                minimum=1,
                maximum=500,
                max_len=10,
                allow_empty=True,
            )
            or ()
        )
        stress_windows = _optional_stress_windows(args, "stress_windows")
        attach_datasets = _optional_str_list(args, "attach_datasets")
        run_backtest = _optional_bool(args, "run_backtest", True)
        backend = _optional_str(args, "backend") or "auto"
        initial_cash_yuan = _optional_number(args, "initial_cash_yuan")
        if initial_cash_yuan is not None and initial_cash_yuan <= 0.0:
            raise ValueError(f"参数 'initial_cash_yuan' 必须 > 0: {initial_cash_yuan!r}")
        run_random_baseline = _optional_bool(args, "run_random_baseline", False)
        random_trials = _clamp_int(args.get("random_baseline_trials"), default=20, minimum=1, maximum=100)
        save = _optional_bool(args, "save", True)
        export_report = _optional_bool(args, "export_report", True)
        async_job = _optional_bool(args, "async_job", False)

        if async_job:
            job = execute_research_multifactor_study_job_start(
                settings,
                primary_spec,
                ablation_specs=ablation_specs,
                start_date=start_date,
                end_date=end_date,
                train_end=train_end,
                valid_end=valid_end,
                top_n=top_n,
                buffer_size=buffer_size,
                max_per_industry=max_per_ind,
                rebalance_freqs=rebalance_freqs,
                execution_price_mode=exec_mode,
                backend=backend,
                initial_cash_yuan=initial_cash_yuan,
                compare_uncapped_industry=compare_uncapped,
                neighbor_top_ns=neighbor_top_ns,
                stress_windows=stress_windows,
                attach_datasets=attach_datasets,
                run_backtest=run_backtest,
                run_random_baseline=run_random_baseline,
                random_baseline_trials=random_trials,
                save=save,
                export_report=export_report,
            )
            return job, settings

        raw = execute_research_multifactor_study(
            settings,
            primary_spec,
            ablation_specs=ablation_specs,
            start_date=start_date,
            end_date=end_date,
            train_end=train_end,
            valid_end=valid_end,
            top_n=top_n,
            buffer_size=buffer_size,
            max_per_industry=max_per_ind,
            rebalance_freqs=rebalance_freqs,
            execution_price_mode=exec_mode,
            backend=backend,
            initial_cash_yuan=initial_cash_yuan,
            compare_uncapped_industry=compare_uncapped,
            neighbor_top_ns=neighbor_top_ns,
            stress_windows=stress_windows,
            attach_datasets=attach_datasets,
            run_backtest=run_backtest,
            run_random_baseline=run_random_baseline,
            random_baseline_trials=random_trials,
            save=save,
            export_report=export_report,
            now=self._current_now(),
        )
        compact_bts = [
            {k: v for k, v in b.items() if k != "nav_curve"}
            for b in (raw.get("backtests") or ())
        ]
        rep = raw.get("report") if isinstance(raw.get("report"), dict) else None
        out = {
            "study_id": raw["study_id"],
            "scheme_id": raw["scheme_id"],
            "scheme_name": raw.get("scheme_name"),
            "stage": raw.get("stage"),
            "scoring_method": raw.get("scoring_method"),
            "frozen_primary_scheme_id": raw.get("frozen_primary_scheme_id"),
            "frozen_primary_rebalance_days": raw.get("frozen_primary_rebalance_days"),
            "selection_audit": raw.get("selection_audit"),
            "verdict": raw.get("verdict"),
            "verdict_label": raw.get("verdict_label"),
            "verdict_summary": raw.get("verdict_summary"),
            "n_trials": raw.get("n_trials"),
            "required_abs_t_stat": raw.get("required_abs_t_stat"),
            "adjusted_p_value": raw.get("adjusted_p_value"),
            "coverage_by_split": raw.get("coverage_by_split"),
            "ablation_results": raw.get("ablation_results"),
            "rebalance_freq_results": raw.get("rebalance_freq_results"),
            "in_sample_grid": raw.get("in_sample_grid"),
            "uncapped_industry_comparison": raw.get("uncapped_industry_comparison"),
            "neighbor_backtests": raw.get("neighbor_backtests"),
            "stress_windows": raw.get("stress_windows"),
            "random_baseline": raw.get("random_baseline"),
            "backtests": compact_bts,
            "gate_checks": raw.get("gate_checks"),
            "warnings": raw.get("warnings"),
            "elapsed_sec": raw.get("elapsed_sec"),
            "summary_text": raw.get("summary_text"),
            "report": (
                {
                    "html_filename": rep["html_filename"],
                    "report_rel_path": rep["report_rel_path"],
                    "index_html_filename": rep.get("index_html_filename"),
                    "index_rel_path": rep.get("index_rel_path"),
                    "chat_summary": rep["chat_summary"],
                }
                if rep is not None
                else None
            ),
        }
        return out, settings

    def _handle_research_multifactor_report(self, args: dict[str, Any]) -> tuple[Any, Settings]:
        settings = self._resolve_settings()
        study_id = _optional_str(args, "study_id")
        scheme_id = _optional_str(args, "scheme_id")
        overwrite = _optional_bool(args, "overwrite", False)
        rebuild_index = _optional_bool(args, "rebuild_index", False)
        backfill_missing = _optional_bool(args, "backfill_missing", False)
        res = execute_research_multifactor_report(
            settings,
            study_id=study_id,
            scheme_id=scheme_id,
            overwrite=overwrite,
            rebuild_index=rebuild_index,
            backfill_missing=backfill_missing,
            now=self._current_now(),
        )
        if res.get("mode") == "index_only":
            return {
                "mode": "index_only",
                "index_html_filename": res["index_html_filename"],
                "index_rel_path": res["index_rel_path"],
                "total_schemes": res["total_schemes"],
                "with_report_count": res["with_report_count"],
                "in_sample_grid_count": res["in_sample_grid_count"],
                "verdict_counts": res["verdict_counts"],
                "backfilled_count": res["backfilled_count"],
                "backfilled_study_ids": res["backfilled_study_ids"],
                "chat_summary": res["chat_summary"],
            }, settings

        out: dict[str, Any] = {
            "study_id": res["study_id"],
            "scheme_id": res["scheme_id"],
            "verdict": res["verdict"],
            "verdict_label": res["verdict_label"],
            "verdict_summary": res["verdict_summary"],
            "html_filename": res["html_filename"],
            "report_rel_path": res["report_rel_path"],
            "index_html_filename": res.get("index_html_filename"),
            "index_rel_path": res.get("index_rel_path"),
            "chat_summary": res["chat_summary"],
        }
        if "backfilled_count" in res:
            out["backfilled_count"] = res["backfilled_count"]
            out["backfilled_study_ids"] = res["backfilled_study_ids"]
        return out, settings

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """分发单条 JSON-RPC 2.0 请求，通知不返回响应体。"""
        if not isinstance(request, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }
        raw_id = request.get("id")
        valid_id = raw_id is None or (isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool))
        req_id = raw_id if valid_id else None

        if request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str) or not valid_id:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }

        is_notification = "id" not in request
        method = request["method"]
        params = request.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
            }

        if method.startswith("notifications/"):
            return None

        try:
            with redirect_stdout(sys.stderr):
                result = self._dispatch_method(method, params)
        except _RPCParamError as exc:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": exc.code, "message": exc.message},
            }
        except Exception as exc:  # noqa: BLE001
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {type(exc).__name__}"},
            }

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _dispatch_method(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            return {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self._tools}
        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise _RPCParamError(-32602, "Invalid params: missing tool name")
            handler = self._handlers.get(tool_name)
            if handler is None:
                raise _RPCParamError(-32602, f"Unknown tool: {tool_name}")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            elif not isinstance(arguments, dict):
                raise _RPCParamError(-32602, "Invalid params: tool arguments must be an object")
            allowed_props = self._tool_props.get(tool_name, set())
            unknown_props = sorted(set(arguments.keys()) - allowed_props)
            if unknown_props:
                raise _RPCParamError(
                    -32602,
                    f"Unknown arguments for {tool_name}: {', '.join(unknown_props)}",
                )
            try:
                payload, used_settings = handler(arguments)
                cleaned = self._clean_mcp_payload(payload, used_settings)
                stale_warn = self._build_stale_warning()
                if stale_warn is not None and isinstance(cleaned, dict):
                    cleaned["mcp_stale_warning"] = sanitize_data(
                        stale_warn,
                        self._sanitize_ctx(used_settings),
                    )
                is_compact_req = isinstance(arguments, dict) and arguments.get("compact") is True
                safe_text = (
                    json.dumps(
                        cleaned,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    if is_compact_req
                    else json.dumps(
                        cleaned,
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    )
                )
                return {
                    "content": [{"type": "text", "text": safe_text}],
                    "isError": False,
                }
            except Exception as exc:  # noqa: BLE001
                safe_settings: Settings | None = self._settings
                if safe_settings is None:
                    try:
                        safe_settings = load_settings(self._root)
                    except ConfigError:
                        safe_settings = None
                err_text = sanitize_text(str(exc), self._sanitize_ctx(safe_settings))[:300]
                full_err = f"{type(exc).__name__}: {err_text}"
                stale_warn = self._build_stale_warning()
                if stale_warn is not None:
                    stale_msg = sanitize_text(str(stale_warn["message"]), self._sanitize_ctx(safe_settings))
                    full_err = f"{full_err}\n[MCP过期提醒] {stale_msg}"
                return {
                    "content": [{"type": "text", "text": full_err}],
                    "isError": True,
                }
        raise _RPCParamError(-32601, f"Method not found: {method}")


def _read_bounded_line(stream: BinaryIO, limit: int = _MAX_CONTENT_LENGTH) -> bytes:
    line = stream.readline(limit + 1)
    if len(line) > limit:
        raise _FramingError("MCP frame line exceeds maximum length", framing="line")
    return line


def _read_exact_bytes(stream: BinaryIO, length: int, *, framing: str = "headers") -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise _FramingError("Truncated Content-Length body", framing=framing)
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_stdio_message(stream: BinaryIO) -> tuple[str, bytes] | None:
    """读取单条 STDIO 消息（自动识别 Content-Length 头分帧或按行 JSON）。"""
    while True:
        first_line = _read_bounded_line(stream)
        if not first_line:
            return None
        if not first_line.strip():
            continue
        break

    if first_line.lstrip().startswith((b"{", b"[")):
        return "line", first_line

    headers: dict[str, str] = {}
    line = first_line
    header_bytes = 0
    header_lines = 0
    while True:
        if line in (b"\r\n", b"\n", b""):
            break
        header_lines += 1
        header_bytes += len(line)
        if header_lines > _MAX_HEADER_LINES or header_bytes > _MAX_HEADER_BYTES:
            raise _FramingError("MCP headers exceed maximum limits", framing="headers")
        decoded = line.decode("ascii", errors="replace").rstrip("\r\n")
        if ":" in decoded:
            k, v = decoded.split(":", 1)
            key_lower = k.strip().lower()
            val_clean = v.strip()
            if key_lower == "content-length" and key_lower in headers and headers[key_lower] != val_clean:
                raise _FramingError("Conflicting Content-Length headers", framing="headers")
            headers[key_lower] = val_clean
        line = _read_bounded_line(stream, limit=_MAX_HEADER_BYTES)
        if not line:
            return None

    raw_len = headers.get("content-length")
    if raw_len is None or not raw_len.isdigit():
        raise _FramingError("Missing or invalid Content-Length header", framing="headers")
    length = int(raw_len)
    if length < 0 or length > _MAX_CONTENT_LENGTH:
        raise _FramingError(f"Invalid Content-Length: {length}", framing="headers")
    body = _read_exact_bytes(stream, length, framing="headers")
    return "headers", body


def write_stdio_message(stream: BinaryIO, payload: dict[str, Any], *, framing: str = "line") -> None:
    """按匹配分帧格式将 JSON-RPC 响应写入二进制输出流并立即 flush。"""
    encoded = json.dumps(_json_safe(payload), ensure_ascii=False, allow_nan=False).encode(
        "utf-8",
        errors="replace",
    )
    if framing == "headers":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_mcp(
    *,
    root: str | Path | None = None,
    settings: Settings | None = None,
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    history_downloader: Callable[[str, Path], int | None] | None = None,
    strategy_registry: StrategyRegistry | None = None,
    now_provider: Callable[[], datetime] | None = None,
    source_root: str | Path | None = None,
) -> None:
    """运行阻塞式 STDIO MCP JSON-RPC 2.0 服务端循环。"""
    server = QuantMCPServer(
        root=root,
        settings=settings,
        fetcher=fetcher,
        history_downloader=history_downloader,
        strategy_registry=strategy_registry,
        now_provider=now_provider,
        source_root=source_root,
    )
    reader = in_stream or sys.stdin.buffer
    owned_writer: BinaryIO | None = None

    if out_stream is not None:
        writer = out_stream
    else:
        try:
            protocol_fd = os.dup(sys.stdout.fileno())
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            owned_writer = os.fdopen(protocol_fd, "wb")
            writer = owned_writer
        except (OSError, ValueError, AttributeError):
            writer = sys.stdout.buffer

    try:
        while True:
            try:
                frame = read_stdio_message(reader)
            except ValueError as exc:
                err_framing = exc.framing if isinstance(exc, _FramingError) else "line"
                write_stdio_message(
                    writer,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}},
                    framing=err_framing,
                )
                break
            if frame is None:
                break
            framing, body = frame
            try:
                request = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError, RecursionError):
                write_stdio_message(
                    writer,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                    framing=framing,
                )
                continue
            response = server.handle_request(request)
            if response is not None:
                write_stdio_message(writer, response, framing=framing)
    finally:
        if owned_writer is not None:
            owned_writer.close()


class _ReloadingMCPProxy:
    """极薄保活 STDIO MCP 代理：检测源码 .py 变更后自动重启内部 worker 子进程加载最新代码。"""

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        source_root: str | Path | None = None,
        worker_cmd: Sequence[str] | None = None,
        worker_cwd: str | Path | None = None,
    ) -> None:
        self._root = root
        self._source_root = Path(source_root).resolve() if source_root is not None else SOURCE_ROOT
        self._worker_cwd = str(Path(worker_cwd).resolve()) if worker_cwd is not None else str(SOURCE_ROOT)
        if worker_cmd is not None:
            self._worker_cmd = [str(part) for part in worker_cmd]
        else:
            cmd = [sys.executable, "-m", "entry", "mcp", "--worker"]
            if root is not None:
                cmd.extend(["--root", str(root)])
            self._worker_cmd = cmd
        self._proc: subprocess.Popen[bytes] | None = None
        self._worker_snapshot: dict[str, tuple[int, int]] | None = None
        self._init_request: dict[str, Any] | None = None
        self._saw_initialized = False

    def _stderr_target(self) -> Any:
        try:
            sys.stderr.fileno()
            return sys.stderr
        except Exception:  # noqa: BLE001
            return subprocess.DEVNULL

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._worker_snapshot = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except OSError:
                    pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            pass

    def _send_and_recv_raw(self, proc: subprocess.Popen[bytes], request: dict[str, Any]) -> dict[str, Any]:
        if proc.stdin is None or proc.stdout is None:
            raise OSError("MCP worker pipe unavailable")
        write_stdio_message(proc.stdin, request, framing="line")
        frame = read_stdio_message(proc.stdout)
        if frame is None:
            raise OSError("MCP worker closed stdout before responding")
        _, body = frame
        resp = json.loads(body.decode("utf-8"))
        if not isinstance(resp, dict):
            raise ValueError("MCP worker returned non-object JSON response")
        return resp

    def _send_notification_raw(self, proc: subprocess.Popen[bytes], request: dict[str, Any]) -> None:
        if proc.stdin is None:
            return
        write_stdio_message(proc.stdin, request, framing="line")

    def _start_worker(self, *, replay_init: bool) -> subprocess.Popen[bytes]:
        self.close()
        snap = _snapshot_source_tree(self._source_root)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        proc = subprocess.Popen(
            self._worker_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_target(),
            cwd=self._worker_cwd,
            env=env,
        )
        self._proc = proc
        self._worker_snapshot = snap
        if replay_init and self._init_request is not None:
            try:
                self._send_and_recv_raw(proc, self._init_request)
                if self._saw_initialized:
                    self._send_notification_raw(
                        proc,
                        {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    )
            except Exception:
                self.close()
                raise
        return proc

    def _ensure_fresh_worker(self, *, is_initialize: bool) -> subprocess.Popen[bytes]:
        need_restart = self._proc is None or self._proc.poll() is not None
        if not need_restart and self._worker_snapshot is not None:
            current = _snapshot_source_tree(self._source_root)
            changed = _diff_source_snapshot(self._worker_snapshot, current)
            if changed:
                shown = ", ".join(changed[:_MAX_STALE_FILES_REPORTED])
                suffix = f" 等共 {len(changed)} 个文件" if len(changed) > _MAX_STALE_FILES_REPORTED else ""
                print(
                    f"[quant-local] 检测到源码变更（{shown}{suffix}），正在自动热重载 MCP 工作子进程...",
                    file=sys.stderr,
                    flush=True,
                )
                need_restart = True
        if need_restart:
            return self._start_worker(replay_init=not is_initialize)
        assert self._proc is not None
        return self._proc

    def handle_request(self, request: Any) -> dict[str, Any] | None:
        """校验 JSON-RPC 信封并在源码变化时自动重启 worker 后转发请求。"""
        if not isinstance(request, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }
        raw_id = request.get("id")
        valid_id = raw_id is None or (isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool))
        req_id = raw_id if valid_id else None
        method = request.get("method")
        if request.get("jsonrpc") != "2.0" or not isinstance(method, str) or not valid_id:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }
        is_notification = "id" not in request
        params = request.get("params")
        if params is not None and not isinstance(params, dict):
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
            }
        if method.startswith("notifications/"):
            if method == "notifications/initialized":
                self._saw_initialized = True
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._send_notification_raw(self._proc, request)
                except OSError:
                    self.close()
            return None
        if method == "ping":
            if is_notification:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        is_init = method == "initialize"
        if is_init:
            self._init_request = dict(request)

        try:
            proc = self._ensure_fresh_worker(is_initialize=is_init)
            resp = self._send_and_recv_raw(proc, request)
            return None if is_notification else resp
        except Exception as exc:  # noqa: BLE001
            self.close()
            if is_notification:
                return None
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"HotReloadError: MCP 工作子进程重启或执行失败（{type(exc).__name__}），"
                                    "请检查最近修改的 Python 文件是否存在语法或导入错误；修正后再次调用将自动恢复。"
                                ),
                            }
                        ],
                        "isError": True,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32603,
                    "message": f"MCP worker reload failed ({type(exc).__name__})",
                },
            }


def serve_mcp_reloading(
    *,
    root: str | Path | None = None,
    source_root: str | Path | None = None,
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    worker_cmd: Sequence[str] | None = None,
    worker_cwd: str | Path | None = None,
) -> None:
    """运行支持源码自动热重载的保活 STDIO MCP 代理循环。"""
    proxy = _ReloadingMCPProxy(
        root=root,
        source_root=source_root,
        worker_cmd=worker_cmd,
        worker_cwd=worker_cwd,
    )
    reader = in_stream or sys.stdin.buffer
    owned_writer: BinaryIO | None = None

    if out_stream is not None:
        writer = out_stream
    else:
        try:
            protocol_fd = os.dup(sys.stdout.fileno())
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            owned_writer = os.fdopen(protocol_fd, "wb")
            writer = owned_writer
        except (OSError, ValueError, AttributeError):
            writer = sys.stdout.buffer

    try:
        while True:
            try:
                frame = read_stdio_message(reader)
            except ValueError as exc:
                err_framing = exc.framing if isinstance(exc, _FramingError) else "line"
                write_stdio_message(
                    writer,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}},
                    framing=err_framing,
                )
                break
            if frame is None:
                break
            framing, body = frame
            try:
                request = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError, RecursionError):
                write_stdio_message(
                    writer,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                    framing=framing,
                )
                continue
            response = proxy.handle_request(request)
            if response is not None:
                write_stdio_message(writer, response, framing=framing)
    finally:
        proxy.close()
        if owned_writer is not None:
            owned_writer.close()
