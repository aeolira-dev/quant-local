"""多源路由、健康度降级、全市场快照回退与数据源体检（doctor）。"""

from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import asdict
from datetime import date, timedelta
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterable

from core.config import ConfigError, Settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import DataResult, Gap, SourceAttempt
from data import baostock, eastmoney, fuyao, history, sina, tencent, tushare
from data.fields import (
    AUCTION_STAGES,
    BOARD_TYPES,
    DATASETS,
    LIMIT_POOL_TYPES,
    TAXONOMIES,
    TOP10_SCOPES,
    normalize_board_code,
    parse_iso_date,
)
from data.health import (
    health_file_path,
    health_key,
    load_health,
    order as order_by_health,
    record_failure,
    record_success,
    retry_after_seconds,
    save_health,
)
from data.http import SourceError, append_request_log, request_log_scope

_AUCTION_ARCHIVE_LOCK = threading.Lock()
_NON_HEALTH_ERROR_CODES = frozenset({"CAPABILITY_UNAVAILABLE", "HISTORY_COVERAGE", "FIELD_NOT_PROVIDED"})
_SLOW_MARKET_SNAPSHOT_SOURCES = frozenset({"sina"})
DEFAULT_MARKET_CONTEXT_CACHE_TTL_SEC = 60.0
_MAX_MARKET_CONTEXT_CACHE_ENTRIES = 32
_MARKET_CONTEXT_CACHE_LOCK = threading.Lock()
_MARKET_CONTEXT_CACHE: OrderedDict[
    tuple[Any, ...],
    tuple[float, dict[str, Any] | None],
] = OrderedDict()

SOURCES: dict[str, Any] = {
    "local_history": history,
    "fuyao": fuyao,
    "tushare": tushare,
    "tencent": tencent,
    "sina": sina,
    "eastmoney": eastmoney,
    "baostock": baostock,
}

DEFAULT_ORDER: dict[str, tuple[str, ...]] = {
    "trade_calendar": ("fuyao", "tushare", "tencent", "baostock"),
    "market_snapshot": ("fuyao", "sina"),
    "realtime_quote": ("fuyao", "tencent"),
    "daily_bars": ("local_history", "fuyao", "tushare", "tencent", "baostock"),
    "daily_metrics": ("tushare",),
    "stock_list": ("fuyao", "tushare", "sina"),
    "concept_list": ("fuyao", "tushare"),
    "concept_members": ("fuyao", "tushare"),
    "board_index_snapshot": ("fuyao", "tencent"),
    "board_index_bars": ("fuyao", "tushare", "local_history"),
    "limit_pool": ("fuyao", "tushare"),
    "limit_stats": ("fuyao",),
    "price_limits": ("tushare",),
    "auction_snapshot": ("fuyao", "tushare", "tencent"),
    "stock_moneyflow": ("tushare",),
    "board_moneyflow": ("tushare",),
    "financial_ttm": ("tushare",),
    "shareholder_count": ("tushare",),
    "top10_holders": ("tushare",),
    "holder_trade": ("tushare",),
    "equity_pledge": ("tushare",),
    "share_float": ("tushare",),
    "sw_industry": ("tushare",),
    "dragon_tiger": ("tushare", "eastmoney"),
    "margin_trading": ("tushare", "eastmoney"),
    "northbound_flow": ("tushare", "eastmoney"),
    "southbound_flow": ("eastmoney",),
    "block_trades": ("tushare", "eastmoney"),
}

_PIT_DAILY_CACHE_DATASETS = frozenset(
    {
        "daily_metrics",
        "financial_ttm",
        "shareholder_count",
        "top10_holders",
        "holder_trade",
        "equity_pledge",
        "share_float",
        "sw_industry",
    }
)


def _resolve_order(dataset: str, settings: Settings) -> list[str]:
    raw_data = settings.config.get("data")
    if raw_data is None:
        return list(DEFAULT_ORDER[dataset])
    if not isinstance(raw_data, dict):
        raise ConfigError("config.toml 中的 [data] 必须是表结构")

    raw_sources = raw_data.get("sources")
    if raw_sources is None:
        return list(DEFAULT_ORDER[dataset])
    if not isinstance(raw_sources, dict):
        raise ConfigError("config.toml 中的 [data.sources] 必须是表结构")

    configured = raw_sources.get(dataset)
    if configured is None:
        return list(DEFAULT_ORDER[dataset])
    if not isinstance(configured, list) or not configured or not all(isinstance(s, str) for s in configured):
        raise ConfigError(f"config.toml 中的 data.sources.{dataset} 必须是非空字符串列表")

    ordered = list(dict.fromkeys(s.strip() for s in configured))
    for src in ordered:
        adapter = SOURCES.get(src)
        if adapter is None:
            raise ConfigError(f"data.sources.{dataset} 包含未知渠道: {src!r}")
        if dataset not in adapter.PROVIDES:
            raise ConfigError(f"渠道 {src!r} 不支持数据集 {dataset!r}")
    return ordered


def validate_params(dataset: str, params: dict[str, Any]) -> str:
    """校验标准化数据集查询参数并返回规范查询方式（shape）。"""
    if dataset not in DATASETS:
        raise ValueError(f"未知数据集: {dataset!r}")

    if dataset == "trade_calendar":
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        return "range"

    if dataset == "market_snapshot":
        return "all"

    if dataset == "realtime_quote":
        raw_symbols = params.get("symbols")
        if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
            raise ValueError("realtime_quote 需要非空的 symbols 列表")
        for sym in raw_symbols:
            normalize_symbol(sym)
        return "by_symbols"

    if dataset == "daily_bars":
        has_by_date = params.get("trade_date") is not None
        has_sym = params.get("symbol") is not None
        has_syms = params.get("symbols") is not None
        if has_by_date and (has_sym or has_syms or params.get("start") is not None or params.get("end") is not None):
            raise ValueError("daily_bars 不能同时指定 trade_date 和 symbol/symbols")
        if has_sym and has_syms:
            raise ValueError("daily_bars 不能同时指定 symbol 和 symbols")
        if not has_by_date and not has_sym and not has_syms:
            raise ValueError("daily_bars 须指定 trade_date、symbol+start+end 或 symbols+start+end")
        if has_by_date:
            parse_iso_date(params["trade_date"], "trade_date")
            return "by_date"
        if has_sym:
            normalize_symbol(params["symbol"])
        else:
            raw_syms = params["symbols"]
            if not raw_syms or not isinstance(raw_syms, (list, tuple, set)):
                raise ValueError("symbols 必须是非空列表")
            for sym in raw_syms:
                normalize_symbol(sym)
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        return "by_symbol" if has_sym else "by_symbols"

    if dataset == "daily_metrics":
        parse_iso_date(params.get("trade_date"), "trade_date")
        return "by_date"

    if dataset == "stock_list":
        return "all"

    if dataset == "concept_list":
        taxonomy = str(params.get("taxonomy") or "ths").strip().lower()
        if taxonomy not in TAXONOMIES:
            raise ValueError(f"taxonomy 必须是 {TAXONOMIES} 之一，收到: {taxonomy!r}")
        board_type = str(params.get("board_type") or "concept").strip().lower()
        if board_type not in BOARD_TYPES:
            raise ValueError(f"board_type 必须是 {BOARD_TYPES} 之一，收到: {board_type!r}")
        if taxonomy == "dc":
            parse_iso_date(params.get("trade_date"), "trade_date")
            return "dc_by_date"
        return "all"

    if dataset == "concept_members":
        raw_board = params.get("board_code")
        raw_symbols = params.get("symbols")
        if (raw_board is None) == (raw_symbols is None):
            raise ValueError("concept_members 须二选一指定 board_code 或 symbols")
        raw_tax = params.get("taxonomy")
        if raw_board is not None:
            bc = normalize_board_code(raw_board)
            inferred_tax = "dc" if bc.endswith(".DC") else "ths"
            taxonomy = str(raw_tax).strip().lower() if raw_tax is not None else inferred_tax
            if taxonomy != inferred_tax:
                raise ValueError(f"板块代码 {bc} 与 taxonomy={taxonomy!r} 不匹配")
            if taxonomy == "dc":
                parse_iso_date(params.get("trade_date"), "trade_date")
                return "dc_by_concept"
            return "by_concept"
        if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
            raise ValueError("concept_members 的 symbols 必须是非空列表")
        for sym in raw_symbols:
            normalize_symbol(sym)
        raw_btype = params.get("board_type")
        if raw_btype is not None:
            btype = str(raw_btype).strip().lower()
            if btype not in BOARD_TYPES:
                raise ValueError(f"board_type 必须是 {BOARD_TYPES} 之一，收到: {raw_btype!r}")
        taxonomy = str(raw_tax or "ths").strip().lower()
        if taxonomy not in TAXONOMIES:
            raise ValueError(f"taxonomy 必须是 {TAXONOMIES} 之一，收到: {taxonomy!r}")
        if taxonomy == "dc":
            parse_iso_date(params.get("trade_date"), "trade_date")
            return "dc_by_symbols"
        return "by_symbols"

    if dataset == "board_index_snapshot":
        raw_symbols = params.get("symbols")
        if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
            raise ValueError("board_index_snapshot 需要非空的 symbols 列表")
        for sym in raw_symbols:
            normalize_board_code(sym)
        return "by_symbols"

    if dataset == "board_index_bars":
        has_by_date = params.get("trade_date") is not None
        has_sym = params.get("symbol") is not None
        has_syms = params.get("symbols") is not None
        if has_by_date and (has_sym or has_syms or params.get("start") is not None or params.get("end") is not None):
            raise ValueError("board_index_bars 不能同时指定 trade_date 和 symbol/symbols")
        if has_sym and has_syms:
            raise ValueError("board_index_bars 不能同时指定 symbol 和 symbols")
        if not has_by_date and not has_sym and not has_syms:
            raise ValueError("board_index_bars 须指定 trade_date、symbol+start+end 或 symbols+start+end")
        if has_by_date:
            parse_iso_date(params["trade_date"], "trade_date")
            taxonomy = str(params.get("taxonomy") or "ths").strip().lower()
            if taxonomy not in TAXONOMIES:
                raise ValueError(f"taxonomy 必须是 {TAXONOMIES} 之一，收到: {taxonomy!r}")
            raw_btype = params.get("board_type")
            if raw_btype is not None:
                btype = str(raw_btype).strip().lower()
                if btype not in BOARD_TYPES:
                    raise ValueError(f"board_type 必须是 {BOARD_TYPES} 之一，收到: {raw_btype!r}")
            return "dc_by_date" if taxonomy == "dc" else "by_date"
        if has_sym:
            codes = [normalize_board_code(params["symbol"])]
        else:
            raw_syms = params["symbols"]
            if not raw_syms or not isinstance(raw_syms, (list, tuple, set)):
                raise ValueError("symbols 必须是非空列表")
            codes = [normalize_board_code(sym) for sym in raw_syms]
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        any_dc = any(c.endswith(".DC") for c in codes)
        all_dc = all(c.endswith(".DC") for c in codes)
        if any_dc and not all_dc:
            raise ValueError("board_index_bars 不能混用 .DC 与非 .DC 板块代码")
        raw_tax = params.get("taxonomy")
        taxonomy = str(raw_tax).strip().lower() if raw_tax is not None else ("dc" if all_dc else "ths")
        if taxonomy not in TAXONOMIES:
            raise ValueError(f"taxonomy 必须是 {TAXONOMIES} 之一，收到: {taxonomy!r}")
        if all_dc and taxonomy != "dc":
            raise ValueError("东财 .DC 代码必须使用 taxonomy='dc'")
        if not all_dc and taxonomy == "dc":
            raise ValueError("taxonomy='dc' 仅支持 .DC 板块代码")
        if taxonomy == "dc":
            return "dc_by_symbol" if has_sym else "dc_by_symbols"
        return "by_symbol" if has_sym else "by_symbols"

    if dataset == "limit_pool":
        parse_iso_date(params.get("trade_date"), "trade_date")
        pool_type = str(params.get("pool_type") or "all").strip().lower()
        if pool_type not in LIMIT_POOL_TYPES:
            raise ValueError(f"pool_type 必须是 {LIMIT_POOL_TYPES} 之一，收到: {pool_type!r}")
        return "by_date"

    if dataset == "limit_stats":
        parse_iso_date(params.get("trade_date"), "trade_date")
        return "by_date"

    if dataset in ("price_limits", "stock_moneyflow", "margin_trading", "block_trades"):
        has_by_date = params.get("trade_date") is not None
        has_by_symbol = any(params.get(k) is not None for k in ("symbol", "start", "end"))
        if has_by_date == has_by_symbol:
            raise ValueError(f"{dataset} 须二选一指定 trade_date 或 symbol+start+end")
        if has_by_date:
            parse_iso_date(params["trade_date"], "trade_date")
            return "by_date"
        normalize_symbol(params.get("symbol"))
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        return "by_symbol"

    if dataset == "auction_snapshot":
        raw_symbols = params.get("symbols")
        if not raw_symbols or not isinstance(raw_symbols, (list, tuple, set)):
            raise ValueError("auction_snapshot 需要非空的 symbols 列表")
        for sym in raw_symbols:
            normalize_symbol(sym)
        stage = str(params.get("stage") or "final").strip().lower()
        if stage not in AUCTION_STAGES:
            raise ValueError(f"stage 必须是 {AUCTION_STAGES} 之一，收到: {stage!r}")
        if params.get("trade_date") is not None:
            parse_iso_date(params["trade_date"], "trade_date")
        for key in ("max_wait_sec", "poll_interval_sec"):
            val = params.get(key)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0:
                    raise ValueError(f"{key} 必须为非负有限数值，收到: {val!r}")
        return "by_symbols"

    if dataset == "board_moneyflow":
        has_by_date = params.get("trade_date") is not None
        has_by_symbol = any(params.get(k) is not None for k in ("symbol", "start", "end"))
        if has_by_date == has_by_symbol:
            raise ValueError("board_moneyflow 须二选一指定 trade_date 或 symbol+start+end")
        if has_by_date:
            parse_iso_date(params["trade_date"], "trade_date")
            raw_btype = params.get("board_type")
            if raw_btype is not None:
                btype = str(raw_btype).strip().lower()
                if btype not in BOARD_TYPES:
                    raise ValueError(f"board_type 必须是 {BOARD_TYPES} 之一，收到: {raw_btype!r}")
            return "by_date"
        normalize_board_code(params.get("symbol"))
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        return "by_symbol"

    if dataset == "financial_ttm":
        parse_iso_date(params.get("trade_date"), "trade_date")
        raw_sym = params.get("symbol")
        if raw_sym is not None:
            normalize_symbol(raw_sym)
            return "by_symbol"
        return "by_date"

    if dataset == "shareholder_count":
        parse_iso_date(params.get("trade_date"), "trade_date")
        raw_lb = params.get("lookback_days")
        if raw_lb is not None:
            if isinstance(raw_lb, bool) or not isinstance(raw_lb, int) or raw_lb < 1:
                raise ValueError(f"lookback_days 必须是 >= 1 的整数，收到: {raw_lb!r}")
        raw_sym = params.get("symbol")
        if raw_sym is not None:
            normalize_symbol(raw_sym)
            return "by_symbol"
        return "by_date"

    if dataset == "top10_holders":
        parse_iso_date(params.get("trade_date"), "trade_date")
        scope = str(params.get("scope") or "float").strip().lower()
        if scope not in TOP10_SCOPES:
            raise ValueError(f"scope 必须是 {TOP10_SCOPES} 之一，收到: {scope!r}")
        raw_sym = params.get("symbol")
        if raw_sym is not None:
            normalize_symbol(raw_sym)
            return "by_symbol"
        return "by_date"

    if dataset in ("holder_trade", "share_float"):
        parse_iso_date(params.get("trade_date"), "trade_date")
        raw_win = params.get("window_days")
        if raw_win is not None:
            if isinstance(raw_win, bool) or not isinstance(raw_win, int) or raw_win < 1:
                raise ValueError(f"window_days 必须是 >= 1 的整数，收到: {raw_win!r}")
        raw_sym = params.get("symbol")
        if raw_sym is not None:
            normalize_symbol(raw_sym)
            return "by_symbol"
        return "by_date"

    if dataset in ("equity_pledge", "sw_industry"):
        parse_iso_date(params.get("trade_date"), "trade_date")
        raw_sym = params.get("symbol")
        if raw_sym is not None:
            normalize_symbol(raw_sym)
            return "by_symbol"
        return "by_date"

    if dataset == "dragon_tiger":
        if params.get("start") is not None or params.get("end") is not None:
            raise ValueError("dragon_tiger 仅支持 trade_date 或 trade_date+symbol，不支持 start/end")
        parse_iso_date(params.get("trade_date"), "trade_date")
        raw_inc = params.get("include_seats")
        if raw_inc is not None and not isinstance(raw_inc, bool):
            raise ValueError(f"include_seats 必须是布尔值，收到: {raw_inc!r}")
        raw_sym = params.get("symbol")
        if raw_sym is not None:
            normalize_symbol(raw_sym)
            return "by_symbol"
        return "by_date"

    if dataset in ("northbound_flow", "southbound_flow"):
        if params.get("symbol") is not None or params.get("symbols") is not None:
            raise ValueError(f"{dataset} 不支持 symbol/symbols 参数")
        has_by_date = params.get("trade_date") is not None
        has_range = any(params.get(k) is not None for k in ("start", "end"))
        if has_by_date == has_range:
            raise ValueError(f"{dataset} 须二选一指定 trade_date 或 start+end")
        if has_by_date:
            parse_iso_date(params["trade_date"], "trade_date")
            return "by_date"
        start_d = parse_iso_date(params.get("start"), "start")
        end_d = parse_iso_date(params.get("end"), "end")
        if start_d > end_d:
            raise ValueError("start 不能晚于 end")
        return "range"

    raise ValueError(f"未知数据集: {dataset!r}")


_validate_params = validate_params


def _last_good_snapshot_path(settings: Settings) -> Path:
    return settings.path("data") / "last_good" / "market_snapshot.json"


def _pit_daily_cache_path(
    settings: Settings,
    dataset: str,
    trade_date_iso: str,
    params: dict[str, Any],
) -> Path:
    suffix = ""
    if dataset == "top10_holders":
        scope = str(params.get("scope") or "float").strip().lower()
        if scope != "float":
            suffix = f"__scope_{scope}"
    elif dataset in ("holder_trade", "share_float"):
        raw_win = params.get("window_days")
        if raw_win is not None and int(raw_win) != 90:
            suffix = f"__window_{int(raw_win)}"
    elif dataset == "shareholder_count":
        raw_lb = params.get("lookback_days")
        if raw_lb is not None and int(raw_lb) != 400:
            suffix = f"__lookback_{int(raw_lb)}"
    return settings.path("data") / "cache" / dataset / f"{trade_date_iso}{suffix}.json"


def _load_pit_daily_cache(
    settings: Settings,
    dataset: str,
    trade_date_iso: str,
    params: dict[str, Any],
    configured_sources: list[str],
    req_fields: tuple[str, ...],
) -> DataResult | None:
    path = _pit_daily_cache_path(settings, dataset, trade_date_iso, params)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cached = DataResult.from_dict(payload)
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError):
        return None
    if not cached.records or cached.dataset != dataset:
        return None
    if cached.source not in configured_sources:
        return None
    if any(g.code == "POSSIBLY_TRUNCATED" for g in cached.gaps):
        return None
    if any(str(r.get("trade_date") or "") != trade_date_iso for r in cached.records[:5]):
        return None
    if dataset == "top10_holders":
        want_scope = str(params.get("scope") or "float").strip().lower()
        if str(cached.records[0].get("scope") or "float").strip().lower() != want_scope:
            return None
    if req_fields:
        sample = cached.records[0]
        if any(f not in sample for f in req_fields):
            return None
    note = (
        f"命中本地财报 PIT 缓存（{trade_date_iso}）"
        if dataset == "financial_ttm"
        else f"命中本地 {DATASETS[dataset]['label']} 缓存（{trade_date_iso}）"
    )
    cached.notes = list(cached.notes) + [note]
    return cached


def _save_pit_daily_cache(
    settings: Settings,
    dataset: str,
    trade_date_iso: str,
    params: dict[str, Any],
    result: DataResult,
) -> list[str]:
    if not result.records or any(g.code == "POSSIBLY_TRUNCATED" for g in result.gaps):
        return []
    path = _pit_daily_cache_path(settings, dataset, trade_date_iso, params)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(result.to_dict(), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return [f"{DATASETS[dataset]['label']}本地缓存写入失败: {exc}"]
    return []


def _save_last_good_snapshot(path: Path, result: DataResult) -> list[str]:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(result.to_dict(), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return [f"最近成功快照缓存写入失败: {exc}"]
    return []


def _load_last_good_snapshot(
    path: Path,
    *,
    now: Any,
    prior_gaps: list[Gap],
    prior_attempts: list[SourceAttempt],
    extra_notes: list[str],
) -> DataResult | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cached = DataResult.from_dict(payload)
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        extra_notes.append(f"读取历史成功快照失败: {exc}")
        return None

    if not cached.records:
        return None

    ref_time = cached.as_of or cached.received_at or cached.requested_at
    age_hours = max(0.0, (now - ref_time).total_seconds() / 3600.0)
    stale_gap = Gap(
        code="STALE_FALLBACK",
        message=f"实时源全部不可用，已回退至 {ref_time.isoformat()} 的缓存快照（距今 {age_hours:.1f} 小时）",
        source=cached.source,
    )
    cached.stale = True
    cached.gaps = list(prior_gaps) + list(cached.gaps) + [stale_gap]
    cached.attempts = list(prior_attempts) + list(cached.attempts)
    cached.notes = list(cached.notes) + list(extra_notes)
    return cached


def _skip_reason_for(
    src: str,
    dataset: str,
    shape: str,
    settings: Settings,
    req_fields: tuple[str, ...],
) -> tuple[SourceAttempt, Gap] | None:
    if src == "local_history" and not history.is_dataset_ready(dataset, settings):
        reason = (
            "本地历史库未初始化（需先执行历史库更新）"
            if dataset == "daily_bars"
            else "本地指数日线历史库未初始化（需先回填 aux/board_index_bars）"
        )
        return (
            SourceAttempt(
                source=src,
                ok=False,
                duration_sec=0.0,
                error_code="NO_DATA",
                skipped_reason=reason,
            ),
            Gap(code="NO_DATA", message=f"{src} {reason}", source=src),
        )

    if src == "baostock" and not baostock.is_baostock_installed():
        reason = "未安装可选依赖 baostock"
        return (
            SourceAttempt(
                source=src,
                ok=False,
                duration_sec=0.0,
                error_code="CAPABILITY_UNAVAILABLE",
                skipped_reason=reason,
            ),
            Gap(code="CAPABILITY_UNAVAILABLE", message=f"{src} {reason}", source=src),
        )

    adapter = SOURCES[src]
    cred_key = adapter.CREDENTIAL
    if cred_key and not settings.credential(cred_key):
        reason = f"缺少凭据 {cred_key}"
        return (
            SourceAttempt(
                source=src,
                ok=False,
                duration_sec=0.0,
                error_code="MISSING_CREDENTIAL",
                skipped_reason=reason,
            ),
            Gap(code="MISSING_CREDENTIAL", message=f"{src} {reason}", source=src),
        )

    cap = adapter.PROVIDES[dataset]
    if shape not in cap["shapes"]:
        reason = f"不支持 {shape} 查询方式"
        return (
            SourceAttempt(
                source=src,
                ok=False,
                duration_sec=0.0,
                error_code="CAPABILITY_UNAVAILABLE",
                skipped_reason=reason,
            ),
            Gap(code="CAPABILITY_UNAVAILABLE", message=f"{src} {reason}", source=src),
        )

    missing_req = [f for f in req_fields if f not in cap["fields"]]
    if missing_req:
        joined = ", ".join(missing_req)
        reason = f"未提供必需字段: {joined}"
        return (
            SourceAttempt(
                source=src,
                ok=False,
                duration_sec=0.0,
                error_code="FIELD_NOT_PROVIDED",
                skipped_reason=reason,
            ),
            Gap(
                code="FIELD_NOT_PROVIDED",
                message=f"{src} {reason}",
                source=src,
                field=missing_req[0] if len(missing_req) == 1 else None,
            ),
        )
    return None


def _sync_scope_health_updates(
    health_map: dict[str, dict[str, Any]],
    dataset: str,
    health_updates: dict[str, dict[str, Any]],
) -> None:
    suffix = f".{dataset}"
    for key, entry in health_map.items():
        if key.endswith(suffix) and key.partition(".")[0] and isinstance(entry, dict):
            health_updates[key] = dict(entry)


def _empty_result_error_code(gaps: list[Gap]) -> str:
    """当返回记录为空时提取首要失败码，避免被 FIELD_NOT_PROVIDED 掩盖 NO_DATA / HISTORY_COVERAGE。"""
    for g in gaps:
        if g.code != "FIELD_NOT_PROVIDED":
            return g.code
    return "NO_DATA"


def _auction_snapshots_dir(settings: Settings) -> Path:
    return settings.path("data") / "auction_snapshots"


def _save_auction_snapshot(
    settings: Settings,
    params: dict[str, Any],
    result: DataResult,
) -> list[str]:
    """将每次集合竞价拉取（含轮询/多源补缺及失败结果）实时追加落盘到私人目录。"""
    ref_dt = result.as_of or result.received_at or result.requested_at
    ref_sh = ref_dt.astimezone(SHANGHAI) if ref_dt.tzinfo is not None else ref_dt.replace(tzinfo=SHANGHAI)
    day_iso = ref_sh.date().isoformat()
    path = _auction_snapshots_dir(settings) / f"{day_iso}.jsonl"
    raw_syms = params.get("symbols") or ()
    norm_syms: list[str] = []
    for raw_s in raw_syms:
        try:
            norm_syms.append(normalize_symbol(raw_s))
        except ValueError:
            norm_syms.append(str(raw_s))
    payload = {
        "saved_at": now_shanghai().isoformat(),
        "trading_day": day_iso,
        "stage": str(params.get("stage") or "final").strip().lower(),
        "symbols": norm_syms,
        "result": result.to_dict(),
    }
    try:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with _AUCTION_ARCHIVE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fp:
                fp.write(line)
    except OSError as exc:
        return [f"集合竞价快照落盘失败: {exc}"]
    return []


def _log_dataset_fetch(
    dataset: str,
    result: DataResult,
    elapsed_sec: float,
) -> None:
    append_request_log(
        {
            "event": "dataset_fetch",
            "dataset": dataset,
            "source": result.source,
            "status": result.status,
            "record_count": len(result.records),
            "gap_count": len(result.gaps),
            "attempts": [asdict(a) for a in result.attempts],
            "duration_sec": round(elapsed_sec, 4),
        }
    )


def fetch(
    dataset: str,
    settings: Settings,
    *,
    required_fields: Iterable[str] = (),
    exclude_sources: Iterable[str] = (),
    allow_stale_fallback: bool = True,
    **params: Any,
) -> DataResult:
    """按配置顺序路由拉取标准化数据，记录健康统计并支持全市场快照缓存回退（不做本地冷却熔断拦截）。"""
    shape = validate_params(dataset, params)
    configured = _resolve_order(dataset, settings)
    excluded = frozenset(s.strip() for s in exclude_sources if isinstance(s, str) and s.strip())
    if excluded:
        configured = [src for src in configured if src not in excluded]
    requested_at = now_shanghai()
    req_fields = tuple(dict.fromkeys(required_fields))
    fetch_t0 = time.monotonic()

    with request_log_scope(settings.path("data") / "logs", settings=settings):
        if dataset in _PIT_DAILY_CACHE_DATASETS and shape == "by_date":
            td_iso = parse_iso_date(params["trade_date"], "trade_date").isoformat()
            cached_pit = _load_pit_daily_cache(settings, dataset, td_iso, params, configured, req_fields)
            if cached_pit is not None:
                _log_dataset_fetch(dataset, cached_pit, time.monotonic() - fetch_t0)
                return cached_pit

        h_path = health_file_path(settings)
        health_map, health_notes = load_health(h_path)
        skip_map = {
            src: _skip_reason_for(src, dataset, shape, settings, req_fields)
            for src in configured
        }
        callable_sources = [src for src in configured if skip_map[src] is None]
        ordered_callable = order_by_health(callable_sources, dataset, health_map, requested_at)
        callable_iter = iter(ordered_callable)
        ordered = [
            src if skip_map[src] is not None else next(callable_iter)
            for src in configured
        ]

        attempts: list[SourceAttempt] = []
        gaps: list[Gap] = []
        bypassed_field_gap_ids: set[int] = set()
        health_updates: dict[str, dict[str, Any]] = {}
        prior_notes: list[str] = list(health_notes)

        for src in ordered:
            skip = skip_map[src]
            if skip is not None:
                skip_attempt, skip_gap = skip
                attempts.append(skip_attempt)
                if skip_attempt.error_code == "FIELD_NOT_PROVIDED":
                    bypassed_field_gap_ids.add(id(skip_gap))
                gaps.append(skip_gap)
                continue

            key = health_key(src, dataset)
            adapter = SOURCES[src]
            cred = settings.credential(adapter.CREDENTIAL) if adapter.CREDENTIAL else None
            t0 = time.monotonic()
            try:
                if src == "local_history":
                    fetcher = getattr(history, f"fetch_{dataset}")
                    result = fetcher(params, settings)
                else:
                    fetcher = getattr(adapter, f"fetch_{dataset}")
                    result = fetcher(params, cred)
            except SourceError as exc:
                dur = time.monotonic() - t0
                attempts.append(
                    SourceAttempt(source=src, ok=False, duration_sec=dur, error_code=exc.code)
                )
                gaps.append(
                    Gap(code=exc.code, message=f"{src} 请求失败: {exc.message}", source=src)
                )
                if exc.code not in _NON_HEALTH_ERROR_CODES:
                    entry = record_failure(
                        health_map, src, dataset, dur, exc.code, exc.message, now_shanghai()
                    )
                    health_updates[key] = entry
                continue

            dur = time.monotonic() - t0
            if not result.records:
                err_code = _empty_result_error_code(result.gaps)
                attempts.append(
                    SourceAttempt(source=src, ok=False, duration_sec=dur, error_code=err_code)
                )
                gaps.extend(result.gaps)
                prior_notes.extend(result.notes)
                continue

            attempts.append(SourceAttempt(source=src, ok=True, duration_sec=dur))
            entry = record_success(health_map, src, dataset, dur, now_shanghai())
            _sync_scope_health_updates(health_map, dataset, health_updates)
            health_updates[key] = entry
            write_notes = save_health(h_path, health_updates)

            snapshot_notes: list[str] = []
            if dataset == "market_snapshot":
                snapshot_notes = _save_last_good_snapshot(
                    _last_good_snapshot_path(settings), result
                )
            elif dataset in _PIT_DAILY_CACHE_DATASETS and shape == "by_date":
                td_iso = parse_iso_date(params["trade_date"], "trade_date").isoformat()
                snapshot_notes = _save_pit_daily_cache(settings, dataset, td_iso, params, result)

            if dataset == "stock_list":
                _supplement_stock_list(
                    result,
                    ordered=ordered,
                    settings=settings,
                    attempts=attempts,
                    health_map=health_map,
                    health_updates=health_updates,
                    now_dt=requested_at,
                )
                write_notes = save_health(h_path, health_updates)
            elif dataset == "auction_snapshot":
                _supplement_auction_snapshot(
                    result,
                    ordered=ordered,
                    params=params,
                    settings=settings,
                    attempts=attempts,
                    health_map=health_map,
                    health_updates=health_updates,
                    now_dt=requested_at,
                )
                write_notes = save_health(h_path, health_updates)

            req_satisfied = bool(req_fields) and not any(
                g.code == "FIELD_NOT_PROVIDED" and g.field in req_fields for g in result.gaps
            )
            effective_prior_gaps = (
                [g for g in gaps if id(g) not in bypassed_field_gap_ids]
                if req_satisfied and bypassed_field_gap_ids
                else gaps
            )
            result.attempts = attempts
            result.gaps = effective_prior_gaps + list(result.gaps)
            result.notes = list(result.notes) + prior_notes + write_notes + snapshot_notes
            if dataset == "auction_snapshot":
                result.notes.extend(_save_auction_snapshot(settings, params, result))
            _log_dataset_fetch(dataset, result, time.monotonic() - fetch_t0)
            return result

        write_notes = save_health(h_path, health_updates)
        prior_notes.extend(write_notes)

        if dataset == "market_snapshot" and allow_stale_fallback:
            cached = _load_last_good_snapshot(
                _last_good_snapshot_path(settings),
                now=requested_at,
                prior_gaps=gaps,
                prior_attempts=attempts,
                extra_notes=prior_notes,
            )
            if cached is not None:
                _log_dataset_fetch(dataset, cached, time.monotonic() - fetch_t0)
                return cached

        failed_result = DataResult(
            dataset=dataset,
            source=None,
            endpoint=None,
            requested_at=requested_at,
            received_at=None,
            as_of=None,
            units={},
            records=[],
            gaps=gaps,
            attempts=attempts,
            notes=prior_notes,
        )
        if dataset == "auction_snapshot":
            failed_result.notes.extend(_save_auction_snapshot(settings, params, failed_result))
        _log_dataset_fetch(dataset, failed_result, time.monotonic() - fetch_t0)
        return failed_result


_PROBE_SPECS: dict[str, tuple[dict[str, Any], ...]] = {
    "trade_calendar": ({"shape": "range", "mode": "date_range"},),
    "market_snapshot": ({"shape": "all", "mode": "direct", "params": {}},),
    "realtime_quote": ({"shape": "by_symbols", "mode": "direct", "params": {"symbols": ["600000.SH"]}},),
    "daily_bars": (
        {"shape": "by_symbol", "mode": "date_range", "params": {"symbol": "600000.SH"}},
        {"shape": "by_date", "mode": "by_date_fallback"},
    ),
    "daily_metrics": ({"shape": "by_date", "mode": "by_date_fallback"},),
    "stock_list": ({"shape": "all", "mode": "direct", "params": {}},),
    "concept_list": ({"shape": "all", "mode": "direct", "params": {"board_type": "concept"}},),
    "concept_members": (
        {"shape": "by_concept", "mode": "direct", "params": {"board_code": "886042.TI"}},
        {
            "shape": "by_symbols",
            "mode": "direct",
            "sources": ("fuyao",),
            "params": {"symbols": ["600519.SH"], "board_type": "concept"},
        },
    ),
    "board_index_snapshot": (
        {
            "shape": "by_symbols",
            "mode": "direct",
            "sources": ("fuyao",),
            "params": {"symbols": ["000001.SH", "886042.TI"]},
        },
        {
            "shape": "by_symbols",
            "mode": "direct",
            "sources": ("tencent",),
            "params": {"symbols": ["000001.SH", "000300.SH"]},
        },
    ),
    "board_index_bars": (
        {
            "shape": "by_symbol",
            "mode": "date_range",
            "sources": ("fuyao",),
            "params": {"symbol": "886042.TI"},
        },
        {
            "shape": "by_symbol",
            "mode": "date_range",
            "sources": ("local_history",),
            "params": {"symbol": "000300.SH"},
        },
        {"shape": "by_date", "mode": "by_date_fallback", "sources": ("tushare",)},
    ),
    "limit_pool": (
        {"shape": "by_date", "mode": "by_date_fallback", "extra_params": {"pool_type": "limit_up"}},
    ),
    "limit_stats": (
        {
            "shape": "by_date",
            "mode": "by_date_fallback",
            "fallback_codes": ("NO_DATA", "HISTORY_COVERAGE", "INVALID_REQUEST"),
        },
    ),
    "price_limits": ({"shape": "by_date", "mode": "by_date_fallback"},),
    "auction_snapshot": (
        {"shape": "by_symbols", "mode": "direct", "params": {"symbols": ["600000.SH"], "max_wait_sec": 0}},
    ),
    "stock_moneyflow": ({"shape": "by_date", "mode": "by_date_fallback"},),
    "board_moneyflow": (
        {"shape": "by_date", "mode": "by_date_fallback", "extra_params": {"board_type": "concept"}},
    ),
    "financial_ttm": (
        {"shape": "by_symbol", "mode": "by_date_fallback", "extra_params": {"symbol": "600519.SH"}},
    ),
    "shareholder_count": (
        {"shape": "by_symbol", "mode": "by_date_fallback", "extra_params": {"symbol": "600519.SH"}},
    ),
    "top10_holders": (
        {"shape": "by_symbol", "mode": "by_date_fallback", "extra_params": {"symbol": "600519.SH"}},
    ),
    "holder_trade": (
        {"shape": "by_date", "mode": "by_date_fallback", "extra_params": {"window_days": 30}},
    ),
    "equity_pledge": ({"shape": "by_date", "mode": "by_date_fallback"},),
    "share_float": (
        {"shape": "by_date", "mode": "by_date_fallback", "extra_params": {"window_days": 30}},
    ),
    "sw_industry": (
        {"shape": "by_symbol", "mode": "by_date_fallback", "extra_params": {"symbol": "600519.SH"}},
    ),
    "dragon_tiger": (
        {"shape": "by_date", "mode": "by_date_fallback", "extra_params": {"include_seats": False}},
    ),
    "margin_trading": (
        {"shape": "by_symbol", "mode": "date_range", "params": {"symbol": "600519.SH"}},
    ),
    "northbound_flow": ({"shape": "range", "mode": "date_range"},),
    "southbound_flow": ({"shape": "range", "mode": "date_range"},),
    "block_trades": ({"shape": "by_date", "mode": "by_date_fallback"},),
}


def _probe_calendar_days(settings: Settings, now_dt: Any) -> list[str]:
    today = now_dt.date()
    start_str = (today - timedelta(days=15)).isoformat()
    end_str = today.isoformat()
    for src in _resolve_order("trade_calendar", settings):
        if src == "baostock" and not baostock.is_baostock_installed():
            continue
        adapter = SOURCES[src]
        cred = settings.credential(adapter.CREDENTIAL) if adapter.CREDENTIAL else None
        if adapter.CREDENTIAL and not cred:
            continue
        try:
            res = adapter.fetch_trade_calendar({"start": start_str, "end": end_str}, cred)
        except SourceError:
            continue
        if res.records:
            days = sorted({str(r["trade_date"]) for r in res.records if r["trade_date"] <= end_str}, reverse=True)
            if days:
                return days[:2]
    return [end_str, (today - timedelta(days=1)).isoformat()]


def _run_probe(
    src: str,
    dataset: str,
    shape: str,
    params: dict[str, Any],
    settings: Settings,
    health_map: dict[str, dict[str, Any]],
    health_updates: dict[str, dict[str, Any]],
    probe_date: str | None = None,
) -> dict[str, Any]:
    adapter = SOURCES[src]
    cred = settings.credential(adapter.CREDENTIAL) if adapter.CREDENTIAL else None
    t0 = time.monotonic()
    try:
        if src == "local_history":
            fetcher = getattr(history, f"fetch_{dataset}")
            res = fetcher(params, settings)
        else:
            fetcher = getattr(adapter, f"fetch_{dataset}")
            res = fetcher(params, cred)
    except SourceError as exc:
        dur = round(time.monotonic() - t0, 4)
        if exc.code not in _NON_HEALTH_ERROR_CODES:
            entry = record_failure(health_map, src, dataset, dur, exc.code, exc.message, now_shanghai())
            health_updates[health_key(src, dataset)] = entry
        out: dict[str, Any] = {
            "source": src,
            "shape": shape,
            "ok": False,
            "duration_sec": dur,
            "count": 0,
            "error_code": exc.code,
        }
        if probe_date is not None:
            out["probe_date"] = probe_date
        return out

    dur = round(time.monotonic() - t0, 4)
    ok = bool(res.records)
    err_code = None if ok else _empty_result_error_code(res.gaps)
    if ok:
        entry = record_success(health_map, src, dataset, dur, now_shanghai())
        _sync_scope_health_updates(health_map, dataset, health_updates)
        health_updates[health_key(src, dataset)] = entry
    out = {
        "source": src,
        "shape": shape,
        "ok": ok,
        "duration_sec": dur,
        "count": len(res.records),
        "error_code": err_code,
    }
    if probe_date is not None:
        out["probe_date"] = probe_date
    return out


def _probe_by_date_with_fallback(
    src: str,
    dataset: str,
    shape: str,
    probe_days: list[str],
    settings: Settings,
    health_map: dict[str, dict[str, Any]],
    health_updates: dict[str, dict[str, Any]],
    *,
    extra_params: dict[str, Any] | None = None,
    fallback_codes: tuple[str, ...] = ("NO_DATA", "HISTORY_COVERAGE"),
) -> dict[str, Any]:
    first_day = probe_days[0]
    base_params = dict(extra_params or {})
    p_res = _run_probe(
        src,
        dataset,
        shape,
        {**base_params, "trade_date": first_day},
        settings,
        health_map,
        health_updates,
        probe_date=first_day,
    )
    if not p_res["ok"] and p_res["error_code"] in fallback_codes and len(probe_days) > 1:
        prev_day = probe_days[1]
        p_res = _run_probe(
            src,
            dataset,
            shape,
            {**base_params, "trade_date": prev_day},
            settings,
            health_map,
            health_updates,
            probe_date=prev_day,
        )
        p_res["fallback_from"] = first_day
    return p_res


def _execute_dataset_probes(
    src: str,
    dataset: str,
    probe_days: list[str],
    start_15d: str,
    end_today: str,
    settings: Settings,
    health_map: dict[str, dict[str, Any]],
    health_updates: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    adapter = SOURCES[src]
    shapes = adapter.PROVIDES[dataset]["shapes"]
    out: list[dict[str, Any]] = []
    for spec in _PROBE_SPECS[dataset]:
        allowed_sources = spec.get("sources")
        if allowed_sources is not None and src not in allowed_sources:
            continue
        shape = spec["shape"]
        if shape not in shapes:
            continue
        mode = spec["mode"]
        if mode == "direct":
            out.append(
                _run_probe(
                    src,
                    dataset,
                    shape,
                    dict(spec.get("params") or {}),
                    settings,
                    health_map,
                    health_updates,
                )
            )
        elif mode == "date_range":
            params = {**(spec.get("params") or {}), "start": start_15d, "end": end_today}
            out.append(
                _run_probe(
                    src,
                    dataset,
                    shape,
                    params,
                    settings,
                    health_map,
                    health_updates,
                )
            )
        elif mode == "by_date_fallback":
            out.append(
                _probe_by_date_with_fallback(
                    src,
                    dataset,
                    shape,
                    probe_days,
                    settings,
                    health_map,
                    health_updates,
                    extra_params=spec.get("extra_params"),
                    fallback_codes=spec.get("fallback_codes", ("NO_DATA", "HISTORY_COVERAGE")),
                )
            )
    return out


def _derived_year_sort_key(path: Path) -> tuple[int, str]:
    stem = path.stem
    if "=" in stem:
        raw_yr = stem.split("=", 1)[1]
        try:
            return (int(raw_yr), path.name)
        except ValueError:
            pass
    return (-1, path.name)


def _scan_derived_datasets(settings: Settings) -> dict[str, dict[str, Any]]:
    """只读扫描 `data/history/_derived/<name>/year=*.parquet` 最新覆盖日期（惰性加载 polars）。"""
    derived_root = settings.path("data") / "history" / "_derived"
    if not derived_root.is_dir():
        return {}

    candidates: list[tuple[str, list[Path]]] = []
    try:
        entries = sorted(derived_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return {}
    for entry in entries:
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        try:
            parts = sorted(entry.glob("year=*.parquet"), key=_derived_year_sort_key)
        except OSError:
            continue
        if parts:
            candidates.append((entry.name, parts))

    if not candidates:
        return {}

    try:
        import polars as pl
    except ImportError:
        return {}

    out: dict[str, dict[str, Any]] = {}
    for name, parts in candidates:
        try:
            max_date: str | None = None
            for part in reversed(parts):
                lf = pl.scan_parquet(str(part))
                cols = lf.collect_schema().names()
                if "trade_date" not in cols:
                    break
                raw_max = lf.select(pl.col("trade_date").max()).collect().item()
                if raw_max is not None:
                    text = str(raw_max).strip()
                    if text:
                        max_date = text[:10]
                        break
            out[name] = {"files": len(parts), "max_date": max_date}
        except Exception:
            continue
    return out


def doctor(settings: Settings, *, probe: bool = False) -> dict[str, Any]:
    """返回各数据集的可用渠道、不可用原因、生效渠道、健康状态及可选实时探测结果。"""
    now_dt = now_shanghai()
    h_path = health_file_path(settings)
    health_map, health_notes = load_health(h_path)
    health_updates: dict[str, dict[str, Any]] = {}

    with request_log_scope(settings.path("data") / "logs", settings=settings):
        return _doctor_impl(settings, probe=probe, now_dt=now_dt, h_path=h_path, health_map=health_map, health_notes=health_notes, health_updates=health_updates)


def _doctor_impl(
    settings: Settings,
    *,
    probe: bool,
    now_dt: Any,
    h_path: Path,
    health_map: dict[str, dict[str, Any]],
    health_notes: list[str],
    health_updates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    probe_days: list[str] = []
    if probe:
        probe_days = _probe_calendar_days(settings, now_dt)

    today = now_dt.date()
    start_15d = (today - timedelta(days=15)).isoformat()
    end_today = today.isoformat()

    dataset_rows: list[dict[str, Any]] = []
    for dataset, spec in DATASETS.items():
        configured = _resolve_order(dataset, settings)
        available: list[str] = []
        pending: list[dict[str, str]] = []

        for src in configured:
            adapter = SOURCES[src]
            if src == "local_history" and not history.is_dataset_ready(dataset, settings):
                reason = "本地历史库未初始化" if dataset == "daily_bars" else "本地指数日线历史库未初始化"
                pending.append({"source": src, "reason": reason})
                continue
            if src == "baostock" and not baostock.is_baostock_installed():
                pending.append({"source": src, "reason": "CAPABILITY_UNAVAILABLE: 未安装可选依赖 baostock"})
                continue
            cred_key = adapter.CREDENTIAL
            if cred_key and not settings.credential(cred_key):
                pending.append({"source": src, "reason": f"缺少 {cred_key}"})
            else:
                available.append(src)

        ordered = order_by_health(available, dataset, health_map, now_dt)
        effective = ordered[0] if ordered else None
        usable = effective is not None
        wait_sec = round(retry_after_seconds(available, dataset, health_map, now_dt), 1) if available else 0.0

        if usable:
            display = f"{spec['label']} ← {effective}"
        else:
            reasons = "、".join(dict.fromkeys(item["reason"] for item in pending)) or "无可用源"
            display = f"{spec['label']} ← 无可用源({reasons})"

        probes: list[dict[str, Any]] = []
        if probe:
            for src in available:
                probes.extend(
                    _execute_dataset_probes(
                        src,
                        dataset,
                        probe_days,
                        start_15d,
                        end_today,
                        settings,
                        health_map,
                        health_updates,
                    )
                )

        row: dict[str, Any] = {
            "id": dataset,
            "label": spec["label"],
            "candidates": ordered,
            "pending": pending,
            "effective": effective,
            "usable": usable,
            "retry_after_seconds": wait_sec,
            "display": display,
            "health": {src: health_map.get(health_key(src, dataset)) for src in configured},
        }
        if probe:
            row["probes"] = probes
        dataset_rows.append(row)

    if health_updates:
        health_notes.extend(save_health(h_path, health_updates))
        for row in dataset_rows:
            dataset = row["id"]
            for src in row["health"]:
                row["health"][src] = health_map.get(health_key(src, dataset))

    return {
        "checked_at": now_dt.isoformat(),
        "datasets": dataset_rows,
        "history": history.manifest(settings),
        "derived_datasets": _scan_derived_datasets(settings),
        "health_file": str(h_path),
        "notes": health_notes,
    }


def _supplement_stock_list(
    result: DataResult,
    *,
    ordered: list[str],
    settings: Settings,
    attempts: list[SourceAttempt],
    health_map: dict[str, dict[str, Any]],
    health_updates: dict[str, dict[str, Any]],
    now_dt: Any,
) -> None:
    """当主源 stock_list 缺少标准字段（如 industry、list_date）时，从后续可用渠道自动补齐。"""
    if not result.records:
        return
    check_fields = ("name", "industry", "list_date")
    missing_fields = [
        f for f in check_fields if all(row.get(f) is None for row in result.records)
    ]
    if not missing_fields:
        return

    for sup_src in ordered:
        if sup_src == result.source:
            continue
        adapter = SOURCES.get(sup_src)
        if adapter is None or "stock_list" not in adapter.PROVIDES:
            continue
        cap_fields = adapter.PROVIDES["stock_list"]["fields"]
        can_provide = [f for f in missing_fields if f in cap_fields]
        if not can_provide:
            continue
        cred_key = adapter.CREDENTIAL
        cred = settings.credential(cred_key) if cred_key else None
        if cred_key and not cred:
            continue

        t0 = time.monotonic()
        try:
            sup_res = adapter.fetch_stock_list({}, cred)
        except SourceError as exc:
            dur = time.monotonic() - t0
            attempts.append(SourceAttempt(source=sup_src, ok=False, duration_sec=dur, error_code=exc.code))
            if exc.code not in _NON_HEALTH_ERROR_CODES:
                entry = record_failure(health_map, sup_src, "stock_list", dur, exc.code, exc.message, now_dt)
                health_updates[health_key(sup_src, "stock_list")] = entry
            continue

        dur = time.monotonic() - t0
        if not sup_res.records:
            err_code = sup_res.gaps[0].code if sup_res.gaps else "NO_DATA"
            attempts.append(SourceAttempt(source=sup_src, ok=False, duration_sec=dur, error_code=err_code))
            continue

        attempts.append(SourceAttempt(source=sup_src, ok=True, duration_sec=dur))
        entry = record_success(health_map, sup_src, "stock_list", dur, now_dt)
        _sync_scope_health_updates(health_map, "stock_list", health_updates)
        health_updates[health_key(sup_src, "stock_list")] = entry

        by_sym = {str(r["symbol"]): r for r in sup_res.records if r.get("symbol")}
        filled_fields: set[str] = set()
        for row in result.records:
            sup_row = by_sym.get(str(row.get("symbol") or ""))
            if not sup_row:
                continue
            for field in can_provide:
                if row.get(field) is None and sup_row.get(field) is not None:
                    row[field] = sup_row[field]
                    filled_fields.add(field)

        if filled_fields:
            result.gaps = [
                g
                for g in result.gaps
                if not (g.code == "FIELD_NOT_PROVIDED" and g.field in filled_fields)
            ]
            for field in sorted(filled_fields):
                if field in sup_res.units:
                    result.units[field] = sup_res.units[field]
            result.source = f"{result.source}+{sup_src}" if result.source else sup_src
            result.notes.append(f"已由 {sup_src} 补齐字段: {', '.join(sorted(filled_fields))}")
            missing_fields = [f for f in missing_fields if f not in filled_fields]
            if not missing_fields:
                break


_AUCTION_CORE_FIELDS = (
    "auction_price",
    "prev_close",
    "auction_amount",
    "auction_volume",
    "auction_turnover_pct",
)
_AUCTION_MERGE_FIELDS = (
    "name",
    "auction_price",
    "auction_pct",
    "auction_volume",
    "auction_amount",
    "auction_unmatched",
    "auction_turnover_pct",
    "auction_yesterday_ratio_pct",
    "auction_volume_ratio",
    "prev_close",
    "open",
    "last",
    "float_mv",
)


def _is_auction_row_ready(row: dict[str, Any]) -> bool:
    status = str(row.get("data_status") or "").strip().lower()
    return (
        status != "not_ready"
        and row.get("auction_price") is not None
        and row.get("prev_close") is not None
    )


def _prev_trading_day(settings: Settings, today_d: date) -> str | None:
    start_iso = (today_d - timedelta(days=20)).isoformat()
    end_iso = (today_d - timedelta(days=1)).isoformat()
    for src in _resolve_order("trade_calendar", settings):
        if src == "baostock" and not baostock.is_baostock_installed():
            continue
        adapter = SOURCES[src]
        cred = settings.credential(adapter.CREDENTIAL) if adapter.CREDENTIAL else None
        if adapter.CREDENTIAL and not cred:
            continue
        try:
            res = adapter.fetch_trade_calendar({"start": start_iso, "end": end_iso}, cred)
        except SourceError:
            continue
        days = sorted(
            str(r["trade_date"])
            for r in res.records
            if r.get("trade_date") and str(r["trade_date"]) <= end_iso
        )
        if days:
            return days[-1]
    return None


def _latest_volumes_before(
    records: list[dict[str, Any]],
    today_iso: str,
    *,
    required_date: str | None = None,
) -> dict[str, float]:
    best: dict[str, tuple[str, float]] = {}
    for row in records:
        raw_sym = row.get("symbol")
        td = str(row.get("trade_date") or "")
        vol = row.get("volume")
        if not raw_sym or not td or td >= today_iso or vol is None:
            continue
        if required_date is not None and td != required_date:
            continue
        try:
            sym = normalize_symbol(str(raw_sym))
            vol_f = float(vol)
        except (ValueError, TypeError):
            continue
        if vol_f <= 0:
            continue
        prev = best.get(sym)
        if prev is None or td > prev[0]:
            best[sym] = (td, vol_f)
    return {sym: pair[1] for sym, pair in best.items()}


def _fill_auction_yesterday_ratio(
    result: DataResult,
    *,
    by_sym: dict[str, dict[str, Any]],
    req_symbols: list[str],
    settings: Settings,
    now_dt: Any,
) -> None:
    need_syms = [
        sym
        for sym in req_symbols
        if sym in by_sym
        and by_sym[sym].get("auction_yesterday_ratio_pct") is None
        and by_sym[sym].get("auction_volume") is not None
        and float(by_sym[sym]["auction_volume"]) >= 0
    ]
    if not need_syms:
        return

    ref_dt = result.as_of or result.received_at or now_dt
    ref_sh = ref_dt.astimezone(SHANGHAI) if ref_dt.tzinfo is not None else ref_dt.replace(tzinfo=SHANGHAI)
    today_d = ref_sh.date()
    today_iso = today_d.isoformat()
    start_iso = (today_d - timedelta(days=20)).isoformat()
    end_iso = (today_d - timedelta(days=1)).isoformat()

    prev_td = _prev_trading_day(settings, today_d)
    prev_vols: dict[str, float] = {}
    if history.is_ready(settings):
        try:
            lh_res = history.fetch_daily_bars(
                {"symbols": need_syms, "start": start_iso, "end": end_iso},
                settings,
            )
            prev_vols.update(
                _latest_volumes_before(lh_res.records, today_iso, required_date=prev_td)
            )
        except SourceError:
            pass

    missing_vol_syms = [s for s in need_syms if s not in prev_vols]
    if missing_vol_syms:
        query_start = prev_td or start_iso
        query_end = prev_td or end_iso
        for src in _resolve_order("daily_bars", settings):
            if src == "local_history":
                continue
            if src == "baostock" and not baostock.is_baostock_installed():
                continue
            adapter = SOURCES.get(src)
            if adapter is None or "daily_bars" not in adapter.PROVIDES:
                continue
            cred = settings.credential(adapter.CREDENTIAL) if adapter.CREDENTIAL else None
            if adapter.CREDENTIAL and not cred:
                continue
            shapes = adapter.PROVIDES["daily_bars"]["shapes"]
            rows: list[dict[str, Any]] = []
            try:
                if "by_symbols" in shapes:
                    rows = adapter.fetch_daily_bars(
                        {"symbols": missing_vol_syms, "start": query_start, "end": query_end},
                        cred,
                    ).records
                elif "by_date" in shapes and prev_td is not None:
                    rows = adapter.fetch_daily_bars({"trade_date": prev_td}, cred).records
                elif "by_symbol" in shapes:
                    for sym in missing_vol_syms:
                        rows.extend(
                            adapter.fetch_daily_bars(
                                {"symbol": sym, "start": query_start, "end": query_end},
                                cred,
                            ).records
                        )
            except SourceError:
                continue
            found = _latest_volumes_before(rows, today_iso, required_date=prev_td)
            prev_vols.update(found)
            missing_vol_syms = [s for s in need_syms if s not in prev_vols]
            if not missing_vol_syms:
                break

    filled_syms: list[str] = []
    for sym in need_syms:
        p_vol = prev_vols.get(sym)
        if p_vol is None or p_vol <= 0:
            continue
        auc_vol = float(by_sym[sym]["auction_volume"])
        by_sym[sym]["auction_yesterday_ratio_pct"] = round(auc_vol / p_vol * 100.0, 4)
        filled_syms.append(sym)

    if filled_syms:
        result.units["auction_yesterday_ratio_pct"] = "%"
        result.gaps = [
            g
            for g in result.gaps
            if not (g.code == "FIELD_NOT_PROVIDED" and g.field == "auction_yesterday_ratio_pct")
        ]
        result.notes.append(
            f"已结合前一日成交量补算占昨量比例（{len(filled_syms)} 只: {', '.join(filled_syms)}）"
        )


def _supplement_auction_snapshot(
    result: DataResult,
    *,
    ordered: list[str],
    params: dict[str, Any],
    settings: Settings,
    attempts: list[SourceAttempt],
    health_map: dict[str, dict[str, Any]],
    health_updates: dict[str, dict[str, Any]],
    now_dt: Any,
) -> None:
    """当主源 auction_snapshot 存在未就绪/空价格或缺失量额字段时，按序调用备用源字段级补缺。"""
    req_symbols = list(dict.fromkeys(normalize_symbol(s) for s in params["symbols"]))
    by_sym: dict[str, dict[str, Any]] = {}
    for row in result.records:
        raw_sym = row.get("symbol")
        if raw_sym:
            by_sym[normalize_symbol(str(raw_sym))] = row

    def _needs_backup(sym: str) -> bool:
        row = by_sym.get(sym)
        if row is None or not _is_auction_row_ready(row):
            return True
        return any(row.get(f) is None for f in _AUCTION_CORE_FIELDS)

    tried_sources = {a.source for a in attempts}
    for sup_src in ordered:
        if sup_src == result.source or sup_src in tried_sources:
            continue
        need_syms = [s for s in req_symbols if _needs_backup(s)]
        if not need_syms:
            break
        adapter = SOURCES.get(sup_src)
        if adapter is None or "auction_snapshot" not in adapter.PROVIDES:
            continue
        cred_key = adapter.CREDENTIAL
        cred = settings.credential(cred_key) if cred_key else None
        if cred_key and not cred:
            continue

        tried_sources.add(sup_src)
        sup_params = {**params, "symbols": need_syms, "max_wait_sec": 0}
        t0 = time.monotonic()
        try:
            sup_res = adapter.fetch_auction_snapshot(sup_params, cred)
        except SourceError as exc:
            dur = time.monotonic() - t0
            attempts.append(SourceAttempt(source=sup_src, ok=False, duration_sec=dur, error_code=exc.code))
            if exc.code not in _NON_HEALTH_ERROR_CODES:
                entry = record_failure(health_map, sup_src, "auction_snapshot", dur, exc.code, exc.message, now_dt)
                health_updates[health_key(sup_src, "auction_snapshot")] = entry
            continue

        dur = time.monotonic() - t0
        if not sup_res.records:
            err_code = _empty_result_error_code(sup_res.gaps)
            attempts.append(SourceAttempt(source=sup_src, ok=False, duration_sec=dur, error_code=err_code))
            continue

        attempts.append(SourceAttempt(source=sup_src, ok=True, duration_sec=dur))
        entry = record_success(health_map, sup_src, "auction_snapshot", dur, now_dt)
        _sync_scope_health_updates(health_map, "auction_snapshot", health_updates)
        health_updates[health_key(sup_src, "auction_snapshot")] = entry

        sup_by_sym = {
            normalize_symbol(str(r["symbol"])): r for r in sup_res.records if r.get("symbol")
        }
        filled_fields: set[str] = set()
        touched_syms: list[str] = []
        for sym in need_syms:
            sup_row = sup_by_sym.get(sym)
            if not sup_row:
                continue
            cur = by_sym.get(sym)
            if cur is None:
                by_sym[sym] = dict(sup_row)
                touched_syms.append(sym)
                for field in _AUCTION_MERGE_FIELDS:
                    if sup_row.get(field) is not None:
                        filled_fields.add(field)
                continue

            was_not_ready = not _is_auction_row_ready(cur)
            row_changed = False
            for field in _AUCTION_MERGE_FIELDS:
                if cur.get(field) is None and sup_row.get(field) is not None:
                    cur[field] = sup_row[field]
                    filled_fields.add(field)
                    row_changed = True
            if was_not_ready and sup_row.get("auction_price") is not None and sup_row.get("prev_close") is not None:
                cur["data_status"] = sup_row.get("data_status") or "final"
                if sup_row.get("auction_phase"):
                    cur["auction_phase"] = sup_row["auction_phase"]
                row_changed = True
            if (
                cur.get("auction_pct") is None
                and cur.get("auction_price") is not None
                and cur.get("prev_close") is not None
                and float(cur["prev_close"]) > 0
            ):
                cur["auction_pct"] = round(
                    (float(cur["auction_price"]) / float(cur["prev_close"]) - 1.0) * 100.0, 4
                )
                filled_fields.add("auction_pct")
                row_changed = True
            if row_changed:
                touched_syms.append(sym)

        if touched_syms:
            result.records = [by_sym[s] for s in req_symbols if s in by_sym]
            if result.as_of is None and sup_res.as_of is not None:
                result.as_of = sup_res.as_of
            for field in sorted(filled_fields):
                if field in sup_res.units:
                    result.units[field] = sup_res.units[field]
            recovered_syms = {s for s in touched_syms if s in by_sym and _is_auction_row_ready(by_sym[s])}
            all_ready = bool(result.records) and all(_is_auction_row_ready(r) for r in result.records)
            result.gaps = [
                g
                for g in result.gaps
                if not (
                    (g.code == "FIELD_NOT_PROVIDED" and g.field in filled_fields)
                    or (g.code == "NO_DATA" and g.symbol in recovered_syms)
                    or (g.code == "NO_DATA" and g.symbol is None and all_ready)
                )
            ]
            src_parts = [p for p in str(result.source or "").split("+") if p]
            if sup_src not in src_parts:
                src_parts.append(sup_src)
                result.source = "+".join(src_parts)
            result.notes.append(
                f"已由 {sup_src} 补齐集合竞价字段/标的（{len(touched_syms)} 只: {', '.join(touched_syms)}）"
            )

    _fill_auction_yesterday_ratio(
        result,
        by_sym=by_sym,
        req_symbols=req_symbols,
        settings=settings,
        now_dt=now_dt,
    )


def clear_market_context_cache() -> None:
    """清空大盘环境快照进程内短 TTL 缓存（供测试或显式强制刷新使用）。"""
    with _MARKET_CONTEXT_CACHE_LOCK:
        _MARKET_CONTEXT_CACHE.clear()


def _market_context_cache_key(
    settings: Settings,
    *,
    allow_slow_fallback: bool,
) -> tuple[Any, ...]:
    try:
        root_key = str(settings.root.expanduser().resolve())
    except OSError:
        root_key = str(settings.root)
    try:
        data_key = str(settings.path("data").expanduser().resolve())
    except OSError:
        data_key = str(settings.path("data"))
    try:
        order_key = tuple(_resolve_order("market_snapshot", settings))
    except Exception:  # noqa: BLE001
        order_key = DEFAULT_ORDER["market_snapshot"]
    has_fuyao_cred = bool(settings.credential(fuyao.CREDENTIAL))
    return (root_key, data_key, bool(allow_slow_fallback), order_key, has_fuyao_cred)


def fetch_market_context(
    settings: Settings,
    *,
    snapshot_result: DataResult | None = None,
    allow_slow_fallback: bool = True,
    cache_ttl_sec: float = DEFAULT_MARKET_CONTEXT_CACHE_TTL_SEC,
) -> dict[str, Any] | None:
    """采集大盘环境快照（主要指数点位/涨跌幅 + 全市场涨跌平家数与成交额）。

    - 进程内按工作区短 TTL 缓存（默认 60 秒），避免同批次多策略连续复核重复拉取全市场快照；
    - 当 ``allow_slow_fallback=False``（交易前 ``confirm`` 阶段）时，不回退至 ``sina`` 等多页慢源与陈旧兜底，
      主源不可用时快速降级返回仅有指数或 ``None``。
    """
    use_cache = snapshot_result is None and cache_ttl_sec > 0
    cache_key: tuple[Any, ...] | None = None
    if use_cache:
        cache_key = _market_context_cache_key(
            settings, allow_slow_fallback=allow_slow_fallback
        )
        now_mono = time.monotonic()
        with _MARKET_CONTEXT_CACHE_LOCK:
            cached = _MARKET_CONTEXT_CACHE.get(cache_key)
            if cached is not None:
                expires_at, cached_ctx = cached
                if now_mono < expires_at:
                    _MARKET_CONTEXT_CACHE.move_to_end(cache_key)
                    return copy.deepcopy(cached_ctx)
                _MARKET_CONTEXT_CACHE.pop(cache_key, None)

    with request_log_scope(settings.path("data") / "logs", settings=settings):
        ctx = _fetch_market_context_impl(
            settings,
            snapshot_result=snapshot_result,
            allow_slow_fallback=allow_slow_fallback,
        )

    if use_cache and cache_key is not None:
        expires_at = time.monotonic() + float(cache_ttl_sec)
        with _MARKET_CONTEXT_CACHE_LOCK:
            _MARKET_CONTEXT_CACHE[cache_key] = (expires_at, copy.deepcopy(ctx))
            _MARKET_CONTEXT_CACHE.move_to_end(cache_key)
            while len(_MARKET_CONTEXT_CACHE) > _MAX_MARKET_CONTEXT_CACHE_ENTRIES:
                _MARKET_CONTEXT_CACHE.popitem(last=False)
    return ctx


def _fetch_market_context_impl(
    settings: Settings,
    *,
    snapshot_result: DataResult | None = None,
    allow_slow_fallback: bool = True,
) -> dict[str, Any] | None:
    snap = snapshot_result
    if snap is None:
        try:
            if allow_slow_fallback:
                snap = fetch("market_snapshot", settings)
            else:
                snap = fetch(
                    "market_snapshot",
                    settings,
                    exclude_sources=_SLOW_MARKET_SNAPSHOT_SOURCES,
                    allow_stale_fallback=False,
                )
        except Exception:
            snap = None

    advancing = 0
    declining = 0
    flat = 0
    has_breadth = False
    total_amount = 0.0
    has_amount = False
    snap_source = None
    as_of_dt = None

    if snap is not None and snap.records:
        snap_source = snap.source
        as_of_dt = snap.as_of or snap.received_at
        for row in snap.records:
            pct = row.get("pct_change")
            if isinstance(pct, (int, float)) and not isinstance(pct, bool):
                has_breadth = True
                if pct > 0:
                    advancing += 1
                elif pct < 0:
                    declining += 1
                else:
                    flat += 1
            amt = row.get("amount")
            if isinstance(amt, (int, float)) and not isinstance(amt, bool) and amt >= 0:
                has_amount = True
                total_amount += float(amt)

    indices: list[dict[str, Any]] = []
    idx_source = None
    fuyao_key = settings.credential(fuyao.CREDENTIAL)
    if fuyao_key:
        try:
            indices, idx_as_of, _ = fuyao.fetch_index_snapshot(credential=fuyao_key)
            if indices:
                idx_source = fuyao.NAME
                if as_of_dt is None:
                    as_of_dt = idx_as_of
        except Exception:
            indices = []

    if not has_breadth and not indices:
        return None

    sources_used = [s for s in dict.fromkeys((snap_source, idx_source)) if s]
    ctx: dict[str, Any] = {}
    if has_breadth:
        ctx["advancing"] = advancing
        ctx["declining"] = declining
        ctx["flat"] = flat
    if has_amount:
        ctx["total_amount_cny"] = round(total_amount, 2)
    if sources_used:
        ctx["source"] = "+".join(sources_used)
    if as_of_dt is not None:
        ctx["as_of"] = as_of_dt.strftime("%Y-%m-%d %H:%M:%S")
    if indices:
        ctx["indices"] = indices
    return ctx
