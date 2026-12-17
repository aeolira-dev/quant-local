"""私人工作区初始化与面向 CLI / MCP 的极薄业务编排（零核心算法）。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import asdict, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_HALF_UP
import inspect
import json
import math
import os
from pathlib import Path
import threading
import time as _time
from typing import Any, Callable, Iterable, Mapping, Sequence

from core.config import DEFAULT_ROOT, ENV_VAR, SOURCE_ROOT, SUBDIRS, ConfigError, Settings, load_settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import (
    DataResult,
    ExitAdvice,
    Gap,
    ordered_buffered_buy_candidates,
    resolve_plan_max_positions,
    resolve_plan_rebalance_config,
    select_buffered_rebalance_exits,
)
from backtest import (
    archive_minute_bars_to_gdrive,
    audit_history_quality,
    backfill_aux_datasets,
    backtests_dir,
    build_rust_kernel,
    cancel_backtest_job,
    get_backtest_job,
    is_rust_available,
    list_backtest_jobs,
    list_backtest_results,
    load_backtest_result,
    run_fast_strategy_backtest,
    run_panel_backtest,
    run_strategy_backtest,
    start_backtest_job,
    sync_daily_cloud_pipeline,
)
from data import DATASETS
from data import doctor as data_doctor
from data import fetch as data_fetch
from data import validate_params as data_validate_params
from data.fields import parse_iso_date
from data.history import update_history as data_update_history
from entry.scheduler import (
    CLOUD_CATCHUP_TASK_ID,
    CLOUD_CATCHUP_TASK_VERSION,
    CLOUD_SYNC_TASK_ID,
    CLOUD_SYNC_TASK_VERSION,
    HISTORY_UPDATE_TASK_ID,
    HISTORY_UPDATE_TASK_VERSION,
    earliest_datetime_for,
    is_retrospective_run,
    scheduled_datetime_for,
)
from factors import FactorRegistry, discover_factors
from ledger import (
    BuyIntent,
    ExitIntent,
    FeeConfig,
    MarketQuote,
    account_exists,
    account_positions_as_inputs,
    acquire_claim,
    apply_sim_run,
    archive_plan,
    ensure_account,
    get_claim,
    has_applied_run,
    init_account,
    list_accounts,
    list_runs,
    load_account,
    load_account_events,
    load_nav_history,
    load_run,
    mark_claim_completed,
    mark_claim_failed,
    mark_to_market,
    review_run_observations,
    rollover_day,
)
from news import collect_news, get_news_brief
from report import (
    DEFAULT_BACKTEST_HUB_FILENAME,
    DEFAULT_DASHBOARD_FILENAME,
    DEFAULT_PORTAL_FILENAME,
    ExportedBacktestHub,
    ExportedBacktestReport,
    ExportedDashboard,
    ExportedFactorIndex,
    ExportedFactorReport,
    ExportedMultiFactorIndex,
    ExportedMultiFactorReport,
    ExportedPublicSite,
    ExportedReport,
    ExportedRootPortal,
    PublicSiteCommitResult,
    build_report_bundle,
    category_page_filename,
    commit_public_site,
    default_backtest_reports_dir,
    default_backtests_dir,
    export_all_account_reports,
    export_backtest_hub,
    export_backtest_report,
    export_dashboard,
    export_factor_index,
    export_factor_report,
    export_multifactor_index,
    export_multifactor_report,
    export_public_site,
    export_report,
    export_root_portal,
    register_backtest_aux_provider,
    register_backtest_hub_provider,
    register_backtest_nav_provider,
    register_benchmark_bars_provider,
    register_strategy_meta_provider,
    rel_href,
    render_chat_summary,
    resolve_backtest_family_categories,
    scan_backtest_report_files,
    scan_factor_report_files,
    scan_multifactor_report_files,
)
from research import (
    DEFAULT_ANCHOR_FACTORS,
    DEFAULT_STRESS_WINDOWS,
    BufferedBacktestSpec,
    PreprocessSpec,
    UniverseSpec,
    allocate_multifactor_report_path,
    allocate_research_report_path,
    assert_isolated_research_path,
    cancel_factor_study_job,
    cancel_multifactor_study_job,
    collect_factor_index_inputs,
    compare_forward_accounts,
    get_factor_study_job,
    get_multifactor_study_job,
    list_arena_reports,
    list_experiments,
    list_factor_studies,
    list_factor_study_jobs,
    list_mining_runs,
    list_multifactor_studies,
    list_multifactor_study_jobs,
    load_experiment,
    load_factor_study,
    load_multifactor_study,
    mine_factors,
    multifactor_reports_dir,
    research_reports_dir,
    run_multifactor_study,
    run_single_factor_study,
    start_factor_study_job,
    start_multifactor_study_job,
)
from strategies import (
    CONFIRM_WINDOWS,
    StrategyRegistry,
    discover_strategies,
    run_check_exit,
    run_confirm_before_trade,
    run_post_close,
)

_DEFAULT_CONFIG_TOML = """# 个人量化工作区配置文件（位于源码目录之外）
# 可按需取消注释并调整各数据集渠道优先级：
# [data.sources]
# trade_calendar = ["fuyao", "tushare", "tencent", "baostock"]
# market_snapshot = ["fuyao", "sina"]
# realtime_quote = ["fuyao", "tencent"]
# daily_bars = ["local_history", "fuyao", "tushare", "tencent", "baostock"]
# daily_metrics = ["tushare"]
# stock_list = ["fuyao", "tushare", "sina"]
# concept_list = ["fuyao", "tushare"]
# concept_members = ["fuyao", "tushare"]
# board_index_snapshot = ["fuyao", "tencent"]
# board_index_bars = ["fuyao", "tushare", "local_history"]
# limit_pool = ["fuyao", "tushare"]
# limit_stats = ["fuyao"]
# price_limits = ["tushare"]
# auction_snapshot = ["fuyao", "tushare", "tencent"]
# stock_moneyflow = ["tushare"]
# board_moneyflow = ["tushare"]
# financial_ttm = ["tushare"]
# shareholder_count = ["tushare"]
# top10_holders = ["tushare"]
# holder_trade = ["tushare"]
# equity_pledge = ["tushare"]
# share_float = ["tushare"]
# sw_industry = ["tushare"]
# dragon_tiger = ["tushare", "eastmoney"]
# margin_trading = ["tushare", "eastmoney"]
# northbound_flow = ["tushare", "eastmoney"]
# southbound_flow = ["eastmoney"]
# block_trades = ["tushare", "eastmoney"]
#
# [data.endpoints]
# fuyao = "https://fuyao.aicubes.cn"
# tushare = "https://api.tushare.pro"
#
# [channels.endpoints]
# telegram = "https://api.telegram.org"
# wecom = "https://qyapi.weixin.qq.com"
#
# [cloud_archive]
# folder_name = "quant_data"
# parent_folder_name = "Colab Notebooks"
#
# [paths]
# # 可选：自定义工作区 6 个逻辑子目录的相对路径（禁止 .. 越界、禁止互相重叠）
# # factors = "factors"
# # strategies = "strategies"
# # data = "_system/data"
# # runs = "_system/runs"
# # accounts = "_system/accounts"
# # reports = "每日报告"
#
# [report]
# # 可选：单日研报按日分类目录、中文易读文件名与技术标识降噪（缺省全部兼容旧行为）
# # daily_layout = "by_date"          # flat | by_date
# # daily_subdir = "每日研报"
# # accounts_subdir = "accounts"
# # filename_style = "readable"       # run_id | readable
# # hide_technical_ids = true
#
# [report.public_site]
# site_dir = "~/Documents/QuantPublicSite"
# title = "量化策略公开战绩与前向跟踪"
# include_private_ids = []
# base_url = ""
#
# [report.backtest]
# secondary_benchmark = "H00300.CSI"   # 设为 "none" 可关闭副基准叠加
#
# [[backtest.symbol_migrations]]
# # 可选追加自定义 A 股 1:1 更名换码连续性规则（与内置核实清单自动合并去重）
# # old_symbol = "000022.SZ"
# # new_symbol = "001872.SZ"
# # effective_date = "2018-12-26"
# # note = "示例 1:1 换码"
#
# [strategy_categories]
# 引擎原生内置 "multifactor"（多因子策略）与 "other"（其他/未分类）；
# 本地策略 META.category 可填任意自定义分类键，在此可选配置中文展示名与报告剖析插槽（slot_kind）：
# timing_rotation = "择时与趋势进攻"
# event_short = { label = "短线事件与形态", slot_kind = "mainline_short" }
#
# [strategy_families]
# 可选：无需修改历史只读 bt_*.json，即可按 strategy_id 或 family_id 统一归组与标注统一规格名片：
# [strategy_families.my_family]
# family_name = "示例策略家族"
# family_desc = "一句话核心逻辑说明"
# pool_scope = "沪深主板+双创（排除北交所、ST/停牌），流通市值>=30亿，20日均额>=5000万"
# capacity_tier = "持仓20只等权，每5日尾盘调仓，实盘参考容量500万~3000万"
# timing_risk_rule = "无大盘择时，仅靠缓冲区排名调仓自然轮出"
# pros = ["震荡轮动期超额稳定"]
# cons = ["极端微盘流动性踩踏期回撤偏深"]
# banned_scope = "禁止直接套用于极小微盘或单日换手受限大资金"
# verdict_status = "系列首选主力"
# [strategy_families.my_family.variants.my_strategy_v1]
# variant_label = "标准版"
# is_extension = false
# variant_order = 10

[account]
initial_cash_cents = 100_000_000   # 默认初始资金 100 万元（整数分）
commission_rate_bps = 1.0          # 双边佣金万一（bps）
min_commission_cents = 500         # 最低佣金 5 元（整数分）
stamp_tax_sell_bps = 5.0           # 卖出印花税万五（bps）
slippage_bps = 10.0                # 双边滑点 0.1%（bps）
"""

_DEFAULT_ENV_EXAMPLE = """# 复制为 .env 并填入个人凭据（严禁将 .env 放入公开源码仓库）
FUYAO_API_KEY=
TUSHARE_TOKEN=
"""


class EntryError(Exception):
    """入口参数解析或业务流程编排错误。"""


_MAX_REPORT_CACHE_ENTRIES = 8
_MAX_NAV_CACHE_ENTRIES = 64
_BENCHMARK_BARS_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_BACKTEST_AUX_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_BACKTEST_NAV_CACHE: OrderedDict[tuple[str, int, int], list[tuple[str, float]]] = OrderedDict()

_TRADING_DAY_CACHE_TTL_SEC = 600.0
_MAX_TRADING_DAY_CACHE_ENTRIES = 128
_TRADING_DAY_CACHE_LOCK = threading.Lock()
_TRADING_DAY_CACHE: OrderedDict[
    tuple[str, str],
    tuple[float, str, tuple[bool, str | None]],
] = OrderedDict()

_MAX_LOCAL_SW_CACHE_ENTRIES = 8
_LOCAL_SW_CACHE_LOCK = threading.Lock()
_LOCAL_SW_JSON_CACHE: OrderedDict[tuple[str, int, int], dict[str, str]] = OrderedDict()


def clear_trading_day_cache() -> None:
    """清空定时交易日历校验的进程内短缓存（供测试或强制刷新使用）。"""
    with _TRADING_DAY_CACHE_LOCK:
        _TRADING_DAY_CACHE.clear()


def _workspace_root_key(settings: Settings) -> str:
    try:
        return str(settings.root.expanduser().resolve())
    except OSError:
        return str(settings.root)


def _stat_fingerprint(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))


def _norm_iso_day(raw_day: Any) -> str:
    if raw_day is None:
        return ""
    s = str(raw_day).strip()
    if not s or s.lower() in ("none", "nan", "nat"):
        return ""
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def _collect_strategy_meta_map(
    settings: Settings,
    *,
    strategy_registry: StrategyRegistry | None = None,
) -> dict[str, dict[str, Any]]:
    """只读聚合当前工作区全部公开+私人策略的精简元信息（含开放式 category、家族元数据、默认参数与统一规格名片标注）。"""
    out: dict[str, dict[str, Any]] = {}
    try:
        reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
        for spec in reg.list_strategies():
            out[spec.id] = {
                "id": spec.id,
                "name": spec.name,
                "version": spec.version,
                "visibility": spec.visibility,
                "category": spec.category,
                "schedule": {"draft": spec.draft_window, "confirm": spec.confirm_window},
                "rebalance_mode": spec.rebalance_mode,
                "params": dict(spec.params),
                "datasets": list(spec.datasets),
                "family_id": spec.family_id,
                "family_name": spec.family_name,
                "family_desc": spec.family_desc,
                "variant_label": spec.variant_label,
                "is_extension": spec.is_extension,
                "variant_order": spec.variant_order,
                "factors": list(spec.factors),
                "param_labels": dict(spec.param_labels),
                "description": spec.description,
                "pros": list(spec.pros),
                "cons": list(spec.cons),
                "regime_fit": list(spec.regime_fit),
                "research_note": list(spec.research_note),
                "pool_scope": list(spec.pool_scope),
                "capacity_tier": list(spec.capacity_tier),
                "timing_risk_rule": list(spec.timing_risk_rule),
                "banned_scope": list(spec.banned_scope),
                "verdict_status": spec.verdict_status,
                "slot_kind": spec.slot_kind,
            }
    except Exception:  # noqa: BLE001
        pass
    return out


def _collect_backtest_hub_inputs(
    settings: Settings,
    *,
    strategy_registry: StrategyRegistry | None = None,
    include_factor_index_stats: bool = True,
) -> dict[str, Any]:
    """只读收集主入口一「历史回测中心」所需的跨模块聚合数据，严守 report/ 单向依赖红线。"""
    try:
        backtests = list_backtest_results(settings)
    except Exception:  # noqa: BLE001
        backtests = []
    try:
        mf_studies = list_multifactor_studies(settings, limit=None)
    except Exception:  # noqa: BLE001
        mf_studies = []
    strategy_meta = _collect_strategy_meta_map(settings, strategy_registry=strategy_registry)

    factor_index_stats: dict[str, Any] = {}
    if include_factor_index_stats:
        try:
            reg_factors, studies = collect_factor_index_inputs(settings)
            tested_ids = {str(st.get("factor_id") or "") for st in studies if st.get("factor_id")}
            rep_map = scan_factor_report_files(research_reports_dir(settings))
            factor_index_stats = {
                "total_factors": len(reg_factors),
                "tested_count": len(tested_ids),
                "with_report_count": len(rep_map),
            }
        except Exception:  # noqa: BLE001
            pass

    return {
        "backtests": backtests,
        "multifactor_studies": mf_studies,
        "strategy_meta": strategy_meta,
        "factor_index_stats": factor_index_stats,
    }


def _load_local_benchmark_bars_for_report(
    settings: Settings,
    board_codes: Sequence[str],
    start_date: str,
    end_date: str,
) -> dict[str, list[dict[str, Any]]]:
    """只读加载本地 board_index_bars/*.parquet 指数日线收盘价（带进程内轻量缓存，缺失优雅降级为空）。"""
    codes = list(dict.fromkeys(str(c).strip().upper() for c in board_codes if str(c).strip()))
    sd = _norm_iso_day(start_date)
    ed = _norm_iso_day(end_date)
    if not codes or not sd or not ed or sd > ed:
        return {}

    data_dir = settings.path("data")
    cand_dirs = (
        data_dir / "history" / "aux" / "board_index_bars",
        data_dir / "cloud_archive" / "aux" / "board_index_bars",
    )

    dir_files: list[list[str]] = []
    fp_parts: list[tuple[str, int, int]] = []
    for d in cand_dirs:
        if not d.is_dir():
            continue
        chosen: list[str] = []
        for p in sorted(d.glob("*.parquet")):
            fp = _stat_fingerprint(p)
            if fp is not None:
                chosen.append(str(p))
                fp_parts.append(fp)
        if chosen:
            dir_files.append(chosen)
    if not dir_files:
        return {}

    cache_key = tuple(fp_parts)
    cache_entry = _BENCHMARK_BARS_CACHE.get(cache_key)
    if cache_entry is not None:
        _BENCHMARK_BARS_CACHE.move_to_end(cache_key)
    else:
        cache_entry = {
            "loaded_codes": set(),
            "series_by_code": {},
            "days_by_code": {},
        }
        _BENCHMARK_BARS_CACHE[cache_key] = cache_entry
        while len(_BENCHMARK_BARS_CACHE) > _MAX_REPORT_CACHE_ENTRIES:
            _BENCHMARK_BARS_CACHE.popitem(last=False)

    loaded_codes: set[str] = cache_entry["loaded_codes"]
    missing_codes = [c for c in codes if c not in loaded_codes]

    if missing_codes:
        try:
            import polars as pl
        except Exception:  # noqa: BLE001
            pl = None
        if pl is not None:
            by_code_day: dict[str, dict[str, float]] = {}
            for files in dir_files:
                try:
                    lf = pl.scan_parquet(files)
                    schema_names = lf.collect_schema().names()
                    if (
                        "board_code" not in schema_names
                        or "trade_date" not in schema_names
                        or "close" not in schema_names
                    ):
                        continue
                    sub = (
                        lf.filter(
                            pl.col("board_code").cast(pl.String).str.to_uppercase().is_in(missing_codes)
                        )
                        .select(["board_code", "trade_date", "close"])
                        .collect()
                    )
                    for row in sub.iter_rows(named=True):
                        bc = str(row["board_code"]).strip().upper()
                        td = _norm_iso_day(row["trade_date"])
                        c_val = row.get("close")
                        if not bc or not td or c_val is None:
                            continue
                        try:
                            fv = float(c_val)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(fv) and fv > 0.0:
                            day_map = by_code_day.setdefault(bc, {})
                            if td not in day_map:
                                day_map[td] = fv
                except Exception:  # noqa: BLE001
                    continue

            series_by_code: dict[str, tuple[tuple[str, float], ...]] = cache_entry["series_by_code"]
            days_by_code: dict[str, tuple[str, ...]] = cache_entry["days_by_code"]
            for bc in missing_codes:
                day_map = by_code_day.get(bc)
                if day_map:
                    ordered_days = tuple(sorted(day_map.keys()))
                    series_by_code[bc] = tuple((td, day_map[td]) for td in ordered_days)
                    days_by_code[bc] = ordered_days
                else:
                    series_by_code[bc] = ()
                    days_by_code[bc] = ()
                loaded_codes.add(bc)

    series_by_code = cache_entry["series_by_code"]
    days_by_code = cache_entry["days_by_code"]
    out: dict[str, list[dict[str, Any]]] = {}
    for bc in codes:
        pts = series_by_code.get(bc)
        days = days_by_code.get(bc)
        if not pts or not days:
            continue
        lo = bisect_left(days, sd)
        hi = bisect_right(days, ed)
        if hi <= lo:
            continue
        # 额外保留区间起点前 1 个交易日收盘价，保证年度/季度与经典窗口 prior_close 锚定精准
        start_idx = lo - 1 if lo > 0 else lo
        out[bc] = [{"trade_date": td, "close": fv} for td, fv in pts[start_idx:hi]]
    return out


def _load_local_backtest_aux_for_report(settings: Settings) -> dict[str, Any]:
    """只读加载 sw_industry.parquet、stock_list_full.parquet 与因子中文名映射（带进程内轻量缓存，缺表优雅降级）。"""
    data_dir = settings.path("data")
    stock_candidates = (
        data_dir / "history" / "aux" / "stock_list_full.parquet",
        data_dir / "cloud_archive" / "aux" / "stock_list_full.parquet",
    )
    sw_candidates = (
        data_dir / "history" / "aux" / "sw_industry.parquet",
        data_dir / "cloud_archive" / "aux" / "sw_industry.parquet",
    )

    stock_fps = tuple(fp for p in stock_candidates if (fp := _stat_fingerprint(p)) is not None)
    sw_fps = tuple(fp for p in sw_candidates if (fp := _stat_fingerprint(p)) is not None)

    factor_fps: list[tuple[str, int, int]] = []
    try:
        priv_fdir = settings.path("factors")
        if priv_fdir.is_dir():
            for p in sorted(priv_fdir.glob("*.py")):
                fp = _stat_fingerprint(p)
                if fp is not None:
                    factor_fps.append(fp)
    except Exception:  # noqa: BLE001
        pass

    cache_key = (
        str(settings.root.resolve()),
        stock_fps,
        sw_fps,
        tuple(factor_fps),
    )
    cached = _BACKTEST_AUX_CACHE.get(cache_key)
    if cached is not None:
        _BACKTEST_AUX_CACHE.move_to_end(cache_key)
        return cached

    stock_names: dict[str, str] = {}
    stock_fallback_industry: dict[str, str] = {}
    sw_grouped: dict[str, dict[tuple[str, str], tuple[str, str | None, str, str]]] = {}

    try:
        import polars as pl
    except Exception:  # noqa: BLE001
        pl = None

    if pl is not None:
        for p in stock_candidates:
            if not p.is_file():
                continue
            try:
                lf = pl.scan_parquet(str(p))
                cols = lf.collect_schema().names()
                if "symbol" not in cols:
                    continue
                pick_cols = [c for c in ("symbol", "name", "industry") if c in cols]
                df = lf.select(pick_cols).collect()
                for row in df.iter_rows(named=True):
                    sym = str(row.get("symbol") or "").strip().upper()
                    if not sym:
                        continue
                    nm = str(row.get("name") or "").strip()
                    if nm and sym not in stock_names:
                        stock_names[sym] = nm
                    ind = str(row.get("industry") or "").strip()
                    if ind and sym not in stock_fallback_industry:
                        stock_fallback_industry[sym] = ind
            except Exception:  # noqa: BLE001
                continue

        for p in sw_candidates:
            if not p.is_file():
                continue
            try:
                lf = pl.scan_parquet(str(p))
                cols = lf.collect_schema().names()
                required_cols = {"symbol", "industry_code", "industry_name", "in_date"}
                if not required_cols.issubset(set(cols)):
                    continue
                pick_cols = [c for c in ("symbol", "industry_code", "industry_name", "in_date", "out_date") if c in cols]
                df = lf.select(pick_cols).collect()
                for row in df.iter_rows(named=True):
                    sym = str(row.get("symbol") or "").strip().upper()
                    code = str(row.get("industry_code") or "").strip().upper()
                    name = str(row.get("industry_name") or "").strip()
                    in_d = _norm_iso_day(row.get("in_date"))
                    out_d = _norm_iso_day(row.get("out_date")) or None
                    if not sym or not name:
                        continue
                    if in_d and out_d and in_d > out_d:
                        continue
                    sym_map = sw_grouped.setdefault(sym, {})
                    dedup_key = (code, in_d)
                    if dedup_key not in sym_map:
                        sym_map[dedup_key] = (in_d, out_d, code, name)
            except Exception:  # noqa: BLE001
                continue

    sw_industry: dict[str, tuple[tuple[str, str | None, str, str], ...]] = {
        sym: tuple(entries.values())
        for sym, entries in sw_grouped.items()
        if entries
    }

    factor_labels: dict[str, str] = {}
    try:
        freg = discover_factors(settings)
        for fspec in freg.list_factors():
            if fspec.id and fspec.name:
                factor_labels[str(fspec.id).strip()] = str(fspec.name).strip()
    except Exception:  # noqa: BLE001
        pass

    result: dict[str, Any] = {
        "stock_names": stock_names,
        "stock_fallback_industry": stock_fallback_industry,
        "sw_industry": sw_industry,
        "factor_labels": factor_labels,
    }
    _BACKTEST_AUX_CACHE[cache_key] = result
    while len(_BACKTEST_AUX_CACHE) > _MAX_REPORT_CACHE_ENTRIES:
        _BACKTEST_AUX_CACHE.popitem(last=False)
    return result


def _load_backtest_nav_curves_for_report(
    settings: Settings,
    backtest_ids: Sequence[str],
) -> dict[str, list[tuple[str, float]]]:
    """只读提取多变体家族专页叠加图所需的归一化逐日净值序列（带文件指纹轻量缓存，缺档优雅忽略）。"""
    out: dict[str, list[tuple[str, float]]] = {}
    bt_dir = backtests_dir(settings)
    if not bt_dir.is_dir():
        return out
    for raw_bid in dict.fromkeys(str(x).strip() for x in backtest_ids if str(x).strip()):
        if "/" in raw_bid or "\\" in raw_bid or ".." in raw_bid:
            continue
        p = bt_dir / f"{raw_bid}.json"
        fp = _stat_fingerprint(p)
        if fp is None:
            continue
        cached = _BACKTEST_NAV_CACHE.get(fp)
        if cached is not None:
            _BACKTEST_NAV_CACHE.move_to_end(fp)
            if cached:
                out[raw_bid] = list(cached)
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(payload, Mapping):
            continue
        nav_series = payload.get("nav_series")
        if not isinstance(nav_series, Sequence) or len(nav_series) < 2:
            _BACKTEST_NAV_CACHE[fp] = []
            continue
        init_cash = payload.get("initial_cash_cents")
        if init_cash is None and isinstance(payload.get("metrics"), Mapping):
            init_cash = payload["metrics"].get("initial_cash_cents")
        try:
            init_f = float(init_cash) if init_cash is not None else 0.0
        except (TypeError, ValueError):
            init_f = 0.0
        if not math.isfinite(init_f) or init_f <= 0.0:
            init_f = 0.0

        pts: list[tuple[str, float]] = []
        ordered = sorted(
            (pt for pt in nav_series if isinstance(pt, Mapping) and pt.get("trading_day")),
            key=lambda pt: str(pt["trading_day"]),
        )
        first_eq = 0.0
        for pt in ordered:
            td = str(pt["trading_day"]).strip()
            nav_v: float | None = None
            raw_nav = pt.get("nav")
            if raw_nav is not None:
                try:
                    fv = float(raw_nav)
                    if math.isfinite(fv) and fv > 0.0:
                        nav_v = fv
                except (TypeError, ValueError):
                    nav_v = None
            if nav_v is None and pt.get("equity_cents") is not None:
                try:
                    eq = float(pt["equity_cents"])
                    if math.isfinite(eq) and eq > 0.0:
                        denom = init_f if init_f > 0.0 else (first_eq if first_eq > 0.0 else eq)
                        if first_eq <= 0.0:
                            first_eq = eq
                        nav_v = eq / denom
                except (TypeError, ValueError):
                    nav_v = None
            if td and nav_v is not None and nav_v > 0.0:
                pts.append((td, round(nav_v, 6)))
        _BACKTEST_NAV_CACHE[fp] = pts
        while len(_BACKTEST_NAV_CACHE) > _MAX_NAV_CACHE_ENTRIES:
            _BACKTEST_NAV_CACHE.popitem(last=False)
        if len(pts) >= 2:
            out[raw_bid] = list(pts)
    return out


register_backtest_hub_provider(_collect_backtest_hub_inputs)
register_strategy_meta_provider(_collect_strategy_meta_map)
register_benchmark_bars_provider(_load_local_benchmark_bars_for_report)
register_backtest_aux_provider(_load_local_backtest_aux_for_report)
register_backtest_nav_provider(_load_backtest_nav_curves_for_report)


def _refresh_paper_portal(
    settings: Settings,
    *,
    now: datetime | None = None,
    account_keys: Sequence[tuple[str, str]] | None = None,
    strategy_registry: StrategyRegistry | None = None,
) -> ExportedDashboard:
    """增量刷新模拟盘中心（变更策略的单策略累计报告 + 总览看板）、确保回测中心就绪并刷新根入口。"""
    hub_file = default_backtests_dir(settings) / DEFAULT_BACKTEST_HUB_FILENAME
    need_hub = not hub_file.is_file()
    hub_inputs = _collect_backtest_hub_inputs(
        settings,
        strategy_registry=strategy_registry,
        include_factor_index_stats=need_hub,
    )
    backtests = hub_inputs["backtests"]
    mf_studies = hub_inputs["multifactor_studies"]
    strategy_meta = hub_inputs["strategy_meta"]
    factor_index_stats = hub_inputs["factor_index_stats"] if need_hub else None

    dash = export_dashboard(
        settings,
        now=now,
        sync_account_reports=True,
        account_keys=account_keys,
        strategy_meta=strategy_meta,
        backtests=backtests,
        multifactor_studies=mf_studies,
    )
    if need_hub:
        export_backtest_hub(
            settings,
            backtests=backtests,
            multifactor_studies=mf_studies,
            strategy_meta=strategy_meta,
            factor_index_stats=factor_index_stats,
            now=now,
        )
    export_root_portal(
        settings,
        backtests=backtests,
        multifactor_studies=mf_studies,
        strategy_meta=strategy_meta,
        factor_index_stats=factor_index_stats,
        dashboard_data=dash.dashboard_data,
        now=now,
    )
    return dash


def _refresh_backtest_portal(
    settings: Settings,
    *,
    now: datetime | None = None,
    strategy_registry: StrategyRegistry | None = None,
) -> ExportedBacktestHub:
    """增量刷新主入口一「历史回测中心」与根入口（若模拟盘看板已存在则顺带同步其历史回测链接，绝不污染空白 reports/）。"""
    hub_inputs = _collect_backtest_hub_inputs(settings, strategy_registry=strategy_registry)
    backtests = hub_inputs["backtests"]
    mf_studies = hub_inputs["multifactor_studies"]
    strategy_meta = hub_inputs["strategy_meta"]
    factor_index_stats = hub_inputs["factor_index_stats"]

    hub = export_backtest_hub(
        settings,
        backtests=backtests,
        multifactor_studies=mf_studies,
        strategy_meta=strategy_meta,
        factor_index_stats=factor_index_stats,
        now=now,
    )
    dash_file = settings.path("reports") / DEFAULT_DASHBOARD_FILENAME
    dash_data: Mapping[str, Any] | None = None
    if dash_file.is_file():
        dash = export_dashboard(
            settings,
            now=now,
            sync_account_reports=True,
            strategy_meta=strategy_meta,
            backtests=backtests,
            multifactor_studies=mf_studies,
        )
        dash_data = dash.dashboard_data
    export_root_portal(
        settings,
        backtests=backtests,
        multifactor_studies=mf_studies,
        strategy_meta=strategy_meta,
        factor_index_stats=factor_index_stats,
        dashboard_data=dash_data,
        now=now,
    )
    return hub


def _workspace_rel(settings: Settings, target: Path | None, fallback: str | None = None) -> str | None:
    """计算 target 相对工作区根目录的 POSIX 路径；若越界或不可计算则返回 fallback。"""
    if target is None:
        return fallback
    resolved_root = settings.root.expanduser().resolve()
    resolved_target = target.expanduser().resolve()
    if resolved_target == resolved_root or resolved_root in resolved_target.parents:
        rel = rel_href(resolved_root, resolved_target)
        if rel and not rel.startswith("../"):
            return rel
    return fallback


def init_workspace(target: str | Path | None = None) -> dict[str, Any]:
    """在源码仓库之外初始化私人工作区骨架；绝不覆盖已有 config.toml 与 .env。"""
    if target is not None:
        if isinstance(target, str) and not target.strip():
            raise ConfigError("显式指定的私人工作区路径不能为空")
        candidate = Path(target)
    else:
        env_val = os.environ.get(ENV_VAR, "").strip()
        candidate = Path(env_val) if env_val else DEFAULT_ROOT

    root = candidate.expanduser().resolve()
    if root == SOURCE_ROOT or SOURCE_ROOT in root.parents:
        raise ConfigError(f"私人工作区不能位于源码仓库内: {root}")
    if root.exists() and not root.is_dir():
        raise ConfigError(f"私人工作区路径已存在且不是目录: {root}")

    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.toml"
    if config_path.exists():
        if not config_path.is_file():
            raise ConfigError(f"config.toml 路径不是文件: {config_path}")
        config_status = "preserved"
    else:
        config_path.write_text(_DEFAULT_CONFIG_TOML, encoding="utf-8")
        config_status = "created"

    env_example_path = root / ".env.example"
    if env_example_path.exists():
        if not env_example_path.is_file():
            raise ConfigError(f".env.example 路径不是文件: {env_example_path}")
        env_example_status = "preserved"
    else:
        env_example_path.write_text(_DEFAULT_ENV_EXAMPLE, encoding="utf-8")
        env_example_status = "created"

    settings = load_settings(root)
    created_dirs: list[str] = []
    existing_dirs: list[str] = []
    for sub in SUBDIRS:
        sub_path = settings.path(sub)
        if sub_path.exists():
            if not sub_path.is_dir():
                raise ConfigError(f"子路径已存在且不是目录: {sub_path}")
            existing_dirs.append(sub)
        else:
            sub_path.mkdir(parents=True, exist_ok=True)
            created_dirs.append(sub)

    return {
        "root": str(root),
        "created_dirs": created_dirs,
        "existing_dirs": existing_dirs,
        "config_toml": config_status,
        "env_example": env_example_status,
        "has_env_file": (root / ".env").is_file(),
    }


def parse_param_overrides(items: Iterable[str] | None) -> dict[str, Any] | None:
    """解析 KEY=VALUE 参数覆盖列表（支持 JSON 字面量及普通字符串）。"""
    if items is None:
        return None
    item_list = list(items)
    if not item_list:
        return None
    overrides: dict[str, Any] = {}
    for raw in item_list:
        if "=" not in raw:
            raise EntryError(f"参数覆盖格式必须为 KEY=VALUE: {raw!r}")
        key, raw_val = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise EntryError(f"参数覆盖键名不能为空: {raw!r}")
        raw_val = raw_val.strip()
        try:
            parsed = json.loads(raw_val)
        except ValueError:
            parsed = raw_val
        overrides[key] = parsed
    return overrides


def check_trading_day_if_scheduled(
    settings: Settings,
    as_of_iso: str,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    cache_ttl_sec: float = _TRADING_DAY_CACHE_TTL_SEC,
) -> tuple[bool, str | None]:
    """在定时执行前校验目标日期是否为 A 股交易日；日历源失败不静默跳过（成功结果按工作区+日期短缓存）。"""
    as_of_d = date.fromisoformat(as_of_iso)
    if as_of_d.weekday() >= 5:
        return False, f"{as_of_iso} 为周末休市日，跳过定时执行"

    cache_key = (_workspace_root_key(settings), as_of_iso)
    today_iso = now_shanghai().date().isoformat()
    if cache_ttl_sec > 0:
        now_mono = _time.monotonic()
        with _TRADING_DAY_CACHE_LOCK:
            cached = _TRADING_DAY_CACHE.get(cache_key)
            if cached is not None:
                expires_at, cached_day, cached_result = cached
                if now_mono < expires_at and cached_day == today_iso:
                    _TRADING_DAY_CACHE.move_to_end(cache_key)
                    return cached_result
                _TRADING_DAY_CACHE.pop(cache_key, None)

    fetch_fn = fetcher or data_fetch
    start_iso = (as_of_d - timedelta(days=15)).isoformat()
    end_iso = (as_of_d + timedelta(days=15)).isoformat()
    cal_res = fetch_fn("trade_calendar", settings, start=start_iso, end=end_iso)

    trading_days = {
        str(row["trade_date"])
        for row in cal_res.records
        if row.get("trade_date")
    }
    if not trading_days:
        gap_msg = "；".join(g.message for g in cal_res.gaps[:3]) or "无有效交易日历记录"
        raise EntryError(f"交易日历核验失败（{gap_msg}），请核查数据源或使用 --no-check-calendar")

    result: tuple[bool, str | None] | None = None
    if as_of_iso in trading_days:
        result = (True, None)
    else:
        min_day, max_day = min(trading_days), max(trading_days)
        official_full_cov = (
            cal_res.source in ("fuyao", "tushare")
            and not any(g.code == "CALENDAR_COVERAGE" for g in cal_res.gaps)
        )
        if (min_day <= as_of_iso <= max_day) or official_full_cov:
            result = (False, f"{as_of_iso} 非 A 股交易日，跳过定时执行")

    if result is None:
        raise EntryError(
            f"当前交易日历源（{cal_res.source or '未知'}）仅覆盖至 {max_day}，"
            f"无法确认 {as_of_iso} 是否为交易日"
        )

    if cache_ttl_sec > 0:
        expires_at = _time.monotonic() + float(cache_ttl_sec)
        with _TRADING_DAY_CACHE_LOCK:
            _TRADING_DAY_CACHE[cache_key] = (expires_at, today_iso, result)
            _TRADING_DAY_CACHE.move_to_end(cache_key)
            while len(_TRADING_DAY_CACHE) > _MAX_TRADING_DAY_CACHE_ENTRIES:
                _TRADING_DAY_CACHE.popitem(last=False)
    return result


_COMPACT_MAX_SKIPPED_BUYS = 3
_COMPACT_EXIT_ADVICE_FIELDS = (
    "symbol",
    "name",
    "action",
    "reason",
    "current_price",
    "return_pct",
    "as_of",
    "source",
)


def _format_report_info(
    exported: ExportedReport,
    *,
    include_path: bool = True,
    compact: bool = False,
    hide_technical_ids: bool = False,
) -> dict[str, Any]:
    chat_summary = (
        render_chat_summary(
            exported.bundle,
            report_filename=exported.rel_path or exported.html_filename,
            compact=True,
            hide_technical_ids=hide_technical_ids,
        )
        if compact
        else exported.chat_summary
    )
    info: dict[str, Any] = {
        "html_filename": exported.html_filename,
        "chat_summary": chat_summary,
        "stats": exported.bundle.stats.to_dict(),
    }
    if exported.rel_path:
        info["rel_path"] = exported.rel_path
    if include_path:
        info["html_path"] = str(exported.html_path)
    return info


def _compact_confirm_sim(sim_info: dict[str, Any]) -> dict[str, Any]:
    """裁剪 confirm 自动模拟返回载荷：仅保留非 hold 退出明细 + hold_count、skipped_buys 摘要与原因计数，保留全部成交/拒单/跳过卖出。"""
    compacted = dict(sim_info)

    raw_events = sim_info.get("events")
    if isinstance(raw_events, list):
        _REDUNDANT_EVENT_KEYS = frozenset({"account_id", "run_id", "trading_day", "ts"})
        compacted["events"] = [
            {
                k: v
                for k, v in ev.items()
                if v is not None and k not in _REDUNDANT_EVENT_KEYS
            }
            if isinstance(ev, dict)
            else ev
            for ev in raw_events
        ]

    raw_advices = sim_info.get("exit_advices")
    if isinstance(raw_advices, list):
        hold_count = 0
        non_hold: list[dict[str, Any]] = []
        for item in raw_advices:
            if not isinstance(item, dict):
                continue
            if str(item.get("action") or "") == "hold":
                hold_count += 1
                continue
            non_hold.append(
                {k: item[k] for k in _COMPACT_EXIT_ADVICE_FIELDS if k in item and item[k] is not None}
            )
        compacted["exit_advices"] = non_hold
        compacted["hold_count"] = hold_count
        compacted["exit_advices_total"] = len(raw_advices)

    raw_skipped_buys = sim_info.get("skipped_buys")
    if isinstance(raw_skipped_buys, list):
        reason_counts: dict[str, int] = {}
        for item in raw_skipped_buys:
            reason = str(item.get("reason") or "未说明原因") if isinstance(item, dict) else str(item)
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        ordered_reasons = dict(sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0])))
        compacted["skipped_buys"] = [
            dict(item) if isinstance(item, dict) else item
            for item in raw_skipped_buys[:_COMPACT_MAX_SKIPPED_BUYS]
        ]
        compacted["skipped_buys_total"] = len(raw_skipped_buys)
        compacted["skipped_buys_by_reason"] = ordered_reasons
        compacted["skipped_buys_truncated"] = len(raw_skipped_buys) > _COMPACT_MAX_SKIPPED_BUYS

    return compacted


def _ensure_shanghai_now(now: datetime | None) -> datetime:
    dt = now or now_shanghai()
    return dt.astimezone(SHANGHAI) if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


def _resolve_strategy_version(
    settings: Settings,
    strategy_id: str,
    *,
    strategy_version: str | None = None,
    strategy_registry: StrategyRegistry | None = None,
) -> str:
    if strategy_version is not None and strategy_version.strip():
        return strategy_version.strip()
    reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
    return reg.require(strategy_id).version


def _yuan_to_cents(amount_yuan: int | float) -> int:
    if isinstance(amount_yuan, bool) or not isinstance(amount_yuan, (int, float)):
        raise ValueError(f"initial_cash_yuan 必须为正数，收到: {amount_yuan!r}")
    val = float(amount_yuan)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"initial_cash_yuan 必须为正有限数值，收到: {amount_yuan!r}")
    cents = int((Decimal(str(val)) * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if cents <= 0:
        raise ValueError(f"换算后的初始资金分必须 > 0，收到: {amount_yuan!r}")
    return cents


def _market_quote_from_row(row: dict[str, Any] | None) -> MarketQuote:
    if not row:
        return MarketQuote(price=None, suspended=True)
    raw_px = row.get("last")
    if raw_px is None:
        raw_px = row.get("close")
    price = float(raw_px) if raw_px is not None else None
    limit_up = float(row["limit_up"]) if row.get("limit_up") is not None else None
    limit_down = float(row["limit_down"]) if row.get("limit_down") is not None else None
    volume = float(row["volume"]) if row.get("volume") is not None else None
    suspended = bool(row.get("suspended", False)) or (price is None)
    return MarketQuote(
        price=price,
        limit_up=limit_up,
        limit_down=limit_down,
        suspended=suspended,
        volume=volume,
    )


def _fetch_closing_prices_for_day(
    settings: Settings,
    symbols: list[str],
    trading_day: str,
    *,
    fetcher: Callable[..., DataResult] | None = None,
) -> tuple[dict[str, float | None], str | None, list[Gap]]:
    """严格按当日收盘日线（trade_date == trading_day）拉取盯市收盘价，缺失填 None。"""
    if not symbols:
        return {}, None, []
    fetch_fn = fetcher or data_fetch
    kwargs: dict[str, Any] = {"start": trading_day, "end": trading_day}
    if len(symbols) == 1:
        kwargs["symbol"] = symbols[0]
    else:
        kwargs["symbols"] = list(symbols)
    res = fetch_fn("daily_bars", settings, **kwargs)
    prices: dict[str, float | None] = {sym: None for sym in symbols}
    for row in res.records:
        if str(row.get("trade_date") or "") != trading_day:
            continue
        raw_sym = row.get("symbol")
        if not raw_sym:
            continue
        try:
            sym = normalize_symbol(str(raw_sym))
        except ValueError:
            continue
        if sym in prices and row.get("close") is not None:
            px = float(row["close"])
            if math.isfinite(px) and px > 0:
                prices[sym] = px
    return prices, res.source, list(res.gaps)


def execute_account_list(settings: Settings) -> dict[str, Any]:
    """只读列举全部已初始化模拟账户及最新净值与工作区默认配置。"""
    items = list_accounts(settings)
    enriched: list[dict[str, Any]] = []
    for item in items:
        navs = load_nav_history(settings, item["strategy_id"], item["strategy_version"])
        latest = navs[-1] if navs else None
        enriched.append(
            {
                **item,
                "latest_nav_day": latest.trading_day if latest else None,
                "total_return_pct": latest.total_return_pct if latest else None,
                "equity_cents": latest.equity_cents if latest else None,
            }
        )
    return {
        "accounts": enriched,
        "count": len(enriched),
        "defaults": settings.account_defaults().to_dict(),
    }


def execute_account_show(
    settings: Settings,
    strategy_id: str,
    *,
    strategy_version: str | None = None,
    events_limit: int = 20,
    strategy_registry: StrategyRegistry | None = None,
) -> dict[str, Any]:
    """查看指定策略版本模拟账户状态、持仓、净值曲线与最近流水。"""
    version = _resolve_strategy_version(
        settings,
        strategy_id,
        strategy_version=strategy_version,
        strategy_registry=strategy_registry,
    )
    state = load_account(settings, strategy_id, version)
    navs = load_nav_history(settings, strategy_id, version)
    events = load_account_events(settings, strategy_id, version)
    limit = max(1, min(int(events_limit), 100))
    return {
        "account": state.to_dict(),
        "latest_nav": navs[-1].to_dict() if navs else None,
        "nav_history_count": len(navs),
        "nav_history": [snap.to_dict() for snap in navs[-30:]],
        "events_count": len(events),
        "recent_events": [ev.to_dict() for ev in reversed(events[-limit:])],
    }


def execute_account_init(
    settings: Settings,
    strategy_id: str,
    *,
    strategy_version: str | None = None,
    initial_cash_cents: int | None = None,
    initial_cash_yuan: float | None = None,
    commission_rate_bps: float | None = None,
    min_commission_cents: int | None = None,
    stamp_tax_sell_bps: float | None = None,
    slippage_bps: float | None = None,
    trading_day: str | date | None = None,
    strategy_registry: StrategyRegistry | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """初始化策略版本专属前向模拟账户（支持覆盖 [account] 默认资金与费率；禁止覆盖已有老账户）。"""
    if initial_cash_cents is not None and initial_cash_yuan is not None:
        raise ValueError("initial_cash_cents 与 initial_cash_yuan 不能同时指定")

    version = _resolve_strategy_version(
        settings,
        strategy_id,
        strategy_version=strategy_version,
        strategy_registry=strategy_registry,
    )
    defaults = settings.account_defaults()
    cash_cents = (
        _yuan_to_cents(initial_cash_yuan)
        if initial_cash_yuan is not None
        else (defaults.initial_cash_cents if initial_cash_cents is None else initial_cash_cents)
    )
    fees = FeeConfig(
        commission_rate_bps=(
            defaults.commission_rate_bps if commission_rate_bps is None else commission_rate_bps
        ),
        min_commission_cents=(
            defaults.min_commission_cents if min_commission_cents is None else min_commission_cents
        ),
        stamp_tax_sell_bps=(
            defaults.stamp_tax_sell_bps if stamp_tax_sell_bps is None else stamp_tax_sell_bps
        ),
        slippage_bps=defaults.slippage_bps if slippage_bps is None else slippage_bps,
    )
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat() if trading_day is not None else None
    now_dt = _ensure_shanghai_now(now)
    state = init_account(
        settings,
        strategy_id,
        version,
        initial_cash_cents=cash_cents,
        fees=fees,
        trading_day=day_iso,
        now=now_dt,
    )
    return {
        "created": True,
        "account": state.to_dict(),
    }


def execute_account_mark(
    settings: Settings,
    strategy_id: str,
    as_of_date: str | date | None = None,
    *,
    strategy_version: str | None = None,
    refresh_portal: bool = True,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """按当日正式收盘日线对模拟账户执行日切解锁 T+1 并写入 nav_history.jsonl。"""
    now_dt = _ensure_shanghai_now(now)
    as_of_iso = (
        parse_iso_date(as_of_date, "as_of_date").isoformat()
        if as_of_date is not None
        else now_dt.date().isoformat()
    )
    version = _resolve_strategy_version(
        settings,
        strategy_id,
        strategy_version=strategy_version,
        strategy_registry=strategy_registry,
    )
    state = load_account(settings, strategy_id, version)
    symbols = sorted(state.positions.keys())
    prices, price_src, gaps = _fetch_closing_prices_for_day(
        settings,
        symbols,
        as_of_iso,
        fetcher=fetcher,
    )
    snap = mark_to_market(
        settings,
        strategy_id,
        version,
        as_of_iso,
        prices,
        now=now_dt,
    )
    updated_state = load_account(settings, strategy_id, version)
    if refresh_portal:
        _refresh_paper_portal(
            settings,
            now=now_dt,
            account_keys=[(strategy_id, version)],
            strategy_registry=strategy_registry,
        )
    return {
        "account_id": snap.account_id,
        "strategy_id": strategy_id,
        "strategy_version": version,
        "trading_day": snap.trading_day,
        "skipped": False,
        "price_source": price_src,
        "gap_count": len(gaps),
        "snapshot": snap.to_dict(),
        "positions": {sym: pos.to_dict() for sym, pos in sorted(updated_state.positions.items())},
    }


def execute_check_exit(
    settings: Settings,
    strategy_id: str,
    as_of_date: str | date | None = None,
    *,
    strategy_version: str | None = None,
    param_overrides: dict[str, Any] | None = None,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """针对策略模拟账户当前持仓执行退出与 T+1 限卖检查（纯只读检查，不改写账本）。"""
    now_dt = _ensure_shanghai_now(now)
    as_of_iso = (
        parse_iso_date(as_of_date, "as_of_date").isoformat()
        if as_of_date is not None
        else now_dt.date().isoformat()
    )
    reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
    spec = reg.require(strategy_id)
    version = strategy_version.strip() if strategy_version and strategy_version.strip() else spec.version
    state = load_account(settings, strategy_id, version)
    pos_inputs = account_positions_as_inputs(state)
    if not pos_inputs:
        return {
            "account_id": state.account_id,
            "strategy_id": strategy_id,
            "strategy_version": version,
            "as_of_date": as_of_iso,
            "positions_count": 0,
            "advices": [],
        }

    advices = run_check_exit(
        spec.id,
        pos_inputs,
        as_of_iso,
        settings,
        param_overrides=param_overrides,
        strategy_registry=reg,
        fetcher=fetcher,
    )
    advices = _enrich_missing_exit_advice_names(advices, settings, fetcher=fetcher)
    rolled = rollover_day(state, as_of_iso) if (state.last_trading_day is None or as_of_iso >= state.last_trading_day) else state
    advice_dicts: list[dict[str, Any]] = []
    for adv in advices:
        pos = rolled.positions.get(adv.symbol)
        advice_dicts.append(
            {
                **adv.to_dict(),
                "sellable_shares": pos.sellable_shares if pos else 0,
                "locked_today_shares": pos.locked_today_shares if pos else 0,
            }
        )
    return {
        "account_id": state.account_id,
        "strategy_id": strategy_id,
        "strategy_version": version,
        "as_of_date": as_of_iso,
        "positions_count": len(pos_inputs),
        "exit_count": sum(1 for a in advices if a.action == "exit"),
        "advices": advice_dicts,
    }


def _enrich_missing_exit_advice_names(
    advices: list[ExitAdvice],
    settings: Settings,
    *,
    fetcher: Callable[..., DataResult] | None = None,
) -> list[ExitAdvice]:
    """仅当退出建议仍缺少股票名称时，按需查询 stock_list 补齐。"""
    missing_syms = {
        adv.symbol for adv in advices if not (adv.name and adv.name.strip())
    }
    if not missing_syms:
        return advices
    fetch_fn = fetcher or data_fetch
    try:
        sl_res = fetch_fn("stock_list", settings)
    except Exception:
        return advices
    name_map: dict[str, str] = {}
    for row in sl_res.records:
        raw_sym = row.get("symbol")
        raw_name = row.get("name")
        if not raw_sym or not raw_name:
            continue
        try:
            norm = normalize_symbol(str(raw_sym))
        except ValueError:
            continue
        name_str = str(raw_name).strip()
        if name_str and norm in missing_syms:
            name_map.setdefault(norm, name_str)
    if not name_map:
        return advices
    return [
        adv
        if (adv.name and adv.name.strip())
        else (replace(adv, name=name_map[adv.symbol]) if adv.symbol in name_map else adv)
        for adv in advices
    ]


def _read_local_sw_json_cache(path: Path) -> dict[str, str] | None:
    """只读解析单个 data/cache/sw_industry/YYYY-MM-DD.json 缓存（按文件指纹进程内复用）。"""
    fp = _stat_fingerprint(path)
    if fp is None:
        return None
    with _LOCAL_SW_CACHE_LOCK:
        cached = _LOCAL_SW_JSON_CACHE.get(fp)
        if cached is not None:
            _LOCAL_SW_JSON_CACHE.move_to_end(fp)
            return cached
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or payload.get("dataset") != "sw_industry":
        return None
    raw_gaps = payload.get("gaps")
    if isinstance(raw_gaps, list) and any(
        isinstance(g, dict) and g.get("code") == "POSSIBLY_TRUNCATED" for g in raw_gaps
    ):
        return None
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        return None
    mapping: dict[str, str] = {}
    for row in records:
        if not isinstance(row, dict):
            continue
        raw_s = row.get("symbol")
        raw_in = row.get("industry_name")
        if not raw_s or not raw_in:
            continue
        ind_str = str(raw_in).strip()
        if not ind_str:
            continue
        try:
            ns = normalize_symbol(str(raw_s))
        except ValueError:
            continue
        mapping.setdefault(ns, ind_str)
    if not mapping:
        return None
    with _LOCAL_SW_CACHE_LOCK:
        _LOCAL_SW_JSON_CACHE[fp] = mapping
        _LOCAL_SW_JSON_CACHE.move_to_end(fp)
        while len(_LOCAL_SW_JSON_CACHE) > _MAX_LOCAL_SW_CACHE_ENTRIES:
            _LOCAL_SW_JSON_CACHE.popitem(last=False)
    return mapping


def _sw_version_allowed_and_rank(industry_code: str, as_of_iso: str) -> tuple[bool, int]:
    code = industry_code.strip().upper()
    if code.startswith(("8017", "8018")):
        return (as_of_iso >= "2014-02-21"), 2
    if code.startswith("8019"):
        return (as_of_iso >= "2021-07-30"), 3
    return True, 1


def _lookup_local_sw_parquet(
    settings: Settings,
    as_of_iso: str,
    target_syms: set[str],
) -> tuple[dict[str, str], bool]:
    """按 PIT 区间只读查询本地 aux/sw_industry.parquet（优先 history/aux，次选 cloud_archive/aux）。"""
    data_dir = settings.path("data")
    candidates = [
        p
        for p in (
            data_dir / "history" / "aux" / "sw_industry.parquet",
            data_dir / "cloud_archive" / "aux" / "sw_industry.parquet",
        )
        if p.is_file()
    ]
    if not candidates:
        return {}, False
    try:
        import polars as pl
    except Exception:  # noqa: BLE001
        return {}, False

    found: dict[str, str] = {}
    has_local = False
    remaining = set(target_syms)

    for p in candidates:
        try:
            lf = pl.scan_parquet(str(p))
            cols = set(lf.collect_schema().names())
            if not {"symbol", "industry_name"}.issubset(cols):
                continue
            total_rows = lf.select(pl.len()).collect().item()
            if not total_rows or int(total_rows) <= 0:
                continue
            has_local = True
            if not remaining:
                break
            pick_cols = [
                c
                for c in ("symbol", "industry_code", "industry_name", "in_date", "out_date")
                if c in cols
            ]
            df = (
                lf.filter(
                    pl.col("symbol")
                    .cast(pl.String)
                    .str.to_uppercase()
                    .is_in(sorted(remaining))
                )
                .select(pick_cols)
                .collect()
            )
        except Exception:  # noqa: BLE001
            continue

        has_in_date = "in_date" in cols
        best_by_sym: dict[str, tuple[tuple[str, int, int, str], str]] = {}
        for row in df.iter_rows(named=True):
            raw_s = row.get("symbol")
            raw_name = row.get("industry_name")
            if not raw_s or not raw_name:
                continue
            ind_name = str(raw_name).strip()
            if not ind_name:
                continue
            try:
                ns = normalize_symbol(str(raw_s))
            except ValueError:
                continue
            if ns not in remaining:
                continue
            if not has_in_date:
                found.setdefault(ns, ind_name)
                continue
            in_d = _norm_iso_day(row.get("in_date"))
            out_d = _norm_iso_day(row.get("out_date")) or None
            if in_d and out_d and in_d > out_d:
                continue
            if in_d and in_d > as_of_iso:
                continue
            if out_d is not None and as_of_iso > out_d:
                continue
            code = str(row.get("industry_code") or "").strip().upper()
            allowed, ver_rank = _sw_version_allowed_and_rank(code, as_of_iso)
            if not allowed:
                continue
            key = (in_d, ver_rank, 1 if out_d is None else 0, code)
            prev = best_by_sym.get(ns)
            if prev is None or key > prev[0]:
                best_by_sym[ns] = (key, ind_name)

        for ns, (_, ind_name) in best_by_sym.items():
            found.setdefault(ns, ind_name)
        remaining -= set(found.keys())
        if not remaining:
            break

    return found, has_local


def _load_local_sw_industries(
    settings: Settings,
    as_of_iso: str,
    symbols: Sequence[str],
) -> tuple[dict[str, str], bool]:
    """优先复用本地 sw_industry.parquet 或 cache/sw_industry/ 最近一日已有缓存解析持仓申万行业。"""
    target_syms: set[str] = set()
    for raw_s in symbols:
        try:
            target_syms.add(normalize_symbol(str(raw_s)))
        except ValueError:
            continue
    if not target_syms:
        return {}, False

    found: dict[str, str] = {}
    has_local = False

    # 扫描本地按日 JSON 缓存（严格 PIT：仅使用 <= as_of_iso 的日期，按日期降序）
    cache_dir = settings.path("data") / "cache" / "sw_industry"
    cache_files: list[tuple[str, Path]] = []
    if cache_dir.is_dir():
        try:
            for p in cache_dir.glob("*.json"):
                if p.name.startswith(".") or not p.is_file():
                    continue
                stem = p.stem
                if len(stem) != 10:
                    continue
                try:
                    date.fromisoformat(stem)
                except ValueError:
                    continue
                if stem <= as_of_iso:
                    cache_files.append((stem, p))
        except OSError:
            cache_files = []
        cache_files.sort(key=lambda item: item[0], reverse=True)

    # 1. 若命中当日 JSON 缓存，直接复用
    if cache_files and cache_files[0][0] == as_of_iso:
        same_day_map = _read_local_sw_json_cache(cache_files[0][1])
        if same_day_map:
            has_local = True
            for sym in target_syms:
                if sym in same_day_map:
                    found[sym] = same_day_map[sym]
            if len(found) == len(target_syms):
                return found, True
        cache_files = cache_files[1:]

    # 2. 查询本地 PIT sw_industry.parquet（仅过滤缺失的少量老持仓代码）
    remaining = target_syms - set(found.keys())
    if remaining:
        pq_found, pq_has_local = _lookup_local_sw_parquet(settings, as_of_iso, remaining)
        if pq_has_local:
            has_local = True
        for sym, ind_name in pq_found.items():
            found.setdefault(sym, ind_name)
        if len(found) == len(target_syms):
            return found, True

    # 3. 复用 cache/sw_industry/ 最近一日（< as_of_iso）有效缓存补全或兜底
    remaining = target_syms - set(found.keys())
    if remaining or not has_local:
        for _, p in cache_files:
            prev_map = _read_local_sw_json_cache(p)
            if not prev_map:
                continue
            has_local = True
            for sym in remaining:
                if sym in prev_map:
                    found.setdefault(sym, prev_map[sym])
            break

    return found, has_local


def _advance_sim_for_confirm_internal(
    settings: Settings,
    run_id: str,
    *,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], list[ExitAdvice]]:
    now_dt = _ensure_shanghai_now(now)
    archived = load_run(settings, run_id)
    if archived.stage != "confirm":
        raise EntryError(f"归档 {run_id} 阶段为 {archived.stage!r}，仅 confirm 归档可驱动自动模拟推进")

    reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
    spec = reg.require(archived.strategy_id)
    state, created_account = ensure_account(
        settings,
        archived.strategy_id,
        archived.strategy_version,
        trading_day=archived.as_of_date,
        now=now_dt,
    )

    if has_applied_run(settings, archived.strategy_id, archived.strategy_version, archived.run_id):
        return (
            {
                "account_id": state.account_id,
                "run_id": archived.run_id,
                "trading_day": archived.as_of_date,
                "created_account": False,
                "already_applied": True,
                "skipped": True,
                "reason": "该 confirm 归档 run_id 已驱动过前向模拟推进，跳过重复下单",
                "filled_count": 0,
                "rejected_count": 0,
                "events": [],
                "exit_advices": [],
                "skipped_exits": [],
                "skipped_buys": [],
            },
            [],
        )

    eff_params = {**spec.params, **archived.plan.params}
    rebal_cfg = resolve_plan_rebalance_config(
        archived.plan,
        eff_params,
        spec_rebalance_mode=spec.rebalance_mode,
    )
    is_buffered = rebal_cfg["rebalance_mode"] == "buffered_top_n"
    buf_size = int(rebal_cfg["buffer_size"] or 30)
    day_max_positions = rebal_cfg["max_positions"]
    day_max_per_ind = rebal_cfg["max_per_industry"]

    if is_buffered:
        buy_cands = ordered_buffered_buy_candidates(archived.plan, buffer_size=buf_size)
    else:
        buy_cands = [c for c in archived.plan.candidates if c.action == "consider"]
    held_symbols = sorted(state.positions.keys())
    quote_symbols = list(dict.fromkeys([*held_symbols, *(c.symbol for c in buy_cands)]))

    fetch_fn = fetcher or data_fetch
    qt_res: DataResult | None = None
    quote_rows: dict[str, dict[str, Any]] = {}
    if quote_symbols:
        req_fields = spec.dataset_fields.get(
            "realtime_quote",
            ("last", "prev_close", "limit_up", "limit_down"),
        )
        qt_res = fetch_fn(
            "realtime_quote",
            settings,
            required_fields=req_fields,
            symbols=quote_symbols,
        )
        for row in qt_res.records:
            raw_sym = row.get("symbol")
            if not raw_sym:
                continue
            try:
                quote_rows[normalize_symbol(str(raw_sym))] = dict(row)
            except ValueError:
                continue

    quotes_by_symbol: dict[str, MarketQuote] = {
        sym: _market_quote_from_row(quote_rows.get(sym))
        for sym in quote_symbols
    }

    # 先退出检查（含策略硬退出 + buffered_top_n 缓冲区跌出/行业超限退出）
    exit_advices: list[ExitAdvice] = []
    exit_intents: list[ExitIntent] = []
    if callable(spec.check_exit) and state.positions:
        pos_inputs = account_positions_as_inputs(state)
        exit_overrides = {
            k: v for k, v in archived.plan.params.items() if k in spec.params
        } or None

        def _reuse_quote_fetcher(dataset: str, st: Settings | None, **kwargs: Any) -> DataResult:
            if dataset == "realtime_quote" and qt_res is not None:
                return qt_res
            return fetch_fn(dataset, st, **kwargs)

        exit_advices = run_check_exit(
            spec.id,
            pos_inputs,
            archived.as_of_date,
            settings,
            param_overrides=exit_overrides,
            strategy_registry=reg,
            fetcher=_reuse_quote_fetcher,
        )
        exit_advices = _enrich_missing_exit_advice_names(exit_advices, settings, fetcher=fetcher)
        for adv in exit_advices:
            if adv.action == "exit":
                exit_intents.append(
                    ExitIntent(
                        symbol=adv.symbol,
                        reason=f"持仓退出检查触发卖出：{adv.reason}",
                    )
                )

    held_industries: dict[str, str | None] = {}
    for cand in archived.plan.candidates:
        if cand.industry:
            held_industries[cand.symbol] = cand.industry
    if is_buffered and held_symbols:
        missing_ind_held = [s for s in held_symbols if not held_industries.get(s)]
        if missing_ind_held and "sw_industry" in spec.datasets:
            local_sw, has_local_sw = _load_local_sw_industries(
                settings, archived.as_of_date, missing_ind_held
            )
            for ns, ind_name in local_sw.items():
                held_industries.setdefault(ns, ind_name)
            if not has_local_sw:
                try:
                    sw_res = fetch_fn("sw_industry", settings, trade_date=archived.as_of_date)
                    for row in sw_res.records:
                        raw_s = row.get("symbol")
                        raw_in = row.get("industry_name")
                        if raw_s and raw_in:
                            try:
                                ns = normalize_symbol(str(raw_s))
                                held_industries.setdefault(ns, str(raw_in).strip())
                            except ValueError:
                                continue
                except Exception:
                    pass

        existing_exit_syms = {ei.symbol for ei in exit_intents}
        remaining_for_buf = [s for s in held_symbols if s not in existing_exit_syms]
        buf_exits = select_buffered_rebalance_exits(
            remaining_for_buf,
            archived.plan,
            buffer_size=buf_size,
            max_per_industry=day_max_per_ind,
            held_industries=held_industries,
        )
        for sym_out, reason_out in buf_exits:
            exit_intents.append(ExitIntent(symbol=sym_out, reason=reason_out))

    # 再构建复核买入意向（避免重复加仓、按最新总资产整手计算与涨跌停/限价/资金/单行业上限由 ledger 统一裁决）
    buy_intents = [
        BuyIntent(
            symbol=cand.symbol,
            target_weight_pct=cand.target_weight_pct,
            max_price=cand.max_entry_price,
            industry=cand.industry,
            reason=(
                f"交易前复核确认买入（目标仓位 {cand.target_weight_pct:.1f}%）"
                if cand.target_weight_pct is not None
                else "交易前复核确认买入"
            ),
        )
        for cand in buy_cands
    ]

    outcome = apply_sim_run(
        settings,
        archived.strategy_id,
        archived.strategy_version,
        run_id=archived.run_id,
        trading_day=archived.as_of_date,
        exit_intents=exit_intents,
        buy_intents=buy_intents,
        quotes_by_symbol=quotes_by_symbol,
        max_positions=day_max_positions,
        max_per_industry=day_max_per_ind if is_buffered else None,
        held_industries=held_industries if is_buffered else None,
        now=now_dt,
    )
    payload = outcome.to_dict()
    payload["created_account"] = created_account
    payload["exit_advices"] = [adv.to_dict() for adv in exit_advices]
    return payload, exit_advices


def execute_apply_confirm_sim(
    settings: Settings,
    run_id: str,
    *,
    refresh_portal: bool = True,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """按已归档的 confirm run_id 驱动一次前向模拟推进（同 run_id 永久防重）。"""
    payload, _ = _advance_sim_for_confirm_internal(
        settings,
        run_id,
        strategy_registry=strategy_registry,
        fetcher=fetcher,
        now=now,
    )
    if refresh_portal and not payload.get("skipped"):
        arch = load_run(settings, run_id)
        _refresh_paper_portal(
            settings,
            now=now,
            account_keys=[(arch.strategy_id, arch.strategy_version)],
            strategy_registry=strategy_registry,
        )
    return payload


def _run_scheduled_infra_task(
    settings: Settings,
    *,
    task_id: str,
    task_version: str,
    stage: str,
    window: str,
    run_id_prefix: str,
    skip_claim_msg: str,
    future_error_msg: str,
    intraday_guard: bool,
    as_of_date: str | date | None,
    scheduled: bool,
    check_calendar: bool,
    fetcher: Callable[..., DataResult] | None,
    now: datetime | None,
    work_fn: Callable[[datetime, str], dict[str, Any]],
) -> dict[str, Any]:
    now_dt = _ensure_shanghai_now(now)
    today_iso = now_dt.date().isoformat()
    as_of_iso = (
        parse_iso_date(as_of_date, "as_of_date").isoformat()
        if as_of_date is not None
        else today_iso
    )

    if as_of_iso > today_iso:
        raise EntryError(future_error_msg.format(as_of_iso=as_of_iso, today_iso=today_iso))

    if intraday_guard and as_of_iso == today_iso and now_dt.weekday() < 5 and time(9, 0) <= now_dt.time() < time(15, 5):
        raise EntryError(
            "当前处于 A 股盘中或收盘清算前时段（09:00–15:05），禁止向本地日线历史库写入未收盘数据；"
            "请于 15:05 收盘后或 16:05 定时窗口执行"
        )

    if scheduled:
        if check_calendar:
            is_open, skip_reason = check_trading_day_if_scheduled(settings, as_of_iso, fetcher=fetcher)
            if not is_open:
                return {
                    "task_id": task_id,
                    "stage": stage,
                    "as_of_date": as_of_iso,
                    "claimed": False,
                    "skipped": True,
                    "reason": skip_reason,
                }
        sched_dt = scheduled_datetime_for(as_of_iso, window)
        is_retro = is_retrospective_run(stage, window, as_of_iso, now=now_dt)
        acquired = acquire_claim(
            settings,
            task_id,
            task_version,
            as_of_iso,
            stage,
            sched_dt,
            retrospective=is_retro,
            allow_retry_failed=True,
            now=now_dt,
        )
        if not acquired:
            existing = get_claim(settings, task_id, task_version, as_of_iso, stage)
            return {
                "task_id": task_id,
                "stage": stage,
                "as_of_date": as_of_iso,
                "claimed": False,
                "skipped": True,
                "reason": skip_claim_msg,
                "claim": existing.to_dict() if existing else None,
            }

    try:
        stats = work_fn(now_dt, as_of_iso)
        if scheduled:
            mark_claim_completed(
                settings,
                task_id,
                task_version,
                as_of_iso,
                stage,
                f"{run_id_prefix}_{as_of_iso.replace('-', '')}",
                now=now_dt,
            )
    except Exception as exc:
        if scheduled:
            mark_claim_failed(
                settings,
                task_id,
                task_version,
                as_of_iso,
                stage,
                f"{type(exc).__name__}: {exc}",
                now=now_dt,
            )
        raise

    return {
        "task_id": task_id,
        "stage": stage,
        "as_of_date": as_of_iso,
        "claimed": scheduled,
        "skipped": False,
        **stats,
    }


def execute_history_update(
    settings: Settings,
    as_of_date: str | date | None = None,
    *,
    scheduled: bool = False,
    check_calendar: bool = True,
    fetcher: Callable[..., DataResult] | None = None,
    download: Callable[[str, Path], int | None] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """封装盘后本地日线历史库自动增量更新（含盘中禁写护栏、交易日历跳过与防重认领）。"""
    return _run_scheduled_infra_task(
        settings,
        task_id=HISTORY_UPDATE_TASK_ID,
        task_version=HISTORY_UPDATE_TASK_VERSION,
        stage="history_update",
        window="history_update",
        run_id_prefix="history_update",
        skip_claim_msg="当日盘后本地日线更新已存在防重认领记录，跳过重复执行",
        future_error_msg="目标日期 {as_of_iso} 晚于当前日期 {today_iso}，禁止更新未来交易日历史日线库",
        intraday_guard=True,
        as_of_date=as_of_date,
        scheduled=scheduled,
        check_calendar=check_calendar,
        fetcher=fetcher,
        now=now,
        work_fn=lambda dt, _iso: data_update_history(settings, download=download, now=dt),
    )


def execute_draft(
    settings: Settings,
    strategy_id: str,
    as_of_date: str | date | None = None,
    *,
    param_overrides: dict[str, Any] | None = None,
    universe: Iterable[str] | None = None,
    retrospective: bool | None = None,
    scheduled: bool = False,
    check_calendar: bool = True,
    mark_account: bool = True,
    export_html: bool = False,
    refresh_portal: bool = True,
    strategy_registry: StrategyRegistry | None = None,
    factor_registry: FactorRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """执行盘后初选（draft）、不可变归档、可选防重认领、可选盘后日切盯市与可选研报导出。"""
    now_dt = _ensure_shanghai_now(now)
    as_of_iso = (
        parse_iso_date(as_of_date, "as_of_date").isoformat()
        if as_of_date is not None
        else now_dt.date().isoformat()
    )

    reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
    spec = reg.require(strategy_id)
    window = spec.draft_window if spec.draft_window != "none" else "post_close"
    is_retro = (
        retrospective
        if retrospective is not None
        else is_retrospective_run("draft", window, as_of_iso, now=now_dt)
    )

    if scheduled:
        if check_calendar:
            is_open, skip_reason = check_trading_day_if_scheduled(settings, as_of_iso, fetcher=fetcher)
            if not is_open:
                return {
                    "strategy_id": spec.id,
                    "strategy_version": spec.version,
                    "stage": "draft",
                    "as_of_date": as_of_iso,
                    "claimed": False,
                    "skipped": True,
                    "reason": skip_reason,
                }
        sched_dt = scheduled_datetime_for(as_of_iso, window)
        acquired = acquire_claim(
            settings,
            spec.id,
            spec.version,
            as_of_iso,
            "draft",
            sched_dt,
            retrospective=is_retro,
            now=now_dt,
        )
        if not acquired:
            existing = get_claim(settings, spec.id, spec.version, as_of_iso, "draft")
            return {
                "strategy_id": spec.id,
                "strategy_version": spec.version,
                "stage": "draft",
                "as_of_date": as_of_iso,
                "claimed": False,
                "skipped": True,
                "reason": "同策略同交易日同阶段已存在防重认领记录，跳过重复执行",
                "claim": existing.to_dict() if existing else None,
            }

    account_mark_info: dict[str, Any] | None = None
    try:
        plan = run_post_close(
            spec.id,
            as_of_iso,
            settings,
            universe=universe,
            param_overrides=param_overrides,
            strategy_registry=reg,
            factor_registry=factor_registry,
            fetcher=fetcher,
        )
        archived = archive_plan(settings, plan, retrospective=is_retro, now=now_dt)
        if mark_account and account_exists(settings, spec.id, spec.version):
            cur_acc = load_account(settings, spec.id, spec.version)
            if cur_acc.last_trading_day is not None and as_of_iso < cur_acc.last_trading_day:
                account_mark_info = {
                    "account_id": cur_acc.account_id,
                    "trading_day": as_of_iso,
                    "skipped": True,
                    "reason": f"归档日期 {as_of_iso} 早于账户最近交易日 {cur_acc.last_trading_day}，跳过日切盯市",
                }
            else:
                account_mark_info = execute_account_mark(
                    settings,
                    spec.id,
                    as_of_iso,
                    strategy_version=spec.version,
                    refresh_portal=False,
                    strategy_registry=reg,
                    fetcher=fetcher,
                    now=now_dt,
                )
        if scheduled:
            mark_claim_completed(
                settings,
                spec.id,
                spec.version,
                as_of_iso,
                "draft",
                archived.run_id,
                now=now_dt,
            )
    except Exception as exc:
        if scheduled:
            mark_claim_failed(
                settings,
                spec.id,
                spec.version,
                as_of_iso,
                "draft",
                f"{type(exc).__name__}: {exc}",
                now=now_dt,
            )
        raise

    out: dict[str, Any] = {
        "run_id": archived.run_id,
        "strategy_id": archived.strategy_id,
        "strategy_version": archived.strategy_version,
        "stage": archived.stage,
        "as_of_date": archived.as_of_date,
        "retrospective": archived.retrospective,
        "claimed": scheduled,
        "skipped": False,
        "universe_count": plan.universe_count,
        "candidate_count": len(plan.candidates),
        "gap_count": len(plan.gaps),
        "ai_calls": plan.ai_calls,
    }
    if account_mark_info is not None:
        out["account_mark"] = account_mark_info
    if export_html:
        exported = export_report(settings, archived.run_id, now=now_dt)
        out["report"] = _format_report_info(exported)
    if refresh_portal and (
        export_html or (account_mark_info is not None and not account_mark_info.get("skipped"))
    ):
        _refresh_paper_portal(
            settings,
            now=now_dt,
            account_keys=[(archived.strategy_id, archived.strategy_version)],
            strategy_registry=reg,
        )
    return out


def execute_confirm(
    settings: Settings,
    strategy_id: str,
    as_of_date: str | date | None = None,
    *,
    draft_run_id: str | None = None,
    param_overrides: dict[str, Any] | None = None,
    retrospective: bool | None = None,
    scheduled: bool = False,
    check_calendar: bool = True,
    auto_sim: bool = False,
    export_html: bool = False,
    refresh_portal: bool = True,
    compact: bool = False,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """执行交易前复核（confirm）、不可变归档、可选防重认领、可选自动模拟推进与可选研报导出。"""
    now_dt = _ensure_shanghai_now(now)
    as_of_iso = (
        parse_iso_date(as_of_date, "as_of_date").isoformat()
        if as_of_date is not None
        else now_dt.date().isoformat()
    )

    reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
    spec = reg.require(strategy_id)

    window = spec.confirm_window if spec.confirm_window != "none" else "pre_open_auction"
    is_retro = (
        retrospective
        if retrospective is not None
        else is_retrospective_run("confirm", window, as_of_iso, now=now_dt)
    )

    if scheduled and not is_retro and as_of_iso == now_dt.date().isoformat():
        earliest_dt = earliest_datetime_for(as_of_iso, window)
        if earliest_dt is not None and now_dt < earliest_dt:
            return {
                "strategy_id": spec.id,
                "strategy_version": spec.version,
                "stage": "confirm",
                "as_of_date": as_of_iso,
                "claimed": False,
                "skipped": True,
                "reason": (
                    f"早于窗口最早执行时间 {earliest_dt.strftime('%H:%M')}（窗口 {window}，"
                    f"当前 {now_dt.strftime('%H:%M:%S')}），跳过执行且不占用当日防重认领"
                ),
            }

    if draft_run_id is not None:
        draft_arch = load_run(settings, draft_run_id)
        if draft_arch.strategy_id != spec.id or draft_arch.stage != "draft":
            raise EntryError(f"归档 {draft_run_id} 不是策略 {spec.id} 的盘后初选（draft）记录")
    else:
        runs = list_runs(settings, strategy_id=spec.id, stage="draft")
        candidates = [
            r
            for r in runs
            if r["strategy_version"] == spec.version and r["as_of_date"] < as_of_iso
        ]
        if not candidates:
            raise EntryError(
                f"未找到策略 {spec.id} v{spec.version} 早于 {as_of_iso} 的已归档盘后初选（draft）名单"
            )
        candidates.sort(
            key=lambda r: (r["as_of_date"], r["archived_at"], r["run_id"]),
            reverse=True,
        )
        draft_arch = load_run(settings, str(candidates[0]["run_id"]))

    if scheduled:
        if check_calendar:
            is_open, skip_reason = check_trading_day_if_scheduled(settings, as_of_iso, fetcher=fetcher)
            if not is_open:
                return {
                    "strategy_id": spec.id,
                    "strategy_version": spec.version,
                    "stage": "confirm",
                    "as_of_date": as_of_iso,
                    "claimed": False,
                    "skipped": True,
                    "reason": skip_reason,
                }
        sched_dt = scheduled_datetime_for(as_of_iso, window)
        acquired = acquire_claim(
            settings,
            spec.id,
            spec.version,
            as_of_iso,
            "confirm",
            sched_dt,
            retrospective=is_retro,
            now=now_dt,
        )
        if not acquired:
            existing = get_claim(settings, spec.id, spec.version, as_of_iso, "confirm")
            return {
                "strategy_id": spec.id,
                "strategy_version": spec.version,
                "stage": "confirm",
                "as_of_date": as_of_iso,
                "claimed": False,
                "skipped": True,
                "reason": "同策略同交易日同阶段已存在防重认领记录，跳过重复执行",
                "claim": existing.to_dict() if existing else None,
            }

    sim_info: dict[str, Any] | None = None
    exit_advices: list[ExitAdvice] = []
    try:
        plan = run_confirm_before_trade(
            spec.id,
            draft_arch.plan,
            as_of_iso,
            settings,
            param_overrides=param_overrides,
            strategy_registry=reg,
            fetcher=fetcher,
        )
        archived = archive_plan(
            settings,
            plan,
            retrospective=is_retro,
            source_run_id=draft_arch.run_id,
            now=now_dt,
        )
        if auto_sim:
            sim_info, exit_advices = _advance_sim_for_confirm_internal(
                settings,
                archived.run_id,
                strategy_registry=reg,
                fetcher=fetcher,
                now=now_dt,
            )
        if scheduled:
            mark_claim_completed(
                settings,
                spec.id,
                spec.version,
                as_of_iso,
                "confirm",
                archived.run_id,
                now=now_dt,
            )
    except Exception as exc:
        if scheduled:
            mark_claim_failed(
                settings,
                spec.id,
                spec.version,
                as_of_iso,
                "confirm",
                f"{type(exc).__name__}: {exc}",
                now=now_dt,
            )
        raise

    out: dict[str, Any] = {
        "run_id": archived.run_id,
        "source_run_id": draft_arch.run_id,
        "strategy_id": archived.strategy_id,
        "strategy_version": archived.strategy_version,
        "stage": archived.stage,
        "as_of_date": archived.as_of_date,
        "retrospective": archived.retrospective,
        "claimed": scheduled,
        "skipped": False,
        "universe_count": plan.universe_count,
        "candidate_count": len(plan.candidates),
        "gap_count": len(plan.gaps),
        "ai_calls": plan.ai_calls,
    }
    if compact:
        out["compact"] = True
    if sim_info is not None:
        out["sim"] = _compact_confirm_sim(sim_info) if compact else sim_info
    if export_html:
        exported = export_report(
            settings,
            archived.run_id,
            exit_advices=exit_advices or None,
            confirm_window=spec.confirm_window,
            now=now_dt,
        )
        out["report"] = _format_report_info(
            exported,
            compact=compact,
            hide_technical_ids=settings.report_display_config().hide_technical_ids,
        )
    if refresh_portal and (export_html or auto_sim):
        _refresh_paper_portal(
            settings,
            now=now_dt,
            account_keys=[(archived.strategy_id, archived.strategy_version)],
            strategy_registry=reg,
        )
    return out


def execute_review(
    settings: Settings,
    run_id: str,
    as_of_date: str | date | None = None,
    *,
    horizons: tuple[int, ...] = (1, 3, 5),
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """对已归档原名单执行 T+N 观察复盘并返回标准化字典。"""
    now_dt = now or now_shanghai()
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=SHANGHAI)
    as_of_iso = (
        parse_iso_date(as_of_date, "as_of_date").isoformat()
        if as_of_date is not None
        else now_dt.date().isoformat()
    )
    report = review_run_observations(
        settings,
        run_id,
        as_of_iso,
        horizons=horizons,
        fetcher=fetcher,
        now=now_dt,
    )
    try:
        reviewed_arch = load_run(settings, run_id)
        acc_keys: Sequence[tuple[str, str]] | None = [(reviewed_arch.strategy_id, reviewed_arch.strategy_version)]
    except Exception:  # noqa: BLE001
        acc_keys = None
    _refresh_paper_portal(settings, now=now_dt, account_keys=acc_keys)
    return report.to_dict()


def execute_export_report(
    settings: Settings,
    run_id: str,
    *,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    prior_run_id: str | None = None,
    include_account: bool = True,
    include_account_amounts: bool = False,
    now: datetime | None = None,
) -> ExportedReport:
    """导出离线单文件 HTML 研报与对话摘要，并自动刷新模拟盘中心与全站根入口。"""
    exported = export_report(
        settings,
        run_id,
        output_path=output_path,
        overwrite=overwrite,
        prior_run_id=prior_run_id,
        include_account=include_account,
        include_account_amounts=include_account_amounts,
        now=now,
    )
    _refresh_paper_portal(
        settings,
        now=now,
        account_keys=[(exported.bundle.run.strategy_id, exported.bundle.run.strategy_version)],
    )
    return exported


def execute_export_dashboard(
    settings: Settings,
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """生成或刷新本机私人多策略单文件 HTML 总览看板（默认路径同步刷新单策略累计模拟报告与全站根入口）。"""
    if output_path is None:
        hub_file = default_backtests_dir(settings) / DEFAULT_BACKTEST_HUB_FILENAME
        need_hub = not hub_file.is_file()
        hub_inputs = _collect_backtest_hub_inputs(settings, include_factor_index_stats=need_hub)
        backtests = hub_inputs["backtests"]
        mf_studies = hub_inputs["multifactor_studies"]
        strategy_meta = hub_inputs["strategy_meta"]
        factor_index_stats = hub_inputs["factor_index_stats"] if need_hub else None
        exported: ExportedDashboard = export_dashboard(
            settings,
            output_path=None,
            title=title,
            now=now,
            strategy_meta=strategy_meta,
            backtests=backtests,
            multifactor_studies=mf_studies,
        )
        if need_hub:
            export_backtest_hub(
                settings,
                backtests=backtests,
                multifactor_studies=mf_studies,
                strategy_meta=strategy_meta,
                factor_index_stats=factor_index_stats,
                now=now,
            )
        export_root_portal(
            settings,
            backtests=backtests,
            multifactor_studies=mf_studies,
            strategy_meta=strategy_meta,
            factor_index_stats=factor_index_stats,
            dashboard_data=exported.dashboard_data,
            now=now,
        )
        return exported.to_dict()

    exported = export_dashboard(
        settings,
        output_path=output_path,
        title=title,
        now=now,
    )
    return exported.to_dict()


def execute_export_public_site(
    settings: Settings,
    *,
    site_dir: str | Path | None = None,
    title: str | None = None,
    include_private_ids: Iterable[str] | None = None,
    base_url: str | None = None,
    commit: bool = False,
    commit_message: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """导出多期脱敏公开静态展示站，并可选在独立静态站仓库中执行本地提交（永不推送）。"""
    exported: ExportedPublicSite = export_public_site(
        settings,
        site_dir=site_dir,
        title=title,
        include_private_ids=include_private_ids,
        base_url=base_url,
        now=now,
    )
    payload: dict[str, Any] = {
        **exported.to_dict(),
        "summary": dict(exported.manifest.get("summary") or {}),
    }
    if commit:
        commit_res: PublicSiteCommitResult = commit_public_site(
            exported.site_dir,
            message=commit_message,
            settings=settings,
            now=now,
        )
        payload["git_commit"] = commit_res.to_dict()
    return payload


def list_strategy_summaries(
    settings: Settings | None,
    *,
    visibility: str | None = None,
    confirm_window: str | None = None,
    compact: bool = False,
    include_path: bool = False,
    strategy_registry: StrategyRegistry | None = None,
) -> list[dict[str, Any]]:
    """列出已发现并校验通过的策略元信息摘要（支持 confirm_window 过滤与 compact 精简模式）。"""
    if confirm_window is not None and confirm_window not in CONFIRM_WINDOWS:
        raise ValueError(f"无效 confirm_window 过滤值: {confirm_window!r}")
    reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
    items: list[dict[str, Any]] = []
    for spec in reg.list_strategies(visibility=visibility):
        if confirm_window is not None and spec.confirm_window != confirm_window:
            continue
        if compact:
            entry: dict[str, Any] = {
                "id": spec.id,
                "name": spec.name,
                "version": spec.version,
                "visibility": spec.visibility,
                "category": spec.category,
                "schedule": {"draft": spec.draft_window, "confirm": spec.confirm_window},
                "uses_ai_evidence": spec.uses_ai_evidence,
                "rebalance_mode": spec.rebalance_mode,
            }
        else:
            entry = {
                "id": spec.id,
                "name": spec.name,
                "version": spec.version,
                "visibility": spec.visibility,
                "category": spec.category,
                "schedule": {"draft": spec.draft_window, "confirm": spec.confirm_window},
                "factors": list(spec.factors),
                "datasets": list(spec.datasets),
                "uses_ai_evidence": spec.uses_ai_evidence,
                "params": dict(spec.params),
                "description": spec.description,
                "source_sha256": spec.source_sha256,
            }
        if include_path and spec.source_path is not None:
            entry["source_path"] = str(spec.source_path)
        items.append(entry)
    return items


DEFAULT_FETCH_DATA_LIMIT = 50
MAX_FETCH_DATA_LIMIT = 200


def run_data_doctor(settings: Settings, *, probe: bool = False) -> dict[str, Any]:
    """调用数据层 doctor 检查渠道能力与健康度矩阵。"""
    return data_doctor(settings, probe=probe)


def _normalize_dataset_fields(
    raw_fields: Iterable[str] | None,
    *,
    param_name: str,
    dataset: str,
    allowed_fields: set[str],
    allow_empty: bool = False,
) -> list[str] | None:
    if raw_fields is None:
        return None
    if isinstance(raw_fields, (str, bytes)):
        raise ValueError(f"{param_name} 必须为字段名列表，不能为单个字符串")
    out: list[str] = []
    for item in raw_fields:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{param_name} 元素必须为非空字符串，收到: {item!r}")
        fname = item.strip()
        if fname not in allowed_fields:
            raise ValueError(f"数据集 {dataset!r} 不包含标准字段: {fname!r}")
        if fname not in out:
            out.append(fname)
    if not out and not allow_empty:
        raise ValueError(f"{param_name} 不能为空列表")
    return out


def execute_fetch_data(
    settings: Settings,
    dataset: str,
    *,
    shape: str | None = None,
    symbol: str | None = None,
    symbols: Iterable[str] | None = None,
    trade_date: str | date | None = None,
    start: str | date | None = None,
    end: str | date | None = None,
    fields: Iterable[str] | None = None,
    required_fields: Iterable[str] | None = None,
    include_seats: bool | None = None,
    board_code: str | None = None,
    board_type: str | None = None,
    taxonomy: str | None = None,
    pool_type: str | None = None,
    stage: str | None = None,
    scope: str | None = None,
    window_days: int | None = None,
    lookback_days: int | None = None,
    max_wait_sec: float | None = None,
    extra_params: dict[str, Any] | None = None,
    limit: int = DEFAULT_FETCH_DATA_LIMIT,
    offset: int = 0,
    fetcher: Callable[..., DataResult] | None = None,
) -> dict[str, Any]:
    """按 28 个标准化数据集执行只读查询、字段裁剪与有界返回。"""
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset 必须为非空字符串")
    ds_name = dataset.strip()
    if ds_name not in DATASETS:
        raise ValueError(f"未知数据集: {ds_name!r}")

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(f"limit 必须为整数，收到: {limit!r}")
    eff_limit = max(1, min(limit, MAX_FETCH_DATA_LIMIT))

    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"offset 必须为非负整数，收到: {offset!r}")

    allowed_fields = set(DATASETS[ds_name]["fields"])
    selected_fields = _normalize_dataset_fields(
        fields,
        param_name="fields",
        dataset=ds_name,
        allowed_fields=allowed_fields,
        allow_empty=False,
    )
    req_fields = _normalize_dataset_fields(
        required_fields,
        param_name="required_fields",
        dataset=ds_name,
        allowed_fields=allowed_fields,
        allow_empty=True,
    ) or []

    eff_shape: str | None = None
    if shape is not None:
        if not isinstance(shape, str) or not shape.strip():
            raise ValueError(f"shape 必须为非空字符串，收到: {shape!r}")
        eff_shape = shape.strip()
        allowed_shapes = DATASETS[ds_name]["shapes"]
        if eff_shape not in allowed_shapes:
            raise ValueError(
                f"数据集 {ds_name!r} 不支持查询方式 shape={eff_shape!r}（可选: {allowed_shapes}）"
            )

    if extra_params is not None and not isinstance(extra_params, dict):
        raise ValueError("params 必须为字典对象")
    query_params: dict[str, Any] = dict(extra_params or {})

    if symbol is not None:
        query_params["symbol"] = symbol
    if symbols is not None:
        if isinstance(symbols, (str, bytes)):
            raise ValueError("symbols 必须为代码列表，不能为单个字符串")
        query_params["symbols"] = [
            s.strip() if isinstance(s, str) else s for s in symbols
        ]
    if trade_date is not None:
        query_params["trade_date"] = parse_iso_date(trade_date, "trade_date").isoformat()
    if start is not None:
        query_params["start"] = parse_iso_date(start, "start").isoformat()
    if end is not None:
        query_params["end"] = parse_iso_date(end, "end").isoformat()
    if include_seats is not None:
        query_params["include_seats"] = include_seats
    if board_code is not None:
        query_params["board_code"] = board_code
    if board_type is not None:
        query_params["board_type"] = board_type
    if taxonomy is not None:
        query_params["taxonomy"] = taxonomy
    if pool_type is not None:
        query_params["pool_type"] = pool_type
    if stage is not None:
        query_params["stage"] = stage
    if scope is not None:
        query_params["scope"] = scope
    if window_days is not None:
        query_params["window_days"] = window_days
    if lookback_days is not None:
        query_params["lookback_days"] = lookback_days
    if max_wait_sec is not None:
        query_params["max_wait_sec"] = max_wait_sec

    if eff_shape is not None and eff_shape.startswith("dc_") and query_params.get("taxonomy") is None:
        query_params["taxonomy"] = "dc"

    resolved_shape = data_validate_params(ds_name, query_params)
    if eff_shape is not None and resolved_shape != eff_shape:
        raise ValueError(
            f"数据集 {ds_name!r} 参数对应查询方式为 {resolved_shape!r}，与指定 shape={eff_shape!r} 不一致"
        )

    fetch_fn = fetcher or data_fetch
    call_kwargs = dict(query_params)
    if req_fields:
        call_kwargs["required_fields"] = tuple(req_fields)
    result = fetch_fn(ds_name, settings, **call_kwargs)

    all_records = list(result.records)
    total_count = len(all_records)
    sliced = all_records[offset : offset + eff_limit]
    if selected_fields is not None:
        field_set = set(selected_fields)
        projected = [
            {k: row[k] for k in selected_fields if k in row}
            for row in sliced
        ]
        units = {k: v for k, v in result.units.items() if k in field_set}
    else:
        projected = [dict(row) for row in sliced]
        units = dict(result.units)

    return {
        "dataset": result.dataset,
        "label": DATASETS[ds_name]["label"],
        "shape": resolved_shape,
        "status": result.status,
        "source": result.source,
        "endpoint": result.endpoint,
        "requested_at": result.requested_at.isoformat(),
        "received_at": result.received_at.isoformat() if result.received_at else None,
        "as_of": result.as_of.isoformat() if result.as_of else None,
        "stale": result.stale,
        "units": units,
        "total_count": total_count,
        "returned_count": len(projected),
        "limit": eff_limit,
        "offset": offset,
        "truncated": (offset + len(projected)) < total_count,
        "records": projected,
        "gaps": [asdict(g) for g in result.gaps],
        "attempts": [asdict(a) for a in result.attempts],
        "notes": list(result.notes),
    }


def _format_backtest_summary(res: Any) -> dict[str, Any]:
    payload = res.to_dict()
    out: dict[str, Any] = {
        "backtest_id": payload["backtest_id"],
        "mode": payload["mode"],
        "backend": payload["backend"],
        "strategy_id": payload["strategy_id"],
        "strategy_version": payload["strategy_version"],
        "start_date": payload["start_date"],
        "end_date": payload["end_date"],
        "execution_price_mode": payload["execution_price_mode"],
        "universe_count": payload["universe_count"],
        "has_delisted_stocks": payload["has_delisted_stocks"],
        "delisted_symbol_count": payload["delisted_symbol_count"],
        "metrics": payload["metrics"],
        "benchmarks": payload.get("benchmarks") or [],
        "nav_points_count": len(payload["nav_series"]),
        "trades_count": len(payload["trades"]),
        "corporate_actions_count": len(payload["corporate_actions"]),
        "gap_count": len(payload["gaps"]),
        "gaps": payload["gaps"][:10],
        "coverage_warnings": payload["coverage_warnings"],
        "disclaimers": payload["disclaimers"],
        "timing_sec": payload["timing_sec"],
    }
    if payload.get("strategy_name") is not None:
        out["strategy_name"] = payload["strategy_name"]
    if payload.get("strategy_category") is not None:
        out["strategy_category"] = payload["strategy_category"]
    for fkey in ("family_id", "family_name", "family_desc", "variant_label", "is_extension", "variant_order"):
        if payload.get(fkey) is not None:
            out[fkey] = payload[fkey]
    return out


def _load_backtest_payload_raw(settings: Settings, backtest_id: str) -> dict[str, Any]:
    """只读加载历史回测归档字典（兼容缺字段存量 bt_*.json，严守路径安全）。"""
    bid = str(backtest_id or "").strip()
    if not bid or "/" in bid or "\\" in bid or ".." in bid:
        raise EntryError(f"非法 backtest_id: {backtest_id!r}")
    try:
        return load_backtest_result(settings, bid).to_dict()
    except FileNotFoundError as exc:
        raise EntryError(str(exc)) from exc
    except (KeyError, TypeError, ValueError):
        path = backtests_dir(settings) / f"{bid}.json"
        if not path.is_file():
            raise EntryError(f"回测归档不存在: {bid}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise EntryError(f"回测归档格式无效: {bid}")
        raw.setdefault("backtest_id", bid)
        return raw


def _match_backtest_2x_stress(
    backtest_id: str,
    all_backtests: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """按 (strategy_id, start_date, end_date) 自动匹配同区间 2× 滑点压测对照摘要。"""
    target = next((b for b in all_backtests if str(b.get("backtest_id") or "") == backtest_id), None)
    if target is None:
        return None
    sid = str(target.get("strategy_id") or "")
    sd = str(target.get("start_date") or "")
    ed = str(target.get("end_date") or "")
    raw_s1 = target.get("slippage_bps")
    if (
        not sid
        or not sd
        or not ed
        or isinstance(raw_s1, bool)
        or not isinstance(raw_s1, (int, float))
        or float(raw_s1) <= 0.0
    ):
        return None
    s1 = float(raw_s1)
    matches = [
        dict(other)
        for other in all_backtests
        if str(other.get("backtest_id") or "") != backtest_id
        and str(other.get("strategy_id") or "") == sid
        and str(other.get("start_date") or "") == sd
        and str(other.get("end_date") or "") == ed
        and not isinstance(other.get("slippage_bps"), bool)
        and isinstance(other.get("slippage_bps"), (int, float))
        and float(other["slippage_bps"]) >= s1 * 1.8
    ]
    if not matches:
        return None
    matches.sort(key=lambda x: str(x.get("generated_at") or ""), reverse=True)
    return matches[0]


def _auto_export_saved_backtest(
    settings: Settings,
    res: Any,
    *,
    strategy_registry: StrategyRegistry | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """在回测 save=True 落盘 JSON 后自动导出离线脱敏复盘报告并刷新历史回测中心与根入口。"""
    payload = res.to_dict()
    bid = str(payload["backtest_id"])
    sid = str(payload["strategy_id"])
    meta_map = _collect_strategy_meta_map(settings, strategy_registry=strategy_registry)
    all_bts = list_backtest_results(settings)
    stress_2x = _match_backtest_2x_stress(bid, all_bts)
    exported: ExportedBacktestReport = export_backtest_report(
        settings,
        payload,
        strategy_meta=meta_map.get(sid),
        stress_2x_summary=stress_2x,
        overwrite=True,
        now=now,
    )
    hub_after = _refresh_backtest_portal(settings, now=now)
    return {
        "backtest_id": exported.backtest_id,
        "category_code": exported.category_code,
        "html_filename": exported.html_filename,
        "html_path": str(exported.html_path),
        "report_rel_path": _workspace_rel(
            settings, exported.html_path, f"data/backtests/reports/{exported.html_filename}"
        ),
        "hub_rel_path": _workspace_rel(
            settings, hub_after.html_path, f"data/backtests/{DEFAULT_BACKTEST_HUB_FILENAME}"
        ),
        "portal_rel_path": DEFAULT_PORTAL_FILENAME,
        "chat_summary": exported.chat_summary,
    }


def execute_backtest_strategy(
    settings: Settings,
    strategy_id: str,
    start_date: str | date,
    end_date: str | date,
    *,
    execution_price_mode: str | None = None,
    param_overrides: dict[str, Any] | None = None,
    rebalance_every_n_days: int = 1,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    save: bool = False,
    strategy_registry: StrategyRegistry | None = None,
    factor_registry: FactorRegistry | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """执行精确策略复用模式的历史回测（严格 PIT，不污染前向模拟账本；save=True 自动导出离线报告并刷新回测中心）。"""
    res = run_strategy_backtest(
        settings,
        strategy_id,
        start_date,
        end_date,
        execution_price_mode=execution_price_mode,
        param_overrides=param_overrides,
        rebalance_every_n_days=rebalance_every_n_days,
        carry_pending_sells=carry_pending_sells,
        financial_restatement_cooldown_days=financial_restatement_cooldown_days,
        max_daily_amount_participation_pct=max_daily_amount_participation_pct,
        save=save,
        strategy_registry=strategy_registry,
        factor_registry=factor_registry,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )
    out = _format_backtest_summary(res)
    if save:
        out["report"] = _auto_export_saved_backtest(
            settings,
            res,
            strategy_registry=strategy_registry,
        )
    return out


def execute_backtest_panel(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    strategy_id: str | None = None,
    backend: str = "auto",
    execution_price_mode: str | None = None,
    rebalance_every_n_days: int | None = None,
    signal_params: dict[str, Any] | None = None,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    build_rust: bool = False,
    save: bool = False,
    strategy_registry: StrategyRegistry | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """执行 Polars 向量化面板 + Rust/Python 整数分高速历史回测（save=True 自动导出离线报告并刷新回测中心）。"""
    if build_rust and not is_rust_available():
        build_rust_kernel(release=True)
    res = run_fast_strategy_backtest(
        settings,
        strategy_id=strategy_id,
        start_date=start_date,
        end_date=end_date,
        param_overrides=signal_params,
        execution_price_mode=execution_price_mode,
        backend=backend,
        rebalance_every_n_days=rebalance_every_n_days,
        carry_pending_sells=carry_pending_sells,
        financial_restatement_cooldown_days=financial_restatement_cooldown_days,
        max_daily_amount_participation_pct=max_daily_amount_participation_pct,
        save=save,
        strategy_registry=strategy_registry,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )
    out = _format_backtest_summary(res)
    if save:
        out["report"] = _auto_export_saved_backtest(
            settings,
            res,
            strategy_registry=strategy_registry,
        )
    return out


def execute_backtest_backfill(
    settings: Settings,
    datasets: Iterable[str],
    start_date: str | date,
    end_date: str | date,
    *,
    overwrite: bool = False,
    fetcher: Callable[..., DataResult] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int | None = None,
) -> dict[str, Any]:
    """按需离线增量回填历史回测辅助数据集至 `<private>/data/history/aux/`。"""
    kwargs: dict[str, Any] = {
        "overwrite": overwrite,
        "fetcher": fetcher,
    }
    bf_params = inspect.signature(backfill_aux_datasets).parameters
    if progress_callback is not None and "progress_callback" in bf_params:
        kwargs["progress_callback"] = progress_callback
    if flush_every_n_days is not None and "flush_every_n_days" in bf_params:
        kwargs["flush_every_n_days"] = int(flush_every_n_days)
    summary = backfill_aux_datasets(
        settings,
        datasets,
        start_date,
        end_date,
        **kwargs,
    )
    return {"datasets": summary, "count": len(summary)}


def execute_backtest_audit(
    settings: Settings,
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    """执行全历史库行级体检与辅助表一致性审计。"""
    return audit_history_quality(settings, write_report=write_report)


_WS_UNSET = object()


def execute_minute_cloud_sync(
    settings: Settings,
    *,
    freqs: Iterable[str] = ("5m", "1m"),
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    months: Iterable[str] | None = None,
    reverse: bool = True,
    max_workers: int = 6,
    requests_per_minute: int = 360,
    upload: bool = True,
    cleanup_local: bool = True,
    overwrite: bool = False,
    folder_name: str | None = None,
    parent_folder_name: Any = _WS_UNSET,
    minute_fetcher: Callable[[Sequence[str], str, str], list[dict[str, Any]]] | None = None,
    gdrive_runner: Callable[[list[str]], tuple[int, str, str]] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """按月流式拉取历史分钟线、体检校验并直传 Google Drive 后清理本地临时文件。"""
    from core.config import _UNSET as _CFG_UNSET, resolve_cloud_archive_folders

    eff_folder, eff_parent = resolve_cloud_archive_folders(
        settings,
        folder_name=folder_name,
        parent_folder_name=_CFG_UNSET if parent_folder_name is _WS_UNSET else parent_folder_name,
    )
    return archive_minute_bars_to_gdrive(
        settings,
        freqs=list(freqs),
        start_date=start_date,
        end_date=end_date,
        months=list(months) if months is not None else None,
        reverse=reverse,
        max_workers=max_workers,
        requests_per_minute=requests_per_minute,
        upload=upload,
        cleanup_local=cleanup_local,
        overwrite=overwrite,
        folder_name=eff_folder,
        parent_folder_name=eff_parent,
        minute_fetcher=minute_fetcher,
        gdrive_runner=gdrive_runner,
        progress_callback=progress_callback,
    )


def execute_cloud_sync(
    settings: Settings,
    as_of_date: str | date | None = None,
    *,
    scheduled: bool = False,
    check_calendar: bool = True,
    skip_update: bool = False,
    skip_aux: bool = False,
    refresh_financial_events: bool = True,
    skip_upload: bool = False,
    include_adjusted_daily: bool = True,
    include_minute: bool | None = None,
    minute_freqs: Iterable[str] = ("5m", "1m"),
    catchup: bool = False,
    folder_name: str | None = None,
    parent_folder_name: Any = _WS_UNSET,
    fetcher: Callable[..., DataResult] | None = None,
    minute_fetcher: Callable[[Sequence[str], str, str], list[dict[str, Any]]] | None = None,
    download: Callable[[str, Path], int | None] | None = None,
    gdrive_runner: Callable[[list[str]], tuple[int, str, str]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """执行盘后辅助库追平、全库体检门禁、统一字段归档与 Google Drive 增量同步（支持晚间补齐分钟线）。"""
    from core.config import _UNSET as _CFG_UNSET, resolve_cloud_archive_folders

    eff_folder, eff_parent = resolve_cloud_archive_folders(
        settings,
        folder_name=folder_name,
        parent_folder_name=_CFG_UNSET if parent_folder_name is _WS_UNSET else parent_folder_name,
    )
    now_dt_preview = _ensure_shanghai_now(now)
    target_iso_preview = (
        parse_iso_date(as_of_date, "as_of_date").isoformat()
        if as_of_date is not None
        else now_dt_preview.date().isoformat()
    )
    # 晚间 catchup 默认跳过已完成的日线拉取；但若当日盘后 cloud_archive 主同步失败，
    # 或盘后 local_history 与 cloud_archive 均未完成且本地日线 max_date 落后目标日，则自动接手补齐日线
    recover_daily_on_catchup = False
    if catchup and not skip_update:
        prev_main_claim = get_claim(
            settings, CLOUD_SYNC_TASK_ID, CLOUD_SYNC_TASK_VERSION, target_iso_preview, "cloud_sync"
        )
        if prev_main_claim is not None:
            recover_daily_on_catchup = prev_main_claim.status == "failed"
        else:
            prev_hist_claim = get_claim(
                settings, HISTORY_UPDATE_TASK_ID, HISTORY_UPDATE_TASK_VERSION, target_iso_preview, "history_update"
            )
            hist_done = prev_hist_claim is not None and prev_hist_claim.status == "completed"
            if not hist_done:
                from data.history import manifest as data_history_manifest

                hm = data_history_manifest(settings)
                hist_max = str((hm or {}).get("daily_k", {}).get("max_date") or "").strip()
                recover_daily_on_catchup = (not hist_max) or (hist_max < target_iso_preview)
    eff_skip_update = (not recover_daily_on_catchup) if (catchup and not skip_update) else skip_update
    eff_include_minute = catchup if include_minute is None else bool(include_minute)
    return _run_scheduled_infra_task(
        settings,
        task_id=CLOUD_CATCHUP_TASK_ID if catchup else CLOUD_SYNC_TASK_ID,
        task_version=CLOUD_CATCHUP_TASK_VERSION if catchup else CLOUD_SYNC_TASK_VERSION,
        stage="cloud_sync",
        window="cloud_catchup" if catchup else "cloud_sync",
        run_id_prefix="cloud_catchup" if catchup else "cloud_sync",
        skip_claim_msg=(
            "当日晚间云端补齐同步已存在防重认领记录，跳过重复执行"
            if catchup
            else "当日盘后云端归档同步已存在防重认领记录，跳过重复执行"
        ),
        future_error_msg="目标日期 {as_of_iso} 晚于当前日期 {today_iso}，禁止同步未来交易日数据",
        intraday_guard=not eff_skip_update,
        as_of_date=as_of_date,
        scheduled=scheduled,
        check_calendar=check_calendar,
        fetcher=fetcher,
        now=now,
        work_fn=lambda dt, iso: sync_daily_cloud_pipeline(
            settings,
            end_date=iso if as_of_date is not None else None,
            update_daily_history=not eff_skip_update,
            backfill_aux=not skip_aux,
            refresh_financial_events=refresh_financial_events,
            include_adjusted_daily=include_adjusted_daily,
            upload=not skip_upload,
            include_minute=eff_include_minute,
            minute_freqs=tuple(minute_freqs),
            folder_name=eff_folder,
            parent_folder_name=eff_parent,
            download=download,
            fetcher=fetcher,
            minute_fetcher=minute_fetcher,
            gdrive_runner=gdrive_runner,
            now=dt,
        ),
    )


def execute_backtest_list(
    settings: Settings,
    *,
    limit: int = 20,
    include_jobs: bool = False,
) -> dict[str, Any]:
    """只读列举已保存的历史回测归档摘要（可选附带后台异步任务清单）。"""
    items = list_backtest_results(settings)
    cap = max(1, min(int(limit), 100))
    out: dict[str, Any] = {
        "backtests": items[:cap],
        "total_count": len(items),
        "rust_kernel_ready": is_rust_available(),
    }
    if include_jobs:
        jobs = list_backtest_jobs(settings, limit=cap)
        out["jobs"] = jobs
        out["jobs_count"] = len(jobs)
    return out


def _resolve_unified_category_href_for_record(
    settings: Settings,
    *,
    backtest_id: str,
    strategy_id: str,
    payload: Mapping[str, Any],
    strategy_meta: Mapping[str, Any] | None,
    fam_cat_map: Mapping[str, tuple[str, str]],
) -> str | None:
    """根据家族统一主分类映射，返回单份报告应指向的大分类总览页相对路径（防止多变体异类归组后断链）。"""
    if not fam_cat_map:
        return None
    fam_cfgs = settings.strategy_family_configs()
    by_rid = fam_cfgs.get(backtest_id) or {}
    by_sid = fam_cfgs.get(strategy_id) or {}
    smeta = strategy_meta if isinstance(strategy_meta, Mapping) else {}
    eff_fid = (
        str(
            by_rid.get("family_id")
            or by_sid.get("family_id")
            or payload.get("family_id")
            or smeta.get("family_id")
            or strategy_id
        ).strip()
        or strategy_id
    )
    info = fam_cat_map.get(eff_fid)
    if not info:
        return None
    return f"../categories/{category_page_filename(info[0])}"


def _backfill_backtest_reports(
    settings: Settings,
    *,
    overwrite: bool = False,
    now: datetime | None = None,
    skip_backtest_ids: Iterable[str] = (),
    strategy_registry: StrategyRegistry | None = None,
    all_bts: Sequence[Mapping[str, Any]] | None = None,
    meta_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    """为 <private>/data/backtests/bt_*.json 批量零重算补导离线脱敏 HTML 报告（overwrite=True 原位重导）。"""
    rep_dir = default_backtest_reports_dir(settings)
    existing_map = scan_backtest_report_files(rep_dir)
    eff_bts = list(all_bts) if all_bts is not None else list_backtest_results(settings)
    eff_meta = dict(meta_map) if meta_map is not None else _collect_strategy_meta_map(settings, strategy_registry=strategy_registry)
    fam_cat_map = resolve_backtest_family_categories(
        settings,
        backtests=eff_bts,
        strategy_meta=eff_meta,
    )
    skip_set = {str(x).strip() for x in skip_backtest_ids if str(x).strip()}
    backfilled: list[str] = []

    for item in eff_bts:
        bid = str(item.get("backtest_id") or "").strip()
        if not bid or bid in skip_set:
            continue
        matched_existing = existing_map.get(bid)
        if matched_existing is not None and not overwrite:
            continue
        try:
            payload = _load_backtest_payload_raw(settings, bid)
        except EntryError:
            continue
        sid = str(payload.get("strategy_id") or item.get("strategy_id") or "").strip()
        smeta = eff_meta.get(sid)
        stress_2x = _match_backtest_2x_stress(bid, eff_bts)
        cat_href = _resolve_unified_category_href_for_record(
            settings,
            backtest_id=bid,
            strategy_id=sid,
            payload=payload,
            strategy_meta=smeta,
            fam_cat_map=fam_cat_map,
        )
        dest = (rep_dir / matched_existing) if (overwrite and matched_existing is not None) else None
        exported = export_backtest_report(
            settings,
            payload,
            strategy_meta=smeta,
            stress_2x_summary=stress_2x,
            category_page_href=cat_href,
            output_path=dest,
            overwrite=overwrite,
            now=now,
        )
        existing_map[bid] = exported.html_filename
        backfilled.append(bid)
    return backfilled


def execute_backtest_report(
    settings: Settings,
    *,
    backtest_id: str | None = None,
    strategy_id: str | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    backfill_missing: bool = False,
    rebuild_hub: bool = True,
    strategy_registry: StrategyRegistry | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """只读加载历史回测 bt_*.json 导出离线脱敏 HTML 报告并刷新历史回测中心；无目标 ID 时一键刷新中心并支持零重算批量补导。"""
    bid = backtest_id.strip() if isinstance(backtest_id, str) and backtest_id.strip() else None
    sid = strategy_id.strip() if isinstance(strategy_id, str) and strategy_id.strip() else None
    if bid is not None and sid is not None:
        raise EntryError("backtest_id 与 strategy_id 不能同时指定，请二选一")

    now_dt = _ensure_shanghai_now(now)

    if bid is None and sid is None:
        backfilled_ids: list[str] = []
        if backfill_missing:
            backfilled_ids = _backfill_backtest_reports(
                settings,
                overwrite=overwrite,
                now=now_dt,
                strategy_registry=strategy_registry,
            )
        if output_path is not None:
            hub: ExportedBacktestHub = export_backtest_hub(
                settings,
                output_path=output_path,
                now=now_dt,
            )
            portal_rel: str | None = None
        else:
            hub = _refresh_backtest_portal(settings, now=now_dt, strategy_registry=strategy_registry)
            portal_rel = DEFAULT_PORTAL_FILENAME

        lines = [
            f"【历史回测中心已刷新】汇总 {hub.total_records} 条完整策略回测与多因子研究方案"
            f"（策略回测 {hub.backtest_records_count} / 多因子方案 {hub.multifactor_records_count}），"
            f"已关联脱敏复盘报告 {hub.with_report_count} 份；"
            f"同步生成大分类总览页 {hub.category_pages_count} 份、策略家族专页 {hub.family_pages_count} 份。",
        ]
        if backfilled_ids:
            act_lbl = "已原位重导/补导策略回测报告" if overwrite else "已零重算补导策略回测报告"
            lines.append(f"- {act_lbl}：{len(backfilled_ids)} 份")
        hub_rel_display = _workspace_rel(
            settings, hub.html_path, f"data/backtests/{hub.html_filename}"
        )
        lines.append(f"- 历史回测中心：{hub_rel_display}")
        if portal_rel:
            lines.append(f"- 全站根入口：{portal_rel}")
        return {
            "mode": "hub_only",
            "hub_html_filename": hub.html_filename,
            "hub_html_path": str(hub.html_path),
            "hub_rel_path": hub_rel_display,
            "portal_rel_path": portal_rel,
            "total_records": hub.total_records,
            "backtest_records_count": hub.backtest_records_count,
            "multifactor_records_count": hub.multifactor_records_count,
            "with_report_count": hub.with_report_count,
            "categories": list(hub.categories),
            "family_pages_count": hub.family_pages_count,
            "category_pages_count": hub.category_pages_count,
            "family_page_rel_paths": list(hub.family_page_rel_paths),
            "category_page_rel_paths": list(hub.category_page_rel_paths),
            "backfilled_count": len(backfilled_ids),
            "backfilled_backtest_ids": backfilled_ids,
            "chat_summary": "\n".join(lines),
        }

    all_bts = list_backtest_results(settings)
    target_bid = bid
    if target_bid is None:
        assert sid is not None
        matched = [b for b in all_bts if str(b.get("strategy_id") or "") == sid]
        if not matched:
            raise EntryError(f"未找到策略 {sid!r} 的已落盘历史回测归档，请先运行 backtest --save")
        matched.sort(key=lambda b: (str(b.get("generated_at") or ""), str(b.get("backtest_id") or "")), reverse=True)
        target_bid = str(matched[0]["backtest_id"])

    payload = _load_backtest_payload_raw(settings, target_bid)
    eff_sid = str(payload.get("strategy_id") or sid or "").strip()
    meta_map = _collect_strategy_meta_map(settings, strategy_registry=strategy_registry)
    stress_2x = _match_backtest_2x_stress(target_bid, all_bts)
    fam_cat_map = resolve_backtest_family_categories(
        settings,
        backtests=all_bts,
        strategy_meta=meta_map,
    )
    cat_href = _resolve_unified_category_href_for_record(
        settings,
        backtest_id=target_bid,
        strategy_id=eff_sid,
        payload=payload,
        strategy_meta=meta_map.get(eff_sid),
        fam_cat_map=fam_cat_map,
    )
    exported = export_backtest_report(
        settings,
        payload,
        strategy_meta=meta_map.get(eff_sid),
        stress_2x_summary=stress_2x,
        category_page_href=cat_href,
        output_path=output_path,
        overwrite=overwrite,
        now=now_dt,
    )

    backfilled_ids = []
    if backfill_missing:
        backfilled_ids = _backfill_backtest_reports(
            settings,
            overwrite=overwrite,
            now=now_dt,
            skip_backtest_ids=(target_bid,),
            strategy_registry=strategy_registry,
            all_bts=all_bts,
            meta_map=meta_map,
        )

    hub_rel: str | None = None
    portal_rel = None
    is_default_rep_dir = exported.html_path.parent.resolve() == default_backtest_reports_dir(settings).resolve()
    if rebuild_hub and is_default_rep_dir:
        hub_after = _refresh_backtest_portal(settings, now=now_dt, strategy_registry=strategy_registry)
        hub_rel = _workspace_rel(
            settings, hub_after.html_path, f"data/backtests/{hub_after.html_filename}"
        )
        portal_rel = DEFAULT_PORTAL_FILENAME

    out: dict[str, Any] = {
        "backtest_id": exported.backtest_id,
        "strategy_id": exported.strategy_id,
        "category_code": exported.category_code,
        "html_filename": exported.html_filename,
        "html_path": str(exported.html_path),
        "report_rel_path": _workspace_rel(
            settings, exported.html_path, f"data/backtests/reports/{exported.html_filename}"
        ),
        "hub_rel_path": hub_rel,
        "portal_rel_path": portal_rel,
        "chat_summary": exported.chat_summary,
    }
    if backfill_missing:
        out["backfilled_count"] = len(backfilled_ids)
        out["backfilled_backtest_ids"] = backfilled_ids
    return out


def execute_refresh_portal(
    settings: Settings,
    *,
    backfill_backtests: bool = True,
    overwrite_backtests: bool = False,
    refresh_research_indexes: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """零重算一键重建全站双主入口报告体系（补导 bt_*.json、刷新大分类与家族专页、研究子索引、全部单策略累计模拟报告、两大主入口与根门户）。"""
    now_dt = _ensure_shanghai_now(now)
    hub_inputs = _collect_backtest_hub_inputs(settings)
    backtests = hub_inputs["backtests"]
    mf_studies = hub_inputs["multifactor_studies"]
    strategy_meta = hub_inputs["strategy_meta"]
    factor_index_stats = hub_inputs["factor_index_stats"]

    # 1) 先刷新一次现役单策略累计模拟报告（全量），使后续补导的策略回测报告即可自动探测到模拟盘链接
    account_reports = export_all_account_reports(
        settings,
        now=now_dt,
        strategy_meta_map=strategy_meta,
        backtests=backtests,
        multifactor_studies=mf_studies,
    )

    # 2) 按需零重算补导/重导历史 bt_*.json 离线报告
    backfilled_bt_ids: list[str] = []
    if backfill_backtests:
        backfilled_bt_ids = _backfill_backtest_reports(
            settings,
            overwrite=overwrite_backtests,
            now=now_dt,
            all_bts=backtests,
            meta_map=strategy_meta,
        )
        if backfilled_bt_ids and account_reports:
            # 补导完成后回刷一次单策略累计模拟报告，确保双向直达最新历史回测
            account_reports = export_all_account_reports(
                settings,
                now=now_dt,
                strategy_meta_map=strategy_meta,
                backtests=backtests,
                multifactor_studies=mf_studies,
            )

    # 3) 按需刷新多因子分类下挂的单因子体检与多因子研究子索引（保留既有路径并补齐共享顶栏）
    factor_idx: ExportedFactorIndex | None = None
    multifactor_idx: ExportedMultiFactorIndex | None = None
    if refresh_research_indexes:
        factor_idx = export_factor_index(settings, now=now_dt)
        multifactor_idx = export_multifactor_index(settings, now=now_dt)

    # 4) 刷新主入口二（模拟盘中心）、主入口一（历史回测中心 + 全部大分类总览页 + 全部策略家族专页）与根入口 <private>/index.html
    dashboard: ExportedDashboard = export_dashboard(
        settings,
        now=now_dt,
        sync_account_reports=False,
        strategy_meta=strategy_meta,
        backtests=backtests,
        multifactor_studies=mf_studies,
    )
    backtest_hub: ExportedBacktestHub = export_backtest_hub(
        settings,
        backtests=backtests,
        multifactor_studies=mf_studies,
        strategy_meta=strategy_meta,
        factor_index_stats=factor_index_stats,
        now=now_dt,
    )
    root_portal: ExportedRootPortal = export_root_portal(
        settings,
        backtests=backtests,
        multifactor_studies=mf_studies,
        strategy_meta=strategy_meta,
        factor_index_stats=factor_index_stats,
        dashboard_data=dashboard.dashboard_data,
        now=now_dt,
    )

    bt_hub_rel = _workspace_rel(
        settings, backtest_hub.html_path, f"data/backtests/{backtest_hub.html_filename}"
    )
    dash_rel = _workspace_rel(
        settings, dashboard.html_path, f"reports/{dashboard.html_filename}"
    )
    acc_rels = [
        _workspace_rel(settings, a.html_path, f"reports/accounts/{a.html_filename}") or f"reports/accounts/{a.html_filename}"
        for a in account_reports
    ]
    sf_idx_rel = (
        _workspace_rel(settings, factor_idx.html_path, f"data/research/reports/{factor_idx.html_filename}")
        if factor_idx is not None
        else None
    )
    mf_idx_rel = (
        _workspace_rel(
            settings,
            multifactor_idx.html_path,
            f"data/research/multifactor_reports/{multifactor_idx.html_filename}",
        )
        if multifactor_idx is not None
        else None
    )

    lines = [
        f"【全站双主入口统一门户已刷新】根入口 {root_portal.html_filename}",
        f"- 主入口一 · 历史回测中心：{bt_hub_rel}（共 {backtest_hub.total_records} 条记录：策略回测 {backtest_hub.backtest_records_count} / 多因子方案 {backtest_hub.multifactor_records_count}，已关联报告 {backtest_hub.with_report_count} 份，大分类总览页 {backtest_hub.category_pages_count} 份，策略家族专页 {backtest_hub.family_pages_count} 份）",
        f"- 主入口二 · 模拟盘中心：{dash_rel}（独立模拟账户 {dashboard.accounts_count} 个，已刷新单策略累计模拟报告 {len(account_reports)} 份，持仓 {dashboard.active_positions_count} 笔）",
    ]
    if backfilled_bt_ids:
        act_lbl = "已原位重导/补导历史回测报告" if overwrite_backtests else "已零重算补导历史回测报告"
        lines.append(f"- {act_lbl}：{len(backfilled_bt_ids)} 份")
    if factor_idx is not None and multifactor_idx is not None:
        lines.append(
            f"- 多因子附属子索引已同步：{sf_idx_rel}（{factor_idx.total_factors} 因子）｜"
            f"{mf_idx_rel}（{multifactor_idx.total_schemes} 方案）"
        )

    return {
        "generated_at": now_dt.isoformat(),
        "portal_rel_path": DEFAULT_PORTAL_FILENAME,
        "portal_html_path": str(root_portal.html_path),
        "backtest_hub_rel_path": bt_hub_rel,
        "backtest_hub_html_path": str(backtest_hub.html_path),
        "dashboard_rel_path": dash_rel,
        "dashboard_html_path": str(dashboard.html_path),
        "backtest_total_records": backtest_hub.total_records,
        "backtest_records_count": backtest_hub.backtest_records_count,
        "multifactor_records_count": backtest_hub.multifactor_records_count,
        "backtest_with_report_count": backtest_hub.with_report_count,
        "categories": list(backtest_hub.categories),
        "family_pages_count": backtest_hub.family_pages_count,
        "category_pages_count": backtest_hub.category_pages_count,
        "family_page_rel_paths": list(backtest_hub.family_page_rel_paths),
        "category_page_rel_paths": list(backtest_hub.category_page_rel_paths),
        "backfilled_backtests_count": len(backfilled_bt_ids),
        "backfilled_backtest_ids": backfilled_bt_ids,
        "paper_accounts_count": dashboard.accounts_count,
        "paper_active_accounts_count": root_portal.paper_active_accounts_count,
        "account_reports_count": len(account_reports),
        "account_report_rel_paths": acc_rels,
        "factor_index_rel_path": sf_idx_rel,
        "multifactor_index_rel_path": mf_idx_rel,
        "chat_summary": "\n".join(lines),
    }


def execute_backtest_job_start(
    settings: Settings,
    *,
    mode: str,
    start_date: str | date,
    end_date: str | date,
    strategy_id: str | None = None,
    backend: str = "auto",
    execution_price_mode: str | None = None,
    rebalance_every_n_days: int | None = None,
    params: dict[str, Any] | None = None,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    build_rust: bool = False,
    save: bool = False,
) -> dict[str, Any]:
    """启动非阻塞后台历史回测子进程任务并立即返回 job_id 与状态。"""
    return start_backtest_job(
        settings,
        mode=mode,
        start_date=start_date,
        end_date=end_date,
        strategy_id=strategy_id,
        backend=backend,
        execution_price_mode=execution_price_mode,
        rebalance_every_n_days=rebalance_every_n_days,
        params=params,
        carry_pending_sells=carry_pending_sells,
        financial_restatement_cooldown_days=financial_restatement_cooldown_days,
        max_daily_amount_participation_pct=max_daily_amount_participation_pct,
        build_rust=build_rust,
        save=save,
    )


def execute_backtest_job_get(settings: Settings, job_id: str) -> dict[str, Any]:
    """查询单个后台回测任务的实时进度、状态与完成结果摘要（完成且 save=True 时自动确保回测中心与根入口同步）。"""
    job = get_backtest_job(settings, job_id)
    bid = str(job.get("backtest_id") or "").strip()
    if job.get("status") == "completed" and job.get("save") and bid:
        hub_file = default_backtests_dir(settings) / DEFAULT_BACKTEST_HUB_FILENAME
        needs_sync = not hub_file.is_file()
        if not needs_sync:
            try:
                needs_sync = bid not in hub_file.read_text(encoding="utf-8")
            except OSError:
                needs_sync = True
        if needs_sync:
            try:
                _refresh_backtest_portal(settings)
            except Exception:  # noqa: BLE001
                pass
    return job


def execute_backtest_job_list(
    settings: Settings,
    *,
    limit: int = 20,
    status: str | None = None,
) -> dict[str, Any]:
    """列举后台异步回测任务清单。"""
    cap = max(1, min(int(limit), 100))
    items = list_backtest_jobs(settings, limit=cap, status=status)
    return {
        "jobs": items,
        "count": len(items),
        "rust_kernel_ready": is_rust_available(),
    }


def execute_backtest_job_cancel(settings: Settings, job_id: str) -> dict[str, Any]:
    """取消指定运行中的后台回测任务。"""
    return cancel_backtest_job(settings, job_id)


def execute_news_collect(
    settings: Settings,
    *,
    sources: Iterable[str] = ("cninfo", "fuyao_flash", "fuyao_topic"),
    symbol: str | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """增量采集多源新闻/公告、规则情绪打分与可选本地 SQLite 归档。"""
    return collect_news(
        settings,
        sources=tuple(sources),
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        persist=persist,
    )


def execute_news_brief(
    settings: Settings,
    *,
    symbol: str | None = None,
    as_of_date: str | date | None = None,
    sentiment: str | None = None,
    keyword: str | None = None,
    limit: int = 30,
) -> dict[str, Any]:
    """从本地 SQLite 新闻归档查询（支持 PIT 过滤）并生成脱敏中文情绪简报。"""
    return get_news_brief(
        settings,
        symbol=symbol,
        as_of_date=as_of_date,
        sentiment=sentiment,
        keyword=keyword,
        limit=limit,
        sanitize=True,
    )


def execute_channels_doctor(settings: Settings) -> dict[str, Any]:
    """体检 Telegram / 企业微信 / Apprise 消息通道配置与凭据就绪状态。"""
    from entry.channels.contracts import channels_doctor

    return channels_doctor(settings)


def execute_notify(
    settings: Settings,
    channel: str,
    *,
    text: str | None = None,
    run_id: str | None = None,
    title: str = "",
    trading_day: str | date | None = None,
    stage: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """通过指定消息通道执行强制脱敏与 SQLite 防重推送。"""
    from entry.channels.apprise_sender import send_apprise_notification
    from entry.channels.telegram import send_telegram_message
    from entry.channels.wecom import send_wecom_app_message, send_wecom_webhook

    ch = str(channel).strip().lower()
    if ch not in ("telegram", "wecom_webhook", "wecom_app", "apprise"):
        raise EntryError(f"不支持的通知通道: {channel!r}（可选 telegram / wecom_webhook / wecom_app / apprise）")

    body = text
    eff_day = trading_day
    eff_stage = stage
    if run_id is not None:
        if body is not None:
            raise EntryError("text 与 run_id 不能同时指定")
        bundle = build_report_bundle(settings, run_id, include_account=True, include_account_amounts=False, now=now)
        body = render_chat_summary(
            bundle,
            hide_technical_ids=settings.report_display_config().hide_technical_ids,
        )
        if eff_day is None:
            eff_day = bundle.run.as_of_date
        if eff_stage is None:
            eff_stage = f"notify_{bundle.run.stage}"
    if not body or not body.strip():
        raise EntryError("发送通知必须提供非空 text 或有效 run_id")

    if ch == "telegram":
        res = send_telegram_message(
            settings, body, trading_day=eff_day, stage=eff_stage, dry_run=dry_run, force=force, now=now
        )
    elif ch == "wecom_webhook":
        res = send_wecom_webhook(
            settings, body, trading_day=eff_day, stage=eff_stage, dry_run=dry_run, force=force, now=now
        )
    elif ch == "wecom_app":
        res = send_wecom_app_message(
            settings, body, trading_day=eff_day, stage=eff_stage, dry_run=dry_run, force=force, now=now
        )
    else:
        res = send_apprise_notification(
            settings, body, title=title, trading_day=eff_day, stage=eff_stage, dry_run=dry_run, force=force, now=now
        )
    return res.to_dict()


def execute_telegram_poll(
    settings: Settings,
    *,
    offset: int | None = None,
    timeout: int = 15,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """执行单次 Telegram 长轮询双向对话命令路由。"""
    from entry.channels.bridge import poll_and_dispatch_telegram

    return poll_and_dispatch_telegram(
        settings,
        offset=offset,
        timeout=timeout,
        strategy_registry=strategy_registry,
        fetcher=fetcher,
        now=now,
    )


def execute_research_mine(
    settings: Settings,
    *,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    forward_horizon: int = 5,
    max_trials: int = 12,
    backend: str = "auto",
    save: bool = True,
    export_drafts: bool = True,
) -> dict[str, Any]:
    """运行隔离式自动因子挖掘、严格时序 OOS 验证与可审阅草稿导出（绝不改写现役因子/策略）。"""
    s_iso = parse_iso_date(start_date, "start_date").isoformat() if start_date is not None else None
    e_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None
    res = mine_factors(
        settings,
        start_date=s_iso,
        end_date=e_iso,
        forward_horizon=forward_horizon,
        max_trials=max_trials,
        backend=backend,
        save=save,
        export_drafts=export_drafts,
    )
    payload = res.to_dict()
    return {
        "run_id": payload["run_id"],
        "elapsed_sec": payload["elapsed_sec"],
        "split": payload["split"],
        "total_trials": payload["total_trials"],
        "passed_count": payload["passed_count"],
        "rejected_count": payload["rejected_count"],
        "error_count": payload["error_count"],
        "passed_factor_ids": payload["passed_factor_ids"],
        "draft_files": payload["draft_files"],
        "coverage_warnings": payload["coverage_warnings"],
        "experiments": [
            {
                "experiment_id": e["experiment_id"],
                "factor_id": e["factor_id"],
                "status": e["status"],
                "passed": e["passed"],
                "summary": e["summary"],
                "rejection_reasons": e["rejection_reasons"],
            }
            for e in payload["experiments"]
        ],
    }


def execute_research_experiments(
    settings: Settings,
    *,
    limit: int = 20,
    factor_id: str | None = None,
    verdict: str | None = None,
    include_jobs: bool = False,
    kind: str = "all",
    scheme_id: str | None = None,
    stage: str | None = None,
) -> dict[str, Any]:
    """只读列举自动因子挖掘实验、单因子七步研究、多因子合成研究档案、挖掘轮次、赛马报告与可选后台研究任务。"""
    if kind not in ("all", "single", "multifactor"):
        raise EntryError(f"kind 必须为 'all' / 'single' / 'multifactor': {kind!r}")
    cap = max(1, min(int(limit), 100))

    out: dict[str, Any] = {"kind": kind}
    if kind in ("all", "single"):
        exps = list_experiments(settings, factor_id=factor_id)
        studies = list_factor_studies(settings, factor_id=factor_id, verdict=verdict, limit=cap)
        all_studies_count = len(list_factor_studies(settings, factor_id=factor_id, verdict=verdict, limit=None))
        runs = list_mining_runs(settings)
        arenas = list_arena_reports(settings)
        out.update(
            {
                "experiments": exps[:cap],
                "experiments_count": len(exps),
                "factor_studies": studies[:cap],
                "factor_studies_count": all_studies_count,
                "mining_runs": runs[:cap],
                "arena_reports": arenas[:cap],
            }
        )
    else:
        out.update(
            {
                "experiments": [],
                "experiments_count": 0,
                "factor_studies": [],
                "factor_studies_count": 0,
                "mining_runs": [],
                "arena_reports": [],
            }
        )

    if kind in ("all", "multifactor"):
        mf_all = list_multifactor_studies(
            settings,
            scheme_id=scheme_id,
            stage=stage,
            verdict=verdict,
            limit=None,
        )
        if factor_id is not None:
            mf_all = [
                m
                for m in mf_all
                if any(str(c.get("factor_id") or "") == factor_id for c in (m.get("components") or ()))
            ]
        out["multifactor_studies"] = mf_all[:cap]
        out["multifactor_studies_count"] = len(mf_all)
    else:
        out["multifactor_studies"] = []
        out["multifactor_studies_count"] = 0

    if include_jobs:
        if kind in ("all", "single"):
            out["factor_study_jobs"] = list_factor_study_jobs(settings, limit=cap)
        if kind in ("all", "multifactor"):
            out["multifactor_study_jobs"] = list_multifactor_study_jobs(settings, limit=cap)
    return out


def execute_research_arena_forward(
    settings: Settings,
    *,
    strategy_ids: Iterable[str] | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    save: bool = False,
) -> dict[str, Any]:
    """只读对比多个前向模拟账户（含纯代码与 AI 独立账户），强制两本账分栏与绝对资金脱敏。"""
    sids = tuple(str(s).strip() for s in strategy_ids if str(s).strip()) if strategy_ids is not None else None
    return compare_forward_accounts(
        settings,
        strategy_ids=sids or None,
        start_date=start_date,
        end_date=end_date,
        save=save,
    )


def execute_research_factor_study_job_start(
    settings: Settings,
    factor_id: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """启动独立后台子进程运行单因子七步研究（可选完成后自动导出复盘报告），立即返回 job_id。"""
    return start_factor_study_job(settings, factor_id, **kwargs)


def execute_research_factor_study_job_get(settings: Settings, job_id: str) -> dict[str, Any]:
    """查询单个后台单因子研究任务状态与结果。"""
    return get_factor_study_job(settings, job_id)


def execute_research_factor_study_job_list(
    settings: Settings,
    *,
    limit: int = 20,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """列举后台单因子研究任务清单。"""
    return list_factor_study_jobs(settings, limit=limit, status=status)


def execute_research_factor_study_job_cancel(settings: Settings, job_id: str) -> dict[str, Any]:
    """取消运行中的后台单因子研究任务。"""
    return cancel_factor_study_job(settings, job_id)


def _backfill_missing_factor_reports(
    settings: Settings,
    *,
    overwrite: bool = False,
    now: datetime | None = None,
    skip_study_ids: Iterable[str] = (),
) -> list[str]:
    """为研究库中历史单因子研究批量零重算补导离线报告（overwrite=True 时原地重导存量报告）。"""
    rep_dir = research_reports_dir(settings)
    existing_map = scan_factor_report_files(rep_dir)
    all_html_names = (
        [p.name for p in rep_dir.iterdir() if p.is_file() and p.suffix.lower() == ".html" and not p.name.startswith(".")]
        if rep_dir.is_dir()
        else []
    )
    skip_set = {str(x).strip() for x in skip_study_ids if str(x).strip()}
    backfilled: list[str] = []
    for item in list_factor_studies(settings, limit=None):
        st_id = str(item.get("study_id") or "").strip()
        if not st_id or st_id in skip_set:
            continue
        matched_existing = existing_map.get(st_id)
        if matched_existing is None:
            for fn in sorted(all_html_names, reverse=True):
                if fn.startswith(f"{st_id}_"):
                    matched_existing = fn
                    break
        if matched_existing is not None and not overwrite:
            continue
        st_payload = load_factor_study(settings, st_id)
        if overwrite and matched_existing is not None:
            st_dest = assert_isolated_research_path(settings, rep_dir / matched_existing)
        else:
            st_dest = allocate_research_report_path(settings, st_id, overwrite=overwrite)
        exported = export_factor_report(
            settings,
            st_payload,
            source_kind="study",
            output_path=st_dest,
            overwrite=overwrite,
            now=now,
            refresh_index=False,
        )
        existing_map[st_id] = exported.html_filename
        if exported.html_filename not in all_html_names:
            all_html_names.append(exported.html_filename)
        backfilled.append(st_id)
    return backfilled


def execute_research_factor_report(
    settings: Settings,
    *,
    study_id: str | None = None,
    experiment_id: str | None = None,
    factor_id: str | None = None,
    compare_study_ids: Sequence[str] | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    rebuild_index: bool = False,
    backfill_missing: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """只读加载已落盘的单因子研究或挖掘档案，导出离线脱敏单文件 HTML 复盘报告并自动刷新总索引；无参数时一键重刷总索引页。"""
    sid = study_id.strip() if isinstance(study_id, str) and study_id.strip() else None
    eid = experiment_id.strip() if isinstance(experiment_id, str) and experiment_id.strip() else None
    fid = factor_id.strip() if isinstance(factor_id, str) and factor_id.strip() else None

    if sum(1 for x in (sid, eid) if x is not None) > 1:
        raise EntryError("study_id 与 experiment_id 不能同时指定，请二选一")

    # 无目标 ID 时：一键重刷总索引页（可选先为缺失 HTML 的历史 study_id 批量补导或 overwrite=True 批量重导）
    if sid is None and eid is None and fid is None:
        if compare_study_ids:
            raise EntryError("指定 compare_study_ids 时必须提供 study_id、experiment_id 或 factor_id 之一")
        resolved_out = (
            assert_isolated_research_path(settings, output_path)
            if output_path is not None
            else None
        )
        backfilled_ids: list[str] = []
        if backfill_missing:
            backfilled_ids = _backfill_missing_factor_reports(
                settings,
                overwrite=overwrite,
                now=now,
            )
        idx: ExportedFactorIndex = export_factor_index(
            settings,
            output_path=resolved_out,
            now=now,
        )
        if idx.html_path.parent.resolve() == research_reports_dir(settings).resolve():
            _refresh_backtest_portal(settings, now=now)
        vc = idx.verdict_counts
        summary_lines = [
            f"【单因子研究总索引已刷新】共 {idx.total_factors} 个因子（私有 {idx.private_count} / 公开 {idx.public_count}"
            + (f" / 已归档 {idx.archived_count}" if idx.archived_count else "")
            + f"），已完成回测 {idx.tested_count} 个，已关联报告 {idx.with_report_count} 份。",
            f"- 评级分布：合格留存 {vc.get('pass', 0)} | 观察待定 {vc.get('watch', 0)} | 仅作排雷 {vc.get('filter_only', 0)} | 淘汰 {vc.get('reject', 0)} | 未测试 {vc.get('untested', 0)}"
            + (f" | 历史未定级 {vc.get('unrated', 0)}" if vc.get("unrated", 0) else ""),
        ]
        if backfilled_ids:
            action_lbl = "已重导/补导单因子报告" if overwrite else "已补导缺失单因子报告"
            summary_lines.append(f"- {action_lbl}：{len(backfilled_ids)} 份")
        idx_rel_display = _workspace_rel(
            settings, idx.html_path, f"data/research/reports/{idx.html_filename}"
        )
        summary_lines.append(f"- 离线总索引页：{idx_rel_display}")
        return {
            "mode": "index_only",
            "index_html_filename": idx.html_filename,
            "index_html_path": str(idx.html_path),
            "index_rel_path": idx_rel_display,
            "total_factors": idx.total_factors,
            "public_count": idx.public_count,
            "private_count": idx.private_count,
            "archived_count": idx.archived_count,
            "tested_count": idx.tested_count,
            "untested_count": idx.untested_count,
            "with_report_count": idx.with_report_count,
            "total_studies_count": idx.total_studies_count,
            "verdict_counts": dict(idx.verdict_counts),
            "backfilled_count": len(backfilled_ids),
            "backfilled_study_ids": backfilled_ids,
            "chat_summary": "\n".join(summary_lines),
        }

    source_kind: str
    payload: dict[str, Any]
    report_id: str
    if sid is not None:
        source_kind = "study"
        payload = load_factor_study(settings, sid)
        report_id = sid
    elif eid is not None:
        source_kind = "experiment"
        payload = load_experiment(settings, eid).to_dict()
        report_id = eid
    else:
        assert fid is not None
        studies = list_factor_studies(settings, factor_id=fid, limit=1)
        if studies:
            target_sid = str(studies[0]["study_id"])
            source_kind = "study"
            payload = load_factor_study(settings, target_sid)
            report_id = target_sid
        else:
            exps = list_experiments(settings, factor_id=fid)
            if not exps:
                raise EntryError(f"未找到因子 {fid!r} 的已落盘研究或挖掘记录，请先运行 factor-study --save 或 research mine")
            target_eid = str(exps[0]["experiment_id"])
            source_kind = "experiment"
            payload = load_experiment(settings, target_eid).to_dict()
            report_id = target_eid

    compare_payloads: list[dict[str, Any]] = []
    if compare_study_ids:
        for cid in compare_study_ids:
            cleaned_cid = str(cid).strip()
            if not cleaned_cid or cleaned_cid == report_id:
                continue
            compare_payloads.append(load_factor_study(settings, cleaned_cid))

    dest = allocate_research_report_path(
        settings,
        report_id,
        output_path=output_path,
        overwrite=overwrite,
    )
    exported: ExportedFactorReport = export_factor_report(
        settings,
        payload,
        source_kind=source_kind,
        compare_payloads=compare_payloads,
        output_path=dest,
        overwrite=overwrite,
        now=now,
        refresh_index=not backfill_missing,
    )
    backfilled_ids = []
    index_path = exported.index_html_path
    index_filename = exported.index_html_filename
    if backfill_missing:
        backfilled_ids = _backfill_missing_factor_reports(
            settings,
            overwrite=overwrite,
            now=now,
            skip_study_ids=(report_id,),
        )
        idx_after = export_factor_index(settings, now=now)
        index_path = idx_after.html_path
        index_filename = idx_after.html_filename
    elif rebuild_index and index_path is None:
        idx_after = export_factor_index(settings, now=now)
        index_path = idx_after.html_path
        index_filename = idx_after.html_filename

    if index_path is not None and index_path.parent.resolve() == research_reports_dir(settings).resolve():
        _refresh_backtest_portal(settings, now=now)

    out: dict[str, Any] = {
        "report_id": exported.report_id,
        "source_kind": exported.source_kind,
        "factor_id": exported.factor_id,
        "verdict": exported.verdict,
        "verdict_label": exported.verdict_label,
        "verdict_summary": exported.view.verdict_summary,
        "html_filename": exported.html_filename,
        "html_path": str(exported.html_path),
        "report_rel_path": _workspace_rel(
            settings, exported.html_path, f"data/research/reports/{exported.html_filename}"
        ),
        "index_html_filename": index_filename,
        "index_html_path": str(index_path) if index_path is not None else None,
        "index_rel_path": (
            _workspace_rel(settings, index_path, f"data/research/reports/{index_filename}")
            if index_filename
            else None
        ),
        "compare_count": len(compare_payloads),
        "chat_summary": exported.chat_summary,
    }
    if backfill_missing:
        out["backfilled_count"] = len(backfilled_ids)
        out["backfilled_study_ids"] = backfilled_ids
    return out


def execute_research_factor_study(
    settings: Settings,
    factor_id: str,
    *,
    start_date: str | date = "2015-01-01",
    end_date: str | date | None = None,
    train_end: str | date = "2020-12-31",
    valid_end: str | date = "2023-12-31",
    top_n: int = 50,
    buffer_size: int = 150,
    max_per_industry: int = 0,
    rebalance_every_n_days: int = 1,
    attach_datasets: str | Sequence[str] | None = None,
    preprocess: bool = True,
    run_backtest: bool = True,
    direction_override: int | None = None,
    backend: str = "auto",
    anchor_factors: Sequence[str] | None = None,
    compare_top_n: int | None = None,
    compare_buffer_size: int | None = None,
    orth_against_anchors: bool = False,
    run_random_baseline: bool = False,
    random_baseline_trials: int = 20,
    save: bool = False,
    export_report: bool = False,
    compare_study_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """执行标准初池单因子七步检验与 Top-N / Buffer-M 扣费回测，可选自动落盘并导出复盘 HTML 报告。"""
    s_iso = parse_iso_date(start_date, "start_date").isoformat()
    e_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None
    tr_e_iso = parse_iso_date(train_end, "train_end").isoformat()
    va_e_iso = parse_iso_date(valid_end, "valid_end").isoformat()
    bt_spec = BufferedBacktestSpec(
        top_n=int(top_n),
        buffer_size=int(buffer_size),
        max_per_industry=int(max_per_industry),
        rebalance_every_n_days=int(rebalance_every_n_days),
        backend=backend,
    )
    compare_specs: list[BufferedBacktestSpec] = []
    if compare_top_n is not None:
        c_top = int(compare_top_n)
        c_buf = int(compare_buffer_size) if compare_buffer_size is not None else max(c_top * 3, c_top + 20)
        compare_specs.append(
            BufferedBacktestSpec(
                top_n=c_top,
                buffer_size=c_buf,
                max_per_industry=int(max_per_industry),
                rebalance_every_n_days=int(rebalance_every_n_days),
                backend=backend,
            )
        )
    eff_anchors = (
        tuple(str(a).strip() for a in anchor_factors if str(a).strip())
        if anchor_factors is not None
        else DEFAULT_ANCHOR_FACTORS
    )
    eff_save = bool(save or export_report)
    res = run_single_factor_study(
        settings,
        factor_id,
        start_date=s_iso,
        end_date=e_iso,
        train_end=tr_e_iso,
        valid_end=va_e_iso,
        preprocess=preprocess,
        universe_spec=UniverseSpec(),
        preprocess_spec=PreprocessSpec(),
        backtest_spec=bt_spec,
        attach_datasets=attach_datasets,
        run_backtest=run_backtest,
        direction_override=direction_override,
        anchor_factors=eff_anchors,
        compare_backtest_specs=compare_specs,
        orth_against_anchors=orth_against_anchors,
        run_random_baseline=run_random_baseline,
        random_baseline_trials=int(random_baseline_trials),
        save=eff_save,
    )
    payload = res.to_dict()
    payload["summary_text"] = res.format_summary()
    if export_report:
        rep = execute_research_factor_report(
            settings,
            study_id=res.study_id,
            compare_study_ids=compare_study_ids,
        )
        payload["report"] = rep
    return payload


def execute_research_multifactor_study_job_start(
    settings: Settings,
    primary_spec: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """启动独立后台子进程运行多因子合成与消融研究（mfjob_...），立即返回 job_id。"""
    return start_multifactor_study_job(settings, primary_spec, **kwargs)


def execute_research_multifactor_study_job_get(settings: Settings, job_id: str) -> dict[str, Any]:
    """查询单个后台多因子研究任务状态与结果。"""
    return get_multifactor_study_job(settings, job_id)


def execute_research_multifactor_study_job_list(
    settings: Settings,
    *,
    limit: int = 20,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """列举后台多因子研究任务清单。"""
    return list_multifactor_study_jobs(settings, limit=limit, status=status)


def execute_research_multifactor_study_job_cancel(settings: Settings, job_id: str) -> dict[str, Any]:
    """取消运行中的后台多因子研究任务。"""
    return cancel_multifactor_study_job(settings, job_id)


def _backfill_missing_multifactor_reports(
    settings: Settings,
    *,
    overwrite: bool = False,
    now: datetime | None = None,
    skip_study_ids: Iterable[str] = (),
) -> list[str]:
    """为研究库中历史多因子研究批量零重算补导离线报告（overwrite=True 时原位重导存量报告）。"""
    rep_dir = multifactor_reports_dir(settings)
    existing_map = scan_multifactor_report_files(rep_dir)
    all_html_names = (
        [p.name for p in rep_dir.iterdir() if p.is_file() and p.suffix.lower() == ".html" and not p.name.startswith(".")]
        if rep_dir.is_dir()
        else []
    )
    skip_set = {str(x).strip() for x in skip_study_ids if str(x).strip()}
    backfilled: list[str] = []
    for item in list_multifactor_studies(settings, limit=None):
        st_id = str(item.get("study_id") or "").strip()
        if not st_id or st_id in skip_set:
            continue
        matched_existing = existing_map.get(st_id)
        if matched_existing is None:
            for fn in sorted(all_html_names, reverse=True):
                if fn.startswith(f"{st_id}_"):
                    matched_existing = fn
                    break
        if matched_existing is not None and not overwrite:
            continue
        st_payload = load_multifactor_study(settings, st_id)
        if overwrite and matched_existing is not None:
            st_dest = assert_isolated_research_path(settings, rep_dir / matched_existing)
        else:
            st_dest = allocate_multifactor_report_path(settings, st_id, overwrite=overwrite)
        exported = export_multifactor_report(
            settings,
            st_payload,
            output_path=st_dest,
            overwrite=overwrite,
            now=now,
            refresh_index=False,
        )
        existing_map[st_id] = exported.html_filename
        if exported.html_filename not in all_html_names:
            all_html_names.append(exported.html_filename)
        backfilled.append(st_id)
    return backfilled


def execute_research_multifactor_report(
    settings: Settings,
    *,
    study_id: str | None = None,
    scheme_id: str | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    rebuild_index: bool = False,
    backfill_missing: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """只读加载已落盘多因子研究档案，导出离线脱敏 HTML 报告并自动刷新总索引；无参数时一键重刷多因子总索引。"""
    sid = study_id.strip() if isinstance(study_id, str) and study_id.strip() else None
    scid = scheme_id.strip() if isinstance(scheme_id, str) and scheme_id.strip() else None

    if sid is not None and scid is not None:
        raise EntryError("study_id 与 scheme_id 不能同时指定，请二选一")

    if sid is None and scid is None:
        resolved_out = (
            assert_isolated_research_path(settings, output_path)
            if output_path is not None
            else None
        )
        backfilled_ids: list[str] = []
        if backfill_missing:
            backfilled_ids = _backfill_missing_multifactor_reports(
                settings,
                overwrite=overwrite,
                now=now,
            )
        idx: ExportedMultiFactorIndex = export_multifactor_index(
            settings,
            output_path=resolved_out,
            now=now,
        )
        if idx.html_path.parent.resolve() == multifactor_reports_dir(settings).resolve():
            _refresh_backtest_portal(settings, now=now)
        vc = idx.verdict_counts
        summary_lines = [
            f"【多因子研究总索引已刷新】共 {idx.total_schemes} 份多因子研究方案，已关联报告 {idx.with_report_count} 份，"
            f"样本内消融×调仓频率网格累计 {idx.in_sample_grid_count} 条。",
            f"- 评级分布：合格候选 {vc.get('pass', 0)} | 观察待定 {vc.get('watch', 0)} | 淘汰 {vc.get('reject', 0)}",
        ]
        if backfilled_ids:
            action_lbl = "已重导/补导多因子报告" if overwrite else "已补导缺失多因子报告"
            summary_lines.append(f"- {action_lbl}：{len(backfilled_ids)} 份")
        mf_idx_rel_display = _workspace_rel(
            settings, idx.html_path, f"data/research/multifactor_reports/{idx.html_filename}"
        )
        summary_lines.append(f"- 离线总索引页：{mf_idx_rel_display}")
        return {
            "mode": "index_only",
            "index_html_filename": idx.html_filename,
            "index_html_path": str(idx.html_path),
            "index_rel_path": mf_idx_rel_display,
            "total_schemes": idx.total_schemes,
            "with_report_count": idx.with_report_count,
            "in_sample_grid_count": idx.in_sample_grid_count,
            "verdict_counts": dict(idx.verdict_counts),
            "backfilled_count": len(backfilled_ids),
            "backfilled_study_ids": backfilled_ids,
            "chat_summary": "\n".join(summary_lines),
        }

    if sid is not None:
        payload = load_multifactor_study(settings, sid)
        report_id = sid
    else:
        assert scid is not None
        studies = list_multifactor_studies(settings, scheme_id=scid, limit=1)
        if not studies:
            raise EntryError(f"未找到方案 {scid!r} 的已落盘多因子研究档案，请先运行 multifactor-study --save")
        target_sid = str(studies[0]["study_id"])
        payload = load_multifactor_study(settings, target_sid)
        report_id = target_sid

    dest = allocate_multifactor_report_path(
        settings,
        report_id,
        output_path=output_path,
        overwrite=overwrite,
    )
    exported: ExportedMultiFactorReport = export_multifactor_report(
        settings,
        payload,
        output_path=dest,
        overwrite=overwrite,
        now=now,
        refresh_index=not backfill_missing,
    )
    backfilled_ids = []
    index_path = exported.index_html_path
    index_filename = exported.index_html_filename
    if backfill_missing:
        backfilled_ids = _backfill_missing_multifactor_reports(
            settings,
            overwrite=overwrite,
            now=now,
            skip_study_ids=(report_id,),
        )
        idx_after = export_multifactor_index(settings, now=now)
        index_path = idx_after.html_path
        index_filename = idx_after.html_filename
    elif rebuild_index and index_path is None:
        idx_after = export_multifactor_index(settings, now=now)
        index_path = idx_after.html_path
        index_filename = idx_after.html_filename

    if index_path is not None and index_path.parent.resolve() == multifactor_reports_dir(settings).resolve():
        _refresh_backtest_portal(settings, now=now)

    out: dict[str, Any] = {
        "study_id": exported.study_id,
        "scheme_id": exported.scheme_id,
        "verdict": exported.verdict,
        "verdict_label": exported.verdict_label,
        "verdict_summary": exported.view.verdict_summary,
        "html_filename": exported.html_filename,
        "html_path": str(exported.html_path),
        "report_rel_path": _workspace_rel(
            settings, exported.html_path, f"data/research/multifactor_reports/{exported.html_filename}"
        ),
        "index_html_filename": index_filename,
        "index_html_path": str(index_path) if index_path is not None else None,
        "index_rel_path": (
            _workspace_rel(settings, index_path, f"data/research/multifactor_reports/{index_filename}")
            if index_filename
            else None
        ),
        "chat_summary": exported.chat_summary,
    }
    if backfill_missing:
        out["backfilled_count"] = len(backfilled_ids)
        out["backfilled_study_ids"] = backfilled_ids
    return out


def _normalize_stress_windows(
    stress_windows: Sequence[Any] | None,
) -> tuple[tuple[str, str, str], ...]:
    if stress_windows is None:
        return DEFAULT_STRESS_WINDOWS
    out: list[tuple[str, str, str]] = []
    for item in stress_windows:
        if isinstance(item, Mapping):
            name = str(item.get("name") or "").strip()
            s_iso = parse_iso_date(item.get("start_date"), "stress_windows.start_date").isoformat()
            e_iso = parse_iso_date(item.get("end_date"), "stress_windows.end_date").isoformat()
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            name = str(item[0] or "").strip()
            s_iso = parse_iso_date(item[1], "stress_windows.start_date").isoformat()
            e_iso = parse_iso_date(item[2], "stress_windows.end_date").isoformat()
        else:
            raise EntryError(f"stress_windows 条目格式无效（需为 [name, start_date, end_date] 或对象）: {item!r}")
        if not name:
            raise EntryError("stress_windows.name 不能为空")
        if s_iso > e_iso:
            raise EntryError(f"stress_windows 起止日期倒挂: {name} ({s_iso} > {e_iso})")
        out.append((name, s_iso, e_iso))
    return tuple(out)


def execute_research_multifactor_study(
    settings: Settings,
    primary_spec: Any,
    *,
    ablation_specs: Sequence[Any] = (),
    start_date: str | date = "2015-01-01",
    end_date: str | date | None = None,
    train_end: str | date = "2020-12-31",
    valid_end: str | date = "2023-12-31",
    top_n: int = 50,
    buffer_size: int = 150,
    max_per_industry: int = 10,
    rebalance_freqs: Sequence[int] = (1, 5, 10, 20),
    execution_price_mode: str = "open",
    backend: str = "auto",
    initial_cash_yuan: float | None = None,
    compare_uncapped_industry: bool = True,
    neighbor_top_ns: Sequence[int] = (),
    stress_windows: Sequence[Any] | None = None,
    attach_datasets: str | Sequence[str] | None = None,
    run_backtest: bool = True,
    run_random_baseline: bool = False,
    random_baseline_trials: int = 20,
    save: bool = True,
    export_report: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """执行标准初池多因子合成、三级消融/调仓频率横评与样本内盲选冻结，可选自动落盘并导出离线 HTML 报告。"""
    s_iso = parse_iso_date(start_date, "start_date").isoformat()
    e_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None
    tr_e_iso = parse_iso_date(train_end, "train_end").isoformat()
    va_e_iso = parse_iso_date(valid_end, "valid_end").isoformat()
    if initial_cash_yuan is not None:
        _yuan_to_cents(initial_cash_yuan)
    eff_sw = _normalize_stress_windows(stress_windows)
    eff_save = bool(save or export_report)
    res = run_multifactor_study(
        settings,
        primary_spec,
        ablation_specs=ablation_specs,
        start_date=s_iso,
        end_date=e_iso,
        train_end=tr_e_iso,
        valid_end=va_e_iso,
        top_n=int(top_n),
        buffer_size=int(buffer_size),
        max_per_industry=int(max_per_industry),
        rebalance_freqs=tuple(int(f) for f in rebalance_freqs),
        execution_price_mode=str(execution_price_mode),
        backend=backend,
        initial_cash_yuan=initial_cash_yuan,
        compare_uncapped_industry=bool(compare_uncapped_industry),
        neighbor_top_ns=tuple(int(k) for k in (neighbor_top_ns or ())),
        stress_windows=eff_sw,
        attach_datasets=attach_datasets,
        run_backtest=bool(run_backtest),
        run_random_baseline=bool(run_random_baseline),
        random_baseline_trials=int(random_baseline_trials),
        save=eff_save,
    )
    payload = res.to_dict()
    payload["summary_text"] = res.format_summary()
    if export_report:
        rep = execute_research_multifactor_report(
            settings,
            study_id=res.study_id,
            now=now,
        )
        payload["report"] = rep
    return payload

