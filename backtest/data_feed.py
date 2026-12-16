"""离线 PIT 历史面板供给、全局后复权构建、幸存者偏差检测与严格防未来函数内存 Fetcher。

说明：严格遵守 `import backtest` 零 polars 约束，所有 `import polars as pl` 均位于函数体内惰性导入。
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import time as time_mod
from typing import Any, Callable, Iterable, Sequence

from backtest.corporate_actions import CorporateActionEvent
from backtest.symbol_continuity import (
    VERIFIED_SYMBOL_MIGRATIONS,
    SymbolMigrationRule,
    active_symbol_migrations,
    detect_financial_restatement_cooldowns,
    resolve_symbol_migrations,
)
from core.config import Settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import DataResult, Gap
from data.fields import DATASETS, parse_iso_date, units_for
from data.history import load_merged_adjustment_events

_TZ_OFFSET_MS = 8 * 3_600_000
_STAR_IPO_NO_LIMIT_START = "2019-07-22"
_CHINEXT_20PCT_START = "2020-08-24"
_BSE_IPO_NO_LIMIT_START = "2021-11-15"
_MAIN_BOARD_REG_START = "2023-04-10"
SW2014_START_DATE = "2014-02-21"
SW2021_START_DATE = "2021-07-30"

SURVIVORSHIP_BIAS_WARNING = (
    "幸存者偏差告警：当前历史行情库未包含已退市股票（退市股数量为 0），"
    "回测收益可能存在显著幸存者偏差，严禁直接外推为无偏历史实盘表现。"
)

DAILY_APPROX_EXECUTION_WARNING = (
    "日线近似撮合口径：回测使用历史日线开盘价/收盘价近似策略实时报价，并非真实逐笔盘口或 09:26 集合竞价快照。"
)

PIT_ANN_DATASETS = frozenset(
    {
        "financial_ttm",
        "financial_events",
        "shareholder_count",
        "top10_holders",
        "holder_trade",
        "equity_pledge",
        "share_float",
    }
)

AUX_DATASET_NAMES = (
    "stock_list_full",
    "stock_st",
    "sw_industry",
    "trade_cal",
    "daily_metrics",
    "price_limits",
    "financial_events",
    "financial_ttm",
    "stock_moneyflow",
    "limit_pool",
    "limit_stats",
    "concept_list",
    "concept_members",
    "board_index_bars",
    "shareholder_count",
    "top10_holders",
    "holder_trade",
    "equity_pledge",
    "share_float",
    "dragon_tiger",
    "margin_trading",
    "northbound_flow",
    "southbound_flow",
    "block_trades",
)


def sw_code_allowed_on_date(industry_code: str, trade_date: str) -> bool:
    """申万一级行业版本门禁：SW2014(8017xx/8018xx) >= 2014-02-21，SW2021(8019xx) >= 2021-07-30。"""
    code = industry_code.strip().upper()
    if code.startswith(("8017", "8018")):
        return trade_date >= SW2014_START_DATE
    if code.startswith("8019"):
        return trade_date >= SW2021_START_DATE
    return True


def _sw_version_rank(industry_code: str) -> int:
    code = industry_code.strip().upper()
    if code.startswith("8019"):
        return 3
    if code.startswith(("8017", "8018")):
        return 2
    return 1


def resolve_pit_sw_industry(
    entries: list[tuple[str, str | None, str, str]],
    trade_date: str,
) -> tuple[str, str, str, str | None] | None:
    """按 PIT 区间（in_date <= trade_date <= out_date 含边界）与申万版本门禁解析当日唯一一级行业。"""
    best_key: tuple[str, int, int, str] | None = None
    best_val: tuple[str, str, str, str | None] | None = None
    for in_d, out_d, code, name in entries:
        if in_d > trade_date:
            continue
        if out_d is not None and trade_date > out_d:
            continue
        if not sw_code_allowed_on_date(code, trade_date):
            continue
        key = (in_d, _sw_version_rank(code), 1 if out_d is None else 0, code)
        if best_key is None or key > best_key:
            best_key = key
            best_val = (code, name, in_d, out_d)
    return best_val


class FutureDataLeakError(RuntimeError):
    """回测 PIT 数据层拦截到未来日期查询或未来数据泄漏。"""


def _round_price_2dp(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _normalize_iso_date_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return text


def ipo_no_limit_trading_days(symbol: str, list_date: str | None) -> int:
    """返回注册制新股无涨跌幅限制的首批交易日数（科创板/创业板/全面注册制主板为 5，北交所为 1，其余为 0）。"""
    ld = _normalize_iso_date_str(list_date)
    if ld is None:
        return 0
    sym = normalize_symbol(symbol)
    code, exch = sym.split(".", 1)
    if exch == "BJ":
        return 1 if ld >= _BSE_IPO_NO_LIMIT_START else 0
    if exch == "SH" and code.startswith("68"):
        return 5 if ld >= _STAR_IPO_NO_LIMIT_START else 0
    if exch == "SZ" and code.startswith("30"):
        return 5 if ld >= _CHINEXT_20PCT_START else 0
    if (exch == "SH" and code.startswith("60")) or (exch == "SZ" and code.startswith("00")):
        return 5 if ld >= _MAIN_BOARD_REG_START else 0
    return 0


def estimate_price_limits(
    symbol: str,
    prev_close: float | None,
    trade_date: str,
    *,
    name: str | None = None,
    list_date: str | None = None,
    trading_days_since_list: int | None = None,
) -> tuple[float | None, float | None]:
    """按 A 股板块涨跌幅规则基于昨日不复权/除权参考收盘价估算涨跌停价（保留 2 位小数）。

    当提供 `list_date` 与 `trading_days_since_list`（1 表示上市首日）且落入注册制新股无涨跌幅窗口时返回 `(None, None)`。
    """
    if prev_close is None or not math.isfinite(float(prev_close)) or float(prev_close) <= 0:
        return None, None
    if list_date is not None and trading_days_since_list is not None:
        no_limit_days = ipo_no_limit_trading_days(symbol, list_date)
        if no_limit_days > 0 and 1 <= int(trading_days_since_list) <= no_limit_days:
            return None, None
    sym = normalize_symbol(symbol)
    code, exch = sym.split(".", 1)
    upper_name = (name or "").upper()
    is_st = "ST" in upper_name

    if exch == "BJ":
        ratio = Decimal("0.30")
    elif code.startswith("68"):
        ratio = Decimal("0.20")
    elif code.startswith("30"):
        if trade_date >= _CHINEXT_20PCT_START:
            ratio = Decimal("0.20")
        else:
            ratio = Decimal("0.05") if is_st else Decimal("0.10")
    else:
        ratio = Decimal("0.05") if is_st else Decimal("0.10")

    pc = Decimal(str(float(prev_close)))
    lu = _round_price_2dp(pc * (Decimal("1") + ratio))
    ld = _round_price_2dp(pc * (Decimal("1") - ratio))
    return lu, ld


@dataclass
class HistoryCoverageReport:
    """历史库覆盖度、幸存者偏差与辅助数据可用性诊断报告。"""

    min_date: str | None
    max_date: str | None
    trading_days_count: int
    total_symbols: int
    active_symbols_in_window: int
    has_delisted_stocks: bool
    delisted_symbol_count: int
    delisted_detection_method: str
    aux_datasets_available: tuple[str, ...]
    aux_datasets_missing: tuple[str, ...]
    calendar_source: str
    stock_names_source: str
    price_limits_source: str
    gaps: list[Gap] = field(default_factory=list)
    coverage_warnings: list[str] = field(default_factory=list)
    disclaimers: list[str] = field(default_factory=list)


@dataclass
class HistoryPanel:
    """离线 PIT 历史面板数据容器（不复权 OHLCV + 全局后复权因子 + 除权事件 + 可选辅助表）。"""

    bars_df: Any  # polars.DataFrame
    events_df: Any  # polars.DataFrame
    trading_days: list[str]
    all_loaded_days: list[str]
    stock_metadata: dict[str, dict[str, Any]]
    aux_tables: dict[str, Any]
    coverage: HistoryCoverageReport
    symbol_migrations: list[SymbolMigrationRule] = field(default_factory=list)


def _history_root(settings: Settings) -> Path:
    return settings.path("data") / "history"


def _aux_root(settings: Settings) -> Path:
    return _history_root(settings) / "aux"


def _find_aux_parquet_paths(aux_root: Path, dataset: str) -> list[Path]:
    single = aux_root / f"{dataset}.parquet"
    if single.is_file():
        return [single]
    folder = aux_root / dataset
    if folder.is_dir():
        files = sorted(folder.glob("*.parquet"))
        if files:
            return files
    return []


def _load_last_good_names(settings: Settings) -> dict[str, dict[str, Any]]:
    path = settings.path("data") / "last_good" / "market_snapshot.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in records:
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        try:
            sym = normalize_symbol(str(row["symbol"]))
        except ValueError:
            continue
        out[sym] = {
            "symbol": sym,
            "name": str(row["name"]) if row.get("name") else None,
            "industry": row.get("industry"),
            "list_date": row.get("list_date"),
            "delist_date": None,
            "list_status": "L",
        }
    return out


def _detect_delisted_from_bars(bars_df: Any, max_loaded_date: str | None) -> int:
    """在缺少 stock_list_full 时，检查是否在历史早期出现但在末尾 60 个交易日彻底消失的标的数。"""
    import polars as pl

    if bars_df.height == 0 or not max_loaded_date:
        return 0
    unique_days = sorted(bars_df["trade_date"].unique().to_list())
    if len(unique_days) < 80:
        return 0
    # 若某标的最后交易日早于全局末尾前 60 个交易日且不是最后一年才上市，则视为可能退市/终止上市标的
    cutoff_day = unique_days[-60]
    disappeared = (
        bars_df.group_by("symbol")
        .agg(pl.col("trade_date").max().alias("last_day"))
        .filter(pl.col("last_day") < cutoff_day)
        .height
    )
    return int(disappeared)


_DERIVED_CACHE_VERSION = 3

_CONTINUITY_DATED_AUX_DATASETS = frozenset(
    {
        "daily_metrics",
        "price_limits",
        "stock_moneyflow",
        "limit_pool",
        "dragon_tiger",
        "margin_trading",
        "block_trades",
    }
)


def _continuity_rules_signature(
    rules: Sequence[SymbolMigrationRule] = VERIFIED_SYMBOL_MIGRATIONS,
) -> list[list[str]]:
    return [[r.old_symbol, r.new_symbol, r.effective_date] for r in rules]

_BAR_CANONICAL_COLS: tuple[str, ...] = (
    "symbol",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "amount",
    "pct_change",
    "adj_factor",
    "limit_up",
    "limit_down",
    "suspended",
)


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _files_identical_bytes(path_a: Path, path_b: Path, *, chunk_size: int = 1024 * 1024) -> bool:
    """比较两个文件大小与逐块字节内容是否完全一致。"""
    try:
        st_a = path_a.stat()
        st_b = path_b.stat()
    except OSError:
        return False
    if st_a.st_size != st_b.st_size:
        return False
    step = max(4096, int(chunk_size))
    try:
        with path_a.open("rb") as fa, path_b.open("rb") as fb:
            while True:
                ba = fa.read(step)
                bb = fb.read(step)
                if ba != bb:
                    return False
                if not ba:
                    return True
    except OSError:
        return False


def _atomic_write_parquet(df: Any, dest: Path, *, skip_if_unchanged: bool = False) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        df.write_parquet(tmp)
        if skip_if_unchanged and dest.is_file() and _files_identical_bytes(tmp, dest):
            return False
        os.replace(tmp, dest)
        return True
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _empty_adjusted_bars_df() -> Any:
    import polars as pl

    return pl.DataFrame(
        schema={
            "symbol": pl.String,
            "trade_date": pl.String,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "prev_close": pl.Float64,
            "volume": pl.Float64,
            "amount": pl.Float64,
            "adj_factor": pl.Float64,
            "adj_close": pl.Float64,
            "pct_change": pl.Float64,
            "suspended": pl.Boolean,
        }
    )


def _empty_mapped_events_df() -> Any:
    import polars as pl

    return pl.DataFrame(
        schema={
            "symbol": pl.String,
            "ex_date": pl.String,
            "effective_trade_date": pl.String,
            "dividend_per_share": pl.Float64,
            "per_share_bonus": pl.Float64,
            "allotment_ratio": pl.Float64,
            "allotment_price": pl.Float64,
            "prev_close": pl.Float64,
            "ref_price": pl.Float64,
        }
    )


def _derived_cache_dir(hist_dir: Path) -> Path:
    return hist_dir / "_derived" / "adjusted_daily"


def _compute_history_fingerprint(hist_dir: Path, daily_parts: Sequence[Path]) -> list[dict[str, Any]]:
    """计算 daily_k/year=*.parquet 与主/退市除权表的 (name, size, mtime_ns) 指纹。"""
    entries: list[dict[str, Any]] = []
    for p in sorted(daily_parts, key=lambda x: x.name):
        st = p.stat()
        entries.append(
            {
                "name": f"daily_k/{p.name}",
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
            }
        )
    for fname in ("adjustment_events.parquet", "delisted_adjustment_events.parquet"):
        fp = hist_dir / fname
        if fp.is_file():
            st = fp.stat()
            entries.append(
                {
                    "name": fname,
                    "size": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                }
            )
    return entries


def _load_derived_cache_meta(
    cache_dir: Path,
    expected_fp: list[dict[str, Any]],
    *,
    rules: Sequence[SymbolMigrationRule] = VERIFIED_SYMBOL_MIGRATIONS,
) -> dict[str, Any] | None:
    meta_path = cache_dir / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("version") != _DERIVED_CACHE_VERSION:
        return None
    if meta.get("continuity_rules") != _continuity_rules_signature(rules):
        return None
    if meta.get("fingerprint") != expected_fp:
        return None
    if not (cache_dir / "mapped_events.parquet").is_file():
        return None
    years = meta.get("years")
    all_trade_dates = meta.get("all_trade_dates")
    symbol_ranges = meta.get("symbol_ranges")
    if not isinstance(years, list) or not isinstance(all_trade_dates, list) or not isinstance(symbol_ranges, dict):
        return None
    for yr in years:
        if not isinstance(yr, int) or not (cache_dir / f"year={yr}.parquet").is_file():
            return None
    return meta


def _write_derived_cache(
    cache_dir: Path,
    fingerprint: list[dict[str, Any]],
    full_bars_df: Any,
    full_events_df: Any,
    *,
    rules: Sequence[SymbolMigrationRule] = VERIFIED_SYMBOL_MIGRATIONS,
) -> dict[str, Any] | None:
    """将全历史因果后复权结果按年原子落盘至 `_derived/adjusted_daily/`；写失败时静默返回 None 退回内存路径。"""
    import polars as pl

    try:
        if full_bars_df.height > 0:
            all_trade_dates = sorted(str(d) for d in full_bars_df["trade_date"].unique().to_list())
            bounds = full_bars_df.group_by("symbol").agg(
                pl.col("trade_date").min().alias("_min_d"),
                pl.col("trade_date").max().alias("_max_d"),
            )
            symbol_ranges = {str(s): [str(mn), str(mx)] for s, mn, mx in bounds.iter_rows()}
            min_date: str | None = all_trade_dates[0]
            max_date: str | None = all_trade_dates[-1]
            with_yr = full_bars_df.with_columns(
                pl.col("trade_date").str.slice(0, 4).cast(pl.Int32).alias("_yr")
            )
            parts = with_yr.partition_by("_yr", as_dict=True, include_key=False, maintain_order=True)
            years = sorted(int(k[0]) for k in parts.keys())
        else:
            all_trade_dates = []
            symbol_ranges = {}
            min_date = None
            max_date = None
            parts = {}
            years = []

        cache_dir.mkdir(parents=True, exist_ok=True)
        year_set = set(years)
        for yr in years:
            part_df = parts[(yr,)]
            _atomic_write_parquet(part_df, cache_dir / f"year={yr}.parquet", skip_if_unchanged=True)
        for existing in cache_dir.glob("year=*.parquet"):
            try:
                eyr = int(existing.stem.split("=", 1)[1])
            except ValueError:
                continue
            if eyr not in year_set:
                try:
                    existing.unlink()
                except OSError:
                    pass

        _atomic_write_parquet(full_events_df, cache_dir / "mapped_events.parquet", skip_if_unchanged=True)
        meta: dict[str, Any] = {
            "version": _DERIVED_CACHE_VERSION,
            "continuity_rules": _continuity_rules_signature(rules),
            "fingerprint": fingerprint,
            "years": years,
            "min_date": min_date,
            "max_date": max_date,
            "total_symbols": len(symbol_ranges),
            "all_trade_dates": all_trade_dates,
            "symbol_ranges": symbol_ranges,
        }
        _atomic_write_text(cache_dir / "meta.json", json.dumps(meta, ensure_ascii=False))
        return meta
    except Exception:
        return None


def compute_global_backward_adjusted_bars(
    daily_df: Any,
    adj_df: Any,
    apply_symbol_continuity: bool = True,
    *,
    migration_rules: Sequence[SymbolMigrationRule] = VERIFIED_SYMBOL_MIGRATIONS,
) -> tuple[Any, Any]:
    """基于全量不复权日线与除权事件一次性构建全局后复权因子（严禁前复权，零未来函数）。

    说明：
    - 每只标的在其首根有效 K 线处 `adj_factor = 1.0`，随后仅依赖历史及当日事件累积连乘；
    - 保留原始不复权 `open/high/low/close/volume/amount` 供撮合与涨跌停判定；
    - 当 `apply_symbol_continuity=True` 时，剔除 1:1 更名换码股的非法时代别名行（生效日前新代码、生效日及之后旧代码），
      并沿统一主标识无缝衔接 `prev_close`、除权事件、`adj_factor` 与 `pct_change`，输出仍保留历史真实 `symbol`；
    - 生成 `adj_factor`、`adj_close`、`prev_close`（除权日为除权参考价）与 `pct_change`；
    - 返回 `(bars_df, mapped_events_df)`，其中 `mapped_events_df` 将每条除权事件对齐到实际生效交易日。
    """
    import polars as pl

    if daily_df.height == 0:
        return _empty_adjusted_bars_df(), _empty_mapped_events_df()

    # 标准化日期与列名（支持 thscode/date_ms 或已标准化 symbol/trade_date）
    cols = set(daily_df.columns)
    if "thscode" in cols and "symbol" not in cols:
        daily_df = daily_df.rename({"thscode": "symbol"})
    if "open_price" in cols and "open" not in cols:
        daily_df = daily_df.rename(
            {
                "open_price": "open",
                "high_price": "high",
                "low_price": "low",
                "close_price": "close",
                "turnover": "amount",
            }
        )
    if "trade_date" not in daily_df.columns:
        daily_df = daily_df.with_columns(
            (((pl.col("date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.date()).alias(
                "_trade_dt"
            )
        )
    else:
        if daily_df.schema["trade_date"] == pl.String:
            daily_df = daily_df.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_trade_dt"))
        else:
            daily_df = daily_df.with_columns(pl.col("trade_date").cast(pl.Date).alias("_trade_dt"))

    # 将 <=0 的异常价格转为 null（禁止把停牌/缺失 0 当有效价格）
    price_clean_exprs = [
        pl.when(pl.col(c).cast(pl.Float64) > 0)
        .then(pl.col(c).cast(pl.Float64))
        .otherwise(None)
        .alias(c)
        for c in ("open", "high", "low", "close")
    ]
    bars = daily_df.select(["symbol", "_trade_dt", "open", "high", "low", "close", "volume", "amount"]).with_columns(
        pl.col("symbol").cast(pl.String).alias("symbol"),
        *price_clean_exprs,
        pl.col("volume").cast(pl.Float64).alias("volume"),
        pl.col("amount").cast(pl.Float64).alias("amount"),
    )

    # 快速检查是否包含更名换码标的：不含时零额外开销
    active_rules: list[SymbolMigrationRule] = []
    old_to_new: dict[str, str] = {}
    if apply_symbol_continuity and migration_rules:
        rule_syms = list({r.old_symbol for r in migration_rules} | {r.new_symbol for r in migration_rules})
        present_rule_syms = set(
            bars.select("symbol")
            .filter(pl.col("symbol").is_in(rule_syms))["symbol"]
            .unique()
            .to_list()
        )
        if present_rule_syms:
            active_rules = [
                r
                for r in migration_rules
                if r.old_symbol in present_rule_syms or r.new_symbol in present_rule_syms
            ]

    if active_rules:
        invalid_conds = []
        for rule in active_rules:
            eff_dt = date.fromisoformat(rule.effective_date)
            invalid_conds.append(
                ((pl.col("symbol") == rule.new_symbol) & (pl.col("_trade_dt") < pl.lit(eff_dt)))
                | ((pl.col("symbol") == rule.old_symbol) & (pl.col("_trade_dt") >= pl.lit(eff_dt)))
            )
        bars = bars.filter(~pl.any_horizontal(invalid_conds))
        if bars.height == 0:
            return _empty_adjusted_bars_df(), _empty_mapped_events_df()

        raw_map = {r.old_symbol: r.new_symbol for r in active_rules}
        for old_s, new_s in raw_map.items():
            target = new_s
            seen = {old_s}
            while target in raw_map and target not in seen:
                seen.add(target)
                target = raw_map[target]
            old_to_new[old_s] = target

        group_col = "_canonical_symbol"
        bars = bars.with_columns(pl.col("symbol").replace(old_to_new).alias(group_col))
    else:
        group_col = "symbol"

    bars = bars.sort([group_col, "_trade_dt"]).with_columns(
        pl.col("close").forward_fill().over(group_col).shift(1).over(group_col).alias("_prev_raw_close"),
    )

    mapped_events_df = _empty_mapped_events_df()

    if adj_df is not None and adj_df.height > 0:
        adj_cols = set(adj_df.columns)
        ev = adj_df
        if "thscode" in adj_cols and "symbol" not in adj_cols:
            ev = ev.rename({"thscode": "symbol"})
        if "ex_date" not in ev.columns:
            ev = ev.with_columns(
                (((pl.col("ex_date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.date()).alias(
                    "_ex_dt"
                )
            )
        else:
            if ev.schema["ex_date"] == pl.String:
                ev = ev.with_columns(pl.col("ex_date").str.to_date("%Y-%m-%d").alias("_ex_dt"))
            else:
                ev = ev.with_columns(pl.col("ex_date").cast(pl.Date).alias("_ex_dt"))

        ev_sorted = (
            ev.select(
                [
                    pl.col("symbol").cast(pl.String),
                    pl.col("_ex_dt"),
                    pl.col("dividend_per_share").cast(pl.Float64).fill_null(0.0),
                    pl.col("per_share_bonus").cast(pl.Float64).fill_null(0.0),
                    pl.col("allotment_ratio").cast(pl.Float64).fill_null(0.0),
                    pl.col("allotment_price").cast(pl.Float64).fill_null(0.0),
                ]
            )
            .filter(
                (pl.col("dividend_per_share") > 0)
                | (pl.col("per_share_bonus") > 0)
                | (pl.col("allotment_ratio") > 0)
            )
        )
        if active_rules:
            ev_sorted = (
                ev_sorted.with_columns(pl.col("symbol").replace(old_to_new).alias(group_col))
                .unique(
                    subset=[
                        group_col,
                        "_ex_dt",
                        "dividend_per_share",
                        "per_share_bonus",
                        "allotment_ratio",
                        "allotment_price",
                    ],
                    keep="first",
                    maintain_order=True,
                )
                .sort(["_ex_dt", group_col])
            )
            bars_for_asof = (
                bars.select(
                    [
                        pl.col(group_col),
                        pl.col("symbol").alias("_bar_symbol"),
                        pl.col("_trade_dt"),
                        pl.col("_prev_raw_close"),
                    ]
                )
                .sort(["_trade_dt", group_col])
            )
        else:
            ev_sorted = ev_sorted.sort(["_ex_dt", "symbol"])
            bars_for_asof = (
                bars.select(["symbol", "_trade_dt", "_prev_raw_close"])
                .sort(["_trade_dt", "symbol"])
            )

        # 用 join_asof(strategy="forward") 将每条除权事件对齐到该标的 >= ex_date 的首个交易日
        # 注意：必须按 join key 全局排序后再 join_asof（Polars 要求）
        joined = (
            ev_sorted.join_asof(
                bars_for_asof,
                left_on="_ex_dt",
                right_on="_trade_dt",
                by=group_col,
                strategy="forward",
                check_sortedness=False,
            )
            .filter(
                pl.col("_trade_dt").is_not_null()
                & pl.col("_prev_raw_close").is_not_null()
                & (pl.col("_prev_raw_close") > 0)
            )
            .with_columns(
                (
                    1.0 + pl.col("per_share_bonus") + pl.col("allotment_ratio")
                ).alias("_denom")
            )
            .with_columns(
                pl.when(pl.col("_denom") > 0)
                .then(
                    (
                        pl.col("_prev_raw_close")
                        - pl.col("dividend_per_share")
                        + pl.col("allotment_price") * pl.col("allotment_ratio")
                    )
                    / pl.col("_denom")
                )
                .otherwise(None)
                .alias("ref_price")
            )
            .filter(pl.col("ref_price").is_not_null() & (pl.col("ref_price") > 0))
            .with_columns((pl.col("_prev_raw_close") / pl.col("ref_price")).alias("_step_ratio"))
        )

        if joined.height > 0:
            mapped_sym_col: Any = pl.col("_bar_symbol").alias("symbol") if active_rules else "symbol"
            mapped_events_df = joined.select(
                [
                    mapped_sym_col,
                    pl.col("_ex_dt").dt.strftime("%Y-%m-%d").alias("ex_date"),
                    pl.col("_trade_dt").dt.strftime("%Y-%m-%d").alias("effective_trade_date"),
                    "dividend_per_share",
                    "per_share_bonus",
                    "allotment_ratio",
                    "allotment_price",
                    pl.col("_prev_raw_close").alias("prev_close"),
                    "ref_price",
                ]
            ).sort(["effective_trade_date", "symbol", "ex_date"])

            bar_ratios = joined.group_by([group_col, "_trade_dt"]).agg(
                pl.col("_step_ratio").product().alias("_bar_ratio")
            )
            bars = bars.join(
                bar_ratios, on=[group_col, "_trade_dt"], how="left", maintain_order="left"
            ).with_columns(pl.col("_bar_ratio").fill_null(1.0))
        else:
            bars = bars.with_columns(pl.lit(1.0).alias("_bar_ratio"))
    else:
        bars = bars.with_columns(pl.lit(1.0).alias("_bar_ratio"))

    # bars 已由上方 sort + maintain_order="left" 保持 [group_col, "_trade_dt"] 有序，免去全表二次排序
    bars = (
        bars.with_columns(pl.col("_bar_ratio").cum_prod().over(group_col).alias("adj_factor"))
        .with_columns(
            (pl.col("close") * pl.col("adj_factor")).alias("adj_close"),
            pl.when(pl.col("_prev_raw_close").is_not_null() & (pl.col("_prev_raw_close") > 0))
            .then(pl.col("_prev_raw_close") / pl.col("_bar_ratio"))
            .otherwise(None)
            .alias("prev_close"),
        )
        .with_columns(
            pl.col("adj_close").forward_fill().over(group_col).shift(1).over(group_col).alias("_prev_adj_close"),
        )
        .with_columns(
            pl.when(
                pl.col("adj_close").is_not_null()
                & pl.col("_prev_adj_close").is_not_null()
                & (pl.col("_prev_adj_close") > 0)
            )
            .then(((pl.col("adj_close") / pl.col("_prev_adj_close")) - 1.0) * 100.0)
            .otherwise(None)
            .round(4)
            .alias("pct_change"),
            (
                pl.col("close").is_null()
                | (pl.col("close") <= 0)
                | (pl.col("volume").is_not_null() & (pl.col("volume") <= 0))
            ).alias("suspended"),
            pl.col("_trade_dt").dt.strftime("%Y-%m-%d").alias("trade_date"),
        )
        .select(
            [
                "symbol",
                "trade_date",
                "open",
                "high",
                "low",
                "close",
                "prev_close",
                "volume",
                "amount",
                "adj_factor",
                "adj_close",
                "pct_change",
                "suspended",
            ]
        )
    )
    if active_rules:
        bars = bars.sort(["symbol", "trade_date"])
    return bars, mapped_events_df


def _attach_price_limits(
    bars_df: Any,
    aux_price_limits_df: Any | None,
    st_symbols: set[str],
    aux_stock_st_df: Any | None = None,
    *,
    pit_st_present: bool = False,
    list_dates: Mapping[str, str] | None = None,
    trading_calendar: Sequence[str] | None = None,
) -> tuple[Any, str]:
    """优先使用 aux/price_limits 真实涨跌停价，缺失行按 A 股规则基于 prev_close 估算（优先使用 PIT stock_st 与注册制新股无涨跌幅规则）。"""
    import polars as pl

    if bars_df.height == 0:
        return (
            bars_df.with_columns(
                pl.lit(None, dtype=pl.Float64).alias("limit_up"),
                pl.lit(None, dtype=pl.Float64).alias("limit_down"),
            ),
            "aux_price_limits" if aux_price_limits_df is not None else "inferred_from_prev_close",
        )

    work_df = bars_df
    used_pit_st = bool(pit_st_present)
    has_eff_col = False
    if aux_stock_st_df is not None and aux_stock_st_df.height > 0:
        raw_start = pl.col("start_date").cast(pl.String).str.strip_chars()
        raw_end = pl.col("end_date").cast(pl.String).str.strip_chars()
        st_clean = (
            aux_stock_st_df.select(
                [
                    pl.col("symbol").cast(pl.String),
                    pl.when(raw_start.is_not_null() & (raw_start != ""))
                    .then(raw_start.str.to_date("%Y-%m-%d"))
                    .otherwise(None)
                    .alias("_st_start_dt"),
                    pl.when(raw_end.is_not_null() & (raw_end != ""))
                    .then(raw_end.str.to_date("%Y-%m-%d"))
                    .otherwise(None)
                    .alias("_st_end_dt"),
                    pl.col("is_st").cast(pl.Boolean).fill_null(False).alias("_pit_is_st"),
                ]
            )
            .filter(pl.col("symbol").is_not_null() & pl.col("_st_start_dt").is_not_null())
            .unique(subset=["symbol", "_st_start_dt"], keep="last")
            .sort(["_st_start_dt", "symbol"])
        )
        if st_clean.height > 0:
            used_pit_st = True
            has_eff_col = True
            work_df = (
                work_df.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_bar_dt"))
                .sort(["_bar_dt", "symbol"])
                .join_asof(
                    st_clean,
                    left_on="_bar_dt",
                    right_on="_st_start_dt",
                    by="symbol",
                    strategy="backward",
                    check_sortedness=False,
                )
                .with_columns(
                    pl.when(
                        pl.col("_st_start_dt").is_not_null()
                        & (pl.col("_st_end_dt").is_null() | (pl.col("_bar_dt") <= pl.col("_st_end_dt")))
                    )
                    .then(pl.col("_pit_is_st"))
                    .otherwise(False)
                    .alias("_eff_is_st")
                )
                .drop(["_bar_dt", "_st_start_dt", "_st_end_dt", "_pit_is_st"])
                .sort(["symbol", "trade_date"])
            )

    has_ipo_col = False
    if list_dates:
        ipo_entries: list[tuple[str, str, int]] = []
        for raw_sym, raw_ld in list_dates.items():
            ld = _normalize_iso_date_str(raw_ld)
            if ld is None:
                continue
            try:
                sym = normalize_symbol(str(raw_sym))
            except ValueError:
                continue
            k = ipo_no_limit_trading_days(sym, ld)
            if k > 0:
                ipo_entries.append((sym, ld, k))

        if ipo_entries:
            cal_sorted = (
                sorted({str(d) for d in trading_calendar if d})
                if trading_calendar
                else []
            )
            if cal_sorted:
                cal_first = cal_sorted[0]
                cal_len = len(cal_sorted)
                ipo_rows: list[tuple[str, str, str | None]] = []
                for sym, ld, k in ipo_entries:
                    if ld < cal_first:
                        continue
                    idx = bisect_left(cal_sorted, ld)
                    end_idx = idx + k - 1
                    end_date: str | None = cal_sorted[end_idx] if end_idx < cal_len else None
                    ipo_rows.append((sym, ld, end_date))
                if ipo_rows:
                    ipo_df = pl.DataFrame(
                        ipo_rows,
                        schema={
                            "symbol": pl.String,
                            "_ipo_list_date": pl.String,
                            "_ipo_no_limit_end": pl.String,
                        },
                        orient="row",
                    ).unique(subset=["symbol"], keep="last")
                    work_df = (
                        work_df.join(ipo_df, on="symbol", how="left", maintain_order="left")
                        .with_columns(
                            (
                                pl.col("_ipo_list_date").is_not_null()
                                & (pl.col("trade_date") >= pl.col("_ipo_list_date"))
                                & (
                                    pl.col("_ipo_no_limit_end").is_null()
                                    | (pl.col("trade_date") <= pl.col("_ipo_no_limit_end"))
                                )
                            ).alias("_is_ipo_no_limit")
                        )
                        .drop(["_ipo_list_date", "_ipo_no_limit_end"])
                    )
                    has_ipo_col = True
            else:
                ipo_df = pl.DataFrame(
                    ipo_entries,
                    schema={
                        "symbol": pl.String,
                        "_ipo_list_date": pl.String,
                        "_ipo_k": pl.Int64,
                    },
                    orient="row",
                ).unique(subset=["symbol"], keep="last")
                ipo_date_ge = (
                    pl.when(
                        pl.col("_ipo_list_date").is_not_null()
                        & (pl.col("trade_date") >= pl.col("_ipo_list_date"))
                    )
                    .then(pl.col("trade_date"))
                    .otherwise(None)
                )
                ipo_first_bar = ipo_date_ge.min().over("symbol")
                ipo_rank = ipo_date_ge.rank(method="dense").over("symbol")
                work_df = (
                    work_df.join(ipo_df, on="symbol", how="left", maintain_order="left")
                    .with_columns(
                        (
                            ipo_first_bar.is_not_null()
                            & (ipo_first_bar == pl.col("_ipo_list_date"))
                            & ipo_rank.is_not_null()
                            & (ipo_rank <= pl.col("_ipo_k"))
                        )
                        .fill_null(False)
                        .alias("_is_ipo_no_limit")
                    )
                    .drop(["_ipo_list_date", "_ipo_k"])
                )
                has_ipo_col = True

    fallback_st_expr = pl.col("symbol").is_in(list(st_symbols)) if st_symbols else pl.lit(False)
    if has_eff_col:
        is_st_expr = pl.col("_eff_is_st").fill_null(False)
    elif used_pit_st:
        is_st_expr = pl.lit(False)
    else:
        is_st_expr = fallback_st_expr

    ratio_pct_expr = (
        pl.when(pl.col("symbol").str.ends_with(".BJ"))
        .then(pl.lit(30, dtype=pl.Int64))
        .when(pl.col("symbol").str.starts_with("68"))
        .then(pl.lit(20, dtype=pl.Int64))
        .when(pl.col("symbol").str.starts_with("30") & (pl.col("trade_date") >= _CHINEXT_20PCT_START))
        .then(pl.lit(20, dtype=pl.Int64))
        .when(is_st_expr)
        .then(pl.lit(5, dtype=pl.Int64))
        .otherwise(pl.lit(10, dtype=pl.Int64))
    )
    pc_f64 = pl.col("prev_close").cast(pl.Float64)
    valid_pc = pc_f64.is_not_null() & pc_f64.is_finite() & (pc_f64 > 0) & (pc_f64 <= 1e10)
    pc_micro = (
        pl.when(valid_pc)
        .then((pc_f64 * 1_000_000.0).round(0))
        .otherwise(None)
        .cast(pl.Int64)
    )
    est_lu = (
        ((pc_micro * (100 + ratio_pct_expr) + 500_000) // 1_000_000).cast(pl.Float64) / 100.0
    ).round(2)
    est_ld = (
        ((pc_micro * (100 - ratio_pct_expr) + 500_000) // 1_000_000).cast(pl.Float64) / 100.0
    ).round(2)

    if has_ipo_col:
        est_lu = pl.when(pl.col("_is_ipo_no_limit")).then(None).otherwise(est_lu)
        est_ld = pl.when(pl.col("_is_ipo_no_limit")).then(None).otherwise(est_ld)

    drop_cols: list[str] = []
    if has_eff_col:
        drop_cols.append("_eff_is_st")
    if has_ipo_col:
        drop_cols.append("_is_ipo_no_limit")

    if aux_price_limits_df is not None and aux_price_limits_df.height > 0:
        pl_clean = aux_price_limits_df.select(
            [
                pl.col("symbol").cast(pl.String),
                pl.col("trade_date").cast(pl.String),
                pl.col("limit_up").cast(pl.Float64).alias("_aux_lu"),
                pl.col("limit_down").cast(pl.Float64).alias("_aux_ld"),
            ]
        ).unique(subset=["symbol", "trade_date"], keep="last")
        out = work_df.join(
            pl_clean, on=["symbol", "trade_date"], how="left", maintain_order="left"
        ).with_columns(
            pl.coalesce([pl.col("_aux_lu"), est_lu]).alias("limit_up"),
            pl.coalesce([pl.col("_aux_ld"), est_ld]).alias("limit_down"),
        ).drop(["_aux_lu", "_aux_ld"])
        if drop_cols:
            out = out.drop(drop_cols)
        return out, "aux_price_limits"

    out = work_df.with_columns(est_lu.alias("limit_up"), est_ld.alias("limit_down"))
    if drop_cols:
        out = out.drop(drop_cols)
    return out, "inferred_from_prev_close"


def load_history_panel(
    settings: Settings,
    *,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    warmup_calendar_days: int = 180,
    symbols: Iterable[str] | None = None,
    load_aux: Iterable[str] = (),
    allow_last_good_names: bool = True,
    apply_symbol_continuity: bool = True,
) -> HistoryPanel:
    """从私人本地历史库只读加载 PIT 历史面板（全局后复权 + 不复权撮合价 + 幸存者偏差检测）。"""
    import polars as pl

    hist_dir = _history_root(settings)
    daily_dir = hist_dir / "daily_k"
    aux_dir = _aux_root(settings)

    if not daily_dir.is_dir():
        raise FileNotFoundError(f"本地历史日线目录不存在: {daily_dir}")
    all_part_files = sorted(daily_dir.glob("year=*.parquet"))
    if not all_part_files:
        raise FileNotFoundError(f"本地历史日线目录无 year=*.parquet 文件: {daily_dir}")

    end_d = parse_iso_date(end_date, "end_date") if end_date is not None else None
    start_d = parse_iso_date(start_date, "start_date") if start_date is not None else None
    if start_d is not None and end_d is not None and start_d > end_d:
        raise ValueError(f"start_date ({start_d}) 不能晚于 end_date ({end_d})")

    end_iso = end_d.isoformat() if end_d is not None else None
    norm_symbols: list[str] | None = None
    if symbols is not None:
        norm_symbols = list(dict.fromkeys(normalize_symbol(s) for s in symbols))
    norm_sym_set: set[str] | None = set(norm_symbols) if norm_symbols is not None else None

    gaps: list[Gap] = []
    coverage_warnings: list[str] = []
    disclaimers: list[str] = []
    migration_rules = resolve_symbol_migrations(settings) if apply_symbol_continuity else ()

    available_aux: list[str] = []
    for ds_name in AUX_DATASET_NAMES:
        if _find_aux_parquet_paths(aux_dir, ds_name):
            available_aux.append(ds_name)

    requested_aux = list(dict.fromkeys(load_aux))
    missing_aux: list[str] = []
    aux_tables: dict[str, Any] = {}

    def _read_aux(
        ds_name: str,
        *,
        min_trade_date: str | None = None,
        filter_symbols: list[str] | None = None,
    ) -> Any | None:
        paths = _find_aux_parquet_paths(aux_dir, ds_name)
        if not paths:
            return None
        # 按年份分区时先过滤年份文件，避免读取远超窗口的历史或未来分区
        if len(paths) > 1:
            kept_paths: list[Path] = []
            min_yr = int(min_trade_date[:4]) if min_trade_date else None
            max_yr = end_d.year if end_d is not None else None
            for p in paths:
                stem = p.stem
                if stem.startswith("year="):
                    try:
                        yr = int(stem.split("=", 1)[1])
                        if min_yr is not None and yr < min_yr:
                            continue
                        if max_yr is not None and yr > max_yr:
                            continue
                    except ValueError:
                        pass
                kept_paths.append(p)
            paths = kept_paths
            if not paths:
                return None

        lazy_frames: list[Any] = []
        for p in paths:
            lf = pl.scan_parquet(str(p))
            schema = lf.collect_schema()
            col_names = set(schema.names())

            def _str_expr(col_name: str) -> Any:
                return pl.col(col_name) if schema[col_name] == pl.String else pl.col(col_name).cast(pl.String)

            if end_iso is not None:
                if "trade_date" in col_names:
                    lf = lf.filter(_str_expr("trade_date") <= end_iso)
                elif ds_name == "financial_events":
                    if "ann_date" in col_names:
                        lf = lf.filter(_str_expr("ann_date").is_null() | (_str_expr("ann_date") <= end_iso))
                    if "public_date" in col_names:
                        lf = lf.filter(_str_expr("public_date").is_null() | (_str_expr("public_date") <= end_iso))
                    if "f_ann_date" in col_names:
                        lf = lf.filter(_str_expr("f_ann_date").is_null() | (_str_expr("f_ann_date") <= end_iso))
                elif ds_name in ("shareholder_count", "top10_holders", "holder_trade", "share_float"):
                    if "ann_date" in col_names:
                        lf = lf.filter(_str_expr("ann_date").is_not_null() & (_str_expr("ann_date") < end_iso))
                elif ds_name == "equity_pledge":
                    if "effective_date" in col_names:
                        lf = lf.filter(
                            _str_expr("effective_date").is_not_null() & (_str_expr("effective_date") <= end_iso)
                        )
            if min_trade_date is not None and "trade_date" in col_names:
                lf = lf.filter(_str_expr("trade_date") >= min_trade_date)
            if filter_symbols is not None and "symbol" in col_names:
                lf = lf.filter(_str_expr("symbol").is_in(filter_symbols))
            if (
                apply_symbol_continuity
                and ds_name in _CONTINUITY_DATED_AUX_DATASETS
                and "symbol" in col_names
                and "trade_date" in col_names
            ):
                sym_col = _str_expr("symbol")
                td_col = _str_expr("trade_date")
                invalid_alias_exprs = [
                    ((sym_col == rule.new_symbol) & (td_col < rule.effective_date))
                    | ((sym_col == rule.old_symbol) & (td_col >= rule.effective_date))
                    for rule in migration_rules
                ]
                if invalid_alias_exprs:
                    lf = lf.filter(~pl.any_horizontal(invalid_alias_exprs))
            lazy_frames.append(lf)

        if len(lazy_frames) == 1:
            return lazy_frames[0].collect()
        return pl.concat(lazy_frames, how="diagonal_relaxed").collect()

    # 检查并利用派生后复权 Parquet 缓存（按 daily_k + 除权事件文件指纹及连续性规则版本自动失效重建）
    fingerprint = _compute_history_fingerprint(hist_dir, all_part_files)
    cache_dir = _derived_cache_dir(hist_dir)
    cache_meta = (
        _load_derived_cache_meta(cache_dir, fingerprint, rules=migration_rules)
        if apply_symbol_continuity
        else None
    )
    used_derived_cache = False

    cal_df = _read_aux("trade_cal")
    if cal_df is not None and cal_df.height > 0 and "trade_date" in cal_df.columns:
        aux_tables["trade_cal"] = cal_df
        if "is_open" in cal_df.columns:
            cal_days_from_aux: list[str] | None = sorted(
                str(d)
                for d in cal_df.filter(pl.col("is_open").cast(pl.Int64) == 1)["trade_date"]
                .cast(pl.String)
                .unique()
                .to_list()
            )
        else:
            cal_days_from_aux = sorted(str(d) for d in cal_df["trade_date"].cast(pl.String).unique().to_list())
        calendar_source = "aux_trade_cal"
    else:
        cal_days_from_aux = None
        calendar_source = "daily_k_inferred"

    if cache_meta is not None:
        used_derived_cache = True
        cache_years: list[int] = cache_meta["years"]
        all_trade_dates: list[str] = cache_meta["all_trade_dates"]
        symbol_ranges: dict[str, list[str]] = cache_meta["symbol_ranges"]

        present_syms = {
            sym
            for sym, bounds in symbol_ranges.items()
            if (end_iso is None or bounds[0] <= end_iso)
            and (norm_sym_set is None or sym in norm_sym_set)
        }
        total_symbols = len(present_syms)
        min_loaded_date: str | None = min((symbol_ranges[s][0] for s in present_syms), default=None)

        def _scan_cache_years(
            min_yr: int | None,
            max_yr: int | None,
            *,
            cols: list[str] | None = None,
            min_td: str | None = None,
            max_td: str | None = None,
            syms: list[str] | None = None,
        ) -> Any:
            chosen = [
                str(cache_dir / f"year={yr}.parquet")
                for yr in cache_years
                if (min_yr is None or yr >= min_yr) and (max_yr is None or yr <= max_yr)
            ]
            if not chosen:
                if cols is None:
                    return _empty_adjusted_bars_df()
                return _empty_adjusted_bars_df().select(cols)
            lf = pl.scan_parquet(chosen)
            if syms is not None:
                lf = lf.filter(pl.col("symbol").is_in(syms))
            if min_td is not None:
                lf = lf.filter(pl.col("trade_date") >= min_td)
            if max_td is not None:
                lf = lf.filter(pl.col("trade_date") <= max_td)
            if cols is not None:
                lf = lf.select(cols)
            return lf.collect()

        sym_unique_days_le_end: list[str] | None = None
        if cal_days_from_aux is not None:
            cal_days = cal_days_from_aux
        else:
            if norm_sym_set is None:
                cal_days = [d for d in all_trade_dates if end_iso is None or d <= end_iso]
            elif present_syms:
                min_sym_yr = int(min_loaded_date[:4]) if min_loaded_date else None
                max_sym_yr = end_d.year if end_d is not None else None
                td_df = _scan_cache_years(
                    min_sym_yr,
                    max_sym_yr,
                    cols=["trade_date"],
                    max_td=end_iso,
                    syms=norm_symbols,
                )
                cal_days = sorted(str(d) for d in td_df["trade_date"].unique().to_list()) if td_df.height > 0 else []
                sym_unique_days_le_end = cal_days
            else:
                cal_days = []
                sym_unique_days_le_end = []
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="缺少离线交易日历 aux/trade_cal，当前以 daily_k 出现日期推断交易日骨架",
                    source="backtest_data_feed",
                )
            )

        eff_start = start_d.isoformat() if start_d is not None else (cal_days[0] if cal_days else "")
        eff_end = end_d.isoformat() if end_d is not None else (cal_days[-1] if cal_days else "")
        trading_days = [d for d in cal_days if eff_start <= d <= eff_end]
        if start_d is not None:
            warmup_start_iso = (start_d - timedelta(days=max(0, int(warmup_calendar_days)))).isoformat()
        else:
            warmup_start_iso = eff_start

        if present_syms and eff_end:
            min_win_yr = int(warmup_start_iso[:4]) if warmup_start_iso else None
            max_win_yr = int(eff_end[:4])
            window_bars = _scan_cache_years(
                min_win_yr,
                max_win_yr,
                min_td=warmup_start_iso or None,
                max_td=eff_end,
                syms=norm_symbols,
            )
        else:
            window_bars = _empty_adjusted_bars_df()

        ev_lf = pl.scan_parquet(str(cache_dir / "mapped_events.parquet"))
        if norm_symbols is not None:
            ev_lf = ev_lf.filter(pl.col("symbol").is_in(norm_symbols))
        if eff_end:
            ev_lf = ev_lf.filter(
                (pl.col("effective_trade_date") >= eff_start)
                & (pl.col("effective_trade_date") <= eff_end)
            )
        window_events = ev_lf.collect()

        if not present_syms:
            max_loaded_date: str | None = None
        elif end_iso is None:
            max_loaded_date = max(symbol_ranges[s][1] for s in present_syms)
        elif norm_sym_set is None:
            pos = bisect_right(all_trade_dates, end_iso) - 1
            max_loaded_date = all_trade_dates[pos] if pos >= 0 else None
        elif window_bars.height > 0:
            max_loaded_date = str(window_bars["trade_date"].max())
        else:
            max_sym_yr = end_d.year if end_d is not None else None
            td_df = _scan_cache_years(
                int(min_loaded_date[:4]) if min_loaded_date else None,
                max_sym_yr,
                cols=["trade_date"],
                max_td=end_iso,
                syms=norm_symbols,
            )
            max_loaded_date = str(td_df["trade_date"].max()) if td_df.height > 0 else None

        full_bars_df = None
    else:
        # 缓存未命中或已失效：全宇宙加载并尝试原子落盘派生缓存；若指定了 symbols 则直接走内存过滤不污染全库缓存
        if norm_symbols is None:
            raw_all_df = (
                pl.scan_parquet([str(p) for p in all_part_files])
                .select(
                    ["thscode", "date_ms", "open_price", "high_price", "low_price", "close_price", "volume", "turnover"]
                )
                .collect()
            )
            adj_all_df = load_merged_adjustment_events(hist_dir)
            all_bars_df, all_events_df = compute_global_backward_adjusted_bars(
                raw_all_df,
                adj_all_df,
                apply_symbol_continuity=apply_symbol_continuity,
                migration_rules=migration_rules,
            )
            if apply_symbol_continuity:
                _write_derived_cache(cache_dir, fingerprint, all_bars_df, all_events_df, rules=migration_rules)
            if end_iso is not None:
                full_bars_df = all_bars_df.filter(pl.col("trade_date") <= end_iso)
                full_events_df = all_events_df.filter(pl.col("effective_trade_date") <= end_iso)
            else:
                full_bars_df = all_bars_df
                full_events_df = all_events_df
        else:
            part_files = all_part_files
            if end_d is not None:
                filtered_parts = []
                for p in part_files:
                    stem = p.stem
                    if stem.startswith("year="):
                        try:
                            yr = int(stem.split("=", 1)[1])
                            if yr <= end_d.year:
                                filtered_parts.append(p)
                        except ValueError:
                            filtered_parts.append(p)
                    else:
                        filtered_parts.append(p)
                part_files = filtered_parts

            if not part_files:
                full_bars_df = _empty_adjusted_bars_df()
                full_events_df = _empty_mapped_events_df()
            else:
                query_symbols = list(norm_symbols)
                if apply_symbol_continuity:
                    query_set = set(query_symbols)
                    for rule in migration_rules:
                        if rule.old_symbol in query_set and rule.new_symbol not in query_set:
                            query_symbols.append(rule.new_symbol)
                            query_set.add(rule.new_symbol)
                        elif rule.new_symbol in query_set and rule.old_symbol not in query_set:
                            query_symbols.append(rule.old_symbol)
                            query_set.add(rule.old_symbol)

                lf = (
                    pl.scan_parquet([str(p) for p in part_files])
                    .select(
                        ["thscode", "date_ms", "open_price", "high_price", "low_price", "close_price", "volume", "turnover"]
                    )
                    .filter(pl.col("thscode").is_in(query_symbols))
                )
                end_ms_bound: int | None = None
                if end_d is not None:
                    end_ms_bound = int(datetime.combine(end_d, time.max, SHANGHAI).timestamp() * 1000)
                    lf = lf.filter(pl.col("date_ms") <= end_ms_bound)
                raw_daily_df = lf.collect()
                adj_df = load_merged_adjustment_events(
                    hist_dir,
                    symbols=query_symbols,
                    end_ms=end_ms_bound,
                )
                full_bars_df, full_events_df = compute_global_backward_adjusted_bars(
                    raw_daily_df,
                    adj_df,
                    apply_symbol_continuity=apply_symbol_continuity,
                    migration_rules=migration_rules,
                )
                if len(query_symbols) > len(norm_symbols):
                    full_bars_df = full_bars_df.filter(pl.col("symbol").is_in(norm_symbols))
                    full_events_df = full_events_df.filter(pl.col("symbol").is_in(norm_symbols))

        present_syms = set(full_bars_df["symbol"].unique().to_list()) if full_bars_df.height > 0 else set()
        total_symbols = len(present_syms)
        max_loaded_date = str(full_bars_df["trade_date"].max()) if full_bars_df.height > 0 else None
        min_loaded_date = str(full_bars_df["trade_date"].min()) if full_bars_df.height > 0 else None

        if cal_days_from_aux is not None:
            cal_days = cal_days_from_aux
        else:
            cal_days = (
                sorted(str(d) for d in full_bars_df["trade_date"].unique().to_list())
                if full_bars_df.height > 0
                else []
            )
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="缺少离线交易日历 aux/trade_cal，当前以 daily_k 出现日期推断交易日骨架",
                    source="backtest_data_feed",
                )
            )

        eff_start = start_d.isoformat() if start_d is not None else (cal_days[0] if cal_days else "")
        eff_end = end_d.isoformat() if end_d is not None else (cal_days[-1] if cal_days else "")
        trading_days = [d for d in cal_days if eff_start <= d <= eff_end]
        if start_d is not None:
            warmup_start_iso = (start_d - timedelta(days=max(0, int(warmup_calendar_days)))).isoformat()
        else:
            warmup_start_iso = eff_start

        window_bars = (
            full_bars_df.filter(
                (pl.col("trade_date") >= warmup_start_iso) & (pl.col("trade_date") <= eff_end)
            )
            if full_bars_df.height > 0 and eff_end
            else full_bars_df
        )
        window_events = (
            full_events_df.filter(
                (pl.col("effective_trade_date") >= eff_start)
                & (pl.col("effective_trade_date") <= eff_end)
            )
            if full_events_df.height > 0 and eff_end
            else full_events_df
        )

    # 1. 加载可选 stock_list_full (L/D/P) 与名称表
    stock_metadata: dict[str, dict[str, Any]] = {}
    stock_names_source = "none"
    delisted_count = 0
    delisted_method = "bars_disappearance_heuristic"

    sl_full_df = _read_aux("stock_list_full")
    if sl_full_df is not None and sl_full_df.height > 0:
        aux_tables["stock_list_full"] = sl_full_df
        stock_names_source = "aux_stock_list_full"
        delisted_method = "aux_stock_list_full_L_D_P"
        for row in sl_full_df.iter_rows(named=True):
            raw_sym = row.get("symbol")
            if not raw_sym:
                continue
            try:
                sym = normalize_symbol(str(raw_sym))
            except ValueError:
                continue
            status = str(row.get("list_status") or "L").upper()
            delist_d = str(row["delist_date"]) if row.get("delist_date") else None
            stock_metadata[sym] = {
                "symbol": sym,
                "name": str(row["name"]) if row.get("name") else None,
                "industry": row.get("industry"),
                "list_date": str(row["list_date"]) if row.get("list_date") else None,
                "delist_date": delist_d,
                "list_status": status,
            }
            if (status == "D" or delist_d is not None) and sym in present_syms:
                delisted_count += 1
    else:
        gaps.append(
            Gap(
                code="NO_DATA",
                message="缺少含退市股的全量股票列表 aux/stock_list_full（L/D/P），无法做严格上市/退市日 PIT 切片",
                source="backtest_data_feed",
            )
        )
        if allow_last_good_names:
            lg_names = _load_last_good_names(settings)
            if lg_names and any(m.get("name") for m in lg_names.values()):
                stock_metadata = lg_names
                stock_names_source = "last_good_snapshot"
                coverage_warnings.append(
                    "股票名称与 ST 标识回退自静态 last_good/market_snapshot.json，不包含历史 ST 摘帽/戴帽变更与已退市股。"
                )
            else:
                coverage_warnings.append(
                    "本地历史库缺少股票名称（aux/stock_list_full 未回填且快照不含名称），"
                    "启用 exclude_st=True 的策略将诚实标为证据不足，可先回填 stock_list_full 或显式传入 exclude_st=False。"
                )

    if sl_full_df is None:
        if not used_derived_cache:
            assert full_bars_df is not None
            delisted_count = _detect_delisted_from_bars(full_bars_df, max_loaded_date)
        elif max_loaded_date and present_syms:
            if norm_sym_set is None:
                unique_days_le_end = [d for d in all_trade_dates if end_iso is None or d <= end_iso]
            elif sym_unique_days_le_end is not None:
                unique_days_le_end = sym_unique_days_le_end
            else:
                td_df = _scan_cache_years(
                    int(min_loaded_date[:4]) if min_loaded_date else None,
                    end_d.year if end_d is not None else None,
                    cols=["trade_date"],
                    max_td=end_iso,
                    syms=norm_symbols,
                )
                unique_days_le_end = (
                    sorted(str(d) for d in td_df["trade_date"].unique().to_list()) if td_df.height > 0 else []
                )
            if len(unique_days_le_end) < 80:
                delisted_count = 0
            else:
                cutoff_day = unique_days_le_end[-60]
                definitely_gone = 0
                ambiguous_syms: list[str] = []
                for sym in present_syms:
                    fd, ld = symbol_ranges[sym]
                    if ld < cutoff_day:
                        definitely_gone += 1
                    elif fd < cutoff_day and end_iso is not None and ld > end_iso:
                        ambiguous_syms.append(sym)
                if ambiguous_syms and end_iso is not None:
                    if warmup_start_iso and warmup_start_iso <= cutoff_day and eff_end == end_iso and window_bars.height > 0:
                        active_recent = set(
                            window_bars.filter(
                                (pl.col("trade_date") >= cutoff_day) & (pl.col("trade_date") <= end_iso)
                            )["symbol"]
                            .unique()
                            .to_list()
                        )
                    else:
                        recent_df = _scan_cache_years(
                            int(cutoff_day[:4]),
                            int(end_iso[:4]),
                            cols=["symbol"],
                            min_td=cutoff_day,
                            max_td=end_iso,
                            syms=ambiguous_syms,
                        )
                        active_recent = (
                            set(recent_df["symbol"].unique().to_list()) if recent_df.height > 0 else set()
                        )
                    definitely_gone += sum(1 for s in ambiguous_syms if s not in active_recent)
                delisted_count = definitely_gone

    has_delisted = delisted_count > 0
    if not has_delisted:
        coverage_warnings.append(SURVIVORSHIP_BIAS_WARNING)
        disclaimers.append(SURVIVORSHIP_BIAS_WARNING)

    # 3. 挂载可选历史 PIT ST/名称表、申万一级行业表与 price_limits
    aux_st_df = _read_aux("stock_st", filter_symbols=norm_symbols)
    pit_st_present = aux_st_df is not None and aux_st_df.height > 0
    if not pit_st_present and norm_symbols is not None:
        st_paths = _find_aux_parquet_paths(aux_dir, "stock_st")
        if st_paths:
            pit_st_present = pl.scan_parquet([str(p) for p in st_paths]).limit(1).collect().height > 0
    if aux_st_df is not None and aux_st_df.height > 0:
        aux_tables["stock_st"] = aux_st_df
        stock_names_source = (
            f"{stock_names_source}+stock_st" if stock_names_source != "none" else "aux_stock_st"
        )

    aux_sw_df = _read_aux("sw_industry", filter_symbols=norm_symbols)
    if aux_sw_df is not None and aux_sw_df.height > 0:
        aux_tables["sw_industry"] = aux_sw_df

    aux_pl_df = _read_aux("price_limits", min_trade_date=warmup_start_iso, filter_symbols=norm_symbols)
    if aux_pl_df is not None:
        aux_tables["price_limits"] = aux_pl_df
    st_syms = {
        sym
        for sym, meta in stock_metadata.items()
        if meta.get("name") and "ST" in str(meta["name"]).upper()
    }
    list_dates = {
        sym: str(meta["list_date"]).strip()
        for sym, meta in stock_metadata.items()
        if meta.get("list_date") and str(meta["list_date"]).strip()
    }
    window_bars, price_limits_source = _attach_price_limits(
        window_bars,
        aux_pl_df,
        st_syms,
        aux_stock_st_df=aux_st_df,
        pit_st_present=pit_st_present,
        list_dates=list_dates or None,
        trading_calendar=cal_days or None,
    )
    if used_derived_cache and window_bars.height > 0 and not (aux_st_df is not None and aux_st_df.height > 0):
        window_bars = window_bars.sort(["symbol", "trade_date"])

    if price_limits_source != "aux_price_limits":
        coverage_warnings.append(
            "缺少离线涨跌停价 aux/price_limits，涨跌停价已按 A 股板块规则基于前收盘/除权参考价估算"
            "（已按注册制规则对科创板/创业板/主板上市前 5 个交易日及北交所上市首日不设涨跌停，未建模核准制旧新股首日 +44%/-36% 特殊限幅）。"
        )
        if not pit_st_present and st_syms:
            coverage_warnings.append(
                "缺少历史 PIT ST 区间表 aux/stock_st，ST 股 5% 涨跌停估算已回退使用静态股票名称，"
                "可能将现行 ST 标记回溯套用于历史区间；建议回填 aux/stock_st。"
            )

    # 4. 按需加载其余 aux 数据集（financial_ttm 优先挂载事件型 financial_events，同时兼容逐日表），缺失一律显式报 Gap
    for ds_name in requested_aux:
        if ds_name in aux_tables:
            continue
        if ds_name in ("financial_ttm", "financial_events"):
            fe_df = aux_tables.get("financial_events")
            if fe_df is None:
                fe_df = _read_aux("financial_events", filter_symbols=norm_symbols)
                if fe_df is not None and fe_df.height > 0:
                    aux_tables["financial_events"] = fe_df
            ft_df = aux_tables.get("financial_ttm")
            if ft_df is None and ds_name == "financial_ttm":
                ft_df = _read_aux("financial_ttm", min_trade_date=warmup_start_iso, filter_symbols=norm_symbols)
                if ft_df is not None and ft_df.height > 0:
                    aux_tables["financial_ttm"] = ft_df
            has_any_fin = (fe_df is not None and fe_df.height > 0) or (ft_df is not None and ft_df.height > 0)
            if not has_any_fin:
                missing_aux.append(ds_name)
                gaps.append(
                    Gap(
                        code="NO_DATA",
                        message=f"本地历史辅助库缺少 {ds_name}（{aux_dir / ds_name}），回测不会静默填零",
                        source="backtest_data_feed",
                    )
                )
                coverage_warnings.append(f"缺少历史辅助数据集 {ds_name}：涉及该数据的因子或策略条件将诚实标为缺数。")
            continue

        min_td = (
            warmup_start_iso
            if ds_name
            in (
                "daily_metrics",
                "stock_moneyflow",
                "limit_pool",
                "limit_stats",
                "dragon_tiger",
                "margin_trading",
                "block_trades",
            )
            else None
        )
        f_syms = (
            norm_symbols
            if ds_name
            in (
                "daily_metrics",
                "stock_moneyflow",
                "limit_pool",
                "dragon_tiger",
                "margin_trading",
                "block_trades",
                "shareholder_count",
                "top10_holders",
                "holder_trade",
                "equity_pledge",
                "share_float",
            )
            else None
        )
        df = _read_aux(ds_name, min_trade_date=min_td, filter_symbols=f_syms)
        if df is None or df.height == 0:
            missing_aux.append(ds_name)
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message=f"本地历史辅助库缺少 {ds_name}（{aux_dir / ds_name}），回测不会静默填零",
                    source="backtest_data_feed",
                )
            )
            coverage_warnings.append(f"缺少历史辅助数据集 {ds_name}：涉及该数据的因子或策略条件将诚实标为缺数。")
        else:
            aux_tables[ds_name] = df

    active_syms_window = (
        int(
            window_bars.filter(
                (pl.col("trade_date") >= eff_start) & (pl.col("trade_date") <= eff_end)
            )["symbol"].n_unique()
        )
        if window_bars.height > 0 and eff_end
        else 0
    )
    all_loaded_days = [d for d in cal_days if warmup_start_iso <= d <= eff_end]

    coverage = HistoryCoverageReport(
        min_date=min_loaded_date,
        max_date=max_loaded_date,
        trading_days_count=len(trading_days),
        total_symbols=total_symbols,
        active_symbols_in_window=active_syms_window,
        has_delisted_stocks=has_delisted,
        delisted_symbol_count=delisted_count,
        delisted_detection_method=delisted_method,
        aux_datasets_available=tuple(sorted(set(available_aux))),
        aux_datasets_missing=tuple(sorted(set(missing_aux))),
        calendar_source=calendar_source,
        stock_names_source=stock_names_source,
        price_limits_source=price_limits_source,
        gaps=gaps,
        coverage_warnings=coverage_warnings,
        disclaimers=disclaimers,
    )

    panel_symbol_migrations: list[SymbolMigrationRule] = []
    if apply_symbol_continuity and eff_start and eff_end and window_bars.height > 0:
        cand_rules = active_symbol_migrations(eff_start, eff_end, rules=migration_rules)
        if cand_rules:
            cand_syms = list({r.old_symbol for r in cand_rules} | {r.new_symbol for r in cand_rules})
            present_panel_rule_syms = set(
                window_bars.select("symbol")
                .filter(pl.col("symbol").is_in(cand_syms))["symbol"]
                .unique()
                .to_list()
            )
            panel_symbol_migrations = [
                r
                for r in cand_rules
                if r.old_symbol in present_panel_rule_syms or r.new_symbol in present_panel_rule_syms
            ]

    return HistoryPanel(
        bars_df=window_bars,
        events_df=window_events,
        trading_days=trading_days,
        all_loaded_days=all_loaded_days,
        stock_metadata=stock_metadata,
        aux_tables=aux_tables,
        coverage=coverage,
        symbol_migrations=panel_symbol_migrations,
    )


def extract_corp_action_events(events_df: Any) -> dict[str, list[tuple[CorporateActionEvent, float | None]]]:
    """将对齐交易日后的除权事件表转为 `{effective_trade_date: [(CorporateActionEvent, prev_close), ...]}`。"""
    by_day: dict[str, list[tuple[CorporateActionEvent, float | None]]] = {}
    if events_df is None or events_df.height == 0:
        return by_day
    for row in events_df.iter_rows(named=True):
        eff_day = str(row["effective_trade_date"])
        ev = CorporateActionEvent(
            symbol=str(row["symbol"]),
            ex_date=str(row["ex_date"]),
            dividend_per_share=float(row.get("dividend_per_share") or 0.0),
            per_share_bonus=float(row.get("per_share_bonus") or 0.0),
            allotment_ratio=float(row.get("allotment_ratio") or 0.0),
            allotment_price=float(row.get("allotment_price") or 0.0),
        )
        prev_c = float(row["prev_close"]) if row.get("prev_close") is not None else None
        by_day.setdefault(eff_day, []).append((ev, prev_c))
    return by_day


def compute_pead_accel_columns(ev_clean: Any) -> Any:
    """严格按报告期先后因果为已单调去重的财务事件表附加无偏跨期原始字段（绝不跨未来、绝不自比、绝不截尾）。

    分层边界约束：
    - 回测核只负责提供无偏原始本期与 `prev_*` 跨期基础字段（`prev_report_period`、
      `prev_deducted_profit_ttm`、`prev_revenue_yoy`、`prev_roe_ttm`、`prev_earnings_cash_content_ttm`），
      禁止再硬编码新的因子级截尾公式或策略口径；
    - `pead_profit_accel` / `pead_rev_accel` 仅作为历史向后兼容衍生字段保留，
      新公开或私人 PEAD/景气进攻因子一律在因子层基于原始字段自主编写。
    """
    import polars as pl

    if ev_clean is None:
        return ev_clean
    if ev_clean.height == 0:
        return ev_clean.with_columns(
            pl.Series("prev_report_period", [], dtype=pl.String),
            pl.Series("prev_deducted_profit_ttm", [], dtype=pl.Float64),
            pl.Series("prev_revenue_yoy", [], dtype=pl.Float64),
            pl.Series("prev_roe_ttm", [], dtype=pl.Float64),
            pl.Series("prev_earnings_cash_content_ttm", [], dtype=pl.Float64),
            pl.Series("pead_profit_accel", [], dtype=pl.Float64),
            pl.Series("pead_rev_accel", [], dtype=pl.Float64),
        )

    def _clean_opt_float(val: Any) -> float | None:
        if val is None:
            return None
        fv = float(val)
        return fv if math.isfinite(fv) else None

    cols = set(ev_clean.columns)
    sel_exprs = [
        pl.col("symbol"),
        pl.col("report_period"),
        pl.col("effective_date"),
        pl.col("ttm_effective_date"),
        pl.col("deducted_profit_ttm")
        if "deducted_profit_ttm" in cols
        else pl.lit(None, dtype=pl.Float64).alias("deducted_profit_ttm"),
        pl.col("revenue_yoy")
        if "revenue_yoy" in cols
        else pl.lit(None, dtype=pl.Float64).alias("revenue_yoy"),
        pl.col("roe_ttm")
        if "roe_ttm" in cols
        else pl.lit(None, dtype=pl.Float64).alias("roe_ttm"),
        pl.col("earnings_cash_content_ttm")
        if "earnings_cash_content_ttm" in cols
        else pl.lit(None, dtype=pl.Float64).alias("earnings_cash_content_ttm"),
    ]

    prev_rps: list[str | None] = []
    prev_dps: list[float | None] = []
    prev_revs: list[float | None] = []
    prev_roes: list[float | None] = []
    prev_cashes: list[float | None] = []
    p_accels: list[float | None] = []
    r_accels: list[float | None] = []
    cur_sym: str | None = None
    last_rp = ""
    last_dp: float | None = None
    last_rev: float | None = None
    last_roe: float | None = None
    last_cash: float | None = None
    last_unlock = ""
    prev_rp = ""
    prev_dp: float | None = None
    prev_rev: float | None = None
    prev_roe: float | None = None
    prev_cash: float | None = None
    prev_unlock = ""
    for sym_v, rp_v, eff_v, ttm_eff_v, dp_v, rev_v, roe_v, cash_v in ev_clean.select(sel_exprs).iter_rows():
        if sym_v != cur_sym:
            cur_sym = sym_v
            last_rp = ""
            last_dp = None
            last_rev = None
            last_roe = None
            last_cash = None
            last_unlock = ""
            prev_rp = ""
            prev_dp = None
            prev_rev = None
            prev_roe = None
            prev_cash = None
            prev_unlock = ""
        rp_s = str(rp_v or "")
        cur_unlock = max(str(eff_v or ""), str(ttm_eff_v or "")) if ttm_eff_v else ""
        if rp_s > last_rp:
            prev_rp, prev_dp, prev_rev, prev_roe, prev_cash, prev_unlock = (
                last_rp,
                last_dp,
                last_rev,
                last_roe,
                last_cash,
                last_unlock,
            )
        is_same = rp_s == last_rp
        ref_rp = prev_rp if is_same else last_rp
        ref_dp = prev_dp if is_same else last_dp
        ref_rev = prev_rev if is_same else last_rev
        ref_roe = prev_roe if is_same else last_roe
        ref_cash = prev_cash if is_same else last_cash
        ref_unlock = prev_unlock if is_same else last_unlock

        pa_val: float | None = None
        ra_val: float | None = None
        out_rp: str | None = None
        out_dp: float | None = None
        out_rev: float | None = None
        out_roe: float | None = None
        out_cash: float | None = None
        if cur_unlock and ref_rp and rp_s > ref_rp and ref_unlock and ref_unlock <= cur_unlock:
            out_rp = ref_rp
            out_dp = _clean_opt_float(ref_dp)
            out_rev = _clean_opt_float(ref_rev)
            out_roe = _clean_opt_float(ref_roe)
            out_cash = _clean_opt_float(ref_cash)
            # 历史向后兼容衍生字段（含截尾阈值；数据层与回测核不再新增因子级公式）
            if dp_v is not None and ref_dp is not None and abs(float(ref_dp)) > 1e5:
                raw_pa = (float(dp_v) - float(ref_dp)) / abs(float(ref_dp)) * 100.0
                if math.isfinite(raw_pa):
                    pa_val = round(max(-200.0, min(500.0, raw_pa)), 4)
            if rev_v is not None and ref_rev is not None:
                raw_ra = float(rev_v) - float(ref_rev)
                if math.isfinite(raw_ra):
                    ra_val = round(max(-200.0, min(200.0, raw_ra)), 4)
        prev_rps.append(out_rp)
        prev_dps.append(out_dp)
        prev_revs.append(out_rev)
        prev_roes.append(out_roe)
        prev_cashes.append(out_cash)
        p_accels.append(pa_val)
        r_accels.append(ra_val)
        if cur_unlock:
            last_rp = rp_s
            last_dp = _clean_opt_float(dp_v)
            last_rev = _clean_opt_float(rev_v)
            last_roe = _clean_opt_float(roe_v)
            last_cash = _clean_opt_float(cash_v)
            last_unlock = cur_unlock

    return ev_clean.with_columns(
        pl.Series("prev_report_period", prev_rps, dtype=pl.String),
        pl.Series("prev_deducted_profit_ttm", prev_dps, dtype=pl.Float64),
        pl.Series("prev_revenue_yoy", prev_revs, dtype=pl.Float64),
        pl.Series("prev_roe_ttm", prev_roes, dtype=pl.Float64),
        pl.Series("prev_earnings_cash_content_ttm", prev_cashes, dtype=pl.Float64),
        pl.Series("pead_profit_accel", p_accels, dtype=pl.Float64),
        pl.Series("pead_rev_accel", r_accels, dtype=pl.Float64),
    )


def _build_group_slices(df: Any, key_col: str) -> tuple[list[str], dict[str, tuple[int, int]]]:
    """基于已按 key_col 升序排列的 Polars DataFrame 向量化构建 (offset, length) 切片索引。"""
    if df is None or df.height == 0:
        return [], {}
    counts = df.group_by(key_col, maintain_order=True).len()
    keys: list[str] = []
    slices: dict[str, tuple[int, int]] = {}
    offset = 0
    for k, length in counts.iter_rows():
        ks = str(k)
        n = int(length)
        keys.append(ks)
        slices[ks] = (offset, n)
        offset += n
    return keys, slices


class _LazyMapping(Mapping[str, Any]):
    """只读惰性映射视图，按需切片物化单个键，避免在初始化时全量展开百万行 Python 字典。"""

    __slots__ = ("_keys", "_getter")

    def __init__(self, keys: Mapping[str, Any] | Sequence[str], getter: Callable[[str], Any]) -> None:
        self._keys = keys
        self._getter = getter

    def __getitem__(self, key: str) -> Any:
        if key not in self._keys:
            raise KeyError(key)
        return self._getter(key)

    def __contains__(self, key: object) -> bool:
        return key in self._keys

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


class _ColumnarDayTable:
    """按交易日排序的 Polars 切片表 + 有界 LRU 按日字典缓存（消除千万行 eager dict 展开）。"""

    def __init__(
        self,
        df: Any,
        *,
        secondary_col: str | None = None,
        cache_max: int = 32,
    ) -> None:
        import polars as pl

        sort_cols = ["trade_date"]
        if secondary_col and secondary_col in df.columns:
            sort_cols.append(secondary_col)
        work = df
        if work.schema["trade_date"] != pl.String:
            work = work.with_columns(pl.col("trade_date").cast(pl.String))
        self.df = work.sort(sort_cols)
        self.days, self.day_slices = _build_group_slices(self.df, "trade_date")
        self.has_symbol = "symbol" in self.df.columns
        self.has_board_code = "board_code" in self.df.columns
        self._cache_max = max(1, int(cache_max))
        self._day_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    def has_day(self, td: str) -> bool:
        return td in self.day_slices

    def get_day(
        self,
        td: str,
        *,
        sym_filter: list[str] | None = None,
        copy_rows: bool = False,
    ) -> list[dict[str, Any]]:
        import polars as pl

        sl = self.day_slices.get(td)
        if sl is None:
            return []
        if sym_filter is None:
            cached = self._day_cache.get(td)
            if cached is not None:
                self._day_cache.move_to_end(td)
                return [dict(r) for r in cached] if copy_rows else list(cached)
            rows = self.df.slice(sl[0], sl[1]).to_dicts()
            if len(self._day_cache) >= self._cache_max:
                self._day_cache.popitem(last=False)
            self._day_cache[td] = rows
            return [dict(r) for r in rows] if copy_rows else list(rows)

        sub = self.df.slice(sl[0], sl[1])
        if self.has_symbol:
            sub = sub.filter(pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().is_in(sym_filter))
        elif self.has_board_code:
            sub = sub.filter(
                pl.col("board_code").cast(pl.String).str.strip_chars().str.to_uppercase().is_in(sym_filter)
            )
        return sub.to_dicts()

    def get_range(
        self,
        start_iso: str,
        end_iso: str,
        *,
        sym_filter: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        import polars as pl

        if not self.days or start_iso > end_iso:
            return []
        lo = bisect_left(self.days, start_iso)
        hi = bisect_right(self.days, end_iso)
        if lo >= hi:
            return []
        first_off = self.day_slices[self.days[lo]][0]
        last_off, last_len = self.day_slices[self.days[hi - 1]]
        sub = self.df.slice(first_off, last_off + last_len - first_off)
        if sym_filter is not None:
            if self.has_symbol:
                sub = sub.filter(
                    pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().is_in(sym_filter)
                )
            elif self.has_board_code:
                sub = sub.filter(
                    pl.col("board_code").cast(pl.String).str.strip_chars().str.to_uppercase().is_in(sym_filter)
                )
        return sub.to_dicts()


class PITMemoryFetcher:
    """严格 PIT 防未来函数内存数据供给器（列式低内存存储 + 有界 LRU 缓存）。

    核心红线：
    1. 拦截任何 `> current_date` 的日期参数（抛出 `FutureDataLeakError`）；
    2. 在 `open` 撮合模式的 `confirm`/`exit` 阶段隐藏当日 `high/low/close`，防止盘中未来函数；
    3. 对 `auction_snapshot` 永不伪造历史竞价数据；对缺失辅助数据集显式返回 `Gap(NO_DATA)`。
    """

    _DAY_BAR_CACHE_MAX = 64
    _SINGLE_BAR_CACHE_MAX = 8192
    _SYM_ACTIVE_CACHE_MAX = 256
    _ROLLING_WINDOW_MAX_DAYS = 160
    _SW_DAY_CACHE_MAX = 16
    _STOCK_LIST_DAY_CACHE_MAX = 16
    _BB_CODE_CACHE_MAX = 64

    def __init__(
        self,
        panel: HistoryPanel,
        *,
        execution_price_mode: str = "open",
        strict_future_error: bool = True,
        apply_symbol_continuity: bool = True,
    ) -> None:
        import polars as pl

        if execution_price_mode not in ("open", "close"):
            raise ValueError(f"execution_price_mode 必须为 'open' 或 'close': {execution_price_mode!r}")
        self.panel = panel
        self.execution_price_mode = execution_price_mode
        self.strict_future_error = strict_future_error
        self._apply_symbol_continuity = bool(apply_symbol_continuity)
        self.current_date: str = panel.trading_days[0] if panel.trading_days else ""
        self.stage: str = "draft"
        self.future_leak_attempts: int = 0
        self.readonly_backtest_views: bool = True

        self._migration_new_min_date: dict[str, str] = {}
        self._migration_old_end_date: dict[str, str] = {}
        if self._apply_symbol_continuity:
            for rule in (*VERIFIED_SYMBOL_MIGRATIONS, *tuple(panel.symbol_migrations or ())):
                self._migration_new_min_date[rule.new_symbol] = rule.effective_date
                self._migration_old_end_date[rule.old_symbol] = rule.effective_date
        self._restatement_cooldown_cache: dict[int, dict[str, list[tuple[str, str]]]] = {}

        # 列式紧凑存储日线（零启动期百万行 Python dict 展开），按标的/按日期切片 + 有界 LRU 缓存
        self._bars_by_sym_df: Any | None = None
        self._bars_by_day_df: Any | None = None
        self._bars_by_day_sym_col: Any | None = None
        self._bar_sym_slices: dict[str, tuple[int, int]] = {}
        self._active_sym_slices: dict[str, tuple[int, int]] = {}
        self._bar_days: list[str] = []
        self._bar_day_slices: dict[str, tuple[int, int]] = {}
        self._first_bar_date: dict[str, str] = {}
        self._last_bar_date: dict[str, str] = {}

        self._day_bar_cache: OrderedDict[str, dict[str, dict[str, Any]]] = OrderedDict()
        self._day_active_bars_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._single_bar_cache: OrderedDict[tuple[str, str], dict[str, Any] | None] = OrderedDict()
        self._sym_active_cache: OrderedDict[str, tuple[list[str], list[dict[str, Any]]]] = OrderedDict()
        self._sym_all_cache: OrderedDict[str, tuple[list[str], list[dict[str, Any]]]] = OrderedDict()
        self._win_lo: int = -1
        self._win_hi: int = -1
        self._win_bars_by_sym: dict[str, list[dict[str, Any]]] = {}

        if panel.bars_df is not None and panel.bars_df.height > 0:
            raw_b = panel.bars_df
            col_set = set(raw_b.columns)
            sel_exprs: list[Any] = [
                pl.col("symbol").cast(pl.String),
                pl.col("trade_date").cast(pl.String),
            ]
            for c in (
                "open",
                "high",
                "low",
                "close",
                "prev_close",
                "volume",
                "amount",
                "pct_change",
                "adj_factor",
                "limit_up",
                "limit_down",
            ):
                if c in col_set:
                    sel_exprs.append(pl.col(c))
                else:
                    sel_exprs.append(pl.lit(None, dtype=pl.Float64).alias(c))
            if "suspended" in col_set:
                sel_exprs.append(pl.col("suspended").cast(pl.Boolean).fill_null(False).alias("suspended"))
            else:
                sel_exprs.append(pl.lit(False, dtype=pl.Boolean).alias("suspended"))

            norm_b = raw_b.select(sel_exprs)
            # 若输入未按 ["symbol", "trade_date"] 有序则排序；load_history_panel 默认已有序
            is_sym_sorted = bool(
                norm_b.select(
                    (
                        (pl.col("symbol") > pl.col("symbol").shift(1))
                        | (
                            (pl.col("symbol") == pl.col("symbol").shift(1))
                            & (pl.col("trade_date") >= pl.col("trade_date").shift(1))
                        )
                    )
                    .fill_null(True)
                    .all()
                ).item()
            )
            self._bars_by_sym_df = norm_b if is_sym_sorted else norm_b.sort(["symbol", "trade_date"])

            sym_agg = self._bars_by_sym_df.group_by("symbol", maintain_order=True).agg(
                pl.len().alias("_n"),
                pl.col("trade_date").first().alias("_first_d"),
                pl.col("trade_date").last().alias("_last_d"),
                (~pl.col("suspended")).any().alias("_has_active"),
            )
            offset = 0
            for sym_v, n_v, first_d, last_d, has_act in sym_agg.iter_rows():
                s_str = str(sym_v)
                n_int = int(n_v)
                sl = (offset, n_int)
                self._bar_sym_slices[s_str] = sl
                if has_act:
                    self._active_sym_slices[s_str] = sl
                self._first_bar_date[s_str] = str(first_d)
                self._last_bar_date[s_str] = str(last_d)
                offset += n_int

            self._bars_by_day_df = self._bars_by_sym_df.sort(["trade_date", "symbol"])
            self._bars_by_day_sym_col = self._bars_by_day_df["symbol"]
            self._bar_days, self._bar_day_slices = _build_group_slices(self._bars_by_day_df, "trade_date")

        # 预排序 stock_metadata 与额外标的，避免每日 _pit_stock_list_records 重复排序
        self._sorted_stock_meta: list[tuple[str, dict[str, Any]]] = (
            sorted(panel.stock_metadata.items()) if panel.stock_metadata else []
        )
        meta_keys = set(panel.stock_metadata) if panel.stock_metadata else set()
        self._extra_bar_syms: list[str] = sorted(s for s in self._first_bar_date if s not in meta_keys)

        # 预构建辅助数据集索引：重型截面表均使用 Polars 列式切片 + 有界 LRU 缓存
        self._aux_by_day: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self._aux_columnar: dict[str, _ColumnarDayTable] = {}
        self._aux_static: dict[str, list[dict[str, Any]]] = {}
        self._cl_days: list[str] = []
        self._cm_days: list[str] = []
        self._cm_by_day_board: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self._cm_by_day_sym: dict[str, dict[str, list[dict[str, Any]]]] = {}

        # 列式 board_index_bars（按日切片 + 按板块代码切片 + 有界 LRU）
        self._bb_by_day: _ColumnarDayTable | None = None
        self._bb_by_code_df: Any | None = None
        self._bb_code_slices: dict[str, tuple[int, int]] = {}
        self._bb_code_cache: OrderedDict[str, tuple[list[str], list[dict[str, Any]]]] = OrderedDict()

        # PIT stock_st: symbol -> (sorted start_dates, entries)
        self._st_starts: dict[str, list[str]] = {}
        self._st_entries: dict[str, list[tuple[str, str | None, str, bool, bool, bool]]] = {}

        # PIT sw_industry: symbol -> [(in_date, out_date, industry_code, industry_name), ...]
        self._sw_by_sym: dict[str, list[tuple[str, str | None, str, str]]] = {}
        self._sw_sorted_syms: list[str] = []
        self._sw_day_cache: OrderedDict[str, dict[str, dict[str, Any]]] = OrderedDict()
        self._stock_list_day_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

        # Event-based PIT financial_events: 列式 Polars 索引 + 增量推进游标（<0.2s 初始化、零 34 万 Python 元组）
        self._fin_ev_df: Any | None = None
        self._fin_eff_days: list[str] = []
        self._fin_eff_slices: dict[str, tuple[int, int]] = {}
        self._fin_cursor_td: str = ""
        self._fin_cursor_idx: int = 0
        self._fin_cursor_raw: dict[str, dict[str, Any]] = {}
        self._fin_cursor_view: dict[str, dict[str, Any]] = {}
        self._fin_pending_ttm: dict[str, str] = {}
        self._fin_sorted_syms_cache: list[str] | None = None
        self._fin_day_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

        # Compact daily_metrics Polars slice index + 32-day LRU cache
        self._dm_table: _ColumnarDayTable | None = None
        self._dm_df: Any | None = None
        self._pl_table: _ColumnarDayTable | None = None

        # 沪深港通南北向资金流（按日索引，支持 range 与 by_date）
        self._mutual_flow_days: dict[str, list[str]] = {}
        self._mutual_flow_by_day: dict[str, dict[str, dict[str, Any]]] = {}

        # 事件型股东筹码 5 表 PIT 索引
        self._sh_count_by_sym: dict[str, list[tuple[str, str, int | None]]] = {}
        self._sh_count_cache: OrderedDict[tuple[str, int], list[dict[str, Any]]] = OrderedDict()
        self._top10_by_scope_sym: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self._top10_cache: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
        self._ht_ev_df: Any | None = None
        self._ht_ann_days: list[str] = []
        self._ht_ann_slices: dict[str, tuple[int, int]] = {}
        self._ht_cache: OrderedDict[tuple[str, int], list[dict[str, Any]]] = OrderedDict()
        self._ep_df: Any | None = None
        self._ep_end_dates: list[str] = []
        self._ep_end_slices: dict[str, tuple[int, int]] = {}
        self._ep_eff_by_end: dict[str, str] = {}
        self._ep_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._sf_ev_df: Any | None = None
        self._sf_float_days: list[str] = []
        self._sf_float_slices: dict[str, tuple[int, int]] = {}
        self._sf_cache: OrderedDict[tuple[str, int], list[dict[str, Any]]] = OrderedDict()

        for ds_name, df in panel.aux_tables.items():
            if ds_name in ("stock_list_full", "trade_cal") or df is None or df.height == 0:
                continue
            if ds_name == "stock_st":
                st_raw: dict[str, list[tuple[str, str | None, str, bool, bool, bool]]] = {}
                for row in df.iter_rows(named=True):
                    raw_sym = row.get("symbol")
                    sd = row.get("start_date")
                    if not raw_sym or not sd:
                        continue
                    try:
                        sym = normalize_symbol(str(raw_sym))
                    except ValueError:
                        continue
                    ed_raw = row.get("end_date")
                    ed = str(ed_raw) if ed_raw is not None and str(ed_raw).strip() else None
                    st_raw.setdefault(sym, []).append(
                        (
                            str(sd),
                            ed,
                            str(row.get("name") or ""),
                            bool(row.get("is_st", False)),
                            bool(row.get("is_delisting_period", False)),
                            bool(row.get("is_risk_warning", False)),
                        )
                    )
                for sym, items in st_raw.items():
                    items.sort(key=lambda x: (x[0], x[1] or "9999-12-31"))
                    self._st_entries[sym] = items
                    self._st_starts[sym] = [x[0] for x in items]
                continue
            if ds_name == "sw_industry":
                for row in df.iter_rows(named=True):
                    raw_sym = row.get("symbol")
                    in_d = row.get("in_date")
                    code = row.get("industry_code")
                    if not raw_sym or not in_d or not code:
                        continue
                    try:
                        sym = normalize_symbol(str(raw_sym))
                    except ValueError:
                        continue
                    out_raw = row.get("out_date")
                    out_d = str(out_raw) if out_raw is not None and str(out_raw).strip() else None
                    self._sw_by_sym.setdefault(sym, []).append(
                        (
                            str(in_d),
                            out_d,
                            str(code).strip().upper(),
                            str(row.get("industry_name") or "").strip(),
                        )
                    )
                self._sw_sorted_syms = sorted(self._sw_by_sym)
                continue
            if ds_name == "financial_events":
                self._index_financial_events(df)
                continue
            if ds_name == "shareholder_count" and "trade_date" not in df.columns:
                self._index_shareholder_count_events(df)
                continue
            if ds_name == "top10_holders" and "trade_date" not in df.columns:
                self._index_top10_holders_events(df)
                continue
            if ds_name == "holder_trade" and "trade_date" not in df.columns:
                self._index_holder_trade_events(df)
                continue
            if ds_name == "equity_pledge" and "trade_date" not in df.columns:
                self._index_equity_pledge_events(df)
                continue
            if ds_name == "share_float" and "trade_date" not in df.columns:
                self._index_share_float_events(df)
                continue
            if ds_name in ("northbound_flow", "southbound_flow") and "trade_date" in df.columns:
                mf_map: dict[str, dict[str, Any]] = {}
                for row in df.iter_rows(named=True):
                    td_s = str(row.get("trade_date") or "").strip()
                    if td_s:
                        item = dict(row)
                        item["trade_date"] = td_s
                        mf_map[td_s] = item
                self._mutual_flow_by_day[ds_name] = mf_map
                self._mutual_flow_days[ds_name] = sorted(mf_map)
                continue
            if ds_name == "daily_metrics" and "trade_date" in df.columns:
                self._dm_table = _ColumnarDayTable(df, secondary_col="symbol", cache_max=32)
                self._dm_df = self._dm_table.df
                continue
            if ds_name == "price_limits" and "trade_date" in df.columns:
                self._pl_table = _ColumnarDayTable(df, secondary_col="symbol", cache_max=32)
                continue
            if ds_name in ("stock_moneyflow", "dragon_tiger", "margin_trading", "block_trades") and "trade_date" in df.columns:
                self._aux_columnar[ds_name] = _ColumnarDayTable(df, secondary_col="symbol", cache_max=32)
                continue
            if ds_name == "board_index_bars" and "trade_date" in df.columns:
                bb_work = df
                if bb_work.schema["trade_date"] != pl.String:
                    bb_work = bb_work.with_columns(pl.col("trade_date").cast(pl.String))
                self._bb_by_day = _ColumnarDayTable(bb_work, secondary_col="board_code", cache_max=32)
                if "board_code" in bb_work.columns:
                    bb_keyed = (
                        bb_work.with_columns(
                            pl.col("board_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("_bc_key")
                        )
                        .filter(pl.col("_bc_key").is_not_null() & (pl.col("_bc_key") != ""))
                        .sort(["_bc_key", "trade_date"])
                    )
                    _, self._bb_code_slices = _build_group_slices(bb_keyed, "_bc_key")
                    self._bb_by_code_df = bb_keyed.drop("_bc_key")
                continue
            if "trade_date" in df.columns:
                by_d: dict[str, list[dict[str, Any]]] = {}
                if ds_name == "concept_members":
                    for row in df.iter_rows(named=True):
                        td = str(row["trade_date"])
                        item = dict(row)
                        bc = str(item.get("board_code") or "").strip().upper()
                        sym = str(item.get("symbol") or "").strip().upper()
                        if bc:
                            self._cm_by_day_board.setdefault(td, {}).setdefault(bc, []).append(item)
                        if sym:
                            self._cm_by_day_sym.setdefault(td, {}).setdefault(sym, []).append(item)
                    self._cm_days = sorted(set(self._cm_by_day_board.keys()) | set(self._cm_by_day_sym.keys()))
                    continue
                for row in df.iter_rows(named=True):
                    td = str(row["trade_date"])
                    by_d.setdefault(td, []).append(dict(row))
                self._aux_by_day[ds_name] = by_d
                if ds_name == "concept_list":
                    self._cl_days = sorted(by_d.keys())
            else:
                self._aux_static[ds_name] = [dict(row) for row in df.iter_rows(named=True)]

        self._cal_days = list(panel.all_loaded_days)
        self._cal_idx = {d: i for i, d in enumerate(self._cal_days)}

    # 向后兼容惰性只读映射属性（零启动内存开销，按需切片单标的/单日）
    @property
    def _sym_active_dates(self) -> Mapping[str, list[str]]:
        return _LazyMapping(self._active_sym_slices, lambda sym: self._get_sym_active_pair(sym)[0])

    @property
    def _sym_active_bars(self) -> Mapping[str, list[dict[str, Any]]]:
        return _LazyMapping(self._active_sym_slices, lambda sym: self._get_sym_active_pair(sym)[1])

    @property
    def _sym_dates(self) -> Mapping[str, list[str]]:
        return _LazyMapping(self._bar_sym_slices, lambda sym: self._get_sym_all_pair(sym)[0])

    @property
    def _sym_bars(self) -> Mapping[str, list[dict[str, Any]]]:
        return _LazyMapping(self._bar_sym_slices, lambda sym: self._get_sym_all_pair(sym)[1])

    @property
    def _bar_by_day_sym(self) -> Mapping[str, dict[str, dict[str, Any]]]:
        return _LazyMapping(self._bar_day_slices, self._get_day_bars_map)

    def _get_day_bars_map(self, trading_day: str) -> dict[str, dict[str, Any]]:
        cached = self._day_bar_cache.get(trading_day)
        if cached is not None:
            self._day_bar_cache.move_to_end(trading_day)
            return cached
        sl = self._bar_day_slices.get(trading_day)
        if sl is None or self._bars_by_day_df is None:
            return {}
        day_rows = self._bars_by_day_df.slice(sl[0], sl[1]).to_dicts()
        day_map = {str(r["symbol"]): r for r in day_rows}
        if len(self._day_bar_cache) >= self._DAY_BAR_CACHE_MAX:
            self._day_bar_cache.popitem(last=False)
        self._day_bar_cache[trading_day] = day_map
        return day_map

    def _get_day_active_bars(self, trading_day: str) -> list[dict[str, Any]]:
        import polars as pl

        cached = self._day_active_bars_cache.get(trading_day)
        if cached is not None:
            self._day_active_bars_cache.move_to_end(trading_day)
            return cached
        day_map = self._day_bar_cache.get(trading_day)
        if day_map is not None:
            rows = [b for b in day_map.values() if not b["suspended"]]
        else:
            sl = self._bar_day_slices.get(trading_day)
            if sl is None or self._bars_by_day_df is None:
                return []
            rows = self._bars_by_day_df.slice(sl[0], sl[1]).filter(~pl.col("suspended")).to_dicts()
        if len(self._day_active_bars_cache) >= self._DAY_BAR_CACHE_MAX:
            self._day_active_bars_cache.popitem(last=False)
        self._day_active_bars_cache[trading_day] = rows
        return rows

    def _get_sym_active_pair(self, sym: str) -> tuple[list[str], list[dict[str, Any]]]:
        import polars as pl

        cached = self._sym_active_cache.get(sym)
        if cached is not None:
            self._sym_active_cache.move_to_end(sym)
            return cached
        sl = self._active_sym_slices.get(sym)
        if sl is None or self._bars_by_sym_df is None:
            return [], []
        sub = self._bars_by_sym_df.slice(sl[0], sl[1]).filter(~pl.col("suspended"))
        bars = sub.to_dicts()
        dates = [str(b["trade_date"]) for b in bars]
        pair = (dates, bars)
        if len(self._sym_active_cache) >= self._SYM_ACTIVE_CACHE_MAX:
            self._sym_active_cache.popitem(last=False)
        self._sym_active_cache[sym] = pair
        return pair

    def _get_sym_all_pair(self, sym: str) -> tuple[list[str], list[dict[str, Any]]]:
        cached = self._sym_all_cache.get(sym)
        if cached is not None:
            self._sym_all_cache.move_to_end(sym)
            return cached
        sl = self._bar_sym_slices.get(sym)
        if sl is None or self._bars_by_sym_df is None:
            return [], []
        bars = self._bars_by_sym_df.slice(sl[0], sl[1]).to_dicts()
        dates = [str(b["trade_date"]) for b in bars]
        pair = (dates, bars)
        if len(self._sym_all_cache) >= self._SYM_ACTIVE_CACHE_MAX:
            self._sym_all_cache.popitem(last=False)
        self._sym_all_cache[sym] = pair
        return pair

    def _get_bb_code_pair(self, board_code: str) -> tuple[list[str], list[dict[str, Any]]]:
        cached = self._bb_code_cache.get(board_code)
        if cached is not None:
            self._bb_code_cache.move_to_end(board_code)
            return cached
        sl = self._bb_code_slices.get(board_code)
        if sl is None or self._bb_by_code_df is None:
            return [], []
        rows = self._bb_by_code_df.slice(sl[0], sl[1]).to_dicts()
        dates = [str(r["trade_date"]) for r in rows]
        pair = (dates, rows)
        if len(self._bb_code_cache) >= self._BB_CODE_CACHE_MAX:
            self._bb_code_cache.popitem(last=False)
        self._bb_code_cache[board_code] = pair
        return pair

    _FIN_TTM_FIELDS: tuple[str, ...] = (
        "prev_report_period",
        "deducted_profit_ttm",
        "prev_deducted_profit_ttm",
        "net_profit_attr_p_ttm",
        "revenue_ttm",
        "ocf_ttm",
        "roe_ttm",
        "prev_roe_ttm",
        "revenue_yoy",
        "prev_revenue_yoy",
        "earnings_cash_content_ttm",
        "prev_earnings_cash_content_ttm",
        # 历史向后兼容衍生字段（数据层与回测核不再新增因子级公式）
        "pead_profit_accel",
        "pead_rev_accel",
    )

    def _index_financial_events(self, df: Any) -> None:
        """在 Polars 中向量化排序/单调去重后保留列式有效日索引（零全表 Python 对象展开）。"""
        import polars as pl

        if df is None or df.height == 0 or "symbol" not in df.columns:
            return

        cols = set(df.columns)
        work = df.filter(pl.col("symbol").is_not_null())
        if work.height == 0:
            return

        if work.schema["symbol"] != pl.String:
            work = work.with_columns(pl.col("symbol").cast(pl.String))

        raw_syms = work["symbol"].unique().to_list()
        sym_map: dict[str, str] = {}
        needs_map = False
        for rs in raw_syms:
            s_str = str(rs)
            if not s_str:
                needs_map = True
                continue
            try:
                ns = normalize_symbol(s_str)
            except ValueError:
                needs_map = True
                continue
            if ns != s_str:
                needs_map = True
            sym_map[s_str] = ns

        if needs_map:
            if not sym_map:
                return
            work = work.with_columns(
                pl.col("symbol").replace_strict(sym_map, default=None, return_dtype=pl.String).alias("symbol")
            ).filter(pl.col("symbol").is_not_null())
            if work.height == 0:
                return

        def _non_blank_str(col_name: str) -> Any:
            if col_name not in cols:
                return pl.lit(None, dtype=pl.String)
            s = pl.col(col_name).cast(pl.String)
            return pl.when(s.is_not_null() & (s.str.strip_chars() != "")).then(s).otherwise(None)

        float_cols = (
            "deducted_profit_ttm",
            "net_profit_attr_p_ttm",
            "revenue_ttm",
            "ocf_ttm",
            "equity_attr_p",
            "roe_ttm",
            "revenue_yoy",
            "debt_to_assets",
            "earnings_cash_content_ttm",
        )
        select_exprs: list[Any] = [
            pl.col("symbol"),
            _non_blank_str("ann_date").alias("_raw_ann"),
            _non_blank_str("public_date").alias("_raw_pub"),
            _non_blank_str("f_ann_date").alias("_raw_f_ann"),
            _non_blank_str("effective_date").alias("_raw_eff"),
            (
                pl.col("report_period").cast(pl.String).fill_null("")
                if "report_period" in cols
                else pl.lit("", dtype=pl.String)
            ).alias("_rp"),
            _non_blank_str("ttm_effective_date").alias("_ttm_eff"),
        ]
        for fc in float_cols:
            if fc in cols:
                select_exprs.append(pl.col(fc).cast(pl.Float64).alias(fc))
            else:
                select_exprs.append(pl.lit(None, dtype=pl.Float64).alias(fc))

        ev_clean = (
            work.select(select_exprs)
            .with_columns(
                pl.coalesce([pl.col("_raw_ann"), pl.col("_raw_pub"), pl.col("_raw_f_ann")]).alias("_ann_iso")
            )
            .filter(pl.col("_ann_iso").is_not_null())
            .with_columns(
                pl.coalesce([pl.col("_raw_pub"), pl.col("_raw_f_ann"), pl.col("_ann_iso")]).alias("_pub_iso")
            )
            .with_columns(
                pl.max_horizontal([pl.col("_ann_iso"), pl.col("_pub_iso"), pl.col("_raw_f_ann")]).alias("_min_ann")
            )
            .with_columns(
                pl.when(pl.col("_raw_eff").is_null() | (pl.col("_raw_eff") <= pl.col("_min_ann")))
                .then(
                    (pl.col("_min_ann").str.to_date("%Y-%m-%d") + pl.duration(days=1)).dt.strftime("%Y-%m-%d")
                )
                .otherwise(pl.col("_raw_eff"))
                .alias("_eff_iso")
            )
            .sort(["symbol", "_eff_iso", "_rp", "_min_ann"])
            .with_columns(pl.col("_rp").cum_max().over("symbol").alias("_cum_max_rp"))
            .filter((pl.col("_rp") == "") | (pl.col("_rp") >= pl.col("_cum_max_rp")))
            .unique(subset=["symbol", "_eff_iso"], keep="last", maintain_order=True)
            .select(
                [
                    pl.col("symbol"),
                    pl.when(pl.col("_rp") != "").then(pl.col("_rp")).otherwise(None).alias("report_period"),
                    pl.col("_min_ann").alias("ann_date"),
                    pl.col("_pub_iso").alias("public_date"),
                    pl.col("_eff_iso").alias("effective_date"),
                    pl.col("_ttm_eff").alias("ttm_effective_date"),
                    *float_cols,
                ]
            )
            .sort(["symbol", "effective_date"])
        )

        if ev_clean.height == 0:
            return

        ev_clean = compute_pead_accel_columns(ev_clean).sort(["effective_date", "symbol"])

        self._fin_ev_df = ev_clean
        self._fin_eff_days, self._fin_eff_slices = _build_group_slices(ev_clean, "effective_date")

    def _index_shareholder_count_events(self, df: Any) -> None:
        for row in df.iter_rows(named=True):
            raw_sym = row.get("symbol")
            ann = row.get("ann_date")
            end = row.get("end_date")
            if not raw_sym or not ann or not end:
                continue
            try:
                sym = normalize_symbol(str(raw_sym))
            except ValueError:
                continue
            num_raw = row.get("holder_num")
            num = int(num_raw) if num_raw is not None else None
            self._sh_count_by_sym.setdefault(sym, []).append((str(ann), str(end), num))
        for entries in self._sh_count_by_sym.values():
            entries.sort(key=lambda x: (x[0], x[1]))

    def _query_pit_shareholder_count(
        self,
        td: str,
        lookback_days: int,
        sym_filter: set[str] | None,
    ) -> list[dict[str, Any]]:
        if not self._sh_count_by_sym or td > self.current_date:
            return []
        if sym_filter is None:
            cached = self._sh_count_cache.get((td, lookback_days))
            if cached is not None:
                self._sh_count_cache.move_to_end((td, lookback_days))
                return list(cached) if self.readonly_backtest_views else [dict(r) for r in cached]
        win_start = (date.fromisoformat(td) - timedelta(days=max(1, int(lookback_days)))).isoformat()
        target_syms = sorted(sym_filter) if sym_filter is not None else sorted(self._sh_count_by_sym)
        records: list[dict[str, Any]] = []
        for sym in target_syms:
            entries = self._sh_count_by_sym.get(sym)
            if not entries:
                continue
            by_end: dict[str, tuple[str, int | None]] = {}
            for ann_iso, end_iso, num in entries:
                if ann_iso >= td:
                    break
                if ann_iso < win_start:
                    continue
                prev_e = by_end.get(end_iso)
                if prev_e is None or ann_iso > prev_e[0] or (ann_iso == prev_e[0] and num is not None):
                    by_end[end_iso] = (ann_iso, num)
            if not by_end:
                continue
            periods = sorted(((e, a, n) for e, (a, n) in by_end.items()), key=lambda x: (x[0], x[1]))
            latest_end, latest_ann, latest_num = periods[-1]
            if len(periods) >= 2:
                prev_end, prev_ann, prev_num = periods[-2]
                eff_ann = max(latest_ann, prev_ann)
            else:
                prev_end = None
                prev_num = None
                eff_ann = latest_ann
            change_pct: float | None = None
            if latest_num is not None and prev_num is not None and prev_num > 0:
                change_pct = round(((latest_num - prev_num) / prev_num) * 100.0, 4)
            records.append(
                {
                    "symbol": sym,
                    "trade_date": td,
                    "end_date": latest_end,
                    "ann_date": eff_ann,
                    "holder_num": latest_num,
                    "prev_end_date": prev_end,
                    "prev_holder_num": prev_num,
                    "holder_num_change_pct": change_pct,
                }
            )
        if sym_filter is None:
            if len(self._sh_count_cache) >= 8:
                self._sh_count_cache.popitem(last=False)
            self._sh_count_cache[(td, lookback_days)] = records
        return list(records) if self.readonly_backtest_views else [dict(r) for r in records]

    def _index_top10_holders_events(self, df: Any) -> None:
        for row in df.iter_rows(named=True):
            raw_sym = row.get("symbol")
            ann = row.get("ann_date")
            end = row.get("end_date")
            if not raw_sym or not ann or not end:
                continue
            try:
                sym = normalize_symbol(str(raw_sym))
            except ValueError:
                continue
            sc = str(row.get("scope") or "float").strip().lower()
            bucket = self._top10_by_scope_sym.setdefault(sc, {}).setdefault(sym, [])
            bucket.append(
                {
                    "end_date": str(end),
                    "ann_date": str(ann),
                    "top10_float_ratio": float(row["top10_float_ratio"]) if row.get("top10_float_ratio") is not None else None,
                    "top10_hold_ratio": float(row["top10_hold_ratio"]) if row.get("top10_hold_ratio") is not None else None,
                    "top10_hold_shares": float(row["top10_hold_shares"]) if row.get("top10_hold_shares") is not None else None,
                    "top10_hold_change_shares": (
                        float(row["top10_hold_change_shares"]) if row.get("top10_hold_change_shares") is not None else None
                    ),
                    "holder_record_count": int(row["holder_record_count"]) if row.get("holder_record_count") is not None else 0,
                }
            )
        for by_sym in self._top10_by_scope_sym.values():
            for entries in by_sym.values():
                entries.sort(key=lambda x: (x["ann_date"], x["end_date"]))

    def _query_pit_top10_holders(
        self,
        td: str,
        scope: str,
        sym_filter: set[str] | None,
    ) -> list[dict[str, Any]]:
        from data.tushare import _top10_periods_for

        by_sym = self._top10_by_scope_sym.get(scope)
        if not by_sym or td > self.current_date:
            return []
        if sym_filter is None:
            cached = self._top10_cache.get((td, scope))
            if cached is not None:
                self._top10_cache.move_to_end((td, scope))
                return list(cached) if self.readonly_backtest_views else [dict(r) for r in cached]
        raw_periods = _top10_periods_for(date.fromisoformat(td))
        iso_periods = {f"{p[:4]}-{p[4:6]}-{p[6:8]}" for p in raw_periods}
        target_syms = sorted(sym_filter) if sym_filter is not None else sorted(by_sym)
        records: list[dict[str, Any]] = []
        for sym in target_syms:
            entries = by_sym.get(sym)
            if not entries:
                continue
            by_end: dict[str, dict[str, Any]] = {}
            for item in entries:
                if item["ann_date"] >= td:
                    break
                if iso_periods and item["end_date"] not in iso_periods:
                    continue
                prev_it = by_end.get(item["end_date"])
                if prev_it is None or item["ann_date"] >= prev_it["ann_date"]:
                    by_end[item["end_date"]] = item
            if not by_end:
                continue
            periods = sorted(by_end.values(), key=lambda x: (x["end_date"], x["ann_date"]))
            latest = periods[-1]
            prev = periods[-2] if len(periods) >= 2 else None
            eff_ann = max(latest["ann_date"], prev["ann_date"]) if prev is not None else latest["ann_date"]
            prev_ratio = prev["top10_float_ratio"] if prev is not None else None
            ratio_chg = (
                round(latest["top10_float_ratio"] - prev_ratio, 4)
                if latest["top10_float_ratio"] is not None and prev_ratio is not None
                else None
            )
            records.append(
                {
                    "symbol": sym,
                    "trade_date": td,
                    "scope": scope,
                    "end_date": latest["end_date"],
                    "ann_date": eff_ann,
                    "top10_float_ratio": latest["top10_float_ratio"],
                    "top10_hold_ratio": latest["top10_hold_ratio"],
                    "prev_end_date": prev["end_date"] if prev is not None else None,
                    "prev_top10_float_ratio": prev_ratio,
                    "top10_float_ratio_change": ratio_chg,
                    "top10_hold_shares": latest["top10_hold_shares"],
                    "top10_hold_change_shares": latest["top10_hold_change_shares"],
                    "holder_record_count": latest["holder_record_count"],
                }
            )
        if sym_filter is None:
            if len(self._top10_cache) >= 8:
                self._top10_cache.popitem(last=False)
            self._top10_cache[(td, scope)] = records
        return list(records) if self.readonly_backtest_views else [dict(r) for r in records]

    def _index_holder_trade_events(self, df: Any) -> None:
        import polars as pl

        if "ann_date" not in df.columns:
            return
        work = df.filter(pl.col("ann_date").is_not_null()).sort(["ann_date", "symbol"])
        if work.height == 0:
            return
        self._ht_ev_df = work
        self._ht_ann_days, self._ht_ann_slices = _build_group_slices(work, "ann_date")

    def _query_pit_holder_trade(
        self,
        td: str,
        window_days: int,
        sym_filter: set[str] | None,
    ) -> list[dict[str, Any]]:
        import polars as pl

        if self._ht_ev_df is None or not self._ht_ann_days or td > self.current_date:
            return []
        eff_win = max(1, int(window_days))
        if sym_filter is None:
            cached = self._ht_cache.get((td, eff_win))
            if cached is not None:
                self._ht_cache.move_to_end((td, eff_win))
                return list(cached) if self.readonly_backtest_views else [dict(r) for r in cached]
        win_start = (date.fromisoformat(td) - timedelta(days=eff_win)).isoformat()
        lo = bisect_left(self._ht_ann_days, win_start)
        hi = bisect_left(self._ht_ann_days, td)
        if lo >= hi:
            return []
        first_off = self._ht_ann_slices[self._ht_ann_days[lo]][0]
        last_off, last_len = self._ht_ann_slices[self._ht_ann_days[hi - 1]]
        sub = self._ht_ev_df.slice(first_off, last_off + last_len - first_off)
        if sym_filter is not None:
            sub = sub.filter(pl.col("symbol").is_in(list(sym_filter)))
        buckets: dict[str, dict[str, Any]] = {}
        for sym_v, ann_v, dir_v, vol_v, ratio_v in sub.select(
            ["symbol", "ann_date", "in_de", "change_vol", "change_ratio"]
        ).iter_rows():
            sym = str(sym_v)
            ann_iso = str(ann_v)
            direction = str(dir_v or "").strip().upper()
            if direction == "IN":
                sign = 1.0
            elif direction == "DE":
                sign = -1.0
            else:
                continue
            slot = buckets.setdefault(
                sym,
                {
                    "inc": 0,
                    "dec": 0,
                    "vol_sum": 0.0,
                    "vol_missing": False,
                    "ratio_sum": 0.0,
                    "ratio_missing": False,
                    "latest_ann": ann_iso,
                },
            )
            if direction == "IN":
                slot["inc"] += 1
            else:
                slot["dec"] += 1
            if ann_iso > slot["latest_ann"]:
                slot["latest_ann"] = ann_iso
            if vol_v is None:
                slot["vol_missing"] = True
            else:
                slot["vol_sum"] += sign * abs(float(vol_v))
            if ratio_v is None:
                slot["ratio_missing"] = True
            else:
                slot["ratio_sum"] += sign * abs(float(ratio_v))

        records = [
            {
                "symbol": sym,
                "trade_date": td,
                "window_days": eff_win,
                "ann_date": str(slot["latest_ann"]),
                "latest_ann_date": str(slot["latest_ann"]),
                "net_trade_shares": None if slot["vol_missing"] else round(float(slot["vol_sum"]), 2),
                "net_trade_ratio_pct": None if slot["ratio_missing"] else round(float(slot["ratio_sum"]), 4),
                "increase_count": int(slot["inc"]),
                "decrease_count": int(slot["dec"]),
                "event_count": int(slot["inc"]) + int(slot["dec"]),
            }
            for sym, slot in sorted(buckets.items())
        ]
        if sym_filter is None:
            if len(self._ht_cache) >= 8:
                self._ht_cache.popitem(last=False)
            self._ht_cache[(td, eff_win)] = records
        return list(records) if self.readonly_backtest_views else [dict(r) for r in records]

    def _index_equity_pledge_events(self, df: Any) -> None:
        import polars as pl

        if "end_date" not in df.columns or "effective_date" not in df.columns:
            return
        work = df.filter(pl.col("end_date").is_not_null() & pl.col("effective_date").is_not_null()).sort(
            ["end_date", "symbol"]
        )
        if work.height == 0:
            return
        self._ep_df = work
        self._ep_end_dates, self._ep_end_slices = _build_group_slices(work, "end_date")
        for ed_v, eff_v in work.group_by("end_date", maintain_order=True).agg(
            pl.col("effective_date").max()
        ).iter_rows():
            self._ep_eff_by_end[str(ed_v)] = str(eff_v)

    def _query_pit_equity_pledge(
        self,
        td: str,
        sym_filter: set[str] | None,
    ) -> list[dict[str, Any]]:
        import polars as pl

        if self._ep_df is None or not self._ep_end_dates or td > self.current_date:
            return []
        matched_end: str | None = None
        for ed in reversed(self._ep_end_dates):
            eff = self._ep_eff_by_end.get(ed)
            if eff and eff <= td:
                matched_end = ed
                break
        if matched_end is None:
            return []
        if sym_filter is None:
            cached = self._ep_cache.get(td)
            if cached is not None:
                self._ep_cache.move_to_end(td)
                return list(cached) if self.readonly_backtest_views else [dict(r) for r in cached]
        off, length = self._ep_end_slices[matched_end]
        sub = self._ep_df.slice(off, length)
        if sym_filter is not None:
            sub = sub.filter(pl.col("symbol").is_in(list(sym_filter)))
        records = [{**r, "trade_date": td} for r in sub.to_dicts()]
        if sym_filter is None:
            if len(self._ep_cache) >= 8:
                self._ep_cache.popitem(last=False)
            self._ep_cache[td] = records
        return list(records) if self.readonly_backtest_views else [dict(r) for r in records]

    def _index_share_float_events(self, df: Any) -> None:
        import polars as pl

        if "float_date" not in df.columns or "ann_date" not in df.columns:
            return
        work = df.filter(pl.col("float_date").is_not_null() & pl.col("ann_date").is_not_null()).sort(
            ["float_date", "symbol", "ann_date"]
        )
        if work.height == 0:
            return
        self._sf_ev_df = work
        self._sf_float_days, self._sf_float_slices = _build_group_slices(work, "float_date")

    def _query_pit_share_float(
        self,
        td: str,
        window_days: int,
        sym_filter: set[str] | None,
    ) -> list[dict[str, Any]]:
        import polars as pl

        if self._sf_ev_df is None or not self._sf_float_days or td > self.current_date:
            return []
        eff_win = max(1, int(window_days))
        if sym_filter is None:
            cached = self._sf_cache.get((td, eff_win))
            if cached is not None:
                self._sf_cache.move_to_end((td, eff_win))
                return list(cached) if self.readonly_backtest_views else [dict(r) for r in cached]
        win_end = (date.fromisoformat(td) + timedelta(days=eff_win)).isoformat()
        lo = bisect_left(self._sf_float_days, td)
        hi = bisect_right(self._sf_float_days, win_end)
        if lo >= hi:
            return []
        first_off = self._sf_float_slices[self._sf_float_days[lo]][0]
        last_off, last_len = self._sf_float_slices[self._sf_float_days[hi - 1]]
        sub = self._sf_ev_df.slice(first_off, last_off + last_len - first_off).filter(pl.col("ann_date") < td)
        if sym_filter is not None:
            sub = sub.filter(pl.col("symbol").is_in(list(sym_filter)))

        grouped_batch: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = {}
        for row in sub.iter_rows(named=True):
            sym = str(row["symbol"])
            ann_iso = str(row["ann_date"])
            flt_iso = str(row["float_date"])
            stype = str(row.get("share_type") or "")
            item = {
                "ann_date": ann_iso,
                "float_date": flt_iso,
                "holder_name": row.get("holder_name"),
                "share_type": stype,
                "float_share": float(row["float_share"]) if row.get("float_share") is not None else None,
                "float_ratio": float(row["float_ratio"]) if row.get("float_ratio") is not None else None,
            }
            grouped_batch.setdefault((sym, flt_iso, stype), {}).setdefault(ann_iso, []).append(item)

        by_sym_date: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for (sym, flt_iso, _stype), by_ann in grouped_batch.items():
            latest_ann = max(by_ann.keys())
            deduped_batch: list[dict[str, Any]] = []
            named_idx: dict[str, int] = {}
            for item in by_ann[latest_ann]:
                hname = item["holder_name"]
                if hname is None:
                    deduped_batch.append(item)
                elif hname in named_idx:
                    deduped_batch[named_idx[hname]] = item
                else:
                    named_idx[hname] = len(deduped_batch)
                    deduped_batch.append(item)
            by_sym_date.setdefault((sym, flt_iso), []).extend(deduped_batch)

        buckets: dict[str, dict[str, Any]] = {}
        for (sym, flt_iso), items in by_sym_date.items():
            max_ann_for_holder: dict[str, str] = {}
            for item in items:
                hname = item["holder_name"]
                if hname is not None:
                    prev_a = max_ann_for_holder.get(hname)
                    if prev_a is None or item["ann_date"] > prev_a:
                        max_ann_for_holder[hname] = item["ann_date"]
            for item in items:
                hname = item["holder_name"]
                if hname is not None and item["ann_date"] != max_ann_for_holder[hname]:
                    continue
                slot = buckets.setdefault(
                    sym,
                    {
                        "count": 0,
                        "share_sum": 0.0,
                        "share_missing": False,
                        "ratio_sum": 0.0,
                        "ratio_missing": False,
                        "next_float_date": flt_iso,
                        "latest_ann_date": item["ann_date"],
                    },
                )
                slot["count"] += 1
                if flt_iso < slot["next_float_date"]:
                    slot["next_float_date"] = flt_iso
                if item["ann_date"] > slot["latest_ann_date"]:
                    slot["latest_ann_date"] = item["ann_date"]
                if item["float_share"] is None:
                    slot["share_missing"] = True
                else:
                    slot["share_sum"] += item["float_share"]
                if item["float_ratio"] is None:
                    slot["ratio_missing"] = True
                else:
                    slot["ratio_sum"] += item["float_ratio"]

        records = [
            {
                "symbol": sym,
                "trade_date": td,
                "window_days": eff_win,
                "ann_date": str(slot["latest_ann_date"]),
                "latest_ann_date": str(slot["latest_ann_date"]),
                "next_float_date": str(slot["next_float_date"]),
                "upcoming_float_shares": None if slot["share_missing"] else round(float(slot["share_sum"]), 2),
                "upcoming_float_ratio_pct": None if slot["ratio_missing"] else round(float(slot["ratio_sum"]), 4),
                "unlock_event_count": int(slot["count"]),
            }
            for sym, slot in sorted(buckets.items())
        ]
        if sym_filter is None:
            if len(self._sf_cache) >= 8:
                self._sf_cache.popitem(last=False)
            self._sf_cache[(td, eff_win)] = records
        return list(records) if self.readonly_backtest_views else [dict(r) for r in records]

    def _make_masked_fin_rec(self, raw_rec: dict[str, Any]) -> dict[str, Any]:
        masked = dict(raw_rec)
        for col in self._FIN_TTM_FIELDS:
            masked[col] = None
        return masked

    def _apply_fin_event_row(self, rec: dict[str, Any], td: str) -> None:
        sym = str(rec["symbol"])
        if sym not in self._fin_cursor_raw:
            self._fin_sorted_syms_cache = None
        self._fin_cursor_raw[sym] = rec
        ttm_eff = rec.get("ttm_effective_date")
        if ttm_eff is not None and str(ttm_eff) <= td:
            self._fin_cursor_view[sym] = rec
            self._fin_pending_ttm.pop(sym, None)
        else:
            self._fin_cursor_view[sym] = self._make_masked_fin_rec(rec)
            if ttm_eff is not None:
                self._fin_pending_ttm[sym] = str(ttm_eff)
            else:
                self._fin_pending_ttm.pop(sym, None)

    def _sync_fin_cursor(self, td: str) -> None:
        """将因果财报游标同步至指定交易日 `td`（前推增量更新 O(Δ)，回退则 Polars 一次重置）。"""
        import polars as pl

        if self._fin_ev_df is None or not self._fin_eff_days:
            return
        if self._fin_cursor_td == td:
            return

        target_idx = bisect_right(self._fin_eff_days, td)
        if not self._fin_cursor_td or td < self._fin_cursor_td:
            # 首次查询或时钟回退：用 Polars group_by().last() 一次性初始化截至 td 的最新有效状态
            self._fin_cursor_raw.clear()
            self._fin_cursor_view.clear()
            self._fin_pending_ttm.clear()
            self._fin_sorted_syms_cache = None
            if target_idx > 0:
                last_off, last_len = self._fin_eff_slices[self._fin_eff_days[target_idx - 1]]
                latest_df = (
                    self._fin_ev_df.slice(0, last_off + last_len)
                    .group_by("symbol", maintain_order=True)
                    .last()
                )
                for rec in latest_df.to_dicts():
                    self._apply_fin_event_row(rec, td)
            self._fin_cursor_idx = target_idx
            self._fin_cursor_td = td
            return

        # 正常时序前推：仅切片新增 (old_idx .. target_idx) 的少量事件行，并检查 TTM 解锁
        if target_idx > self._fin_cursor_idx:
            first_off = self._fin_eff_slices[self._fin_eff_days[self._fin_cursor_idx]][0]
            last_off, last_len = self._fin_eff_slices[self._fin_eff_days[target_idx - 1]]
            delta_df = self._fin_ev_df.slice(first_off, last_off + last_len - first_off)
            for rec in delta_df.to_dicts():
                self._apply_fin_event_row(rec, td)
            self._fin_cursor_idx = target_idx

        if self._fin_pending_ttm:
            ready_syms = [s for s, t_eff in self._fin_pending_ttm.items() if t_eff <= td]
            for s in ready_syms:
                self._fin_cursor_view[s] = self._fin_cursor_raw[s]
                del self._fin_pending_ttm[s]

        self._fin_cursor_td = td

    def _query_pit_financial_events(
        self,
        td: str,
        sym_filter: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """因果查询指定交易日全市场或指定标的严格 PIT 财报事件快照（增量游标 + 按日 LRU 缓存）。"""
        if self._fin_ev_df is None:
            return []
        if sym_filter is None:
            cached = self._fin_day_cache.get(td)
            if cached is not None:
                self._fin_day_cache.move_to_end(td)
                return list(cached) if self.readonly_backtest_views else [dict(r) for r in cached]

        self._sync_fin_cursor(td)
        view = self._fin_cursor_view
        if sym_filter is not None:
            out: list[dict[str, Any]] = []
            for sym in sorted(sym_filter):
                rec = view.get(sym)
                if rec is not None:
                    item = dict(rec)
                    item["trade_date"] = td
                    out.append(item)
            return out

        if self._fin_sorted_syms_cache is None:
            self._fin_sorted_syms_cache = sorted(view)
        out_all = [{**view[sym], "trade_date": td} for sym in self._fin_sorted_syms_cache]
        if len(self._fin_day_cache) >= 8:
            self._fin_day_cache.popitem(last=False)
        self._fin_day_cache[td] = out_all
        return list(out_all) if self.readonly_backtest_views else [dict(r) for r in out_all]

    def _resolve_pit_st_fast(self, sym: str, td: str) -> dict[str, Any] | None:
        starts = self._st_starts.get(sym)
        if not starts:
            return None
        pos = bisect_right(starts, td) - 1
        entries = self._st_entries[sym]
        while pos >= 0:
            sd, ed, name, is_st, is_delist, is_rw = entries[pos]
            if sd <= td and (ed is None or td <= ed):
                return {
                    "symbol": sym,
                    "trade_date": td,
                    "name": name or None,
                    "start_date": sd,
                    "end_date": ed,
                    "is_st": is_st,
                    "is_delisting_period": is_delist,
                    "is_risk_warning": is_rw,
                }
            pos -= 1
        return None

    def get_pit_stock_st(self, symbol: str, trade_date: str | None = None) -> dict[str, Any] | None:
        """O(log N) 解析标的在任意历史交易日的真实名称与 ST/退市整理期状态。"""
        td = self.current_date if trade_date is None else parse_iso_date(trade_date, "trade_date").isoformat()
        if td > self.current_date:
            self._check_not_future(td, "trade_date")
            return None
        sym = symbol if symbol in self._st_starts else normalize_symbol(symbol)
        return self._resolve_pit_st_fast(sym, td)

    def _get_pit_sw_day_map(self, td: str) -> dict[str, dict[str, Any]]:
        cached = self._sw_day_cache.get(td)
        if cached is not None:
            self._sw_day_cache.move_to_end(td)
            return cached
        day_map: dict[str, dict[str, Any]] = {}
        sw_by_sym = self._sw_by_sym
        for sym in self._sw_sorted_syms:
            matched = resolve_pit_sw_industry(sw_by_sym[sym], td)
            if matched is None:
                continue
            code, name, in_d, out_d = matched
            day_map[sym] = {
                "symbol": sym,
                "trade_date": td,
                "industry_code": code,
                "industry_name": name,
                "in_date": in_d,
                "out_date": out_d,
            }
        if len(self._sw_day_cache) >= self._SW_DAY_CACHE_MAX:
            self._sw_day_cache.popitem(last=False)
        self._sw_day_cache[td] = day_map
        return day_map

    def get_pit_sw_industry(self, symbol: str, trade_date: str | None = None) -> dict[str, Any] | None:
        """按历史区间与 SW2014/SW2021 版本门禁解析标的在指定交易日的申万一级行业。"""
        td = self.current_date if trade_date is None else parse_iso_date(trade_date, "trade_date").isoformat()
        if td > self.current_date:
            self._check_not_future(td, "trade_date")
            return None
        sym = symbol if symbol in self._sw_by_sym else normalize_symbol(symbol)
        cached_day = self._sw_day_cache.get(td)
        if cached_day is not None:
            self._sw_day_cache.move_to_end(td)
            rec = cached_day.get(sym)
            return dict(rec) if rec is not None else None
        entries = self._sw_by_sym.get(sym)
        if not entries:
            return None
        matched = resolve_pit_sw_industry(entries, td)
        if matched is None:
            return None
        code, name, in_d, out_d = matched
        return {
            "symbol": sym,
            "trade_date": td,
            "industry_code": code,
            "industry_name": name,
            "in_date": in_d,
            "out_date": out_d,
        }

    def _get_restatement_cooldown_map(self, cooldown_days: int) -> dict[str, list[tuple[str, str]]]:
        days_key = int(cooldown_days)
        if days_key <= 0:
            return {}
        cached = self._restatement_cooldown_cache.get(days_key)
        if cached is not None:
            return cached

        fe_df = self.panel.aux_tables.get("financial_events")
        by_sym: dict[str, list[tuple[str, str]]] = {}
        if fe_df is not None and fe_df.height > 0:
            cd_df = detect_financial_restatement_cooldowns(fe_df, cooldown_days=days_key)
            if cd_df.height > 0:
                raw_by_sym: dict[str, list[tuple[str, str]]] = {}
                for sym_v, cs, ce in cd_df.select(["symbol", "cooldown_start", "cooldown_end"]).iter_rows():
                    raw_by_sym.setdefault(str(sym_v), []).append((str(cs), str(ce)))
                for sym_k, intervals in raw_by_sym.items():
                    intervals.sort()
                    merged: list[tuple[str, str]] = []
                    for cs, ce in intervals:
                        if cs > ce:
                            continue
                        if merged and cs <= merged[-1][1]:
                            if ce > merged[-1][1]:
                                merged[-1] = (merged[-1][0], ce)
                        else:
                            merged.append((cs, ce))
                    if merged:
                        by_sym[sym_k] = merged

        self._restatement_cooldown_cache[days_key] = by_sym
        return by_sym

    def is_in_financial_restatement_cooldown(
        self,
        symbol: str,
        trade_date: str | None = None,
        *,
        cooldown_days: int = 180,
    ) -> bool:
        """严格 PIT 判断标的在指定交易日是否处于财报重述冷却期内（cooldown_start <= td <= cooldown_end）。"""
        td = self.current_date if trade_date is None else parse_iso_date(trade_date, "trade_date").isoformat()
        if td > self.current_date:
            self._check_not_future(td, "trade_date")
            return False
        if int(cooldown_days) <= 0:
            return False
        cooldown_map = self._get_restatement_cooldown_map(int(cooldown_days))
        if not cooldown_map:
            return False
        sym = symbol if symbol in cooldown_map else normalize_symbol(symbol)
        intervals = cooldown_map.get(sym)
        if not intervals:
            return False
        for cs, ce in intervals:
            if cs > td:
                break
            if cs <= td <= ce:
                return True
        return False

    def set_clock(self, current_date: str, stage: str = "draft") -> None:
        """推进 PIT 时钟至指定交易日与阶段（draft / confirm / exit）。"""
        self.current_date = parse_iso_date(current_date, "current_date").isoformat()
        self.stage = stage

    def _lookup_bar_unchecked(self, trading_day: str, sym: str) -> dict[str, Any] | None:
        day_map = self._day_bar_cache.get(trading_day)
        if day_map is not None:
            self._day_bar_cache.move_to_end(trading_day)
            return day_map.get(sym)

        cache_key = (trading_day, sym)
        if cache_key in self._single_bar_cache:
            self._single_bar_cache.move_to_end(cache_key)
            return self._single_bar_cache[cache_key]

        sl = self._bar_day_slices.get(trading_day)
        bar: dict[str, Any] | None = None
        if sl is not None and self._bars_by_day_df is not None and self._bars_by_day_sym_col is not None:
            off, length = sl
            sym_slice = self._bars_by_day_sym_col.slice(off, length)
            idx = int(sym_slice.search_sorted(sym, side="right")) - 1
            if idx >= 0 and str(sym_slice[idx]) == sym:
                bar = self._bars_by_day_df.slice(off + idx, 1).to_dicts()[0]

        if len(self._single_bar_cache) >= self._SINGLE_BAR_CACHE_MAX:
            self._single_bar_cache.popitem(last=False)
        self._single_bar_cache[cache_key] = bar
        return bar

    def get_bar(self, trading_day: str, symbol: str) -> dict[str, Any] | None:
        """受控读取单日单股原始不复权行情（严格拦截未来日期）。"""
        if trading_day > self.current_date:
            self.future_leak_attempts += 1
            if self.strict_future_error:
                raise FutureDataLeakError(
                    f"PIT 拦截：禁止在 {self.current_date} 读取未来交易日 {trading_day} 行情"
                )
            return None
        sym = symbol if symbol in self._bar_sym_slices else normalize_symbol(symbol)
        return self._lookup_bar_unchecked(trading_day, sym)

    def _check_not_future(self, requested_date: str | None, param_name: str) -> None:
        if requested_date is None:
            return
        iso = parse_iso_date(requested_date, param_name).isoformat()
        if iso > self.current_date:
            self.future_leak_attempts += 1
            if self.strict_future_error:
                raise FutureDataLeakError(
                    f"PIT 拦截：当前回测时钟为 {self.current_date}，禁止请求未来日期 {param_name}={iso}"
                )

    def _visible_bar_cutoff(self) -> str:
        """在 open 撮合模式的 confirm/exit 阶段，当日收盘 K 线尚未形成，仅暴露前一日及更早日线。"""
        if self.execution_price_mode == "open" and self.stage in ("confirm", "exit"):
            idx = self._cal_idx.get(self.current_date)
            if idx is not None and idx > 0:
                return self._cal_days[idx - 1]
            prev_d = date.fromisoformat(self.current_date) - timedelta(days=1)
            return prev_d.isoformat()
        return self.current_date

    def _as_of_dt(self) -> datetime:
        d = date.fromisoformat(self.current_date)
        if self.stage in ("confirm", "exit") and self.execution_price_mode == "open":
            return datetime.combine(d, time(9, 30), tzinfo=SHANGHAI)
        return datetime.combine(d, time(15, 0), tzinfo=SHANGHAI)

    def _pit_stock_list_records(self) -> list[dict[str, Any]]:
        cur = self.current_date
        cached = self._stock_list_day_cache.get(cur)
        if cached is not None:
            self._stock_list_day_cache.move_to_end(cur)
            return list(cached) if self.readonly_backtest_views else [dict(r) for r in cached]

        sw_day_map = self._get_pit_sw_day_map(cur) if self._sw_by_sym else None
        has_st = bool(self._st_starts)
        records: list[dict[str, Any]] = []

        def _build_rec(sym: str, meta: dict[str, Any] | None) -> dict[str, Any]:
            st_info = self._resolve_pit_st_fast(sym, cur) if has_st else None
            sw_info = sw_day_map.get(sym) if sw_day_map is not None else None
            name = (
                st_info["name"]
                if (st_info is not None and st_info.get("name"))
                else (meta.get("name") if meta else None)
            )
            ind = sw_info["industry_name"] if sw_info is not None else (meta.get("industry") if meta else None)
            rec: dict[str, Any] = {
                "symbol": sym,
                "name": name,
                "industry": ind,
                "list_date": meta.get("list_date") if meta else None,
            }
            if st_info is not None:
                rec["is_st"] = st_info["is_st"]
                rec["is_delisting_period"] = st_info["is_delisting_period"]
                rec["is_risk_warning"] = st_info["is_risk_warning"]
            if sw_info is not None:
                rec["sw_industry_code"] = sw_info["industry_code"]
                rec["sw_industry_name"] = sw_info["industry_name"]
            return rec

        first_bar_date = self._first_bar_date
        new_min = self._migration_new_min_date
        old_end = self._migration_old_end_date

        def _is_alias_excluded(sym: str) -> bool:
            min_d = new_min.get(sym)
            if min_d is not None and cur < min_d:
                return True
            end_d = old_end.get(sym)
            if end_d is not None and cur >= end_d:
                return True
            return False

        if self._sorted_stock_meta:
            for sym, meta in self._sorted_stock_meta:
                if _is_alias_excluded(sym):
                    continue
                first_d = first_bar_date.get(sym)
                if first_d is None or first_d > cur:
                    continue
                list_d = meta.get("list_date")
                delist_d = meta.get("delist_date")
                if list_d and str(list_d) > cur:
                    continue
                if delist_d and str(delist_d) < cur:
                    continue
                records.append(_build_rec(sym, meta))
            for sym in self._extra_bar_syms:
                if _is_alias_excluded(sym):
                    continue
                if first_bar_date[sym] <= cur:
                    records.append(_build_rec(sym, None))
        else:
            for sym in self._extra_bar_syms:
                if _is_alias_excluded(sym):
                    continue
                if first_bar_date[sym] <= cur:
                    records.append(_build_rec(sym, None))

        if len(self._stock_list_day_cache) >= self._STOCK_LIST_DAY_CACHE_MAX:
            self._stock_list_day_cache.popitem(last=False)
        self._stock_list_day_cache[cur] = records
        return list(records) if self.readonly_backtest_views else [dict(r) for r in records]

    def _update_rolling_active_window(self, lo: int, hi: int) -> dict[str, list[dict[str, Any]]]:
        """增量维护 [lo, hi) 交易日窗口内全市场非停牌日线分组，内存锁定在窗口大小而非全历史。"""
        win = self._win_bars_by_sym
        if self._win_lo == lo and self._win_hi == hi:
            return win
        if self._win_lo >= 0 and lo >= self._win_lo and hi >= self._win_hi and lo < self._win_hi:
            if lo > self._win_lo:
                min_keep_day = self._bar_days[lo]
                empty_syms: list[str] = []
                for s_key, lst in win.items():
                    while lst and lst[0]["trade_date"] < min_keep_day:
                        lst.pop(0)
                    if not lst:
                        empty_syms.append(s_key)
                for s_key in empty_syms:
                    del win[s_key]
            for d_idx in range(self._win_hi, hi):
                for b in self._get_day_active_bars(self._bar_days[d_idx]):
                    win.setdefault(str(b["symbol"]), []).append(b)
            self._win_lo = lo
            self._win_hi = hi
            return win

        new_win: dict[str, list[dict[str, Any]]] = {}
        for d_idx in range(lo, hi):
            for b in self._get_day_active_bars(self._bar_days[d_idx]):
                new_win.setdefault(str(b["symbol"]), []).append(b)
        self._win_bars_by_sym = new_win
        self._win_lo = lo
        self._win_hi = hi
        return new_win

    def grouped_bars_readonly(
        self,
        symbols: Iterable[str],
        start: str | date,
        end: str | date,
        *,
        required_fields: Iterable[str] = (),
    ) -> tuple[dict[str, list[dict[str, Any]]], DataResult]:
        """直接按标的返回区间内已排序非停牌只读日线切片（低内存列式切片 + 滑动窗口缓存）。"""
        import polars as pl

        del required_fields
        start_iso = parse_iso_date(start, "start").isoformat()
        end_req_iso = parse_iso_date(end, "end").isoformat()
        self._check_not_future(start_iso, "start")
        self._check_not_future(end_req_iso, "end")
        bar_cutoff = self._visible_bar_cutoff()
        end_iso = min(end_req_iso, bar_cutoff)
        now_dt = self._as_of_dt()
        ds_fields = DATASETS.get("daily_bars", {}).get("fields", ())
        units = units_for(ds_fields, dataset="daily_bars") if ds_fields else {}

        sym_list = symbols if isinstance(symbols, (list, tuple)) else list(symbols)
        grouped: dict[str, list[dict[str, Any]]] = {}
        if not sym_list or self._bars_by_sym_df is None or start_iso > end_iso or not self._bar_days:
            return grouped, DataResult(
                dataset="daily_bars",
                source="backtest_pit",
                endpoint="memory/daily_bars",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=[],
            )

        lo = bisect_left(self._bar_days, start_iso)
        hi = bisect_right(self._bar_days, end_iso)
        if lo < hi:
            active_slices = self._active_sym_slices
            if len(sym_list) <= 200:
                for rs in sym_list:
                    sym = rs if rs in active_slices else normalize_symbol(str(rs))
                    if sym not in active_slices:
                        continue
                    dates, bars = self._get_sym_active_pair(sym)
                    slo = bisect_left(dates, start_iso)
                    shi = bisect_right(dates, end_iso)
                    if slo < shi:
                        grouped[sym] = bars[slo:shi]
            elif (hi - lo) <= self._ROLLING_WINDOW_MAX_DAYS:
                win = self._update_rolling_active_window(lo, hi)
                all_slices = self._bar_sym_slices
                for rs in sym_list:
                    sym = rs if rs in all_slices else normalize_symbol(str(rs))
                    lst = win.get(sym)
                    if lst:
                        grouped[sym] = lst.copy()
            else:
                all_slices = self._bar_sym_slices
                norm_syms = list(
                    dict.fromkeys(
                        rs if rs in all_slices else normalize_symbol(str(rs))
                        for rs in sym_list
                    )
                )
                first_off = self._bar_day_slices[self._bar_days[lo]][0]
                last_off, last_len = self._bar_day_slices[self._bar_days[hi - 1]]
                sub_df = (
                    self._bars_by_day_df.slice(first_off, last_off + last_len - first_off)
                    .filter((~pl.col("suspended")) & pl.col("symbol").is_in(norm_syms))
                )
                for row in sub_df.to_dicts():
                    grouped.setdefault(str(row["symbol"]), []).append(row)

        return grouped, DataResult(
            dataset="daily_bars",
            source="backtest_pit",
            endpoint="memory/daily_bars",
            requested_at=now_dt,
            received_at=now_dt,
            as_of=now_dt,
            units=units,
            records=[],
        )

    def __call__(
        self,
        dataset: str,
        settings: Settings | None = None,
        *,
        required_fields: Iterable[str] = (),
        **params: Any,
    ) -> DataResult:
        """与 `data.fetch` 完全同签名的 PIT 内存数据回调。"""
        now_dt = self._as_of_dt()
        ds_fields = DATASETS.get(dataset, {}).get("fields", ())
        units = units_for(ds_fields, dataset=dataset) if ds_fields else {}

        # 强制拦截所有显式未来日期请求
        for key in ("trade_date", "end", "start"):
            if params.get(key) is not None:
                self._check_not_future(str(params[key]), key)

        if dataset == "trade_calendar":
            start_iso = str(params.get("start") or (self._cal_days[0] if self._cal_days else self.current_date))
            end_iso = min(str(params.get("end") or self.current_date), self.current_date)
            days = [{"trade_date": d} for d in self._cal_days if start_iso <= d <= end_iso]
            return DataResult(
                dataset="trade_calendar",
                source="backtest_pit",
                endpoint="memory/trade_calendar",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=days,
            )

        if dataset == "stock_list":
            return DataResult(
                dataset="stock_list",
                source="backtest_pit",
                endpoint=f"memory/stock_list/{self.panel.coverage.stock_names_source}",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=self._pit_stock_list_records(),
            )

        if dataset == "daily_bars":
            bar_cutoff = self._visible_bar_cutoff()
            if params.get("trade_date") is not None:
                td = parse_iso_date(params["trade_date"], "trade_date").isoformat()
                if td > bar_cutoff:
                    return DataResult(
                        dataset="daily_bars",
                        source="backtest_pit",
                        endpoint="memory/daily_bars",
                        requested_at=now_dt,
                        received_at=now_dt,
                        as_of=now_dt,
                        units=units,
                        records=[],
                        gaps=[
                            Gap(
                                code="NO_DATA",
                                message=f"阶段 {self.stage} ({self.execution_price_mode} 撮合) 下 {td} 收盘日线尚未可用",
                                source="backtest_pit",
                            )
                        ],
                    )
                active_rows = self._get_day_active_bars(td)
                recs = [
                    {k: v for k, v in b.items() if k not in ("limit_up", "limit_down", "suspended")}
                    for b in active_rows
                ]
                return DataResult(
                    dataset="daily_bars",
                    source="backtest_pit",
                    endpoint="memory/daily_bars",
                    requested_at=now_dt,
                    received_at=now_dt,
                    as_of=now_dt,
                    units=units,
                    records=recs,
                )

            raw_syms = [params["symbol"]] if params.get("symbol") is not None else list(params.get("symbols") or ())
            start_iso = parse_iso_date(params["start"], "start").isoformat()
            end_iso = min(parse_iso_date(params["end"], "end").isoformat(), bar_cutoff)
            recs_out: list[dict[str, Any]] = []
            if raw_syms and start_iso <= end_iso and self._bars_by_sym_df is not None:
                if len(raw_syms) <= 200:
                    active_slices = self._active_sym_slices
                    for rs in raw_syms:
                        sym = rs if rs in active_slices else normalize_symbol(str(rs))
                        if sym not in active_slices:
                            continue
                        dates, bars = self._get_sym_active_pair(sym)
                        lo = bisect_left(dates, start_iso)
                        hi = bisect_right(dates, end_iso)
                        if lo < hi:
                            recs_out.extend(bars[lo:hi])
                else:
                    grouped_tmp, _ = self.grouped_bars_readonly(raw_syms, start_iso, end_iso)
                    all_slices = self._bar_sym_slices
                    for rs in raw_syms:
                        sym = rs if rs in all_slices else normalize_symbol(str(rs))
                        b_list = grouped_tmp.get(sym)
                        if b_list:
                            recs_out.extend(b_list)
            return DataResult(
                dataset="daily_bars",
                source="backtest_pit",
                endpoint="memory/daily_bars",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=recs_out,
            )

        if dataset == "realtime_quote":
            if self.stage == "draft":
                self.future_leak_attempts += 1
                raise FutureDataLeakError("盘后初选（draft）阶段禁止读取实时报价 realtime_quote")
            raw_syms = list(params.get("symbols") or ())
            recs_qt: list[dict[str, Any]] = []
            gaps_qt: list[Gap] = []
            cur_day = self.current_date
            all_slices = self._bar_sym_slices
            has_st = bool(self._st_starts)
            for rs in raw_syms:
                sym = rs if rs in all_slices else normalize_symbol(str(rs))
                b = self._lookup_bar_unchecked(cur_day, sym)
                if b is None or b["suspended"]:
                    gaps_qt.append(
                        Gap(
                            code="NO_DATA",
                            message=f"{sym} 在 {cur_day} 停牌或无有效行情",
                            source="backtest_daily_approx",
                            symbol=sym,
                        )
                    )
                    continue
                st_info = self._resolve_pit_st_fast(sym, cur_day) if has_st else None
                pit_name = (
                    st_info["name"]
                    if (st_info is not None and st_info.get("name"))
                    else (self.panel.stock_metadata.get(sym) or {}).get("name")
                )
                if self.execution_price_mode == "open":
                    px = b["open"] if b["open"] is not None else b["close"]
                    if px is None:
                        continue
                    # 严格防盘中未来函数：开盘撮合模式绝不暴露当日未来 high/low/close
                    recs_qt.append(
                        {
                            "symbol": sym,
                            "name": pit_name,
                            "last": px,
                            "prev_close": b["prev_close"],
                            "open": px,
                            "high": px,
                            "low": px,
                            "volume": None,
                            "amount": None,
                            "limit_up": b["limit_up"],
                            "limit_down": b["limit_down"],
                            "observed_at": now_dt.isoformat(),
                        }
                    )
                else:
                    px = b["close"]
                    if px is None:
                        continue
                    recs_qt.append(
                        {
                            "symbol": sym,
                            "name": pit_name,
                            "last": px,
                            "prev_close": b["prev_close"],
                            "open": b["open"],
                            "high": b["high"],
                            "low": b["low"],
                            "volume": b["volume"],
                            "amount": b["amount"],
                            "limit_up": b["limit_up"],
                            "limit_down": b["limit_down"],
                            "observed_at": now_dt.isoformat(),
                        }
                    )
            return DataResult(
                dataset="realtime_quote",
                source="backtest_daily_approx",
                endpoint=f"memory/daily_approx/{self.execution_price_mode}",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=recs_qt,
                gaps=gaps_qt,
                notes=[DAILY_APPROX_EXECUTION_WARNING],
            )

        if dataset == "auction_snapshot":
            return DataResult(
                dataset="auction_snapshot",
                source="backtest_pit",
                endpoint="memory/auction_unavailable",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=[],
                gaps=[
                    Gap(
                        code="CAPABILITY_UNAVAILABLE",
                        message="历史回测缺少 09:26 集合竞价历史快照（auction_snapshot），严禁伪造历史竞价数据",
                        source="backtest_pit",
                    )
                ],
            )

        if dataset == "price_limits":
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            if td > self.current_date:
                recs_pl: list[dict[str, Any]] = []
            elif self._pl_table is not None and self._pl_table.has_day(td):
                recs_pl = self._pl_table.get_day(td, copy_rows=not self.readonly_backtest_views)
            else:
                recs_pl = [
                    {
                        "symbol": sym,
                        "trade_date": td,
                        "prev_close": b["prev_close"],
                        "limit_up": b["limit_up"],
                        "limit_down": b["limit_down"],
                    }
                    for sym, b in self._get_day_bars_map(td).items()
                ]
            return DataResult(
                dataset="price_limits",
                source="backtest_pit",
                endpoint=f"memory/price_limits/{self.panel.coverage.price_limits_source}",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=recs_pl,
            )

        if dataset == "concept_members" and self._cm_days:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            if td > self.current_date:
                pos = -1
            else:
                pos = bisect_right(self._cm_days, td) - 1
            if pos < 0:
                return DataResult(
                    dataset=dataset,
                    source="backtest_aux",
                    endpoint="memory/aux/concept_members",
                    requested_at=now_dt,
                    received_at=now_dt,
                    as_of=now_dt,
                    units=units,
                    records=[],
                    gaps=[
                        Gap(
                            code="NO_DATA",
                            message=f"本地辅助库 concept_members 在 {td} 及之前无 PIT 快照",
                            source="backtest_aux",
                        )
                    ],
                )
            snap_day = self._cm_days[pos]
            req_btype = str(params["board_type"]).strip().lower() if params.get("board_type") is not None else None
            matched_rows: list[dict[str, Any]] = []
            if params.get("board_code") is not None:
                bc = str(params["board_code"]).strip().upper()
                matched_rows = [dict(r) for r in self._cm_by_day_board.get(snap_day, {}).get(bc, ())]
            elif params.get("symbols") is not None:
                day_sym_map = self._cm_by_day_sym.get(snap_day, {})
                for rs in params["symbols"]:
                    try:
                        ns = normalize_symbol(str(rs))
                    except ValueError:
                        ns = str(rs).strip().upper()
                    for r in day_sym_map.get(ns, ()):
                        if req_btype is not None and r.get("board_type") and str(r["board_type"]).lower() != req_btype:
                            continue
                        matched_rows.append(dict(r))
            else:
                for rows_list in self._cm_by_day_board.get(snap_day, {}).values():
                    for r in rows_list:
                        if req_btype is not None and r.get("board_type") and str(r["board_type"]).lower() != req_btype:
                            continue
                        matched_rows.append(dict(r))
            return DataResult(
                dataset=dataset,
                source="backtest_aux",
                endpoint=f"memory/aux/concept_members@{snap_day}",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=matched_rows,
                gaps=(
                    []
                    if matched_rows
                    else [
                        Gap(
                            code="NO_DATA",
                            message=f"本地辅助库 concept_members 快照 {snap_day} 无匹配成分记录",
                            source="backtest_aux",
                        )
                    ]
                ),
            )

        if dataset == "concept_list" and self._cl_days:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            pos = -1 if td > self.current_date else bisect_right(self._cl_days, td) - 1
            req_btype = str(params["board_type"]).strip().lower() if params.get("board_type") is not None else None
            cl_rows: list[dict[str, Any]] = []
            snap_day = None
            if pos >= 0:
                snap_day = self._cl_days[pos]
                for r in self._aux_by_day["concept_list"].get(snap_day, ()):
                    if req_btype is not None and r.get("board_type") and str(r["board_type"]).lower() != req_btype:
                        continue
                    cl_rows.append(dict(r))
            return DataResult(
                dataset=dataset,
                source="backtest_aux",
                endpoint=f"memory/aux/concept_list@{snap_day}" if snap_day else "memory/aux/concept_list",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=cl_rows,
                gaps=(
                    []
                    if cl_rows
                    else [
                        Gap(
                            code="NO_DATA",
                            message=f"本地辅助库 concept_list 在 {td} 及之前无有效概念目录",
                            source="backtest_aux",
                        )
                    ]
                ),
            )

        if dataset == "board_index_bars" and self._bb_by_day is not None:
            bar_cutoff = self._visible_bar_cutoff()
            if params.get("trade_date") is not None:
                td = parse_iso_date(params["trade_date"], "trade_date").isoformat()
                if td > bar_cutoff:
                    recs_bb: list[dict[str, Any]] = []
                else:
                    recs_bb = self._bb_by_day.get_day(td, copy_rows=not self.readonly_backtest_views)
            else:
                default_start = (
                    self._cal_days[0]
                    if self._cal_days
                    else (self._bb_by_day.days[0] if self._bb_by_day.days else self.current_date)
                )
                start_iso = parse_iso_date(params.get("start") or default_start, "start").isoformat()
                end_iso = min(parse_iso_date(params.get("end") or self.current_date, "end").isoformat(), bar_cutoff)
                req_codes: list[str] = []
                if params.get("symbol") is not None:
                    req_codes = [str(params["symbol"]).strip().upper()]
                elif params.get("symbols") is not None:
                    req_codes = [str(x).strip().upper() for x in params["symbols"]]
                recs_bb = []
                if start_iso <= end_iso:
                    if req_codes:
                        if len(req_codes) <= self._BB_CODE_CACHE_MAX:
                            for bc in req_codes:
                                d_list, b_list = self._get_bb_code_pair(bc)
                                if not d_list:
                                    continue
                                lo = bisect_left(d_list, start_iso)
                                hi = bisect_right(d_list, end_iso)
                                if self.readonly_backtest_views:
                                    recs_bb.extend(b_list[lo:hi])
                                else:
                                    for idx in range(lo, hi):
                                        recs_bb.append(dict(b_list[idx]))
                        else:
                            raw_bb = self._bb_by_day.get_range(start_iso, end_iso, sym_filter=req_codes)
                            by_code: dict[str, list[dict[str, Any]]] = {}
                            for r in raw_bb:
                                bc_k = str(r.get("board_code") or "").strip().upper()
                                by_code.setdefault(bc_k, []).append(r)
                            for bc in req_codes:
                                recs_bb.extend(by_code.get(bc, ()))
                    else:
                        recs_bb = self._bb_by_day.get_range(start_iso, end_iso)
            return DataResult(
                dataset=dataset,
                source="backtest_aux",
                endpoint="memory/aux/board_index_bars",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=recs_bb,
                gaps=(
                    []
                    if recs_bb
                    else [
                        Gap(
                            code="NO_DATA",
                            message=f"本地辅助库 board_index_bars 在截止日 {bar_cutoff} 无匹配记录",
                            source="backtest_aux",
                        )
                    ]
                ),
            )

        if dataset == "daily_metrics" and self._dm_table is not None:
            sym_filter_dm: list[str] | None = None
            if params.get("symbol") is not None:
                sym_filter_dm = [normalize_symbol(str(params["symbol"]))]
            elif params.get("symbols") is not None:
                sym_filter_dm = [normalize_symbol(str(x)) for x in params["symbols"]]

            if params.get("start") is not None or params.get("end") is not None:
                default_start = self._dm_table.days[0] if self._dm_table.days else self.current_date
                start_iso = parse_iso_date(params.get("start") or default_start, "start").isoformat()
                end_iso = min(
                    parse_iso_date(params.get("end") or self.current_date, "end").isoformat(),
                    self.current_date,
                )
                dm_slices = self._dm_table.get_range(start_iso, end_iso, sym_filter=sym_filter_dm)
            else:
                td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
                if td > self.current_date:
                    dm_slices = []
                else:
                    dm_slices = self._dm_table.get_day(
                        td,
                        sym_filter=sym_filter_dm,
                        copy_rows=not self.readonly_backtest_views,
                    )
            return DataResult(
                dataset="daily_metrics",
                source="backtest_aux",
                endpoint="memory/aux/daily_metrics",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=dm_slices,
                gaps=(
                    []
                    if dm_slices
                    else [
                        Gap(
                            code="NO_DATA",
                            message=f"本地辅助库 daily_metrics 在 {self.current_date} 无有效记录",
                            source="backtest_aux",
                        )
                    ]
                ),
            )

        if dataset in self._mutual_flow_by_day:
            mf_map = self._mutual_flow_by_day[dataset]
            mf_days = self._mutual_flow_days[dataset]
            if params.get("start") is not None or params.get("end") is not None:
                default_start = mf_days[0] if mf_days else self.current_date
                start_iso = parse_iso_date(params.get("start") or default_start, "start").isoformat()
                end_iso = min(
                    parse_iso_date(params.get("end") or self.current_date, "end").isoformat(),
                    self.current_date,
                )
                mf_recs = [
                    mf_map[d] if self.readonly_backtest_views else dict(mf_map[d])
                    for d in mf_days
                    if start_iso <= d <= end_iso
                ]
            else:
                td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
                rec = mf_map.get(td) if td <= self.current_date else None
                mf_recs = ([rec if self.readonly_backtest_views else dict(rec)] if rec is not None else [])
            return DataResult(
                dataset=dataset,
                source="backtest_aux",
                endpoint=f"memory/aux/{dataset}",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=mf_recs,
                gaps=(
                    []
                    if mf_recs
                    else [
                        Gap(
                            code="NO_DATA",
                            message=f"本地辅助库 {dataset} 在 {self.current_date} 无有效记录",
                            source="backtest_aux",
                        )
                    ]
                ),
            )

        if dataset == "shareholder_count" and self._sh_count_by_sym:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            lb = int(params.get("lookback_days") or 400)
            sf_sc = None
            if params.get("symbol") is not None:
                sf_sc = {normalize_symbol(str(params["symbol"]))}
            elif params.get("symbols") is not None:
                sf_sc = {normalize_symbol(str(x)) for x in params["symbols"]}
            sc_recs = self._query_pit_shareholder_count(td, lb, sf_sc)
            return DataResult(
                dataset="shareholder_count",
                source="backtest_aux",
                endpoint="memory/aux/shareholder_count",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=sc_recs,
                gaps=(
                    []
                    if sc_recs
                    else [Gap(code="NO_DATA", message=f"本地辅助库 shareholder_count 在 {td} 无有效 PIT 记录", source="backtest_aux")]
                ),
            )

        if dataset == "top10_holders" and self._top10_by_scope_sym:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            sc_val = str(params.get("scope") or "float").strip().lower()
            sf_t10 = None
            if params.get("symbol") is not None:
                sf_t10 = {normalize_symbol(str(params["symbol"]))}
            elif params.get("symbols") is not None:
                sf_t10 = {normalize_symbol(str(x)) for x in params["symbols"]}
            t10_recs = self._query_pit_top10_holders(td, sc_val, sf_t10)
            return DataResult(
                dataset="top10_holders",
                source="backtest_aux",
                endpoint="memory/aux/top10_holders",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=t10_recs,
                gaps=(
                    []
                    if t10_recs
                    else [Gap(code="NO_DATA", message=f"本地辅助库 top10_holders 在 {td} 无有效 PIT 记录", source="backtest_aux")]
                ),
            )

        if dataset == "holder_trade" and self._ht_ev_df is not None:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            win_d = int(params.get("window_days") or 90)
            sf_ht = None
            if params.get("symbol") is not None:
                sf_ht = {normalize_symbol(str(params["symbol"]))}
            elif params.get("symbols") is not None:
                sf_ht = {normalize_symbol(str(x)) for x in params["symbols"]}
            ht_recs = self._query_pit_holder_trade(td, win_d, sf_ht)
            return DataResult(
                dataset="holder_trade",
                source="backtest_aux",
                endpoint="memory/aux/holder_trade",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=ht_recs,
                gaps=(
                    []
                    if ht_recs
                    else [Gap(code="NO_DATA", message=f"本地辅助库 holder_trade 在 {td} 无有效 PIT 记录", source="backtest_aux")]
                ),
            )

        if dataset == "equity_pledge" and self._ep_df is not None:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            sf_ep = None
            if params.get("symbol") is not None:
                sf_ep = {normalize_symbol(str(params["symbol"]))}
            elif params.get("symbols") is not None:
                sf_ep = {normalize_symbol(str(x)) for x in params["symbols"]}
            ep_recs = self._query_pit_equity_pledge(td, sf_ep)
            return DataResult(
                dataset="equity_pledge",
                source="backtest_aux",
                endpoint="memory/aux/equity_pledge",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=ep_recs,
                gaps=(
                    []
                    if ep_recs
                    else [Gap(code="NO_DATA", message=f"本地辅助库 equity_pledge 在 {td} 无有效 PIT 记录", source="backtest_aux")]
                ),
            )

        if dataset == "share_float" and self._sf_ev_df is not None:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            win_d = int(params.get("window_days") or 90)
            sf_sf = None
            if params.get("symbol") is not None:
                sf_sf = {normalize_symbol(str(params["symbol"]))}
            elif params.get("symbols") is not None:
                sf_sf = {normalize_symbol(str(x)) for x in params["symbols"]}
            sf_recs = self._query_pit_share_float(td, win_d, sf_sf)
            return DataResult(
                dataset="share_float",
                source="backtest_aux",
                endpoint="memory/aux/share_float",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=sf_recs,
                gaps=(
                    []
                    if sf_recs
                    else [Gap(code="NO_DATA", message=f"本地辅助库 share_float 在 {td} 无有效 PIT 记录", source="backtest_aux")]
                ),
            )

        if dataset in self._aux_columnar:
            col_table = self._aux_columnar[dataset]
            sym_filter_col: list[str] | None = None
            if params.get("symbol") is not None:
                sym_filter_col = [str(params["symbol"]).strip().upper()]
            elif params.get("symbols") is not None:
                sym_filter_col = [str(x).strip().upper() for x in params["symbols"]]

            if params.get("start") is not None or params.get("end") is not None:
                default_start = (
                    self._cal_days[0]
                    if self._cal_days
                    else (col_table.days[0] if col_table.days else self.current_date)
                )
                start_iso = parse_iso_date(params.get("start") or default_start, "start").isoformat()
                end_iso = min(
                    parse_iso_date(params.get("end") or self.current_date, "end").isoformat(),
                    self.current_date,
                )
                col_rows = col_table.get_range(start_iso, end_iso, sym_filter=sym_filter_col)
            else:
                td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
                if td > self.current_date:
                    col_rows = []
                else:
                    col_rows = col_table.get_day(
                        td,
                        sym_filter=sym_filter_col,
                        copy_rows=not self.readonly_backtest_views,
                    )
            return DataResult(
                dataset=dataset,
                source="backtest_aux",
                endpoint=f"memory/aux/{dataset}",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=col_rows,
                gaps=(
                    []
                    if col_rows
                    else [
                        Gap(
                            code="NO_DATA",
                            message=f"本地辅助库 {dataset} 在 {self.current_date} 无有效 PIT 记录",
                            source="backtest_aux",
                        )
                    ]
                ),
            )

        if dataset == "stock_st" and self._st_starts:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            st_recs: list[dict[str, Any]] = []
            if td <= self.current_date:
                if params.get("symbol") is not None:
                    req_st_syms = [normalize_symbol(str(params["symbol"]))]
                elif params.get("symbols") is not None:
                    req_st_syms = [normalize_symbol(str(x)) for x in params["symbols"]]
                else:
                    req_st_syms = sorted(self._st_starts)
                for sym in req_st_syms:
                    info = self._resolve_pit_st_fast(sym, td)
                    if info is not None:
                        st_recs.append(info)
            return DataResult(
                dataset="stock_st",
                source="backtest_aux",
                endpoint="memory/aux/stock_st",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=st_recs,
                gaps=(
                    []
                    if st_recs
                    else [Gap(code="NO_DATA", message=f"本地辅助库 stock_st 在 {td} 无匹配记录", source="backtest_aux")]
                ),
            )

        if dataset == "sw_industry" and self._sw_by_sym:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            sw_recs: list[dict[str, Any]] = []
            if td <= self.current_date:
                sw_day_map = self._get_pit_sw_day_map(td)
                if params.get("symbol") is not None:
                    sym = normalize_symbol(str(params["symbol"]))
                    rec = sw_day_map.get(sym)
                    if rec is not None:
                        sw_recs.append(rec if self.readonly_backtest_views else dict(rec))
                elif params.get("symbols") is not None:
                    for x in params["symbols"]:
                        sym = normalize_symbol(str(x))
                        rec = sw_day_map.get(sym)
                        if rec is not None:
                            sw_recs.append(rec if self.readonly_backtest_views else dict(rec))
                else:
                    if self.readonly_backtest_views:
                        sw_recs = list(sw_day_map.values())
                    else:
                        sw_recs = [dict(r) for r in sw_day_map.values()]
            return DataResult(
                dataset="sw_industry",
                source="backtest_aux",
                endpoint="memory/aux/sw_industry",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=sw_recs,
                gaps=(
                    []
                    if sw_recs
                    else [Gap(code="NO_DATA", message=f"本地辅助库 sw_industry 在 {td} 无匹配记录", source="backtest_aux")]
                ),
            )

        if dataset in ("financial_ttm", "financial_events") and self._fin_ev_df is not None:
            td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
            # 兼容既有逐日 aux/financial_ttm：若当日存在逐日表记录，交由下方通用分支优先处理
            if dataset == "financial_ttm" and td in self._aux_by_day.get("financial_ttm", {}):
                pass
            else:
                if td > self.current_date:
                    fe_recs: list[dict[str, Any]] = []
                else:
                    sym_filter_fe: set[str] | None = None
                    if params.get("symbol") is not None:
                        sym_filter_fe = {normalize_symbol(str(params["symbol"]))}
                    elif params.get("symbols") is not None:
                        sym_filter_fe = {normalize_symbol(str(x)) for x in params["symbols"]}
                    fe_recs = self._query_pit_financial_events(td, sym_filter_fe)
                return DataResult(
                    dataset=dataset,
                    source="backtest_aux",
                    endpoint="memory/aux/financial_events",
                    requested_at=now_dt,
                    received_at=now_dt,
                    as_of=now_dt,
                    units=units,
                    records=fe_recs,
                    gaps=(
                        []
                        if fe_recs
                        else [
                            Gap(
                                code="NO_DATA",
                                message=f"本地辅助库 financial_events 在 {td} 无有效 PIT 记录",
                                source="backtest_aux",
                            )
                        ]
                    ),
                )

        # 通用辅助数据集（支持按日截面与区间/标的过滤，含严格 PIT 公告日校验）
        by_day = self._aux_by_day.get(dataset)
        if by_day is not None:
            raw_rows: list[dict[str, Any]] = []
            if params.get("start") is not None or params.get("end") is not None:
                default_start = self._cal_days[0] if self._cal_days else self.current_date
                start_iso = parse_iso_date(params.get("start") or default_start, "start").isoformat()
                end_iso = min(parse_iso_date(params.get("end") or self.current_date, "end").isoformat(), self.current_date)
                for d_key, d_rows in sorted(by_day.items()):
                    if start_iso <= d_key <= end_iso:
                        raw_rows.extend(d_rows)
            else:
                td = parse_iso_date(params.get("trade_date") or self.current_date, "trade_date").isoformat()
                raw_rows = by_day.get(td, [])

            sym_filter: set[str] | None = None
            if params.get("symbol") is not None:
                sym_filter = {str(params["symbol"]).strip().upper()}
            elif params.get("symbols") is not None:
                sym_filter = {str(x).strip().upper() for x in params["symbols"]}

            filtered_rows: list[dict[str, Any]] = []
            for row in raw_rows:
                if row.get("trade_date") is not None and str(row["trade_date"]) > self.current_date:
                    continue
                if sym_filter is not None:
                    code_val = str(row.get("symbol") or row.get("board_code") or "").strip().upper()
                    if code_val not in sym_filter:
                        continue
                if dataset in PIT_ANN_DATASETS:
                    if dataset == "equity_pledge":
                        eff = row.get("effective_date")
                        if not eff or str(eff) > self.current_date:
                            continue
                    else:
                        ann = row.get("ann_date")
                        latest_ann = row.get("latest_ann_date")
                        anns = [str(x) for x in (ann, latest_ann) if x is not None and str(x).strip()]
                        if not anns or any(a >= self.current_date for a in anns):
                            continue
                filtered_rows.append(dict(row))
            return DataResult(
                dataset=dataset,
                source="backtest_aux",
                endpoint=f"memory/aux/{dataset}",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=filtered_rows,
                gaps=(
                    []
                    if filtered_rows
                    else [
                        Gap(
                            code="NO_DATA",
                            message=f"本地辅助库 {dataset} 在 {self.current_date} 无有效 PIT 记录",
                            source="backtest_aux",
                        )
                    ]
                ),
            )

        static_rows = self._aux_static.get(dataset)
        if static_rows is not None:
            return DataResult(
                dataset=dataset,
                source="backtest_aux",
                endpoint=f"memory/aux/{dataset}",
                requested_at=now_dt,
                received_at=now_dt,
                as_of=now_dt,
                units=units,
                records=[dict(r) for r in static_rows],
            )

        # 未回填的数据集显式报缺口，绝不伪造
        return DataResult(
            dataset=dataset,
            source=None,
            endpoint=None,
            requested_at=now_dt,
            received_at=now_dt,
            as_of=now_dt,
            units=units,
            records=[],
            gaps=[
                Gap(
                    code="NO_DATA",
                    message=f"历史回测本地辅助库未回填数据集 {dataset}（严禁静默填零或伪造）",
                    source="backtest_pit",
                )
            ],
        )
