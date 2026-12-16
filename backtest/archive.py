"""历史库行级体检、统一字段只读云端归档与 Google Drive 增量同步（模块顶层零 polars 导入）。"""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time as time_mod
from typing import Any, Callable, Iterable

from backtest.backfill import (
    aux_dir,
    backfill_aux_datasets,
)
from backtest.backfill_ext import (
    backfill_block_trades,
    backfill_dragon_tiger,
    backfill_equity_pledge,
    backfill_holder_trade,
    backfill_margin_trading,
    backfill_northbound_flow,
    backfill_share_float,
    backfill_shareholder_count,
    backfill_southbound_flow,
    backfill_top10_holders,
)
from backtest.data_feed import (
    _DERIVED_CACHE_VERSION,
    _atomic_write_parquet,
    _atomic_write_text,
    _compute_history_fingerprint,
    _derived_cache_dir,
    _files_identical_bytes,
    _history_root,
    _load_derived_cache_meta,
    load_history_panel,
)
from core.config import Settings
from core.market import SHANGHAI, now_shanghai
from data.history import load_merged_adjustment_events

ARCHIVE_SCHEMA_VERSION = 1

DEFAULT_DAILY_AUX_DATASETS: tuple[str, ...] = (
    "stock_list_full",
    "stock_st",
    "sw_industry",
    "trade_cal",
    "daily_metrics",
    "price_limits",
    "limit_pool",
    "limit_stats",
    "stock_moneyflow",
    "concept_list",
    "board_index_bars",
    "concept_members",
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

_TZ_OFFSET_MS = 8 * 3_600_000
_FORBIDDEN_ARCHIVE_FILENAMES = frozenset({".env", "config.toml", "manifest.json"})
_FORBIDDEN_ARCHIVE_SUFFIXES = (".sqlite", ".db")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, UnicodeDecodeError, ValueError):
        return {}


def _source_fp(paths: Iterable[Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for p in sorted(paths, key=lambda x: x.name):
        if not p.is_file():
            continue
        st = p.stat()
        entries.append({"name": p.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return entries


def _write_csv_atomic(rows: list[dict[str, Any]], fieldnames: list[str], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_copy_if_changed(src: Path, dest: Path) -> bool:
    """仅在目标不存在或字节内容发生变化时原子拷贝文件；未变化时保留原文件与 mtime_ns 返回 False。"""
    if dest.is_file() and _files_identical_bytes(src, dest):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
        return True
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def audit_history_quality(
    settings: Settings,
    *,
    write_report: bool = True,
    report_path: Path | None = None,
    late_year_cutoff: str = "2007-01-01",
    vwap_tol: float = 0.02,
) -> dict[str, Any]:
    """对本地历史库执行四条 K 线体检、复权检查与 aux 全表一致性审计，生成分级体检报告。"""
    import polars as pl

    t0 = time_mod.monotonic()
    hist_dir = _history_root(settings)
    daily_dir = hist_dir / "daily_k"
    aux_root = hist_dir / "aux"

    if not daily_dir.is_dir():
        raise FileNotFoundError(f"本地历史日线目录不存在: {daily_dir}")
    dk_files = sorted(daily_dir.glob("year=*.parquet"))
    if not dk_files:
        raise FileNotFoundError(f"本地历史日线目录无 year=*.parquet 文件: {daily_dir}")

    report_rows: list[dict[str, Any]] = []
    symbol_issues: dict[str, dict[str, Any]] = {}

    def _touch_sym(code: str) -> dict[str, Any]:
        return symbol_issues.setdefault(
            code,
            {
                "scope": "daily_k",
                "code": code,
                "dup": 0,
                "price": 0,
                "ohlc": 0,
                "unit": 0,
                "late_unit": 0,
                "other_issue": 0,
                "action": "auto",
                "notes": [],
            },
        )

    def _bump_action(cur: str, target: str) -> str:
        rank = {"auto": 0, "review": 1, "stop": 2}
        return target if rank.get(target, 0) > rank.get(cur, 0) else cur

    # 1. daily_k 四条规则体检
    lf_dk = pl.scan_parquet([str(p) for p in dk_files]).with_columns(
        (((pl.col("date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.strftime("%Y-%m-%d")).alias(
            "_trade_date"
        )
    )
    dk_basic = lf_dk.select(
        [
            pl.len().alias("total_rows"),
            pl.col("thscode").n_unique().alias("total_symbols"),
            pl.col("_trade_date").min().alias("min_date"),
            pl.col("_trade_date").max().alias("max_date"),
            (
                pl.col("open_price").is_null()
                | pl.col("high_price").is_null()
                | pl.col("low_price").is_null()
                | pl.col("close_price").is_null()
                | (pl.col("open_price") <= 0)
                | (pl.col("high_price") <= 0)
                | (pl.col("low_price") <= 0)
                | (pl.col("close_price") <= 0)
            )
            .sum()
            .alias("bad_price_rows"),
            (
                (pl.col("high_price") < pl.max_horizontal(["open_price", "close_price", "low_price"]))
                | (pl.col("low_price") > pl.min_horizontal(["open_price", "close_price", "high_price"]))
            )
            .sum()
            .alias("bad_ohlc_rows"),
        ]
    ).collect().to_dicts()[0]

    dk_dups_df = (
        lf_dk.group_by(["thscode", "date_ms"])
        .len()
        .filter(pl.col("len") > 1)
        .group_by("thscode")
        .agg(pl.len().alias("n"))
        .collect()
    )
    dup_rows_total = int(dk_dups_df["n"].sum()) if dk_dups_df.height > 0 else 0
    for sym_v, n_v in dk_dups_df.iter_rows():
        rec = _touch_sym(str(sym_v))
        rec["dup"] += int(n_v)
        rec["action"] = _bump_action(rec["action"], "stop")
        rec["notes"].append(f"存在 {int(n_v)} 个重复 (thscode, date_ms) 主键")

    if int(dk_basic["bad_price_rows"]) > 0:
        bad_px_df = (
            lf_dk.filter(
                pl.col("open_price").is_null()
                | pl.col("high_price").is_null()
                | pl.col("low_price").is_null()
                | pl.col("close_price").is_null()
                | (pl.col("open_price") <= 0)
                | (pl.col("high_price") <= 0)
                | (pl.col("low_price") <= 0)
                | (pl.col("close_price") <= 0)
            )
            .group_by("thscode")
            .agg(pl.len().alias("n"))
            .collect()
        )
        for sym_v, n_v in bad_px_df.iter_rows():
            rec = _touch_sym(str(sym_v))
            rec["price"] += int(n_v)
            rec["action"] = _bump_action(rec["action"], "stop")
            rec["notes"].append(f"存在 {int(n_v)} 行空价格或<=0异常价")

    if int(dk_basic["bad_ohlc_rows"]) > 0:
        bad_ohlc_df = (
            lf_dk.filter(
                (pl.col("high_price") < pl.max_horizontal(["open_price", "close_price", "low_price"]))
                | (pl.col("low_price") > pl.min_horizontal(["open_price", "close_price", "high_price"]))
            )
            .group_by("thscode")
            .agg(pl.len().alias("n"))
            .collect()
        )
        for sym_v, n_v in bad_ohlc_df.iter_rows():
            rec = _touch_sym(str(sym_v))
            rec["ohlc"] += int(n_v)
            rec["action"] = _bump_action(rec["action"], "stop")
            rec["notes"].append(f"存在 {int(n_v)} 行 OHLC 大小关系倒挂")

    lo_mul = 1.0 - float(vwap_tol)
    hi_mul = 1.0 + float(vwap_tol)
    vwap_df = (
        lf_dk.filter(
            (pl.col("volume") > 0)
            & (pl.col("turnover") > 0)
            & (pl.col("low_price") > 0)
            & (pl.col("high_price") > 0)
        )
        .with_columns((pl.col("turnover") / pl.col("volume")).alias("_vwap"))
        .filter((pl.col("_vwap") < pl.col("low_price") * lo_mul) | (pl.col("_vwap") > pl.col("high_price") * hi_mul))
        .group_by("thscode")
        .agg(
            pl.len().alias("unit"),
            (pl.col("_trade_date") >= late_year_cutoff).sum().alias("late_unit"),
            pl.col("_trade_date").max().alias("max_bad_date"),
        )
        .collect()
    )
    vwap_total = int(vwap_df["unit"].sum()) if vwap_df.height > 0 else 0
    vwap_bj_rows = 0
    vwap_non_bj_rows = 0
    for sym_v, u_cnt, lu_cnt, max_bd in vwap_df.iter_rows():
        sym_s = str(sym_v)
        u_int = int(u_cnt)
        lu_int = int(lu_cnt)
        if sym_s.endswith(".BJ"):
            vwap_bj_rows += u_int
        else:
            vwap_non_bj_rows += u_int
        rec = _touch_sym(sym_s)
        rec["unit"] += u_int
        rec["late_unit"] += lu_int
        if lu_int > 0:
            rec["action"] = _bump_action(rec["action"], "review")
        if sym_s.endswith(".BJ"):
            rec["notes"].append(f"北交所成交均价偏离[low,high]共{u_int}行(最新{max_bd}，含大宗/盘后成交口径)")
        else:
            rec["notes"].append(f"成交均价偏离[low,high]共{u_int}行(最新{max_bd})")

    dk_max_date = str(dk_basic["max_date"]) if dk_basic.get("max_date") else None
    dk_min_date = str(dk_basic["min_date"]) if dk_basic.get("min_date") else None

    # 2. 日历一致性检查
    dk_days_set = set(str(d) for d in lf_dk.select(pl.col("_trade_date").unique()).collect()["_trade_date"].to_list())
    cal_path = aux_root / "trade_cal.parquet"
    non_cal_days: list[str] = []
    missing_cal_days: list[str] = []
    if cal_path.is_file():
        cal_df = pl.read_parquet(cal_path)
        if "is_open" in cal_df.columns:
            cal_open = set(
                str(d) for d in cal_df.filter(pl.col("is_open").cast(pl.Int64) == 1)["trade_date"].to_list() if d
            )
        else:
            cal_open = set(str(d) for d in cal_df["trade_date"].to_list() if d)
        non_cal_days = sorted(dk_days_set - cal_open)
        if dk_min_date and dk_max_date:
            expected_cal = {d for d in cal_open if dk_min_date <= d <= dk_max_date}
            missing_cal_days = sorted(expected_cal - dk_days_set)
        if non_cal_days:
            report_rows.append(
                {
                    "scope": "calendar",
                    "code": "daily_k_vs_trade_cal",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": len(non_cal_days),
                    "action": "stop",
                    "note": f"daily_k 存在非交易日记录: {non_cal_days[:5]}",
                }
            )
        if missing_cal_days:
            report_rows.append(
                {
                    "scope": "calendar",
                    "code": "daily_k_missing_days",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": len(missing_cal_days),
                    "action": "review",
                    "note": f"daily_k 在区间内缺少交易日: {missing_cal_days[:5]}",
                }
            )

    # 3. 除权事件与派生后复权缓存体检
    adj_main_path = hist_dir / "adjustment_events.parquet"
    adj_del_path = hist_dir / "delisted_adjustment_events.parquet"
    adj_summary: dict[str, Any] = {}
    if adj_main_path.is_file():
        raw_adj = pl.read_parquet(adj_main_path)
        raw_dups = int(raw_adj.select(["thscode", "ex_date_ms"]).is_duplicated().sum())
        neg_adj = int(
            raw_adj.filter(
                (pl.col("dividend_per_share") < 0)
                | (pl.col("per_share_bonus") < 0)
                | (pl.col("allotment_ratio") < 0)
                | (pl.col("allotment_price") < 0)
            ).height
        )
        merged_adj = load_merged_adjustment_events(hist_dir)
        merged_dups = int(merged_adj.select(["thscode", "ex_date_ms"]).is_duplicated().sum()) if merged_adj is not None else 0
        adj_summary = {
            "main_rows": raw_adj.height,
            "raw_same_day_rows": raw_dups,
            "neg_field_rows": neg_adj,
            "merged_rows": merged_adj.height if merged_adj is not None else 0,
            "merged_dup_keys": merged_dups,
        }
        if merged_dups > 0:
            report_rows.append(
                {
                    "scope": "adjustment_events",
                    "code": "merged_dup_keys",
                    "dup": merged_dups,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 0,
                    "action": "stop",
                    "note": "合并后除权事件仍存在重复 (thscode, ex_date_ms)",
                }
            )
        if neg_adj > 0:
            report_rows.append(
                {
                    "scope": "adjustment_events",
                    "code": "negative_bonus_or_div",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": neg_adj,
                    "action": "review",
                    "note": f"原始除权表含 {neg_adj} 条负缩股/负值记录（通常为历史重整缩股，已由除权引擎按净值校验过滤）",
                }
            )

    der_dir = _derived_cache_dir(hist_dir)
    der_parts = sorted(der_dir.glob("year=*.parquet")) if der_dir.is_dir() else []
    derived_summary: dict[str, Any] = {"present": bool(der_parts)}
    if der_parts:
        lf_der = pl.scan_parquet([str(p) for p in der_parts])
        der_chk = lf_der.select(
            [
                pl.len().alias("rows"),
                pl.col("trade_date").max().alias("max_date"),
                (pl.col("adj_factor").is_null() | (pl.col("adj_factor") <= 0)).sum().alias("bad_adj_factor"),
                (pl.col("adj_close").is_null() | (pl.col("adj_close") <= 0)).sum().alias("bad_adj_close"),
            ]
        ).collect().to_dicts()[0]
        derived_summary.update(der_chk)
        if int(der_chk["bad_adj_factor"]) > 0 or int(der_chk["bad_adj_close"]) > 0:
            report_rows.append(
                {
                    "scope": "derived",
                    "code": "adjusted_daily",
                    "dup": 0,
                    "price": int(der_chk["bad_adj_close"]),
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": int(der_chk["bad_adj_factor"]),
                    "action": "stop",
                    "note": "派生后复权表存在空或<=0的复权因子/复权收盘价",
                }
            )
        # 扫描沪深主板非新股非退市整理期的异常单日暴跌(<-12%)
        slf_path = aux_root / "stock_list_full.parquet"
        st_path = aux_root / "stock_st.parquet"
        if slf_path.is_file() and st_path.is_file():
            delist_syms_df = (
                pl.read_parquet(st_path).filter(pl.col("is_delisting_period") == True).select("symbol").unique()
            )
            slf_meta = pl.read_parquet(slf_path).select(["symbol", "list_date", "delist_date"])
            sus_drops = (
                lf_der.with_columns(pl.col("trade_date").cum_count().over("symbol").alias("_bar_idx"))
                .filter(
                    (~pl.col("symbol").str.ends_with(".BJ"))
                    & (~pl.col("symbol").str.starts_with("68"))
                    & (~pl.col("symbol").str.starts_with("30"))
                    & (pl.col("pct_change") < -12.0)
                    & (pl.col("trade_date") >= "2016-01-01")
                    & (pl.col("_bar_idx") > 6)
                )
                .join(delist_syms_df.lazy(), on="symbol", how="anti")
                .join(slf_meta.lazy(), on="symbol", how="left")
                .filter(
                    (pl.col("delist_date").is_null() | (pl.col("trade_date") < pl.col("delist_date")))
                    & (
                        pl.col("list_date").is_null()
                        | (
                            pl.col("trade_date")
                            > (pl.col("list_date").str.to_date("%Y-%m-%d") + pl.duration(days=15)).dt.strftime("%Y-%m-%d")
                        )
                    )
                )
                .select(["symbol", "trade_date", "pct_change"])
                .collect()
            )
            derived_summary["suspicious_main_drops"] = sus_drops.to_dicts()
            for row in sus_drops.iter_rows(named=True):
                report_rows.append(
                    {
                        "scope": "derived_cliff",
                        "code": str(row["symbol"]),
                        "dup": 0,
                        "price": 0,
                        "ohlc": 0,
                        "unit": 0,
                        "late_unit": 0,
                        "other_issue": 1,
                        "action": "review",
                        "note": f"{row['trade_date']} 主板复权跌幅 {row['pct_change']}%（需核实是否恢复上市首日或除权事件异常）",
                    }
                )

    # 4. aux 全表完整性、主键、逻辑与截止日审计
    aux_summary: dict[str, Any] = {}
    aux_manifest = _load_json_dict(aux_root / "manifest.json").get("datasets", {})

    dated_key_map: dict[str, tuple[str, ...]] = {
        "daily_metrics": ("symbol", "trade_date"),
        "price_limits": ("symbol", "trade_date"),
        "stock_moneyflow": ("symbol", "trade_date"),
        "limit_pool": ("symbol", "trade_date", "pool_type"),
        "limit_stats": ("trade_date",),
        "concept_list": ("trade_date", "board_code"),
        "board_index_bars": ("trade_date", "board_code"),
        "concept_members": ("trade_date", "board_code", "symbol"),
        "dragon_tiger": ("trade_date", "symbol", "reason"),
        "margin_trading": ("trade_date", "symbol"),
    }
    for ds_name, key_cols in dated_key_map.items():
        ds_dir = aux_root / ds_name
        parts = sorted(ds_dir.glob("*.parquet")) if ds_dir.is_dir() else []
        if not parts:
            aux_summary[ds_name] = {"present": False}
            continue
        lf_aux = pl.scan_parquet([str(p) for p in parts])
        ds_stats = lf_aux.select(
            [
                pl.len().alias("rows"),
                pl.col("trade_date").min().alias("min_date"),
                pl.col("trade_date").max().alias("max_date"),
            ]
        ).collect().to_dicts()[0]
        dup_cnt = (
            lf_aux.group_by(list(key_cols))
            .len()
            .filter(pl.col("len") > 1)
            .select(pl.len())
            .collect()
            .item()
        )
        ds_info: dict[str, Any] = {**ds_stats, "dup_keys": int(dup_cnt)}
        aux_summary[ds_name] = ds_info
        if int(dup_cnt) > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": ds_name,
                    "dup": int(dup_cnt),
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 0,
                    "action": "stop",
                    "note": f"aux/{ds_name} 存在 {int(dup_cnt)} 条重复主键 {key_cols}",
                }
            )
        max_d = str(ds_stats["max_date"]) if ds_stats.get("max_date") else None
        if dk_max_date and max_d and ds_name != "concept_members" and max_d < dk_max_date:
            report_rows.append(
                {
                    "scope": "aux_lag",
                    "code": ds_name,
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 1,
                    "action": "review",
                    "note": f"aux/{ds_name} 截止 {max_d} 落后于 daily_k ({dk_max_date})",
                }
            )
        elif dk_max_date and max_d and ds_name == "concept_members":
            # concept_members 按步长采样，容忍 <= 14 天采样步长，超期则标 review
            gap_days = (date.fromisoformat(dk_max_date) - date.fromisoformat(max_d)).days
            if gap_days > 14:
                report_rows.append(
                    {
                        "scope": "aux_lag",
                        "code": ds_name,
                        "dup": 0,
                        "price": 0,
                        "ohlc": 0,
                        "unit": 0,
                        "late_unit": 0,
                        "other_issue": gap_days,
                        "action": "review",
                        "note": f"aux/concept_members 最新快照 {max_d} 距 daily_k ({dk_max_date}) 已隔 {gap_days} 天",
                    }
                )
        man_gaps = (aux_manifest.get(ds_name) or {}).get("gaps", [])
        trunc_gaps = [g for g in man_gaps if isinstance(g, dict) and g.get("code") == "POSSIBLY_TRUNCATED"]
        if trunc_gaps:
            ds_info["truncated_gaps"] = len(trunc_gaps)
            report_rows.append(
                {
                    "scope": "aux_truncation",
                    "code": ds_name,
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": len(trunc_gaps),
                    "action": "review",
                    "note": f"aux/{ds_name} manifest 记录了 {len(trunc_gaps)} 次分页截断警告",
                }
            )

    # 专项数值检查：price_limits / board_index_bars / daily_metrics
    pl_parts = sorted((aux_root / "price_limits").glob("*.parquet")) if (aux_root / "price_limits").is_dir() else []
    if pl_parts:
        bad_pl = int(
            pl.scan_parquet([str(p) for p in pl_parts])
            .filter((pl.col("limit_up") <= 0) | (pl.col("limit_down") <= 0) | (pl.col("limit_up") < pl.col("limit_down")))
            .select(pl.len())
            .collect()
            .item()
        )
        if bad_pl > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "price_limits",
                    "dup": 0,
                    "price": bad_pl,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 0,
                    "action": "stop",
                    "note": f"price_limits 存在 {bad_pl} 行涨跌停价<=0或倒挂",
                }
            )
    bb_parts = (
        sorted((aux_root / "board_index_bars").glob("*.parquet")) if (aux_root / "board_index_bars").is_dir() else []
    )
    if bb_parts:
        bad_bb = int(
            pl.scan_parquet([str(p) for p in bb_parts])
            .filter(
                (pl.col("open") <= 0)
                | (pl.col("high") <= 0)
                | (pl.col("low") <= 0)
                | (pl.col("close") <= 0)
                | (pl.col("high") < pl.max_horizontal(["open", "close", "low"]))
                | (pl.col("low") > pl.min_horizontal(["open", "close", "high"]))
            )
            .select(pl.len())
            .collect()
            .item()
        )
        if bad_bb > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "board_index_bars",
                    "dup": 0,
                    "price": 0,
                    "ohlc": bad_bb,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 0,
                    "action": "stop",
                    "note": f"board_index_bars 存在 {bad_bb} 行异常点位或 OHLC 倒挂",
                }
            )
    dm_parts = sorted((aux_root / "daily_metrics").glob("*.parquet")) if (aux_root / "daily_metrics").is_dir() else []
    if dm_parts:
        dm_lf = pl.scan_parquet([str(p) for p in dm_parts])
        bad_dm_stop = int(
            dm_lf.filter((pl.col("total_mv") <= 0) | (pl.col("float_mv") < 0) | (pl.col("turnover_rate") < 0))
            .select(pl.len())
            .collect()
            .item()
        )
        zero_float_dm = int(dm_lf.filter(pl.col("float_mv") == 0).select(pl.len()).collect().item())
        if bad_dm_stop > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "daily_metrics",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": bad_dm_stop,
                    "action": "stop",
                    "note": f"daily_metrics 存在 {bad_dm_stop} 行非正总市值或负流通市值/负换手率",
                }
            )
        if zero_float_dm > 0:
            report_rows.append(
                {
                    "scope": "aux_notice",
                    "code": "daily_metrics",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": zero_float_dm,
                    "action": "review",
                    "note": f"daily_metrics 存在 {zero_float_dm} 行 float_mv==0（通常为新股上市首日流通股本未入库）",
                }
            )

    # 单文件辅助表：financial_events / stock_st / sw_industry / stock_list_full
    fe_path = aux_root / "financial_events.parquet"
    if fe_path.is_file():
        fe_df = pl.read_parquet(fe_path)
        bad_pit = int(fe_df.filter(pl.col("public_date") >= pl.col("effective_date")).height)
        aux_summary["financial_events"] = {
            "rows": fe_df.height,
            "max_report_period": str(fe_df["report_period"].max()) if fe_df.height > 0 else None,
            "max_effective_date": str(fe_df["effective_date"].max()) if fe_df.height > 0 else None,
            "pit_violations": bad_pit,
        }
        if bad_pit > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "financial_events",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": bad_pit,
                    "action": "stop",
                    "note": f"financial_events 存在 {bad_pit} 行 public_date >= effective_date 未来函数违例",
                }
            )

    st_path = aux_root / "stock_st.parquet"
    if st_path.is_file():
        st_df = pl.read_parquet(st_path)
        st_dup = int(st_df.select(["symbol", "start_date"]).is_duplicated().sum())
        st_inv = int(st_df.filter(pl.col("end_date").is_not_null() & (pl.col("start_date") > pl.col("end_date"))).height)
        max_st = str(st_df["start_date"].max()) if st_df.height > 0 else None
        aux_summary["stock_st"] = {
            "rows": st_df.height,
            "max_start_date": max_st,
            "dup_keys": st_dup,
            "inverted_ranges": st_inv,
        }
        if st_dup > 0 or st_inv > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "stock_st",
                    "dup": st_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": st_inv,
                    "action": "stop",
                    "note": f"stock_st 存在重复键({st_dup})或倒挂区间({st_inv})",
                }
            )
        st_updated = str((aux_manifest.get("stock_st") or {}).get("updated_at") or "")[:10]
        if dk_max_date and max_st and (not st_updated or st_updated < dk_max_date) and (
            date.fromisoformat(dk_max_date) - date.fromisoformat(max_st)
        ).days > 30:
            report_rows.append(
                {
                    "scope": "aux_lag",
                    "code": "stock_st",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 1,
                    "action": "review",
                    "note": f"stock_st 最新变更起始日 {max_st} 较 daily_k ({dk_max_date}) 超 30 天未增量同步",
                }
            )

    sw_path = aux_root / "sw_industry.parquet"
    if sw_path.is_file():
        sw_df = pl.read_parquet(sw_path)
        sw_dup = int(sw_df.select(["symbol", "industry_code", "in_date"]).is_duplicated().sum())
        sw_inv = int(sw_df.filter(pl.col("out_date").is_not_null() & (pl.col("in_date") > pl.col("out_date"))).height)
        aux_summary["sw_industry"] = {
            "rows": sw_df.height,
            "dup_keys": sw_dup,
            "inverted_ranges": sw_inv,
        }
        if sw_dup > 0 or sw_inv > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "sw_industry",
                    "dup": sw_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": sw_inv,
                    "action": "stop",
                    "note": f"sw_industry 存在重复键({sw_dup})或 in_date > out_date 倒挂区间({sw_inv})",
                }
            )

    slf_path = aux_root / "stock_list_full.parquet"
    if slf_path.is_file():
        slf_df = pl.read_parquet(slf_path)
        slf_dup = int(slf_df["symbol"].is_duplicated().sum())
        slf_inv = int(
            slf_df.filter(
                pl.col("list_date").is_not_null()
                & pl.col("delist_date").is_not_null()
                & (pl.col("list_date") > pl.col("delist_date"))
            ).height
        )
        dk_syms_set = set(
            str(s) for s in lf_dk.select(pl.col("thscode").unique()).collect()["thscode"].to_list()
        )
        missing_post = 0
        if dk_min_date:
            missing_post = int(
                slf_df.filter(
                    (pl.col("list_status") == "D")
                    & (pl.col("delist_date").is_not_null() & (pl.col("delist_date") >= dk_min_date))
                    & (~pl.col("symbol").is_in(list(dk_syms_set)))
                ).height
            )
        aux_summary["stock_list_full"] = {
            "rows": slf_df.height,
            "delisted_total": int(slf_df.filter(pl.col("list_status") == "D").height),
            "missing_post_start_delisted": missing_post,
            "dup_keys": slf_dup,
            "inverted_dates": slf_inv,
        }
        if slf_dup > 0 or slf_inv > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "stock_list_full",
                    "dup": slf_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": slf_inv,
                    "action": "stop",
                    "note": f"stock_list_full 存在重复代码({slf_dup})或上市/退市日倒挂({slf_inv})",
                }
            )
        if missing_post > 0:
            report_rows.append(
                {
                    "scope": "survivorship",
                    "code": "stock_list_full",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": missing_post,
                    "action": "review",
                    "note": f"{missing_post} 只 {dk_min_date} 后退市股未在 daily_k 中找到日线",
                }
            )

    # 扩展 10 表质量、主键与 PIT 审计：block_trades / northbound_flow / southbound_flow / dragon_tiger / margin_trading / 股东 5 表
    dt_parts = sorted((aux_root / "dragon_tiger").glob("*.parquet")) if (aux_root / "dragon_tiger").is_dir() else []
    if dt_parts:
        bad_dt = int(
            pl.scan_parquet([str(p) for p in dt_parts])
            .filter(
                (pl.col("billboard_amount") < 0)
                | (pl.col("amount") < 0)
                | (pl.col("inst_buy_amount") < 0)
                | (pl.col("inst_sell_amount") < 0)
            )
            .select(pl.len())
            .collect()
            .item()
        )
        if bad_dt > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "dragon_tiger",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": bad_dt,
                    "action": "stop",
                    "note": f"dragon_tiger 存在 {bad_dt} 行负成交额/机构买卖额",
                }
            )

    mt_parts = sorted((aux_root / "margin_trading").glob("*.parquet")) if (aux_root / "margin_trading").is_dir() else []
    if mt_parts:
        bad_mt = int(
            pl.scan_parquet([str(p) for p in mt_parts])
            .filter(
                (pl.col("financing_balance") < 0)
                | (pl.col("short_balance") < 0)
                | (pl.col("margin_total_balance") < 0)
                | (pl.col("short_volume") < 0)
            )
            .select(pl.len())
            .collect()
            .item()
        )
        if bad_mt > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "margin_trading",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": bad_mt,
                    "action": "stop",
                    "note": f"margin_trading 存在 {bad_mt} 行负两融余额或负融券余量",
                }
            )

    bt_parts = sorted((aux_root / "block_trades").glob("*.parquet")) if (aux_root / "block_trades").is_dir() else []
    if bt_parts:
        lf_bt = pl.scan_parquet([str(p) for p in bt_parts])
        bt_stats = lf_bt.select(
            [
                pl.len().alias("rows"),
                pl.col("trade_date").min().alias("min_date"),
                pl.col("trade_date").max().alias("max_date"),
                (
                    pl.col("symbol").is_null()
                    | pl.col("trade_date").is_null()
                    | (pl.col("deal_price") <= 0)
                    | (pl.col("volume") < 0)
                    | (pl.col("amount") < 0)
                )
                .sum()
                .alias("bad_rows"),
            ]
        ).collect().to_dicts()[0]
        aux_summary["block_trades"] = bt_stats
        if int(bt_stats["bad_rows"]) > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "block_trades",
                    "dup": 0,
                    "price": int(bt_stats["bad_rows"]),
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 0,
                    "action": "stop",
                    "note": f"block_trades 存在 {int(bt_stats['bad_rows'])} 行空键或<=0成交价/负量额",
                }
            )
        bt_max = str(bt_stats["max_date"]) if bt_stats.get("max_date") else None
        if dk_max_date and bt_max and bt_max < dk_max_date:
            report_rows.append(
                {
                    "scope": "aux_lag",
                    "code": "block_trades",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 1,
                    "action": "review",
                    "note": f"aux/block_trades 截止 {bt_max} 落后于 daily_k ({dk_max_date})",
                }
            )

    nb_path = aux_root / "northbound_flow.parquet"
    if nb_path.is_file():
        nb_df = pl.read_parquet(nb_path)
        nb_dup = int(nb_df["trade_date"].is_duplicated().sum()) if nb_df.height > 0 else 0
        nb_pit_bad = int(
            nb_df.filter(
                (
                    (pl.col("trade_date") >= "2024-08-19")
                    & (
                        (pl.col("disclosure_era") != "turnover")
                        | pl.col("sh_net_buy").is_not_null()
                        | pl.col("sz_net_buy").is_not_null()
                        | pl.col("total_net_buy").is_not_null()
                        | pl.col("sh_buy_amount").is_not_null()
                        | pl.col("sh_sell_amount").is_not_null()
                        | pl.col("sz_buy_amount").is_not_null()
                        | pl.col("sz_sell_amount").is_not_null()
                    )
                )
                | ((pl.col("trade_date") < "2024-08-19") & (pl.col("disclosure_era") != "net_buy"))
            ).height
        )
        nb_neg = int(
            nb_df.filter(
                (pl.col("sh_turnover") < 0) | (pl.col("sz_turnover") < 0) | (pl.col("total_turnover") < 0)
            ).height
        )
        nb_max = str(nb_df["trade_date"].max()) if nb_df.height > 0 else None
        aux_summary["northbound_flow"] = {
            "rows": nb_df.height,
            "min_date": str(nb_df["trade_date"].min()) if nb_df.height > 0 else None,
            "max_date": nb_max,
            "dup_keys": nb_dup,
            "cutover_violations": nb_pit_bad,
        }
        if nb_dup > 0 or nb_pit_bad > 0 or nb_neg > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "northbound_flow",
                    "dup": nb_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": nb_pit_bad + nb_neg,
                    "action": "stop",
                    "note": f"northbound_flow 存在重复({nb_dup})、2024-08-19口径违例({nb_pit_bad})或负成交额({nb_neg})",
                }
            )
        if dk_max_date and nb_max and nb_max < dk_max_date:
            report_rows.append(
                {
                    "scope": "aux_lag",
                    "code": "northbound_flow",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 1,
                    "action": "review",
                    "note": f"aux/northbound_flow 截止 {nb_max} 落后于 daily_k ({dk_max_date})",
                }
            )

    sb_path = aux_root / "southbound_flow.parquet"
    if sb_path.is_file():
        sb_df = pl.read_parquet(sb_path)
        sb_dup = int(sb_df["trade_date"].is_duplicated().sum()) if sb_df.height > 0 else 0
        sb_neg = int(
            sb_df.filter(
                (pl.col("sh_turnover") < 0) | (pl.col("sz_turnover") < 0) | (pl.col("total_turnover") < 0)
            ).height
        )
        sb_max = str(sb_df["trade_date"].max()) if sb_df.height > 0 else None
        aux_summary["southbound_flow"] = {
            "rows": sb_df.height,
            "min_date": str(sb_df["trade_date"].min()) if sb_df.height > 0 else None,
            "max_date": sb_max,
            "dup_keys": sb_dup,
            "neg_turnover": sb_neg,
        }
        if sb_dup > 0 or sb_neg > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "southbound_flow",
                    "dup": sb_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": sb_neg,
                    "action": "stop",
                    "note": f"southbound_flow 存在重复({sb_dup})或负成交额({sb_neg})",
                }
            )
        if dk_max_date and sb_max and sb_max < dk_max_date:
            report_rows.append(
                {
                    "scope": "aux_lag",
                    "code": "southbound_flow",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": 1,
                    "action": "review",
                    "note": f"aux/southbound_flow 截止 {sb_max} 落后于 daily_k ({dk_max_date})",
                }
            )

    sc_path = aux_root / "shareholder_count.parquet"
    if sc_path.is_file():
        sc_df = pl.read_parquet(sc_path)
        sc_dup = int(sc_df.select(["symbol", "end_date", "ann_date"]).is_duplicated().sum()) if sc_df.height > 0 else 0
        sc_bad = int(
            sc_df.filter(
                pl.col("symbol").is_null()
                | pl.col("end_date").is_null()
                | pl.col("ann_date").is_null()
                | (pl.col("holder_num") < 0)
            ).height
        )
        aux_summary["shareholder_count"] = {
            "rows": sc_df.height,
            "min_ann_date": str(sc_df["ann_date"].min()) if sc_df.height > 0 else None,
            "max_ann_date": str(sc_df["ann_date"].max()) if sc_df.height > 0 else None,
            "null_holder_num": int(sc_df.filter(pl.col("holder_num").is_null()).height),
            "dup_keys": sc_dup,
        }
        if sc_dup > 0 or sc_bad > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "shareholder_count",
                    "dup": sc_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": sc_bad,
                    "action": "stop",
                    "note": f"shareholder_count 存在重复主键({sc_dup})或空键/负户数({sc_bad})",
                }
            )

    t10_path = aux_root / "top10_holders.parquet"
    if t10_path.is_file():
        t10_df = pl.read_parquet(t10_path)
        t10_dup = int(t10_df.select(["symbol", "scope", "end_date", "ann_date"]).is_duplicated().sum()) if t10_df.height > 0 else 0
        t10_bad = int(
            t10_df.filter(
                pl.col("symbol").is_null()
                | pl.col("end_date").is_null()
                | pl.col("ann_date").is_null()
                | (pl.col("top10_hold_shares") < 0)
                | (pl.col("holder_record_count") < 0)
                | (pl.col("top10_float_ratio") < 0)
                | (pl.col("top10_hold_ratio") < 0)
            ).height
        )
        t10_over = int(
            t10_df.filter((pl.col("top10_float_ratio") > 100.5) | (pl.col("top10_hold_ratio") > 100.5)).height
        )
        aux_summary["top10_holders"] = {
            "rows": t10_df.height,
            "min_ann_date": str(t10_df["ann_date"].min()) if t10_df.height > 0 else None,
            "max_ann_date": str(t10_df["ann_date"].max()) if t10_df.height > 0 else None,
            "dup_keys": t10_dup,
            "over_100_ratio_rows": t10_over,
        }
        if t10_dup > 0 or t10_bad > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "top10_holders",
                    "dup": t10_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": t10_bad,
                    "action": "stop",
                    "note": f"top10_holders 存在重复主键({t10_dup})或负值异常({t10_bad})",
                }
            )
        if t10_over > 0:
            report_rows.append(
                {
                    "scope": "aux_notice",
                    "code": "top10_holders",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": t10_over,
                    "action": "review",
                    "note": f"top10_holders 存在 {t10_over} 行持股比例 > 100.5%",
                }
            )

    ht_path = aux_root / "holder_trade.parquet"
    if ht_path.is_file():
        ht_df = pl.read_parquet(ht_path)
        ht_bad = int(
            ht_df.filter(
                pl.col("symbol").is_null()
                | pl.col("ann_date").is_null()
                | (~pl.col("in_de").is_in(["IN", "DE"]))
                | (pl.col("change_vol") < 0)
                | (pl.col("change_ratio") < 0)
            ).height
        )
        aux_summary["holder_trade"] = {
            "rows": ht_df.height,
            "min_ann_date": str(ht_df["ann_date"].min()) if ht_df.height > 0 else None,
            "max_ann_date": str(ht_df["ann_date"].max()) if ht_df.height > 0 else None,
            "null_change_vol": int(ht_df.filter(pl.col("change_vol").is_null()).height),
        }
        if ht_bad > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "holder_trade",
                    "dup": 0,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": ht_bad,
                    "action": "stop",
                    "note": f"holder_trade 存在 {ht_bad} 行非法方向/空键/负变动值",
                }
            )

    ep_path = aux_root / "equity_pledge.parquet"
    if ep_path.is_file():
        ep_df = pl.read_parquet(ep_path)
        ep_dup = int(ep_df.select(["symbol", "end_date"]).is_duplicated().sum()) if ep_df.height > 0 else 0
        ep_pit_bad = int(
            ep_df.filter(
                pl.col("effective_date").is_null()
                | pl.col("end_date").is_null()
                | (
                    pl.col("effective_date").str.to_date("%Y-%m-%d")
                    <= (pl.col("end_date").str.to_date("%Y-%m-%d") + pl.duration(days=4))
                )
            ).height
        )
        ep_neg = int(
            ep_df.filter(
                (pl.col("pledge_count") < 0)
                | (pl.col("unrest_pledge") < 0)
                | (pl.col("rest_pledge") < 0)
                | (pl.col("total_share") < 0)
                | (pl.col("pledge_ratio") < 0)
            ).height
        )
        aux_summary["equity_pledge"] = {
            "rows": ep_df.height,
            "min_end_date": str(ep_df["end_date"].min()) if ep_df.height > 0 else None,
            "max_end_date": str(ep_df["end_date"].max()) if ep_df.height > 0 else None,
            "dup_keys": ep_dup,
            "pit_violations": ep_pit_bad,
        }
        if ep_dup > 0 or ep_pit_bad > 0 or ep_neg > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "equity_pledge",
                    "dup": ep_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": ep_pit_bad + ep_neg,
                    "action": "stop",
                    "note": f"equity_pledge 存在重复({ep_dup})、滞后<5日PIT违例({ep_pit_bad})或负值({ep_neg})",
                }
            )

    sf_path = aux_root / "share_float.parquet"
    if sf_path.is_file():
        sf_df = pl.read_parquet(sf_path)
        sf_dup = (
            int(sf_df.select(["symbol", "ann_date", "float_date", "holder_name", "share_type"]).is_duplicated().sum())
            if sf_df.height > 0
            else 0
        )
        sf_bad = int(
            sf_df.filter(
                pl.col("symbol").is_null()
                | pl.col("ann_date").is_null()
                | pl.col("float_date").is_null()
                | (pl.col("float_share") < 0)
                | (pl.col("float_ratio") < 0)
            ).height
        )
        aux_summary["share_float"] = {
            "rows": sf_df.height,
            "min_float_date": str(sf_df["float_date"].min()) if sf_df.height > 0 else None,
            "max_float_date": str(sf_df["float_date"].max()) if sf_df.height > 0 else None,
            "max_ann_date": str(sf_df["ann_date"].max()) if sf_df.height > 0 else None,
            "dup_keys": sf_dup,
        }
        if sf_dup > 0 or sf_bad > 0:
            report_rows.append(
                {
                    "scope": "aux",
                    "code": "share_float",
                    "dup": sf_dup,
                    "price": 0,
                    "ohlc": 0,
                    "unit": 0,
                    "late_unit": 0,
                    "other_issue": sf_bad,
                    "action": "stop",
                    "note": f"share_float 存在重复事件({sf_dup})或空键/负解禁股数({sf_bad})",
                }
            )

    for sym_s in sorted(symbol_issues):
        rec = symbol_issues[sym_s]
        report_rows.append(
            {
                "scope": rec["scope"],
                "code": rec["code"],
                "dup": rec["dup"],
                "price": rec["price"],
                "ohlc": rec["ohlc"],
                "unit": rec["unit"],
                "late_unit": rec["late_unit"],
                "other_issue": rec["other_issue"],
                "action": rec["action"],
                "note": "；".join(rec["notes"]),
            }
        )

    sev_rank = {"stop": 0, "review": 1, "auto": 2}
    report_rows.sort(key=lambda r: (sev_rank.get(str(r["action"]), 9), str(r["scope"]), str(r["code"])))

    stop_cnt = sum(1 for r in report_rows if r["action"] == "stop")
    review_cnt = sum(1 for r in report_rows if r["action"] == "review")
    auto_cnt = sum(1 for r in report_rows if r["action"] == "auto")

    out_csv_path: Path | None = None
    if write_report:
        out_csv_path = report_path or (hist_dir / "health_report.csv")
        _write_csv_atomic(
            report_rows,
            ["scope", "code", "dup", "price", "ohlc", "unit", "late_unit", "other_issue", "action", "note"],
            out_csv_path,
        )

    return {
        "checked_at": now_shanghai().isoformat(),
        "ok": stop_cnt == 0,
        "stop_count": stop_cnt,
        "review_count": review_cnt,
        "auto_count": auto_cnt,
        "daily_k": {
            "total_rows": int(dk_basic["total_rows"]),
            "total_symbols": int(dk_basic["total_symbols"]),
            "min_date": dk_min_date,
            "max_date": dk_max_date,
            "dup_rows": dup_rows_total,
            "bad_price_rows": int(dk_basic["bad_price_rows"]),
            "bad_ohlc_rows": int(dk_basic["bad_ohlc_rows"]),
            "vwap_mismatch_rows": vwap_total,
            "vwap_mismatch_bj_rows": vwap_bj_rows,
            "vwap_mismatch_non_bj_rows": vwap_non_bj_rows,
            "non_calendar_days": non_cal_days,
            "missing_calendar_days": missing_cal_days,
        },
        "adjustment_events": adj_summary,
        "derived": derived_summary,
        "aux": aux_summary,
        "issues": report_rows[:100],
        "total_report_rows": len(report_rows),
        "report_file": str(out_csv_path) if out_csv_path is not None else None,
        "duration_sec": round(time_mod.monotonic() - t0, 3),
    }


def _assert_archive_sanitized(archive_dir: Path) -> None:
    """扫描导出目录确保绝不包含 .env、密钥、私人路径或配置等敏感文件。"""
    for item in archive_dir.rglob("*"):
        if not item.is_file():
            continue
        name = item.name
        if name.startswith("."):
            continue
        if name in _FORBIDDEN_ARCHIVE_FILENAMES or name.endswith(_FORBIDDEN_ARCHIVE_SUFFIXES):
            raise ValueError(f"云端归档目录包含禁止导出的敏感或内部文件: {item.relative_to(archive_dir)}")
        if name.endswith((".json", ".md", ".csv")):
            text = item.read_text(encoding="utf-8", errors="ignore")
            for needle in ("FUYAO_API_KEY", "TUSHARE_TOKEN", "QuantPrivate", "C:\\Users\\", "/Users/"):
                if needle in text:
                    raise ValueError(f"云端归档文件 {item.name} 检测到敏感文本或本机路径片段: {needle}")


def _build_colab_readme(max_trade_date: str | None, include_adjusted_daily: bool) -> str:
    adj_line = (
        "- `adjusted_daily/year=YYYY.parquet`：已计算好的因果后复权宽表，含 `adj_factor`、`adj_close`、`prev_close`、`pct_change`、`suspended`（Colab 推荐优先直读）。\n"
        if include_adjusted_daily
        else ""
    )
    return (
        "# QuantLocal 云端量化数据归档（Colab 只读版）\n\n"
        f"- 最新交易日覆盖：`{max_trade_date or 'unknown'}`\n"
        "- 全表统一主键：`symbol`（如 `000001.SZ`）、`trade_date`（`YYYY-MM-DD` 字符串，板块指数表为 `board_code` + `trade_date`；分钟线为 `symbol` + `trade_time`）。\n"
        "- 全表统一单位：股价 `CNY/share`、成交量与股本 `shares`（股）、成交额与市值 `CNY`（元，`southbound_flow` 为 `HKD`）、涨跌幅与换手率 `%`。\n\n"
        "## 目录说明\n"
        "- `daily_k/year=YYYY.parquet`：统一字段后的原始不复权日线（`symbol, trade_date, open, high, low, close, volume, amount`）。\n"
        f"{adj_line}"
        "- `adjustment_events.parquet` & `delisted_adjustment_events.parquet`：分红/送转/配股除权事件（`symbol, ex_date, ...`）。\n"
        "- `aux/`：23 张辅助表：\n"
        "  - 基础与日频截面：`daily_metrics/`、`stock_st.parquet`、`sw_industry.parquet`、`financial_events.parquet`、`stock_list_full.parquet`、`trade_cal.parquet`、`price_limits/`、`limit_pool/`、`limit_stats/`、`stock_moneyflow/`、`concept_list/`、`concept_members/`、`board_index_bars/`；\n"
        "  - 股东筹码事件/周报表（严格 PIT）：`shareholder_count.parquet`（`ann_date < trade_date`）、`top10_holders.parquet`、`holder_trade.parquet`、`equity_pledge.parquet`（`effective_date = end_date + 5d <= trade_date`）、`share_float.parquet`（`float_share` 原值即股）；\n"
        "  - 资金与交易扩展表：`dragon_tiger/`（含营业部席位嵌套列表 `seats`）、`margin_trading/`（含补齐后的 `financing_mv_ratio_pct`）、`block_trades/`、`northbound_flow.parquet`（严格遵守 `2024-08-19` 披露分界）、`southbound_flow.parquet`（港币 `HKD` 每日净流量）。\n"
        "- `minute_bars/`：历史分钟 K 线按月流式归档（不占用本地盘，直接挂 Google Drive 读取）：\n"
        "  - `minute_bars/5m/year=YYYY/month=YYYY-MM.parquet`（5 分钟线）\n"
        "  - `minute_bars/1m/year=YYYY/month=YYYY-MM.parquet`（1 分钟线）\n"
        "  - 统一字段：`symbol, trade_time, open, high, low, close, volume, amount`（不复权，`volume` 为股、`amount` 为元）。\n"
        "- `health_report.csv` & `archive_manifest.json`：行级体检异常清单与文件校验和清单。\n\n"
        "## 口径注意\n"
        "1. `daily_k` 与 `adjusted_daily` 为**停牌日不写行**的窄表；计算均线/收益前若需按交易所自然交易日对齐，请结合 `aux/trade_cal.parquet` 判定。\n"
        "2. 北交所（`.BJ`）个股因大宗/盘后协议成交并入全日成交量额，部分交易日 `amount / volume` 均价会偏离 `[low, high]`（明细见 `health_report.csv`）。\n"
        "3. `aux/financial_events.parquet`、`shareholder_count.parquet`、`top10_holders.parquet`、`holder_trade.parquet`、`share_float.parquet` 与 `equity_pledge.parquet` 均需在查询时过滤 `ann_date < trade_date`（或 `effective_date <= trade_date`），严禁前视。\n"
        "4. `aux/northbound_flow.parquet` 自 `2024-08-19` 起 `disclosure_era == 'turnover'`，净买额/买卖额字段严格保持 `null`。\n\n"
        "## Colab 快速读取示例\n"
        "```python\n"
        "from google.colab import drive\n"
        "import polars as pl\n\n"
        "drive.mount('/content/drive')\n"
        "BASE = '/content/drive/MyDrive/Colab Notebooks/quant_data'\n\n"
        "# 1. 日线与辅助表\n"
        "bars = pl.scan_parquet(f'{BASE}/adjusted_daily/year=202*.parquet').filter(pl.col('symbol') == '600519.SH').collect()\n"
        "metrics = pl.scan_parquet(f'{BASE}/aux/daily_metrics/year=2026.parquet').collect()\n"
        "nb = pl.read_parquet(f'{BASE}/aux/northbound_flow.parquet')\n"
        "dt = pl.scan_parquet(f'{BASE}/aux/dragon_tiger/year=2026.parquet').filter(pl.col('inst_seat_count') > 0).collect()\n\n"
        "# 2. 按月/按年懒加载分钟线（先过滤 symbol 与 trade_time 再 collect，节省内存）\n"
        "m5 = (\n"
        "    pl.scan_parquet(f'{BASE}/minute_bars/5m/year=2026/month=2026-*.parquet')\n"
        "    .filter((pl.col('symbol') == '000001.SZ') & (pl.col('trade_time') >= '2026-11-01'))\n"
        "    .sort('trade_time')\n"
        "    .collect()\n"
        ")\n"
        "m1 = (\n"
        "    pl.scan_parquet(f'{BASE}/minute_bars/1m/year=2026/month=2026-11.parquet')\n"
        "    .filter(pl.col('symbol').is_in(['600519.SH', '300750.SZ']))\n"
        "    .collect()\n"
        ")\n"
        "```\n"
    )


def export_cloud_archive(
    settings: Settings,
    dest_dir: Path | None = None,
    *,
    include_adjusted_daily: bool = True,
    run_audit: bool = True,
) -> dict[str, Any]:
    """导出字段统一、去敏感、带 SHA-256 清单与体检报告的只读云端归档目录（增量跳过未变历史分区）。"""
    import polars as pl

    t0 = time_mod.monotonic()
    hist_dir = _history_root(settings)
    out_dir = (dest_dir or (settings.path("data") / "cloud_archive")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = settings.path("data") / ".cloud_export_state.json"
    prev_state = _load_json_dict(state_path)
    prev_files_fp = prev_state.get("sources", {}) if isinstance(prev_state.get("sources"), dict) else {}
    new_sources_fp: dict[str, Any] = {}

    if include_adjusted_daily:
        all_dk_parts = sorted((hist_dir / "daily_k").glob("year=*.parquet"))
        fp = _compute_history_fingerprint(hist_dir, all_dk_parts)
        if _load_derived_cache_meta(_derived_cache_dir(hist_dir), fp) is None:
            load_history_panel(settings, apply_symbol_continuity=True)

    audit_summary: dict[str, Any] | None = None
    if run_audit:
        audit_summary = audit_history_quality(settings, write_report=True)
        if not audit_summary["ok"]:
            raise ValueError(
                f"历史库体检存在 {audit_summary['stop_count']} 项阻断级异常（stop），已中止云端归档导出；"
                f"请先核查 {audit_summary.get('report_file')}"
            )

    exported_files_meta: dict[str, dict[str, Any]] = {}
    written_rel_paths: list[str] = []
    skipped_rel_paths: list[str] = []
    expected_rel_paths: set[str] = set()

    def _record_exported(rel_path: str, file_path: Path, *, rows: int | None = None, columns: list[str] | None = None, min_date: str | None = None, max_date: str | None = None) -> None:
        expected_rel_paths.add(rel_path)
        prev_meta = (prev_state.get("manifest_files") or {}).get(rel_path)
        sz = int(file_path.stat().st_size)
        if prev_meta and prev_meta.get("bytes") == sz and rel_path in skipped_rel_paths:
            exported_files_meta[rel_path] = dict(prev_meta)
            return
        meta: dict[str, Any] = {
            "bytes": sz,
            "sha256": _sha256_file(file_path),
        }
        if rows is not None:
            meta["rows"] = int(rows)
        if columns is not None:
            meta["columns"] = list(columns)
        if min_date is not None:
            meta["min_date"] = min_date
        if max_date is not None:
            meta["max_date"] = max_date
        exported_files_meta[rel_path] = meta

    def _scan_parquet_meta(pq_path: Path) -> tuple[int, list[str], str | None, str | None]:
        lf_m = pl.scan_parquet(str(pq_path))
        cols_m = list(lf_m.collect_schema().names())
        if "trade_date" in cols_m:
            st_m = (
                lf_m.select(
                    [
                        pl.len().alias("_rows"),
                        pl.col("trade_date").min().alias("_min_d"),
                        pl.col("trade_date").max().alias("_max_d"),
                    ]
                )
                .collect()
                .to_dicts()[0]
            )
            rows_m = int(st_m["_rows"])
            min_m = str(st_m["_min_d"]) if rows_m > 0 and st_m.get("_min_d") is not None else None
            max_m = str(st_m["_max_d"]) if rows_m > 0 and st_m.get("_max_d") is not None else None
            return rows_m, cols_m, min_m, max_m
        rows_m = int(lf_m.select(pl.len()).collect().item())
        return rows_m, cols_m, None, None

    # 1. 导出统一字段版 daily_k/year=YYYY.parquet
    dk_dir = hist_dir / "daily_k"
    out_dk_dir = out_dir / "daily_k"
    out_dk_dir.mkdir(parents=True, exist_ok=True)
    for src_part in sorted(dk_dir.glob("year=*.parquet")):
        rel = f"daily_k/{src_part.name}"
        dest_part = out_dk_dir / src_part.name
        src_sig = _source_fp([src_part])[0]
        new_sources_fp[rel] = src_sig
        if dest_part.is_file() and prev_files_fp.get(rel) == src_sig:
            skipped_rel_paths.append(rel)
            _record_exported(rel, dest_part)
            continue
        raw_df = pl.read_parquet(src_part)
        uni_df = (
            raw_df.select(
                [
                    pl.col("thscode").cast(pl.String).alias("symbol"),
                    (((pl.col("date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.strftime("%Y-%m-%d")).alias(
                        "trade_date"
                    ),
                    *[
                        pl.when(pl.col(src_c).cast(pl.Float64) > 0)
                        .then(pl.col(src_c).cast(pl.Float64))
                        .otherwise(None)
                        .alias(dst_c)
                        for src_c, dst_c in (
                            ("open_price", "open"),
                            ("high_price", "high"),
                            ("low_price", "low"),
                            ("close_price", "close"),
                        )
                    ],
                    pl.col("volume").cast(pl.Float64).alias("volume"),
                    pl.col("turnover").cast(pl.Float64).alias("amount"),
                ]
            )
            .sort(["symbol", "trade_date"])
        )
        wrote = _atomic_write_parquet(uni_df, dest_part, skip_if_unchanged=True)
        if wrote:
            written_rel_paths.append(rel)
        else:
            skipped_rel_paths.append(rel)
        _record_exported(
            rel,
            dest_part,
            rows=uni_df.height,
            columns=uni_df.columns,
            min_date=str(uni_df["trade_date"].min()) if uni_df.height > 0 else None,
            max_date=str(uni_df["trade_date"].max()) if uni_df.height > 0 else None,
        )

    # 2. 导出统一字段版除权表（合并同日多事件，字段 symbol + ex_date）
    for src_name in ("adjustment_events.parquet", "delisted_adjustment_events.parquet"):
        src_p = hist_dir / src_name
        if not src_p.is_file():
            continue
        dest_p = out_dir / src_name
        src_sig = _source_fp([src_p])[0]
        new_sources_fp[src_name] = src_sig
        if dest_p.is_file() and prev_files_fp.get(src_name) == src_sig:
            skipped_rel_paths.append(src_name)
            _record_exported(src_name, dest_p)
            continue
        if src_name == "adjustment_events.parquet":
            # 单表先通过临时过滤仅读主表聚合结果；避免把退市补充表混入主表
            raw_ev = pl.read_parquet(src_p).select(
                [
                    pl.col("thscode").cast(pl.String),
                    pl.col("ex_date_ms").cast(pl.Int64),
                    pl.col("dividend_per_share").cast(pl.Float64).fill_null(0.0),
                    pl.col("per_share_bonus").cast(pl.Float64).fill_null(0.0),
                    pl.col("allotment_ratio").cast(pl.Float64).fill_null(0.0),
                    pl.col("allotment_price").cast(pl.Float64).fill_null(0.0),
                ]
            )
            from data.history import _aggregate_same_day_adjustment_events

            ev_df = _aggregate_same_day_adjustment_events(raw_ev)
        else:
            ev_df = pl.read_parquet(src_p)
        uni_ev = (
            ev_df.select(
                [
                    pl.col("thscode").cast(pl.String).alias("symbol"),
                    (((pl.col("ex_date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.strftime("%Y-%m-%d")).alias(
                        "ex_date"
                    ),
                    pl.col("dividend_per_share").cast(pl.Float64),
                    pl.col("per_share_bonus").cast(pl.Float64),
                    pl.col("allotment_ratio").cast(pl.Float64),
                    pl.col("allotment_price").cast(pl.Float64),
                ]
            )
            .sort(["symbol", "ex_date"])
        )
        wrote = _atomic_write_parquet(uni_ev, dest_p, skip_if_unchanged=True)
        if wrote:
            written_rel_paths.append(src_name)
        else:
            skipped_rel_paths.append(src_name)
        _record_exported(
            src_name,
            dest_p,
            rows=uni_ev.height,
            columns=uni_ev.columns,
            min_date=str(uni_ev["ex_date"].min()) if uni_ev.height > 0 else None,
            max_date=str(uni_ev["ex_date"].max()) if uni_ev.height > 0 else None,
        )

    # 3. 导出统一字段版派生后复权表 adjusted_daily/（源表已标准化，仅在字节变动时原子拷贝）
    if include_adjusted_daily:
        der_src = _derived_cache_dir(hist_dir)
        out_der = out_dir / "adjusted_daily"
        out_der.mkdir(parents=True, exist_ok=True)
        for src_p in sorted(der_src.glob("*.parquet")):
            rel = f"adjusted_daily/{src_p.name}"
            dest_p = out_der / src_p.name
            src_sig = _source_fp([src_p])[0]
            new_sources_fp[rel] = src_sig
            if dest_p.is_file() and prev_files_fp.get(rel) == src_sig:
                skipped_rel_paths.append(rel)
                _record_exported(rel, dest_p)
                continue
            wrote = _atomic_copy_if_changed(src_p, dest_p)
            if wrote:
                written_rel_paths.append(rel)
                rows_d, cols_d, min_d, max_d = _scan_parquet_meta(dest_p)
                _record_exported(
                    rel,
                    dest_p,
                    rows=rows_d,
                    columns=cols_d,
                    min_date=min_d,
                    max_date=max_d,
                )
            else:
                skipped_rel_paths.append(rel)
                prev_meta = (prev_state.get("manifest_files") or {}).get(rel)
                if prev_meta and prev_meta.get("bytes") == int(dest_p.stat().st_size):
                    _record_exported(rel, dest_p)
                else:
                    rows_d, cols_d, min_d, max_d = _scan_parquet_meta(dest_p)
                    _record_exported(
                        rel,
                        dest_p,
                        rows=rows_d,
                        columns=cols_d,
                        min_date=min_d,
                        max_date=max_d,
                    )

    # 4. 导出 aux/ 全部标准化 Parquet 表（跳过 manifest.json 与隐藏文件）
    aux_src = hist_dir / "aux"
    out_aux = out_dir / "aux"
    if aux_src.is_dir():
        out_aux.mkdir(parents=True, exist_ok=True)
        for item in sorted(aux_src.rglob("*.parquet")):
            if item.name.startswith("."):
                continue
            sub_rel = item.relative_to(aux_src).as_posix()
            rel = f"aux/{sub_rel}"
            dest_p = out_aux / sub_rel
            src_sig = _source_fp([item])[0]
            new_sources_fp[rel] = src_sig
            if dest_p.is_file() and prev_files_fp.get(rel) == src_sig:
                skipped_rel_paths.append(rel)
                _record_exported(rel, dest_p)
                continue
            df_aux = pl.read_parquet(item)
            if item.name == "sw_industry.parquet" and {"in_date", "out_date"}.issubset(df_aux.columns):
                df_aux = df_aux.filter(pl.col("out_date").is_null() | (pl.col("in_date") <= pl.col("out_date")))
            wrote = _atomic_write_parquet(df_aux, dest_p, skip_if_unchanged=True)
            if wrote:
                written_rel_paths.append(rel)
            else:
                skipped_rel_paths.append(rel)
            _record_exported(
                rel,
                dest_p,
                rows=df_aux.height,
                columns=df_aux.columns,
                min_date=str(df_aux["trade_date"].min()) if "trade_date" in df_aux.columns and df_aux.height > 0 else None,
                max_date=str(df_aux["trade_date"].max()) if "trade_date" in df_aux.columns and df_aux.height > 0 else None,
            )

    # 5. 导出 health_report.csv、COLAB_README.md 与 archive_manifest.json
    hr_src = hist_dir / "health_report.csv"
    if hr_src.is_file():
        hr_dest = out_dir / "health_report.csv"
        hr_bytes = hr_src.read_bytes()
        if not hr_dest.is_file() or hr_dest.read_bytes() != hr_bytes:
            tmp_hr = hr_dest.with_name(f".health_report.csv.{os.getpid()}.{time_mod.time_ns()}.tmp")
            tmp_hr.write_bytes(hr_bytes)
            os.replace(tmp_hr, hr_dest)
            written_rel_paths.append("health_report.csv")
        else:
            skipped_rel_paths.append("health_report.csv")
        _record_exported("health_report.csv", hr_dest)

    max_trade_date = (audit_summary or {}).get("daily_k", {}).get("max_date")
    if max_trade_date is None:
        max_trade_date = max(
            (m["max_date"] for k, m in exported_files_meta.items() if k.startswith("daily_k/") and m.get("max_date")),
            default=None,
        )

    readme_text = _build_colab_readme(max_trade_date, include_adjusted_daily)
    readme_dest = out_dir / "COLAB_README.md"
    if not readme_dest.is_file() or readme_dest.read_text(encoding="utf-8") != readme_text:
        _atomic_write_text(readme_dest, readme_text)
        written_rel_paths.append("COLAB_README.md")
    else:
        skipped_rel_paths.append("COLAB_README.md")
    _record_exported("COLAB_README.md", readme_dest)

    # 清理导出目录中已失效的旧文件（如关闭 include_adjusted_daily 时残留文件）
    for existing in list(out_dir.rglob("*")):
        if not existing.is_file() or existing.name.startswith("."):
            continue
        rel = existing.relative_to(out_dir).as_posix()
        if rel != "archive_manifest.json" and rel not in expected_rel_paths:
            existing.unlink()

    manifest_path = out_dir / "archive_manifest.json"
    manifest_payload = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "generated_at": now_shanghai().isoformat(),
        "max_trade_date": max_trade_date,
        "include_adjusted_daily": include_adjusted_daily,
        "audit": {
            "ok": audit_summary["ok"] if audit_summary else None,
            "stop_count": audit_summary["stop_count"] if audit_summary else None,
            "review_count": audit_summary["review_count"] if audit_summary else None,
            "daily_k": audit_summary["daily_k"] if audit_summary else None,
        },
        "total_files": len(exported_files_meta),
        "total_bytes": sum(int(m["bytes"]) for m in exported_files_meta.values()),
        "files": {k: exported_files_meta[k] for k in sorted(exported_files_meta)},
    }
    skip_manifest = False
    if manifest_path.is_file() and not written_rel_paths:
        existing_manifest = _load_json_dict(manifest_path)
        if existing_manifest:
            existing_cmp = {k: v for k, v in existing_manifest.items() if k != "generated_at"}
            new_cmp = json.loads(
                json.dumps({k: v for k, v in manifest_payload.items() if k != "generated_at"}, ensure_ascii=False)
            )
            if existing_cmp == new_cmp:
                skip_manifest = True
    if skip_manifest:
        skipped_rel_paths.append("archive_manifest.json")
    else:
        _atomic_write_text(
            manifest_path,
            json.dumps(manifest_payload, ensure_ascii=False, indent=2),
        )
        written_rel_paths.append("archive_manifest.json")

    _assert_archive_sanitized(out_dir)
    _atomic_write_text(
        state_path,
        json.dumps({"sources": new_sources_fp, "manifest_files": exported_files_meta}, ensure_ascii=False),
    )

    return {
        "archive_dir": str(out_dir),
        "max_trade_date": max_trade_date,
        "total_files": len(exported_files_meta) + 1,
        "total_bytes": manifest_payload["total_bytes"] + int((out_dir / "archive_manifest.json").stat().st_size),
        "written_files": sorted(written_rel_paths),
        "skipped_files": sorted(skipped_rel_paths),
        "audit": audit_summary,
        "duration_sec": round(time_mod.monotonic() - t0, 3),
    }


_GDRIVE_TRANSIENT_MARKERS = (
    "ratelimitexceeded",
    "rate_limit_exceeded",
    "userratelimitexceeded",
    "quota exceeded",
    "quotaexceeded",
    "quota_exceeded",
    "requests per minute",
    "defaultperminute",
    "quota_limit",
    "too many requests",
    "error 429",
    "error 500",
    "error 502",
    "error 503",
    "timed out",
    "connection reset",
)


def _default_gdrive_runner(args: list[str]) -> tuple[int, str, str]:
    exe = shutil.which("gdrive")
    if not exe:
        raise RuntimeError(
            "未在 PATH 中找到 gdrive 可执行文件；请确认已安装并登录 Google Drive 插件"
        )
    delays = (10.0, 25.0, 45.0, 70.0, 90.0)
    last_res: tuple[int, str, str] = (1, "", "")
    for attempt in range(len(delays) + 1):
        if attempt > 0:
            time_mod.sleep(delays[attempt - 1])
        else:
            time_mod.sleep(0.6)
        proc = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
        last_res = (proc.returncode, proc.stdout, proc.stderr)
        if proc.returncode == 0:
            return last_res
        combined_low = f"{proc.stderr}\n{proc.stdout}".lower()
        if not any(marker in combined_low for marker in _GDRIVE_TRANSIENT_MARKERS):
            return last_res
    return last_res


_GDRIVE_TEXT_ID_RE = re.compile(r"\(ID:\s*([A-Za-z0-9_-]+)\)")


def _parse_gdrive_json(stdout: str, context: str) -> Any:
    text = (stdout or "").strip()
    if not text:
        raise RuntimeError(f"gdrive {context} 返回空输出")
    try:
        return json.loads(text)
    except ValueError as exc:
        raise RuntimeError(f"gdrive {context} JSON 解析失败: {text[:300]}") from exc


def _extract_gdrive_id_from_output(stdout: str, context: str) -> str:
    text = (stdout or "").strip()
    if not text:
        raise RuntimeError(f"gdrive {context} 返回空输出")
    try:
        payload = json.loads(text)
    except ValueError:
        m = _GDRIVE_TEXT_ID_RE.search(text)
        if m:
            return m.group(1)
        raise RuntimeError(f"gdrive {context} 无法提取文件/目录 ID: {text[:300]}")
    if isinstance(payload, list) and payload and isinstance(payload[0], dict) and payload[0].get("id"):
        return str(payload[0]["id"])
    if isinstance(payload, dict) and payload.get("id"):
        return str(payload["id"])
    raise RuntimeError(f"gdrive {context} 返回缺少 id: {payload!r}")


def _list_gdrive_folder(
    folder_id: str | None,
    runner: Callable[[list[str]], tuple[int, str, str]],
) -> dict[str, dict[str, Any]]:
    args = ["readonly", "ls"]
    if folder_id is not None:
        args.extend([folder_id, "--max", "0"])
    else:
        args.extend(["--max", "200"])
    args.append("--json")
    rc, out, err = runner(args)
    if rc != 0:
        raise RuntimeError(f"gdrive readonly ls 失败 (rc={rc}): {err.strip() or out.strip()}")
    raw = _parse_gdrive_json(out, "ls")
    items = raw if isinstance(raw, list) else (raw.get("files", []) if isinstance(raw, dict) else [])
    by_name: dict[str, dict[str, Any]] = {}
    for entry in items:
        if isinstance(entry, dict) and entry.get("name") and entry.get("id"):
            by_name[str(entry["name"])] = entry
    return by_name


def _ensure_gdrive_folder(
    name: str,
    parent_id: str | None,
    runner: Callable[[list[str]], tuple[int, str, str]],
    dir_cache: dict[tuple[str | None, str], str],
    folder_listing_cache: dict[str | None, dict[str, dict[str, Any]]],
) -> str:
    cache_key = (parent_id, name)
    if cache_key in dir_cache:
        return dir_cache[cache_key]
    listing = folder_listing_cache.get(parent_id)
    if listing is None:
        listing = _list_gdrive_folder(parent_id, runner)
        folder_listing_cache[parent_id] = listing
    existing = listing.get(name)
    if existing and existing.get("mimeType") == "application/vnd.google-apps.folder":
        fid = str(existing["id"])
        dir_cache[cache_key] = fid
        return fid

    args = ["mutate", "mkdir", name]
    if parent_id is not None:
        args.extend(["--parent", parent_id])
    args.append("--json")
    rc, out, err = runner(args)
    if rc != 0:
        raise RuntimeError(f"gdrive mutate mkdir {name} 失败 (rc={rc}): {err.strip() or out.strip()}")
    fid = _extract_gdrive_id_from_output(out, f"mkdir {name}")
    listing[name] = {"id": fid, "name": name, "mimeType": "application/vnd.google-apps.folder"}
    dir_cache[cache_key] = fid
    return fid


def _infer_min_history_date(settings: Settings, fallback_end_iso: str) -> str:
    hist_dir = _history_root(settings)
    dk_dir = hist_dir / "daily_k"
    if dk_dir.is_dir():
        years = sorted(
            int(p.stem.split("=", 1)[1])
            for p in dk_dir.glob("year=*.parquet")
            if "=" in p.stem and p.stem.split("=", 1)[1].isdigit()
        )
        if years:
            return f"{years[0]}-01-01"
    return (date.fromisoformat(fallback_end_iso) - timedelta(days=45)).isoformat()


_ARCHIVE_UNSET = object()


def sync_archive_to_gdrive(
    settings: Settings,
    archive_dir: Path | None = None,
    *,
    folder_name: str | None = None,
    parent_folder_name: Any = _ARCHIVE_UNSET,
    parent_folder_id: str | None = None,
    runner: Callable[[list[str]], tuple[int, str, str]] | None = None,
) -> dict[str, Any]:
    """将云端归档目录按文件 SHA-256 增量同步至 Google Drive（新增 upload / 变更原地 update / 未变跳过）。"""
    from core.config import _UNSET as _CFG_UNSET, resolve_cloud_archive_folders

    eff_folder, eff_parent = resolve_cloud_archive_folders(
        settings,
        folder_name=folder_name,
        parent_folder_name=_CFG_UNSET if parent_folder_name is _ARCHIVE_UNSET else parent_folder_name,
    )
    folder_name = eff_folder
    parent_folder_name = eff_parent

    t0 = time_mod.monotonic()
    src_dir = (archive_dir or (settings.path("data") / "cloud_archive")).resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"云端归档目录不存在: {src_dir}")
    _assert_archive_sanitized(src_dir)

    run_fn = runner or _default_gdrive_runner
    sync_state_path = settings.path("data") / ".gdrive_sync_state.json"
    sync_state = _load_json_dict(sync_state_path)
    synced_files: dict[str, dict[str, Any]] = (
        dict(sync_state.get("files")) if isinstance(sync_state.get("files"), dict) else {}
    )
    saved_folders: dict[str, str] = (
        dict(sync_state.get("folders")) if isinstance(sync_state.get("folders"), dict) else {}
    )

    dir_cache: dict[tuple[str | None, str], str] = {}
    folder_listing_cache: dict[str, dict[str, dict[str, Any]]] = {}

    base_parent_id = parent_folder_id or saved_folders.get("__parent__")
    if base_parent_id is None and parent_folder_name:
        base_parent_id = _ensure_gdrive_folder(parent_folder_name, None, run_fn, dir_cache, folder_listing_cache)
    if base_parent_id is not None:
        saved_folders["__parent__"] = base_parent_id

    target_root_id = sync_state.get("root_folder_id") if (
        sync_state.get("folder_name") == folder_name
        and sync_state.get("parent_folder_name") == parent_folder_name
    ) else None
    if not target_root_id:
        target_root_id = _ensure_gdrive_folder(folder_name, base_parent_id, run_fn, dir_cache, folder_listing_cache)
    target_root_id = str(target_root_id)

    def _resolve_folder(parts: tuple[str, ...]) -> str:
        if not parts:
            return target_root_id
        joined = "/".join(parts)
        if joined in saved_folders:
            return saved_folders[joined]
        cur_id = target_root_id
        prefix: list[str] = []
        for seg in parts:
            prefix.append(seg)
            p_key = "/".join(prefix)
            if p_key in saved_folders:
                cur_id = saved_folders[p_key]
            else:
                cur_id = _ensure_gdrive_folder(seg, cur_id, run_fn, dir_cache, folder_listing_cache)
                saved_folders[p_key] = cur_id
        return cur_id

    local_files = sorted(
        p for p in src_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
    )
    uploaded: list[str] = []
    updated: list[str] = []
    skipped: list[str] = []
    uploaded_bytes = 0

    def _flush_sync_state() -> None:
        _atomic_write_text(
            sync_state_path,
            json.dumps(
                {
                    "folder_name": folder_name,
                    "parent_folder_name": parent_folder_name,
                    "root_folder_id": target_root_id,
                    "folders": saved_folders,
                    "updated_at": now_shanghai().isoformat(),
                    "files": synced_files,
                },
                ensure_ascii=False,
                indent=2,
            ),
        )

    try:
        for local_p in local_files:
            rel_posix = local_p.relative_to(src_dir).as_posix()
            rel_parts = local_p.relative_to(src_dir).parts
            parent_parts = rel_parts[:-1]
            filename = rel_parts[-1]
            remote_parent_id = _resolve_folder(parent_parts)
            listing = folder_listing_cache.get(remote_parent_id)
            if listing is None:
                listing = _list_gdrive_folder(remote_parent_id, run_fn)
                folder_listing_cache[remote_parent_id] = listing

            file_sha = _sha256_file(local_p)
            file_bytes = int(local_p.stat().st_size)
            remote_entry = listing.get(filename)
            prev_rec = synced_files.get(rel_posix) or {}

            if (
                remote_entry is not None
                and remote_entry.get("mimeType") != "application/vnd.google-apps.folder"
                and prev_rec.get("sha256") == file_sha
                and prev_rec.get("file_id") == str(remote_entry.get("id"))
            ):
                skipped.append(rel_posix)
                continue

            if remote_entry is not None and remote_entry.get("mimeType") != "application/vnd.google-apps.folder":
                fid = str(remote_entry["id"])
                rc, out, err = run_fn(["mutate", "update", fid, str(local_p), "--json"])
                if rc != 0:
                    raise RuntimeError(f"gdrive mutate update {rel_posix} 失败 (rc={rc}): {err.strip() or out.strip()}")
                _extract_gdrive_id_from_output(out, f"update {rel_posix}")
                updated.append(rel_posix)
            else:
                rc, out, err = run_fn(["mutate", "upload", str(local_p), "--parent", remote_parent_id, "--json"])
                if rc != 0:
                    raise RuntimeError(f"gdrive mutate upload {rel_posix} 失败 (rc={rc}): {err.strip() or out.strip()}")
                fid = _extract_gdrive_id_from_output(out, f"upload {rel_posix}")
                listing[filename] = {"id": fid, "name": filename}
                uploaded.append(rel_posix)

            uploaded_bytes += file_bytes
            synced_files[rel_posix] = {
                "file_id": fid,
                "parent_id": remote_parent_id,
                "sha256": file_sha,
                "bytes": file_bytes,
                "synced_at": now_shanghai().isoformat(),
            }
            _flush_sync_state()
    finally:
        _flush_sync_state()

    return {
        "archive_dir": str(src_dir),
        "root_folder_id": target_root_id,
        "folder_path": f"{parent_folder_name}/{folder_name}" if parent_folder_name else folder_name,
        "uploaded_count": len(uploaded),
        "updated_count": len(updated),
        "skipped_count": len(skipped),
        "uploaded_bytes": uploaded_bytes,
        "uploaded": uploaded,
        "updated": updated,
        "skipped": skipped,
        "duration_sec": round(time_mod.monotonic() - t0, 3),
    }


def _run_with_transient_retry(
    fn: Callable[[], Any],
    *,
    delays: tuple[float, ...] = (3.0, 8.0),
) -> Any:
    """对离线同步流水线中的瞬时网络超时/限流/5xx 异常执行有限次短退避重试。"""
    from data.http import SourceError

    retryable_codes = frozenset({"TIMEOUT", "RATE_LIMITED", "SOURCE_UNAVAILABLE"})
    for attempt in range(len(delays) + 1):
        try:
            return fn()
        except SourceError as exc:
            if exc.code not in retryable_codes or attempt >= len(delays):
                raise
            wait_s = delays[attempt]
            if exc.retry_after is not None and exc.retry_after > 0:
                wait_s = min(30.0, max(wait_s, float(exc.retry_after)))
            time_mod.sleep(wait_s)
    raise AssertionError("unreachable")


def _merge_minute_sync_results(part_a: dict[str, Any], part_b: dict[str, Any]) -> dict[str, Any]:
    """合并分阶段执行的分钟线同步摘要，保持与 archive_minute_bars_to_gdrive 返回结构一致。"""
    freqs = list(dict.fromkeys([*(part_a.get("freqs") or ()), *(part_b.get("freqs") or ())]))
    completed = [*(part_a.get("completed_months") or ()), *(part_b.get("completed_months") or ())]
    skipped = [*(part_a.get("skipped_months") or ()), *(part_b.get("skipped_months") or ())]
    failed = [*(part_a.get("failed_months") or ()), *(part_b.get("failed_months") or ())]
    quota_msg = part_a.get("quota_exhausted") or part_b.get("quota_exhausted")
    return {
        "ok": bool(part_a.get("ok")) and bool(part_b.get("ok")),
        "freqs": freqs,
        "sync_local_history": bool(part_b.get("sync_local_history", part_a.get("sync_local_history", False))),
        "completed_count": len(completed),
        "skipped_count": len(skipped),
        "failed_count": len(failed),
        "completed_months": completed,
        "skipped_months": skipped,
        "failed_months": failed,
        "total_rows_processed": int(part_a.get("total_rows_processed") or 0) + int(part_b.get("total_rows_processed") or 0),
        "total_bytes_processed": int(part_a.get("total_bytes_processed") or 0) + int(part_b.get("total_bytes_processed") or 0),
        "total_archived_files": max(
            int(part_a.get("total_archived_files") or 0),
            int(part_b.get("total_archived_files") or 0),
        ),
        "quota_exhausted": quota_msg,
        "duration_sec": round(
            float(part_a.get("duration_sec") or 0.0) + float(part_b.get("duration_sec") or 0.0),
            3,
        ),
    }


def sync_daily_cloud_pipeline(
    settings: Settings,
    *,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    aux_datasets: Iterable[str] = DEFAULT_DAILY_AUX_DATASETS,
    update_daily_history: bool = True,
    backfill_aux: bool = True,
    refresh_financial_events: bool = True,
    financial_refresh_interval_days: int = 6,
    include_adjusted_daily: bool = True,
    upload: bool = True,
    include_minute: bool = False,
    minute_freqs: Iterable[str] = ("5m", "1m"),
    minute_max_workers: int = 6,
    minute_rpm: int = 360,
    folder_name: str | None = None,
    parent_folder_name: Any = _ARCHIVE_UNSET,
    download: Callable[[str, Path], int | None] | None = None,
    fetcher: Any | None = None,
    minute_fetcher: Any | None = None,
    gdrive_runner: Callable[[list[str]], tuple[int, str, str]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """一键串行执行：日线更新 -> 辅助表与周频财报事件追平 -> 体检导出 -> 优先 5m 分钟线 -> Drive 主归档同步 -> 其余分钟周期。"""
    from core.config import _UNSET as _CFG_UNSET, resolve_cloud_archive_folders
    from data.history import manifest as history_manifest, update_history as data_update_history

    eff_folder, eff_parent = resolve_cloud_archive_folders(
        settings,
        folder_name=folder_name,
        parent_folder_name=_CFG_UNSET if parent_folder_name is _ARCHIVE_UNSET else parent_folder_name,
    )
    folder_name = eff_folder
    parent_folder_name = eff_parent

    t0 = time_mod.monotonic()
    now_dt = now or now_shanghai()
    history_stats: dict[str, Any] | None = None
    if update_daily_history:
        history_stats = _run_with_transient_retry(
            lambda: data_update_history(settings, download=download, now=now_dt)
        )

    hm = history_manifest(settings)
    hist_max = str((hm or {}).get("daily_k", {}).get("max_date") or now_dt.date().isoformat())
    raw_min = (hm or {}).get("daily_k", {}).get("min_date")
    hist_min = str(raw_min) if raw_min else _infer_min_history_date(settings, hist_max)

    eff_end = parse_iso_date_str(end_date) if end_date is not None else hist_max
    if start_date is not None:
        eff_start = parse_iso_date_str(start_date)
    else:
        eff_start = (date.fromisoformat(eff_end) - timedelta(days=45)).isoformat()
        if eff_start < hist_min:
            eff_start = hist_min

    backfill_stats: dict[str, Any] | None = None
    if backfill_aux:
        ds_list = list(aux_datasets)
        cm_selected = "concept_members" in ds_list
        other_ds = [d for d in ds_list if d != "concept_members"]
        backfill_stats = {}
        if other_ds:
            backfill_stats.update(
                _run_with_transient_retry(
                    lambda: backfill_aux_datasets(
                        settings,
                        other_ds,
                        eff_start,
                        eff_end,
                        fetcher=fetcher,
                    )
                )
            )
        if cm_selected:
            cm_dir = aux_dir(settings) / "concept_members"
            cm_max = None
            if cm_dir.is_dir():
                import polars as pl

                cm_parts = sorted(cm_dir.glob("*.parquet"))
                if cm_parts:
                    cm_max_val = (
                        pl.scan_parquet([str(p) for p in cm_parts])
                        .select(pl.col("trade_date").max())
                        .collect()
                        .item()
                    )
                    cm_max = str(cm_max_val) if cm_max_val else None
            if cm_max is None or (date.fromisoformat(eff_end) - date.fromisoformat(cm_max)).days >= 6:
                backfill_stats.update(
                    _run_with_transient_retry(
                        lambda: backfill_aux_datasets(
                            settings,
                            ["concept_members"],
                            eff_end,
                            eff_end,
                            member_snapshot_every_n_days=1,
                            fetcher=fetcher,
                        )
                    )
                )

        # 周频自动追平严格 PIT 财报事件表 aux/financial_events.parquet（仅在真实 Tushare 环境且满间隔天数时执行）
        if refresh_financial_events and fetcher is None and settings.credential("TUSHARE_TOKEN"):
            from backtest.backfill import _load_aux_manifest
            from backtest.migrate_legacy import refresh_recent_financial_events
            from data.http import SourceError

            aux_root = aux_dir(settings)
            fe_path = aux_root / "financial_events.parquet"
            aux_mf = _load_aux_manifest(aux_root)
            fe_meta = (aux_mf.get("datasets") or {}).get("financial_events") or {}
            last_fe_iso = str(fe_meta.get("as_of_date") or "").strip() or None
            if last_fe_iso is None and fe_path.is_file():
                last_fe_iso = datetime.fromtimestamp(fe_path.stat().st_mtime, tz=SHANGHAI).date().isoformat()
            due_fe = (
                (not fe_path.is_file())
                or last_fe_iso is None
                or (date.fromisoformat(eff_end) - date.fromisoformat(last_fe_iso)).days >= max(1, int(financial_refresh_interval_days))
            )
            if due_fe:
                try:
                    backfill_stats["financial_events"] = _run_with_transient_retry(
                        lambda: refresh_recent_financial_events(settings, as_of_date=eff_end)
                    )
                except SourceError as exc:
                    if exc.code in ("ACCESS_DENIED", "MISSING_CREDENTIAL"):
                        backfill_stats["financial_events"] = {
                            "ok": False,
                            "skipped": True,
                            "code": exc.code,
                            "reason": f"Tushare VIP 财报接口无权限或凭据不足，已跳过周频 financial_events 刷新: {exc.message}",
                        }
                    else:
                        raise

    export_stats = export_cloud_archive(
        settings,
        include_adjusted_daily=include_adjusted_daily,
        run_audit=True,
    )

    minute_stats: dict[str, Any] | None = None
    minute_start: str | None = None
    req_minute_freqs: list[str] = []
    rest_minute_freqs: list[str] = []
    if include_minute:
        eff_start_d = date.fromisoformat(eff_start)
        minute_start = date(eff_start_d.year, eff_start_d.month, 1).isoformat()
        req_minute_freqs = list(dict.fromkeys(str(f).strip().lower() for f in minute_freqs if str(f).strip()))
        rest_minute_freqs = [f for f in req_minute_freqs if f != "5m"]

    def _run_minute_phase(freqs_batch: list[str]) -> dict[str, Any]:
        from backtest.minute_archive import MinuteDailyQuotaError, archive_minute_bars_to_gdrive

        try:
            return archive_minute_bars_to_gdrive(
                settings,
                freqs=freqs_batch,
                start_date=minute_start,
                end_date=eff_end,
                max_workers=minute_max_workers,
                requests_per_minute=minute_rpm,
                upload=upload,
                folder_name=folder_name,
                parent_folder_name=parent_folder_name,
                minute_fetcher=minute_fetcher,
                gdrive_runner=gdrive_runner,
            )
        except MinuteDailyQuotaError as q_exc:
            res = dict(q_exc.summary or {})
            res.update({"ok": False, "quota_exhausted": str(q_exc)})
            return res

    # 优先落盘本地 5m 分钟线，避免被耗时云端主归档上传阻塞下游盘后特征与初筛
    if include_minute and "5m" in req_minute_freqs:
        minute_stats = _run_minute_phase(["5m"])

    sync_stats: dict[str, Any] | None = None
    if upload:
        sync_stats = sync_archive_to_gdrive(
            settings,
            Path(export_stats["archive_dir"]),
            folder_name=folder_name,
            parent_folder_name=parent_folder_name,
            runner=gdrive_runner,
        )

    if include_minute:
        if rest_minute_freqs:
            if not (minute_stats and minute_stats.get("quota_exhausted")):
                rest_stats = _run_minute_phase(rest_minute_freqs)
                minute_stats = (
                    _merge_minute_sync_results(minute_stats, rest_stats)
                    if minute_stats is not None
                    else rest_stats
                )
        elif minute_stats is None:
            minute_stats = _run_minute_phase([])

    return {
        "ok": True,
        "as_of_date": eff_end,
        "history_update": history_stats,
        "aux_backfill": backfill_stats,
        "archive_export": export_stats,
        "gdrive_sync": sync_stats,
        "minute_sync": minute_stats,
        "duration_sec": round(time_mod.monotonic() - t0, 3),
    }


def parse_iso_date_str(value: str | date) -> str:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value.isoformat()
    return date.fromisoformat(str(value).strip()).isoformat()
