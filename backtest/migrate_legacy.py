"""离线幂等历史数据只读迁移工具（从旧仓库 Parquet 无偏库导入私人历史库，支持 2026 Tushare 增量补齐）。

硬约束：
- 对旧仓库目录严格只读，绝不修改或写入旧仓库；
- 仅在函数体内惰性导入 `polars`，保持 `import backtest` 零 polars 隔离；
- 所有落盘目标均位于 `settings.path("data") / "history"` 下并采用原子替换，绝不触碰源码仓；
- 幂等可重跑：优先保留现库扶摇活跃股日线、现有高精度 daily_metrics 与现有 .DC 板块数据。
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import date, datetime, time, timedelta
import json
import os
from pathlib import Path
import time as time_mod
from typing import Any, Callable

from core.config import Settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from data.fields import parse_compact_date, parse_number
from data.history import DELISTED_ADJUSTMENT_FILENAME, _DAILY_KEEP_COLS, _MANIFEST_VERSION, _ms_to_date
from data.http import SourceError, fetch as http_fetch

_TZ_OFFSET_MS = 8 * 3_600_000


def _atomic_write_parquet(df: Any, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        df.write_parquet(tmp)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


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


def _compact_to_iso_expr(col_name: str, alias: str | None = None) -> Any:
    import polars as pl

    c = pl.col(col_name).cast(pl.String).str.strip_chars()
    expr = (
        pl.when(c.str.len_chars() == 8)
        .then(c.str.slice(0, 4) + "-" + c.str.slice(4, 2) + "-" + c.str.slice(6, 2))
        .when(c.str.len_chars() == 10)
        .then(c)
        .otherwise(None)
    )
    return expr.alias(alias or col_name)


def _date_to_ms_shanghai(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _refresh_daily_k_manifest(settings: Settings) -> dict[str, Any]:
    import polars as pl

    hist_dir = settings.path("data") / "history"
    daily_dir = hist_dir / "daily_k"
    adj_dest = hist_dir / "adjustment_events.parquet"
    stats = (
        pl.scan_parquet(str(daily_dir / "year=*.parquet"))
        .select(
            pl.len().alias("rows"),
            pl.col("thscode").n_unique().alias("symbols"),
            pl.col("date_ms").min().alias("min_ms"),
            pl.col("date_ms").max().alias("max_ms"),
        )
        .collect()
    )
    total_rows = int(stats["rows"][0])
    total_symbols = int(stats["symbols"][0])
    min_date = _ms_to_date(int(stats["min_ms"][0])).isoformat()
    max_date = _ms_to_date(int(stats["max_ms"][0])).isoformat()

    manifest_path = hist_dir / "manifest.json"
    old_m: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            old_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old_m = {}

    adj_rows = int(pl.scan_parquet(str(adj_dest)).select(pl.len()).collect().item()) if adj_dest.is_file() else 0
    old_dk = old_m.get("daily_k") if isinstance(old_m.get("daily_k"), dict) else {}
    old_adj = old_m.get("adjustment") if isinstance(old_m.get("adjustment"), dict) else {}

    new_manifest = {
        "version": _MANIFEST_VERSION,
        "daily_k": {
            "dump_id": old_dk.get("dump_id", "a_share_daily_k_1d_none_merged"),
            "mode": old_dk.get("mode", "migrated"),
            "downloaded_at": old_dk.get("downloaded_at", now_shanghai().isoformat()),
            "min_date": min_date,
            "max_date": max_date,
            "rows": total_rows,
            "symbols": total_symbols,
            "replaced_rows": int(old_dk.get("replaced_rows", 0)),
            "changed_rows": int(old_dk.get("changed_rows", 0)),
        },
        "adjustment": {
            "downloaded_at": old_adj.get("downloaded_at", now_shanghai().isoformat()),
            "rows": adj_rows,
        },
    }
    _atomic_write_text(manifest_path, json.dumps(new_manifest, ensure_ascii=False, indent=2))
    return {
        "rows": total_rows,
        "symbols": total_symbols,
        "min_date": min_date,
        "max_date": max_date,
    }


def _convert_legacy_daily_df(df: Any) -> Any:
    import polars as pl

    return (
        df.filter(
            pl.col("ts_code").is_not_null()
            & pl.col("trade_date").is_not_null()
            & pl.col("close").is_not_null()
            & (pl.col("close").cast(pl.Float64) > 0)
            & (~pl.col("is_suspended").cast(pl.Boolean).fill_null(False) if "is_suspended" in df.columns else pl.lit(True))
        )
        .select(
            [
                pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("thscode"),
                (
                    (
                        pl.col("trade_date").cast(pl.String).str.strip_chars().str.to_date("%Y%m%d").cast(pl.Datetime("ms"))
                        - pl.duration(hours=8)
                    ).dt.epoch("ms")
                ).cast(pl.Int64).alias("date_ms"),
                pl.col("open").cast(pl.Float64).alias("open_price"),
                pl.col("high").cast(pl.Float64).alias("high_price"),
                pl.col("low").cast(pl.Float64).alias("low_price"),
                pl.col("close").cast(pl.Float64).alias("close_price"),
                pl.col("volume").cast(pl.Float64).alias("volume"),
                pl.col("amount").cast(pl.Float64).alias("turnover"),
            ]
        )
        .filter(pl.col("thscode").str.contains(r"^\d{6}\.(SH|SZ|BJ)$"))
        .unique(subset=["thscode", "date_ms"], keep="last")
        .sort(["thscode", "date_ms"])
    )


def migrate_daily_k(
    source_dir: Path,
    settings: Settings,
    *,
    fuyao_start_date: str = "2016-11-25",
) -> dict[str, Any]:
    """将旧库 2014–2016-11-24 全市场日线与 2016-11-25–2025 缺失退市股日线幂等导入 daily_k/。"""
    import polars as pl

    dm_dir = source_dir / "daily_master"
    hist_dir = settings.path("data") / "history"
    daily_dir = hist_dir / "daily_k"
    daily_dir.mkdir(parents=True, exist_ok=True)

    cutoff_d = date.fromisoformat(fuyao_start_date)
    cutoff_ms = _date_to_ms_shanghai(cutoff_d)

    # 动态发现旧库全部年份分区文件（如 2014..2025），避免写死固定年份上限
    added_by_year: dict[int, int] = {}
    src_years = sorted(int(p.stem) for p in dm_dir.glob("*.parquet") if p.stem.isdigit()) if dm_dir.is_dir() else []
    for yr in src_years:
        src_file = dm_dir / f"{yr}.parquet"
        if not src_file.is_file():
            continue
        old_df = _convert_legacy_daily_df(pl.read_parquet(src_file))
        dest_path = daily_dir / f"year={yr}.parquet"

        if yr < cutoff_d.year:
            if dest_path.is_file():
                existing = pl.read_parquet(dest_path).select(_DAILY_KEEP_COLS)
                add_df = old_df.join(existing.select(["thscode", "date_ms"]), on=["thscode", "date_ms"], how="anti")
                merged = pl.concat([existing, add_df], how="vertical_relaxed").sort(["thscode", "date_ms"])
                added_by_year[yr] = add_df.height
            else:
                merged = old_df
                added_by_year[yr] = old_df.height
            _atomic_write_parquet(merged, dest_path)
            continue

        if yr == cutoff_d.year:
            old_pre = old_df.filter(pl.col("date_ms") < cutoff_ms)
            old_post = old_df.filter(pl.col("date_ms") >= cutoff_ms)
            if dest_path.is_file():
                existing = pl.read_parquet(dest_path).select(_DAILY_KEEP_COLS)
                ex_pre = existing.filter(pl.col("date_ms") < cutoff_ms)
                ex_post = existing.filter(pl.col("date_ms") >= cutoff_ms)
                add_pre = old_pre.join(ex_pre.select(["thscode", "date_ms"]), on=["thscode", "date_ms"], how="anti")
                # 2016-11-25 之后仅补入现库缺失的退市/沿革股，绝不改动已有扶摇活跃股
                ex_post_syms = ex_post.select("thscode").unique()
                add_post = old_post.join(ex_post_syms, on="thscode", how="anti")
                merged = pl.concat([ex_pre, add_pre, ex_post, add_post], how="vertical_relaxed").sort(
                    ["thscode", "date_ms"]
                )
                added_by_year[yr] = add_pre.height + add_post.height
            else:
                merged = old_df
                added_by_year[yr] = old_df.height
            _atomic_write_parquet(merged, dest_path)
            continue

        # 2017–2025: 保留现库扶摇活跃股不动，仅补入现库该年份完全缺失的退市/沿革股
        if dest_path.is_file():
            existing = pl.read_parquet(dest_path).select(_DAILY_KEEP_COLS)
            ex_syms = existing.select("thscode").unique()
            add_df = old_df.join(ex_syms, on="thscode", how="anti")
            if add_df.height > 0:
                merged = pl.concat([existing, add_df], how="vertical_relaxed").sort(["thscode", "date_ms"])
                _atomic_write_parquet(merged, dest_path)
            added_by_year[yr] = add_df.height
        else:
            _atomic_write_parquet(old_df, dest_path)
            added_by_year[yr] = old_df.height

    manifest_stats = _refresh_daily_k_manifest(settings)
    return {"added_by_year": added_by_year, "total_added": sum(added_by_year.values()), **manifest_stats}


def migrate_delisted_adjustments(source_dir: Path, settings: Settings) -> dict[str, Any]:
    """从旧库 corporate_actions/dividend 提取非扶摇覆盖标的的已实施除权事件至 delisted_adjustment_events.parquet。"""
    import polars as pl

    div_dir = source_dir / "corporate_actions" / "dividend"
    hist_dir = settings.path("data") / "history"
    official_adj = hist_dir / "adjustment_events.parquet"
    dest = hist_dir / DELISTED_ADJUSTMENT_FILENAME

    div_files = sorted(div_dir.glob("*.parquet"))
    if not div_files:
        return {"rows": 0, "symbols": 0, "file": str(dest)}

    raw = pl.concat([pl.read_parquet(p) for p in div_files], how="diagonal_relaxed")
    filtered = raw.filter(
        (pl.col("div_proc").cast(pl.String) == "实施")
        & pl.col("ex_date").is_not_null()
        & pl.col("ts_code").is_not_null()
    )

    if official_adj.is_file():
        fuyao_syms = pl.scan_parquet(str(official_adj)).select(pl.col("thscode").cast(pl.String)).unique().collect()
        filtered = filtered.join(fuyao_syms.rename({"thscode": "ts_code"}), on="ts_code", how="anti")

    # 兼容 ex_date 为 Date 或 String
    ex_col = (
        pl.col("ex_date").cast(pl.Datetime("ms"))
        if filtered.schema["ex_date"] == pl.Date
        else pl.col("ex_date").cast(pl.String).str.to_date("%Y-%m-%d").cast(pl.Datetime("ms"))
    )

    sort_cols = [c for c in ("ts_code", "ex_date", "imp_ann_date", "ann_date") if c in filtered.columns]
    if sort_cols:
        filtered = filtered.sort(sort_cols)

    out = (
        filtered.select(
            [
                pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("thscode"),
                ((ex_col - pl.duration(hours=8)).dt.epoch("ms")).cast(pl.Int64).alias("ex_date_ms"),
                pl.col("cash_div_tax").cast(pl.Float64).fill_null(0.0).alias("dividend_per_share"),
                pl.col("stk_div").cast(pl.Float64).fill_null(0.0).alias("per_share_bonus"),
                pl.lit(0.0, dtype=pl.Float64).alias("allotment_ratio"),
                pl.lit(0.0, dtype=pl.Float64).alias("allotment_price"),
            ]
        )
        .filter(
            pl.col("thscode").str.contains(r"^\d{6}\.(SH|SZ|BJ)$")
            & ((pl.col("dividend_per_share") > 0) | (pl.col("per_share_bonus") > 0))
        )
        .unique(subset=["thscode", "ex_date_ms"], keep="last")
        .sort(["thscode", "ex_date_ms"])
    )

    if dest.is_file():
        old_del = pl.read_parquet(dest)
        out = (
            pl.concat([old_del, out], how="vertical_relaxed")
            .unique(subset=["thscode", "ex_date_ms"], keep="last")
            .sort(["thscode", "ex_date_ms"])
        )

    _atomic_write_parquet(out, dest)
    return {
        "rows": out.height,
        "symbols": int(out["thscode"].n_unique()) if out.height > 0 else 0,
        "file": str(dest),
    }


def migrate_daily_metrics(source_dir: Path, settings: Settings) -> dict[str, Any]:
    """导入旧库 daily_basic/{2014..2025}.parquet 至 aux/daily_metrics/（重叠日期优先保留现库高精度行）。"""
    import polars as pl

    db_dir = source_dir / "daily_basic"
    out_dir = settings.path("data") / "history" / "aux" / "daily_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    added_by_year: dict[int, int] = {}
    src_years = sorted(int(p.stem) for p in db_dir.glob("*.parquet") if p.stem.isdigit()) if db_dir.is_dir() else []
    for yr in src_years:
        src_file = db_dir / f"{yr}.parquet"
        if not src_file.is_file():
            continue
        raw = pl.read_parquet(src_file)
        converted = (
            raw.filter(pl.col("ts_code").is_not_null() & pl.col("trade_date").is_not_null())
            .select(
                [
                    pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
                    _compact_to_iso_expr("trade_date", "trade_date"),
                    pl.col("turnover_rate").cast(pl.Float64).alias("turnover_rate"),
                    pl.col("volume_ratio").cast(pl.Float64).alias("volume_ratio"),
                    pl.col("pe_ttm").cast(pl.Float64).alias("pe_ttm"),
                    pl.col("pb").cast(pl.Float64).alias("pb"),
                    pl.col("total_mv").cast(pl.Float64).alias("total_mv"),
                    pl.col("circ_mv").cast(pl.Float64).alias("float_mv"),
                    pl.col("total_share").cast(pl.Float64).alias("total_share"),
                    pl.col("float_share").cast(pl.Float64).alias("float_share"),
                ]
            )
            .filter(pl.col("symbol").str.contains(r"^\d{6}\.(SH|SZ|BJ)$") & pl.col("trade_date").is_not_null())
            .unique(subset=["symbol", "trade_date"], keep="last")
        )
        dest_path = out_dir / f"year={yr}.parquet"
        if dest_path.is_file():
            existing = pl.read_parquet(dest_path)
            add_df = converted.join(existing.select(["symbol", "trade_date"]), on=["symbol", "trade_date"], how="anti")
            if add_df.height > 0:
                merged = pl.concat([existing, add_df], how="diagonal_relaxed").sort(["trade_date", "symbol"])
                _atomic_write_parquet(merged, dest_path)
            added_by_year[yr] = add_df.height
        else:
            _atomic_write_parquet(converted.sort(["trade_date", "symbol"]), dest_path)
            added_by_year[yr] = converted.height

    return {"added_by_year": added_by_year, "total_added": sum(added_by_year.values())}


def migrate_financial_events(source_dir: Path, settings: Settings) -> dict[str, Any]:
    """将旧库 financial_events + raw/fina_indicator 转为标准事件型 PIT aux/financial_events.parquet。

    重点口径校准：
    1. 重算 roe_ttm = net_profit_ttm / avg(equity, 上年同期 PIT equity) * 100（对齐 data/tushare.py）；
    2. revenue_yoy = revenue_growth_ttm * 100（小数转 %）；
    3. 补齐 debt_to_assets（优先 total_liab / total_assets * 100，缺失回退 PIT fina_indicator.debt_to_assets）
       与 earnings_cash_content_ttm = cfo_ttm / net_profit_ttm（分母 > 0）；
    4. 严格保留 public_date、ann_date、effective_date 与 ttm_effective_date 守卫。
    """
    import polars as pl

    fe_path = source_dir / "financial" / "financial_events.parquet"
    fi_dir = source_dir / "financial" / "raw" / "fina_indicator"
    dest = settings.path("data") / "history" / "aux" / "financial_events.parquet"

    if not fe_path.is_file():
        raise FileNotFoundError(f"旧库财报事件表不存在: {fe_path}")

    fe_raw = pl.read_parquet(fe_path)
    fe = (
        fe_raw.select(
            [
                pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
                _compact_to_iso_expr("end_date", "report_period"),
                _compact_to_iso_expr("ann_date", "_raw_ann"),
                _compact_to_iso_expr("f_ann_date", "_raw_f_ann") if "f_ann_date" in fe_raw.columns else pl.lit(None, dtype=pl.String).alias("_raw_f_ann"),
                _compact_to_iso_expr("public_date", "public_date"),
                _compact_to_iso_expr("effective_date", "effective_date"),
                _compact_to_iso_expr("ttm_effective_date", "ttm_effective_date"),
                pl.col("profit_dedt_ttm").cast(pl.Float64).alias("deducted_profit_ttm"),
                pl.col("net_profit_ttm").cast(pl.Float64).alias("net_profit_attr_p_ttm"),
                pl.col("revenue_ttm").cast(pl.Float64).alias("revenue_ttm"),
                pl.col("cfo_ttm").cast(pl.Float64).alias("ocf_ttm"),
                pl.col("equity").cast(pl.Float64).alias("equity_attr_p"),
                pl.col("total_assets").cast(pl.Float64).alias("_total_assets"),
                pl.col("total_liab").cast(pl.Float64).alias("_total_liab"),
                pl.col("revenue_growth_ttm").cast(pl.Float64).alias("_rev_growth_dec"),
            ]
        )
        .filter(
            pl.col("symbol").str.contains(r"^\d{6}\.(SH|SZ|BJ)$")
            & pl.col("report_period").is_not_null()
            & pl.col("effective_date").is_not_null()
        )
        .with_columns(
            pl.coalesce([pl.col("public_date"), pl.col("_raw_f_ann"), pl.col("_raw_ann")]).alias("public_date"),
        )
        .filter(pl.col("public_date").is_not_null() & (pl.col("public_date") < pl.col("effective_date")))
        .with_columns(
            pl.col("public_date").alias("ann_date"),
            # 上年同期报告期，用于重算 PIT 平均净资产 ROE TTM
            (
                (pl.col("report_period").str.slice(0, 4).cast(pl.Int32) - 1).cast(pl.String)
                + pl.col("report_period").str.slice(4, 6)
            ).alias("_prev_same_period"),
            pl.when(
                pl.col("_total_assets").is_not_null()
                & (pl.col("_total_assets") > 0)
                & pl.col("_total_liab").is_not_null()
            )
            .then(((pl.col("_total_liab") / pl.col("_total_assets")) * 100.0).round(4))
            .otherwise(None)
            .alias("_d2a_bs"),
            pl.when(
                pl.col("ttm_effective_date").is_not_null()
                & pl.col("ocf_ttm").is_not_null()
                & pl.col("net_profit_attr_p_ttm").is_not_null()
                & (pl.col("net_profit_attr_p_ttm") > 0)
            )
            .then((pl.col("ocf_ttm") / pl.col("net_profit_attr_p_ttm")).round(4))
            .otherwise(None)
            .alias("earnings_cash_content_ttm"),
            pl.when(pl.col("ttm_effective_date").is_not_null() & pl.col("_rev_growth_dec").is_not_null())
            .then((pl.col("_rev_growth_dec") * 100.0).round(4))
            .otherwise(None)
            .alias("revenue_yoy"),
        )
        .with_columns(
            pl.col("effective_date").str.to_date("%Y-%m-%d").alias("_eff_dt"),
            pl.col("public_date").str.to_date("%Y-%m-%d").alias("_pub_dt"),
        )
    )

    # 1. PIT 匹配上年同期 equity（仅取 effective_date <= 当前 effective_date 的上年同期净资产）
    prev_eq_table = (
        fe.filter(pl.col("equity_attr_p").is_not_null() & (pl.col("equity_attr_p") > 0))
        .select(
            [
                pl.col("symbol"),
                pl.col("report_period").alias("_prev_same_period"),
                pl.col("_eff_dt").alias("_prev_eff_dt"),
                pl.col("equity_attr_p").alias("_prev_eq"),
            ]
        )
        .unique(subset=["symbol", "_prev_same_period", "_prev_eff_dt"], keep="last")
        .sort(["_prev_eff_dt", "symbol", "_prev_same_period"])
    )

    fe = (
        fe.sort(["_eff_dt", "symbol", "_prev_same_period"])
        .join_asof(
            prev_eq_table,
            left_on="_eff_dt",
            right_on="_prev_eff_dt",
            by=["symbol", "_prev_same_period"],
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(
            pl.when(
                pl.col("ttm_effective_date").is_not_null()
                & pl.col("net_profit_attr_p_ttm").is_not_null()
                & pl.col("equity_attr_p").is_not_null()
                & (pl.col("equity_attr_p") > 0)
            )
            .then(
                (
                    pl.col("net_profit_attr_p_ttm")
                    / pl.when(pl.col("_prev_eq").is_not_null() & (pl.col("_prev_eq") > 0))
                    .then((pl.col("equity_attr_p") + pl.col("_prev_eq")) / 2.0)
                    .otherwise(pl.col("equity_attr_p"))
                    * 100.0
                ).round(4)
            )
            .otherwise(None)
            .alias("roe_ttm")
        )
    )

    # 2. 从 raw/fina_indicator 补齐 PIT debt_to_assets 兜底（严格 fi_ann_date <= public_date）
    fi_files = sorted(fi_dir.glob("*.parquet")) if fi_dir.is_dir() else []
    if fi_files:
        fi_frames: list[Any] = []
        for fp in fi_files:
            df_i = pl.read_parquet(fp, columns=["ts_code", "ann_date", "end_date", "debt_to_assets", "update_flag"])
            fi_frames.append(df_i)
        fi_all = (
            pl.concat(fi_frames, how="vertical_relaxed")
            .filter(
                pl.col("ts_code").is_not_null()
                & pl.col("ann_date").is_not_null()
                & pl.col("end_date").is_not_null()
                & pl.col("debt_to_assets").is_not_null()
            )
            .select(
                [
                    pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
                    _compact_to_iso_expr("end_date", "report_period"),
                    _compact_to_iso_expr("ann_date", "_fi_ann"),
                    pl.col("update_flag").cast(pl.String).fill_null("0").alias("_uf"),
                    pl.col("debt_to_assets").cast(pl.Float64).round(4).alias("_d2a_fi"),
                ]
            )
            .filter(pl.col("symbol").str.contains(r"^\d{6}\.(SH|SZ|BJ)$") & pl.col("_fi_ann").is_not_null())
            .sort(["symbol", "report_period", "_fi_ann", "_uf"])
            .unique(subset=["symbol", "report_period", "_fi_ann"], keep="last")
            .with_columns(pl.col("_fi_ann").str.to_date("%Y-%m-%d").alias("_fi_ann_dt"))
            .sort(["_fi_ann_dt", "symbol", "report_period"])
        )
        fe = (
            fe.sort(["_pub_dt", "symbol", "report_period"])
            .join_asof(
                fi_all.select(["symbol", "report_period", "_fi_ann_dt", "_d2a_fi"]),
                left_on="_pub_dt",
                right_on="_fi_ann_dt",
                by=["symbol", "report_period"],
                strategy="backward",
                check_sortedness=False,
            )
            .with_columns(pl.coalesce([pl.col("_d2a_bs"), pl.col("_d2a_fi")]).alias("debt_to_assets"))
        )
    else:
        fe = fe.with_columns(pl.col("_d2a_bs").alias("debt_to_assets"))

    # 若 ttm_effective_date 为空，严格置空所有 TTM 流量列（基期未就绪严禁输出未来 TTM）
    ttm_ok = pl.col("ttm_effective_date").is_not_null()
    out = (
        fe.select(
            [
                "symbol",
                "report_period",
                "ann_date",
                "public_date",
                "effective_date",
                "ttm_effective_date",
                pl.when(ttm_ok).then(pl.col("deducted_profit_ttm").round(2)).otherwise(None).alias("deducted_profit_ttm"),
                pl.when(ttm_ok).then(pl.col("net_profit_attr_p_ttm").round(2)).otherwise(None).alias("net_profit_attr_p_ttm"),
                pl.when(ttm_ok).then(pl.col("revenue_ttm").round(2)).otherwise(None).alias("revenue_ttm"),
                pl.when(ttm_ok).then(pl.col("ocf_ttm").round(2)).otherwise(None).alias("ocf_ttm"),
                pl.col("equity_attr_p").round(2).alias("equity_attr_p"),
                pl.when(ttm_ok).then(pl.col("roe_ttm")).otherwise(None).alias("roe_ttm"),
                pl.when(ttm_ok).then(pl.col("revenue_yoy")).otherwise(None).alias("revenue_yoy"),
                pl.col("debt_to_assets").round(4).alias("debt_to_assets"),
                pl.when(ttm_ok).then(pl.col("earnings_cash_content_ttm")).otherwise(None).alias("earnings_cash_content_ttm"),
            ]
        )
        .unique(subset=["symbol", "report_period", "effective_date"], keep="last")
        .sort(["symbol", "effective_date", "report_period"])
    )

    # 若现库已增量补充 >= 2026-01-01 报告期，幂等保留
    if dest.is_file():
        existing = pl.read_parquet(dest)
        ex_2026 = existing.filter(pl.col("report_period") >= "2026-01-01")
        if ex_2026.height > 0:
            out = (
                pl.concat([out, ex_2026], how="vertical_relaxed")
                .unique(subset=["symbol", "report_period", "effective_date"], keep="last")
                .sort(["symbol", "effective_date", "report_period"])
            )

    _atomic_write_parquet(out, dest)
    return {
        "rows": out.height,
        "symbols": int(out["symbol"].n_unique()) if out.height > 0 else 0,
        "min_period": str(out["report_period"].min()) if out.height > 0 else None,
        "max_period": str(out["report_period"].max()) if out.height > 0 else None,
        "roe_ttm_non_null": int(out["roe_ttm"].is_not_null().sum()),
        "d2a_non_null": int(out["debt_to_assets"].is_not_null().sum()),
        "cash_content_non_null": int(out["earnings_cash_content_ttm"].is_not_null().sum()),
        "file": str(dest),
    }


def migrate_reference_tables(source_dir: Path, settings: Settings) -> dict[str, Any]:
    """迁移 stock_list_full、stock_st、sw_industry、trade_cal 与 board_index_bars（基准指数）。"""
    import polars as pl

    aux_dir = settings.path("data") / "history" / "aux"
    aux_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    # 1. stock_list_full.parquet（合并旧库与现库，优先保留现库 2026 新退市信息如 002731.SZ，同时保留旧库 000022/000043/300114/T600018）
    sb_src = source_dir / "stock_basic" / "stock_basic.parquet"
    sb_dest = aux_dir / "stock_list_full.parquet"
    if sb_src.is_file():
        old_sb = (
            pl.read_parquet(sb_src)
            .filter(pl.col("ts_code").is_not_null())
            .select(
                [
                    pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
                    pl.col("name").cast(pl.String).alias("name"),
                    pl.col("industry").cast(pl.String).alias("industry"),
                    _compact_to_iso_expr("list_date", "list_date"),
                    _compact_to_iso_expr("delist_date", "delist_date"),
                    pl.col("list_status").cast(pl.String).str.strip_chars().str.to_uppercase().alias("list_status"),
                ]
            )
        )
        if sb_dest.is_file():
            existing_sb = pl.read_parquet(sb_dest)
            add_sb = old_sb.join(existing_sb.select("symbol"), on="symbol", how="anti")
            merged_sb = pl.concat([existing_sb, add_sb], how="diagonal_relaxed").sort("symbol")
        else:
            merged_sb = old_sb.sort("symbol")
        _atomic_write_parquet(merged_sb, sb_dest)
        summary["stock_list_full"] = {
            "rows": merged_sb.height,
            "delisted": int(merged_sb.filter(pl.col("list_status") == "D").height),
        }

    # 2. stock_st.parquet
    st_src = source_dir / "stock_st" / "st_history.parquet"
    st_dest = aux_dir / "stock_st.parquet"
    if st_src.is_file():
        st_df = (
            pl.read_parquet(st_src)
            .filter(pl.col("ts_code").is_not_null() & pl.col("start_date").is_not_null())
            .select(
                [
                    pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
                    pl.col("name").cast(pl.String).alias("name"),
                    _compact_to_iso_expr("start_date", "start_date"),
                    _compact_to_iso_expr("end_date", "end_date"),
                    _compact_to_iso_expr("ann_date", "ann_date"),
                    pl.col("change_reason").cast(pl.String).alias("change_reason"),
                    pl.col("is_st").cast(pl.Boolean).fill_null(False).alias("is_st"),
                    pl.col("is_delisting_period").cast(pl.Boolean).fill_null(False).alias("is_delisting_period"),
                    pl.col("is_risk_warning").cast(pl.Boolean).fill_null(False).alias("is_risk_warning"),
                ]
            )
            .filter(pl.col("symbol").str.contains(r"^\d{6}\.(SH|SZ|BJ)$") & pl.col("start_date").is_not_null())
            .unique(subset=["symbol", "start_date"], keep="last")
            .sort(["symbol", "start_date"])
        )
        _atomic_write_parquet(st_df, st_dest)
        summary["stock_st"] = {"rows": st_df.height, "symbols": int(st_df["symbol"].n_unique())}

    # 3. sw_industry.parquet
    sw_src = source_dir / "industry" / "sw_member.parquet"
    sw_dest = aux_dir / "sw_industry.parquet"
    if sw_src.is_file():
        sw_df = (
            pl.read_parquet(sw_src)
            .filter(pl.col("ts_code").is_not_null() & pl.col("industry_code").is_not_null() & pl.col("in_date").is_not_null())
            .select(
                [
                    pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
                    pl.col("industry_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("industry_code"),
                    pl.col("industry_name").cast(pl.String).str.strip_chars().alias("industry_name"),
                    _compact_to_iso_expr("in_date", "in_date"),
                    _compact_to_iso_expr("out_date", "out_date"),
                ]
            )
            .filter(
                pl.col("symbol").str.contains(r"^\d{6}\.(SH|SZ|BJ)$")
                & pl.col("in_date").is_not_null()
                & (pl.col("out_date").is_null() | (pl.col("in_date") <= pl.col("out_date")))
            )
            .unique(subset=["symbol", "industry_code", "in_date"], keep="last")
            .sort(["symbol", "in_date", "industry_code"])
        )
        _atomic_write_parquet(sw_df, sw_dest)
        summary["sw_industry"] = {
            "rows": sw_df.height,
            "symbols": int(sw_df["symbol"].n_unique()),
            "industries": int(sw_df["industry_code"].n_unique()),
        }

    # 4. trade_cal.parquet（扩展至 2014-01-01 起）
    cal_src = source_dir / "calendar" / "trade_cal.parquet"
    cal_dest = aux_dir / "trade_cal.parquet"
    if cal_src.is_file():
        old_cal = (
            pl.read_parquet(cal_src)
            .filter((pl.col("is_open").cast(pl.Int8) == 1) & (pl.col("cal_date").cast(pl.String) >= "20140101"))
            .select([_compact_to_iso_expr("cal_date", "trade_date"), pl.lit(1, dtype=pl.Int8).alias("is_open")])
            .filter(pl.col("trade_date").is_not_null())
        )
        if cal_dest.is_file():
            existing_cal = pl.read_parquet(cal_dest).select(
                [pl.col("trade_date").cast(pl.String), pl.col("is_open").cast(pl.Int8)]
            )
            merged_cal = (
                pl.concat([existing_cal, old_cal], how="vertical_relaxed")
                .unique(subset=["trade_date"], keep="first")
                .sort("trade_date")
            )
        else:
            merged_cal = old_cal.unique(subset=["trade_date"], keep="first").sort("trade_date")
        _atomic_write_parquet(merged_cal, cal_dest)
        summary["trade_cal"] = {
            "rows": merged_cal.height,
            "min_date": str(merged_cal["trade_date"].min()),
            "max_date": str(merged_cal["trade_date"].max()),
        }

    # 5. board_index_bars/（合入旧库 6 个基准指数 2010–2026-11-03，保留已有 .DC 及 2024–2026 新行）
    idx_src = source_dir / "index" / "index_daily.parquet"
    bb_dir = aux_dir / "board_index_bars"
    if idx_src.is_file():
        bb_dir.mkdir(parents=True, exist_ok=True)
        idx_df = (
            pl.read_parquet(idx_src)
            .filter(pl.col("ts_code").is_not_null() & pl.col("trade_date").is_not_null())
            .select(
                [
                    pl.col("ts_code").cast(pl.String).str.strip_chars().str.to_uppercase().alias("board_code"),
                    _compact_to_iso_expr("trade_date", "trade_date"),
                    pl.col("open").cast(pl.Float64).alias("open"),
                    pl.col("high").cast(pl.Float64).alias("high"),
                    pl.col("low").cast(pl.Float64).alias("low"),
                    pl.col("close").cast(pl.Float64).alias("close"),
                    pl.col("pre_close").cast(pl.Float64).alias("prev_close"),
                    pl.col("vol").cast(pl.Float64).alias("volume"),
                    pl.col("amount").cast(pl.Float64).alias("amount"),
                    pl.col("pct_chg").cast(pl.Float64).alias("pct_change"),
                    pl.lit(None, dtype=pl.Float64).alias("turnover_rate"),
                ]
            )
            .filter(pl.col("trade_date").is_not_null())
            .with_columns(pl.col("trade_date").str.slice(0, 4).cast(pl.Int32).alias("_year"))
        )
        bb_added = 0
        for yr in sorted(int(y) for y in idx_df["_year"].unique().to_list()):
            yr_df = idx_df.filter(pl.col("_year") == yr).drop("_year")
            part_path = bb_dir / f"year={yr}.parquet"
            if part_path.is_file():
                existing_bb = pl.read_parquet(part_path)
                add_bb = yr_df.join(
                    existing_bb.select(["trade_date", "board_code"]),
                    on=["trade_date", "board_code"],
                    how="anti",
                )
                if add_bb.height > 0:
                    merged_bb = pl.concat([existing_bb, add_bb], how="diagonal_relaxed").sort(
                        ["trade_date", "board_code"]
                    )
                    _atomic_write_parquet(merged_bb, part_path)
                bb_added += add_bb.height
            else:
                _atomic_write_parquet(yr_df.sort(["trade_date", "board_code"]), part_path)
                bb_added += yr_df.height
        summary["board_index_bars"] = {
            "added_rows": bb_added,
            "indices": sorted(idx_df["board_code"].unique().to_list()),
        }

    return summary


def supplement_2026_delisted_daily_bars(
    settings: Settings,
    *,
    end_date: str | None = None,
    target_year: int | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """通过 Tushare 增量补齐指定年份（默认当前年份）退市股缺失的当年日线与分红事件。"""
    import polars as pl
    from data.tushare import CREDENTIAL, _call_tushare_paginated, _require_credential

    eff_end = str(end_date).strip() if end_date else now_shanghai().date().isoformat()
    yr = int(target_year) if target_year is not None else int(eff_end[:4])
    yr_start_iso = f"{yr}-01-01"
    yr_start_compact = f"{yr}0101"

    token = _require_credential(settings.credential(CREDENTIAL))
    hist_dir = settings.path("data") / "history"
    slf_path = hist_dir / "aux" / "stock_list_full.parquet"
    dk_yr_path = hist_dir / "daily_k" / f"year={yr}.parquet"
    if not slf_path.is_file() or not dk_yr_path.is_file():
        return {"fetched_symbols": 0, "added_rows": 0}

    slf = pl.read_parquet(slf_path)
    d_yr_syms = slf.filter(
        (pl.col("list_status") == "D")
        & pl.col("delist_date").is_not_null()
        & (pl.col("delist_date") >= yr_start_iso)
    )["symbol"].to_list()

    existing_yr = pl.read_parquet(dk_yr_path).select(_DAILY_KEEP_COLS)
    present_yr = set(existing_yr["thscode"].unique().to_list())
    missing_syms: list[str] = []
    for raw_s in d_yr_syms:
        try:
            ns = normalize_symbol(str(raw_s))
        except ValueError:
            continue
        if ns not in present_yr:
            missing_syms.append(ns)

    if not missing_syms:
        return {"fetched_symbols": 0, "added_rows": 0, "missing_checked": 0}

    end_compact = eff_end.replace("-", "")
    new_rows: list[dict[str, Any]] = []
    fetched_syms: list[str] = []
    for sym in sorted(missing_syms):
        try:
            rows, _, _ = _call_tushare_paginated(
                "daily",
                {"ts_code": sym, "start_date": yr_start_compact, "end_date": end_compact},
                "ts_code,trade_date,open,high,low,close,vol,amount",
                token,
                http,
                page_size=1000,
                max_pages=2,
            )
        except SourceError:
            continue
        sym_added = 0
        for r in rows:
            td_iso = parse_compact_date(r.get("trade_date"), optional=True)
            close_v = parse_number(r.get("close"))
            if not td_iso or close_v is None or close_v <= 0:
                continue
            new_rows.append(
                {
                    "thscode": sym,
                    "date_ms": _date_to_ms_shanghai(date.fromisoformat(td_iso)),
                    "open_price": parse_number(r.get("open")),
                    "high_price": parse_number(r.get("high")),
                    "low_price": parse_number(r.get("low")),
                    "close_price": close_v,
                    "volume": parse_number(r.get("vol"), multiplier=100),
                    "turnover": parse_number(r.get("amount"), multiplier=1000),
                }
            )
            sym_added += 1
        if sym_added > 0:
            fetched_syms.append(sym)

    added_count = 0
    if new_rows:
        add_df = pl.DataFrame(
            new_rows,
            schema={
                "thscode": pl.String,
                "date_ms": pl.Int64,
                "open_price": pl.Float64,
                "high_price": pl.Float64,
                "low_price": pl.Float64,
                "close_price": pl.Float64,
                "volume": pl.Float64,
                "turnover": pl.Float64,
            },
        ).unique(subset=["thscode", "date_ms"], keep="last")
        add_df = add_df.join(existing_yr.select(["thscode", "date_ms"]), on=["thscode", "date_ms"], how="anti")
        added_count = add_df.height
        if added_count > 0:
            merged = pl.concat([existing_yr, add_df], how="vertical_relaxed").sort(["thscode", "date_ms"])
            _atomic_write_parquet(merged, dk_yr_path)
            _refresh_daily_k_manifest(settings)

    return {
        "missing_checked": len(missing_syms),
        "fetched_symbols": len(fetched_syms),
        "symbols": fetched_syms,
        "added_rows": added_count,
    }


_QUARTER_ENDS: tuple[tuple[int, int], ...] = ((3, 31), (6, 30), (9, 30), (12, 31))


def _default_completed_quarter_periods(ref_date: date | None = None) -> tuple[str, ...]:
    """返回当年截至 ref_date 已完结的标准季报报告期 YYYYMMDD（若年初尚无则返回上年年报）。"""
    today = ref_date or now_shanghai().date()
    completed = tuple(
        date(today.year, mm, dd).strftime("%Y%m%d")
        for mm, dd in _QUARTER_ENDS
        if date(today.year, mm, dd) <= today
    )
    return completed or (f"{today.year - 1}1231",)


def supplement_2026_financial_events(
    settings: Settings,
    *,
    periods: tuple[str, ...] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """通过 Tushare VIP 接口补齐近期已完结报告期（默认按当前日期自动推算）并合入 aux/financial_events.parquet。"""
    import polars as pl
    from data.tushare import (
        CREDENTIAL,
        _LARGE_PAGE_SIZE,
        _call_tushare_paginated,
        _effective_ann_date,
        _require_credential,
    )

    eff_periods = tuple(periods) if periods is not None else _default_completed_quarter_periods()
    token = _require_credential(settings.credential(CREDENTIAL))
    aux_dir = settings.path("data") / "history" / "aux"
    fe_dest = aux_dir / "financial_events.parquet"
    cal_path = aux_dir / "trade_cal.parquet"

    cal_days: list[str] = []
    if cal_path.is_file():
        cal_days = sorted(str(d) for d in pl.read_parquet(cal_path)["trade_date"].to_list() if d)

    def _next_trading_day(pub_iso: str) -> str:
        if cal_days:
            pos = bisect_right(cal_days, pub_iso)
            if pos < len(cal_days):
                return cal_days[pos]
        return (date.fromisoformat(pub_iso) + timedelta(days=1)).isoformat()

    # 自动按目标报告期推算上年四期（作 TTM 与上年同期净资产基期）+ 目标各期
    base_years = {int(str(p)[:4]) - 1 for p in eff_periods if len(str(p)) >= 4 and str(p)[:4].isdigit()}
    base_periods = {
        f"{by}{q}"
        for by in base_years
        for q in ("0331", "0630", "0930", "1231")
    }
    fetch_periods = sorted({*base_periods, *eff_periods})
    target_iso_periods = {parse_compact_date(p) for p in eff_periods}

    api_specs = (
        ("fina_indicator_vip", "ts_code,ann_date,end_date,profit_dedt,debt_to_assets,or_yoy,update_flag", False),
        ("income_vip", "ts_code,ann_date,f_ann_date,end_date,report_type,n_income_attr_p,revenue,update_flag", True),
        ("cashflow_vip", "ts_code,ann_date,f_ann_date,end_date,report_type,n_cashflow_act,update_flag", True),
        (
            "balancesheet_vip",
            "ts_code,ann_date,f_ann_date,end_date,report_type,total_hldr_eqy_exc_min_int,total_assets,total_liab,update_flag",
            True,
        ),
    )

    raw_by_api: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in api_specs}
    for per in fetch_periods:
        for api_name, fields_str, has_rt in api_specs:
            q: dict[str, Any] = {"period": per}
            if has_rt:
                q["report_type"] = "1"
            rows, _, _ = _call_tushare_paginated(
                api_name,
                q,
                fields_str,
                token,
                http,
                page_size=_LARGE_PAGE_SIZE,
            )
            raw_by_api[api_name].extend(rows)

    def _collapse_table(
        rows: list[dict[str, Any]],
        num_fields: tuple[str, ...],
        require_consolidated: bool,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        staged: dict[tuple[str, str], dict[str, tuple[str, dict[str, float | None]]]] = {}
        for row in rows:
            if require_consolidated:
                rt = str(row.get("report_type") or "").strip()
                if rt and rt != "1":
                    continue
            try:
                sym = normalize_symbol(str(row.get("ts_code") or ""))
                end_iso = parse_compact_date(row.get("end_date"), optional=True)
            except (ValueError, SourceError):
                continue
            if not end_iso:
                continue
            eff_ann = _effective_ann_date(row)
            if not eff_ann:
                continue
            flag = "1" if str(row.get("update_flag") or "0").strip() == "1" else "0"
            vals = {f: parse_number(row.get(f)) for f in num_fields}
            key = (sym, end_iso)
            slot = staged.setdefault(key, {})
            prev = slot.get(flag)
            if prev is None or eff_ann >= prev[0]:
                slot[flag] = (eff_ann, vals)

        out_map: dict[str, dict[str, dict[str, Any]]] = {}
        for (sym, end_iso), by_flag in staged.items():
            anns: list[str] = []
            comb: dict[str, Any] = {f: None for f in num_fields}
            for flag in ("0", "1"):
                ent = by_flag.get(flag)
                if ent is None:
                    continue
                anns.append(ent[0])
                for f in num_fields:
                    if ent[1][f] is not None:
                        comb[f] = ent[1][f]
            comb["_ann_date"] = max(anns)
            out_map.setdefault(sym, {})[end_iso] = comb
        return out_map

    fi_map = _collapse_table(raw_by_api["fina_indicator_vip"], ("profit_dedt", "debt_to_assets", "or_yoy"), False)
    inc_map = _collapse_table(raw_by_api["income_vip"], ("n_income_attr_p", "revenue"), True)
    cf_map = _collapse_table(raw_by_api["cashflow_vip"], ("n_cashflow_act",), True)
    bs_map = _collapse_table(
        raw_by_api["balancesheet_vip"],
        ("total_hldr_eqy_exc_min_int", "total_assets", "total_liab"),
        True,
    )

    def _ttm_flow(
        sym_periods: dict[str, dict[str, Any]],
        rp: str,
        field: str,
        cur_pub: str,
    ) -> tuple[float | None, str | None]:
        cur = sym_periods.get(rp)
        if cur is None or cur.get(field) is None:
            return None, None
        c_val = float(cur[field])
        c_ann = str(cur["_ann_date"])
        if rp.endswith("-12-31"):
            return c_val, c_ann
        yr = int(rp[:4])
        p_ann_row = sym_periods.get(f"{yr - 1}-12-31")
        p_same_row = sym_periods.get(f"{yr - 1}{rp[4:]}")
        if (
            p_ann_row is None
            or p_same_row is None
            or p_ann_row.get(field) is None
            or p_same_row.get(field) is None
        ):
            return None, None
        # 严格 PIT：基期公告日须 <= 当前期公告日（或将 ttm_effective_date 推迟到三者最晚公告日之后）
        comp_ann = max(c_ann, str(p_ann_row["_ann_date"]), str(p_same_row["_ann_date"]), cur_pub)
        return c_val + float(p_ann_row[field]) - float(p_same_row[field]), comp_ann

    all_syms = sorted(set(fi_map) | set(inc_map) | set(cf_map) | set(bs_map))
    new_events: list[dict[str, Any]] = []
    for sym in all_syms:
        fi_p = fi_map.get(sym, {})
        inc_p = inc_map.get(sym, {})
        cf_p = cf_map.get(sym, {})
        bs_p = bs_map.get(sym, {})
        for rp in sorted(target_iso_periods):
            if not rp:
                continue
            fi_cur = fi_p.get(rp)
            inc_cur = inc_p.get(rp)
            cf_cur = cf_p.get(rp)
            bs_cur = bs_p.get(rp)
            cur_anns = [str(r["_ann_date"]) for r in (fi_cur, inc_cur, cf_cur, bs_cur) if r is not None]
            if not cur_anns:
                continue
            pub_iso = max(cur_anns)
            eff_iso = _next_trading_day(pub_iso)

            ded_ttm, ded_ann = _ttm_flow(fi_p, rp, "profit_dedt", pub_iso)
            np_ttm, np_ann = _ttm_flow(inc_p, rp, "n_income_attr_p", pub_iso)
            rev_ttm, rev_ann = _ttm_flow(inc_p, rp, "revenue", pub_iso)
            ocf_ttm, ocf_ann = _ttm_flow(cf_p, rp, "n_cashflow_act", pub_iso)

            ttm_anns = [a for a in (ded_ann, np_ann, rev_ann, ocf_ann) if a]
            ttm_eff_iso = _next_trading_day(max(ttm_anns)) if ttm_anns else None

            yr = int(rp[:4])
            prev_same = f"{yr - 1}{rp[4:]}"
            bs_prev = bs_p.get(prev_same)
            eq_now = bs_cur.get("total_hldr_eqy_exc_min_int") if bs_cur else None
            eq_prev = (
                bs_prev.get("total_hldr_eqy_exc_min_int")
                if (bs_prev is not None and str(bs_prev["_ann_date"]) <= pub_iso)
                else None
            )

            roe_ttm: float | None = None
            if np_ttm is not None and eq_now is not None and eq_now > 0 and ttm_eff_iso is not None:
                avg_eq = (eq_now + eq_prev) / 2.0 if (eq_prev is not None and eq_prev > 0) else eq_now
                roe_ttm = round((np_ttm / avg_eq) * 100.0, 4)

            cash_cont: float | None = None
            if ocf_ttm is not None and np_ttm is not None and np_ttm > 0 and ttm_eff_iso is not None:
                cash_cont = round(ocf_ttm / np_ttm, 4)

            rev_yoy: float | None = fi_cur.get("or_yoy") if fi_cur else None
            if rev_yoy is None and inc_cur is not None:
                inc_prev = inc_p.get(prev_same)
                if (
                    inc_prev is not None
                    and str(inc_prev["_ann_date"]) <= pub_iso
                    and inc_cur.get("revenue") is not None
                    and inc_prev.get("revenue") is not None
                    and float(inc_prev["revenue"]) > 0
                ):
                    rev_yoy = round((float(inc_cur["revenue"]) / float(inc_prev["revenue"]) - 1.0) * 100.0, 4)

            d2a: float | None = None
            if bs_cur is not None:
                ta, tl = bs_cur.get("total_assets"), bs_cur.get("total_liab")
                if ta is not None and tl is not None and float(ta) > 0:
                    d2a = round((float(tl) / float(ta)) * 100.0, 4)
            if d2a is None and fi_cur is not None:
                d2a = fi_cur.get("debt_to_assets")

            new_events.append(
                {
                    "symbol": sym,
                    "report_period": rp,
                    "ann_date": pub_iso,
                    "public_date": pub_iso,
                    "effective_date": eff_iso,
                    "ttm_effective_date": ttm_eff_iso,
                    "deducted_profit_ttm": round(ded_ttm, 2) if ded_ttm is not None else None,
                    "net_profit_attr_p_ttm": round(np_ttm, 2) if np_ttm is not None else None,
                    "revenue_ttm": round(rev_ttm, 2) if rev_ttm is not None else None,
                    "ocf_ttm": round(ocf_ttm, 2) if ocf_ttm is not None else None,
                    "equity_attr_p": round(eq_now, 2) if eq_now is not None else None,
                    "roe_ttm": roe_ttm,
                    "revenue_yoy": round(float(rev_yoy), 4) if rev_yoy is not None else None,
                    "debt_to_assets": round(float(d2a), 4) if d2a is not None else None,
                    "earnings_cash_content_ttm": cash_cont,
                }
            )

    schema = {
        "symbol": pl.String,
        "report_period": pl.String,
        "ann_date": pl.String,
        "public_date": pl.String,
        "effective_date": pl.String,
        "ttm_effective_date": pl.String,
        "deducted_profit_ttm": pl.Float64,
        "net_profit_attr_p_ttm": pl.Float64,
        "revenue_ttm": pl.Float64,
        "ocf_ttm": pl.Float64,
        "equity_attr_p": pl.Float64,
        "roe_ttm": pl.Float64,
        "revenue_yoy": pl.Float64,
        "debt_to_assets": pl.Float64,
        "earnings_cash_content_ttm": pl.Float64,
    }
    new_df = pl.DataFrame(new_events, schema=schema)
    if fe_dest.is_file():
        old_df = pl.read_parquet(fe_dest)
        merged = (
            pl.concat([old_df, new_df], how="vertical_relaxed")
            .unique(subset=["symbol", "report_period", "effective_date"], keep="last")
            .sort(["symbol", "effective_date", "report_period"])
        )
    else:
        merged = new_df.unique(subset=["symbol", "report_period", "effective_date"], keep="last").sort(
            ["symbol", "effective_date", "report_period"]
        )
    _atomic_write_parquet(merged, fe_dest)
    return {
        "periods": list(eff_periods),
        "new_2026_events": new_df.height,
        "new_events": new_df.height,
        "total_events": merged.height,
        "max_period": str(merged["report_period"].max()) if merged.height > 0 else None,
        "max_effective_date": str(merged["effective_date"].max()) if merged.height > 0 else None,
        "file": str(fe_dest),
    }


def _recent_closed_report_periods(as_of: date, count: int = 4) -> tuple[str, ...]:
    """返回截至 as_of（不含当日未结束季度）最近的 count 个标准季报报告期 YYYYMMDD（升序）。"""
    candidates: list[date] = []
    for yr in (as_of.year - 2, as_of.year - 1, as_of.year):
        for mm, dd in _QUARTER_ENDS:
            qd = date(yr, mm, dd)
            if qd < as_of:
                candidates.append(qd)
    candidates.sort()
    selected = candidates[-max(1, int(count)) :]
    return tuple(d.strftime("%Y%m%d") for d in selected)


def refresh_recent_financial_events(
    settings: Settings,
    *,
    as_of_date: str | date | None = None,
    periods_count: int = 4,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """按截至日期自动追平最近若干个已截止报告期的严格 PIT 财报事件表 aux/financial_events.parquet。"""
    from backtest.backfill import _update_aux_manifest
    from core.market import now_shanghai

    if as_of_date is None:
        ref_d = now_shanghai().date()
    elif isinstance(as_of_date, date):
        ref_d = as_of_date
    else:
        ref_d = date.fromisoformat(str(as_of_date)[:10])

    periods = _recent_closed_report_periods(ref_d, count=periods_count)
    res = supplement_2026_financial_events(settings, periods=periods, http=http)
    _update_aux_manifest(
        settings.path("data") / "history" / "aux",
        "financial_events",
        {
            "as_of_date": ref_d.isoformat(),
            "periods": list(periods),
            "total_events": res["total_events"],
            "max_period": res["max_period"],
            "max_effective_date": res["max_effective_date"],
        },
    )
    return res


def migrate_all_legacy_data(
    source_dir: str | Path,
    settings: Settings,
    *,
    include_tushare_2026_supplement: bool = False,
) -> dict[str, Any]:
    """一键幂等执行旧仓库无偏历史数据全量只读迁移（可选补齐 2026 Tushare 退市股日线与 3 期季报）。"""
    src = Path(source_dir).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"旧仓库数据目录不存在: {src}")

    t0 = time_mod.monotonic()
    res: dict[str, Any] = {
        "source_dir": str(src),
        "daily_k": migrate_daily_k(src, settings),
        "delisted_adjustments": migrate_delisted_adjustments(src, settings),
        "daily_metrics": migrate_daily_metrics(src, settings),
        "financial_events": migrate_financial_events(src, settings),
        "reference_tables": migrate_reference_tables(src, settings),
    }
    if include_tushare_2026_supplement:
        res["supplement_2026_delisted_daily"] = supplement_2026_delisted_daily_bars(settings)
        res["supplement_2026_financial_events"] = supplement_2026_financial_events(settings)
    res["duration_sec"] = round(time_mod.monotonic() - t0, 2)
    return res
