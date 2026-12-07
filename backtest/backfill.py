"""离线辅助历史数据按需增量回填工具（写入 <private>/data/history/aux/ Parquet）。

说明：
- 所有 `import polars as pl` 均在函数内部惰性导入，严禁影响 `import backtest` 隔离性；
- 所有写入均原子替换落盘于 `<private>/data/history/aux/`，绝不触碰 `runs/` 或 `accounts/`；
- 支持注入 mock `fetcher` 完成离线测试，禁止在单测中发起全量长耗时网络下载。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import re
import time as time_mod
from typing import Any, Callable, Iterable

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
from core.config import Settings
from core.market import normalize_symbol, now_shanghai
from core.models import DataResult, Gap
from data import fetch as data_fetch
from data.fields import normalize_board_code, parse_compact_date, parse_iso_date
from data.http import SourceError, fetch as http_fetch

DEFAULT_BENCHMARK_INDICES: tuple[str, ...] = (
    "000300.SH",
    "000852.SH",
    "000688.SH",
    "000905.SH",
    "H00300.CSI",
    "H00852.CSI",
    "H00905.CSI",
)

_CSI_INDEX_CODE_RE = re.compile(r"^[A-Z0-9]{4,12}\.CSI$")


def _normalize_board_or_benchmark_code(raw: str) -> str:
    """标准化板块或宽基基准指数代码（兼容中证全收益 `.CSI` 代码）。"""
    text = str(raw).strip().upper()
    if _CSI_INDEX_CODE_RE.match(text):
        return text
    return normalize_board_code(text)


def _fetch_tushare_index_daily(
    settings: Settings,
    ts_code: str,
    start_iso: str,
    end_iso: str,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """通过 Tushare `index_daily` 拉取中证全收益等 `.CSI` 宽基基准日线。"""
    from data.tushare import CREDENTIAL, _call_tushare_paginated, _require_credential

    token = _require_credential(settings.credential(CREDENTIAL))
    start_compact = parse_iso_date(start_iso, "start").strftime("%Y%m%d")
    end_compact = parse_iso_date(end_iso, "end").strftime("%Y%m%d")
    rows, truncated, _ = _call_tushare_paginated(
        "index_daily",
        {
            "ts_code": ts_code,
            "start_date": start_compact,
            "end_date": end_compact,
        },
        "ts_code,trade_date,open,high,low,close,pre_close,pct_chg,vol,amount",
        token,
        http,
        page_size=5000,
        max_pages=10,
    )
    gaps: list[dict[str, Any]] = []
    if truncated:
        gaps.append(
            {
                "symbol": ts_code,
                "code": "POSSIBLY_TRUNCATED",
                "message": f"Tushare index_daily({ts_code}) 达到分页上限，可能截断",
                "source": "tushare",
            }
        )
    if not rows:
        gaps.append(
            {
                "symbol": ts_code,
                "code": "NO_DATA",
                "message": f"Tushare index_daily({ts_code}) 在 {start_iso}..{end_iso} 未返回数据",
                "source": "tushare",
            }
        )
        return [], gaps

    out: list[dict[str, Any]] = []
    for row in rows:
        raw_td = row.get("trade_date")
        if not raw_td:
            continue
        try:
            td_iso = parse_compact_date(str(raw_td))
        except SourceError:
            continue
        vol_raw = row.get("vol")
        amt_raw = row.get("amount")
        out.append(
            {
                "board_code": str(row.get("ts_code") or ts_code).strip().upper(),
                "trade_date": td_iso,
                "open": float(row["open"]) if row.get("open") is not None else None,
                "high": float(row["high"]) if row.get("high") is not None else None,
                "low": float(row["low"]) if row.get("low") is not None else None,
                "close": float(row["close"]) if row.get("close") is not None else None,
                "prev_close": float(row["pre_close"]) if row.get("pre_close") is not None else None,
                "volume": float(vol_raw) * 100.0 if vol_raw is not None else None,
                "amount": float(amt_raw) * 1000.0 if amt_raw is not None else None,
                "pct_change": float(row["pct_chg"]) if row.get("pct_chg") is not None else None,
                "turnover_rate": None,
            }
        )
    return out, gaps

SUPPORTED_EVENT_SHAREHOLDER_DATASETS: tuple[str, ...] = (
    "shareholder_count",
    "top10_holders",
    "holder_trade",
    "equity_pledge",
    "share_float",
)

SUPPORTED_CAPITAL_AUX_DATASETS: tuple[str, ...] = (
    "dragon_tiger",
    "margin_trading",
    "northbound_flow",
    "southbound_flow",
    "block_trades",
)

SUPPORTED_BY_DATE_AUX_DATASETS: tuple[str, ...] = (
    "daily_metrics",
    "price_limits",
    "financial_ttm",
    "stock_moneyflow",
    "limit_pool",
    "limit_stats",
    *SUPPORTED_EVENT_SHAREHOLDER_DATASETS,
)

SUPPORTED_AUX_DATASETS: tuple[str, ...] = (
    "stock_list_full",
    "stock_st",
    "sw_industry",
    "trade_cal",
    *SUPPORTED_BY_DATE_AUX_DATASETS,
    *SUPPORTED_CAPITAL_AUX_DATASETS,
    "concept_list",
    "board_index_bars",
    "concept_members",
)


def aux_dir(settings: Settings) -> Path:
    """返回历史辅助数据归档目录 `<private>/data/history/aux/`。"""
    return settings.path("data") / "history" / "aux"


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


def _load_aux_manifest(root: Path) -> dict[str, Any]:
    path = root / "manifest.json"
    if not path.is_file():
        return {"version": 1, "datasets": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("datasets"), dict):
            return data
    except (OSError, UnicodeDecodeError, ValueError):
        pass
    return {"version": 1, "datasets": {}}


def _update_aux_manifest(root: Path, dataset: str, info: dict[str, Any]) -> None:
    manifest = _load_aux_manifest(root)
    manifest["datasets"][dataset] = info
    manifest["updated_at"] = now_shanghai().isoformat()
    _atomic_write_text(root / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))


def _fetch_tushare_stock_basic_status(
    settings: Settings,
    list_status: str,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> list[dict[str, Any]]:
    from data.tushare import CREDENTIAL, _call_tushare_paginated, _require_credential

    token = _require_credential(settings.credential(CREDENTIAL))
    rows, _, _ = _call_tushare_paginated(
        "stock_basic",
        {"exchange": "", "list_status": list_status},
        "ts_code,name,industry,list_date,delist_date,list_status",
        token,
        http,
        page_size=3000,
        max_pages=10,
    )
    out: list[dict[str, Any]] = []
    for row in rows:
        raw_code = row.get("ts_code")
        if not raw_code:
            continue
        try:
            sym = normalize_symbol(str(raw_code))
        except ValueError:
            continue
        out.append(
            {
                "symbol": sym,
                "name": str(row["name"]).strip() if row.get("name") else None,
                "industry": str(row["industry"]).strip() if row.get("industry") else None,
                "list_date": parse_compact_date(row.get("list_date"), optional=True),
                "delist_date": parse_compact_date(row.get("delist_date"), optional=True),
                "list_status": str(row.get("list_status") or list_status).strip().upper(),
            }
        )
    return out


def backfill_stock_list_full(
    settings: Settings,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """回填含上市(L)/退市(D)/暂停上市(P)的全量 A 股股票列表至 `aux/stock_list_full.parquet`。"""
    import polars as pl

    root = aux_dir(settings)
    dest = root / "stock_list_full.parquet"
    merged: dict[str, dict[str, Any]] = {}
    gaps: list[dict[str, Any]] = []

    if dest.is_file():
        existing = pl.read_parquet(dest)
        for row in existing.iter_rows(named=True):
            if row.get("symbol"):
                merged[str(row["symbol"])] = dict(row)

    status_counts: dict[str, int] = {"L": 0, "D": 0, "P": 0}
    for st in ("L", "D", "P"):
        rows_for_status: list[dict[str, Any]] = []
        if fetcher is not None:
            res = fetcher("stock_list_full", settings, list_status=st)
            for g in res.gaps:
                gaps.append({"code": g.code, "message": g.message, "source": g.source})
            for row in res.records:
                raw_sym = row.get("symbol") or row.get("ts_code")
                if not raw_sym:
                    continue
                try:
                    sym = normalize_symbol(str(raw_sym))
                except ValueError:
                    continue
                rows_for_status.append(
                    {
                        "symbol": sym,
                        "name": str(row["name"]).strip() if row.get("name") else None,
                        "industry": str(row["industry"]).strip() if row.get("industry") else None,
                        "list_date": str(row["list_date"]) if row.get("list_date") else None,
                        "delist_date": str(row["delist_date"]) if row.get("delist_date") else None,
                        "list_status": str(row.get("list_status") or st).strip().upper(),
                    }
                )
        else:
            try:
                rows_for_status = _fetch_tushare_stock_basic_status(settings, st, http=http)
            except SourceError as exc:
                gaps.append({"code": exc.code, "message": exc.message, "source": "tushare"})
                continue

        status_counts[st] = len(rows_for_status)
        for item in rows_for_status:
            merged[item["symbol"]] = item

    schema = {
        "symbol": pl.String,
        "name": pl.String,
        "industry": pl.String,
        "list_date": pl.String,
        "delist_date": pl.String,
        "list_status": pl.String,
    }
    ordered_rows = [merged[k] for k in sorted(merged)]
    df = pl.DataFrame(ordered_rows, schema=schema)
    _atomic_write_parquet(df, dest)

    summary = {
        "dataset": "stock_list_full",
        "rows": df.height,
        "status_counts": status_counts,
        "delisted_count": int(df.filter(pl.col("list_status") == "D").height),
        "file": str(dest),
        "gaps": gaps,
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "stock_list_full", summary)
    return summary


def backfill_trade_cal(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
) -> dict[str, Any]:
    """按区间增量回填交易日历至 `aux/trade_cal.parquet`。"""
    import polars as pl

    start_iso = parse_iso_date(start_date, "start_date").isoformat()
    end_iso = parse_iso_date(end_date, "end_date").isoformat()
    if start_iso > end_iso:
        raise ValueError(f"start_date ({start_iso}) 不能晚于 end_date ({end_iso})")

    root = aux_dir(settings)
    dest = root / "trade_cal.parquet"
    existing_days: set[str] = set()
    if dest.is_file():
        old_df = pl.read_parquet(dest)
        if "trade_date" in old_df.columns:
            existing_days.update(str(d) for d in old_df["trade_date"].to_list() if d)

    fetch_fn = fetcher or data_fetch
    new_days: set[str] = set()
    all_gaps: list[dict[str, str]] = []
    cur_start = date.fromisoformat(start_iso)
    final_end = date.fromisoformat(end_iso)
    while cur_start <= final_end:
        chunk_end = min(final_end, cur_start + timedelta(days=3600))
        res = fetch_fn("trade_calendar", settings, start=cur_start.isoformat(), end=chunk_end.isoformat())
        for g in res.gaps:
            all_gaps.append({"code": g.code, "message": g.message, "source": g.source})
        for row in res.records:
            td = row.get("trade_date")
            if td:
                new_days.add(parse_iso_date(str(td), "trade_date").isoformat())
        cur_start = chunk_end + timedelta(days=1)

    merged_days = sorted(existing_days | new_days)
    df = pl.DataFrame(
        {"trade_date": merged_days, "is_open": [1] * len(merged_days)},
        schema={"trade_date": pl.String, "is_open": pl.Int8},
    )
    _atomic_write_parquet(df, dest)

    summary = {
        "dataset": "trade_cal",
        "rows": df.height,
        "added_days": len(new_days - existing_days),
        "min_date": merged_days[0] if merged_days else None,
        "max_date": merged_days[-1] if merged_days else None,
        "file": str(dest),
        "gaps": all_gaps,
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "trade_cal", summary)
    return summary


def _resolve_target_days(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    trading_days: Iterable[str] | None = None,
) -> list[str]:
    import polars as pl

    start_iso = parse_iso_date(start_date, "start_date").isoformat()
    end_iso = parse_iso_date(end_date, "end_date").isoformat()
    if start_iso > end_iso:
        raise ValueError(f"start_date ({start_iso}) 不能晚于 end_date ({end_iso})")

    if trading_days is not None:
        return sorted(
            {
                parse_iso_date(d, "trading_day").isoformat()
                for d in trading_days
                if start_iso <= parse_iso_date(d, "trading_day").isoformat() <= end_iso
            }
        )

    cal_file = aux_dir(settings) / "trade_cal.parquet"
    if cal_file.is_file():
        df = pl.read_parquet(cal_file)
        if "trade_date" in df.columns:
            days = sorted(
                str(d)
                for d in df["trade_date"].cast(pl.String).to_list()
                if start_iso <= str(d) <= end_iso
            )
            if days:
                return days

    # 回退使用本地 daily_k 已有交易日
    daily_dir = settings.path("data") / "history" / "daily_k"
    if daily_dir.is_dir():
        parts = sorted(daily_dir.glob("year=*.parquet"))
        if parts:
            ds_dates = (
                pl.scan_parquet([str(p) for p in parts])
                .select(
                    (((pl.col("date_ms") + 8 * 3_600_000) * 1000).cast(pl.Datetime("us")).dt.strftime("%Y-%m-%d")).alias(
                        "td"
                    )
                )
                .filter((pl.col("td") >= start_iso) & (pl.col("td") <= end_iso))
                .unique()
                .sort("td")
                .collect()["td"]
                .to_list()
            )
            if ds_dates:
                return [str(d) for d in ds_dates]

    # 兜底工作日序列
    out: list[str] = []
    cur = date.fromisoformat(start_iso)
    end_d = date.fromisoformat(end_iso)
    while cur <= end_d:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _emit_backfill_progress(
    progress_callback: Callable[[dict[str, Any]], None] | None,
    *,
    dataset: str,
    phase: str,
    day_index: int,
    total_days: int,
    current_date: str | None,
    fetched_days: int,
    skipped_days: int,
    failed_days: int,
    rows_written: int,
    flushed: bool,
    t0: float,
) -> None:
    if progress_callback is None:
        return
    elapsed = max(0.0, time_mod.monotonic() - t0)
    if total_days > 0 and day_index >= total_days:
        eta: float | None = 0.0
    elif total_days > 0 and day_index > 0:
        eta = round(elapsed * (total_days - day_index) / day_index, 2)
    else:
        eta = None
    progress_callback(
        {
            "phase": phase,
            "stage": phase,
            "dataset": dataset,
            "completed": day_index,
            "total": total_days,
            "day_index": day_index,
            "total_days": total_days,
            "current_date": current_date,
            "fetched_days": fetched_days,
            "skipped_days": skipped_days,
            "failed_days": failed_days,
            "rows_written": rows_written,
            "flushed": flushed,
            "elapsed_sec": round(elapsed, 2),
            "eta_sec": eta,
        }
    )


def _scan_existing_trade_dates_by_year(ds_dir: Path) -> dict[int, set[str]]:
    """只扫描 trade_date 单列读取各年份 Parquet 已覆盖交易日，避免加载全列占内存。"""
    import polars as pl

    existing_by_year: dict[int, set[str]] = {}
    for p in ds_dir.glob("year=*.parquet"):
        try:
            yr = int(p.stem.split("=", 1)[1])
        except ValueError:
            continue
        lf = pl.scan_parquet(str(p))
        if "trade_date" in lf.collect_schema().names():
            td_df = lf.select(pl.col("trade_date").cast(pl.String)).unique().collect()
            existing_by_year[yr] = {str(d) for d in td_df["trade_date"].to_list() if d}
    return existing_by_year


def _summarize_year_parquets(ds_dir: Path) -> tuple[int, list[str]]:
    """低内存汇总目录下各年份 Parquet 的总行数与去重排序 trade_date 列表。"""
    import polars as pl

    total_rows = 0
    all_dates: set[str] = set()
    for p in sorted(ds_dir.glob("year=*.parquet")):
        lf = pl.scan_parquet(str(p))
        if "trade_date" in lf.collect_schema().names():
            td_df = lf.select(pl.col("trade_date").cast(pl.String)).collect()
            total_rows += td_df.height
            all_dates.update(str(d) for d in td_df["trade_date"].unique().to_list() if d)
        else:
            total_rows += int(lf.select(pl.len()).collect().item())
    return total_rows, sorted(all_dates)


def backfill_by_date_dataset(
    settings: Settings,
    dataset: str,
    trading_days: Iterable[str],
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
) -> dict[str, Any]:
    """按交易日增量回填截面型辅助数据集至 `aux/<dataset>/year=YYYY.parquet`（分批原子落盘）。"""
    import polars as pl

    if dataset not in SUPPORTED_BY_DATE_AUX_DATASETS:
        raise ValueError(f"不支持按日回填的数据集: {dataset!r}")

    t0 = time_mod.monotonic()
    norm_days = sorted({parse_iso_date(d, "trading_day").isoformat() for d in trading_days})
    total_days = len(norm_days)
    flush_threshold = int(flush_every_n_days)
    root = aux_dir(settings)
    ds_dir = root / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)

    # 按年份扫描已覆盖的 trade_date，支持断点续传增量跳过
    existing_by_year = _scan_existing_trade_dates_by_year(ds_dir)

    fetch_fn = fetcher or data_fetch
    fetched_days: list[str] = []
    skipped_days: list[str] = []
    failed_days: list[str] = []
    gaps_out: list[dict[str, Any]] = []
    rows_by_year: dict[int, list[dict[str, Any]]] = {}
    written_files_set: set[str] = set()
    rows_written = 0
    pending_days_in_batch = 0

    def _flush_buffers() -> bool:
        nonlocal rows_written, pending_days_in_batch
        flushed_any = False
        for yr, new_rows in sorted(rows_by_year.items()):
            if not new_rows:
                continue
            new_df = pl.DataFrame(new_rows, infer_schema_length=None)
            part_path = ds_dir / f"year={yr}.parquet"
            new_dates = new_df["trade_date"].unique().to_list() if "trade_date" in new_df.columns else []
            if part_path.is_file():
                old_df = pl.read_parquet(part_path)
                kept_old = old_df.filter(~pl.col("trade_date").is_in(new_dates)) if new_dates else old_df
                merged_df = pl.concat([kept_old, new_df], how="diagonal_relaxed")
            else:
                merged_df = new_df
            sort_cols = [c for c in ("trade_date", "symbol") if c in merged_df.columns]
            if sort_cols:
                merged_df = merged_df.sort(sort_cols)
            _atomic_write_parquet(merged_df, part_path)
            written_files_set.add(str(part_path))
            rows_written += new_df.height
            existing_by_year.setdefault(yr, set()).update(str(d) for d in new_dates if d)
            flushed_any = True
        rows_by_year.clear()
        pending_days_in_batch = 0
        return flushed_any

    for idx, day_iso in enumerate(norm_days):
        yr = int(day_iso[:4])
        if not overwrite and day_iso in existing_by_year.get(yr, set()):
            skipped_days.append(day_iso)
            done_cnt = idx + 1
            if done_cnt == 1 or done_cnt == total_days or done_cnt % 100 == 0:
                _emit_backfill_progress(
                    progress_callback,
                    dataset=dataset,
                    phase="backfill",
                    day_index=done_cnt,
                    total_days=total_days,
                    current_date=day_iso,
                    fetched_days=len(fetched_days),
                    skipped_days=len(skipped_days),
                    failed_days=len(failed_days),
                    rows_written=rows_written,
                    flushed=False,
                    t0=t0,
                )
            continue
        if sleep_sec > 0 and idx > 0:
            time_mod.sleep(sleep_sec)
        res = fetch_fn(dataset, settings, trade_date=day_iso)
        for g in res.gaps:
            gaps_out.append({"trade_date": day_iso, "code": g.code, "message": g.message, "source": g.source})
        if not res.records:
            failed_days.append(day_iso)
            _emit_backfill_progress(
                progress_callback,
                dataset=dataset,
                phase="backfill",
                day_index=idx + 1,
                total_days=total_days,
                current_date=day_iso,
                fetched_days=len(fetched_days),
                skipped_days=len(skipped_days),
                failed_days=len(failed_days),
                rows_written=rows_written,
                flushed=False,
                t0=t0,
            )
            continue
        fetched_days.append(day_iso)
        bucket = rows_by_year.setdefault(yr, [])
        for row in res.records:
            item = dict(row)
            item.setdefault("trade_date", day_iso)
            if item.get("symbol"):
                try:
                    item["symbol"] = normalize_symbol(str(item["symbol"]))
                except ValueError:
                    continue
            bucket.append(item)
        pending_days_in_batch += 1
        did_flush = False
        if flush_threshold > 0 and pending_days_in_batch >= flush_threshold:
            did_flush = _flush_buffers()
        _emit_backfill_progress(
            progress_callback,
            dataset=dataset,
            phase="flush" if did_flush else "backfill",
            day_index=idx + 1,
            total_days=total_days,
            current_date=day_iso,
            fetched_days=len(fetched_days),
            skipped_days=len(skipped_days),
            failed_days=len(failed_days),
            rows_written=rows_written,
            flushed=did_flush,
            t0=t0,
        )

    final_flushed = _flush_buffers()
    written_files = sorted(written_files_set)
    total_rows, all_dates = _summarize_year_parquets(ds_dir)

    summary = {
        "dataset": dataset,
        "fetched_days": len(fetched_days),
        "skipped_days": len(skipped_days),
        "failed_days": len(failed_days),
        "rows_written": rows_written,
        "total_rows": total_rows,
        "min_date": all_dates[0] if all_dates else None,
        "max_date": all_dates[-1] if all_dates else None,
        "files": written_files,
        "gaps": gaps_out,
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, dataset, summary)
    _emit_backfill_progress(
        progress_callback,
        dataset=dataset,
        phase="done",
        day_index=total_days,
        total_days=total_days,
        current_date=norm_days[-1] if norm_days else None,
        fetched_days=len(fetched_days),
        skipped_days=len(skipped_days),
        failed_days=len(failed_days),
        rows_written=rows_written,
        flushed=final_flushed,
        t0=t0,
    )
    return summary


def backfill_concept_list_dc(
    settings: Settings,
    trading_days: Iterable[str],
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
) -> dict[str, Any]:
    """按交易日增量回填严格 PIT 东财概念目录（dc_index）至 `aux/concept_list/year=YYYY.parquet`（分批原子落盘）。"""
    import polars as pl

    t0 = time_mod.monotonic()
    norm_days = sorted({parse_iso_date(d, "trading_day").isoformat() for d in trading_days})
    total_days = len(norm_days)
    flush_threshold = int(flush_every_n_days)
    root = aux_dir(settings)
    ds_dir = root / "concept_list"
    ds_dir.mkdir(parents=True, exist_ok=True)

    existing_by_year = _scan_existing_trade_dates_by_year(ds_dir)

    fetch_fn = fetcher or data_fetch
    fetched_days: list[str] = []
    skipped_days: list[str] = []
    failed_days: list[str] = []
    gaps_out: list[dict[str, Any]] = []
    rows_by_year: dict[int, list[dict[str, Any]]] = {}
    written_files_set: set[str] = set()
    rows_written = 0
    pending_days_in_batch = 0

    def _flush_buffers() -> bool:
        nonlocal rows_written, pending_days_in_batch
        flushed_any = False
        for yr, new_rows in sorted(rows_by_year.items()):
            if not new_rows:
                continue
            new_df = pl.DataFrame(new_rows, infer_schema_length=None).unique(
                subset=["trade_date", "board_code"], keep="last"
            )
            part_path = ds_dir / f"year={yr}.parquet"
            new_dates = new_df["trade_date"].unique().to_list()
            if part_path.is_file():
                old_df = pl.read_parquet(part_path)
                kept_old = old_df.filter(~pl.col("trade_date").is_in(new_dates))
                merged_df = pl.concat([kept_old, new_df], how="diagonal_relaxed")
            else:
                merged_df = new_df
            merged_df = merged_df.sort(["trade_date", "board_code"])
            _atomic_write_parquet(merged_df, part_path)
            written_files_set.add(str(part_path))
            rows_written += new_df.height
            existing_by_year.setdefault(yr, set()).update(str(d) for d in new_dates if d)
            flushed_any = True
        rows_by_year.clear()
        pending_days_in_batch = 0
        return flushed_any

    for idx, day_iso in enumerate(norm_days):
        yr = int(day_iso[:4])
        if not overwrite and day_iso in existing_by_year.get(yr, set()):
            skipped_days.append(day_iso)
            done_cnt = idx + 1
            if done_cnt == 1 or done_cnt == total_days or done_cnt % 100 == 0:
                _emit_backfill_progress(
                    progress_callback,
                    dataset="concept_list",
                    phase="backfill",
                    day_index=done_cnt,
                    total_days=total_days,
                    current_date=day_iso,
                    fetched_days=len(fetched_days),
                    skipped_days=len(skipped_days),
                    failed_days=len(failed_days),
                    rows_written=rows_written,
                    flushed=False,
                    t0=t0,
                )
            continue
        if sleep_sec > 0 and idx > 0:
            time_mod.sleep(sleep_sec)
        res = fetch_fn("concept_list", settings, taxonomy="dc", board_type="concept", trade_date=day_iso)
        for g in res.gaps:
            gaps_out.append({"trade_date": day_iso, "code": g.code, "message": g.message, "source": g.source})
        if not res.records:
            failed_days.append(day_iso)
            _emit_backfill_progress(
                progress_callback,
                dataset="concept_list",
                phase="backfill",
                day_index=idx + 1,
                total_days=total_days,
                current_date=day_iso,
                fetched_days=len(fetched_days),
                skipped_days=len(skipped_days),
                failed_days=len(failed_days),
                rows_written=rows_written,
                flushed=False,
                t0=t0,
            )
            continue
        fetched_days.append(day_iso)
        bucket = rows_by_year.setdefault(yr, [])
        for row in res.records:
            raw_bc = row.get("board_code")
            if not raw_bc:
                continue
            try:
                bc = normalize_board_code(str(raw_bc))
            except ValueError:
                continue
            bucket.append(
                {
                    "trade_date": day_iso,
                    "board_code": bc,
                    "board_name": str(row["board_name"]).strip() if row.get("board_name") else None,
                    "board_type": str(row.get("board_type") or "concept"),
                    "taxonomy": str(row.get("taxonomy") or "dc"),
                }
            )
        pending_days_in_batch += 1
        did_flush = False
        if flush_threshold > 0 and pending_days_in_batch >= flush_threshold:
            did_flush = _flush_buffers()
        _emit_backfill_progress(
            progress_callback,
            dataset="concept_list",
            phase="flush" if did_flush else "backfill",
            day_index=idx + 1,
            total_days=total_days,
            current_date=day_iso,
            fetched_days=len(fetched_days),
            skipped_days=len(skipped_days),
            failed_days=len(failed_days),
            rows_written=rows_written,
            flushed=did_flush,
            t0=t0,
        )

    final_flushed = _flush_buffers()
    written_files = sorted(written_files_set)
    total_rows, all_dates = _summarize_year_parquets(ds_dir)

    summary = {
        "dataset": "concept_list",
        "taxonomy": "dc",
        "fetched_days": len(fetched_days),
        "skipped_days": len(skipped_days),
        "failed_days": len(failed_days),
        "rows_written": rows_written,
        "total_rows": total_rows,
        "min_date": all_dates[0] if all_dates else None,
        "max_date": all_dates[-1] if all_dates else None,
        "files": written_files,
        "gaps": gaps_out[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "concept_list", summary)
    _emit_backfill_progress(
        progress_callback,
        dataset="concept_list",
        phase="done",
        day_index=total_days,
        total_days=total_days,
        current_date=norm_days[-1] if norm_days else None,
        fetched_days=len(fetched_days),
        skipped_days=len(skipped_days),
        failed_days=len(failed_days),
        rows_written=rows_written,
        flushed=final_flushed,
        t0=t0,
    )
    return summary


def backfill_board_index_bars_dc(
    settings: Settings,
    trading_days: Iterable[str],
    *,
    benchmark_indices: Iterable[str] = DEFAULT_BENCHMARK_INDICES,
    include_dc: bool = True,
    fetcher: Callable[..., DataResult] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
) -> dict[str, Any]:
    """按交易日增量回填东财概念日线（dc_daily）及宽基择时基准指数日线至 `aux/board_index_bars/year=YYYY.parquet`（分批原子落盘）。"""
    import polars as pl

    t0 = time_mod.monotonic()
    norm_days = sorted({parse_iso_date(d, "trading_day").isoformat() for d in trading_days})
    total_days = len(norm_days)
    flush_threshold = int(flush_every_n_days)
    root = aux_dir(settings)
    ds_dir = root / "board_index_bars"
    ds_dir.mkdir(parents=True, exist_ok=True)

    existing_dc_days: dict[int, set[str]] = {}
    existing_bench_max: dict[str, str] = {}
    for p in ds_dir.glob("year=*.parquet"):
        try:
            yr = int(p.stem.split("=", 1)[1])
        except ValueError:
            continue
        lf_old = pl.scan_parquet(str(p))
        cols_old = set(lf_old.collect_schema().names())
        if "trade_date" in cols_old and "board_code" in cols_old:
            df_old = lf_old.select(
                [pl.col("trade_date").cast(pl.String), pl.col("board_code").cast(pl.String)]
            ).collect()
            dc_only = df_old.filter(pl.col("board_code").str.ends_with(".DC"))
            existing_dc_days[yr] = {str(d) for d in dc_only["trade_date"].unique().to_list() if d}
            non_dc = df_old.filter(~pl.col("board_code").str.ends_with(".DC"))
            if non_dc.height > 0:
                for row in non_dc.group_by("board_code").agg(pl.col("trade_date").max().alias("mx")).iter_rows(named=True):
                    bc = str(row["board_code"])
                    mx = str(row["mx"])
                    if bc not in existing_bench_max or mx > existing_bench_max[bc]:
                        existing_bench_max[bc] = mx

    fetch_fn = fetcher or data_fetch
    fetched_days: list[str] = []
    skipped_days: list[str] = []
    failed_days: list[str] = []
    gaps_out: list[dict[str, Any]] = []
    rows_by_year: dict[int, list[dict[str, Any]]] = {}
    written_files_set: set[str] = set()
    rows_written = 0
    pending_days_in_batch = 0

    def _append_bar_row(row: dict[str, Any], fallback_day: str | None = None) -> None:
        raw_bc = row.get("board_code")
        td_raw = row.get("trade_date") or fallback_day
        if not raw_bc or not td_raw:
            return
        try:
            bc = _normalize_board_or_benchmark_code(str(raw_bc))
            td = parse_iso_date(str(td_raw), "trade_date").isoformat()
        except ValueError:
            return
        yr = int(td[:4])
        rows_by_year.setdefault(yr, []).append(
            {
                "board_code": bc,
                "trade_date": td,
                "open": float(row["open"]) if row.get("open") is not None else None,
                "high": float(row["high"]) if row.get("high") is not None else None,
                "low": float(row["low"]) if row.get("low") is not None else None,
                "close": float(row["close"]) if row.get("close") is not None else None,
                "prev_close": float(row["prev_close"]) if row.get("prev_close") is not None else None,
                "volume": float(row["volume"]) if row.get("volume") is not None else None,
                "amount": float(row["amount"]) if row.get("amount") is not None else None,
                "pct_change": float(row["pct_change"]) if row.get("pct_change") is not None else None,
                "turnover_rate": float(row["turnover_rate"]) if row.get("turnover_rate") is not None else None,
            }
        )

    bar_schema = {
        "board_code": pl.String,
        "trade_date": pl.String,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "prev_close": pl.Float64,
        "volume": pl.Float64,
        "amount": pl.Float64,
        "pct_change": pl.Float64,
        "turnover_rate": pl.Float64,
    }

    def _flush_buffers() -> bool:
        nonlocal rows_written, pending_days_in_batch
        flushed_any = False
        for yr, new_rows in sorted(rows_by_year.items()):
            if not new_rows:
                continue
            new_df = pl.DataFrame(new_rows, schema=bar_schema)
            part_path = ds_dir / f"year={yr}.parquet"
            if part_path.is_file():
                old_df = pl.read_parquet(part_path)
                merged_df = pl.concat([old_df, new_df], how="diagonal_relaxed")
            else:
                merged_df = new_df
            merged_df = merged_df.unique(subset=["trade_date", "board_code"], keep="last").sort(
                ["trade_date", "board_code"]
            )
            _atomic_write_parquet(merged_df, part_path)
            written_files_set.add(str(part_path))
            rows_written += new_df.height
            dc_new = new_df.filter(pl.col("board_code").cast(pl.String).str.ends_with(".DC"))
            if dc_new.height > 0:
                existing_dc_days.setdefault(yr, set()).update(
                    str(d) for d in dc_new["trade_date"].unique().to_list() if d
                )
            flushed_any = True
        rows_by_year.clear()
        pending_days_in_batch = 0
        return flushed_any

    for idx, day_iso in enumerate(norm_days if include_dc else []):
        yr = int(day_iso[:4])
        if not overwrite and day_iso in existing_dc_days.get(yr, set()):
            skipped_days.append(day_iso)
            done_cnt = idx + 1
            if done_cnt == 1 or done_cnt == total_days or done_cnt % 100 == 0:
                _emit_backfill_progress(
                    progress_callback,
                    dataset="board_index_bars",
                    phase="backfill",
                    day_index=done_cnt,
                    total_days=total_days,
                    current_date=day_iso,
                    fetched_days=len(fetched_days),
                    skipped_days=len(skipped_days),
                    failed_days=len(failed_days),
                    rows_written=rows_written,
                    flushed=False,
                    t0=t0,
                )
            continue
        if sleep_sec > 0 and idx > 0:
            time_mod.sleep(sleep_sec)
        res = fetch_fn("board_index_bars", settings, taxonomy="dc", board_type="concept", trade_date=day_iso)
        for g in res.gaps:
            gaps_out.append({"trade_date": day_iso, "code": g.code, "message": g.message, "source": g.source})
        if not res.records or (fetcher is None and res.source == "local_history"):
            failed_days.append(day_iso)
            _emit_backfill_progress(
                progress_callback,
                dataset="board_index_bars",
                phase="backfill",
                day_index=idx + 1,
                total_days=total_days,
                current_date=day_iso,
                fetched_days=len(fetched_days),
                skipped_days=len(skipped_days),
                failed_days=len(failed_days),
                rows_written=rows_written,
                flushed=False,
                t0=t0,
            )
            continue
        fetched_days.append(day_iso)
        for row in res.records:
            _append_bar_row(row, fallback_day=day_iso)
        pending_days_in_batch += 1
        did_flush = False
        if flush_threshold > 0 and pending_days_in_batch >= flush_threshold:
            did_flush = _flush_buffers()
        _emit_backfill_progress(
            progress_callback,
            dataset="board_index_bars",
            phase="flush" if did_flush else "backfill",
            day_index=idx + 1,
            total_days=total_days,
            current_date=day_iso,
            fetched_days=len(fetched_days),
            skipped_days=len(skipped_days),
            failed_days=len(failed_days),
            rows_written=rows_written,
            flushed=did_flush,
            t0=t0,
        )

    # 先落盘概念日线余量，再拉取并落盘宽基基准指数
    _flush_buffers()

    bench_fetched: list[str] = []
    if norm_days and benchmark_indices:
        bench_start = (date.fromisoformat(norm_days[0]) - timedelta(days=75)).isoformat()
        bench_end = norm_days[-1]
        for raw_idx in benchmark_indices:
            idx_code = _normalize_board_or_benchmark_code(str(raw_idx))
            if not overwrite and existing_bench_max.get(idx_code, "") >= bench_end:
                continue
            if fetcher is None and (
                idx_code.endswith(".CSI")
                or (http is not http_fetch and idx_code.endswith((".SH", ".SZ")))
            ):
                try:
                    csi_rows, csi_gaps = _fetch_tushare_index_daily(
                        settings,
                        idx_code,
                        bench_start,
                        bench_end,
                        http=http,
                    )
                except SourceError as exc:
                    gaps_out.append(
                        {"symbol": idx_code, "code": exc.code, "message": exc.message, "source": "tushare"}
                    )
                    continue
                gaps_out.extend(csi_gaps)
                if csi_rows:
                    bench_fetched.append(idx_code)
                    for row in csi_rows:
                        _append_bar_row(row)
                continue
            res_idx = fetch_fn("board_index_bars", settings, symbol=idx_code, start=bench_start, end=bench_end)
            for g in res_idx.gaps:
                gaps_out.append({"symbol": idx_code, "code": g.code, "message": g.message, "source": g.source})
            if fetcher is None and res_idx.source == "local_history":
                gaps_out.append(
                    {
                        "symbol": idx_code,
                        "code": "SOURCE_UNAVAILABLE",
                        "message": "在线源均未返回宽基指数日线，回填跳过 local_history 本地回读",
                        "source": "local_history",
                    }
                )
                continue
            if res_idx.records:
                bench_fetched.append(idx_code)
                for row in res_idx.records:
                    _append_bar_row(row)

    final_flushed = _flush_buffers()
    written_files = sorted(written_files_set)
    total_rows, all_dates = _summarize_year_parquets(ds_dir)

    summary = {
        "dataset": "board_index_bars",
        "taxonomy": "dc+benchmarks",
        "fetched_days": len(fetched_days),
        "skipped_days": len(skipped_days),
        "failed_days": len(failed_days),
        "benchmarks_fetched": bench_fetched,
        "rows_written": rows_written,
        "total_rows": total_rows,
        "min_date": all_dates[0] if all_dates else None,
        "max_date": all_dates[-1] if all_dates else None,
        "files": written_files,
        "gaps": gaps_out[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "board_index_bars", summary)
    _emit_backfill_progress(
        progress_callback,
        dataset="board_index_bars",
        phase="done",
        day_index=total_days,
        total_days=total_days,
        current_date=norm_days[-1] if norm_days else None,
        fetched_days=len(fetched_days),
        skipped_days=len(skipped_days),
        failed_days=len(failed_days),
        rows_written=rows_written,
        flushed=final_flushed,
        t0=t0,
    )
    return summary


def _load_concept_codes_by_day(root: Path) -> dict[str, set[str]]:
    import polars as pl

    cl_dir = root / "concept_list"
    if not cl_dir.is_dir():
        return {}
    out: dict[str, set[str]] = {}
    for p in sorted(cl_dir.glob("year=*.parquet")):
        df = pl.read_parquet(p)
        if "trade_date" not in df.columns or "board_code" not in df.columns:
            continue
        for row in df.select(["trade_date", "board_code"]).iter_rows():
            td, bc = str(row[0]), str(row[1]).strip().upper()
            out.setdefault(td, set()).add(bc)
    return out


def _fetch_tushare_dc_member_day(
    settings: Settings,
    day_iso: str,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
    *,
    allowed_codes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    from data.tushare import CREDENTIAL, _call_tushare_paginated, _require_credential

    token = _require_credential(settings.credential(CREDENTIAL))
    td_compact = parse_iso_date(day_iso, "trade_date").strftime("%Y%m%d")
    rows, truncated, _ = _call_tushare_paginated(
        "dc_member",
        {"trade_date": td_compact},
        "trade_date,ts_code,con_code,name",
        token,
        http,
        page_size=5000,
        max_pages=20,
    )

    last_raw_bc: str | None = None
    if truncated and rows:
        try:
            last_raw_bc = normalize_board_code(str(rows[-1].get("ts_code") or ""))
        except ValueError:
            last_raw_bc = None

    def _convert_rows(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for row in raw_items:
            raw_bc = row.get("ts_code")
            raw_sym = row.get("con_code")
            if not raw_bc or not raw_sym:
                continue
            try:
                bc = normalize_board_code(str(raw_bc))
                sym = normalize_symbol(str(raw_sym))
            except ValueError:
                continue
            converted.append(
                {
                    "trade_date": day_iso,
                    "board_code": bc,
                    "board_type": "concept",
                    "taxonomy": "dc",
                    "symbol": sym,
                    "name": str(row["name"]).strip() if row.get("name") else None,
                }
            )
        return converted

    out = _convert_rows(rows)
    if truncated and allowed_codes:
        # 剔除边界上可能被 10 万行切半的最后一个板块，再按缺失概念代码逐一补齐
        if last_raw_bc is not None and last_raw_bc in allowed_codes:
            out = [r for r in out if r["board_code"] != last_raw_bc]
        got_codes = {r["board_code"] for r in out}
        missing_codes = sorted(allowed_codes - got_codes)
        still_truncated = False
        for bc in missing_codes:
            sub_rows, sub_trunc, _ = _call_tushare_paginated(
                "dc_member",
                {"trade_date": td_compact, "ts_code": bc},
                "trade_date,ts_code,con_code,name",
                token,
                http,
                page_size=2000,
                max_pages=5,
            )
            if sub_trunc:
                still_truncated = True
            out.extend(_convert_rows(sub_rows))
        truncated = still_truncated
    return out, truncated


def backfill_concept_members_dc(
    settings: Settings,
    trading_days: Iterable[str],
    *,
    snapshot_every_n_days: int = 10,
    fetcher: Callable[..., DataResult] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
) -> dict[str, Any]:
    """按周期采样回填严格 PIT 东财概念成分快照（dc_member）至 `aux/concept_members/year=YYYY.parquet`（分批原子落盘）。

    说明：每个交易日在回测时只允许读取 `snapshot_date <= current_date` 的最近历史快照，零前视偏差。
    若 `aux/concept_list/` 已存在对应日期的概念代码集，则仅保留概念板块成分以剔除行业/地域/大宽基冗余行。
    """
    import polars as pl

    t0 = time_mod.monotonic()
    norm_days = sorted({parse_iso_date(d, "trading_day").isoformat() for d in trading_days})
    step = max(1, int(snapshot_every_n_days))
    sample_days = [d for idx, d in enumerate(norm_days) if idx % step == 0]
    total_days = len(sample_days)
    flush_threshold = int(flush_every_n_days)
    root = aux_dir(settings)
    ds_dir = root / "concept_members"
    ds_dir.mkdir(parents=True, exist_ok=True)

    existing_by_year = _scan_existing_trade_dates_by_year(ds_dir)

    allowed_concepts_by_day = _load_concept_codes_by_day(root)
    fetched_days: list[str] = []
    skipped_days: list[str] = []
    failed_days: list[str] = []
    gaps_out: list[dict[str, Any]] = []
    rows_by_year: dict[int, list[dict[str, Any]]] = {}
    written_files_set: set[str] = set()
    rows_written = 0
    pending_days_in_batch = 0

    def _flush_buffers() -> bool:
        nonlocal rows_written, pending_days_in_batch
        flushed_any = False
        for yr, new_rows in sorted(rows_by_year.items()):
            if not new_rows:
                continue
            new_df = pl.DataFrame(new_rows, infer_schema_length=None).unique(
                subset=["trade_date", "board_code", "symbol"], keep="last"
            )
            part_path = ds_dir / f"year={yr}.parquet"
            new_dates = new_df["trade_date"].unique().to_list()
            if part_path.is_file():
                old_df = pl.read_parquet(part_path)
                kept_old = old_df.filter(~pl.col("trade_date").is_in(new_dates))
                merged_df = pl.concat([kept_old, new_df], how="diagonal_relaxed")
            else:
                merged_df = new_df
            merged_df = merged_df.sort(["trade_date", "board_code", "symbol"])
            _atomic_write_parquet(merged_df, part_path)
            written_files_set.add(str(part_path))
            rows_written += new_df.height
            existing_by_year.setdefault(yr, set()).update(str(d) for d in new_dates if d)
            flushed_any = True
        rows_by_year.clear()
        pending_days_in_batch = 0
        return flushed_any

    for idx, day_iso in enumerate(sample_days):
        yr = int(day_iso[:4])
        if not overwrite and day_iso in existing_by_year.get(yr, set()):
            skipped_days.append(day_iso)
            done_cnt = idx + 1
            if done_cnt == 1 or done_cnt == total_days or done_cnt % 100 == 0:
                _emit_backfill_progress(
                    progress_callback,
                    dataset="concept_members",
                    phase="backfill",
                    day_index=done_cnt,
                    total_days=total_days,
                    current_date=day_iso,
                    fetched_days=len(fetched_days),
                    skipped_days=len(skipped_days),
                    failed_days=len(failed_days),
                    rows_written=rows_written,
                    flushed=False,
                    t0=t0,
                )
            continue
        if sleep_sec > 0 and idx > 0:
            time_mod.sleep(sleep_sec)

        day_rows: list[dict[str, Any]] = []
        allowed = allowed_concepts_by_day.get(day_iso)
        if fetcher is not None:
            res = fetcher("concept_members", settings, taxonomy="dc", trade_date=day_iso)
            for g in res.gaps:
                gaps_out.append({"trade_date": day_iso, "code": g.code, "message": g.message, "source": g.source})
            for row in res.records:
                raw_bc = row.get("board_code") or row.get("ts_code")
                raw_sym = row.get("symbol") or row.get("con_code")
                if not raw_bc or not raw_sym:
                    continue
                try:
                    bc = normalize_board_code(str(raw_bc))
                    sym = normalize_symbol(str(raw_sym))
                except ValueError:
                    continue
                day_rows.append(
                    {
                        "trade_date": day_iso,
                        "board_code": bc,
                        "board_type": str(row.get("board_type") or "concept"),
                        "taxonomy": str(row.get("taxonomy") or "dc"),
                        "symbol": sym,
                        "name": str(row["name"]).strip() if row.get("name") else None,
                    }
                )
        else:
            try:
                day_rows, trunc = _fetch_tushare_dc_member_day(
                    settings,
                    day_iso,
                    http=http,
                    allowed_codes=allowed,
                )
                if trunc:
                    gaps_out.append(
                        {
                            "trade_date": day_iso,
                            "code": "POSSIBLY_TRUNCATED",
                            "message": f"Tushare dc_member 在 {day_iso} 返回达分页上限，可能截断",
                            "source": "tushare",
                        }
                    )
            except SourceError as exc:
                gaps_out.append({"trade_date": day_iso, "code": exc.code, "message": exc.message, "source": "tushare"})
                failed_days.append(day_iso)
                _emit_backfill_progress(
                    progress_callback,
                    dataset="concept_members",
                    phase="backfill",
                    day_index=idx + 1,
                    total_days=total_days,
                    current_date=day_iso,
                    fetched_days=len(fetched_days),
                    skipped_days=len(skipped_days),
                    failed_days=len(failed_days),
                    rows_written=rows_written,
                    flushed=False,
                    t0=t0,
                )
                continue

        if allowed:
            day_rows = [r for r in day_rows if r["board_code"] in allowed]
        if not day_rows:
            failed_days.append(day_iso)
            _emit_backfill_progress(
                progress_callback,
                dataset="concept_members",
                phase="backfill",
                day_index=idx + 1,
                total_days=total_days,
                current_date=day_iso,
                fetched_days=len(fetched_days),
                skipped_days=len(skipped_days),
                failed_days=len(failed_days),
                rows_written=rows_written,
                flushed=False,
                t0=t0,
            )
            continue
        fetched_days.append(day_iso)
        rows_by_year.setdefault(yr, []).extend(day_rows)
        pending_days_in_batch += 1
        did_flush = False
        if flush_threshold > 0 and pending_days_in_batch >= flush_threshold:
            did_flush = _flush_buffers()
        _emit_backfill_progress(
            progress_callback,
            dataset="concept_members",
            phase="flush" if did_flush else "backfill",
            day_index=idx + 1,
            total_days=total_days,
            current_date=day_iso,
            fetched_days=len(fetched_days),
            skipped_days=len(skipped_days),
            failed_days=len(failed_days),
            rows_written=rows_written,
            flushed=did_flush,
            t0=t0,
        )

    final_flushed = _flush_buffers()
    written_files = sorted(written_files_set)
    total_rows, all_dates = _summarize_year_parquets(ds_dir)

    summary = {
        "dataset": "concept_members",
        "taxonomy": "dc",
        "snapshot_every_n_days": step,
        "snapshot_days": len(all_dates),
        "fetched_days": len(fetched_days),
        "skipped_days": len(skipped_days),
        "failed_days": len(failed_days),
        "rows_written": rows_written,
        "total_rows": total_rows,
        "min_date": all_dates[0] if all_dates else None,
        "max_date": all_dates[-1] if all_dates else None,
        "files": written_files,
        "gaps": gaps_out[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "concept_members", summary)
    _emit_backfill_progress(
        progress_callback,
        dataset="concept_members",
        phase="done",
        day_index=total_days,
        total_days=total_days,
        current_date=sample_days[-1] if sample_days else None,
        fetched_days=len(fetched_days),
        skipped_days=len(skipped_days),
        failed_days=len(failed_days),
        rows_written=rows_written,
        flushed=final_flushed,
        t0=t0,
    )
    return summary


def _classify_st_flags(name: str, change_reason: str | None) -> tuple[bool, bool, bool]:
    upper_name = name.upper()
    reason = (change_reason or "").strip()
    is_delist = (reason == "退市整理期") or name.endswith("退") or ("退市" in name)
    is_st = ("ST" in upper_name or "PT" in upper_name or reason == "PT") and not is_delist
    is_rw = is_st or is_delist or ("风险警示" in reason) or (reason == "PT")
    return is_st, is_delist, is_rw


def _parse_date_any(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if len(text) == 8 and text.isdigit():
        return parse_compact_date(text, optional=True)
    return parse_iso_date(text, "date").isoformat()


def backfill_stock_st(
    settings: Settings,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """增量回填历史更名与 ST/退市整理期区间表至 `aux/stock_st.parquet`（Tushare namechange）。"""
    import polars as pl

    root = aux_dir(settings)
    dest = root / "stock_st.parquet"
    existing_rows: list[dict[str, Any]] = []
    max_existing_start: str | None = None
    if dest.is_file():
        old_df = pl.read_parquet(dest)
        for row in old_df.iter_rows(named=True):
            sd = row.get("start_date")
            ed = row.get("end_date")
            if not row.get("symbol") or not sd:
                continue
            if ed is not None and str(sd) > str(ed):
                continue
            existing_rows.append(dict(row))
            if max_existing_start is None or str(sd) > max_existing_start:
                max_existing_start = str(sd)

    if start_date is not None:
        eff_start = parse_iso_date(start_date, "start_date")
    elif max_existing_start is not None:
        eff_start = date.fromisoformat(max_existing_start) - timedelta(days=30)
    else:
        eff_start = date(1990, 1, 1)

    if end_date is not None:
        eff_end = parse_iso_date(end_date, "end_date")
    else:
        eff_end = now_shanghai().date() + timedelta(days=30)

    if eff_start > eff_end:
        eff_start = eff_end - timedelta(days=30)

    raw_records: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    if fetcher is not None:
        res = fetcher("namechange", settings, start=eff_start.isoformat(), end=eff_end.isoformat())
        for g in res.gaps:
            gaps.append({"code": g.code, "message": g.message, "source": g.source})
        raw_records.extend(res.records)
    else:
        from data.tushare import CREDENTIAL, _call_tushare_paginated, _require_credential

        token = _require_credential(settings.credential(CREDENTIAL))
        cur = eff_start
        while cur <= eff_end:
            chunk_end = min(eff_end, cur + timedelta(days=364))
            rows, truncated, _ = _call_tushare_paginated(
                "namechange",
                {"start_date": cur.strftime("%Y%m%d"), "end_date": chunk_end.strftime("%Y%m%d")},
                "ts_code,name,start_date,end_date,ann_date,change_reason",
                token,
                http,
                page_size=5000,
                max_pages=10,
            )
            if truncated:
                gaps.append(
                    {
                        "code": "POSSIBLY_TRUNCATED",
                        "message": f"Tushare namechange 在 {cur.isoformat()}..{chunk_end.isoformat()} 达到分页上限",
                        "source": "tushare",
                    }
                )
            raw_records.extend(rows)
            cur = chunk_end + timedelta(days=1)

    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for row in existing_rows:
        merged[(str(row["symbol"]), str(row["start_date"]))] = row

    new_count = 0
    for row in raw_records:
        raw_code = row.get("symbol") or row.get("ts_code")
        raw_name = row.get("name")
        if not raw_code or not raw_name:
            continue
        try:
            sym = normalize_symbol(str(raw_code))
            sd_iso = _parse_date_any(row.get("start_date"))
            ed_iso = _parse_date_any(row.get("end_date"))
            ann_iso = _parse_date_any(row.get("ann_date"))
        except (ValueError, SourceError):
            continue
        if not sd_iso or (ed_iso is not None and sd_iso > ed_iso):
            continue
        name_str = str(raw_name).strip()
        reason_str = str(row["change_reason"]).strip() if row.get("change_reason") else None
        is_st, is_delist, is_rw = _classify_st_flags(name_str, reason_str)
        key = (sym, sd_iso)
        if key not in merged:
            new_count += 1
        merged[key] = {
            "symbol": sym,
            "name": name_str,
            "start_date": sd_iso,
            "end_date": ed_iso,
            "ann_date": ann_iso,
            "change_reason": reason_str,
            "is_st": is_st,
            "is_delisting_period": is_delist,
            "is_risk_warning": is_rw,
        }

    # 若同一标的出现更新的 start_date 且旧记录 end_date 仍为空，则自动在次日前一天收口旧区间
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for item in merged.values():
        by_sym.setdefault(item["symbol"], []).append(item)
    final_rows: list[dict[str, Any]] = []
    for sym in sorted(by_sym):
        entries = sorted(by_sym[sym], key=lambda x: x["start_date"])
        for i in range(len(entries) - 1):
            cur_ent = entries[i]
            nxt_sd = entries[i + 1]["start_date"]
            if cur_ent.get("end_date") is None and nxt_sd > cur_ent["start_date"]:
                cur_ent["end_date"] = (date.fromisoformat(nxt_sd) - timedelta(days=1)).isoformat()
        final_rows.extend(entries)

    schema = {
        "symbol": pl.String,
        "name": pl.String,
        "start_date": pl.String,
        "end_date": pl.String,
        "ann_date": pl.String,
        "change_reason": pl.String,
        "is_st": pl.Boolean,
        "is_delisting_period": pl.Boolean,
        "is_risk_warning": pl.Boolean,
    }
    out_df = pl.DataFrame(final_rows, schema=schema).sort(["symbol", "start_date"])
    _atomic_write_parquet(out_df, dest)

    max_sd = str(out_df["start_date"].max()) if out_df.height > 0 else None
    summary = {
        "dataset": "stock_st",
        "rows": out_df.height,
        "symbols": int(out_df["symbol"].n_unique()) if out_df.height > 0 else 0,
        "added_or_updated": new_count,
        "max_start_date": max_sd,
        "file": str(dest),
        "gaps": gaps,
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "stock_st", summary)
    return summary


def backfill_sw_industry(
    settings: Settings,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """全量更新申万 2021 一级行业历史进出表至 `aux/sw_industry.parquet`（保留合法 SW2014 历史并剔除倒挂区间）。"""
    import polars as pl

    root = aux_dir(settings)
    dest = root / "sw_industry.parquet"
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    removed_inverted = 0

    if dest.is_file():
        old_df = pl.read_parquet(dest)
        for row in old_df.iter_rows(named=True):
            sym = row.get("symbol")
            code = row.get("industry_code")
            in_d = row.get("in_date")
            out_d = row.get("out_date")
            if not sym or not code or not in_d:
                continue
            if out_d is not None and str(in_d) > str(out_d):
                removed_inverted += 1
                continue
            merged[(str(sym), str(code).upper(), str(in_d))] = {
                "symbol": str(sym),
                "industry_code": str(code).upper(),
                "industry_name": str(row.get("industry_name") or "").strip(),
                "in_date": str(in_d),
                "out_date": str(out_d) if out_d else None,
            }

    raw_rows: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    if fetcher is not None:
        res = fetcher("sw_industry_all", settings)
        for g in res.gaps:
            gaps.append({"code": g.code, "message": g.message, "source": g.source})
        raw_rows.extend(res.records)
    else:
        from data.tushare import CREDENTIAL, _call_tushare_paginated, _require_credential

        token = _require_credential(settings.credential(CREDENTIAL))
        for flag in ("Y", "N"):
            rows, truncated, _ = _call_tushare_paginated(
                "index_member_all",
                {"is_new": flag},
                "l1_code,l1_name,ts_code,in_date,out_date,is_new",
                token,
                http,
                page_size=2000,
                max_pages=10,
            )
            if truncated:
                gaps.append(
                    {
                        "code": "POSSIBLY_TRUNCATED",
                        "message": f"Tushare index_member_all(is_new={flag}) 达到分页上限",
                        "source": "tushare",
                    }
                )
            raw_rows.extend(rows)

    for row in raw_rows:
        raw_code = row.get("symbol") or row.get("ts_code")
        ind_code = str(row.get("industry_code") or row.get("l1_code") or "").strip().upper()
        ind_name = str(row.get("industry_name") or row.get("l1_name") or "").strip()
        if not raw_code or not ind_code or not ind_name:
            continue
        try:
            sym = normalize_symbol(str(raw_code))
            in_iso = _parse_date_any(row.get("in_date"))
            out_iso = _parse_date_any(row.get("out_date"))
        except (ValueError, SourceError):
            continue
        if not in_iso:
            continue
        if out_iso is not None and in_iso > out_iso:
            removed_inverted += 1
            continue
        merged[(sym, ind_code, in_iso)] = {
            "symbol": sym,
            "industry_code": ind_code,
            "industry_name": ind_name,
            "in_date": in_iso,
            "out_date": out_iso,
        }

    schema = {
        "symbol": pl.String,
        "industry_code": pl.String,
        "industry_name": pl.String,
        "in_date": pl.String,
        "out_date": pl.String,
    }
    ordered = [merged[k] for k in sorted(merged, key=lambda x: (x[0], x[2], x[1]))]
    out_df = pl.DataFrame(ordered, schema=schema)
    _atomic_write_parquet(out_df, dest)

    summary = {
        "dataset": "sw_industry",
        "rows": out_df.height,
        "symbols": int(out_df["symbol"].n_unique()) if out_df.height > 0 else 0,
        "industries": int(out_df["industry_code"].n_unique()) if out_df.height > 0 else 0,
        "removed_inverted_rows": removed_inverted,
        "file": str(dest),
        "gaps": gaps,
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "sw_industry", summary)
    return summary


def backfill_aux_datasets(
    settings: Settings,
    datasets: Iterable[str],
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    trading_days: Iterable[str] | None = None,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    member_snapshot_every_n_days: int = 10,
    benchmark_indices: Iterable[str] = DEFAULT_BENCHMARK_INDICES,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
    top10_scopes: Iterable[str] = ("float", "all"),
    include_dragon_tiger_seats: bool = True,
    max_workers: int = 4,
) -> dict[str, dict[str, Any]]:
    """批量增量回填多个历史辅助数据集至 `<private>/data/history/aux/`。"""
    req = list(dict.fromkeys(str(ds) for ds in datasets))
    for ds in req:
        if ds not in SUPPORTED_AUX_DATASETS:
            raise ValueError(f"不支持的历史辅助数据集: {ds!r}")

    results: dict[str, dict[str, Any]] = {}
    if "stock_list_full" in req:
        t0_sl = time_mod.monotonic()
        results["stock_list_full"] = backfill_stock_list_full(settings, fetcher=fetcher)
        _emit_backfill_progress(
            progress_callback,
            dataset="stock_list_full",
            phase="done",
            day_index=1,
            total_days=1,
            current_date=None,
            fetched_days=1,
            skipped_days=0,
            failed_days=0,
            rows_written=int(results["stock_list_full"].get("rows", 0)),
            flushed=True,
            t0=t0_sl,
        )
    if "stock_st" in req:
        t0_st = time_mod.monotonic()
        st_start = None if (aux_dir(settings) / "stock_st.parquet").is_file() else start_date
        results["stock_st"] = backfill_stock_st(settings, start_date=st_start, end_date=end_date, fetcher=fetcher)
        _emit_backfill_progress(
            progress_callback,
            dataset="stock_st",
            phase="done",
            day_index=1,
            total_days=1,
            current_date=results["stock_st"].get("max_start_date"),
            fetched_days=1,
            skipped_days=0,
            failed_days=0,
            rows_written=int(results["stock_st"].get("rows", 0)),
            flushed=True,
            t0=t0_st,
        )
    if "sw_industry" in req:
        t0_sw = time_mod.monotonic()
        results["sw_industry"] = backfill_sw_industry(settings, fetcher=fetcher)
        _emit_backfill_progress(
            progress_callback,
            dataset="sw_industry",
            phase="done",
            day_index=1,
            total_days=1,
            current_date=None,
            fetched_days=1,
            skipped_days=0,
            failed_days=0,
            rows_written=int(results["sw_industry"].get("rows", 0)),
            flushed=True,
            t0=t0_sw,
        )
    if "trade_cal" in req:
        t0_tc = time_mod.monotonic()
        results["trade_cal"] = backfill_trade_cal(settings, start_date, end_date, fetcher=fetcher)
        _emit_backfill_progress(
            progress_callback,
            dataset="trade_cal",
            phase="done",
            day_index=1,
            total_days=1,
            current_date=results["trade_cal"].get("max_date"),
            fetched_days=1,
            skipped_days=0,
            failed_days=0,
            rows_written=int(results["trade_cal"].get("rows", 0)),
            flushed=True,
            t0=t0_tc,
        )

    need_days = any(
        ds
        in (
            "daily_metrics",
            "price_limits",
            "financial_ttm",
            "stock_moneyflow",
            "limit_pool",
            "limit_stats",
            "dragon_tiger",
            "margin_trading",
            "block_trades",
            "concept_list",
            "board_index_bars",
            "concept_members",
        )
        for ds in req
    )
    days = _resolve_target_days(settings, start_date, end_date, trading_days=trading_days) if need_days else []

    by_date_ds = [
        ds
        for ds in req
        if ds in SUPPORTED_BY_DATE_AUX_DATASETS and ds not in SUPPORTED_EVENT_SHAREHOLDER_DATASETS
    ]
    for ds in by_date_ds:
        results[ds] = backfill_by_date_dataset(
            settings,
            ds,
            days,
            fetcher=fetcher,
            overwrite=overwrite,
            sleep_sec=sleep_sec,
            progress_callback=progress_callback,
            flush_every_n_days=flush_every_n_days,
        )

    if "shareholder_count" in req:
        results["shareholder_count"] = backfill_shareholder_count(
            settings,
            start_date,
            end_date,
            fetcher=fetcher,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )
    if "top10_holders" in req:
        results["top10_holders"] = backfill_top10_holders(
            settings,
            start_date,
            end_date,
            scopes=top10_scopes,
            fetcher=fetcher,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )
    if "holder_trade" in req:
        results["holder_trade"] = backfill_holder_trade(
            settings,
            start_date,
            end_date,
            fetcher=fetcher,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )
    if "equity_pledge" in req:
        results["equity_pledge"] = backfill_equity_pledge(
            settings,
            start_date,
            end_date,
            fetcher=fetcher,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )
    if "share_float" in req:
        results["share_float"] = backfill_share_float(
            settings,
            start_date,
            end_date,
            fetcher=fetcher,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )

    if "northbound_flow" in req:
        results["northbound_flow"] = backfill_northbound_flow(
            settings,
            start_date,
            end_date,
            fetcher=fetcher,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )
    if "southbound_flow" in req:
        results["southbound_flow"] = backfill_southbound_flow(
            settings,
            start_date,
            end_date,
            fetcher=fetcher,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )
    if "dragon_tiger" in req:
        results["dragon_tiger"] = backfill_dragon_tiger(
            settings,
            days,
            include_seats=include_dragon_tiger_seats,
            fetcher=fetcher,
            overwrite=overwrite,
            sleep_sec=sleep_sec,
            progress_callback=progress_callback,
            flush_every_n_days=flush_every_n_days,
            max_workers=max_workers,
        )
    if "margin_trading" in req:
        results["margin_trading"] = backfill_margin_trading(
            settings,
            days,
            fetcher=fetcher,
            overwrite=overwrite,
            sleep_sec=sleep_sec,
            progress_callback=progress_callback,
            flush_every_n_days=flush_every_n_days,
            max_workers=max_workers,
        )
    if "block_trades" in req:
        results["block_trades"] = backfill_block_trades(
            settings,
            days,
            fetcher=fetcher,
            overwrite=overwrite,
            sleep_sec=sleep_sec,
            progress_callback=progress_callback,
            flush_every_n_days=flush_every_n_days,
            max_workers=max_workers,
        )

    if "concept_list" in req:
        results["concept_list"] = backfill_concept_list_dc(
            settings,
            days,
            fetcher=fetcher,
            overwrite=overwrite,
            sleep_sec=sleep_sec,
            progress_callback=progress_callback,
            flush_every_n_days=flush_every_n_days,
        )
    if "board_index_bars" in req:
        results["board_index_bars"] = backfill_board_index_bars_dc(
            settings,
            days,
            benchmark_indices=benchmark_indices,
            fetcher=fetcher,
            overwrite=overwrite,
            sleep_sec=sleep_sec,
            progress_callback=progress_callback,
            flush_every_n_days=flush_every_n_days,
        )
    if "concept_members" in req:
        results["concept_members"] = backfill_concept_members_dc(
            settings,
            days,
            snapshot_every_n_days=member_snapshot_every_n_days,
            fetcher=fetcher,
            overwrite=overwrite,
            sleep_sec=sleep_sec,
            progress_callback=progress_callback,
            flush_every_n_days=flush_every_n_days,
        )
    return results
