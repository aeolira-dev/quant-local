"""扩展历史辅助数据集增量回填器（股东筹码 5 表事件归档 + 资金与交易扩展 5 表）。

说明：
- 严格保持模块顶层零 `polars` 导入（所有 `import polars as pl` 均在函数体内惰性导入）；
- 股东筹码 5 表采用按公告日/报告期/周报分片一次批量拉取并落盘紧凑事件/周期表 `aux/<dataset>.parquet`，
  避免逐交易日重复请求与百万行日截面冗余；
- 资金与交易扩展 5 表包含 `northbound_flow`、`southbound_flow`（单文件区间全历史）以及
  `dragon_tiger`、`margin_trading`、`block_trades`（按年份分批原子落盘 + 限流退避重试）。
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import threading
import time as time_mod
from typing import Any, Callable, Iterable

from core.config import Settings
from core.market import normalize_symbol, now_shanghai
from core.models import DataResult
from data.fields import clean_text, parse_compact_date, parse_int, parse_iso_date, parse_number
from data.http import SourceError, fetch as http_fetch

_RETRYABLE_CODES = frozenset({"RATE_LIMITED", "TIMEOUT", "SOURCE_UNAVAILABLE"})
_DAILY_QUOTA_MARKERS = ("每天", "每日")


class _SlidingRateLimiter:
    """线程安全的滑动 60 秒请求限速器（默认不超过 360 次/分，规避 Tushare 500/分硬限流）。"""

    def __init__(self, max_per_minute: int = 360) -> None:
        self._limit = max(1, int(max_per_minute))
        self._lock = threading.Lock()
        self._stamps: deque[float] = deque()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time_mod.monotonic()
                cutoff = now - 60.0
                while self._stamps and self._stamps[0] <= cutoff:
                    self._stamps.popleft()
                if len(self._stamps) < self._limit:
                    self._stamps.append(now)
                    return
                wait_s = max(0.05, (self._stamps[0] + 60.02) - now)
            time_mod.sleep(wait_s)


def _aux_dir(settings: Settings) -> Path:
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


def _emit_progress(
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


def _call_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = 6,
    sleep_fn: Callable[[float], None] = time_mod.sleep,
) -> Any:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except SourceError as exc:
            if exc.code == "RATE_LIMITED" and any(m in exc.message for m in _DAILY_QUOTA_MARKERS):
                raise
            if exc.code not in _RETRYABLE_CODES or attempt >= max_retries:
                raise
            base_delay = 5.0 * (2**attempt) if exc.code == "RATE_LIMITED" else 2.0 * (2**attempt)
            delay = min(65.0, max(float(exc.retry_after or 0.0), base_delay))
            sleep_fn(delay)
    raise AssertionError("unreachable")


def _parse_date_any(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if len(text) == 8 and text.isdigit():
        return parse_compact_date(text, optional=True)
    return parse_iso_date(text, "date").isoformat()


def _quarter_ends_between(start_d: date, end_d: date) -> list[str]:
    """生成覆盖 [start_d, end_d] 区间的所有季度报告期（YYYYMMDD 升序）。"""
    periods: list[str] = []
    for yr in range(start_d.year - 1, end_d.year + 1):
        for mmdd in ("0331", "0630", "0930", "1231"):
            p_iso = f"{yr}-{mmdd[:2]}-{mmdd[2:]}"
            p_d = date.fromisoformat(p_iso)
            if p_d >= start_d - timedelta(days=120) and p_d <= end_d:
                periods.append(f"{yr}{mmdd}")
    return periods


def _weekly_report_candidates(settings: Settings, start_d: date, end_d: date) -> list[date]:
    """按交易日历确定每个自然周的最后一个交易日（日历未覆盖的周以周五兜底）作为中登周报候选日。"""
    import polars as pl

    cal_path = _aux_dir(settings) / "trade_cal.parquet"
    by_iso_week: dict[tuple[int, int], date] = {}
    if cal_path.is_file():
        df = pl.read_parquet(cal_path)
        if "trade_date" in df.columns:
            s_iso = start_d.isoformat()
            e_iso = end_d.isoformat()
            for d_raw in df["trade_date"].cast(pl.String).to_list():
                if not d_raw:
                    continue
                d_s = str(d_raw)
                if not (s_iso <= d_s <= e_iso):
                    continue
                d_obj = date.fromisoformat(d_s)
                iso_cal = d_obj.isocalendar()
                key = (iso_cal.year, iso_cal.week)
                prev = by_iso_week.get(key)
                if prev is None or d_obj > prev:
                    by_iso_week[key] = d_obj

    days_to_fri = (4 - start_d.weekday()) % 7
    cur = start_d + timedelta(days=days_to_fri)
    while cur <= end_d:
        iso_cal = cur.isocalendar()
        key = (iso_cal.year, iso_cal.week)
        by_iso_week.setdefault(key, cur)
        cur += timedelta(days=7)

    return [by_iso_week[k] for k in sorted(by_iso_week)]


# ---------------------------------------------------------------------------
# 1. 股东筹码 5 表（事件/周期型严格 PIT 归档）
# ---------------------------------------------------------------------------


def backfill_shareholder_count(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """分片增量回填严格 PIT 股东户数事件表至 `aux/shareholder_count.parquet`。"""
    import polars as pl

    t0 = time_mod.monotonic()
    start_d = parse_iso_date(start_date, "start_date")
    end_d = parse_iso_date(end_date, "end_date")
    if start_d > end_d:
        raise ValueError(f"start_date ({start_d}) 不能晚于 end_date ({end_d})")

    root = _aux_dir(settings)
    dest = root / "shareholder_count.parquet"
    schema = {
        "symbol": pl.String,
        "end_date": pl.String,
        "ann_date": pl.String,
        "holder_num": pl.Int64,
    }

    existing_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    max_existing_ann: str | None = None
    if dest.is_file() and not overwrite:
        old_df = pl.read_parquet(dest)
        for r in old_df.iter_rows(named=True):
            sym, ed, ad = r.get("symbol"), r.get("end_date"), r.get("ann_date")
            if not sym or not ed or not ad:
                continue
            key = (str(sym), str(ed), str(ad))
            existing_rows[key] = {
                "symbol": key[0],
                "end_date": key[1],
                "ann_date": key[2],
                "holder_num": int(r["holder_num"]) if r.get("holder_num") is not None else None,
            }
            if max_existing_ann is None or key[2] > max_existing_ann:
                max_existing_ann = key[2]

    eff_start = start_d - timedelta(days=400)
    if max_existing_ann is not None:
        eff_start = max(eff_start, date.fromisoformat(max_existing_ann) - timedelta(days=15))

    raw_rows: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    windows: list[tuple[date, date]] = []
    cur = eff_start
    while cur <= end_d:
        w_end = min(end_d, cur + timedelta(days=89))
        windows.append((cur, w_end))
        cur = w_end + timedelta(days=1)

    total_w = len(windows)
    if fetcher is not None:
        res = fetcher("stk_holdernumber", settings, start=eff_start.isoformat(), end=end_d.isoformat())
        for g in res.gaps:
            gaps.append({"code": g.code, "message": g.message, "source": g.source})
        raw_rows.extend(res.records)
        _emit_progress(
            progress_callback,
            dataset="shareholder_count",
            phase="backfill",
            day_index=1,
            total_days=1,
            current_date=end_d.isoformat(),
            fetched_days=1,
            skipped_days=0,
            failed_days=0,
            rows_written=len(raw_rows),
            flushed=False,
            t0=t0,
        )
    else:
        from data.tushare import CREDENTIAL, _call_tushare_date_chunks, _require_credential

        token = _require_credential(settings.credential(CREDENTIAL))
        for idx, (w_s, w_e) in enumerate(windows):
            rows, trunc, _ = _call_with_retry(
                lambda ws=w_s, we=w_e: _call_tushare_date_chunks(
                    "stk_holdernumber",
                    {},
                    ws,
                    we,
                    "ts_code,ann_date,end_date,holder_num",
                    token,
                    http,
                    date_field="ann_date",
                    chunk_days=20,
                    page_size=5500,
                )
            )
            if trunc:
                gaps.append(
                    {
                        "code": "POSSIBLY_TRUNCATED",
                        "message": f"stk_holdernumber {w_s}..{w_e} 触发分页上限",
                        "source": "tushare",
                    }
                )
            raw_rows.extend(rows)
            _emit_progress(
                progress_callback,
                dataset="shareholder_count",
                phase="backfill",
                day_index=idx + 1,
                total_days=total_w,
                current_date=w_e.isoformat(),
                fetched_days=idx + 1,
                skipped_days=0,
                failed_days=0,
                rows_written=len(raw_rows),
                flushed=False,
                t0=t0,
            )

    added_or_updated = 0
    for row in raw_rows:
        raw_code = row.get("symbol") or row.get("ts_code")
        if not raw_code:
            continue
        try:
            sym = normalize_symbol(str(raw_code))
            ann_iso = _parse_date_any(row.get("ann_date"))
            end_iso = _parse_date_any(row.get("end_date"))
        except (ValueError, SourceError):
            continue
        if not ann_iso or not end_iso:
            continue
        num = parse_int(row.get("holder_num"))
        key = (sym, end_iso, ann_iso)
        prev = existing_rows.get(key)
        if prev is None or (prev["holder_num"] is None and num is not None) or (num is not None and prev["holder_num"] != num):
            added_or_updated += 1
            existing_rows[key] = {
                "symbol": sym,
                "end_date": end_iso,
                "ann_date": ann_iso,
                "holder_num": num,
            }

    ordered = [existing_rows[k] for k in sorted(existing_rows)]
    out_df = pl.DataFrame(ordered, schema=schema)
    _atomic_write_parquet(out_df, dest)

    min_ann = str(out_df["ann_date"].min()) if out_df.height > 0 else None
    max_ann = str(out_df["ann_date"].max()) if out_df.height > 0 else None
    summary = {
        "dataset": "shareholder_count",
        "storage_mode": "event",
        "rows": out_df.height,
        "added_or_updated": added_or_updated,
        "min_date": min_ann,
        "max_date": max_ann,
        "file": str(dest),
        "gaps": gaps[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "shareholder_count", summary)
    _emit_progress(
        progress_callback,
        dataset="shareholder_count",
        phase="done",
        day_index=max(1, total_w),
        total_days=max(1, total_w),
        current_date=max_ann,
        fetched_days=len(windows),
        skipped_days=0,
        failed_days=0,
        rows_written=out_df.height,
        flushed=True,
        t0=t0,
    )
    return summary


def backfill_top10_holders(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    scopes: Iterable[str] = ("float", "all"),
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """按季度报告期增量回填前十大股东聚合事件表至 `aux/top10_holders.parquet`。"""
    import polars as pl

    t0 = time_mod.monotonic()
    start_d = parse_iso_date(start_date, "start_date")
    end_d = parse_iso_date(end_date, "end_date")
    if start_d > end_d:
        raise ValueError(f"start_date ({start_d}) 不能晚于 end_date ({end_d})")

    req_scopes = tuple(dict.fromkeys(str(s).strip().lower() for s in scopes))
    for sc in req_scopes:
        if sc not in ("float", "all"):
            raise ValueError(f"top10_holders scope 非法: {sc!r}")

    root = _aux_dir(settings)
    dest = root / "top10_holders.parquet"
    schema = {
        "symbol": pl.String,
        "scope": pl.String,
        "end_date": pl.String,
        "ann_date": pl.String,
        "top10_float_ratio": pl.Float64,
        "top10_hold_ratio": pl.Float64,
        "top10_hold_shares": pl.Float64,
        "top10_hold_change_shares": pl.Float64,
        "holder_record_count": pl.Int64,
    }

    existing_rows: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    covered_periods_by_scope: dict[str, set[str]] = {}
    if dest.is_file() and not overwrite:
        old_df = pl.read_parquet(dest)
        for r in old_df.iter_rows(named=True):
            sym = r.get("symbol")
            sc = r.get("scope")
            ed = r.get("end_date")
            ad = r.get("ann_date")
            if not sym or not sc or not ed or not ad:
                continue
            key = (str(sym), str(sc), str(ed), str(ad))
            existing_rows[key] = dict(r)
            covered_periods_by_scope.setdefault(str(sc), set()).add(str(ed).replace("-", ""))

    periods = _quarter_ends_between(start_d - timedelta(days=400), end_d)
    refresh_tail = set(periods[-2:]) if len(periods) >= 2 else set(periods)
    tasks: list[tuple[str, str]] = [(sc, p) for sc in req_scopes for p in periods]
    total_tasks = len(tasks)
    gaps: list[dict[str, Any]] = []
    fetched_cnt = 0
    skipped_cnt = 0
    fields_str = (
        "ts_code,ann_date,end_date,holder_name,hold_amount,hold_ratio,"
        "hold_float_ratio,hold_change,holder_type"
    )

    def _aggregate_period_rows(scope_val: str, raw_items: list[dict[str, Any]]) -> None:
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row in raw_items:
            raw_code = row.get("symbol") or row.get("ts_code")
            if not raw_code:
                continue
            try:
                sym = normalize_symbol(str(raw_code))
                ann_iso = _parse_date_any(row.get("ann_date"))
                end_iso = _parse_date_any(row.get("end_date"))
            except (ValueError, SourceError):
                continue
            if not ann_iso or not end_iso:
                continue
            item = {
                "holder_name": clean_text(row.get("holder_name")),
                "hold_amount": parse_number(row.get("hold_amount")),
                "hold_change": parse_number(row.get("hold_change")),
                "hold_ratio": parse_number(row.get("hold_ratio")),
                "hold_float_ratio": parse_number(row.get("hold_float_ratio")),
            }
            grouped.setdefault((sym, end_iso, ann_iso), []).append(item)

        for (sym, end_iso, ann_iso), version_rows in grouped.items():
            deduped: list[dict[str, Any]] = []
            named_idx: dict[str, int] = {}
            for item in version_rows:
                hname = item["holder_name"]
                if hname is None:
                    deduped.append(item)
                elif hname in named_idx:
                    deduped[named_idx[hname]] = item
                else:
                    named_idx[hname] = len(deduped)
                    deduped.append(item)
            float_ratios = [h["hold_float_ratio"] for h in deduped if h["hold_float_ratio"] is not None]
            hold_ratios = [h["hold_ratio"] for h in deduped if h["hold_ratio"] is not None]
            hold_amounts = [h["hold_amount"] for h in deduped if h["hold_amount"] is not None]
            hold_changes = [h["hold_change"] for h in deduped if h["hold_change"] is not None]
            existing_rows[(sym, scope_val, end_iso, ann_iso)] = {
                "symbol": sym,
                "scope": scope_val,
                "end_date": end_iso,
                "ann_date": ann_iso,
                "top10_float_ratio": round(sum(float_ratios), 4) if float_ratios else None,
                "top10_hold_ratio": round(sum(hold_ratios), 4) if hold_ratios else None,
                "top10_hold_shares": round(sum(hold_amounts), 2) if hold_amounts else None,
                "top10_hold_change_shares": round(sum(hold_changes), 2) if hold_changes else None,
                "holder_record_count": len(deduped),
            }

    token: str | None = None
    if fetcher is None:
        from data.tushare import CREDENTIAL, _call_tushare_paginated, _require_credential

        token = _require_credential(settings.credential(CREDENTIAL))

    for idx, (sc, period) in enumerate(tasks):
        if not overwrite and period in covered_periods_by_scope.get(sc, set()) and period not in refresh_tail:
            skipped_cnt += 1
            _emit_progress(
                progress_callback,
                dataset="top10_holders",
                phase="backfill",
                day_index=idx + 1,
                total_days=total_tasks,
                current_date=period,
                fetched_days=fetched_cnt,
                skipped_days=skipped_cnt,
                failed_days=0,
                rows_written=len(existing_rows),
                flushed=False,
                t0=t0,
            )
            continue

        api_name = "top10_floatholders" if sc == "float" else "top10_holders"
        if fetcher is not None:
            res = fetcher(api_name, settings, period=period, scope=sc)
            for g in res.gaps:
                gaps.append({"period": period, "scope": sc, "code": g.code, "message": g.message, "source": g.source})
            rows = list(res.records)
            trunc = False
        else:
            assert token is not None
            rows, trunc, _ = _call_with_retry(
                lambda an=api_name, p=period: _call_tushare_paginated(
                    an,
                    {"period": p},
                    fields_str,
                    token,
                    http,
                    page_size=6000,
                    max_pages=25,
                )
            )
        if trunc:
            gaps.append(
                {
                    "period": period,
                    "scope": sc,
                    "code": "POSSIBLY_TRUNCATED",
                    "message": f"{api_name}(period={period}) 触发分页上限",
                    "source": "tushare",
                }
            )
        _aggregate_period_rows(sc, rows)
        fetched_cnt += 1
        _emit_progress(
            progress_callback,
            dataset="top10_holders",
            phase="backfill",
            day_index=idx + 1,
            total_days=total_tasks,
            current_date=period,
            fetched_days=fetched_cnt,
            skipped_days=skipped_cnt,
            failed_days=0,
            rows_written=len(existing_rows),
            flushed=False,
            t0=t0,
        )

    ordered = [existing_rows[k] for k in sorted(existing_rows)]
    out_df = pl.DataFrame(ordered, schema=schema)
    _atomic_write_parquet(out_df, dest)

    min_ann = str(out_df["ann_date"].min()) if out_df.height > 0 else None
    max_ann = str(out_df["ann_date"].max()) if out_df.height > 0 else None
    summary = {
        "dataset": "top10_holders",
        "storage_mode": "event",
        "scopes": list(req_scopes),
        "periods_fetched": fetched_cnt,
        "periods_skipped": skipped_cnt,
        "rows": out_df.height,
        "min_date": min_ann,
        "max_date": max_ann,
        "file": str(dest),
        "gaps": gaps[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "top10_holders", summary)
    _emit_progress(
        progress_callback,
        dataset="top10_holders",
        phase="done",
        day_index=max(1, total_tasks),
        total_days=max(1, total_tasks),
        current_date=max_ann,
        fetched_days=fetched_cnt,
        skipped_days=skipped_cnt,
        failed_days=0,
        rows_written=out_df.height,
        flushed=True,
        t0=t0,
    )
    return summary


def backfill_holder_trade(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """按公告日分片增量回填重要股东增减持原始事件表至 `aux/holder_trade.parquet`。"""
    import polars as pl

    t0 = time_mod.monotonic()
    start_d = parse_iso_date(start_date, "start_date")
    end_d = parse_iso_date(end_date, "end_date")
    if start_d > end_d:
        raise ValueError(f"start_date ({start_d}) 不能晚于 end_date ({end_d})")

    root = _aux_dir(settings)
    dest = root / "holder_trade.parquet"
    schema = {
        "symbol": pl.String,
        "ann_date": pl.String,
        "holder_name": pl.String,
        "holder_type": pl.String,
        "in_de": pl.String,
        "change_vol": pl.Float64,
        "change_ratio": pl.Float64,
        "after_share": pl.Float64,
        "after_ratio": pl.Float64,
        "avg_price": pl.Float64,
        "total_share": pl.Float64,
    }

    old_df: Any | None = None
    max_existing_ann: str | None = None
    if dest.is_file() and not overwrite:
        old_df = pl.read_parquet(dest)
        if old_df.height > 0 and "ann_date" in old_df.columns:
            max_existing_ann = str(old_df["ann_date"].max())

    eff_start = start_d - timedelta(days=90)
    if max_existing_ann is not None:
        eff_start = max(eff_start, date.fromisoformat(max_existing_ann) - timedelta(days=14))
    eff_start_iso = eff_start.isoformat()
    end_iso = end_d.isoformat()

    windows: list[tuple[date, date]] = []
    cur = eff_start
    while cur <= end_d:
        w_end = min(end_d, cur + timedelta(days=179))
        windows.append((cur, w_end))
        cur = w_end + timedelta(days=1)

    raw_rows: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    fields_str = (
        "ts_code,ann_date,holder_name,holder_type,in_de,change_vol,change_ratio,"
        "after_share,after_ratio,avg_price,total_share"
    )

    if fetcher is not None:
        res = fetcher("stk_holdertrade", settings, start=eff_start_iso, end=end_iso)
        for g in res.gaps:
            gaps.append({"code": g.code, "message": g.message, "source": g.source})
        raw_rows.extend(res.records)
    else:
        from data.tushare import CREDENTIAL, _call_tushare_date_chunks, _require_credential

        token = _require_credential(settings.credential(CREDENTIAL))
        for idx, (w_s, w_e) in enumerate(windows):
            rows, trunc, _ = _call_with_retry(
                lambda ws=w_s, we=w_e: _call_tushare_date_chunks(
                    "stk_holdertrade",
                    {},
                    ws,
                    we,
                    fields_str,
                    token,
                    http,
                    date_field="ann_date",
                    chunk_days=30,
                    page_size=3000,
                )
            )
            if trunc:
                gaps.append(
                    {
                        "code": "POSSIBLY_TRUNCATED",
                        "message": f"stk_holdertrade {w_s}..{w_e} 触发分页上限",
                        "source": "tushare",
                    }
                )
            raw_rows.extend(rows)
            _emit_progress(
                progress_callback,
                dataset="holder_trade",
                phase="backfill",
                day_index=idx + 1,
                total_days=len(windows),
                current_date=w_e.isoformat(),
                fetched_days=idx + 1,
                skipped_days=0,
                failed_days=0,
                rows_written=len(raw_rows),
                flushed=False,
                t0=t0,
            )

    new_records: list[dict[str, Any]] = []
    for row in raw_rows:
        raw_code = row.get("symbol") or row.get("ts_code")
        if not raw_code:
            continue
        try:
            sym = normalize_symbol(str(raw_code))
            ann_iso = _parse_date_any(row.get("ann_date"))
        except (ValueError, SourceError):
            continue
        if not ann_iso or ann_iso < eff_start_iso or ann_iso > end_iso:
            continue
        direction = str(row.get("in_de") or "").strip().upper()
        if direction not in ("IN", "DE"):
            continue
        c_vol = parse_number(row.get("change_vol"))
        c_ratio = parse_number(row.get("change_ratio"))
        new_records.append(
            {
                "symbol": sym,
                "ann_date": ann_iso,
                "holder_name": clean_text(row.get("holder_name")),
                "holder_type": clean_text(row.get("holder_type")),
                "in_de": direction,
                "change_vol": abs(c_vol) if c_vol is not None else None,
                "change_ratio": abs(c_ratio) if c_ratio is not None else None,
                "after_share": parse_number(row.get("after_share")),
                "after_ratio": parse_number(row.get("after_ratio")),
                "avg_price": parse_number(row.get("avg_price")),
                "total_share": parse_number(row.get("total_share")),
            }
        )

    new_df = pl.DataFrame(new_records, schema=schema)
    if old_df is not None and old_df.height > 0:
        kept_old = old_df.filter((pl.col("ann_date") < eff_start_iso) | (pl.col("ann_date") > end_iso))
        out_df = pl.concat([kept_old, new_df], how="diagonal_relaxed")
    else:
        out_df = new_df
    out_df = out_df.sort(["ann_date", "symbol"])
    _atomic_write_parquet(out_df, dest)

    min_ann = str(out_df["ann_date"].min()) if out_df.height > 0 else None
    max_ann = str(out_df["ann_date"].max()) if out_df.height > 0 else None
    summary = {
        "dataset": "holder_trade",
        "storage_mode": "event",
        "rows": out_df.height,
        "new_window_rows": new_df.height,
        "min_date": min_ann,
        "max_date": max_ann,
        "file": str(dest),
        "gaps": gaps[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "holder_trade", summary)
    _emit_progress(
        progress_callback,
        dataset="holder_trade",
        phase="done",
        day_index=max(1, len(windows)),
        total_days=max(1, len(windows)),
        current_date=max_ann,
        fetched_days=len(windows),
        skipped_days=0,
        failed_days=0,
        rows_written=out_df.height,
        flushed=True,
        t0=t0,
    )
    return summary


def backfill_equity_pledge(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """按中登周报统计日增量回填股权质押周报表至 `aux/equity_pledge.parquet`（强制滞后 +5 日生效）。"""
    import polars as pl

    t0 = time_mod.monotonic()
    start_d = parse_iso_date(start_date, "start_date")
    end_d = parse_iso_date(end_date, "end_date")
    if start_d > end_d:
        raise ValueError(f"start_date ({start_d}) 不能晚于 end_date ({end_d})")

    root = _aux_dir(settings)
    dest = root / "equity_pledge.parquet"
    schema = {
        "symbol": pl.String,
        "end_date": pl.String,
        "effective_date": pl.String,
        "pledge_count": pl.Int64,
        "unrest_pledge": pl.Float64,
        "rest_pledge": pl.Float64,
        "total_share": pl.Float64,
        "pledge_ratio": pl.Float64,
    }

    existing_rows: dict[tuple[str, str], dict[str, Any]] = {}
    covered_weeks: set[str] = set()
    if dest.is_file() and not overwrite:
        old_df = pl.read_parquet(dest)
        for r in old_df.iter_rows(named=True):
            sym, ed = r.get("symbol"), r.get("end_date")
            if not sym or not ed:
                continue
            existing_rows[(str(sym), str(ed))] = dict(r)
            covered_weeks.add(str(ed))

    cand_weeks = _weekly_report_candidates(settings, start_d - timedelta(days=35), end_d)
    refresh_tail = {d.isoformat() for d in cand_weeks[-2:]}
    total_w = len(cand_weeks)
    gaps: list[dict[str, Any]] = []
    fetched_cnt = 0
    skipped_cnt = 0
    fields_str = "ts_code,end_date,pledge_count,unrest_pledge,rest_pledge,total_share,pledge_ratio"

    token: str | None = None
    if fetcher is None:
        from data.tushare import CREDENTIAL, _call_tushare_paginated, _require_credential

        token = _require_credential(settings.credential(CREDENTIAL))

    for idx, week_d in enumerate(cand_weeks):
        week_iso = week_d.isoformat()
        if not overwrite and week_iso in covered_weeks and week_iso not in refresh_tail:
            skipped_cnt += 1
            if (idx + 1) == 1 or (idx + 1) == total_w or (idx + 1) % 50 == 0:
                _emit_progress(
                    progress_callback,
                    dataset="equity_pledge",
                    phase="backfill",
                    day_index=idx + 1,
                    total_days=total_w,
                    current_date=week_iso,
                    fetched_days=fetched_cnt,
                    skipped_days=skipped_cnt,
                    failed_days=0,
                    rows_written=len(existing_rows),
                    flushed=False,
                    t0=t0,
                )
            continue

        if fetcher is not None:
            res = fetcher("pledge_stat", settings, end_date=week_iso)
            for g in res.gaps:
                gaps.append({"end_date": week_iso, "code": g.code, "message": g.message, "source": g.source})
            rows = list(res.records)
            trunc = False
        else:
            assert token is not None
            rows, trunc, _ = _call_with_retry(
                lambda ed=week_d.strftime("%Y%m%d"): _call_tushare_paginated(
                    "pledge_stat",
                    {"end_date": ed},
                    fields_str,
                    token,
                    http,
                    page_size=3000,
                    max_pages=20,
                )
            )
            # 若节假日前最后交易日未出数且当天非周五，尝试同周周五兜底一次
            if not rows and week_d.weekday() != 4:
                fri_d = week_d + timedelta(days=(4 - week_d.weekday()) % 7)
                if fri_d <= end_d:
                    rows, trunc, _ = _call_with_retry(
                        lambda ed=fri_d.strftime("%Y%m%d"): _call_tushare_paginated(
                            "pledge_stat",
                            {"end_date": ed},
                            fields_str,
                            token,
                            http,
                            page_size=3000,
                            max_pages=20,
                        )
                    )

        if trunc:
            gaps.append(
                {
                    "end_date": week_iso,
                    "code": "POSSIBLY_TRUNCATED",
                    "message": f"pledge_stat(end_date={week_iso}) 触发分页上限",
                    "source": "tushare",
                }
            )
        for row in rows:
            raw_code = row.get("symbol") or row.get("ts_code")
            if not raw_code:
                continue
            try:
                sym = normalize_symbol(str(raw_code))
                ed_iso = _parse_date_any(row.get("end_date")) or week_iso
            except (ValueError, SourceError):
                continue
            eff_iso = (date.fromisoformat(ed_iso) + timedelta(days=5)).isoformat()
            existing_rows[(sym, ed_iso)] = {
                "symbol": sym,
                "end_date": ed_iso,
                "effective_date": eff_iso,
                "pledge_count": parse_int(row.get("pledge_count")),
                "unrest_pledge": parse_number(row.get("unrest_pledge"), multiplier=10000),
                "rest_pledge": parse_number(row.get("rest_pledge"), multiplier=10000),
                "total_share": parse_number(row.get("total_share"), multiplier=10000),
                "pledge_ratio": parse_number(row.get("pledge_ratio")),
            }
        fetched_cnt += 1
        _emit_progress(
            progress_callback,
            dataset="equity_pledge",
            phase="backfill",
            day_index=idx + 1,
            total_days=total_w,
            current_date=week_iso,
            fetched_days=fetched_cnt,
            skipped_days=skipped_cnt,
            failed_days=0,
            rows_written=len(existing_rows),
            flushed=False,
            t0=t0,
        )

    ordered = [existing_rows[k] for k in sorted(existing_rows, key=lambda x: (x[1], x[0]))]
    out_df = pl.DataFrame(ordered, schema=schema)
    _atomic_write_parquet(out_df, dest)

    min_ed = str(out_df["end_date"].min()) if out_df.height > 0 else None
    max_ed = str(out_df["end_date"].max()) if out_df.height > 0 else None
    summary = {
        "dataset": "equity_pledge",
        "storage_mode": "event",
        "weeks_fetched": fetched_cnt,
        "weeks_skipped": skipped_cnt,
        "rows": out_df.height,
        "min_date": min_ed,
        "max_date": max_ed,
        "file": str(dest),
        "gaps": gaps[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "equity_pledge", summary)
    _emit_progress(
        progress_callback,
        dataset="equity_pledge",
        phase="done",
        day_index=max(1, total_w),
        total_days=max(1, total_w),
        current_date=max_ed,
        fetched_days=fetched_cnt,
        skipped_days=skipped_cnt,
        failed_days=0,
        rows_written=out_df.height,
        flushed=True,
        t0=t0,
    )
    return summary


def backfill_share_float(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> dict[str, Any]:
    """按解禁日分片增量回填限售股解禁计划事件表至 `aux/share_float.parquet`（float_share 原值即股）。"""
    import polars as pl

    t0 = time_mod.monotonic()
    start_d = parse_iso_date(start_date, "start_date")
    end_d = parse_iso_date(end_date, "end_date")
    if start_d > end_d:
        raise ValueError(f"start_date ({start_d}) 不能晚于 end_date ({end_d})")

    root = _aux_dir(settings)
    dest = root / "share_float.parquet"
    schema = {
        "symbol": pl.String,
        "ann_date": pl.String,
        "float_date": pl.String,
        "holder_name": pl.String,
        "share_type": pl.String,
        "float_share": pl.Float64,
        "float_ratio": pl.Float64,
    }

    old_df: Any | None = None
    max_existing_ann: str | None = None
    if dest.is_file() and not overwrite:
        old_df = pl.read_parquet(dest)
        if old_df.height > 0 and "ann_date" in old_df.columns:
            max_existing_ann = str(old_df["ann_date"].max())

    # 覆盖目标窗口及未来 90 日限售解禁排期；增量模式刷新近端 30 日起至 end_d + 90 日
    scan_start = start_d if max_existing_ann is None else max(start_d, end_d - timedelta(days=30))
    scan_end = end_d + timedelta(days=90)
    scan_start_iso = scan_start.isoformat()
    scan_end_iso = scan_end.isoformat()

    windows: list[tuple[date, date]] = []
    cur = scan_start
    while cur <= scan_end:
        w_end = min(scan_end, cur + timedelta(days=59))
        windows.append((cur, w_end))
        cur = w_end + timedelta(days=1)

    raw_rows: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    fields_str = "ts_code,ann_date,float_date,float_share,float_ratio,holder_name,share_type"
    slf_path = root / "stock_list_full.parquet"
    use_symbol_mode = (
        fetcher is None
        and slf_path.is_file()
        and ((scan_end - scan_start).days > 180 or overwrite or old_df is None)
    )
    total_units = len(windows)

    if fetcher is not None:
        res = fetcher("share_float_raw", settings, start=scan_start_iso, end=scan_end_iso)
        for g in res.gaps:
            gaps.append({"code": g.code, "message": g.message, "source": g.source})
        raw_rows.extend(res.records)
    elif use_symbol_mode:
        from data.tushare import CREDENTIAL, _call_tushare_once, _require_credential

        token = _require_credential(settings.credential(CREDENTIAL))
        syms_list = sorted(
            {
                str(s)
                for s in pl.read_parquet(slf_path)["symbol"].cast(pl.String).to_list()
                if s
            }
        )
        total_units = len(syms_list)

        limiter = _SlidingRateLimiter(360)

        def _fetch_sym_float(sym: str) -> tuple[list[dict[str, Any]], bool]:
            out_s: list[dict[str, Any]] = []
            trunc_s = False
            off = 0
            for _ in range(16):
                def _do(s: str = sym, o: int = off) -> tuple[list[dict[str, Any]], bool | None, datetime]:
                    limiter.acquire()
                    return _call_tushare_once(
                        "share_float",
                        {"ts_code": s, "limit": 6000, "offset": o},
                        fields_str,
                        token,
                        http,
                        min_interval=0.05 if o > 0 else 0.0,
                    )

                rows_p, hm_p, _ = _call_with_retry(_do)
                out_s.extend(rows_p)
                if not rows_p or hm_p is False or (hm_p is None and len(rows_p) < 6000):
                    break
                off += len(rows_p)
                if off > 90000:
                    trunc_s = True
                    break
            return out_s, trunc_s

        done_s = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(_fetch_sym_float, sym): sym for sym in syms_list}
            for fut in as_completed(futs):
                sym = futs[fut]
                s_rows, s_trunc = fut.result()
                raw_rows.extend(s_rows)
                if s_trunc:
                    gaps.append(
                        {
                            "symbol": sym,
                            "code": "POSSIBLY_TRUNCATED",
                            "message": f"share_float({sym}) 超过 90,000 行上限",
                            "source": "tushare",
                        }
                    )
                done_s += 1
                if done_s == 1 or done_s == total_units or done_s % 250 == 0:
                    _emit_progress(
                        progress_callback,
                        dataset="share_float",
                        phase="backfill",
                        day_index=done_s,
                        total_days=total_units,
                        current_date=sym,
                        fetched_days=done_s,
                        skipped_days=0,
                        failed_days=0,
                        rows_written=len(raw_rows),
                        flushed=False,
                        t0=t0,
                    )
    else:
        from data.tushare import CREDENTIAL, _call_tushare_date_chunks, _require_credential

        token = _require_credential(settings.credential(CREDENTIAL))
        for idx, (w_s, w_e) in enumerate(windows):
            rows, trunc, _ = _call_with_retry(
                lambda ws=w_s, we=w_e: _call_tushare_date_chunks(
                    "share_float",
                    {},
                    ws,
                    we,
                    fields_str,
                    token,
                    http,
                    date_field="float_date",
                    chunk_days=7,
                    page_size=6000,
                    max_pages=15,
                )
            )
            if trunc:
                gaps.append(
                    {
                        "code": "POSSIBLY_TRUNCATED",
                        "message": f"share_float {w_s}..{w_e} 触发分页上限",
                        "source": "tushare",
                    }
                )
            raw_rows.extend(rows)
            _emit_progress(
                progress_callback,
                dataset="share_float",
                phase="backfill",
                day_index=idx + 1,
                total_days=len(windows),
                current_date=w_e.isoformat(),
                fetched_days=idx + 1,
                skipped_days=0,
                failed_days=0,
                rows_written=len(raw_rows),
                flushed=False,
                t0=t0,
            )

    new_records: list[dict[str, Any]] = []
    for row in raw_rows:
        raw_code = row.get("symbol") or row.get("ts_code")
        if not raw_code:
            continue
        try:
            sym = normalize_symbol(str(raw_code))
            ann_iso = _parse_date_any(row.get("ann_date"))
            flt_iso = _parse_date_any(row.get("float_date"))
        except (ValueError, SourceError):
            continue
        if not ann_iso or not flt_iso or flt_iso < scan_start_iso or flt_iso > scan_end_iso:
            continue
        f_share = parse_number(row.get("float_share"))
        f_ratio = parse_number(row.get("float_ratio"))
        new_records.append(
            {
                "symbol": sym,
                "ann_date": ann_iso,
                "float_date": flt_iso,
                "holder_name": clean_text(row.get("holder_name")),
                "share_type": clean_text(row.get("share_type")) or "",
                "float_share": f_share,
                "float_ratio": f_ratio,
            }
        )

    new_df = pl.DataFrame(new_records, schema=schema)
    if old_df is not None and old_df.height > 0:
        kept_old = old_df.filter((pl.col("float_date") < scan_start_iso) | (pl.col("float_date") > scan_end_iso))
        out_df = pl.concat([kept_old, new_df], how="diagonal_relaxed")
    else:
        out_df = new_df
    if out_df.height > 0:
        out_df = out_df.unique(
            subset=["symbol", "ann_date", "float_date", "holder_name", "share_type"],
            keep="last",
        ).sort(["float_date", "symbol", "ann_date"])
    _atomic_write_parquet(out_df, dest)

    min_flt = str(out_df["float_date"].min()) if out_df.height > 0 else None
    max_flt = str(out_df["float_date"].max()) if out_df.height > 0 else None
    max_ann = str(out_df["ann_date"].max()) if out_df.height > 0 else None
    summary = {
        "dataset": "share_float",
        "storage_mode": "event",
        "rows": out_df.height,
        "new_window_rows": new_df.height,
        "min_date": min_flt,
        "max_date": max_flt,
        "max_ann_date": max_ann,
        "file": str(dest),
        "gaps": gaps[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, "share_float", summary)
    _emit_progress(
        progress_callback,
        dataset="share_float",
        phase="done",
        day_index=max(1, total_units),
        total_days=max(1, total_units),
        current_date=max_flt,
        fetched_days=total_units,
        skipped_days=0,
        failed_days=0,
        rows_written=out_df.height,
        flushed=True,
        t0=t0,
    )
    return summary


# ---------------------------------------------------------------------------
# 2. 资金与交易扩展 5 表
# ---------------------------------------------------------------------------


def _backfill_mutual_flow(
    dataset: str,
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    import polars as pl
    from data import eastmoney, tushare

    t0 = time_mod.monotonic()
    start_d = parse_iso_date(start_date, "start_date")
    end_d = parse_iso_date(end_date, "end_date")
    if start_d > end_d:
        raise ValueError(f"start_date ({start_d}) 不能晚于 end_date ({end_d})")

    root = _aux_dir(settings)
    dest = root / f"{dataset}.parquet"
    existing_by_date: dict[str, dict[str, Any]] = {}
    if dest.is_file() and not overwrite:
        old_df = pl.read_parquet(dest)
        for r in old_df.iter_rows(named=True):
            if r.get("trade_date"):
                existing_by_date[str(r["trade_date"])] = dict(r)

    if existing_by_date and not overwrite:
        min_old = min(existing_by_date)
        max_old = max(existing_by_date)
        eff_start = start_d if start_d.isoformat() < min_old else max(start_d, date.fromisoformat(max_old) - timedelta(days=5))
    else:
        eff_start = start_d

    start_iso = eff_start.isoformat()
    end_iso = end_d.isoformat()
    gaps: list[dict[str, Any]] = []

    if fetcher is not None:
        res = fetcher(dataset, settings, start=start_iso, end=end_iso)
    elif dataset == "southbound_flow":
        res = _call_with_retry(lambda: eastmoney.fetch_southbound_flow({"start": start_iso, "end": end_iso}))
    else:
        try:
            res = _call_with_retry(lambda: eastmoney.fetch_northbound_flow({"start": start_iso, "end": end_iso}))
        except SourceError as em_exc:
            gaps.append({"code": em_exc.code, "message": f"东财北向失败回退 Tushare: {em_exc.message}", "source": "eastmoney"})
            tok = settings.credential(tushare.CREDENTIAL)
            res = _call_with_retry(lambda: tushare.fetch_northbound_flow({"start": start_iso, "end": end_iso}, tok))

    for g in res.gaps:
        gaps.append({"code": g.code, "message": g.message, "source": g.source})

    for row in res.records:
        td_raw = row.get("trade_date")
        if not td_raw:
            continue
        td_iso = parse_iso_date(str(td_raw), "trade_date").isoformat()
        item = dict(row)
        item["trade_date"] = td_iso
        if dataset == "northbound_flow":
            era = "net_buy" if td_iso < "2024-08-19" else "turnover"
            item["disclosure_era"] = era
            if era == "turnover":
                for k in ("sh_net_buy", "sz_net_buy", "total_net_buy", "sh_buy_amount", "sh_sell_amount", "sz_buy_amount", "sz_sell_amount"):
                    item[k] = None
        existing_by_date[td_iso] = item

    base_cols = [
        "trade_date",
        *(["disclosure_era"] if dataset == "northbound_flow" else []),
        "sh_net_buy",
        "sz_net_buy",
        "total_net_buy",
        "sh_buy_amount",
        "sh_sell_amount",
        "sz_buy_amount",
        "sz_sell_amount",
        "sh_turnover",
        "sz_turnover",
        "total_turnover",
    ]
    schema: dict[str, Any] = {"trade_date": pl.String}
    if dataset == "northbound_flow":
        schema["disclosure_era"] = pl.String
    for c in base_cols:
        if c not in schema:
            schema[c] = pl.Float64

    ordered = [{c: existing_by_date[d].get(c) for c in base_cols} for d in sorted(existing_by_date)]
    out_df = pl.DataFrame(ordered, schema=schema)
    _atomic_write_parquet(out_df, dest)

    min_d = str(out_df["trade_date"].min()) if out_df.height > 0 else None
    max_d = str(out_df["trade_date"].max()) if out_df.height > 0 else None
    summary = {
        "dataset": dataset,
        "source": res.source,
        "rows": out_df.height,
        "fetched_rows": len(res.records),
        "min_date": min_d,
        "max_date": max_d,
        "file": str(dest),
        "gaps": gaps[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, dataset, summary)
    _emit_progress(
        progress_callback,
        dataset=dataset,
        phase="done",
        day_index=1,
        total_days=1,
        current_date=max_d,
        fetched_days=1,
        skipped_days=0,
        failed_days=0,
        rows_written=out_df.height,
        flushed=True,
        t0=t0,
    )
    return summary


def backfill_northbound_flow(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """区间增量回填北向资金至 `aux/northbound_flow.parquet`（严格遵守 2024-08-19 披露分界）。"""
    return _backfill_mutual_flow(
        "northbound_flow",
        settings,
        start_date,
        end_date,
        fetcher=fetcher,
        overwrite=overwrite,
        progress_callback=progress_callback,
    )


def backfill_southbound_flow(
    settings: Settings,
    start_date: str | date,
    end_date: str | date,
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """区间增量回填港股通南向资金至 `aux/southbound_flow.parquet`（仅走东财，单位 HKD）。"""
    return _backfill_mutual_flow(
        "southbound_flow",
        settings,
        start_date,
        end_date,
        fetcher=fetcher,
        overwrite=overwrite,
        progress_callback=progress_callback,
    )


def _scan_year_trade_dates(ds_dir: Path) -> dict[int, set[str]]:
    import polars as pl

    existing: dict[int, set[str]] = {}
    for p in ds_dir.glob("year=*.parquet"):
        try:
            yr = int(p.stem.split("=", 1)[1])
        except ValueError:
            continue
        lf = pl.scan_parquet(str(p))
        if "trade_date" in lf.collect_schema().names():
            td_df = lf.select(pl.col("trade_date").cast(pl.String)).unique().collect()
            existing[yr] = {str(d) for d in td_df["trade_date"].to_list() if d}
    return existing


def _summarize_year_dir(ds_dir: Path) -> tuple[int, list[str]]:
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


def _backfill_partitioned_daily(
    settings: Settings,
    dataset: str,
    trading_days: Iterable[str],
    day_fetcher: Callable[[str], DataResult],
    *,
    schema: dict[str, Any],
    sort_cols: list[str],
    row_normalizer: Callable[[str, dict[str, Any]], dict[str, Any] | None],
    year_postprocessor: Callable[[int, Any], Any] | None = None,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
    max_workers: int = 4,
) -> dict[str, Any]:
    import polars as pl

    t0 = time_mod.monotonic()
    norm_days = sorted({parse_iso_date(d, "trading_day").isoformat() for d in trading_days})
    total_days = len(norm_days)
    flush_threshold = max(1, int(flush_every_n_days))
    root = _aux_dir(settings)
    ds_dir = root / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)
    existing_by_year = _scan_year_trade_dates(ds_dir)

    fetched_days: list[str] = []
    skipped_days: list[str] = []
    failed_days: list[str] = []
    gaps_out: list[dict[str, Any]] = []
    rows_by_year: dict[int, list[dict[str, Any]]] = {}
    written_files_set: set[str] = set()
    rows_written = 0

    pending_days: list[str] = []
    for day_iso in norm_days:
        yr = int(day_iso[:4])
        if not overwrite and day_iso in existing_by_year.get(yr, set()):
            skipped_days.append(day_iso)
        else:
            pending_days.append(day_iso)

    done_cnt = len(skipped_days)
    if skipped_days:
        _emit_progress(
            progress_callback,
            dataset=dataset,
            phase="backfill",
            day_index=done_cnt,
            total_days=total_days,
            current_date=skipped_days[-1],
            fetched_days=0,
            skipped_days=len(skipped_days),
            failed_days=0,
            rows_written=0,
            flushed=False,
            t0=t0,
        )

    def _flush_batch(touched_dates_by_year: dict[int, set[str]]) -> bool:
        nonlocal rows_written
        flushed_any = False
        for yr in sorted(set(rows_by_year) | set(touched_dates_by_year)):
            new_rows = rows_by_year.get(yr, [])
            if not new_rows:
                continue
            new_df = pl.DataFrame(new_rows, schema=schema)
            if year_postprocessor is not None:
                new_df = year_postprocessor(yr, new_df)
            part_path = ds_dir / f"year={yr}.parquet"
            replace_dates = sorted(touched_dates_by_year.get(yr, set()))
            if part_path.is_file():
                old_df = pl.read_parquet(part_path)
                kept_old = old_df.filter(~pl.col("trade_date").is_in(replace_dates)) if replace_dates else old_df
                merged_df = pl.concat([kept_old, new_df], how="diagonal_relaxed")
            else:
                merged_df = new_df
            if sort_cols:
                merged_df = merged_df.sort([c for c in sort_cols if c in merged_df.columns])
            _atomic_write_parquet(merged_df, part_path)
            written_files_set.add(str(part_path))
            rows_written += new_df.height
            existing_by_year.setdefault(yr, set()).update(replace_dates)
            flushed_any = True
        rows_by_year.clear()
        return flushed_any

    workers = max(1, int(max_workers)) if sleep_sec <= 0 else 1
    limiter = _SlidingRateLimiter(360) if (workers > 1 and sleep_sec <= 0) else None
    for offset in range(0, len(pending_days), flush_threshold):
        batch = pending_days[offset : offset + flush_threshold]
        results_by_day: dict[str, DataResult] = {}
        if workers == 1 or len(batch) <= 1:
            for i, day_iso in enumerate(batch):
                if sleep_sec > 0 and (offset + i) > 0:
                    time_mod.sleep(sleep_sec)
                results_by_day[day_iso] = _call_with_retry(lambda d=day_iso: day_fetcher(d))
        else:
            def _fetch_throttled(d_iso: str) -> DataResult:
                if limiter is not None:
                    limiter.acquire()
                return day_fetcher(d_iso)

            with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as pool:
                futs = {pool.submit(_call_with_retry, lambda d=day_iso: _fetch_throttled(d)): day_iso for day_iso in batch}
                for fut in as_completed(futs):
                    day_iso = futs[fut]
                    results_by_day[day_iso] = fut.result()

        touched_dates: dict[int, set[str]] = {}
        for day_iso in batch:
            res = results_by_day[day_iso]
            yr = int(day_iso[:4])
            for g in res.gaps:
                if g.code != "FIELD_NOT_PROVIDED":
                    gaps_out.append({"trade_date": day_iso, "code": g.code, "message": g.message, "source": g.source})
            if not res.records:
                failed_days.append(day_iso)
            else:
                fetched_days.append(day_iso)
                bucket = rows_by_year.setdefault(yr, [])
                touched_dates.setdefault(yr, set()).add(day_iso)
                for row in res.records:
                    norm = row_normalizer(day_iso, row)
                    if norm is not None:
                        bucket.append(norm)
            done_cnt += 1

        did_flush = _flush_batch(touched_dates)
        _emit_progress(
            progress_callback,
            dataset=dataset,
            phase="flush" if did_flush else "backfill",
            day_index=done_cnt,
            total_days=total_days,
            current_date=batch[-1],
            fetched_days=len(fetched_days),
            skipped_days=len(skipped_days),
            failed_days=len(failed_days),
            rows_written=rows_written,
            flushed=did_flush,
            t0=t0,
        )

    total_rows, all_dates = _summarize_year_dir(ds_dir)
    summary = {
        "dataset": dataset,
        "fetched_days": len(fetched_days),
        "skipped_days": len(skipped_days),
        "failed_days": len(failed_days),
        "rows_written": rows_written,
        "total_rows": total_rows,
        "min_date": all_dates[0] if all_dates else None,
        "max_date": all_dates[-1] if all_dates else None,
        "files": sorted(written_files_set),
        "gaps": gaps_out[:50],
        "updated_at": now_shanghai().isoformat(),
    }
    _update_aux_manifest(root, dataset, summary)
    _emit_progress(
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
        flushed=True,
        t0=t0,
    )
    return summary


def backfill_dragon_tiger(
    settings: Settings,
    trading_days: Iterable[str],
    *,
    include_seats: bool = True,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
    max_workers: int = 4,
) -> dict[str, Any]:
    """按交易日增量回填龙虎榜（含营业部席位）至 `aux/dragon_tiger/year=YYYY.parquet`。"""
    import polars as pl
    from data import eastmoney, tushare

    seat_dtype = pl.List(
        pl.Struct(
            [
                pl.Field("seat_name", pl.String),
                pl.Field("side", pl.String),
                pl.Field("rank", pl.Int64),
                pl.Field("buy_amount", pl.Float64),
                pl.Field("sell_amount", pl.Float64),
                pl.Field("net_amount", pl.Float64),
                pl.Field("buy_ratio_pct", pl.Float64),
                pl.Field("sell_ratio_pct", pl.Float64),
                pl.Field("is_institution", pl.Boolean),
            ]
        )
    )
    schema = {
        "symbol": pl.String,
        "name": pl.String,
        "trade_date": pl.String,
        "reason": pl.String,
        "close": pl.Float64,
        "pct_change": pl.Float64,
        "turnover_rate": pl.Float64,
        "amount": pl.Float64,
        "billboard_buy_amount": pl.Float64,
        "billboard_sell_amount": pl.Float64,
        "billboard_net_amount": pl.Float64,
        "billboard_amount": pl.Float64,
        "billboard_net_ratio_pct": pl.Float64,
        "billboard_amount_ratio_pct": pl.Float64,
        "float_mv": pl.Float64,
        "seat_count": pl.Int64,
        "inst_seat_count": pl.Int64,
        "inst_buy_amount": pl.Float64,
        "inst_sell_amount": pl.Float64,
        "inst_net_amount": pl.Float64,
        "seats": seat_dtype,
    }
    ts_token = settings.credential(tushare.CREDENTIAL)

    def _fetch_day(day_iso: str) -> DataResult:
        if fetcher is not None:
            return fetcher("dragon_tiger", settings, trade_date=day_iso, include_seats=include_seats)
        if ts_token:
            try:
                res = tushare.fetch_dragon_tiger({"trade_date": day_iso, "include_seats": include_seats}, ts_token)
                if res.records or day_iso < "2016-01-01":
                    return res
            except SourceError as exc:
                if day_iso < "2016-01-01" or exc.code == "RATE_LIMITED":
                    raise
        return eastmoney.fetch_dragon_tiger({"trade_date": day_iso, "include_seats": include_seats})

    def _norm(day_iso: str, row: dict[str, Any]) -> dict[str, Any] | None:
        raw_sym = row.get("symbol")
        if not raw_sym:
            return None
        try:
            sym = normalize_symbol(str(raw_sym))
        except ValueError:
            return None
        seats_raw = row.get("seats")
        seats_out: list[dict[str, Any]] | None
        if seats_raw is None:
            seats_out = None
        else:
            seats_out = []
            for s in seats_raw:
                if not isinstance(s, dict):
                    continue
                seats_out.append(
                    {
                        "seat_name": clean_text(s.get("seat_name")),
                        "side": str(s.get("side") or ""),
                        "rank": int(s["rank"]) if s.get("rank") is not None else None,
                        "buy_amount": float(s["buy_amount"]) if s.get("buy_amount") is not None else None,
                        "sell_amount": float(s["sell_amount"]) if s.get("sell_amount") is not None else None,
                        "net_amount": float(s["net_amount"]) if s.get("net_amount") is not None else None,
                        "buy_ratio_pct": float(s["buy_ratio_pct"]) if s.get("buy_ratio_pct") is not None else None,
                        "sell_ratio_pct": float(s["sell_ratio_pct"]) if s.get("sell_ratio_pct") is not None else None,
                        "is_institution": bool(s.get("is_institution", False)),
                    }
                )
        return {
            "symbol": sym,
            "name": clean_text(row.get("name")),
            "trade_date": str(row.get("trade_date") or day_iso),
            "reason": clean_text(row.get("reason")) or "",
            "close": float(row["close"]) if row.get("close") is not None else None,
            "pct_change": float(row["pct_change"]) if row.get("pct_change") is not None else None,
            "turnover_rate": float(row["turnover_rate"]) if row.get("turnover_rate") is not None else None,
            "amount": float(row["amount"]) if row.get("amount") is not None else None,
            "billboard_buy_amount": float(row["billboard_buy_amount"]) if row.get("billboard_buy_amount") is not None else None,
            "billboard_sell_amount": float(row["billboard_sell_amount"]) if row.get("billboard_sell_amount") is not None else None,
            "billboard_net_amount": float(row["billboard_net_amount"]) if row.get("billboard_net_amount") is not None else None,
            "billboard_amount": float(row["billboard_amount"]) if row.get("billboard_amount") is not None else None,
            "billboard_net_ratio_pct": float(row["billboard_net_ratio_pct"]) if row.get("billboard_net_ratio_pct") is not None else None,
            "billboard_amount_ratio_pct": float(row["billboard_amount_ratio_pct"]) if row.get("billboard_amount_ratio_pct") is not None else None,
            "float_mv": float(row["float_mv"]) if row.get("float_mv") is not None else None,
            "seat_count": int(row["seat_count"]) if row.get("seat_count") is not None else None,
            "inst_seat_count": int(row["inst_seat_count"]) if row.get("inst_seat_count") is not None else None,
            "inst_buy_amount": float(row["inst_buy_amount"]) if row.get("inst_buy_amount") is not None else None,
            "inst_sell_amount": float(row["inst_sell_amount"]) if row.get("inst_sell_amount") is not None else None,
            "inst_net_amount": float(row["inst_net_amount"]) if row.get("inst_net_amount") is not None else None,
            "seats": seats_out,
        }

    def _dedup_year(_yr: int, df: Any) -> Any:
        return df.unique(subset=["trade_date", "symbol", "reason"], keep="last")

    return _backfill_partitioned_daily(
        settings,
        "dragon_tiger",
        trading_days,
        _fetch_day,
        schema=schema,
        sort_cols=["trade_date", "symbol", "reason"],
        row_normalizer=_norm,
        year_postprocessor=_dedup_year,
        overwrite=overwrite,
        sleep_sec=sleep_sec,
        progress_callback=progress_callback,
        flush_every_n_days=flush_every_n_days,
        max_workers=max_workers,
    )


def backfill_margin_trading(
    settings: Settings,
    trading_days: Iterable[str],
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
    max_workers: int = 4,
) -> dict[str, Any]:
    """按交易日增量回填融资融券明细至 `aux/margin_trading/year=YYYY.parquet`（本地补齐占流通市值比）。"""
    import polars as pl
    from data import eastmoney, tushare

    schema = {
        "symbol": pl.String,
        "name": pl.String,
        "trade_date": pl.String,
        "financing_balance": pl.Float64,
        "financing_buy": pl.Float64,
        "financing_repay": pl.Float64,
        "financing_net_buy": pl.Float64,
        "short_balance": pl.Float64,
        "short_volume": pl.Float64,
        "short_sell_volume": pl.Float64,
        "short_repay_volume": pl.Float64,
        "margin_total_balance": pl.Float64,
        "financing_mv_ratio_pct": pl.Float64,
    }
    ts_token = settings.credential(tushare.CREDENTIAL)
    aux_root = _aux_dir(settings)

    def _fetch_day(day_iso: str) -> DataResult:
        if fetcher is not None:
            return fetcher("margin_trading", settings, trade_date=day_iso)
        if ts_token:
            try:
                return tushare.fetch_margin_trading({"trade_date": day_iso}, ts_token)
            except SourceError as exc:
                if day_iso < "2016-01-01" or exc.code == "RATE_LIMITED":
                    raise
        return eastmoney.fetch_margin_trading({"trade_date": day_iso})

    def _norm(day_iso: str, row: dict[str, Any]) -> dict[str, Any] | None:
        raw_sym = row.get("symbol")
        if not raw_sym:
            return None
        try:
            sym = normalize_symbol(str(raw_sym))
        except ValueError:
            return None
        return {
            "symbol": sym,
            "name": clean_text(row.get("name")),
            "trade_date": str(row.get("trade_date") or day_iso),
            "financing_balance": float(row["financing_balance"]) if row.get("financing_balance") is not None else None,
            "financing_buy": float(row["financing_buy"]) if row.get("financing_buy") is not None else None,
            "financing_repay": float(row["financing_repay"]) if row.get("financing_repay") is not None else None,
            "financing_net_buy": float(row["financing_net_buy"]) if row.get("financing_net_buy") is not None else None,
            "short_balance": float(row["short_balance"]) if row.get("short_balance") is not None else None,
            "short_volume": float(row["short_volume"]) if row.get("short_volume") is not None else None,
            "short_sell_volume": float(row["short_sell_volume"]) if row.get("short_sell_volume") is not None else None,
            "short_repay_volume": float(row["short_repay_volume"]) if row.get("short_repay_volume") is not None else None,
            "margin_total_balance": float(row["margin_total_balance"]) if row.get("margin_total_balance") is not None else None,
            "financing_mv_ratio_pct": float(row["financing_mv_ratio_pct"]) if row.get("financing_mv_ratio_pct") is not None else None,
        }

    slf_map_df: Any | None = None
    slf_p = aux_root / "stock_list_full.parquet"
    if slf_p.is_file():
        slf_map_df = pl.read_parquet(slf_p).select(["symbol", pl.col("name").alias("_slf_name")])

    def _enrich_year(yr: int, df: Any) -> Any:
        work = df.unique(subset=["trade_date", "symbol"], keep="last")
        dm_p = aux_root / "daily_metrics" / f"year={yr}.parquet"
        if dm_p.is_file():
            dm_sub = (
                pl.scan_parquet(str(dm_p))
                .select(["symbol", "trade_date", pl.col("float_mv").cast(pl.Float64).alias("_fmv")])
                .unique(subset=["symbol", "trade_date"], keep="last")
                .collect()
            )
            work = (
                work.join(dm_sub, on=["symbol", "trade_date"], how="left")
                .with_columns(
                    pl.when(
                        pl.col("financing_mv_ratio_pct").is_null()
                        & pl.col("financing_balance").is_not_null()
                        & pl.col("_fmv").is_not_null()
                        & (pl.col("_fmv") > 0)
                    )
                    .then((pl.col("financing_balance") / pl.col("_fmv") * 100.0).round(4))
                    .otherwise(pl.col("financing_mv_ratio_pct"))
                    .alias("financing_mv_ratio_pct")
                )
                .drop("_fmv")
            )
        if slf_map_df is not None:
            work = (
                work.join(slf_map_df, on="symbol", how="left")
                .with_columns(pl.coalesce([pl.col("name"), pl.col("_slf_name")]).alias("name"))
                .drop("_slf_name")
            )
        return work

    return _backfill_partitioned_daily(
        settings,
        "margin_trading",
        trading_days,
        _fetch_day,
        schema=schema,
        sort_cols=["trade_date", "symbol"],
        row_normalizer=_norm,
        year_postprocessor=_enrich_year,
        overwrite=overwrite,
        sleep_sec=sleep_sec,
        progress_callback=progress_callback,
        flush_every_n_days=flush_every_n_days,
        max_workers=max_workers,
    )


def backfill_block_trades(
    settings: Settings,
    trading_days: Iterable[str],
    *,
    fetcher: Callable[..., DataResult] | None = None,
    overwrite: bool = False,
    sleep_sec: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    flush_every_n_days: int = 25,
    max_workers: int = 4,
) -> dict[str, Any]:
    """按交易日增量回填大宗交易明细至 `aux/block_trades/year=YYYY.parquet`（保留同股同日多笔成交）。"""
    import polars as pl
    from data import eastmoney, tushare

    schema = {
        "symbol": pl.String,
        "name": pl.String,
        "trade_date": pl.String,
        "deal_price": pl.Float64,
        "close": pl.Float64,
        "premium_pct": pl.Float64,
        "volume": pl.Float64,
        "amount": pl.Float64,
        "buyer_seat": pl.String,
        "seller_seat": pl.String,
    }
    ts_token = settings.credential(tushare.CREDENTIAL)

    def _fetch_day(day_iso: str) -> DataResult:
        if fetcher is not None:
            return fetcher("block_trades", settings, trade_date=day_iso)
        if day_iso >= "2016-06-01":
            try:
                res = eastmoney.fetch_block_trades({"trade_date": day_iso})
                if res.records or not ts_token:
                    return res
            except SourceError:
                if not ts_token:
                    raise
        if ts_token:
            return tushare.fetch_block_trades({"trade_date": day_iso}, ts_token)
        return eastmoney.fetch_block_trades({"trade_date": day_iso})

    def _norm(day_iso: str, row: dict[str, Any]) -> dict[str, Any] | None:
        raw_sym = row.get("symbol")
        if not raw_sym:
            return None
        try:
            sym = normalize_symbol(str(raw_sym))
        except ValueError:
            return None
        return {
            "symbol": sym,
            "name": clean_text(row.get("name")),
            "trade_date": str(row.get("trade_date") or day_iso),
            "deal_price": float(row["deal_price"]) if row.get("deal_price") is not None else None,
            "close": float(row["close"]) if row.get("close") is not None else None,
            "premium_pct": float(row["premium_pct"]) if row.get("premium_pct") is not None else None,
            "volume": float(row["volume"]) if row.get("volume") is not None else None,
            "amount": float(row["amount"]) if row.get("amount") is not None else None,
            "buyer_seat": clean_text(row.get("buyer_seat")),
            "seller_seat": clean_text(row.get("seller_seat")),
        }

    return _backfill_partitioned_daily(
        settings,
        "block_trades",
        trading_days,
        _fetch_day,
        schema=schema,
        sort_cols=["trade_date", "symbol", "amount"],
        row_normalizer=_norm,
        overwrite=overwrite,
        sleep_sec=sleep_sec,
        progress_callback=progress_callback,
        flush_every_n_days=flush_every_n_days,
        max_workers=max_workers,
    )
