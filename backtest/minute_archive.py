"""历史分钟 K 线按月流式拉取、体检校验与 Google Drive 直传归档流水线（模块顶层零 polars 导入）。

设计原则：
- 严禁长期占用本地硬盘：单月拉取 -> 标准化字段 Parquet -> 体检门禁 -> gdrive 上传并核验远端字节大小 -> 立即清理本地临时文件；
- 按本地 `daily_k` 实际活跃 `(symbol, trade_date)` 批量分片查询 Tushare `stk_mins`（单位原值即为股与元），零无效停牌请求；
- 支持月内日分片断点续传、滑动窗口限频器与日配额耗尽优雅暂停。
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time as time_mod
from typing import Any, Callable, Iterable, Sequence

from backtest.archive import (
    _default_gdrive_runner,
    _ensure_gdrive_folder,
    _extract_gdrive_id_from_output,
    _list_gdrive_folder,
)
from backtest.data_feed import _atomic_write_parquet, _atomic_write_text, _history_root
from core.config import Settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from data.fields import parse_iso_date, parse_number, parse_price
from data.http import SourceError, fetch as http_fetch

SUPPORTED_MINUTE_FREQS: dict[str, tuple[str, int]] = {
    "5m": ("5min", 140),  # 140 * 49 = 6,860 < 8,000 单次上限
    "1m": ("1min", 30),   # 30 * 241 = 7,230 < 8,000 单次上限
}

_TZ_OFFSET_MS = 8 * 3_600_000
_DAILY_QUOTA_MARKERS = ("每天", "每日")
_RETRYABLE_CODES = frozenset({"RATE_LIMITED", "TIMEOUT", "SOURCE_UNAVAILABLE"})


class MinuteDailyQuotaError(RuntimeError):
    """上游分钟线单日配额已达上限时抛出，保留已完成的断点状态以便次日续传。"""

    def __init__(self, message: str, *, summary: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.summary = summary or {}


class _SlidingRateLimiter:
    """线程安全的滑动 60 秒请求频率限制器。"""

    def __init__(self, max_per_minute: int) -> None:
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


def _resolve_daily_k_dir(settings: Settings, fallback_dir: Path | None = None) -> Path | None:
    candidates = [
        _history_root(settings) / "daily_k",
        settings.path("data") / "cloud_archive" / "daily_k",
    ]
    if fallback_dir is not None:
        candidates.append(fallback_dir)
    for c in candidates:
        if c.is_dir() and any(c.glob("year=*.parquet")):
            return c
    return None


def _scan_daily_k_date_col(lf: Any, schema_names: set[str]) -> Any:
    import polars as pl

    if "trade_date" in schema_names:
        return lf.select(pl.col("trade_date").cast(pl.String).alias("td"))
    return lf.select(
        (((pl.col("date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.strftime("%Y-%m-%d")).alias("td")
    )


def list_available_minute_months(
    settings: Settings,
    *,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    daily_k_dir: Path | None = None,
) -> list[str]:
    """扫描本地或云端日线 `daily_k` 返回落在 `[start_date, end_date]` 区间内的所有 `YYYY-MM` 月份升序列表。"""
    import polars as pl

    dk_dir = daily_k_dir if (daily_k_dir is not None and daily_k_dir.is_dir()) else _resolve_daily_k_dir(settings)
    if dk_dir is None:
        raise FileNotFoundError(f"本地历史日线目录不存在: {_history_root(settings) / 'daily_k'}")
    parts = sorted(dk_dir.glob("year=*.parquet"))
    if not parts:
        raise FileNotFoundError(f"本地历史日线目录无 year=*.parquet 文件: {dk_dir}")

    s_iso = parse_iso_date(start_date, "start_date").isoformat() if start_date is not None else None
    e_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None
    if s_iso and e_iso and s_iso > e_iso:
        raise ValueError(f"start_date ({s_iso}) 不能晚于 end_date ({e_iso})")

    months: set[str] = set()
    for p in parts:
        try:
            yr = int(p.stem.split("=", 1)[1])
            if s_iso and yr < int(s_iso[:4]):
                continue
            if e_iso and yr > int(e_iso[:4]):
                continue
        except ValueError:
            pass
        raw_lf = pl.scan_parquet(str(p))
        lf = _scan_daily_k_date_col(raw_lf, set(raw_lf.collect_schema().names()))
        if s_iso:
            lf = lf.filter(pl.col("td") >= s_iso)
        if e_iso:
            lf = lf.filter(pl.col("td") <= e_iso)
        ym_df = lf.select(pl.col("td").str.slice(0, 7).alias("ym")).unique().collect()
        months.update(str(m) for m in ym_df["ym"].to_list() if m)
    return sorted(months)


def _month_target_days(
    settings: Settings,
    ym: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    daily_k_dir: Path | None = None,
) -> list[str]:
    """仅读取单月 `daily_k` 存在活跃成交的交易日升序列表（用于快速判断月表是否覆盖最新日）。"""
    import polars as pl

    yr = int(ym[:4])
    dk_dir = daily_k_dir if (daily_k_dir is not None and daily_k_dir.is_dir()) else _resolve_daily_k_dir(settings)
    if dk_dir is None:
        return []
    part = dk_dir / f"year={yr}.parquet"
    if not part.is_file():
        return []

    raw_lf = pl.scan_parquet(str(part))
    cols = set(raw_lf.collect_schema().names())
    if "trade_date" in cols:
        lf = raw_lf.select(pl.col("trade_date").cast(pl.String).alias("td"))
    else:
        lf = raw_lf.select(
            (((pl.col("date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.strftime("%Y-%m-%d")).alias("td")
        )
    lf = lf.filter(pl.col("td").str.slice(0, 7) == ym)
    if start_date:
        lf = lf.filter(pl.col("td") >= start_date)
    if end_date:
        lf = lf.filter(pl.col("td") <= end_date)
    td_df = lf.unique().sort("td").collect()
    return [str(d) for d in td_df["td"].to_list() if d]


def _month_active_day_symbols(
    settings: Settings,
    ym: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    daily_k_dir: Path | None = None,
) -> tuple[dict[str, list[str]], dict[tuple[str, str], tuple[float, float]]]:
    """读取单月 `daily_k` 活跃 `(symbol, trade_date)` 清单及日成交量/额基准（兼容本地原始与云端统一格式）。"""
    import polars as pl

    yr = int(ym[:4])
    dk_dir = daily_k_dir if (daily_k_dir is not None and daily_k_dir.is_dir()) else _resolve_daily_k_dir(settings)
    if dk_dir is None:
        return {}, {}
    part = dk_dir / f"year={yr}.parquet"
    if not part.is_file():
        return {}, {}

    raw_lf = pl.scan_parquet(str(part))
    cols = set(raw_lf.collect_schema().names())
    sym_col = "symbol" if "symbol" in cols else "thscode"
    amt_col = "amount" if "amount" in cols else "turnover"
    if "trade_date" in cols:
        lf = raw_lf.with_columns(pl.col("trade_date").cast(pl.String).alias("td"))
    else:
        lf = raw_lf.with_columns(
            (((pl.col("date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.strftime("%Y-%m-%d")).alias("td")
        )
    lf = lf.filter(pl.col("td").str.slice(0, 7) == ym)
    if start_date:
        lf = lf.filter(pl.col("td") >= start_date)
    if end_date:
        lf = lf.filter(pl.col("td") <= end_date)
    df = lf.select([pl.col(sym_col).alias("_sym"), pl.col("td"), pl.col("volume"), pl.col(amt_col).alias("_amt")]).collect()

    day_syms: dict[str, set[str]] = {}
    daily_totals: dict[tuple[str, str], tuple[float, float]] = {}
    for sym_raw, td_raw, vol_raw, amt_raw in df.iter_rows():
        if not sym_raw or not td_raw:
            continue
        try:
            sym = normalize_symbol(str(sym_raw))
        except ValueError:
            continue
        td_s = str(td_raw)
        day_syms.setdefault(td_s, set()).add(sym)
        v_f = float(vol_raw) if vol_raw is not None else 0.0
        a_f = float(amt_raw) if amt_raw is not None else 0.0
        daily_totals[(sym, td_s)] = (v_f, a_f)
    return {d: sorted(syms) for d, syms in sorted(day_syms.items())}, daily_totals


def _fetch_tushare_minute_batch(
    symbols: Sequence[str],
    day_iso: str,
    ts_freq: str,
    token: str,
    limiter: _SlidingRateLimiter,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
) -> list[dict[str, Any]]:
    from data.tushare import _call_tushare_once

    codes_str = ",".join(symbols)
    start_dt = f"{day_iso} 09:00:00"
    end_dt = f"{day_iso} 15:05:00"
    all_rows: list[dict[str, Any]] = []
    offset = 0
    page_limit = 8000

    for _ in range(20):
        def _do_call(off: int = offset) -> tuple[list[dict[str, Any]], bool | None, datetime]:
            limiter.acquire()
            return _call_tushare_once(
                "stk_mins",
                {
                    "ts_code": codes_str,
                    "freq": ts_freq,
                    "start_date": start_dt,
                    "end_date": end_dt,
                    "limit": page_limit,
                    "offset": off,
                },
                "ts_code,trade_time,open,high,low,close,vol,amount",
                token,
                http,
            )

        rows, has_more, _ = _retry_minute_call(_do_call)
        all_rows.extend(rows)
        if not rows or has_more is False or (has_more is None and len(rows) < page_limit):
            break
        offset += len(rows)
    return all_rows


def _retry_minute_call(
    fn: Callable[[], Any],
    *,
    max_retries: int = 8,
    sleep_fn: Callable[[float], None] = time_mod.sleep,
) -> Any:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except SourceError as exc:
            if exc.code == "RATE_LIMITED" and any(m in exc.message for m in _DAILY_QUOTA_MARKERS):
                raise MinuteDailyQuotaError(f"Tushare 分钟线日配额耗尽: {exc.message}") from exc
            if exc.code not in _RETRYABLE_CODES or attempt >= max_retries:
                raise
            base_delay = 6.0 * (2**attempt) if exc.code == "RATE_LIMITED" else 2.0 * (2**attempt)
            delay = min(75.0, max(float(exc.retry_after or 0.0), base_delay))
            sleep_fn(delay)
    raise AssertionError("unreachable")


def _append_normalized_minute_cols(
    cols: tuple[list[Any], ...],
    rows: Iterable[dict[str, Any]],
) -> None:
    c_sym, c_tt, c_o, c_h, c_l, c_c, c_v, c_a = cols
    for row in rows:
        raw_sym = row.get("symbol") or row.get("ts_code")
        raw_tt = row.get("trade_time")
        if not raw_sym or not raw_tt:
            continue
        try:
            sym = normalize_symbol(str(raw_sym))
        except ValueError:
            continue
        tt = str(raw_tt).strip()
        if len(tt) < 16:
            continue
        raw_vol = row.get("volume") if "volume" in row else row.get("vol")
        vol_v = parse_number(raw_vol)
        amt_v = parse_number(row.get("amount"))
        o_p = parse_price(row.get("open"))
        h_p = parse_price(row.get("high"))
        l_p = parse_price(row.get("low"))
        c_p = parse_price(row.get("close"))
        # 过滤全空价且零成交量额的盘中停牌/北交占位行，保留真实异常行交由体检拦截
        if (
            o_p is None
            and h_p is None
            and l_p is None
            and c_p is None
            and (vol_v is None or vol_v <= 0)
            and (amt_v is None or amt_v <= 0)
        ):
            continue
        if (
            o_p is not None
            and h_p is not None
            and l_p is not None
            and c_p is not None
            and o_p > 0
            and h_p > 0
            and l_p > 0
            and c_p > 0
        ):
            h_p = max(o_p, h_p, l_p, c_p)
            l_p = min(o_p, h_p, l_p, c_p)
        c_sym.append(sym)
        c_tt.append(tt)
        c_o.append(o_p)
        c_h.append(h_p)
        c_l.append(l_p)
        c_c.append(c_p)
        c_v.append(vol_v if vol_v is not None else 0.0)
        c_a.append(amt_v if amt_v is not None else 0.0)


def _normalize_minute_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    cols: tuple[list[Any], ...] = ([], [], [], [], [], [], [], [])
    _append_normalized_minute_cols(cols, rows)
    keys = ("symbol", "trade_time", "open", "high", "low", "close", "volume", "amount")
    return [dict(zip(keys, vals)) for vals in zip(*cols)]


def audit_minute_month_parquet(
    parquet_path: Path,
    *,
    daily_totals: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """对单月标准分钟线 Parquet 执行主键、OHLC 合法性、量额非负与日线总量一致性体检。"""
    import polars as pl

    lf = pl.scan_parquet(str(parquet_path))
    stats = lf.select(
        [
            pl.len().alias("rows"),
            pl.col("symbol").n_unique().alias("symbols"),
            pl.col("trade_time").min().alias("min_time"),
            pl.col("trade_time").max().alias("max_time"),
            (
                pl.col("symbol").is_null()
                | pl.col("trade_time").is_null()
                | (
                    pl.col("open").is_null()
                    & pl.col("high").is_null()
                    & pl.col("low").is_null()
                    & pl.col("close").is_null()
                )
                | (pl.col("open") <= 0).fill_null(False)
                | (pl.col("high") <= 0).fill_null(False)
                | (pl.col("low") <= 0).fill_null(False)
                | (pl.col("close") <= 0).fill_null(False)
            )
            .sum()
            .alias("bad_price_rows"),
            (
                pl.col("open").is_null()
                | pl.col("high").is_null()
                | pl.col("low").is_null()
                | pl.col("close").is_null()
            )
            .sum()
            .alias("partial_null_price_rows"),
            (
                (pl.col("high") < pl.max_horizontal(["open", "close", "low"]))
                | (pl.col("low") > pl.min_horizontal(["open", "close", "high"]))
            )
            .sum()
            .alias("bad_ohlc_rows"),
            (
                pl.col("volume").is_null()
                | pl.col("amount").is_null()
                | (pl.col("volume") < 0)
                | (pl.col("amount") < 0)
            )
            .sum()
            .alias("bad_vol_amt_rows"),
        ]
    ).collect().to_dicts()[0]

    dup_cnt = int(
        lf.group_by(["symbol", "trade_time"])
        .len()
        .filter(pl.col("len") > 1)
        .select(pl.len())
        .collect()
        .item()
    )

    daily_mismatch_samples: list[dict[str, Any]] = []
    checked_pairs = 0
    if daily_totals:
        day_agg = (
            lf.with_columns(pl.col("trade_time").str.slice(0, 10).alias("_td"))
            .group_by(["symbol", "_td"])
            .agg(
                pl.col("volume").sum().alias("min_vol"),
                pl.col("amount").sum().alias("min_amt"),
            )
            .collect()
        )
        for sym_v, td_v, m_vol, m_amt in day_agg.iter_rows():
            ref = daily_totals.get((str(sym_v), str(td_v)))
            if ref is None:
                continue
            checked_pairs += 1
            d_vol, d_amt = ref
            if d_vol > 1000 and abs(float(m_vol) - d_vol) / d_vol > 0.05:
                if len(daily_mismatch_samples) < 10:
                    daily_mismatch_samples.append(
                        {"symbol": sym_v, "trade_date": td_v, "min_vol": m_vol, "daily_vol": d_vol}
                    )

    partial_null = int(stats["partial_null_price_rows"])
    total_rows = int(stats["rows"])
    stop_issues = (
        dup_cnt
        + int(stats["bad_price_rows"])
        + int(stats["bad_ohlc_rows"])
        + int(stats["bad_vol_amt_rows"])
        + (partial_null if total_rows > 0 and partial_null / total_rows > 0.001 else 0)
    )
    return {
        "ok": stop_issues == 0 and total_rows > 0,
        "rows": total_rows,
        "symbols": int(stats["symbols"]),
        "min_time": str(stats["min_time"]) if stats.get("min_time") else None,
        "max_time": str(stats["max_time"]) if stats.get("max_time") else None,
        "dup_keys": dup_cnt,
        "bad_price_rows": int(stats["bad_price_rows"]),
        "partial_null_price_rows": partial_null,
        "bad_ohlc_rows": int(stats["bad_ohlc_rows"]),
        "bad_vol_amt_rows": int(stats["bad_vol_amt_rows"]),
        "checked_daily_pairs": checked_pairs,
        "daily_vol_diff_gt5pct_samples": daily_mismatch_samples,
    }


def _upload_and_verify_gdrive_file(
    local_path: Path,
    parent_id: str,
    listing: dict[str, dict[str, Any]],
    runner: Callable[[list[str]], tuple[int, str, str]],
) -> tuple[str, str]:
    """上传或更新单文件至 Google Drive，并用 `readonly info` 校验远端文件名与精确字节大小。"""
    filename = local_path.name
    expected_bytes = int(local_path.stat().st_size)
    remote_entry = listing.get(filename)

    if remote_entry is not None and remote_entry.get("mimeType") != "application/vnd.google-apps.folder":
        fid = str(remote_entry["id"])
        rc, out, err = runner(["mutate", "update", fid, str(local_path), "--json"])
        if rc != 0:
            raise RuntimeError(f"gdrive mutate update {filename} 失败 (rc={rc}): {err.strip() or out.strip()}")
        _extract_gdrive_id_from_output(out, f"update {filename}")
        action = "updated"
    else:
        rc, out, err = runner(["mutate", "upload", str(local_path), "--parent", parent_id, "--json"])
        if rc != 0:
            raise RuntimeError(f"gdrive mutate upload {filename} 失败 (rc={rc}): {err.strip() or out.strip()}")
        fid = _extract_gdrive_id_from_output(out, f"upload {filename}")
        listing[filename] = {"id": fid, "name": filename}
        action = "uploaded"

    rc_i, out_i, err_i = runner(["readonly", "info", fid, "--json"])
    if rc_i != 0:
        raise RuntimeError(f"gdrive readonly info {fid} 校验失败 (rc={rc_i}): {err_i.strip() or out_i.strip()}")
    info_obj = json.loads(out_i)
    remote_size = int(info_obj.get("size") or -1)
    if remote_size != expected_bytes:
        raise RuntimeError(
            f"Google Drive 文件 {filename} 校验失败：本地 {expected_bytes} 字节 != 远端 {remote_size} 字节"
        )
    return fid, action


_MIN_ARCHIVE_UNSET = object()


def archive_minute_bars_to_gdrive(
    settings: Settings,
    *,
    freqs: Sequence[str] = ("5m", "1m"),
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    months: Sequence[str] | None = None,
    reverse: bool = True,
    max_workers: int = 6,
    requests_per_minute: int = 360,
    upload: bool = True,
    cleanup_local: bool = True,
    sync_local_history: bool | None = None,
    overwrite: bool = False,
    folder_name: str | None = None,
    parent_folder_name: Any = _MIN_ARCHIVE_UNSET,
    minute_fetcher: Callable[[Sequence[str], str, str], list[dict[str, Any]]] | None = None,
    gdrive_runner: Callable[[list[str]], tuple[int, str, str]] | None = None,
    http: Callable[..., tuple[bytes, datetime]] = http_fetch,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """按月流式拉取分钟线 -> 标准化 Parquet -> 体检校验 -> gdrive 上传校验 -> 清理本地临时文件。"""
    import polars as pl
    from core.config import _UNSET as _CFG_UNSET, resolve_cloud_archive_folders
    from data.tushare import CREDENTIAL, _require_credential

    eff_folder, eff_parent = resolve_cloud_archive_folders(
        settings,
        folder_name=folder_name,
        parent_folder_name=_CFG_UNSET if parent_folder_name is _MIN_ARCHIVE_UNSET else parent_folder_name,
    )
    folder_name = eff_folder
    parent_folder_name = eff_parent

    t0 = time_mod.monotonic()
    norm_freqs = [str(f).strip().lower() for f in freqs]
    for f in norm_freqs:
        if f not in SUPPORTED_MINUTE_FREQS:
            raise ValueError(f"不支持的分钟线周期: {f!r}（可选: {tuple(SUPPORTED_MINUTE_FREQS)}）")

    s_iso = parse_iso_date(start_date, "start_date").isoformat() if start_date is not None else None
    e_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None

    ts_token = _require_credential(settings.credential(CREDENTIAL)) if minute_fetcher is None else ""
    limiter = _SlidingRateLimiter(requests_per_minute)

    tmp_root = settings.path("data") / "_tmp_minute_archive"
    local_minute_root = _history_root(settings) / "minute_bars"
    eff_sync_local = local_minute_root.is_dir() if sync_local_history is None else bool(sync_local_history)
    remote_dk_cache = tmp_root / "_remote_daily_k"
    state_path = settings.path("data") / ".gdrive_minute_sync_state.json"
    sync_state = _load_json_dict(state_path)
    synced_files: dict[str, dict[str, Any]] = (
        dict(sync_state.get("files")) if isinstance(sync_state.get("files"), dict) else {}
    )
    saved_folders: dict[str, str] = (
        dict(sync_state.get("folders")) if isinstance(sync_state.get("folders"), dict) else {}
    )

    run_fn = gdrive_runner or _default_gdrive_runner
    dir_cache: dict[tuple[str | None, str], str] = {}
    folder_listing_cache: dict[str | None, dict[str, dict[str, Any]]] = {}

    minute_root_id: str | None = None
    quant_root_id: str | None = None
    if upload:
        # 优先复用既有主归档的 quant_data 根目录 ID
        main_sync = _load_json_dict(settings.path("data") / ".gdrive_sync_state.json")
        quant_root_id = (
            sync_state.get("quant_root_id")
            or (
                main_sync.get("root_folder_id")
                if main_sync.get("folder_name") == folder_name
                and main_sync.get("parent_folder_name") == parent_folder_name
                else None
            )
        )
        if not quant_root_id:
            base_parent_id = saved_folders.get("__parent__")
            if base_parent_id is None and parent_folder_name:
                base_parent_id = _ensure_gdrive_folder(parent_folder_name, None, run_fn, dir_cache, folder_listing_cache)
            if base_parent_id is not None:
                saved_folders["__parent__"] = base_parent_id
            quant_root_id = _ensure_gdrive_folder(folder_name, base_parent_id, run_fn, dir_cache, folder_listing_cache)
        quant_root_id = str(quant_root_id)
        sync_state["quant_root_id"] = quant_root_id
        minute_root_id = saved_folders.get("minute_bars")
        if not minute_root_id:
            minute_root_id = _ensure_gdrive_folder("minute_bars", quant_root_id, run_fn, dir_cache, folder_listing_cache)
            saved_folders["minute_bars"] = minute_root_id

        # 启动时仅在本地无断点状态时拉取云端 minute_manifest.json，确保新云端容器可自动跳过已归档月份
        if not synced_files:
            min_listing = _list_gdrive_folder(minute_root_id, run_fn)
            folder_listing_cache[minute_root_id] = min_listing
            remote_mf = min_listing.get("minute_manifest.json")
            if remote_mf and remote_mf.get("id"):
                tmp_mf = tmp_root / "_remote_manifest.json"
                tmp_mf.parent.mkdir(parents=True, exist_ok=True)
                rc_m, _, _ = run_fn(["readonly", "download", str(remote_mf["id"]), "--out", str(tmp_mf)])
                if rc_m == 0 and tmp_mf.is_file():
                    rm_data = _load_json_dict(tmp_mf)
                    for rk, rv in (rm_data.get("files") or {}).items():
                        if isinstance(rv, dict):
                            synced_files[str(rk)] = dict(rv)
                    try:
                        tmp_mf.unlink()
                    except OSError:
                        pass

    eff_daily_k_dir = _resolve_daily_k_dir(settings, fallback_dir=remote_dk_cache)
    if eff_daily_k_dir is None and upload and quant_root_id is not None:
        # 远端容器无本地 daily_k 时，自动从 Drive quant_data/daily_k/ 按需拉取日线目录至临时缓存
        q_listing = _list_gdrive_folder(quant_root_id, run_fn)
        folder_listing_cache[quant_root_id] = q_listing
        dk_fld = q_listing.get("daily_k")
        if dk_fld and dk_fld.get("id"):
            remote_dk_cache.mkdir(parents=True, exist_ok=True)
            dk_listing = _list_gdrive_folder(str(dk_fld["id"]), run_fn)
            for fname, entry in sorted(dk_listing.items()):
                if not (fname.startswith("year=") and fname.endswith(".parquet")):
                    continue
                if s_iso and int(fname[5:9]) < int(s_iso[:4]):
                    continue
                if e_iso and int(fname[5:9]) > int(e_iso[:4]):
                    continue
                dest_dk = remote_dk_cache / fname
                if not dest_dk.is_file():
                    rc_d, out_d, err_d = run_fn(["readonly", "download", str(entry["id"]), "--out", str(dest_dk)])
                    if rc_d != 0:
                        raise RuntimeError(f"下载云端 {fname} 失败: {err_d or out_d}")
            eff_daily_k_dir = _resolve_daily_k_dir(settings, fallback_dir=remote_dk_cache)

    target_months = (
        sorted(set(str(m) for m in months))
        if months is not None
        else list_available_minute_months(settings, start_date=s_iso, end_date=e_iso, daily_k_dir=eff_daily_k_dir)
    )
    if reverse:
        target_months = list(reversed(target_months))

    def _resolve_minute_folder(parts: tuple[str, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
        assert minute_root_id is not None
        cur_id = minute_root_id
        prefix: list[str] = ["minute_bars"]
        for seg in parts:
            prefix.append(seg)
            p_key = "/".join(prefix)
            if p_key in saved_folders:
                cur_id = saved_folders[p_key]
            else:
                cur_id = _ensure_gdrive_folder(seg, cur_id, run_fn, dir_cache, folder_listing_cache)
                saved_folders[p_key] = cur_id
        listing = folder_listing_cache.get(cur_id)
        if listing is None:
            listing = _list_gdrive_folder(cur_id, run_fn)
            folder_listing_cache[cur_id] = listing
        return cur_id, listing

    def _flush_state() -> None:
        _atomic_write_text(
            state_path,
            json.dumps(
                {
                    "quant_root_id": sync_state.get("quant_root_id"),
                    "folders": saved_folders,
                    "updated_at": now_shanghai().isoformat(),
                    "files": synced_files,
                },
                ensure_ascii=False,
                indent=2,
            ),
        )

    def _sync_remote_manifest() -> None:
        if not (upload and synced_files):
            return
        manifest_local = tmp_root / "minute_manifest.json"
        manifest_payload = {
            "schema_version": 1,
            "generated_at": now_shanghai().isoformat(),
            "total_files": len(synced_files),
            "total_bytes": sum(int(v.get("bytes") or 0) for v in synced_files.values()),
            "total_rows": sum(int(v.get("rows") or 0) for v in synced_files.values()),
            "files": {k: synced_files[k] for k in sorted(synced_files)},
        }
        _atomic_write_text(manifest_local, json.dumps(manifest_payload, ensure_ascii=False, indent=2))
        assert minute_root_id is not None
        root_listing = folder_listing_cache.get(minute_root_id)
        if root_listing is None:
            root_listing = _list_gdrive_folder(minute_root_id, run_fn)
            folder_listing_cache[minute_root_id] = root_listing
        _upload_and_verify_gdrive_file(manifest_local, minute_root_id, root_listing, run_fn)
        if cleanup_local and manifest_local.is_file():
            manifest_local.unlink()

    minute_schema = {
        "symbol": pl.String,
        "trade_time": pl.String,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Float64,
        "amount": pl.Float64,
    }

    completed_months: list[str] = []
    skipped_months: list[str] = []
    failed_months: list[dict[str, Any]] = []
    total_uploaded_bytes = 0
    total_rows = 0
    quota_exhausted_msg: str | None = None

    total_steps = len(norm_freqs) * len(target_months)
    step_idx = 0

    try:
        for freq in norm_freqs:
            ts_freq, batch_size = SUPPORTED_MINUTE_FREQS[freq]
            for ym in target_months:
                step_idx += 1
                yr_str = ym[:4]
                rel_posix = f"minute_bars/{freq}/year={yr_str}/month={ym}.parquet"
                target_days = _month_target_days(
                    settings,
                    ym,
                    start_date=s_iso,
                    end_date=e_iso,
                    daily_k_dir=eff_daily_k_dir,
                )
                if not target_days:
                    continue

                local_month_path = local_minute_root / freq / f"year={yr_str}" / f"month={ym}.parquet"
                prev_rec = synced_files.get(rel_posix) if isinstance(synced_files.get(rel_posix), dict) else None
                can_skip = False
                if not overwrite and prev_rec is not None and prev_rec.get("audit_ok"):
                    if not upload or prev_rec.get("file_id"):
                        covered_raw = prev_rec.get("covered_days")
                        if isinstance(covered_raw, list) and covered_raw:
                            can_skip = set(target_days).issubset({str(d) for d in covered_raw})
                        else:
                            prev_min_day = str(prev_rec.get("min_time") or "")[:10]
                            prev_max_day = str(prev_rec.get("max_time") or "")[:10]
                            if prev_min_day and prev_max_day:
                                can_skip = (prev_min_day <= target_days[0]) and (target_days[-1] <= prev_max_day)
                            else:
                                # 兼容不含日期边界的旧版 manifest 记录
                                can_skip = True
                if can_skip and eff_sync_local:
                    # 启用本地分钟线双端同步时，确保本地对应月表也已存在且覆盖最新目标交易日
                    if not local_month_path.is_file():
                        can_skip = False
                    else:
                        try:
                            loc_days_df = (
                                pl.scan_parquet(str(local_month_path))
                                .select(pl.col("trade_time").cast(pl.String).str.slice(0, 10).alias("_td"))
                                .unique()
                                .collect()
                            )
                            loc_days = {str(d) for d in loc_days_df["_td"].to_list() if d}
                            if not set(target_days).issubset(loc_days):
                                can_skip = False
                        except Exception:
                            can_skip = False
                if can_skip:
                    skipped_months.append(rel_posix)
                    if progress_callback is not None:
                        progress_callback(
                            {
                                "phase": "skip",
                                "freq": freq,
                                "month": ym,
                                "completed": step_idx,
                                "total": total_steps,
                                "elapsed_sec": round(time_mod.monotonic() - t0, 2),
                            }
                        )
                    continue

                day_syms, daily_totals = _month_active_day_symbols(
                    settings, ym, start_date=s_iso, end_date=e_iso, daily_k_dir=eff_daily_k_dir
                )
                if not day_syms:
                    continue

                month_shard_dir = tmp_root / freq / ym
                month_shard_dir.mkdir(parents=True, exist_ok=True)
                month_parquet = tmp_root / freq / f"year={yr_str}" / f"month={ym}.parquet"

                seed_parquet: Path | None = None
                seed_is_temp = False
                seed_dates: set[str] = set()
                if not overwrite:
                    seed_candidate = month_shard_dir / "_seed_existing.parquet"
                    if eff_sync_local and local_month_path.is_file():
                        # 零拷贝只读复用本地月表；异常兜底分支绝不删除 local_month_path
                        seed_parquet = local_month_path
                        seed_is_temp = False
                    elif month_parquet.is_file():
                        shutil.copy2(month_parquet, seed_candidate)
                        seed_parquet = seed_candidate
                        seed_is_temp = True
                    elif upload:
                        seed_fid: str | None = (
                            str(prev_rec["file_id"]) if (prev_rec is not None and prev_rec.get("file_id")) else None
                        )
                        if seed_fid is None:
                            _rp_id, _r_listing = _resolve_minute_folder((freq, f"year={yr_str}"))
                            _r_entry = _r_listing.get(f"month={ym}.parquet")
                            if isinstance(_r_entry, dict) and _r_entry.get("id"):
                                seed_fid = str(_r_entry["id"])
                        if seed_fid:
                            rc_dl, _, _ = run_fn(
                                ["readonly", "download", seed_fid, "--out", str(seed_candidate)]
                            )
                            if rc_dl == 0 and seed_candidate.is_file():
                                seed_parquet = seed_candidate
                                seed_is_temp = True
                            elif seed_candidate.is_file():
                                try:
                                    seed_candidate.unlink()
                                except OSError:
                                    pass
                    if seed_parquet is not None and seed_parquet.is_file():
                        try:
                            seed_td_df = (
                                pl.scan_parquet(str(seed_parquet))
                                .select(pl.col("trade_time").cast(pl.String).str.slice(0, 10).alias("_td"))
                                .unique()
                                .collect()
                            )
                            seed_dates = {str(d) for d in seed_td_df["_td"].to_list() if d}
                        except Exception:
                            seed_dates = set()
                            if seed_is_temp:
                                try:
                                    seed_parquet.unlink()
                                except OSError:
                                    pass
                            seed_parquet = None
                            seed_is_temp = False

                try:
                    # 按交易日分片拉取并原子写入本地日分片（支持月内断电续传与未完结月份增量追加）
                    for d_iso, syms in day_syms.items():
                        if not overwrite and d_iso in seed_dates:
                            continue
                        day_shard = month_shard_dir / f"day_{d_iso}.parquet"
                        if day_shard.is_file() and not overwrite:
                            continue
                        batches = [syms[i : i + batch_size] for i in range(0, len(syms), batch_size)]
                        cols_buf: tuple[list[Any], ...] = ([], [], [], [], [], [], [], [])
                        if minute_fetcher is not None:
                            for b in batches:
                                _append_normalized_minute_cols(cols_buf, minute_fetcher(b, d_iso, ts_freq))
                        else:
                            workers = max(1, min(int(max_workers), len(batches)))
                            if workers == 1:
                                for b in batches:
                                    _append_normalized_minute_cols(
                                        cols_buf,
                                        _fetch_tushare_minute_batch(b, d_iso, ts_freq, ts_token, limiter, http),
                                    )
                            else:
                                with ThreadPoolExecutor(max_workers=workers) as pool:
                                    futs = [
                                        pool.submit(_fetch_tushare_minute_batch, b, d_iso, ts_freq, ts_token, limiter, http)
                                        for b in batches
                                    ]
                                    for fut in as_completed(futs):
                                        _append_normalized_minute_cols(cols_buf, fut.result())

                        if not cols_buf[0] and syms:
                            raise SourceError(
                                "NO_DATA",
                                f"Tushare stk_mins({ts_freq}) 在 {d_iso} 对 {len(syms)} 只活跃标的返回 0 行有效分钟线",
                            )
                        day_df = pl.DataFrame(
                            dict(zip(minute_schema.keys(), cols_buf)),
                            schema=minute_schema,
                        )
                        cols_buf = ([], [], [], [], [], [], [], [])
                        if day_df.height > 0:
                            day_df = day_df.unique(subset=["symbol", "trade_time"], keep="last").sort(
                                ["symbol", "trade_time"]
                            )
                        _atomic_write_parquet(day_df, day_shard)
                        del day_df

                    shard_files = sorted(month_shard_dir.glob("day_*.parquet"))
                    # 两阶段快路径：本地月表已覆盖全部目标交易日且与已体检 SHA-256 一致时，跳过重合并与覆写，直接上传校验
                    if (
                        not overwrite
                        and not shard_files
                        and eff_sync_local
                        and local_month_path.is_file()
                        and prev_rec is not None
                        and bool(prev_rec.get("audit_ok"))
                        and set(target_days).issubset(seed_dates)
                    ):
                        local_sha = _sha256_file(local_month_path)
                        if prev_rec.get("sha256") == local_sha:
                            file_bytes = int(local_month_path.stat().st_size)
                            fast_rows = int(prev_rec.get("rows") or 0)
                            fid_fast: str | None = (
                                str(prev_rec["file_id"]) if prev_rec.get("file_id") else None
                            )
                            if upload:
                                remote_parent_id, listing = _resolve_minute_folder((freq, f"year={yr_str}"))
                                fid_fast, _act = _upload_and_verify_gdrive_file(
                                    local_month_path, remote_parent_id, listing, run_fn
                                )
                            covered_fast = (
                                list(prev_rec["covered_days"])
                                if isinstance(prev_rec.get("covered_days"), list) and prev_rec.get("covered_days")
                                else sorted(seed_dates)
                            )
                            synced_files[rel_posix] = {
                                **prev_rec,
                                "freq": freq,
                                "month": ym,
                                "file_id": fid_fast,
                                "sha256": local_sha,
                                "bytes": file_bytes,
                                "rows": fast_rows,
                                "covered_days": covered_fast,
                                "audit_ok": True,
                                "synced_at": now_shanghai().isoformat(),
                            }
                            _flush_state()
                            completed_months.append(rel_posix)
                            total_uploaded_bytes += file_bytes
                            total_rows += fast_rows
                            if upload and len(completed_months) % 5 == 0:
                                _sync_remote_manifest()
                            if cleanup_local:
                                if month_shard_dir.is_dir():
                                    shutil.rmtree(month_shard_dir, ignore_errors=True)
                                if upload:
                                    if month_parquet.is_file():
                                        month_parquet.unlink()
                                    try:
                                        if month_parquet.parent.is_dir() and not any(month_parquet.parent.iterdir()):
                                            month_parquet.parent.rmdir()
                                    except OSError:
                                        pass
                            if progress_callback is not None:
                                progress_callback(
                                    {
                                        "phase": "uploaded" if upload else "built",
                                        "freq": freq,
                                        "month": ym,
                                        "rows": fast_rows,
                                        "bytes": file_bytes,
                                        "completed": step_idx,
                                        "total": total_steps,
                                        "elapsed_sec": round(time_mod.monotonic() - t0, 2),
                                    }
                                )
                            continue

                    merge_sources: list[str] = []
                    if seed_parquet is not None and seed_parquet.is_file():
                        merge_sources.append(str(seed_parquet))
                    merge_sources.extend(str(p) for p in shard_files)
                    if not merge_sources:
                        continue
                    month_parquet.parent.mkdir(parents=True, exist_ok=True)
                    tmp_out = month_parquet.with_name(f".{month_parquet.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
                    try:
                        (
                            pl.scan_parquet(merge_sources)
                            .unique(subset=["symbol", "trade_time"], keep="last")
                            .sort(["symbol", "trade_time"])
                            .sink_parquet(tmp_out, compression="zstd", compression_level=3)
                        )
                        row_cnt = int(pl.scan_parquet(str(tmp_out)).select(pl.len()).collect().item())
                        if row_cnt == 0:
                            continue
                        os.replace(tmp_out, month_parquet)
                    finally:
                        if tmp_out.exists():
                            try:
                                tmp_out.unlink()
                            except OSError:
                                pass

                    audit_res = audit_minute_month_parquet(month_parquet, daily_totals=daily_totals)
                    if not audit_res["ok"]:
                        raise ValueError(f"分钟线月表 {rel_posix} 体检未通过: {audit_res}")
                    covered_df = (
                        pl.scan_parquet(str(month_parquet))
                        .select(pl.col("trade_time").cast(pl.String).str.slice(0, 10).alias("_td"))
                        .unique()
                        .sort("_td")
                        .collect()
                    )
                    covered_days = [str(d) for d in covered_df["_td"].to_list() if d]

                    file_sha = _sha256_file(month_parquet)
                    file_bytes = int(month_parquet.stat().st_size)
                    if eff_sync_local:
                        local_month_path.parent.mkdir(parents=True, exist_ok=True)
                        loc_tmp = local_month_path.with_name(
                            f".{local_month_path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp"
                        )
                        try:
                            shutil.copy2(month_parquet, loc_tmp)
                            os.replace(loc_tmp, local_month_path)
                        finally:
                            if loc_tmp.exists():
                                try:
                                    loc_tmp.unlink()
                                except OSError:
                                    pass
                    fid: str | None = None
                    if upload:
                        remote_parent_id, listing = _resolve_minute_folder((freq, f"year={yr_str}"))
                        fid, _act = _upload_and_verify_gdrive_file(month_parquet, remote_parent_id, listing, run_fn)

                    synced_files[rel_posix] = {
                        "freq": freq,
                        "month": ym,
                        "file_id": fid,
                        "sha256": file_sha,
                        "bytes": file_bytes,
                        "rows": audit_res["rows"],
                        "symbols": audit_res["symbols"],
                        "min_time": audit_res["min_time"],
                        "max_time": audit_res["max_time"],
                        "covered_days": covered_days,
                        "audit_ok": True,
                        "synced_at": now_shanghai().isoformat(),
                    }
                    _flush_state()
                    completed_months.append(rel_posix)
                    total_uploaded_bytes += file_bytes
                    total_rows += int(audit_res["rows"])
                    if upload and len(completed_months) % 5 == 0:
                        _sync_remote_manifest()

                    if cleanup_local and upload:
                        if month_parquet.is_file():
                            month_parquet.unlink()
                        if month_shard_dir.is_dir():
                            shutil.rmtree(month_shard_dir, ignore_errors=True)
                        # 仅清理空的 year 目录
                        try:
                            if month_parquet.parent.is_dir() and not any(month_parquet.parent.iterdir()):
                                month_parquet.parent.rmdir()
                        except OSError:
                            pass
                    elif cleanup_local:
                        # 仅本地模式：保留月表 Parquet，仍清理日分片节省空间
                        if month_shard_dir.is_dir():
                            shutil.rmtree(month_shard_dir, ignore_errors=True)

                    if progress_callback is not None:
                        progress_callback(
                            {
                                "phase": "uploaded" if upload else "built",
                                "freq": freq,
                                "month": ym,
                                "rows": audit_res["rows"],
                                "bytes": file_bytes,
                                "completed": step_idx,
                                "total": total_steps,
                                "elapsed_sec": round(time_mod.monotonic() - t0, 2),
                            }
                        )
                except MinuteDailyQuotaError as q_exc:
                    quota_exhausted_msg = str(q_exc)
                    failed_months.append({"month": rel_posix, "error": quota_exhausted_msg})
                    break
            if quota_exhausted_msg is not None:
                break

        # 上传或刷新云端 minute_bars/minute_manifest.json
        _sync_remote_manifest()

        if cleanup_local and upload and tmp_root.is_dir():
            if remote_dk_cache.is_dir():
                shutil.rmtree(remote_dk_cache, ignore_errors=True)
            # 清理空余临时子目录
            for sub in sorted(tmp_root.rglob("*"), reverse=True):
                if sub.is_dir():
                    try:
                        if not any(sub.iterdir()):
                            sub.rmdir()
                    except OSError:
                        pass
            try:
                if tmp_root.is_dir() and not any(tmp_root.iterdir()):
                    tmp_root.rmdir()
            except OSError:
                pass
    finally:
        _flush_state()

    summary = {
        "ok": quota_exhausted_msg is None and not failed_months,
        "freqs": norm_freqs,
        "sync_local_history": eff_sync_local,
        "completed_count": len(completed_months),
        "skipped_count": len(skipped_months),
        "failed_count": len(failed_months),
        "completed_months": completed_months,
        "skipped_months": skipped_months,
        "failed_months": failed_months,
        "total_rows_processed": total_rows,
        "total_bytes_processed": total_uploaded_bytes,
        "total_archived_files": len(synced_files),
        "quota_exhausted": quota_exhausted_msg,
        "duration_sec": round(time_mod.monotonic() - t0, 3),
    }
    if quota_exhausted_msg is not None:
        raise MinuteDailyQuotaError(quota_exhausted_msg, summary=summary)
    return summary
