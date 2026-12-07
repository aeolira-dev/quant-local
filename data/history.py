"""基于 Polars 与扶摇整库 Parquet 的本地历史日线存储（仅函数内按需导入 polars）。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import json
import os
from pathlib import Path
import time as time_mod
from typing import Any, Callable, Iterable

from core.config import Settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import DataResult, Gap
from data import fuyao
from data.adjust import apply_events
from data.fields import parse_iso_date, parse_price, units_for
from data.http import SourceError, download_to_file

NAME = "local_history"
CREDENTIAL = None

_DAILY_FIELDS = frozenset(
    {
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
    }
)

PROVIDES: dict[str, dict[str, Any]] = {
    "daily_bars": {
        "shapes": ("by_date", "by_symbol", "by_symbols"),
        "fields": _DAILY_FIELDS,
    }
}

_MANIFEST_VERSION = 1
_TZ_OFFSET_MS = 8 * 3_600_000
_LOOKBACK_DAYS = 40

_DAILY_REQUIRED_COLS = {
    "thscode",
    "currency",
    "interval",
    "adjusted",
    "date_ms",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "volume",
    "turnover",
}
_DAILY_KEEP_COLS = [
    "thscode",
    "date_ms",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "volume",
    "turnover",
]
_DAILY_VALUE_COLS = [
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "volume",
    "turnover",
]
_ADJ_REQUIRED_COLS = {
    "thscode",
    "ex_date_ms",
    "dividend_per_share",
    "per_share_bonus",
    "allotment_ratio",
    "allotment_price",
}
_ADJ_CANONICAL_COLS = (
    "thscode",
    "ex_date_ms",
    "dividend_per_share",
    "per_share_bonus",
    "allotment_ratio",
    "allotment_price",
)
DELISTED_ADJUSTMENT_FILENAME = "delisted_adjustment_events.parquet"


def _aggregate_same_day_adjustment_events(df: Any) -> Any:
    """对同一来源表内的完全重复行去重，并将同日多笔分红/送转/配股事件合并为单条除权事件。"""
    import polars as pl

    if df.height == 0:
        return df
    deduped = df.unique(
        subset=[
            "thscode",
            "ex_date_ms",
            "dividend_per_share",
            "per_share_bonus",
            "allotment_ratio",
            "allotment_price",
        ],
        keep="first",
        maintain_order=True,
    )
    return (
        deduped.with_columns(
            (pl.col("allotment_ratio") * pl.col("allotment_price")).alias("_allot_cash")
        )
        .group_by(["thscode", "ex_date_ms"], maintain_order=True)
        .agg(
            pl.col("dividend_per_share").sum().alias("dividend_per_share"),
            pl.col("per_share_bonus").sum().alias("per_share_bonus"),
            pl.col("allotment_ratio").sum().alias("allotment_ratio"),
            pl.col("_allot_cash").sum().alias("_allot_cash"),
        )
        .with_columns(
            pl.when(pl.col("allotment_ratio") > 0)
            .then(pl.col("_allot_cash") / pl.col("allotment_ratio"))
            .otherwise(0.0)
            .alias("allotment_price")
        )
        .select(list(_ADJ_CANONICAL_COLS))
    )


def load_merged_adjustment_events(
    hist_dir: Path,
    *,
    symbols: Iterable[str] | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> Any:
    """合并读取主除权表与退市补充除权表（同表同日多事件累加合并，跨表主表优先；仅函数内惰性导入 polars）。

    主表 `adjustment_events.parquet` 优先，独立补充表 `delisted_adjustment_events.parquet` 永不被
    `update_history` 覆写或删除。
    """
    import polars as pl

    candidates = [
        hist_dir / "adjustment_events.parquet",
        hist_dir / DELISTED_ADJUSTMENT_FILENAME,
    ]
    sym_list = list(symbols) if symbols is not None else None
    frames: list[Any] = []
    for path in candidates:
        if not path.is_file():
            continue
        lf = pl.scan_parquet(str(path))
        if start_ms is not None:
            lf = lf.filter(pl.col("ex_date_ms") >= int(start_ms))
        if end_ms is not None:
            lf = lf.filter(pl.col("ex_date_ms") <= int(end_ms))
        if sym_list is not None:
            lf = lf.filter(pl.col("thscode").is_in(sym_list))
        df = lf.select(
            [
                pl.col("thscode").cast(pl.String),
                pl.col("ex_date_ms").cast(pl.Int64),
                pl.col("dividend_per_share").cast(pl.Float64).fill_null(0.0),
                pl.col("per_share_bonus").cast(pl.Float64).fill_null(0.0),
                pl.col("allotment_ratio").cast(pl.Float64).fill_null(0.0),
                pl.col("allotment_price").cast(pl.Float64).fill_null(0.0),
            ]
        ).collect()
        if df.height > 0:
            frames.append(_aggregate_same_day_adjustment_events(df))

    if not frames:
        if not any(p.is_file() for p in candidates):
            return None
        return pl.DataFrame(
            schema={
                "thscode": pl.String,
                "ex_date_ms": pl.Int64,
                "dividend_per_share": pl.Float64,
                "per_share_bonus": pl.Float64,
                "allotment_ratio": pl.Float64,
                "allotment_price": pl.Float64,
            }
        )
    if len(frames) == 1:
        merged = frames[0]
    else:
        main_df, del_df = frames[0], frames[1]
        kept_del = del_df.join(main_df.select(["thscode", "ex_date_ms"]), on=["thscode", "ex_date_ms"], how="anti")
        merged = pl.concat([main_df, kept_del], how="vertical_relaxed")
    return merged.sort(["thscode", "ex_date_ms"])


def _history_dir(settings: Settings) -> Path:
    return settings.path("data") / "history"


def manifest(settings: Settings) -> dict[str, Any] | None:
    """读取本地历史库 manifest.json，未初始化或损坏时返回 None（不依赖 polars）。"""
    path = _history_dir(settings) / "manifest.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != _MANIFEST_VERSION:
        return None
    if not isinstance(payload.get("daily_k"), dict) or not isinstance(payload.get("adjustment"), dict):
        return None
    return payload


def is_ready(settings: Settings) -> bool:
    """判断本地历史库是否已完成初始化（仅查 manifest 与文件存在性，不导入 polars）。"""
    m = manifest(settings)
    if m is None:
        return False
    hist_dir = _history_dir(settings)
    daily_dir = hist_dir / "daily_k"
    adj_file = hist_dir / "adjustment_events.parquet"
    if not adj_file.is_file() or not daily_dir.is_dir():
        return False
    return any(daily_dir.glob("year=*.parquet"))


def _ms_to_date(ms: int) -> date:
    return datetime.fromtimestamp(ms / 1000.0, tz=SHANGHAI).date()


def _date_range_to_ms(start_d: date, end_d: date) -> tuple[int, int]:
    start_ms = int(datetime.combine(start_d, time.min, SHANGHAI).timestamp() * 1000)
    end_ms = int(datetime.combine(end_d, time.max, SHANGHAI).timestamp() * 1000)
    return start_ms, end_ms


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


def _validate_and_read_daily_k(path: Path) -> Any:
    import polars as pl

    try:
        df = pl.read_parquet(path)
    except Exception as exc:
        raise SourceError("SOURCE_RESPONSE", f"无法读取日 K Parquet 文件: {exc}") from exc

    missing = _DAILY_REQUIRED_COLS - set(df.columns)
    if missing:
        raise SourceError("SOURCE_RESPONSE", f"日 K Parquet 缺少必需列: {sorted(missing)}")
    if df.height == 0:
        raise SourceError("SOURCE_RESPONSE", "日 K Parquet 文件为空")
    if df.filter(pl.col("interval").is_null() | (pl.col("interval") != "1d")).height > 0:
        raise SourceError("SOURCE_RESPONSE", "日 K Parquet 存在非 1d 周期记录")
    if df.filter(pl.col("adjusted").is_null() | (pl.col("adjusted") != "none")).height > 0:
        raise SourceError("SOURCE_RESPONSE", "日 K Parquet 存在非 none 复权口径记录")
    if df.filter(pl.col("thscode").is_null() | pl.col("date_ms").is_null()).height > 0:
        raise SourceError("SOURCE_RESPONSE", "日 K Parquet 主键列含空值")
    if df.select(["thscode", "date_ms"]).is_duplicated().any():
        raise SourceError("SOURCE_RESPONSE", "日 K Parquet 存在重复的 (thscode, date_ms) 主键")
    return df


def _validate_and_read_adj(path: Path) -> Any:
    import polars as pl

    try:
        df = pl.read_parquet(path)
    except Exception as exc:
        raise SourceError("SOURCE_RESPONSE", f"无法读取复权事件 Parquet 文件: {exc}") from exc

    missing = _ADJ_REQUIRED_COLS - set(df.columns)
    if missing:
        raise SourceError("SOURCE_RESPONSE", f"复权事件 Parquet 缺少必需列: {sorted(missing)}")
    return df


def _cleanup_dir(path: Path) -> None:
    if not path.is_dir():
        return
    for item in path.iterdir():
        try:
            if item.is_file():
                item.unlink()
        except OSError:
            pass


def update_history(
    settings: Settings,
    *,
    download: Callable[[str, Path], int | None] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """下载扶摇整库 Parquet 并执行全量建库或 10 日增量合并。"""
    import polars as pl

    t0 = time_mod.monotonic()
    now_dt = now or now_shanghai()
    hist_dir = _history_dir(settings)
    daily_dir = hist_dir / "daily_k"
    adj_dest = hist_dir / "adjustment_events.parquet"
    dl_dir = hist_dir / "_downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    def _default_download(kind: str, dest: Path) -> int:
        url = fuyao.dump_download_url(kind, settings.credential(fuyao.CREDENTIAL))
        return download_to_file(url, dest)

    download_fn = download or _default_download

    try:
        dl_adj = dl_dir / "adjustment_factors.parquet"
        adj_dl_bytes = download_fn("adjustment-factors", dl_adj)
        if adj_dl_bytes is None:
            adj_dl_bytes = dl_adj.stat().st_size
        adj_df = _validate_and_read_adj(dl_adj)

        cur_manifest = manifest(settings) if is_ready(settings) else None
        if cur_manifest is None:
            mode = "full"
            dl_k = dl_dir / "daily_k.parquet"
            daily_dl_bytes = download_fn("daily-k", dl_k)
            if daily_dl_bytes is None:
                daily_dl_bytes = dl_k.stat().st_size
            daily_df = _validate_and_read_daily_k(dl_k)
        else:
            dl_k_inc = dl_dir / "daily_k_10d.parquet"
            daily_dl_bytes = download_fn("daily-k-10d", dl_k_inc)
            if daily_dl_bytes is None:
                daily_dl_bytes = dl_k_inc.stat().st_size
            inc_df = _validate_and_read_daily_k(dl_k_inc)
            inc_min_ms = int(inc_df["date_ms"].min())
            inc_min_date = _ms_to_date(inc_min_ms).isoformat()
            cur_max_date = str(cur_manifest["daily_k"]["max_date"])
            if inc_min_date > cur_max_date:
                mode = "full"
                dl_k_full = dl_dir / "daily_k.parquet"
                daily_dl_bytes = download_fn("daily-k", dl_k_full)
                if daily_dl_bytes is None:
                    daily_dl_bytes = dl_k_full.stat().st_size
                daily_df = _validate_and_read_daily_k(dl_k_full)
            else:
                mode = "incremental"
                daily_df = inc_df

        year_expr = ((pl.col("date_ms") + _TZ_OFFSET_MS) * 1000).cast(pl.Datetime("us")).dt.year()
        daily_clean = daily_df.select(_DAILY_KEEP_COLS).with_columns(year_expr.alias("_year"))
        years = sorted(int(y) for y in daily_clean["_year"].unique().to_list())

        daily_dir.mkdir(parents=True, exist_ok=True)
        replaced_rows = 0
        changed_rows = 0

        if mode == "full":
            for yr in years:
                part_df = (
                    daily_clean.filter(pl.col("_year") == yr)
                    .drop("_year")
                    .sort(["thscode", "date_ms"])
                )
                _atomic_write_parquet(part_df, daily_dir / f"year={yr}.parquet")
            expected_names = {f"year={yr}.parquet" for yr in years}
            for old_part in daily_dir.glob("year=*.parquet"):
                if old_part.name not in expected_names:
                    old_part.unlink()
        else:
            for yr in years:
                inc_part = daily_clean.filter(pl.col("_year") == yr).drop("_year")
                part_path = daily_dir / f"year={yr}.parquet"
                if part_path.is_file():
                    existing = pl.read_parquet(part_path)
                    overlap = existing.join(
                        inc_part,
                        on=["thscode", "date_ms"],
                        how="inner",
                        suffix="_new",
                    )
                    replaced_rows += overlap.height
                    if overlap.height > 0:
                        diff_expr = pl.any_horizontal(
                            [pl.col(c).ne_missing(pl.col(f"{c}_new")) for c in _DAILY_VALUE_COLS]
                        )
                        changed_rows += overlap.filter(diff_expr).height
                    kept_existing = existing.join(
                        inc_part.select(["thscode", "date_ms"]),
                        on=["thscode", "date_ms"],
                        how="anti",
                    )
                    merged = pl.concat([kept_existing, inc_part], how="vertical_relaxed").sort(
                        ["thscode", "date_ms"]
                    )
                else:
                    merged = inc_part.sort(["thscode", "date_ms"])
                _atomic_write_parquet(merged, part_path)

        # 仅覆写扶摇主除权表，绝不修改或删除独立的 delisted_adjustment_events.parquet
        _atomic_write_parquet(adj_df, adj_dest)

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

        daily_k_bytes = sum(p.stat().st_size for p in daily_dir.glob("year=*.parquet"))
        adj_bytes = adj_dest.stat().st_size

        new_manifest = {
            "version": _MANIFEST_VERSION,
            "daily_k": {
                "dump_id": "a_share_daily_k_1d_none_10y" if mode == "full" else "a_share_daily_k_1d_none_10d",
                "mode": mode,
                "downloaded_at": now_dt.isoformat(),
                "min_date": min_date,
                "max_date": max_date,
                "rows": total_rows,
                "symbols": total_symbols,
                "replaced_rows": replaced_rows,
                "changed_rows": changed_rows,
            },
            "adjustment": {
                "downloaded_at": now_dt.isoformat(),
                "rows": adj_df.height,
            },
        }
        _atomic_write_text(
            hist_dir / "manifest.json",
            json.dumps(new_manifest, ensure_ascii=False, indent=2),
        )
        return {
            "mode": mode,
            "rows": total_rows,
            "symbols": total_symbols,
            "min_date": min_date,
            "max_date": max_date,
            "replaced_rows": replaced_rows,
            "changed_rows": changed_rows,
            "daily_k_bytes": daily_k_bytes,
            "adjustment_bytes": adj_bytes,
            "downloaded_daily_k_bytes": int(daily_dl_bytes),
            "downloaded_adjustment_bytes": int(adj_dl_bytes),
            "duration_sec": round(time_mod.monotonic() - t0, 3),
        }
    finally:
        _cleanup_dir(dl_dir)


def fetch_daily_bars(params: dict[str, Any], settings: Settings) -> DataResult:
    """从本地 Parquet 历史库按单日/单股/多股查询日线，并结合复权事件推算复权因子。"""
    import polars as pl

    has_by_date = params.get("trade_date") is not None
    has_sym = params.get("symbol") is not None
    has_syms = params.get("symbols") is not None
    if has_by_date and (has_sym or has_syms or params.get("start") is not None or params.get("end") is not None):
        raise ValueError("daily_bars 不能同时指定 trade_date 和 symbol/symbols")
    if has_sym and has_syms:
        raise ValueError("daily_bars 不能同时指定 symbol 和 symbols")
    if not has_by_date and not has_sym and not has_syms:
        raise ValueError("daily_bars 需要指定 trade_date 或 symbol/symbols")

    req_symbols: list[str] | None = None
    if has_by_date:
        target_d = parse_iso_date(params["trade_date"], "trade_date")
        out_start_d = target_d
        out_end_d = target_d
        query_start_d = target_d - timedelta(days=_LOOKBACK_DAYS)
        query_end_d = target_d
    else:
        raw_syms = [params["symbol"]] if has_sym else params["symbols"]
        if not raw_syms or not isinstance(raw_syms, (list, tuple, set)):
            raise ValueError("symbols 必须是非空列表")
        req_symbols = list(dict.fromkeys(normalize_symbol(s) for s in raw_syms))
        out_start_d = parse_iso_date(params.get("start"), "start")
        out_end_d = parse_iso_date(params.get("end"), "end")
        if out_start_d > out_end_d:
            raise ValueError("start 不能晚于 end")
        query_start_d = out_start_d - timedelta(days=_LOOKBACK_DAYS)
        query_end_d = out_end_d

    if not is_ready(settings):
        raise SourceError("NO_DATA", "本地历史库未初始化")

    cur_m = manifest(settings)
    assert cur_m is not None
    max_date = str(cur_m["daily_k"]["max_date"])
    downloaded_at = datetime.fromisoformat(str(cur_m["daily_k"]["downloaded_at"]))
    as_of = datetime.combine(date.fromisoformat(max_date), time(15, 0), tzinfo=SHANGHAI)
    requested_at = now_shanghai()

    hist_dir = _history_dir(settings)
    daily_dir = hist_dir / "daily_k"
    adj_dest = hist_dir / "adjustment_events.parquet"

    part_files = [
        str(daily_dir / f"year={yr}.parquet")
        for yr in range(query_start_d.year, query_end_d.year + 1)
        if (daily_dir / f"year={yr}.parquet").is_file()
    ]

    gaps: list[Gap] = []
    if out_end_d.isoformat() > max_date:
        gaps.append(
            Gap(
                code="HISTORY_COVERAGE",
                message=f"本地历史库仅覆盖至 {max_date}，未覆盖到 {out_end_d.isoformat()}",
                source=NAME,
            )
        )

    if not part_files:
        if req_symbols is not None:
            for sym in req_symbols:
                gaps.append(
                    Gap(code="NO_DATA", message="本地历史库未包含该标的区间数据", source=NAME, symbol=sym)
                )
        else:
            gaps.append(
                Gap(code="NO_DATA", message=f"本地历史库在 {out_start_d.isoformat()} 无数据", source=NAME)
            )
        return DataResult(
            dataset="daily_bars",
            source=NAME,
            endpoint="local_history/daily_k",
            requested_at=requested_at,
            received_at=downloaded_at,
            as_of=as_of,
            units=units_for(_DAILY_FIELDS),
            records=[],
            gaps=gaps,
        )

    q_start_ms, q_end_ms = _date_range_to_ms(query_start_d, query_end_d)
    lf = pl.scan_parquet(part_files).filter(
        (pl.col("date_ms") >= q_start_ms) & (pl.col("date_ms") <= q_end_ms)
    )
    if req_symbols is not None:
        lf = lf.filter(pl.col("thscode").is_in(req_symbols))
    bars_df = lf.collect()

    target_syms_filter: list[str] | None = req_symbols
    if has_by_date and bars_df.height > 0:
        t_start_ms, t_end_ms = _date_range_to_ms(out_start_d, out_end_d)
        present_df = bars_df.filter(
            (pl.col("date_ms") >= t_start_ms) & (pl.col("date_ms") <= t_end_ms)
        )
        target_syms_filter = present_df["thscode"].unique().to_list()
        if not target_syms_filter:
            bars_df = bars_df.head(0)
        else:
            bars_df = bars_df.filter(pl.col("thscode").is_in(target_syms_filter))

    bars_by_sym: dict[str, list[dict[str, Any]]] = {}
    for row in bars_df.iter_rows(named=True):
        try:
            sym = normalize_symbol(str(row["thscode"]))
        except ValueError:
            continue
        day_iso = _ms_to_date(int(row["date_ms"])).isoformat()
        bars_by_sym.setdefault(sym, []).append(
            {
                "symbol": sym,
                "trade_date": day_iso,
                "open": parse_price(row["open_price"]),
                "high": parse_price(row["high_price"]),
                "low": parse_price(row["low_price"]),
                "close": parse_price(row["close_price"]),
                "volume": float(row["volume"]) if row["volume"] is not None else None,
                "amount": float(row["turnover"]) if row["turnover"] is not None else None,
            }
        )

    events_by_sym: dict[str, list[dict[str, Any]]] = {}
    if bars_by_sym:
        merged_adj = load_merged_adjustment_events(
            hist_dir,
            symbols=target_syms_filter,
            start_ms=q_start_ms,
            end_ms=q_end_ms,
        )
        if merged_adj is not None and merged_adj.height > 0:
            for row in merged_adj.iter_rows(named=True):
                try:
                    sym = normalize_symbol(str(row["thscode"]))
                except ValueError:
                    continue
                events_by_sym.setdefault(sym, []).append(
                    {
                        "ex_date": _ms_to_date(int(row["ex_date_ms"])).isoformat(),
                        "dividend_per_share": float(row["dividend_per_share"] or 0.0),
                        "per_share_bonus": float(row["per_share_bonus"] or 0.0),
                        "allotment_ratio": float(row["allotment_ratio"] or 0.0),
                        "allotment_price": float(row["allotment_price"] or 0.0),
                    }
                )

    out_start_iso = out_start_d.isoformat()
    out_end_iso = out_end_d.isoformat()
    records: list[dict[str, Any]] = []
    skipped_total = 0

    sym_iter = req_symbols if req_symbols is not None else sorted(bars_by_sym)
    for sym in sym_iter:
        sym_bars = bars_by_sym.get(sym)
        if not sym_bars:
            if req_symbols is not None:
                gaps.append(
                    Gap(
                        code="NO_DATA",
                        message="本地历史库未包含该标的区间数据",
                        source=NAME,
                        symbol=sym,
                    )
                )
            continue
        adjusted, skipped = apply_events(sym_bars, events_by_sym.get(sym, []))
        skipped_total += skipped
        sym_out = [b for b in adjusted if out_start_iso <= b["trade_date"] <= out_end_iso]
        if not sym_out and req_symbols is not None:
            gaps.append(
                Gap(
                    code="NO_DATA",
                    message="本地历史库未包含该标的区间数据",
                    source=NAME,
                    symbol=sym,
                )
            )
            continue
        records.extend(sym_out)

    if has_by_date and not records:
        gaps.append(
            Gap(code="NO_DATA", message=f"本地历史库在 {out_start_iso} 无数据", source=NAME)
        )

    notes: list[str] = []
    if skipped_total:
        notes.append(f"有 {skipped_total} 条除权事件因缺少前置收盘价已跳过")

    return DataResult(
        dataset="daily_bars",
        source=NAME,
        endpoint="local_history/daily_k",
        requested_at=requested_at,
        received_at=downloaded_at,
        as_of=as_of,
        units=units_for(_DAILY_FIELDS),
        records=records,
        gaps=gaps,
        notes=notes,
    )
