"""数据源健康度持久化读写、指数退避与单范围半开恢复探测（参照 Vibe-Trading / AlphaSift 设计重写）。"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import time
from typing import Any

from core.config import Settings
from core.market import SHANGHAI, now_shanghai

_HEALTH_VERSION = 1
_FAILURE_THRESHOLD = 2
_BASE_COOLDOWN = timedelta(hours=36)
_COOLDOWN = _BASE_COOLDOWN
_MAX_COOLDOWN = timedelta(days=14)
_MAX_BACKOFF_STEPS = 4
_DEFAULT_PROBE_COOLDOWN = timedelta(minutes=15)
_MAX_ERROR_LEN = 300


def health_file_path(settings: Settings) -> Path:
    """返回私人工作区下健康记录文件路径。"""
    return settings.path("data") / "source_health.json"


def health_key(vendor: str, dataset: str) -> str:
    """返回 `<vendor>.<dataset>` 规范健康键。"""
    return f"{vendor}.{dataset}"


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), tz=SHANGHAI)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip())
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)
        except ValueError:
            return None
    return None


def _clean_iso_timestamp(value: Any) -> str | None:
    dt = _parse_timestamp(value)
    return dt.isoformat() if dt is not None else None


def cooldown_for_failures(
    consecutive_failures: int,
    *,
    base_cooldown: timedelta = _BASE_COOLDOWN,
    max_cooldown: timedelta = _MAX_COOLDOWN,
) -> timedelta:
    """计算连续失败次数对应的指数退避冷却时长；低于阈值返回 0。"""
    if consecutive_failures < _FAILURE_THRESHOLD:
        return timedelta(0)
    step = max(0, min(_MAX_BACKOFF_STEPS, consecutive_failures - _FAILURE_THRESHOLD))
    return min(max_cooldown, base_cooldown * (2 ** step))


def _scope_matches(key: str, dataset: str) -> bool:
    vendor, sep, ds = key.partition(".")
    return bool(vendor) and sep == "." and ds == dataset


def _entry_cooldown_until(entry: dict[str, Any] | None) -> datetime | None:
    if not entry:
        return None
    failures = int(entry.get("consecutive_failures", 0) or 0)
    if failures < _FAILURE_THRESHOLD:
        return None
    explicit = _parse_timestamp(entry.get("cooldown_until"))
    if explicit is not None:
        return explicit
    last_failure = _parse_timestamp(entry.get("last_failure_at"))
    if last_failure is None:
        return None
    return last_failure + cooldown_for_failures(failures)


def _scope_probe_until(
    health: dict[str, dict[str, Any]],
    dataset: str,
    ref: datetime,
) -> datetime | None:
    latest: datetime | None = None
    for key, entry in health.items():
        if not _scope_matches(key, dataset) or not isinstance(entry, dict):
            continue
        until = _parse_timestamp(entry.get("probe_until"))
        if until is not None and until > ref:
            if latest is None or until > latest:
                latest = until
    return latest


def is_cooling(
    entry: dict[str, Any] | None,
    now: datetime | None = None,
) -> bool:
    """判断数据源条目当前是否仍在指数冷却期内。"""
    until = _entry_cooldown_until(entry)
    if until is None:
        return False
    ref = now or now_shanghai()
    return ref <= until


def load_health(path: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """读取健康记录；文件损坏或版本不符时按空记录处理并返回提示 note。"""
    if not path.exists():
        return {}, []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {}, [f"健康记录损坏，已按空记录继续 ({path.name}): {exc}"]

    if not isinstance(payload, dict) or payload.get("version") != _HEALTH_VERSION:
        return {}, [f"健康记录版本不符，已按空记录继续 ({path.name})"]

    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, dict):
        return {}, [f"健康记录结构无效，已按空记录继续 ({path.name})"]

    cleaned: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    for key, entry in raw_sources.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            notes.append(f"忽略无效健康记录条目: {key!r}")
            continue
        try:
            failures = int(entry.get("consecutive_failures", 0) or 0)
            duration = entry.get("last_duration_sec")
            cleaned_entry: dict[str, Any] = {
                "consecutive_failures": max(0, failures),
                "last_success_at": entry.get("last_success_at"),
                "last_failure_at": entry.get("last_failure_at"),
                "last_duration_sec": float(duration) if duration is not None else None,
                "last_error": (
                    str(entry["last_error"])[:_MAX_ERROR_LEN]
                    if entry.get("last_error") is not None
                    else None
                ),
                "cooldown_until": _clean_iso_timestamp(entry.get("cooldown_until")),
                "probe_started_at": _clean_iso_timestamp(entry.get("probe_started_at")),
                "probe_until": _clean_iso_timestamp(entry.get("probe_until")),
            }
        except (TypeError, ValueError):
            notes.append(f"忽略格式异常的健康记录条目: {key!r}")
            continue
        cleaned[key] = cleaned_entry
    return cleaned, notes


def record_success(
    health: dict[str, dict[str, Any]],
    vendor: str,
    dataset: str,
    duration_sec: float,
    now: datetime | None = None,
) -> dict[str, Any]:
    """在内存健康映射中记录一次成功，清零当前源连续失败、退避与探测状态。"""
    ts = (now or now_shanghai()).isoformat()
    key = health_key(vendor, dataset)
    prev = dict(health.get(key) or {})
    entry = {
        "consecutive_failures": 0,
        "last_success_at": ts,
        "last_failure_at": prev.get("last_failure_at"),
        "last_duration_sec": round(float(duration_sec), 4),
        "last_error": None,
        "cooldown_until": None,
        "probe_started_at": None,
        "probe_until": None,
    }
    health[key] = entry
    for other_key, other in health.items():
        if other_key != key and _scope_matches(other_key, dataset) and isinstance(other, dict):
            other["probe_started_at"] = None
    return entry


def record_failure(
    health: dict[str, dict[str, Any]],
    vendor: str,
    dataset: str,
    duration_sec: float,
    code: str,
    message: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """在内存健康映射中记录一次失败，累计连续失败次数并计算指数退避冷却时间。"""
    ref = now or now_shanghai()
    ts = ref.isoformat()
    key = health_key(vendor, dataset)
    prev = dict(health.get(key) or {})
    compact_msg = " ".join(str(message).split())
    err_text = f"{code}: {compact_msg}"[:_MAX_ERROR_LEN]
    failures = max(0, int(prev.get("consecutive_failures", 0) or 0)) + 1
    cooldown = cooldown_for_failures(failures)
    cooldown_until = (ref + cooldown).isoformat() if cooldown > timedelta(0) else None
    entry = {
        "consecutive_failures": failures,
        "last_success_at": prev.get("last_success_at"),
        "last_failure_at": ts,
        "last_duration_sec": round(float(duration_sec), 4),
        "last_error": err_text,
        "cooldown_until": cooldown_until,
        "probe_started_at": prev.get("probe_started_at"),
        "probe_until": prev.get("probe_until"),
    }
    health[key] = entry
    return entry


def save_health(path: Path, updates: dict[str, dict[str, Any]]) -> list[str]:
    """原子写入健康记录，仅合并本次碰过的键；失败时不抛错并返回 note。"""
    if not updates:
        return []
    merged, _ = load_health(path)
    for key, entry in updates.items():
        merged[key] = dict(entry)

    payload = {"version": _HEALTH_VERSION, "sources": merged}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return [f"健康记录写入失败: {exc}"]
    return []


def _select_recovery_candidate(
    expired: list[tuple[int, str]],
    dataset: str,
    health: dict[str, dict[str, Any]],
) -> str | None:
    if not expired:
        return None

    def _priority(item: tuple[int, str]) -> tuple[Any, ...]:
        idx, src = item
        entry = health.get(health_key(src, dataset)) or {}
        last_fail = _parse_timestamp(entry.get("last_failure_at"))
        probed_at = _parse_timestamp(entry.get("probe_started_at"))
        probed_in_cycle = probed_at is not None and (last_fail is None or probed_at >= last_fail)
        last_succ = _parse_timestamp(entry.get("last_success_at"))
        until = _entry_cooldown_until(entry)
        return (
            1 if probed_in_cycle else 0,
            probed_at.timestamp() if probed_in_cycle and probed_at is not None else 0.0,
            0 if last_succ is not None else 1,
            -(last_succ.timestamp()) if last_succ is not None else 0.0,
            until.timestamp() if until is not None else 0.0,
            idx,
        )

    return min(expired, key=_priority)[1]


def claim_recovery_probe(
    candidates: list[str] | tuple[str, ...],
    dataset: str,
    health: dict[str, dict[str, Any]],
    now: datetime | None = None,
    *,
    probe_cooldown: timedelta = _DEFAULT_PROBE_COOLDOWN,
) -> str | None:
    """冷却期届满后为同一数据集范围认领至多一次半开恢复探测；窗口内返回 None。"""
    ref = now or now_shanghai()
    if _scope_probe_until(health, dataset, ref) is not None:
        return None

    deduped = list(dict.fromkeys(candidates))
    expired: list[tuple[int, str]] = []
    for idx, src in enumerate(deduped):
        until = _entry_cooldown_until(health.get(health_key(src, dataset)))
        if until is not None and ref > until:
            expired.append((idx, src))

    chosen = _select_recovery_candidate(expired, dataset, health)
    if chosen is None:
        return None

    key = health_key(chosen, dataset)
    prev = dict(health.get(key) or {})
    prev["probe_started_at"] = ref.isoformat()
    prev["probe_until"] = (ref + max(timedelta(0), probe_cooldown)).isoformat()
    health[key] = prev
    return chosen


def retry_after_seconds(
    candidates: list[str] | tuple[str, ...],
    dataset: str,
    health: dict[str, dict[str, Any]],
    now: datetime | None = None,
) -> float:
    """只读返回距离下次可正常请求或允许半开探测的最短等待秒数（不消耗探测名额）。"""
    ref = now or now_shanghai()
    deduped = list(dict.fromkeys(candidates))
    if not deduped:
        return 0.0

    scope_probe_until = _scope_probe_until(health, dataset, ref)
    delays: list[float] = []
    for src in deduped:
        until = _entry_cooldown_until(health.get(health_key(src, dataset)))
        if until is None:
            return 0.0
        if ref > until:
            if scope_probe_until is None:
                return 0.0
            delays.append(max(0.0, (scope_probe_until - ref).total_seconds()))
        else:
            ready_at = until if scope_probe_until is None else max(until, scope_probe_until)
            delays.append(max(0.0, (ready_at - ref).total_seconds()))
    return min(delays, default=0.0)


def order(
    candidates: list[str] | tuple[str, ...],
    dataset: str,
    health: dict[str, dict[str, Any]],
    now: datetime | None = None,
) -> list[str]:
    """保持配置顺序，将指数冷却中或超出单范围半开探测名额的降级源移至末尾。"""
    ref = now or now_shanghai()
    deduped = list(dict.fromkeys(candidates))
    scope_probe_until = _scope_probe_until(health, dataset, ref)

    expired: list[tuple[int, str]] = []
    states: dict[str, str] = {}
    for idx, src in enumerate(deduped):
        until = _entry_cooldown_until(health.get(health_key(src, dataset)))
        if until is None:
            states[src] = "healthy"
        elif ref <= until:
            states[src] = "cooling"
        else:
            states[src] = "expired"
            expired.append((idx, src))

    probe_src = (
        _select_recovery_candidate(expired, dataset, health)
        if scope_probe_until is None
        else None
    )

    healthy: list[str] = []
    demoted: list[str] = []
    for src in deduped:
        st = states[src]
        if st == "healthy" or src == probe_src:
            healthy.append(src)
        else:
            demoted.append(src)
    return healthy + demoted
