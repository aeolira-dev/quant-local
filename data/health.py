"""数据源健康度持久化读写与统计记录（仅记录状态供 doctor 排查，不做本地冷却熔断拦截）。"""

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
_BASE_COOLDOWN = timedelta(0)
_COOLDOWN = _BASE_COOLDOWN
_MAX_COOLDOWN = timedelta(0)
_MAX_BACKOFF_STEPS = 0
_DEFAULT_PROBE_COOLDOWN = timedelta(0)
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
    """返回冷却时长（已取消本地熔断冷却，恒返回 0）。"""
    del consecutive_failures, base_cooldown, max_cooldown
    return timedelta(0)


def _scope_matches(key: str, dataset: str) -> bool:
    vendor, sep, ds = key.partition(".")
    return bool(vendor) and sep == "." and ds == dataset


def _entry_cooldown_until(entry: dict[str, Any] | None) -> datetime | None:
    """已取消本地冷却熔断，兼容忽略旧记录中的 cooldown_until 字段。"""
    del entry
    return None


def is_cooling(
    entry: dict[str, Any] | None,
    now: datetime | None = None,
) -> bool:
    """判断数据源条目是否处于冷却期（已取消本地冷却拦截，恒返回 False）。"""
    del entry, now
    return False


def load_health(path: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """读取健康记录；文件损坏或版本不符时按空记录处理并返回提示 note，兼容忽略旧 cooldown_until。"""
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
                # 兼容忽略历史残留的冷却与半开探测字段，不再触发本地拦截
                "cooldown_until": None,
                "probe_started_at": None,
                "probe_until": None,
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
    """在内存健康映射中记录一次成功，清零当前源连续失败计数与错误摘要。"""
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
    """在内存健康映射中记录一次失败，仅累计统计信息（不设置冷却拦截）。"""
    ref = now or now_shanghai()
    ts = ref.isoformat()
    key = health_key(vendor, dataset)
    prev = dict(health.get(key) or {})
    compact_msg = " ".join(str(message).split())
    err_text = f"{code}: {compact_msg}"[:_MAX_ERROR_LEN]
    failures = max(0, int(prev.get("consecutive_failures", 0) or 0)) + 1
    entry = {
        "consecutive_failures": failures,
        "last_success_at": prev.get("last_success_at"),
        "last_failure_at": ts,
        "last_duration_sec": round(float(duration_sec), 4),
        "last_error": err_text,
        "cooldown_until": None,
        "probe_started_at": None,
        "probe_until": None,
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


def claim_recovery_probe(
    candidates: list[str] | tuple[str, ...],
    dataset: str,
    health: dict[str, dict[str, Any]],
    now: datetime | None = None,
    *,
    probe_cooldown: timedelta = _DEFAULT_PROBE_COOLDOWN,
) -> str | None:
    """保留兼容签名；已取消冷却与半开探测拦截，恒返回 None。"""
    del candidates, dataset, health, now, probe_cooldown
    return None


def retry_after_seconds(
    candidates: list[str] | tuple[str, ...],
    dataset: str,
    health: dict[str, dict[str, Any]],
    now: datetime | None = None,
) -> float:
    """保留兼容签名；已取消本地冷却等待，恒返回 0.0。"""
    del candidates, dataset, health, now
    return 0.0


def order(
    candidates: list[str] | tuple[str, ...],
    dataset: str,
    health: dict[str, dict[str, Any]],
    now: datetime | None = None,
) -> list[str]:
    """保持配置顺序返回去重后的候选源列表（不再因历史失败降级或屏蔽渠道）。"""
    del dataset, health, now
    return list(dict.fromkeys(candidates))
