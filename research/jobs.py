"""纯标准库后台异步单因子研究任务管理器（子进程隔离、原子 JSON 进度与 OS 级取消）。

设计约束：
- 顶层零 `polars`/`pandas` 导入，仅使用 Python 标准库、`core/`、`data.fields` 与 `research.store`；
- 全部状态文件锁死于 `<private>/data/research/_jobs/<job_id>.json`（过 `assert_isolated_research_path`）；
- 每个后台研究独立子进程运行，结束后释放全部面板内存，避免 200s 长研究阻塞 STDIO MCP。
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import date
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time as time_mod
from typing import Any, Mapping, Sequence

from core.config import SOURCE_ROOT, Settings, load_settings
from core.market import now_shanghai
from data.fields import parse_iso_date
from research.store import (
    allocate_multifactor_report_path,
    allocate_research_report_path,
    assert_isolated_research_path,
    load_factor_study,
    research_jobs_dir,
)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "cancelled"})
VALID_JOB_STATUSES = frozenset({"queued", "running", "completed", "failed", "cancelled"})

_ACTIVE_PROCS: dict[str, subprocess.Popen[Any]] = {}


def _validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not job_id.strip() or not _SAFE_JOB_ID_RE.match(job_id.strip()):
        raise ValueError(f"非法 job_id: {job_id!r}")
    return job_id.strip()


def _job_json_path(settings: Settings, job_id: str) -> Path:
    return assert_isolated_research_path(settings, research_jobs_dir(settings) / f"{_validate_job_id(job_id)}.json")


def _job_cancel_path(settings: Settings, job_id: str) -> Path:
    return assert_isolated_research_path(settings, research_jobs_dir(settings) / f"{_validate_job_id(job_id)}.cancel")


def _job_pid_path(settings: Settings, job_id: str) -> Path:
    return assert_isolated_research_path(settings, research_jobs_dir(settings) / f"{_validate_job_id(job_id)}.pid")


def _make_job_id(factor_id: str) -> str:
    ts = now_shanghai().strftime("%Y%m%d_%H%M%S")
    safe_tag = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(factor_id or "factor"))[:36]
    return f"fsjob_{safe_tag}_{ts}_{time_mod.time_ns() % 1_000_000:06d}"


def _make_multifactor_job_id(scheme_id: str) -> str:
    ts = now_shanghai().strftime("%Y%m%d_%H%M%S")
    safe_tag = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(scheme_id or "multifactor"))[:36]
    return f"mfjob_{safe_tag}_{ts}_{time_mod.time_ns() % 1_000_000:06d}"


def _is_multifactor_record(job_id: str, record: Mapping[str, Any]) -> bool:
    kind = str(record.get("job_kind") or "").strip().lower()
    if kind:
        return kind == "multifactor"
    return job_id.startswith("mfjob_")


def _atomic_write_json(settings: Settings, path: Path, payload: dict[str, Any]) -> None:
    dest = assert_isolated_research_path(settings, path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = assert_isolated_research_path(
        settings,
        dest.with_name(f".{dest.name}.{os.getpid()}.{time_mod.time_ns()}.tmp"),
    )
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        tmp.write_text(raw, encoding="utf-8")
        last_err: OSError | None = None
        for attempt in range(8):
            try:
                os.replace(tmp, dest)
                return
            except PermissionError as exc:
                last_err = exc
                time_mod.sleep(0.02 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _read_json(path: Path) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            return dict(json.loads(path.read_text(encoding="utf-8")))
        except (PermissionError, json.JSONDecodeError) as exc:
            last_err = exc
            time_mod.sleep(0.02 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _reap_finished_procs() -> None:
    for jid in list(_ACTIVE_PROCS.keys()):
        proc = _ACTIVE_PROCS.get(jid)
        if proc is None or proc.poll() is not None:
            _ACTIVE_PROCS.pop(jid, None)


def _read_job_pid(settings: Settings, job_id: str, record: dict[str, Any]) -> int | None:
    pid = record.get("pid")
    if isinstance(pid, int) and pid > 0:
        return pid
    pid_path = _job_pid_path(settings, job_id)
    if pid_path.is_file():
        try:
            parsed = int(pid_path.read_text(encoding="utf-8").strip())
            if parsed > 0:
                return parsed
        except (OSError, ValueError):
            pass
    return None


def _is_pid_alive(pid: int | None) -> bool:
    if pid is None or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return int(kernel32.GetLastError()) == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong(0)
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _terminate_pid(pid: int | None, *, wait_timeout_sec: float = 2.0) -> bool:
    if pid is None or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_TERMINATE = 0x0001
        SYNCHRONIZE = 0x00100000
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, False, int(pid))
        if not handle:
            return False
        try:
            terminated = bool(kernel32.TerminateProcess(handle, 1))
            if terminated and wait_timeout_sec > 0:
                kernel32.WaitForSingleObject(handle, int(wait_timeout_sec * 1000))
            return terminated
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        return False
    deadline = time_mod.monotonic() + max(0.0, wait_timeout_sec)
    while time_mod.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return True
        time_mod.sleep(0.05)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    return True


def _reconcile_job_liveness(settings: Settings, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
    status = str(record.get("status") or "")
    if status in TERMINAL_JOB_STATUSES:
        return record
    pid = _read_job_pid(settings, job_id, record)
    if pid is not None and record.get("pid") is None:
        record["pid"] = pid
    if pid is not None and not _is_pid_alive(pid):
        path = _job_json_path(settings, job_id)
        if path.is_file():
            latest = _read_json(path)
            if str(latest.get("status") or "") in TERMINAL_JOB_STATUSES:
                return latest
            record = latest
        now_iso = now_shanghai().isoformat()
        if pid is not None and record.get("pid") is None:
            record["pid"] = pid
        if _job_cancel_path(settings, job_id).exists():
            record["status"] = "cancelled"
            record["error"] = record.get("error") or "后台单因子研究任务已取消"
        else:
            record["status"] = "failed"
            record["error"] = record.get("error") or "后台单因子研究子进程已退出（未写入完成状态）"
        record["finished_at"] = record.get("finished_at") or now_iso
        record["updated_at"] = now_iso
        _atomic_write_json(settings, path, record)
    return record


def start_factor_study_job(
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
    save: bool = True,
    export_report: bool = True,
    compare_study_ids: Sequence[str] | None = None,
    worker_cmd: Sequence[str] | None = None,
) -> dict[str, Any]:
    """启动独立子进程运行单因子七步研究（可选完成后自动导出复盘 HTML 报告），立即返回 job_id。"""
    _reap_finished_procs()
    fid = str(factor_id).strip()
    if not fid:
        raise ValueError("factor_id 不能为空")
    s_iso = parse_iso_date(start_date, "start_date").isoformat()
    e_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None
    tr_e_iso = parse_iso_date(train_end, "train_end").isoformat()
    va_e_iso = parse_iso_date(valid_end, "valid_end").isoformat()
    if s_iso >= tr_e_iso or tr_e_iso >= va_e_iso or (e_iso is not None and va_e_iso >= e_iso):
        raise ValueError(f"日期切分必须严格递增: {s_iso} < {tr_e_iso} < {va_e_iso} < {e_iso or 'latest'}")
    if backend not in ("auto", "rust", "python"):
        raise ValueError(f"backend 必须为 'auto' / 'rust' / 'python': {backend!r}")
    if direction_override is not None and direction_override not in (-1, 1):
        raise ValueError(f"direction_override 必须为 -1 或 +1: {direction_override!r}")

    job_id = _make_job_id(fid)
    now_iso = now_shanghai().isoformat()
    attach_list = (
        list(attach_datasets)
        if isinstance(attach_datasets, (list, tuple))
        else (attach_datasets if isinstance(attach_datasets, str) else None)
    )
    record: dict[str, Any] = {
        "job_id": job_id,
        "job_kind": "single_factor",
        "status": "running",
        "factor_id": fid,
        "params": {
            "start_date": s_iso,
            "end_date": e_iso,
            "train_end": tr_e_iso,
            "valid_end": va_e_iso,
            "top_n": int(top_n),
            "buffer_size": int(buffer_size),
            "max_per_industry": int(max_per_industry),
            "rebalance_every_n_days": int(rebalance_every_n_days),
            "attach_datasets": attach_list,
            "preprocess": bool(preprocess),
            "run_backtest": bool(run_backtest),
            "direction_override": direction_override,
            "backend": backend,
            "anchor_factors": list(anchor_factors) if anchor_factors is not None else None,
            "compare_top_n": int(compare_top_n) if compare_top_n is not None else None,
            "compare_buffer_size": int(compare_buffer_size) if compare_buffer_size is not None else None,
            "orth_against_anchors": bool(orth_against_anchors),
            "run_random_baseline": bool(run_random_baseline),
            "random_baseline_trials": int(random_baseline_trials),
            "save": bool(save or export_report),
            "export_report": bool(export_report),
            "compare_study_ids": list(compare_study_ids) if compare_study_ids else [],
        },
        "pid": None,
        "created_at": now_iso,
        "started_at": now_iso,
        "updated_at": now_iso,
        "finished_at": None,
        "progress": {
            "phase": "queued",
            "message": "后台单因子研究任务已启动",
            "pct": 0.0,
            "elapsed_sec": 0.0,
        },
        "study_id": None,
        "report_filename": None,
        "result": None,
        "error": None,
    }
    path = _job_json_path(settings, job_id)
    _atomic_write_json(settings, path, record)

    cmd = (
        [str(part) for part in worker_cmd]
        if worker_cmd is not None
        else [
            sys.executable,
            "-m",
            "research.jobs",
            "--root",
            str(settings.root),
            "--job-id",
            job_id,
        ]
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    popen_kwargs: dict[str, Any] = {
        "cwd": str(SOURCE_ROOT),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": env,
    }
    if os.name == "nt":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        create_new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        popen_kwargs["creationflags"] = create_no_window | create_new_group
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except Exception as exc:
        err_now = now_shanghai().isoformat()
        record["status"] = "failed"
        record["finished_at"] = err_now
        record["updated_at"] = err_now
        record["error"] = f"启动后台单因子研究子进程失败: {type(exc).__name__}: {exc}"
        _atomic_write_json(settings, path, record)
        raise

    _ACTIVE_PROCS[job_id] = proc
    try:
        _job_pid_path(settings, job_id).write_text(str(proc.pid), encoding="utf-8")
    except OSError:
        pass
    out = dict(record)
    out["pid"] = int(proc.pid)
    return out


def get_factor_study_job(settings: Settings, job_id: str) -> dict[str, Any]:
    """查询单个后台研究任务（支持单因子 fsjob_ 与多因子 mfjob_）状态、实时进度与结果摘要。"""
    _reap_finished_procs()
    jid = _validate_job_id(job_id)
    path = _job_json_path(settings, jid)
    if not path.is_file():
        raise FileNotFoundError(f"后台研究任务不存在: {jid}")
    return _reconcile_job_liveness(settings, jid, _read_json(path))


def list_research_jobs(
    settings: Settings,
    *,
    kind: str = "all",
    limit: int = 20,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """按创建时间降序列举后台研究任务清单（支持 kind='all' | 'single' | 'multifactor'）。"""
    _reap_finished_procs()
    if kind not in ("all", "single", "multifactor"):
        raise ValueError(f"kind 必须为 'all' / 'single' / 'multifactor': {kind!r}")
    if status is not None and status not in VALID_JOB_STATUSES:
        raise ValueError(f"无效任务状态过滤值: {status!r}")
    root = research_jobs_dir(settings)
    if not root.is_dir():
        return []
    cap = max(1, min(int(limit), 100))
    items: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json"), reverse=True):
        if path.name.startswith("."):
            continue
        jid = path.stem
        if not _SAFE_JOB_ID_RE.match(jid):
            continue
        try:
            rec = _reconcile_job_liveness(settings, jid, _read_json(path))
        except (OSError, ValueError):
            continue
        is_mf = _is_multifactor_record(jid, rec)
        if kind == "single" and is_mf:
            continue
        if kind == "multifactor" and not is_mf:
            continue
        if status is not None and rec.get("status") != status:
            continue
        items.append(rec)
    items.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("job_id") or "")), reverse=True)
    return items[:cap]


def list_factor_study_jobs(
    settings: Settings,
    *,
    limit: int = 20,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """按创建时间降序列举后台单因子研究任务清单。"""
    return list_research_jobs(settings, kind="single", limit=limit, status=status)


def list_multifactor_study_jobs(
    settings: Settings,
    *,
    limit: int = 20,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """按创建时间降序列举后台多因子研究任务清单。"""
    return list_research_jobs(settings, kind="multifactor", limit=limit, status=status)


def get_multifactor_study_job(settings: Settings, job_id: str) -> dict[str, Any]:
    """查询单个后台多因子研究任务状态、实时进度与结果摘要。"""
    return get_factor_study_job(settings, job_id)


def cancel_factor_study_job(
    settings: Settings,
    job_id: str,
    *,
    wait_timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """取消运行中的后台研究任务（支持单因子 fsjob_ 与多因子 mfjob_）。"""
    _reap_finished_procs()
    jid = _validate_job_id(job_id)
    path = _job_json_path(settings, jid)
    if not path.is_file():
        raise FileNotFoundError(f"后台研究任务不存在: {jid}")

    record = _reconcile_job_liveness(settings, jid, _read_json(path))
    if str(record.get("status") or "") in TERMINAL_JOB_STATUSES:
        out = dict(record)
        out["already_finished"] = True
        return out

    cancel_flag = _job_cancel_path(settings, jid)
    cancel_flag.parent.mkdir(parents=True, exist_ok=True)
    cancel_flag.write_text(now_shanghai().isoformat(), encoding="utf-8")

    proc = _ACTIVE_PROCS.pop(jid, None)
    pid = _read_job_pid(settings, jid, record)
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=max(0.1, float(wait_timeout_sec)))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
        except OSError:
            pass
    elif isinstance(pid, int) and pid > 0:
        _terminate_pid(pid, wait_timeout_sec=wait_timeout_sec)

    now_iso = now_shanghai().isoformat()
    latest = _read_json(path) if path.is_file() else record
    if str(latest.get("status") or "") not in TERMINAL_JOB_STATUSES:
        latest["status"] = "cancelled"
        latest["finished_at"] = now_iso
        latest["updated_at"] = now_iso
        latest["error"] = (
            "后台多因子研究任务已由用户取消"
            if _is_multifactor_record(jid, latest)
            else "后台单因子研究任务已由用户取消"
        )
        _atomic_write_json(settings, path, latest)
    out = dict(latest)
    out["already_finished"] = False
    return out


def cancel_multifactor_study_job(
    settings: Settings,
    job_id: str,
    *,
    wait_timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """取消运行中的后台多因子研究任务。"""
    return cancel_factor_study_job(settings, job_id, wait_timeout_sec=wait_timeout_sec)


def start_multifactor_study_job(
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
    worker_cmd: Sequence[str] | None = None,
) -> dict[str, Any]:
    """启动独立后台子进程运行多因子合成与消融研究（mfjob_...），立即返回 job_id。"""
    _reap_finished_procs()
    p_dict = primary_spec.to_dict() if hasattr(primary_spec, "to_dict") else dict(primary_spec)
    ab_dicts = [s.to_dict() if hasattr(s, "to_dict") else dict(s) for s in (ablation_specs or ())]
    scheme_id = str(p_dict.get("scheme_id") or "").strip()
    if not scheme_id:
        raise ValueError("primary_spec.scheme_id 不能为空")

    s_iso = parse_iso_date(start_date, "start_date").isoformat()
    e_iso = parse_iso_date(end_date, "end_date").isoformat() if end_date is not None else None
    tr_e_iso = parse_iso_date(train_end, "train_end").isoformat()
    va_e_iso = parse_iso_date(valid_end, "valid_end").isoformat()
    if s_iso >= tr_e_iso or tr_e_iso >= va_e_iso or (e_iso is not None and va_e_iso >= e_iso):
        raise ValueError(f"日期切分必须严格递增: {s_iso} < {tr_e_iso} < {va_e_iso} < {e_iso or 'latest'}")
    if backend not in ("auto", "rust", "python"):
        raise ValueError(f"backend 必须为 'auto' / 'rust' / 'python': {backend!r}")
    eff_cash_yuan: float | None = None
    if initial_cash_yuan is not None:
        if isinstance(initial_cash_yuan, bool) or not isinstance(initial_cash_yuan, (int, float)):
            raise ValueError(f"initial_cash_yuan 必须为正有限数值: {initial_cash_yuan!r}")
        eff_cash_yuan = float(initial_cash_yuan)
        if not math.isfinite(eff_cash_yuan) or eff_cash_yuan <= 0.0:
            raise ValueError(f"initial_cash_yuan 必须为正有限数值: {initial_cash_yuan!r}")

    job_id = _make_multifactor_job_id(scheme_id)
    now_iso = now_shanghai().isoformat()
    attach_list = (
        list(attach_datasets)
        if isinstance(attach_datasets, (list, tuple))
        else (attach_datasets if isinstance(attach_datasets, str) else None)
    )
    sw_serialized: list[list[str]] | None = None
    if stress_windows is not None:
        sw_serialized = []
        for item in stress_windows:
            if isinstance(item, Mapping):
                sw_serialized.append([str(item["name"]), str(item["start_date"]), str(item["end_date"])])
            else:
                sw_serialized.append([str(item[0]), str(item[1]), str(item[2])])

    record: dict[str, Any] = {
        "job_id": job_id,
        "job_kind": "multifactor",
        "status": "running",
        "scheme_id": scheme_id,
        "params": {
            "primary_spec": p_dict,
            "ablation_specs": ab_dicts,
            "start_date": s_iso,
            "end_date": e_iso,
            "train_end": tr_e_iso,
            "valid_end": va_e_iso,
            "top_n": int(top_n),
            "buffer_size": int(buffer_size),
            "max_per_industry": int(max_per_industry),
            "rebalance_freqs": [int(f) for f in rebalance_freqs],
            "execution_price_mode": str(execution_price_mode),
            "backend": backend,
            "initial_cash_yuan": eff_cash_yuan,
            "compare_uncapped_industry": bool(compare_uncapped_industry),
            "neighbor_top_ns": [int(k) for k in (neighbor_top_ns or ())],
            "stress_windows": sw_serialized,
            "attach_datasets": attach_list,
            "run_backtest": bool(run_backtest),
            "run_random_baseline": bool(run_random_baseline),
            "random_baseline_trials": int(random_baseline_trials),
            "save": bool(save or export_report),
            "export_report": bool(export_report),
        },
        "pid": None,
        "created_at": now_iso,
        "started_at": now_iso,
        "updated_at": now_iso,
        "finished_at": None,
        "progress": {
            "phase": "queued",
            "message": "后台多因子研究任务已启动",
            "pct": 0.0,
            "elapsed_sec": 0.0,
        },
        "study_id": None,
        "report_filename": None,
        "result": None,
        "error": None,
    }
    path = _job_json_path(settings, job_id)
    _atomic_write_json(settings, path, record)

    cmd = (
        [str(part) for part in worker_cmd]
        if worker_cmd is not None
        else [
            sys.executable,
            "-m",
            "research.jobs",
            "--root",
            str(settings.root),
            "--job-id",
            job_id,
        ]
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    popen_kwargs: dict[str, Any] = {
        "cwd": str(SOURCE_ROOT),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": env,
    }
    if os.name == "nt":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        create_new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        popen_kwargs["creationflags"] = create_no_window | create_new_group
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except Exception as exc:
        err_now = now_shanghai().isoformat()
        record["status"] = "failed"
        record["finished_at"] = err_now
        record["updated_at"] = err_now
        record["error"] = f"启动后台多因子研究子进程失败: {type(exc).__name__}: {exc}"
        _atomic_write_json(settings, path, record)
        raise

    _ACTIVE_PROCS[job_id] = proc
    try:
        _job_pid_path(settings, job_id).write_text(str(proc.pid), encoding="utf-8")
    except OSError:
        pass
    out = dict(record)
    out["pid"] = int(proc.pid)
    return out


def _refresh_portal_after_research_job(settings: Settings) -> None:
    """在后台单因子/多因子研究报告导出后，按同向依赖只读同步历史回测中心与根入口（不污染空白 reports/）。"""
    try:
        from backtest.metrics import list_backtest_results
        from report.backtest_report import export_backtest_hub
        from report.dashboard import DEFAULT_DASHBOARD_FILENAME, export_dashboard
        from report.factor_report import scan_factor_report_files
        from report.portal import export_root_portal
        from research.store import (
            collect_factor_index_inputs,
            list_multifactor_studies,
            research_reports_dir,
        )
        from strategies import discover_strategies

        backtests = list_backtest_results(settings)
        mf_studies = list_multifactor_studies(settings, limit=None)
        strategy_meta: dict[str, dict[str, Any]] = {}
        try:
            reg = discover_strategies(settings)
            for spec in reg.list_strategies():
                strategy_meta[spec.id] = {
                    "id": spec.id,
                    "name": spec.name,
                    "version": spec.version,
                    "visibility": spec.visibility,
                    "category": spec.category,
                    "description": spec.description,
                }
        except Exception:  # noqa: BLE001
            pass

        sf_stats: dict[str, Any] = {}
        try:
            reg_factors, studies = collect_factor_index_inputs(settings)
            tested_ids = {str(st.get("factor_id") or "") for st in studies if st.get("factor_id")}
            rep_map = scan_factor_report_files(research_reports_dir(settings))
            sf_stats = {
                "total_factors": len(reg_factors),
                "tested_count": len(tested_ids),
                "with_report_count": len(rep_map),
            }
        except Exception:  # noqa: BLE001
            pass

        export_backtest_hub(
            settings,
            backtests=backtests,
            multifactor_studies=mf_studies,
            strategy_meta=strategy_meta,
            factor_index_stats=sf_stats,
        )
        dash_file = settings.path("reports") / DEFAULT_DASHBOARD_FILENAME
        if dash_file.is_file():
            export_dashboard(settings, sync_account_reports=True)
        export_root_portal(
            settings,
            backtests=backtests,
            multifactor_studies=mf_studies,
            strategy_meta=strategy_meta,
            factor_index_stats=sf_stats,
        )
    except Exception:  # noqa: BLE001
        pass


def _run_multifactor_job_worker(
    settings: Settings,
    job_id: str,
    path: Path,
    cancel_flag: Path,
    record: dict[str, Any],
) -> int:
    from research.factor_lab import FactorStudyCancelledError
    from research.multifactor_lab import DEFAULT_STRESS_WINDOWS, run_multifactor_study

    def _cancel_check() -> bool:
        return cancel_flag.exists()

    def _progress_cb(evt: dict[str, Any]) -> None:
        if cancel_flag.exists():
            return
        record["progress"] = dict(evt)
        record["updated_at"] = now_shanghai().isoformat()
        _atomic_write_json(settings, path, record)

    try:
        p = dict(record.get("params") or {})
        raw_sw = p.get("stress_windows")
        eff_sw = (
            tuple((str(x[0]), str(x[1]), str(x[2])) for x in raw_sw)
            if raw_sw is not None
            else DEFAULT_STRESS_WINDOWS
        )
        res = run_multifactor_study(
            settings,
            p["primary_spec"],
            ablation_specs=p.get("ablation_specs") or (),
            start_date=str(p["start_date"]),
            end_date=str(p["end_date"]) if p.get("end_date") is not None else None,
            train_end=str(p["train_end"]),
            valid_end=str(p["valid_end"]),
            top_n=int(p.get("top_n", 50)),
            buffer_size=int(p.get("buffer_size", 150)),
            max_per_industry=int(p.get("max_per_industry", 10)),
            rebalance_freqs=tuple(int(f) for f in (p.get("rebalance_freqs") or (1, 5, 10, 20))),
            execution_price_mode=str(p.get("execution_price_mode") or "open"),
            backend=str(p.get("backend") or "auto"),
            initial_cash_yuan=p.get("initial_cash_yuan"),
            compare_uncapped_industry=bool(p.get("compare_uncapped_industry", True)),
            neighbor_top_ns=tuple(int(k) for k in (p.get("neighbor_top_ns") or ())),
            stress_windows=eff_sw,
            attach_datasets=p.get("attach_datasets"),
            run_backtest=bool(p.get("run_backtest", True)),
            run_random_baseline=bool(p.get("run_random_baseline", False)),
            random_baseline_trials=int(p.get("random_baseline_trials", 20)),
            progress_callback=_progress_cb,
            cancel_check=_cancel_check,
            save=bool(p.get("save", True)),
        )
        if cancel_flag.exists():
            raise FactorStudyCancelledError("后台多因子研究任务已取消")

        report_filename: str | None = None
        report_rel_path: str | None = None
        index_html_filename: str | None = None
        index_rel_path: str | None = None
        report_chat_summary: str | None = None
        if bool(p.get("export_report", True)):
            from report.multifactor_report import export_multifactor_report
            from report.site_nav import rel_href

            dest = allocate_multifactor_report_path(settings, res.study_id)
            exported = export_multifactor_report(
                settings,
                res.to_dict(),
                output_path=dest,
            )
            report_filename = exported.html_filename
            report_rel_path = (
                rel_href(settings.root, exported.html_path)
                or f"data/research/multifactor_reports/{report_filename}"
            )
            index_html_filename = exported.index_html_filename
            if exported.index_html_path is not None:
                index_rel_path = (
                    rel_href(settings.root, exported.index_html_path)
                    or (
                        f"data/research/multifactor_reports/{index_html_filename}"
                        if index_html_filename
                        else None
                    )
                )
            elif index_html_filename:
                index_rel_path = f"data/research/multifactor_reports/{index_html_filename}"
            report_chat_summary = exported.chat_summary
            _refresh_portal_after_research_job(settings)

        done_iso = now_shanghai().isoformat()
        record["status"] = "completed"
        record["study_id"] = res.study_id
        record["report_filename"] = report_filename
        record["index_html_filename"] = index_html_filename
        record["result"] = {
            "study_id": res.study_id,
            "scheme_id": res.scheme_id,
            "frozen_primary_scheme_id": res.frozen_primary_scheme_id,
            "frozen_primary_rebalance_days": res.frozen_primary_rebalance_days,
            "verdict": res.verdict,
            "verdict_label": res.verdict_label,
            "verdict_summary": res.verdict_summary,
            "n_trials": res.n_trials,
            "elapsed_sec": res.elapsed_sec,
            "report_filename": report_filename,
            "report_rel_path": report_rel_path,
            "index_html_filename": index_html_filename,
            "index_rel_path": index_rel_path,
            "summary_text": res.format_summary(),
            "report_chat_summary": report_chat_summary,
        }
        record["error"] = None
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        _atomic_write_json(settings, path, record)
        return 0
    except FactorStudyCancelledError as exc:
        done_iso = now_shanghai().isoformat()
        record["status"] = "cancelled"
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        record["error"] = str(exc) or "后台多因子研究任务已取消"
        _atomic_write_json(settings, path, record)
        return 0
    except Exception as exc:  # noqa: BLE001
        done_iso = now_shanghai().isoformat()
        record["status"] = "failed"
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        record["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_write_json(settings, path, record)
        return 1


def _run_job_worker(settings: Settings, job_id: str) -> int:
    jid = _validate_job_id(job_id)
    path = _job_json_path(settings, jid)
    cancel_flag = _job_cancel_path(settings, jid)
    if not path.is_file():
        return 2

    record = _read_json(path)
    if str(record.get("status") or "") == "cancelled" or cancel_flag.exists():
        now_iso = now_shanghai().isoformat()
        record["status"] = "cancelled"
        record["finished_at"] = record.get("finished_at") or now_iso
        record["updated_at"] = now_iso
        record["error"] = record.get("error") or "后台研究任务已取消"
        _atomic_write_json(settings, path, record)
        return 0

    now_iso = now_shanghai().isoformat()
    record["status"] = "running"
    record["pid"] = os.getpid()
    record["started_at"] = record.get("started_at") or now_iso
    record["updated_at"] = now_iso
    _atomic_write_json(settings, path, record)

    if _is_multifactor_record(jid, record):
        return _run_multifactor_job_worker(settings, jid, path, cancel_flag, record)

    from research.factor_lab import (
        DEFAULT_ANCHOR_FACTORS,
        BufferedBacktestSpec,
        FactorStudyCancelledError,
        PreprocessSpec,
        UniverseSpec,
        run_single_factor_study,
    )

    def _cancel_check() -> bool:
        return cancel_flag.exists()

    def _progress_cb(evt: dict[str, Any]) -> None:
        if cancel_flag.exists():
            return
        record["progress"] = dict(evt)
        record["updated_at"] = now_shanghai().isoformat()
        _atomic_write_json(settings, path, record)

    try:
        p = dict(record.get("params") or {})
        bt_spec = BufferedBacktestSpec(
            top_n=int(p.get("top_n", 50)),
            buffer_size=int(p.get("buffer_size", 150)),
            max_per_industry=int(p.get("max_per_industry", 0)),
            rebalance_every_n_days=int(p.get("rebalance_every_n_days", 1)),
            backend=str(p.get("backend") or "auto"),
        )
        compare_specs: list[BufferedBacktestSpec] = []
        if p.get("compare_top_n") is not None:
            c_top = int(p["compare_top_n"])
            c_buf = int(p.get("compare_buffer_size") or max(c_top * 3, c_top + 20))
            compare_specs.append(
                BufferedBacktestSpec(
                    top_n=c_top,
                    buffer_size=c_buf,
                    max_per_industry=bt_spec.max_per_industry,
                    rebalance_every_n_days=bt_spec.rebalance_every_n_days,
                    backend=bt_spec.backend,
                )
            )
        anchors = (
            tuple(p["anchor_factors"])
            if p.get("anchor_factors") is not None
            else DEFAULT_ANCHOR_FACTORS
        )
        res = run_single_factor_study(
            settings,
            str(record["factor_id"]),
            start_date=str(p["start_date"]),
            end_date=str(p["end_date"]) if p.get("end_date") is not None else None,
            train_end=str(p["train_end"]),
            valid_end=str(p["valid_end"]),
            preprocess=bool(p.get("preprocess", True)),
            universe_spec=UniverseSpec(),
            preprocess_spec=PreprocessSpec(),
            backtest_spec=bt_spec,
            attach_datasets=p.get("attach_datasets"),
            run_backtest=bool(p.get("run_backtest", True)),
            direction_override=p.get("direction_override"),
            anchor_factors=anchors,
            compare_backtest_specs=compare_specs,
            orth_against_anchors=bool(p.get("orth_against_anchors", False)),
            run_random_baseline=bool(p.get("run_random_baseline", False)),
            random_baseline_trials=int(p.get("random_baseline_trials", 20)),
            progress_callback=_progress_cb,
            cancel_check=_cancel_check,
            save=bool(p.get("save", True)),
        )
        if cancel_flag.exists():
            raise FactorStudyCancelledError("后台单因子研究任务已取消")

        report_filename: str | None = None
        report_rel_path: str | None = None
        index_html_filename: str | None = None
        index_rel_path: str | None = None
        report_chat_summary: str | None = None
        if bool(p.get("export_report", True)):
            from report.factor_report import export_factor_report
            from report.site_nav import rel_href

            compare_payloads = [
                load_factor_study(settings, str(cid))
                for cid in (p.get("compare_study_ids") or ())
                if str(cid).strip()
            ]
            dest = allocate_research_report_path(settings, res.study_id)
            exported = export_factor_report(
                settings,
                res.to_dict(),
                source_kind="study",
                compare_payloads=compare_payloads,
                output_path=dest,
            )
            report_filename = exported.html_filename
            report_rel_path = (
                rel_href(settings.root, exported.html_path)
                or f"data/research/reports/{report_filename}"
            )
            index_html_filename = exported.index_html_filename
            if exported.index_html_path is not None:
                index_rel_path = (
                    rel_href(settings.root, exported.index_html_path)
                    or (
                        f"data/research/reports/{index_html_filename}"
                        if index_html_filename
                        else None
                    )
                )
            elif index_html_filename:
                index_rel_path = f"data/research/reports/{index_html_filename}"
            report_chat_summary = exported.chat_summary
            _refresh_portal_after_research_job(settings)

        done_iso = now_shanghai().isoformat()
        record["status"] = "completed"
        record["study_id"] = res.study_id
        record["report_filename"] = report_filename
        record["index_html_filename"] = index_html_filename
        record["result"] = {
            "study_id": res.study_id,
            "factor_id": res.factor_id,
            "direction": res.direction,
            "verdict": res.verdict,
            "verdict_label": res.verdict_label,
            "verdict_summary": res.verdict_summary,
            "n_trials": res.n_trials,
            "elapsed_sec": res.elapsed_sec,
            "report_filename": report_filename,
            "report_rel_path": report_rel_path,
            "index_html_filename": index_html_filename,
            "index_rel_path": index_rel_path,
            "summary_text": res.format_summary(),
            "report_chat_summary": report_chat_summary,
        }
        record["error"] = None
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        _atomic_write_json(settings, path, record)
        return 0
    except FactorStudyCancelledError as exc:
        done_iso = now_shanghai().isoformat()
        record["status"] = "cancelled"
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        record["error"] = str(exc) or "后台单因子研究任务已取消"
        _atomic_write_json(settings, path, record)
        return 0
    except Exception as exc:  # noqa: BLE001
        done_iso = now_shanghai().isoformat()
        record["status"] = "failed"
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        record["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_write_json(settings, path, record)
        return 1


def _worker_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quant Local 后台单因子研究工作进程")
    parser.add_argument("--root", required=True, help="私人工作区目录")
    parser.add_argument("--job-id", required=True, help="后台研究任务 ID")
    args = parser.parse_args(list(argv) if argv is not None else None)
    settings = load_settings(args.root)
    return _run_job_worker(settings, args.job_id)


if __name__ == "__main__":
    raise SystemExit(_worker_main())
