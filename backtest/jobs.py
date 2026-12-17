"""纯标准库后台异步历史回测任务管理器（子进程隔离、原子 JSON 进度与 OS 级取消）。

设计约束：
- 仅使用 Python 标准库与 `core/` / `backtest/` 同向依赖（严禁导入 `entry/` 或顶层导入 `polars`）；
- 每个后台任务独立子进程执行，结束即释放全部内存，MCP 常驻服务端零内存滞留；
- 任务状态落盘于 `<private>/data/backtests/_jobs/<job_id>.json`（不污染 `backtests/*.json` 归档清单）。
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import date
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time as time_mod
from typing import Any, Sequence

from backtest.metrics import BacktestResult, backtests_dir
from core.config import SOURCE_ROOT, Settings, load_settings
from core.market import now_shanghai
from data.fields import parse_iso_date

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "cancelled"})
VALID_JOB_STATUSES = frozenset({"queued", "running", "completed", "failed", "cancelled"})

# 仅追踪当前进程启动且尚未回收的子进程，每次查询/启动/取消时即时清理已完成项
_ACTIVE_PROCS: dict[str, subprocess.Popen[Any]] = {}


def jobs_dir(settings: Settings) -> Path:
    """返回后台回测任务状态目录 `<private>/data/backtests/_jobs`。"""
    return backtests_dir(settings) / "_jobs"


def _validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not job_id.strip() or not _SAFE_JOB_ID_RE.match(job_id.strip()):
        raise ValueError(f"非法 job_id: {job_id!r}")
    return job_id.strip()


def _job_json_path(settings: Settings, job_id: str) -> Path:
    return jobs_dir(settings) / f"{_validate_job_id(job_id)}.json"


def _job_cancel_path(settings: Settings, job_id: str) -> Path:
    return jobs_dir(settings) / f"{_validate_job_id(job_id)}.cancel"


def _job_pid_path(settings: Settings, job_id: str) -> Path:
    return jobs_dir(settings) / f"{_validate_job_id(job_id)}.pid"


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


def _make_job_id(mode: str, strategy_id: str | None) -> str:
    ts = now_shanghai().strftime("%Y%m%d_%H%M%S")
    tag = strategy_id or mode or "backtest"
    safe_tag = re.sub(r"[^A-Za-z0-9_.\-]", "_", tag)[:36]
    return f"btjob_{safe_tag}_{ts}_{time_mod.time_ns() % 1_000_000:06d}"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        tmp.write_text(raw, encoding="utf-8")
        last_err: OSError | None = None
        for attempt in range(8):
            try:
                os.replace(tmp, path)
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
    except ProcessLookupError:
        return False
    except OSError:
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


def _format_backtest_result_summary(res: BacktestResult) -> dict[str, Any]:
    payload = res.to_dict()
    return {
        "backtest_id": payload["backtest_id"],
        "mode": payload["mode"],
        "backend": payload["backend"],
        "strategy_id": payload["strategy_id"],
        "strategy_version": payload["strategy_version"],
        "start_date": payload["start_date"],
        "end_date": payload["end_date"],
        "execution_price_mode": payload["execution_price_mode"],
        "universe_count": payload["universe_count"],
        "has_delisted_stocks": payload["has_delisted_stocks"],
        "delisted_symbol_count": payload["delisted_symbol_count"],
        "metrics": payload["metrics"],
        "benchmarks": payload.get("benchmarks") or [],
        "nav_points_count": len(payload["nav_series"]),
        "trades_count": len(payload["trades"]),
        "corporate_actions_count": len(payload["corporate_actions"]),
        "gap_count": len(payload["gaps"]),
        "gaps": payload["gaps"][:10],
        "coverage_warnings": payload["coverage_warnings"],
        "disclaimers": payload["disclaimers"],
        "timing_sec": payload["timing_sec"],
    }


def _reconcile_job_liveness(settings: Settings, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
    status = str(record.get("status") or "")
    if status in TERMINAL_JOB_STATUSES:
        return record
    pid = _read_job_pid(settings, job_id, record)
    if pid is not None and record.get("pid") is None:
        record["pid"] = pid
    if pid is not None and not _is_pid_alive(pid):
        # 二次重读避免与子进程临退出前原子写完成状态产生竞态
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
            record["error"] = record.get("error") or "后台回测任务已取消"
        else:
            record["status"] = "failed"
            record["error"] = record.get("error") or "后台回测子进程已退出（未写入完成状态）"
        record["finished_at"] = record.get("finished_at") or now_iso
        record["updated_at"] = now_iso
        _atomic_write_json(path, record)
    return record


def start_backtest_job(
    settings: Settings,
    *,
    mode: str,
    start_date: str | date,
    end_date: str | date,
    strategy_id: str | None = None,
    backend: str = "auto",
    execution_price_mode: str | None = None,
    rebalance_every_n_days: int | None = None,
    params: dict[str, Any] | None = None,
    carry_pending_sells: bool = True,
    financial_restatement_cooldown_days: int | None = None,
    max_daily_amount_participation_pct: float | None = None,
    build_rust: bool = False,
    save: bool = False,
    worker_cmd: Sequence[str] | None = None,
) -> dict[str, Any]:
    """启动一个独立子进程执行后台历史回测，并立即返回含 job_id 的状态字典。"""
    _reap_finished_procs()
    eff_mode = str(mode).strip()
    if eff_mode not in ("strategy", "panel"):
        raise ValueError(f"mode 必须为 'strategy' 或 'panel': {mode!r}")

    start_iso = parse_iso_date(start_date, "start_date").isoformat()
    end_iso = parse_iso_date(end_date, "end_date").isoformat()
    if start_iso > end_iso:
        raise ValueError(f"start_date ({start_iso}) 不能晚于 end_date ({end_iso})")

    eff_sid = strategy_id.strip() if isinstance(strategy_id, str) and strategy_id.strip() else None
    if eff_mode == "strategy" and not eff_sid:
        raise ValueError("strategy 模式下必须提供 strategy_id")

    if backend not in ("auto", "rust", "python"):
        raise ValueError(f"backend 必须为 'auto' / 'rust' / 'python': {backend!r}")
    if execution_price_mode is not None and execution_price_mode not in ("open", "close"):
        raise ValueError(f"execution_price_mode 必须为 'open' 或 'close': {execution_price_mode!r}")
    if rebalance_every_n_days is not None and (isinstance(rebalance_every_n_days, bool) or int(rebalance_every_n_days) < 1):
        raise ValueError(f"rebalance_every_n_days 必须为正整数: {rebalance_every_n_days!r}")
    if params is not None and not isinstance(params, dict):
        raise ValueError("params 必须为字典对象")
    if financial_restatement_cooldown_days is not None and (
        isinstance(financial_restatement_cooldown_days, bool)
        or not isinstance(financial_restatement_cooldown_days, int)
        or financial_restatement_cooldown_days < 0
    ):
        raise ValueError(
            f"financial_restatement_cooldown_days 必须为非负整数: {financial_restatement_cooldown_days!r}"
        )
    from ledger.account import validate_participation_pct

    eff_cap_pct = validate_participation_pct(max_daily_amount_participation_pct)

    job_id = _make_job_id(eff_mode, eff_sid)
    now_iso = now_shanghai().isoformat()
    record: dict[str, Any] = {
        "job_id": job_id,
        "status": "running",
        "mode": eff_mode,
        "strategy_id": eff_sid,
        "start_date": start_iso,
        "end_date": end_iso,
        "backend": backend,
        "execution_price_mode": execution_price_mode,
        "rebalance_every_n_days": int(rebalance_every_n_days) if rebalance_every_n_days is not None else None,
        "params": dict(params) if params else None,
        "carry_pending_sells": bool(carry_pending_sells),
        "financial_restatement_cooldown_days": (
            int(financial_restatement_cooldown_days)
            if financial_restatement_cooldown_days is not None
            else None
        ),
        "max_daily_amount_participation_pct": eff_cap_pct,
        "build_rust": bool(build_rust),
        "save": bool(save),
        "pid": None,
        "created_at": now_iso,
        "started_at": now_iso,
        "updated_at": now_iso,
        "finished_at": None,
        "progress": {
            "phase": "queued",
            "message": "后台回测任务已启动",
            "day_index": 0,
            "total_days": 0,
            "pct": 0.0,
            "current_date": None,
            "elapsed_sec": 0.0,
            "eta_sec": None,
        },
        "backtest_id": None,
        "result": None,
        "error": None,
    }
    path = _job_json_path(settings, job_id)
    _atomic_write_json(path, record)

    cmd = (
        [str(part) for part in worker_cmd]
        if worker_cmd is not None
        else [
            sys.executable,
            "-m",
            "backtest.jobs",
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
        record["error"] = f"启动后台回测子进程失败: {type(exc).__name__}: {exc}"
        _atomic_write_json(path, record)
        raise

    _ACTIVE_PROCS[job_id] = proc
    # PID 单独落 .pid 文件，避免与已启动子进程并发覆盖 <job_id>.json
    try:
        _job_pid_path(settings, job_id).write_text(str(proc.pid), encoding="utf-8")
    except OSError:
        pass
    out = dict(record)
    out["pid"] = int(proc.pid)
    return out


def get_backtest_job(settings: Settings, job_id: str) -> dict[str, Any]:
    """查询单个后台回测任务状态、实时进度与最终结果摘要。"""
    _reap_finished_procs()
    jid = _validate_job_id(job_id)
    path = _job_json_path(settings, jid)
    if not path.is_file():
        raise FileNotFoundError(f"后台回测任务不存在: {jid}")
    record = _read_json(path)
    return _reconcile_job_liveness(settings, jid, record)


def list_backtest_jobs(
    settings: Settings,
    *,
    limit: int = 20,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """按创建时间降序列举后台回测任务清单。"""
    _reap_finished_procs()
    if status is not None and status not in VALID_JOB_STATUSES:
        raise ValueError(f"无效任务状态过滤值: {status!r}（可选: {sorted(VALID_JOB_STATUSES)}）")
    root = jobs_dir(settings)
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
            rec = _read_json(path)
            rec = _reconcile_job_liveness(settings, jid, rec)
        except (OSError, ValueError):
            continue
        if status is not None and rec.get("status") != status:
            continue
        items.append(rec)
    items.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("job_id") or "")), reverse=True)
    return items[:cap]


def cancel_backtest_job(
    settings: Settings,
    job_id: str,
    *,
    wait_timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """取消运行中的后台回测任务（写入取消标记 + OS 级终止子进程并更新原子状态）。"""
    _reap_finished_procs()
    jid = _validate_job_id(job_id)
    path = _job_json_path(settings, jid)
    if not path.is_file():
        raise FileNotFoundError(f"后台回测任务不存在: {jid}")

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
        latest["error"] = "后台回测任务已由用户取消"
        _atomic_write_json(path, latest)
    out = dict(latest)
    out["already_finished"] = False
    return out


def _run_job_worker(settings: Settings, job_id: str) -> int:
    """后台回测子进程主逻辑：执行回测并持续原子写入实时进度与最终结果。"""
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
        record["error"] = record.get("error") or "后台回测任务已取消"
        _atomic_write_json(path, record)
        return 0

    now_iso = now_shanghai().isoformat()
    record["status"] = "running"
    record["pid"] = os.getpid()
    record["started_at"] = record.get("started_at") or now_iso
    record["updated_at"] = now_iso
    _atomic_write_json(path, record)

    from backtest.engine import (
        BacktestCancelledError,
        run_fast_strategy_backtest,
        run_strategy_backtest,
    )
    from backtest.rust_bridge import build_rust_kernel, is_rust_available

    last_write_t = 0.0
    last_phase = ""

    def _cancel_check() -> bool:
        return cancel_flag.exists()

    def _progress_cb(evt: dict[str, Any]) -> None:
        nonlocal last_write_t, last_phase
        if cancel_flag.exists():
            return
        phase = str(evt.get("phase") or "")
        now_t = time_mod.monotonic()
        if phase == last_phase and phase != "done" and (now_t - last_write_t) < 0.25:
            return
        last_phase = phase
        last_write_t = now_t
        record["progress"] = dict(evt)
        record["updated_at"] = now_shanghai().isoformat()
        _atomic_write_json(path, record)

    try:
        mode = str(record.get("mode") or "panel")
        start_date = str(record["start_date"])
        end_date = str(record["end_date"])
        strategy_id = record.get("strategy_id")
        backend = str(record.get("backend") or "auto")
        exec_mode = record.get("execution_price_mode")
        rebal_n = record.get("rebalance_every_n_days")
        params = record.get("params")
        carry_pending_sells = bool(record.get("carry_pending_sells", True))
        raw_rcd = record.get("financial_restatement_cooldown_days")
        restatement_cd = int(raw_rcd) if raw_rcd is not None else None
        raw_cap = record.get("max_daily_amount_participation_pct")
        cap_pct = float(raw_cap) if raw_cap is not None else None
        save = bool(record.get("save", False))
        build_rust = bool(record.get("build_rust", False))

        if mode == "strategy":
            res = run_strategy_backtest(
                settings,
                str(strategy_id),
                start_date,
                end_date,
                execution_price_mode=exec_mode,
                param_overrides=params,
                rebalance_every_n_days=int(rebal_n) if rebal_n is not None else 1,
                carry_pending_sells=carry_pending_sells,
                financial_restatement_cooldown_days=restatement_cd,
                max_daily_amount_participation_pct=cap_pct,
                save=save,
                progress_callback=_progress_cb,
                cancel_check=_cancel_check,
            )
        elif mode == "panel":
            if build_rust and not is_rust_available():
                build_rust_kernel(release=True)
            res = run_fast_strategy_backtest(
                settings,
                strategy_id=strategy_id,
                start_date=start_date,
                end_date=end_date,
                param_overrides=params,
                execution_price_mode=exec_mode,
                backend=backend,
                rebalance_every_n_days=int(rebal_n) if rebal_n is not None else None,
                carry_pending_sells=carry_pending_sells,
                financial_restatement_cooldown_days=restatement_cd,
                max_daily_amount_participation_pct=cap_pct,
                save=save,
                progress_callback=_progress_cb,
                cancel_check=_cancel_check,
            )
        else:
            raise ValueError(f"不支持的回测模式: {mode!r}")

        if cancel_flag.exists():
            raise BacktestCancelledError("后台回测任务已取消")

        summary = _format_backtest_result_summary(res)
        report_filename: str | None = None
        if save:
            from backtest.metrics import list_backtest_results
            from report.backtest_report import (
                export_backtest_hub,
                export_backtest_report,
                get_backtest_hub_provider,
            )
            from report.portal import export_root_portal
            from strategies import discover_strategies

            smeta: dict[str, Any] | None = None
            try:
                reg = discover_strategies(settings)
                if reg.has(res.strategy_id):
                    spec = reg.require(res.strategy_id)
                    smeta = {
                        "id": spec.id,
                        "name": spec.name,
                        "version": spec.version,
                        "visibility": spec.visibility,
                        "category": spec.category,
                        "family_id": spec.family_id,
                        "family_name": spec.family_name,
                        "family_desc": spec.family_desc,
                        "variant_label": spec.variant_label,
                        "is_extension": spec.is_extension,
                        "variant_order": spec.variant_order,
                        "factors": list(spec.factors),
                        "param_labels": dict(spec.param_labels),
                        "description": spec.description,
                        "pros": list(spec.pros),
                        "cons": list(spec.cons),
                        "regime_fit": list(spec.regime_fit),
                        "research_note": list(spec.research_note),
                    }
            except Exception:  # noqa: BLE001
                smeta = None

            all_bts = list_backtest_results(settings)
            stress_2x = None
            cur_s1 = res.fees.get("slippage_bps") if isinstance(res.fees, dict) else None
            if isinstance(cur_s1, (int, float)) and not isinstance(cur_s1, bool) and float(cur_s1) > 0.0:
                matches = [
                    b
                    for b in all_bts
                    if str(b.get("backtest_id") or "") != res.backtest_id
                    and str(b.get("strategy_id") or "") == res.strategy_id
                    and str(b.get("start_date") or "") == res.start_date
                    and str(b.get("end_date") or "") == res.end_date
                    and isinstance(b.get("slippage_bps"), (int, float))
                    and not isinstance(b.get("slippage_bps"), bool)
                    and float(b["slippage_bps"]) >= float(cur_s1) * 1.8
                ]
                if matches:
                    matches.sort(key=lambda x: str(x.get("generated_at") or ""), reverse=True)
                    stress_2x = matches[0]

            exported = export_backtest_report(
                settings,
                res.to_dict(),
                strategy_meta=smeta,
                stress_2x_summary=stress_2x,
                overwrite=True,
            )
            report_filename = exported.html_filename
            summary["report"] = {
                "backtest_id": exported.backtest_id,
                "category_code": exported.category_code,
                "html_filename": exported.html_filename,
                "report_rel_path": exported.report_rel_path
                or f"data/backtests/reports/{exported.html_filename}",
                "chat_summary": exported.chat_summary,
            }
            if get_backtest_hub_provider() is not None:
                export_backtest_hub(settings)
                export_root_portal(settings)

        done_iso = now_shanghai().isoformat()
        record["status"] = "completed"
        record["backtest_id"] = res.backtest_id
        record["report_filename"] = report_filename
        record["result"] = summary
        record["error"] = None
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        _atomic_write_json(path, record)
        return 0
    except BacktestCancelledError as exc:
        done_iso = now_shanghai().isoformat()
        record["status"] = "cancelled"
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        record["error"] = str(exc) or "后台回测任务已取消"
        _atomic_write_json(path, record)
        return 0
    except Exception as exc:  # noqa: BLE001
        done_iso = now_shanghai().isoformat()
        record["status"] = "failed"
        record["finished_at"] = done_iso
        record["updated_at"] = done_iso
        record["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_write_json(path, record)
        return 1


def _worker_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quant Local 后台回测任务工作进程")
    parser.add_argument("--root", required=True, help="私人工作区目录")
    parser.add_argument("--job-id", required=True, help="后台回测任务 ID")
    args = parser.parse_args(list(argv) if argv is not None else None)
    settings = load_settings(args.root)
    return _run_job_worker(settings, args.job_id)


if __name__ == "__main__":
    raise SystemExit(_worker_main())
