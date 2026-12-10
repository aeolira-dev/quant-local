"""隔离式研究存储层：硬路径隔离守卫、全量实验 SQLite 账本、不可变实验归档与候选草稿导出。

红线强制：
- 所有落盘严格限定于 `<private>/data/research/`；
- 代码层硬拦截任何企图写入 `factors/public/`、`strategies/public/`、`<private>/factors/`、
  `<private>/strategies/`、`<private>/runs/`、`<private>/accounts/` 等目录的行为；
- 纯标准库实现，零 polars 导入。
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time as time_mod
from typing import Any, Iterator

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI, now_shanghai
from factors.registry import FactorRegistryError, FactorSpec, discover_factors, validate_meta
from research.models import (
    FactorEvaluationResult,
    FactorHypothesis,
    MiningRunResult,
    ResearchError,
    ResearchIsolationError,
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_FACTOR_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_OOS_RISK_COLUMNS: tuple[tuple[str, str], ...] = (
    ("oos_1x_sharpe", "REAL"),
    ("oos_1x_calmar", "REAL"),
    ("oos_1x_mdd_pct", "REAL"),
    ("oos_1x_excess_mdd_pct", "REAL"),
    ("oos_1x_excess_calmar", "REAL"),
    ("oos_1x_underwater_days", "INTEGER"),
    ("oos_1x_ann_ret_pct", "REAL"),
    ("oos_1x_total_ret_pct", "REAL"),
    ("full_1x_ann_ret_pct", "REAL"),
    ("full_1x_total_ret_pct", "REAL"),
)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = int(val)
    except (TypeError, ValueError):
        return None
    return num


def _extract_oos_risk_fields(
    oos_1x: dict[str, Any] | None,
    oos_2x: dict[str, Any] | None,
    full_1x: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从 OOS 1x/2x 及 Full 1x 回测摘要字典提取风险与绝对收益索引列（兼容旧版 JSON 缺字段）。"""
    sharpe = _opt_float(oos_1x.get("sharpe_ratio")) if oos_1x else None
    mdd = _opt_float(oos_1x.get("max_drawdown_pct")) if oos_1x else None
    ex_mdd = _opt_float(oos_1x.get("excess_max_drawdown_pct")) if oos_1x else None
    calmar = _opt_float(oos_1x.get("calmar_ratio")) if oos_1x else None
    ann_ret = _opt_float(oos_1x.get("annualized_return_pct")) if oos_1x else None
    tot_ret = _opt_float(oos_1x.get("total_return_pct")) if oos_1x else None
    if calmar is None and oos_1x is not None:
        if ann_ret is not None and mdd is not None and mdd > 1e-9:
            calmar = round(ann_ret / mdd, 4)
    ex_calmar = _opt_float(oos_1x.get("excess_calmar_ratio")) if oos_1x else None
    if ex_calmar is None and oos_1x is not None:
        ex_ann = _opt_float(oos_1x.get("excess_annualized_return_pct"))
        if ex_ann is not None and ex_mdd is not None and ex_mdd > 1e-9:
            ex_calmar = round(ex_ann / ex_mdd, 4)
    uw_days = _opt_int(oos_1x.get("max_underwater_days")) if oos_1x else None
    oos_2x_ir = _opt_float(oos_2x.get("information_ratio")) if oos_2x else None
    full_ann_ret = _opt_float(full_1x.get("annualized_return_pct")) if full_1x else None
    full_tot_ret = _opt_float(full_1x.get("total_return_pct")) if full_1x else None
    return {
        "oos_1x_sharpe": sharpe,
        "oos_1x_calmar": calmar,
        "oos_1x_mdd_pct": mdd,
        "oos_1x_excess_mdd_pct": ex_mdd,
        "oos_1x_excess_calmar": ex_calmar,
        "oos_1x_underwater_days": uw_days,
        "oos_2x_ir": oos_2x_ir,
        "oos_1x_ann_ret_pct": ann_ret,
        "oos_1x_total_ret_pct": tot_ret,
        "full_1x_ann_ret_pct": full_ann_ret,
        "full_1x_total_ret_pct": full_tot_ret,
    }


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    a = path_a.expanduser().resolve()
    b = path_b.expanduser().resolve()
    return a == b or a in b.parents or b in a.parents


def _validate_safe_id(raw: str, name: str) -> str:
    if (
        not isinstance(raw, str)
        or not raw.strip()
        or ".." in raw
        or "/" in raw
        or "\\" in raw
        or not _SAFE_ID_RE.match(raw)
    ):
        raise ResearchIsolationError(f"非法的 {name}: {raw!r}")
    return raw


def research_root(settings: Settings) -> Path:
    """返回隔离研究根目录 `<private>/data/research/`（绝不触碰源码仓或其他业务目录）。"""
    root = (settings.path("data") / "research").expanduser().resolve()
    if _paths_overlap(root, SOURCE_ROOT):
        raise ResearchIsolationError(f"研究目录严禁与源码仓库重叠: {root}")
    return root


def experiments_db_path(settings: Settings) -> Path:
    """返回全量实验 SQLite 账本路径 `<private>/data/research/experiments.sqlite`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "experiments.sqlite")


def experiments_dir(settings: Settings) -> Path:
    """返回不可变实验目录 `<private>/data/research/experiments/`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "experiments")


def candidates_dir(settings: Settings) -> Path:
    """返回人类可审阅候选因子草稿目录 `<private>/data/research/candidates/`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "candidates")


def arenas_dir(settings: Settings) -> Path:
    """返回同场赛马对照报告目录 `<private>/data/research/arenas/`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "arenas")


def factor_studies_dir(settings: Settings) -> Path:
    """返回单因子七步研究档案目录 `<private>/data/research/factor_studies/`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "factor_studies")


def research_reports_dir(settings: Settings) -> Path:
    """返回隔离式单因子复盘 HTML 报告目录 `<private>/data/research/reports/`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "reports")


def research_jobs_dir(settings: Settings) -> Path:
    """返回后台研究任务状态目录 `<private>/data/research/_jobs/`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "_jobs")


def multifactor_studies_dir(settings: Settings) -> Path:
    """返回多因子合成研究档案目录 `<private>/data/research/multifactor_studies/`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "multifactor_studies")


def multifactor_reports_dir(settings: Settings) -> Path:
    """返回隔离式多因子复盘 HTML 报告目录 `<private>/data/research/multifactor_reports/`。"""
    return assert_isolated_research_path(settings, research_root(settings) / "multifactor_reports")


def assert_isolated_research_path(settings: Settings, target: str | Path) -> Path:
    """代码级硬隔离守卫：确保任何写入路径严格位于 `<private>/data/research/` 内。

    明确禁止触碰：
    - 公开源码仓库任意路径（含 `factors/public/`、`strategies/public/`）；
    - `<private>/factors/`、`<private>/strategies/`、`<private>/runs/`、`<private>/accounts/`、
      `<private>/reports/`、`<private>/data/history/`、`<private>/data/backtests/`、`<private>/data/cache/`。
    """
    allowed_root = research_root(settings)
    resolved = Path(target).expanduser().resolve()

    if _paths_overlap(resolved, SOURCE_ROOT):
        raise ResearchIsolationError(
            f"隔离红线拦截：严禁向源码仓库写入研究产物（目标: {resolved.name}）"
        )

    forbidden_dirs = (
        settings.path("factors"),
        settings.path("strategies"),
        settings.path("runs"),
        settings.path("accounts"),
        settings.path("reports"),
        settings.path("data") / "history",
        settings.path("data") / "backtests",
        settings.path("data") / "cache",
        settings.path("data") / "news",
        settings.path("data") / "channels",
    )
    for forbidden in forbidden_dirs:
        if _paths_overlap(resolved, forbidden):
            raise ResearchIsolationError(
                f"隔离红线拦截：严禁自动写入受保护目录 {forbidden.name}/"
            )

    if resolved != allowed_root and allowed_root not in resolved.parents:
        raise ResearchIsolationError(
            "隔离红线拦截：研究模块写入路径必须严格位于 <private>/data/research/ 之内"
        )
    return resolved


def make_experiment_id(factor_id: str) -> str:
    """生成唯一、文件名安全的实验归档 ID。"""
    safe_fid = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(factor_id))[:48]
    ts = now_shanghai().strftime("%Y%m%d_%H%M%S")
    return f"exp_{safe_fid}_{ts}_{time_mod.time_ns() % 1_000_000:06d}"


def make_mining_run_id() -> str:
    """生成唯一、文件名安全的挖掘会话 ID。"""
    ts = now_shanghai().strftime("%Y%m%d_%H%M%S")
    return f"mine_{ts}_{time_mod.time_ns() % 1_000_000:06d}"


def make_arena_id(kind: str) -> str:
    """生成唯一、文件名安全的同场赛马报告 ID。"""
    safe_kind = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(kind))[:24]
    ts = now_shanghai().strftime("%Y%m%d_%H%M%S")
    return f"arena_{safe_kind}_{ts}_{time_mod.time_ns() % 1_000_000:06d}"


def _connect(settings: Settings) -> sqlite3.Connection:
    db_file = experiments_db_path(settings)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS mining_runs ("
                "run_id TEXT PRIMARY KEY, "
                "started_at TEXT NOT NULL, "
                "finished_at TEXT NOT NULL, "
                "elapsed_sec REAL NOT NULL, "
                "forward_horizon INTEGER NOT NULL, "
                "embargo_days INTEGER NOT NULL, "
                "train_start TEXT NOT NULL, "
                "train_end TEXT NOT NULL, "
                "valid_start TEXT NOT NULL, "
                "valid_end TEXT NOT NULL, "
                "test_start TEXT NOT NULL, "
                "test_end TEXT NOT NULL, "
                "total_trials INTEGER NOT NULL, "
                "passed_count INTEGER NOT NULL, "
                "rejected_count INTEGER NOT NULL, "
                "error_count INTEGER NOT NULL, "
                "summary_json TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS experiments ("
                "experiment_id TEXT PRIMARY KEY, "
                "run_id TEXT, "
                "factor_id TEXT NOT NULL, "
                "name TEXT NOT NULL, "
                "hypothesis TEXT NOT NULL, "
                "formula_desc TEXT NOT NULL, "
                "status TEXT NOT NULL, "
                "passed INTEGER NOT NULL, "
                "n_trials INTEGER NOT NULL, "
                "direction INTEGER NOT NULL, "
                "train_rank_ic REAL, "
                "valid_rank_ic REAL, "
                "test_rank_ic REAL, "
                "test_icir REAL, "
                "test_t_stat REAL, "
                "adjusted_p_value REAL, "
                "test_monotonicity REAL, "
                "test_coverage REAL, "
                "max_abs_corr_with_existing REAL, "
                "oos_net_return_pct REAL, "
                "oos_excess_return_pct REAL, "
                "rejection_reasons_json TEXT NOT NULL, "
                "draft_path TEXT, "
                "artifact_rel_path TEXT NOT NULL, "
                "evaluated_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiments_factor_id ON experiments (factor_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiments_run_id ON experiments (run_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments (status)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS factor_studies ("
                "study_id TEXT PRIMARY KEY, "
                "factor_id TEXT NOT NULL, "
                "factor_name TEXT NOT NULL, "
                "evaluated_col TEXT NOT NULL, "
                "direction INTEGER NOT NULL, "
                "preprocessed INTEGER NOT NULL, "
                "verdict TEXT NOT NULL, "
                "passed INTEGER NOT NULL, "
                "n_trials INTEGER NOT NULL, "
                "train_start TEXT NOT NULL, "
                "train_end TEXT NOT NULL, "
                "valid_start TEXT NOT NULL, "
                "valid_end TEXT NOT NULL, "
                "test_start TEXT NOT NULL, "
                "test_end TEXT NOT NULL, "
                "test_rank_ic REAL, "
                "test_icir REAL, "
                "test_t_nw REAL, "
                "test_monotonicity_5 REAL, "
                "oos_1x_excess_ann_pct REAL, "
                "oos_1x_ir REAL, "
                "oos_2x_excess_ann_pct REAL, "
                "oos_2x_ir REAL, "
                "oos_1x_turnover_pct REAL, "
                "oos_1x_sharpe REAL, "
                "oos_1x_calmar REAL, "
                "oos_1x_mdd_pct REAL, "
                "oos_1x_excess_mdd_pct REAL, "
                "oos_1x_excess_calmar REAL, "
                "oos_1x_underwater_days INTEGER, "
                "oos_1x_ann_ret_pct REAL, "
                "oos_1x_total_ret_pct REAL, "
                "full_1x_ann_ret_pct REAL, "
                "full_1x_total_ret_pct REAL, "
                "max_abs_corr_with_anchors REAL, "
                "most_correlated_factor TEXT, "
                "artifact_rel_path TEXT NOT NULL, "
                "created_at TEXT NOT NULL, "
                "elapsed_sec REAL NOT NULL)"
            )
            fs_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(factor_studies)").fetchall()
            }
            if "oos_2x_ir" not in fs_cols:
                conn.execute("ALTER TABLE factor_studies ADD COLUMN oos_2x_ir REAL")
            for col_name, col_type in _OOS_RISK_COLUMNS:
                if col_name not in fs_cols:
                    conn.execute(f"ALTER TABLE factor_studies ADD COLUMN {col_name} {col_type}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_factor_studies_factor_id ON factor_studies (factor_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_factor_studies_verdict ON factor_studies (verdict)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_factor_studies_created_at ON factor_studies (created_at)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS multifactor_studies ("
                "study_id TEXT PRIMARY KEY, "
                "scheme_id TEXT NOT NULL, "
                "scheme_name TEXT NOT NULL, "
                "stage TEXT NOT NULL, "
                "scoring_method TEXT NOT NULL, "
                "components_json TEXT NOT NULL, "
                "top_n INTEGER NOT NULL, "
                "buffer_size INTEGER NOT NULL, "
                "rebalance_every_n_days INTEGER NOT NULL, "
                "max_per_industry INTEGER NOT NULL, "
                "is_frozen_primary INTEGER NOT NULL, "
                "verdict TEXT NOT NULL, "
                "passed INTEGER NOT NULL, "
                "n_trials INTEGER NOT NULL, "
                "train_start TEXT NOT NULL, "
                "train_end TEXT NOT NULL, "
                "valid_start TEXT NOT NULL, "
                "valid_end TEXT NOT NULL, "
                "test_start TEXT NOT NULL, "
                "test_end TEXT NOT NULL, "
                "test_rank_ic REAL, "
                "test_icir REAL, "
                "test_t_nw REAL, "
                "test_monotonicity_5 REAL, "
                "is_2x_excess_ann_pct REAL, "
                "is_2x_ir REAL, "
                "oos_1x_excess_ann_pct REAL, "
                "oos_1x_ir REAL, "
                "oos_2x_excess_ann_pct REAL, "
                "oos_2x_ir REAL, "
                "oos_bilateral_turnover_pct REAL, "
                "mean_top1_industry_pct REAL, "
                "oos_1x_sharpe REAL, "
                "oos_1x_calmar REAL, "
                "oos_1x_mdd_pct REAL, "
                "oos_1x_excess_mdd_pct REAL, "
                "oos_1x_excess_calmar REAL, "
                "oos_1x_underwater_days INTEGER, "
                "oos_1x_ann_ret_pct REAL, "
                "oos_1x_total_ret_pct REAL, "
                "full_1x_ann_ret_pct REAL, "
                "full_1x_total_ret_pct REAL, "
                "artifact_rel_path TEXT NOT NULL, "
                "created_at TEXT NOT NULL, "
                "elapsed_sec REAL NOT NULL)"
            )
            mf_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(multifactor_studies)").fetchall()
            }
            for col_name, col_type in _OOS_RISK_COLUMNS:
                if col_name not in mf_cols:
                    conn.execute(f"ALTER TABLE multifactor_studies ADD COLUMN {col_name} {col_type}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_multifactor_studies_scheme_id ON multifactor_studies (scheme_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_multifactor_studies_stage ON multifactor_studies (stage)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_multifactor_studies_verdict ON multifactor_studies (verdict)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_multifactor_studies_created_at ON multifactor_studies (created_at)"
            )
    except Exception:
        conn.close()
        raise
    return conn


@contextmanager
def _db_session(settings: Settings) -> Iterator[sqlite3.Connection]:
    """带事务提交/回滚及强制 `conn.close()` 的 SQLite 会话上下文（防止 Windows 文件锁与 ResourceWarning）。"""
    conn = _connect(settings)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _atomic_write_text(settings: Settings, target: Path, content: str) -> Path:
    dest = assert_isolated_research_path(settings, target)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    assert_isolated_research_path(settings, tmp)
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dest


def save_experiment(
    settings: Settings,
    result: FactorEvaluationResult,
    *,
    run_id: str | None = None,
) -> Path:
    """不可变记录单次实验（含全部失败、覆盖不足、相关性过高、OOS 淘汰记录）。

    同时写入：
    1. `<private>/data/research/experiments/<exp_id>/result.json`（排他创建，绝不覆盖既有档案）；
    2. `<private>/data/research/experiments.sqlite` `experiments` 表。
    """
    exp_id = _validate_safe_id(result.experiment_id, "experiment_id")
    if run_id is not None:
        _validate_safe_id(run_id, "run_id")

    exp_folder = assert_isolated_research_path(settings, experiments_dir(settings) / exp_id)
    artifact_file = assert_isolated_research_path(settings, exp_folder / "result.json")
    exp_folder.mkdir(parents=True, exist_ok=True)

    payload_text = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    try:
        with open(artifact_file, "x", encoding="utf-8") as fp:
            fp.write(payload_text)
    except FileExistsError as exc:
        raise ResearchError(f"实验归档 {exp_id} 已存在，不可变留痕禁止原地覆盖") from exc

    rel_path = f"experiments/{exp_id}/result.json"
    tr = result.train_metrics
    va = result.valid_metrics
    te = result.test_metrics
    bt = result.oos_backtest
    eval_iso = (
        result.evaluated_at.isoformat()
        if result.evaluated_at.tzinfo is not None
        else result.evaluated_at.replace(tzinfo=SHANGHAI).isoformat()
    )

    try:
        with _db_session(settings) as conn:
            conn.execute(
                "INSERT INTO experiments ("
                "experiment_id, run_id, factor_id, name, hypothesis, formula_desc, status, passed, "
                "n_trials, direction, train_rank_ic, valid_rank_ic, test_rank_ic, test_icir, "
                "test_t_stat, adjusted_p_value, test_monotonicity, test_coverage, "
                "max_abs_corr_with_existing, oos_net_return_pct, oos_excess_return_pct, "
                "rejection_reasons_json, draft_path, artifact_rel_path, evaluated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    exp_id,
                    run_id,
                    result.factor_id,
                    result.name,
                    result.hypothesis,
                    result.formula_desc,
                    result.status,
                    1 if result.passed else 0,
                    result.n_trials,
                    result.direction,
                    tr.rank_ic_mean if tr else None,
                    va.rank_ic_mean if va else None,
                    te.rank_ic_mean if te else None,
                    te.icir if te else None,
                    te.rank_ic_t_stat if te else None,
                    result.adjusted_p_value,
                    te.directional_monotonicity if te else None,
                    te.coverage_ratio if te else None,
                    result.max_abs_corr_with_existing,
                    bt.total_return_pct if bt else None,
                    bt.excess_return_pct if bt else None,
                    json.dumps(result.rejection_reasons, ensure_ascii=False),
                    result.draft_path,
                    rel_path,
                    eval_iso,
                ),
            )
    except Exception:
        try:
            artifact_file.unlink()
            if not any(exp_folder.iterdir()):
                exp_folder.rmdir()
        except OSError:
            pass
        raise

    return artifact_file


def save_mining_run(settings: Settings, run_result: MiningRunResult) -> Path:
    """持久化整轮挖掘运行摘要至 `experiments.sqlite` 与 `experiments/<run_id>/run_summary.json`。"""
    run_id = _validate_safe_id(run_result.run_id, "run_id")
    run_dir = assert_isolated_research_path(settings, experiments_dir(settings) / run_id)
    summary_file = assert_isolated_research_path(settings, run_dir / "run_summary.json")
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = run_result.to_dict()
    summary_text = json.dumps(summary_payload, ensure_ascii=False, indent=2)
    try:
        with open(summary_file, "x", encoding="utf-8") as fp:
            fp.write(summary_text)
    except FileExistsError as exc:
        raise ResearchError(f"挖掘会话归档 {run_id} 已存在，禁止覆盖") from exc

    sp = run_result.split
    started_iso = (
        run_result.started_at.isoformat()
        if run_result.started_at.tzinfo is not None
        else run_result.started_at.replace(tzinfo=SHANGHAI).isoformat()
    )
    finished_iso = (
        run_result.finished_at.isoformat()
        if run_result.finished_at.tzinfo is not None
        else run_result.finished_at.replace(tzinfo=SHANGHAI).isoformat()
    )
    compact_summary = {
        "run_id": run_id,
        "total_trials": run_result.total_trials,
        "passed_count": run_result.passed_count,
        "rejected_count": run_result.rejected_count,
        "error_count": run_result.error_count,
        "passed_factor_ids": list(run_result.passed_factor_ids),
        "draft_files": list(run_result.draft_files),
        "coverage_warnings": list(run_result.coverage_warnings),
    }
    try:
        with _db_session(settings) as conn:
            conn.execute(
                "INSERT INTO mining_runs ("
                "run_id, started_at, finished_at, elapsed_sec, forward_horizon, embargo_days, "
                "train_start, train_end, valid_start, valid_end, test_start, test_end, "
                "total_trials, passed_count, rejected_count, error_count, summary_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    started_iso,
                    finished_iso,
                    run_result.elapsed_sec,
                    sp.forward_horizon,
                    sp.embargo_days,
                    sp.train.start_date,
                    sp.train.end_date,
                    sp.valid.start_date,
                    sp.valid.end_date,
                    sp.test.start_date,
                    sp.test.end_date,
                    run_result.total_trials,
                    run_result.passed_count,
                    run_result.rejected_count,
                    run_result.error_count,
                    json.dumps(compact_summary, ensure_ascii=False),
                ),
            )
    except Exception:
        try:
            summary_file.unlink()
            if not any(run_dir.iterdir()):
                run_dir.rmdir()
        except OSError:
            pass
        raise
    return summary_file


def list_experiments(
    settings: Settings,
    *,
    run_id: str | None = None,
    status: str | None = None,
    factor_id: str | None = None,
) -> list[dict[str, Any]]:
    """查询 `<private>/data/research/experiments.sqlite` 中记录的全部实验（含全部失败记录）。"""
    db_file = experiments_db_path(settings)
    if not db_file.is_file():
        return []
    clauses: list[str] = []
    args: list[Any] = []
    if run_id is not None:
        clauses.append("run_id = ?")
        args.append(run_id)
    if status is not None:
        clauses.append("status = ?")
        args.append(status)
    if factor_id is not None:
        clauses.append("factor_id = ?")
        args.append(factor_id)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _db_session(settings) as conn:
        rows = conn.execute(
            f"SELECT * FROM experiments {where_sql} ORDER BY evaluated_at DESC, experiment_id DESC",
            tuple(args),
        ).fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "experiment_id": str(r["experiment_id"]),
                "run_id": r["run_id"],
                "factor_id": str(r["factor_id"]),
                "name": str(r["name"]),
                "hypothesis": str(r["hypothesis"]),
                "formula_desc": str(r["formula_desc"]),
                "status": str(r["status"]),
                "passed": bool(r["passed"]),
                "n_trials": int(r["n_trials"]),
                "direction": int(r["direction"]),
                "train_rank_ic": r["train_rank_ic"],
                "valid_rank_ic": r["valid_rank_ic"],
                "test_rank_ic": r["test_rank_ic"],
                "test_icir": r["test_icir"],
                "test_t_stat": r["test_t_stat"],
                "adjusted_p_value": r["adjusted_p_value"],
                "test_monotonicity": r["test_monotonicity"],
                "test_coverage": r["test_coverage"],
                "max_abs_corr_with_existing": r["max_abs_corr_with_existing"],
                "oos_net_return_pct": r["oos_net_return_pct"],
                "oos_excess_return_pct": r["oos_excess_return_pct"],
                "rejection_reasons": json.loads(str(r["rejection_reasons_json"])),
                "draft_path": r["draft_path"],
                "artifact_rel_path": str(r["artifact_rel_path"]),
                "evaluated_at": str(r["evaluated_at"]),
            }
        )
    return out


def load_experiment(settings: Settings, experiment_id: str) -> FactorEvaluationResult:
    """只读加载单条不可变实验归档。"""
    exp_id = _validate_safe_id(experiment_id, "experiment_id")
    artifact = assert_isolated_research_path(settings, experiments_dir(settings) / exp_id / "result.json")
    if not artifact.is_file():
        raise ResearchError(f"实验归档不存在: {exp_id}")
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    return FactorEvaluationResult.from_dict(payload)


def list_mining_runs(settings: Settings) -> list[dict[str, Any]]:
    """查询全部历史挖掘会话摘要。"""
    db_file = experiments_db_path(settings)
    if not db_file.is_file():
        return []
    with _db_session(settings) as conn:
        rows = conn.execute(
            "SELECT * FROM mining_runs ORDER BY started_at DESC, run_id DESC"
        ).fetchall()
    return [
        {
            "run_id": str(r["run_id"]),
            "started_at": str(r["started_at"]),
            "finished_at": str(r["finished_at"]),
            "elapsed_sec": float(r["elapsed_sec"]),
            "forward_horizon": int(r["forward_horizon"]),
            "embargo_days": int(r["embargo_days"]),
            "train_start": str(r["train_start"]),
            "train_end": str(r["train_end"]),
            "valid_start": str(r["valid_start"]),
            "valid_end": str(r["valid_end"]),
            "test_start": str(r["test_start"]),
            "test_end": str(r["test_end"]),
            "total_trials": int(r["total_trials"]),
            "passed_count": int(r["passed_count"]),
            "rejected_count": int(r["rejected_count"]),
            "error_count": int(r["error_count"]),
            "summary": json.loads(str(r["summary_json"])),
        }
        for r in rows
    ]


def validate_factor_draft_source(code_text: str, source_path: Path) -> FactorSpec:
    """加载候选因子草稿源码并通过 `factors.registry.validate_meta` 强制校验 private 契约。"""
    prev_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    mod_name = f"_quant_research_draft_{source_path.stem}_{time_mod.time_ns()}"
    try:
        spec = importlib.util.spec_from_loader(mod_name, loader=None, origin=str(source_path))
        if spec is None:
            raise ResearchError(f"无法为候选草稿构建模块规范: {source_path.name}")
        module = importlib.util.module_from_spec(spec)
        module.__file__ = str(source_path)
        sys.modules[mod_name] = module
        exec(compile(code_text, str(source_path), "exec"), module.__dict__)
        if not hasattr(module, "META"):
            raise ResearchError(f"候选草稿缺少 META 定义: {source_path.name}")
        if not hasattr(module, "compute"):
            raise ResearchError(f"候选草稿缺少 compute(ctx, universe) 函数: {source_path.name}")
        return validate_meta(
            module.META,
            module.compute,
            expected_visibility="private",
            source_path=source_path,
        )
    except FactorRegistryError as exc:
        raise ResearchError(f"候选因子草稿未通过 validate_meta 校验: {exc}") from exc
    except ResearchError:
        raise
    except Exception as exc:
        raise ResearchError(f"候选因子草稿语法或加载校验失败 ({source_path.name}): {exc}") from exc
    finally:
        sys.modules.pop(mod_name, None)
        sys.dont_write_bytecode = prev_bytecode


def export_candidate_factor_draft(
    settings: Settings,
    hypothesis: FactorHypothesis,
    evaluation: FactorEvaluationResult,
    code_text: str,
) -> tuple[Path, FactorSpec]:
    """将通过 OOS 闸门的候选因子导出为人类可审阅的独立 Python 草稿。

    强制落盘于 `<private>/data/research/candidates/<factor_id>.py`，
    导出前通过 `validate_meta(..., expected_visibility="private")` 校验，
    严禁写入 `factors/public/` 或 `<private>/factors/`。
    """
    if not evaluation.passed:
        raise ResearchError(f"候选因子 {hypothesis.factor_id} 未通过 OOS 闸门，禁止导出为候选草稿")
    fid = hypothesis.factor_id
    if not isinstance(fid, str) or not _FACTOR_ID_RE.match(fid):
        raise ResearchIsolationError(f"非法候选因子 id: {fid!r}")

    dest = assert_isolated_research_path(settings, candidates_dir(settings) / f"{fid}.py")
    spec = validate_factor_draft_source(code_text, dest)
    if spec.id != fid:
        raise ResearchError(f"草稿 META.id ({spec.id}) 与目标 factor_id ({fid}) 不一致")
    if spec.visibility != "private":
        raise ResearchIsolationError("候选因子草稿必须显式声明 visibility='private'")

    _atomic_write_text(settings, dest, code_text)
    return dest, spec


def save_arena_report(settings: Settings, arena_id: str, payload: dict[str, Any]) -> Path:
    """将已脱敏同场赛马对照报告原子落盘至 `<private>/data/research/arenas/<arena_id>.json`。"""
    aid = _validate_safe_id(arena_id, "arena_id")
    dest = assert_isolated_research_path(settings, arenas_dir(settings) / f"{aid}.json")
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    return _atomic_write_text(settings, dest, text)


def list_arena_reports(settings: Settings) -> list[dict[str, Any]]:
    """列举 `<private>/data/research/arenas/` 下的同场赛马归档摘要。"""
    root = arenas_dir(settings)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            out.append(
                {
                    "arena_id": data.get("arena_id", path.stem),
                    "arena_type": data.get("arena_type"),
                    "generated_at": data.get("generated_at"),
                    "start_date": data.get("start_date"),
                    "end_date": data.get("end_date"),
                    "participants_count": len(data.get("participants") or []),
                }
            )
        except (OSError, ValueError):
            continue
    return out


def _extract_study_index_fields(payload: dict[str, Any], rel_path: str) -> dict[str, Any]:
    """从单因子研究 JSON 字典提取索引摘要字段（兼容旧版无定性字段 JSON）。"""
    study_id = str(payload.get("study_id") or "")
    factor_id = str(payload.get("factor_id") or "")
    meta = payload.get("factor_meta") if isinstance(payload.get("factor_meta"), dict) else {}
    factor_name = str(meta.get("name") or factor_id)
    evaluated_col = str(payload.get("evaluated_col") or factor_id)
    direction = int(payload.get("direction") or 1)
    preprocessed = bool(payload.get("preprocessed", True))
    verdict = str(payload.get("verdict") or "unrated")
    passed = verdict == "pass"
    n_trials = max(1, int(payload.get("n_trials") or 1))

    split = payload.get("split") if isinstance(payload.get("split"), dict) else {}
    tr = split.get("train") if isinstance(split.get("train"), dict) else {}
    va = split.get("valid") if isinstance(split.get("valid"), dict) else {}
    te = split.get("test") if isinstance(split.get("test"), dict) else {}

    # 优先取 Test 窗口主持有期（默认 20，否则最后一点）的 RankIC / ICIR / t_nw
    ic_decay = payload.get("ic_decay_by_split") if isinstance(payload.get("ic_decay_by_split"), dict) else {}
    te_dec = ic_decay.get("test") if isinstance(ic_decay.get("test"), dict) else {}
    te_pts = te_dec.get("points") if isinstance(te_dec.get("points"), list) else []
    primary_pt: dict[str, Any] | None = None
    for pt in te_pts:
        if isinstance(pt, dict) and int(pt.get("horizon") or 0) == 20:
            primary_pt = pt
            break
    if primary_pt is None and te_pts:
        last_pt = te_pts[-1]
        if isinstance(last_pt, dict):
            primary_pt = last_pt

    test_rank_ic = primary_pt.get("rank_ic_mean") if primary_pt else None
    test_icir = primary_pt.get("icir") if primary_pt else None
    test_t_nw = primary_pt.get("rank_ic_t_stat") if primary_pt else None

    q5_all = payload.get("quantiles_5") if isinstance(payload.get("quantiles_5"), dict) else {}
    q5_te = q5_all.get("test") if isinstance(q5_all.get("test"), dict) else {}
    q5_primary = q5_te.get("20") or q5_te.get(20)
    if q5_primary is None and q5_te:
        q5_primary = q5_te[sorted(q5_te.keys(), key=lambda x: int(x))[-1]]
    test_mono_5 = (
        q5_primary.get("directional_monotonicity") if isinstance(q5_primary, dict) else None
    )

    oos_1x: dict[str, Any] | None = None
    oos_2x: dict[str, Any] | None = None
    full_1x: dict[str, Any] | None = None
    for bt in payload.get("backtests") or []:
        if not isinstance(bt, dict):
            continue
        wn = str(bt.get("window_name") or "")
        mult = float(bt.get("slippage_mult") or 1.0)
        if wn == "oos":
            if abs(mult - 1.0) < 1e-6 and oos_1x is None:
                oos_1x = bt
            elif abs(mult - 2.0) < 1e-6 and oos_2x is None:
                oos_2x = bt
        elif wn == "full" and abs(mult - 1.0) < 1e-6 and full_1x is None:
            full_1x = bt

    corr_info = payload.get("correlations") if isinstance(payload.get("correlations"), dict) else {}
    max_corr = corr_info.get("max_abs_corr_with_anchors")
    most_corr = corr_info.get("most_correlated_anchor")
    if max_corr is None:
        max_corr = corr_info.get("max_abs_corr_with_styles")
        most_corr = corr_info.get("most_correlated_style")

    oos_risk = _extract_oos_risk_fields(oos_1x, oos_2x, full_1x)
    return {
        "study_id": study_id,
        "factor_id": factor_id,
        "factor_name": factor_name,
        "evaluated_col": evaluated_col,
        "direction": direction,
        "preprocessed": preprocessed,
        "verdict": verdict,
        "passed": passed,
        "n_trials": n_trials,
        "train_start": str(tr.get("start_date") or ""),
        "train_end": str(tr.get("end_date") or ""),
        "valid_start": str(va.get("start_date") or ""),
        "valid_end": str(va.get("end_date") or ""),
        "test_start": str(te.get("start_date") or ""),
        "test_end": str(te.get("end_date") or ""),
        "test_rank_ic": test_rank_ic,
        "test_icir": test_icir,
        "test_t_nw": test_t_nw,
        "test_monotonicity_5": test_mono_5,
        "oos_1x_excess_ann_pct": oos_1x.get("excess_annualized_return_pct") if oos_1x else None,
        "oos_1x_ir": oos_1x.get("information_ratio") if oos_1x else None,
        "oos_2x_excess_ann_pct": oos_2x.get("excess_annualized_return_pct") if oos_2x else None,
        "oos_2x_ir": oos_risk["oos_2x_ir"],
        "oos_1x_turnover_pct": oos_1x.get("annualized_turnover_pct") if oos_1x else None,
        "oos_1x_sharpe": oos_risk["oos_1x_sharpe"],
        "oos_1x_calmar": oos_risk["oos_1x_calmar"],
        "oos_1x_mdd_pct": oos_risk["oos_1x_mdd_pct"],
        "oos_1x_excess_mdd_pct": oos_risk["oos_1x_excess_mdd_pct"],
        "oos_1x_excess_calmar": oos_risk["oos_1x_excess_calmar"],
        "oos_1x_underwater_days": oos_risk["oos_1x_underwater_days"],
        "oos_1x_ann_ret_pct": oos_risk["oos_1x_ann_ret_pct"],
        "oos_1x_total_ret_pct": oos_risk["oos_1x_total_ret_pct"],
        "full_1x_ann_ret_pct": oos_risk["full_1x_ann_ret_pct"],
        "full_1x_total_ret_pct": oos_risk["full_1x_total_ret_pct"],
        "max_abs_corr_with_anchors": max_corr,
        "most_correlated_factor": most_corr,
        "artifact_rel_path": rel_path,
        "created_at": str(payload.get("created_at") or ""),
        "elapsed_sec": float(payload.get("elapsed_sec") or 0.0),
    }


def count_total_trials(settings: Settings) -> int:
    """统计隔离研究库累计试错次数（experiments + factor_studies + multifactor_studies，含未入库历史 JSON）。"""
    db_file = experiments_db_path(settings)
    exp_cnt = 0
    db_study_ids: set[str] = set()
    db_mf_ids: set[str] = set()
    if db_file.is_file():
        with _db_session(settings) as conn:
            row_e = conn.execute("SELECT COUNT(*) AS c FROM experiments").fetchone()
            exp_cnt = int(row_e["c"]) if row_e else 0
            rows_s = conn.execute("SELECT study_id FROM factor_studies").fetchall()
            db_study_ids = {str(r["study_id"]) for r in rows_s}
            rows_mf = conn.execute("SELECT study_id FROM multifactor_studies").fetchall()
            db_mf_ids = {str(r["study_id"]) for r in rows_mf}

    extra_disk = 0
    s_dir = factor_studies_dir(settings)
    if s_dir.is_dir():
        for path in s_dir.glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                sid = str(data.get("study_id") or "")
                if sid and sid not in db_study_ids:
                    extra_disk += 1
            except (OSError, ValueError):
                continue

    extra_mf_disk = 0
    mf_dir = multifactor_studies_dir(settings)
    if mf_dir.is_dir():
        for path in mf_dir.glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                sid = str(data.get("study_id") or "")
                if sid and sid not in db_mf_ids:
                    extra_mf_disk += 1
            except (OSError, ValueError):
                continue

    return exp_cnt + len(db_study_ids) + extra_disk + len(db_mf_ids) + extra_mf_disk


def save_factor_study_record(settings: Settings, payload: dict[str, Any]) -> Path:
    """不可变落盘单因子七步研究档案，并同步登记至 `experiments.sqlite` 的 `factor_studies` 表。"""
    study_id = _validate_safe_id(str(payload.get("study_id") or ""), "study_id")
    factor_id = str(payload.get("factor_id") or "").strip()
    if not factor_id:
        raise ResearchError("factor_id 不能为空")
    safe_fid = re.sub(r"[^A-Za-z0-9_.\-]+", "_", factor_id)[:48]
    out_dir = factor_studies_dir(settings)
    artifact_file = assert_isolated_research_path(settings, out_dir / f"{study_id}_{safe_fid}.json")
    out_dir.mkdir(parents=True, exist_ok=True)

    payload_text = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        with open(artifact_file, "x", encoding="utf-8") as fp:
            fp.write(payload_text)
    except FileExistsError as exc:
        raise ResearchError(f"单因子研究归档 {study_id} 已存在，不可变留痕禁止原地覆盖") from exc

    rel_path = f"factor_studies/{artifact_file.name}"
    idx = _extract_study_index_fields(payload, rel_path)
    try:
        with _db_session(settings) as conn:
            conn.execute(
                "INSERT INTO factor_studies ("
                "study_id, factor_id, factor_name, evaluated_col, direction, preprocessed, "
                "verdict, passed, n_trials, train_start, train_end, valid_start, valid_end, "
                "test_start, test_end, test_rank_ic, test_icir, test_t_nw, test_monotonicity_5, "
                "oos_1x_excess_ann_pct, oos_1x_ir, oos_2x_excess_ann_pct, oos_2x_ir, "
                "oos_1x_turnover_pct, oos_1x_sharpe, oos_1x_calmar, oos_1x_mdd_pct, "
                "oos_1x_excess_mdd_pct, oos_1x_excess_calmar, oos_1x_underwater_days, "
                "oos_1x_ann_ret_pct, oos_1x_total_ret_pct, full_1x_ann_ret_pct, full_1x_total_ret_pct, "
                "max_abs_corr_with_anchors, most_correlated_factor, "
                "artifact_rel_path, created_at, elapsed_sec"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    idx["study_id"],
                    idx["factor_id"],
                    idx["factor_name"],
                    idx["evaluated_col"],
                    idx["direction"],
                    1 if idx["preprocessed"] else 0,
                    idx["verdict"],
                    1 if idx["passed"] else 0,
                    idx["n_trials"],
                    idx["train_start"],
                    idx["train_end"],
                    idx["valid_start"],
                    idx["valid_end"],
                    idx["test_start"],
                    idx["test_end"],
                    idx["test_rank_ic"],
                    idx["test_icir"],
                    idx["test_t_nw"],
                    idx["test_monotonicity_5"],
                    idx["oos_1x_excess_ann_pct"],
                    idx["oos_1x_ir"],
                    idx["oos_2x_excess_ann_pct"],
                    idx["oos_2x_ir"],
                    idx["oos_1x_turnover_pct"],
                    idx["oos_1x_sharpe"],
                    idx["oos_1x_calmar"],
                    idx["oos_1x_mdd_pct"],
                    idx["oos_1x_excess_mdd_pct"],
                    idx["oos_1x_excess_calmar"],
                    idx["oos_1x_underwater_days"],
                    idx["oos_1x_ann_ret_pct"],
                    idx["oos_1x_total_ret_pct"],
                    idx["full_1x_ann_ret_pct"],
                    idx["full_1x_total_ret_pct"],
                    idx["max_abs_corr_with_anchors"],
                    idx["most_correlated_factor"],
                    idx["artifact_rel_path"],
                    idx["created_at"],
                    idx["elapsed_sec"],
                ),
            )
    except Exception:
        try:
            artifact_file.unlink()
        except OSError:
            pass
        raise

    return artifact_file


def _read_oos_backfill_from_artifact(settings: Settings, rel_path: str) -> dict[str, Any]:
    """只读读取历史研究档案 JSON，回填旧 SQLite 行中缺失的 OOS/Full 收益与风险列（绝不写库或重算）。"""
    empty: dict[str, Any] = {
        "oos_1x_sharpe": None,
        "oos_1x_calmar": None,
        "oos_1x_mdd_pct": None,
        "oos_1x_excess_mdd_pct": None,
        "oos_1x_excess_calmar": None,
        "oos_1x_underwater_days": None,
        "oos_2x_ir": None,
        "oos_1x_ann_ret_pct": None,
        "oos_1x_total_ret_pct": None,
        "full_1x_ann_ret_pct": None,
        "full_1x_total_ret_pct": None,
    }
    if not rel_path:
        return empty
    try:
        candidate = assert_isolated_research_path(settings, research_root(settings) / rel_path)
        if not candidate.is_file():
            return empty
        data = json.loads(candidate.read_text(encoding="utf-8"))
        oos_1x: dict[str, Any] | None = None
        oos_2x: dict[str, Any] | None = None
        full_1x: dict[str, Any] | None = None
        for bt in data.get("backtests") or ():
            if not isinstance(bt, dict):
                continue
            wn = str(bt.get("window_name") or "")
            mult = float(bt.get("slippage_mult") or 1.0)
            if wn == "oos":
                if abs(mult - 1.0) < 1e-6 and oos_1x is None:
                    oos_1x = bt
                elif abs(mult - 2.0) < 1e-6 and oos_2x is None:
                    oos_2x = bt
            elif wn == "full" and abs(mult - 1.0) < 1e-6 and full_1x is None:
                full_1x = bt
        return _extract_oos_risk_fields(oos_1x, oos_2x, full_1x)
    except (OSError, ValueError, TypeError, ResearchIsolationError):
        return empty


def _read_oos_2x_ir_from_artifact(settings: Settings, rel_path: str) -> float | None:
    return _read_oos_backfill_from_artifact(settings, rel_path).get("oos_2x_ir")


def list_factor_studies(
    settings: Settings,
    *,
    factor_id: str | None = None,
    verdict: str | None = None,
    limit: int | None = 50,
) -> list[dict[str, Any]]:
    """只读列举单因子七步研究档案（合并 SQLite 索引与历史未入库 JSON，按创建时间降序；limit=None 返回全量）。"""
    cap = None if limit is None else max(1, min(int(limit), 200))
    by_id: dict[str, dict[str, Any]] = {}

    indexed_rel_paths: set[str] = set()
    db_file = experiments_db_path(settings)
    if db_file.is_file():
        clauses: list[str] = []
        args: list[Any] = []
        if factor_id is not None:
            clauses.append("factor_id = ?")
            args.append(factor_id)
        if verdict is not None:
            clauses.append("verdict = ?")
            args.append(verdict)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with _db_session(settings) as conn:
            rows = conn.execute(
                f"SELECT * FROM factor_studies {where_sql} ORDER BY created_at DESC, study_id DESC",
                tuple(args),
            ).fetchall()
            if clauses:
                indexed_rel_paths = {
                    str(ir[0])
                    for ir in conn.execute("SELECT artifact_rel_path FROM factor_studies").fetchall()
                    if ir[0]
                }
        for r in rows:
            sid = str(r["study_id"])
            rel_p = str(r["artifact_rel_path"])
            if not clauses:
                indexed_rel_paths.add(rel_p)
            r_keys = set(r.keys())
            oos_2x_ir_val = r["oos_2x_ir"] if "oos_2x_ir" in r_keys else None
            oos_1x_sharpe = r["oos_1x_sharpe"] if "oos_1x_sharpe" in r_keys else None
            oos_1x_calmar = r["oos_1x_calmar"] if "oos_1x_calmar" in r_keys else None
            oos_1x_mdd = r["oos_1x_mdd_pct"] if "oos_1x_mdd_pct" in r_keys else None
            oos_1x_ex_mdd = r["oos_1x_excess_mdd_pct"] if "oos_1x_excess_mdd_pct" in r_keys else None
            oos_1x_ex_calmar = r["oos_1x_excess_calmar"] if "oos_1x_excess_calmar" in r_keys else None
            oos_1x_uw = r["oos_1x_underwater_days"] if "oos_1x_underwater_days" in r_keys else None
            oos_1x_ann_ret = r["oos_1x_ann_ret_pct"] if "oos_1x_ann_ret_pct" in r_keys else None
            oos_1x_tot_ret = r["oos_1x_total_ret_pct"] if "oos_1x_total_ret_pct" in r_keys else None
            full_1x_ann_ret = r["full_1x_ann_ret_pct"] if "full_1x_ann_ret_pct" in r_keys else None
            full_1x_tot_ret = r["full_1x_total_ret_pct"] if "full_1x_total_ret_pct" in r_keys else None

            has_oos_bt = any(
                r[k] is not None
                for k in ("oos_1x_excess_ann_pct", "oos_1x_ir", "oos_2x_excess_ann_pct", "oos_1x_turnover_pct")
            )
            needs_backfill = has_oos_bt and (
                oos_1x_ann_ret is None
                or oos_1x_mdd is None
                or oos_1x_sharpe is None
                or (oos_1x_ex_mdd is None and r["oos_1x_excess_ann_pct"] is not None)
                or (oos_2x_ir_val is None and r["oos_2x_excess_ann_pct"] is not None)
                or (oos_1x_ex_calmar is None and oos_1x_ex_mdd is not None and float(oos_1x_ex_mdd) > 1e-9)
                or (oos_1x_calmar is None and oos_1x_mdd is not None and float(oos_1x_mdd) > 1e-9)
            )
            if needs_backfill:
                bf = _read_oos_backfill_from_artifact(settings, rel_p)
                if oos_2x_ir_val is None:
                    oos_2x_ir_val = bf["oos_2x_ir"]
                if oos_1x_sharpe is None:
                    oos_1x_sharpe = bf["oos_1x_sharpe"]
                if oos_1x_calmar is None:
                    oos_1x_calmar = bf["oos_1x_calmar"]
                if oos_1x_mdd is None:
                    oos_1x_mdd = bf["oos_1x_mdd_pct"]
                if oos_1x_ex_mdd is None:
                    oos_1x_ex_mdd = bf["oos_1x_excess_mdd_pct"]
                if oos_1x_ex_calmar is None:
                    oos_1x_ex_calmar = bf["oos_1x_excess_calmar"]
                if oos_1x_uw is None:
                    oos_1x_uw = bf["oos_1x_underwater_days"]
                if oos_1x_ann_ret is None:
                    oos_1x_ann_ret = bf["oos_1x_ann_ret_pct"]
                if oos_1x_tot_ret is None:
                    oos_1x_tot_ret = bf["oos_1x_total_ret_pct"]
                if full_1x_ann_ret is None:
                    full_1x_ann_ret = bf["full_1x_ann_ret_pct"]
                if full_1x_tot_ret is None:
                    full_1x_tot_ret = bf["full_1x_total_ret_pct"]

            by_id[sid] = {
                "study_id": sid,
                "factor_id": str(r["factor_id"]),
                "factor_name": str(r["factor_name"]),
                "evaluated_col": str(r["evaluated_col"]),
                "direction": int(r["direction"]),
                "preprocessed": bool(r["preprocessed"]),
                "verdict": str(r["verdict"]),
                "passed": bool(r["passed"]),
                "n_trials": int(r["n_trials"]),
                "train_start": str(r["train_start"]),
                "train_end": str(r["train_end"]),
                "valid_start": str(r["valid_start"]),
                "valid_end": str(r["valid_end"]),
                "test_start": str(r["test_start"]),
                "test_end": str(r["test_end"]),
                "test_rank_ic": r["test_rank_ic"],
                "test_icir": r["test_icir"],
                "test_t_nw": r["test_t_nw"],
                "test_monotonicity_5": r["test_monotonicity_5"],
                "oos_1x_excess_ann_pct": r["oos_1x_excess_ann_pct"],
                "oos_1x_ir": r["oos_1x_ir"],
                "oos_2x_excess_ann_pct": r["oos_2x_excess_ann_pct"],
                "oos_2x_ir": oos_2x_ir_val,
                "oos_1x_turnover_pct": r["oos_1x_turnover_pct"],
                "oos_1x_sharpe": oos_1x_sharpe,
                "oos_1x_calmar": oos_1x_calmar,
                "oos_1x_mdd_pct": oos_1x_mdd,
                "oos_1x_excess_mdd_pct": oos_1x_ex_mdd,
                "oos_1x_excess_calmar": oos_1x_ex_calmar,
                "oos_1x_underwater_days": oos_1x_uw,
                "oos_1x_ann_ret_pct": oos_1x_ann_ret,
                "oos_1x_total_ret_pct": oos_1x_tot_ret,
                "full_1x_ann_ret_pct": full_1x_ann_ret,
                "full_1x_total_ret_pct": full_1x_tot_ret,
                "max_abs_corr_with_anchors": r["max_abs_corr_with_anchors"],
                "most_correlated_factor": r["most_correlated_factor"],
                "artifact_rel_path": rel_p,
                "created_at": str(r["created_at"]),
                "elapsed_sec": float(r["elapsed_sec"]),
            }

    s_dir = factor_studies_dir(settings)
    if s_dir.is_dir():
        for path in sorted(s_dir.glob("*.json"), reverse=True):
            if path.name.startswith("."):
                continue
            rel_p = f"factor_studies/{path.name}"
            if rel_p in indexed_rel_paths or path.stem in by_id:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                sid = str(data.get("study_id") or "")
                if not sid or sid in by_id:
                    continue
                idx = _extract_study_index_fields(data, rel_p)
                if factor_id is not None and idx["factor_id"] != factor_id:
                    continue
                if verdict is not None and idx["verdict"] != verdict:
                    continue
                by_id[sid] = idx
            except (OSError, ValueError):
                continue

    items = sorted(
        by_id.values(),
        key=lambda x: (str(x.get("created_at") or ""), str(x.get("study_id") or "")),
        reverse=True,
    )
    return items if cap is None else items[:cap]


def load_factor_study(settings: Settings, study_id: str) -> dict[str, Any]:
    """只读加载单条不可变单因子研究 JSON 档案（兼容 SQLite 索引与历史未入库文件）。"""
    sid = _validate_safe_id(study_id, "study_id")

    db_file = experiments_db_path(settings)
    if db_file.is_file():
        with _db_session(settings) as conn:
            row = conn.execute(
                "SELECT artifact_rel_path FROM factor_studies WHERE study_id = ?",
                (sid,),
            ).fetchone()
        if row is not None and row["artifact_rel_path"]:
            candidate = assert_isolated_research_path(
                settings,
                research_root(settings) / str(row["artifact_rel_path"]),
            )
            if candidate.is_file():
                return dict(json.loads(candidate.read_text(encoding="utf-8")))

    s_dir = factor_studies_dir(settings)
    if s_dir.is_dir():
        exact = assert_isolated_research_path(settings, s_dir / f"{sid}.json")
        if exact.is_file():
            return dict(json.loads(exact.read_text(encoding="utf-8")))
        for path in sorted(s_dir.glob(f"{sid}_*.json")):
            if path.is_file():
                resolved = assert_isolated_research_path(settings, path)
                data = json.loads(resolved.read_text(encoding="utf-8"))
                if str(data.get("study_id") or "") == sid:
                    return dict(data)

    raise ResearchError(f"单因子研究归档不存在: {sid}")


def allocate_research_report_path(
    settings: Settings,
    report_id: str,
    *,
    output_path: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """在 `<private>/data/research/reports/` 中分配不覆盖旧版的隔离 HTML 报告路径。"""
    if output_path is not None:
        dest = assert_isolated_research_path(settings, output_path)
        if dest.exists() and not overwrite:
            raise ResearchError(f"目标研究报告已存在，拒绝覆盖: {dest.name}")
        return dest

    safe_id = _validate_safe_id(report_id, "report_id")
    rep_dir = research_reports_dir(settings)
    rep_dir.mkdir(parents=True, exist_ok=True)
    base = assert_isolated_research_path(settings, rep_dir / f"{safe_id}.html")
    if overwrite or not base.exists():
        return base
    rev = 2
    while True:
        cand = assert_isolated_research_path(settings, rep_dir / f"{safe_id}_r{rev}.html")
        if not cand.exists():
            return cand
        rev += 1


def collect_factor_index_inputs(
    settings: Settings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """只读聚合标准因子注册表（public + private）与全量已落盘单因子七步研究记录（零重算，不含本机路径）。"""
    registry = discover_factors(settings)
    registered_factors = [
        {
            "id": spec.id,
            "name": spec.name,
            "version": spec.version,
            "visibility": spec.visibility,
            "unit": spec.unit,
            "warmup_days": spec.warmup_days,
            "required_datasets": list(spec.required_datasets),
            "depends_on": list(spec.depends_on),
            "description": spec.description,
        }
        for spec in registry.list_factors()
    ]
    studies = list_factor_studies(settings, limit=None)
    return registered_factors, studies


def _extract_multifactor_study_index_fields(
    payload: dict[str, Any],
    rel_path: str,
) -> dict[str, Any]:
    """从多因子研究 JSON 字典提取索引摘要字段。"""
    study_id = str(payload.get("study_id") or "")
    primary_spec = payload.get("primary_spec") if isinstance(payload.get("primary_spec"), dict) else {}
    scheme_id = str(
        payload.get("scheme_id")
        or payload.get("frozen_primary_scheme_id")
        or primary_spec.get("scheme_id")
        or ""
    )
    scheme_name = str(payload.get("scheme_name") or primary_spec.get("name") or scheme_id)
    stage = str(payload.get("stage") or primary_spec.get("stage") or "primary")
    scoring_method = str(payload.get("scoring_method") or primary_spec.get("scoring_method") or "rank")
    raw_components = primary_spec.get("components") if isinstance(primary_spec.get("components"), list) else []
    components = [dict(c) for c in raw_components if isinstance(c, dict)]

    bt_spec = payload.get("backtest_spec") if isinstance(payload.get("backtest_spec"), dict) else {}
    top_n = int(bt_spec.get("top_n") or 50)
    buffer_size = int(bt_spec.get("buffer_size") or 150)
    rebalance_days = int(
        payload.get("frozen_primary_rebalance_days")
        or bt_spec.get("rebalance_every_n_days")
        or 1
    )
    max_per_industry = int(bt_spec.get("max_per_industry") or 0)
    is_frozen_primary = bool(payload.get("is_frozen_primary", True))
    verdict = str(payload.get("verdict") or "reject")
    passed = verdict == "pass"
    n_trials = max(1, int(payload.get("n_trials") or 1))

    split = payload.get("split") if isinstance(payload.get("split"), dict) else {}
    tr = split.get("train") if isinstance(split.get("train"), dict) else {}
    va = split.get("valid") if isinstance(split.get("valid"), dict) else {}
    te = split.get("test") if isinstance(split.get("test"), dict) else {}

    ic_decay = payload.get("ic_decay_by_split") if isinstance(payload.get("ic_decay_by_split"), dict) else {}
    te_dec = ic_decay.get("test") if isinstance(ic_decay.get("test"), dict) else {}
    te_pts = te_dec.get("points") if isinstance(te_dec.get("points"), list) else []
    primary_pt: dict[str, Any] | None = None
    for pt in te_pts:
        if isinstance(pt, dict) and int(pt.get("horizon") or 0) == 20:
            primary_pt = pt
            break
    if primary_pt is None and te_pts and isinstance(te_pts[-1], dict):
        primary_pt = te_pts[-1]

    test_rank_ic = primary_pt.get("rank_ic_mean") if primary_pt else None
    test_icir = primary_pt.get("icir") if primary_pt else None
    test_t_nw = primary_pt.get("rank_ic_t_stat") if primary_pt else None

    q5_all = payload.get("quantiles_5") if isinstance(payload.get("quantiles_5"), dict) else {}
    q5_te = q5_all.get("test") if isinstance(q5_all.get("test"), dict) else {}
    q5_primary = q5_te.get("20") or q5_te.get(20)
    if q5_primary is None and q5_te:
        q5_primary = q5_te[sorted(q5_te.keys(), key=lambda x: int(x))[-1]]
    test_mono_5 = (
        q5_primary.get("directional_monotonicity") if isinstance(q5_primary, dict) else None
    )

    is_2x: dict[str, Any] | None = None
    oos_1x: dict[str, Any] | None = None
    oos_2x: dict[str, Any] | None = None
    full_1x: dict[str, Any] | None = None
    for bt in payload.get("backtests") or ():
        if not isinstance(bt, dict):
            continue
        wn = str(bt.get("window_name") or "")
        mult = float(bt.get("slippage_mult") or 1.0)
        if wn == "is" and abs(mult - 2.0) < 1e-6 and is_2x is None:
            is_2x = bt
        elif wn == "oos":
            if abs(mult - 1.0) < 1e-6 and oos_1x is None:
                oos_1x = bt
            elif abs(mult - 2.0) < 1e-6 and oos_2x is None:
                oos_2x = bt
        elif wn == "full" and abs(mult - 1.0) < 1e-6 and full_1x is None:
            full_1x = bt

    oos_risk = _extract_oos_risk_fields(oos_1x, oos_2x, full_1x)
    return {
        "study_id": study_id,
        "scheme_id": scheme_id,
        "scheme_name": scheme_name,
        "stage": stage,
        "scoring_method": scoring_method,
        "components": components,
        "top_n": top_n,
        "buffer_size": buffer_size,
        "rebalance_every_n_days": rebalance_days,
        "max_per_industry": max_per_industry,
        "is_frozen_primary": is_frozen_primary,
        "verdict": verdict,
        "passed": passed,
        "n_trials": n_trials,
        "train_start": str(tr.get("start_date") or ""),
        "train_end": str(tr.get("end_date") or ""),
        "valid_start": str(va.get("start_date") or ""),
        "valid_end": str(va.get("end_date") or ""),
        "test_start": str(te.get("start_date") or ""),
        "test_end": str(te.get("end_date") or ""),
        "test_rank_ic": test_rank_ic,
        "test_icir": test_icir,
        "test_t_nw": test_t_nw,
        "test_monotonicity_5": test_mono_5,
        "is_2x_excess_ann_pct": is_2x.get("excess_annualized_return_pct") if is_2x else None,
        "is_2x_ir": is_2x.get("information_ratio") if is_2x else None,
        "oos_1x_excess_ann_pct": oos_1x.get("excess_annualized_return_pct") if oos_1x else None,
        "oos_1x_ir": oos_1x.get("information_ratio") if oos_1x else None,
        "oos_2x_excess_ann_pct": oos_2x.get("excess_annualized_return_pct") if oos_2x else None,
        "oos_2x_ir": oos_risk["oos_2x_ir"],
        "oos_bilateral_turnover_pct": (
            oos_1x.get("bilateral_annualized_turnover_pct") if oos_1x else None
        ),
        "mean_top1_industry_pct": (
            oos_1x.get("mean_top1_industry_pct")
            if oos_1x
            else (is_2x.get("mean_top1_industry_pct") if is_2x else None)
        ),
        "oos_1x_sharpe": oos_risk["oos_1x_sharpe"],
        "oos_1x_calmar": oos_risk["oos_1x_calmar"],
        "oos_1x_mdd_pct": oos_risk["oos_1x_mdd_pct"],
        "oos_1x_excess_mdd_pct": oos_risk["oos_1x_excess_mdd_pct"],
        "oos_1x_excess_calmar": oos_risk["oos_1x_excess_calmar"],
        "oos_1x_underwater_days": oos_risk["oos_1x_underwater_days"],
        "oos_1x_ann_ret_pct": oos_risk["oos_1x_ann_ret_pct"],
        "oos_1x_total_ret_pct": oos_risk["oos_1x_total_ret_pct"],
        "full_1x_ann_ret_pct": oos_risk["full_1x_ann_ret_pct"],
        "full_1x_total_ret_pct": oos_risk["full_1x_total_ret_pct"],
        "artifact_rel_path": rel_path,
        "created_at": str(payload.get("created_at") or ""),
        "elapsed_sec": float(payload.get("elapsed_sec") or 0.0),
    }


def save_multifactor_study_record(settings: Settings, payload: dict[str, Any]) -> Path:
    """不可变落盘多因子合成研究档案，并同步登记至 `experiments.sqlite` 的 `multifactor_studies` 表。"""
    study_id = _validate_safe_id(str(payload.get("study_id") or ""), "study_id")
    scheme_id = str(
        payload.get("scheme_id")
        or payload.get("frozen_primary_scheme_id")
        or (payload.get("primary_spec") or {}).get("scheme_id")
        or ""
    ).strip()
    if not scheme_id:
        raise ResearchError("scheme_id 不能为空")
    safe_sid = re.sub(r"[^A-Za-z0-9_.\-]+", "_", scheme_id)[:48]
    out_dir = multifactor_studies_dir(settings)
    artifact_file = assert_isolated_research_path(settings, out_dir / f"{study_id}_{safe_sid}.json")
    out_dir.mkdir(parents=True, exist_ok=True)

    payload_text = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        with open(artifact_file, "x", encoding="utf-8") as fp:
            fp.write(payload_text)
    except FileExistsError as exc:
        raise ResearchError(f"多因子研究归档 {study_id} 已存在，不可变留痕禁止原地覆盖") from exc

    rel_path = f"multifactor_studies/{artifact_file.name}"
    idx = _extract_multifactor_study_index_fields(payload, rel_path)
    try:
        with _db_session(settings) as conn:
            conn.execute(
                "INSERT INTO multifactor_studies ("
                "study_id, scheme_id, scheme_name, stage, scoring_method, components_json, "
                "top_n, buffer_size, rebalance_every_n_days, max_per_industry, is_frozen_primary, "
                "verdict, passed, n_trials, train_start, train_end, valid_start, valid_end, "
                "test_start, test_end, test_rank_ic, test_icir, test_t_nw, test_monotonicity_5, "
                "is_2x_excess_ann_pct, is_2x_ir, oos_1x_excess_ann_pct, oos_1x_ir, "
                "oos_2x_excess_ann_pct, oos_2x_ir, oos_bilateral_turnover_pct, mean_top1_industry_pct, "
                "oos_1x_sharpe, oos_1x_calmar, oos_1x_mdd_pct, oos_1x_excess_mdd_pct, "
                "oos_1x_excess_calmar, oos_1x_underwater_days, "
                "oos_1x_ann_ret_pct, oos_1x_total_ret_pct, full_1x_ann_ret_pct, full_1x_total_ret_pct, "
                "artifact_rel_path, created_at, elapsed_sec"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    idx["study_id"],
                    idx["scheme_id"],
                    idx["scheme_name"],
                    idx["stage"],
                    idx["scoring_method"],
                    json.dumps(idx["components"], ensure_ascii=False),
                    idx["top_n"],
                    idx["buffer_size"],
                    idx["rebalance_every_n_days"],
                    idx["max_per_industry"],
                    1 if idx["is_frozen_primary"] else 0,
                    idx["verdict"],
                    1 if idx["passed"] else 0,
                    idx["n_trials"],
                    idx["train_start"],
                    idx["train_end"],
                    idx["valid_start"],
                    idx["valid_end"],
                    idx["test_start"],
                    idx["test_end"],
                    idx["test_rank_ic"],
                    idx["test_icir"],
                    idx["test_t_nw"],
                    idx["test_monotonicity_5"],
                    idx["is_2x_excess_ann_pct"],
                    idx["is_2x_ir"],
                    idx["oos_1x_excess_ann_pct"],
                    idx["oos_1x_ir"],
                    idx["oos_2x_excess_ann_pct"],
                    idx["oos_2x_ir"],
                    idx["oos_bilateral_turnover_pct"],
                    idx["mean_top1_industry_pct"],
                    idx["oos_1x_sharpe"],
                    idx["oos_1x_calmar"],
                    idx["oos_1x_mdd_pct"],
                    idx["oos_1x_excess_mdd_pct"],
                    idx["oos_1x_excess_calmar"],
                    idx["oos_1x_underwater_days"],
                    idx["oos_1x_ann_ret_pct"],
                    idx["oos_1x_total_ret_pct"],
                    idx["full_1x_ann_ret_pct"],
                    idx["full_1x_total_ret_pct"],
                    idx["artifact_rel_path"],
                    idx["created_at"],
                    idx["elapsed_sec"],
                ),
            )
    except Exception:
        try:
            artifact_file.unlink()
        except OSError:
            pass
        raise

    return artifact_file


def list_multifactor_studies(
    settings: Settings,
    *,
    scheme_id: str | None = None,
    stage: str | None = None,
    verdict: str | None = None,
    limit: int | None = 50,
) -> list[dict[str, Any]]:
    """只读列举多因子合成研究档案（合并 SQLite 索引与未入库磁盘 JSON，按创建时间降序；limit=None 返回全量）。"""
    cap = None if limit is None else max(1, min(int(limit), 200))
    by_id: dict[str, dict[str, Any]] = {}

    indexed_rel_paths: set[str] = set()
    db_file = experiments_db_path(settings)
    if db_file.is_file():
        clauses: list[str] = []
        args: list[Any] = []
        if scheme_id is not None:
            clauses.append("scheme_id = ?")
            args.append(scheme_id)
        if stage is not None:
            clauses.append("stage = ?")
            args.append(stage)
        if verdict is not None:
            clauses.append("verdict = ?")
            args.append(verdict)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with _db_session(settings) as conn:
            rows = conn.execute(
                f"SELECT * FROM multifactor_studies {where_sql} ORDER BY created_at DESC, study_id DESC",
                tuple(args),
            ).fetchall()
            if clauses:
                indexed_rel_paths = {
                    str(ir[0])
                    for ir in conn.execute("SELECT artifact_rel_path FROM multifactor_studies").fetchall()
                    if ir[0]
                }
        for r in rows:
            sid = str(r["study_id"])
            rel_p = str(r["artifact_rel_path"])
            if not clauses:
                indexed_rel_paths.add(rel_p)
            r_keys = set(r.keys())
            oos_2x_ir_val = r["oos_2x_ir"] if "oos_2x_ir" in r_keys else None
            oos_1x_sharpe = r["oos_1x_sharpe"] if "oos_1x_sharpe" in r_keys else None
            oos_1x_calmar = r["oos_1x_calmar"] if "oos_1x_calmar" in r_keys else None
            oos_1x_mdd = r["oos_1x_mdd_pct"] if "oos_1x_mdd_pct" in r_keys else None
            oos_1x_ex_mdd = r["oos_1x_excess_mdd_pct"] if "oos_1x_excess_mdd_pct" in r_keys else None
            oos_1x_ex_calmar = r["oos_1x_excess_calmar"] if "oos_1x_excess_calmar" in r_keys else None
            oos_1x_uw = r["oos_1x_underwater_days"] if "oos_1x_underwater_days" in r_keys else None
            oos_1x_ann_ret = r["oos_1x_ann_ret_pct"] if "oos_1x_ann_ret_pct" in r_keys else None
            oos_1x_tot_ret = r["oos_1x_total_ret_pct"] if "oos_1x_total_ret_pct" in r_keys else None
            full_1x_ann_ret = r["full_1x_ann_ret_pct"] if "full_1x_ann_ret_pct" in r_keys else None
            full_1x_tot_ret = r["full_1x_total_ret_pct"] if "full_1x_total_ret_pct" in r_keys else None

            has_oos_bt = any(
                r[k] is not None
                for k in ("oos_1x_excess_ann_pct", "oos_1x_ir", "oos_2x_excess_ann_pct", "oos_bilateral_turnover_pct")
            )
            needs_backfill = has_oos_bt and (
                oos_1x_ann_ret is None
                or oos_1x_mdd is None
                or oos_1x_sharpe is None
                or (oos_1x_ex_mdd is None and r["oos_1x_excess_ann_pct"] is not None)
                or (oos_2x_ir_val is None and r["oos_2x_excess_ann_pct"] is not None)
                or (oos_1x_ex_calmar is None and oos_1x_ex_mdd is not None and float(oos_1x_ex_mdd) > 1e-9)
                or (oos_1x_calmar is None and oos_1x_mdd is not None and float(oos_1x_mdd) > 1e-9)
            )
            if needs_backfill:
                bf = _read_oos_backfill_from_artifact(settings, rel_p)
                if oos_2x_ir_val is None:
                    oos_2x_ir_val = bf["oos_2x_ir"]
                if oos_1x_sharpe is None:
                    oos_1x_sharpe = bf["oos_1x_sharpe"]
                if oos_1x_calmar is None:
                    oos_1x_calmar = bf["oos_1x_calmar"]
                if oos_1x_mdd is None:
                    oos_1x_mdd = bf["oos_1x_mdd_pct"]
                if oos_1x_ex_mdd is None:
                    oos_1x_ex_mdd = bf["oos_1x_excess_mdd_pct"]
                if oos_1x_ex_calmar is None:
                    oos_1x_ex_calmar = bf["oos_1x_excess_calmar"]
                if oos_1x_uw is None:
                    oos_1x_uw = bf["oos_1x_underwater_days"]
                if oos_1x_ann_ret is None:
                    oos_1x_ann_ret = bf["oos_1x_ann_ret_pct"]
                if oos_1x_tot_ret is None:
                    oos_1x_tot_ret = bf["oos_1x_total_ret_pct"]
                if full_1x_ann_ret is None:
                    full_1x_ann_ret = bf["full_1x_ann_ret_pct"]
                if full_1x_tot_ret is None:
                    full_1x_tot_ret = bf["full_1x_total_ret_pct"]

            try:
                comps = json.loads(str(r["components_json"] or "[]"))
            except ValueError:
                comps = []
            by_id[sid] = {
                "study_id": sid,
                "scheme_id": str(r["scheme_id"]),
                "scheme_name": str(r["scheme_name"]),
                "stage": str(r["stage"]),
                "scoring_method": str(r["scoring_method"]),
                "components": comps if isinstance(comps, list) else [],
                "top_n": int(r["top_n"]),
                "buffer_size": int(r["buffer_size"]),
                "rebalance_every_n_days": int(r["rebalance_every_n_days"]),
                "max_per_industry": int(r["max_per_industry"]),
                "is_frozen_primary": bool(r["is_frozen_primary"]),
                "verdict": str(r["verdict"]),
                "passed": bool(r["passed"]),
                "n_trials": int(r["n_trials"]),
                "train_start": str(r["train_start"]),
                "train_end": str(r["train_end"]),
                "valid_start": str(r["valid_start"]),
                "valid_end": str(r["valid_end"]),
                "test_start": str(r["test_start"]),
                "test_end": str(r["test_end"]),
                "test_rank_ic": r["test_rank_ic"],
                "test_icir": r["test_icir"],
                "test_t_nw": r["test_t_nw"],
                "test_monotonicity_5": r["test_monotonicity_5"],
                "is_2x_excess_ann_pct": r["is_2x_excess_ann_pct"],
                "is_2x_ir": r["is_2x_ir"],
                "oos_1x_excess_ann_pct": r["oos_1x_excess_ann_pct"],
                "oos_1x_ir": r["oos_1x_ir"],
                "oos_2x_excess_ann_pct": r["oos_2x_excess_ann_pct"],
                "oos_2x_ir": oos_2x_ir_val,
                "oos_bilateral_turnover_pct": r["oos_bilateral_turnover_pct"],
                "mean_top1_industry_pct": r["mean_top1_industry_pct"],
                "oos_1x_sharpe": oos_1x_sharpe,
                "oos_1x_calmar": oos_1x_calmar,
                "oos_1x_mdd_pct": oos_1x_mdd,
                "oos_1x_excess_mdd_pct": oos_1x_ex_mdd,
                "oos_1x_excess_calmar": oos_1x_ex_calmar,
                "oos_1x_underwater_days": oos_1x_uw,
                "oos_1x_ann_ret_pct": oos_1x_ann_ret,
                "oos_1x_total_ret_pct": oos_1x_tot_ret,
                "full_1x_ann_ret_pct": full_1x_ann_ret,
                "full_1x_total_ret_pct": full_1x_tot_ret,
                "artifact_rel_path": rel_p,
                "created_at": str(r["created_at"]),
                "elapsed_sec": float(r["elapsed_sec"]),
            }

    mf_dir = multifactor_studies_dir(settings)
    if mf_dir.is_dir():
        for path in sorted(mf_dir.glob("*.json"), reverse=True):
            if path.name.startswith("."):
                continue
            rel_p = f"multifactor_studies/{path.name}"
            if rel_p in indexed_rel_paths or path.stem in by_id:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                sid = str(data.get("study_id") or "")
                if not sid or sid in by_id:
                    continue
                idx = _extract_multifactor_study_index_fields(data, rel_p)
                if scheme_id is not None and idx["scheme_id"] != scheme_id:
                    continue
                if stage is not None and idx["stage"] != stage:
                    continue
                if verdict is not None and idx["verdict"] != verdict:
                    continue
                by_id[sid] = idx
            except (OSError, ValueError):
                continue

    items = sorted(
        by_id.values(),
        key=lambda x: (str(x.get("created_at") or ""), str(x.get("study_id") or "")),
        reverse=True,
    )
    return items if cap is None else items[:cap]


def load_multifactor_study(settings: Settings, study_id: str) -> dict[str, Any]:
    """只读加载单条不可变多因子研究 JSON 档案（兼容 SQLite 索引与磁盘直读）。"""
    sid = _validate_safe_id(study_id, "study_id")

    db_file = experiments_db_path(settings)
    if db_file.is_file():
        with _db_session(settings) as conn:
            row = conn.execute(
                "SELECT artifact_rel_path FROM multifactor_studies WHERE study_id = ?",
                (sid,),
            ).fetchone()
        if row is not None and row["artifact_rel_path"]:
            candidate = assert_isolated_research_path(
                settings,
                research_root(settings) / str(row["artifact_rel_path"]),
            )
            if candidate.is_file():
                return dict(json.loads(candidate.read_text(encoding="utf-8")))

    mf_dir = multifactor_studies_dir(settings)
    if mf_dir.is_dir():
        exact = assert_isolated_research_path(settings, mf_dir / f"{sid}.json")
        if exact.is_file():
            return dict(json.loads(exact.read_text(encoding="utf-8")))
        for path in sorted(mf_dir.glob(f"{sid}_*.json")):
            if path.is_file():
                resolved = assert_isolated_research_path(settings, path)
                data = json.loads(resolved.read_text(encoding="utf-8"))
                if str(data.get("study_id") or "") == sid:
                    return dict(data)

    raise ResearchError(f"多因子研究归档不存在: {sid}")


def allocate_multifactor_report_path(
    settings: Settings,
    report_id: str,
    *,
    output_path: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """在 `<private>/data/research/multifactor_reports/` 中分配不覆盖旧版的隔离 HTML 报告路径。"""
    if output_path is not None:
        dest = assert_isolated_research_path(settings, output_path)
        if dest.exists() and not overwrite:
            raise ResearchError(f"目标多因子研究报告已存在，拒绝覆盖: {dest.name}")
        return dest

    safe_id = _validate_safe_id(report_id, "report_id")
    rep_dir = multifactor_reports_dir(settings)
    rep_dir.mkdir(parents=True, exist_ok=True)
    base = assert_isolated_research_path(settings, rep_dir / f"{safe_id}.html")
    if overwrite or not base.exists():
        return base
    rev = 2
    while True:
        cand = assert_isolated_research_path(settings, rep_dir / f"{safe_id}_r{rev}.html")
        if not cand.exists():
            return cand
        rev += 1


def collect_multifactor_index_inputs(
    settings: Settings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """只读聚合全部已落盘多因子研究记录与样本内 消融×调仓频率 网格摘要（零重算，不含本机路径）。"""
    studies = list_multifactor_studies(settings, limit=None)
    grid_rows: list[dict[str, Any]] = []
    seen_grid_keys: set[tuple[str, str, int]] = set()
    for st in studies:
        sid = str(st.get("study_id") or "")
        created_at = str(st.get("created_at") or "")
        if not sid:
            continue
        try:
            full_payload = load_multifactor_study(settings, sid)
        except Exception:
            continue
        for cell in full_payload.get("in_sample_grid") or ():
            if not isinstance(cell, dict):
                continue
            sc_id = str(cell.get("scheme_id") or "")
            reb = int(cell.get("rebalance_every_n_days") or 1)
            key = (sid, sc_id, reb)
            if key in seen_grid_keys:
                continue
            seen_grid_keys.add(key)
            row = dict(cell)
            row["study_id"] = sid
            row["created_at"] = created_at
            grid_rows.append(row)
    return studies, grid_rows


