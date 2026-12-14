"""不可变运行档案、SQLite 原子防重声明（claim）与原名单观察持久化（纯标准库）。"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Sequence
import uuid

from core.config import Settings
from core.market import SHANGHAI, normalize_symbol, now_shanghai
from core.models import PLAN_STAGES, PlanResult
from data.fields import parse_iso_date

CLAIM_STATUSES = ("running", "completed", "failed")
CLAIM_STAGES = (*PLAN_STAGES, "history_update", "cloud_sync")
OBSERVATION_STATUSES = ("observed", "pending", "missing")
OBSERVATION_DISCLAIMER = "原名单价格观察，非扣费模拟账户收益"

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class LedgerError(Exception):
    """归档、防重声明或模拟账本操作异常。"""


def _ensure_tz(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip() or ".." in run_id or not _RUN_ID_RE.match(run_id):
        raise LedgerError(f"非法的 run_id: {run_id!r}")
    return run_id


@dataclass(frozen=True)
class ArchivedRun:
    """不可变运行档案元信息与冻结计划。"""

    run_id: str
    strategy_id: str
    strategy_version: str
    stage: str
    as_of_date: str
    archived_at: datetime
    retrospective: bool
    source_run_id: str | None
    plan_path: str
    plan: PlanResult

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "run_id": self.run_id,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "stage": self.stage,
            "as_of_date": self.as_of_date,
            "archived_at": self.archived_at.isoformat(),
            "retrospective": self.retrospective,
            "source_run_id": self.source_run_id,
            "plan_path": self.plan_path,
            "plan": self.plan.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArchivedRun:
        """从字典还原 ArchivedRun。"""
        return cls(
            run_id=str(data["run_id"]),
            strategy_id=str(data["strategy_id"]),
            strategy_version=str(data["strategy_version"]),
            stage=str(data["stage"]),
            as_of_date=str(data["as_of_date"]),
            archived_at=datetime.fromisoformat(str(data["archived_at"])),
            retrospective=bool(data["retrospective"]),
            source_run_id=data.get("source_run_id"),
            plan_path=str(data["plan_path"]),
            plan=PlanResult.from_dict(data["plan"]),
        )


@dataclass(frozen=True)
class ClaimRecord:
    """定时任务原子防重声明记录。"""

    strategy_id: str
    strategy_version: str
    trading_day: str
    stage: str
    scheduled_for: datetime
    status: str
    retrospective: bool
    run_id: str | None
    error_message: str | None
    claimed_at: datetime
    updated_at: datetime

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "trading_day": self.trading_day,
            "stage": self.stage,
            "scheduled_for": self.scheduled_for.isoformat(),
            "status": self.status,
            "retrospective": self.retrospective,
            "run_id": self.run_id,
            "error_message": self.error_message,
            "claimed_at": self.claimed_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClaimRecord:
        """从字典还原 ClaimRecord。"""
        return cls(
            strategy_id=str(data["strategy_id"]),
            strategy_version=str(data["strategy_version"]),
            trading_day=str(data["trading_day"]),
            stage=str(data["stage"]),
            scheduled_for=datetime.fromisoformat(str(data["scheduled_for"])),
            status=str(data["status"]),
            retrospective=bool(data["retrospective"]),
            run_id=data.get("run_id"),
            error_message=data.get("error_message"),
            claimed_at=datetime.fromisoformat(str(data["claimed_at"])),
            updated_at=datetime.fromisoformat(str(data["updated_at"])),
        )


@dataclass(frozen=True)
class ObservationRecord:
    """原名单 T+N 价格观察记录（严禁冒充扣费模拟账本收益）。"""

    run_id: str
    symbol: str
    horizon: int
    revision: int
    target_date: str | None
    status: str
    base_price: float | None
    target_price: float | None
    return_pct: float | None
    entry_triggered: bool | None
    trigger_detail: str | None
    missing_reason: str | None
    source: str | None
    checked_at: datetime
    disclaimer: str = OBSERVATION_DISCLAIMER

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        if self.status not in OBSERVATION_STATUSES:
            raise ValueError(f"ObservationRecord.status 非法: {self.status!r}")
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or self.horizon < 1:
            raise ValueError(f"ObservationRecord.horizon 必须为正整数: {self.horizon!r}")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 1:
            raise ValueError(f"ObservationRecord.revision 必须为正整数: {self.revision!r}")

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "run_id": self.run_id,
            "symbol": self.symbol,
            "horizon": self.horizon,
            "revision": self.revision,
            "target_date": self.target_date,
            "status": self.status,
            "base_price": self.base_price,
            "target_price": self.target_price,
            "return_pct": self.return_pct,
            "entry_triggered": self.entry_triggered,
            "trigger_detail": self.trigger_detail,
            "missing_reason": self.missing_reason,
            "source": self.source,
            "checked_at": self.checked_at.isoformat(),
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObservationRecord:
        """从字典还原 ObservationRecord。"""
        return cls(
            run_id=str(data["run_id"]),
            symbol=str(data["symbol"]),
            horizon=int(data["horizon"]),
            revision=int(data["revision"]),
            target_date=data.get("target_date"),
            status=str(data["status"]),
            base_price=data.get("base_price"),
            target_price=data.get("target_price"),
            return_pct=data.get("return_pct"),
            entry_triggered=data.get("entry_triggered"),
            trigger_detail=data.get("trigger_detail"),
            missing_reason=data.get("missing_reason"),
            source=data.get("source"),
            checked_at=datetime.fromisoformat(str(data["checked_at"])),
            disclaimer=str(data.get("disclaimer") or OBSERVATION_DISCLAIMER),
        )


def _db_path(settings: Settings) -> Path:
    runs_dir = settings.path("runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    return runs_dir / "ledger.sqlite"


def _connect(settings: Settings) -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path(settings)), timeout=10)
    conn.row_factory = sqlite3.Row
    with conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS run_index ("
            "run_id TEXT PRIMARY KEY, "
            "strategy_id TEXT NOT NULL, "
            "strategy_version TEXT NOT NULL, "
            "stage TEXT NOT NULL, "
            "as_of_date TEXT NOT NULL, "
            "archived_at TEXT NOT NULL, "
            "retrospective INTEGER NOT NULL, "
            "source_run_id TEXT, "
            "plan_path TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS scheduled_claims ("
            "strategy_id TEXT NOT NULL, "
            "strategy_version TEXT NOT NULL, "
            "trading_day TEXT NOT NULL, "
            "stage TEXT NOT NULL, "
            "scheduled_for TEXT NOT NULL, "
            "status TEXT NOT NULL, "
            "retrospective INTEGER NOT NULL, "
            "run_id TEXT, "
            "error_message TEXT, "
            "claimed_at TEXT NOT NULL, "
            "updated_at TEXT NOT NULL, "
            "PRIMARY KEY (strategy_id, strategy_version, trading_day, stage))"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS observations ("
            "run_id TEXT NOT NULL, "
            "symbol TEXT NOT NULL, "
            "horizon INTEGER NOT NULL, "
            "revision INTEGER NOT NULL, "
            "target_date TEXT, "
            "status TEXT NOT NULL, "
            "base_price REAL, "
            "target_price REAL, "
            "return_pct REAL, "
            "entry_triggered INTEGER, "
            "trigger_detail TEXT, "
            "missing_reason TEXT, "
            "source TEXT, "
            "checked_at TEXT NOT NULL, "
            "PRIMARY KEY (run_id, symbol, horizon, revision))"
        )
    return conn


def archive_plan(
    settings: Settings,
    plan: PlanResult,
    *,
    run_id: str | None = None,
    retrospective: bool = False,
    source_run_id: str | None = None,
    now: datetime | None = None,
) -> ArchivedRun:
    """不可变归档策略计划；同 run_id 已存在时拒绝原地覆盖。"""
    if not isinstance(plan, PlanResult):
        raise TypeError("plan 必须为 PlanResult")

    runs_dir = settings.path("runs")
    rid = (
        _validate_run_id(run_id)
        if run_id is not None
        else f"{plan.as_of_date.replace('-', '')}_{plan.strategy_id}_v{plan.strategy_version}_{plan.stage}_{uuid.uuid4().hex[:8]}"
    )
    rel_path = f"{rid}/plan.json"
    plan_file = runs_dir / rid / "plan.json"
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    archived_at = _ensure_tz(now or now_shanghai())

    payload_text = json.dumps(plan.to_dict(), ensure_ascii=False, indent=2)
    try:
        with open(plan_file, "x", encoding="utf-8") as fp:
            fp.write(payload_text)
    except FileExistsError as exc:
        raise LedgerError(f"运行档案 {rid} 已存在，禁止原地覆盖") from exc

    try:
        with closing(_connect(settings)) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO run_index "
                    "(run_id, strategy_id, strategy_version, stage, as_of_date, archived_at, retrospective, source_run_id, plan_path) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        rid,
                        plan.strategy_id,
                        plan.strategy_version,
                        plan.stage,
                        plan.as_of_date,
                        archived_at.isoformat(),
                        1 if retrospective else 0,
                        source_run_id,
                        rel_path,
                    ),
                )
    except Exception:
        try:
            plan_file.unlink()
            if not any(plan_file.parent.iterdir()):
                plan_file.parent.rmdir()
        except OSError:
            pass
        raise

    return ArchivedRun(
        run_id=rid,
        strategy_id=plan.strategy_id,
        strategy_version=plan.strategy_version,
        stage=plan.stage,
        as_of_date=plan.as_of_date,
        archived_at=archived_at,
        retrospective=retrospective,
        source_run_id=source_run_id,
        plan_path=rel_path,
        plan=plan,
    )


def load_run(settings: Settings, run_id: str) -> ArchivedRun:
    """按 run_id 读取不可变运行档案。"""
    rid = _validate_run_id(run_id)
    with closing(_connect(settings)) as conn:
        row = conn.execute("SELECT * FROM run_index WHERE run_id = ?", (rid,)).fetchone()
    if row is None:
        raise LedgerError(f"未找到运行档案: {rid}")
    plan_file = settings.path("runs") / str(row["plan_path"])
    if not plan_file.is_file():
        raise LedgerError(f"运行档案文件缺失: {plan_file}")
    payload = json.loads(plan_file.read_text(encoding="utf-8"))
    return ArchivedRun(
        run_id=str(row["run_id"]),
        strategy_id=str(row["strategy_id"]),
        strategy_version=str(row["strategy_version"]),
        stage=str(row["stage"]),
        as_of_date=str(row["as_of_date"]),
        archived_at=datetime.fromisoformat(str(row["archived_at"])),
        retrospective=bool(row["retrospective"]),
        source_run_id=row["source_run_id"],
        plan_path=str(row["plan_path"]),
        plan=PlanResult.from_dict(payload),
    )


def list_runs(
    settings: Settings,
    *,
    strategy_id: str | None = None,
    stage: str | None = None,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """按归档时间降序返回运行档案只读摘要列表。"""
    clauses: list[str] = []
    args: list[Any] = []
    if strategy_id is not None:
        clauses.append("strategy_id = ?")
        args.append(strategy_id)
    if stage is not None:
        if stage not in PLAN_STAGES:
            raise ValueError(f"stage 非法: {stage!r}")
        clauses.append("stage = ?")
        args.append(stage)
    if as_of_date is not None:
        clauses.append("as_of_date = ?")
        args.append(parse_iso_date(as_of_date, "as_of_date").isoformat())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with closing(_connect(settings)) as conn:
        rows = conn.execute(
            f"SELECT * FROM run_index {where_sql} ORDER BY archived_at DESC, run_id DESC",
            tuple(args),
        ).fetchall()

    return [
        {
            "run_id": str(r["run_id"]),
            "strategy_id": str(r["strategy_id"]),
            "strategy_version": str(r["strategy_version"]),
            "stage": str(r["stage"]),
            "as_of_date": str(r["as_of_date"]),
            "archived_at": str(r["archived_at"]),
            "retrospective": bool(r["retrospective"]),
            "source_run_id": r["source_run_id"],
            "plan_path": str(r["plan_path"]),
        }
        for r in rows
    ]


def acquire_claim(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    trading_day: str | date,
    stage: str,
    scheduled_for: datetime,
    *,
    retrospective: bool = False,
    allow_retry_failed: bool = False,
    now: datetime | None = None,
) -> bool:
    """以 SQLite 主键 + INSERT OR IGNORE 原子认领定时执行窗口，永久保留记录。

    当 `allow_retry_failed=True` 时，仅允许对同一窗口下状态为 `failed` 的既有记录重新原子接管为 `running`；
    对 `running` 与 `completed` 状态仍严格防重，避免交易策略重复下单。
    """
    if stage not in CLAIM_STAGES:
        raise ValueError(f"stage 非法: {stage!r}")
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat()
    sched_iso = _ensure_tz(scheduled_for).isoformat()
    now_iso = _ensure_tz(now or now_shanghai()).isoformat()

    with closing(_connect(settings)) as conn:
        with conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO scheduled_claims "
                "(strategy_id, strategy_version, trading_day, stage, scheduled_for, status, retrospective, run_id, error_message, claimed_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'running', ?, NULL, NULL, ?, ?)",
                (
                    strategy_id,
                    strategy_version,
                    day_iso,
                    stage,
                    sched_iso,
                    1 if retrospective else 0,
                    now_iso,
                    now_iso,
                ),
            )
            if cursor.rowcount == 1:
                return True
            if allow_retry_failed:
                retry_cur = conn.execute(
                    "UPDATE scheduled_claims "
                    "SET status = 'running', scheduled_for = ?, retrospective = ?, run_id = NULL, error_message = NULL, updated_at = ? "
                    "WHERE strategy_id = ? AND strategy_version = ? AND trading_day = ? AND stage = ? AND status = 'failed'",
                    (
                        sched_iso,
                        1 if retrospective else 0,
                        now_iso,
                        strategy_id,
                        strategy_version,
                        day_iso,
                        stage,
                    ),
                )
                return retry_cur.rowcount == 1
            return False


def mark_claim_completed(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    trading_day: str | date,
    stage: str,
    run_id: str,
    *,
    now: datetime | None = None,
) -> None:
    """将已认领任务标记为 completed 并绑定生成的 run_id。"""
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat()
    now_iso = _ensure_tz(now or now_shanghai()).isoformat()
    with closing(_connect(settings)) as conn:
        with conn:
            cursor = conn.execute(
                "UPDATE scheduled_claims SET status = 'completed', run_id = ?, error_message = NULL, updated_at = ? "
                "WHERE strategy_id = ? AND strategy_version = ? AND trading_day = ? AND stage = ?",
                (run_id, now_iso, strategy_id, strategy_version, day_iso, stage),
            )
            if cursor.rowcount == 0:
                raise LedgerError("未找到对应的 claim 记录，无法标记完成")


def mark_claim_failed(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    trading_day: str | date,
    stage: str,
    error_message: str,
    *,
    now: datetime | None = None,
) -> None:
    """将已认领任务标记为 failed，保留记录而不释放认领以防自动重试重复执行。"""
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat()
    now_iso = _ensure_tz(now or now_shanghai()).isoformat()
    msg = str(error_message)[:500]
    with closing(_connect(settings)) as conn:
        with conn:
            cursor = conn.execute(
                "UPDATE scheduled_claims SET status = 'failed', error_message = ?, updated_at = ? "
                "WHERE strategy_id = ? AND strategy_version = ? AND trading_day = ? AND stage = ?",
                (msg, now_iso, strategy_id, strategy_version, day_iso, stage),
            )
            if cursor.rowcount == 0:
                raise LedgerError("未找到对应的 claim 记录，无法标记失败")


def get_claim(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    trading_day: str | date,
    stage: str,
) -> ClaimRecord | None:
    """读取单条定时认领记录。"""
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat()
    with closing(_connect(settings)) as conn:
        row = conn.execute(
            "SELECT * FROM scheduled_claims "
            "WHERE strategy_id = ? AND strategy_version = ? AND trading_day = ? AND stage = ?",
            (strategy_id, strategy_version, day_iso, stage),
        ).fetchone()
    if row is None:
        return None
    return ClaimRecord(
        strategy_id=str(row["strategy_id"]),
        strategy_version=str(row["strategy_version"]),
        trading_day=str(row["trading_day"]),
        stage=str(row["stage"]),
        scheduled_for=datetime.fromisoformat(str(row["scheduled_for"])),
        status=str(row["status"]),
        retrospective=bool(row["retrospective"]),
        run_id=row["run_id"],
        error_message=row["error_message"],
        claimed_at=datetime.fromisoformat(str(row["claimed_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
    )


def save_observations(
    settings: Settings,
    run_id: str,
    records: list[ObservationRecord],
) -> int:
    """追加写入新修订版观察记录，永不覆盖既有修订。"""
    rid = _validate_run_id(run_id)
    with closing(_connect(settings)) as conn:
        exists = conn.execute("SELECT 1 FROM run_index WHERE run_id = ?", (rid,)).fetchone()
        if exists is None:
            raise LedgerError(f"运行档案不存在，无法写入观察记录: {rid}")
        row = conn.execute(
            "SELECT COALESCE(MAX(revision), 0) AS max_rev FROM observations WHERE run_id = ?",
            (rid,),
        ).fetchone()
        next_rev = int(row["max_rev"]) + 1
        with conn:
            for rec in records:
                if rec.run_id != rid:
                    raise LedgerError(f"观察记录 run_id={rec.run_id!r} 与目标 {rid!r} 不一致")
                conn.execute(
                    "INSERT INTO observations "
                    "(run_id, symbol, horizon, revision, target_date, status, base_price, target_price, return_pct, "
                    "entry_triggered, trigger_detail, missing_reason, source, checked_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        rid,
                        rec.symbol,
                        rec.horizon,
                        next_rev,
                        rec.target_date,
                        rec.status,
                        rec.base_price,
                        rec.target_price,
                        rec.return_pct,
                        None if rec.entry_triggered is None else (1 if rec.entry_triggered else 0),
                        rec.trigger_detail,
                        rec.missing_reason,
                        rec.source,
                        rec.checked_at.isoformat(),
                    ),
                )
    return next_rev


def get_observations(
    settings: Settings,
    run_id: str,
    *,
    latest_only: bool = True,
) -> list[ObservationRecord]:
    """查询指定运行档案的原名单价格观察记录。"""
    rid = _validate_run_id(run_id)
    with closing(_connect(settings)) as conn:
        if latest_only:
            rows = conn.execute(
                "SELECT * FROM observations WHERE run_id = ? "
                "AND revision = (SELECT COALESCE(MAX(revision), 0) FROM observations WHERE run_id = ?) "
                "ORDER BY horizon ASC, symbol ASC",
                (rid, rid),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM observations WHERE run_id = ? ORDER BY revision ASC, horizon ASC, symbol ASC",
                (rid,),
            ).fetchall()
    return [
        ObservationRecord(
            run_id=str(r["run_id"]),
            symbol=str(r["symbol"]),
            horizon=int(r["horizon"]),
            revision=int(r["revision"]),
            target_date=r["target_date"],
            status=str(r["status"]),
            base_price=r["base_price"],
            target_price=r["target_price"],
            return_pct=r["return_pct"],
            entry_triggered=None if r["entry_triggered"] is None else bool(r["entry_triggered"]),
            trigger_detail=r["trigger_detail"],
            missing_reason=r["missing_reason"],
            source=r["source"],
            checked_at=datetime.fromisoformat(str(r["checked_at"])),
        )
        for r in rows
    ]


def get_all_latest_observations(
    settings: Settings,
    *,
    run_ids: Sequence[str] | None = None,
) -> dict[str, list[ObservationRecord]]:
    """单连接批量查询多条运行档案各自最新修订版的原名单观察记录（只读，避免 N+1 SQLite 建连）。"""
    db_file = settings.path("runs") / "ledger.sqlite"
    if not db_file.is_file():
        return {}
    if run_ids is not None:
        uniq_ids = list(dict.fromkeys(_validate_run_id(rid) for rid in run_ids))
        if not uniq_ids:
            return {}
    else:
        uniq_ids = None

    grouped: dict[str, list[ObservationRecord]] = {}
    with closing(_connect(settings)) as conn:
        if uniq_ids is None:
            rows = conn.execute(
                "SELECT o.* FROM observations o "
                "INNER JOIN ("
                "  SELECT run_id, MAX(revision) AS max_rev FROM observations GROUP BY run_id"
                ") m ON o.run_id = m.run_id AND o.revision = m.max_rev "
                "ORDER BY o.run_id ASC, o.horizon ASC, o.symbol ASC"
            ).fetchall()
        else:
            rows = []
            chunk_size = 400
            for idx in range(0, len(uniq_ids), chunk_size):
                chunk = uniq_ids[idx : idx + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows.extend(
                    conn.execute(
                        f"SELECT o.* FROM observations o "
                        f"INNER JOIN ("
                        f"  SELECT run_id, MAX(revision) AS max_rev FROM observations "
                        f"  WHERE run_id IN ({placeholders}) GROUP BY run_id"
                        f") m ON o.run_id = m.run_id AND o.revision = m.max_rev "
                        f"ORDER BY o.run_id ASC, o.horizon ASC, o.symbol ASC",
                        tuple(chunk),
                    ).fetchall()
                )
    for r in rows:
        rid = str(r["run_id"])
        grouped.setdefault(rid, []).append(
            ObservationRecord(
                run_id=rid,
                symbol=str(r["symbol"]),
                horizon=int(r["horizon"]),
                revision=int(r["revision"]),
                target_date=r["target_date"],
                status=str(r["status"]),
                base_price=r["base_price"],
                target_price=r["target_price"],
                return_pct=r["return_pct"],
                entry_triggered=None if r["entry_triggered"] is None else bool(r["entry_triggered"]),
                trigger_detail=r["trigger_detail"],
                missing_reason=r["missing_reason"],
                source=r["source"],
                checked_at=datetime.fromisoformat(str(r["checked_at"])),
            )
        )
    return grouped
