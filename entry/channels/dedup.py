"""跨平台 SQLite 推送幂等防重账本（<private>/data/channels/dispatch_ledger.sqlite，纯标准库）。

采用 SQLite `BEGIN IMMEDIATE` + 主键 `(trading_day, stage, channel, target_fp)` 原子认领：
- 跨 Windows / Linux 无文件锁兼容问题；
- 记录 `content_sha256` 与 `pending` / `sent` / `failed` 状态；
- 失败记录永久保留，防止定时重试重复轰炸；仅显式 `force=True` 允许重推；
- `dry_run=True` 仅做只读预检，绝不写入或占锁认领槽位。
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
from pathlib import Path
import sqlite3
from typing import Any

from core.config import Settings
from core.market import SHANGHAI, now_shanghai

CLAIM_STATUSES = ("pending", "sent", "failed")


def compute_content_sha256(text: str) -> str:
    """计算外发内容的 SHA-256 摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ensure_tz(dt: datetime | None) -> datetime:
    val = dt or now_shanghai()
    return val.astimezone(SHANGHAI) if val.tzinfo is not None else val.replace(tzinfo=SHANGHAI)


def _normalize_day(trading_day: str | date) -> str:
    if isinstance(trading_day, datetime):
        return trading_day.date().isoformat()
    if isinstance(trading_day, date):
        return trading_day.isoformat()
    text = str(trading_day).strip()
    parsed = date.fromisoformat(text)
    if parsed.isoformat() != text:
        raise ValueError(f"trading_day 必须为 YYYY-MM-DD: {trading_day!r}")
    return text


def dispatch_db_path(settings: Settings) -> Path:
    """返回推送防重账本 SQLite 路径。"""
    ch_dir = settings.path("data") / "channels"
    ch_dir.mkdir(parents=True, exist_ok=True)
    return ch_dir / "dispatch_ledger.sqlite"


def _connect(settings: Settings) -> sqlite3.Connection:
    conn = sqlite3.connect(str(dispatch_db_path(settings)), timeout=15)
    conn.row_factory = sqlite3.Row
    with conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS dispatch_claims ("
            "trading_day TEXT NOT NULL, "
            "stage TEXT NOT NULL, "
            "channel TEXT NOT NULL, "
            "target_fp TEXT NOT NULL, "
            "content_sha256 TEXT NOT NULL, "
            "status TEXT NOT NULL, "
            "attempt_count INTEGER NOT NULL DEFAULT 1, "
            "detail TEXT, "
            "error_message TEXT, "
            "claimed_at TEXT NOT NULL, "
            "updated_at TEXT NOT NULL, "
            "PRIMARY KEY (trading_day, stage, channel, target_fp))"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_dispatch_claims_day_ch "
            "ON dispatch_claims (trading_day DESC, channel)"
        )
    return conn


@dataclass(frozen=True)
class DispatchClaimRecord:
    """单条通道推送防重认领记录。"""

    trading_day: str
    stage: str
    channel: str
    target_fp: str
    content_sha256: str
    status: str
    attempt_count: int
    detail: str | None
    error_message: str | None
    claimed_at: datetime
    updated_at: datetime

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "trading_day": self.trading_day,
            "stage": self.stage,
            "channel": self.channel,
            "target_fp": self.target_fp,
            "content_sha256": self.content_sha256,
            "status": self.status,
            "attempt_count": self.attempt_count,
            "detail": self.detail,
            "error_message": self.error_message,
            "claimed_at": self.claimed_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


def _row_to_record(row: sqlite3.Row) -> DispatchClaimRecord:
    return DispatchClaimRecord(
        trading_day=str(row["trading_day"]),
        stage=str(row["stage"]),
        channel=str(row["channel"]),
        target_fp=str(row["target_fp"]),
        content_sha256=str(row["content_sha256"]),
        status=str(row["status"]),
        attempt_count=int(row["attempt_count"]),
        detail=row["detail"],
        error_message=row["error_message"],
        claimed_at=datetime.fromisoformat(str(row["claimed_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
    )


def get_dispatch_claim(
    settings: Settings,
    *,
    trading_day: str | date,
    stage: str,
    channel: str,
    target_fp: str,
) -> DispatchClaimRecord | None:
    """查询单条推送防重记录。"""
    day_iso = _normalize_day(trading_day)
    with closing(_connect(settings)) as conn:
        row = conn.execute(
            "SELECT * FROM dispatch_claims "
            "WHERE trading_day = ? AND stage = ? AND channel = ? AND target_fp = ?",
            (day_iso, stage, channel, target_fp),
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def claim_dispatch(
    settings: Settings,
    *,
    trading_day: str | date,
    stage: str,
    channel: str,
    target_fp: str,
    content_sha256: str,
    dry_run: bool = False,
    force: bool = False,
    now: datetime | None = None,
) -> tuple[bool, DispatchClaimRecord | None]:
    """使用跨平台 SQLite `BEGIN IMMEDIATE` 原子认领推送窗口。

    返回 `(acquired, record)`：
    - `dry_run=True`：只读检查，绝不写入数据库；已有记录且 `not force` 返回 `(False, existing)`，否则 `(True, existing)`；
    - `dry_run=False`：若主键已存在（无论 pending / sent / failed）且 `not force`，返回 `(False, existing)`；
      若不存在或 `force=True`，写入/重置为 `pending` 并返回 `(True, record)`。
    """
    day_iso = _normalize_day(trading_day)
    if not stage.strip() or not channel.strip() or not target_fp.strip():
        raise ValueError("stage / channel / target_fp 均不能为空")

    if dry_run:
        existing = get_dispatch_claim(
            settings,
            trading_day=day_iso,
            stage=stage,
            channel=channel,
            target_fp=target_fp,
        )
        if existing is not None and not force:
            return False, existing
        return True, existing

    now_dt = _ensure_tz(now)
    now_iso = now_dt.isoformat()
    with closing(_connect(settings)) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT * FROM dispatch_claims "
                "WHERE trading_day = ? AND stage = ? AND channel = ? AND target_fp = ?",
                (day_iso, stage, channel, target_fp),
            ).fetchone()
            if row is not None:
                if not force:
                    conn.execute("COMMIT")
                    return False, _row_to_record(row)
                new_attempts = int(row["attempt_count"]) + 1
                conn.execute(
                    "UPDATE dispatch_claims SET "
                    "content_sha256 = ?, status = 'pending', attempt_count = ?, "
                    "detail = NULL, error_message = NULL, updated_at = ? "
                    "WHERE trading_day = ? AND stage = ? AND channel = ? AND target_fp = ?",
                    (content_sha256, new_attempts, now_iso, day_iso, stage, channel, target_fp),
                )
            else:
                conn.execute(
                    "INSERT INTO dispatch_claims ("
                    "trading_day, stage, channel, target_fp, content_sha256, status, "
                    "attempt_count, detail, error_message, claimed_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, 'pending', 1, NULL, NULL, ?, ?)",
                    (day_iso, stage, channel, target_fp, content_sha256, now_iso, now_iso),
                )
            fresh = conn.execute(
                "SELECT * FROM dispatch_claims "
                "WHERE trading_day = ? AND stage = ? AND channel = ? AND target_fp = ?",
                (day_iso, stage, channel, target_fp),
            ).fetchone()
            conn.execute("COMMIT")
            return True, (_row_to_record(fresh) if fresh is not None else None)
        except Exception:
            conn.execute("ROLLBACK")
            raise


def mark_dispatch_sent(
    settings: Settings,
    *,
    trading_day: str | date,
    stage: str,
    channel: str,
    target_fp: str,
    detail: str | None = None,
    now: datetime | None = None,
) -> None:
    """将已认领推送标记为 sent。"""
    day_iso = _normalize_day(trading_day)
    now_iso = _ensure_tz(now).isoformat()
    with closing(_connect(settings)) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            cur = conn.execute(
                "UPDATE dispatch_claims SET status = 'sent', detail = ?, error_message = NULL, updated_at = ? "
                "WHERE trading_day = ? AND stage = ? AND channel = ? AND target_fp = ?",
                (detail[:500] if detail else None, now_iso, day_iso, stage, channel, target_fp),
            )
            conn.execute("COMMIT")
            if cur.rowcount == 0:
                raise LookupError("未找到对应的推送防重认领记录，无法标记 sent")
        except Exception:
            conn.execute("ROLLBACK")
            raise


def mark_dispatch_failed(
    settings: Settings,
    *,
    trading_day: str | date,
    stage: str,
    channel: str,
    target_fp: str,
    error_message: str,
    now: datetime | None = None,
) -> None:
    """将已认领推送标记为 failed 并永久保留记录，防止定时重试重复轰炸。"""
    day_iso = _normalize_day(trading_day)
    now_iso = _ensure_tz(now).isoformat()
    msg = str(error_message)[:500]
    with closing(_connect(settings)) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            cur = conn.execute(
                "UPDATE dispatch_claims SET status = 'failed', error_message = ?, updated_at = ? "
                "WHERE trading_day = ? AND stage = ? AND channel = ? AND target_fp = ?",
                (msg, now_iso, day_iso, stage, channel, target_fp),
            )
            conn.execute("COMMIT")
            if cur.rowcount == 0:
                raise LookupError("未找到对应的推送防重认领记录，无法标记 failed")
        except Exception:
            conn.execute("ROLLBACK")
            raise


def list_dispatch_claims(
    settings: Settings,
    *,
    trading_day: str | date | None = None,
    channel: str | None = None,
    limit: int = 50,
) -> list[DispatchClaimRecord]:
    """按更新时间倒序列举推送防重记录。"""
    clauses: list[str] = []
    args: list[Any] = []
    if trading_day is not None:
        clauses.append("trading_day = ?")
        args.append(_normalize_day(trading_day))
    if channel is not None and channel.strip():
        clauses.append("channel = ?")
        args.append(channel.strip())
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(int(limit), 500))
    with closing(_connect(settings)) as conn:
        rows = conn.execute(
            f"SELECT * FROM dispatch_claims {where_sql} ORDER BY updated_at DESC LIMIT ?",
            (*args, safe_limit),
        ).fetchall()
    return [_row_to_record(r) for r in rows]
