"""策略执行窗口解析、事后补查判定与 Windows 任务计划程序脚本生成（纯标准库）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
import os
from pathlib import Path
import re
import time as time_mod
from typing import Any

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI, now_shanghai
from data.fields import parse_iso_date
from ledger import CLAIM_STAGES
from strategies import StrategyRegistry, discover_strategies

_SAFE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SAFE_STAGE_RE = re.compile(r"^(?:draft|confirm|history_update|cloud_sync)$")

HISTORY_UPDATE_TASK_ID = "local_history"
HISTORY_UPDATE_TASK_VERSION = "1.0.0"
CLOUD_SYNC_TASK_ID = "cloud_archive"
CLOUD_SYNC_TASK_VERSION = "1.0.0"
CLOUD_CATCHUP_TASK_ID = "cloud_catchup"
CLOUD_CATCHUP_TASK_VERSION = "1.0.0"

WINDOW_SPECS: dict[str, dict[str, Any]] = {
    "history_update": {
        "stage": "history_update",
        "trigger_time": "16:05",
        "cutoff_time": (23, 59),
        "description": "盘后拉取扶摇 10 日增量日线与复权事件更新本地历史库",
    },
    "cloud_sync": {
        "stage": "cloud_sync",
        "trigger_time": "16:12",
        "cutoff_time": (23, 59),
        "description": "盘后补齐辅助特征、全库体检校验并增量同步至 Google Drive",
    },
    "cloud_catchup": {
        "stage": "cloud_sync",
        "trigger_time": "20:30",
        "cutoff_time": (23, 59),
        "description": "晚间补齐延迟发布的龙虎榜/大宗/陆股通与 5m/1m 分钟线增量至 Google Drive",
    },
    "post_close": {
        "stage": "draft",
        "trigger_time": "16:15",
        "cutoff_time": (23, 59),
        "description": "盘后清算与日线数据入库后初选",
    },
    "pre_open_auction": {
        "stage": "confirm",
        "trigger_time": "09:16",
        "earliest_time": (9, 15),
        "cutoff_time": (9, 30),
        "description": "早盘集合竞价窗口前实时复核",
    },
    "post_auction_0926": {
        "stage": "confirm",
        "trigger_time": "09:26",
        "earliest_time": (9, 25),
        "cutoff_time": (9, 30),
        "description": "集合竞价出价后、开盘前复核与模拟买入",
    },
    "pre_close_1450": {
        "stage": "confirm",
        "trigger_time": "14:48",
        "earliest_time": (14, 40),
        "cutoff_time": (15, 0),
        "description": "尾盘交易窗口前实时复核",
    },
}


@dataclass(frozen=True)
class ScheduledTaskSpec:
    """单条策略定时任务规格。"""

    task_name: str
    strategy_id: str
    strategy_version: str
    stage: str
    window: str
    trigger_time: str
    days: tuple[str, ...]
    command_args: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "task_name": self.task_name,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "stage": self.stage,
            "window": self.window,
            "trigger_time": self.trigger_time,
            "days": list(self.days),
            "command_args": list(self.command_args),
        }


def _ensure_shanghai(dt: datetime) -> datetime:
    return dt.astimezone(SHANGHAI) if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


def scheduled_datetime_for(trading_day: str | date, window: str) -> datetime:
    """计算指定交易日与策略窗口对应的计划触发上海时间。"""
    if window not in WINDOW_SPECS:
        raise ValueError(f"未知定时窗口: {window!r}")
    day_d = parse_iso_date(trading_day, "trading_day")
    hh_str, mm_str = str(WINDOW_SPECS[window]["trigger_time"]).split(":", 1)
    return datetime.combine(day_d, time(int(hh_str), int(mm_str)), tzinfo=SHANGHAI)


def earliest_datetime_for(trading_day: str | date, window: str) -> datetime | None:
    """计算指定交易日与策略窗口对应的最早允许执行上海时间（未配置 earliest_time 返回 None）。"""
    spec = WINDOW_SPECS.get(window)
    if spec is None:
        return None
    earliest = spec.get("earliest_time")
    if not isinstance(earliest, (tuple, list)) or len(earliest) != 2:
        return None
    day_d = parse_iso_date(trading_day, "trading_day")
    return datetime.combine(day_d, time(int(earliest[0]), int(earliest[1])), tzinfo=SHANGHAI)


def is_retrospective_run(
    stage: str,
    window: str,
    trading_day: str | date,
    now: datetime | None = None,
) -> bool:
    """判断本次运行是否已错过约定交易窗口而属于事后补查。"""
    if stage not in CLAIM_STAGES:
        raise ValueError(f"stage 非法: {stage!r}")
    day_iso = parse_iso_date(trading_day, "trading_day").isoformat()
    now_dt = _ensure_shanghai(now or now_shanghai())
    today_iso = now_dt.date().isoformat()
    if day_iso < today_iso:
        return True
    if day_iso > today_iso:
        return False
    spec = WINDOW_SPECS.get(window)
    if spec is not None and spec["stage"] == stage:
        cut_h, cut_m = spec["cutoff_time"]
        cutoff_dt = datetime.combine(now_dt.date(), time(cut_h, cut_m), tzinfo=SHANGHAI)
        return now_dt > cutoff_dt
    return False


def build_history_update_task_spec() -> ScheduledTaskSpec:
    """构造交易日 16:05 本地日线历史库自动增量更新定时任务规格。"""
    win_cfg = WINDOW_SPECS["history_update"]
    return ScheduledTaskSpec(
        task_name="QuantLocal_local_history_update",
        strategy_id=HISTORY_UPDATE_TASK_ID,
        strategy_version=HISTORY_UPDATE_TASK_VERSION,
        stage="history_update",
        window="history_update",
        trigger_time=str(win_cfg["trigger_time"]),
        days=("MON", "TUE", "WED", "THU", "FRI"),
        command_args=("data", "history-update", "--scheduled"),
    )


def build_cloud_sync_task_spec() -> ScheduledTaskSpec:
    """构造交易日 16:12 辅助特征补齐、全库体检与 Google Drive 增量同步定时任务规格。"""
    win_cfg = WINDOW_SPECS["cloud_sync"]
    return ScheduledTaskSpec(
        task_name="QuantLocal_cloud_archive_sync",
        strategy_id=CLOUD_SYNC_TASK_ID,
        strategy_version=CLOUD_SYNC_TASK_VERSION,
        stage="cloud_sync",
        window="cloud_sync",
        trigger_time=str(win_cfg["trigger_time"]),
        days=("MON", "TUE", "WED", "THU", "FRI"),
        command_args=("backtest", "cloud-sync", "--scheduled"),
    )


def build_cloud_catchup_task_spec() -> ScheduledTaskSpec:
    """构造交易日 20:30 晚间延迟辅助表与 5m/1m 分钟线增量补齐至 Google Drive 定时任务规格。"""
    win_cfg = WINDOW_SPECS["cloud_catchup"]
    return ScheduledTaskSpec(
        task_name="QuantLocal_cloud_catchup_sync",
        strategy_id=CLOUD_CATCHUP_TASK_ID,
        strategy_version=CLOUD_CATCHUP_TASK_VERSION,
        stage="cloud_sync",
        window="cloud_catchup",
        trigger_time=str(win_cfg["trigger_time"]),
        days=("MON", "TUE", "WED", "THU", "FRI"),
        command_args=("backtest", "cloud-sync", "--scheduled", "--catchup"),
    )


def build_schedule_specs(
    settings: Settings | None = None,
    *,
    strategy_id: str | None = None,
    strategy_ids: list[str] | tuple[str, ...] | None = None,
    include_history_update: bool | None = None,
    include_cloud_sync: bool | None = None,
    auto_sim: bool = True,
    strategy_registry: StrategyRegistry | None = None,
) -> list[ScheduledTaskSpec]:
    """根据策略 META[schedule] 与盘后日线/云端同步窗口枚举 Windows 定时任务规格列表。"""
    if strategy_id is not None and strategy_ids is not None:
        raise ValueError("strategy_id 与 strategy_ids 不能同时指定")
    reg = strategy_registry if strategy_registry is not None else discover_strategies(settings)
    if strategy_id is not None:
        specs = [reg.require(strategy_id)]
    elif strategy_ids is not None:
        uniq = list(dict.fromkeys(str(sid).strip() for sid in strategy_ids if str(sid).strip()))
        specs = [reg.require(sid) for sid in uniq]
    else:
        specs = reg.list_strategies()

    tasks: list[ScheduledTaskSpec] = []
    want_history = (strategy_id is None) if include_history_update is None else include_history_update
    if want_history:
        tasks.append(build_history_update_task_spec())
    want_cloud = (strategy_id is None) if include_cloud_sync is None else include_cloud_sync
    if want_cloud:
        tasks.append(build_cloud_sync_task_spec())
        tasks.append(build_cloud_catchup_task_spec())

    for spec in specs:
        if not _SAFE_ID_RE.match(spec.id):
            raise ValueError(f"策略 id 含不安全字符，禁止生成任务名: {spec.id!r}")
        for stage, window in (("draft", spec.draft_window), ("confirm", spec.confirm_window)):
            if window == "none":
                continue
            win_cfg = WINDOW_SPECS.get(window)
            if win_cfg is None or win_cfg["stage"] != stage:
                raise ValueError(f"策略 {spec.id} 阶段 {stage} 的窗口 {window!r} 不受支持")
            if not _SAFE_STAGE_RE.match(stage):
                raise ValueError(f"非法阶段: {stage!r}")
            cmd_args: tuple[str, ...] = ("run", stage, spec.id, "--scheduled", "--export-report")
            if stage == "confirm" and auto_sim:
                cmd_args = (*cmd_args, "--auto-sim")
            tasks.append(
                ScheduledTaskSpec(
                    task_name=f"QuantLocal_{spec.id}_{stage}",
                    strategy_id=spec.id,
                    strategy_version=spec.version,
                    stage=stage,
                    window=window,
                    trigger_time=str(win_cfg["trigger_time"]),
                    days=("MON", "TUE", "WED", "THU", "FRI"),
                    command_args=cmd_args,
                )
            )
    return tasks


def _ps_single_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _ps_portable_path_expr(path: Path) -> str:
    """将位于当前用户主目录下的路径渲染为可移植的 `Join-Path $HOME '...'`，避免写死本机用户名。"""
    resolved = path.resolve()
    home = Path.home().resolve()
    try:
        rel = resolved.relative_to(home)
    except ValueError:
        return _ps_single_quote(str(resolved))
    if not rel.parts:
        return "$HOME"
    rel_win = "\\".join(rel.parts)
    return f"Join-Path $HOME {_ps_single_quote(rel_win)}"


def render_windows_schedule_script(
    specs: list[ScheduledTaskSpec],
    *,
    repo_dir: Path | None = None,
    private_dir: Path | None = None,
) -> str:
    """生成用于注册或注销 Windows 任务计划程序任务的 PowerShell 脚本（仅生成不自动执行）。

    路径按 显式脚本参数 > 环境变量（QUANT_LOCAL_REPO_DIR / QUANT_PRIVATE_DIR / QUANT_UV_EXE）>
    可移植默认表达式（$HOME 相对路径）动态解析，不把本机用户名写死在脚本中。
    """
    resolved_repo = (repo_dir or SOURCE_ROOT).resolve()
    default_repo_expr = _ps_portable_path_expr(resolved_repo)
    if private_dir is not None:
        default_priv_expr = _ps_portable_path_expr(private_dir)
    else:
        default_priv_expr = "Join-Path $HOME 'Documents\\QuantPrivate'"

    task_blocks: list[str] = []
    for t in specs:
        if not _SAFE_ID_RE.match(t.strategy_id) or not _SAFE_STAGE_RE.match(t.stage):
            raise ValueError(f"任务规格含不安全字符: {t.task_name!r}")
        args_str = " ".join(t.command_args)
        days_str = ",".join(t.days)
        task_blocks.append(
            "    @{\n"
            f"        Name = {_ps_single_quote(t.task_name)}\n"
            f"        StrategyId = {_ps_single_quote(t.strategy_id)}\n"
            f"        Stage = {_ps_single_quote(t.stage)}\n"
            f"        Window = {_ps_single_quote(t.window)}\n"
            f"        Time = {_ps_single_quote(t.trigger_time)}\n"
            f"        Days = {_ps_single_quote(days_str)}\n"
            f"        Args = {_ps_single_quote(args_str)}\n"
            "    }"
        )

    tasks_literal = "@(\n" + ",\n".join(task_blocks) + "\n)" if task_blocks else "@()"

    lines = [
        "# 自动生成的 Windows 任务计划程序注册脚本（仅供手动审核后执行）",
        "# 每个任务运行均带 --scheduled，由 ledger SQLite 原子防重认领并在非交易日自动跳过。",
        "param(",
        "    [string]$RepoDir = '',",
        "    [string]$PrivateDir = '',",
        "    [string]$UvExe = '',",
        "    [switch]$Unregister,",
        "    [switch]$WhatIf",
        ")",
        "",
        "$ErrorActionPreference = 'Stop'",
        "if (-not $RepoDir) {",
        f"    $RepoDir = if ($env:QUANT_LOCAL_REPO_DIR) {{ $env:QUANT_LOCAL_REPO_DIR }} else {{ {default_repo_expr} }}",
        "}",
        "if (-not $PrivateDir) {",
        f"    $PrivateDir = if ($env:QUANT_PRIVATE_DIR) {{ $env:QUANT_PRIVATE_DIR }} else {{ {default_priv_expr} }}",
        "}",
        "if (-not $UvExe) {",
        "    $UvExe = if ($env:QUANT_UV_EXE) { $env:QUANT_UV_EXE } else { 'uv' }",
        "}",
        "",
        f"$tasks = {tasks_literal}",
        "",
        "foreach ($t in $tasks) {",
        "    if ($Unregister) {",
        "        if ($WhatIf) {",
        '            Write-Host "[WhatIf] schtasks.exe /Delete /TN $($t.Name) /F"',
        "        } else {",
        "            & schtasks.exe /Delete /TN $t.Name /F",
        "            if ($LASTEXITCODE -ne 0) {",
        '                Write-Warning "删除任务未完成（可能不存在）: $($t.Name)"',
        "            }",
        "        }",
        "        continue",
        "    }",
        "    $inner = \"cd /d `\"$RepoDir`\" && `\"$UvExe`\" run python -m entry --root `\"$PrivateDir`\" $($t.Args)\"",
        "    $tr = \"cmd.exe /c `\"$inner`\"\"",
        "    if ($WhatIf) {",
        '        Write-Host "[WhatIf] schtasks.exe /Create /F /SC WEEKLY /D $($t.Days) /ST $($t.Time) /TN $($t.Name) /TR $tr"',
        "    } else {",
        "        & schtasks.exe /Create /F /SC WEEKLY /D $t.Days /ST $t.Time /TN $t.Name /TR $tr",
        "        if ($LASTEXITCODE -ne 0) {",
        '            throw "注册定时任务失败: $($t.Name)"',
        "        }",
        "    }",
        "}",
        "",
    ]
    return "\n".join(lines)


def _sh_double_quote(text: str) -> str:
    """生成仅允许 $HOME 展开、其余特殊字符转义的 POSIX 双引号路径表达式。"""
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("`", "\\`")
        .replace("$", "\\$")
    )
    if escaped.startswith("\\$HOME/") or escaped == "\\$HOME":
        escaped = "$" + escaped[2:]
    return f'"{escaped}"'


def _sh_portable_path_expr(path: Path) -> str:
    """将位于当前用户主目录下的路径渲染为可移植的 `"$HOME/..."`，避免写死本机用户名。"""
    resolved = path.resolve()
    home = Path.home().resolve()
    try:
        rel = resolved.relative_to(home)
    except ValueError:
        return _sh_double_quote(str(resolved))
    if not rel.parts:
        return '"$HOME"'
    rel_posix = "/".join(rel.parts)
    return _sh_double_quote(f"$HOME/{rel_posix}")


_CRON_DAY_MAP: dict[str, int] = {
    "SUN": 0,
    "MON": 1,
    "TUE": 2,
    "WED": 3,
    "THU": 4,
    "FRI": 5,
    "SAT": 6,
}


def render_linux_cron_schedule(
    specs: list[ScheduledTaskSpec],
    *,
    repo_dir: Path | None = None,
    private_dir: Path | None = None,
    uv_exe: str | None = None,
) -> str:
    """生成用于 Linux / macOS `crontab` 的可移植定时任务清单（仅生成不自动安装）。

    采用 `CRON_TZ=Asia/Shanghai` 与 `$HOME` 相对路径表达式，绝不硬编码本机用户名；
    每条命令均带 `--scheduled`，由 ledger SQLite 原子防重认领并在非交易日自动跳过。
    """
    resolved_repo = (repo_dir or SOURCE_ROOT).resolve()
    repo_expr = _sh_portable_path_expr(resolved_repo)
    if private_dir is not None:
        priv_expr = _sh_portable_path_expr(private_dir)
    else:
        priv_expr = '"$HOME/Documents/QuantPrivate"'
    uv_cmd = (uv_exe or "uv").strip() or "uv"
    if not re.match(r"^[A-Za-z0-9_./-]+$", uv_cmd):
        raise ValueError(f"uv_exe 含不安全字符: {uv_exe!r}")

    lines = [
        "# 自动生成的 Linux/macOS crontab 定时任务清单（仅供手动审核后通过 `crontab` 安装）",
        "# 每个任务运行均带 --scheduled，由 ledger SQLite 原子防重认领并在非交易日自动跳过。",
        "SHELL=/bin/sh",
        "CRON_TZ=Asia/Shanghai",
        "",
    ]

    for t in specs:
        if not _SAFE_ID_RE.match(t.strategy_id) or not _SAFE_STAGE_RE.match(t.stage):
            raise ValueError(f"任务规格含不安全字符: {t.task_name!r}")
        hh_str, mm_str = t.trigger_time.split(":", 1)
        hh = int(hh_str)
        mm = int(mm_str)
        day_nums = sorted({_CRON_DAY_MAP[d.upper()] for d in t.days if d.upper() in _CRON_DAY_MAP})
        if day_nums == [1, 2, 3, 4, 5]:
            dow_expr = "1-5"
        elif day_nums:
            dow_expr = ",".join(str(n) for n in day_nums)
        else:
            dow_expr = "*"
        args_str = " ".join(t.command_args)
        lines.append(f"# {t.task_name} ({t.window})")
        lines.append(
            f"{mm:02d} {hh:02d} * * {dow_expr} cd {repo_expr} && {uv_cmd} run python -m entry --root {priv_expr} {args_str}"
        )

    lines.append("")
    return "\n".join(lines)


def write_schedule_script(
    script_text: str,
    output_path: str | Path,
    *,
    encoding: str = "utf-8-sig",
) -> Path:
    """原子写入定时任务脚本（Windows PowerShell 默认 UTF-8 BOM，Linux cron 可传 encoding='utf-8'）。"""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp.write_text(script_text, encoding=encoding)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dest
