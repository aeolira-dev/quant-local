"""多期战绩脱敏导出器与独立公开静态展示站生成器（纯标准库，零外链）。"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import datetime
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
import time as time_mod
from typing import Any, Iterable

from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI, now_shanghai
from ledger import (
    OBSERVATION_DISCLAIMER,
    AccountSnapshot,
    AccountState,
    LedgerEvent,
    ObservationRecord,
    get_observations,
    list_accounts,
    list_runs,
    load_account,
    load_account_events,
    load_nav_history,
    load_run,
)
from report.builder import (
    ACCOUNT_DISCLAIMER,
    STAGE_LABELS,
    build_report_bundle,
    verify_bundle_consistency,
)
from report.html_renderer import render_report_html
from report.sanitize import (
    ReportError,
    SanitizeContext,
    build_sanitize_context,
    find_leaks,
    sanitize_data,
    sanitize_text,
)

DEFAULT_PUBLIC_SITE_DIR = Path.home() / "Documents" / "QuantPublicSite"
DEFAULT_PUBLIC_SITE_TITLE = "量化策略公开战绩与前向跟踪"
DEFAULT_GIT_USER_NAME = "Quant Local"
DEFAULT_GIT_USER_EMAIL = "quant-local@users.noreply.github.com"

PRIVATE_REDACTED_LABEL = "已脱敏公开曲线（策略参数已隐藏）"
PRIVATE_REDACTED_DESCRIPTION = (
    "已脱敏公开曲线（策略参数已隐藏）：仅展示前向模拟归一化净值曲线、汇总风险收益指标与原名单观察统计，"
    "不公开策略源码、参数配置与逐股规则明细。"
)
NON_LIVE_DISCLAIMER = "系统永不接入券商实盘自动下单，全部展示内容仅用于策略前向跟踪与客观复盘，不构成投资建议。"
ACCOUNT_RULES_SUMMARY = (
    "严格遵循 A 股 T+1 限卖、100 股整手买入、涨停不买/跌停不卖/停牌拒单；"
    "默认费用口径：双边佣金万一（最低 5 元）、卖出印花税万五、双边滑点 0.1%（各策略按各自登记费率核算）。"
)
PRIVACY_BOUNDARY_SUMMARY = (
    "全站已强制执行 include_account_amounts=False 脱敏与零泄漏自检：绝不包含本机路径、私人工作区路径、"
    "源码目录路径、API 密钥、外部 CDN 脚本/样式外链或个人初始本金/现金余额/总资产/单笔金额等人民币绝对额。"
)
SITE_MANIFEST_SCHEMA_VERSION = "1.0"

STANDARD_OBSERVATION_HORIZONS = (1, 3, 5)
_SERIES_COLORS = (
    "#b91c1c",
    "#1d4ed8",
    "#047857",
    "#b45309",
    "#6d28d9",
    "#0f766e",
    "#be185d",
    "#334155",
)

_PRESERVED_SITE_ENTRIES = frozenset({".git", ".gitignore", "CNAME"})
_EXTERNAL_URL_RE = re.compile(r"(?i)(?:https?://|//)[A-Za-z0-9_.\-]+")
_CSS_EXTERNAL_ASSET_RE = re.compile(
    r"""(?i)(?:url\(\s*['"]?\s*(?:https?:)?//|@import\s+(?:url\(\s*)?['"]?\s*(?:https?:)?//)"""
)
_PERSONAL_CAPITAL_TEXT_RE = re.compile(
    r"(?:初始资金|初始本金|可用资金|可用现金|现金余额|账户总资产|总资产|持仓市值|单笔买入金额|买入金额|账户余额|实盘本金|模拟本金)"
    r"\s*[:：]?\s*(?:¥|￥|CNY|RMB)?\s*[+-]?\d[\d,]*(?:\.\d+)?(?:\s*(?:万元|亿元|元|分))?"
)
_CURRENCY_AMOUNT_RE = re.compile(r"[¥￥]\s*[+-]?\d[\d,]*(?:\.\d+)?")
_NON_NULL_AMOUNT_FIELD_RE = re.compile(
    r'"(?:initial_cash_yuan|cash_yuan|market_value_yuan|equity_yuan|realized_pnl_yuan|'
    r'unrealized_pnl_yuan|cost_basis_yuan|gross_yuan|net_cash_delta_yuan|'
    r'realized_pnl_delta_yuan|total_shares|sellable_shares|locked_today_shares|'
    r'requested_shares|filled_shares)"\s*:\s*(?!null\b)[^,\}\]\s]+'
)
_MANIFEST_FORBIDDEN_KEYS = frozenset(
    {
        "initial_cash_cents",
        "cash_cents",
        "market_value_cents",
        "equity_cents",
        "cost_basis_cents",
        "gross_cents",
        "net_cash_delta_cents",
        "realized_pnl_cents",
        "unrealized_pnl_cents",
        "initial_cash_yuan",
        "cash_yuan",
        "market_value_yuan",
        "equity_yuan",
        "cost_basis_yuan",
        "gross_yuan",
        "net_cash_delta_yuan",
        "realized_pnl_yuan",
        "unrealized_pnl_yuan",
        "realized_pnl_delta_yuan",
        "total_shares",
        "sellable_shares",
        "locked_today_shares",
        "requested_shares",
        "filled_shares",
    }
)


@dataclass(frozen=True)
class PublicSiteConfig:
    """独立公开静态展示站配置（支持 config.toml [report.public_site] 与参数覆盖）。"""

    site_dir: Path = DEFAULT_PUBLIC_SITE_DIR
    title: str = DEFAULT_PUBLIC_SITE_TITLE
    include_private_ids: tuple[str, ...] = ()
    base_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（仅用于本地返回值，不直接写入公开站）。"""
        return {
            "site_dir": str(self.site_dir),
            "title": self.title,
            "include_private_ids": list(self.include_private_ids),
            "base_url": self.base_url,
        }


@dataclass(frozen=True)
class _StrategyCatalogEntry:
    strategy_id: str
    name: str
    version: str
    visibility: str
    description: str


@dataclass(frozen=True)
class ExportedPublicSite:
    """一次多期脱敏静态展示站完整导出结果。"""

    site_dir: Path
    title: str
    generated_at: datetime
    index_path: Path
    manifest_path: Path
    readme_path: Path
    nojekyll_path: Path
    report_paths: tuple[Path, ...]
    exported_strategy_ids: tuple[str, ...]
    public_strategy_ids: tuple[str, ...]
    whitelisted_private_ids: tuple[str, ...]
    excluded_strategy_ids: tuple[str, ...]
    manifest: dict[str, Any]
    leaks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """序列化为摘要字典。"""
        return {
            "site_dir": str(self.site_dir),
            "title": self.title,
            "generated_at": self.generated_at.isoformat(),
            "index_path": str(self.index_path),
            "manifest_path": str(self.manifest_path),
            "readme_path": str(self.readme_path),
            "nojekyll_path": str(self.nojekyll_path),
            "reports_count": len(self.report_paths),
            "exported_strategy_ids": list(self.exported_strategy_ids),
            "public_strategy_ids": list(self.public_strategy_ids),
            "whitelisted_private_ids": list(self.whitelisted_private_ids),
            "excluded_strategy_ids": list(self.excluded_strategy_ids),
            "leaks": list(self.leaks),
        }


@dataclass(frozen=True)
class PublicSiteCommitResult:
    """独立公开静态站本地 Git 提交结果（绝不自动推送远程）。"""

    site_dir: Path
    initialized: bool
    committed: bool
    commit_sha: str | None
    message: str
    changed_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "site_dir": str(self.site_dir),
            "initialized": self.initialized,
            "committed": self.committed,
            "commit_sha": self.commit_sha,
            "message": self.message,
            "changed_files": list(self.changed_files),
        }


def _ensure_tz(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_dt(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    aware = dt.astimezone(SHANGHAI) if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)
    return f"{aware.strftime('%Y-%m-%d %H:%M:%S')}（北京时间 UTC+08:00）"


def _fmt_pct_span(val: float | None, digits: int = 2) -> str:
    if val is None:
        return '<span class="muted">—</span>'
    num = float(val)
    cls = "up" if num > 0 else ("down" if num < 0 else "muted")
    sign = "+" if num > 0 else ""
    return f'<span class="{cls}">{sign}{num:.{digits}f}%</span>'


def _fmt_num(val: float | int | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{float(val):.{digits}f}{suffix}"


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    a = path_a.expanduser().resolve()
    b = path_b.expanduser().resolve()
    return a == b or a in b.parents or b in a.parents


def _validate_site_dir(raw_dir: str | Path, settings: Settings | None = None) -> Path:
    if isinstance(raw_dir, str) and not raw_dir.strip():
        raise ReportError("公开静态站路径 site_dir 不能为空")
    resolved = Path(raw_dir).expanduser().resolve()
    if _paths_overlap(resolved, SOURCE_ROOT):
        raise ReportError("公开静态站目录必须独立于公开源码仓库，禁止嵌套或重叠")
    if settings is not None and _paths_overlap(resolved, settings.root):
        raise ReportError("公开静态站目录必须独立于私人运行目录，禁止嵌套或重叠")
    if resolved.exists() and not resolved.is_dir():
        raise ReportError(f"公开静态站路径已存在且不是目录: {resolved.name}")
    return resolved


def _normalize_id_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raise ReportError(f"{field_name} 必须为字符串列表或元组")
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ReportError(f"{field_name} 包含无效策略标识: {item!r}")
        items.append(item.strip())
    return tuple(dict.fromkeys(items))


def parse_public_site_config(
    settings: Settings | None = None,
    *,
    site_dir: str | Path | None = None,
    title: str | None = None,
    include_private_ids: Iterable[str] | None = None,
    base_url: str | None = None,
) -> PublicSiteConfig:
    """从 settings.config['report']['public_site'] 解析静态站配置，并允许函数参数覆盖。"""
    section: dict[str, Any] = {}
    if settings is not None:
        report_cfg = settings.config.get("report")
        if report_cfg is not None:
            if not isinstance(report_cfg, dict):
                raise ReportError("[report] 配置节必须为表对象")
            raw_pub = report_cfg.get("public_site")
            if raw_pub is not None:
                if not isinstance(raw_pub, dict):
                    raise ReportError("[report.public_site] 配置节必须为表对象")
                section = raw_pub

    raw_dir = site_dir if site_dir is not None else section.get("site_dir", DEFAULT_PUBLIC_SITE_DIR)
    resolved_dir = _validate_site_dir(raw_dir, settings)

    raw_title = title if title is not None else section.get("title", DEFAULT_PUBLIC_SITE_TITLE)
    if not isinstance(raw_title, str) or not raw_title.strip():
        raise ReportError("公开静态站标题 title 必须为非空字符串")
    clean_title = raw_title.strip()

    raw_priv = (
        include_private_ids
        if include_private_ids is not None
        else section.get("include_private_ids", ())
    )
    priv_ids = _normalize_id_tuple(raw_priv, "include_private_ids")

    raw_base = base_url if base_url is not None else section.get("base_url", "")
    if raw_base is None:
        clean_base = ""
    elif isinstance(raw_base, str):
        clean_base = raw_base.strip().rstrip("/")
    else:
        raise ReportError("公开静态站 base_url 必须为字符串")

    return PublicSiteConfig(
        site_dir=resolved_dir,
        title=clean_title,
        include_private_ids=priv_ids,
        base_url=clean_base,
    )


def _extract_meta_ast(file_path: Path) -> dict[str, Any] | None:
    """仅用 ast 静态解析策略文件顶层 META 字段，绝不导入或执行策略代码。"""
    try:
        source = file_path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(file_path.name))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return None

    meta_node: ast.AST | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "META":
                    meta_node = node.value
                    break
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "META":
                meta_node = node.value
        if meta_node is not None:
            break

    if not isinstance(meta_node, ast.Dict):
        return None

    extracted: dict[str, Any] = {}
    for k_node, v_node in zip(meta_node.keys, meta_node.values):
        if k_node is None:
            continue
        try:
            key = ast.literal_eval(k_node)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(key, str):
            continue
        if key not in ("id", "name", "version", "visibility", "description"):
            continue
        try:
            extracted[key] = ast.literal_eval(v_node)
        except (ValueError, SyntaxError):
            continue
    return extracted


def _parse_version_tuple(raw: str | int) -> tuple[int, ...]:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (raw, 0, 0)
    text = str(raw).strip()
    parts: list[int] = []
    for seg in text.split("."):
        if seg.isdigit():
            parts.append(int(seg))
        else:
            return (0, 0, 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


class _StrategyVisibilityCatalog:
    """基于静态 AST 的策略可见性目录（绝不执行策略代码，未知策略默认 fail-closed 排除）。"""

    def __init__(
        self,
        settings: Settings,
        *,
        public_dir: Path | None = None,
        private_dir: Path | None = None,
    ) -> None:
        pub_root = public_dir if public_dir is not None else (SOURCE_ROOT / "strategies" / "public")
        priv_root = private_dir if private_dir is not None else settings.path("strategies")

        self.public_versions: dict[tuple[str, str], _StrategyCatalogEntry] = {}
        self.public_by_id: dict[str, _StrategyCatalogEntry] = {}
        self.private_versions: dict[tuple[str, str], _StrategyCatalogEntry] = {}
        self.private_by_id: dict[str, _StrategyCatalogEntry] = {}
        self.private_stems: set[str] = set()

        self._scan_dir(pub_root, expected_visibility="public")
        self._scan_dir(priv_root, expected_visibility="private")

    def _scan_dir(self, directory: Path | None, *, expected_visibility: str) -> None:
        if directory is None or not directory.is_dir():
            return
        for py_file in sorted(directory.glob("*.py"), key=lambda p: p.name):
            if py_file.name.startswith("_"):
                continue
            if expected_visibility == "private":
                self.private_stems.add(py_file.stem)
            meta = _extract_meta_ast(py_file)
            if not meta:
                continue
            sid = meta.get("id")
            if not isinstance(sid, str) or not sid.strip():
                continue
            sid = sid.strip()
            raw_ver = meta.get("version")
            ver_str = (
                f"{raw_ver}.0.0"
                if isinstance(raw_ver, int) and not isinstance(raw_ver, bool)
                else str(raw_ver or "").strip()
            )
            name = str(meta.get("name") or sid).strip()
            desc = str(meta.get("description") or "").strip()
            declared_vis = str(meta.get("visibility") or "").strip()

            if expected_visibility == "public":
                # 公开目录下仅严格声明 visibility == "public" 才视为公开策略
                if declared_vis != "public":
                    continue
                entry = _StrategyCatalogEntry(
                    strategy_id=sid,
                    name=name,
                    version=ver_str,
                    visibility="public",
                    description=desc,
                )
                if ver_str:
                    self.public_versions[(sid, ver_str)] = entry
                prev = self.public_by_id.get(sid)
                if prev is None or _parse_version_tuple(ver_str) >= _parse_version_tuple(prev.version):
                    self.public_by_id[sid] = entry
            else:
                # 私人目录一律强制归类为 private（绝不信任误标为 public 的私仓文件）
                entry = _StrategyCatalogEntry(
                    strategy_id=sid,
                    name=name,
                    version=ver_str,
                    visibility="private",
                    description="",
                )
                if ver_str:
                    self.private_versions[(sid, ver_str)] = entry
                prev = self.private_by_id.get(sid)
                if prev is None or _parse_version_tuple(ver_str) >= _parse_version_tuple(prev.version):
                    self.private_by_id[sid] = entry

    def resolve_visibility(self, strategy_id: str, strategy_version: str | None = None) -> str:
        """解析策略可见性：仅确认为公开目录 public 策略返回 'public'，私仓返回 'private'，其余 'unknown'。"""
        if strategy_version and (strategy_id, strategy_version) in self.private_versions:
            return "private"
        if strategy_version and (strategy_id, strategy_version) in self.public_versions:
            return "public"
        if strategy_id in self.private_by_id or strategy_id in self.private_stems:
            return "private"
        if strategy_id in self.public_by_id:
            return "public"
        return "unknown"

    def lookup_meta(
        self,
        strategy_id: str,
        strategy_version: str | None = None,
    ) -> _StrategyCatalogEntry | None:
        if strategy_version:
            if (strategy_id, strategy_version) in self.private_versions:
                return self.private_versions[(strategy_id, strategy_version)]
            if (strategy_id, strategy_version) in self.public_versions:
                return self.public_versions[(strategy_id, strategy_version)]
        return self.private_by_id.get(strategy_id) or self.public_by_id.get(strategy_id)


def compute_max_drawdown_pct(
    nav_points: Iterable[dict[str, Any] | AccountSnapshot],
) -> float | None:
    """基于归一化净值序列（基准 1.0000）计算最大回撤百分比（非负数值，无快照返回 None）。"""
    ordered: list[tuple[str, float]] = []
    for pt in nav_points:
        if isinstance(pt, AccountSnapshot):
            ordered.append((pt.trading_day, float(pt.total_return_pct)))
        else:
            ordered.append((str(pt["trading_day"]), float(pt["total_return_pct"])))
    if not ordered:
        return None
    ordered.sort(key=lambda item: item[0])

    peak = 1.0
    max_dd = 0.0
    for _, ret_pct in ordered:
        nav = 1.0 + ret_pct / 100.0
        if nav > peak:
            peak = nav
        if peak > 0:
            dd = (peak - nav) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 2)


def _build_public_account_record(
    state: AccountState,
    nav_snaps: list[AccountSnapshot],
    events: list[LedgerEvent],
    *,
    strategy_name: str,
    visibility_mode: str,
    ctx: SanitizeContext,
) -> dict[str, Any]:
    """构建严格脱敏的前向模拟账户公开记录（零人民币绝对额、零股数、绝不重算收益率）。"""
    sorted_snaps = sorted(nav_snaps, key=lambda s: s.trading_day)
    latest_nav = sorted_snaps[-1] if sorted_snaps else None
    is_private_redacted = visibility_mode == "private_redacted"

    nav_points: list[dict[str, Any]] = []
    for snap in sorted_snaps:
        cash_ratio = (
            round(snap.cash_cents / snap.equity_cents * 100.0, 2)
            if snap.equity_cents > 0
            else None
        )
        pos_ratio = (
            round(snap.market_value_cents / snap.equity_cents * 100.0, 2)
            if snap.equity_cents > 0
            else None
        )
        nav_points.append(
            {
                "trading_day": snap.trading_day,
                "total_return_pct": float(snap.total_return_pct),
                "nav_index": round(1.0 + float(snap.total_return_pct) / 100.0, 4),
                "position_ratio_pct": pos_ratio,
                "cash_ratio_pct": cash_ratio,
                "missing_price_symbols": [] if is_private_redacted else list(snap.missing_price_symbols),
            }
        )

    total_return_pct = float(latest_nav.total_return_pct) if latest_nav is not None else None
    latest_nav_index = round(1.0 + total_return_pct / 100.0, 4) if total_return_pct is not None else None
    latest_nav_day = latest_nav.trading_day if latest_nav is not None else None
    max_dd = compute_max_drawdown_pct(nav_points)

    position_ratio_pct = nav_points[-1]["position_ratio_pct"] if nav_points else None
    cash_ratio_pct = nav_points[-1]["cash_ratio_pct"] if nav_points else None
    missing_price_symbols = list(latest_nav.missing_price_symbols) if latest_nav is not None else []
    disclaimer = latest_nav.disclaimer if latest_nav is not None else ACCOUNT_DISCLAIMER

    filled_count = sum(1 for ev in events if ev.event_type == "order_filled")
    rejected_count = sum(1 for ev in events if ev.event_type == "order_rejected")
    buy_filled_count = sum(1 for ev in events if ev.event_type == "order_filled" and ev.side == "buy")
    sell_filled_count = sum(1 for ev in events if ev.event_type == "order_filled" and ev.side == "sell")

    fees_dict = {
        "commission_rate_bps": state.fees.commission_rate_bps,
        "min_commission_yuan": round(state.fees.min_commission_cents / 100.0, 2),
        "stamp_tax_sell_bps": state.fees.stamp_tax_sell_bps,
        "slippage_bps": state.fees.slippage_bps,
    }

    redaction_label = PRIVATE_REDACTED_LABEL if is_private_redacted else "公开策略（含完整脱敏研报归档）"

    record: dict[str, Any] = {
        "account_id": state.account_id,
        "strategy_id": state.strategy_id,
        "strategy_name": sanitize_text(strategy_name, ctx),
        "strategy_version": state.strategy_version,
        "visibility_mode": visibility_mode,
        "redaction_label": redaction_label,
        "disclaimer": sanitize_text(disclaimer, ctx),
        "rules_summary": ACCOUNT_RULES_SUMMARY,
        "fees": fees_dict,
        "amounts_redacted": True,
        "last_trading_day": state.last_trading_day,
        "latest_nav_day": latest_nav_day,
        "total_return_pct": total_return_pct,
        "latest_nav_index": latest_nav_index,
        "max_drawdown_pct": max_dd,
        "positions_count": len(state.positions),
        "position_ratio_pct": position_ratio_pct,
        "cash_ratio_pct": cash_ratio_pct,
        "events_count": len(events),
        "filled_count": filled_count,
        "buy_filled_count": buy_filled_count,
        "sell_filled_count": sell_filled_count,
        "rejected_count": rejected_count,
        "missing_price_symbols": [] if is_private_redacted else missing_price_symbols,
        "nav_points_count": len(nav_points),
        "nav_history": nav_points,
    }
    return sanitize_data(record, ctx)


def _bucket_return(ret_pct: float) -> str:
    if ret_pct >= 5.0:
        return "ge_5"
    if ret_pct > 0.0:
        return "pos_0_5"
    if ret_pct == 0.0:
        return "flat"
    if ret_pct > -5.0:
        return "neg_0_5"
    return "le_neg_5"


def _aggregate_observations(
    obs_records: list[ObservationRecord],
    *,
    runs_with_obs_count: int,
    total_runs_count: int,
) -> dict[str, Any]:
    """按 T+1 / T+3 / T+5 汇总原名单价格观察分布与入场触发率（绝不混入扣费账户收益）。"""
    horizons = sorted({*STANDARD_OBSERVATION_HORIZONS, *(r.horizon for r in obs_records)})

    # 去重按 (run_id, symbol) 统计入场触发率，避免跨 T+1/T+3/T+5 重复计数
    trigger_by_pair: dict[tuple[str, str], bool | None] = {}
    for rec in obs_records:
        key = (rec.run_id, rec.symbol)
        prev = trigger_by_pair.get(key)
        if key not in trigger_by_pair or (prev is None and rec.entry_triggered is not None):
            trigger_by_pair[key] = rec.entry_triggered

    trig_true = sum(1 for v in trigger_by_pair.values() if v is True)
    trig_false = sum(1 for v in trigger_by_pair.values() if v is False)
    trig_unknown = sum(1 for v in trigger_by_pair.values() if v is None)
    trig_eval = trig_true + trig_false
    overall_trigger_rate = round(trig_true * 100.0 / trig_eval, 2) if trig_eval > 0 else None

    by_horizon: dict[str, dict[str, Any]] = {}
    for h in horizons:
        bucket = [r for r in obs_records if r.horizon == h]
        observed = [r for r in bucket if r.status == "observed" and r.return_pct is not None]
        pending = [r for r in bucket if r.status == "pending"]
        missing = [
            r
            for r in bucket
            if r.status == "missing" or (r.status == "observed" and r.return_pct is None)
        ]

        rets = [float(r.return_pct) for r in observed if r.return_pct is not None]
        up_cnt = sum(1 for x in rets if x > 0.0)
        down_cnt = sum(1 for x in rets if x < 0.0)
        flat_cnt = sum(1 for x in rets if x == 0.0)
        dist = {"ge_5": 0, "pos_0_5": 0, "flat": 0, "neg_0_5": 0, "le_neg_5": 0}
        for x in rets:
            dist[_bucket_return(x)] += 1

        h_trig_true = sum(1 for r in bucket if r.entry_triggered is True)
        h_trig_false = sum(1 for r in bucket if r.entry_triggered is False)
        h_trig_eval = h_trig_true + h_trig_false
        h_trig_rate = round(h_trig_true * 100.0 / h_trig_eval, 2) if h_trig_eval > 0 else None

        by_horizon[str(h)] = {
            "horizon": h,
            "total_count": len(bucket),
            "observed_count": len(observed),
            "pending_count": len(pending),
            "missing_count": len(missing),
            "up_count": up_cnt,
            "down_count": down_cnt,
            "flat_count": flat_cnt,
            "mean_return_pct": round(sum(rets) / len(rets), 4) if rets else None,
            "median_return_pct": round(float(median(rets)), 4) if rets else None,
            "win_rate_pct": round(up_cnt * 100.0 / len(rets), 2) if rets else None,
            "triggered_count": h_trig_true,
            "not_triggered_count": h_trig_false,
            "trigger_rate_pct": h_trig_rate,
            "return_buckets": dist,
        }

    return {
        "disclaimer": OBSERVATION_DISCLAIMER,
        "total_runs_count": total_runs_count,
        "reviewed_runs_count": runs_with_obs_count,
        "unique_candidates_observed": len(trigger_by_pair),
        "triggered_count": trig_true,
        "not_triggered_count": trig_false,
        "unknown_trigger_count": trig_unknown,
        "trigger_rate_pct": overall_trigger_rate,
        "horizons": horizons,
        "by_horizon": by_horizon,
    }


def render_nav_svg(
    series_list: list[dict[str, Any]],
    *,
    width: int = 680,
    height: int = 230,
    title: str = "归一化净值曲线（基准 1.0000）",
) -> str:
    """生成纯内联 SVG 归一化净值曲线（零外链 JS/CSS，支持单策略与多策略叠加）。

    规则：
    - 横轴直接使用真实交易日并集，严禁为较晚建账策略在最左端强行插入 1.0000 锚点跨日拉线；
    - 多日叠加图中仅 1 条净值快照的新开户仅绘制单点标记，不拉出贯穿全图的假横线；
    - 单策略且全局仅 1 个交易日时，保留其自身起点 1.0000 到首日的合法折线，确保无除零且单日可读。
    """
    valid_series: list[dict[str, Any]] = []
    for idx, item in enumerate(series_list):
        raw_pts = item.get("nav_history") or []
        if not raw_pts:
            continue
        sorted_pts = sorted(raw_pts, key=lambda p: str(p["trading_day"]))
        valid_series.append(
            {
                "label": str(item.get("label") or item.get("strategy_name") or item.get("account_id") or f"策略{idx + 1}"),
                "color": str(item.get("color") or _SERIES_COLORS[idx % len(_SERIES_COLORS)]),
                "points": sorted_pts,
            }
        )

    if not valid_series:
        return (
            '<div class="empty">尚无日终盯市净值快照，待首个交易日盘后盯市后自动绘制归一化净值曲线（基准 1.0000）。</div>'
        )

    single_series = len(valid_series) == 1
    all_days = sorted({str(p["trading_day"]) for s in valid_series for p in s["points"]})
    # 仅单策略且仅 1 个交易日时，补自身建账起点 1.0000 构成合法单策略首日折线
    use_single_day_anchor = single_series and len(all_days) == 1
    if use_single_day_anchor:
        x_labels = ["建账起点", all_days[0]]
        day_to_idx = {all_days[0]: 1}
    else:
        x_labels = list(all_days)
        day_to_idx = {d: i for i, d in enumerate(all_days)}

    all_navs = [1.0]
    for s in valid_series:
        for p in s["points"]:
            all_navs.append(round(1.0 + float(p["total_return_pct"]) / 100.0, 4))

    y_min = min(all_navs)
    y_max = max(all_navs)
    if abs(y_max - y_min) < 1e-6:
        y_min -= 0.02
        y_max += 0.02
    else:
        pad = (y_max - y_min) * 0.14
        y_min -= pad
        y_max += pad

    pad_left = 60
    pad_right = 24
    pad_top = 22
    pad_bottom = 36
    plot_w = max(120, width - pad_left - pad_right)
    plot_h = max(80, height - pad_top - pad_bottom)

    def x_pos(idx: int) -> float:
        if len(x_labels) <= 1:
            return pad_left + plot_w * 0.5
        return pad_left + (idx / float(len(x_labels) - 1)) * plot_w

    def y_pos(nav: float) -> float:
        ratio = (nav - y_min) / (y_max - y_min)
        return pad_top + (1.0 - ratio) * plot_h

    svg_parts: list[str] = [
        f'<svg class="nav-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        f"<title>{_esc(title)}</title>",
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>',
    ]

    # 水平网格与 Y 轴刻度
    tick_count = 4
    for i in range(tick_count + 1):
        val = y_min + (y_max - y_min) * (i / tick_count)
        yy = y_pos(val)
        svg_parts.append(
            f'<line x1="{pad_left}" y1="{yy:.1f}" x2="{pad_left + plot_w}" y2="{yy:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        svg_parts.append(
            f'<text x="{pad_left - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b" font-family="ui-monospace,Consolas,monospace">{val:.4f}</text>'
        )

    # 1.0000 水平参考虚线
    y_base = y_pos(1.0)
    svg_parts.append(
        f'<line x1="{pad_left}" y1="{y_base:.1f}" x2="{pad_left + plot_w}" y2="{y_base:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 4"/>'
    )

    # X 轴日期标签（最多 6 个均匀真实日期）
    n_x = len(x_labels)
    if n_x == 1:
        x_tick_indices = [0]
    else:
        x_tick_indices = sorted({0, n_x - 1, *[int(round(k * (n_x - 1) / 5.0)) for k in range(1, 5)]})
    for x_idx in x_tick_indices:
        xx = x_pos(x_idx)
        anchor = "middle" if n_x == 1 else ("start" if x_idx == 0 else ("end" if x_idx == n_x - 1 else "middle"))
        svg_parts.append(
            f'<text x="{xx:.1f}" y="{height - 10}" text-anchor="{anchor}" '
            f'font-size="11" fill="#64748b" font-family="ui-monospace,Consolas,monospace">{_esc(x_labels[x_idx])}</text>'
        )

    # 曲线与数据点（严格从各自首条有效净值日开始绘制，绝不跨建账日强行拉线）
    for s in valid_series:
        pts = s["points"]
        latest_ret = float(pts[-1]["total_return_pct"])
        stroke_color = ("#e11d48" if latest_ret >= 0 else "#16a34a") if single_series else s["color"]

        coords: list[tuple[float, float, str, float, float]] = []
        if use_single_day_anchor:
            coords.append((x_pos(0), y_pos(1.0), "建账起点", 1.0, 0.0))
        for p in pts:
            day = str(p["trading_day"])
            ret = float(p["total_return_pct"])
            nav = round(1.0 + ret / 100.0, 4)
            coords.append((x_pos(day_to_idx[day]), y_pos(nav), day, nav, ret))

        if len(coords) >= 2:
            poly_points = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy, _, _, _ in coords)
            if single_series:
                area_points = (
                    f"{coords[0][0]:.1f},{y_base:.1f} {poly_points} {coords[-1][0]:.1f},{y_base:.1f}"
                )
                fill_rgba = "rgba(225,29,72,0.10)" if latest_ret >= 0 else "rgba(22,163,74,0.10)"
                svg_parts.append(f'<polygon points="{area_points}" fill="{fill_rgba}"/>')

            svg_parts.append(
                f'<polyline fill="none" stroke="{_esc(stroke_color)}" stroke-width="2.4" '
                f'stroke-linejoin="round" stroke-linecap="round" points="{poly_points}"/>'
            )

        dot_coords = coords[1:] if use_single_day_anchor else coords
        dot_r = "4.2" if len(coords) == 1 else "3.4"
        for cx, cy, day, nav, ret in dot_coords:
            tip = f"{s['label']} | {day} | 净值 {nav:.4f} ({ret:+.2f}%)"
            svg_parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{dot_r}" fill="{_esc(stroke_color)}" stroke="#ffffff" stroke-width="1.2">'
                f"<title>{_esc(tip)}</title></circle>"
            )

    svg_parts.append("</svg>")
    return "".join(svg_parts)


class _HtmlAssetLeakParser(HTMLParser):
    """静态扫描 HTML 中的所有外部 http(s):// 或 // 脚本/样式/媒体/超链接资产。"""

    def __init__(self) -> None:
        super().__init__()
        self.external_assets: list[str] = []
        self._in_style = False
        self._in_script = False
        self._style_buf: list[str] = []
        self._script_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        for attr_name, attr_val in attrs:
            if not attr_val:
                continue
            k = attr_name.lower()
            v = attr_val.strip()
            if k in ("src", "href", "data", "poster", "action", "srcset"):
                if v.lower().startswith(("http://", "https://", "//")):
                    self.external_assets.append(f"<{tag_l} {k}> 外链: {v[:80]}")
            elif k == "style" and _CSS_EXTERNAL_ASSET_RE.search(v):
                self.external_assets.append(f"<{tag_l} style> 含外部 CSS 资产链接")
        if tag_l == "style":
            self._in_style = True
            self._style_buf = []
        elif tag_l == "script":
            self._in_script = True
            self._script_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._style_buf.append(data)
        if self._in_script:
            self._script_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "style" and self._in_style:
            css_text = "".join(self._style_buf)
            if _CSS_EXTERNAL_ASSET_RE.search(css_text):
                self.external_assets.append("<style> 含外部 CSS url/@import 链接")
            self._in_style = False
        elif tag_l == "script" and self._in_script:
            js_text = "".join(self._script_buf)
            if _EXTERNAL_URL_RE.search(js_text):
                self.external_assets.append("<script> 内联脚本含外部 URL")
            self._in_script = False


def scan_site_file_leaks(
    path: Path,
    text: str,
    ctx: SanitizeContext,
    *,
    forbidden_literals: Iterable[str] = (),
) -> list[str]:
    """对单个待发布静态站文件执行零泄漏闸门检查（路径/密钥/外链/绝对资金额）。"""
    leaks: list[str] = list(find_leaks(text, ctx, forbidden_literals=forbidden_literals))

    if _PERSONAL_CAPITAL_TEXT_RE.search(text):
        leaks.append("检测到疑似个人账户绝对资金额文本")
    if _NON_NULL_AMOUNT_FIELD_RE.search(text):
        leaks.append("检测到非空个人账本绝对金额或股数字段")

    suffix = path.suffix.lower()
    if suffix in (".html", ".htm"):
        parser = _HtmlAssetLeakParser()
        parser.feed(text)
        leaks.extend(parser.external_assets)
    if path.name in ("index.html", "site_manifest.json", "README.md"):
        if _CURRENCY_AMOUNT_RE.search(text):
            leaks.append("检测到疑似带货币符号的绝对金额数字")
        if path.name == "site_manifest.json":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                leaks.append(f"site_manifest.json 不是合法 JSON: {exc}")
            else:
                bad_keys = _find_forbidden_keys_in_obj(parsed)
                for bad_key in bad_keys:
                    leaks.append(f"site_manifest.json 包含禁止导出的绝对金额/股数字段: {bad_key}")

    return leaks


def _find_forbidden_keys_in_obj(obj: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_s = str(k)
            full = f"{prefix}.{key_s}" if prefix else key_s
            if key_s in _MANIFEST_FORBIDDEN_KEYS:
                found.append(full)
            found.extend(_find_forbidden_keys_in_obj(v, full))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_find_forbidden_keys_in_obj(item, f"{prefix}[{idx}]"))
    return found


def scan_site_directory_leaks(
    root: Path,
    ctx: SanitizeContext,
    *,
    forbidden_literals: Iterable[str] = (),
) -> list[str]:
    """扫描临时 staging 目录下全部生成文件，返回所有泄漏条目。"""
    all_leaks: list[str] = []
    for file_path in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(root).as_posix()
        text = file_path.read_text(encoding="utf-8")
        file_leaks = scan_site_file_leaks(file_path, text, ctx, forbidden_literals=forbidden_literals)
        for msg in file_leaks:
            all_leaks.append(f"{rel}: {msg}")
    return all_leaks


def _verify_site_manifest_consistency(manifest: dict[str, Any], staging_root: Path) -> list[str]:
    """校验静态站单一事实源清单内部计数、双账本分离与脱敏边界一致性。"""
    errors: list[str] = []
    summary = manifest.get("summary") or {}
    strategies = manifest.get("strategies") or []
    accounts = manifest.get("forward_accounts") or []
    reports = manifest.get("reports") or []
    obs_section = manifest.get("observation_reviews") or {}

    if summary.get("strategies_count") != len(strategies):
        errors.append("summary.strategies_count 与 strategies 长度不一致")
    pub_cnt = sum(1 for s in strategies if s.get("visibility_mode") == "public")
    priv_cnt = sum(1 for s in strategies if s.get("visibility_mode") == "private_redacted")
    if summary.get("public_strategies_count") != pub_cnt:
        errors.append("summary.public_strategies_count 与公开策略数不一致")
    if summary.get("private_redacted_strategies_count") != priv_cnt:
        errors.append("summary.private_redacted_strategies_count 与白名单脱敏私仓策略数不一致")
    if summary.get("accounts_count") != len(accounts):
        errors.append("summary.accounts_count 与 forward_accounts 长度不一致")
    if summary.get("reports_count") != len(reports):
        errors.append("summary.reports_count 与 reports 长度不一致")

    for acc in accounts:
        if acc.get("amounts_redacted") is not True:
            errors.append(f"账户 {acc.get('account_id')} 必须标记 amounts_redacted=True")
        nav_hist = acc.get("nav_history") or []
        if nav_hist:
            last_pt = nav_hist[-1]
            if acc.get("latest_nav_day") != last_pt.get("trading_day"):
                errors.append(f"账户 {acc.get('account_id')} latest_nav_day 与末尾净值点不一致")
            if acc.get("total_return_pct") != last_pt.get("total_return_pct"):
                errors.append(f"账户 {acc.get('account_id')} total_return_pct 与末尾净值快照不一致")
        else:
            if acc.get("total_return_pct") is not None or acc.get("max_drawdown_pct") is not None:
                errors.append(f"无净值快照的账户 {acc.get('account_id')} 不得重算收益率或回撤")
        if acc.get("visibility_mode") == "private_redacted":
            if acc.get("redaction_label") != PRIVATE_REDACTED_LABEL:
                errors.append(f"私仓脱敏账户 {acc.get('account_id')} 缺少标准脱敏标注")
            if "params" in acc:
                errors.append(f"私仓脱敏账户 {acc.get('account_id')} 不得包含 params")

    for obs_group_name, obs_group in (
        ("overall", obs_section.get("overall") or {}),
        *((item.get("account_key", "strategy"), item) for item in (obs_section.get("by_strategy") or [])),
    ):
        if obs_group.get("disclaimer") != OBSERVATION_DISCLAIMER:
            errors.append(f"观察复盘分组 {obs_group_name} 缺少标准免责口径声明")
        by_h = obs_group.get("by_horizon") or {}
        for h_key, h_stat in by_h.items():
            total = h_stat.get("total_count", 0)
            sum_st = h_stat.get("observed_count", 0) + h_stat.get("pending_count", 0) + h_stat.get("missing_count", 0)
            if total != sum_st:
                errors.append(f"观察分组 {obs_group_name} T+{h_key} 状态计数和 != total_count")
            dir_sum = h_stat.get("up_count", 0) + h_stat.get("down_count", 0) + h_stat.get("flat_count", 0)
            if dir_sum != h_stat.get("observed_count", 0):
                errors.append(f"观察分组 {obs_group_name} T+{h_key} 涨跌计数和 != observed_count")
            buckets = h_stat.get("return_buckets") or {}
            if sum(buckets.values()) != h_stat.get("observed_count", 0):
                errors.append(f"观察分组 {obs_group_name} T+{h_key} 收益分布桶计数和 != observed_count")

    for rep in reports:
        if rep.get("visibility_mode") != "public":
            errors.append(f"研报归档 {rep.get('run_id')} 违规包含非公开策略明细")
        rel = str(rep.get("report_rel_path") or "")
        if not rel.startswith("reports/") or not (staging_root / rel).is_file():
            errors.append(f"研报归档文件缺失: {rel}")

    return errors


_SITE_CSS = """
:root{color-scheme:light;--ink:#0f172a;--ink2:#334155;--ink3:#64748b;--line:#e2e8f0;--bg:#f5f7fa;--card:#ffffff;--up:#e11d48;--down:#16a34a;--gold:#b45309;--goldbg:#fffbeb;--blue:#2563eb;--amber:#d97706}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);line-height:1.7;font-size:14.5px;padding:0 0 56px}
.wrap{max-width:1160px;margin:0 auto;padding:24px 18px 0}
header.hero{background:linear-gradient(135deg,#0f172a 0%,#7f1d1d 100%);color:#fff;border-radius:16px;padding:28px 30px;box-shadow:0 10px 28px rgba(15,23,42,.18);margin-bottom:18px}
header.hero .brand{font-size:12.5px;letter-spacing:1.2px;color:#fca5a5;font-weight:700;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header.hero h1{margin:8px 0 6px;font-size:26px;font-weight:800;letter-spacing:.3px;color:#fff;line-height:1.35}
header.hero .meta{font-size:13px;color:#cbd5e1;margin-top:8px;line-height:1.85}
header.hero .meta b{color:#fff;font-weight:600}
.hero-banner{margin-top:16px;background:rgba(255,255,255,.09);border:1px solid rgba(252,211,77,.42);border-radius:12px;padding:13px 18px;font-size:13.5px;line-height:1.75;color:#f1f5f9}
.hero-banner strong{color:#fcd34d}
.pill-safe{display:inline-block;background:rgba(255,255,255,.16);color:#fef3c7;font-size:11.5px;font-weight:600;padding:2px 9px;border-radius:999px}
.pill-priv{display:inline-block;background:#fef3c7;color:#92400e;font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:999px;border:1px solid #fcd34d}
.pill-pub{display:inline-block;background:#dbeafe;color:#1e40af;font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:999px}
.jump-links{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 18px}
.jump-links a{border:1px solid var(--line);background:#fff;color:var(--ink2);border-radius:7px;padding:6px 12px;font-size:12.5px;text-decoration:none;font-weight:600}
.jump-links a:hover{border-color:#94a3b8;color:var(--ink)}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:24px 26px;margin-bottom:18px}
section h2{font-size:19px;font-weight:800;margin-bottom:10px;display:flex;align-items:center;gap:10px;color:var(--ink)}
section h2 .num{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:6px;background:var(--ink);color:#fff;font-size:13px;font-weight:700;flex:0 0 auto}
section h3{font-size:15.5px;font-weight:700;margin:18px 0 10px;color:var(--ink)}
.lead{color:var(--ink3);font-size:13.5px;margin-bottom:12px}
.notice-bar{border:1px solid #f5d08a;background:linear-gradient(180deg,#fffdf7,#fffbeb);border-radius:8px;padding:10px 14px;font-size:13px;color:var(--ink2);margin:10px 0 14px}
.notice-obs{border:1px solid #bfdbfe;background:linear-gradient(180deg,#f8fbff,#eff6ff);border-radius:8px;padding:10px 14px;font-size:13px;color:#1e3a8a;margin:10px 0 14px}
.empty{font-size:13px;color:var(--ink3);background:#f8fafc;border:1px dashed #cbd5e1;border-radius:8px;padding:12px 14px;margin:10px 0}
.env-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:14px 0}
.env{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.env.gold{background:var(--goldbg);border-color:#fcd34d}
.env .v{font-size:21px;font-weight:800;letter-spacing:-.2px;color:var(--ink);font-variant-numeric:tabular-nums}
.env .k{font-size:12px;color:var(--ink3);margin-top:3px;line-height:1.45}
.up{color:var(--up);font-weight:700}
.down{color:var(--down);font-weight:700}
.muted{color:var(--ink3)}
.small{font-size:12.5px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;background:#f1f5f9;color:var(--ink);padding:1px 6px;border-radius:4px;border:1px solid var(--line)}
.card-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px;margin:14px 0}
.strat-card{border:1px solid var(--line);border-radius:10px;padding:18px;background:#fff;display:flex;flex-direction:column;gap:10px}
.strat-head{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap}
.strat-title{font-size:16px;font-weight:800;color:var(--ink)}
.strat-sub{font-size:12.5px;color:var(--ink3);margin-top:2px}
.metric-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px}
.m-box{background:#f8fafc;border:1px solid var(--line);border-radius:7px;padding:8px 10px}
.m-box .mv{font-size:16px;font-weight:800;font-variant-numeric:tabular-nums}
.m-box .mk{font-size:11.5px;color:var(--ink3);margin-top:2px}
.nav-svg{width:100%;height:auto;display:block}
.legend{display:flex;flex-wrap:wrap;gap:10px 16px;font-size:12.5px;color:var(--ink2);margin:8px 0 4px}
.legend-item{display:inline-flex;align-items:center;gap:6px}
.legend-dot{width:10px;height:10px;border-radius:999px;display:inline-block}
.chart-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin:14px 0}
.distribution{border:1px solid var(--line);border-radius:9px;padding:14px 16px;background:#fff}
.distribution figcaption{font-weight:700;font-size:13.5px;margin-bottom:10px;color:var(--ink)}
.chart-bars{display:grid;gap:8px}
.chart-row{display:grid;grid-template-columns:92px minmax(0,1fr) 44px;gap:8px;align-items:center;font-size:12.5px}
.chart-track{height:14px;border-radius:4px;background:#f1f5f9;overflow:hidden}
.chart-track i{display:block;height:100%;border-radius:4px}
.chart-track .rise{background:#e11d48}
.chart-track .rise2{background:#fb7185}
.chart-track .slate{background:#64748b}
.chart-track .fall2{background:#4ade80}
.chart-track .fall{background:#16a34a}
.chart-row>b{text-align:right;font-variant-numeric:tabular-nums}
.table-wrap{overflow-x:auto;margin:12px 0 8px}
table{width:100%;border-collapse:collapse;font-size:13.2px}
th{background:#f1f5f9;color:var(--ink2);font-weight:700;text-align:left;padding:9px 10px;border-bottom:2px solid var(--line);white-space:nowrap;font-size:12.3px}
td{padding:9px 10px;border-bottom:1px solid #eef2f7;vertical-align:top}
tbody tr:hover{background:#fafbfd}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.badge{display:inline-block;font-size:11.5px;padding:1px 7px;border-radius:4px;font-weight:700;white-space:nowrap;background:#f1f5f9;color:#475569}
.b-pass{background:#dbeafe;color:#1e40af}
.b-gold{background:#fef9c3;color:#854d0e}
.b-warn{background:#fef3c7;color:#92400e}
.btn-link{display:inline-block;padding:3px 9px;border-radius:5px;border:1px solid #cbd5e1;background:#f8fafc;color:var(--ink);text-decoration:none;font-size:12px;font-weight:600;white-space:nowrap}
.btn-link:hover{background:#e2e8f0}
.toolbar{display:none;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0;font-size:12.5px}
.js .toolbar{display:flex}
.filter-lbl{color:var(--ink2);font-weight:600}
.toolbar input,.toolbar select{font:inherit;padding:7px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:var(--ink)}
.toolbar input{min-width:220px;max-width:100%}
.btn-reset{font:inherit;padding:6px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;color:var(--ink2);cursor:pointer}
.btn-reset:hover{background:#e2e8f0}
.count-pill{color:var(--ink3);margin-left:auto}
[hidden]{display:none!important}
footer{text-align:center;font-size:12.2px;color:var(--ink3);padding:22px 14px 0;border-top:1px solid var(--line);margin-top:14px;line-height:1.8}
@media(max-width:680px){.card-grid{grid-template-columns:1fr}.wrap{padding:14px 10px 0}header.hero{padding:20px 18px}section{padding:18px 14px}.toolbar input{min-width:0;width:100%}.count-pill{margin-left:0}}
""".strip()

_SITE_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  const bindFilter = (rootId) => {
    const root = document.getElementById(rootId);
    if (!root) return;
    const input = document.querySelector('[data-filter="' + rootId + '"]');
    const stratSel = document.querySelector('[data-strategy-filter="' + rootId + '"]');
    const stageSel = document.querySelector('[data-stage-filter="' + rootId + '"]');
    const resetBtn = document.querySelector('[data-reset-filter="' + rootId + '"]');
    const counter = document.querySelector('[data-count="' + rootId + '"]');
    const items = Array.from(root.querySelectorAll('[data-item]'), (el) => ({
      el,
      text: (el.dataset.search || '').toLocaleLowerCase(),
      strategy: el.dataset.strategy || '',
      stage: el.dataset.stage || '',
    }));
    const apply = () => {
      const q = input ? input.value.trim().toLocaleLowerCase() : '';
      const st = stratSel ? stratSel.value : '';
      const sg = stageSel ? stageSel.value : '';
      let shown = 0;
      for (const item of items) {
        const okText = q === '' || item.text.includes(q);
        const okStrat = st === '' || item.strategy === st;
        const okStage = sg === '' || item.stage === sg;
        const vis = okText && okStrat && okStage;
        item.el.hidden = !vis;
        if (vis) shown += 1;
      }
      if (counter) {
        counter.textContent = '显示 ' + shown + ' / ' + items.length + ' 条';
      }
    };
    if (input) input.addEventListener('input', apply);
    if (stratSel) stratSel.addEventListener('change', apply);
    if (stageSel) stageSel.addEventListener('change', apply);
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        if (input) input.value = '';
        if (stratSel) stratSel.value = '';
        if (stageSel) stageSel.value = '';
        apply();
      });
    }
    apply();
  };
  bindFilter('accounts-grid');
  bindFilter('reports-table');
})();
""".strip()


def _render_bucket_bars(title: str, h_stat: dict[str, Any]) -> str:
    buckets = h_stat.get("return_buckets") or {}
    rows = [
        ("≥ +5%", int(buckets.get("ge_5", 0)), "rise"),
        ("0% ~ +5%", int(buckets.get("pos_0_5", 0)), "rise2"),
        ("持平 0%", int(buckets.get("flat", 0)), "slate"),
        ("-5% ~ 0%", int(buckets.get("neg_0_5", 0)), "fall2"),
        ("≤ -5%", int(buckets.get("le_neg_5", 0)), "fall"),
    ]
    max_val = max(1, *(c for _, c, _ in rows))
    bars_html = []
    for lbl, cnt, tone in rows:
        pct = (cnt / max_val) * 100.0 if cnt > 0 else 0.0
        bars_html.append(
            '<div class="chart-row">'
            f'<span>{_esc(lbl)}</span>'
            f'<div class="chart-track" aria-hidden="true"><i class="{tone}" style="width:{pct:.1f}%"></i></div>'
            f'<b>{cnt}</b>'
            '</div>'
        )
    obs_cnt = int(h_stat.get("observed_count", 0))
    pend_cnt = int(h_stat.get("pending_count", 0))
    miss_cnt = int(h_stat.get("missing_count", 0))
    return (
        '<figure class="distribution">'
        f'<figcaption>{_esc(title)}</figcaption>'
        f'<div class="chart-bars">{"".join(bars_html)}</div>'
        f'<p class="small muted" style="margin-top:8px">已观察 {obs_cnt} · 待到达 {pend_cnt} · 缺数/停牌 {miss_cnt}（价格观察非模拟成交收益）</p>'
        '</figure>'
    )


def _render_site_index_html(manifest: dict[str, Any]) -> str:
    """将结构化脱敏 manifest 渲染为离线可读、零外链的公开展示站主页 index.html。"""
    title = str(manifest["title"])
    generated_at = datetime.fromisoformat(str(manifest["generated_at"]))
    summary = manifest["summary"]
    strategies = manifest["strategies"]
    accounts = manifest["forward_accounts"]
    obs_section = manifest["observation_reviews"]
    reports = manifest["reports"]

    seen_opt_ids: set[str] = set()
    opt_parts: list[str] = []
    for s in strategies:
        sid = str(s["strategy_id"])
        if sid in seen_opt_ids:
            continue
        seen_opt_ids.add(sid)
        opt_parts.append(
            f'<option value="{_esc(sid)}">{_esc(s["strategy_name"])} ({_esc(sid)})</option>'
        )
    strategy_options_html = "".join(opt_parts)

    # 1. 前向模拟账户板块
    acc_parts: list[str] = [
        f'<p class="notice-bar"><strong>扣费账本口径声明</strong>：{_esc(ACCOUNT_DISCLAIMER)}。{_esc(ACCOUNT_RULES_SUMMARY)} '
        '以下全部曲线按初始基准 <code>1.0000</code> 归一化，绝不暴露个人初始本金、可用现金、总资产或单笔买入金额。</p>'
    ]

    accounts_with_nav = [a for a in accounts if a.get("nav_history")]
    if len(accounts_with_nav) >= 2:
        overlay_series = [
            {
                "label": f"{a['strategy_name']} v{a['strategy_version']}",
                "color": _SERIES_COLORS[i % len(_SERIES_COLORS)],
                "nav_history": a["nav_history"],
            }
            for i, a in enumerate(accounts_with_nav)
        ]
        legend_html = "".join(
            f'<span class="legend-item"><i class="legend-dot" style="background:{_esc(s["color"])}"></i>{_esc(s["label"])}</span>'
            for s in overlay_series
        )
        acc_parts.append("<h3>1.1 多策略归一化净值对比（基准 1.0000）</h3>")
        acc_parts.append(f'<div class="legend">{legend_html}</div>')
        acc_parts.append(render_nav_svg(overlay_series, width=960, height=260, title="多策略归一化净值对比"))

    acc_parts.append("<h3>1.2 各策略版本独立前向模拟账本</h3>")
    if accounts:
        acc_parts.append(
            '<div class="toolbar">'
            '<label class="filter-lbl" for="strat-accounts">按策略筛选</label>'
            f'<select id="strat-accounts" data-strategy-filter="accounts-grid"><option value="">全部策略</option>{strategy_options_html}</select>'
            '<button type="button" class="btn-reset" data-reset-filter="accounts-grid">清空</button>'
            '<span class="count-pill" data-count="accounts-grid" role="status" aria-live="polite"></span>'
            '</div>'
        )
        cards: list[str] = []
        for idx, acc in enumerate(accounts):
            is_priv = acc["visibility_mode"] == "private_redacted"
            vis_pill = (
                f'<span class="pill-priv">{_esc(PRIVATE_REDACTED_LABEL)}</span>'
                if is_priv
                else '<span class="pill-pub">公开策略</span>'
            )
            ret_html = (
                _fmt_pct_span(acc["total_return_pct"])
                if acc["total_return_pct"] is not None
                else '<span class="muted">尚无净值快照</span>'
            )
            nav_idx_txt = f"{acc['latest_nav_index']:.4f}" if acc["latest_nav_index"] is not None else "—"
            dd_txt = f"-{acc['max_drawdown_pct']:.2f}%" if acc["max_drawdown_pct"] is not None else "—"
            pos_ratio_txt = f"{acc['position_ratio_pct']:.1f}%" if acc["position_ratio_pct"] is not None else "—"
            fees = acc["fees"]
            svg_html = render_nav_svg(
                [
                    {
                        "label": f"{acc['strategy_name']} v{acc['strategy_version']}",
                        "color": _SERIES_COLORS[idx % len(_SERIES_COLORS)],
                        "nav_history": acc["nav_history"],
                    }
                ],
                width=520,
                height=190,
                title=f"{acc['strategy_name']} v{acc['strategy_version']} 归一化净值曲线",
            )
            priv_note = (
                f'<p class="small muted">{_esc(PRIVATE_REDACTED_DESCRIPTION)}</p>'
                if is_priv
                else ""
            )
            search_blob = f"{acc['strategy_id']} {acc['strategy_name']} {acc['strategy_version']} {acc['account_id']}"
            cards.append(
                f'<article class="strat-card" data-item="1" data-strategy="{_esc(acc["strategy_id"])}" data-search="{_esc(search_blob)}">'
                '<div class="strat-head">'
                f'<div><div class="strat-title">{_esc(acc["strategy_name"])} · v{_esc(acc["strategy_version"])}</div>'
                f'<div class="strat-sub">策略编号 <code>{_esc(acc["strategy_id"])}</code> · 最近盯市日 {_esc(acc["latest_nav_day"] or "尚无")}</div></div>'
                f'{vis_pill}'
                '</div>'
                '<div class="metric-row">'
                f'<div class="m-box"><div class="mv">{ret_html}</div><div class="mk">累计收益（扣费）</div></div>'
                f'<div class="m-box"><div class="mv">{_esc(nav_idx_txt)}</div><div class="mk">归一化净值（基准 1.0000）</div></div>'
                f'<div class="m-box"><div class="mv">{_esc(dd_txt)}</div><div class="mk">最大回撤</div></div>'
                f'<div class="m-box"><div class="mv">{acc["filled_count"]} / {acc["rejected_count"]}</div><div class="mk">成交 / 拒单笔数</div></div>'
                f'<div class="m-box"><div class="mv">{acc["positions_count"]} 只 · {_esc(pos_ratio_txt)}</div><div class="mk">持仓数 · 仓位占比</div></div>'
                '</div>'
                f'{svg_html}'
                f'<p class="small muted">费用口径：佣金万分之 {_esc(fees["commission_rate_bps"])}（最低 {_esc(fees["min_commission_yuan"])} 元）· '
                f'卖出印花税万分之 {_esc(fees["stamp_tax_sell_bps"])} · 双边滑点万分之 {_esc(fees["slippage_bps"])}；A 股 T+1 / 100 股整手。</p>'
                f'{priv_note}'
                '</article>'
            )
        acc_parts.append(f'<div class="card-grid" id="accounts-grid">{"".join(cards)}</div>')
    else:
        acc_parts.append('<div class="empty">当前尚无可公开展示的前向模拟账户记录。</div>')

    # 2. 原名单复盘观察板块（严格分栏）
    overall_obs = obs_section["overall"]
    by_strat_obs = obs_section["by_strategy"]
    obs_parts: list[str] = [
        f'<p class="notice-obs"><strong>独立复盘口径声明</strong>：<strong>{_esc(OBSERVATION_DISCLAIMER)}</strong>。'
        '原名单一经冻结归档永不改写，下表仅统计冻结原名单后续 T+1 / T+3 / T+5 复权价格观察表现与最高可接受买入价触发率，与上方扣费模拟账本完全隔离。</p>'
    ]

    overall_kpis: list[str] = []
    for h in STANDARD_OBSERVATION_HORIZONS:
        hs = overall_obs["by_horizon"].get(str(h), {})
        mean_html = _fmt_pct_span(hs.get("mean_return_pct"))
        win_txt = f"{hs['win_rate_pct']:.1f}%" if hs.get("win_rate_pct") is not None else "—"
        overall_kpis.append(
            f'<div class="env gold"><div class="v">{mean_html}</div>'
            f'<div class="k">T+{h} 观察均涨跌 · 红盘率 {_esc(win_txt)}（已观察 {hs.get("observed_count", 0)} / 共 {hs.get("total_count", 0)}）</div></div>'
        )
    trig_rate_txt = (
        f"{overall_obs['trigger_rate_pct']:.1f}%"
        if overall_obs.get("trigger_rate_pct") is not None
        else "—"
    )
    overall_kpis.append(
        f'<div class="env"><div class="v">{_esc(trig_rate_txt)}</div>'
        f'<div class="k">T+1 最高买入价触发率（已触发 {overall_obs["triggered_count"]} / 未触发 {overall_obs["not_triggered_count"]}）</div></div>'
    )
    obs_parts.append(f'<div class="env-grid">{"".join(overall_kpis)}</div>')

    dist_charts = [
        _render_bucket_bars(f"T+{h} 原名单观察收益分布", overall_obs["by_horizon"].get(str(h), {}))
        for h in STANDARD_OBSERVATION_HORIZONS
    ]
    obs_parts.append(f'<div class="chart-grid">{"".join(dist_charts)}</div>')

    if by_strat_obs:
        obs_rows_html: list[str] = []
        for item in by_strat_obs:
            h1 = item["by_horizon"].get("1", {})
            h3 = item["by_horizon"].get("3", {})
            h5 = item["by_horizon"].get("5", {})
            tr_txt = f"{item['trigger_rate_pct']:.1f}%" if item.get("trigger_rate_pct") is not None else "—"
            vis_tag = (
                f'<span class="pill-priv">{_esc(PRIVATE_REDACTED_LABEL)}</span>'
                if item["visibility_mode"] == "private_redacted"
                else '<span class="pill-pub">公开</span>'
            )
            obs_rows_html.append(
                '<tr>'
                f'<td><b>{_esc(item["strategy_name"])}</b> <span class="muted">v{_esc(item["strategy_version"])}</span> {vis_tag}</td>'
                f'<td class="num">{item["reviewed_runs_count"]} / {item["total_runs_count"]}</td>'
                f'<td class="num">{_fmt_pct_span(h1.get("mean_return_pct"))} <span class="small muted">({h1.get("observed_count", 0)})</span></td>'
                f'<td class="num">{_fmt_pct_span(h3.get("mean_return_pct"))} <span class="small muted">({h3.get("observed_count", 0)})</span></td>'
                f'<td class="num">{_fmt_pct_span(h5.get("mean_return_pct"))} <span class="small muted">({h5.get("observed_count", 0)})</span></td>'
                f'<td class="num">{_esc(tr_txt)} <span class="small muted">({item["triggered_count"]}/{item["triggered_count"] + item["not_triggered_count"]})</span></td>'
                '</tr>'
            )
        obs_parts.append(
            '<h3>2.1 分策略原名单 T+1 / T+3 / T+5 观察统计</h3>'
            '<div class="table-wrap"><table><thead><tr>'
            '<th>策略与版本</th><th class="num">已复盘 / 归档期数</th>'
            '<th class="num">T+1 观察均值 (样本)</th><th class="num">T+3 观察均值 (样本)</th>'
            '<th class="num">T+5 观察均值 (样本)</th><th class="num">T+1 买入价触发率</th>'
            f'</tr></thead><tbody>{"".join(obs_rows_html)}</tbody></table></div>'
        )
    else:
        obs_parts.append('<div class="empty">当前尚无可公开统计的原名单观察记录。</div>')

    # 3. 历期脱敏研报归档
    rep_parts: list[str] = [
        '<p class="lead">每期公开策略运行均生成离线单文件脱敏 HTML 研报（可直接双击或在静态托管站打开）；白名单私人策略仅公开汇总战绩与归一化净值曲线，不导出含参数与逐条规则明细的单期研报。</p>'
    ]
    if reports:
        rep_parts.append(
            '<div class="toolbar">'
            '<label class="filter-lbl" for="search-reports">搜索研报</label>'
            '<input id="search-reports" type="search" data-filter="reports-table" placeholder="输入日期、策略名、批次号或结论关键词">'
            '<label class="filter-lbl" for="strat-reports">策略</label>'
            f'<select id="strat-reports" data-strategy-filter="reports-table"><option value="">全部策略</option>{strategy_options_html}</select>'
            '<label class="filter-lbl" for="stage-reports">阶段</label>'
            '<select id="stage-reports" data-stage-filter="reports-table">'
            '<option value="">全部阶段</option><option value="draft">盘后初选</option><option value="confirm">交易前复核</option>'
            '</select>'
            '<button type="button" class="btn-reset" data-reset-filter="reports-table">清空</button>'
            '<span class="count-pill" data-count="reports-table" role="status" aria-live="polite"></span>'
            '</div>'
        )
        rep_rows: list[str] = []
        for rep in reports:
            stage_cn = STAGE_LABELS.get(rep["stage"], rep["stage"])
            retro_badge = ' <span class="badge b-warn">事后补查</span>' if rep["retrospective"] else ""
            search_blob = " ".join(
                str(x)
                for x in (
                    rep["as_of_date"],
                    rep["strategy_id"],
                    rep["strategy_name"],
                    rep["strategy_version"],
                    stage_cn,
                    rep["run_id"],
                    rep["verdict_headline"],
                )
            )
            rep_rows.append(
                f'<tr data-item="1" data-strategy="{_esc(rep["strategy_id"])}" '
                f'data-stage="{_esc(rep["stage"])}" data-search="{_esc(search_blob)}">'
                f'<td class="num">{_esc(rep["as_of_date"])}</td>'
                f'<td><b>{_esc(rep["strategy_name"])}</b> <span class="muted">v{_esc(rep["strategy_version"])}</span></td>'
                f'<td><span class="badge b-pass">{_esc(stage_cn)}</span>{retro_badge}</td>'
                f'<td class="num">{rep["consider_count"]} / {rep["candidate_count"]}</td>'
                f'<td class="num">{rep["gap_count"]}</td>'
                f'<td>{_esc(rep["verdict_headline"])}</td>'
                f'<td><a class="btn-link" href="{_esc(rep["report_rel_path"])}">打开研报</a></td>'
                '</tr>'
            )
        rep_parts.append(
            '<div class="table-wrap"><table id="reports-table"><thead><tr>'
            '<th class="num">交易日</th><th>策略</th><th>阶段</th>'
            '<th class="num">可考虑 / 候选</th><th class="num">缺口</th><th>一句话结论</th><th>离线研报</th>'
            f'</tr></thead><tbody>{"".join(rep_rows)}</tbody></table></div>'
        )
    else:
        rep_parts.append('<div class="empty">当前尚无已归档的公开策略单期脱敏研报。</div>')

    # 4. 隐私与口径说明
    sec4_html = (
        f'<p class="notice-bar"><strong>非实盘声明</strong>：{_esc(NON_LIVE_DISCLAIMER)}</p>'
        f'<p class="lead">{_esc(PRIVACY_BOUNDARY_SUMMARY)}</p>'
        '<div class="env-grid">'
        f'<div class="env"><div class="v">{summary["public_strategies_count"]}</div><div class="k">公开策略数量（完整脱敏研报）</div></div>'
        f'<div class="env"><div class="v">{summary["private_redacted_strategies_count"]}</div><div class="k">白名单脱敏私仓策略（仅曲线与汇总指标）</div></div>'
        f'<div class="env"><div class="v">{summary["reports_count"]}</div><div class="k">脱敏单文件 HTML 研报归档</div></div>'
        f'<div class="env"><div class="v"><a class="btn-link" href="data/site_manifest.json">site_manifest.json</a></div><div class="k">结构化脱敏公开清单（纯 JSON）</div></div>'
        '</div>'
    )

    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>\n{_SITE_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        '<header class="hero">\n'
        '  <div class="brand">公开战绩与前向跟踪展示站 '
        '<span class="pill-safe">零外链纯静态 · 强制脱敏 · 两本账严格分栏</span></div>\n'
        f"  <h1>{_esc(title)}</h1>\n"
        f'  <div class="meta">导出时间：<b>{_esc(_fmt_dt(generated_at))}</b>　|　'
        f'展示策略：<b>{summary["strategies_count"]} 套</b>（公开 {summary["public_strategies_count"]} · '
        f'脱敏私仓 {summary["private_redacted_strategies_count"]}）　|　'
        f'前向模拟账户：<b>{summary["accounts_count"]} 个</b>　|　'
        f'脱敏研报：<b>{summary["reports_count"]} 份</b></div>\n'
        '  <div class="hero-banner">'
        f'<strong>边界声明</strong>：{_esc(NON_LIVE_DISCLAIMER)} '
        f'前向模拟账本（{_esc(ACCOUNT_DISCLAIMER)}）与原名单复盘（{_esc(OBSERVATION_DISCLAIMER)}）严格分栏核算。'
        '</div>\n'
        "</header>\n"
        '<nav class="jump-links" aria-label="板块导航">'
        '<a href="#sec-accounts">1. 前向模拟账户（扣费账本）</a>'
        '<a href="#sec-observations">2. 原名单复盘观察（非成交收益）</a>'
        '<a href="#sec-reports">3. 历期脱敏研报归档</a>'
        '<a href="#sec-disclaimers">4. 口径与脱敏说明</a>'
        "</nav>\n"
        f'<section id="sec-accounts"><h2><span class="num">1</span>前向模拟账户战绩（独立扣费账本）</h2>{"".join(acc_parts)}</section>\n'
        f'<section id="sec-observations"><h2><span class="num">2</span>原名单复盘观察（{_esc(OBSERVATION_DISCLAIMER)}）</h2>{"".join(obs_parts)}</section>\n'
        f'<section id="sec-reports"><h2><span class="num">3</span>历期脱敏研报归档</h2>{"".join(rep_parts)}</section>\n'
        f'<section id="sec-disclaimers"><h2><span class="num">4</span>口径声明与隐私脱敏边界</h2>{sec4_html}</section>\n'
        "<footer>"
        "本静态站点由本地量化引擎脱敏导出，零第三方 CDN 依赖，支持直接离线双击浏览或部署至 GitHub Pages / Cloudflare Pages。<br>"
        f"导出时间 {_esc(_fmt_dt(generated_at))} · 完整结构化数据见 <code>data/site_manifest.json</code>"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_SITE_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def _render_site_readme(manifest: dict[str, Any]) -> str:
    """生成独立静态展示站 README.md（零本机路径、零密钥、零绝对资金额）。"""
    title = str(manifest["title"])
    summary = manifest["summary"]
    generated_at = str(manifest["generated_at"])
    lines = [
        f"# {title}",
        "",
        "本目录为独立公开静态展示站产物，由本地量化系统按脱敏契约导出，可离线直接打开或部署至 GitHub Pages / Cloudflare Pages。",
        "",
        "## 口径与边界声明",
        "",
        f"- **非实盘声明**：{NON_LIVE_DISCLAIMER}",
        f"- **前向模拟账户**：{ACCOUNT_DISCLAIMER}。{ACCOUNT_RULES_SUMMARY}",
        f"- **原名单复盘观察**：{OBSERVATION_DISCLAIMER}。冻结原名单一经归档永不改写，与扣费前向模拟账本严格分栏核算。",
        f"- **隐私与脱敏**：{PRIVACY_BOUNDARY_SUMMARY}",
        "",
        "## 当前站点概览",
        "",
        f"- 导出时间：`{generated_at}`",
        f"- 展示策略：{summary['strategies_count']} 套（公开 {summary['public_strategies_count']} 套，白名单脱敏私仓 {summary['private_redacted_strategies_count']} 套）",
        f"- 前向模拟账户：{summary['accounts_count']} 个",
        f"- 脱敏单期研报：{summary['reports_count']} 份",
        "",
        "## 文件结构",
        "",
        "- `index.html`：多期战绩总览页（零外链纯静态，含内联 SVG 净值曲线与原生筛选交互）",
        "- `reports/<run_id>.html`：历期公开策略脱敏单文件研报",
        "- `data/site_manifest.json`：结构化脱敏公开汇总数据",
        "- `.nojekyll`：禁用 GitHub Pages 默认 Jekyll 处理",
        "",
    ]
    return "\n".join(lines)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _sync_staging_to_site_dir(staging_root: Path, site_dir: Path) -> None:
    """将已通过零泄漏闸门的 staging 产物原子更新到目标站点目录，严格保留 .git。"""
    site_dir.mkdir(parents=True, exist_ok=True)

    staged_files: set[str] = set()
    for src_file in sorted(staging_root.rglob("*"), key=lambda p: p.as_posix()):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(staging_root).as_posix()
        top_part = rel.split("/", 1)[0]
        if top_part in _PRESERVED_SITE_ENTRIES:
            raise ReportError(f"staging 产物禁止覆盖保留路径: {rel}")
        staged_files.add(rel)
        dest_file = site_dir / rel
        _atomic_write_text(dest_file, src_file.read_text(encoding="utf-8"))

    # 仅清理托管目录（reports/ 与 data/）内不再存在的过时产物，绝不触碰 .git / .gitignore / CNAME
    for managed_sub in ("reports", "data"):
        sub_dir = site_dir / managed_sub
        if not sub_dir.is_dir():
            continue
        for existing in sorted(sub_dir.rglob("*"), key=lambda p: p.as_posix(), reverse=True):
            rel = existing.relative_to(site_dir).as_posix()
            if existing.is_file() and rel not in staged_files:
                existing.unlink()
            elif existing.is_dir():
                try:
                    if not any(existing.iterdir()):
                        existing.rmdir()
                except OSError:
                    pass


def export_public_site(
    settings: Settings,
    *,
    site_dir: str | Path | None = None,
    title: str | None = None,
    include_private_ids: Iterable[str] | None = None,
    base_url: str | None = None,
    public_strategies_dir: Path | None = None,
    private_strategies_dir: Path | None = None,
    extra_secrets: Iterable[str] = (),
    extra_paths: Iterable[str | Path] = (),
    forbidden_literals: Iterable[str] = (),
    now: datetime | None = None,
) -> ExportedPublicSite:
    """导出多期脱敏战绩与独立公开静态展示站（原子暂存 + 强制零泄漏闸门）。"""
    cfg = parse_public_site_config(
        settings,
        site_dir=site_dir,
        title=title,
        include_private_ids=include_private_ids,
        base_url=base_url,
    )
    generated_at = _ensure_tz(now or now_shanghai())
    whitelist = set(cfg.include_private_ids)

    catalog = _StrategyVisibilityCatalog(
        settings,
        public_dir=public_strategies_dir,
        private_dir=private_strategies_dir,
    )

    all_accounts_meta = list_accounts(settings)
    all_runs_meta = list_runs(settings)

    # 收集工作区内所有 (strategy_id, strategy_version) 组合
    discovered_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for acc_m in all_accounts_meta:
        pair = (str(acc_m["strategy_id"]), str(acc_m["strategy_version"]))
        discovered_pairs.setdefault(pair, {"has_account": False, "runs": []})
        discovered_pairs[pair]["has_account"] = True
    for run_m in all_runs_meta:
        pair = (str(run_m["strategy_id"]), str(run_m["strategy_version"]))
        discovered_pairs.setdefault(pair, {"has_account": False, "runs": []})
        discovered_pairs[pair]["runs"].append(run_m)

    # 严格按可见性与白名单过滤
    exported_pairs: dict[tuple[str, str], str] = {}
    excluded_ids: set[str] = set()
    public_ids: set[str] = set()
    whitelisted_priv_ids: set[str] = set()

    for sid, sver in sorted(discovered_pairs.keys()):
        vis = catalog.resolve_visibility(sid, sver)
        if vis == "public":
            exported_pairs[(sid, sver)] = "public"
            public_ids.add(sid)
        elif sid in whitelist:
            exported_pairs[(sid, sver)] = "private_redacted"
            whitelisted_priv_ids.add(sid)
        else:
            excluded_ids.add(sid)

    with tempfile.TemporaryDirectory(prefix="quant_site_stage_") as tmp_stage_str:
        staging_root = Path(tmp_stage_str)
        reports_stage = staging_root / "reports"
        data_stage = staging_root / "data"
        reports_stage.mkdir(parents=True, exist_ok=True)
        data_stage.mkdir(parents=True, exist_ok=True)

        # 强制 include_account_amounts=False，并把目标站路径与临时目录纳入本机路径脱敏列表
        ctx = build_sanitize_context(
            settings,
            extra_secrets=extra_secrets,
            extra_paths=[cfg.site_dir, staging_root, *extra_paths],
            include_account_amounts=False,
        )

        clean_title = sanitize_text(cfg.title, ctx)
        clean_base_url = sanitize_text(cfg.base_url, ctx)

        # 1. 组装公开策略单期脱敏研报 + 采集各策略展示名与观察记录
        exported_reports: list[dict[str, Any]] = []
        strategy_names: dict[tuple[str, str], str] = {}
        obs_by_pair: dict[tuple[str, str], list[ObservationRecord]] = {}
        reviewed_runs_by_pair: dict[tuple[str, str], int] = {}
        total_runs_by_pair: dict[tuple[str, str], int] = {}
        all_exported_obs: list[ObservationRecord] = []
        total_exported_runs = 0
        total_reviewed_runs = 0

        for run_m in all_runs_meta:
            sid = str(run_m["strategy_id"])
            sver = str(run_m["strategy_version"])
            pair = (sid, sver)
            mode = exported_pairs.get(pair)
            if mode is None:
                continue

            rid = str(run_m["run_id"])
            total_runs_by_pair[pair] = total_runs_by_pair.get(pair, 0) + 1
            total_exported_runs += 1

            obs_list = get_observations(settings, rid, latest_only=True)
            if obs_list:
                obs_by_pair.setdefault(pair, []).extend(obs_list)
                all_exported_obs.extend(obs_list)
                reviewed_runs_by_pair[pair] = reviewed_runs_by_pair.get(pair, 0) + 1
                total_reviewed_runs += 1

            if mode == "public":
                bundle = build_report_bundle(
                    settings,
                    rid,
                    include_account=True,
                    include_account_amounts=False,
                    now=generated_at,
                )
                inconsistencies = verify_bundle_consistency(bundle)
                if inconsistencies:
                    raise ReportError(
                        f"研报 {rid} 一致性校验失败，已中止静态站导出: " + "；".join(inconsistencies)
                    )
                html_text = sanitize_text(render_report_html(bundle), ctx)
                rel_report = f"reports/{rid}.html"
                (staging_root / rel_report).write_text(html_text, encoding="utf-8")

                plan = bundle.run.plan
                strategy_names.setdefault(pair, sanitize_text(plan.strategy_name, ctx))
                ac = bundle.stats.action_counts
                exported_reports.append(
                    sanitize_data(
                        {
                            "run_id": rid,
                            "strategy_id": sid,
                            "strategy_name": plan.strategy_name,
                            "strategy_version": sver,
                            "visibility_mode": "public",
                            "stage": plan.stage,
                            "stage_label": STAGE_LABELS.get(plan.stage, plan.stage),
                            "as_of_date": plan.as_of_date,
                            "archived_at": bundle.run.archived_at.isoformat(),
                            "retrospective": bundle.run.retrospective,
                            "universe_count": bundle.stats.universe_count,
                            "candidate_count": bundle.stats.candidate_count,
                            "consider_count": ac.get("consider", 0),
                            "watch_count": ac.get("watch", 0),
                            "skip_count": ac.get("skip", 0),
                            "insufficient_evidence_count": ac.get("insufficient_evidence", 0),
                            "gap_count": bundle.stats.gap_count,
                            "ai_calls": plan.ai_calls,
                            "verdict_headline": bundle.verdict_headline,
                            "report_rel_path": rel_report,
                        },
                        ctx,
                    )
                )
            elif pair not in strategy_names:
                meta_entry = catalog.lookup_meta(sid, sver)
                if meta_entry is not None:
                    strategy_names[pair] = sanitize_text(meta_entry.name, ctx)
                else:
                    archived = load_run(settings, rid)
                    strategy_names[pair] = sanitize_text(archived.plan.strategy_name, ctx)

        # 2. 组装策略名与策略版本总览卡片（按 (strategy_id, strategy_version) 独立隔离）
        strategies_summary: list[dict[str, Any]] = []
        for pair, mode in sorted(exported_pairs.items()):
            sid, sver = pair
            meta_entry = catalog.lookup_meta(sid, sver)
            if pair not in strategy_names:
                strategy_names[pair] = (
                    sanitize_text(meta_entry.name, ctx) if meta_entry is not None else sid
                )
            display_name = strategy_names[pair]
            is_priv = mode == "private_redacted"
            desc = (
                PRIVATE_REDACTED_DESCRIPTION
                if is_priv
                else sanitize_text(meta_entry.description if meta_entry else "", ctx)
            )
            strategies_summary.append(
                {
                    "account_key": f"{sid}__v{sver}",
                    "strategy_id": sid,
                    "strategy_name": display_name,
                    "strategy_version": sver,
                    "visibility_mode": mode,
                    "redaction_label": PRIVATE_REDACTED_LABEL if is_priv else "公开策略",
                    "description": desc,
                    "detail_reports_exported": not is_priv,
                }
            )

        # 3. 组装前向模拟账户板块（扣费独立账本，零重算、零绝对额）
        forward_accounts: list[dict[str, Any]] = []
        for pair, mode in sorted(exported_pairs.items()):
            if not discovered_pairs[pair]["has_account"]:
                continue
            sid, sver = pair
            state = load_account(settings, sid, sver)
            nav_snaps = load_nav_history(settings, sid, sver)
            events = load_account_events(settings, sid, sver)
            forward_accounts.append(
                _build_public_account_record(
                    state,
                    nav_snaps,
                    events,
                    strategy_name=strategy_names[pair],
                    visibility_mode=mode,
                    ctx=ctx,
                )
            )

        # 4. 组装原名单复盘观察板块（非扣费模拟账户收益，严格分栏）
        obs_by_strategy: list[dict[str, Any]] = []
        for pair, mode in sorted(exported_pairs.items()):
            sid, sver = pair
            p_runs = total_runs_by_pair.get(pair, 0)
            p_obs = obs_by_pair.get(pair, [])
            if p_runs == 0 and not p_obs:
                continue
            agg = _aggregate_observations(
                p_obs,
                runs_with_obs_count=reviewed_runs_by_pair.get(pair, 0),
                total_runs_count=p_runs,
            )
            agg.update(
                {
                    "account_key": f"{sid}__v{sver}",
                    "strategy_id": sid,
                    "strategy_name": strategy_names[pair],
                    "strategy_version": sver,
                    "visibility_mode": mode,
                    "redaction_label": PRIVATE_REDACTED_LABEL if mode == "private_redacted" else "公开策略",
                }
            )
            obs_by_strategy.append(sanitize_data(agg, ctx))

        overall_obs = _aggregate_observations(
            all_exported_obs,
            runs_with_obs_count=total_reviewed_runs,
            total_runs_count=total_exported_runs,
        )

        # 5. 构造单一事实源 manifest
        manifest: dict[str, Any] = sanitize_data(
            {
                "schema_version": SITE_MANIFEST_SCHEMA_VERSION,
                "title": clean_title,
                "generated_at": generated_at.isoformat(),
                "base_url": clean_base_url,
                "amounts_redacted": True,
                "disclaimers": {
                    "account": ACCOUNT_DISCLAIMER,
                    "account_rules": ACCOUNT_RULES_SUMMARY,
                    "observation": OBSERVATION_DISCLAIMER,
                    "non_live": NON_LIVE_DISCLAIMER,
                    "privacy": PRIVACY_BOUNDARY_SUMMARY,
                },
                "summary": {
                    "strategies_count": len(strategies_summary),
                    "public_strategies_count": sum(
                        1 for s in strategies_summary if s["visibility_mode"] == "public"
                    ),
                    "private_redacted_strategies_count": sum(
                        1 for s in strategies_summary if s["visibility_mode"] == "private_redacted"
                    ),
                    "accounts_count": len(forward_accounts),
                    "reports_count": len(exported_reports),
                    "reviewed_runs_count": total_reviewed_runs,
                },
                "strategies": strategies_summary,
                "forward_accounts": forward_accounts,
                "observation_reviews": {
                    "disclaimer": OBSERVATION_DISCLAIMER,
                    "overall": overall_obs,
                    "by_strategy": obs_by_strategy,
                },
                "reports": exported_reports,
            },
            ctx,
        )

        consistency_errors = _verify_site_manifest_consistency(manifest, staging_root)
        if consistency_errors:
            raise ReportError("静态站清单一致性校验失败，已中止导出: " + "；".join(consistency_errors))

        # 6. 写入全部静态产物至临时 staging 目录
        (data_stage / "site_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (staging_root / "index.html").write_text(_render_site_index_html(manifest), encoding="utf-8")
        (staging_root / ".nojekyll").write_text("", encoding="utf-8")
        (staging_root / "README.md").write_text(_render_site_readme(manifest), encoding="utf-8")

        # 7. 强制零泄漏闸门：对 staging 中每一个文件执行全量扫描
        leaks = scan_site_directory_leaks(staging_root, ctx, forbidden_literals=forbidden_literals)
        if leaks:
            raise ReportError(
                "静态站零泄漏闸门未通过，已中止导出且未修改目标目录: " + "；".join(leaks)
            )

        # 8. 全部通过后才原子切换/更新到目标 site_dir（严格保留 site_dir/.git）
        _sync_staging_to_site_dir(staging_root, cfg.site_dir)

    final_report_paths = tuple(cfg.site_dir / r["report_rel_path"] for r in exported_reports)
    return ExportedPublicSite(
        site_dir=cfg.site_dir,
        title=clean_title,
        generated_at=generated_at,
        index_path=cfg.site_dir / "index.html",
        manifest_path=cfg.site_dir / "data" / "site_manifest.json",
        readme_path=cfg.site_dir / "README.md",
        nojekyll_path=cfg.site_dir / ".nojekyll",
        report_paths=final_report_paths,
        exported_strategy_ids=tuple(sorted(public_ids | whitelisted_priv_ids)),
        public_strategy_ids=tuple(sorted(public_ids)),
        whitelisted_private_ids=tuple(sorted(whitelisted_priv_ids)),
        excluded_strategy_ids=tuple(sorted(excluded_ids)),
        manifest=manifest,
        leaks=(),
    )


def _run_site_git(site_path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    """在独立静态站目录内执行本地 Git 命令，代码层硬拦截 push 与全局配置修改。"""
    lowered = [a.lower() for a in args]
    if "push" in lowered:
        raise ReportError("公开静态站本地 Git 辅助函数严禁执行 git push")
    if "--global" in lowered or "--system" in lowered:
        raise ReportError("公开静态站本地 Git 辅助函数严禁修改全局或系统级 Git 配置")
    proc = subprocess.run(
        ["git", *args],
        cwd=str(site_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc


def commit_public_site(
    site_dir: str | Path,
    *,
    message: str | None = None,
    settings: Settings | None = None,
    author_name: str = DEFAULT_GIT_USER_NAME,
    author_email: str = DEFAULT_GIT_USER_EMAIL,
    now: datetime | None = None,
) -> PublicSiteCommitResult:
    """仅对独立静态站目录执行本地 Git 初始化与本地提交（永不推送远程，不改全局配置）。"""
    site_path = _validate_site_dir(site_dir, settings)
    if not site_path.is_dir():
        raise ReportError(f"公开静态站目录不存在，请先导出静态站: {site_path.name}")
    if not (site_path / "index.html").is_file() or not (site_path / "data" / "site_manifest.json").is_file():
        raise ReportError("目标目录缺少 index.html 或 data/site_manifest.json，拒绝执行提交")

    initialized = False
    if not (site_path / ".git").exists():
        init_res = _run_site_git(site_path, ["init", "-b", "main"])
        if init_res.returncode != 0:
            init_res = _run_site_git(site_path, ["init"])
        if init_res.returncode != 0:
            raise ReportError(f"静态站本地 git init 失败: {init_res.stderr.strip()}")
        initialized = True

    for cfg_key, cfg_val in (("user.name", author_name), ("user.email", author_email)):
        res = _run_site_git(site_path, ["config", "--local", cfg_key, cfg_val])
        if res.returncode != 0:
            raise ReportError(f"静态站本地 git config {cfg_key} 失败: {res.stderr.strip()}")

    add_res = _run_site_git(site_path, ["add", "--all"])
    if add_res.returncode != 0:
        raise ReportError(f"静态站 git add 失败: {add_res.stderr.strip()}")

    diff_res = _run_site_git(site_path, ["diff", "--cached", "--name-only"])
    if diff_res.returncode != 0:
        raise ReportError(f"检查静态站暂存变更失败: {diff_res.stderr.strip()}")
    changed = tuple(ln.strip() for ln in diff_res.stdout.splitlines() if ln.strip())

    ts = _ensure_tz(now or now_shanghai())
    commit_msg = (
        message.strip()
        if isinstance(message, str) and message.strip()
        else f"update public site ({ts.strftime('%Y-%m-%d %H:%M')})"
    )

    if not changed:
        head_res = _run_site_git(site_path, ["rev-parse", "HEAD"])
        sha = head_res.stdout.strip() if head_res.returncode == 0 else None
        return PublicSiteCommitResult(
            site_dir=site_path,
            initialized=initialized,
            committed=False,
            commit_sha=sha,
            message=commit_msg,
            changed_files=(),
        )

    commit_res = _run_site_git(site_path, ["commit", "-m", commit_msg])
    if commit_res.returncode != 0:
        raise ReportError(f"静态站本地 git commit 失败: {commit_res.stderr.strip() or commit_res.stdout.strip()}")

    head_res = _run_site_git(site_path, ["rev-parse", "HEAD"])
    sha = head_res.stdout.strip() if head_res.returncode == 0 else None
    return PublicSiteCommitResult(
        site_dir=site_path,
        initialized=initialized,
        committed=True,
        commit_sha=sha,
        message=commit_msg,
        changed_files=changed,
    )
