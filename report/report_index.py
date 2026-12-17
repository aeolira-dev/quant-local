"""离线研报机器索引（.report_index.json）、HTML <meta> 反查与中文易读文件名解析（纯标准库）。

设计约束：
- 严格遵守 report/ 单向依赖红线：仅导入标准库、core.config、core.market 与 report.site_nav；
- 作为 report/ 内部扁平叶节点模块，供 html_renderer、account_report、dashboard、backtest_report、portal 复用，零循环依赖；
- 优先读取 `<reports_dir>/.report_index.json` 并校验目标文件存在，缺失时自动回退递归扫描 `<meta>` 与传统 `{run_id}.html` / `{account_id}.html` 文件名。
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
import time as time_mod
from typing import Any, Mapping, Sequence

from core.config import Settings
from core.market import now_shanghai
from report.site_nav import rel_href

REPORT_INDEX_FILENAME = ".report_index.json"
META_RUN_ID_NAME = "quant-run-id"
META_ACCOUNT_ID_NAME = "quant-account-id"

_WIN_ILLEGAL_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_WIN_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_LEGACY_RUN_REV_RE = re.compile(r"^(?P<run_id>.+?)(?:_r(?P<rev>\d+))?\.html$", re.IGNORECASE)
_CN_VER_REV_RE = re.compile(r"_第(?P<rev>\d+)版\.html$", re.IGNORECASE)
_EN_VER_REV_RE = re.compile(r"_r(?P<rev>\d+)\.html$", re.IGNORECASE)

_META_TAG_PATTERNS: dict[str, tuple[re.Pattern[str], re.Pattern[str]]] = {}


def _meta_patterns(meta_name: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    cached = _META_TAG_PATTERNS.get(meta_name)
    if cached is not None:
        return cached
    escaped = re.escape(meta_name)
    p1 = re.compile(
        rf'<meta\b[^>]*\bname\s*=\s*["\']{escaped}["\'][^>]*\bcontent\s*=\s*["\']([^"\']+)["\']',
        re.IGNORECASE,
    )
    p2 = re.compile(
        rf'<meta\b[^>]*\bcontent\s*=\s*["\']([^"\']+)["\'][^>]*\bname\s*=\s*["\']{escaped}["\']',
        re.IGNORECASE,
    )
    pair = (p1, p2)
    _META_TAG_PATTERNS[meta_name] = pair
    return pair


def short_batch_id(run_id: str) -> str:
    """将完整 run_id 压缩为短批次码（如 #a1b2c3d4）。"""
    text = str(run_id or "").strip()
    if not text:
        return "#—"
    tail = text.rsplit("_", 1)[-1] if "_" in text else text
    return f"#{tail}"


def sanitize_filename_component(
    name: str,
    *,
    fallback: str = "report",
    max_len: int = 80,
) -> str:
    """清洗 Windows/跨平台文件名非法字符，保留中文与常规标点，防止保留字或空文件名。"""
    raw = str(name or "").strip()
    cleaned = _WIN_ILLEGAL_CHARS_RE.sub("_", raw)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned)
    cleaned = cleaned.strip(" ._")
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" ._")
    if not cleaned:
        fb = _WIN_ILLEGAL_CHARS_RE.sub("_", str(fallback or "report").strip())
        fb = _MULTI_UNDERSCORE_RE.sub("_", fb).strip(" ._")
        cleaned = fb[:max_len].rstrip(" ._") if fb else "report"
    if cleaned.upper() in _WIN_RESERVED_NAMES:
        cleaned = f"{cleaned}_"
    return cleaned or "report"


def resolve_daily_stage_label(
    stage: str,
    *,
    confirm_window: str | None = None,
) -> str:
    """将执行阶段与策略 schedule.confirm 映射为单日研报易读文件名阶段中文。"""
    stg = str(stage or "").strip().lower()
    if stg == "draft":
        return "盘后初选"
    if stg == "confirm":
        win = str(confirm_window or "").strip().lower()
        if win == "post_auction_0926":
            return "早盘复核"
        if win == "pre_close_1450":
            return "尾盘复核"
        return "交易前复核"
    return stg or "研报"


def extract_html_meta(path: Path, meta_name: str) -> str | None:
    """从离线 HTML 头部读取 `<meta name="meta_name" content="...">` 值（仅读取文件头 8KB）。"""
    try:
        with open(path, "rb") as fp:
            head = fp.read(8192).decode("utf-8", errors="ignore")
    except OSError:
        return None
    p1, p2 = _meta_patterns(meta_name)
    m = p1.search(head) or p2.search(head)
    if not m:
        return None
    val = html.unescape(m.group(1)).strip()
    return val or None


def _is_within_dir(target: Path, base_dir: Path) -> bool:
    try:
        res_t = target.expanduser().resolve()
        res_b = base_dir.expanduser().resolve()
    except OSError:
        return False
    return res_t != res_b and res_b in res_t.parents


def _safe_rel_inside_reports(reports_dir: Path, raw_rel: Any) -> tuple[str, Path] | None:
    if not isinstance(raw_rel, str):
        return None
    cleaned = raw_rel.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith(("/", "~")) or "://" in cleaned:
        return None
    if len(cleaned) >= 2 and cleaned[1] == ":":
        return None
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    res_root = reports_dir.expanduser().resolve()
    target = (res_root / Path(*parts)).resolve()
    if not _is_within_dir(target, res_root):
        return None
    if not target.is_file():
        return None
    return "/".join(parts), target


def _load_raw_report_index(reports_dir: Path) -> dict[str, dict[str, str]]:
    idx_path = reports_dir.expanduser().resolve() / REPORT_INDEX_FILENAME
    runs: dict[str, str] = {}
    accounts: dict[str, str] = {}
    if not idx_path.is_file():
        return {"runs": runs, "accounts": accounts}
    try:
        payload = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"runs": runs, "accounts": accounts}
    if not isinstance(payload, dict):
        return {"runs": runs, "accounts": accounts}
    raw_runs = payload.get("runs")
    if isinstance(raw_runs, dict):
        for k, v in raw_runs.items():
            rid = str(k or "").strip()
            if not rid:
                continue
            checked = _safe_rel_inside_reports(reports_dir, v)
            if checked is not None:
                runs[rid] = checked[0]
    raw_accs = payload.get("accounts")
    if isinstance(raw_accs, dict):
        for k, v in raw_accs.items():
            aid = str(k or "").strip()
            if not aid:
                continue
            checked = _safe_rel_inside_reports(reports_dir, v)
            if checked is not None:
                accounts[aid] = checked[0]
    return {"runs": runs, "accounts": accounts}


def load_report_index(reports_dir: Path) -> dict[str, dict[str, str]]:
    """读取并校验 `<reports_dir>/.report_index.json`（仅返回文件实际存在且未越界的条目）。"""
    return _load_raw_report_index(reports_dir)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _update_report_index_entry(
    reports_dir: Path,
    section: str,
    key: str,
    html_path: Path,
) -> str | None:
    res_reports = reports_dir.expanduser().resolve()
    res_target = html_path.expanduser().resolve()
    if not _is_within_dir(res_target, res_reports):
        return None
    rel = rel_href(res_reports, res_target)
    if not rel or rel.startswith("../"):
        return None
    data = _load_raw_report_index(res_reports)
    data[section][key] = rel
    payload = {
        "schema_version": 1,
        "updated_at": now_shanghai().isoformat(),
        "runs": dict(sorted(data["runs"].items())),
        "accounts": dict(sorted(data["accounts"].items())),
    }
    _atomic_write_json(res_reports / REPORT_INDEX_FILENAME, payload)
    return rel


def record_run_report(reports_dir: Path, run_id: str, html_path: Path) -> str | None:
    """将已导出的单日研报原子登记到 `<reports_dir>/.report_index.json` 的 runs 映射。"""
    rid = str(run_id or "").strip()
    if not rid:
        return None
    return _update_report_index_entry(reports_dir, "runs", rid, html_path)


def record_account_report(reports_dir: Path, account_id: str, html_path: Path) -> str | None:
    """将已导出的账户累计报告原子登记到 `<reports_dir>/.report_index.json` 的 accounts 映射。"""
    aid = str(account_id or "").strip()
    if not aid:
        return None
    return _update_report_index_entry(reports_dir, "accounts", aid, html_path)


def _iter_visible_html_files(root_dir: Path) -> list[Path]:
    if not root_dir.is_dir():
        return []
    res_root = root_dir.expanduser().resolve()
    out: list[Path] = []
    for entry in sorted(res_root.rglob("*.html"), key=lambda p: p.as_posix()):
        if not entry.is_file():
            continue
        try:
            rel_parts = entry.relative_to(res_root).parts
        except ValueError:
            continue
        if any(part.startswith(".") for part in rel_parts):
            continue
        out.append(entry)
    return out


def _extract_filename_revision(filename: str) -> int:
    m_cn = _CN_VER_REV_RE.search(filename)
    if m_cn:
        return int(m_cn.group("rev"))
    m_en = _EN_VER_REV_RE.search(filename)
    if m_en:
        return int(m_en.group("rev"))
    return 1


def _safe_mtime_ns(path: Path) -> int:
    try:
        return int(path.stat().st_mtime_ns)
    except OSError:
        return 0


def scan_run_reports(
    reports_dir: Path,
    *,
    accounts_dir: Path | None = None,
) -> dict[str, str]:
    """扫描单日研报，返回 `run_id -> 相对 reports_dir 的 POSIX 路径`。

    解析优先级：
    1. `<reports_dir>/.report_index.json`（校验目标文件存在）；
    2. 未在索引中的文件递归扫描 `<meta name="quant-run-id">`；
    3. 兼容无 `<meta>` 的存量 `{run_id}.html` / `{run_id}_rN.html` 文件名。
    """
    res_reports = reports_dir.expanduser().resolve()
    if not res_reports.is_dir():
        return {}

    idx = _load_raw_report_index(res_reports)
    result: dict[str, str] = dict(idx["runs"])
    indexed_paths: set[Path] = {
        (res_reports / rel).resolve()
        for rel in (*idx["runs"].values(), *idx["accounts"].values())
    }

    skip_dirs: list[Path] = []
    if accounts_dir is not None:
        skip_dirs.append(accounts_dir.expanduser().resolve())
    default_acc = (res_reports / "accounts").resolve()
    if default_acc not in skip_dirs:
        skip_dirs.append(default_acc)

    meta_best: dict[str, tuple[int, int, str]] = {}
    legacy_best: dict[str, tuple[int, str]] = {}

    for entry in _iter_visible_html_files(res_reports):
        res_entry = entry.resolve()
        if res_entry in indexed_paths:
            continue
        if res_entry.parent == res_reports and res_entry.name == "dashboard.html":
            continue
        if any(_is_within_dir(res_entry, sd) for sd in skip_dirs):
            continue
        rel = rel_href(res_reports, res_entry)
        if not rel or rel.startswith("../"):
            continue
        if extract_html_meta(res_entry, META_ACCOUNT_ID_NAME):
            continue
        meta_rid = extract_html_meta(res_entry, META_RUN_ID_NAME)
        if meta_rid:
            if meta_rid in result:
                continue
            rank = (_extract_filename_revision(res_entry.name), _safe_mtime_ns(res_entry), rel)
            prev = meta_best.get(meta_rid)
            if prev is None or rank >= prev:
                meta_best[meta_rid] = rank
            continue

        # 无 <meta> 的存量旧文件：按传统 {run_id}(_rN)?.html 匹配
        m = _LEGACY_RUN_REV_RE.match(res_entry.name)
        if not m:
            continue
        rid = m.group("run_id")
        if rid in result or rid in meta_best:
            continue
        rev = int(m.group("rev")) if m.group("rev") else 1
        prev_leg = legacy_best.get(rid)
        if prev_leg is None or rev >= prev_leg[0]:
            legacy_best[rid] = (rev, rel)

    for rid, (_, _, rel) in meta_best.items():
        result.setdefault(rid, rel)
    for rid, (_, rel) in legacy_best.items():
        result.setdefault(rid, rel)
    return result


def scan_account_reports(
    reports_dir: Path,
    *,
    accounts_dir: Path | None = None,
) -> dict[str, str]:
    """扫描账户累计报告，返回 `account_id -> 相对 reports_dir 的 POSIX 路径`。

    解析优先级：
    1. `<reports_dir>/.report_index.json`（校验目标文件存在）；
    2. 未在索引中的文件递归扫描 `<meta name="quant-account-id">`；
    3. 兼容账户目录下无 `<meta>` 的存量 `{account_id}.html` 文件名。
    """
    res_reports = reports_dir.expanduser().resolve()
    if not res_reports.is_dir():
        return {}

    idx = _load_raw_report_index(res_reports)
    result: dict[str, str] = dict(idx["accounts"])
    indexed_paths: set[Path] = {
        (res_reports / rel).resolve()
        for rel in (*idx["runs"].values(), *idx["accounts"].values())
    }

    acc_dirs: list[Path] = []
    if accounts_dir is not None:
        acc_dirs.append(accounts_dir.expanduser().resolve())
    default_acc = (res_reports / "accounts").resolve()
    if default_acc not in acc_dirs:
        acc_dirs.append(default_acc)

    meta_best: dict[str, tuple[int, str]] = {}
    legacy_map: dict[str, str] = {}

    for entry in _iter_visible_html_files(res_reports):
        res_entry = entry.resolve()
        if res_entry in indexed_paths:
            continue
        if res_entry.parent == res_reports and res_entry.name == "dashboard.html":
            continue
        rel = rel_href(res_reports, res_entry)
        if not rel or rel.startswith("../"):
            continue
        meta_aid = extract_html_meta(res_entry, META_ACCOUNT_ID_NAME)
        if meta_aid:
            if meta_aid in result:
                continue
            rank = (_safe_mtime_ns(res_entry), rel)
            prev = meta_best.get(meta_aid)
            if prev is None or rank >= prev:
                meta_best[meta_aid] = rank
            continue

        # 无 <meta> 的存量旧账户文件：位于账户目录且非单日研报
        if any(_is_within_dir(res_entry, ad) for ad in acc_dirs):
            if extract_html_meta(res_entry, META_RUN_ID_NAME):
                continue
            aid = res_entry.stem
            if aid and aid not in result and aid not in meta_best:
                legacy_map.setdefault(aid, rel)

    for aid, (_, rel) in meta_best.items():
        result.setdefault(aid, rel)
    for aid, rel in legacy_map.items():
        result.setdefault(aid, rel)
    return result


def scan_run_report_paths(settings: Settings) -> dict[str, Path]:
    """返回工作区内全部单日研报映射：`run_id -> 绝对 Path`。"""
    reports_dir = settings.path("reports").expanduser().resolve()
    cfg = settings.report_display_config()
    acc_dir = (reports_dir / cfg.accounts_subdir).expanduser().resolve()
    rel_map = scan_run_reports(reports_dir, accounts_dir=acc_dir)
    return {rid: (reports_dir / rel).resolve() for rid, rel in rel_map.items()}


def scan_account_report_paths(settings: Settings) -> dict[str, Path]:
    """返回工作区内全部账户累计报告映射：`account_id -> 绝对 Path`。"""
    reports_dir = settings.path("reports").expanduser().resolve()
    cfg = settings.report_display_config()
    acc_dir = (reports_dir / cfg.accounts_subdir).expanduser().resolve()
    rel_map = scan_account_reports(reports_dir, accounts_dir=acc_dir)
    return {aid: (reports_dir / rel).resolve() for aid, rel in rel_map.items()}


def resolve_account_report_path(settings: Settings, account_id: str) -> Path | None:
    """按 `.report_index.json` -> `<meta>` -> 存量文件名反查单个账户累计报告真实路径。"""
    aid = str(account_id or "").strip()
    if not aid:
        return None
    reports_dir = settings.path("reports").expanduser().resolve()
    idx = _load_raw_report_index(reports_dir)
    indexed_rel = idx["accounts"].get(aid)
    if indexed_rel:
        target = (reports_dir / indexed_rel).resolve()
        if target.is_file():
            return target
    return scan_account_report_paths(settings).get(aid)


def resolve_account_report_target_path(
    settings: Settings,
    strategy_id: str,
    strategy_version: str,
    *,
    strategy_name: str | None = None,
    all_accounts: Sequence[Mapping[str, Any]] | None = None,
    strategy_names_map: Mapping[str, str] | None = None,
) -> Path:
    """计算账户累计报告的标准落盘路径（支持 `filename_style="run_id"|"readable"` 与多版本/重名消歧）。"""
    cfg = settings.report_display_config()
    reports_dir = settings.path("reports").expanduser().resolve()
    acc_dir = (reports_dir / cfg.accounts_subdir).expanduser().resolve()
    account_id = f"{strategy_id}__v{strategy_version}"

    if cfg.filename_style != "readable":
        return acc_dir / f"{account_id}.html"

    clean_name = sanitize_filename_component(strategy_name or strategy_id, fallback=strategy_id)
    safe_ver = sanitize_filename_component(strategy_version, fallback="v")

    same_sid_versions: set[str] = {str(strategy_version)}
    same_clean_name_sids: set[str] = {str(strategy_id)}
    if all_accounts:
        for item in all_accounts:
            other_sid = str(item.get("strategy_id") or "").strip()
            other_ver = str(item.get("strategy_version") or "").strip()
            if not other_sid:
                continue
            if other_sid == strategy_id and other_ver:
                same_sid_versions.add(other_ver)
            if other_sid != strategy_id and strategy_names_map is not None:
                other_raw_name = strategy_names_map.get(other_sid) or other_sid
                other_clean = sanitize_filename_component(other_raw_name, fallback=other_sid)
                if other_clean == clean_name:
                    same_clean_name_sids.add(other_sid)

    if len(same_clean_name_sids) > 1:
        safe_sid = sanitize_filename_component(strategy_id, fallback="strategy")
        return acc_dir / f"{clean_name}_{safe_sid}_v{safe_ver}.html"

    if len(same_sid_versions) > 1:
        return acc_dir / f"{clean_name}_v{safe_ver}.html"

    candidate = acc_dir / f"{clean_name}.html"
    if candidate.is_file():
        existing_aid = extract_html_meta(candidate, META_ACCOUNT_ID_NAME)
        if existing_aid and existing_aid != account_id:
            return acc_dir / f"{clean_name}_v{safe_ver}.html"
    return candidate
