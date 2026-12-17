"""私人工作区路径定位与配置（config.toml / .env）只读解析。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import tomllib
from typing import Any

ENV_VAR = "QUANT_PRIVATE_DIR"
CODE_DIR_ENV_VAR = "QUANT_PRIVATE_CODE_DIR"
DATA_DIR_ENV_VAR = "QUANT_DATA_DIR"
STATE_DIR_ENV_VAR = "QUANT_STATE_DIR"
EPHEMERAL_ENV_VAR = "QUANT_EPHEMERAL_WORKSPACE"
DEFAULT_ROOT = Path.home() / "Documents" / "QuantPrivate"
SOURCE_ROOT = Path(__file__).resolve().parents[1]
SUBDIRS = ("factors", "strategies", "data", "runs", "accounts", "reports")
_CODE_SUBDIRS = frozenset({"factors", "strategies"})
_DATA_SUBDIRS = frozenset({"data"})
_STATE_SUBDIRS = frozenset({"runs", "accounts", "reports"})

DEFAULT_ACCOUNT_INITIAL_CASH_CENTS = 100_000_000
DEFAULT_ACCOUNT_COMMISSION_RATE_BPS = 1.0
DEFAULT_ACCOUNT_MIN_COMMISSION_CENTS = 500
DEFAULT_ACCOUNT_STAMP_TAX_SELL_BPS = 5.0
DEFAULT_ACCOUNT_SLIPPAGE_BPS = 10.0

_ACCOUNT_KEYS = frozenset(
    {
        "initial_cash_cents",
        "commission_rate_bps",
        "min_commission_cents",
        "stamp_tax_sell_bps",
        "slippage_bps",
    }
)

DEFAULT_REPORT_DAILY_LAYOUT = "flat"
DEFAULT_REPORT_DAILY_SUBDIR = "每日研报"
DEFAULT_REPORT_ACCOUNTS_SUBDIR = "accounts"
DEFAULT_REPORT_FILENAME_STYLE = "run_id"
DEFAULT_REPORT_HIDE_TECHNICAL_IDS = False

VALID_REPORT_DAILY_LAYOUTS = frozenset({"flat", "by_date"})
VALID_REPORT_FILENAME_STYLES = frozenset({"run_id", "readable"})
_REPORT_DISPLAY_KEYS = frozenset(
    {
        "daily_layout",
        "daily_subdir",
        "accounts_subdir",
        "filename_style",
        "hide_technical_ids",
    }
)
_REPORT_SUBTABLE_KEYS = frozenset({"public_site", "backtest"})


class ConfigError(Exception):
    """私人工作区定位或配置文件解析失败。"""


@dataclass(frozen=True)
class AccountDefaults:
    """工作区 [account] 默认前向模拟账户资金与费率配置。"""

    initial_cash_cents: int = DEFAULT_ACCOUNT_INITIAL_CASH_CENTS
    commission_rate_bps: float = DEFAULT_ACCOUNT_COMMISSION_RATE_BPS
    min_commission_cents: int = DEFAULT_ACCOUNT_MIN_COMMISSION_CENTS
    stamp_tax_sell_bps: float = DEFAULT_ACCOUNT_STAMP_TAX_SELL_BPS
    slippage_bps: float = DEFAULT_ACCOUNT_SLIPPAGE_BPS

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "initial_cash_cents": self.initial_cash_cents,
            "commission_rate_bps": self.commission_rate_bps,
            "min_commission_cents": self.min_commission_cents,
            "stamp_tax_sell_bps": self.stamp_tax_sell_bps,
            "slippage_bps": self.slippage_bps,
        }


@dataclass(frozen=True)
class ReportDisplayConfig:
    """工作区 [report] 单日研报目录布局、文件名风格与技术标识降噪配置。"""

    daily_layout: str = DEFAULT_REPORT_DAILY_LAYOUT
    daily_subdir: str = DEFAULT_REPORT_DAILY_SUBDIR
    accounts_subdir: str = DEFAULT_REPORT_ACCOUNTS_SUBDIR
    filename_style: str = DEFAULT_REPORT_FILENAME_STYLE
    hide_technical_ids: bool = DEFAULT_REPORT_HIDE_TECHNICAL_IDS

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "daily_layout": self.daily_layout,
            "daily_subdir": self.daily_subdir,
            "accounts_subdir": self.accounts_subdir,
            "filename_style": self.filename_style,
            "hide_technical_ids": self.hide_technical_ids,
        }


def _parse_int_field(table: dict[str, Any], key: str, default: int, *, minimum: int) -> int:
    if key not in table:
        return default
    raw = table[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigError(f"[account].{key} 必须为整数，收到: {raw!r}")
    if raw < minimum:
        op = "> 0" if minimum == 1 else f">= {minimum}"
        raise ConfigError(f"[account].{key} 必须 {op}，收到: {raw!r}")
    return raw


def _parse_rate_field(table: dict[str, Any], key: str, default: float) -> float:
    if key not in table:
        return default
    raw = table[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ConfigError(f"[account].{key} 必须为有限数值，收到: {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val < 0:
        raise ConfigError(f"[account].{key} 必须为非负有限数值，收到: {raw!r}")
    return val


def parse_account_defaults(config: dict[str, Any]) -> AccountDefaults:
    """解析 config.toml 中的 [account] 默认配置节，缺省时返回标准默认值。"""
    raw_section = config.get("account")
    if raw_section is None:
        return AccountDefaults()
    if not isinstance(raw_section, dict):
        raise ConfigError("[account] 配置节必须为表对象")
    unknown = sorted(set(raw_section.keys()) - _ACCOUNT_KEYS)
    if unknown:
        raise ConfigError(f"[account] 包含未知配置项: {', '.join(unknown)}")
    return AccountDefaults(
        initial_cash_cents=_parse_int_field(
            raw_section, "initial_cash_cents", DEFAULT_ACCOUNT_INITIAL_CASH_CENTS, minimum=1
        ),
        commission_rate_bps=_parse_rate_field(
            raw_section, "commission_rate_bps", DEFAULT_ACCOUNT_COMMISSION_RATE_BPS
        ),
        min_commission_cents=_parse_int_field(
            raw_section, "min_commission_cents", DEFAULT_ACCOUNT_MIN_COMMISSION_CENTS, minimum=0
        ),
        stamp_tax_sell_bps=_parse_rate_field(
            raw_section, "stamp_tax_sell_bps", DEFAULT_ACCOUNT_STAMP_TAX_SELL_BPS
        ),
        slippage_bps=_parse_rate_field(
            raw_section, "slippage_bps", DEFAULT_ACCOUNT_SLIPPAGE_BPS
        ),
    )


def _validate_relative_subdir_parts(raw: Any, context_label: str) -> tuple[str, ...]:
    """校验合法相对子目录路径（禁止绝对路径、盘符、家目录、.. 逃逸与根目录本身），返回规范化路径段。"""
    if not isinstance(raw, str):
        raise ConfigError(f"{context_label} 必须为非空相对路径字符串，收到: {raw!r}")
    cleaned = raw.strip()
    if not cleaned:
        raise ConfigError(f"{context_label} 不能为空")
    if "\x00" in cleaned:
        raise ConfigError(f"{context_label} 包含非法空字符")
    if cleaned.startswith(("/", "\\", "~")) or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise ConfigError(f"{context_label} 必须为相对路径，禁止绝对路径或盘符: {raw!r}")
    normalized = cleaned.replace("\\", "/")
    raw_parts = normalized.split("/")
    segments: list[str] = []
    for part in raw_parts:
        if part == "..":
            raise ConfigError(f"{context_label} 禁止包含 '..' 逃逸路径: {raw!r}")
        if part in ("", "."):
            continue
        segments.append(part)
    if not segments:
        raise ConfigError(f"{context_label} 不能指向目录本身: {raw!r}")
    return tuple(segments)


def _paths_overlap_strict(path_a: Path, path_b: Path) -> bool:
    return path_a == path_b or path_a in path_b.parents or path_b in path_a.parents


def parse_workspace_paths(config: dict[str, Any], root: Path) -> dict[str, Path]:
    """解析并校验 config.toml [paths] 动态工作区子目录配置（返回逻辑目录名 -> 相对 Path）。"""
    raw_section = config.get("paths")
    if raw_section is None:
        return {}
    if not isinstance(raw_section, dict):
        raise ConfigError("[paths] 配置节必须为表对象")
    allowed = set(SUBDIRS)
    unknown = sorted(set(raw_section.keys()) - allowed)
    if unknown:
        raise ConfigError(
            f"[paths] 仅支持配置 {', '.join(SUBDIRS)}，收到未知键: {', '.join(unknown)}"
        )

    resolved_root = root.expanduser().resolve()
    rel_map: dict[str, Path] = {}
    resolved_map: dict[str, Path] = {}
    display_rel: dict[str, str] = {}

    for key, raw_val in raw_section.items():
        segs = _validate_relative_subdir_parts(raw_val, f"[paths].{key}")
        rel_path = Path(*segs)
        resolved = (resolved_root / rel_path).resolve()
        if resolved == resolved_root or resolved_root not in resolved.parents:
            raise ConfigError(f"[paths].{key} 必须严格位于工作区目录内，禁止越界: {raw_val!r}")
        if _paths_overlap_strict(resolved, SOURCE_ROOT):
            raise ConfigError(f"[paths].{key} 不能指向或包含源码仓库: {raw_val!r}")
        rel_map[key] = rel_path
        resolved_map[key] = resolved
        display_rel[key] = "/".join(segs)

    for sub in SUBDIRS:
        if sub not in resolved_map:
            resolved_sub = (resolved_root / sub).resolve()
            resolved_map[sub] = resolved_sub
            display_rel[sub] = sub

    names = list(SUBDIRS)
    for idx, name_a in enumerate(names):
        path_a = resolved_map[name_a]
        for name_b in names[idx + 1 :]:
            path_b = resolved_map[name_b]
            if _paths_overlap_strict(path_a, path_b):
                raise ConfigError(
                    f"[paths] 逻辑目录 {name_a!r}（{display_rel[name_a]}）与 "
                    f"{name_b!r}（{display_rel[name_b]}）互相重叠，请调整为互不嵌套的独立目录"
                )

    return rel_map


def parse_report_display_config(config: dict[str, Any]) -> ReportDisplayConfig:
    """解析 config.toml [report] 研报布局、易读文件名与技术标识降噪配置（缺省保持原行为）。"""
    raw_section = config.get("report")
    if raw_section is None:
        return ReportDisplayConfig()
    if not isinstance(raw_section, dict):
        raise ConfigError("[report] 配置节必须为表对象")

    unknown = sorted(set(raw_section.keys()) - _REPORT_DISPLAY_KEYS - _REPORT_SUBTABLE_KEYS)
    if unknown:
        raise ConfigError(f"[report] 包含未知配置项: {', '.join(unknown)}")

    daily_layout = DEFAULT_REPORT_DAILY_LAYOUT
    if "daily_layout" in raw_section and raw_section["daily_layout"] is not None:
        raw_layout = raw_section["daily_layout"]
        if not isinstance(raw_layout, str) or raw_layout.strip().lower() not in VALID_REPORT_DAILY_LAYOUTS:
            raise ConfigError(
                f"[report].daily_layout 必须为 {sorted(VALID_REPORT_DAILY_LAYOUTS)} 之一，收到: {raw_layout!r}"
            )
        daily_layout = raw_layout.strip().lower()

    daily_subdir = DEFAULT_REPORT_DAILY_SUBDIR
    if "daily_subdir" in raw_section and raw_section["daily_subdir"] is not None:
        segs = _validate_relative_subdir_parts(raw_section["daily_subdir"], "[report].daily_subdir")
        daily_subdir = "/".join(segs)

    accounts_subdir = DEFAULT_REPORT_ACCOUNTS_SUBDIR
    if "accounts_subdir" in raw_section and raw_section["accounts_subdir"] is not None:
        segs = _validate_relative_subdir_parts(raw_section["accounts_subdir"], "[report].accounts_subdir")
        accounts_subdir = "/".join(segs)

    filename_style = DEFAULT_REPORT_FILENAME_STYLE
    if "filename_style" in raw_section and raw_section["filename_style"] is not None:
        raw_style = raw_section["filename_style"]
        if not isinstance(raw_style, str) or raw_style.strip().lower() not in VALID_REPORT_FILENAME_STYLES:
            raise ConfigError(
                f"[report].filename_style 必须为 {sorted(VALID_REPORT_FILENAME_STYLES)} 之一，收到: {raw_style!r}"
            )
        filename_style = raw_style.strip().lower()

    hide_technical_ids = DEFAULT_REPORT_HIDE_TECHNICAL_IDS
    if "hide_technical_ids" in raw_section and raw_section["hide_technical_ids"] is not None:
        raw_hide = raw_section["hide_technical_ids"]
        if type(raw_hide) is not bool:
            raise ConfigError(f"[report].hide_technical_ids 必须为布尔值，收到: {raw_hide!r}")
        hide_technical_ids = raw_hide

    daily_rel = Path(*daily_subdir.split("/"))
    acc_rel = Path(*accounts_subdir.split("/"))
    if _paths_overlap_strict(daily_rel, acc_rel):
        raise ConfigError(
            f"[report].daily_subdir（{daily_subdir}）与 [report].accounts_subdir（{accounts_subdir}）互相重叠"
        )

    return ReportDisplayConfig(
        daily_layout=daily_layout,
        daily_subdir=daily_subdir,
        accounts_subdir=accounts_subdir,
        filename_style=filename_style,
        hide_technical_ids=hide_technical_ids,
    )



def resolve_root(explicit: str | Path | None = None) -> Path:
    """按 显式参数 > 环境变量 > 默认路径 定位并校验私人工作区根目录。"""
    if explicit is not None:
        if isinstance(explicit, str) and not explicit.strip():
            raise ConfigError("显式指定的私人工作区路径不能为空")
        candidate = Path(explicit)
    else:
        env_value = os.environ.get(ENV_VAR, "").strip()
        candidate = Path(env_value) if env_value else DEFAULT_ROOT

    root = candidate.expanduser().resolve()
    if root == SOURCE_ROOT or SOURCE_ROOT in root.parents:
        raise ConfigError(f"私人工作区不能位于源码仓库内: {root}")
    if not root.exists():
        raise ConfigError(
            f"私人工作区目录不存在: {root}；请先创建目录或通过环境变量 {ENV_VAR} 指定"
        )
    if not root.is_dir():
        raise ConfigError(
            f"私人工作区路径不是目录: {root}；请通过环境变量 {ENV_VAR} 指定有效目录"
        )
    return root


def parse_env_file(path: Path) -> dict[str, str]:
    """解析 .env 键值文件；文件不存在返回空字典，格式错误报错且不回显行内容。"""
    if not path.exists():
        return {}
    if not path.is_file():
        raise ConfigError(f"凭据路径不是文件: {path.name}")

    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"读取凭据文件失败: {path.name}") from exc

    credentials: dict[str, str] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ConfigError(f"{path.name} 第 {lineno} 行格式无效：缺少 '='")
        key, value = stripped.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"{path.name} 第 {lineno} 行格式无效：变量名为空")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        credentials[key] = value
    return credentials


def _is_truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _resolve_override_dir(env_name: str) -> Path | None:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    resolved = Path(raw).expanduser().resolve()
    if resolved == SOURCE_ROOT or SOURCE_ROOT in resolved.parents:
        raise ConfigError(f"{env_name} 不能位于源码仓库内: {resolved}")
    return resolved


def _ensure_ephemeral_workspace() -> Path:
    import tempfile

    base = Path(tempfile.gettempdir()) / "quant_local_ephemeral_ws"
    base.mkdir(parents=True, exist_ok=True)
    for sub in SUBDIRS:
        (base / sub).mkdir(parents=True, exist_ok=True)
    cfg_path = base / "config.toml"
    if not cfg_path.exists():
        cfg_path.write_text("# Ephemeral workspace config (auto-created)\n", encoding="utf-8")
    return base.resolve()


@dataclass(frozen=True)
class Settings:
    """只读私人工作区配置快照。"""

    root: Path
    config: dict[str, Any]
    _credentials: dict[str, str] = field(repr=False)
    code_root: Path | None = None
    data_root: Path | None = None
    state_root: Path | None = None

    def path(self, name: str) -> Path:
        """按 环境变量覆盖 > config.toml [paths] > 默认子目录名 返回私人工作区子目录路径。"""
        if name not in SUBDIRS:
            raise KeyError(f"未知私人工作区子目录: {name!r}")
        if name in _CODE_SUBDIRS and self.code_root is not None:
            return self.code_root / name
        if name in _DATA_SUBDIRS and self.data_root is not None:
            return self.data_root
        if name in _STATE_SUBDIRS and self.state_root is not None:
            return self.state_root / name
        if self.config.get("paths") is not None:
            custom_paths = parse_workspace_paths(self.config, self.root)
            if name in custom_paths:
                return self.root / custom_paths[name]
        return self.root / name

    def credential(self, name: str) -> str | None:
        """读取凭据值；缺失或空字符串返回 None。"""
        value = self._credentials.get(name)
        return value if value else None

    def account_defaults(self) -> AccountDefaults:
        """返回当前工作区 [account] 默认资金与费率配置。"""
        return parse_account_defaults(self.config)

    def report_display_config(self) -> ReportDisplayConfig:
        """返回当前工作区 [report] 研报目录布局、易读文件名与技术标识降噪配置。"""
        return parse_report_display_config(self.config)

    def strategy_category_labels(self) -> dict[str, tuple[str, str]]:
        """解析可选本地 config.toml 中的 [strategy_categories] 展示名映射（key -> (中文名, 描述)）。"""
        return parse_strategy_categories(self.config)

    def strategy_category_slots(self) -> dict[str, str]:
        """解析可选本地 config.toml 中的 [strategy_categories.<key>].slot_kind 报告剖析插槽映射。"""
        return parse_strategy_category_slots(self.config)

    def strategy_family_configs(self) -> dict[str, dict[str, Any]]:
        """解析可选本地 config.toml 中的 [strategy_families] 策略家族归组与变体标注映射。"""
        return parse_strategy_families(self.config)

    def endpoint_url(self, key: str, env_var: str, default: str) -> str:
        """按 环境变量/.env > config.toml [data.endpoints] 或 [channels.endpoints] > 默认官方地址 解析服务基址。"""
        cred_val = self.credential(env_var)
        if cred_val and cred_val.strip():
            return cred_val.strip().rstrip("/")
        for sec_name in ("data", "channels"):
            sec = self.config.get(sec_name)
            if isinstance(sec, dict):
                ep = sec.get("endpoints")
                if isinstance(ep, dict):
                    raw = ep.get(key)
                    if isinstance(raw, str) and raw.strip():
                        return raw.strip().rstrip("/")
        return default.rstrip("/")


GDRIVE_FOLDER_ENV_VAR = "QUANT_GDRIVE_FOLDER"
GDRIVE_PARENT_FOLDER_ENV_VAR = "QUANT_GDRIVE_PARENT_FOLDER"
DEFAULT_GDRIVE_FOLDER_NAME = "quant_data"
DEFAULT_GDRIVE_PARENT_FOLDER_NAME = "Colab Notebooks"
_UNSET = object()

VALID_CATEGORY_SLOT_KINDS = frozenset({"multifactor", "timing_rotation", "mainline_short", "generic"})


def resolve_cloud_archive_folders(
    settings: Settings | None = None,
    *,
    folder_name: str | None = None,
    parent_folder_name: Any = _UNSET,
) -> tuple[str, str | None]:
    """按 显式参数 > 环境变量/.env > config.toml [cloud_archive] > 默认值 解析云端归档目录名。"""
    cfg_sec: dict[str, Any] = {}
    if settings is not None:
        raw_sec = settings.config.get("cloud_archive")
        if isinstance(raw_sec, dict):
            cfg_sec = raw_sec

    if folder_name is not None and str(folder_name).strip():
        eff_folder = str(folder_name).strip()
    else:
        env_folder = (
            settings.credential(GDRIVE_FOLDER_ENV_VAR)
            if settings is not None
            else os.environ.get(GDRIVE_FOLDER_ENV_VAR)
        )
        cfg_folder = cfg_sec.get("folder_name")
        if env_folder and str(env_folder).strip():
            eff_folder = str(env_folder).strip()
        elif isinstance(cfg_folder, str) and cfg_folder.strip():
            eff_folder = cfg_folder.strip()
        else:
            eff_folder = DEFAULT_GDRIVE_FOLDER_NAME

    if parent_folder_name is not _UNSET:
        if parent_folder_name is None:
            eff_parent: str | None = None
        else:
            cleaned_p = str(parent_folder_name).strip()
            eff_parent = cleaned_p or None
    else:
        raw_env_parent = (
            settings._credentials.get(GDRIVE_PARENT_FOLDER_ENV_VAR)
            if settings is not None
            else os.environ.get(GDRIVE_PARENT_FOLDER_ENV_VAR)
        )
        if raw_env_parent is not None:
            cleaned_p = str(raw_env_parent).strip()
            eff_parent = cleaned_p or None
        elif "parent_folder_name" in cfg_sec:
            raw_cfg_p = cfg_sec.get("parent_folder_name")
            eff_parent = str(raw_cfg_p).strip() or None if raw_cfg_p is not None else None
        else:
            eff_parent = DEFAULT_GDRIVE_PARENT_FOLDER_NAME

    return eff_folder, eff_parent


def parse_strategy_categories(config: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """解析可选 [strategy_categories] 配置节（支持字符串值或 {label, description, slot_kind} 表）。"""
    raw = config.get("strategy_categories")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("[strategy_categories] 配置节必须为表对象")
    out: dict[str, tuple[str, str]] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            continue
        if isinstance(v, str):
            lbl = v.strip()
            if lbl:
                out[key] = (lbl, "")
        elif isinstance(v, dict):
            lbl = str(v.get("label") or v.get("name") or "").strip()
            desc = str(v.get("description") or "").strip()
            slot = v.get("slot_kind")
            if slot is not None:
                if not isinstance(slot, str) or slot.strip().lower() not in VALID_CATEGORY_SLOT_KINDS:
                    raise ConfigError(
                        f"[strategy_categories].{key}.slot_kind 必须为 {sorted(VALID_CATEGORY_SLOT_KINDS)} 之一"
                    )
            if lbl:
                out[key] = (lbl, desc)
        else:
            raise ConfigError(f"[strategy_categories].{key} 必须为字符串或包含 label 的表对象")
    return out


def parse_strategy_category_slots(config: dict[str, Any]) -> dict[str, str]:
    """解析可选 [strategy_categories.<key>].slot_kind 显式剖析插槽映射。"""
    raw = config.get("strategy_categories")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key or not isinstance(v, dict):
            continue
        slot = v.get("slot_kind")
        if isinstance(slot, str) and slot.strip().lower() in VALID_CATEGORY_SLOT_KINDS:
            out[key] = slot.strip().lower()
    return out


def _parse_optional_note_items(
    raw: Any,
    context_label: str,
    field_name: str,
) -> tuple[str, ...]:
    """解析可选投研备注字段（支持非空字符串或字符串列表，去空白并保序去重）。"""
    if isinstance(raw, str):
        cleaned = raw.strip()
        return (cleaned,) if cleaned else ()
    if isinstance(raw, list):
        items: list[str] = []
        for idx, elem in enumerate(raw):
            if not isinstance(elem, str):
                raise ConfigError(f"{context_label}.{field_name}[{idx}] 必须为字符串，收到: {elem!r}")
            cleaned = elem.strip()
            if cleaned:
                items.append(cleaned)
        return tuple(dict.fromkeys(items))
    raise ConfigError(f"{context_label}.{field_name} 必须为字符串或字符串列表，收到: {raw!r}")


def _extract_family_entry_fields(
    table: dict[str, Any],
    context_label: str,
) -> dict[str, Any]:
    """提取并校验单条 [strategy_families] 映射表中的已知可选字段。"""
    entry: dict[str, Any] = {}
    raw_fid = table.get("family_id")
    if raw_fid is not None:
        if not isinstance(raw_fid, str) or not raw_fid.strip():
            raise ConfigError(f"{context_label}.family_id 必须为非空字符串")
        entry["family_id"] = raw_fid.strip()

    raw_fname = table.get("family_name")
    if raw_fname is None:
        raw_fname = table.get("name")
    if raw_fname is None:
        raw_fname = table.get("label")
    if raw_fname is not None:
        if not isinstance(raw_fname, str) or not raw_fname.strip():
            raise ConfigError(f"{context_label}.family_name 必须为非空字符串")
        entry["family_name"] = raw_fname.strip()

    raw_fdesc = table.get("family_desc")
    if raw_fdesc is None:
        raw_fdesc = table.get("description")
    if raw_fdesc is None:
        raw_fdesc = table.get("desc")
    if raw_fdesc is not None:
        if not isinstance(raw_fdesc, str):
            raise ConfigError(f"{context_label}.family_desc 必须为字符串")
        cleaned_desc = raw_fdesc.strip()
        if cleaned_desc:
            entry["family_desc"] = cleaned_desc

    raw_vlabel = table.get("variant_label")
    if raw_vlabel is None:
        raw_vlabel = table.get("variant")
    if raw_vlabel is not None:
        if not isinstance(raw_vlabel, str) or not raw_vlabel.strip():
            raise ConfigError(f"{context_label}.variant_label 必须为非空字符串")
        entry["variant_label"] = raw_vlabel.strip()

    if "is_extension" in table and table["is_extension"] is not None:
        raw_ext = table["is_extension"]
        if type(raw_ext) is not bool:
            raise ConfigError(f"{context_label}.is_extension 必须为布尔值，收到: {raw_ext!r}")
        entry["is_extension"] = raw_ext

    if "variant_order" in table and table["variant_order"] is not None:
        raw_ord = table["variant_order"]
        if isinstance(raw_ord, bool) or not isinstance(raw_ord, int):
            raise ConfigError(f"{context_label}.variant_order 必须为整数，收到: {raw_ord!r}")
        entry["variant_order"] = raw_ord

    raw_cat = table.get("category")
    if raw_cat is not None:
        if not isinstance(raw_cat, str) or not raw_cat.strip():
            raise ConfigError(f"{context_label}.category 必须为非空字符串")
        entry["category"] = raw_cat.strip()

    for note_key in (
        "pros",
        "cons",
        "regime_fit",
        "research_note",
        "pool_scope",
        "capacity_tier",
        "timing_risk_rule",
        "banned_scope",
        "variant_diff",
    ):
        if note_key in table and table[note_key] is not None:
            parsed_notes = _parse_optional_note_items(table[note_key], context_label, note_key)
            if parsed_notes:
                entry[note_key] = list(parsed_notes)

    if "verdict_status" in table and table["verdict_status"] is not None:
        parsed_verdict = _parse_optional_note_items(
            table["verdict_status"], context_label, "verdict_status"
        )
        if parsed_verdict:
            entry["verdict_status"] = " / ".join(parsed_verdict)

    return entry


def parse_strategy_families(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """解析可选 [strategy_families] 配置节（支持按 strategy_id / family_id 平铺或嵌套 variants 子表）。"""
    raw = config.get("strategy_families")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("[strategy_families] 配置节必须为表对象")
    out: dict[str, dict[str, Any]] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            continue
        if isinstance(v, str):
            lbl = v.strip()
            if lbl:
                out[key] = {"family_name": lbl}
        elif isinstance(v, dict):
            base_entry = _extract_family_entry_fields(v, f"[strategy_families].{key}")
            if base_entry:
                out[key] = {**out.get(key, {}), **base_entry}
            raw_variants = v.get("variants")
            if raw_variants is not None:
                if not isinstance(raw_variants, dict):
                    raise ConfigError(f"[strategy_families].{key}.variants 必须为表对象")
                fam_defaults: dict[str, Any] = {"family_id": base_entry.get("family_id") or key}
                for inherited_key in (
                    "family_name",
                    "family_desc",
                    "category",
                    "pros",
                    "cons",
                    "regime_fit",
                    "research_note",
                    "pool_scope",
                    "capacity_tier",
                    "timing_risk_rule",
                    "banned_scope",
                ):
                    if inherited_key in base_entry:
                        fam_defaults[inherited_key] = base_entry[inherited_key]
                fam_verdict = base_entry.get("verdict_status")
                for vk, vv in raw_variants.items():
                    vkey = str(vk).strip()
                    if not vkey:
                        continue
                    if isinstance(vv, str):
                        vlbl = vv.strip()
                        v_entry = {"variant_label": vlbl} if vlbl else {}
                    elif isinstance(vv, dict):
                        v_entry = _extract_family_entry_fields(
                            vv, f"[strategy_families].{key}.variants.{vkey}"
                        )
                    else:
                        raise ConfigError(
                            f"[strategy_families].{key}.variants.{vkey} 必须为字符串或表对象"
                        )
                    per_var_defaults = dict(fam_defaults)
                    if fam_verdict and not v_entry.get("is_extension"):
                        per_var_defaults["verdict_status"] = fam_verdict
                    out[vkey] = {**per_var_defaults, **out.get(vkey, {}), **v_entry}
        else:
            raise ConfigError(f"[strategy_families].{key} 必须为字符串或表对象")
    return out


def load_settings(root: str | Path | None = None, *, allow_ephemeral: bool = False) -> Settings:
    """加载私人工作区的 config.toml 与 .env（进程环境变量优先）。

    当未显式传入 `root` 且未配置 `QUANT_PRIVATE_DIR`，且开启 `allow_ephemeral=True` 或环境变量
    `QUANT_EPHEMERAL_WORKSPACE=1` 时，若默认工作区不存在则自动创建源码仓外的临时工作区，
    方便在无本机私人目录的云端沙盒或 CI 环境中独立运行与开发。
    """
    use_ephemeral = (
        root is None
        and not os.environ.get(ENV_VAR, "").strip()
        and (allow_ephemeral or _is_truthy_env(EPHEMERAL_ENV_VAR))
        and not DEFAULT_ROOT.expanduser().exists()
    )
    resolved_root = _ensure_ephemeral_workspace() if use_ephemeral else resolve_root(root)
    config_path = resolved_root / "config.toml"
    if not config_path.is_file():
        raise ConfigError(f"缺少 config.toml: {config_path}")

    try:
        raw_toml = config_path.read_text(encoding="utf-8-sig")
        config = tomllib.loads(raw_toml)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"解析 config.toml 失败 ({config_path}): {exc}") from exc

    parse_account_defaults(config)
    parse_workspace_paths(config, resolved_root)
    parse_report_display_config(config)
    credentials = {**parse_env_file(resolved_root / ".env"), **os.environ}
    return Settings(
        root=resolved_root,
        config=config,
        _credentials=credentials,
        code_root=_resolve_override_dir(CODE_DIR_ENV_VAR),
        data_root=_resolve_override_dir(DATA_DIR_ENV_VAR),
        state_root=_resolve_override_dir(STATE_DIR_ENV_VAR),
    )
