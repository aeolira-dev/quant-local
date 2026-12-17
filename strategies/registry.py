"""可解释策略发现、元信息校验与版本注册表（纯标准库）。"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
from pathlib import Path
import re
import sys
from typing import Any, Callable

from core.config import SOURCE_ROOT, Settings
from core.models import REBALANCE_MODES, normalize_param_labels, normalize_strategy_category
from data.fields import DATASETS

DRAFT_WINDOWS = ("post_close", "none")
CONFIRM_WINDOWS = ("pre_open_auction", "post_auction_0926", "pre_close_1450", "none")

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_VERSION_RE = re.compile(r"^\d+(?:\.\d+)*$")
_REQUIRED_META_KEYS = frozenset(
    {
        "id",
        "name",
        "version",
        "visibility",
        "schedule",
        "factors",
        "datasets",
        "uses_ai_evidence",
        "params",
        "description",
    }
)


class StrategyRegistryError(Exception):
    """策略发现、元信息校验或注册失败。"""


def _parse_version(raw: str | int) -> tuple[int, ...]:
    if isinstance(raw, bool):
        raise StrategyRegistryError(f"策略版本号不能为布尔值: {raw!r}")
    if isinstance(raw, int):
        if raw <= 0:
            raise StrategyRegistryError(f"整型策略版本号必须 > 0: {raw!r}")
        return (raw, 0, 0)
    if isinstance(raw, str):
        text = raw.strip()
        if not text or not _VERSION_RE.match(text):
            raise StrategyRegistryError(f"策略版本号格式无效: {raw!r}")
        parts = [int(seg) for seg in text.split(".")]
        while len(parts) < 3:
            parts.append(0)
        return tuple(parts)
    raise StrategyRegistryError(f"策略版本号类型无效: {raw!r}")


def _normalize_version_str(raw: str | int) -> str:
    _parse_version(raw)
    return f"{raw}.0.0" if isinstance(raw, int) else raw.strip()


def _normalize_str_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(raw, (tuple, list)):
        raise StrategyRegistryError(f"META.{field_name} 必须为列表或元组")
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise StrategyRegistryError(f"META.{field_name} 含无效字符串项: {item!r}")
        items.append(item.strip())
    return tuple(dict.fromkeys(items))


@dataclass(frozen=True)
class StrategySpec:
    """已校验的策略元信息、哈希快照与钩子句柄。"""

    id: str
    name: str
    version: str
    visibility: str
    draft_window: str
    confirm_window: str
    factors: tuple[str, ...]
    datasets: tuple[str, ...]
    dataset_fields: dict[str, tuple[str, ...]]
    uses_ai_evidence: bool
    params: dict[str, Any]
    description: str
    screen_post_close: Callable[..., Any] | None
    confirm_before_trade: Callable[..., Any] | None
    check_exit: Callable[..., Any] | None
    source_path: Path | None = None
    source_sha256: str | None = None
    rebalance_mode: str | None = None
    param_labels: dict[str, tuple[str, str]] = field(default_factory=dict)
    category: str | None = None
    family_id: str | None = None
    family_name: str | None = None
    family_desc: str | None = None
    variant_label: str | None = None
    is_extension: bool = False
    variant_order: int | None = None
    pros: tuple[str, ...] = ()
    cons: tuple[str, ...] = ()
    regime_fit: tuple[str, ...] = ()
    research_note: tuple[str, ...] = ()
    pool_scope: tuple[str, ...] = ()
    capacity_tier: tuple[str, ...] = ()
    timing_risk_rule: tuple[str, ...] = ()
    banned_scope: tuple[str, ...] = ()
    verdict_status: str | None = None
    slot_kind: str | None = None
    exit_datasets: tuple[str, ...] = ()


def _normalize_optional_note_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        cleaned = raw.strip()
        return (cleaned,) if cleaned else ()
    if isinstance(raw, (list, tuple)):
        items: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise StrategyRegistryError(f"META.{field_name} 元素必须为字符串，收到: {item!r}")
            cleaned = item.strip()
            if cleaned:
                items.append(cleaned)
        return tuple(dict.fromkeys(items))
    raise StrategyRegistryError(f"META.{field_name} 必须为字符串、字符串列表或 None，收到: {raw!r}")


def _normalize_optional_single_line(
    raw: Any,
    field_name: str,
    *,
    max_len: int = 128,
    forbid_slashes: bool = False,
    allow_empty_as_none: bool = False,
) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise StrategyRegistryError(f"META.{field_name} 必须为字符串或 None，收到: {raw!r}")
    cleaned = raw.strip()
    if not cleaned:
        if allow_empty_as_none:
            return None
        raise StrategyRegistryError(f"META.{field_name} 不能为空字符串")
    if len(cleaned) > max_len:
        raise StrategyRegistryError(f"META.{field_name} 长度不能超过 {max_len} 个字符")
    if any(ch in cleaned for ch in ("\r", "\n", "\t")) or any(ord(ch) < 32 for ch in cleaned):
        raise StrategyRegistryError(f"META.{field_name} 不能包含控制字符")
    if forbid_slashes and any(ch in cleaned for ch in ("/", "\\")):
        raise StrategyRegistryError(f"META.{field_name} 不能包含路径分隔符")
    return cleaned


def validate_strategy(
    meta: Any,
    *,
    screen_post_close: Any = None,
    confirm_before_trade: Any = None,
    check_exit: Any = None,
    expected_visibility: str | None = None,
    source_path: Path | None = None,
    source_sha256: str | None = None,
) -> StrategySpec:
    """校验策略 META 与阶段钩子并构建 StrategySpec。"""
    if not isinstance(meta, dict):
        raise StrategyRegistryError("策略 META 必须为字典")
    missing = sorted(_REQUIRED_META_KEYS - set(meta.keys()))
    if missing:
        raise StrategyRegistryError(f"策略 META 缺少必需字段: {', '.join(missing)}")

    sid = meta["id"]
    if not isinstance(sid, str) or not _ID_RE.match(sid):
        raise StrategyRegistryError(f"策略 id 格式无效（须匹配 ^[a-z][a-z0-9_]*$）: {sid!r}")

    for key in ("name", "description"):
        val = meta[key]
        if not isinstance(val, str) or not val.strip():
            raise StrategyRegistryError(f"META.{key} 必须为非空字符串")

    visibility = meta["visibility"]
    if visibility not in ("public", "private"):
        raise StrategyRegistryError(f"META.visibility 必须为 'public' 或 'private': {visibility!r}")
    if expected_visibility is not None and visibility != expected_visibility:
        raise StrategyRegistryError(
            f"策略 {sid} 声明 visibility={visibility!r}，与所在目录期望 {expected_visibility!r} 不符"
        )

    version_str = _normalize_version_str(meta["version"])

    schedule = meta["schedule"]
    if not isinstance(schedule, dict):
        raise StrategyRegistryError("META.schedule 必须为字典")
    draft_window = schedule.get("draft")
    confirm_window = schedule.get("confirm")
    if draft_window not in DRAFT_WINDOWS:
        raise StrategyRegistryError(f"META.schedule.draft 非法: {draft_window!r}")
    if confirm_window not in CONFIRM_WINDOWS:
        raise StrategyRegistryError(f"META.schedule.confirm 非法: {confirm_window!r}")

    for hook_name, hook in (
        ("screen_post_close", screen_post_close),
        ("confirm_before_trade", confirm_before_trade),
        ("check_exit", check_exit),
    ):
        if hook is not None and not callable(hook):
            raise StrategyRegistryError(f"策略 {sid} 的 {hook_name} 必须为可调用对象")

    if draft_window != "none" and not callable(screen_post_close):
        raise StrategyRegistryError(f"策略 {sid} 声明 draft={draft_window!r}，但缺少 screen_post_close")
    if confirm_window != "none" and not callable(confirm_before_trade):
        raise StrategyRegistryError(f"策略 {sid} 声明 confirm={confirm_window!r}，但缺少 confirm_before_trade")
    if not any(callable(h) for h in (screen_post_close, confirm_before_trade, check_exit)):
        raise StrategyRegistryError(f"策略 {sid} 至少需要提供一个执行钩子")

    factors = _normalize_str_tuple(meta["factors"], "factors")
    datasets = _normalize_str_tuple(meta["datasets"], "datasets")
    for ds in datasets:
        if ds not in DATASETS:
            raise StrategyRegistryError(f"策略 {sid} 引用了未知数据集: {ds!r}")

    raw_exit_datasets = meta.get("exit_datasets")
    exit_datasets: tuple[str, ...] = ()
    if raw_exit_datasets is not None:
        exit_datasets = _normalize_str_tuple(raw_exit_datasets, "exit_datasets")
        for ds in exit_datasets:
            if ds not in DATASETS:
                raise StrategyRegistryError(f"策略 {sid} 的 META.exit_datasets 引用了未知数据集: {ds!r}")

    raw_dfields = meta.get("dataset_fields")
    dataset_fields: dict[str, tuple[str, ...]] = {}
    if raw_dfields is not None:
        if not isinstance(raw_dfields, dict):
            raise StrategyRegistryError("META.dataset_fields 必须为字典")
        for ds, raw_fields in raw_dfields.items():
            if ds not in datasets and ds not in exit_datasets:
                raise StrategyRegistryError(f"META.dataset_fields 引用了未在 datasets 中声明的数据集: {ds!r}")
            fields = _normalize_str_tuple(raw_fields, f"dataset_fields.{ds}")
            allowed = DATASETS[ds]["fields"]
            unknown_fields = [f for f in fields if f not in allowed]
            if unknown_fields:
                raise StrategyRegistryError(
                    f"META.dataset_fields.{ds} 包含未知字段: {', '.join(unknown_fields)}"
                )
            dataset_fields[ds] = fields

    uses_ai = meta["uses_ai_evidence"]
    if type(uses_ai) is not bool:
        raise StrategyRegistryError(f"META.uses_ai_evidence 必须为布尔值: {uses_ai!r}")

    params = meta["params"]
    if not isinstance(params, dict):
        raise StrategyRegistryError("META.params 必须为字典")

    raw_rebal = meta.get("rebalance_mode")
    rebalance_mode: str | None = None
    if raw_rebal is not None:
        if not isinstance(raw_rebal, str) or raw_rebal.strip() not in REBALANCE_MODES:
            raise StrategyRegistryError(
                f"META.rebalance_mode 必须为 {REBALANCE_MODES} 之一，收到: {raw_rebal!r}"
            )
        rebalance_mode = raw_rebal.strip()

    try:
        param_labels = normalize_param_labels(meta.get("param_labels"))
    except ValueError as exc:
        raise StrategyRegistryError(f"策略 {sid} 的 META.param_labels 无效: {exc}") from exc

    try:
        category = normalize_strategy_category(meta.get("category"))
    except ValueError as exc:
        raise StrategyRegistryError(f"策略 {sid} 的 META.category 无效: {exc}") from exc

    family_id = _normalize_optional_single_line(
        meta.get("family_id"), "family_id", max_len=64, forbid_slashes=True
    )
    family_name = _normalize_optional_single_line(meta.get("family_name"), "family_name", max_len=128)
    family_desc = _normalize_optional_single_line(
        meta.get("family_desc"), "family_desc", max_len=240, allow_empty_as_none=True
    )
    variant_label = _normalize_optional_single_line(meta.get("variant_label"), "variant_label", max_len=128)

    raw_is_ext = meta.get("is_extension")
    if raw_is_ext is None:
        is_extension = False
    elif type(raw_is_ext) is bool:
        is_extension = raw_is_ext
    else:
        raise StrategyRegistryError(f"META.is_extension 必须为布尔值: {raw_is_ext!r}")

    raw_vorder = meta.get("variant_order")
    if raw_vorder is None:
        variant_order: int | None = None
    elif not isinstance(raw_vorder, bool) and isinstance(raw_vorder, int):
        variant_order = raw_vorder
    else:
        raise StrategyRegistryError(f"META.variant_order 必须为整数: {raw_vorder!r}")

    pros = _normalize_optional_note_tuple(meta.get("pros"), "pros")
    cons = _normalize_optional_note_tuple(meta.get("cons"), "cons")
    regime_fit = _normalize_optional_note_tuple(meta.get("regime_fit"), "regime_fit")
    research_note = _normalize_optional_note_tuple(meta.get("research_note"), "research_note")
    pool_scope = _normalize_optional_note_tuple(meta.get("pool_scope"), "pool_scope")
    capacity_tier = _normalize_optional_note_tuple(meta.get("capacity_tier"), "capacity_tier")
    timing_risk_rule = _normalize_optional_note_tuple(meta.get("timing_risk_rule"), "timing_risk_rule")
    banned_scope = _normalize_optional_note_tuple(meta.get("banned_scope"), "banned_scope")
    verdict_status = _normalize_optional_single_line(
        meta.get("verdict_status"), "verdict_status", max_len=64, allow_empty_as_none=True
    )
    raw_slot_kind = meta.get("slot_kind")
    slot_kind: str | None = None
    if raw_slot_kind is not None:
        from core.config import VALID_CATEGORY_SLOT_KINDS

        if not isinstance(raw_slot_kind, str) or raw_slot_kind.strip().lower() not in VALID_CATEGORY_SLOT_KINDS:
            raise StrategyRegistryError(
                f"META.slot_kind 必须为 {sorted(VALID_CATEGORY_SLOT_KINDS)} 之一，收到: {raw_slot_kind!r}"
            )
        slot_kind = raw_slot_kind.strip().lower()

    return StrategySpec(
        id=sid,
        name=meta["name"].strip(),
        version=version_str,
        visibility=visibility,
        draft_window=draft_window,
        confirm_window=confirm_window,
        factors=factors,
        datasets=datasets,
        dataset_fields=dataset_fields,
        uses_ai_evidence=uses_ai,
        params=dict(params),
        description=meta["description"].strip(),
        screen_post_close=screen_post_close,
        confirm_before_trade=confirm_before_trade,
        check_exit=check_exit,
        source_path=source_path,
        source_sha256=source_sha256,
        rebalance_mode=rebalance_mode,
        param_labels=param_labels,
        category=category,
        family_id=family_id,
        family_name=family_name,
        family_desc=family_desc,
        variant_label=variant_label,
        is_extension=is_extension,
        variant_order=variant_order,
        pros=pros,
        cons=cons,
        regime_fit=regime_fit,
        research_note=research_note,
        pool_scope=pool_scope,
        capacity_tier=capacity_tier,
        timing_risk_rule=timing_risk_rule,
        banned_scope=banned_scope,
        verdict_status=verdict_status,
        slot_kind=slot_kind,
        exit_datasets=exit_datasets,
    )


class StrategyRegistry:
    """策略注册表，确保同 id 版本严格递增。"""

    def __init__(self) -> None:
        self._specs: dict[str, StrategySpec] = {}

    def register(self, spec: StrategySpec) -> None:
        """注册策略；同 id 版本未升高时拒绝。"""
        existing = self._specs.get(spec.id)
        if existing is not None:
            if _parse_version(spec.version) <= _parse_version(existing.version):
                raise StrategyRegistryError(
                    f"策略 {spec.id} 已注册版本 {existing.version}，新版本 {spec.version} 未提升"
                )
        self._specs[spec.id] = spec

    def get(self, strategy_id: str) -> StrategySpec | None:
        """按 id 查找策略，不存在返回 None。"""
        return self._specs.get(strategy_id)

    def require(self, strategy_id: str) -> StrategySpec:
        """按 id 获取策略，不存在抛出 StrategyRegistryError。"""
        spec = self._specs.get(strategy_id)
        if spec is None:
            raise StrategyRegistryError(f"未知策略: {strategy_id!r}")
        return spec

    def list_strategies(self, *, visibility: str | None = None) -> list[StrategySpec]:
        """按 id 升序返回策略列表。"""
        if visibility is not None and visibility not in ("public", "private"):
            raise ValueError(f"无效 visibility 过滤值: {visibility!r}")
        specs = [
            spec
            for spec in self._specs.values()
            if visibility is None or spec.visibility == visibility
        ]
        return sorted(specs, key=lambda item: item.id)


def _load_strategy_module(path: Path, visibility: str, index: int) -> Any:
    mod_name = f"_quant_strategy_{visibility}_{index}_{path.stem}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, path)
    if mod_spec is None or mod_spec.loader is None:
        raise StrategyRegistryError(f"无法构建策略模块加载器: {path}")
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_name] = module
    try:
        mod_spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        raise StrategyRegistryError(f"加载策略文件失败 ({path}): {exc}") from exc
    if not hasattr(module, "META"):
        raise StrategyRegistryError(f"策略文件缺少 META 定义: {path}")
    return module


def discover_strategies(
    settings: Settings | None = None,
    *,
    public_dir: Path | None = None,
    private_dir: Path | None = None,
) -> StrategyRegistry:
    """扫描公开与私人策略目录、计算源码 SHA-256 并注册校验。"""
    pub_dir = public_dir if public_dir is not None else (SOURCE_ROOT / "strategies" / "public")
    priv_dir = (
        private_dir
        if private_dir is not None
        else (settings.path("strategies") if settings is not None else None)
    )

    registry = StrategyRegistry()
    scan_targets: list[tuple[Path | None, str, bool]] = [
        (pub_dir, "public", public_dir is not None),
        (priv_dir, "private", False),
    ]

    mod_idx = 0
    for directory, visibility, required in scan_targets:
        if directory is None:
            continue
        if not directory.exists():
            if required:
                raise StrategyRegistryError(f"指定策略目录不存在: {directory}")
            continue
        if not directory.is_dir():
            raise StrategyRegistryError(f"策略路径不是目录: {directory}")

        for file_path in sorted(directory.glob("*.py"), key=lambda p: p.name):
            if file_path.name.startswith("_"):
                continue
            mod_idx += 1
            sha256_hex = hashlib.sha256(file_path.read_bytes()).hexdigest()
            module = _load_strategy_module(file_path, visibility, mod_idx)
            spec = validate_strategy(
                module.META,
                screen_post_close=getattr(module, "screen_post_close", None),
                confirm_before_trade=getattr(module, "confirm_before_trade", None),
                check_exit=getattr(module, "check_exit", None),
                expected_visibility=visibility,
                source_path=file_path,
                source_sha256=sha256_hex,
            )
            registry.register(spec)

    return registry
