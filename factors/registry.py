"""独立因子发现、元信息校验、依赖拓扑排序与预热窗口计算（参照 TSP registry.py 重写）。"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable

from core.config import SOURCE_ROOT, Settings
from core.models import FactorValue
from data.fields import DATASETS

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_VERSION_RE = re.compile(r"^\d+(?:\.\d+)*$")
_REQUIRED_META_KEYS = frozenset(
    {
        "id",
        "name",
        "version",
        "visibility",
        "required_datasets",
        "required_fields",
        "warmup_days",
        "depends_on",
        "unit",
        "description",
    }
)


class FactorRegistryError(Exception):
    """因子注册、目录发现或依赖图校验失败。"""


def _parse_version(raw: str | int) -> tuple[int, ...]:
    """将整型或点分数字版本号解析为可比较元组，至少补足 3 位。"""
    if isinstance(raw, bool):
        raise FactorRegistryError(f"因子版本号不能为布尔值: {raw!r}")
    if isinstance(raw, int):
        if raw <= 0:
            raise FactorRegistryError(f"整型因子版本号必须 > 0: {raw!r}")
        return (raw, 0, 0)
    if isinstance(raw, str):
        text = raw.strip()
        if not text or not _VERSION_RE.match(text):
            raise FactorRegistryError(f"因子版本号格式无效: {raw!r}")
        parts = [int(seg) for seg in text.split(".")]
        while len(parts) < 3:
            parts.append(0)
        return tuple(parts)
    raise FactorRegistryError(f"因子版本号类型无效: {raw!r}")


def _normalize_version_str(raw: str | int) -> str:
    _parse_version(raw)
    if isinstance(raw, int):
        return f"{raw}.0.0"
    return raw.strip()


def _normalize_str_tuple(raw: Any, field_name: str, *, allow_empty_item: bool = False) -> tuple[str, ...]:
    if not isinstance(raw, (tuple, list)):
        raise FactorRegistryError(f"META.{field_name} 必须为列表或元组")
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str) or (not allow_empty_item and not item.strip()):
            raise FactorRegistryError(f"META.{field_name} 含无效字符串项: {item!r}")
        items.append(item.strip())
    return tuple(dict.fromkeys(items))


@dataclass(frozen=True)
class FactorSpec:
    """已校验的因子元信息与纯计算函数句柄。"""

    id: str
    name: str
    version: str
    visibility: str
    required_datasets: tuple[str, ...]
    required_fields: tuple[str, ...]
    warmup_days: int
    depends_on: tuple[str, ...]
    unit: str
    description: str
    compute: Callable[..., dict[str, FactorValue]]
    source_path: Path | None = None


def validate_meta(
    meta: Any,
    compute: Any,
    *,
    expected_visibility: str | None = None,
    source_path: Path | None = None,
) -> FactorSpec:
    """校验因子 META 字典与 compute 可调用对象并构建 FactorSpec。"""
    if not isinstance(meta, dict):
        raise FactorRegistryError("因子 META 必须为字典")
    missing_keys = sorted(_REQUIRED_META_KEYS - set(meta.keys()))
    if missing_keys:
        raise FactorRegistryError(f"因子 META 缺少必需字段: {', '.join(missing_keys)}")

    fid = meta["id"]
    if not isinstance(fid, str) or not _ID_RE.match(fid):
        raise FactorRegistryError(f"因子 id 格式无效（须匹配 ^[a-z][a-z0-9_]*$）: {fid!r}")

    for key in ("name", "unit", "description"):
        val = meta[key]
        if not isinstance(val, str) or not val.strip():
            raise FactorRegistryError(f"META.{key} 必须为非空字符串")

    visibility = meta["visibility"]
    if visibility not in ("public", "private"):
        raise FactorRegistryError(f"META.visibility 必须为 'public' 或 'private': {visibility!r}")
    if expected_visibility is not None and visibility != expected_visibility:
        raise FactorRegistryError(
            f"因子 {fid} 声明 visibility={visibility!r}，与所在目录期望 {expected_visibility!r} 不符"
        )

    version_str = _normalize_version_str(meta["version"])

    warmup = meta["warmup_days"]
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 1:
        raise FactorRegistryError(f"META.warmup_days 必须为 >= 1 的整数: {warmup!r}")

    datasets = _normalize_str_tuple(meta["required_datasets"], "required_datasets")
    for ds in datasets:
        if ds not in DATASETS:
            raise FactorRegistryError(f"因子 {fid} 引用了未知数据集: {ds!r}")

    fields = _normalize_str_tuple(meta["required_fields"], "required_fields")
    if not datasets and fields:
        raise FactorRegistryError(f"因子 {fid} 未声明 required_datasets，不能声明 required_fields")
    allowed_fields = {f for ds in datasets for f in DATASETS[ds]["fields"]}
    invalid_fields = [f for f in fields if f not in allowed_fields]
    if invalid_fields:
        raise FactorRegistryError(
            f"因子 {fid} 声明了不属于所选数据集的字段: {', '.join(invalid_fields)}"
        )

    deps = _normalize_str_tuple(meta["depends_on"], "depends_on")
    if fid in deps:
        raise FactorRegistryError(f"检测到因子自循环依赖: {fid}")

    if not callable(compute):
        raise FactorRegistryError(f"因子 {fid} 的 compute 必须为可调用对象")

    return FactorSpec(
        id=fid,
        name=meta["name"].strip(),
        version=version_str,
        visibility=visibility,
        required_datasets=datasets,
        required_fields=fields,
        warmup_days=warmup,
        depends_on=deps,
        unit=meta["unit"].strip(),
        description=meta["description"].strip(),
        compute=compute,
        source_path=source_path,
    )


class FactorRegistry:
    """因子注册表，支持版本校验、拓扑计算顺序、最小预热窗口与数据清单推导。"""

    def __init__(self) -> None:
        self._specs: dict[str, FactorSpec] = {}

    def register(self, spec: FactorSpec) -> None:
        """注册因子；同 id 版本未升高或形成循环依赖时拒绝。"""
        existing = self._specs.get(spec.id)
        if existing is not None:
            if _parse_version(spec.version) <= _parse_version(existing.version):
                raise FactorRegistryError(
                    f"因子 {spec.id} 已注册版本 {existing.version}，新版本 {spec.version} 未提升"
                )
        self._check_no_cycle_on_register(spec)
        self._specs[spec.id] = spec

    def _check_no_cycle_on_register(self, spec: FactorSpec) -> None:
        stack = list(spec.depends_on)
        seen: set[str] = set()
        while stack:
            dep_id = stack.pop()
            if dep_id == spec.id:
                raise FactorRegistryError(f"检测到因子循环依赖: {spec.id}")
            if dep_id in seen:
                continue
            seen.add(dep_id)
            dep_spec = self._specs.get(dep_id)
            if dep_spec is not None:
                stack.extend(dep_spec.depends_on)

    def get(self, factor_id: str) -> FactorSpec | None:
        """按 id 查找因子，不存在返回 None。"""
        return self._specs.get(factor_id)

    def require(self, factor_id: str) -> FactorSpec:
        """按 id 获取因子，不存在抛出 FactorRegistryError。"""
        spec = self._specs.get(factor_id)
        if spec is None:
            raise FactorRegistryError(f"未知因子: {factor_id!r}")
        return spec

    def list_factors(self, *, visibility: str | None = None) -> list[FactorSpec]:
        """按 id 升序返回已注册因子列表。"""
        if visibility is not None and visibility not in ("public", "private"):
            raise ValueError(f"无效 visibility 过滤值: {visibility!r}")
        specs = [
            spec
            for spec in self._specs.values()
            if visibility is None or spec.visibility == visibility
        ]
        return sorted(specs, key=lambda item: item.id)

    def calculation_order(self, factor_ids: Iterable[str]) -> list[str]:
        """DFS 拓扑排序，拦截未知因子（含前置依赖）与循环依赖。"""
        ordered: list[str] = []
        visited: set[str] = set()
        visiting: list[str] = []
        visiting_set: set[str] = set()

        def visit(fid: str) -> None:
            if fid in visiting_set:
                cycle_start = visiting.index(fid)
                cycle_path = " -> ".join(visiting[cycle_start:] + [fid])
                raise FactorRegistryError(f"检测到因子循环依赖: {cycle_path}")
            if fid in visited:
                return
            spec = self._specs.get(fid)
            if spec is None:
                raise FactorRegistryError(f"未知因子或缺失前置依赖: {fid!r}")
            visiting.append(fid)
            visiting_set.add(fid)
            for dep in sorted(spec.depends_on):
                visit(dep)
            visiting.pop()
            visiting_set.remove(fid)
            visited.add(fid)
            ordered.append(fid)

        for fid in sorted(set(str(item) for item in factor_ids)):
            visit(fid)
        return ordered

    def warmup_days(self, factor_ids: Iterable[str]) -> int:
        """沿依赖链累加最小预热交易日数，并列依赖取最大值。"""
        ids = [str(item) for item in factor_ids]
        if not ids:
            return 0
        order = self.calculation_order(ids)
        warmups: dict[str, int] = {}
        for fid in order:
            spec = self._specs[fid]
            if not spec.depends_on:
                warmups[fid] = spec.warmup_days
            else:
                warmups[fid] = spec.warmup_days - 1 + max(warmups[dep] for dep in spec.depends_on)
        return max(warmups.values(), default=0)

    def required_data(self, factor_ids: Iterable[str]) -> dict[str, tuple[str, ...]]:
        """汇总依赖图所需的 `{数据集: 排序去重标准字段}`。"""
        order = self.calculation_order(factor_ids)
        collected: dict[str, set[str]] = {}
        for fid in order:
            spec = self._specs[fid]
            for ds in spec.required_datasets:
                bucket = collected.setdefault(ds, set())
                ds_fields = DATASETS[ds]["fields"]
                for fld in spec.required_fields:
                    if fld in ds_fields:
                        bucket.add(fld)
        return {ds: tuple(sorted(fields)) for ds, fields in collected.items()}


def _load_factor_module(path: Path, visibility: str, index: int) -> tuple[Any, Any]:
    mod_name = f"_quant_factor_{visibility}_{index}_{path.stem}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, path)
    if mod_spec is None or mod_spec.loader is None:
        raise FactorRegistryError(f"无法构建因子模块加载器: {path}")
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_name] = module
    try:
        mod_spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        raise FactorRegistryError(f"加载因子文件失败 ({path}): {exc}") from exc
    if not hasattr(module, "META"):
        raise FactorRegistryError(f"因子文件缺少 META 定义: {path}")
    if not hasattr(module, "compute"):
        raise FactorRegistryError(f"因子文件缺少 compute 函数: {path}")
    return module.META, module.compute


def discover_factors(
    settings: Settings | None = None,
    *,
    public_dir: Path | None = None,
    private_dir: Path | None = None,
) -> FactorRegistry:
    """扫描公开与私人因子目录并注册校验；最后验证全局依赖拓扑完整无环。"""
    pub_dir = public_dir if public_dir is not None else (SOURCE_ROOT / "factors" / "public")
    priv_dir = (
        private_dir
        if private_dir is not None
        else (settings.path("factors") if settings is not None else None)
    )

    registry = FactorRegistry()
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
                raise FactorRegistryError(f"指定因子目录不存在: {directory}")
            continue
        if not directory.is_dir():
            raise FactorRegistryError(f"因子路径不是目录: {directory}")

        for file_path in sorted(directory.glob("*.py"), key=lambda p: p.name):
            if file_path.name.startswith("_"):
                continue
            mod_idx += 1
            meta, compute = _load_factor_module(file_path, visibility, mod_idx)
            spec = validate_meta(
                meta,
                compute,
                expected_visibility=visibility,
                source_path=file_path,
            )
            registry.register(spec)

    all_ids = [spec.id for spec in registry.list_factors()]
    if all_ids:
        registry.calculation_order(all_ids)
    return registry
