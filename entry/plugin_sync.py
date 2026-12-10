"""生产插件运行态单向上游同步与隔离审计（纯标准库，零路径/仓库硬编码）。

遵循严格开发/生产隔离原则：
- 上游 Git 仓库为唯一发布真相源；
- 本地生产运行目录（runtime_dir）严禁直接提交开发改动，只允许单向从上游拉取（fast-forward 或锁定 Tag）；
- 依赖安装强制使用 `uv sync --frozen`，杜绝生产目录改脏 `uv.lock`；
- 插件清单（plugin.json）、技能（skills/）与 MCP 配置（mcp_config.json）全部从仓库内单一模板目录
  `.agents/plugins/<name>/` 渲染并原子同步至宿主插件目录，路径完全由参数/环境变量/运行时环境动态解析。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Sequence

from core.config import SOURCE_ROOT

PLUGIN_HOST_HOME_ENV = "QUANT_PLUGIN_HOST_HOME"
RUNTIME_DIR_ENV = "QUANT_LOCAL_RUNTIME_DIR"
PLUGIN_DIR_ENV = "QUANT_LOCAL_PLUGIN_DIR"
REPO_URL_ENV = "QUANT_LOCAL_REPO_URL"
UV_EXE_ENV = "QUANT_UV_EXE"

_MCP_REPO_PLACEHOLDER = "<path-to-quant-local-repo>"
_RUST_LIB_NAMES = ("quant_backtest_core.dll", "libquant_backtest_core.so", "libquant_backtest_core.dylib")
_SHADOW_ROOT_ARTIFACTS = ("plugin.json", "mcp_config.json", "skills")


class PluginSyncError(RuntimeError):
    """生产插件同步或隔离校验失败。"""


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _run_cmd(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout: int = 300,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            list(args),
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PluginSyncError(f"执行命令失败 ({' '.join(args)}): {exc}") from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise PluginSyncError(f"命令返回非零退出码 {proc.returncode} ({' '.join(args)}): {detail}")
    return proc


def _git(repo_dir: Path, *git_args: str, check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return _run_cmd(["git", "-C", str(repo_dir), *git_args], check=check, timeout=timeout)


def discover_plugin_template(repo_dir: Path) -> tuple[Path, dict[str, Any]]:
    """从仓库 `.agents/plugins/*/plugin.json` 动态发现唯一插件模板目录与清单。"""
    plugins_root = repo_dir / ".agents" / "plugins"
    if not plugins_root.is_dir():
        raise PluginSyncError(f"仓库缺少插件模板目录: {plugins_root}")
    manifests = sorted(plugins_root.glob("*/plugin.json"))
    if not manifests:
        raise PluginSyncError(f"插件模板目录中未找到 plugin.json: {plugins_root}")
    if len(manifests) > 1:
        names = ", ".join(p.parent.name for p in manifests)
        raise PluginSyncError(f"检测到多个插件模板目录（{names}），无法唯一解析")
    manifest_path = manifests[0]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PluginSyncError(f"读取插件清单失败 ({manifest_path}): {exc}") from exc
    name = str(manifest.get("name") or "").strip()
    if not name:
        raise PluginSyncError(f"插件清单缺少有效 name 字段: {manifest_path}")
    return manifest_path.parent, manifest


def resolve_host_home() -> Path:
    """解析宿主配置根目录（环境变量 QUANT_PLUGIN_HOST_HOME 优先，否则回退 ~/.gemini）。"""
    env_home = os.environ.get(PLUGIN_HOST_HOME_ENV, "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".gemini").resolve()


def resolve_uv_executable(explicit: str | None = None) -> str:
    """动态解析 uv 可执行文件路径（显式参数 > 环境变量 > PATH > 'uv'）。"""
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    env_uv = os.environ.get(UV_EXE_ENV, "").strip()
    if env_uv:
        return env_uv
    found = shutil.which("uv")
    return str(Path(found).resolve()) if found else "uv"


def resolve_plugin_paths(
    *,
    runtime_dir: str | Path | None = None,
    plugin_dir: str | Path | None = None,
    template_repo: Path | None = None,
) -> dict[str, Any]:
    """按 显式参数 > 环境变量 > 宿主标准布局 动态解析运行目录与宿主插件目录。"""
    source_repo = (template_repo or SOURCE_ROOT).resolve()
    template_dir, manifest = discover_plugin_template(source_repo)
    plugin_name = str(manifest["name"]).strip()
    host_home = resolve_host_home()

    if runtime_dir is not None and str(runtime_dir).strip():
        resolved_runtime = Path(runtime_dir).expanduser().resolve()
    elif os.environ.get(RUNTIME_DIR_ENV, "").strip():
        resolved_runtime = Path(os.environ[RUNTIME_DIR_ENV].strip()).expanduser().resolve()
    else:
        resolved_runtime = (host_home / "local-plugins" / plugin_name).resolve()

    if plugin_dir is not None and str(plugin_dir).strip():
        resolved_plugin = Path(plugin_dir).expanduser().resolve()
    elif os.environ.get(PLUGIN_DIR_ENV, "").strip():
        resolved_plugin = Path(os.environ[PLUGIN_DIR_ENV].strip()).expanduser().resolve()
    else:
        resolved_plugin = (host_home / "config" / "plugins" / plugin_name).resolve()

    return {
        "plugin_name": plugin_name,
        "host_home": host_home,
        "runtime_dir": resolved_runtime,
        "plugin_dir": resolved_plugin,
        "source_template_dir": template_dir,
        "source_manifest": manifest,
    }


def _resolve_repo_url(
    explicit_url: str | None,
    *,
    runtime_dir: Path,
    source_repo: Path,
    manifest: dict[str, Any],
    remote: str,
) -> str | None:
    if explicit_url and str(explicit_url).strip():
        return str(explicit_url).strip()
    env_url = os.environ.get(REPO_URL_ENV, "").strip()
    if env_url:
        return env_url
    raw_repo = manifest.get("repository")
    if isinstance(raw_repo, str) and raw_repo.strip():
        return raw_repo.strip()
    if isinstance(raw_repo, dict) and str(raw_repo.get("url") or "").strip():
        return str(raw_repo["url"]).strip()
    for candidate in (runtime_dir, source_repo):
        if (candidate / ".git").exists():
            proc = _git(candidate, "remote", "get-url", remote, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
    return None


def _detect_default_remote_branch(runtime_dir: Path, remote: str) -> str:
    proc = _git(runtime_dir, "symbolic-ref", "--short", f"refs/remotes/{remote}/HEAD", check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        val = proc.stdout.strip()
        if val.startswith(f"{remote}/"):
            return val.split("/", 1)[1]
    for fallback in ("main", "master"):
        chk = _git(runtime_dir, "rev-parse", "--verify", f"refs/remotes/{remote}/{fallback}", check=False)
        if chk.returncode == 0:
            return fallback
    raise PluginSyncError(f"无法在远端 {remote!r} 上识别默认主分支（请显式传入 --ref）")


def _resolve_target_ref(runtime_dir: Path, remote: str, ref: str | None) -> dict[str, Any]:
    """解析同步目标：支持默认上游分支、显式分支名、远端分支或语义化 Tag/提交。"""
    if ref is None or not str(ref).strip():
        branch = _detect_default_remote_branch(runtime_dir, remote)
        remote_ref = f"{remote}/{branch}"
        sha = _git(runtime_dir, "rev-parse", "--verify", f"refs/remotes/{remote}/{branch}^{{commit}}").stdout.strip()
        return {"mode": "branch", "branch": branch, "remote_ref": remote_ref, "target_sha": sha}

    cleaned = str(ref).strip()
    if cleaned.startswith(f"{remote}/"):
        branch = cleaned.split("/", 1)[1]
        chk = _git(runtime_dir, "rev-parse", "--verify", f"refs/remotes/{remote}/{branch}^{{commit}}", check=False)
        if chk.returncode == 0:
            return {"mode": "branch", "branch": branch, "remote_ref": cleaned, "target_sha": chk.stdout.strip()}

    branch_chk = _git(runtime_dir, "rev-parse", "--verify", f"refs/remotes/{remote}/{cleaned}^{{commit}}", check=False)
    tag_chk = _git(runtime_dir, "rev-parse", "--verify", f"refs/tags/{cleaned}^{{commit}}", check=False)
    if tag_chk.returncode == 0:
        return {"mode": "detached", "branch": None, "remote_ref": f"tags/{cleaned}", "target_sha": tag_chk.stdout.strip()}
    if branch_chk.returncode == 0:
        return {
            "mode": "branch",
            "branch": cleaned,
            "remote_ref": f"{remote}/{cleaned}",
            "target_sha": branch_chk.stdout.strip(),
        }

    any_chk = _git(runtime_dir, "rev-parse", "--verify", f"{cleaned}^{{commit}}", check=False)
    if any_chk.returncode == 0:
        return {"mode": "detached", "branch": None, "remote_ref": cleaned, "target_sha": any_chk.stdout.strip()}
    raise PluginSyncError(f"上游不存在目标引用: {cleaned!r}")


def _collect_skills_snapshot(skills_root: Path) -> dict[str, bytes]:
    if not skills_root.is_dir():
        return {}
    out: dict[str, bytes] = {}
    for p in sorted(skills_root.rglob("*")):
        if p.is_file():
            out[p.relative_to(skills_root).as_posix()] = p.read_bytes()
    return out


def render_mcp_config_from_template(
    template_path: Path,
    *,
    runtime_dir: Path,
    uv_exe: str,
) -> dict[str, Any]:
    """从插件仓库内 mcp_config.example.json 渲染本机 mcp_config.json（零本机路径硬编码）。"""
    try:
        raw = json.loads(template_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PluginSyncError(f"读取 MCP 模板失败 ({template_path}): {exc}") from exc

    servers = raw.get("mcpServers")
    if not isinstance(servers, dict) or not servers:
        raise PluginSyncError(f"MCP 模板缺少有效的 mcpServers 定义: {template_path}")

    resolved_runtime = str(runtime_dir.resolve())
    rendered_servers: dict[str, Any] = {}
    for name, cfg in servers.items():
        if not isinstance(cfg, dict):
            rendered_servers[name] = cfg
            continue
        item = dict(cfg)
        if str(item.get("command") or "").strip() == "uv":
            item["command"] = uv_exe
        raw_args = item.get("args")
        if isinstance(raw_args, list):
            item["args"] = [
                resolved_runtime if str(arg) == _MCP_REPO_PLACEHOLDER else arg
                for arg in raw_args
            ]
        rendered_servers[name] = item
    return {"mcpServers": rendered_servers}


def _extract_mcp_target_dir(mcp_cfg: dict[str, Any]) -> str | None:
    servers = mcp_cfg.get("mcpServers")
    if not isinstance(servers, dict):
        return None
    for cfg in servers.values():
        if not isinstance(cfg, dict):
            continue
        args = cfg.get("args")
        if isinstance(args, list):
            for idx, item in enumerate(args):
                if str(item) == "--directory" and idx + 1 < len(args):
                    return str(args[idx + 1])
    return None


def _sync_plugin_bundle(
    runtime_dir: Path,
    plugin_dir: Path,
    *,
    uv_exe: str,
) -> dict[str, Any]:
    """将 runtime_dir 内的单一模板源原子同步至宿主插件目录。"""
    template_dir, manifest = discover_plugin_template(runtime_dir)
    plugin_dir.mkdir(parents=True, exist_ok=True)

    synced_files: list[str] = []

    manifest_src = template_dir / "plugin.json"
    manifest_dst = plugin_dir / "plugin.json"
    _atomic_write_bytes(manifest_dst, manifest_src.read_bytes())
    synced_files.append("plugin.json")

    src_skills = template_dir / "skills"
    dst_skills = plugin_dir / "skills"
    src_snap = _collect_skills_snapshot(src_skills)
    dst_snap = _collect_skills_snapshot(dst_skills)

    for rel in sorted(set(dst_snap.keys()) - set(src_snap.keys())):
        stale = dst_skills / rel
        if stale.is_file():
            stale.unlink()
    for rel, content in src_snap.items():
        target = dst_skills / rel
        if dst_snap.get(rel) != content:
            _atomic_write_bytes(target, content)
        synced_files.append(f"skills/{rel}")

    mcp_template = template_dir / "mcp_config.example.json"
    mcp_rendered: dict[str, Any] | None = None
    if mcp_template.is_file():
        mcp_rendered = render_mcp_config_from_template(
            mcp_template,
            runtime_dir=runtime_dir,
            uv_exe=uv_exe,
        )
        mcp_bytes = (json.dumps(mcp_rendered, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        _atomic_write_bytes(plugin_dir / "mcp_config.json", mcp_bytes)
        synced_files.append("mcp_config.json")

    return {
        "plugin_name": str(manifest["name"]),
        "version": str(manifest.get("version") or ""),
        "template_dir": str(template_dir),
        "plugin_dir": str(plugin_dir),
        "synced_files": synced_files,
        "mcp_target_dir": _extract_mcp_target_dir(mcp_rendered) if mcp_rendered else None,
    }


def _find_rust_release_lib(runtime_dir: Path) -> Path | None:
    rel_dir = runtime_dir / "backtest" / "rust_core" / "target" / "release"
    for name in _RUST_LIB_NAMES:
        cand = rel_dir / name
        if cand.is_file():
            return cand
    return None


def _ensure_rust_kernel_fresh(runtime_dir: Path) -> dict[str, Any]:
    rust_dir = runtime_dir / "backtest" / "rust_core"
    cargo_toml = rust_dir / "Cargo.toml"
    lib_rs = rust_dir / "src" / "lib.rs"
    if not cargo_toml.is_file():
        return {"status": "absent", "built": False, "lib_path": None}

    existing_lib = _find_rust_release_lib(runtime_dir)
    src_mtime = max(
        p.stat().st_mtime
        for p in (cargo_toml, lib_rs)
        if p.is_file()
    )
    needs_build = existing_lib is None or existing_lib.stat().st_mtime < src_mtime
    if not needs_build:
        return {"status": "up_to_date", "built": False, "lib_path": str(existing_lib)}

    cargo_exe = shutil.which("cargo")
    if not cargo_exe:
        return {
            "status": "cargo_missing_skipped",
            "built": False,
            "lib_path": str(existing_lib) if existing_lib else None,
        }

    _run_cmd([cargo_exe, "build", "--release"], cwd=rust_dir, timeout=600)
    built_lib = _find_rust_release_lib(runtime_dir)
    return {
        "status": "rebuilt",
        "built": True,
        "lib_path": str(built_lib) if built_lib else None,
    }


def _cleanup_untracked_shadow_artifacts(runtime_dir: Path) -> list[str]:
    """清理生产目录根部遗留的未追踪插件副本（仅删除未被 Git 追踪的文件/目录）。"""
    removed: list[str] = []
    for name in _SHADOW_ROOT_ARTIFACTS:
        target = runtime_dir / name
        if not target.exists():
            continue
        tracked = _git(runtime_dir, "ls-files", "--error-unmatch", name, check=False)
        if tracked.returncode == 0:
            continue
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        removed.append(name)
    return removed


def inspect_plugin_status(
    *,
    runtime_dir: str | Path | None = None,
    plugin_dir: str | Path | None = None,
    remote: str = "origin",
    fetch: bool = False,
    template_repo: Path | None = None,
) -> dict[str, Any]:
    """只读审计本地生产插件运行态与上游仓库、宿主插件清单之间的隔离与同步状态。"""
    resolved = resolve_plugin_paths(
        runtime_dir=runtime_dir,
        plugin_dir=plugin_dir,
        template_repo=template_repo,
    )
    rdir: Path = resolved["runtime_dir"]
    pdir: Path = resolved["plugin_dir"]

    issues: list[str] = []
    info: dict[str, Any] = {
        "plugin_name": resolved["plugin_name"],
        "runtime_dir": str(rdir),
        "plugin_dir": str(pdir),
        "runtime_exists": rdir.is_dir(),
        "is_git_repo": (rdir / ".git").exists(),
        "remote": remote,
        "remote_url": None,
        "branch": None,
        "detached": False,
        "head_sha": None,
        "upstream_ref": None,
        "upstream_sha": None,
        "local_only_commits": 0,
        "behind_upstream": 0,
        "dirty_files": [],
        "runtime_version": None,
        "installed_version": None,
        "manifest_synced": False,
        "skills_synced": False,
        "mcp_config_synced": False,
        "mcp_target_dir": None,
        "rust_lib_path": None,
        "isolated_clean": False,
        "issues": issues,
    }

    if not rdir.is_dir():
        issues.append(f"生产运行目录不存在: {rdir}")
        return info
    if not (rdir / ".git").exists():
        issues.append(f"生产运行目录不是 Git 仓库: {rdir}")
        return info

    if fetch:
        _git(rdir, "fetch", "--tags", "--prune", remote)

    rem_proc = _git(rdir, "remote", "get-url", remote, check=False)
    info["remote_url"] = rem_proc.stdout.strip() if rem_proc.returncode == 0 else None

    head_proc = _git(rdir, "rev-parse", "HEAD", check=False)
    info["head_sha"] = head_proc.stdout.strip() if head_proc.returncode == 0 else None

    br_proc = _git(rdir, "symbolic-ref", "--short", "HEAD", check=False)
    if br_proc.returncode == 0 and br_proc.stdout.strip():
        info["branch"] = br_proc.stdout.strip()
        info["detached"] = False
    else:
        info["branch"] = None
        info["detached"] = True

    try:
        default_br = _detect_default_remote_branch(rdir, remote)
        up_ref = f"{remote}/{default_br}"
        up_sha = _git(rdir, "rev-parse", "--verify", f"refs/remotes/{remote}/{default_br}^{{commit}}").stdout.strip()
        info["upstream_ref"] = up_ref
        info["upstream_sha"] = up_sha
        behind_proc = _git(rdir, "rev-list", "--count", f"HEAD..{up_sha}", check=False)
        if behind_proc.returncode == 0 and behind_proc.stdout.strip().isdigit():
            info["behind_upstream"] = int(behind_proc.stdout.strip())
    except PluginSyncError as exc:
        issues.append(str(exc))

    local_only_proc = _git(
        rdir,
        "rev-list",
        "--count",
        "HEAD",
        "--not",
        f"--remotes={remote}",
        "--not",
        "--tags",
        check=False,
    )
    if local_only_proc.returncode == 0 and local_only_proc.stdout.strip().isdigit():
        info["local_only_commits"] = int(local_only_proc.stdout.strip())

    st_proc = _git(rdir, "status", "--porcelain", check=False)
    dirty = [ln for ln in st_proc.stdout.splitlines() if ln.strip()]
    info["dirty_files"] = dirty

    if dirty:
        issues.append(f"生产运行目录存在 {len(dirty)} 项未提交改动")
    if info["local_only_commits"] > 0:
        issues.append(f"生产运行目录存在 {info['local_only_commits']} 个未发布至上游的本地提交")
    if info["behind_upstream"] > 0:
        issues.append(f"生产运行目录落后上游 {info['upstream_ref']} 共 {info['behind_upstream']} 个提交")

    try:
        tpl_dir, tpl_manifest = discover_plugin_template(rdir)
        info["runtime_version"] = str(tpl_manifest.get("version") or "")
        inst_manifest_path = pdir / "plugin.json"
        if inst_manifest_path.is_file():
            inst_manifest = json.loads(inst_manifest_path.read_text(encoding="utf-8"))
            info["installed_version"] = str(inst_manifest.get("version") or "")
            info["manifest_synced"] = inst_manifest_path.read_bytes() == (tpl_dir / "plugin.json").read_bytes()
        else:
            issues.append(f"宿主插件目录缺少 plugin.json: {inst_manifest_path}")

        src_skills = _collect_skills_snapshot(tpl_dir / "skills")
        dst_skills = _collect_skills_snapshot(pdir / "skills")
        info["skills_synced"] = src_skills == dst_skills
        if not info["skills_synced"]:
            issues.append("宿主插件目录 skills/ 与运行目录模板不一致")

        mcp_path = pdir / "mcp_config.json"
        if mcp_path.is_file():
            mcp_cfg = json.loads(mcp_path.read_text(encoding="utf-8"))
            target_dir = _extract_mcp_target_dir(mcp_cfg)
            info["mcp_target_dir"] = target_dir
            info["mcp_config_synced"] = bool(
                target_dir and Path(target_dir).expanduser().resolve() == rdir.resolve()
            )
            if not info["mcp_config_synced"]:
                issues.append(
                    f"宿主 mcp_config.json 指向 {target_dir!r}，与生产运行目录 {str(rdir)!r} 不一致"
                )
        else:
            issues.append(f"宿主插件目录缺少 mcp_config.json: {mcp_path}")
    except (PluginSyncError, OSError, json.JSONDecodeError) as exc:
        issues.append(f"插件清单对比失败: {exc}")

    rust_lib = _find_rust_release_lib(rdir)
    info["rust_lib_path"] = str(rust_lib) if rust_lib else None

    info["isolated_clean"] = (
        not dirty
        and info["local_only_commits"] == 0
        and info["manifest_synced"]
        and info["skills_synced"]
        and info["mcp_config_synced"]
    )
    return info


def sync_plugin_runtime(
    *,
    runtime_dir: str | Path | None = None,
    plugin_dir: str | Path | None = None,
    repo_url: str | None = None,
    remote: str = "origin",
    ref: str | None = None,
    uv_exe: str | None = None,
    extras: Sequence[str] = ("baostock",),
    reset_to_upstream: bool = False,
    skip_uv_sync: bool = False,
    skip_rust_build: bool = False,
    template_repo: Path | None = None,
) -> dict[str, Any]:
    """从上游 Git 仓库单向同步生产插件运行目录、锁定依赖、Rust 核与宿主插件清单。"""
    source_repo = (template_repo or SOURCE_ROOT).resolve()
    resolved = resolve_plugin_paths(
        runtime_dir=runtime_dir,
        plugin_dir=plugin_dir,
        template_repo=source_repo,
    )
    rdir: Path = resolved["runtime_dir"]
    pdir: Path = resolved["plugin_dir"]
    resolved_uv = resolve_uv_executable(uv_exe)

    cloned = False
    before_sha: str | None = None
    if not rdir.exists():
        clone_url = _resolve_repo_url(
            repo_url,
            runtime_dir=rdir,
            source_repo=source_repo,
            manifest=resolved["source_manifest"],
            remote=remote,
        )
        if not clone_url:
            raise PluginSyncError(
                f"生产运行目录不存在且无法自动推断上游仓库 URL（请传入 --repo-url 或设置 {REPO_URL_ENV}）"
            )
        rdir.parent.mkdir(parents=True, exist_ok=True)
        _run_cmd(["git", "clone", clone_url, str(rdir)], timeout=300)
        cloned = True
    elif not (rdir / ".git").exists():
        raise PluginSyncError(f"目标运行目录已存在但不是 Git 仓库: {rdir}")
    else:
        before_proc = _git(rdir, "rev-parse", "HEAD", check=False)
        before_sha = before_proc.stdout.strip() if before_proc.returncode == 0 else None

    _git(rdir, "fetch", "--tags", "--prune", remote, timeout=180)
    target = _resolve_target_ref(rdir, remote, ref)

    dirty_files = [ln for ln in _git(rdir, "status", "--porcelain").stdout.splitlines() if ln.strip()]
    local_only_proc = _git(
        rdir,
        "rev-list",
        "--count",
        "HEAD",
        "--not",
        f"--remotes={remote}",
        "--not",
        "--tags",
        check=False,
    )
    local_only_commits = (
        int(local_only_proc.stdout.strip())
        if local_only_proc.returncode == 0 and local_only_proc.stdout.strip().isdigit()
        else 0
    )

    if not cloned and not reset_to_upstream:
        if dirty_files:
            raise PluginSyncError(
                f"生产运行目录存在 {len(dirty_files)} 项未提交改动，拒绝同步（请先在开发仓提交发布至上游，"
                "或显式传入 --reset-to-upstream 强制对齐上游）"
            )
        if local_only_commits > 0:
            raise PluginSyncError(
                f"生产运行目录存在 {local_only_commits} 个未发布至上游的本地提交，违反单向上游同步原则"
                "（请先在开发仓整理发布至上游，或显式传入 --reset-to-upstream 丢弃生产目录分叉）"
            )

    removed_shadows: list[str] = []
    if reset_to_upstream:
        _git(rdir, "reset", "--hard", "HEAD")
        if target["mode"] == "branch":
            _git(rdir, "checkout", "-B", str(target["branch"]), str(target["remote_ref"]))
        else:
            _git(rdir, "checkout", "--detach", str(target["target_sha"]))
        removed_shadows = _cleanup_untracked_shadow_artifacts(rdir)
    else:
        if target["mode"] == "branch":
            cur_br_proc = _git(rdir, "symbolic-ref", "--short", "HEAD", check=False)
            cur_br = cur_br_proc.stdout.strip() if cur_br_proc.returncode == 0 else None
            if cur_br == target["branch"]:
                _git(rdir, "merge", "--ff-only", str(target["remote_ref"]))
            else:
                _git(rdir, "checkout", "-B", str(target["branch"]), str(target["remote_ref"]))
        else:
            _git(rdir, "checkout", "--detach", str(target["target_sha"]))

    after_sha = _git(rdir, "rev-parse", "HEAD").stdout.strip()

    uv_status = "skipped"
    if not skip_uv_sync:
        uv_cmd = [resolved_uv, "sync", "--frozen"]
        for ex in extras:
            if str(ex).strip():
                uv_cmd.extend(["--extra", str(ex).strip()])
        _run_cmd(uv_cmd, cwd=rdir, timeout=600)
        uv_status = "synced_frozen"

    rust_info = (
        {"status": "skipped", "built": False, "lib_path": None}
        if skip_rust_build
        else _ensure_rust_kernel_fresh(rdir)
    )

    bundle_info = _sync_plugin_bundle(rdir, pdir, uv_exe=resolved_uv)
    post_status = inspect_plugin_status(
        runtime_dir=rdir,
        plugin_dir=pdir,
        remote=remote,
        fetch=False,
        template_repo=rdir,
    )

    return {
        "plugin_name": bundle_info["plugin_name"],
        "version": bundle_info["version"],
        "runtime_dir": str(rdir),
        "plugin_dir": str(pdir),
        "cloned": cloned,
        "reset_to_upstream": reset_to_upstream,
        "removed_shadow_artifacts": removed_shadows,
        "target_ref": target["remote_ref"],
        "target_mode": target["mode"],
        "before_sha": before_sha,
        "after_sha": after_sha,
        "uv_exe": resolved_uv,
        "uv_sync": uv_status,
        "rust": rust_info,
        "bundle": bundle_info,
        "isolated_clean": post_status["isolated_clean"],
        "issues": post_status["issues"],
    }
