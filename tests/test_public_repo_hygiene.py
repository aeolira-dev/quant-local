"""公开源码仓零私人资产与零本机路径泄漏门禁单测。"""

from __future__ import annotations

from pathlib import Path
import subprocess
import unittest

from core.config import SOURCE_ROOT

_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "target", ".pytest_cache", ".mypy_cache"})
_TEXT_SUFFIXES = frozenset({".py", ".md", ".toml", ".json", ".txt", ".yml", ".yaml", ".rs", ".ps1", ".sh"})


def _git_visible_rel_paths(root: Path) -> set[str] | None:
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return {ln.strip() for ln in proc.stdout.splitlines() if ln.strip()}

# 动态拼接敏感词以避免门禁测试文件本身命中纯文本扫描
_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "aeo" + "lira",
    "Quant" + "Lab",
    "deepseek-" + "harness",
    "WorkAsA" + "HouseCow",
    "量化-" + "最后一版本",
    "github" + "项目",
    "leader_focus_" + "portfolio",
    "ep_low_turnover_" + "buffer",
    "smallcap_mainline_" + "pead",
    "mainline_divergence_" + "tail",
    "mainline_pullback_" + "dip",
    "second_tier_mainline_" + "rotation",
    "strong_auction_" + "relay",
    "csi300_timing_" + "rotation",
    "deducted_ep_quality_" + "core",
    "dual_index_quadrant_" + "rotation",
    "up_down_cost_" + "ratio",
)

_FORBIDDEN_PATHS: tuple[str, ...] = (
    ".env",
    "docs/local-legacy-index.md",
)


def _iter_public_text_files(root: Path) -> list[Path]:
    git_visible = _git_visible_rel_paths(root)
    files: list[Path] = []
    candidates = (
        [root / rel for rel in sorted(git_visible)]
        if git_visible is not None
        else list(root.rglob("*"))
    )
    for p in candidates:
        if any(part in _SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.suffix.lower() not in _TEXT_SUFFIXES and p.name not in ("AGENTS.md", "README.md", ".gitignore"):
            continue
        rel = p.relative_to(root).as_posix()
        if rel == "tests/test_public_repo_hygiene.py":
            continue
        files.append(p)
    return files


class PublicRepoHygieneTests(unittest.TestCase):
    def test_forbidden_private_files_do_not_exist(self) -> None:
        for rel in _FORBIDDEN_PATHS:
            self.assertFalse((SOURCE_ROOT / rel).exists(), msg=f"公开仓禁止包含私人文件: {rel}")

    def test_no_private_identifiers_or_local_paths_in_public_repo(self) -> None:
        hits: list[str] = []
        lower_tokens = [(tok, tok.lower()) for tok in _FORBIDDEN_TOKENS]
        for path in _iter_public_text_files(SOURCE_ROOT):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            low = text.lower()
            rel = path.relative_to(SOURCE_ROOT).as_posix()
            for orig, needle in lower_tokens:
                if needle in low:
                    hits.append(f"{rel} 命中禁止词 {orig!r}")
        self.assertEqual(hits, [], msg="公开仓检出未剥离的私人标识或本机路径:\n" + "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
