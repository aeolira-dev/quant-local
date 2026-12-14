"""公开源码仓零私人资产与零本机路径泄漏门禁单测。"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import re
import subprocess
import unittest

from core.config import SOURCE_ROOT

_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "target", ".pytest_cache", ".mypy_cache"})
_TEXT_SUFFIXES = frozenset({".py", ".md", ".toml", ".json", ".txt", ".yml", ".yaml", ".rs", ".ps1", ".sh"})

# 采用不可逆 SHA-256 指纹（小写 UTF-8）登记历史私人标识与私人路径，避免门禁文件自身暴露任何私仓名称
_FORBIDDEN_TOKEN_SHA256: frozenset[str] = frozenset(
    {
        "229407482c9bcce68c424d409c9ec2ad722a19f37a19c6fd40c6ebc9384a880c",
        "b7bb8e5456cc1fad368c6da8fb69b89435e274c9462945f0beef705141a20d0a",
        "1475c1a7e2edbf0a3a49846c4bad18c51b1e3cf6ab5494ecc228696a695dc141",
        "e247bbbd3aa295b87c1bfe5c419060b5ca4bd219ffebee01a893b14635ea4b00",
        "545a1ab53863ffa9e89407e6b8dcb402f184168e102ada74a7412efcc2dd2201",
        "8caa355c708669a95415cd69e3ebb3deeb46a29e5704a9a218da9544f9235370",
        "2d31c31668f86d50a57d3f1c77df33e6451af8ee985ae4a4ed7d30d020abc2eb",
        "0fbf86b6c930f608f5d4e467302739ee486821b40908572c8681356a971d6f92",
        "3cb3c23cc40fbb1976592edc998c4e9f0455258d6f6843ef343b7830bf69118b",
        "0d6dba84859c332ba938fc51268bcb62c0d1e967ba2ec8ec251e6c2c26dfe917",
        "14791dab5891e8115f9bd103361c801dae87a9296cc480d4df693c8f9ee8313c",
        "6ae885da4a24ae5239cc95b7ec8fd879f60b354c7ee42cb42e661b584b56558a",
        "da2cfc4307430ca46bd37f27ff76456e5bcb0e28aadad678d564e934dcf1f49d",
        "30755fe816ea3c50d6e720c4e543a1690782720eba34210851db693e4e8a2999",
        "d636852901f42d94e20cdf7beafc67ecf61ee0c1faab0042ca12a8cef741aab9",
        "219c416a45443b274749021297befd0a6d0f8b6f6da125bfe1a9e33b10eb2ca3",
        "a1985d2c378523ff03bf470c71c8f7043414bad9df8f5552512675b73e170c7f",
    }
)

_FORBIDDEN_PATH_SHA256: frozenset[str] = frozenset(
    {
        "e9cbb0224c4a3d23a6019ba557e0cd568c1ad5e1582ff1e335fb7d99b7a1055d",  # .env
        "173a253ed42552d6165a6f5094d937d7a4a84e08f19caeb4798bc75aeb34c203",
    }
)

_COMPOUND_TOKEN_RE = re.compile(r"[a-z0-9_\u4e00-\u9fff-]+")
_SEGMENT_SPLIT_RE = re.compile(r"[_-]+")


def _sha256_lower(text: str) -> str:
    return hashlib.sha256(text.lower().encode("utf-8")).hexdigest()


def _extract_candidate_tokens(low_text: str) -> set[str]:
    """从文本中提取完整标识符、连字符/下划线切分子词与连续 n-gram（1..5 段），覆盖任意嵌套写法。"""
    candidates: set[str] = set()
    for match in _COMPOUND_TOKEN_RE.finditer(low_text):
        tok = match.group(0)
        candidates.add(tok)
        trimmed = tok.strip("_-")
        if trimmed:
            candidates.add(trimmed)
        if "_" in tok or "-" in tok:
            for sub in tok.split("-"):
                if sub:
                    candidates.add(sub)
            segs = [s for s in _SEGMENT_SPLIT_RE.split(tok) if s]
            n = len(segs)
            for i in range(n):
                candidates.add(segs[i])
                for width in (2, 3, 4, 5):
                    if i + width <= n:
                        candidates.add("_".join(segs[i : i + width]))
                        candidates.add("-".join(segs[i : i + width]))
    return candidates


def _find_forbidden_hash_hits(
    text: str,
    forbidden_hashes: frozenset[str] = _FORBIDDEN_TOKEN_SHA256,
) -> list[str]:
    hits: list[str] = []
    for cand in sorted(_extract_candidate_tokens(text.lower())):
        digest = _sha256_lower(cand)
        if digest in forbidden_hashes:
            hits.append(f"{digest[:12]}…(len={len(cand)})")
    return hits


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
        files.append(p)
    return files


class PublicRepoHygieneTests(unittest.TestCase):
    def test_forbidden_private_files_do_not_exist(self) -> None:
        self.assertFalse((SOURCE_ROOT / ".env").exists(), msg="公开仓禁止包含 .env")
        for p in _iter_public_text_files(SOURCE_ROOT):
            rel = p.relative_to(SOURCE_ROOT).as_posix()
            self.assertNotIn(
                _sha256_lower(rel),
                _FORBIDDEN_PATH_SHA256,
                msg=f"公开仓禁止包含受保护私人文件: {rel}",
            )

    def test_no_private_identifiers_or_local_paths_in_public_repo(self) -> None:
        # 包含本测试文件自身一并扫描，确保门禁测试源码中也零明文残留
        hits: list[str] = []
        for path in _iter_public_text_files(SOURCE_ROOT):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = path.relative_to(SOURCE_ROOT).as_posix()
            for digest_hint in _find_forbidden_hash_hits(text):
                hits.append(f"{rel} 命中禁止指纹 {digest_hint}")
        self.assertEqual(hits, [], msg="公开仓检出未剥离的私人标识或本机路径:\n" + "\n".join(hits))

    def test_public_factors_and_strategies_declare_public_visibility(self) -> None:
        for sub_rel in ("factors/public", "strategies/public"):
            folder = SOURCE_ROOT / sub_rel
            self.assertTrue(folder.is_dir(), msg=f"缺少公开目录: {sub_rel}")
            for py_file in sorted(folder.glob("*.py")):
                if py_file.name.startswith("_"):
                    continue
                tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
                vis: str | None = None
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            if isinstance(target, ast.Name) and target.id == "META" and isinstance(node.value, ast.Dict):
                                for k_node, v_node in zip(node.value.keys, node.value.values):
                                    if k_node is not None and ast.literal_eval(k_node) == "visibility":
                                        vis = ast.literal_eval(v_node)
                self.assertEqual(
                    vis,
                    "public",
                    msg=f"{py_file.relative_to(SOURCE_ROOT).as_posix()} 的 META['visibility'] 必须为 'public'",
                )

    def test_hash_scanner_catches_nested_and_hyphenated_identifiers(self) -> None:
        sample_secret = "demo_private_secret_token"
        sample_hyphen = "demo-private-dir"
        custom_hashes = frozenset({_sha256_lower(sample_secret), _sha256_lower(sample_hyphen)})
        self.assertEqual(len(_find_forbidden_hash_hits("prefix_" + sample_secret + "_v2", custom_hashes)), 1)
        self.assertEqual(len(_find_forbidden_hash_hits("/home/user/" + sample_hyphen + "/cfg", custom_hashes)), 1)
        self.assertEqual(_find_forbidden_hash_hits("completely_clean_public_code", custom_hashes), [])


if __name__ == "__main__":
    unittest.main()
