"""生产插件运行态单向上游同步与开发/生产隔离门禁单测。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from entry.cli import main as cli_main
from entry.plugin_sync import (
    PLUGIN_DIR_ENV,
    PLUGIN_HOST_HOME_ENV,
    RUNTIME_DIR_ENV,
    PluginSyncError,
    inspect_plugin_status,
    render_mcp_config_from_template,
    resolve_plugin_paths,
    sync_plugin_runtime,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout.strip()


def _init_upstream_repo(root: Path) -> tuple[Path, Path]:
    """构建带插件模板的模拟上游裸仓与开发工作仓。"""
    bare = root / "upstream.git"
    dev = root / "dev_repo"
    bare.mkdir(parents=True)
    dev.mkdir(parents=True)
    subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(dev)], check=True, capture_output=True)
    _git(dev, "config", "user.name", "Quant Test")
    _git(dev, "config", "user.email", "test@example.com")
    _git(dev, "remote", "add", "origin", str(bare))

    tpl = dev / ".agents" / "plugins" / "quant-local"
    (tpl / "skills" / "quant-local").mkdir(parents=True)
    (tpl / "plugin.json").write_text(
        json.dumps({"name": "quant-local", "version": "0.2.1", "description": "test"}, indent=2) + "\n",
        encoding="utf-8",
    )
    (tpl / "skills" / "quant-local" / "SKILL.md").write_text("# v0.2.1 skill\n", encoding="utf-8")
    (tpl / "mcp_config.example.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "quant-local": {
                        "command": "uv",
                        "args": ["run", "--directory", "<path-to-quant-local-repo>", "python", "-m", "entry", "mcp"],
                    }
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (dev / "README.md").write_text("# v0.2.1\n", encoding="utf-8")
    _git(dev, "add", ".")
    _git(dev, "commit", "-m", "release v0.2.1")
    _git(dev, "tag", "-a", "v0.2.1", "-m", "v0.2.1")
    _git(dev, "push", "-u", "origin", "main", "--tags")
    return bare, dev


class PluginSyncTests(unittest.TestCase):
    def test_resolve_paths_respects_env_and_no_hardcoding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with patch.dict(
                os.environ,
                {
                    PLUGIN_HOST_HOME_ENV: str(base / "host"),
                    RUNTIME_DIR_ENV: "",
                    PLUGIN_DIR_ENV: "",
                },
                clear=False,
            ):
                res = resolve_plugin_paths()
                self.assertEqual(res["plugin_name"], "quant-local")
                self.assertEqual(res["runtime_dir"], (base / "host" / "local-plugins" / "quant-local").resolve())
                self.assertEqual(res["plugin_dir"], (base / "host" / "config" / "plugins" / "quant-local").resolve())

            with patch.dict(
                os.environ,
                {
                    RUNTIME_DIR_ENV: str(base / "custom_rt"),
                    PLUGIN_DIR_ENV: str(base / "custom_plug"),
                },
                clear=False,
            ):
                res2 = resolve_plugin_paths()
                self.assertEqual(res2["runtime_dir"], (base / "custom_rt").resolve())
                self.assertEqual(res2["plugin_dir"], (base / "custom_plug").resolve())

    def test_one_way_sync_guards_dirty_and_diverged_prod_and_supports_tag_pinning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, dev = _init_upstream_repo(root)
            runtime_dir = root / "prod_runtime"
            plugin_dir = root / "prod_plugin"

            # 1. Fresh clone & sync from upstream
            res1 = sync_plugin_runtime(
                runtime_dir=runtime_dir,
                plugin_dir=plugin_dir,
                repo_url=str(bare),
                uv_exe="custom-uv",
                skip_uv_sync=True,
                skip_rust_build=True,
                template_repo=dev,
            )
            self.assertTrue(res1["cloned"])
            self.assertEqual(res1["version"], "0.2.1")
            self.assertTrue(res1["isolated_clean"])
            mcp_cfg = json.loads((plugin_dir / "mcp_config.json").read_text(encoding="utf-8"))
            self.assertEqual(mcp_cfg["mcpServers"]["quant-local"]["command"], "custom-uv")
            self.assertIn(str(runtime_dir.resolve()), mcp_cfg["mcpServers"]["quant-local"]["args"])

            # 2. Publish v0.2.2 in DEV -> push upstream
            tpl = dev / ".agents" / "plugins" / "quant-local"
            (tpl / "plugin.json").write_text(
                json.dumps({"name": "quant-local", "version": "0.2.2", "description": "test v2"}, indent=2) + "\n",
                encoding="utf-8",
            )
            (tpl / "skills" / "quant-local" / "SKILL.md").write_text("# v0.2.2 skill\n", encoding="utf-8")
            _git(dev, "add", ".")
            _git(dev, "commit", "-m", "release v0.2.2")
            _git(dev, "tag", "-a", "v0.2.2", "-m", "v0.2.2")
            _git(dev, "push", "origin", "main", "--tags")

            # 3. Dirty PROD must be rejected without --reset-to-upstream
            (runtime_dir / "README.md").write_text("# dirty prod edit\n", encoding="utf-8")
            with self.assertRaises(PluginSyncError):
                sync_plugin_runtime(
                    runtime_dir=runtime_dir,
                    plugin_dir=plugin_dir,
                    skip_uv_sync=True,
                    skip_rust_build=True,
                    template_repo=dev,
                )

            # 4. Local-only commit in PROD must also be rejected without --reset-to-upstream
            _git(runtime_dir, "config", "user.name", "Prod Oops")
            _git(runtime_dir, "config", "user.email", "oops@example.com")
            _git(runtime_dir, "add", "README.md")
            _git(runtime_dir, "commit", "-m", "local prod commit")
            # Drop stale shadow artifact at runtime root to verify cleanup
            (runtime_dir / "plugin.json").write_text('{"stale": true}\n', encoding="utf-8")

            st_bad = inspect_plugin_status(
                runtime_dir=runtime_dir,
                plugin_dir=plugin_dir,
                fetch=True,
                template_repo=dev,
            )
            self.assertFalse(st_bad["isolated_clean"])
            self.assertEqual(st_bad["local_only_commits"], 1)

            with self.assertRaises(PluginSyncError):
                sync_plugin_runtime(
                    runtime_dir=runtime_dir,
                    plugin_dir=plugin_dir,
                    skip_uv_sync=True,
                    skip_rust_build=True,
                    template_repo=dev,
                )

            # 5. Explicit --reset-to-upstream recovers cleanly to upstream main v0.2.2 & removes shadow plugin.json
            res2 = sync_plugin_runtime(
                runtime_dir=runtime_dir,
                plugin_dir=plugin_dir,
                reset_to_upstream=True,
                skip_uv_sync=True,
                skip_rust_build=True,
                template_repo=dev,
            )
            self.assertTrue(res2["isolated_clean"])
            self.assertEqual(res2["version"], "0.2.2")
            self.assertIn("plugin.json", res2["removed_shadow_artifacts"])
            self.assertFalse((runtime_dir / "plugin.json").exists())
            self.assertEqual((plugin_dir / "skills" / "quant-local" / "SKILL.md").read_text(encoding="utf-8"), "# v0.2.2 skill\n")

            # 6. Pinning to an older release tag (v0.2.1) succeeds cleanly without --reset-to-upstream
            res3 = sync_plugin_runtime(
                runtime_dir=runtime_dir,
                plugin_dir=plugin_dir,
                ref="v0.2.1",
                skip_uv_sync=True,
                skip_rust_build=True,
                template_repo=dev,
            )
            self.assertTrue(res3["isolated_clean"])
            self.assertEqual(res3["target_mode"], "detached")
            self.assertEqual(res3["version"], "0.2.1")

            # 7. Returning to default upstream main succeeds cleanly without --reset-to-upstream
            rc = cli_main(
                [
                    "plugin",
                    "sync",
                    "--runtime-dir",
                    str(runtime_dir),
                    "--plugin-dir",
                    str(plugin_dir),
                    "--skip-uv-sync",
                    "--skip-rust-build",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            st_final = inspect_plugin_status(
                runtime_dir=runtime_dir,
                plugin_dir=plugin_dir,
                template_repo=dev,
            )
            self.assertTrue(st_final["isolated_clean"])
            self.assertEqual(st_final["installed_version"], "0.2.2")
            self.assertEqual(st_final["branch"], "main")

    def test_render_mcp_config_replaces_placeholder_and_uv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "mcp_config.example.json"
            tpl.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "quant-local": {
                                "command": "uv",
                                "args": ["run", "--directory", "<path-to-quant-local-repo>", "python", "-m", "entry", "mcp"],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            rendered = render_mcp_config_from_template(tpl, runtime_dir=Path(tmp) / "rt", uv_exe="/bin/uv")
            srv = rendered["mcpServers"]["quant-local"]
            self.assertEqual(srv["command"], "/bin/uv")
            self.assertEqual(srv["args"][2], str((Path(tmp) / "rt").resolve()))


if __name__ == "__main__":
    unittest.main()
