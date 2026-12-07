"""私人工作区配置加载单元测试。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.config import (
    CODE_DIR_ENV_VAR,
    DATA_DIR_ENV_VAR,
    DEFAULT_ACCOUNT_COMMISSION_RATE_BPS,
    DEFAULT_ACCOUNT_INITIAL_CASH_CENTS,
    DEFAULT_ACCOUNT_MIN_COMMISSION_CENTS,
    DEFAULT_ACCOUNT_SLIPPAGE_BPS,
    DEFAULT_ACCOUNT_STAMP_TAX_SELL_BPS,
    EPHEMERAL_ENV_VAR,
    AccountDefaults,
    ConfigError,
    ENV_VAR,
    SOURCE_ROOT,
    STATE_DIR_ENV_VAR,
    load_settings,
)


class ConfigLoadingTests(unittest.TestCase):
    def _clean_env(self, extra: dict[str, str] | None = None):
        env = dict(os.environ)
        for key in (
            ENV_VAR,
            CODE_DIR_ENV_VAR,
            DATA_DIR_ENV_VAR,
            STATE_DIR_ENV_VAR,
            EPHEMERAL_ENV_VAR,
            "FUYAO_API_KEY",
            "TUSHARE_TOKEN",
            "QUOTED_SINGLE",
            "QUOTED_DOUBLE",
            "EMPTY_KEY",
        ):
            env.pop(key, None)
        if extra:
            env.update(extra)
        return patch.dict(os.environ, env, clear=True)

    def test_explicit_root_parses_config_and_subdir_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.toml").write_text("[data]\nx = 1\n", encoding="utf-8")

            with self._clean_env():
                settings = load_settings(root)

            self.assertEqual(settings.root, root)
            self.assertEqual(settings.config, {"data": {"x": 1}})
            self.assertEqual(settings.path("runs"), root / "runs")
            with self.assertRaises(KeyError):
                settings.path("bogus")

    def test_reads_root_from_env_when_explicit_omitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.toml").write_text("", encoding="utf-8")

            with self._clean_env({ENV_VAR: str(root)}):
                settings = load_settings()

            self.assertEqual(settings.root, root)
            self.assertEqual(settings.config, {})

    def test_rejects_root_inside_source_repository(self) -> None:
        with self._clean_env():
            with self.assertRaises(ConfigError):
                load_settings(SOURCE_ROOT / "docs")
            with self.assertRaises(ConfigError):
                load_settings(SOURCE_ROOT)

    def test_rejects_missing_root_missing_config_and_invalid_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()

            with self._clean_env():
                with self.assertRaises(ConfigError):
                    load_settings(root / "not_existing")

                with self.assertRaises(ConfigError):
                    load_settings(root)

                (root / "config.toml").write_text("[broken\n", encoding="utf-8")
                with self.assertRaises(ConfigError) as ctx:
                    load_settings(root)
                self.assertIn("config.toml", str(ctx.exception))

    def test_env_file_parsing_precedence_and_error_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.toml").write_text("", encoding="utf-8")

            with self._clean_env():
                settings_no_env = load_settings(root)
                self.assertIsNone(settings_no_env.credential("FUYAO_API_KEY"))

            env_path = root / ".env"
            env_path.write_bytes(
                b"\xef\xbb\xbf"
                + (
                    "# comment\n"
                    "\n"
                    'QUOTED_DOUBLE="secret_double"\n'
                    "QUOTED_SINGLE='secret_single'\n"
                    "FUYAO_API_KEY=from_file\n"
                    "EMPTY_KEY=\n"
                ).encode("utf-8")
            )

            with self._clean_env({"FUYAO_API_KEY": "from_env"}):
                settings = load_settings(root)

            self.assertEqual(settings.credential("QUOTED_DOUBLE"), "secret_double")
            self.assertEqual(settings.credential("QUOTED_SINGLE"), "secret_single")
            self.assertEqual(settings.credential("FUYAO_API_KEY"), "from_env")
            self.assertIsNone(settings.credential("EMPTY_KEY"))

            bad_line = "INVALID_SECRET_TOKEN_LINE_WITHOUT_EQUALS"
            env_path.write_text(f"{bad_line}\n", encoding="utf-8")
            with self._clean_env():
                with self.assertRaises(ConfigError) as ctx:
                    load_settings(root)
            self.assertNotIn(bad_line, str(ctx.exception))
            self.assertIn(".env", str(ctx.exception))
            self.assertIn("1", str(ctx.exception))

    def test_repr_and_str_hide_credentials(self) -> None:
        secret = "super_secret_token_987654"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.toml").write_text("[data]\nx = 1\n", encoding="utf-8")
            (root / ".env").write_text(f"TUSHARE_TOKEN={secret}\n", encoding="utf-8")

            with self._clean_env():
                settings = load_settings(root)

            self.assertEqual(settings.credential("TUSHARE_TOKEN"), secret)
            self.assertNotIn(secret, repr(settings))
            self.assertNotIn(secret, str(settings))

    def test_account_defaults_parsing_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.toml").write_text("", encoding="utf-8")
            with self._clean_env():
                default_st = load_settings(root)
            defs = default_st.account_defaults()
            self.assertEqual(
                defs,
                AccountDefaults(
                    initial_cash_cents=DEFAULT_ACCOUNT_INITIAL_CASH_CENTS,
                    commission_rate_bps=DEFAULT_ACCOUNT_COMMISSION_RATE_BPS,
                    min_commission_cents=DEFAULT_ACCOUNT_MIN_COMMISSION_CENTS,
                    stamp_tax_sell_bps=DEFAULT_ACCOUNT_STAMP_TAX_SELL_BPS,
                    slippage_bps=DEFAULT_ACCOUNT_SLIPPAGE_BPS,
                ),
            )

            (root / "config.toml").write_text(
                (
                    "[account]\n"
                    "initial_cash_cents = 50_000_000\n"
                    "commission_rate_bps = 1.5\n"
                    "min_commission_cents = 0\n"
                    "stamp_tax_sell_bps = 5.0\n"
                    "slippage_bps = 8.0\n"
                ),
                encoding="utf-8",
            )
            with self._clean_env():
                custom_st = load_settings(root)
            cdefs = custom_st.account_defaults()
            self.assertEqual(cdefs.initial_cash_cents, 50_000_000)
            self.assertEqual(cdefs.commission_rate_bps, 1.5)
            self.assertEqual(cdefs.min_commission_cents, 0)
            self.assertEqual(cdefs.slippage_bps, 8.0)

            for bad_toml in (
                "[account]\ninitial_cash_cents = 0\n",
                "[account]\ninitial_cash_cents = true\n",
                "[account]\ncommission_rate_bps = -1.0\n",
                "[account]\nunknown_key = 1\n",
                'account = "bad"\n',
            ):
                (root / "config.toml").write_text(bad_toml, encoding="utf-8")
                with self._clean_env():
                    with self.assertRaises(ConfigError):
                        load_settings(root)

    def test_split_path_env_overrides_and_source_root_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "priv"
            code_dir = base / "priv_code"
            data_dir = base / "readonly_data"
            state_dir = base / "runtime_state"
            for d in (root, code_dir, data_dir, state_dir):
                d.mkdir(parents=True, exist_ok=True)
            (root / "config.toml").write_text("", encoding="utf-8")

            with self._clean_env(
                {
                    CODE_DIR_ENV_VAR: str(code_dir),
                    DATA_DIR_ENV_VAR: str(data_dir),
                    STATE_DIR_ENV_VAR: str(state_dir),
                }
            ):
                settings = load_settings(root)

            self.assertEqual(settings.path("factors"), code_dir / "factors")
            self.assertEqual(settings.path("strategies"), code_dir / "strategies")
            self.assertEqual(settings.path("data"), data_dir)
            self.assertEqual(settings.path("runs"), state_dir / "runs")
            self.assertEqual(settings.path("accounts"), state_dir / "accounts")
            self.assertEqual(settings.path("reports"), state_dir / "reports")

            with self._clean_env({DATA_DIR_ENV_VAR: str(SOURCE_ROOT)}):
                with self.assertRaises(ConfigError):
                    load_settings(root)

    def test_ephemeral_workspace_fallback_for_cloud_sandboxes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_default = Path(tmp) / "does_not_exist_default"
            with patch("core.config.DEFAULT_ROOT", missing_default):
                with self._clean_env({EPHEMERAL_ENV_VAR: "1"}):
                    settings = load_settings()
                self.assertTrue(settings.root.is_dir())
                self.assertTrue((settings.root / "config.toml").is_file())
                self.assertNotEqual(settings.root, SOURCE_ROOT)
                self.assertNotIn(SOURCE_ROOT, settings.root.parents)


if __name__ == "__main__":
    unittest.main()
