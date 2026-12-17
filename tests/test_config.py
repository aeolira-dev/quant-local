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

    def test_strategy_families_extended_spec_card_fields_and_backward_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.toml").write_text(
                (
                    "[strategy_families.alpha_fam]\n"
                    'family_name = "演示多因子家族"\n'
                    'family_desc = "等权五因子横截面打分"\n'
                    'category = "multifactor"\n'
                    'pool_scope = "沪深主板+双创（排除北交所与ST），流通市值>=30亿"\n'
                    'capacity_tier = ["目标持仓20只等权，每5日尾盘调仓", "实盘参考容量500万~3000万"]\n'
                    'timing_risk_rule = "无大盘择时，仅靠缓冲区排名调仓"\n'
                    'pros = ["震荡轮动期超额稳定"]\n'
                    'regime_fit = "中小盘均衡与震荡轮动"\n'
                    'cons = ["极端微盘踩踏期回撤偏深"]\n'
                    'banned_scope = "禁止套用于10亿以下微盘池"\n'
                    'verdict_status = "主力推荐"\n'
                    "\n"
                    "[strategy_families.alpha_fam.variants.strat_core]\n"
                    'variant_label = "20股核心版"\n'
                    "variant_order = 10\n"
                    "\n"
                    "[strategy_families.alpha_fam.variants.strat_ext]\n"
                    'variant_label = "均线控仓对照"\n'
                    "is_extension = true\n"
                    "variant_order = 20\n"
                    'timing_risk_rule = "沪深300 EMA120 弱势保底40%仓位"\n'
                    'variant_diff = "相对核心版增加大盘均线保底仓位"\n'
                    "\n"
                    "[strategy_families.alpha_fam.variants.strat_retired]\n"
                    'variant_label = "旧高频版"\n'
                    "is_extension = true\n"
                    "variant_order = 30\n"
                    'verdict_status = "已淘汰"\n'
                    'cons = ["日频换手过高，2x滑点吞噬严重"]\n'
                    "\n"
                    "# 兼容既有平铺写法（不填任何新增名片字段）\n"
                    "[strategy_families.legacy_flat_strat]\n"
                    'family_id = "legacy_fam"\n'
                    'family_name = "旧版兼容家族"\n'
                    'variant_label = "旧版默认"\n'
                    "variant_order = 5\n"
                ),
                encoding="utf-8",
            )
            with self._clean_env():
                settings = load_settings(root)

            fams = settings.strategy_family_configs()
            self.assertIn("alpha_fam", fams)
            self.assertEqual(fams["alpha_fam"]["pool_scope"], ["沪深主板+双创（排除北交所与ST），流通市值>=30亿"])
            self.assertEqual(
                fams["alpha_fam"]["capacity_tier"],
                ["目标持仓20只等权，每5日尾盘调仓", "实盘参考容量500万~3000万"],
            )
            self.assertEqual(fams["alpha_fam"]["banned_scope"], ["禁止套用于10亿以下微盘池"])
            self.assertEqual(fams["alpha_fam"]["verdict_status"], "主力推荐")

            # 核心变体自动继承家族级统一规格字段与 verdict_status
            self.assertEqual(fams["strat_core"]["pool_scope"], fams["alpha_fam"]["pool_scope"])
            self.assertEqual(fams["strat_core"]["timing_risk_rule"], ["无大盘择时，仅靠缓冲区排名调仓"])
            self.assertEqual(fams["strat_core"]["verdict_status"], "主力推荐")

            # 拓展对照变体支持单字段覆盖，且未显式写 verdict_status 时不盲目继承家族“主力推荐”
            self.assertEqual(fams["strat_ext"]["timing_risk_rule"], ["沪深300 EMA120 弱势保底40%仓位"])
            self.assertEqual(fams["strat_ext"]["pool_scope"], fams["alpha_fam"]["pool_scope"])
            self.assertEqual(fams["strat_ext"]["variant_diff"], ["相对核心版增加大盘均线保底仓位"])
            self.assertNotIn("verdict_status", fams["strat_ext"])

            # 显式标明已淘汰的拓展变体正确保留自身覆盖值
            self.assertEqual(fams["strat_retired"]["verdict_status"], "已淘汰")
            self.assertEqual(fams["strat_retired"]["cons"], ["日频换手过高，2x滑点吞噬严重"])

            # 旧配置平铺写法完全向后兼容
            self.assertEqual(fams["legacy_flat_strat"]["family_id"], "legacy_fam")
            self.assertEqual(fams["legacy_flat_strat"]["family_name"], "旧版兼容家族")
            self.assertNotIn("pool_scope", fams["legacy_flat_strat"])

            # 非法类型拦截（字符串/字符串列表均合法，非字符串与布尔/数字元素必须报错）
            for bad_toml in (
                "[strategy_families.bad_fam]\npool_scope = 123\n",
                "[strategy_families.bad_fam]\nverdict_status = 123\n",
                "[strategy_families.bad_fam]\nbanned_scope = [123]\n",
                "[strategy_families.bad_fam]\ncapacity_tier = true\n",
            ):
                (root / "config.toml").write_text(bad_toml, encoding="utf-8")
                with self._clean_env():
                    with self.assertRaises(ConfigError):
                        load_settings(root).strategy_family_configs()

    def test_cloud_archive_folders_endpoints_and_category_slots(self) -> None:
        from core.config import resolve_cloud_archive_folders

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.toml").write_text(
                (
                    "[cloud_archive]\n"
                    'folder_name = "my_quant_archive"\n'
                    'parent_folder_name = "MyDriveRootSub"\n'
                    "\n"
                    "[data.endpoints]\n"
                    'fuyao = "https://fuyao-mirror.example.com/"\n'
                    'tushare = "https://tushare-proxy.example.com"\n'
                    "\n"
                    "[channels.endpoints]\n"
                    'telegram = "https://tg-proxy.example.com/"\n'
                    "\n"
                    "[strategy_categories.custom_swing]\n"
                    'label = "自定义波段"\n'
                    'slot_kind = "timing_rotation"\n'
                ),
                encoding="utf-8",
            )
            with self._clean_env():
                st = load_settings(root)

            self.assertEqual(
                resolve_cloud_archive_folders(st),
                ("my_quant_archive", "MyDriveRootSub"),
            )
            # Explicit empty parent folder places archive at Google Drive root (None)
            self.assertEqual(
                resolve_cloud_archive_folders(st, folder_name="override_dir", parent_folder_name=""),
                ("override_dir", None),
            )
            self.assertEqual(
                st.endpoint_url("fuyao", "FUYAO_BASE_URL", "https://fuyao.aicubes.cn"),
                "https://fuyao-mirror.example.com",
            )
            self.assertEqual(
                st.endpoint_url("telegram", "TELEGRAM_API_BASE_URL", "https://api.telegram.org"),
                "https://tg-proxy.example.com",
            )
            self.assertEqual(st.strategy_category_slots(), {"custom_swing": "timing_rotation"})

            # Environment variable overrides config.toml
            with self._clean_env(
                {
                    "QUANT_GDRIVE_FOLDER": "env_archive",
                    "QUANT_GDRIVE_PARENT_FOLDER": "",
                    "FUYAO_BASE_URL": "https://fuyao-env.example.com/",
                }
            ):
                st_env = load_settings(root)
                self.assertEqual(resolve_cloud_archive_folders(st_env), ("env_archive", None))
                self.assertEqual(
                    st_env.endpoint_url("fuyao", "FUYAO_BASE_URL", "https://fuyao.aicubes.cn"),
                    "https://fuyao-env.example.com",
                )

            # Invalid slot_kind rejected
            (root / "config.toml").write_text(
                '[strategy_categories.bad_cat]\nlabel = "坏插槽"\nslot_kind = "invalid_slot"\n',
                encoding="utf-8",
            )
            with self._clean_env():
                with self.assertRaises(ConfigError):
                    load_settings(root).strategy_category_labels()

    def test_paths_custom_subdirs_and_env_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "priv"
            root.mkdir(parents=True, exist_ok=True)
            (root / "config.toml").write_text(
                (
                    "[paths]\n"
                    'factors = "自定义/factors"\n'
                    'strategies = "自定义/strategies"\n'
                    'data = "_system/data"\n'
                    'runs = "_system/runs"\n'
                    'accounts = "_system/accounts"\n'
                    'reports = "每日报告"\n'
                ),
                encoding="utf-8",
            )

            with self._clean_env():
                st = load_settings(root)

            self.assertEqual(st.path("factors"), root / "自定义" / "factors")
            self.assertEqual(st.path("strategies"), root / "自定义" / "strategies")
            self.assertEqual(st.path("data"), root / "_system" / "data")
            self.assertEqual(st.path("runs"), root / "_system" / "runs")
            self.assertEqual(st.path("accounts"), root / "_system" / "accounts")
            self.assertEqual(st.path("reports"), root / "每日报告")

            # 环境变量覆盖优先级高于 config.toml [paths]
            code_dir = base / "env_code"
            data_dir = base / "env_data"
            state_dir = base / "env_state"
            for d in (code_dir, data_dir, state_dir):
                d.mkdir(parents=True, exist_ok=True)
            with self._clean_env(
                {
                    CODE_DIR_ENV_VAR: str(code_dir),
                    DATA_DIR_ENV_VAR: str(data_dir),
                    STATE_DIR_ENV_VAR: str(state_dir),
                }
            ):
                st_env = load_settings(root)

            self.assertEqual(st_env.path("factors"), code_dir / "factors")
            self.assertEqual(st_env.path("strategies"), code_dir / "strategies")
            self.assertEqual(st_env.path("data"), data_dir)
            self.assertEqual(st_env.path("runs"), state_dir / "runs")
            self.assertEqual(st_env.path("accounts"), state_dir / "accounts")
            self.assertEqual(st_env.path("reports"), state_dir / "reports")

            # 仅配置部分键时，未配置的逻辑目录保留原名
            (root / "config.toml").write_text('[paths]\nreports = "每日报告/总览"\n', encoding="utf-8")
            with self._clean_env():
                st_partial = load_settings(root)
            self.assertEqual(st_partial.path("reports"), root / "每日报告" / "总览")
            self.assertEqual(st_partial.path("runs"), root / "runs")
            self.assertEqual(st_partial.path("data"), root / "data")

    def test_paths_rejects_escape_unknown_root_source_and_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "priv"
            root.mkdir(parents=True, exist_ok=True)
            bad_configs = (
                'paths = "not_a_table"\n',
                '[paths]\nunknown_dir = "custom"\n',
                '[paths]\nreports = ""\n',
                '[paths]\nreports = 123\n',
                '[paths]\nreports = "."\n',
                '[paths]\nreports = "./"\n',
                '[paths]\nruns = "../outside"\n',
                '[paths]\nruns = "a/../../outside"\n',
                '[paths]\nruns = "/tmp/abs_runs"\n',
                '[paths]\nruns = "C:/abs_runs"\n',
                '[paths]\nruns = "~/home_runs"\n',
                # 两个显式配置目录重叠/嵌套
                '[paths]\nruns = "_sys"\naccounts = "_sys/accounts"\n',
                '[paths]\nruns = "_sys/shared"\naccounts = "_sys/shared"\n',
                # 显式配置与未配置的默认目录重叠/嵌套
                '[paths]\nruns = "reports/sub_runs"\n',
                '[paths]\nreports = "data"\n',
            )
            for bad_toml in bad_configs:
                (root / "config.toml").write_text(bad_toml, encoding="utf-8")
                with self._clean_env():
                    with self.assertRaises(ConfigError, msg=f"应拦截非法 [paths] 配置: {bad_toml!r}"):
                        load_settings(root)

            # 符号链接指向源码仓也必须被拦截
            link_to_src = root / "src_link"
            try:
                link_to_src.symlink_to(SOURCE_ROOT)
            except OSError:
                link_to_src = None
            if link_to_src is not None:
                (root / "config.toml").write_text('[paths]\nreports = "src_link"\n', encoding="utf-8")
                with self._clean_env():
                    with self.assertRaises(ConfigError):
                        load_settings(root)

    def test_report_display_config_defaults_custom_and_validation(self) -> None:
        from core.config import ReportDisplayConfig

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.toml").write_text("", encoding="utf-8")
            with self._clean_env():
                st_default = load_settings(root)
            self.assertEqual(
                st_default.report_display_config(),
                ReportDisplayConfig(
                    daily_layout="flat",
                    daily_subdir="每日研报",
                    accounts_subdir="accounts",
                    filename_style="run_id",
                    hide_technical_ids=False,
                ),
            )

            # 与既有 [report.public_site] / [report.backtest] 子表共存
            (root / "config.toml").write_text(
                (
                    "[report]\n"
                    'daily_layout = "by_date"\n'
                    'daily_subdir = "每日复盘/操作单"\n'
                    'accounts_subdir = "账户档案"\n'
                    'filename_style = "readable"\n'
                    "hide_technical_ids = true\n"
                    "\n"
                    "[report.backtest]\n"
                    'secondary_benchmark = "none"\n'
                    "\n"
                    "[report.public_site]\n"
                    'site_title = "示例公开站"\n'
                ),
                encoding="utf-8",
            )
            with self._clean_env():
                st_custom = load_settings(root)
            rc = st_custom.report_display_config()
            self.assertEqual(rc.daily_layout, "by_date")
            self.assertEqual(rc.daily_subdir, "每日复盘/操作单")
            self.assertEqual(rc.accounts_subdir, "账户档案")
            self.assertEqual(rc.filename_style, "readable")
            self.assertTrue(rc.hide_technical_ids)

            for bad_toml in (
                'report = "bad"\n',
                '[report]\ndaily_layout = "weekly"\n',
                '[report]\nfilename_style = "uuid"\n',
                '[report]\nhide_technical_ids = "yes"\n',
                '[report]\nunknown_option = 1\n',
                '[report]\ndaily_subdir = "../escape"\n',
                '[report]\naccounts_subdir = "/abs/acc"\n',
                '[report]\naccounts_subdir = "."\n',
                # by_date 模式下 daily_subdir 与 accounts_subdir 不可重叠
                '[report]\ndaily_layout = "by_date"\ndaily_subdir = "shared"\naccounts_subdir = "shared/acc"\n',
            ):
                (root / "config.toml").write_text(bad_toml, encoding="utf-8")
                with self._clean_env():
                    with self.assertRaises(ConfigError, msg=f"应拦截非法 [report] 配置: {bad_toml!r}"):
                        load_settings(root)


if __name__ == "__main__":
    unittest.main()
