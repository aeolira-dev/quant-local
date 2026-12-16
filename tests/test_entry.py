"""entry/ 模块单元测试：工作区初始化、定时窗口与防重、极薄 CLI、STDIO MCP 双协议与解耦检查。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from core.config import SOURCE_ROOT, SUBDIRS, ConfigError, Settings, load_settings
from core.market import SHANGHAI
from core.models import CandidateItem, CheckEvidence, DataResult, ExitAdvice, PlanResult
from entry import (
    HISTORY_UPDATE_TASK_ID,
    HISTORY_UPDATE_TASK_VERSION,
    MCP_PROTOCOL_VERSION,
    WINDOW_SPECS,
    EntryError,
    QuantMCPServer,
    build_schedule_specs,
    execute_account_init,
    execute_account_list,
    execute_account_mark,
    execute_account_show,
    execute_apply_confirm_sim,
    execute_check_exit,
    execute_confirm,
    execute_draft,
    execute_history_update,
    init_workspace,
    is_retrospective_run,
    main as cli_main,
    read_stdio_message,
    render_windows_schedule_script,
    serve_mcp,
    serve_mcp_reloading,
    write_schedule_script,
)
from ledger import LedgerError, get_claim, list_runs, load_account, load_account_events, load_nav_history, replay_account
from strategies.registry import StrategyRegistry, validate_strategy


def _trading_dates(start: date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _make_bars(symbol: str, dates: list[str], *, start_px: float, end_px: float, amount: float) -> list[dict]:
    n = len(dates)
    rows: list[dict] = []
    for idx, d in enumerate(dates):
        px = start_px if idx < n - 1 else end_px
        rows.append(
            {
                "symbol": symbol,
                "trade_date": d,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": amount / px,
                "amount": amount,
                "adj_factor": 1.0,
            }
        )
    return rows


def _make_demo_fetcher(dates: list[str], next_day: str):
    bars = (
        _make_bars("600000.SH", dates, start_px=10.0, end_px=11.0, amount=2e8)
        + _make_bars("000001.SZ", dates, start_px=10.0, end_px=10.8, amount=2e8)
        + [{"symbol": "600000.SH", "trade_date": next_day, "open": 11.05, "low": 10.95, "close": 11.2, "adj_factor": 1.0}]
        + [{"symbol": "000001.SZ", "trade_date": next_day, "open": 10.85, "low": 10.80, "close": 10.9, "adj_factor": 1.0}]
    )
    cal_days = [{"trade_date": d} for d in [*dates, next_day]]

    def fetcher(dataset: str, _settings: Settings, **kwargs) -> DataResult:
        if dataset == "trade_calendar":
            return DataResult(
                dataset="trade_calendar",
                source="fuyao",
                endpoint="/cal",
                requested_at=datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                records=cal_days,
            )
        if dataset == "stock_list":
            return DataResult(
                dataset="stock_list",
                source="fuyao",
                endpoint="/list",
                requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                records=[
                    {"symbol": "600000.SH", "name": "浦发银行"},
                    {"symbol": "000001.SZ", "name": "平安银行"},
                ],
            )
        if dataset == "daily_bars":
            return DataResult(
                dataset="daily_bars",
                source="local_history",
                endpoint="/bars",
                requested_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                records=bars,
            )
        if dataset == "realtime_quote":
            return DataResult(
                dataset="realtime_quote",
                source="tencent",
                endpoint="/qt",
                requested_at=datetime(2026, 11, 26, 9, 25, tzinfo=SHANGHAI),
                as_of=datetime(2026, 11, 26, 9, 25, tzinfo=SHANGHAI),
                records=[
                    {"symbol": "600000.SH", "last": 11.05, "prev_close": 11.00, "limit_up": 12.10, "limit_down": 9.90},
                    {"symbol": "000001.SZ", "last": 10.85, "prev_close": 10.80, "limit_up": 11.88, "limit_down": 9.72},
                ],
            )
        raise AssertionError(f"未预期的数据集请求: {dataset}")

    return fetcher


def _encode_headers(payload: dict) -> bytes:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw


class WorkspaceInitTests(unittest.TestCase):
    def test_init_workspace_creates_skeleton_preserves_existing_and_blocks_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "quant_priv"
            res1 = init_workspace(ws)
            self.assertEqual(set(res1["created_dirs"]), set(SUBDIRS))
            self.assertEqual(res1["config_toml"], "created")
            self.assertEqual(res1["env_example"], "created")
            self.assertFalse(res1["has_env_file"])

            custom_cfg = "# keep my config\n"
            custom_env = "FUYAO_API_KEY=MY_EXISTING_SECRET\n"
            (ws / "config.toml").write_text(custom_cfg, encoding="utf-8")
            (ws / ".env").write_text(custom_env, encoding="utf-8")

            res2 = init_workspace(ws)
            self.assertEqual(res2["created_dirs"], [])
            self.assertEqual(set(res2["existing_dirs"]), set(SUBDIRS))
            self.assertEqual(res2["config_toml"], "preserved")
            self.assertEqual(res2["env_example"], "preserved")
            self.assertTrue(res2["has_env_file"])
            self.assertEqual((ws / "config.toml").read_text(encoding="utf-8"), custom_cfg)
            self.assertEqual((ws / ".env").read_text(encoding="utf-8"), custom_env)

            # Reject path inside source repository before creating directories
            inside = SOURCE_ROOT / "_should_not_exist_tmp"
            with self.assertRaises(ConfigError):
                init_workspace(inside)
            self.assertFalse(inside.exists())


class SchedulerAndClaimsTests(unittest.TestCase):
    def test_retrospective_cutoff_windows(self) -> None:
        self.assertFalse(
            is_retrospective_run("confirm", "pre_open_auction", "2026-11-26", now=datetime(2026, 11, 26, 9, 20, tzinfo=SHANGHAI))
        )
        self.assertTrue(
            is_retrospective_run("confirm", "pre_open_auction", "2026-11-26", now=datetime(2026, 11, 26, 9, 31, tzinfo=SHANGHAI))
        )
        self.assertFalse(
            is_retrospective_run("confirm", "pre_close_1450", "2026-11-26", now=datetime(2026, 11, 26, 14, 50, tzinfo=SHANGHAI))
        )
        self.assertTrue(
            is_retrospective_run("confirm", "pre_close_1450", "2026-11-26", now=datetime(2026, 11, 26, 15, 1, tzinfo=SHANGHAI))
        )
        self.assertFalse(
            is_retrospective_run("draft", "post_close", "2026-11-26", now=datetime(2026, 11, 26, 16, 30, tzinfo=SHANGHAI))
        )
        self.assertTrue(
            is_retrospective_run("draft", "post_close", "2026-11-25", now=datetime(2026, 11, 26, 16, 30, tzinfo=SHANGHAI))
        )

    def test_scheduled_claim_dedup_holiday_skip_and_failure_retention(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        draft_day = dates[-1]
        confirm_day = _trading_dates(date.fromisoformat(draft_day) + timedelta(days=1), 1)[0]
        fetcher = _make_demo_fetcher(dates, confirm_day)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            settings = load_settings(ws)

            # Weekend non-trading day skipped without claiming
            sat_res = execute_draft(
                settings,
                "demo_momentum_liquid",
                "2026-11-21",
                scheduled=True,
                fetcher=fetcher,
                now=datetime(2026, 11, 21, 16, 15, tzinfo=SHANGHAI),
            )
            self.assertTrue(sat_res["skipped"])
            self.assertIsNone(get_claim(settings, "demo_momentum_liquid", "1.0.0", "2026-11-21", "draft"))

            # Calendar error does NOT silently skip
            def bad_cal_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                return DataResult(
                    dataset=dataset,
                    source=None,
                    endpoint=None,
                    requested_at=datetime(2026, 11, 26, 16, 15, tzinfo=SHANGHAI),
                    records=[],
                )

            with self.assertRaises(EntryError):
                execute_draft(
                    settings,
                    "demo_momentum_liquid",
                    draft_day,
                    scheduled=True,
                    fetcher=bad_cal_fetcher,
                    now=datetime.combine(date.fromisoformat(draft_day), datetime.min.time(), tzinfo=SHANGHAI).replace(hour=16, minute=15),
                )

            # First scheduled draft succeeds & completes claim
            run_dt = datetime.combine(date.fromisoformat(draft_day), datetime.min.time(), tzinfo=SHANGHAI).replace(hour=16, minute=15)
            d1 = execute_draft(
                settings,
                "demo_momentum_liquid",
                draft_day,
                scheduled=True,
                export_html=True,
                fetcher=fetcher,
                now=run_dt,
            )
            self.assertFalse(d1["skipped"])
            self.assertTrue(d1["claimed"])
            self.assertIn("report", d1)
            self.assertTrue(Path(d1["report"]["html_path"]).is_file())
            claim = get_claim(settings, "demo_momentum_liquid", "1.0.0", draft_day, "draft")
            self.assertIsNotNone(claim)
            assert claim is not None
            self.assertEqual(claim.status, "completed")
            self.assertEqual(claim.run_id, d1["run_id"])

            # Duplicate scheduled draft is skipped cleanly
            d2 = execute_draft(
                settings,
                "demo_momentum_liquid",
                draft_day,
                scheduled=True,
                fetcher=fetcher,
                now=run_dt,
            )
            self.assertTrue(d2["skipped"])
            self.assertEqual(len(list_runs(settings, strategy_id="demo_momentum_liquid", stage="draft")), 1)

            # Failed confirm marks claim failed and blocks retry
            def fail_quote_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                if dataset == "trade_calendar":
                    return fetcher("trade_calendar", _s, **kwargs)
                raise RuntimeError("boom quote")

            conf_dt = datetime.combine(date.fromisoformat(confirm_day), datetime.min.time(), tzinfo=SHANGHAI).replace(hour=9, minute=20)
            with self.assertRaises(RuntimeError):
                execute_confirm(
                    settings,
                    "demo_momentum_liquid",
                    confirm_day,
                    scheduled=True,
                    fetcher=fail_quote_fetcher,
                    now=conf_dt,
                )
            failed_claim = get_claim(settings, "demo_momentum_liquid", "1.0.0", confirm_day, "confirm")
            self.assertIsNotNone(failed_claim)
            assert failed_claim is not None
            self.assertEqual(failed_claim.status, "failed")

            c_retry = execute_confirm(
                settings,
                "demo_momentum_liquid",
                confirm_day,
                scheduled=True,
                fetcher=fetcher,
                now=conf_dt,
            )
            self.assertTrue(c_retry["skipped"])

    def test_schedule_specs_and_powershell_script_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            settings = load_settings(ws)
            specs = build_schedule_specs(settings)
            names = [s.task_name for s in specs]
            self.assertIn("QuantLocal_demo_momentum_liquid_draft", names)
            self.assertIn("QuantLocal_demo_momentum_liquid_confirm", names)

            script = render_windows_schedule_script(specs, private_dir=ws)
            self.assertIn("schtasks.exe /Create", script)
            self.assertIn("schtasks.exe /Delete", script)
            self.assertIn("[switch]$Unregister", script)
            self.assertIn("[switch]$WhatIf", script)
            self.assertIn("--scheduled --export-report", script)
            self.assertIn("$env:QUANT_LOCAL_REPO_DIR", script)
            self.assertIn("$env:QUANT_PRIVATE_DIR", script)
            self.assertIn("$env:QUANT_UV_EXE", script)

            home_repo = Path.home() / ".gemini" / "local-plugins" / "quant-local"
            home_priv = Path.home() / "Documents" / "QuantPrivate"
            portable_script = render_windows_schedule_script(
                specs, repo_dir=home_repo, private_dir=home_priv
            )
            self.assertIn("Join-Path $HOME '.gemini\\local-plugins\\quant-local'", portable_script)
            self.assertIn("Join-Path $HOME 'Documents\\QuantPrivate'", portable_script)
            self.assertNotIn(str(Path.home().resolve()), portable_script)

            out_ps1 = write_schedule_script(script, Path(tmp) / "tasks.ps1")
            raw = out_ps1.read_bytes()
            self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))

            # Multi-strategy selective scheduling (exclude demo strategy cleanly)
            sel_specs = build_schedule_specs(
                settings,
                strategy_ids=["concept_trend_momentum", "concept_first_to_second"],
                include_history_update=True,
            )
            sel_names = [s.task_name for s in sel_specs]
            self.assertIn("QuantLocal_local_history_update", sel_names)
            self.assertIn("QuantLocal_concept_trend_momentum_draft", sel_names)
            self.assertIn("QuantLocal_concept_first_to_second_confirm", sel_names)
            self.assertNotIn("QuantLocal_demo_momentum_liquid_draft", sel_names)

            # Portable Linux/macOS crontab generation without username leak or UTF-8 BOM
            from entry import render_linux_cron_schedule

            cron_text = render_linux_cron_schedule(
                specs, repo_dir=home_repo, private_dir=home_priv
            )
            self.assertIn("CRON_TZ=Asia/Shanghai", cron_text)
            self.assertIn('"$HOME/.gemini/local-plugins/quant-local"', cron_text)
            self.assertIn('"$HOME/Documents/QuantPrivate"', cron_text)
            self.assertNotIn(str(Path.home().resolve()), cron_text)
            self.assertIn("* * 1-5 cd", cron_text)

            cron_out = Path(tmp) / "quant.cron"
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(
                    [
                        "--root",
                        str(ws),
                        "schedule",
                        "generate",
                        "--platform",
                        "linux",
                        "--output",
                        str(cron_out),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["platform"], "linux")
            self.assertIn("CRON_TZ=Asia/Shanghai", payload["script"])
            self.assertFalse(cron_out.read_bytes().startswith(b"\xef\xbb\xbf"))


class CliTests(unittest.TestCase):
    def test_cli_end_to_end_and_error_handling(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        draft_day = dates[-1]
        confirm_day = _trading_dates(date.fromisoformat(draft_day) + timedelta(days=1), 1)[0]
        fetcher = _make_demo_fetcher(dates, confirm_day)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "cli_ws"
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["init", "--target", str(ws), "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["root"], str(ws.resolve()))

            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["--root", str(ws), "data", "doctor", "--json"])
            self.assertEqual(rc, 0)
            self.assertIn("datasets", json.loads(buf.getvalue()))

            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["--root", str(ws), "strategy", "list", "--json"])
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(json.loads(buf.getvalue())["count"], 1)

            with (
                patch("strategies.runner.data_fetch", side_effect=fetcher),
                patch("strategies.runner.fetch_market_context", return_value=None),
            ):
                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    rc = cli_main([
                        "--root", str(ws), "run", "draft", "demo_momentum_liquid",
                        "--date", draft_day, "--param", "max_positions=3", "--json",
                    ])
                self.assertEqual(rc, 0)
                draft_out = json.loads(buf.getvalue())
                draft_id = draft_out["run_id"]

                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    rc = cli_main([
                        "--root", str(ws), "run", "confirm", "demo_momentum_liquid",
                        "--date", confirm_day, "--draft-run-id", draft_id, "--export-report", "--json",
                    ])
                self.assertEqual(rc, 0)
                confirm_out = json.loads(buf.getvalue())
                confirm_id = confirm_out["run_id"]
                self.assertTrue(Path(confirm_out["report"]["html_path"]).is_file())

            with patch("ledger.review.data_fetch", side_effect=fetcher):
                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    rc = cli_main(["--root", str(ws), "review", draft_id, "--date", confirm_day, "--json"])
                self.assertEqual(rc, 0)
                rev_out = json.loads(buf.getvalue())
                self.assertEqual(rev_out["summary_by_horizon"]["1"]["observed_count"], 2)

            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["--root", str(ws), "report", "export", confirm_id, "--json"])
            self.assertEqual(rc, 0)
            rep_out = json.loads(buf.getvalue())
            self.assertTrue(Path(rep_out["html_path"]).is_file())

            site_dir = Path(tmp) / "public_site_repo"
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main([
                    "--root", str(ws), "report", "export-site",
                    "--site-dir", str(site_dir), "--commit", "--json",
                ])
            self.assertEqual(rc, 0)
            site_out = json.loads(buf.getvalue())
            self.assertTrue((site_dir / "index.html").is_file())
            self.assertTrue((site_dir / "data" / "site_manifest.json").is_file())
            self.assertTrue(site_out["git_commit"]["committed"])

            # MCP quant_export_public_site strips local site_dir path from response
            (ws / "config.toml").write_text(
                (ws / "config.toml").read_text(encoding="utf-8")
                + f'\n[report.public_site]\nsite_dir = "{site_dir.as_posix()}"\n',
                encoding="utf-8",
            )
            srv_site = QuantMCPServer(settings=load_settings(ws))
            r_site = srv_site.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 91,
                    "method": "tools/call",
                    "params": {"name": "quant_export_public_site", "arguments": {"commit": False}},
                }
            )
            assert r_site is not None and not r_site["result"]["isError"]
            site_mcp_txt = r_site["result"]["content"][0]["text"]
            self.assertNotIn(str(site_dir), site_mcp_txt)
            self.assertNotIn(str(ws), site_mcp_txt)
            self.assertGreaterEqual(json.loads(site_mcp_txt)["reports_count"], 1)

            # Batch 2 & 3 CLI/MCP smoke checks: backtest list, news brief, channel doctor, research experiments & dry-run send
            for cli_argv, check_key in (
                (["--root", str(ws), "backtest", "list", "--json"], "backtests"),
                (["--root", str(ws), "news", "brief", "--json"], "text_summary"),
                (["--root", str(ws), "channel", "doctor", "--json"], "channels"),
                (["--root", str(ws), "research", "experiments", "--json"], "experiments"),
            ):
                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    rc = cli_main(cli_argv)
                self.assertEqual(rc, 0)
                self.assertIn(check_key, json.loads(buf.getvalue()))

            for mcp_id, tool_name, tool_args in (
                (92, "quant_list_backtests", {}),
                (93, "quant_news_brief", {}),
                (94, "quant_channels_doctor", {}),
                (95, "quant_send_notification", {"channel": "telegram", "run_id": confirm_id, "dry_run": True}),
                (96, "quant_research_experiments", {}),
            ):
                r_b2 = srv_site.handle_request(
                    {"jsonrpc": "2.0", "id": mcp_id, "method": "tools/call", "params": {"name": tool_name, "arguments": tool_args}}
                )
                assert r_b2 is not None and not r_b2["result"]["isError"]
                self.assertNotIn(str(ws), r_b2["result"]["content"][0]["text"])

            ps1_path = Path(tmp) / "reg.ps1"
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["--root", str(ws), "schedule", "generate", "--output", str(ps1_path), "--json"])
            self.assertEqual(rc, 0)
            self.assertTrue(ps1_path.is_file())

            # Bad param returns exit code 1 without crashing
            err_buf = io.StringIO()
            with patch("sys.stderr", err_buf):
                rc_bad = cli_main(["--root", str(ws), "run", "draft", "demo_momentum_liquid", "--param", "bad_no_eq"])
            self.assertEqual(rc_bad, 1)
            self.assertIn("错误:", err_buf.getvalue())


class McpProtocolTests(unittest.TestCase):
    def test_dual_framing_tools_errors_and_sanitization(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        draft_day = dates[-1]
        confirm_day = _trading_dates(date.fromisoformat(draft_day) + timedelta(days=1), 1)[0]
        fetcher = _make_demo_fetcher(dates, confirm_day)
        secret_tok = "MCP_SECRET_TOKEN_XYZ_998877"

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "mcp_ws"
            init_workspace(ws)
            (ws / ".env").write_text(f"FUYAO_API_KEY={secret_tok}\n", encoding="utf-8")
            settings = load_settings(ws)

            # Mix Content-Length headers and line-delimited JSON in one session
            messages = (
                _encode_headers({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                + _encode_headers({"jsonrpc": "2.0", "method": "notifications/initialized"})
                + b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
                + _encode_headers({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
                + _encode_headers(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "quant_run_draft",
                            "arguments": {
                                "strategy_id": "demo_momentum_liquid",
                                "as_of_date": draft_day,
                                "export_report": True,
                            },
                        },
                    }
                )
                + b'{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"quant_generate_schedule","arguments":{}}}\n'
                + b'{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"quant_data_doctor","arguments":{"probe":false}}}\n'
                + b'{"jsonrpc":"2.0","id":7,"method":"unknown/method"}\n'
                + b'{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"quant_data_doctor","arguments":{"extra":1}}}\n'
                + b"{broken json\n"
            )
            in_buf = io.BytesIO(messages)
            out_buf = io.BytesIO()
            serve_mcp(settings=settings, in_stream=in_buf, out_stream=out_buf, fetcher=fetcher)

            out_buf.seek(0)
            responses: list[tuple[str, dict]] = []
            while True:
                frame = read_stdio_message(out_buf)
                if frame is None:
                    break
                framing, body = frame
                responses.append((framing, json.loads(body.decode("utf-8"))))

            # Expect 9 responses (notification id=None omitted -> 10 messages - 1 notification = 9)
            self.assertEqual(len(responses), 9)
            by_id = {resp["id"]: (framing, resp) for framing, resp in responses if resp.get("id") is not None}

            self.assertEqual(by_id[1][0], "headers")
            self.assertEqual(by_id[1][1]["result"]["protocolVersion"], MCP_PROTOCOL_VERSION)
            self.assertEqual(by_id[2][0], "line")
            self.assertEqual(by_id[2][1]["result"], {})

            tools = by_id[3][1]["result"]["tools"]
            self.assertEqual(len(tools), 31)
            tool_names = {t["name"] for t in tools}
            self.assertTrue(
                {
                    "quant_fetch_data",
                    "quant_list_accounts",
                    "quant_show_account",
                    "quant_init_account",
                    "quant_mark_account",
                    "quant_check_exit",
                    "quant_update_history",
                    "quant_export_public_site",
                    "quant_run_backtest",
                    "quant_list_backtests",
                    "quant_backtest_report",
                    "quant_refresh_portal",
                    "quant_collect_news",
                    "quant_news_brief",
                    "quant_channels_doctor",
                    "quant_send_notification",
                    "quant_research_mine",
                    "quant_research_experiments",
                    "quant_research_arena_forward",
                    "quant_research_factor_study",
                    "quant_research_factor_report",
                    "quant_research_multifactor_study",
                    "quant_research_multifactor_report",
                }.issubset(tool_names)
            )
            for t in tools:
                self.assertIs(t["inputSchema"]["additionalProperties"], False)

            draft_payload = json.loads(by_id[4][1]["result"]["content"][0]["text"])
            self.assertEqual(draft_payload["candidate_count"], 2)
            self.assertIn("html_filename", draft_payload["report"])
            self.assertNotIn("html_path", draft_payload["report"])

            sched_payload = json.loads(by_id[5][1]["result"]["content"][0]["text"])
            self.assertGreaterEqual(sched_payload["task_count"], 2)

            doc_payload = json.loads(by_id[6][1]["result"]["content"][0]["text"])
            self.assertNotIn("health_file", doc_payload)

            self.assertEqual(by_id[7][1]["error"]["code"], -32601)
            self.assertEqual(by_id[8][1]["error"]["code"], -32602)

            parse_err = [resp for _, resp in responses if resp.get("id") is None]
            self.assertEqual(len(parse_err), 1)
            self.assertEqual(parse_err[0]["error"]["code"], -32700)

            raw_out = out_buf.getvalue().decode("utf-8")
            self.assertNotIn(secret_tok, raw_out)
            self.assertNotIn(str(ws), raw_out)
            self.assertNotIn(str(SOURCE_ROOT), raw_out)

    def test_stdout_redirect_and_bad_headers_and_uninit_workspace(self) -> None:
        # Conflicting Content-Length returns -32700 in headers framing
        bad_hdr = (
            b"Content-Length: 10\r\nContent-Length: 20\r\n\r\n{}"
        )
        out_bad = io.BytesIO()
        serve_mcp(settings=None, in_stream=io.BytesIO(bad_hdr), out_stream=out_bad)
        out_bad.seek(0)
        framing, body = read_stdio_message(out_bad)  # type: ignore[misc]
        self.assertEqual(framing, "headers")
        self.assertEqual(json.loads(body.decode("utf-8"))["error"]["code"], -32700)

        # Tool printing to stdout does NOT pollute out_stream (redirected to stderr)
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            settings = load_settings(ws)

            def noisy_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                print("NOISY DEBUG LINE THAT MUST NOT ENTER PROTOCOL STDOUT")
                return DataResult(
                    dataset=dataset,
                    source="fuyao",
                    endpoint="/m",
                    requested_at=datetime(2026, 11, 26, 15, 0, tzinfo=SHANGHAI),
                    records=[{"symbol": "600000.SH", "name": "浦发银行"}] if dataset == "stock_list" else [],
                )

            req = _encode_headers(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_run_draft",
                        "arguments": {"strategy_id": "demo_momentum_liquid", "as_of_date": "2026-11-26", "export_report": False},
                    },
                }
            )
            out_clean = io.BytesIO()
            err_buf = io.StringIO()
            with patch("sys.stderr", err_buf):
                serve_mcp(settings=settings, in_stream=io.BytesIO(req), out_stream=out_clean, fetcher=noisy_fetcher)
            out_clean.seek(0)
            f_mode, body_bytes = read_stdio_message(out_clean)  # type: ignore[misc]
            self.assertEqual(f_mode, "headers")
            self.assertFalse(json.loads(body_bytes.decode("utf-8"))["result"]["isError"])
            self.assertNotIn(b"NOISY DEBUG LINE", out_clean.getvalue())
            self.assertIn("NOISY DEBUG LINE", err_buf.getvalue())

        # Uninitialized workspace: initialize works, tool call fails cleanly with isError=True
        srv = QuantMCPServer(root=Path(tempfile.gettempdir()) / "nonexistent_quant_ws_xyz_999")
        self.assertEqual(srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "ping"})["result"], {})
        call_res = srv.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "quant_list_runs", "arguments": {}}}
        )
        assert call_res is not None
        self.assertTrue(call_res["result"]["isError"])

    def test_mcp_stale_source_warning_on_success_and_error(self) -> None:
        secret_tok = "STALE_WARN_SECRET_556677"
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            (ws / ".env").write_text(f"FUYAO_API_KEY={secret_tok}\n", encoding="utf-8")
            settings = load_settings(ws)

            fake_src = Path(tmp) / "fake_repo"
            (fake_src / "data").mkdir(parents=True)
            (fake_src / "factors" / "public").mkdir(parents=True)
            (fake_src / "docs").mkdir(parents=True)
            (fake_src / "tests").mkdir(parents=True)
            fields_py = fake_src / "data" / "fields.py"
            fields_py.write_text("DATASETS = ('daily_bars',)\n", encoding="utf-8")

            srv = QuantMCPServer(settings=settings, source_root=fake_src)

            # 1) Unchanged source -> no stale warning on success or error
            r_ok_clean = srv.handle_request(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "quant_list_accounts", "arguments": {}}}
            )
            assert r_ok_clean is not None and not r_ok_clean["result"]["isError"]
            self.assertNotIn("mcp_stale_warning", json.loads(r_ok_clean["result"]["content"][0]["text"]))

            r_err_clean = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "quant_show_account", "arguments": {"strategy_id": "nonexistent_strategy_xyz"}},
                }
            )
            assert r_err_clean is not None and r_err_clean["result"]["isError"]
            self.assertNotIn("MCP过期提醒", r_err_clean["result"]["content"][0]["text"])

            # 2) Unwatched changes (docs/, tests/, __pycache__/) do NOT trigger stale warning
            (fake_src / "docs" / "progress.md").write_text("# doc edit\n", encoding="utf-8")
            (fake_src / "tests" / "test_dummy.py").write_text("x = 1\n", encoding="utf-8")
            pycache_dir = fake_src / "data" / "__pycache__"
            pycache_dir.mkdir(parents=True)
            (pycache_dir / "fields.cpython-313.pyc").write_bytes(b"pyc")
            r_unwatched = srv.handle_request(
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "quant_list_accounts", "arguments": {}}}
            )
            assert r_unwatched is not None and not r_unwatched["result"]["isError"]
            self.assertNotIn("mcp_stale_warning", json.loads(r_unwatched["result"]["content"][0]["text"]))

            # 3) Modify existing .py & add new .py in watched runtime packages -> warns on BOTH success and error
            fields_py.write_text("DATASETS = ('daily_bars', 'sw_industry')\n", encoding="utf-8")
            new_factor = fake_src / "factors" / "public" / "turnover_mean_20d.py"
            new_factor.write_text("META = {'id': 'turnover_mean_20d'}\n", encoding="utf-8")

            r_ok_stale = srv.handle_request(
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "quant_list_accounts", "arguments": {}}}
            )
            assert r_ok_stale is not None and not r_ok_stale["result"]["isError"]
            ok_text = r_ok_stale["result"]["content"][0]["text"]
            ok_obj = json.loads(ok_text)
            warn = ok_obj.get("mcp_stale_warning")
            self.assertIsInstance(warn, dict)
            assert isinstance(warn, dict)
            self.assertTrue(warn["stale"])
            self.assertEqual(warn["changed_files_count"], 2)
            self.assertEqual(warn["changed_files"], ["data/fields.py", "factors/public/turnover_mean_20d.py"])
            self.assertIn("重载 quant-local MCP", warn["message"])
            self.assertNotIn(str(fake_src), ok_text)
            self.assertNotIn(str(ws), ok_text)
            self.assertNotIn(secret_tok, ok_text)

            r_err_stale = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "quant_show_account", "arguments": {"strategy_id": "nonexistent_strategy_xyz"}},
                }
            )
            assert r_err_stale is not None and r_err_stale["result"]["isError"]
            err_text = r_err_stale["result"]["content"][0]["text"]
            self.assertIn("[MCP过期提醒]", err_text)
            self.assertIn("data/fields.py", err_text)
            self.assertIn("factors/public/turnover_mean_20d.py", err_text)
            self.assertNotIn(str(fake_src), err_text)
            self.assertNotIn(str(ws), err_text)
            self.assertNotIn(secret_tok, err_text)

            # 4) Delete the newly added .py -> only data/fields.py remains reported
            new_factor.unlink()
            r_after_del = srv.handle_request(
                {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "quant_list_accounts", "arguments": {}}}
            )
            assert r_after_del is not None and not r_after_del["result"]["isError"]
            warn2 = json.loads(r_after_del["result"]["content"][0]["text"])["mcp_stale_warning"]
            self.assertEqual(warn2["changed_files_count"], 1)
            self.assertEqual(warn2["changed_files"], ["data/fields.py"])

    def test_reloading_proxy_reuses_worker_reloads_on_source_change_and_recovers_from_syntax_error(self) -> None:
        from entry.mcp_server import _ReloadingMCPProxy

        with tempfile.TemporaryDirectory() as tmp:
            fake_src = Path(tmp) / "fake_repo"
            (fake_src / "data").mkdir(parents=True)
            (fake_src / "docs").mkdir(parents=True)
            (fake_src / "data" / "__init__.py").write_text("", encoding="utf-8")
            ver_py = fake_src / "data" / "ver.py"
            ver_py.write_text("VERSION = 'v1'\n", encoding="utf-8")

            worker_py = Path(tmp) / "fake_worker.py"
            worker_py.write_text(
                "\n".join(
                    [
                        "import json, os, sys",
                        "sys.path.insert(0, sys.argv[1])",
                        "from data import ver",
                        "init_seen = False",
                        "initialized_seen = False",
                        "for line in sys.stdin:",
                        "    line = line.strip()",
                        "    if not line:",
                        "        continue",
                        "    req = json.loads(line)",
                        "    method = req.get('method')",
                        "    if method == 'initialize':",
                        "        init_seen = True",
                        "        resp = {'jsonrpc': '2.0', 'id': req.get('id'), 'result': {'protocolVersion': '2024-11-05'}}",
                        "        sys.stdout.write(json.dumps(resp) + '\\n')",
                        "        sys.stdout.flush()",
                        "    elif method == 'notifications/initialized':",
                        "        initialized_seen = True",
                        "    elif method == 'tools/call':",
                        "        payload = {'version': ver.VERSION, 'pid': os.getpid(), 'init_seen': init_seen, 'initialized_seen': initialized_seen}",
                        "        resp = {'jsonrpc': '2.0', 'id': req.get('id'), 'result': {'content': [{'type': 'text', 'text': json.dumps(payload)}], 'isError': False}}",
                        "        sys.stdout.write(json.dumps(resp) + '\\n')",
                        "        sys.stdout.flush()",
                    ]
                ),
                encoding="utf-8",
            )

            proxy = _ReloadingMCPProxy(
                source_root=fake_src,
                worker_cmd=[sys.executable, str(worker_py), str(fake_src)],
                worker_cwd=fake_src,
            )
            try:
                r_init = proxy.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                assert r_init is not None
                self.assertEqual(r_init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION)
                self.assertIsNone(proxy.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

                # 1) Initial call loads v1
                r1 = proxy.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "dummy", "arguments": {}}})
                assert r1 is not None and not r1["result"]["isError"]
                d1 = json.loads(r1["result"]["content"][0]["text"])
                self.assertEqual(d1["version"], "v1")
                self.assertTrue(d1["init_seen"])
                self.assertTrue(d1["initialized_seen"])
                pid1 = d1["pid"]

                # 2) Unchanged source reuses exact same worker PID
                r2 = proxy.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "dummy", "arguments": {}}})
                assert r2 is not None and not r2["result"]["isError"]
                self.assertEqual(json.loads(r2["result"]["content"][0]["text"])["pid"], pid1)

                # 3) Unwatched docs/ edit does NOT restart worker
                (fake_src / "docs" / "note.md").write_text("hello\n", encoding="utf-8")
                r3 = proxy.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "dummy", "arguments": {}}})
                assert r3 is not None and not r3["result"]["isError"]
                self.assertEqual(json.loads(r3["result"]["content"][0]["text"])["pid"], pid1)

                # 4) Modify watched data/ver.py -> auto restarts worker, replays initialize, serves v2
                ver_py.write_text("VERSION = 'v2-reloaded'\n", encoding="utf-8")
                r4 = proxy.handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "dummy", "arguments": {}}})
                assert r4 is not None and not r4["result"]["isError"]
                d4 = json.loads(r4["result"]["content"][0]["text"])
                self.assertEqual(d4["version"], "v2-reloaded")
                self.assertNotEqual(d4["pid"], pid1)
                self.assertTrue(d4["init_seen"])
                self.assertTrue(d4["initialized_seen"])
                pid2 = d4["pid"]

                # 5) SyntaxError in watched file -> returns HotReloadError cleanly without killing proxy
                ver_py.write_text("VERSION = (\n", encoding="utf-8")
                r5 = proxy.handle_request({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "dummy", "arguments": {}}})
                assert r5 is not None and r5["result"]["isError"]
                err_txt = r5["result"]["content"][0]["text"]
                self.assertIn("HotReloadError", err_txt)
                self.assertNotIn(str(fake_src), err_txt)

                # 6) Fix SyntaxError -> proxy automatically recovers and serves v3
                ver_py.write_text("VERSION = 'v3-recovered'\n", encoding="utf-8")
                r6 = proxy.handle_request({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "dummy", "arguments": {}}})
                assert r6 is not None and not r6["result"]["isError"]
                d6 = json.loads(r6["result"]["content"][0]["text"])
                self.assertEqual(d6["version"], "v3-recovered")
                self.assertNotEqual(d6["pid"], pid2)
                self.assertTrue(d6["init_seen"])
                self.assertTrue(d6["initialized_seen"])
                proc_ref = proxy._proc
            finally:
                proxy.close()
            assert proc_ref is not None
            self.assertIsNotNone(proc_ref.poll())

    def test_reloading_mcp_real_cli_stdio_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "real_mcp_ws"
            init_workspace(ws)
            messages = (
                _encode_headers({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                + _encode_headers({"jsonrpc": "2.0", "method": "notifications/initialized"})
                + b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
                + _encode_headers({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
                + b'{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"quant_list_accounts","arguments":{}}}\n'
            )
            out_buf = io.BytesIO()
            serve_mcp_reloading(root=ws, in_stream=io.BytesIO(messages), out_stream=out_buf)

            out_buf.seek(0)
            responses: list[tuple[str, dict]] = []
            while True:
                frame = read_stdio_message(out_buf)
                if frame is None:
                    break
                framing, body = frame
                responses.append((framing, json.loads(body.decode("utf-8"))))

            self.assertEqual(len(responses), 4)
            by_id = {resp["id"]: (framing, resp) for framing, resp in responses}
            self.assertEqual(by_id[1][0], "headers")
            self.assertEqual(by_id[1][1]["result"]["protocolVersion"], MCP_PROTOCOL_VERSION)
            self.assertEqual(by_id[2][0], "line")
            self.assertEqual(by_id[2][1]["result"], {})
            self.assertEqual(len(by_id[3][1]["result"]["tools"]), 31)
            acc_res = by_id[4][1]["result"]
            self.assertFalse(acc_res["isError"])
            self.assertEqual(json.loads(acc_res["content"][0]["text"])["count"], 0)
            raw_out = out_buf.getvalue().decode("utf-8")
            self.assertNotIn(str(ws), raw_out)
            self.assertNotIn(str(SOURCE_ROOT), raw_out)


class AutoSimAndWindowsTests(unittest.TestCase):
    def test_post_auction_0926_and_pre_close_1450_windows_and_auto_sim_flow(self) -> None:
        self.assertIn("post_auction_0926", WINDOW_SPECS)
        self.assertEqual(WINDOW_SPECS["post_auction_0926"]["trigger_time"], "09:26")
        self.assertEqual(WINDOW_SPECS["post_auction_0926"]["cutoff_time"], (9, 30))
        self.assertFalse(
            is_retrospective_run("confirm", "post_auction_0926", "2026-11-26", now=datetime(2026, 11, 26, 9, 27, tzinfo=SHANGHAI))
        )
        self.assertTrue(
            is_retrospective_run("confirm", "post_auction_0926", "2026-11-26", now=datetime(2026, 11, 26, 9, 31, tzinfo=SHANGHAI))
        )

        # Build two strategies: one on post_auction_0926, one on pre_close_1450
        def _make_win_strategy(sid: str, confirm_win: str):
            def screen_fn(ctx, params):
                return PlanResult(
                    strategy_id=sid,
                    strategy_name=sid,
                    strategy_version="1.0.0",
                    strategy_sha256=ctx.strategy_sha256,
                    stage="draft",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2026, 11, 25, 16, 15, tzinfo=SHANGHAI),
                    params=params,
                    universe_count=2,
                    candidates=[
                        CandidateItem(
                            symbol="600000.SH",
                            name="浦发银行",
                            action="consider",
                            score=10.0,
                            summary="初选候选",
                            checks=(),
                            max_entry_price=10.50,
                            target_weight_pct=20.0,
                            reference_price=10.0,
                        ),
                        CandidateItem(
                            symbol="000001.SZ",
                            name="平安银行",
                            action="consider",
                            score=9.0,
                            summary="初选候选2",
                            checks=(),
                            max_entry_price=10.50,
                            target_weight_pct=20.0,
                            reference_price=10.0,
                        ),
                    ],
                    rejected_summary=[],
                    data_sources=ctx.data_sources(),
                )

            def confirm_fn(ctx, draft_plan, params):
                return PlanResult(
                    strategy_id=sid,
                    strategy_name=sid,
                    strategy_version="1.0.0",
                    strategy_sha256=ctx.strategy_sha256,
                    stage="confirm",
                    as_of_date=ctx.as_of_date,
                    generated_at=datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI),
                    params=params,
                    universe_count=len(draft_plan.candidates),
                    candidates=list(draft_plan.candidates),
                    rejected_summary=[],
                    data_sources=ctx.data_sources(),
                    source_draft_date=draft_plan.as_of_date,
                )

            def exit_fn(ctx, positions, params):
                out = []
                for pos in positions:
                    q = ctx.quote(pos.symbol)
                    cur = float(q["last"]) if q and q.get("last") is not None else None
                    ret = round((cur / pos.entry_price - 1.0) * 100.0, 4) if cur else None
                    if pos.entry_date == ctx.as_of_date:
                        action, reason = "hold", "当日买入受 T+1 限制"
                    elif ret is not None and ret >= 10.0:
                        action, reason = "exit", f"盈利 {ret:+.2f}% 达到止盈线"
                    else:
                        action, reason = "hold", "继续持有"
                    out.append(
                        ExitAdvice(
                            symbol=pos.symbol,
                            name=pos.name,
                            action=action,
                            reason=reason,
                            current_price=cur,
                            return_pct=ret,
                            checks=(),
                        )
                    )
                return out

            return validate_strategy(
                {
                    "id": sid,
                    "name": sid,
                    "version": "1.0.0",
                    "visibility": "public",
                    "schedule": {"draft": "post_close", "confirm": confirm_win},
                    "factors": (),
                    "datasets": ("stock_list", "realtime_quote"),
                    "uses_ai_evidence": False,
                    "params": {},
                    "description": f"test {confirm_win}",
                },
                screen_post_close=screen_fn,
                confirm_before_trade=confirm_fn,
                check_exit=exit_fn,
            )

        reg = StrategyRegistry()
        reg.register(_make_win_strategy("strat_auction", "post_auction_0926"))
        reg.register(_make_win_strategy("strat_close", "pre_close_1450"))

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "sim_ws"
            init_workspace(ws)
            settings = load_settings(ws)

            # Schedule includes 16:05 history update + 09:26 + 14:48 + --auto-sim
            specs = build_schedule_specs(settings, strategy_registry=reg)
            by_name = {s.task_name: s for s in specs}
            self.assertIn("QuantLocal_local_history_update", by_name)
            self.assertEqual(by_name["QuantLocal_local_history_update"].trigger_time, "16:05")
            self.assertEqual(by_name["QuantLocal_strat_auction_confirm"].trigger_time, "09:26")
            self.assertEqual(by_name["QuantLocal_strat_close_confirm"].trigger_time, "14:48")
            self.assertIn("--auto-sim", by_name["QuantLocal_strat_auction_confirm"].command_args)
            self.assertIn("--auto-sim", by_name["QuantLocal_strat_close_confirm"].command_args)

            day_quotes: dict[str, list[dict]] = {
                "2026-11-26": [
                    {"symbol": "600000.SH", "last": 10.00, "prev_close": 10.00, "limit_up": 11.00, "limit_down": 9.00},
                    {"symbol": "000001.SZ", "last": 11.00, "prev_close": 10.00, "limit_up": 11.00, "limit_down": 9.00},  # 涨停拒单
                ],
                "2026-11-27": [
                    {"symbol": "600000.SH", "last": 11.50, "prev_close": 10.20, "limit_up": 12.24, "limit_down": 8.16},  # 触发止盈卖出
                    {"symbol": "000001.SZ", "last": 10.20, "prev_close": 10.00, "limit_up": 11.00, "limit_down": 9.00},  # 可买
                ],
            }
            cur_quote_day = {"day": "2026-11-26"}

            def sim_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                if dataset == "stock_list":
                    return DataResult(
                        dataset="stock_list",
                        source="fuyao",
                        endpoint="/sl",
                        requested_at=datetime(2026, 11, 25, 16, 15, tzinfo=SHANGHAI),
                        records=[{"symbol": "600000.SH", "name": "浦发"}, {"symbol": "000001.SZ", "name": "平安"}],
                    )
                if dataset == "realtime_quote":
                    return DataResult(
                        dataset="realtime_quote",
                        source="tencent",
                        endpoint="/qt",
                        requested_at=datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI),
                        records=day_quotes[cur_quote_day["day"]],
                    )
                if dataset == "daily_bars":
                    return DataResult(
                        dataset="daily_bars",
                        source="local_history",
                        endpoint="/bars",
                        requested_at=datetime(2026, 11, 26, 16, 15, tzinfo=SHANGHAI),
                        records=[
                            {"symbol": "600000.SH", "trade_date": "2026-11-26", "close": 10.20},
                            {"symbol": "600000.SH", "trade_date": "2026-11-27", "close": 11.50},
                            {"symbol": "000001.SZ", "trade_date": "2026-11-27", "close": 10.50},
                        ],
                    )
                raise AssertionError(f"unexpected dataset {dataset}")

            for sid, conf_hour, conf_min in (("strat_auction", 9, 26), ("strat_close", 14, 48)):
                cur_quote_day["day"] = "2026-11-26"
                d1 = execute_draft(
                    settings,
                    sid,
                    "2026-11-25",
                    strategy_registry=reg,
                    fetcher=sim_fetcher,
                    now=datetime(2026, 11, 25, 16, 15, tzinfo=SHANGHAI),
                )
                c1 = execute_confirm(
                    settings,
                    sid,
                    "2026-11-26",
                    draft_run_id=d1["run_id"],
                    auto_sim=True,
                    strategy_registry=reg,
                    fetcher=sim_fetcher,
                    now=datetime(2026, 11, 26, conf_hour, conf_min, tzinfo=SHANGHAI),
                )
                self.assertTrue(c1["sim"]["created_account"])
                self.assertEqual(c1["sim"]["filled_count"], 1)
                self.assertEqual(c1["sim"]["rejected_count"], 1)

                # Same confirm run_id replay MUST NOT duplicate orders
                dup = execute_apply_confirm_sim(
                    settings,
                    c1["run_id"],
                    strategy_registry=reg,
                    fetcher=sim_fetcher,
                    now=datetime(2026, 11, 26, conf_hour, conf_min, tzinfo=SHANGHAI),
                )
                self.assertTrue(dup["already_applied"])
                self.assertTrue(dup["skipped"])

                # Same-day exit check reports T+1 hold and fills missing stock name via fallback
                ex_t0 = execute_check_exit(
                    settings,
                    sid,
                    "2026-11-26",
                    strategy_registry=reg,
                    fetcher=sim_fetcher,
                )
                self.assertEqual(ex_t0["advices"][0]["action"], "hold")
                self.assertEqual(ex_t0["advices"][0]["sellable_shares"], 0)
                self.assertEqual(ex_t0["advices"][0]["name"], "浦发")

                # Post-close draft on 2026-11-26 automatically marks account NAV
                d2 = execute_draft(
                    settings,
                    sid,
                    "2026-11-26",
                    strategy_registry=reg,
                    fetcher=sim_fetcher,
                    now=datetime(2026, 11, 26, 16, 15, tzinfo=SHANGHAI),
                )
                self.assertIn("account_mark", d2)
                self.assertFalse(d2["account_mark"]["skipped"])
                self.assertEqual(len(load_nav_history(settings, sid, "1.0.0")), 1)

                # Day 2 (2026-11-27): check_exit triggers exit & auto-sells 600000.SH before buying 000001.SZ
                cur_quote_day["day"] = "2026-11-27"
                c2 = execute_confirm(
                    settings,
                    sid,
                    "2026-11-27",
                    draft_run_id=d2["run_id"],
                    auto_sim=True,
                    export_html=True,
                    strategy_registry=reg,
                    fetcher=sim_fetcher,
                    now=datetime(2026, 11, 27, conf_hour, conf_min, tzinfo=SHANGHAI),
                )
                self.assertFalse(c2["sim"]["created_account"])
                self.assertEqual(c2["sim"]["filled_count"], 2)
                self.assertEqual([ev["side"] for ev in c2["sim"]["events"]], ["sell", "buy"])
                self.assertEqual(c2["sim"]["exit_advices"][0]["action"], "exit")

                # Standalone mark_to_market on 2026-11-27 records updated NAV & unlocks next day
                mk = execute_account_mark(
                    settings,
                    sid,
                    "2026-11-27",
                    strategy_registry=reg,
                    fetcher=sim_fetcher,
                    now=datetime(2026, 11, 27, 16, 15, tzinfo=SHANGHAI),
                )
                self.assertEqual(mk["trading_day"], "2026-11-27")
                self.assertGreater(mk["snapshot"]["realized_pnl_cents"], 0)
                self.assertEqual(load_account(settings, sid, "1.0.0"), replay_account(settings, sid, "1.0.0"))

    def test_account_cli_mcp_overrides_and_immutability(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        draft_day = dates[-1]
        confirm_day = _trading_dates(date.fromisoformat(draft_day) + timedelta(days=1), 1)[0]
        fetcher = _make_demo_fetcher(dates, confirm_day)
        secret_tok = "ACC_SECRET_TOKEN_11223344"

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "acc_ws"
            init_workspace(ws)
            (ws / ".env").write_text(f"FUYAO_API_KEY={secret_tok}\n", encoding="utf-8")
            settings = load_settings(ws)

            # Default config.toml written by init_workspace has [account] 100_000_000 cents
            self.assertEqual(settings.account_defaults().initial_cash_cents, 100_000_000)

            # CLI account init with override
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main([
                    "--root", str(ws), "account", "init", "demo_momentum_liquid",
                    "--initial-cash-yuan", "500000", "--commission-rate-bps", "1.5", "--json",
                ])
            self.assertEqual(rc, 0)
            init_res = json.loads(buf.getvalue())
            self.assertEqual(init_res["account"]["initial_cash_cents"], 50_000_000)
            self.assertEqual(init_res["account"]["fees"]["commission_rate_bps"], 1.5)

            # Re-initializing existing account is rejected (old account cannot rewrite initial cash)
            err_buf = io.StringIO()
            with patch("sys.stderr", err_buf):
                rc_dup = cli_main([
                    "--root", str(ws), "account", "init", "demo_momentum_liquid",
                    "--initial-cash-yuan", "900000",
                ])
            self.assertEqual(rc_dup, 1)

            # New strategy version can use new config
            v11 = execute_account_init(
                settings,
                "demo_momentum_liquid",
                strategy_version="1.1.0",
                initial_cash_cents=80_000_000,
            )
            self.assertEqual(v11["account"]["initial_cash_cents"], 80_000_000)
            self.assertEqual(execute_account_list(settings)["count"], 2)
            shown = execute_account_show(settings, "demo_momentum_liquid")
            self.assertEqual(shown["account"]["initial_cash_cents"], 50_000_000)

            # MCP account + check-exit + run_confirm(auto_sim=True) + sanitization
            srv = QuantMCPServer(
                settings=settings,
                fetcher=fetcher,
                now_provider=lambda: datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI),
            )
            r_list = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "quant_list_accounts", "arguments": {}}})
            assert r_list is not None and not r_list["result"]["isError"]
            self.assertEqual(json.loads(r_list["result"]["content"][0]["text"])["count"], 2)

            r_init_dup = srv.handle_request({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "quant_init_account", "arguments": {"strategy_id": "demo_momentum_liquid", "initial_cash_yuan": 123456}},
            })
            assert r_init_dup is not None and r_init_dup["result"]["isError"]

            r_draft = srv.handle_request({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "quant_run_draft", "arguments": {"strategy_id": "demo_momentum_liquid", "as_of_date": draft_day, "export_report": False}},
            })
            assert r_draft is not None and not r_draft["result"]["isError"]
            draft_id = json.loads(r_draft["result"]["content"][0]["text"])["run_id"]

            r_conf = srv.handle_request({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "quant_run_confirm",
                    "arguments": {
                        "strategy_id": "demo_momentum_liquid",
                        "as_of_date": confirm_day,
                        "draft_run_id": draft_id,
                        "auto_sim": True,
                        "export_report": True,
                    },
                },
            })
            assert r_conf is not None and not r_conf["result"]["isError"]
            conf_text = r_conf["result"]["content"][0]["text"]
            conf_obj = json.loads(conf_text)
            self.assertEqual(conf_obj["sim"]["filled_count"], 2)
            self.assertNotIn(secret_tok, conf_text)
            self.assertNotIn(str(ws), conf_text)

            r_exit = srv.handle_request({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "quant_check_exit", "arguments": {"strategy_id": "demo_momentum_liquid", "as_of_date": confirm_day}},
            })
            assert r_exit is not None and not r_exit["result"]["isError"]
            self.assertEqual(json.loads(r_exit["result"]["content"][0]["text"])["positions_count"], 2)

            r_mark = srv.handle_request({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "quant_mark_account", "arguments": {"strategy_id": "demo_momentum_liquid", "as_of_date": confirm_day}},
            })
            assert r_mark is not None and not r_mark["result"]["isError"]
            self.assertEqual(json.loads(r_mark["result"]["content"][0]["text"])["trading_day"], confirm_day)

            r_show = srv.handle_request({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "quant_show_account", "arguments": {"strategy_id": "demo_momentum_liquid"}},
            })
            assert r_show is not None and not r_show["result"]["isError"]
            show_text = r_show["result"]["content"][0]["text"]
            self.assertNotIn(secret_tok, show_text)
            self.assertNotIn(str(ws), show_text)

    def test_two_mainline_strategies_dual_independent_accounts_closed_loop(self) -> None:
        from entry.workspace import execute_export_report, execute_review
        from report import build_sanitize_context, find_leaks, verify_bundle_consistency

        dates = _trading_dates(date(2026, 10, 1), 22)
        day1 = dates[-2]
        day2 = dates[-1]
        board_days = dates[-7:-1]

        def build_bars(sym: str, *, d1_close: float, d2_close: float, amt: float = 3e8) -> list[dict]:
            rows = []
            for idx, d in enumerate(dates):
                if idx < 15:
                    px = 10.0
                elif idx < 20:
                    px = 10.5
                elif idx == 20:
                    px = d1_close
                else:
                    px = d2_close
                vol = (amt / px) * (1.8 if idx == 20 else 1.0)
                rows.append(
                    {
                        "symbol": sym,
                        "trade_date": d,
                        "open": px,
                        "high": px,
                        "low": px,
                        "close": px,
                        "prev_close": 10.5 if idx == 20 else d1_close,
                        "pct_change": round((px / (10.5 if idx == 20 else d1_close) - 1.0) * 100.0, 2) if idx >= 20 else 0.0,
                        "volume": vol,
                        "amount": amt,
                        "adj_factor": 1.0,
                    }
                )
            return rows

        all_bars = (
            build_bars("600100.SH", d1_close=11.2, d2_close=11.8)
            + build_bars("600501.SH", d1_close=11.0, d2_close=12.1)
        )
        stock_rows = [
            {"symbol": "600100.SH", "name": "主线趋势"},
            {"symbol": "600501.SH", "name": "主线首板"},
        ]

        def dual_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
            now_dt = datetime(2026, 11, 26, 16, 15, tzinfo=SHANGHAI)
            if dataset == "stock_list":
                return DataResult(dataset=dataset, source="fuyao", endpoint="/sl", requested_at=now_dt, records=stock_rows)
            if dataset == "trade_calendar":
                return DataResult(dataset=dataset, source="fuyao", endpoint="/cal", requested_at=now_dt, records=[{"trade_date": d} for d in dates])
            if dataset == "daily_bars":
                return DataResult(dataset=dataset, source="local_history", endpoint="/bars", requested_at=now_dt, records=all_bars)
            if dataset == "daily_metrics":
                return DataResult(
                    dataset=dataset, source="tushare", endpoint="daily_basic", requested_at=now_dt,
                    records=[{"symbol": s["symbol"], "trade_date": day1, "float_mv": 10_000_000_000.0} for s in stock_rows],
                )
            if dataset == "concept_list":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/cl", requested_at=now_dt,
                    records=[{"board_code": "885887.TI", "board_name": "数据中心(AIDC)", "board_type": "concept", "taxonomy": "ths"}],
                )
            if dataset == "board_index_bars":
                td = kwargs["trade_date"]
                idx = board_days.index(td) if td in board_days else 5
                return DataResult(
                    dataset=dataset, source="tushare", endpoint="ths_daily", requested_at=now_dt,
                    records=[{"board_code": "885887.TI", "trade_date": td, "close": 1000.0 + idx * 15.0, "pct_change": 1.5}],
                )
            if dataset == "limit_pool":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/lp", requested_at=now_dt,
                    records=[
                        {"symbol": "600501.SH", "name": "主线首板", "trade_date": day1, "pool_type": "limit_up", "close": 11.0, "pct_change": 10.0, "first_limit_time": "09:50", "open_times": 0, "limit_times": 1, "seal_amount": 80_000_000.0, "is_st": False, "is_new": False, "limit_reason": "算力"},
                        {"symbol": "600100.SH", "name": "主线趋势", "trade_date": day1, "pool_type": "limit_up", "close": 11.2, "pct_change": 10.0, "first_limit_time": "14:20", "open_times": 3, "limit_times": 2, "seal_amount": 30_000_000.0, "is_st": False, "is_new": False},
                    ],
                )
            if dataset == "limit_stats":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/ls", requested_at=now_dt,
                    records=[{"trade_date": day1, "seal_rate_pct": 70.0, "limit_up_count": 60, "limit_break_count": 25, "two_board_promo_pct": 25.0, "max_board_height": 4}],
                )
            if dataset == "concept_members":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/cm", requested_at=now_dt,
                    records=[
                        {"board_code": "885887.TI", "board_name": "数据中心(AIDC)", "board_type": "concept", "symbol": "600100.SH", "name": "主线趋势"},
                        {"board_code": "885887.TI", "board_name": "数据中心(AIDC)", "board_type": "concept", "symbol": "600501.SH", "name": "主线首板"},
                    ],
                )
            if dataset == "stock_moneyflow":
                return DataResult(
                    dataset=dataset, source="tushare", endpoint="moneyflow_dc", requested_at=now_dt,
                    records=[
                        {"symbol": "600100.SH", "trade_date": day1, "net_inflow": 60_000_000.0, "net_inflow_rate": 4.8},
                        {"symbol": "600501.SH", "trade_date": day1, "net_inflow": -5_000_000.0, "net_inflow_rate": -0.5},
                    ],
                )
            if dataset == "auction_snapshot":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/auc", requested_at=now_dt,
                    records=[
                        {
                            "symbol": "600501.SH", "name": "主线首板", "auction_price": 11.35, "auction_pct": 3.18,
                            "auction_volume": 2_000_000.0, "auction_amount": 22_700_000.0, "auction_unmatched": 200_000.0,
                            "auction_turnover_pct": 1.1, "auction_yesterday_ratio_pct": 6.0, "prev_close": 11.0,
                            "auction_phase": "final", "data_status": "ready",
                        }
                    ],
                )
            if dataset == "realtime_quote":
                return DataResult(
                    dataset=dataset, source="tencent", endpoint="/qt", requested_at=now_dt,
                    records=[
                        {"symbol": "600100.SH", "last": 11.40, "prev_close": 11.20, "open": 11.25, "high": 11.50, "low": 11.15, "limit_up": 12.32, "limit_down": 10.08},
                        {"symbol": "600501.SH", "last": 11.35, "prev_close": 11.00, "open": 11.35, "high": 11.35, "low": 11.35, "limit_up": 12.10, "limit_down": 9.90},
                    ],
                )
            if dataset == "board_index_snapshot":
                return DataResult(
                    dataset=dataset, source="fuyao", endpoint="/idx_snap", requested_at=now_dt,
                    records=[{"board_code": "885887.TI", "last": 1100.0, "pct_change": 1.1}],
                )
            raise AssertionError(f"unexpected dataset {dataset}")

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "dual_ws"
            init_workspace(ws)
            settings = load_settings(ws)

            specs = build_schedule_specs(settings)
            task_map = {s.task_name: s for s in specs}
            self.assertEqual(task_map["QuantLocal_concept_trend_momentum_confirm"].trigger_time, "14:48")
            self.assertEqual(task_map["QuantLocal_concept_first_to_second_confirm"].trigger_time, "09:26")

            for sid, confirm_h, confirm_m in (
                ("concept_trend_momentum", 14, 48),
                ("concept_first_to_second", 9, 26),
            ):
                execute_account_init(settings, sid, initial_cash_yuan=500_000, trading_day=day1)
                d_res = execute_draft(
                    settings, sid, day1, fetcher=dual_fetcher,
                    now=datetime.combine(date.fromisoformat(day1), time(16, 15), tzinfo=SHANGHAI),
                )
                self.assertEqual(d_res["candidate_count"], 1)

                c_res = execute_confirm(
                    settings, sid, day2, draft_run_id=d_res["run_id"],
                    auto_sim=True, export_html=True, fetcher=dual_fetcher,
                    now=datetime.combine(date.fromisoformat(day2), time(confirm_h, confirm_m), tzinfo=SHANGHAI),
                )
                self.assertEqual(c_res["sim"]["filled_count"], 1)
                self.assertTrue(Path(c_res["report"]["html_path"]).is_file())

                rev_res = execute_review(settings, d_res["run_id"], day2, horizons=(1,), fetcher=dual_fetcher)
                self.assertEqual(rev_res["summary_by_horizon"]["1"]["observed_count"], 1)

                mark_res = execute_account_mark(settings, sid, day2, fetcher=dual_fetcher)
                self.assertGreater(mark_res["snapshot"]["total_return_pct"], 0.0)

                exp = execute_export_report(settings, c_res["run_id"], prior_run_id=d_res["run_id"], overwrite=True)
                self.assertEqual(verify_bundle_consistency(exp.bundle), [])
                self.assertTrue(exp.bundle.stats.universe_reconciled)
                html_text = exp.html_path.read_text(encoding="utf-8")
                self.assertEqual(find_leaks(html_text, build_sanitize_context(settings)), [])
                self.assertEqual(load_account(settings, sid, "1.0.0"), replay_account(settings, sid, "1.0.0"))

            accs = execute_account_list(settings)
            acc_ids = {a["account_id"] for a in accs["accounts"]}
            self.assertEqual(acc_ids, {"concept_trend_momentum__v1.0.0", "concept_first_to_second__v1.0.0"})


class HistoryUpdateEntryTests(unittest.TestCase):
    def test_history_update_intraday_guard_scheduled_claims_cli_and_mcp(self) -> None:
        import polars as pl

        def _ms(d: date) -> int:
            return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "hist_ws"
            init_workspace(ws)
            secret_tok = "HIST_SECRET_KEY_778899"
            (ws / ".env").write_text(f"FUYAO_API_KEY={secret_tok}\n", encoding="utf-8")
            settings = load_settings(ws)

            src_dir = Path(tmp) / "src"
            src_dir.mkdir()
            pl.DataFrame(
                [
                    {
                        "thscode": "600000.SH",
                        "currency": "CNY",
                        "interval": "1d",
                        "adjusted": "none",
                        "date_ms": _ms(date(2026, 11, 26)),
                        "open_price": 10.0,
                        "high_price": 10.2,
                        "low_price": 9.9,
                        "close_price": 10.1,
                        "volume": 1000.0,
                        "turnover": 10100.0,
                    }
                ]
            ).write_parquet(src_dir / "daily.parquet")
            pl.DataFrame(
                [],
                schema={
                    "thscode": pl.String,
                    "ex_date_ms": pl.Int64,
                    "dividend_per_share": pl.Float64,
                    "per_share_bonus": pl.Float64,
                    "allotment_ratio": pl.Float64,
                    "allotment_price": pl.Float64,
                },
            ).write_parquet(src_dir / "adj.parquet")

            def fake_dl(kind: str, dest: Path) -> int:
                src = src_dir / ("adj.parquet" if kind == "adjustment-factors" else "daily.parquet")
                raw = src.read_bytes()
                dest.write_bytes(raw)
                return len(raw)

            def cal_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
                return DataResult(
                    dataset="trade_calendar",
                    source="fuyao",
                    endpoint="/cal",
                    requested_at=datetime(2026, 11, 26, 16, 5, tzinfo=SHANGHAI),
                    records=[{"trade_date": "2026-11-25"}, {"trade_date": "2026-11-26"}],
                )

            # 1) Intraday weekday (10:30) blocked to prevent unclosed bars
            with self.assertRaises(EntryError):
                execute_history_update(
                    settings,
                    "2026-11-26",
                    download=fake_dl,
                    now=datetime(2026, 11, 26, 10, 30, tzinfo=SHANGHAI),
                )

            # 2) Weekend scheduled run skipped without claiming
            wk = execute_history_update(
                settings,
                "2026-11-21",
                scheduled=True,
                fetcher=cal_fetcher,
                download=fake_dl,
                now=datetime(2026, 11, 21, 16, 5, tzinfo=SHANGHAI),
            )
            self.assertTrue(wk["skipped"])
            self.assertIsNone(
                get_claim(settings, HISTORY_UPDATE_TASK_ID, HISTORY_UPDATE_TASK_VERSION, "2026-11-21", "history_update")
            )

            # 3) Post-close trading day scheduled run succeeds & claims; second run deduplicated
            ok1 = execute_history_update(
                settings,
                "2026-11-26",
                scheduled=True,
                fetcher=cal_fetcher,
                download=fake_dl,
                now=datetime(2026, 11, 26, 16, 5, tzinfo=SHANGHAI),
            )
            self.assertFalse(ok1["skipped"])
            self.assertTrue(ok1["claimed"])
            self.assertEqual(ok1["mode"], "full")
            self.assertEqual(ok1["rows"], 1)

            ok2 = execute_history_update(
                settings,
                "2026-11-26",
                scheduled=True,
                fetcher=cal_fetcher,
                download=fake_dl,
                now=datetime(2026, 11, 26, 16, 10, tzinfo=SHANGHAI),
            )
            self.assertTrue(ok2["skipped"])
            clm = get_claim(settings, HISTORY_UPDATE_TASK_ID, HISTORY_UPDATE_TASK_VERSION, "2026-11-26", "history_update")
            self.assertIsNotNone(clm)
            assert clm is not None
            self.assertEqual(clm.status, "completed")

            # 4) MCP quant_update_history works and leaks no local paths or credentials
            srv = QuantMCPServer(
                settings=settings,
                fetcher=cal_fetcher,
                history_downloader=fake_dl,
                now_provider=lambda: datetime(2026, 11, 26, 16, 6, tzinfo=SHANGHAI),
            )
            mcp_res = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_update_history",
                        "arguments": {"as_of_date": "2026-11-26", "scheduled": False},
                    },
                }
            )
            assert mcp_res is not None and not mcp_res["result"]["isError"]
            txt = mcp_res["result"]["content"][0]["text"]
            payload = json.loads(txt)
            self.assertEqual(payload["mode"], "incremental")
            self.assertNotIn(str(ws), txt)
            self.assertNotIn(secret_tok, txt)

            # 5) CLI data history-update works cleanly
            with patch("entry.workspace.data_update_history", side_effect=lambda st, **kw: {"mode": "incremental", "rows": 1, "symbols": 1, "min_date": "2026-11-26", "max_date": "2026-11-26", "replaced_rows": 1, "changed_rows": 0, "duration_sec": 0.01}), \
                 patch("entry.workspace.now_shanghai", return_value=datetime(2026, 11, 26, 16, 6, tzinfo=SHANGHAI)):
                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    rc = cli_main(["--root", str(ws), "data", "history-update", "--date", "2026-11-26", "--json"])
                self.assertEqual(rc, 0)
                self.assertEqual(json.loads(buf.getvalue())["mode"], "incremental")

    def test_report_dashboard_cli_and_auto_refresh(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        draft_day = dates[-1]
        confirm_day = _trading_dates(date.fromisoformat(draft_day) + timedelta(days=1), 1)[0]
        fetcher = _make_demo_fetcher(dates, confirm_day)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "dash_ws"
            init_workspace(ws)
            settings = load_settings(ws)
            dash_path = ws / "reports" / "dashboard.html"
            self.assertFalse(dash_path.exists())

            d_res = execute_draft(
                settings,
                "demo_momentum_liquid",
                draft_day,
                export_html=True,
                fetcher=fetcher,
                now=datetime(2026, 11, 25, 16, 15, tzinfo=SHANGHAI),
            )
            self.assertTrue(dash_path.is_file())
            self.assertIn(d_res["run_id"], dash_path.read_text(encoding="utf-8"))

            c_res = execute_confirm(
                settings,
                "demo_momentum_liquid",
                confirm_day,
                draft_run_id=d_res["run_id"],
                auto_sim=True,
                export_html=True,
                fetcher=fetcher,
                now=datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI),
            )
            self.assertEqual(c_res["sim"]["filled_count"], 2)
            after_confirm = dash_path.read_text(encoding="utf-8")
            self.assertIn("600000.SH", after_confirm)
            self.assertIn("模拟买入", after_confirm)

            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["--root", str(ws), "report", "dashboard", "--json"])
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertEqual(cli_out["html_filename"], "dashboard.html")
            self.assertEqual(cli_out["accounts_count"], 1)
            self.assertEqual(cli_out["active_positions_count"], 2)
            self.assertGreaterEqual(cli_out["reports_linked_count"], 2)

    def test_execute_check_exit_name_enrichment_and_cli_display(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        draft_day = dates[-1]
        confirm_day = _trading_dates(date.fromisoformat(draft_day) + timedelta(days=1), 1)[0]
        base_fetcher = _make_demo_fetcher(dates, confirm_day)
        stock_list_calls: list[str] = []
        quote_names = {"enabled": True}

        def tracking_fetcher(dataset: str, st: Settings, **kwargs) -> DataResult:
            if dataset == "stock_list":
                stock_list_calls.append("stock_list")
            res = base_fetcher(dataset, st, **kwargs)
            if dataset == "realtime_quote" and quote_names["enabled"]:
                named = []
                for row in res.records:
                    item = dict(row)
                    if item["symbol"] == "600000.SH":
                        item["name"] = "浦发银行"
                    elif item["symbol"] == "000001.SZ":
                        item["name"] = "平安银行"
                    named.append(item)
                return DataResult(
                    dataset=res.dataset,
                    source=res.source,
                    endpoint=res.endpoint,
                    requested_at=res.requested_at,
                    as_of=res.as_of,
                    records=named,
                )
            return res

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "exit_name_ws"
            init_workspace(ws)
            settings = load_settings(ws)
            d_res = execute_draft(
                settings,
                "demo_momentum_liquid",
                draft_day,
                fetcher=tracking_fetcher,
                now=datetime(2026, 11, 25, 16, 15, tzinfo=SHANGHAI),
            )
            execute_confirm(
                settings,
                "demo_momentum_liquid",
                confirm_day,
                draft_run_id=d_res["run_id"],
                auto_sim=True,
                fetcher=tracking_fetcher,
                now=datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI),
            )

            # 1) realtime_quote 已有名称时，不额外触发 stock_list
            stock_list_calls.clear()
            ex1 = execute_check_exit(settings, "demo_momentum_liquid", confirm_day, fetcher=tracking_fetcher)
            self.assertEqual(stock_list_calls, [])
            self.assertEqual({a["symbol"]: a["name"] for a in ex1["advices"]}, {"600000.SH": "浦发银行", "000001.SZ": "平安银行"})

            # 2) realtime_quote 缺名称时，按需降级查一次 stock_list 补齐，并在 CLI 文本输出展示
            quote_names["enabled"] = False
            stock_list_calls.clear()
            ex2 = execute_check_exit(settings, "demo_momentum_liquid", confirm_day, fetcher=tracking_fetcher)
            self.assertEqual(stock_list_calls, ["stock_list"])
            self.assertEqual({a["symbol"]: a["name"] for a in ex2["advices"]}, {"600000.SH": "浦发银行", "000001.SZ": "平安银行"})

            with patch("entry.cli.execute_check_exit", return_value=ex2):
                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    rc = cli_main(["--root", str(ws), "run", "check-exit", "demo_momentum_liquid", "--date", confirm_day])
                self.assertEqual(rc, 0)
                out = buf.getvalue()
                self.assertIn("浦发银行（600000.SH）", out)
                self.assertIn("平安银行（000001.SZ）", out)


class DataFetchEntryTests(unittest.TestCase):
    def test_execute_fetch_data_all_28_datasets_projection_bounds_and_validation(self) -> None:
        from data import DATASETS
        from entry.workspace import DEFAULT_FETCH_DATA_LIMIT, MAX_FETCH_DATA_LIMIT, execute_fetch_data

        self.assertEqual(len(DATASETS), 28)
        self.assertEqual(DEFAULT_FETCH_DATA_LIMIT, 50)
        self.assertEqual(MAX_FETCH_DATA_LIMIT, 200)

        calls: list[tuple[str, dict]] = []

        def fake_fetcher(dataset: str, _settings: Settings, **kwargs) -> DataResult:
            calls.append((dataset, dict(kwargs)))
            fields = DATASETS[dataset]["fields"]
            sample_row = {f: f"{dataset}_{f}" for f in fields}
            return DataResult(
                dataset=dataset,
                source="mock_src",
                endpoint="/mock",
                requested_at=datetime(2026, 12, 1, 16, 0, tzinfo=SHANGHAI),
                received_at=datetime(2026, 12, 1, 16, 0, 1, tzinfo=SHANGHAI),
                units={f: "text" for f in fields},
                records=[dict(sample_row) for _ in range(3)],
            )

        sample_queries: dict[str, dict] = {
            "trade_calendar": {"start": "2026-11-25", "end": "2026-11-30", "shape": "range"},
            "market_snapshot": {"shape": "all"},
            "realtime_quote": {"symbols": ["600519.SH"], "shape": "by_symbols"},
            "daily_bars": {"trade_date": "2026-11-30", "shape": "by_date"},
            "daily_metrics": {"trade_date": "2026-11-30", "shape": "by_date"},
            "stock_list": {"shape": "all"},
            "concept_list": {"shape": "dc_by_date", "trade_date": "2026-11-30"},
            "concept_members": {"board_code": "886042.TI", "shape": "by_concept"},
            "board_index_snapshot": {"symbols": ["886042.TI"], "shape": "by_symbols"},
            "board_index_bars": {"trade_date": "2026-11-30", "shape": "by_date"},
            "limit_pool": {"trade_date": "2026-11-30", "pool_type": "limit_up", "shape": "by_date"},
            "limit_stats": {"trade_date": "2026-11-30", "shape": "by_date"},
            "price_limits": {"trade_date": "2026-11-30", "shape": "by_date"},
            "auction_snapshot": {"symbols": ["600519.SH"], "stage": "final", "shape": "by_symbols"},
            "stock_moneyflow": {"trade_date": "2026-11-30", "shape": "by_date"},
            "board_moneyflow": {"trade_date": "2026-11-30", "board_type": "concept", "shape": "by_date"},
            "financial_ttm": {"trade_date": "2026-11-30", "symbol": "600519.SH", "shape": "by_symbol"},
            "shareholder_count": {"trade_date": "2026-11-30", "lookback_days": 400, "shape": "by_date"},
            "top10_holders": {"trade_date": "2026-11-30", "scope": "all", "shape": "by_date"},
            "holder_trade": {"trade_date": "2026-11-30", "window_days": 90, "shape": "by_date"},
            "equity_pledge": {"trade_date": "2026-11-30", "shape": "by_date"},
            "share_float": {"trade_date": "2026-11-30", "window_days": 90, "shape": "by_date"},
            "sw_industry": {"trade_date": "2026-11-30", "shape": "by_date"},
            "dragon_tiger": {"trade_date": "2026-11-30", "include_seats": False, "shape": "by_date"},
            "margin_trading": {"symbol": "600519.SH", "start": "2026-11-25", "end": "2026-11-30", "shape": "by_symbol"},
            "northbound_flow": {"start": "2026-11-25", "end": "2026-11-30", "shape": "range"},
            "southbound_flow": {"trade_date": "2026-11-30", "shape": "by_date"},
            "block_trades": {"trade_date": "2026-11-30", "shape": "by_date"},
        }
        self.assertEqual(set(sample_queries.keys()), set(DATASETS.keys()))

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "fetch_ws"
            init_workspace(ws)
            settings = load_settings(ws)

            for ds, q_kwargs in sample_queries.items():
                first_field = DATASETS[ds]["fields"][0]
                out = execute_fetch_data(
                    settings,
                    ds,
                    fields=[first_field],
                    fetcher=fake_fetcher,
                    **q_kwargs,
                )
                self.assertEqual(out["dataset"], ds)
                self.assertEqual(out["shape"], q_kwargs["shape"])
                self.assertEqual(out["returned_count"], 3)
                self.assertEqual(list(out["units"].keys()), [first_field])
                self.assertEqual(list(out["records"][0].keys()), [first_field])

            # Validation errors: unknown dataset, mismatched shape, invalid field, bool limit
            with self.assertRaises(ValueError):
                execute_fetch_data(settings, "nonexistent_ds", fetcher=fake_fetcher)
            with self.assertRaises(ValueError):
                execute_fetch_data(settings, "daily_bars", shape="by_date", symbol="600519.SH", start="2026-11-25", end="2026-11-30", fetcher=fake_fetcher)
            with self.assertRaises(ValueError):
                execute_fetch_data(settings, "dragon_tiger", trade_date="2026-11-30", fields=["no_such_field"], fetcher=fake_fetcher)
            with self.assertRaises(ValueError):
                execute_fetch_data(settings, "market_snapshot", limit=True, fetcher=fake_fetcher)  # type: ignore[arg-type]

    def test_mcp_quant_fetch_data_schema_call_sanitization_and_row_cap(self) -> None:
        from data import DATASETS

        secret_tok = "FETCH_SECRET_TOKEN_ABC_776655"
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "mcp_fetch_ws"
            init_workspace(ws)
            (ws / ".env").write_text(f"TUSHARE_TOKEN={secret_tok}\n", encoding="utf-8")
            settings = load_settings(ws)

            captured_kwargs: list[dict] = []

            def leaky_fetcher(dataset: str, _settings: Settings, **kwargs) -> DataResult:
                captured_kwargs.append({"dataset": dataset, **kwargs})
                rows = [
                    {
                        "symbol": f"{600000 + i:06d}.SH",
                        "name": f"标的{i}",
                        "trade_date": "2026-11-30",
                        "premium_pct": -5.0,
                        "amount": 1_000_000.0 + i,
                        "buyer_seat": f"path={ws}\\accounts\\secret token={secret_tok}",
                    }
                    for i in range(250)
                ]
                return DataResult(
                    dataset=dataset,
                    source="eastmoney",
                    endpoint="RPT_DATA_BLOCKTRADE",
                    requested_at=datetime(2026, 11, 30, 16, 0, tzinfo=SHANGHAI),
                    units={"symbol": "text", "name": "text", "premium_pct": "%", "amount": "CNY", "buyer_seat": "text"},
                    records=rows,
                    notes=[f"本地文件 {SOURCE_ROOT / 'data' / 'eastmoney.py'} 密钥 {secret_tok}"],
                )

            srv = QuantMCPServer(settings=settings, fetcher=leaky_fetcher)
            list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert list_resp is not None
            tools = list_resp["result"]["tools"]
            fetch_tool = [t for t in tools if t["name"] == "quant_fetch_data"][0]
            schema = fetch_tool["inputSchema"]
            self.assertIs(schema["additionalProperties"], False)
            self.assertEqual(schema["required"], ["dataset"])
            self.assertEqual(set(schema["properties"]["dataset"]["enum"]), set(DATASETS.keys()))
            self.assertEqual(schema["properties"]["limit"]["default"], 50)
            self.assertEqual(schema["properties"]["limit"]["maximum"], 200)

            # 1) Default limit caps at 50 + sanitization strips paths/secrets
            r_default = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_fetch_data",
                        "arguments": {
                            "dataset": "block_trades",
                            "trade_date": "2026-11-30",
                            "required_fields": ["premium_pct"],
                            "fields": ["symbol", "premium_pct", "buyer_seat"],
                        },
                    },
                }
            )
            assert r_default is not None and not r_default["result"]["isError"]
            txt_default = r_default["result"]["content"][0]["text"]
            payload_default = json.loads(txt_default)
            self.assertEqual(payload_default["limit"], 50)
            self.assertEqual(payload_default["total_count"], 250)
            self.assertEqual(payload_default["returned_count"], 50)
            self.assertTrue(payload_default["truncated"])
            self.assertEqual(list(payload_default["records"][0].keys()), ["symbol", "premium_pct", "buyer_seat"])
            self.assertEqual(list(payload_default["units"].keys()), ["symbol", "premium_pct", "buyer_seat"])
            self.assertEqual(captured_kwargs[-1]["required_fields"], ("premium_pct",))
            self.assertNotIn(secret_tok, txt_default)
            self.assertNotIn(str(ws), txt_default)
            self.assertNotIn(str(SOURCE_ROOT), txt_default)
            self.assertIn("[密钥已脱敏]", txt_default)
            self.assertIn("[本地路径已脱敏]", txt_default)

            # 2) Passing limit > 200 clamps cleanly to 200 with offset pagination
            r_cap = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_fetch_data",
                        "arguments": {
                            "dataset": "block_trades",
                            "trade_date": "2026-11-30",
                            "limit": 500,
                            "offset": 10,
                        },
                    },
                }
            )
            assert r_cap is not None and not r_cap["result"]["isError"]
            payload_cap = json.loads(r_cap["result"]["content"][0]["text"])
            self.assertEqual(payload_cap["limit"], 200)
            self.assertEqual(payload_cap["offset"], 10)
            self.assertEqual(payload_cap["returned_count"], 200)
            self.assertEqual(payload_cap["records"][0]["symbol"], "600010.SH")
            self.assertTrue(payload_cap["truncated"])

            # 3) include_seats & shape forwarded cleanly for dragon_tiger; error messages sanitized
            r_dt = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "quant_fetch_data",
                        "arguments": {
                            "dataset": "dragon_tiger",
                            "shape": "by_symbol",
                            "symbol": "300843.SZ",
                            "trade_date": "2026-11-30",
                            "include_seats": True,
                        },
                    },
                }
            )
            assert r_dt is not None and not r_dt["result"]["isError"]
            self.assertTrue(captured_kwargs[-1]["include_seats"])

    def test_cli_data_fetch_json_and_text_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "cli_fetch_ws"
            init_workspace(ws)

            def fake_fetch(dataset: str, _s: Settings, **kwargs) -> DataResult:
                return DataResult(
                    dataset=dataset,
                    source="eastmoney",
                    endpoint="/mock",
                    requested_at=datetime(2026, 11, 30, 16, 0, tzinfo=SHANGHAI),
                    units={"trade_date": "text", "total_net_buy": "HKD"},
                    records=[
                        {"trade_date": "2026-11-28", "total_net_buy": 1.0e9},
                        {"trade_date": "2026-11-30", "total_net_buy": 5.2e9},
                    ],
                )

            with patch("entry.workspace.data_fetch", side_effect=fake_fetch):
                buf_json = io.StringIO()
                with patch("sys.stdout", buf_json):
                    rc1 = cli_main([
                        "--root", str(ws), "data", "fetch", "southbound_flow",
                        "--start", "2026-11-26", "--end", "2026-11-30",
                        "--fields", "trade_date,total_net_buy", "--limit", "1", "--json",
                    ])
                self.assertEqual(rc1, 0)
                j_out = json.loads(buf_json.getvalue())
                self.assertEqual(j_out["dataset"], "southbound_flow")
                self.assertEqual(j_out["shape"], "range")
                self.assertEqual(j_out["total_count"], 2)
                self.assertEqual(j_out["returned_count"], 1)
                self.assertTrue(j_out["truncated"])
                self.assertEqual(j_out["units"], {"trade_date": "text", "total_net_buy": "HKD"})

                buf_txt = io.StringIO()
                with patch("sys.stdout", buf_txt):
                    rc2 = cli_main([
                        "--root", str(ws), "data", "fetch", "dragon_tiger",
                        "--trade-date", "2026-11-30", "--no-include-seats",
                    ])
                self.assertEqual(rc2, 0)
                txt_out = buf_txt.getvalue()
                self.assertIn("数据查询：", txt_out)
                self.assertIn("dragon_tiger", txt_out)
                self.assertIn("eastmoney", txt_out)

            err_buf = io.StringIO()
            with patch("sys.stderr", err_buf):
                rc_bad = cli_main(["--root", str(ws), "data", "fetch", "bad_dataset"])
            self.assertEqual(rc_bad, 1)
            self.assertIn("错误:", err_buf.getvalue())


class EntryIsolationTests(unittest.TestCase):
    def test_import_entry_does_not_load_polars(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, entry, data; "
                    "assert 'polars' not in sys.modules; "
                    "assert 'baostock' not in sys.modules; "
                    "assert 'pandas' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_scheduled_confirm_earliest_time_guardrail_skips_without_claim_or_rejected_orders(self) -> None:
        from entry.scheduler import earliest_datetime_for

        self.assertEqual(WINDOW_SPECS["post_auction_0926"]["earliest_time"], (9, 25))
        self.assertEqual(WINDOW_SPECS["pre_open_auction"]["earliest_time"], (9, 15))
        self.assertEqual(WINDOW_SPECS["pre_close_1450"]["earliest_time"], (14, 40))
        self.assertEqual(
            earliest_datetime_for("2026-11-26", "post_auction_0926"),
            datetime(2026, 11, 26, 9, 25, tzinfo=SHANGHAI),
        )

        def _make_early_strategy(sid: str, confirm_window: str):
            meta = {
                "id": sid,
                "name": f"早触发护栏测试 {sid}",
                "version": "1.0.0",
                "visibility": "public",
                "schedule": {"draft": "post_close", "confirm": confirm_window},
                "factors": (),
                "datasets": ("stock_list", "realtime_quote"),
                "uses_ai_evidence": False,
                "params": {"single_weight_pct": 20.0},
                "description": "测试定时早触发保护",
            }

            def screen_fn(ctx, params) -> PlanResult:
                ts = datetime(2026, 11, 25, 16, 15, tzinfo=SHANGHAI)
                chk = CheckEvidence("初选", "passed", 1, ">=1", "count", "通过", "stub", ts)
                return PlanResult(
                    strategy_id=meta["id"],
                    strategy_name=meta["name"],
                    strategy_version=meta["version"],
                    strategy_sha256="e" * 64,
                    stage="draft",
                    as_of_date=ctx.as_of_date,
                    generated_at=ts,
                    params=dict(params),
                    universe_count=1,
                    candidates=[
                        CandidateItem(
                            symbol="600000.SH",
                            name="浦发银行",
                            action="consider",
                            score=90.0,
                            summary="初选入选",
                            checks=(chk,),
                            entry_condition="<=11.0",
                            max_entry_price=11.0,
                            target_weight_pct=20.0,
                            exit_rules=("-5%止损",),
                            reference_price=10.0,
                        )
                    ],
                    rejected_summary=[],
                    data_sources={"stock_list": "stub"},
                )

            def confirm_fn(ctx, draft_plan, params) -> PlanResult:
                ts = datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI)
                chk = CheckEvidence("复核", "passed", 10.2, "<=11.0", "CNY/share", "通过", "stub", ts)
                return PlanResult(
                    strategy_id=meta["id"],
                    strategy_name=meta["name"],
                    strategy_version=meta["version"],
                    strategy_sha256="e" * 64,
                    stage="confirm",
                    as_of_date=ctx.as_of_date,
                    generated_at=ts,
                    params=dict(params),
                    universe_count=1,
                    candidates=[
                        CandidateItem(
                            symbol="600000.SH",
                            name="浦发银行",
                            action="consider",
                            score=90.0,
                            summary="竞价通过",
                            checks=(chk,),
                            entry_condition="<=11.0",
                            max_entry_price=11.0,
                            target_weight_pct=20.0,
                            exit_rules=("-5%止损",),
                            reference_price=10.2,
                        )
                    ],
                    rejected_summary=[],
                    data_sources={"realtime_quote": "stub"},
                    source_draft_date=draft_plan.as_of_date,
                )

            return validate_strategy(
                meta,
                screen_post_close=screen_fn,
                confirm_before_trade=confirm_fn,
                check_exit=lambda ctx, positions, params: [],
            )

        reg = StrategyRegistry()
        reg.register(_make_early_strategy("strat_early_guard", "post_auction_0926"))
        reg.register(_make_early_strategy("strat_close_guard", "pre_close_1450"))

        fetch_calls: list[str] = []

        def guard_fetcher(dataset: str, _s: Settings, **kwargs) -> DataResult:
            fetch_calls.append(dataset)
            now_ts = datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI)
            if dataset == "trade_calendar":
                return DataResult(
                    dataset=dataset,
                    source="stub",
                    endpoint="cal",
                    requested_at=now_ts,
                    records=[{"trade_date": "2026-11-25"}, {"trade_date": "2026-11-26"}],
                )
            if dataset == "stock_list":
                return DataResult(
                    dataset=dataset,
                    source="stub",
                    endpoint="list",
                    requested_at=now_ts,
                    records=[{"symbol": "600000.SH", "name": "浦发银行"}],
                )
            if dataset == "realtime_quote":
                return DataResult(
                    dataset=dataset,
                    source="stub",
                    endpoint="quote",
                    requested_at=now_ts,
                    records=[
                        {
                            "symbol": "600000.SH",
                            "name": "浦发银行",
                            "last": 10.2,
                            "prev_close": 10.0,
                            "limit_up": 11.0,
                            "limit_down": 9.0,
                            "suspended": False,
                        }
                    ],
                )
            raise AssertionError(f"unexpected dataset: {dataset}")

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "early_guard_ws"
            init_workspace(ws)
            settings = load_settings(ws)

            for sid in ("strat_early_guard", "strat_close_guard"):
                execute_account_init(settings, sid, initial_cash_yuan=500_000, trading_day="2026-11-25", strategy_registry=reg)
                execute_draft(
                    settings,
                    sid,
                    "2026-11-25",
                    strategy_registry=reg,
                    fetcher=guard_fetcher,
                    now=datetime(2026, 11, 25, 16, 15, tzinfo=SHANGHAI),
                )

            # 1) 09:11 定时早触发 post_auction_0926（earliest_time=09:25）：不认领、不拉数、不写 order_rejected
            fetch_calls.clear()
            early_res = execute_confirm(
                settings,
                "strat_early_guard",
                "2026-11-26",
                scheduled=True,
                auto_sim=True,
                strategy_registry=reg,
                fetcher=guard_fetcher,
                now=datetime(2026, 11, 26, 9, 11, tzinfo=SHANGHAI),
            )
            self.assertTrue(early_res["skipped"])
            self.assertFalse(early_res["claimed"])
            self.assertEqual(early_res["stage"], "confirm")
            self.assertIn("早于窗口最早执行时间", early_res["reason"])
            self.assertEqual(fetch_calls, [])
            self.assertIsNone(get_claim(settings, "strat_early_guard", "1.0.0", "2026-11-26", "confirm"))
            events_after_early = load_account_events(settings, "strat_early_guard", "1.0.0")
            self.assertEqual([ev for ev in events_after_early if ev.event_type == "order_rejected"], [])
            self.assertEqual(len(list_runs(settings, strategy_id="strat_early_guard", stage="confirm")), 0)

            # 2) 14:35 定时早触发 pre_close_1450（earliest_time=14:40）：同样跳过且不认领
            early_close = execute_confirm(
                settings,
                "strat_close_guard",
                "2026-11-26",
                scheduled=True,
                auto_sim=True,
                strategy_registry=reg,
                fetcher=guard_fetcher,
                now=datetime(2026, 11, 26, 14, 35, tzinfo=SHANGHAI),
            )
            self.assertTrue(early_close["skipped"])
            self.assertFalse(early_close["claimed"])
            self.assertIsNone(get_claim(settings, "strat_close_guard", "1.0.0", "2026-11-26", "confirm"))

            # 3) 当日 09:26 到达窗口后再次定时触发，正常认领并成交（防重认领未被早触发烧掉）
            on_time = execute_confirm(
                settings,
                "strat_early_guard",
                "2026-11-26",
                scheduled=True,
                auto_sim=True,
                strategy_registry=reg,
                fetcher=guard_fetcher,
                now=datetime(2026, 11, 26, 9, 26, tzinfo=SHANGHAI),
            )
            self.assertFalse(on_time["skipped"])
            self.assertTrue(on_time["claimed"])
            self.assertEqual(on_time["sim"]["filled_count"], 1)
            claim = get_claim(settings, "strat_early_guard", "1.0.0", "2026-11-26", "confirm")
            self.assertIsNotNone(claim)
            assert claim is not None
            self.assertEqual(claim.status, "completed")

            # 4) 非定时手动复核（scheduled=False）在 09:11 不受早触发护栏阻断
            manual_early = execute_confirm(
                settings,
                "strat_close_guard",
                "2026-11-26",
                scheduled=False,
                auto_sim=False,
                strategy_registry=reg,
                fetcher=guard_fetcher,
                now=datetime(2026, 11, 26, 9, 11, tzinfo=SHANGHAI),
            )
            self.assertFalse(manual_early["skipped"])
            self.assertFalse(manual_early["claimed"])

            # 5) retrospective=True 即使 scheduled=True 且时刻早于 earliest_time 也不受阻断
            retro_res = execute_confirm(
                settings,
                "strat_close_guard",
                "2026-11-26",
                scheduled=True,
                retrospective=True,
                auto_sim=False,
                strategy_registry=reg,
                fetcher=guard_fetcher,
                now=datetime(2026, 11, 26, 9, 11, tzinfo=SHANGHAI),
            )
            self.assertFalse(retro_res["skipped"])
            self.assertTrue(retro_res["claimed"])

            # 6) 历史补跑（as_of_date != today）即使 scheduled=True 且当前时刻早于 earliest_time 也不受阻断
            reg.register(_make_early_strategy("strat_hist_guard", "post_auction_0926"))
            execute_draft(
                settings,
                "strat_hist_guard",
                "2026-11-25",
                strategy_registry=reg,
                fetcher=guard_fetcher,
                now=datetime(2026, 11, 25, 16, 15, tzinfo=SHANGHAI),
            )
            hist_res = execute_confirm(
                settings,
                "strat_hist_guard",
                "2026-11-26",
                scheduled=True,
                auto_sim=False,
                strategy_registry=reg,
                fetcher=guard_fetcher,
                now=datetime(2026, 11, 27, 9, 11, tzinfo=SHANGHAI),
            )
            self.assertFalse(hist_res["skipped"])
            self.assertTrue(hist_res["claimed"])
            self.assertTrue(hist_res["retrospective"])


if __name__ == "__main__":
    unittest.main()
