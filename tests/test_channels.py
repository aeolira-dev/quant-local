"""entry/channels/ 多渠道推送、防重账本、脱敏闸门与对话桥单元测试（全离线 mock + 隔离检查）。"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

from core.config import load_settings
from core.market import SHANGHAI
from core.models import DataResult
from entry.channels import (
    TELEGRAM_MAX_UTF16_UNITS,
    WECOM_WEBHOOK_MAX_UTF8_BYTES,
    ChannelLeakError,
    channels_doctor,
    claim_dispatch,
    clear_wecom_token_cache,
    compute_content_sha256,
    find_channel_leaks,
    get_dispatch_claim,
    get_telegram_updates,
    guard_outbound_text,
    handle_bridge_command,
    list_dispatch_claims,
    mark_dispatch_failed,
    mark_dispatch_sent,
    poll_and_dispatch_telegram,
    sanitize_channel_text,
    send_apprise_notification,
    send_telegram_message,
    send_wecom_app_message,
    send_wecom_webhook,
    split_telegram_utf16,
    split_utf8_bytes,
    utf16_len,
    utf8_len,
)
from entry.workspace import execute_account_init, init_workspace
from news import NewsItem, score_item_sentiment, upsert_news_items


def _json_bytes(obj: object) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _trading_dates(start: date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _make_demo_fetcher(dates: list[str], next_day: str):
    def _bars(sym: str, p0: float, p1: float):
        rows = []
        for idx, d in enumerate(dates):
            px = p0 if idx < len(dates) - 1 else p1
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "volume": 2e8 / px,
                    "amount": 2e8,
                    "adj_factor": 1.0,
                }
            )
        return rows

    all_bars = (
        _bars("600000.SH", 10.0, 11.2)
        + _bars("000001.SZ", 10.0, 10.9)
        + [{"symbol": "600000.SH", "trade_date": next_day, "open": 11.25, "low": 11.15, "close": 11.3, "adj_factor": 1.0}]
    )

    def fetcher(dataset: str, _settings, **kwargs) -> DataResult:
        now_dt = datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)
        if dataset == "stock_list":
            return DataResult(
                dataset="stock_list",
                source="fuyao",
                endpoint="/list",
                requested_at=now_dt,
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
                requested_at=now_dt,
                records=all_bars,
            )
        if dataset == "realtime_quote":
            return DataResult(
                dataset="realtime_quote",
                source="tencent",
                endpoint="/qt",
                requested_at=now_dt,
                as_of=now_dt,
                records=[
                    {"symbol": "600000.SH", "last": 11.25, "prev_close": 11.20, "limit_up": 12.32, "limit_down": 10.08},
                    {"symbol": "000001.SZ", "last": 10.95, "prev_close": 10.90, "limit_up": 11.99, "limit_down": 9.81},
                ],
            )
        raise AssertionError(f"unexpected dataset: {dataset}")

    return fetcher


class ContractsAndSanitizeGateTests(unittest.TestCase):
    def test_channels_doctor_zero_secrets_and_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            (ws / "config.toml").write_text(
                (ws / "config.toml").read_text(encoding="utf-8")
                + '\n[channels.telegram]\nchat_id = "12345678"\nmessage_thread_id = 42\nallowed_chat_ids = ["12345678"]\n',
                encoding="utf-8",
            )
            (ws / ".env").write_text(
                "TELEGRAM_BOT_TOKEN=987654321:AAH_SUPER_SECRET_BOT_TOKEN_XYZ\n"
                "WECOM_WEBHOOK_KEY=wecom_secret_key_999888\n"
                "APPRISE_URLS=tgram://987654321:AAH_SUPER_SECRET_BOT_TOKEN_XYZ/12345678,wecombot://wecom_secret_key_999888\n",
                encoding="utf-8",
            )
            settings = load_settings(ws)
            doc = channels_doctor(settings)
            dumped = json.dumps(doc, ensure_ascii=False)

            self.assertTrue(doc["channels"]["telegram"]["ready"])
            self.assertTrue(doc["channels"]["telegram"]["bridge_ready"])
            self.assertTrue(doc["channels"]["wecom"]["webhook_ready"])
            self.assertEqual(doc["channels"]["apprise"]["urls_count"], 2)
            # 绝不暴露任何明文 token / webhook key / Apprise URL / chat_id
            for forbidden in (
                "AAH_SUPER_SECRET_BOT_TOKEN_XYZ",
                "wecom_secret_key_999888",
                "tgram://",
                "wecombot://",
                "12345678",
            ):
                self.assertNotIn(forbidden, dumped)

    def test_channel_sanitization_and_mandatory_leak_gate_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            (ws / ".env").write_text("TELEGRAM_BOT_TOKEN=11223344:AAH_PRIVATE_TG_TOK_0001\n", encoding="utf-8")
            settings = load_settings(ws)

            dirty = (
                f"路径 {ws / 'runs'} 报错："
                "https://api.telegram.org/bot11223344:AAH_PRIVATE_TG_TOK_0001/sendMessage "
                "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=abc123456789 "
                "access_token=TOK_XYZ_999888 secret=MY_CORP_SECRET_777 "
                "tgram://11223344:AAH_PRIVATE_TG_TOK_0001/999 wecombot://abc123456789"
            )
            cleaned = sanitize_channel_text(dirty, settings)
            for secret in (
                "AAH_PRIVATE_TG_TOK_0001",
                "abc123456789",
                "TOK_XYZ_999888",
                "MY_CORP_SECRET_777",
                str(ws),
            ):
                self.assertNotIn(secret, cleaned)
            self.assertEqual(find_channel_leaks(cleaned, settings), [])

            # 当脱敏后仍触发泄漏检测（如账本绝对金额字段 equity_cents 或显式 forbidden_literals），立即中止并抛 ChannelLeakError
            with self.assertRaises(ChannelLeakError):
                guard_outbound_text("账户摘要：equity_cents=100000000", settings)

            with self.assertRaises(ChannelLeakError):
                guard_outbound_text("策略私密参数 MY_PRIVATE_ALGO_SIGNAL", settings, forbidden_literals=("MY_PRIVATE_ALGO_SIGNAL",))

            # reject_raw_leaks=True 时原文含凭据直接中止
            with self.assertRaises(ChannelLeakError):
                guard_outbound_text("泄漏 tgram://123456:ABCDEF1234567890/999", settings, reject_raw_leaks=True)


class SqliteDispatchDedupTests(unittest.TestCase):
    def test_dedup_dry_run_failure_retention_and_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            settings = load_settings(ws)
            digest = compute_content_sha256("日报内容")

            # 1) dry_run 不写入账本也不阻塞后续真实推送
            ok_dry, existing_dry = claim_dispatch(
                settings,
                trading_day="2026-11-26",
                stage="post_close",
                channel="telegram",
                target_fp="telegram:abc",
                content_sha256=digest,
                dry_run=True,
            )
            self.assertTrue(ok_dry)
            self.assertIsNone(existing_dry)
            self.assertIsNone(
                get_dispatch_claim(
                    settings, trading_day="2026-11-26", stage="post_close", channel="telegram", target_fp="telegram:abc"
                )
            )

            # 2) 首次真实认领 -> pending -> 标记 failed -> 保留 failed 状态防止定时重试轰炸
            ok1, rec1 = claim_dispatch(
                settings,
                trading_day="2026-11-26",
                stage="post_close",
                channel="telegram",
                target_fp="telegram:abc",
                content_sha256=digest,
            )
            self.assertTrue(ok1)
            assert rec1 is not None and rec1.status == "pending"
            mark_dispatch_failed(
                settings,
                trading_day="2026-11-26",
                stage="post_close",
                channel="telegram",
                target_fp="telegram:abc",
                error_message="network timeout",
            )

            ok2, rec2 = claim_dispatch(
                settings,
                trading_day="2026-11-26",
                stage="post_close",
                channel="telegram",
                target_fp="telegram:abc",
                content_sha256=digest,
            )
            self.assertFalse(ok2)
            assert rec2 is not None and rec2.status == "failed"

            # 3) 显式 force=True 允许重推并递增 attempt_count
            ok3, rec3 = claim_dispatch(
                settings,
                trading_day="2026-11-26",
                stage="post_close",
                channel="telegram",
                target_fp="telegram:abc",
                content_sha256=digest,
                force=True,
            )
            self.assertTrue(ok3)
            assert rec3 is not None and rec3.attempt_count == 2 and rec3.status == "pending"
            mark_dispatch_sent(
                settings,
                trading_day="2026-11-26",
                stage="post_close",
                channel="telegram",
                target_fp="telegram:abc",
                detail="sent_chunks=1",
            )
            claims = list_dispatch_claims(settings, trading_day="2026-11-26")
            self.assertEqual(len(claims), 1)
            self.assertEqual(claims[0].status, "sent")


class TelegramWeComAppriseTests(unittest.TestCase):
    def test_telegram_utf16_chunking_send_dedup_and_whitelist(self) -> None:
        # 增补平面 Emoji 每个占 2 个 UTF-16 code unit
        emoji_text = ("🚀📈提醒\n" * 600) + ("🔥" * 500)
        self.assertGreater(utf16_len(emoji_text), TELEGRAM_MAX_UTF16_UNITS)
        chunks = split_telegram_utf16(emoji_text, max_units=TELEGRAM_MAX_UTF16_UNITS)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(utf16_len(chunk), TELEGRAM_MAX_UTF16_UNITS)
            # 确保未拆断代理对（可无损 UTF-8 编码）
            chunk.encode("utf-8")
        self.assertEqual("".join(chunks), emoji_text)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            (ws / "config.toml").write_text(
                (ws / "config.toml").read_text(encoding="utf-8")
                + '\n[channels.telegram]\nchat_id = "10001"\nmessage_thread_id = 7\nallowed_chat_ids = ["10001"]\n',
                encoding="utf-8",
            )
            (ws / ".env").write_text("TELEGRAM_BOT_TOKEN=12345678:AAH_TG_SECRET_TOKEN_XYZ99\n", encoding="utf-8")
            settings = load_settings(ws)

            sent_payloads: list[dict] = []

            def fake_http(url: str, **kwargs):
                body = json.loads(kwargs["body"].decode("utf-8"))
                sent_payloads.append(body)
                return _json_bytes({"ok": True, "result": {"message_id": len(sent_payloads)}}), datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)

            # 含泄漏字段 equity_cents 时在发起任何 HTTP 请求前中止
            with self.assertRaises(ChannelLeakError):
                send_telegram_message(settings, "报告 equity_cents=999", http=fake_http)
            self.assertEqual(len(sent_payloads), 0)

            # 目标 chat_id 不在白名单时拒绝发送
            denied = send_telegram_message(settings, "hello", chat_id="99999", http=fake_http)
            self.assertEqual(denied.status, "failed")
            self.assertEqual(len(sent_payloads), 0)

            # 正常分片发送（含 message_thread_id）+ 幂等防重
            res1 = send_telegram_message(
                settings,
                emoji_text,
                trading_day="2026-11-26",
                stage="post_close",
                http=fake_http,
            )
            self.assertEqual(res1.status, "sent")
            self.assertEqual(res1.chunks_sent, len(chunks))
            self.assertTrue(all(p["message_thread_id"] == 7 for p in sent_payloads))

            # 同日同阶段再次发送被 SQLite 防重拦下
            res2 = send_telegram_message(
                settings,
                emoji_text,
                trading_day="2026-11-26",
                stage="post_close",
                http=fake_http,
            )
            self.assertEqual(res2.status, "skipped_duplicate")
            self.assertEqual(len(sent_payloads), len(chunks))

            # getUpdates 白名单拦截
            def fake_updates_http(url: str, **kwargs):
                return (
                    _json_bytes(
                        {
                            "ok": True,
                            "result": [
                                {"update_id": 10, "message": {"chat": {"id": 99999}, "text": "/doctor"}},
                                {"update_id": 11, "message": {"chat": {"id": 10001}, "text": "/help", "message_thread_id": 7}},
                            ],
                        }
                    ),
                    datetime(2026, 11, 26, 16, 1, tzinfo=SHANGHAI),
                )

            authed, blocked, next_off = get_telegram_updates(settings, http=fake_updates_http)
            self.assertEqual(next_off, 12)
            self.assertEqual(len(blocked), 1)
            self.assertEqual(len(authed), 1)
            self.assertEqual(authed[0].chat_id, "10001")
            self.assertEqual(authed[0].message_thread_id, 7)

            # 白名单为空时 fail-closed 拒绝全部会话
            authed_empty, blocked_empty, _ = get_telegram_updates(settings, allowed_chat_ids=(), http=fake_updates_http)
            self.assertEqual(authed_empty, [])
            self.assertEqual(len(blocked_empty), 2)

    def test_wecom_utf8_byte_chunking_webhook_and_app_send(self) -> None:
        clear_wecom_token_cache()
        # 汉字 3 字节、Emoji 4 字节，总字节远超 4000 B
        cn_text = ("策略复盘摘要：平安银行满足条件🚀\n" * 160)
        self.assertGreater(utf8_len(cn_text), WECOM_WEBHOOK_MAX_UTF8_BYTES)
        chunks = split_utf8_bytes(cn_text, max_bytes=WECOM_WEBHOOK_MAX_UTF8_BYTES)
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(utf8_len(ch), WECOM_WEBHOOK_MAX_UTF8_BYTES)
        self.assertEqual("".join(chunks), cn_text)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            (ws / ".env").write_text(
                "WECOM_WEBHOOK_KEY=WK_SECRET_KEY_112233\n"
                "WECOM_CORP_ID=ww_corp_123456\n"
                "WECOM_AGENT_ID=1000002\n"
                "WECOM_SECRET=APP_SECRET_XYZ_9988\n",
                encoding="utf-8",
            )
            settings = load_settings(ws)

            # 1) Webhook errcode != 0 -> 失败且错误脱敏，且防重保留 failed
            def fake_fail_http(url: str, **kwargs):
                return _json_bytes({"errcode": 93000, "errmsg": "invalid key=WK_SECRET_KEY_112233"}), datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI)

            fail_res = send_wecom_webhook(
                settings,
                "测试消息",
                trading_day="2026-11-26",
                stage="post_close",
                http=fake_fail_http,
            )
            self.assertEqual(fail_res.status, "failed")
            self.assertNotIn("WK_SECRET_KEY_112233", fail_res.error or "")

            # 定时重试不重复轰炸
            retry_skip = send_wecom_webhook(
                settings,
                "测试消息",
                trading_day="2026-11-26",
                stage="post_close",
                http=fake_fail_http,
            )
            self.assertEqual(retry_skip.status, "skipped_duplicate")

            # 2) Webhook force=True 成功分片推送
            sent_wh: list[dict] = []

            def fake_ok_wh(url: str, **kwargs):
                sent_wh.append(json.loads(kwargs["body"].decode("utf-8")))
                return _json_bytes({"errcode": 0, "errmsg": "ok"}), datetime(2026, 11, 26, 16, 2, tzinfo=SHANGHAI)

            ok_wh = send_wecom_webhook(
                settings,
                cn_text,
                msgtype="markdown",
                trading_day="2026-11-26",
                stage="post_close",
                force=True,
                http=fake_ok_wh,
            )
            self.assertEqual(ok_wh.status, "sent")
            self.assertEqual(ok_wh.chunks_sent, len(chunks))
            self.assertEqual(sent_wh[0]["msgtype"], "markdown")

            # 3) 企业微信自建应用支持从 config.toml [channels.wecom].agent_id 回退读取，无需 .env 重复配置 WECOM_AGENT_ID
            (ws / "config.toml").write_text(
                (ws / "config.toml").read_text(encoding="utf-8")
                + '\n[channels.wecom]\nagent_id = 1000002\n',
                encoding="utf-8",
            )
            (ws / ".env").write_text(
                "WECOM_WEBHOOK_KEY=WK_SECRET_KEY_112233\n"
                "WECOM_CORP_ID=ww_corp_123456\n"
                "WECOM_SECRET=APP_SECRET_XYZ_9988\n",
                encoding="utf-8",
            )
            settings_cfg_agent = load_settings(ws)
            doc_cfg_agent = channels_doctor(settings_cfg_agent)
            self.assertTrue(doc_cfg_agent["channels"]["wecom"]["app_ready"])
            self.assertEqual(doc_cfg_agent["channels"]["wecom"]["app_missing_credentials"], [])

            app_calls: list[str] = []

            def fake_app_http(url: str, **kwargs):
                app_calls.append(url)
                if "gettoken" in url:
                    return (
                        _json_bytes({"errcode": 0, "errmsg": "ok", "access_token": "AT_SECRET_TOKEN_7766", "expires_in": 7200}),
                        datetime(2026, 11, 26, 16, 5, tzinfo=SHANGHAI),
                    )
                if "message/send" in url:
                    body = json.loads(kwargs["body"].decode("utf-8"))
                    self.assertEqual(body["agentid"], 1000002)
                    self.assertEqual(body["touser"], "@all")
                    return _json_bytes({"errcode": 0, "errmsg": "ok"}), datetime(2026, 11, 26, 16, 5, tzinfo=SHANGHAI)
                raise AssertionError(f"unexpected url: {url}")

            app_res = send_wecom_app_message(
                settings_cfg_agent,
                "自建应用盘后简报",
                trading_day="2026-11-26",
                stage="post_close",
                http=fake_app_http,
            )
            self.assertEqual(app_res.status, "sent")
            self.assertEqual(len(app_calls), 2)

    def test_apprise_missing_degradation_dry_run_and_mock_push(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            (ws / ".env").write_text(
                "APPRISE_URLS=tgram://123456:AAH_SECRET_999/10001,wecombot://wk_key_888999\n",
                encoding="utf-8",
            )
            settings = load_settings(ws)

            # 1) 未安装 apprise 时显式降级返回 unavailable 而不崩溃，也不占用防重名额
            def missing_loader(_name: str):
                raise ModuleNotFoundError("No module named 'apprise'")

            unavail = send_apprise_notification(
                settings,
                "今日复盘结论",
                title="量化简报",
                trading_day="2026-11-26",
                stage="post_close",
                module_loader=missing_loader,
            )
            self.assertEqual(unavail.status, "unavailable")
            self.assertEqual(unavail.extra["gap_code"], "CAPABILITY_UNAVAILABLE")
            self.assertFalse(unavail.dedup_claimed)

            # 2) dry_run 无需加载 apprise 即可预检
            dry = send_apprise_notification(
                settings,
                "今日复盘结论",
                title="量化简报",
                trading_day="2026-11-26",
                stage="post_close",
                dry_run=True,
            )
            self.assertEqual(dry.status, "dry_run")

            # 3) 注入 mock apprise 模块验证真实推送、脱敏与 SQLite 防重
            pushed: list[dict] = []

            class FakeApprise:
                def __init__(self) -> None:
                    self.urls: list[str] = []

                def add(self, url: str) -> bool:
                    self.urls.append(url)
                    return True

                def notify(self, *, body: str, title: str = "") -> bool:
                    pushed.append({"urls": list(self.urls), "title": title, "body": body})
                    return True

            fake_mod = types.SimpleNamespace(Apprise=FakeApprise)
            ok_res = send_apprise_notification(
                settings,
                f"来自 {ws} 的结论，URL tgram://123456:AAH_SECRET_999/10001 已屏蔽",
                title="量化简报",
                trading_day="2026-11-26",
                stage="post_close",
                module_loader=lambda _n: fake_mod,
            )
            self.assertEqual(ok_res.status, "sent")
            self.assertEqual(len(pushed), 1)
            self.assertNotIn("AAH_SECRET_999", pushed[0]["body"])
            self.assertNotIn(str(ws), pushed[0]["body"])

            # 二次推送命中 SQLite 防重
            dup_res = send_apprise_notification(
                settings,
                "今日复盘结论",
                title="量化简报",
                trading_day="2026-11-26",
                stage="post_close",
                module_loader=lambda _n: fake_mod,
            )
            self.assertEqual(dup_res.status, "skipped_duplicate")
            self.assertEqual(len(pushed), 1)


class ConversationalBridgeTests(unittest.TestCase):
    def test_bridge_command_routing_sanitization_and_poll_loop(self) -> None:
        dates = _trading_dates(date(2026, 10, 1), 21)
        draft_day = dates[-1]
        confirm_day = _trading_dates(date.fromisoformat(draft_day) + timedelta(days=1), 1)[0]
        fetcher = _make_demo_fetcher(dates, confirm_day)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            (ws / "config.toml").write_text(
                (ws / "config.toml").read_text(encoding="utf-8")
                + '\n[channels.telegram]\nchat_id = "8888"\nallowed_chat_ids = ["8888"]\n',
                encoding="utf-8",
            )
            (ws / ".env").write_text("TELEGRAM_BOT_TOKEN=55556666:AAH_BRIDGE_SECRET_8888\n", encoding="utf-8")
            settings = load_settings(ws)

            execute_account_init(settings, "demo_momentum_liquid", trading_day=draft_day)
            upsert_news_items(
                settings,
                [
                    score_item_sentiment(
                        NewsItem(
                            source="cninfo",
                            upstream_id="n_bridge_1",
                            category="announcement",
                            title="平安银行解除质押并业绩预增",
                            summary="平安银行解除质押并业绩预增",
                            symbols=("000001.SZ",),
                            published_at=datetime(2026, 11, 25, 0, 0, tzinfo=SHANGHAI),
                            received_at=datetime(2026, 11, 25, 16, 0, tzinfo=SHANGHAI),
                        )
                    )
                ],
            )

            # 未授权 chat_id 拦截
            unauth = handle_bridge_command(settings, "7777", "/strategies")
            self.assertFalse(unauth.authorized)
            self.assertFalse(unauth.ok)

            # /help, /doctor, /strategies, /accounts, /news, /draft, /runs, /confirm, /exit
            r_help = handle_bridge_command(settings, "8888", "/help@my_quant_bot")
            self.assertTrue(r_help.ok)
            self.assertIn("永远不执行实盘自动下单", r_help.reply_text)

            r_doc = handle_bridge_command(settings, "8888", "/doctor")
            self.assertTrue(r_doc.ok)
            self.assertIn("系统体检摘要", r_doc.reply_text)

            r_strat = handle_bridge_command(settings, "8888", "/strategies")
            self.assertTrue(r_strat.ok)
            self.assertIn("demo_momentum_liquid", r_strat.reply_text)

            r_acc = handle_bridge_command(settings, "8888", "/accounts")
            self.assertTrue(r_acc.ok)
            self.assertNotIn("equity_cents", r_acc.reply_text)
            self.assertNotIn("100000000", r_acc.reply_text)

            r_news = handle_bridge_command(settings, "8888", "/news 000001.SZ")
            self.assertTrue(r_news.ok)
            self.assertIn("平安银行解除质押并业绩预增", r_news.reply_text)

            r_draft = handle_bridge_command(
                settings, "8888", f"/draft demo_momentum_liquid {draft_day}", fetcher=fetcher
            )
            self.assertTrue(r_draft.ok, msg=r_draft.reply_text)
            self.assertIn("盘后初选完成", r_draft.reply_text)

            r_runs = handle_bridge_command(settings, "8888", "/runs 5")
            self.assertTrue(r_runs.ok)
            self.assertIn(draft_day, r_runs.reply_text)

            r_confirm = handle_bridge_command(
                settings, "8888", f"/confirm demo_momentum_liquid {confirm_day}", fetcher=fetcher
            )
            self.assertTrue(r_confirm.ok, msg=r_confirm.reply_text)
            self.assertIn("交易前复核完成", r_confirm.reply_text)

            r_exit = handle_bridge_command(
                settings, "8888", f"/exit demo_momentum_liquid {confirm_day}", fetcher=fetcher
            )
            self.assertTrue(r_exit.ok, msg=r_exit.reply_text)
            self.assertIn("持仓退出检查", r_exit.reply_text)

            # 校验全部回复均无路径或凭据泄漏
            for resp in (r_help, r_doc, r_strat, r_acc, r_news, r_draft, r_runs, r_confirm, r_exit):
                self.assertEqual(find_channel_leaks(resp.reply_text, settings), [])
                self.assertNotIn(str(ws), resp.reply_text)
                self.assertNotIn("AAH_BRIDGE_SECRET_8888", resp.reply_text)

            # 端到端 poll_and_dispatch_telegram 轮询分发
            sent_replies: list[dict] = []

            def fake_poll_http(url: str, **kwargs):
                if url.endswith("/getUpdates"):
                    return (
                        _json_bytes(
                            {
                                "ok": True,
                                "result": [
                                    {"update_id": 100, "message": {"chat": {"id": 9999}, "text": "/doctor"}},
                                    {"update_id": 101, "message": {"chat": {"id": 8888}, "text": "/strategies"}},
                                ],
                            }
                        ),
                        datetime(2026, 11, 26, 16, 10, tzinfo=SHANGHAI),
                    )
                if url.endswith("/sendMessage"):
                    body = json.loads(kwargs["body"].decode("utf-8"))
                    sent_replies.append(body)
                    return _json_bytes({"ok": True, "result": {"message_id": 1}}), datetime(2026, 11, 26, 16, 10, tzinfo=SHANGHAI)
                raise AssertionError(f"unexpected url: {url}")

            poll_res = poll_and_dispatch_telegram(settings, http=fake_poll_http)
            self.assertEqual(poll_res["next_offset"], 102)
            self.assertEqual(len(poll_res["blocked"]), 1)
            self.assertEqual(len(poll_res["handled"]), 1)
            self.assertEqual(poll_res["handled"][0]["send_status"], "sent")
            self.assertEqual(len(sent_replies), 1)
            self.assertIn("demo_momentum_liquid", sent_replies[0]["text"])


class ChannelsIsolationTests(unittest.TestCase):
    def test_import_entry_channels_loads_neither_polars_nor_apprise(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, entry.channels; assert 'polars' not in sys.modules; assert 'apprise' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
