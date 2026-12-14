"""Telegram 纯标准库推送（UTF-16 <= 4096 精确分片、message_thread_id）与本地长轮询适配器。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import json
from typing import Any, Callable, Iterable

from core.config import Settings
from core.market import SHANGHAI
from data.http import SourceError, decode_json, fetch, resolve_service_endpoint
from entry.channels.contracts import (
    ChannelError,
    DispatchResult,
    get_telegram_credentials,
    guard_outbound_text,
    make_target_fp,
    sanitize_channel_text,
)
from entry.channels.dedup import (
    claim_dispatch,
    compute_content_sha256,
    mark_dispatch_failed,
    mark_dispatch_sent,
)

_DEFAULT_TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_API_BASE = _DEFAULT_TELEGRAM_API_BASE
TELEGRAM_MAX_UTF16_UNITS = 4096


def _resolve_telegram_base(settings: Settings | None) -> str:
    return resolve_service_endpoint(
        "telegram",
        "TELEGRAM_API_BASE_URL",
        TELEGRAM_API_BASE,
        _DEFAULT_TELEGRAM_API_BASE,
        settings=settings,
    )


def utf16_len(text: str) -> int:
    """精确计算字符串的 UTF-16 code unit 长度（BMP=1，Emoji 等增补平面字符=2）。"""
    return len(text.encode("utf-16-le")) // 2


def _take_utf16_prefix(text: str, max_units: int) -> int:
    """返回满足 utf16_len(text[:idx]) <= max_units 的最大字符切分索引（绝不拆断代理对）。"""
    units = 0
    idx = 0
    for ch in text:
        ch_units = 2 if ord(ch) > 0xFFFF else 1
        if units + ch_units > max_units:
            break
        units += ch_units
        idx += 1
    return idx


def split_telegram_utf16(text: str, max_units: int = TELEGRAM_MAX_UTF16_UNITS) -> list[str]:
    """按 Telegram UTF-16 code unit <= 4096 精确分片，优先在段落/换行处断开且绝不丢失字符。"""
    if isinstance(max_units, bool) or not isinstance(max_units, int) or max_units < 2:
        raise ValueError(f"max_units 必须为 >= 2 的整数: {max_units!r}")
    if not text:
        return []
    if utf16_len(text) <= max_units:
        return [text]

    chunks: list[str] = []
    remaining = text
    while remaining:
        if utf16_len(remaining) <= max_units:
            chunks.append(remaining)
            break
        hard_idx = _take_utf16_prefix(remaining, max_units)
        if hard_idx <= 0:
            raise ValueError("单字符超出 UTF-16 分片上限")
        window = remaining[:hard_idx]
        # 优先在较靠后的段落、换行或空格处优雅切分
        cut_idx = hard_idx
        min_natural = max(1, hard_idx // 2)
        for sep in ("\n\n", "\n", " "):
            pos = window.rfind(sep)
            if pos >= min_natural:
                cut_idx = pos + len(sep)
                break
        part = remaining[:cut_idx]
        remaining = remaining[cut_idx:]
        if part:
            chunks.append(part)
    return chunks


@dataclass(frozen=True)
class TelegramIncomingMessage:
    """经 getUpdates 接收并标准化后的 Telegram 消息。"""

    update_id: int
    chat_id: str
    text: str
    user_id: str | None = None
    username: str | None = None
    message_thread_id: int | None = None
    sent_at: datetime | None = None


def send_telegram_message(
    settings: Settings | None,
    text: str,
    *,
    chat_id: str | int | None = None,
    message_thread_id: int | None = None,
    parse_mode: str | None = None,
    trading_day: str | date | None = None,
    stage: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    enforce_allowlist: bool = True,
    reject_raw_leaks: bool = False,
    forbidden_literals: Iterable[str] = (),
    max_units: int = TELEGRAM_MAX_UTF16_UNITS,
    bot_token: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    now: datetime | None = None,
) -> DispatchResult:
    """向 Telegram 发送消息（强制零泄漏脱敏、UTF-16 <= 4096 精确分片、可选 SQLite 幂等防重）。"""
    cfg = get_telegram_credentials(settings)
    token = (bot_token.strip() if isinstance(bot_token, str) and bot_token.strip() else cfg["bot_token"])
    target_chat = str(chat_id).strip() if chat_id is not None and str(chat_id).strip() else cfg["chat_id"]
    thread_id = message_thread_id if message_thread_id is not None else cfg["message_thread_id"]
    mode = parse_mode if parse_mode is not None else cfg["parse_mode"]
    allowed = cfg["allowed_chat_ids"]
    extra_secrets = tuple(s for s in (token,) if s)

    target_fp = make_target_fp("telegram", f"{target_chat or 'unconfigured'}:{thread_id or ''}")
    day_str = trading_day.isoformat() if isinstance(trading_day, date) else trading_day

    if not token:
        return DispatchResult(
            channel="telegram",
            target_fp=target_fp,
            status="unavailable",
            trading_day=day_str,
            stage=stage,
            error="缺少凭据 TELEGRAM_BOT_TOKEN",
        )
    if not target_chat:
        return DispatchResult(
            channel="telegram",
            target_fp=target_fp,
            status="unavailable",
            trading_day=day_str,
            stage=stage,
            error="缺少目标 chat_id（请配置 channels.telegram.chat_id 或 TELEGRAM_CHAT_ID）",
        )
    if enforce_allowlist and allowed and target_chat not in allowed:
        return DispatchResult(
            channel="telegram",
            target_fp=target_fp,
            status="failed",
            trading_day=day_str,
            stage=stage,
            error="目标 chat_id 不在允许白名单 allowed_chat_ids 内，已拒绝发送",
        )

    # 强制零泄漏脱敏闸门（检出泄漏立即抛 ChannelLeakError，绝不发请求也不占防重槽位）
    clean_text = guard_outbound_text(
        text,
        settings,
        extra_secrets=extra_secrets,
        forbidden_literals=forbidden_literals,
        reject_raw_leaks=reject_raw_leaks,
    )
    chunks = split_telegram_utf16(clean_text, max_units=max_units)
    content_hash = compute_content_sha256(clean_text)

    use_dedup = bool(settings is not None and trading_day is not None and stage)
    claimed = False
    if use_dedup:
        assert settings is not None and trading_day is not None and stage is not None
        acquired, existing = claim_dispatch(
            settings,
            trading_day=trading_day,
            stage=stage,
            channel="telegram",
            target_fp=target_fp,
            content_sha256=content_hash,
            dry_run=dry_run,
            force=force,
            now=now,
        )
        if not acquired:
            status_desc = existing.status if existing else "existing"
            return DispatchResult(
                channel="telegram",
                target_fp=target_fp,
                status="skipped_duplicate",
                trading_day=day_str,
                stage=stage,
                content_sha256=content_hash,
                message=f"防重账本已存在记录（状态={status_desc}），跳过重复推送",
                dedup_claimed=False,
            )
        claimed = not dry_run

    if dry_run:
        return DispatchResult(
            channel="telegram",
            target_fp=target_fp,
            status="dry_run",
            trading_day=day_str,
            stage=stage,
            chunks_sent=len(chunks),
            content_sha256=content_hash,
            message=f"dry_run 预检通过（将发送 {len(chunks)} 片，未实际发出）",
            dedup_claimed=False,
        )

    http_fn = http or fetch
    api_base = _resolve_telegram_base(settings)
    url = f"{api_base}/bot{token}/sendMessage"
    sent_count = 0
    try:
        for chunk in chunks:
            body_obj: dict[str, Any] = {
                "chat_id": target_chat,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            if thread_id is not None:
                body_obj["message_thread_id"] = int(thread_id)
            if mode:
                body_obj["parse_mode"] = mode
            raw, _ = http_fn(
                url,
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                body=json.dumps(body_obj, ensure_ascii=False).encode("utf-8"),
            )
            payload = decode_json(raw)
            if not isinstance(payload, dict) or payload.get("ok") is not True:
                desc = payload.get("description") if isinstance(payload, dict) else "响应结构无效"
                err_code = payload.get("error_code") if isinstance(payload, dict) else None
                raise ChannelError(f"Telegram sendMessage 返回失败 (error_code={err_code}): {desc}")
            sent_count += 1
    except Exception as exc:
        safe_err = sanitize_channel_text(
            f"{type(exc).__name__}: {exc}",
            settings,
            extra_secrets=extra_secrets,
        )
        if claimed and settings is not None and trading_day is not None and stage is not None:
            mark_dispatch_failed(
                settings,
                trading_day=trading_day,
                stage=stage,
                channel="telegram",
                target_fp=target_fp,
                error_message=safe_err,
                now=now,
            )
        return DispatchResult(
            channel="telegram",
            target_fp=target_fp,
            status="failed",
            trading_day=day_str,
            stage=stage,
            chunks_sent=sent_count,
            content_sha256=content_hash,
            error=safe_err,
            dedup_claimed=claimed,
        )

    if claimed and settings is not None and trading_day is not None and stage is not None:
        mark_dispatch_sent(
            settings,
            trading_day=trading_day,
            stage=stage,
            channel="telegram",
            target_fp=target_fp,
            detail=f"sent_chunks={sent_count}",
            now=now,
        )

    return DispatchResult(
        channel="telegram",
        target_fp=target_fp,
        status="sent",
        trading_day=day_str,
        stage=stage,
        chunks_sent=sent_count,
        content_sha256=content_hash,
        message=f"Telegram 推送成功（共 {sent_count} 片）",
        dedup_claimed=claimed,
    )


def get_telegram_updates(
    settings: Settings | None,
    *,
    offset: int | None = None,
    timeout: int = 15,
    limit: int = 50,
    allowed_chat_ids: Iterable[str | int] | None = None,
    bot_token: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
) -> tuple[list[TelegramIncomingMessage], list[dict[str, Any]], int | None]:
    """纯标准库长轮询 Telegram `getUpdates`（免公网 Webhook），硬校验 allowed_chat_ids 白名单。

    返回 `(已授权消息列表, 被白名单拦截摘要列表, next_offset)`。
    """
    cfg = get_telegram_credentials(settings)
    token = (bot_token.strip() if isinstance(bot_token, str) and bot_token.strip() else cfg["bot_token"])
    if not token:
        raise ChannelError("缺少凭据 TELEGRAM_BOT_TOKEN，无法执行 getUpdates 长轮询")

    allow_set = (
        {str(cid).strip() for cid in allowed_chat_ids if str(cid).strip()}
        if allowed_chat_ids is not None
        else set(cfg["allowed_chat_ids"])
    )
    extra_secrets = (token,)
    http_fn = http or fetch

    req_body: dict[str, Any] = {
        "timeout": max(0, min(int(timeout), 60)),
        "limit": max(1, min(int(limit), 100)),
        "allowed_updates": ["message"],
    }
    if offset is not None:
        req_body["offset"] = int(offset)

    api_base = _resolve_telegram_base(settings)
    url = f"{api_base}/bot{token}/getUpdates"
    try:
        raw, _ = http_fn(
            url,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            body=json.dumps(req_body, ensure_ascii=False).encode("utf-8"),
            timeout=max(10.0, float(req_body["timeout"]) + 10.0),
        )
        payload = decode_json(raw)
    except SourceError as exc:
        safe_msg = sanitize_channel_text(exc.message, settings, extra_secrets=extra_secrets)
        raise ChannelError(f"Telegram getUpdates 请求失败 ({exc.code}): {safe_msg}") from None

    if not isinstance(payload, dict) or payload.get("ok") is not True or not isinstance(payload.get("result"), list):
        safe_desc = sanitize_channel_text(
            str(payload.get("description") if isinstance(payload, dict) else "响应结构无效"),
            settings,
            extra_secrets=extra_secrets,
        )
        raise ChannelError(f"Telegram getUpdates 返回失败: {safe_desc}")

    authorized: list[TelegramIncomingMessage] = []
    blocked: list[dict[str, Any]] = []
    next_offset: int | None = offset

    for upd in payload["result"]:
        if not isinstance(upd, dict):
            continue
        raw_uid = upd.get("update_id")
        if isinstance(raw_uid, int) and not isinstance(raw_uid, bool):
            next_offset = max(next_offset or 0, raw_uid + 1)
        else:
            continue
        msg = upd.get("message")
        if not isinstance(msg, dict):
            continue
        text = msg.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        chat = msg.get("chat") if isinstance(msg.get("chat"), dict) else {}
        raw_cid = chat.get("id")
        if raw_cid is None:
            continue
        cid = str(raw_cid).strip()

        # 硬白名单拦截（默认 fail-closed：白名单为空时拒绝所有会话）
        if not allow_set or cid not in allow_set:
            blocked.append(
                {
                    "update_id": raw_uid,
                    "chat_fp": make_target_fp("telegram", cid),
                    "reason": "未在 allowed_chat_ids 白名单中，已拦截" if allow_set else "未配置 allowed_chat_ids 白名单，默认拒绝",
                }
            )
            continue

        sender = msg.get("from") if isinstance(msg.get("from"), dict) else {}
        raw_date = msg.get("date")
        sent_at = (
            datetime.fromtimestamp(int(raw_date), tz=SHANGHAI)
            if isinstance(raw_date, int) and not isinstance(raw_date, bool)
            else None
        )
        raw_tid = msg.get("message_thread_id")
        tid = int(raw_tid) if isinstance(raw_tid, int) and not isinstance(raw_tid, bool) else None
        authorized.append(
            TelegramIncomingMessage(
                update_id=raw_uid,
                chat_id=cid,
                text=text.strip(),
                user_id=str(sender["id"]) if sender.get("id") is not None else None,
                username=str(sender["username"]) if sender.get("username") else None,
                message_thread_id=tid,
                sent_at=sent_at,
            )
        )

    return authorized, blocked, next_offset
