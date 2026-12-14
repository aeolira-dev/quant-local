"""企业微信（WeCom）官方群机器人 Webhook 与自建应用消息适配器（纯标准库，严禁个人微信逆向）。"""

from __future__ import annotations

from datetime import date, datetime
import json
import time
from typing import Any, Callable, Iterable
from urllib.parse import urlencode

from core.config import Settings
from data.http import decode_json, fetch, resolve_service_endpoint
from entry.channels.contracts import (
    ChannelError,
    DispatchResult,
    extract_wecom_webhook_key,
    get_wecom_credentials,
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

_DEFAULT_WECOM_API_BASE = "https://qyapi.weixin.qq.com"
_DEFAULT_WECOM_WEBHOOK_URL = f"{_DEFAULT_WECOM_API_BASE}/cgi-bin/webhook/send"
_DEFAULT_WECOM_GETTOKEN_URL = f"{_DEFAULT_WECOM_API_BASE}/cgi-bin/gettoken"
_DEFAULT_WECOM_APP_SEND_URL = f"{_DEFAULT_WECOM_API_BASE}/cgi-bin/message/send"
WECOM_WEBHOOK_URL = _DEFAULT_WECOM_WEBHOOK_URL
WECOM_GETTOKEN_URL = _DEFAULT_WECOM_GETTOKEN_URL
WECOM_APP_SEND_URL = _DEFAULT_WECOM_APP_SEND_URL


def _resolve_wecom_endpoint(
    settings: Settings | None,
    current_url: str,
    official_url: str,
    path_suffix: str,
) -> str:
    if current_url != official_url:
        return current_url
    base = resolve_service_endpoint(
        "wecom",
        "WECOM_API_BASE_URL",
        _DEFAULT_WECOM_API_BASE,
        _DEFAULT_WECOM_API_BASE,
        settings=settings,
    )
    return f"{base}{path_suffix}"

WECOM_WEBHOOK_MAX_UTF8_BYTES = 4000
WECOM_APP_MAX_UTF8_BYTES = 2000

_APP_TOKEN_CACHE: dict[tuple[str, str], tuple[str, float]] = {}


def clear_wecom_token_cache() -> None:
    """清空企微自建应用内存 access_token 缓存。"""
    _APP_TOKEN_CACHE.clear()


def utf8_len(text: str) -> int:
    """精确计算字符串的 UTF-8 字节长度。"""
    return len(text.encode("utf-8"))


def _take_utf8_prefix(text: str, max_bytes: int) -> int:
    """返回满足 utf8_len(text[:idx]) <= max_bytes 的最大字符索引（绝不拆断多字节 UTF-8 字符）。"""
    used = 0
    idx = 0
    for ch in text:
        ch_bytes = len(ch.encode("utf-8"))
        if used + ch_bytes > max_bytes:
            break
        used += ch_bytes
        idx += 1
    return idx


def split_utf8_bytes(text: str, max_bytes: int = WECOM_WEBHOOK_MAX_UTF8_BYTES) -> list[str]:
    """按 UTF-8 字节 <= 4000 B 精确分片，优先在段落/换行处断开且绝不拆断多字节汉字/Emoji。"""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 4:
        raise ValueError(f"max_bytes 必须为 >= 4 的整数: {max_bytes!r}")
    if not text:
        return []
    if utf8_len(text) <= max_bytes:
        return [text]

    chunks: list[str] = []
    remaining = text
    while remaining:
        if utf8_len(remaining) <= max_bytes:
            chunks.append(remaining)
            break
        hard_idx = _take_utf8_prefix(remaining, max_bytes)
        if hard_idx <= 0:
            raise ValueError("单字符超出 UTF-8 字节分片上限")
        window = remaining[:hard_idx]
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


def _validate_wecom_response(payload: Any, action: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ChannelError(f"企业微信 {action} 响应不是有效 JSON 对象")
    errcode = payload.get("errcode")
    if isinstance(errcode, bool) or not isinstance(errcode, int):
        raise ChannelError(f"企业微信 {action} 响应缺少整数 errcode")
    if errcode != 0:
        errmsg = str(payload.get("errmsg") or "未知错误")
        raise ChannelError(f"企业微信 {action} 返回错误 errcode={errcode}: {errmsg}")
    return payload


def send_wecom_webhook(
    settings: Settings | None,
    text: str,
    *,
    msgtype: str | None = None,
    webhook_key: str | None = None,
    trading_day: str | date | None = None,
    stage: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    reject_raw_leaks: bool = False,
    forbidden_literals: Iterable[str] = (),
    max_bytes: int = WECOM_WEBHOOK_MAX_UTF8_BYTES,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    now: datetime | None = None,
) -> DispatchResult:
    """发送企业微信群机器人 Webhook 消息（UTF-8 <= 4000 B 分片、errcode==0 强校验、强制零泄漏脱敏）。"""
    cfg = get_wecom_credentials(settings)
    raw_key = extract_wecom_webhook_key(webhook_key) if webhook_key is not None else cfg["webhook_key"]
    resolved_type = (msgtype or cfg["msgtype"] or "markdown").strip().lower()
    if resolved_type not in ("markdown", "text"):
        raise ValueError(f"企业微信群机器人 msgtype 仅支持 markdown 或 text，收到: {msgtype!r}")

    extra_secrets = tuple(s for s in (raw_key, webhook_key) if s)
    target_fp = make_target_fp("wecom_webhook", raw_key or "unconfigured")
    day_str = trading_day.isoformat() if isinstance(trading_day, date) else trading_day

    if not raw_key:
        return DispatchResult(
            channel="wecom_webhook",
            target_fp=target_fp,
            status="unavailable",
            trading_day=day_str,
            stage=stage,
            error="缺少凭据 WECOM_WEBHOOK_KEY 或 WECOM_WEBHOOK_URL",
        )

    clean_text = guard_outbound_text(
        text,
        settings,
        extra_secrets=extra_secrets,
        forbidden_literals=forbidden_literals,
        reject_raw_leaks=reject_raw_leaks,
    )
    chunks = split_utf8_bytes(clean_text, max_bytes=max_bytes)
    content_hash = compute_content_sha256(clean_text)

    use_dedup = bool(settings is not None and trading_day is not None and stage)
    claimed = False
    if use_dedup:
        assert settings is not None and trading_day is not None and stage is not None
        acquired, existing = claim_dispatch(
            settings,
            trading_day=trading_day,
            stage=stage,
            channel="wecom_webhook",
            target_fp=target_fp,
            content_sha256=content_hash,
            dry_run=dry_run,
            force=force,
            now=now,
        )
        if not acquired:
            return DispatchResult(
                channel="wecom_webhook",
                target_fp=target_fp,
                status="skipped_duplicate",
                trading_day=day_str,
                stage=stage,
                content_sha256=content_hash,
                message=f"防重账本已存在记录（状态={existing.status if existing else 'existing'}），跳过重复推送",
                dedup_claimed=False,
            )
        claimed = not dry_run

    if dry_run:
        return DispatchResult(
            channel="wecom_webhook",
            target_fp=target_fp,
            status="dry_run",
            trading_day=day_str,
            stage=stage,
            chunks_sent=len(chunks),
            content_sha256=content_hash,
            message=f"dry_run 预检通过（将发送 {len(chunks)} 片 {resolved_type}，未实际发出）",
            dedup_claimed=False,
        )

    http_fn = http or fetch
    webhook_base = _resolve_wecom_endpoint(
        settings, WECOM_WEBHOOK_URL, _DEFAULT_WECOM_WEBHOOK_URL, "/cgi-bin/webhook/send"
    )
    url = f"{webhook_base}?{urlencode({'key': raw_key})}"
    sent_count = 0
    try:
        for chunk in chunks:
            body_obj = {
                "msgtype": resolved_type,
                resolved_type: {"content": chunk},
            }
            raw, _ = http_fn(
                url,
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                body=json.dumps(body_obj, ensure_ascii=False).encode("utf-8"),
            )
            _validate_wecom_response(decode_json(raw), "webhook/send")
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
                channel="wecom_webhook",
                target_fp=target_fp,
                error_message=safe_err,
                now=now,
            )
        return DispatchResult(
            channel="wecom_webhook",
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
            channel="wecom_webhook",
            target_fp=target_fp,
            detail=f"sent_chunks={sent_count}",
            now=now,
        )

    return DispatchResult(
        channel="wecom_webhook",
        target_fp=target_fp,
        status="sent",
        trading_day=day_str,
        stage=stage,
        chunks_sent=sent_count,
        content_sha256=content_hash,
        message=f"企业微信群机器人推送成功（共 {sent_count} 片）",
        dedup_claimed=claimed,
    )


def _fetch_wecom_app_token(
    corp_id: str,
    agent_id: str,
    secret: str,
    http_fn: Callable[..., tuple[bytes, datetime]],
    *,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> str:
    cache_key = (corp_id, agent_id)
    now_mono = time.monotonic()
    if use_cache and cache_key in _APP_TOKEN_CACHE:
        tok, exp = _APP_TOKEN_CACHE[cache_key]
        if now_mono < exp:
            return tok

    qs = urlencode({"corpid": corp_id, "corpsecret": secret})
    token_base = _resolve_wecom_endpoint(
        settings, WECOM_GETTOKEN_URL, _DEFAULT_WECOM_GETTOKEN_URL, "/cgi-bin/gettoken"
    )
    raw, _ = http_fn(f"{token_base}?{qs}", method="GET")
    payload = _validate_wecom_response(decode_json(raw), "gettoken")
    access_token = str(payload.get("access_token") or "").strip()
    if not access_token:
        raise ChannelError("企业微信 gettoken 未返回有效 access_token")
    expires_in = payload.get("expires_in")
    ttl = int(expires_in) if isinstance(expires_in, int) and expires_in > 120 else 3600
    if use_cache:
        _APP_TOKEN_CACHE[cache_key] = (access_token, now_mono + max(60, ttl - 120))
    return access_token


def send_wecom_app_message(
    settings: Settings | None,
    text: str,
    *,
    msgtype: str | None = None,
    to_user: str | None = None,
    corp_id: str | None = None,
    agent_id: str | int | None = None,
    secret: str | None = None,
    trading_day: str | date | None = None,
    stage: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    reject_raw_leaks: bool = False,
    forbidden_literals: Iterable[str] = (),
    max_bytes: int = WECOM_APP_MAX_UTF8_BYTES,
    use_token_cache: bool = True,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    now: datetime | None = None,
) -> DispatchResult:
    """发送企业微信自建应用消息（gettoken + message/send，凭据走 WECOM_CORP_ID/WECOM_AGENT_ID/WECOM_SECRET）。"""
    cfg = get_wecom_credentials(settings)
    resolved_corp = (corp_id.strip() if isinstance(corp_id, str) and corp_id.strip() else cfg["corp_id"])
    resolved_agent_str = (
        str(agent_id).strip() if agent_id is not None and str(agent_id).strip() else cfg["agent_id"]
    )
    resolved_secret = (secret.strip() if isinstance(secret, str) and secret.strip() else cfg["secret"])
    resolved_to = (to_user.strip() if isinstance(to_user, str) and to_user.strip() else cfg["to_user"]) or "@all"
    resolved_type = (msgtype or cfg["msgtype"] or "markdown").strip().lower()
    if resolved_type not in ("markdown", "text"):
        raise ValueError(f"企业微信应用消息 msgtype 仅支持 markdown 或 text，收到: {msgtype!r}")

    target_fp = make_target_fp(
        "wecom_app",
        f"{resolved_corp or 'unconfigured'}:{resolved_agent_str or ''}:{resolved_to}",
    )
    day_str = trading_day.isoformat() if isinstance(trading_day, date) else trading_day

    missing = [
        name
        for name, val in (
            ("WECOM_CORP_ID", resolved_corp),
            ("WECOM_AGENT_ID", resolved_agent_str),
            ("WECOM_SECRET", resolved_secret),
        )
        if not val
    ]
    if missing:
        return DispatchResult(
            channel="wecom_app",
            target_fp=target_fp,
            status="unavailable",
            trading_day=day_str,
            stage=stage,
            error=f"缺少企业微信自建应用凭据: {', '.join(missing)}",
        )
    assert resolved_corp and resolved_agent_str and resolved_secret
    try:
        agent_int = int(resolved_agent_str)
    except ValueError:
        return DispatchResult(
            channel="wecom_app",
            target_fp=target_fp,
            status="failed",
            trading_day=day_str,
            stage=stage,
            error="WECOM_AGENT_ID 必须为整数",
        )

    extra_secrets_list: list[str] = [resolved_corp, resolved_secret]
    clean_text = guard_outbound_text(
        text,
        settings,
        extra_secrets=extra_secrets_list,
        forbidden_literals=forbidden_literals,
        reject_raw_leaks=reject_raw_leaks,
    )
    chunks = split_utf8_bytes(clean_text, max_bytes=max_bytes)
    content_hash = compute_content_sha256(clean_text)

    use_dedup = bool(settings is not None and trading_day is not None and stage)
    claimed = False
    if use_dedup:
        assert settings is not None and trading_day is not None and stage is not None
        acquired, existing = claim_dispatch(
            settings,
            trading_day=trading_day,
            stage=stage,
            channel="wecom_app",
            target_fp=target_fp,
            content_sha256=content_hash,
            dry_run=dry_run,
            force=force,
            now=now,
        )
        if not acquired:
            return DispatchResult(
                channel="wecom_app",
                target_fp=target_fp,
                status="skipped_duplicate",
                trading_day=day_str,
                stage=stage,
                content_sha256=content_hash,
                message=f"防重账本已存在记录（状态={existing.status if existing else 'existing'}），跳过重复推送",
                dedup_claimed=False,
            )
        claimed = not dry_run

    if dry_run:
        return DispatchResult(
            channel="wecom_app",
            target_fp=target_fp,
            status="dry_run",
            trading_day=day_str,
            stage=stage,
            chunks_sent=len(chunks),
            content_sha256=content_hash,
            message=f"dry_run 预检通过（将发送 {len(chunks)} 片企微应用消息，未实际发出）",
            dedup_claimed=False,
        )

    http_fn = http or fetch
    sent_count = 0
    try:
        access_token = _fetch_wecom_app_token(
            resolved_corp,
            resolved_agent_str,
            resolved_secret,
            http_fn,
            use_cache=use_token_cache,
            settings=settings,
        )
        extra_secrets_list.append(access_token)
        app_send_base = _resolve_wecom_endpoint(
            settings, WECOM_APP_SEND_URL, _DEFAULT_WECOM_APP_SEND_URL, "/cgi-bin/message/send"
        )
        send_url = f"{app_send_base}?{urlencode({'access_token': access_token})}"
        for chunk in chunks:
            body_obj = {
                "touser": resolved_to,
                "msgtype": resolved_type,
                "agentid": agent_int,
                resolved_type: {"content": chunk},
            }
            raw, _ = http_fn(
                send_url,
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                body=json.dumps(body_obj, ensure_ascii=False).encode("utf-8"),
            )
            _validate_wecom_response(decode_json(raw), "message/send")
            sent_count += 1
    except Exception as exc:
        safe_err = sanitize_channel_text(
            f"{type(exc).__name__}: {exc}",
            settings,
            extra_secrets=extra_secrets_list,
        )
        if claimed and settings is not None and trading_day is not None and stage is not None:
            mark_dispatch_failed(
                settings,
                trading_day=trading_day,
                stage=stage,
                channel="wecom_app",
                target_fp=target_fp,
                error_message=safe_err,
                now=now,
            )
        return DispatchResult(
            channel="wecom_app",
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
            channel="wecom_app",
            target_fp=target_fp,
            detail=f"sent_chunks={sent_count}",
            now=now,
        )

    return DispatchResult(
        channel="wecom_app",
        target_fp=target_fp,
        status="sent",
        trading_day=day_str,
        stage=stage,
        chunks_sent=sent_count,
        content_sha256=content_hash,
        message=f"企业微信自建应用消息推送成功（共 {sent_count} 片）",
        dedup_claimed=claimed,
    )
