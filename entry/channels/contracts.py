"""零依赖消息通道配置契约、强制零泄漏脱敏闸门与通道体检（纯标准库，不导入发送器/apprise）。"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import re
from typing import Any, Iterable
from urllib.parse import parse_qs, urlsplit

from core.config import Settings
from report.sanitize import (
    SanitizeContext,
    build_sanitize_context,
    find_leaks,
    sanitize_text,
)

DISPATCH_STATUSES = ("sent", "dry_run", "skipped_duplicate", "failed", "unavailable")

_TELEGRAM_BOT_PATH_RE = re.compile(r"bot\d{5,}:[A-Za-z0-9_\-]{10,}")
_TELEGRAM_RAW_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_\-])\d{6,}:[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])")
_WECOM_WEBHOOK_URL_RE = re.compile(
    r"https?://qyapi\.weixin\.qq\.com/cgi-bin/webhook/send\?key=[A-Za-z0-9._\-/+%]+"
)
_CHANNEL_KV_SECRET_RE = re.compile(
    r"(?i)([?&;,\s]|^)(key|access_token|corpsecret|secret|bot_token)=([A-Za-z0-9._\-/+%]{6,})"
)
_APPRISE_SCHEME_URL_RE = re.compile(
    r"(?i)\b(tgram|wecombot|wxwork|discord|slack|mailto|mailtos|smtp|smtps|dingtalk|feishu|lark|bark|gotify|ntfy|pushover|pover)://(?![\[])[^\s\"'<>|]+"
)


class ChannelError(Exception):
    """消息通道配置、发送或对话桥异常。"""


class ChannelLeakError(ChannelError):
    """外发文本或错误日志经脱敏闸门仍检出敏感信息泄漏时强制中止发送。"""


@dataclass(frozen=True)
class DispatchResult:
    """单次通道消息推送标准化结果。"""

    channel: str
    target_fp: str
    status: str
    trading_day: str | None = None
    stage: str | None = None
    chunks_sent: int = 0
    content_sha256: str = ""
    message: str = ""
    error: str | None = None
    dedup_claimed: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in DISPATCH_STATUSES:
            raise ValueError(f"DispatchResult.status 非法: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        """序列化为脱敏字典。"""
        return {
            "channel": self.channel,
            "target_fp": self.target_fp,
            "status": self.status,
            "trading_day": self.trading_day,
            "stage": self.stage,
            "chunks_sent": self.chunks_sent,
            "content_sha256": self.content_sha256,
            "message": self.message,
            "error": self.error,
            "dedup_claimed": self.dedup_claimed,
            "extra": dict(self.extra),
        }


def make_target_fp(channel: str, raw_target: str) -> str:
    """生成不可逆脱敏目标指纹（不暴露 chat_id、webhook key 或 Apprise URL 凭据）。"""
    digest = hashlib.sha256(f"{channel}:{raw_target}".encode("utf-8")).hexdigest()[:12]
    return f"{channel}:{digest}"


def _channels_section(settings: Settings | None) -> dict[str, Any]:
    if settings is None:
        return {}
    raw = settings.config.get("channels")
    return dict(raw) if isinstance(raw, dict) else {}


def _sub_section(settings: Settings | None, name: str) -> dict[str, Any]:
    raw = _channels_section(settings).get(name)
    return dict(raw) if isinstance(raw, dict) else {}


def _split_list_values(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[\r\n,]+", raw)
        return [p.strip() for p in parts if p.strip()]
    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        for item in raw:
            text = str(item).strip()
            if text and text not in out:
                out.append(text)
        return out
    return []


def extract_wecom_webhook_key(raw_key_or_url: str | None) -> str | None:
    """从纯 key 或完整企微群机器人 Webhook URL 提取 key。"""
    if not raw_key_or_url or not isinstance(raw_key_or_url, str):
        return None
    text = raw_key_or_url.strip()
    if not text:
        return None
    if "://" in text:
        qs = parse_qs(urlsplit(text).query)
        vals = qs.get("key")
        if vals and vals[0].strip():
            return vals[0].strip()
        return None
    return text


def get_telegram_credentials(settings: Settings | None) -> dict[str, Any]:
    """解析 Telegram 通道运行时配置与凭据（仅内部发送/轮询函数调用，禁止直接序列化输出）。"""
    cfg = _sub_section(settings, "telegram")
    token = settings.credential("TELEGRAM_BOT_TOKEN") if settings else None
    raw_chat = cfg.get("chat_id")
    chat_id = str(raw_chat).strip() if raw_chat is not None and str(raw_chat).strip() else (
        settings.credential("TELEGRAM_CHAT_ID") if settings else None
    )
    raw_thread = cfg.get("message_thread_id")
    thread_id: int | None = None
    if raw_thread is not None and not isinstance(raw_thread, bool):
        try:
            thread_id = int(raw_thread)
        except (ValueError, TypeError):
            thread_id = None

    allowed = _split_list_values(cfg.get("allowed_chat_ids"))
    if not allowed and settings is not None:
        allowed = _split_list_values(settings.credential("TELEGRAM_ALLOWED_CHAT_IDS"))

    enabled = bool(cfg.get("enabled", bool(token)))
    return {
        "enabled": enabled,
        "bot_token": token,
        "chat_id": chat_id,
        "message_thread_id": thread_id,
        "allowed_chat_ids": tuple(dict.fromkeys(allowed)),
        "parse_mode": str(cfg.get("parse_mode")).strip() if cfg.get("parse_mode") else None,
    }


def get_wecom_credentials(settings: Settings | None) -> dict[str, Any]:
    """解析企业微信群机器人与自建应用配置及凭据（仅官方 API，绝不接个人微信逆向）。"""
    cfg = _sub_section(settings, "wecom")
    raw_webhook = None
    if settings is not None:
        raw_webhook = settings.credential("WECOM_WEBHOOK_KEY") or settings.credential("WECOM_WEBHOOK_URL")
    webhook_key = extract_wecom_webhook_key(raw_webhook)

    corp_id = settings.credential("WECOM_CORP_ID") if settings else None
    raw_agent_env = settings.credential("WECOM_AGENT_ID") if settings else None
    raw_agent_cfg = cfg.get("agent_id")
    if raw_agent_env:
        agent_id = raw_agent_env.strip() or None
    elif raw_agent_cfg is not None and not isinstance(raw_agent_cfg, bool) and str(raw_agent_cfg).strip():
        agent_id = str(raw_agent_cfg).strip()
    else:
        agent_id = None
    secret = settings.credential("WECOM_SECRET") if settings else None
    to_user = str(cfg.get("to_user") or "").strip() or (
        settings.credential("WECOM_TO_USER") if settings else None
    ) or "@all"
    msgtype = str(cfg.get("msgtype") or "markdown").strip().lower()
    if msgtype not in ("markdown", "text"):
        msgtype = "markdown"

    enabled = bool(cfg.get("enabled", bool(webhook_key or (corp_id and agent_id and secret))))
    return {
        "enabled": enabled,
        "webhook_key": webhook_key,
        "corp_id": corp_id,
        "agent_id": agent_id,
        "secret": secret,
        "to_user": to_user,
        "msgtype": msgtype,
    }


def get_apprise_credentials(settings: Settings | None) -> dict[str, Any]:
    """解析 Apprise 多渠道 URL 列表（不导入 apprise 包）。"""
    cfg = _sub_section(settings, "apprise")
    urls: list[str] = []
    if settings is not None:
        urls.extend(_split_list_values(settings.credential("APPRISE_URLS")))
    for u in _split_list_values(cfg.get("urls")):
        if u not in urls:
            urls.append(u)
    enabled = bool(cfg.get("enabled", bool(urls)))
    return {
        "enabled": enabled,
        "urls": tuple(urls),
    }


def collect_channel_secrets(
    settings: Settings | None,
    extra_secrets: Iterable[str] = (),
) -> tuple[str, ...]:
    """收集通道层全部凭据字面量以注入脱敏上下文。"""
    secrets: set[str] = set()
    if settings is not None:
        for env_key in (
            "TELEGRAM_BOT_TOKEN",
            "WECOM_WEBHOOK_KEY",
            "WECOM_WEBHOOK_URL",
            "WECOM_SECRET",
            "WECOM_CORP_ID",
            "APPRISE_URLS",
        ):
            val = settings.credential(env_key)
            if val:
                cleaned = val.strip()
                if len(cleaned) >= 6:
                    secrets.add(cleaned)
                if env_key == "WECOM_WEBHOOK_URL":
                    extracted = extract_wecom_webhook_key(cleaned)
                    if extracted and len(extracted) >= 6:
                        secrets.add(extracted)
                if env_key == "APPRISE_URLS":
                    for item in _split_list_values(cleaned):
                        if len(item) >= 6:
                            secrets.add(item)
        for u in get_apprise_credentials(settings)["urls"]:
            if len(u) >= 6:
                secrets.add(u)

    for raw in extra_secrets:
        cleaned = str(raw).strip()
        if len(cleaned) >= 6:
            secrets.add(cleaned)
    return tuple(sorted(secrets, key=lambda s: (-len(s), s)))


def build_channel_sanitize_context(
    settings: Settings | None = None,
    *,
    extra_secrets: Iterable[str] = (),
    extra_paths: Iterable[str] = (),
) -> SanitizeContext:
    """构建覆盖 report/sanitize.py 与全部通道凭据的强脱敏上下文（默认隐藏账本绝对金额）。"""
    merged_secrets = collect_channel_secrets(settings, extra_secrets=extra_secrets)
    return build_sanitize_context(
        settings,
        extra_secrets=merged_secrets,
        extra_paths=extra_paths,
        include_account_amounts=False,
    )


def sanitize_channel_text(
    text: str,
    settings: Settings | None = None,
    *,
    extra_secrets: Iterable[str] = (),
    extra_paths: Iterable[str] = (),
) -> str:
    """对通道外发文本与错误日志执行 report/sanitize.py + 通道专属凭据脱敏正则清洗。"""
    if not text:
        return text
    ctx = build_channel_sanitize_context(settings, extra_secrets=extra_secrets, extra_paths=extra_paths)
    out = sanitize_text(text, ctx)
    out = _WECOM_WEBHOOK_URL_RE.sub(
        "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=[密钥已脱敏]", out
    )
    out = _TELEGRAM_BOT_PATH_RE.sub("bot[密钥已脱敏]", out)
    out = _TELEGRAM_RAW_TOKEN_RE.sub("[密钥已脱敏]", out)
    out = _APPRISE_SCHEME_URL_RE.sub(r"\1://[目标已脱敏]", out)
    out = _CHANNEL_KV_SECRET_RE.sub(r"\1\2=[密钥已脱敏]", out)
    return out


def find_channel_leaks(
    text: str,
    settings: Settings | None = None,
    *,
    extra_secrets: Iterable[str] = (),
    extra_paths: Iterable[str] = (),
    forbidden_literals: Iterable[str] = (),
) -> list[str]:
    """扫描文本是否仍残留路径、通用凭据、账本绝对金额或通道专属凭据模式。"""
    ctx = build_channel_sanitize_context(settings, extra_secrets=extra_secrets, extra_paths=extra_paths)
    leaks = find_leaks(text, ctx, forbidden_literals=forbidden_literals)
    for label, pattern in (
        ("Telegram Bot URL Token", _TELEGRAM_BOT_PATH_RE),
        ("Telegram 原始 Bot Token", _TELEGRAM_RAW_TOKEN_RE),
        ("企业微信 Webhook 完整 URL", _WECOM_WEBHOOK_URL_RE),
        ("通道凭据查询参数(key/access_token/secret)", _CHANNEL_KV_SECRET_RE),
        ("Apprise 含凭据推送 URL", _APPRISE_SCHEME_URL_RE),
    ):
        if pattern.search(text):
            leaks.append(f"检测到疑似未脱敏通道敏感信息: {label}")
    return leaks


def guard_outbound_text(
    text: str,
    settings: Settings | None = None,
    *,
    extra_secrets: Iterable[str] = (),
    extra_paths: Iterable[str] = (),
    forbidden_literals: Iterable[str] = (),
    reject_raw_leaks: bool = False,
) -> str:
    """强制零泄漏外发闸门：先脱敏，再复检 find_leaks + 通道正则，若仍检出泄漏立即中止发送并抛异常。"""
    if reject_raw_leaks:
        raw_leaks = find_channel_leaks(
            text,
            settings,
            extra_secrets=extra_secrets,
            extra_paths=extra_paths,
            forbidden_literals=forbidden_literals,
        )
        if raw_leaks:
            raise ChannelLeakError(
                f"外发文本存在未脱敏敏感信息，已强制中止发送（{len(raw_leaks)} 项）: "
                + "；".join(raw_leaks[:3])
            )

    cleaned = sanitize_channel_text(
        text,
        settings,
        extra_secrets=extra_secrets,
        extra_paths=extra_paths,
    )
    remaining = find_channel_leaks(
        cleaned,
        settings,
        extra_secrets=extra_secrets,
        extra_paths=extra_paths,
        forbidden_literals=forbidden_literals,
    )
    if remaining:
        raise ChannelLeakError(
            f"外发脱敏闸门复检仍检出敏感信息泄漏，已立即中止发送（{len(remaining)} 项）: "
            + "；".join(remaining[:3])
        )
    return cleaned


def is_apprise_installed() -> bool:
    """仅探测 apprise 是否已安装，绝不导入 apprise 模块。"""
    return importlib.util.find_spec("apprise") is not None


def channels_doctor(settings: Settings | None = None) -> dict[str, Any]:
    """零依赖检查全部消息通道的就绪状态、缺失凭据与脱敏目标指纹（永不暴露明文凭据）。"""
    tg = get_telegram_credentials(settings)
    tg_missing_creds: list[str] = []
    tg_missing_cfg: list[str] = []
    if not tg["bot_token"]:
        tg_missing_creds.append("TELEGRAM_BOT_TOKEN")
    if not tg["chat_id"]:
        tg_missing_cfg.append("channels.telegram.chat_id 或 TELEGRAM_CHAT_ID")
    tg_target_fp = (
        make_target_fp("telegram", f"{tg['chat_id']}:{tg['message_thread_id'] or ''}")
        if tg["chat_id"]
        else None
    )
    tg_ready = bool(tg["bot_token"] and tg["chat_id"])
    tg_bridge_ready = bool(tg["bot_token"] and tg["allowed_chat_ids"])

    wc = get_wecom_credentials(settings)
    wc_webhook_ready = bool(wc["webhook_key"])
    wc_app_missing: list[str] = []
    if not wc["corp_id"]:
        wc_app_missing.append("WECOM_CORP_ID")
    if not wc["agent_id"]:
        wc_app_missing.append("WECOM_AGENT_ID")
    if not wc["secret"]:
        wc_app_missing.append("WECOM_SECRET")
    wc_app_ready = not wc_app_missing
    wc_missing_creds: list[str] = []
    if not wc_webhook_ready and not wc_app_ready:
        wc_missing_creds = ["WECOM_WEBHOOK_KEY (群机器人) 或 WECOM_CORP_ID/WECOM_AGENT_ID/WECOM_SECRET (自建应用)"]
    wc_target_fp = None
    if wc_webhook_ready:
        wc_target_fp = make_target_fp("wecom_webhook", str(wc["webhook_key"]))
    elif wc_app_ready:
        wc_target_fp = make_target_fp("wecom_app", f"{wc['corp_id']}:{wc['agent_id']}:{wc['to_user']}")

    ap = get_apprise_credentials(settings)
    ap_installed = is_apprise_installed()
    ap_missing_creds: list[str] = []
    if not ap["urls"]:
        ap_missing_creds.append("APPRISE_URLS 或 channels.apprise.urls")
    ap_target_fps = [
        f"{(urlsplit(u).scheme or 'url').lower()}:{hashlib.sha256(u.encode('utf-8')).hexdigest()[:10]}"
        for u in ap["urls"]
    ]
    ap_ready = bool(ap_installed and ap["urls"])

    return {
        "channels": {
            "telegram": {
                "enabled": tg["enabled"],
                "ready": tg_ready,
                "bridge_ready": tg_bridge_ready,
                "allowed_chat_count": len(tg["allowed_chat_ids"]),
                "has_thread_id": tg["message_thread_id"] is not None,
                "missing_credentials": tg_missing_creds,
                "missing_config": tg_missing_cfg,
                "target_fp": tg_target_fp,
            },
            "wecom": {
                "enabled": wc["enabled"],
                "ready": bool(wc_webhook_ready or wc_app_ready),
                "webhook_ready": wc_webhook_ready,
                "app_ready": wc_app_ready,
                "msgtype": wc["msgtype"],
                "missing_credentials": wc_missing_creds,
                "app_missing_credentials": wc_app_missing,
                "target_fp": wc_target_fp,
            },
            "apprise": {
                "enabled": ap["enabled"],
                "ready": ap_ready,
                "apprise_installed": ap_installed,
                "urls_count": len(ap["urls"]),
                "missing_credentials": ap_missing_creds,
                "target_fps": ap_target_fps,
                "target_fp": make_target_fp("apprise", "|".join(sorted(ap["urls"]))) if ap["urls"] else None,
            },
        },
        "ready_channels": [
            name
            for name, ok in (
                ("telegram", tg_ready),
                ("wecom", wc_webhook_ready or wc_app_ready),
                ("apprise", ap_ready),
            )
            if ok
        ],
    }
