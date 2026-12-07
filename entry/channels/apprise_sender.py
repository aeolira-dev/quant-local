"""Apprise（BSD-2-Clause）惰性按需多渠道推送适配器（顶层绝不导入 apprise）。"""

from __future__ import annotations

from datetime import date, datetime
import importlib
from typing import Any, Callable, Iterable, Sequence

from core.config import Settings
from core.models import Gap
from entry.channels.contracts import (
    DispatchResult,
    get_apprise_credentials,
    guard_outbound_text,
    is_apprise_installed,
    make_target_fp,
    sanitize_channel_text,
)
from entry.channels.dedup import (
    claim_dispatch,
    compute_content_sha256,
    mark_dispatch_failed,
    mark_dispatch_sent,
)


def _resolve_urls(settings: Settings | None, urls: Sequence[str] | str | None) -> tuple[str, ...]:
    if urls is None:
        return get_apprise_credentials(settings)["urls"]
    if isinstance(urls, str):
        parts = [p.strip() for p in urls.replace("\r", "\n").replace(",", "\n").splitlines() if p.strip()]
        return tuple(dict.fromkeys(parts))
    return tuple(dict.fromkeys(str(u).strip() for u in urls if str(u).strip()))


def send_apprise_notification(
    settings: Settings | None,
    body: str,
    *,
    title: str = "",
    urls: Sequence[str] | str | None = None,
    trading_day: str | date | None = None,
    stage: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    reject_raw_leaks: bool = False,
    forbidden_literals: Iterable[str] = (),
    module_loader: Callable[[str], Any] | None = None,
    now: datetime | None = None,
) -> DispatchResult:
    """使用可选依赖 Apprise 执行统一多 URL 推送（函数内 importlib.import_module 惰性加载）。"""
    resolved_urls = _resolve_urls(settings, urls)
    target_fp = make_target_fp("apprise", "|".join(sorted(resolved_urls)) if resolved_urls else "unconfigured")
    day_str = trading_day.isoformat() if isinstance(trading_day, date) else trading_day

    if not resolved_urls:
        gap = Gap(
            code="MISSING_CREDENTIAL",
            message="未配置任何 Apprise 推送目标（请设置 APPRISE_URLS 或 channels.apprise.urls）",
            source="apprise",
        )
        return DispatchResult(
            channel="apprise",
            target_fp=target_fp,
            status="unavailable",
            trading_day=day_str,
            stage=stage,
            error=gap.message,
            extra={"gap_code": gap.code},
        )

    # 强制零泄漏脱敏闸门（把所有原始推送 URL 一并加入敏感字面量，防止凭据 URL 回显到正文或错误日志）
    clean_title = guard_outbound_text(
        title,
        settings,
        extra_secrets=resolved_urls,
        forbidden_literals=forbidden_literals,
        reject_raw_leaks=reject_raw_leaks,
    ) if title else ""
    clean_body = guard_outbound_text(
        body,
        settings,
        extra_secrets=resolved_urls,
        forbidden_literals=forbidden_literals,
        reject_raw_leaks=reject_raw_leaks,
    )
    content_hash = compute_content_sha256(f"{clean_title}\n{clean_body}")

    use_dedup = bool(settings is not None and trading_day is not None and stage)

    if dry_run:
        if use_dedup:
            assert settings is not None and trading_day is not None and stage is not None
            acquired, existing = claim_dispatch(
                settings,
                trading_day=trading_day,
                stage=stage,
                channel="apprise",
                target_fp=target_fp,
                content_sha256=content_hash,
                dry_run=True,
                force=force,
                now=now,
            )
            if not acquired:
                return DispatchResult(
                    channel="apprise",
                    target_fp=target_fp,
                    status="skipped_duplicate",
                    trading_day=day_str,
                    stage=stage,
                    content_sha256=content_hash,
                    message=f"防重账本已存在记录（状态={existing.status if existing else 'existing'}），跳过重复推送",
                    dedup_claimed=False,
                )
        installed = is_apprise_installed() if module_loader is None else True
        dep_note = "apprise 已就绪" if installed else "未安装可选依赖 apprise（实际推送前需先安装）"
        return DispatchResult(
            channel="apprise",
            target_fp=target_fp,
            status="dry_run",
            trading_day=day_str,
            stage=stage,
            chunks_sent=len(resolved_urls),
            content_sha256=content_hash,
            message=f"dry_run 预检通过（目标 {len(resolved_urls)} 个，{dep_note}，未实际发出）",
            dedup_claimed=False,
            extra={"apprise_installed": installed, "urls_count": len(resolved_urls)},
        )

    # 惰性按需加载 apprise（未安装时不崩溃且不消耗防重名额）
    loader = module_loader or importlib.import_module
    try:
        apprise_mod = loader("apprise")
    except (ModuleNotFoundError, ImportError):
        gap = Gap(
            code="CAPABILITY_UNAVAILABLE",
            message=(
                "未安装可选依赖 apprise（BSD-2-Clause），无法执行多渠道统一推送；"
                "请安装 apprise 后重试，或直接使用内置零依赖 Telegram / 企业微信适配器"
            ),
            source="apprise",
        )
        return DispatchResult(
            channel="apprise",
            target_fp=target_fp,
            status="unavailable",
            trading_day=day_str,
            stage=stage,
            content_sha256=content_hash,
            error=gap.message,
            extra={"gap_code": gap.code, "apprise_installed": False},
        )

    claimed = False
    if use_dedup:
        assert settings is not None and trading_day is not None and stage is not None
        acquired, existing = claim_dispatch(
            settings,
            trading_day=trading_day,
            stage=stage,
            channel="apprise",
            target_fp=target_fp,
            content_sha256=content_hash,
            dry_run=False,
            force=force,
            now=now,
        )
        if not acquired:
            return DispatchResult(
                channel="apprise",
                target_fp=target_fp,
                status="skipped_duplicate",
                trading_day=day_str,
                stage=stage,
                content_sha256=content_hash,
                message=f"防重账本已存在记录（状态={existing.status if existing else 'existing'}），跳过重复推送",
                dedup_claimed=False,
            )
        claimed = True

    try:
        apobj = apprise_mod.Apprise()
        added = 0
        for raw_url in resolved_urls:
            if apobj.add(raw_url):
                added += 1
        if added == 0:
            raise ValueError("Apprise 未能识别任何有效推送目标 URL")
        ok = bool(apobj.notify(body=clean_body, title=clean_title))
        if not ok:
            raise RuntimeError("Apprise notify 返回 False（至少一个目标推送失败）")
    except Exception as exc:
        safe_err = sanitize_channel_text(
            f"{type(exc).__name__}: {exc}",
            settings,
            extra_secrets=resolved_urls,
        )
        if claimed and settings is not None and trading_day is not None and stage is not None:
            mark_dispatch_failed(
                settings,
                trading_day=trading_day,
                stage=stage,
                channel="apprise",
                target_fp=target_fp,
                error_message=safe_err,
                now=now,
            )
        return DispatchResult(
            channel="apprise",
            target_fp=target_fp,
            status="failed",
            trading_day=day_str,
            stage=stage,
            content_sha256=content_hash,
            error=safe_err,
            dedup_claimed=claimed,
        )

    if claimed and settings is not None and trading_day is not None and stage is not None:
        mark_dispatch_sent(
            settings,
            trading_day=trading_day,
            stage=stage,
            channel="apprise",
            target_fp=target_fp,
            detail=f"targets={added}",
            now=now,
        )

    return DispatchResult(
        channel="apprise",
        target_fp=target_fp,
        status="sent",
        trading_day=day_str,
        stage=stage,
        chunks_sent=added,
        content_sha256=content_hash,
        message=f"Apprise 推送成功（覆盖 {added} 个目标）",
        dedup_claimed=claimed,
    )
