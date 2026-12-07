"""极薄双向消息对话命令路由桥（纯标准库，零核心业务逻辑，永不实盘下单，强制白名单与回复脱敏）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Iterable

from core.config import Settings
from core.models import DataResult
from entry.channels.contracts import (
    channels_doctor,
    get_telegram_credentials,
    guard_outbound_text,
    make_target_fp,
    sanitize_channel_text,
)
from entry.channels.telegram import get_telegram_updates, send_telegram_message
from entry.workspace import (
    execute_account_list,
    execute_check_exit,
    execute_confirm,
    execute_draft,
    list_strategy_summaries,
    run_data_doctor,
)
from ledger import list_runs
from news.service import get_news_brief
from strategies import StrategyRegistry

SUPPORTED_COMMANDS = (
    "/help",
    "/doctor",
    "/strategies",
    "/accounts",
    "/runs",
    "/news",
    "/draft",
    "/confirm",
    "/exit",
)

_MANUAL_ONLY_NOTICE = "提示：系统仅输出人工手动交易计划与前向模拟跟踪，永远不执行实盘自动下单。"


@dataclass(frozen=True)
class BridgeResponse:
    """单条对话命令的路由与脱敏回复结果。"""

    authorized: bool
    command: str
    reply_text: str
    ok: bool
    chat_fp: str

    def to_dict(self) -> dict[str, Any]:
        """序列化为脱敏字典。"""
        return {
            "authorized": self.authorized,
            "command": self.command,
            "reply_text": self.reply_text,
            "ok": self.ok,
            "chat_fp": self.chat_fp,
        }


def _parse_command(text: str) -> tuple[str, list[str]]:
    tokens = text.strip().split()
    if not tokens:
        return "", []
    head = tokens[0]
    if "@" in head and head.startswith("/"):
        head = head.split("@", 1)[0]
    return head.lower(), tokens[1:]


def _format_help() -> str:
    return "\n".join(
        [
            "【本地量化极薄对话指令】",
            "- /help — 查看指令帮助",
            "- /doctor — 检查数据源与消息通道就绪状态",
            "- /strategies — 列出已注册公开与私人策略",
            "- /accounts — 列出前向模拟账户收益概况（绝对资金已脱敏）",
            "- /runs [N] — 查看最近 N 条不可变运行档案（默认 8）",
            "- /news [股票代码] — 查询本地新闻/公告归档情绪简报",
            "- /draft <策略ID> [YYYY-MM-DD] — 执行盘后初选并不可变归档",
            "- /confirm <策略ID> [YYYY-MM-DD] — 执行交易前复核并不可变归档",
            "- /exit <策略ID> [YYYY-MM-DD] — 检查该策略模拟持仓的退出建议",
            "",
            _MANUAL_ONLY_NOTICE,
        ]
    )


def _format_doctor(settings: Settings) -> str:
    data_doc = run_data_doctor(settings, probe=False)
    ch_doc = channels_doctor(settings)
    datasets = data_doc.get("datasets") or []
    ds_items = datasets.values() if isinstance(datasets, dict) else datasets
    ds_list = [info for info in ds_items if isinstance(info, dict)]
    usable_ds = sum(1 for info in ds_list if info.get("usable"))
    lines = [
        "【系统体检摘要】",
        f"- 数据集就绪：{usable_ds}/{len(ds_list)} 个标准数据集可用",
    ]
    channels = ch_doc.get("channels") or {}
    for ch_name in ("telegram", "wecom", "apprise"):
        info = channels.get(ch_name) or {}
        state = "就绪" if info.get("ready") else "未就绪"
        missing = info.get("missing_credentials") or info.get("missing_config") or []
        suffix = f"（缺: {', '.join(missing[:2])}）" if missing else ""
        if ch_name == "apprise" and not info.get("apprise_installed"):
            suffix = f"{suffix}（未安装可选依赖 apprise）"
        lines.append(f"- 通道 {ch_name}：{state}{suffix}")
    return "\n".join(lines)


def _format_strategies(settings: Settings, *, strategy_registry: StrategyRegistry | None = None) -> str:
    items = list_strategy_summaries(settings, include_path=False, strategy_registry=strategy_registry)
    if not items:
        return "【策略清单】当前未发现已注册策略。"
    lines = [f"【策略清单】共 {len(items)} 套："]
    for item in items:
        sched = item.get("schedule") or {}
        vis = "公开" if item.get("visibility") == "public" else "私人"
        lines.append(
            f"- {item['id']} v{item['version']} [{vis}] {item['name']}｜"
            f"初选:{sched.get('draft', 'none')} / 复核:{sched.get('confirm', 'none')}"
        )
    return "\n".join(lines)


def _format_accounts(settings: Settings) -> str:
    res = execute_account_list(settings)
    accounts = res.get("accounts") or []
    if not accounts:
        return "【前向模拟账户】当前尚未初始化任何模拟账户。"
    lines = [f"【前向模拟账户】共 {len(accounts)} 个（个人绝对资金金额已脱敏）："]
    for acc in accounts:
        ret = acc.get("total_return_pct")
        ret_str = f"{ret:+.2f}%" if isinstance(ret, (int, float)) else "尚无净值"
        day = acc.get("latest_nav_day") or acc.get("last_trading_day") or "—"
        lines.append(
            f"- {acc['strategy_id']} v{acc['strategy_version']}｜截至 {day}｜"
            f"累计收益 {ret_str}｜持仓 {acc.get('positions_count', 0)} 只"
        )
    return "\n".join(lines)


def _format_runs(settings: Settings, args: list[str]) -> str:
    limit = 8
    if args:
        try:
            limit = max(1, min(int(args[0]), 30))
        except ValueError:
            return "参数错误：/runs [数量] 需提供 1..30 的整数。"
    runs = list_runs(settings)[:limit]
    if not runs:
        return "【运行档案】当前暂无已归档记录。"
    lines = [f"【最近运行档案】展示 {len(runs)} 条："]
    for r in runs:
        retro = " [补查]" if r.get("retrospective") else ""
        lines.append(
            f"- {r['as_of_date']} {r['stage']}{retro}｜{r['strategy_id']} v{r['strategy_version']}｜{r['run_id']}"
        )
    return "\n".join(lines)


def _format_news(settings: Settings, args: list[str]) -> str:
    symbol = args[0] if args else None
    res = get_news_brief(settings, symbol=symbol, limit=15, sanitize=True)
    return str(res["text_summary"])


def _format_plan_execution(stage_cn: str, res: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"【{stage_cn}完成】{res['strategy_id']} v{res['strategy_version']}｜{res['as_of_date']}",
            f"- 归档编号：{res['run_id']}",
            f"- 标的池 {res['universe_count']} 只 → 候选 {res['candidate_count']} 只｜缺口 {res['gap_count']} 条｜AI 调用 {res['ai_calls']} 次",
            _MANUAL_ONLY_NOTICE,
        ]
    )


def _format_exit_check(res: dict[str, Any]) -> str:
    advices = res.get("advices") or []
    header = (
        f"【持仓退出检查】{res['strategy_id']} v{res['strategy_version']}｜{res['as_of_date']}｜"
        f"持仓 {res['positions_count']} 只"
    )
    if not advices:
        return f"{header}\n- 当前无持仓记录。"
    lines = [header]
    for adv in advices:
        ret = adv.get("return_pct")
        ret_str = f"{ret:+.2f}%" if isinstance(ret, (int, float)) else "—"
        lines.append(
            f"- {adv['symbol']} [{adv['action']}] 收益 {ret_str}｜{adv['reason']}"
        )
    lines.append(_MANUAL_ONLY_NOTICE)
    return "\n".join(lines)


def handle_bridge_command(
    settings: Settings,
    chat_id: str | int,
    text: str,
    *,
    allowed_chat_ids: Iterable[str | int] | None = None,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    now: datetime | None = None,
) -> BridgeResponse:
    """解析并路由单条对话指令；强制校验白名单，所有回复强制通过零泄漏脱敏闸门。"""
    cid = str(chat_id).strip()
    chat_fp = make_target_fp("telegram", cid or "unknown")
    allow_set = (
        {str(x).strip() for x in allowed_chat_ids if str(x).strip()}
        if allowed_chat_ids is not None
        else set(get_telegram_credentials(settings)["allowed_chat_ids"])
    )

    cmd, args = _parse_command(text)
    if not allow_set or cid not in allow_set:
        return BridgeResponse(
            authorized=False,
            command=cmd or "(empty)",
            reply_text="未授权会话：当前 chat_id 不在允许白名单内，请求已拒绝。",
            ok=False,
            chat_fp=chat_fp,
        )

    if not cmd:
        raw_reply = _format_help()
        ok = True
    else:
        try:
            ok = True
            if cmd in ("/help", "/start"):
                raw_reply = _format_help()
            elif cmd == "/doctor":
                raw_reply = _format_doctor(settings)
            elif cmd == "/strategies":
                raw_reply = _format_strategies(settings, strategy_registry=strategy_registry)
            elif cmd == "/accounts":
                raw_reply = _format_accounts(settings)
            elif cmd == "/runs":
                raw_reply = _format_runs(settings, args)
            elif cmd == "/news":
                raw_reply = _format_news(settings, args)
            elif cmd == "/draft":
                if not args:
                    raw_reply = "用法：/draft <策略ID> [YYYY-MM-DD]"
                    ok = False
                else:
                    as_of = args[1] if len(args) >= 2 else None
                    res = execute_draft(
                        settings,
                        args[0],
                        as_of_date=as_of,
                        strategy_registry=strategy_registry,
                        fetcher=fetcher,
                        now=now,
                    )
                    raw_reply = _format_plan_execution("盘后初选", res)
            elif cmd == "/confirm":
                if not args:
                    raw_reply = "用法：/confirm <策略ID> [YYYY-MM-DD]"
                    ok = False
                else:
                    as_of = args[1] if len(args) >= 2 else None
                    res = execute_confirm(
                        settings,
                        args[0],
                        as_of_date=as_of,
                        strategy_registry=strategy_registry,
                        fetcher=fetcher,
                        now=now,
                    )
                    raw_reply = _format_plan_execution("交易前复核", res)
            elif cmd == "/exit":
                if not args:
                    raw_reply = "用法：/exit <策略ID> [YYYY-MM-DD]"
                    ok = False
                else:
                    as_of = args[1] if len(args) >= 2 else None
                    res = execute_check_exit(
                        settings,
                        args[0],
                        as_of_date=as_of,
                        strategy_registry=strategy_registry,
                        fetcher=fetcher,
                        now=now,
                    )
                    raw_reply = _format_exit_check(res)
            else:
                raw_reply = f"未识别的指令：{cmd}。发送 /help 查看可用指令。"
                ok = False
        except Exception as exc:
            ok = False
            safe_msg = sanitize_channel_text(f"{type(exc).__name__}: {exc}", settings)
            raw_reply = f"指令 {cmd} 执行失败：{safe_msg}"

    safe_reply = guard_outbound_text(raw_reply, settings)
    return BridgeResponse(
        authorized=True,
        command=cmd or "/help",
        reply_text=safe_reply,
        ok=ok,
        chat_fp=chat_fp,
    )


def poll_and_dispatch_telegram(
    settings: Settings,
    *,
    offset: int | None = None,
    timeout: int = 15,
    allowed_chat_ids: Iterable[str | int] | None = None,
    strategy_registry: StrategyRegistry | None = None,
    fetcher: Callable[..., DataResult] | None = None,
    bot_token: str | None = None,
    http: Callable[..., tuple[bytes, datetime]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """执行单次 Telegram 长轮询，对白名单指令完成分发并将脱敏结果回发至原会话。"""
    updates, blocked, next_offset = get_telegram_updates(
        settings,
        offset=offset,
        timeout=timeout,
        allowed_chat_ids=allowed_chat_ids,
        bot_token=bot_token,
        http=http,
    )
    handled: list[dict[str, Any]] = []
    for msg in updates:
        resp = handle_bridge_command(
            settings,
            msg.chat_id,
            msg.text,
            allowed_chat_ids=allowed_chat_ids,
            strategy_registry=strategy_registry,
            fetcher=fetcher,
            now=now,
        )
        send_res = send_telegram_message(
            settings,
            resp.reply_text,
            chat_id=msg.chat_id,
            message_thread_id=msg.message_thread_id,
            enforce_allowlist=False,
            bot_token=bot_token,
            http=http,
            now=now,
        )
        handled.append(
            {
                "update_id": msg.update_id,
                "command": resp.command,
                "ok": resp.ok,
                "send_status": send_res.status,
                "chat_fp": resp.chat_fp,
            }
        )
    return {
        "next_offset": next_offset,
        "handled": handled,
        "blocked": blocked,
    }
