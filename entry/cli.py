"""统一权威 CLI 入口（极薄命令解析与格式化，零核心业务逻辑）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from backtest import BacktestCancelledError, FutureDataLeakError, MinuteDailyQuotaError
from core.config import ConfigError, Settings, load_settings
from core.models import DataResult
from entry.channels.contracts import ChannelError, ChannelLeakError
from entry.mcp_server import serve_mcp, serve_mcp_reloading
from entry.plugin_sync import (
    PluginSyncError,
    inspect_plugin_status,
    sync_plugin_runtime,
)
from entry.scheduler import (
    build_schedule_specs,
    render_linux_cron_schedule,
    render_windows_schedule_script,
    write_schedule_script,
)
from entry.workspace import (
    EntryError,
    execute_account_init,
    execute_account_list,
    execute_account_mark,
    execute_account_show,
    execute_apply_confirm_sim,
    execute_backtest_audit,
    execute_backtest_backfill,
    execute_backtest_job_cancel,
    execute_backtest_job_get,
    execute_backtest_job_list,
    execute_backtest_list,
    execute_backtest_panel,
    execute_backtest_report,
    execute_backtest_strategy,
    execute_channels_doctor,
    execute_check_exit,
    execute_cloud_sync,
    execute_confirm,
    execute_draft,
    execute_export_dashboard,
    execute_export_public_site,
    execute_export_report,
    execute_fetch_data,
    execute_history_update,
    execute_minute_cloud_sync,
    execute_news_brief,
    execute_news_collect,
    execute_notify,
    execute_refresh_portal,
    execute_research_arena_forward,
    execute_research_experiments,
    execute_research_factor_report,
    execute_research_factor_study,
    execute_research_factor_study_job_cancel,
    execute_research_factor_study_job_get,
    execute_research_factor_study_job_start,
    execute_research_mine,
    execute_research_multifactor_report,
    execute_research_multifactor_study,
    execute_research_multifactor_study_job_start,
    execute_review,
    execute_telegram_poll,
    init_workspace,
    list_strategy_summaries,
    parse_param_overrides,
    run_data_doctor,
)
from data.http import SourceError
from factors import FactorExecutionError, FactorRegistryError
from ledger import LedgerError
from report import ReportError, build_sanitize_context, sanitize_text
from research import ResearchError, ResearchIsolationError
from strategies import StrategyExecutionError, StrategyRegistryError

_KNOWN_ERRORS = (
    BacktestCancelledError,
    ChannelError,
    ChannelLeakError,
    ConfigError,
    EntryError,
    FactorExecutionError,
    FactorRegistryError,
    FutureDataLeakError,
    LedgerError,
    MinuteDailyQuotaError,
    PluginSyncError,
    ReportError,
    ResearchError,
    ResearchIsolationError,
    SourceError,
    StrategyExecutionError,
    StrategyRegistryError,
    ValueError,
)


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _load_ctx_settings(args: argparse.Namespace) -> Settings:
    return load_settings(getattr(args, "root", None))


def _parse_horizons(raw: str) -> tuple[int, ...]:
    parts = [seg.strip() for seg in raw.split(",") if seg.strip()]
    if not parts:
        raise ValueError("horizons 不能为空")
    out: list[int] = []
    for part in parts:
        val = int(part)
        if val < 1:
            raise ValueError(f"horizon 必须为正整数: {part!r}")
        if val not in out:
            out.append(val)
    return tuple(out)


def _parse_multi_str_list(items: Sequence[str] | None) -> list[str] | None:
    if not items:
        return None
    out: list[str] = []
    for raw in items:
        for seg in str(raw).split(","):
            cleaned = seg.strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out or None


def _cmd_init(args: argparse.Namespace) -> int:
    target = args.target if args.target is not None else getattr(args, "root", None)
    res = init_workspace(target)
    if args.json:
        _print_json(res)
        return 0
    print(f"私人工作区已就绪：{res['root']}")
    print(f"- 新建目录：{', '.join(res['created_dirs']) if res['created_dirs'] else '无（已存在）'}")
    print(f"- config.toml：{res['config_toml']}｜.env.example：{res['env_example']}")
    if not res["has_env_file"]:
        print("- 提示：暂未检测到 .env，可按需复制 .env.example 为 .env 并填入个人凭据。")
    return 0


def _cmd_data_doctor(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = run_data_doctor(settings, probe=args.probe)
    if args.json:
        _print_json(res)
        return 0
    print(f"数据源能力体检（{res['checked_at']}）：")
    for ds in res["datasets"]:
        wait_sec = ds.get("retry_after_seconds") or 0
        wait_suffix = f"，冷却恢复还需 {int(wait_sec)}s" if wait_sec > 0 else ""
        print(f"- {ds['display']}（候选：{', '.join(ds['candidates']) or '无'}{wait_suffix}）")
        for pend in ds["pending"]:
            print(f"  · 未就绪 {pend['source']}：{pend['reason']}")
        for pr in ds.get("probes") or []:
            status_txt = f"成功 {pr['count']} 条" if pr["ok"] else f"失败 {pr.get('error_code')}"
            date_suffix = ""
            if pr.get("probe_date"):
                if pr.get("fallback_from"):
                    date_suffix = f" [日期 {pr['probe_date']}，由 {pr['fallback_from']} 回退]"
                else:
                    date_suffix = f" [日期 {pr['probe_date']}]"
            print(f"  · 探测 {pr['source']} ({pr['shape']})：{status_txt}{date_suffix}，耗时 {pr['duration_sec']}s")
    hist = res.get("history")
    if hist:
        dk = hist.get("daily_k") or {}
        rows_cnt = dk.get("rows") if dk.get("rows") is not None else dk.get("row_count")
        syms_cnt = dk.get("symbols") if dk.get("symbols") is not None else dk.get("symbol_count")
        print(
            f"- 本地历史库：已就绪（{rows_cnt} 行 / {syms_cnt} 只，"
            f"{dk.get('min_date')} ~ {dk.get('max_date')}）"
        )
    else:
        print("- 本地历史库：未初始化")
    return 0


def _cmd_data_fetch(args: argparse.Namespace, *, fetcher: Callable[..., DataResult] | None = None) -> int:
    settings = _load_ctx_settings(args)
    res = execute_fetch_data(
        settings,
        args.dataset,
        shape=args.shape,
        symbol=args.symbol,
        symbols=_parse_multi_str_list(args.symbols),
        trade_date=args.trade_date,
        start=args.start,
        end=args.end,
        fields=_parse_multi_str_list(args.fields),
        required_fields=_parse_multi_str_list(args.required_fields),
        include_seats=args.include_seats,
        board_code=args.board_code,
        board_type=args.board_type,
        taxonomy=args.taxonomy,
        pool_type=args.pool_type,
        stage=args.stage,
        scope=args.scope,
        window_days=args.window_days,
        lookback_days=args.lookback_days,
        extra_params=parse_param_overrides(args.param),
        limit=args.limit,
        offset=args.offset,
        fetcher=fetcher,
    )
    if args.json:
        _print_json(res)
        return 0
    trunc_note = f"（已截断，limit={res['limit']}）" if res.get("truncated") else ""
    print(
        f"数据查询：{res['label']}（{res['dataset']} / {res['shape']}）｜状态：{res['status']}｜"
        f"来源：{res['source'] or '无'}｜返回 {res['returned_count']}/{res['total_count']} 条{trunc_note}"
    )
    for row in res["records"]:
        print(f"- {json.dumps(row, ensure_ascii=False)}")
    for gap in res["gaps"]:
        print(f"  · 缺口 [{gap['code']}] {gap['message']}")
    for note in res["notes"]:
        print(f"  · 说明：{note}")
    return 0


def _cmd_data_history_update(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_history_update(
        settings,
        args.date,
        scheduled=args.scheduled,
        check_calendar=not args.no_check_calendar,
    )
    if args.json:
        _print_json(res)
        return 0
    if res.get("skipped"):
        print(f"已跳过盘后日线历史更新：{res.get('reason')}")
        return 0
    print(
        f"本地历史日线库更新完成（模式 {res['mode']}）：{res['rows']} 行 / {res['symbols']} 只，"
        f"区间 {res['min_date']} ~ {res['max_date']}，替换 {res['replaced_rows']} 行（变更 {res['changed_rows']} 行），"
        f"耗时 {res['duration_sec']}s"
    )
    return 0


def _cmd_strategy_list(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    items = list_strategy_summaries(settings, visibility=args.visibility, include_path=False)
    if args.json:
        _print_json({"strategies": items, "count": len(items)})
        return 0
    if not items:
        print("未发现已注册策略。")
        return 0
    for st in items:
        sched = st["schedule"]
        print(
            f"- {st['id']} v{st['version']} [{st['visibility']}]｜{st['name']}｜"
            f"窗口: draft={sched['draft']}, confirm={sched['confirm']}｜AI={st['uses_ai_evidence']}"
        )
    return 0


def _cmd_run_draft(args: argparse.Namespace, *, fetcher: Callable[..., DataResult] | None = None) -> int:
    settings = _load_ctx_settings(args)
    overrides = parse_param_overrides(args.param)
    res = execute_draft(
        settings,
        args.strategy_id,
        args.date,
        param_overrides=overrides,
        retrospective=args.retrospective,
        scheduled=args.scheduled,
        check_calendar=not args.no_check_calendar,
        mark_account=not args.no_mark_account,
        export_html=args.export_report,
        refresh_portal=not args.no_refresh_portal,
        fetcher=fetcher,
    )
    if args.json:
        _print_json(res)
        return 0
    if res.get("skipped"):
        print(f"已跳过盘后初选：{res.get('reason')}")
        return 0
    retro_tag = " [事后补查]" if res.get("retrospective") else ""
    print(
        f"盘后初选已归档{retro_tag}：{res['run_id']}（{res['as_of_date']}，"
        f"标的池 {res['universe_count']} 只 → 候选 {res['candidate_count']} 只，缺口 {res['gap_count']} 条）"
    )
    mark = res.get("account_mark")
    if isinstance(mark, dict):
        if mark.get("skipped"):
            print(f"- 模拟账本盯市已跳过：{mark.get('reason')}")
        else:
            snap = mark.get("snapshot") or {}
            print(
                f"- 模拟账本盘后盯市：{mark.get('account_id')}（{mark.get('trading_day')}），"
                f"累计收益 {snap.get('total_return_pct', 0.0):+.2f}%"
            )
    if "report" in res:
        print(res["report"]["chat_summary"])
        print(f"HTML 已导出：{res['report']['html_path']}")
    return 0


def _cmd_run_confirm(args: argparse.Namespace, *, fetcher: Callable[..., DataResult] | None = None) -> int:
    settings = _load_ctx_settings(args)
    overrides = parse_param_overrides(args.param)
    res = execute_confirm(
        settings,
        args.strategy_id,
        args.date,
        draft_run_id=args.draft_run_id,
        param_overrides=overrides,
        retrospective=args.retrospective,
        scheduled=args.scheduled,
        check_calendar=not args.no_check_calendar,
        auto_sim=args.auto_sim,
        export_html=args.export_report,
        refresh_portal=not args.no_refresh_portal,
        fetcher=fetcher,
    )
    if args.json:
        _print_json(res)
        return 0
    if res.get("skipped"):
        print(f"已跳过交易前复核：{res.get('reason')}")
        return 0
    retro_tag = " [事后补查]" if res.get("retrospective") else ""
    print(
        f"交易前复核已归档{retro_tag}：{res['run_id']}（基于初选 {res['source_run_id']}，"
        f"复核 {res['candidate_count']} 只，缺口 {res['gap_count']} 条）"
    )
    sim = res.get("sim")
    if isinstance(sim, dict):
        if sim.get("already_applied"):
            print(f"- 模拟推进已跳过：{sim.get('reason')}")
        else:
            created_tag = "（新建账户）" if sim.get("created_account") else ""
            print(
                f"- 前向模拟推进{created_tag}：{sim.get('account_id')}｜"
                f"成交 {sim.get('filled_count', 0)} 笔 / 拒单 {sim.get('rejected_count', 0)} 笔"
            )
    if "report" in res:
        print(res["report"]["chat_summary"])
        print(f"HTML 已导出：{res['report']['html_path']}")
    return 0


def _cmd_run_check_exit(args: argparse.Namespace, *, fetcher: Callable[..., DataResult] | None = None) -> int:
    settings = _load_ctx_settings(args)
    overrides = parse_param_overrides(args.param)
    res = execute_check_exit(
        settings,
        args.strategy_id,
        args.date,
        strategy_version=args.version,
        param_overrides=overrides,
        fetcher=fetcher,
    )
    if args.json:
        _print_json(res)
        return 0
    print(
        f"持仓退出检查：{res['account_id']}（{res['as_of_date']}，当前持仓 {res['positions_count']} 只）"
    )
    if not res["advices"]:
        print("- 当前模拟账户空仓，无需退出检查。")
        return 0
    for adv in res["advices"]:
        px = f"{adv['current_price']:.2f} 元" if adv.get("current_price") is not None else "—"
        ret = f"{adv['return_pct']:+.2f}%" if adv.get("return_pct") is not None else "—"
        label = f"{adv['name']}（{adv['symbol']}）" if adv.get("name") else adv["symbol"]
        print(
            f"- {label} [{adv['action']}] 现价 {px}｜收益 {ret}｜"
            f"可卖 {adv.get('sellable_shares', 0)} / 锁仓 {adv.get('locked_today_shares', 0)}｜{adv['reason']}"
        )
    return 0


def _cmd_account_list(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_account_list(settings)
    if args.json:
        _print_json(res)
        return 0
    defs = res["defaults"]
    print(
        f"默认建账配置：初始资金 {defs['initial_cash_cents'] / 100:.2f} 元｜"
        f"佣金万分之 {defs['commission_rate_bps']}（最低 {defs['min_commission_cents'] / 100:.2f} 元）｜"
        f"卖出印花税万分之 {defs['stamp_tax_sell_bps']}｜双边滑点万分之 {defs['slippage_bps']}"
    )
    if not res["accounts"]:
        print("尚无已初始化的前向模拟账户。")
        return 0
    for acc in res["accounts"]:
        ret_s = f"{acc['total_return_pct']:+.2f}%" if acc.get("total_return_pct") is not None else "—"
        print(
            f"- {acc['account_id']}｜持仓 {acc['positions_count']} 只｜"
            f"现金 {acc['cash_cents'] / 100:.2f} 元 / 本金 {acc['initial_cash_cents'] / 100:.2f} 元｜"
            f"累计收益 {ret_s}（净值日 {acc.get('latest_nav_day') or '—'}）"
        )
    return 0


def _cmd_account_show(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_account_show(
        settings,
        args.strategy_id,
        strategy_version=args.version,
        events_limit=args.limit,
    )
    if args.json:
        _print_json(res)
        return 0
    acc = res["account"]
    latest = res.get("latest_nav")
    ret_s = f"{latest['total_return_pct']:+.2f}%（{latest['trading_day']}）" if latest else "尚无净值快照"
    print(
        f"前向模拟账户：{acc['account_id']}｜本金 {acc['initial_cash_cents'] / 100:.2f} 元｜"
        f"现金 {acc['cash_cents'] / 100:.2f} 元｜已实现盈亏 {acc['realized_pnl_cents'] / 100:+.2f} 元｜"
        f"累计收益 {ret_s}"
    )
    positions = acc.get("positions") or {}
    if positions:
        for sym, pos in sorted(positions.items()):
            print(
                f"- 持仓 {sym}：{pos['total_shares']} 股（可卖 {pos['sellable_shares']} / 锁仓 {pos['locked_today_shares']}）｜"
                f"成本 {pos['cost_basis_cents'] / 100:.2f} 元｜买入日 {pos['last_buy_day']}"
            )
    else:
        print("- 当前空仓。")
    return 0


def _cmd_account_init(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_account_init(
        settings,
        args.strategy_id,
        strategy_version=args.version,
        initial_cash_cents=args.initial_cash_cents,
        initial_cash_yuan=args.initial_cash_yuan,
        commission_rate_bps=args.commission_rate_bps,
        min_commission_cents=args.min_commission_cents,
        stamp_tax_sell_bps=args.stamp_tax_sell_bps,
        slippage_bps=args.slippage_bps,
        trading_day=args.date,
    )
    if args.json:
        _print_json(res)
        return 0
    acc = res["account"]
    fees = acc["fees"]
    print(
        f"已初始化前向模拟账户：{acc['account_id']}｜初始本金 {acc['initial_cash_cents'] / 100:.2f} 元｜"
        f"佣金万分之 {fees['commission_rate_bps']}（最低 {fees['min_commission_cents'] / 100:.2f} 元）｜"
        f"印花税万分之 {fees['stamp_tax_sell_bps']}｜滑点万分之 {fees['slippage_bps']}"
    )
    return 0


def _cmd_account_mark(args: argparse.Namespace, *, fetcher: Callable[..., DataResult] | None = None) -> int:
    settings = _load_ctx_settings(args)
    res = execute_account_mark(
        settings,
        args.strategy_id,
        args.date,
        strategy_version=args.version,
        refresh_portal=not args.no_refresh_portal,
        fetcher=fetcher,
    )
    if args.json:
        _print_json(res)
        return 0
    snap = res["snapshot"]
    print(
        f"盘后盯市完成：{res['account_id']}（{res['trading_day']}）｜"
        f"总资产 {snap['equity_cents'] / 100:.2f} 元｜累计收益 {snap['total_return_pct']:+.2f}%｜"
        f"缺价暂估标的：{', '.join(snap['missing_price_symbols']) if snap['missing_price_symbols'] else '无'}"
    )
    return 0


def _cmd_account_apply_confirm(args: argparse.Namespace, *, fetcher: Callable[..., DataResult] | None = None) -> int:
    settings = _load_ctx_settings(args)
    res = execute_apply_confirm_sim(settings, args.run_id, fetcher=fetcher)
    if args.json:
        _print_json(res)
        return 0
    if res.get("already_applied"):
        print(f"已跳过模拟推进：{res.get('reason')}")
        return 0
    print(
        f"已按复核归档 {res['run_id']} 推进模拟账户 {res['account_id']}："
        f"成交 {res.get('filled_count', 0)} 笔 / 拒单 {res.get('rejected_count', 0)} 笔"
    )
    return 0


def _cmd_review(args: argparse.Namespace, *, fetcher: Callable[..., DataResult] | None = None) -> int:
    settings = _load_ctx_settings(args)
    horizons = _parse_horizons(args.horizons)
    res = execute_review(settings, args.run_id, args.date, horizons=horizons, fetcher=fetcher)
    if args.json:
        _print_json(res)
        return 0
    print(
        f"原名单观察复盘完成：{res['run_id']}（原计划 {res['plan_date']} → 截止 {res['as_of_date']}，"
        f"修订 r{res['revision']}｜{res['disclaimer']}）"
    )
    for h_key, hs in sorted(res["summary_by_horizon"].items(), key=lambda kv: int(kv[0])):
        mean_s = f"{hs['mean_return_pct']:+.2f}%" if hs["mean_return_pct"] is not None else "—"
        win_s = f"{hs['win_rate_pct']:.1f}%" if hs["win_rate_pct"] is not None else "—"
        print(
            f"- T+{h_key}：已观察 {hs['observed_count']} / 待到达 {hs['pending_count']} / 缺失 {hs['missing_count']}"
            f"｜触发入场 {hs['triggered_count']} 只｜均涨跌 {mean_s}｜红盘率 {win_s}"
        )
    return 0


def _cmd_report_export(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    exported = execute_export_report(
        settings,
        args.run_id,
        output_path=args.output,
        overwrite=args.overwrite,
        prior_run_id=args.prior_run_id,
        include_account=not args.no_account,
        include_account_amounts=args.include_amounts,
    )
    if args.json:
        _print_json(
            {
                "run_id": exported.run_id,
                "html_filename": exported.html_filename,
                "html_path": str(exported.html_path),
                "chat_summary": exported.chat_summary,
                "stats": exported.bundle.stats.to_dict(),
            }
        )
        return 0
    print(exported.chat_summary)
    print(f"\n离线研报文件：{exported.html_path}")
    return 0


def _cmd_report_export_site(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    include_private: list[str] | None = None
    if args.include_private is not None:
        parsed_ids: list[str] = []
        for raw_item in args.include_private:
            for seg in str(raw_item).split(","):
                cleaned = seg.strip()
                if cleaned and cleaned not in parsed_ids:
                    parsed_ids.append(cleaned)
        include_private = parsed_ids
    res = execute_export_public_site(
        settings,
        site_dir=args.site_dir,
        title=args.title,
        include_private_ids=include_private,
        base_url=args.base_url,
        commit=args.commit,
        commit_message=args.commit_message,
    )
    if args.json:
        _print_json(res)
        return 0
    summary = res.get("summary") or {}
    print(
        f"公开静态站已导出：{res['site_dir']}（策略 {summary.get('strategies_count', 0)} 个，"
        f"模拟账户 {summary.get('accounts_count', 0)} 个，公开单期研报 {res['reports_count']} 份，零泄漏校验通过）"
    )
    if res.get("whitelisted_private_ids"):
        print(f"- 白名单脱敏私仓策略（参数/金额已隐藏）：{', '.join(res['whitelisted_private_ids'])}")
    if res.get("excluded_strategy_ids"):
        print(f"- 已排除未公开策略：{', '.join(res['excluded_strategy_ids'])}")
    git_commit = res.get("git_commit")
    if isinstance(git_commit, dict):
        if git_commit.get("committed"):
            print(f"- 独立静态站本地已提交：{git_commit.get('commit_sha')}（未推送远程）")
        else:
            print("- 独立静态站无新增改动，未创建空提交。")
    return 0


def _cmd_report_dashboard(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_export_dashboard(
        settings,
        output_path=args.output,
        title=args.title,
    )
    if args.json:
        _print_json(res)
        return 0
    print(
        f"本机多策略总览看板已刷新：{res['html_path']}"
        f"（模拟账户 {res['accounts_count']} 个，当前持仓 {res['active_positions_count']} 笔，"
        f"成交/拒单 {res['trades_count']} 条，关联离线研报 {res['reports_linked_count']} 份）"
    )
    return 0


def _cmd_report_portal(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_refresh_portal(
        settings,
        backfill_backtests=not args.no_backfill_backtests,
        overwrite_backtests=bool(args.overwrite_backtests),
        refresh_research_indexes=not args.no_research_indexes,
    )
    if args.json:
        _print_json(res)
        return 0
    print(res["chat_summary"])
    return 0


def _cmd_schedule_generate(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    raw_strat = args.strategy
    strat_list: list[str] | None = None
    single_strat: str | None = None
    if raw_strat is not None:
        parts = [seg.strip() for seg in raw_strat.split(",") if seg.strip()]
        if len(parts) == 1:
            single_strat = parts[0]
        elif len(parts) > 1:
            strat_list = parts
        else:
            raise ValueError("--strategy 不能为空")
    if args.no_history_update:
        include_hist = False
    elif args.include_history_update:
        include_hist = True
    else:
        include_hist = True if single_strat is None else False
    if args.no_cloud_sync:
        include_cloud = False
    elif args.include_cloud_sync:
        include_cloud = True
    else:
        include_cloud = True if single_strat is None else False
    specs = build_schedule_specs(
        settings,
        strategy_id=single_strat,
        strategy_ids=strat_list,
        include_history_update=include_hist,
        include_cloud_sync=include_cloud,
        auto_sim=not args.no_auto_sim,
    )
    platform_name = str(getattr(args, "platform", None) or "windows").strip().lower()
    if platform_name == "linux":
        script_text = render_linux_cron_schedule(specs, private_dir=settings.root)
        file_encoding = "utf-8"
        platform_label = "Linux/macOS crontab"
    else:
        script_text = render_windows_schedule_script(specs, private_dir=settings.root)
        file_encoding = "utf-8-sig"
        platform_label = "Windows"
    written_path: Path | None = None
    if args.output:
        written_path = write_schedule_script(script_text, args.output, encoding=file_encoding)
    if args.json:
        _print_json(
            {
                "platform": platform_name,
                "tasks": [s.to_dict() for s in specs],
                "task_count": len(specs),
                "output_path": str(written_path) if written_path else None,
                "script": script_text,
            }
        )
        return 0
    if written_path is not None:
        print(f"已生成 {platform_label} 定时任务脚本（{len(specs)} 条任务）：{written_path}")
    else:
        print(script_text)
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    root = getattr(args, "root", None)
    if getattr(args, "worker", False) or getattr(args, "no_reload", False):
        serve_mcp(root=root)
    else:
        serve_mcp_reloading(root=root)
    return 0


def _print_backtest_summary(res: dict[str, Any]) -> None:
    m = res.get("metrics") or {}
    rf_pct = float(m.get("risk_free_rate_annual", 0.02)) * 100.0
    bi_turn = m.get("bilateral_annualized_turnover_pct")
    one_turn = m.get("annualized_turnover_pct")
    if bi_turn is None and one_turn is not None:
        bi_turn = float(one_turn) * 2.0
    turn_str = (
        f"双边年化换手 {float(bi_turn):.1f}%（单边 {float(one_turn):.1f}%）"
        if bi_turn is not None and one_turn is not None
        else "—"
    )
    win_str = f"{m['win_rate_pct']:.2f}%" if m.get("win_rate_pct") is not None else "—"
    pl_str = f"{m['profit_loss_ratio']:.2f}" if m.get("profit_loss_ratio") is not None else "—"
    fees_yuan = float(m.get("total_fees_cents") or 0) / 100.0
    print(
        f"历史回测完成：{res['backtest_id']}（模式 {res['mode']}｜后端 {res['backend']}｜"
        f"{res['start_date']} ~ {res['end_date']}）"
    )
    print(
        f"- 累计收益 {m.get('total_return_pct', 0.0):+.2f}%｜年化 {m.get('annualized_return_pct', 0.0):+.2f}%｜"
        f"最大回撤 {m.get('max_drawdown_pct', 0.0):.2f}%｜Sharpe(Rf={rf_pct:g}%) {m.get('sharpe_ratio') if m.get('sharpe_ratio') is not None else '—'}｜"
        f"平仓胜率 {win_str}｜盈亏比 {pl_str}｜{turn_str}｜总费用(含滑点) {fees_yuan:,.2f} 元｜"
        f"成交 {res.get('trades_count', 0)} 笔｜除权 {res.get('corporate_actions_count', 0)} 次"
    )
    for b in res.get("benchmarks") or []:
        if b.get("missing_reason"):
            print(f"- 基准对比 {b.get('name')}({b.get('board_code')})：缺数（{b['missing_reason']}）")
        else:
            b_sh = b.get("sharpe_ratio")
            excess_parts = [f"年化超额 {b.get('excess_annualized_return_pct', 0.0):+.2f}%"]
            b_ir = b.get("information_ratio")
            if b_ir is not None:
                excess_parts.append(f"IR {float(b_ir):.2f}")
            b_ex_mdd = b.get("excess_max_drawdown_pct")
            if b_ex_mdd is not None:
                excess_parts.append(f"超额回撤 {float(b_ex_mdd):.2f}%")
            print(
                f"- 基准对比 {b.get('name')}({b.get('board_code')})："
                f"基准 {b.get('total_return_pct', 0.0):+.2f}%（年化 {b.get('annualized_return_pct', 0.0):+.2f}%｜"
                f"回撤 {b.get('max_drawdown_pct', 0.0):.2f}%｜Sharpe {b_sh if b_sh is not None else '—'}）｜"
                f"超额 {b.get('excess_return_pct', 0.0):+.2f}%（{'｜'.join(excess_parts)}）"
            )
    for warn in res.get("coverage_warnings") or []:
        print(f"- 警告：{warn}")
    rep = res.get("report")
    if isinstance(rep, dict) and rep.get("report_rel_path"):
        print(f"- 离线脱敏回测报告：{rep['report_rel_path']}｜历史回测中心：{rep.get('hub_rel_path') or 'data/backtests/index.html'}")


_PROGRESS_PHASE_LABELS: dict[str, str] = {
    "load_panel": "加载面板",
    "index_memory": "构建索引",
    "precompute_factors": "预计算因子",
    "strategy_loop": "逐日回测",
    "polars_signals": "计算信号",
    "csr_pack": "打包行情",
    "kernel_exec": "撮合核执行",
    "backfill": "增量回填",
    "done": "完成",
}


def _format_progress_line(evt: dict[str, Any], *, prefix: str = "回测") -> str:
    phase = str(evt.get("phase") or "")
    dataset = str(evt.get("dataset") or "").strip()
    label = dataset if dataset else _PROGRESS_PHASE_LABELS.get(phase, str(evt.get("message") or phase or "进行中"))
    done_n = evt.get("day_index")
    if done_n is None:
        done_n = evt.get("completed_days", evt.get("done"))
    total_n = evt.get("total_days")
    if total_n is None:
        total_n = evt.get("total")

    parts: list[str] = []
    if isinstance(total_n, int) and total_n > 0 and isinstance(done_n, int) and done_n > 0:
        pct = evt.get("pct")
        pct_val = float(pct) if isinstance(pct, (int, float)) else (done_n / total_n * 100.0)
        parts.append(f"[{prefix}] {label} {done_n}/{total_n} ({pct_val:.0f}%)")
    else:
        parts.append(f"[{prefix}] {label}...")

    cur_date = evt.get("current_date")
    if cur_date and phase not in ("load_panel", "index_memory", "precompute_factors"):
        parts[0] = f"{parts[0]} {cur_date}"

    elapsed = evt.get("elapsed_sec")
    if isinstance(elapsed, (int, float)):
        parts.append(f"已耗 {float(elapsed):.1f}s")
    eta = evt.get("eta_sec")
    if isinstance(eta, (int, float)) and phase != "done" and float(eta) > 0:
        parts.append(f"预计剩余 {float(eta):.1f}s")
    return " | ".join(parts)


def _make_stderr_progress_printer(prefix: str = "回测") -> Callable[[dict[str, Any]], None]:
    def _cb(evt: dict[str, Any]) -> None:
        line = _format_progress_line(evt, prefix=prefix)
        print(line, file=sys.stderr, flush=True)

    return _cb


def _cmd_backtest_strategy(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    overrides = parse_param_overrides(args.param)
    progress_cb = None if args.no_progress else _make_stderr_progress_printer("回测")
    res = execute_backtest_strategy(
        settings,
        args.strategy_id,
        args.start,
        args.end,
        execution_price_mode=args.mode,
        param_overrides=overrides,
        rebalance_every_n_days=args.rebalance_every,
        carry_pending_sells=not args.no_carry_pending_sells,
        financial_restatement_cooldown_days=args.restatement_cooldown_days,
        max_daily_amount_participation_pct=args.max_participation_pct,
        save=args.save,
        progress_callback=progress_cb,
    )
    if args.json:
        _print_json(res)
        return 0
    _print_backtest_summary(res)
    return 0


def _cmd_backtest_panel(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    overrides = parse_param_overrides(args.param)
    progress_cb = None if args.no_progress else _make_stderr_progress_printer("回测")
    res = execute_backtest_panel(
        settings,
        args.start,
        args.end,
        strategy_id=args.strategy,
        backend=args.backend,
        execution_price_mode=args.mode,
        rebalance_every_n_days=args.rebalance_every,
        signal_params=overrides,
        carry_pending_sells=not args.no_carry_pending_sells,
        financial_restatement_cooldown_days=args.restatement_cooldown_days,
        max_daily_amount_participation_pct=args.max_participation_pct,
        build_rust=args.build_rust,
        save=args.save,
        progress_callback=progress_cb,
    )
    if args.json:
        _print_json(res)
        return 0
    _print_backtest_summary(res)
    return 0


def _cmd_backtest_backfill(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    ds_list = [seg.strip() for seg in str(args.datasets).split(",") if seg.strip()]
    if not ds_list:
        raise ValueError("--datasets 不能为空")
    progress_cb = None if args.no_progress else _make_stderr_progress_printer("回填")
    res = execute_backtest_backfill(
        settings,
        ds_list,
        args.start,
        args.end,
        overwrite=args.overwrite,
        progress_callback=progress_cb,
    )
    if args.json:
        _print_json(res)
        return 0
    print(f"历史辅助数据增量回填完成（共 {res['count']} 项）：")
    for ds_name, info in res["datasets"].items():
        print(f"- {ds_name}：写入/累计 {info.get('rows', info.get('total_rows', 0))} 行")
    return 0


def _cmd_backtest_audit(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_backtest_audit(settings, write_report=not args.no_write_report)
    if args.json:
        _print_json(res)
        return 0
    dk = res.get("daily_k") or {}
    status_label = "通过（无 stop 阻断项）" if res.get("ok") else "存在阻断级异常（stop）"
    print(
        f"历史库全表体检{status_label}｜daily_k={dk.get('total_rows', 0)}行({dk.get('min_date')}~{dk.get('max_date')})"
    )
    print(
        f"- 分级统计：stop={res.get('stop_count', 0)}｜review={res.get('review_count', 0)}｜auto={res.get('auto_count', 0)}"
    )
    print(
        f"- 日线四规则：重复={dk.get('dup_rows', 0)}｜异常价={dk.get('bad_price_rows', 0)}｜"
        f"OHLC倒挂={dk.get('bad_ohlc_rows', 0)}｜均价偏离={dk.get('vwap_mismatch_rows', 0)}"
        f"(.BJ={dk.get('vwap_mismatch_bj_rows', 0)})"
    )
    if res.get("report_file"):
        print(f"- 体检报告：{res['report_file']}")
    return 0 if res.get("ok") else 2


def _cmd_backtest_cloud_sync(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    m_freqs = ("5m", "1m") if args.minute_freq == "both" else (args.minute_freq,)
    cloud_extra: dict[str, Any] = {}
    if args.parent_folder is not None:
        cloud_extra["parent_folder_name"] = args.parent_folder or None
    res = execute_cloud_sync(
        settings,
        as_of_date=args.date,
        scheduled=args.scheduled,
        check_calendar=not args.no_check_calendar,
        skip_update=args.skip_update,
        skip_aux=args.skip_aux,
        refresh_financial_events=not args.no_refresh_financial_events,
        skip_upload=args.skip_upload,
        include_adjusted_daily=not args.no_adjusted,
        include_minute=True if args.include_minute else None,
        minute_freqs=m_freqs,
        catchup=args.catchup,
        folder_name=args.folder,
        **cloud_extra,
    )
    if args.json:
        _print_json(res)
        return 0
    if res.get("skipped"):
        print(f"云端归档同步已跳过（{res.get('as_of_date')}）：{res.get('reason')}")
        return 0
    exp = res.get("archive_export") or {}
    gds = res.get("gdrive_sync") or {}
    ms = res.get("minute_sync")
    fe = (res.get("aux_backfill") or {}).get("financial_events")
    print(
        f"云端统一字段归档与增量同步完成（截止 {res.get('as_of_date')}｜耗时 {res.get('duration_sec')}s）："
    )
    print(
        f"- 归档目录：{exp.get('archive_dir')}（{exp.get('total_files', 0)} 个文件，"
        f"{round(float(exp.get('total_bytes', 0)) / (1024 * 1024), 2)} MB）"
    )
    if isinstance(fe, dict) and fe.get("skipped") and fe.get("reason"):
        print(f"- 周频财报事件提示：{fe.get('reason')}")
    if gds:
        print(
            f"- Google Drive（{gds.get('folder_path')}）：新增 {gds.get('uploaded_count', 0)}｜"
            f"覆盖更新 {gds.get('updated_count', 0)}｜未变跳过 {gds.get('skipped_count', 0)}"
        )
    if ms:
        print(
            f"- 分钟线云端归档（{','.join(ms.get('freqs', []))}）：完成 {ms.get('completed_count', 0)} 月｜"
            f"跳过 {ms.get('skipped_count', 0)} 月｜累计 {ms.get('total_rows_processed', 0)} 行"
            + (f"｜告警：{ms.get('quota_exhausted')}" if ms.get("quota_exhausted") else "")
        )
    return 0


def _cmd_backtest_minute_sync(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    freqs = ("5m", "1m") if args.freq == "both" else (args.freq,)
    months = [seg.strip() for seg in str(args.months).split(",") if seg.strip()] if args.months else None

    def _progress(evt: dict[str, Any]) -> None:
        print(
            f"[分钟线归档] {evt.get('phase')} {evt.get('freq')} {evt.get('month')} "
            f"({evt.get('completed')}/{evt.get('total')}) rows={evt.get('rows', '-')} "
            f"elapsed={evt.get('elapsed_sec')}s",
            file=sys.stderr,
            flush=True,
        )

    min_extra: dict[str, Any] = {}
    if args.parent_folder is not None:
        min_extra["parent_folder_name"] = args.parent_folder or None
    res = execute_minute_cloud_sync(
        settings,
        freqs=freqs,
        start_date=args.start,
        end_date=args.end,
        months=months,
        reverse=not args.no_reverse,
        max_workers=args.max_workers,
        requests_per_minute=args.rpm,
        upload=not args.skip_upload,
        cleanup_local=not args.keep_local,
        overwrite=args.overwrite,
        folder_name=args.folder,
        progress_callback=None if args.no_progress else _progress,
        **min_extra,
    )
    if args.json:
        _print_json(res)
        return 0
    print(
        f"历史分钟线云端归档完成（周期={','.join(res['freqs'])}｜耗时 {res['duration_sec']}s）："
        f"完成 {res['completed_count']} 月｜跳过 {res['skipped_count']} 月｜累计 {res['total_rows_processed']} 行"
    )
    return 0


def _cmd_backtest_list(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_backtest_list(settings, limit=args.limit)
    if args.json:
        _print_json(res)
        return 0
    print(f"历史回测归档（共 {res['total_count']} 份｜Rust C-ABI 加速核：{'已就绪' if res['rust_kernel_ready'] else '未编译/回退Python'}）：")
    for item in res["backtests"]:
        print(
            f"- {item['backtest_id']}｜{item['strategy_id']} [{item['mode']}/{item['backend']}]｜"
            f"{item['start_date']} ~ {item['end_date']}"
        )
    return 0


def _cmd_backtest_report(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_backtest_report(
        settings,
        backtest_id=args.backtest_id,
        strategy_id=args.strategy,
        output_path=args.output,
        overwrite=bool(args.overwrite),
        backfill_missing=bool(args.backfill_missing),
        rebuild_hub=not args.no_rebuild_hub,
    )
    if args.json:
        _print_json(res)
        return 0
    print(res["chat_summary"])
    return 0


def _cmd_backtest_jobs(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    if args.job_id:
        try:
            job = execute_backtest_job_get(settings, args.job_id)
        except FileNotFoundError as exc:
            raise EntryError(str(exc)) from exc
        if args.json:
            _print_json({"job": job})
            return 0
        prog = job.get("progress") or {}
        print(
            f"后台回测任务：{job['job_id']}｜状态 {job['status']}｜"
            f"{job.get('strategy_id') or job.get('mode')} ({job['start_date']} ~ {job['end_date']})"
        )
        print(
            f"- 进度：{prog.get('phase') or '—'} {prog.get('day_index', 0)}/{prog.get('total_days', 0)} "
            f"({prog.get('pct', 0.0):.1f}%)｜已耗 {prog.get('elapsed_sec', 0.0)}s"
        )
        if job.get("backtest_id"):
            print(f"- 回测 ID：{job['backtest_id']}")
        if job.get("error"):
            print(f"- 错误：{job['error']}")
        return 0

    res = execute_backtest_job_list(settings, limit=args.limit, status=args.status)
    if args.json:
        _print_json(res)
        return 0
    print(f"后台回测任务清单（共 {res['count']} 项）：")
    if not res["jobs"]:
        print("- 暂无后台回测任务。")
        return 0
    for job in res["jobs"]:
        prog = job.get("progress") or {}
        print(
            f"- {job['job_id']} [{job['status']}]｜{job.get('strategy_id') or job.get('mode')}｜"
            f"{job['start_date']} ~ {job['end_date']}｜{prog.get('phase') or '—'} ({prog.get('pct', 0.0):.0f}%)"
        )
    return 0


def _cmd_backtest_cancel(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    try:
        job = execute_backtest_job_cancel(settings, args.job_id)
    except FileNotFoundError as exc:
        raise EntryError(str(exc)) from exc
    if args.json:
        _print_json({"job": job})
        return 0
    if job.get("already_finished"):
        print(f"后台回测任务 {job['job_id']} 已处于终态（{job['status']}），无需取消。")
    else:
        print(f"已取消后台回测任务：{job['job_id']}（当前状态：{job['status']}）")
    return 0


def _cmd_news_collect(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    src_list = [seg.strip() for seg in str(args.sources).split(",") if seg.strip()]
    res = execute_news_collect(
        settings,
        sources=src_list or ("cninfo", "fuyao_flash", "fuyao_topic"),
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        persist=not args.no_persist,
    )
    if args.json:
        _print_json(res)
        return 0
    print(res["text_summary"])
    return 0


def _cmd_news_brief(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_news_brief(
        settings,
        symbol=args.symbol,
        as_of_date=args.as_of,
        sentiment=args.sentiment,
        keyword=args.keyword,
        limit=args.limit,
    )
    if args.json:
        _print_json(res)
        return 0
    print(res["text_summary"])
    return 0


def _cmd_channel_doctor(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_channels_doctor(settings)
    if args.json:
        _print_json(res)
        return 0
    print("消息通道体检：")
    for name, info in (res.get("channels") or {}).items():
        status = "就绪" if info.get("ready") else "未就绪"
        print(f"- {name}：{status}")
    return 0


def _cmd_channel_send(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_notify(
        settings,
        args.channel,
        text=args.text,
        run_id=args.run_id,
        title=args.title or "",
        trading_day=args.trading_day,
        stage=args.stage,
        dry_run=args.dry_run,
        force=args.force,
    )
    if args.json:
        _print_json(res)
        return 0
    print(f"通知通道 {res['channel']} 状态：{res['status']}｜{res.get('message') or res.get('error') or ''}")
    return 0


def _cmd_channel_telegram_poll(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_telegram_poll(settings, offset=args.offset, timeout=args.timeout)
    if args.json:
        _print_json(res)
        return 0
    print(
        f"Telegram 长轮询完成：处理 {len(res.get('handled') or [])} 条，"
        f"拦截 {len(res.get('blocked') or [])} 条，next_offset={res.get('next_offset')}"
    )
    return 0


def _cmd_research_mine(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_research_mine(
        settings,
        start_date=args.start,
        end_date=args.end,
        forward_horizon=args.horizon,
        max_trials=args.max_trials,
        backend=args.backend,
        save=not args.no_save,
        export_drafts=not args.no_save,
    )
    if args.json:
        _print_json(res)
        return 0
    print(
        f"自动因子挖掘完成：{res['run_id']}（总尝试 {res['total_trials']}｜通过 OOS {res['passed_count']}｜"
        f"淘汰 {res['rejected_count']}｜异常 {res['error_count']}｜耗时 {res['elapsed_sec']}s）"
    )
    if res["passed_factor_ids"]:
        print(f"- 通过 OOS 闸门（草稿已落盘待人工审阅）：{', '.join(res['passed_factor_ids'])}")
    return 0


def _cmd_research_experiments(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    job_id = getattr(args, "job_id", None)
    cancel_job_id = getattr(args, "cancel_job_id", None)
    if job_id and cancel_job_id:
        raise EntryError("--job-id 与 --cancel-job-id 不能同时指定")
    if cancel_job_id:
        try:
            job = execute_research_factor_study_job_cancel(settings, cancel_job_id)
        except FileNotFoundError as exc:
            raise EntryError(str(exc)) from exc
        if args.json:
            _print_json({"action": "cancel", "job": job})
            return 0
        print(f"后台研究任务 {job['job_id']} 取消结果：状态 {job['status']}")
        return 0
    if job_id:
        try:
            job = execute_research_factor_study_job_get(settings, job_id)
        except FileNotFoundError as exc:
            raise EntryError(str(exc)) from exc
        if args.json:
            _print_json({"job": job})
            return 0
        prog = job.get("progress") or {}
        target = job.get("scheme_id") or job.get("factor_id") or "—"
        print(
            f"后台研究任务：{job['job_id']} [{job['status']}] target={target}｜"
            f"阶段 {prog.get('phase') or '—'} ({float(prog.get('pct') or 0.0):.1f}%)"
        )
        if job.get("study_id"):
            print(f"- 研究档案：{job['study_id']}")
        if job.get("error"):
            print(f"- 错误：{job['error']}")
        return 0

    res = execute_research_experiments(
        settings,
        limit=args.limit,
        factor_id=getattr(args, "factor_id", None),
        verdict=getattr(args, "verdict", None),
        include_jobs=bool(getattr(args, "include_jobs", False)),
        kind=str(getattr(args, "kind", None) or "all"),
        scheme_id=getattr(args, "scheme_id", None),
        stage=getattr(args, "stage", None),
    )
    if args.json:
        _print_json(res)
        return 0
    print(
        f"研究实验档案（类别={res.get('kind', 'all')}）：挖掘实验 {res['experiments_count']} 条｜"
        f"单因子七步研究 {res['factor_studies_count']} 条｜"
        f"多因子合成研究 {res.get('multifactor_studies_count', 0)} 条｜"
        f"挖掘轮次 {len(res['mining_runs'])} 次｜赛马报告 {len(res['arena_reports'])} 份"
    )
    for mf in res.get("multifactor_studies") or ():
        ic_s = f"{float(mf['test_rank_ic']):+.4f}" if mf.get("test_rank_ic") is not None else "—"
        ex1_s = f"{float(mf['oos_1x_excess_ann_pct']):+.2f}%" if mf.get("oos_1x_excess_ann_pct") is not None else "—"
        ex2_s = f"{float(mf['oos_2x_excess_ann_pct']):+.2f}%" if mf.get("oos_2x_excess_ann_pct") is not None else "—"
        print(
            f"- [MF]    {mf['study_id']} [{mf['verdict']}] {mf['scheme_id']} ({mf.get('stage') or '-'}) | "
            f"OOS IC={ic_s} | 1x超额={ex1_s} | 2x超额={ex2_s}"
        )
    for st in res.get("factor_studies") or ():
        ic_s = f"{float(st['test_rank_ic']):+.4f}" if st.get("test_rank_ic") is not None else "—"
        ex_s = f"{float(st['oos_1x_excess_ann_pct']):+.2f}%" if st.get("oos_1x_excess_ann_pct") is not None else "—"
        print(
            f"- [STUDY] {st['study_id']} [{st['verdict']}] {st['factor_id']} | "
            f"OOS IC={ic_s} | 1x超额={ex_s}"
        )
    for exp in res["experiments"]:
        print(f"- [EXP]   {exp['experiment_id']} [{exp['status']}] {exp['factor_id']}｜{exp.get('summary', '')}")
    return 0


def _cmd_research_arena_forward(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    sids = (
        [seg.strip() for seg in str(args.strategies).split(",") if seg.strip()]
        if args.strategies
        else None
    )
    res = execute_research_arena_forward(
        settings,
        strategy_ids=sids,
        start_date=args.start,
        end_date=args.end,
        save=args.save,
    )
    if args.json:
        _print_json(res)
        return 0
    print(
        f"前向同场赛马完成：{res['arena_id']}（参赛账户 {len(res['participants'])} 个｜"
        f"共同盯市日 {res['common_trading_days_count']} 天，个人资金绝对额已脱敏）"
    )
    for p in res["participants"]:
        acc = p["account_ledger"]
        ret_s = f"{acc['window_return_pct']:+.2f}%" if acc.get("window_return_pct") is not None else "—"
        print(f"- #{p.get('rank_by_return') or '—'} {p['account_id']} [{p['strategy_kind']}]｜窗口收益 {ret_s}")
    return 0


def _cmd_research_factor_study(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    anchors = (
        [seg.strip() for seg in str(args.anchors).split(",") if seg.strip()]
        if getattr(args, "anchors", None)
        else None
    )
    compare_ids = (
        [seg.strip() for seg in str(args.compare_studies).split(",") if seg.strip()]
        if getattr(args, "compare_studies", None)
        else None
    )
    if bool(getattr(args, "async_job", False)):
        job = execute_research_factor_study_job_start(
            settings,
            args.factor_id,
            start_date=args.start,
            end_date=args.end,
            train_end=args.train_end,
            valid_end=args.valid_end,
            top_n=args.top_n,
            buffer_size=args.buffer_size,
            max_per_industry=args.max_per_industry,
            rebalance_every_n_days=args.rebalance_days,
            attach_datasets=args.attach,
            preprocess=not args.raw,
            run_backtest=not args.no_backtest,
            direction_override=args.direction,
            backend=args.backend,
            anchor_factors=anchors,
            compare_top_n=getattr(args, "compare_top_n", None),
            compare_buffer_size=getattr(args, "compare_buffer_size", None),
            orth_against_anchors=bool(getattr(args, "orth_anchors", False)),
            run_random_baseline=bool(getattr(args, "random_baseline", False)),
            random_baseline_trials=int(getattr(args, "random_trials", 20)),
            save=True,
            export_report=bool(getattr(args, "export_report", False)),
            compare_study_ids=compare_ids,
        )
        if args.json:
            _print_json(job)
            return 0
        print(f"后台单因子研究任务已启动：{job['job_id']} (factor={job['factor_id']}, pid={job.get('pid')})")
        return 0

    res = execute_research_factor_study(
        settings,
        args.factor_id,
        start_date=args.start,
        end_date=args.end,
        train_end=args.train_end,
        valid_end=args.valid_end,
        top_n=args.top_n,
        buffer_size=args.buffer_size,
        max_per_industry=args.max_per_industry,
        rebalance_every_n_days=args.rebalance_days,
        attach_datasets=args.attach,
        preprocess=not args.raw,
        run_backtest=not args.no_backtest,
        direction_override=args.direction,
        backend=args.backend,
        anchor_factors=anchors,
        compare_top_n=getattr(args, "compare_top_n", None),
        compare_buffer_size=getattr(args, "compare_buffer_size", None),
        orth_against_anchors=bool(getattr(args, "orth_anchors", False)),
        run_random_baseline=bool(getattr(args, "random_baseline", False)),
        random_baseline_trials=int(getattr(args, "random_trials", 20)),
        save=args.save,
        export_report=bool(getattr(args, "export_report", False)),
        compare_study_ids=compare_ids,
    )
    if args.json:
        _print_json(res)
        return 0
    print(res["summary_text"])
    if isinstance(res.get("report"), dict):
        print(f"\n离线复盘 HTML 报告已导出：{res['report']['report_rel_path']}")
        if res["report"].get("index_rel_path"):
            print(f"单因子研究总索引已刷新：{res['report']['index_rel_path']}")
    return 0


def _cmd_research_factor_report(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    compare_ids = (
        [seg.strip() for seg in str(args.compare).split(",") if seg.strip()]
        if args.compare
        else None
    )
    res = execute_research_factor_report(
        settings,
        study_id=args.study_id,
        experiment_id=args.experiment_id,
        factor_id=args.factor_id,
        compare_study_ids=compare_ids,
        output_path=args.output,
        overwrite=args.overwrite,
        rebuild_index=bool(getattr(args, "rebuild_index", False)),
        backfill_missing=bool(getattr(args, "backfill_missing", False)),
    )
    if args.json:
        _print_json(res)
        return 0
    print(res["chat_summary"])
    return 0


def _load_json_arg(raw: str, label: str) -> Any:
    text = str(raw or "").strip()
    if not text:
        raise ValueError(f"{label} 不能为空")
    if text.startswith("@"):
        fpath = Path(text[1:]).expanduser()
        if not fpath.is_file():
            raise ValueError(f"{label} 指定的 JSON 文件不存在: {fpath.name}")
        text = fpath.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{label} JSON 解析失败: {exc}") from exc


def _parse_int_csv(raw: str, label: str, *, minimum: int = 1, maximum: int = 500) -> tuple[int, ...]:
    parts = [seg.strip() for seg in str(raw or "").split(",") if seg.strip()]
    if not parts:
        raise ValueError(f"{label} 不能为空")
    out: list[int] = []
    for part in parts:
        val = int(part)
        if val < minimum or val > maximum:
            raise ValueError(f"{label} 元素必须在 {minimum}..{maximum} 之间: {part!r}")
        if val not in out:
            out.append(val)
    return tuple(out)


def _cmd_research_multifactor_study(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    primary_spec = _load_json_arg(args.spec_json, "--spec-json")
    if not isinstance(primary_spec, dict):
        raise ValueError("--spec-json 必须解析为 JSON 对象")

    ablation_specs: list[dict[str, Any]] = []
    for raw_ab in getattr(args, "ablation_json", None) or ():
        parsed = _load_json_arg(raw_ab, "--ablation-json")
        if isinstance(parsed, dict):
            ablation_specs.append(parsed)
        elif isinstance(parsed, list):
            for item in parsed:
                if not isinstance(item, dict):
                    raise ValueError("--ablation-json 数组元素必须为 JSON 对象")
                ablation_specs.append(item)
        else:
            raise ValueError("--ablation-json 必须解析为 JSON 对象或对象数组")

    rebalance_freqs = _parse_int_csv(args.rebalance_freqs, "--rebalance-freqs", minimum=1, maximum=60)
    neighbor_top_ns = (
        _parse_int_csv(args.neighbor_top_ns, "--neighbor-top-ns", minimum=1, maximum=500)
        if getattr(args, "neighbor_top_ns", None)
        else ()
    )
    stress_windows = (
        _load_json_arg(args.stress_windows_json, "--stress-windows-json")
        if getattr(args, "stress_windows_json", None)
        else None
    )
    if stress_windows is not None and not isinstance(stress_windows, list):
        raise ValueError("--stress-windows-json 必须解析为 JSON 数组")

    if bool(getattr(args, "async_job", False)):
        job = execute_research_multifactor_study_job_start(
            settings,
            primary_spec,
            ablation_specs=ablation_specs,
            start_date=args.start,
            end_date=args.end,
            train_end=args.train_end,
            valid_end=args.valid_end,
            top_n=args.top_n,
            buffer_size=args.buffer_size,
            max_per_industry=args.max_per_industry,
            rebalance_freqs=rebalance_freqs,
            execution_price_mode=args.mode,
            backend=args.backend,
            initial_cash_yuan=getattr(args, "initial_cash_yuan", None),
            compare_uncapped_industry=not args.no_uncapped_compare,
            neighbor_top_ns=neighbor_top_ns,
            stress_windows=stress_windows,
            attach_datasets=args.attach,
            run_backtest=not args.no_backtest,
            run_random_baseline=bool(getattr(args, "random_baseline", False)),
            random_baseline_trials=int(getattr(args, "random_trials", 20)),
            save=True,
            export_report=bool(getattr(args, "export_report", False)),
        )
        if args.json:
            _print_json(job)
            return 0
        print(f"后台多因子研究任务已启动：{job['job_id']} (scheme={job['scheme_id']}, pid={job.get('pid')})")
        return 0

    res = execute_research_multifactor_study(
        settings,
        primary_spec,
        ablation_specs=ablation_specs,
        start_date=args.start,
        end_date=args.end,
        train_end=args.train_end,
        valid_end=args.valid_end,
        top_n=args.top_n,
        buffer_size=args.buffer_size,
        max_per_industry=args.max_per_industry,
        rebalance_freqs=rebalance_freqs,
        execution_price_mode=args.mode,
        backend=args.backend,
        initial_cash_yuan=getattr(args, "initial_cash_yuan", None),
        compare_uncapped_industry=not args.no_uncapped_compare,
        neighbor_top_ns=neighbor_top_ns,
        stress_windows=stress_windows,
        attach_datasets=args.attach,
        run_backtest=not args.no_backtest,
        run_random_baseline=bool(getattr(args, "random_baseline", False)),
        random_baseline_trials=int(getattr(args, "random_trials", 20)),
        save=bool(args.save),
        export_report=bool(getattr(args, "export_report", False)),
    )
    if args.json:
        _print_json(res)
        return 0
    print(res["summary_text"])
    if isinstance(res.get("report"), dict):
        print(f"\n离线多因子 HTML 报告已导出：{res['report']['report_rel_path']}")
        if res["report"].get("index_rel_path"):
            print(f"多因子研究总索引已刷新：{res['report']['index_rel_path']}")
    return 0


def _cmd_research_multifactor_report(args: argparse.Namespace) -> int:
    settings = _load_ctx_settings(args)
    res = execute_research_multifactor_report(
        settings,
        study_id=args.study_id,
        scheme_id=args.scheme_id,
        output_path=args.output,
        overwrite=args.overwrite,
        rebuild_index=bool(getattr(args, "rebuild_index", False)),
        backfill_missing=bool(getattr(args, "backfill_missing", False)),
    )
    if args.json:
        _print_json(res)
        return 0
    print(res["chat_summary"])
    return 0


def _cmd_plugin_status(args: argparse.Namespace) -> int:
    res = inspect_plugin_status(
        runtime_dir=args.runtime_dir,
        plugin_dir=args.plugin_dir,
        remote=args.remote,
        fetch=bool(args.fetch),
    )
    if args.json:
        _print_json(res)
        return 0
    state = "隔离干净且同步" if res["isolated_clean"] else "存在偏差或隔离告警"
    print(f"插件生产运行态 [{res['plugin_name']}]：{state}")
    print(f"- 运行目录：{res['runtime_dir']} (branch={res['branch'] or 'detached'}, head={(res['head_sha'] or '-')[:7]})")
    print(f"- 上游基线：{res['upstream_ref'] or '-'} ({(res['upstream_sha'] or '-')[:7]}) | 本地未上游提交={res['local_only_commits']} | 落后={res['behind_upstream']} | 未提交改动={len(res['dirty_files'])}")
    print(f"- 宿主插件：{res['plugin_dir']} (v{res['installed_version'] or '-'} vs 运行模板 v{res['runtime_version'] or '-'}) | MCP 指向一致={res['mcp_config_synced']}")
    for issue in res["issues"]:
        print(f"- 告警：{issue}")
    return 0


def _cmd_plugin_sync(args: argparse.Namespace) -> int:
    res = sync_plugin_runtime(
        runtime_dir=args.runtime_dir,
        plugin_dir=args.plugin_dir,
        repo_url=args.repo_url,
        remote=args.remote,
        ref=args.ref,
        uv_exe=args.uv_exe,
        reset_to_upstream=bool(args.reset_to_upstream),
        skip_uv_sync=bool(args.skip_uv_sync),
        skip_rust_build=bool(args.skip_rust_build),
    )
    if args.json:
        _print_json(res)
        return 0
    print(f"生产插件 [{res['plugin_name']} v{res['version']}] 已单向对齐上游 {res['target_ref']}")
    print(f"- 提交变更：{(res['before_sha'] or 'fresh')[:7]} -> {res['after_sha'][:7]} (mode={res['target_mode']}, reset={res['reset_to_upstream']})")
    print(f"- 环境同步：uv={res['uv_sync']} | rust={res['rust']['status']}")
    print(f"- 宿主目录：{res['plugin_dir']} (已同步 {len(res['bundle']['synced_files'])} 项, isolated_clean={res['isolated_clean']})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构造极薄 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="quant-local",
        description="个人本地量化投研与手动交易计划系统 CLI（永不自动下单）",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="私人工作区目录（默认读取 QUANT_PRIVATE_DIR 或 ~/Documents/QuantPrivate）",
    )

    common_flags = argparse.ArgumentParser(add_help=False)
    common_flags.add_argument("--root", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common_flags.add_argument("--json", action="store_true", help="输出标准 JSON")

    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", parents=[common_flags], help="初始化源码外私人工作区骨架")
    p_init.add_argument("--target", default=None, help="目标私人工作区路径（默认取 --root 或环境变量）")
    p_init.set_defaults(handler=_cmd_init)

    # data doctor / fetch / history-update
    p_data = sub.add_parser("data", help="数据源管理、体检、只读查询与本地日线增量更新")
    p_data_sub = p_data.add_subparsers(dest="data_cmd", required=True)
    p_doctor = p_data_sub.add_parser("doctor", parents=[common_flags], help="检查数据源能力矩阵与健康度")
    p_doctor.add_argument("--probe", action="store_true", help="对可用源执行实时接口探测")
    p_doctor.set_defaults(handler=_cmd_data_doctor)

    p_fetch = p_data_sub.add_parser("fetch", parents=[common_flags], help="按 28 个标准化数据集只读查询市场与基本面数据")
    p_fetch.add_argument("dataset", help="标准化数据集 ID（如 daily_bars、dragon_tiger、southbound_flow 等）")
    p_fetch.add_argument("--shape", default=None, help="可选查询方式校验（如 by_date、by_symbol、range 等）")
    p_fetch.add_argument("--symbol", default=None, help="可选单只证券或板块代码")
    p_fetch.add_argument("--symbols", action="append", default=None, help="可选代码列表（支持逗号分隔或重复指定）")
    p_fetch.add_argument("--trade-date", default=None, help="可选交易日 YYYY-MM-DD")
    p_fetch.add_argument("--start", default=None, help="可选起始日 YYYY-MM-DD")
    p_fetch.add_argument("--end", default=None, help="可选结束日 YYYY-MM-DD")
    p_fetch.add_argument("--fields", action="append", default=None, help="可选返回字段裁剪列表（支持逗号分隔或重复指定）")
    p_fetch.add_argument("--required-fields", action="append", default=None, help="可选源能力必需字段约束")
    p_fetch.add_argument("--include-seats", action=argparse.BooleanOptionalAction, default=None, help="龙虎榜是否拉取买卖前五席位明细")
    p_fetch.add_argument("--board-code", default=None, help="可选板块代码（用于 concept_members）")
    p_fetch.add_argument("--board-type", default=None, help="可选板块类型（concept/industry/region/feature）")
    p_fetch.add_argument("--taxonomy", default=None, help="可选板块分类体系（ths/dc）")
    p_fetch.add_argument("--pool-type", default=None, help="可选涨跌停池类型（all/limit_up/limit_down/limit_break）")
    p_fetch.add_argument("--stage", default=None, help="可选集合竞价阶段（final/live）")
    p_fetch.add_argument("--scope", default=None, help="可选前十大股东范围（float/all）")
    p_fetch.add_argument("--window-days", type=int, default=None, help="可选窗口天数（holder_trade/share_float）")
    p_fetch.add_argument("--lookback-days", type=int, default=None, help="可选回看天数（shareholder_count）")
    p_fetch.add_argument("--param", action="append", default=None, help="可选额外数据集参数 KEY=VAL")
    p_fetch.add_argument("--limit", type=int, default=50, help="返回最大条数（1-200，默认 50）")
    p_fetch.add_argument("--offset", type=int, default=0, help="分页起始偏移（默认 0）")
    p_fetch.set_defaults(handler=_cmd_data_fetch)

    p_hist_upd = p_data_sub.add_parser("history-update", parents=[common_flags], help="盘后增量更新本地 Parquet 日线历史库")
    p_hist_upd.add_argument("--date", default=None, help="目标交易日 YYYY-MM-DD（默认今日）")
    p_hist_upd.add_argument("--scheduled", action="store_true", help="按定时任务模式运行（启用日历跳过与防重认领）")
    p_hist_upd.add_argument("--no-check-calendar", action="store_true", help="定时模式下跳过交易日历检查")
    p_hist_upd.set_defaults(handler=_cmd_data_history_update)

    # strategy list
    p_strat = sub.add_parser("strategy", help="策略发现与查询")
    p_strat_sub = p_strat.add_subparsers(dest="strategy_cmd", required=True)
    p_strat_list = p_strat_sub.add_parser("list", parents=[common_flags], help="列出已注册策略")
    p_strat_list.add_argument("--visibility", choices=("public", "private"), default=None, help="按可见性过滤")
    p_strat_list.set_defaults(handler=_cmd_strategy_list)

    # run draft / confirm / check-exit
    p_run = sub.add_parser("run", help="执行策略筛选、交易前复核与持仓退出检查")
    p_run_sub = p_run.add_subparsers(dest="run_cmd", required=True)

    p_draft = p_run_sub.add_parser("draft", parents=[common_flags], help="执行 T 日盘后初选并归档")
    p_draft.add_argument("strategy_id", help="策略编号")
    p_draft.add_argument("--date", default=None, help="目标交易日 YYYY-MM-DD（默认今日）")
    p_draft.add_argument("--param", action="append", default=None, help="覆盖策略参数 KEY=VAL（可多次指定）")
    p_draft.add_argument("--scheduled", action="store_true", help="按定时任务模式运行（启用日历跳过与防重认领）")
    p_draft.add_argument("--no-check-calendar", action="store_true", help="定时模式下跳过交易日历检查")
    p_draft.add_argument("--no-mark-account", action="store_true", help="关闭对已建账模拟账户的盘后自动盯市")
    p_draft.add_argument("--retrospective", action="store_true", default=None, help="显式标记为事后补查")
    p_draft.add_argument("--export-report", action="store_true", help="归档后立即导出离线 HTML 研报")
    p_draft.add_argument("--no-refresh-portal", action="store_true", help="跳过模拟盘中心与全站根入口自动刷新（批量跑多策略后可统一执行 report portal）")
    p_draft.set_defaults(handler=_cmd_run_draft)

    p_confirm = p_run_sub.add_parser("confirm", parents=[common_flags], help="执行交易前实时复核并归档")
    p_confirm.add_argument("strategy_id", help="策略编号")
    p_confirm.add_argument("--date", default=None, help="目标交易日 YYYY-MM-DD（默认今日）")
    p_confirm.add_argument("--draft-run-id", default=None, help="显式指定冻结初选归档 run_id")
    p_confirm.add_argument("--param", action="append", default=None, help="覆盖策略参数 KEY=VAL（可多次指定）")
    p_confirm.add_argument("--scheduled", action="store_true", help="按定时任务模式运行（启用日历跳过与防重认领）")
    p_confirm.add_argument("--no-check-calendar", action="store_true", help="定时模式下跳过交易日历检查")
    p_confirm.add_argument("--auto-sim", action="store_true", help="复核归档后自动按策略规则先退出检查卖出再买入推进前向模拟账户")
    p_confirm.add_argument("--retrospective", action="store_true", default=None, help="显式标记为事后补查")
    p_confirm.add_argument("--export-report", action="store_true", help="归档后立即导出离线 HTML 研报")
    p_confirm.add_argument("--no-refresh-portal", action="store_true", help="跳过模拟盘中心与全站根入口自动刷新（批量跑多策略后可统一执行 report portal）")
    p_confirm.set_defaults(handler=_cmd_run_confirm)

    p_exit = p_run_sub.add_parser("check-exit", parents=[common_flags], help="针对策略模拟持仓执行退出与 T+1 检查（只读）")
    p_exit.add_argument("strategy_id", help="策略编号")
    p_exit.add_argument("--version", default=None, help="策略版本（默认取已注册当前版本）")
    p_exit.add_argument("--date", default=None, help="检查交易日 YYYY-MM-DD（默认今日）")
    p_exit.add_argument("--param", action="append", default=None, help="覆盖策略参数 KEY=VAL（可多次指定）")
    p_exit.set_defaults(handler=_cmd_run_check_exit)

    # account list / show / init / mark / apply-confirm
    p_acc = sub.add_parser("account", help="前向模拟账户管理（与实盘隔离，永不自动下单）")
    p_acc_sub = p_acc.add_subparsers(dest="account_cmd", required=True)

    p_acc_list = p_acc_sub.add_parser("list", parents=[common_flags], help="列举已初始化的前向模拟账户")
    p_acc_list.set_defaults(handler=_cmd_account_list)

    p_acc_show = p_acc_sub.add_parser("show", parents=[common_flags], help="查看指定策略版本模拟账户详情与流水")
    p_acc_show.add_argument("strategy_id", help="策略编号")
    p_acc_show.add_argument("--version", default=None, help="策略版本（默认取当前版本）")
    p_acc_show.add_argument("--limit", type=int, default=20, help="最近流水条数（1-100，默认 20）")
    p_acc_show.set_defaults(handler=_cmd_account_show)

    p_acc_init = p_acc_sub.add_parser("init", parents=[common_flags], help="初始化策略版本专属前向模拟账户（不可覆盖已有老账户）")
    p_acc_init.add_argument("strategy_id", help="策略编号")
    p_acc_init.add_argument("--version", default=None, help="策略版本（默认取当前版本）")
    p_acc_init.add_argument("--initial-cash-cents", type=int, default=None, help="覆盖初始资金（整数分，默认读取 [account]）")
    p_acc_init.add_argument("--initial-cash-yuan", type=float, default=None, help="覆盖初始资金（元，与 --initial-cash-cents 互斥）")
    p_acc_init.add_argument("--commission-rate-bps", type=float, default=None, help="覆盖双边佣金费率（bps，默认万一=1.0）")
    p_acc_init.add_argument("--min-commission-cents", type=int, default=None, help="覆盖最低佣金（整数分，默认 500）")
    p_acc_init.add_argument("--stamp-tax-sell-bps", type=float, default=None, help="覆盖卖出印花税（bps，默认万五=5.0）")
    p_acc_init.add_argument("--slippage-bps", type=float, default=None, help="覆盖双边滑点（bps，默认 10.0）")
    p_acc_init.add_argument("--date", default=None, help="初始建账交易日 YYYY-MM-DD（可选）")
    p_acc_init.set_defaults(handler=_cmd_account_init)

    p_acc_mark = p_acc_sub.add_parser("mark", parents=[common_flags], help="按当日收盘日线执行盘后日切盯市并解锁 T+1")
    p_acc_mark.add_argument("strategy_id", help="策略编号")
    p_acc_mark.add_argument("--version", default=None, help="策略版本（默认取当前版本）")
    p_acc_mark.add_argument("--date", default=None, help="盯市交易日 YYYY-MM-DD（默认今日）")
    p_acc_mark.add_argument("--no-refresh-portal", action="store_true", help="跳过模拟盘中心与全站根入口自动刷新")
    p_acc_mark.set_defaults(handler=_cmd_account_mark)

    p_acc_apply = p_acc_sub.add_parser("apply-confirm", parents=[common_flags], help="按已有 confirm 归档 run_id 执行一次防重模拟推进")
    p_acc_apply.add_argument("run_id", help="已归档的 confirm run_id")
    p_acc_apply.set_defaults(handler=_cmd_account_apply_confirm)

    # review
    p_review = sub.add_parser("review", parents=[common_flags], help="对冻结原名单执行 T+N 观察复盘")
    p_review.add_argument("run_id", help="原运行归档 run_id")
    p_review.add_argument("--date", default=None, help="复盘截止日 YYYY-MM-DD（默认今日）")
    p_review.add_argument("--horizons", default="1,3,5", help="逗号分隔观察交易日数，默认 1,3,5")
    p_review.set_defaults(handler=_cmd_review)

    # report export
    p_rep = sub.add_parser("report", help="研报导出")
    p_rep_sub = p_rep.add_subparsers(dest="report_cmd", required=True)
    p_export = p_rep_sub.add_parser("export", parents=[common_flags], help="导出离线单文件脱敏 HTML 研报")
    p_export.add_argument("run_id", help="运行归档 run_id")
    p_export.add_argument("--prior-run-id", default=None, help="显式指定关联原名单复盘 run_id")
    p_export.add_argument("--output", default=None, help="自定义输出 HTML 文件路径")
    p_export.add_argument("--overwrite", action="store_true", help="允许覆盖已有文件")
    p_export.add_argument("--no-account", action="store_true", help="不在研报中包含模拟账户摘要")
    p_export.add_argument("--include-amounts", action="store_true", help="显式保留模拟账户金额（仅限本机自查）")
    p_export.set_defaults(handler=_cmd_report_export)

    p_export_site = p_rep_sub.add_parser("export-site", parents=[common_flags], help="导出多期脱敏公开静态展示站至独立目录")
    p_export_site.add_argument("--site-dir", default=None, help="独立静态站仓库目录（默认 ~/Documents/QuantPublicSite 或配置值）")
    p_export_site.add_argument("--title", default=None, help="公开静态站标题")
    p_export_site.add_argument("--include-private", action="append", default=None, help="白名单导出指定私仓策略的脱敏收益曲线（可逗号分隔或重复指定，隐藏源码/参数/金额）")
    p_export_site.add_argument("--base-url", default=None, help="可选站点基址路径（如 /quant-public）")
    p_export_site.add_argument("--commit", action="store_true", help="在独立静态站目录执行本地 Git 初始化与提交（永不推送远程）")
    p_export_site.add_argument("--commit-message", default=None, help="自定义独立静态站本地提交说明")
    p_export_site.set_defaults(handler=_cmd_report_export_site)

    p_dashboard = p_rep_sub.add_parser("dashboard", parents=[common_flags], help="生成或刷新本机私人多策略单文件 HTML 总览看板")
    p_dashboard.add_argument("--output", default=None, help="自定义输出路径（默认 <private>/reports/dashboard.html）")
    p_dashboard.add_argument("--title", default=None, help="自定义看板标题")
    p_dashboard.set_defaults(handler=_cmd_report_dashboard)

    p_portal = p_rep_sub.add_parser("portal", parents=[common_flags], help="零重算一键重建全站双主入口报告体系（根入口、历史回测中心、模拟盘总览、单策略累计模拟报告与研究子索引）")
    p_portal.add_argument("--no-backfill-backtests", action="store_true", help="不自动补导缺失 HTML 的历史 bt_*.json 报告")
    p_portal.add_argument("--overwrite-backtests", action="store_true", help="对既有策略历史回测 HTML 报告执行原位重导")
    p_portal.add_argument("--no-research-indexes", action="store_true", help="跳过刷新单因子与多因子研究总索引")
    p_portal.set_defaults(handler=_cmd_report_portal)

    # schedule generate
    p_sched = sub.add_parser("schedule", help="Windows / Linux 跨平台定时任务脚本生成")
    p_sched_sub = p_sched.add_subparsers(dest="schedule_cmd", required=True)
    p_sched_gen = p_sched_sub.add_parser("generate", parents=[common_flags], help="生成 Windows 任务计划程序或 Linux crontab 定时脚本")
    p_sched_gen.add_argument("--platform", choices=("windows", "linux"), default="windows", help="目标平台：windows（PowerShell，默认）或 linux（crontab）")
    p_sched_gen.add_argument("--strategy", default=None, help="仅针对指定策略生成（多个策略以英文逗号分隔）")
    p_sched_gen.add_argument("--include-history-update", action="store_true", help="强制包含 16:05 本地日线增量更新任务")
    p_sched_gen.add_argument("--no-history-update", action="store_true", help="不包含 16:05 本地日线增量更新任务")
    p_sched_gen.add_argument("--include-cloud-sync", action="store_true", help="强制包含 16:12 辅助补数体检与云端同步任务")
    p_sched_gen.add_argument("--no-cloud-sync", action="store_true", help="不包含 16:12 云端同步任务")
    p_sched_gen.add_argument("--no-auto-sim", action="store_true", help="confirm 定时任务不附加 --auto-sim")
    p_sched_gen.add_argument("--output", default=None, help="将生成的定时任务脚本写入指定文件路径")
    p_sched_gen.set_defaults(handler=_cmd_schedule_generate)

    # mcp
    p_mcp = sub.add_parser("mcp", help="启动零依赖 STDIO MCP 服务端（默认支持源码变更自动热重载）")
    p_mcp.add_argument("--root", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    p_mcp.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p_mcp.add_argument("--no-reload", action="store_true", help="禁用自动热重载，以单进程模式运行 MCP")
    p_mcp.set_defaults(handler=_cmd_mcp)

    # backtest
    p_bt = sub.add_parser("backtest", help="严格 PIT 历史回测引擎与辅助数据增量回填")
    p_bt_sub = p_bt.add_subparsers(dest="backtest_cmd", required=True)

    p_bt_strat = p_bt_sub.add_parser("strategy", parents=[common_flags], help="精确策略复用模式历史回测")
    p_bt_strat.add_argument("strategy_id", help="策略编号")
    p_bt_strat.add_argument("--start", required=True, help="回测起始日 YYYY-MM-DD")
    p_bt_strat.add_argument("--end", required=True, help="回测结束日 YYYY-MM-DD")
    p_bt_strat.add_argument("--mode", choices=("open", "close"), default=None, help="撮合价口径（默认按策略窗口自动推断）")
    p_bt_strat.add_argument("--param", action="append", default=None, help="覆盖策略参数 KEY=VAL")
    p_bt_strat.add_argument("--rebalance-every", type=int, default=1, help="调仓间隔交易日数（默认 1）")
    p_bt_strat.add_argument("--no-carry-pending-sells", action="store_true", help="关闭跌停/停牌卖单跨日顺延自动重挂（默认开启）")
    p_bt_strat.add_argument("--restatement-cooldown-days", type=int, default=None, help="财务重述公告后禁止新开仓冷静期自然日数（默认读取策略配置，未配置时为 0）")
    p_bt_strat.add_argument("--max-participation-pct", type=float, default=None, help="单笔买入金额占标的当日成交额参与率上限百分比（如 2.0 表示 2%，默认不限制）")
    p_bt_strat.add_argument("--save", action="store_true", help="将结果归档至 <private>/data/backtests/ 并自动导出离线复盘报告")
    p_bt_strat.add_argument("--no-progress", action="store_true", help="关闭输出到 stderr 的实时进度提示")
    p_bt_strat.set_defaults(handler=_cmd_backtest_strategy)

    p_bt_panel = p_bt_sub.add_parser("panel", parents=[common_flags], help="Polars 面板 + Rust/Python 整数分高速历史回测")
    p_bt_panel.add_argument("--strategy", default=None, help="可选向量化策略 ID（默认 panel_momentum_liquid；支持 demo_momentum_liquid、buffered_panel 或自定义含 build_vectorized_signals 的策略）")
    p_bt_panel.add_argument("--start", required=True, help="回测起始日 YYYY-MM-DD")
    p_bt_panel.add_argument("--end", required=True, help="回测结束日 YYYY-MM-DD")
    p_bt_panel.add_argument("--backend", choices=("auto", "rust", "python"), default="auto", help="撮合核后端")
    p_bt_panel.add_argument("--mode", choices=("open", "close"), default=None, help="撮合价口径（未指定时按策略默认：动量策略 open / 缓冲策略 close）")
    p_bt_panel.add_argument("--param", action="append", default=None, help="信号参数覆盖 KEY=VAL")
    p_bt_panel.add_argument("--rebalance-every", type=int, default=None, help="调仓间隔交易日数（未指定时按策略默认：动量策略 5 / 缓冲策略 20）")
    p_bt_panel.add_argument("--no-carry-pending-sells", action="store_true", help="关闭跌停/停牌卖单跨日顺延自动重挂（默认开启）")
    p_bt_panel.add_argument("--restatement-cooldown-days", type=int, default=None, help="财务重述公告后禁止新开仓冷静期自然日数（默认读取策略配置，未配置时为 0）")
    p_bt_panel.add_argument("--max-participation-pct", type=float, default=None, help="单笔买入金额占标的当日成交额参与率上限百分比（如 2.0 表示 2%，默认不限制）")
    p_bt_panel.add_argument("--build-rust", action="store_true", help="若尚未编译则自动编译 Rust C-ABI 加速核")
    p_bt_panel.add_argument("--save", action="store_true", help="将结果归档至 <private>/data/backtests/ 并自动导出离线复盘报告")
    p_bt_panel.add_argument("--no-progress", action="store_true", help="关闭输出到 stderr 的实时进度提示")
    p_bt_panel.set_defaults(handler=_cmd_backtest_panel)

    p_bt_bf = p_bt_sub.add_parser("backfill", parents=[common_flags], help="离线增量回填历史回测辅助数据集")
    p_bt_bf.add_argument("--datasets", required=True, help="逗号分隔数据集列表（如 stock_list_full,trade_cal,daily_metrics,price_limits）")
    p_bt_bf.add_argument("--start", required=True, help="起始日 YYYY-MM-DD")
    p_bt_bf.add_argument("--end", required=True, help="结束日 YYYY-MM-DD")
    p_bt_bf.add_argument("--overwrite", action="store_true", help="覆盖已存在日期")
    p_bt_bf.add_argument("--no-progress", action="store_true", help="关闭输出到 stderr 的实时进度提示")
    p_bt_bf.set_defaults(handler=_cmd_backtest_backfill)

    p_bt_list = p_bt_sub.add_parser("list", parents=[common_flags], help="列举已保存的历史回测归档")
    p_bt_list.add_argument("--limit", type=int, default=20, help="返回最大条数（1-100）")
    p_bt_list.set_defaults(handler=_cmd_backtest_list)

    p_bt_rep = p_bt_sub.add_parser("report", parents=[common_flags], help="零重算导出策略历史回测离线脱敏 HTML 报告并刷新历史回测中心")
    p_bt_rep.add_argument("--backtest-id", default=None, help="已落盘历史回测 ID（bt_...）")
    p_bt_rep.add_argument("--strategy", default=None, help="可选按策略 ID 导出最新一份历史回测报告（与 --backtest-id 互斥）")
    p_bt_rep.add_argument("--output", default=None, help="自定义输出 HTML 路径（默认 <private>/data/backtests/reports/<backtest_id>.html）")
    p_bt_rep.add_argument("--overwrite", action="store_true", help="允许原位覆盖既有 HTML 报告（联用 --backfill-missing 可按最新模板重导全部存量报告）")
    p_bt_rep.add_argument("--backfill-missing", action="store_true", help="为全部缺失 HTML 的历史 bt_*.json 零重算批量补导复盘报告")
    p_bt_rep.add_argument("--no-rebuild-hub", action="store_true", help="导出单份报告时不自动刷新历史回测中心与根入口")
    p_bt_rep.set_defaults(handler=_cmd_backtest_report)

    p_bt_jobs = p_bt_sub.add_parser("jobs", parents=[common_flags], help="查询后台异步回测任务列表或单个任务进度")
    p_bt_jobs.add_argument("--job-id", default=None, help="查询指定后台任务 ID 的详细进度与结果")
    p_bt_jobs.add_argument("--status", choices=("queued", "running", "completed", "failed", "cancelled"), default=None, help="按状态过滤")
    p_bt_jobs.add_argument("--limit", type=int, default=20, help="返回最大条数（1-100）")
    p_bt_jobs.set_defaults(handler=_cmd_backtest_jobs)

    p_bt_cancel = p_bt_sub.add_parser("cancel", parents=[common_flags], help="取消运行中的后台异步回测任务")
    p_bt_cancel.add_argument("job_id", help="待取消的后台任务 ID")
    p_bt_cancel.set_defaults(handler=_cmd_backtest_cancel)

    p_bt_audit = p_bt_sub.add_parser("audit", parents=[common_flags], help="执行本地历史库全表体检并生成 health_report.csv")
    p_bt_audit.add_argument("--no-write-report", action="store_true", help="仅返回检查结果，不写入 health_report.csv")
    p_bt_audit.set_defaults(handler=_cmd_backtest_audit)

    p_bt_cloud = p_bt_sub.add_parser("cloud-sync", parents=[common_flags], help="盘后补齐辅助表、全库体检并增量同步统一字段归档至 Google Drive")
    p_bt_cloud.add_argument("--date", default=None, help="目标交易日 YYYY-MM-DD（默认今日）")
    p_bt_cloud.add_argument("--scheduled", action="store_true", help="按定时任务模式运行（启用日历跳过与防重认领）")
    p_bt_cloud.add_argument("--no-check-calendar", action="store_true", help="定时模式下跳过交易日历检查")
    p_bt_cloud.add_argument("--skip-update", action="store_true", help="跳过本地日线更新步骤")
    p_bt_cloud.add_argument("--skip-aux", action="store_true", help="跳过 aux 辅助表增量补数步骤")
    p_bt_cloud.add_argument("--no-refresh-financial-events", action="store_true", help="跳过周频 PIT 财报事件表 financial_events 自动刷新")
    p_bt_cloud.add_argument("--skip-upload", action="store_true", help="仅体检并导出本地统一字段云端归档目录，不上传网盘")
    p_bt_cloud.add_argument("--no-adjusted", action="store_true", help="归档不包含 adjusted_daily 后复权宽表")
    p_bt_cloud.add_argument("--include-minute", action="store_true", help="同步追加近期 5m/1m 分钟线增量至 Google Drive")
    p_bt_cloud.add_argument("--minute-freq", choices=("5m", "1m", "both"), default="both", help="分钟线同步周期（默认 both）")
    p_bt_cloud.add_argument("--catchup", action="store_true", help="晚间补齐模式（独立防重窗口，默认跳过日线更新并追加近期分钟线）")
    p_bt_cloud.add_argument("--folder", default=None, help="Google Drive 目标目录名（默认读取环境变量 / config.toml [cloud_archive]，缺省 quant_data）")
    p_bt_cloud.add_argument("--parent-folder", default=None, help="Google Drive 父目录名（默认读取环境变量 / config.toml [cloud_archive]，缺省 Colab Notebooks；传空串置根目录）")
    p_bt_cloud.set_defaults(handler=_cmd_backtest_cloud_sync)

    p_bt_min = p_bt_sub.add_parser("minute-sync", parents=[common_flags], help="按月流式拉取分钟线并体检直传 Google Drive 后清理本地临时文件")
    p_bt_min.add_argument("--freq", choices=("5m", "1m", "both"), default="5m", help="分钟线周期（5m / 1m / both）")
    p_bt_min.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD（默认覆盖 daily_k 全部历史）")
    p_bt_min.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD（默认覆盖 daily_k 最新日）")
    p_bt_min.add_argument("--months", default=None, help="可选逗号分隔月份清单 YYYY-MM")
    p_bt_min.add_argument("--no-reverse", action="store_true", help="按时间正序拉取（默认逆序优先归档最近年份）")
    p_bt_min.add_argument("--max-workers", type=int, default=6, help="并发拉取线程数（默认 6）")
    p_bt_min.add_argument("--rpm", type=int, default=360, help="每分钟最大请求数上限（默认 360，严守 Tushare 500/分上限）")
    p_bt_min.add_argument("--skip-upload", action="store_true", help="仅生成并体检本地月度 Parquet，不上传网盘")
    p_bt_min.add_argument("--keep-local", action="store_true", help="上传后保留本地临时月度 Parquet（默认校验后立即删除）")
    p_bt_min.add_argument("--overwrite", action="store_true", help="覆盖已同步月份")
    p_bt_min.add_argument("--folder", default=None, help="Google Drive 目标目录名（默认读取环境变量 / config.toml [cloud_archive]，缺省 quant_data）")
    p_bt_min.add_argument("--parent-folder", default=None, help="Google Drive 父目录名（默认读取环境变量 / config.toml [cloud_archive]，缺省 Colab Notebooks；传空串置根目录）")
    p_bt_min.add_argument("--no-progress", action="store_true", help="关闭进度输出")
    p_bt_min.set_defaults(handler=_cmd_backtest_minute_sync)

    # news
    p_news = sub.add_parser("news", help="独立新闻/公告采集、本地归档与规则情绪简报")
    p_news_sub = p_news.add_subparsers(dest="news_cmd", required=True)

    p_news_col = p_news_sub.add_parser("collect", parents=[common_flags], help="增量采集巨潮公告/扶摇快讯专题/Tushare长文")
    p_news_col.add_argument("--sources", default="cninfo,fuyao_flash,fuyao_topic", help="逗号分隔来源（cninfo,fuyao_flash,fuyao_stock,fuyao_topic,tushare_major）")
    p_news_col.add_argument("--symbol", default=None, help="可选单只股票代码")
    p_news_col.add_argument("--start", default=None, help="可选起始日 YYYY-MM-DD")
    p_news_col.add_argument("--end", default=None, help="可选结束日 YYYY-MM-DD")
    p_news_col.add_argument("--no-persist", action="store_true", help="仅拉取分析，不写入本地 SQLite 归档")
    p_news_col.set_defaults(handler=_cmd_news_collect)

    p_news_brf = p_news_sub.add_parser("brief", parents=[common_flags], help="从本地归档查询并输出脱敏中文情绪简报")
    p_news_brf.add_argument("--symbol", default=None, help="可选股票代码过滤")
    p_news_brf.add_argument("--as-of", default=None, help="可选 PIT 截止交易日 YYYY-MM-DD")
    p_news_brf.add_argument("--sentiment", choices=("positive", "negative", "neutral", "unknown"), default=None, help="按情绪过滤")
    p_news_brf.add_argument("--keyword", default=None, help="按标题/正文关键词过滤")
    p_news_brf.add_argument("--limit", type=int, default=30, help="最多读取条数")
    p_news_brf.set_defaults(handler=_cmd_news_brief)

    # channel
    p_ch = sub.add_parser("channel", help="多渠道推送与 Telegram 双向对话桥")
    p_ch_sub = p_ch.add_subparsers(dest="channel_cmd", required=True)

    p_ch_doc = p_ch_sub.add_parser("doctor", parents=[common_flags], help="体检消息通道配置与凭据就绪状态")
    p_ch_doc.set_defaults(handler=_cmd_channel_doctor)

    p_ch_send = p_ch_sub.add_parser("send", parents=[common_flags], help="通过指定通道执行强制脱敏与防重推送")
    p_ch_send.add_argument("--channel", required=True, choices=("telegram", "wecom_webhook", "wecom_app", "apprise"), help="目标通道")
    p_ch_send.add_argument("--text", default=None, help="发送正文（与 --run-id 互斥）")
    p_ch_send.add_argument("--run-id", default=None, help="从已归档研报生成脱敏摘要发送")
    p_ch_send.add_argument("--title", default="", help="可选标题（Apprise 有效）")
    p_ch_send.add_argument("--trading-day", default=None, help="防重账本交易日 YYYY-MM-DD")
    p_ch_send.add_argument("--stage", default=None, help="防重账本阶段键")
    p_ch_send.add_argument("--dry-run", action="store_true", help="仅脱敏预检与防重查重，不实际发出")
    p_ch_send.add_argument("--force", action="store_true", help="强制忽略已有防重记录重发")
    p_ch_send.set_defaults(handler=_cmd_channel_send)

    p_ch_poll = p_ch_sub.add_parser("telegram-poll", parents=[common_flags], help="执行单次 Telegram 长轮询双向指令路由")
    p_ch_poll.add_argument("--offset", type=int, default=None, help="Telegram getUpdates 偏移量")
    p_ch_poll.add_argument("--timeout", type=int, default=15, help="长轮询超时秒数")
    p_ch_poll.set_defaults(handler=_cmd_channel_telegram_poll)

    # research
    p_res = sub.add_parser("research", help="隔离式自动因子挖掘、OOS 样本外验证与多策略同场赛马")
    p_res_sub = p_res.add_subparsers(dest="research_cmd", required=True)

    p_res_mine = p_res_sub.add_parser("mine", parents=[common_flags], help="执行严格时序 Train/Valid/OOS 自动因子挖掘")
    p_res_mine.add_argument("--start", default=None, help="可选历史窗口起始日 YYYY-MM-DD")
    p_res_mine.add_argument("--end", default=None, help="可选历史窗口结束日 YYYY-MM-DD")
    p_res_mine.add_argument("--horizon", type=int, default=5, help="前向收益评估周期（交易日，默认 5）")
    p_res_mine.add_argument("--max-trials", type=int, default=12, help="最大尝试候选因子数（默认 12）")
    p_res_mine.add_argument("--backend", choices=("auto", "rust", "python"), default="auto", help="OOS 扣费回测核后端")
    p_res_mine.add_argument("--no-save", action="store_true", help="仅内存演练，不落盘实验记录与草稿")
    p_res_mine.set_defaults(handler=_cmd_research_mine)

    p_res_exp = p_res_sub.add_parser("experiments", parents=[common_flags], help="列举历史挖掘实验、单因子七步研究、多因子合成研究与后台任务")
    p_res_exp.add_argument("--kind", choices=("all", "single", "multifactor"), default="all", help="研究类别过滤（默认 all）")
    p_res_exp.add_argument("--limit", type=int, default=20, help="返回最大条数（1-100）")
    p_res_exp.add_argument("--factor-id", default=None, help="可选按因子 ID 过滤")
    p_res_exp.add_argument("--scheme-id", default=None, help="可选按多因子方案 ID 过滤")
    p_res_exp.add_argument("--stage", default=None, help="可选按消融阶段（如 A/B/C）过滤多因子研究")
    p_res_exp.add_argument("--verdict", choices=("pass", "filter_only", "watch", "reject", "unrated"), default=None, help="可选按定性评级过滤研究档案")
    p_res_exp.add_argument("--include-jobs", action="store_true", help="附带后台异步单因子/多因子研究任务清单")
    p_res_exp.add_argument("--job-id", default=None, help="查询单个后台异步研究任务（支持 fsjob_ 与 mfjob_）")
    p_res_exp.add_argument("--cancel-job-id", default=None, help="取消指定运行中的后台异步研究任务（支持 fsjob_ 与 mfjob_）")
    p_res_exp.set_defaults(handler=_cmd_research_experiments)

    p_res_arena = p_res_sub.add_parser("arena-forward", parents=[common_flags], help="多策略/AI 独立前向模拟账户同场赛马对比（自动脱敏）")
    p_res_arena.add_argument("--strategies", default=None, help="可选逗号分隔策略 ID 过滤")
    p_res_arena.add_argument("--start", default=None, help="可选对比起始日 YYYY-MM-DD")
    p_res_arena.add_argument("--end", default=None, help="可选对比结束日 YYYY-MM-DD")
    p_res_arena.add_argument("--save", action="store_true", help="保存赛马脱敏报告至 <private>/data/research/arenas/")
    p_res_arena.set_defaults(handler=_cmd_research_arena_forward)

    p_res_study = p_res_sub.add_parser("factor-study", parents=[common_flags], help="按单因子研究手册运行标准初池7步单因子验真")
    p_res_study.add_argument("factor_id", help="待评估因子 ID（如 ma60_bias、pead_profit_accel、equity_pledge_ratio 等）")
    p_res_study.add_argument("--start", default="2015-01-01", help="研究起始日 YYYY-MM-DD（默认 2015-01-01）")
    p_res_study.add_argument("--end", default=None, help="研究结束日 YYYY-MM-DD（默认自动取本地历史库最新交易日）")
    p_res_study.add_argument("--train-end", default="2020-12-31", help="Train 结束日 YYYY-MM-DD（默认 2020-12-31）")
    p_res_study.add_argument("--valid-end", default="2023-12-31", help="Valid 结束日 YYYY-MM-DD（默认 2023-12-31）")
    p_res_study.add_argument("--top-n", type=int, default=50, help="目标持仓数 Top N（默认 50）")
    p_res_study.add_argument("--buffer-size", type=int, default=150, help="缓冲区大小 Buffer M（默认 150）")
    p_res_study.add_argument("--max-per-industry", type=int, default=0, help="单申万一级行业上限只数（0=不限行业，默认 0）")
    p_res_study.add_argument("--rebalance-days", type=int, default=1, help="调仓信号间隔交易日数（默认 1 日频）")
    p_res_study.add_argument("--attach", default=None, help="可选附加数据集（逗号分隔或 'all'，默认按因子自动按需挂载）")
    p_res_study.add_argument("--raw", action="store_true", help="跳过 3×MAD+行业市值中性化，仅评估原始截面")
    p_res_study.add_argument("--no-backtest", action="store_true", help="仅跑第 1–6 步统计，跳过第 7 步扣费回测")
    p_res_study.add_argument("--direction", type=int, choices=(-1, 1), default=None, help="可选手工固定方向（默认由 Train 自动决定）")
    p_res_study.add_argument("--backend", choices=("auto", "rust", "python"), default="auto", help="缓冲区回测核后端")
    p_res_study.add_argument("--anchors", default=None, help="可选逗号分隔已留存主因子对照池（默认 turnover_mean_20d）")
    p_res_study.add_argument("--compare-top-n", type=int, default=None, help="可选附跑组合档位邻域对照 Top N（如 30）")
    p_res_study.add_argument("--compare-buffer-size", type=int, default=None, help="可选对照档位 Buffer M（如 100）")
    p_res_study.add_argument("--orth-anchors", action="store_true", help="附算相对主因子池顺序正交化后的残差增量 OOS IC")
    p_res_study.add_argument("--random-baseline", action="store_true", help="附跑固定风控随机选股对照基线")
    p_res_study.add_argument("--random-trials", type=int, default=20, help="随机选股对照次数（默认 20）")
    p_res_study.add_argument("--save", action="store_true", help="保存脱敏研究档案至 <private>/data/research/factor_studies/")
    p_res_study.add_argument("--export-report", action="store_true", help="自动落盘并导出离线单文件脱敏复盘 HTML 报告")
    p_res_study.add_argument("--compare-studies", default=None, help="导出报告时可选逗号分隔同族邻域 study_id 横向对比")
    p_res_study.add_argument("--async", dest="async_job", action="store_true", help="作为独立后台子进程异步启动并返回 job_id")
    p_res_study.set_defaults(handler=_cmd_research_factor_study)

    p_res_rep = p_res_sub.add_parser("factor-report", parents=[common_flags], help="基于已落盘研究或挖掘档案秒级导出单因子复盘离线 HTML 报告并刷新总索引")
    p_res_rep.add_argument("--study-id", default=None, help="单因子七步研究档案 ID（study_...）")
    p_res_rep.add_argument("--experiment-id", default=None, help="自动挖掘实验档案 ID（exp_...）")
    p_res_rep.add_argument("--factor-id", default=None, help="按因子 ID 自动选取最新一条已落盘档案")
    p_res_rep.add_argument("--compare", default=None, help="可选逗号分隔参数邻域对照 study_id 列表（零重算横向对比）")
    p_res_rep.add_argument("--output", default=None, help="可选输出 HTML 文件路径（须位于研究隔离区内）")
    p_res_rep.add_argument("--overwrite", action="store_true", help="允许覆盖同名目标文件（默认自动递增 _r2.html；配合 --backfill-missing 可用最新模板批量原位重导全部历史报告）")
    p_res_rep.add_argument("--rebuild-index", action="store_true", help="一键重刷因子总索引页 data/research/reports/index.html（无目标 ID 时默认执行）")
    p_res_rep.add_argument("--backfill-missing", action="store_true", help="刷新总索引前为研究库中已有 JSON 批量补导缺失报告（配合 --overwrite 时一并原位覆盖重导全部历史报告）")
    p_res_rep.set_defaults(handler=_cmd_research_factor_report)

    p_res_mf = p_res_sub.add_parser("multifactor-study", parents=[common_flags], help="运行原生多因子合成、消融/调仓频率横评与样本内盲选冻结研究")
    p_res_mf.add_argument("--spec-json", required=True, help="主方案 MultiFactorSpec JSON 字符串或 @path/to/spec.json 文件路径")
    p_res_mf.add_argument("--ablation-json", action="append", default=None, help="可选消融对照方案 JSON（对象/数组或 @file.json，可重复指定）")
    p_res_mf.add_argument("--start", default="2015-01-01", help="研究起始日 YYYY-MM-DD（默认 2015-01-01）")
    p_res_mf.add_argument("--end", default=None, help="研究结束日 YYYY-MM-DD（默认自动取本地历史库最新交易日）")
    p_res_mf.add_argument("--train-end", default="2020-12-31", help="Train 结束日 YYYY-MM-DD（默认 2020-12-31）")
    p_res_mf.add_argument("--valid-end", default="2023-12-31", help="Valid 结束日 YYYY-MM-DD（默认 2023-12-31）")
    p_res_mf.add_argument("--rebalance-freqs", default="1,5,10,20", help="逗号分隔调仓频率网格（交易日间隔，默认 1,5,10,20）")
    p_res_mf.add_argument("--top-n", type=int, default=50, help="目标持仓只数 Top N（默认 50）")
    p_res_mf.add_argument("--buffer-size", type=int, default=150, help="缓冲区大小 Buffer M（默认 150）")
    p_res_mf.add_argument("--max-per-industry", type=int, default=10, help="单申万一级行业上限只数（默认 10 即 20%%；0=不限）")
    p_res_mf.add_argument("--mode", choices=("open", "close"), default="open", help="撮合价口径（默认 open）")
    p_res_mf.add_argument("--no-uncapped-compare", action="store_true", help="跳过 max_per_industry=0 无行业上限对照")
    p_res_mf.add_argument("--neighbor-top-ns", default=None, help="可选逗号分隔持仓只数邻域对照（如 20,30,50）")
    p_res_mf.add_argument("--stress-windows-json", default=None, help="可选极端压力窗口 JSON 数组或 @file.json")
    p_res_mf.add_argument("--attach", default=None, help="可选附加数据集（逗号分隔或 'all'，默认按组分因子自动挂载）")
    p_res_mf.add_argument("--no-backtest", action="store_true", help="跳过组合扣费回测与网格横评，仅运行综合分 IC/分组统计")
    p_res_mf.add_argument("--backend", choices=("auto", "rust", "python"), default="auto", help="回测核后端")
    p_res_mf.add_argument(
        "--initial-cash-yuan",
        type=float,
        default=None,
        help="可选覆盖组合回测初始资金（元，默认读取 config.toml [account].initial_cash_cents，未配置时回退 100 万元）",
    )
    p_res_mf.add_argument("--random-baseline", action="store_true", help="对冻结主方案附跑同初池固定规则随机选股对照基线")
    p_res_mf.add_argument("--random-trials", type=int, default=20, help="随机选股对照试验次数（默认 20）")
    p_res_mf.add_argument("--save", action="store_true", help="保存多因子研究档案至 <private>/data/research/multifactor_studies/ 并登记 SQLite")
    p_res_mf.add_argument("--export-report", action="store_true", help="自动落盘并导出离线脱敏多因子 HTML 报告及总索引")
    p_res_mf.add_argument("--async", dest="async_job", action="store_true", help="作为独立后台子进程（mfjob_...）异步启动并返回 job_id")
    p_res_mf.set_defaults(handler=_cmd_research_multifactor_study)

    p_res_mf_rep = p_res_sub.add_parser("multifactor-report", parents=[common_flags], help="基于已落盘多因子研究档案秒级导出离线脱敏 HTML 报告并刷新多因子总索引")
    p_res_mf_rep.add_argument("--study-id", default=None, help="多因子研究档案 ID（mfstudy_...）")
    p_res_mf_rep.add_argument("--scheme-id", default=None, help="按多因子方案 ID 自动选取最新一条已落盘档案")
    p_res_mf_rep.add_argument("--output", default=None, help="可选输出 HTML 文件路径（须位于研究隔离区内）")
    p_res_mf_rep.add_argument("--overwrite", action="store_true", help="允许覆盖同名目标文件（默认自动递增 _r2.html；配合 --backfill-missing 原位重导全部存量报告）")
    p_res_mf_rep.add_argument("--rebuild-index", action="store_true", help="一键重刷多因子总索引页 data/research/multifactor_reports/index.html（无目标 ID 时默认执行）")
    p_res_mf_rep.add_argument("--backfill-missing", action="store_true", help="刷新总索引前为多因子研究库中已有 JSON 零重算补导离线报告")
    p_res_mf_rep.set_defaults(handler=_cmd_research_multifactor_report)

    # plugin
    p_plug = sub.add_parser("plugin", help="生产插件运行态隔离审计与单向上游同步（严禁在生产目录直接开发提交）")
    p_plug_sub = p_plug.add_subparsers(dest="plugin_cmd", required=True)

    p_plug_status = p_plug_sub.add_parser("status", parents=[common_flags], help="只读审计生产插件运行目录与上游仓库、宿主插件清单的同步状态")
    p_plug_status.add_argument("--runtime-dir", default=None, help="可选生产运行目录（默认按 QUANT_LOCAL_RUNTIME_DIR 或宿主标准目录解析）")
    p_plug_status.add_argument("--plugin-dir", default=None, help="可选宿主插件配置目录（默认按 QUANT_LOCAL_PLUGIN_DIR 或宿主标准目录解析）")
    p_plug_status.add_argument("--remote", default="origin", help="上游 Git 远端名（默认 origin）")
    p_plug_status.add_argument("--fetch", action="store_true", help="审计前先从上游 fetch 最新 refs 与 tags")
    p_plug_status.set_defaults(handler=_cmd_plugin_status)

    p_plug_sync = p_plug_sub.add_parser("sync", parents=[common_flags], help="单向从上游 Git 仓库同步生产插件运行目录、锁定依赖、Rust 核与宿主插件清单")
    p_plug_sync.add_argument("--runtime-dir", default=None, help="可选生产运行目录（默认按 QUANT_LOCAL_RUNTIME_DIR 或宿主标准目录解析）")
    p_plug_sync.add_argument("--plugin-dir", default=None, help="可选宿主插件配置目录（默认按 QUANT_LOCAL_PLUGIN_DIR 或宿主标准目录解析）")
    p_plug_sync.add_argument("--repo-url", default=None, help="首次克隆时可选显式上游仓库 URL（默认从当前仓库 origin 推断）")
    p_plug_sync.add_argument("--remote", default="origin", help="上游 Git 远端名（默认 origin）")
    p_plug_sync.add_argument("--ref", default=None, help="可选上游目标分支或发布 Tag（如 v0.2.2；默认跟踪上游默认主分支）")
    p_plug_sync.add_argument("--uv-exe", default=None, help="可选 uv 可执行文件路径（默认按 QUANT_UV_EXE 或 PATH 自动解析）")
    p_plug_sync.add_argument("--reset-to-upstream", action="store_true", help="显式丢弃生产运行目录中的本地未提交改动或分叉提交，并强制对齐上游")
    p_plug_sync.add_argument("--skip-uv-sync", action="store_true", help="跳过 uv sync --frozen 依赖同步")
    p_plug_sync.add_argument("--skip-rust-build", action="store_true", help="跳过 Rust 撮合核编译检查")
    p_plug_sync.set_defaults(handler=_cmd_plugin_sync)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口，返回进程退出码。"""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.handler(args))
    except _KNOWN_ERRORS as exc:
        safe_msg = str(exc)
        try:
            root_arg = getattr(args, "root", None)
            if getattr(args, "command", None) not in ("init", "plugin"):
                st = load_settings(root_arg)
                safe_msg = sanitize_text(safe_msg, build_sanitize_context(st))
        except Exception:
            pass
        print(f"错误: {safe_msg}", file=sys.stderr)
        return 1
