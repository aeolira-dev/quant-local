"""对话框精简中文结论渲染器（严格消费 ReportBundle 单一事实源）。"""

from __future__ import annotations

from pathlib import Path

from core.models import GAP_CODES
from report.builder import (
    ACTION_LABELS,
    EXIT_ACTION_LABELS,
    STAGE_LABELS,
    ReportBundle,
    is_empty_confirm_without_blocking_gaps,
)


def _fmt_price(val: float | None) -> str:
    return f"{val:.2f} 元" if val is not None else "—"


def _fmt_pct(val: float | None, *, signed: bool = True) -> str:
    if val is None:
        return "—"
    return f"{val:+.2f}%" if signed else f"{val:.1f}%"


def render_chat_summary(
    bundle: ReportBundle,
    *,
    report_filename: str | None = None,
) -> str:
    """将 ReportBundle 渲染为适合对话框直接阅读的精简中文结论（不含本机路径与密钥）。"""
    run = bundle.run
    plan = run.plan
    stats = bundle.stats
    stage_cn = STAGE_LABELS.get(plan.stage, plan.stage)
    retro_tag = "｜事后补查" if run.retrospective else ""
    ai_desc = "0 次（纯代码规则）" if plan.ai_calls == 0 else f"{plan.ai_calls} 次"

    lines: list[str] = [
        bundle.verdict_headline,
        "",
        f"【运行概览】{plan.strategy_name}（{plan.strategy_id} v{plan.strategy_version}）｜"
        f"{plan.as_of_date} {stage_cn}{retro_tag}｜归档 `{run.run_id}`",
        f"- 覆盖统计：标的池 {stats.universe_count} 只 → 候选 {stats.candidate_count} 只"
        f"（可考虑 {stats.action_counts.get('consider', 0)} / 观察等待 {stats.action_counts.get('watch', 0)}"
        f" / 放弃 {stats.action_counts.get('skip', 0)} / 证据不足 {stats.action_counts.get('insufficient_evidence', 0)}），"
        f"淘汰汇总 {stats.rejected_total} 只；AI 调用：{ai_desc}",
    ]
    if not stats.universe_reconciled:
        lines.append(f"- 统计提示：候选 + 淘汰汇总与标的池存在差额 {stats.unaccounted_count} 只（已按归档原样保留）。")

    lines.append("")
    lines.append("【候选与手动行动清单（永不自动下单）】")
    if plan.candidates:
        for idx, cand in enumerate(plan.candidates, start=1):
            act_cn = ACTION_LABELS.get(cand.action, cand.action)
            label = f"{cand.name}（{cand.symbol}）" if cand.name else cand.symbol
            max_px = _fmt_price(cand.max_entry_price)
            ref_px = _fmt_price(cand.reference_price)
            wt = _fmt_pct(cand.target_weight_pct, signed=False)
            lines.append(
                f"{idx}. {label}｜[{act_cn}] 参考价 {ref_px}｜最高可接受价 {max_px}｜参考仓位 {wt}｜{cand.summary}"
            )
    elif is_empty_confirm_without_blocking_gaps(plan):
        if stats.gap_count > 0:
            lines.append(
                f"- 前日冻结初选名单为空（0 只），本期无可复核候选标的（另记录 {stats.gap_count} 条非阻断字段缺口，详见数据缺口节）。"
            )
        else:
            lines.append("- 前日冻结初选名单为空（0 只），本期无可复核候选标的。")
    elif stats.gap_count > 0:
        lines.append(f"- 本期无候选标的，且存在 {stats.gap_count} 条数据缺口，请先核查数据源状态（不将缺数视为无机会）。")
    else:
        lines.append("- 本期无符合门槛的候选标的。")

    lines.append("")
    lines.append("【原名单复盘（原名单价格观察，非扣费模拟账户收益）】")
    if bundle.prior_review is not None:
        pr = bundle.prior_review
        if pr.horizons:
            lines.append(
                f"- 对象：{pr.scope_label}（{pr.plan_date} `{pr.run_id}`，原名单 {pr.original_candidate_count} 只，修订版 r{pr.latest_revision}）"
            )
            for h in pr.horizons:
                hs = pr.summary_by_horizon[h]
                mean_s = _fmt_pct(hs["mean_return_pct"])
                win_s = f"{hs['win_rate_pct']:.1f}%" if hs["win_rate_pct"] is not None else "—"
                lines.append(
                    f"  · T+{h}：已观察 {hs['observed_count']} / 待到达 {hs['pending_count']} / 缺失 {hs['missing_count']}｜"
                    f"触发入场 {hs['triggered_count']} 只｜均涨跌 {mean_s}｜红盘率 {win_s}"
                )
        else:
            lines.append(
                f"- 对象：{pr.scope_label}（{pr.plan_date} `{pr.run_id}`，原名单 {pr.original_candidate_count} 只），尚未执行 T+N 观察复盘。"
            )
    else:
        lines.append("- 此前交易日暂无同策略版本归档，本份为首期记录。")

    if bundle.account is not None:
        acc = bundle.account
        lines.append("")
        lines.append(f"【前向模拟账本（{acc.disclaimer}）】")
        ret_s = _fmt_pct(acc.total_return_pct) if acc.total_return_pct is not None else "尚无净值快照"
        nav_day = acc.latest_nav_day or acc.last_trading_day or "—"
        ratio_part = ""
        if acc.position_ratio_pct is not None and acc.cash_ratio_pct is not None:
            ratio_part = f"｜仓位占比 {acc.position_ratio_pct:.1f}% / 现金占比 {acc.cash_ratio_pct:.1f}%"
        redact_part = "｜个人资金绝对额已脱敏" if acc.amounts_redacted else ""
        if acc.has_unsettled_activity and acc.latest_nav_day is not None and acc.total_return_pct is not None:
            lines.append(
                f"- 账户 `{acc.account_id}`：盘后净值截至 {acc.latest_nav_day}（累计收益 {ret_s}{ratio_part}）；"
                f"今日（{acc.last_trading_day}）盘中已新成交（待盘后盯市更新净值）："
                f"当前持仓 {acc.positions_count} 只｜累计成交 {acc.filled_count} 笔 / 拒单 {acc.rejected_count} 笔{redact_part}"
            )
        else:
            lines.append(
                f"- 账户 `{acc.account_id}`（截至 {nav_day}）：累计收益 {ret_s}｜持仓 {acc.positions_count} 只{ratio_part}"
                f"｜成交 {acc.filled_count} 笔 / 拒单 {acc.rejected_count} 笔{redact_part}"
            )
        if acc.missing_price_symbols:
            lines.append(f"- 估值提醒：以下持仓缺少最新价，按成本暂估（未填零）：{', '.join(acc.missing_price_symbols)}")

    if bundle.exit_advices:
        lines.append("")
        lines.append("【持仓退出提醒】")
        for adv in bundle.exit_advices:
            act_cn = EXIT_ACTION_LABELS.get(adv.action, adv.action)
            label = f"{adv.name}（{adv.symbol}）" if adv.name else adv.symbol
            lines.append(
                f"- {label}｜[{act_cn}] 现价 {_fmt_price(adv.current_price)}｜收益 {_fmt_pct(adv.return_pct)}｜{adv.reason}"
            )

    lines.append("")
    lines.append("【数据源与缺口】")
    src_pairs = [f"{k}={v or '无'}" for k, v in sorted(plan.data_sources.items())]
    lines.append(f"- 实际数据源：{('、'.join(src_pairs)) if src_pairs else '未记录'}")
    if plan.gaps:
        for gap in plan.gaps[:8]:
            code_cn = GAP_CODES.get(gap.code, gap.code)
            extra = " / ".join(p for p in (gap.source, gap.field, gap.symbol) if p)
            extra_s = f"（{extra}）" if extra else ""
            lines.append(f"- 缺口 [{gap.code}·{code_cn}]{extra_s}：{gap.message}")
        if len(plan.gaps) > 8:
            lines.append(f"- 另有 {len(plan.gaps) - 8} 条缺口详见离线 HTML 研报第 7 章。")
    else:
        lines.append("- 数据缺口：无记录条目（不代表证明上游数据源绝对完整）。")

    if report_filename:
        safe_name = Path(report_filename).name
        lines.append("")
        lines.append(f"【离线研报】`{safe_name}`（单文件离线可读，已脱敏，不含本机路径与密钥）")

    return "\n".join(lines)
