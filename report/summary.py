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
from report.report_index import short_batch_id


def _fmt_price(val: float | None) -> str:
    return f"{val:.2f} 元" if val is not None else "—"


def _fmt_pct(val: float | None, *, signed: bool = True) -> str:
    if val is None:
        return "—"
    return f"{val:+.2f}%" if signed else f"{val:.1f}%"


def _truncate_text(text: str, max_len: int) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1] + "…"


def _candidate_intercept_label(cand: object) -> str:
    checks = getattr(cand, "checks", ()) or ()
    reasons = [
        str(getattr(chk, "name", "") or "").strip()
        for chk in checks
        if getattr(chk, "status", None) in ("failed", "missing")
        and str(getattr(chk, "name", "") or "").strip()
    ]
    if reasons:
        return "、".join(dict.fromkeys(reasons[:2]))
    return _truncate_text(str(getattr(cand, "summary", "") or "未达条件"), 36)


def _safe_report_display_path(raw: str | None) -> str | None:
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith(("/", "\\", "~")) or "://" in text or (len(text) >= 2 and text[1] == ":"):
        return Path(text).name
    normalized = text.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return Path(text).name
    return "/".join(parts)


def render_chat_summary(
    bundle: ReportBundle,
    *,
    report_filename: str | None = None,
    compact: bool = False,
    hide_technical_ids: bool = False,
) -> str:
    """将 ReportBundle 渲染为适合对话框直接阅读的精简中文结论（不含本机路径与密钥）。"""
    run = bundle.run
    plan = run.plan
    stats = bundle.stats
    stage_cn = STAGE_LABELS.get(plan.stage, plan.stage)
    retro_tag = "｜事后补查" if run.retrospective else ""
    ai_desc = "0 次（纯代码规则）" if plan.ai_calls == 0 else f"{plan.ai_calls} 次"

    if compact:
        strat_hdr = (
            f"{plan.strategy_name}（v{plan.strategy_version}）"
            if hide_technical_ids
            else f"{plan.strategy_name}（{plan.strategy_id} v{plan.strategy_version}）"
        )
        lines: list[str] = [
            f"{strat_hdr}｜"
            f"{plan.as_of_date} {stage_cn}{retro_tag}｜标的池{stats.universe_count}→候选{stats.candidate_count}"
            f"（可买{stats.action_counts.get('consider', 0)}/观望{stats.action_counts.get('watch', 0)}"
            f"/放弃{stats.action_counts.get('skip', 0)}/缺证{stats.action_counts.get('insufficient_evidence', 0)}）",
        ]
    else:
        if hide_technical_ids:
            overview_line = (
                f"【运行概览】{plan.strategy_name}（v{plan.strategy_version}）｜"
                f"{plan.as_of_date} {stage_cn}{retro_tag}｜批次 `{short_batch_id(run.run_id)}`"
            )
        else:
            overview_line = (
                f"【运行概览】{plan.strategy_name}（{plan.strategy_id} v{plan.strategy_version}）｜"
                f"{plan.as_of_date} {stage_cn}{retro_tag}｜归档 `{run.run_id}`"
            )
        lines = [
            bundle.verdict_headline,
            "",
            overview_line,
            f"- 覆盖统计：标的池 {stats.universe_count} 只 → 候选 {stats.candidate_count} 只"
            f"（可考虑 {stats.action_counts.get('consider', 0)} / 观察等待 {stats.action_counts.get('watch', 0)}"
            f" / 放弃 {stats.action_counts.get('skip', 0)} / 证据不足 {stats.action_counts.get('insufficient_evidence', 0)}），"
            f"淘汰汇总 {stats.rejected_total} 只；AI 调用：{ai_desc}",
        ]
        if not stats.universe_reconciled:
            lines.append(f"- 统计提示：候选 + 淘汰汇总与标的池存在差额 {stats.unaccounted_count} 只（已按归档原样保留）。")

    if not compact:
        lines.append("")
    lines.append("【候选清单（非实盘）】" if compact else "【候选与手动行动清单（永不自动下单）】")
    if plan.candidates:
        if compact:
            consider_cands = [c for c in plan.candidates if c.action == "consider"]
            non_consider = [c for c in plan.candidates if c.action != "consider"]
            if consider_cands:
                detail_limit = 15
                summary_cap = 28 if len(consider_cands) <= 5 else 16
                for idx, cand in enumerate(consider_cands[:detail_limit], start=1):
                    label = f"{cand.name}({cand.symbol})" if cand.name else cand.symbol
                    ref_px = f"{cand.reference_price:.2f}" if cand.reference_price is not None else "—"
                    max_px = f"{cand.max_entry_price:.2f}" if cand.max_entry_price is not None else "—"
                    wt = _fmt_pct(cand.target_weight_pct, signed=False)
                    short_sum = _truncate_text(cand.summary, summary_cap)
                    lines.append(
                        f"{idx}. {label} {ref_px}/限{max_px} 仓{wt}" + (f"｜{short_sum}" if short_sum else "")
                    )
                if len(consider_cands) > detail_limit:
                    rest = [
                        f"{c.name}({c.symbol})" if c.name else c.symbol
                        for c in consider_cands[detail_limit:]
                    ]
                    lines.append(f"- 其余 {len(rest)} 只可考虑：{'、'.join(rest)}")
            else:
                lines.append("- 本期无可立即考虑（consider）标的。")
            if non_consider:
                watch_cnt = sum(1 for c in non_consider if c.action == "watch")
                skip_cnt = sum(1 for c in non_consider if c.action == "skip")
                insuff_cands = [c for c in non_consider if c.action == "insufficient_evidence"]
                reason_counts: dict[str, int] = {}
                for cand in non_consider:
                    key = _candidate_intercept_label(cand)
                    reason_counts[key] = reason_counts.get(key, 0) + 1
                top_reasons = sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
                top_str = "、".join(f"{r}×{cnt}" for r, cnt in top_reasons)
                lines.append(
                    f"- 非可买 {len(non_consider)} 只（观望{watch_cnt}/放弃{skip_cnt}/缺证{len(insuff_cands)}）｜主要拦截：{top_str}"
                )
                if insuff_cands:
                    sample_labels = [
                        f"{c.name}({c.symbol})" if c.name else c.symbol for c in insuff_cands[:5]
                    ]
                    more = f" 等{len(insuff_cands)}只" if len(insuff_cands) > 5 else ""
                    lines.append(f"- 证据不足：{'、'.join(sample_labels)}{more}")
        else:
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

    if not compact:
        lines.append("")
        lines.append("【原名单复盘（原名单价格观察，非扣费模拟账户收益）】")
        if bundle.prior_review is not None:
            pr = bundle.prior_review
            pr_ref = short_batch_id(pr.run_id) if hide_technical_ids else pr.run_id
            if pr.horizons:
                lines.append(
                    f"- 对象：{pr.scope_label}（{pr.plan_date} `{pr_ref}`，原名单 {pr.original_candidate_count} 只，修订版 r{pr.latest_revision}）"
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
                    f"- 对象：{pr.scope_label}（{pr.plan_date} `{pr_ref}`，原名单 {pr.original_candidate_count} 只），尚未执行 T+N 观察复盘。"
                )
        else:
            lines.append("- 此前交易日暂无同策略版本归档，本份为首期记录。")

    if bundle.account is not None:
        acc = bundle.account
        if not compact:
            lines.append("")
            lines.append(f"【前向模拟账本（{acc.disclaimer}）】")
        ret_s = (
            _fmt_pct(acc.total_return_pct)
            if acc.total_return_pct is not None
            else ("尚无净值" if compact else "尚无净值快照")
        )
        nav_day = acc.latest_nav_day or acc.last_trading_day or "—"
        if compact:
            compact_acct = (
                f"{plan.strategy_name}（v{plan.strategy_version}，{nav_day}）"
                if hide_technical_ids
                else f"{acc.account_id}（{nav_day}）"
            )
            lines.append(
                f"【模拟账本】{compact_acct}收益{ret_s}｜持仓{acc.positions_count}只｜累计成交{acc.filled_count}/拒单{acc.rejected_count}"
            )
            if acc.missing_price_symbols:
                lines.append(f"- 缺价暂估：{', '.join(acc.missing_price_symbols[:5])}")
        else:
            ratio_part = ""
            if acc.position_ratio_pct is not None and acc.cash_ratio_pct is not None:
                ratio_part = f"｜仓位占比 {acc.position_ratio_pct:.1f}% / 现金占比 {acc.cash_ratio_pct:.1f}%"
            redact_part = "｜个人资金绝对额已脱敏" if acc.amounts_redacted else ""
            acct_label = (
                f"{plan.strategy_name}（v{plan.strategy_version}）"
                if hide_technical_ids
                else f"账户 `{acc.account_id}`"
            )
            if acc.has_unsettled_activity and acc.latest_nav_day is not None and acc.total_return_pct is not None:
                lines.append(
                    f"- {acct_label}：盘后净值截至 {acc.latest_nav_day}（累计收益 {ret_s}{ratio_part}）；"
                    f"今日（{acc.last_trading_day}）盘中已新成交（待盘后盯市更新净值）："
                    f"当前持仓 {acc.positions_count} 只｜累计成交 {acc.filled_count} 笔 / 拒单 {acc.rejected_count} 笔{redact_part}"
                )
            else:
                lines.append(
                    f"- {acct_label}（截至 {nav_day}）：累计收益 {ret_s}｜持仓 {acc.positions_count} 只{ratio_part}"
                    f"｜成交 {acc.filled_count} 笔 / 拒单 {acc.rejected_count} 笔{redact_part}"
                )
            if acc.missing_price_symbols:
                lines.append(f"- 估值提醒：以下持仓缺少最新价，按成本暂估（未填零）：{', '.join(acc.missing_price_symbols)}")

    if bundle.exit_advices:
        if not compact:
            lines.append("")
        lines.append("【持仓退出提醒】")
        if compact:
            non_hold = [adv for adv in bundle.exit_advices if adv.action != "hold"]
            hold_count = len(bundle.exit_advices) - len(non_hold)
            for adv in non_hold:
                act_cn = EXIT_ACTION_LABELS.get(adv.action, adv.action)
                label = f"{adv.name}({adv.symbol})" if adv.name else adv.symbol
                lines.append(
                    f"- {label} [{act_cn}] 价{_fmt_price(adv.current_price)} 盈亏{_fmt_pct(adv.return_pct)}｜{_truncate_text(adv.reason, 48)}"
                )
            if hold_count > 0:
                if non_hold:
                    lines.append(f"- 其余 {hold_count} 只持仓继续持有（详见离线研报）。")
                else:
                    lines.append(f"- 全部 {hold_count} 只持仓继续持有，无退出触发。")
        else:
            for adv in bundle.exit_advices:
                act_cn = EXIT_ACTION_LABELS.get(adv.action, adv.action)
                label = f"{adv.name}（{adv.symbol}）" if adv.name else adv.symbol
                lines.append(
                    f"- {label}｜[{act_cn}] 现价 {_fmt_price(adv.current_price)}｜收益 {_fmt_pct(adv.return_pct)}｜{adv.reason}"
                )

    if compact:
        src_pairs = [f"{k}={v or '无'}" for k, v in sorted(plan.data_sources.items())]
        lines.append(f"【数据源】{('、'.join(src_pairs)) if src_pairs else '未记录'}｜缺口 {len(plan.gaps)} 条")
        for gap in plan.gaps[:5]:
            lines.append(f"- [{gap.code}] {_truncate_text(gap.message, 60)}")
        if len(plan.gaps) > 5:
            lines.append(f"- 另有 {len(plan.gaps) - 5} 条缺口见离线研报。")
    else:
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

        safe_display = _safe_report_display_path(report_filename)
        if safe_display:
            lines.append("")
            lines.append(f"【离线研报】`{safe_display}`（单文件离线可读，已脱敏，不含本机路径与密钥）")

    return "\n".join(lines)
