"""离线单文件脱敏 HTML 研报渲染与修订留痕导出器（纯标准库，零外链）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import html
import json
import os
from pathlib import Path
import time as time_mod
from typing import Any, Iterable, Mapping

from core.config import Settings
from core.market import SHANGHAI
from core.models import ACTION_TYPES, GAP_CODES, ExitAdvice
from ledger import account_exists, account_id_for, list_accounts
from report.builder import (
    ACTION_LABELS,
    EXIT_ACTION_LABELS,
    OBSERVATION_STATUS_LABELS,
    STAGE_LABELS,
    AccountSummaryData,
    PriorReviewData,
    ReportBundle,
    build_report_bundle,
    is_empty_confirm_without_blocking_gaps,
    verify_bundle_consistency,
)
from report.report_index import (
    META_RUN_ID_NAME,
    extract_html_meta,
    load_report_index,
    record_run_report,
    resolve_account_report_path,
    resolve_account_report_target_path,
    resolve_daily_stage_label,
    sanitize_filename_component,
    short_batch_id,
)
from report.sanitize import ReportError, build_sanitize_context, find_leaks
from report.site_nav import SITE_NAV_CSS, rel_href, render_site_nav, site_nav_hrefs
from report.summary import render_chat_summary

DATASET_LABELS: dict[str, str] = {
    "stock_list": "股票基础列表",
    "daily_bars": "历史/收盘日线",
    "daily_metrics": "日线估值与换手指标",
    "market_snapshot": "全市场快照",
    "realtime_quote": "个股实时报价",
    "trade_calendar": "A 股交易日历",
    "concept_list": "概念与行业板块目录",
    "concept_members": "板块成分映射",
    "board_index_snapshot": "板块指数实时快照",
    "board_index_bars": "板块指数历史日线",
    "limit_pool": "每日涨跌停与炸板池",
    "limit_stats": "涨停市场强度与连板统计",
    "price_limits": "每日涨跌停价格",
    "auction_snapshot": "集合竞价快照",
    "stock_moneyflow": "个股主力资金流",
    "board_moneyflow": "板块主力资金流",
    "financial_ttm": "财报 PIT TTM 指标",
    "shareholder_count": "股东户数（PIT）",
    "top10_holders": "前十大股东（PIT）",
    "holder_trade": "重要股东增减持（PIT）",
    "equity_pledge": "股权质押周报（PIT）",
    "share_float": "限售股解禁计划（PIT）",
    "sw_industry": "申万一级行业分类",
}

CHECK_STATUS_LABELS: dict[str, str] = {
    "passed": "通过",
    "failed": "未通过",
    "missing": "缺失",
}

EVENT_TYPE_LABELS: dict[str, str] = {
    "init": "账户初始化",
    "day_rollover": "日切解锁(T+1)",
    "order_filled": "模拟成交",
    "order_rejected": "风控拒单",
    "sim_run_applied": "模拟推进记录",
}

UNIT_LABELS: dict[str, str] = {
    "CNY/share": "元/股",
    "CNY": "元",
    "points": "点",
    "%": "%",
    "shares": "股",
    "ratio": "比率",
    "count": "个/次",
    "bool": "是/否",
    "text": "文本",
}

SOURCE_LABELS: dict[str, str] = {
    "fuyao": "扶摇行情",
    "tushare": "Tushare",
    "local_history": "本地历史库",
    "sina": "新浪行情",
    "tencent": "腾讯行情",
}

FIELD_LABELS: dict[str, str] = {
    "symbol": "证券代码",
    "name": "证券名称",
    "industry": "所属行业",
    "list_date": "上市日期",
    "limit_up": "涨停价",
    "limit_down": "跌停价",
    "last": "最新价",
    "prev_close": "昨收价",
    "open": "开盘价",
    "high": "最高价",
    "low": "最低价",
    "close": "收盘价",
    "volume": "成交量",
    "amount": "成交额",
    "pct_change": "涨跌幅",
    "turnover_rate": "换手率",
    "total_mv": "总市值",
    "float_mv": "流通市值",
    "adj_factor": "复权因子",
    "board_code": "板块代码",
    "board_name": "板块名称",
    "board_type": "板块类别",
    "member_count": "成分股数",
    "seal_amount": "封单金额",
    "max_seal_amount": "峰值封单额",
    "first_limit_time": "首次涨停时刻",
    "last_limit_time": "最后封板时刻",
    "open_times": "开板次数",
    "limit_times": "连板次数",
    "limit_reason": "涨停原因",
    "auction_price": "竞价价",
    "auction_pct": "竞价涨跌幅",
    "auction_volume": "竞价成交量",
    "auction_amount": "竞价成交额",
    "auction_unmatched": "竞价未匹配量",
    "net_inflow": "主力净流入额",
    "net_inflow_rate": "主力净流入占比",
    "deducted_profit_ttm": "扣非归母净利润(TTM)",
    "net_profit_attr_p_ttm": "归母净利润(TTM)",
    "revenue_ttm": "营业收入(TTM)",
    "ocf_ttm": "经营现金流净额(TTM)",
    "equity_attr_p": "归母净资产",
    "roe_ttm": "净资产收益率(TTM)",
    "revenue_yoy": "营收同比增速",
    "debt_to_assets": "资产负债率",
    "earnings_cash_content_ttm": "盈利现金含量",
    "report_period": "财报报告期",
    "ann_date": "财报公告日",
    "end_date": "统计截止日",
    "prev_end_date": "上期统计截止日",
    "effective_date": "PIT 生效日",
    "latest_ann_date": "最新公告日",
    "next_float_date": "最近解禁日",
    "scope": "股东统计口径",
    "holder_num": "股东户数",
    "prev_holder_num": "上期股东户数",
    "holder_num_change_pct": "股东户数环比变化率",
    "top10_float_ratio": "前十大流通股东合计占比",
    "top10_hold_ratio": "前十大股东占总股本比",
    "prev_top10_float_ratio": "上期前十大流通股东占比",
    "top10_float_ratio_change": "前十大流通股东占比变动",
    "top10_hold_shares": "前十大股东持股合计",
    "top10_hold_change_shares": "前十大股东持股变动合计",
    "holder_record_count": "前十大股东记录数",
    "window_days": "统计窗口天数",
    "net_trade_shares": "重要股东净增减持股数",
    "net_trade_ratio_pct": "重要股东净增减持占流通股比",
    "increase_count": "增持公告笔数",
    "decrease_count": "减持公告笔数",
    "event_count": "增减持公告笔数",
    "pledge_count": "股权质押笔数",
    "unrest_pledge": "无限售质押股数",
    "rest_pledge": "限售质押股数",
    "total_share": "总股本",
    "pledge_ratio": "股权质押占总股本比",
    "upcoming_float_shares": "未来窗口解禁股数",
    "upcoming_float_ratio_pct": "未来窗口解禁占总股本比",
    "unlock_event_count": "未来窗口解禁事件笔数",
    "holder_net_trade_ratio_90d": "近90日股东净增减持占比",
    "equity_pledge_ratio": "股权质押占总股本比",
    "upcoming_float_unlock_ratio_90d": "未来90日限售解禁占总股本比",
    "turnover_mean_20d": "20日平均换手率",
}

PARAM_LABELS: dict[str, tuple[str, str]] = {
    "exclude_st": ("排除 ST / 退市风险股", "bool"),
    "exclude_bj": ("排除北交所股票", "bool"),
    "exclude_new": ("排除未开板新股", "bool"),
    "exclude_20cm": ("限定 10% 涨跌幅主板", "bool"),
    "min_price": ("最低收盘价门槛", "元"),
    "min_amount_mean_20d": ("最低 20 日均成交额", "cny"),
    "min_ret_20d": ("20 日涨幅下限", "%"),
    "max_ret_20d": ("20 日涨幅上限", "%"),
    "min_ret_5d": ("5 日涨幅下限", "%"),
    "max_ret_5d": ("5 日涨幅上限", "%"),
    "min_ma20_bias": ("20 日均线乖离率下限", "%"),
    "max_ma20_bias": ("20 日均线乖离率上限", "%"),
    "min_ma10_bias": ("10 日均线乖离率下限", "%"),
    "max_ma10_bias": ("10 日均线乖离率上限", "%"),
    "min_volume_ratio_5d": ("5 日量比下限", "倍"),
    "max_volume_ratio_5d": ("5 日量比上限", "倍"),
    "min_net_inflow_rate": ("主力资金净流入占比下限", "%"),
    "concept_lookback_days": ("主线概念观察窗口", "日"),
    "top_concepts": ("入选主线概念数量上限", "个"),
    "min_concept_rel_ret_5d": ("主线概念 5 日相对超额下限", "%"),
    "min_concept_ret_5d": ("主线概念 5 日绝对涨幅底线", "%"),
    "min_concept_ret_1d": ("主线概念当日涨幅下限", "%"),
    "min_concept_limit_up_count": ("主线概念涨停家数下限", "只"),
    "min_market_seal_rate_pct": ("市场封板率门槛", "%"),
    "min_market_limit_up_count": ("市场涨停家数门槛", "家"),
    "max_first_limit_time": ("最晚首次封板时刻", ""),
    "max_open_times": ("最多允许盘中开板次数", "次"),
    "min_seal_amount": ("最低收盘封单额", "cny"),
    "min_float_mv": ("流通市值下限", "cny"),
    "max_float_mv": ("流通市值上限", "cny"),
    "max_draft_candidates": ("盘后初选观察名额上限", "只"),
    "max_positions": ("最多入选 / 持仓数量", "只"),
    "single_weight_pct": ("单只参考仓位上限", "%"),
    "max_gap_up_pct": ("次日开盘高开上限（不追高）", "%"),
    "min_gap_down_pct": ("次日开盘低开下限", "%"),
    "min_confirm_gain_pct": ("尾盘复核涨跌幅下限", "%"),
    "max_confirm_gain_pct": ("尾盘复核涨幅上限（不追高）", "%"),
    "max_intraday_pullback_pct": ("日内冲高最大回落容忍", "%"),
    "min_concept_intraday_pct": ("主线概念日内退潮拦截线", "%"),
    "require_board_snapshot": ("强制要求板块实时指数快照", "bool"),
    "min_auction_gap_pct": ("09:26 竞价高开下限", "%"),
    "max_auction_gap_pct": ("09:26 竞价高开上限", "%"),
    "min_auction_yday_ratio_pct": ("竞价量占昨日成交量下限", "%"),
    "min_auction_amount": ("最低集合竞价成交额", "cny"),
    "max_auction_turnover_pct": ("竞价换手率过热上限", "%"),
    "max_unmatched_sell_ratio": ("竞价未匹配卖压容忍倍数", "倍"),
    "max_entry_slip_pct": ("开盘介入限价容忍滑点", "%"),
    "stop_loss_pct": ("固定止损线", "%"),
    "take_profit_pct": ("固定止盈线", "%"),
    "trailing_activate_pct": ("移动止盈激活涨幅", "%"),
    "trailing_drawdown_pct": ("移动止盈最大回撤", "%"),
    "ma10_break_tolerance_pct": ("10 日均线破位容忍幅度", "%"),
    "board_limit_threshold_pct": ("连板晋级判定涨幅门槛", "%"),
    "board_break_exit_pct": ("连板转弱退出跌幅线", "%"),
    "rebound_hold_pct": ("未晋级强反包暂留涨幅线", "%"),
    "max_hold_calendar_days": ("短线最长持有自然日", "天"),
    "min_pullback_10d_pct": ("距 10 日高点最小回撤", "%"),
    "max_pullback_10d_pct": ("距 10 日高点最大回撤", "%"),
    "benchmark_index": ("择时基准指数", ""),
    "ma_fast_days": ("择时快均线窗口", "日"),
    "ma_slow_days": ("择时慢均线窗口", "日"),
    "full_max_positions": ("满档持仓数量上限", "只"),
    "full_single_weight_pct": ("满档单只参考仓位", "%"),
    "half_max_positions": ("半档持仓数量上限", "只"),
    "half_single_weight_pct": ("半档单只参考仓位", "%"),
    "min_ma60_bias": ("60 日均线乖离率下限", "%"),
    "max_ma60_bias": ("60 日均线乖离率上限", "%"),
    "max_volatility_20d": ("20 日收益波动率上限", "%"),
    "min_total_mv": ("总市值下限", "cny"),
    "min_deducted_ep_ttm": ("扣非盈利收益率(E/P)下限", "%"),
    "exit_deducted_ep_ttm": ("基本面恶化退出扣非 E/P 线", "%"),
    "min_roe_ttm": ("净资产收益率(ROE TTM)下限", "%"),
    "min_earnings_cash_content": ("盈利现金含量下限", "倍"),
    "min_revenue_growth_ttm": ("营收同比增速下限", "%"),
    "max_debt_to_assets": ("资产负债率上限", "%"),
    "min_book_to_market": ("账面市值比(1/PB)下限", "倍"),
    "ma20_break_tolerance_pct": ("20 日均线破位容忍幅度", "%"),
    "ma60_break_tolerance_pct": ("60 日均线破位容忍幅度", "%"),
    "max_holder_num_change_pct": ("股东户数环比变化上限", "%"),
    "min_top10_float_ratio": ("前十大流通股东占比下限", "%"),
    "min_holder_net_trade_ratio_90d": ("近90日股东净增减持占比下限", "%"),
    "max_equity_pledge_ratio": ("股权质押占总股本比上限", "%"),
    "max_upcoming_float_unlock_ratio_90d": ("未来90日限售解禁占比上限", "%"),
    # 通用组合控仓、行业分散、多板块止损与缓冲调仓参数
    "max_picks": ("单期精选数量上限", "只"),
    "max_per_industry": ("单行业持仓数量上限", "只"),
    "max_draft_per_pool": ("单子池盘后初选名额上限", "只"),
    "buffer_size": ("缓冲留存池名次上限", "只"),
    "picks_dir": ("定稿选股单目录", ""),
    "default_max_gain_pct": ("次日复核默认最高涨幅上限", "%"),
    "ma_mid_days": ("择时中均线窗口", "日"),
    "main_index": ("主板择时基准指数", ""),
    "growth_index": ("成长板块择时基准指数", ""),
    "rs_buffer_pct": ("强弱切换缓冲幅度", "%"),
    "enable_regime_switch": ("启用大盘均线择时开关", "bool"),
    "enable_freezing_point_guard": ("启用跌停情绪冰点保护", "bool"),
    "allow_open_quote_fallback": ("竞价缺数时允许开盘价降级", "bool"),
    "regime_exit_buffer_pct": ("宏观双破清仓缓冲幅度", "%"),
    "entry_buffer_pct": ("均线突破入场缓冲幅度", "%"),
    "entry_confirm_days": ("入场均线站稳确认天数", "日"),
    "trend_break_confirm_days": ("趋势破位退出确认天数", "日"),
    "macro_exit_cooldown_days": ("宏观清仓后冷静观察天数", "日"),
    "macro_exit_exempt_peak_pct": ("强势豁免宏观清仓峰值浮盈线", "%"),
    "position_weights_pct": ("分名次目标仓位权重", "%"),
    "full_position_weights_pct": ("满档分名次目标仓位", "%"),
    "half_position_weights_pct": ("半档分名次目标仓位", "%"),
    "weight_scale_20cm": ("创业/科创板仓位缩放系数", "倍"),
    "stop_loss_mainboard_pct": ("主板固定止损线", "%"),
    "stop_loss_20cm_pct": ("创业/科创板固定止损线", "%"),
    "stop_loss_bj_pct": ("北交所固定止损线", "%"),
    "max_hold_trading_days": ("短线观察持有上限", "日"),
    "hard_max_hold_trading_days": ("最长硬轮动持有上限", "日"),
    "strong_hold_min_return_pct": ("强势续持最低收益率线", "%"),
    "exclude_one_word_board": ("排除全天一字涨停板", "bool"),
    "min_two_board_promo_pct": ("二板晋级率最低门槛", "%"),
    "max_market_limit_down_count": ("市场非 ST 跌停家数上限", "家"),
    "min_turnover_rate_pct": ("日换手率下限", "%"),
    "max_turnover_rate_pct": ("日换手率上限", "%"),
    "require_positive_moneyflow": ("要求主力资金净流入为正", "bool"),
    "max_draft_upper_shadow_pct": ("盘后初选长上影上限", "%"),
    "min_day_change_pct": ("当日涨跌幅下限", "%"),
    "max_day_change_pct": ("当日涨跌幅上限", "%"),
    "min_day_gain_pct": ("当日最低涨幅门槛", "%"),
    "min_intraday_low_pct": ("盘中最低跌幅底线", "%"),
    "max_limit_times": ("允许连板高度上限", "板"),
    "skip_top_concepts": ("跳过头部拥挤主线数量", "个"),
    "exclude_top_concept_overlap": ("剔除与头部主线重叠个股", "bool"),
    "top_concept_overlap_penalty": ("头部主线重叠扣分权重", ""),
    "exit_min_roe_ttm": ("基本面恶化退出 ROE 下限", "%"),
    "exit_min_revenue_yoy": ("基本面恶化退出营收增速下限", "%"),
    "exit_min_cash_content": ("基本面恶化退出盈利现金含量下限", "倍"),
    "fin_require_deducted_profit_pos": ("要求扣非净利润(TTM)为正", "bool"),
    "fin_min_roe_ttm": ("基本面过滤 ROE(TTM) 下限", "%"),
    "fin_min_earnings_cash_content": ("基本面过滤盈利现金含量下限", "倍"),
    "fin_max_debt_to_assets": ("基本面过滤资产负债率上限", "%"),
    "fin_exempt_financial_sector": ("金融行业豁免部分财报过滤", "bool"),
    "winsorize_mad_n": ("MAD 去极值倍数阈值", "倍"),
    "mad_scale": ("MAD 标准差换算系数", ""),
    "neutralize_industry": ("执行申万一级行业中性化", "bool"),
    "neutralize_size": ("执行总市值对数中性化", "bool"),
    "ep_weight": ("扣非盈利收益率(E/P)因子权重", ""),
    "low_turnover_weight": ("低换手因子权重", ""),
    "require_positive_deducted_profit": ("仅保留扣非净利润为正标的", "bool"),
}


_BOARD_VARIANT_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("_20cm", "（创业/科创 20cm）"),
    ("_10cm", "（主板 10%）"),
)


def _resolve_param_label(
    key: str,
    custom_labels: dict[str, tuple[str, str]] | None = None,
) -> tuple[str, str]:
    """按 策略自定义 param_labels -> 公共 PARAM_LABELS -> 10cm/20cm 板块后缀推导 解析中文标签。"""
    if custom_labels and key in custom_labels:
        return custom_labels[key]
    if key in PARAM_LABELS:
        return PARAM_LABELS[key]
    for suffix, board_tag in _BOARD_VARIANT_SUFFIXES:
        if key.endswith(suffix):
            base = key[: -len(suffix)]
            candidates = [base, f"{base}_pct"]
            if base.endswith("_tol"):
                candidates.append(f"{base[:-4]}_tolerance_pct")
            for cand in candidates:
                if custom_labels and cand in custom_labels:
                    lbl, kind = custom_labels[cand]
                    return f"{lbl}{board_tag}", kind
                if cand in PARAM_LABELS:
                    lbl, kind = PARAM_LABELS[cand]
                    return f"{lbl}{board_tag}", kind
    return key, "raw"


def _fmt_source(source: str | None) -> str:
    if not source:
        return "—"
    parts = [SOURCE_LABELS.get(part.strip(), part.strip()) for part in source.split("+") if part.strip()]
    return " + ".join(parts) if parts else "—"


def _fmt_field(field: str | None) -> str:
    if not field:
        return "—"
    return FIELD_LABELS.get(field, field)


def _short_batch_id(run_id: str) -> str:
    return short_batch_id(run_id)


def _fmt_scalar_unit(val: int | float, kind: str) -> str:
    if kind == "cny":
        if abs(val) >= 1e8:
            return f"{val / 1e8:.2f} 亿元"
        if abs(val) >= 1e4:
            return f"{val / 1e4:.2f} 万元"
        return f"{val:.2f} 元"
    if kind in ("%", "元", "只", "倍", "日", "个", "次", "家", "天", "板"):
        txt = str(int(val)) if isinstance(val, int) or float(val).is_integer() else f"{val:g}"
        return f"{txt}%" if kind == "%" else f"{txt} {kind}"
    return str(int(val)) if isinstance(val, int) or float(val).is_integer() else f"{val:g}"


def _fmt_param_row(
    key: str,
    val: Any,
    custom_labels: dict[str, tuple[str, str]] | None = None,
) -> tuple[str, str]:
    label, kind = _resolve_param_label(key, custom_labels)
    if val is None:
        return label, "未启用"
    if isinstance(val, str) and not val.strip():
        return label, "默认"
    if isinstance(val, bool) or kind == "bool":
        return label, ("是" if val else "否")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return label, _fmt_scalar_unit(val, kind)
    if isinstance(val, list) and val and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
        return label, " / ".join(_fmt_scalar_unit(x, kind) for x in val)
    if isinstance(val, (dict, list)):
        return label, json.dumps(val, ensure_ascii=False)
    return label, str(val)


@dataclass(frozen=True)
class ExportedReport:
    """一次完整离线研报导出结果。"""

    run_id: str
    html_path: Path
    html_filename: str
    chat_summary: str
    bundle: ReportBundle
    leaks: tuple[str, ...] = ()
    rel_path: str | None = None


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_dt(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    aware = dt.astimezone(SHANGHAI) if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)
    return f"{aware.strftime('%Y-%m-%d %H:%M:%S')}（北京时间 UTC+08:00）"


def _fmt_num(val: float | int | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{float(val):.{digits}f}{suffix}"


def _fmt_pct_span(val: float | None, digits: int = 2) -> str:
    if val is None:
        return '<span class="muted">—</span>'
    num = float(val)
    cls = "up" if num > 0 else ("down" if num < 0 else "muted")
    sign = "+" if num > 0 else ""
    return f'<span class="{cls}">{sign}{num:.{digits}f}%</span>'


def _fmt_check_actual(actual: float | str | None, unit: str) -> str:
    if actual is None:
        return "—"
    if isinstance(actual, str):
        return actual
    if unit == "CNY" and abs(actual) >= 1e7:
        return f"{actual / 1e8:.2f} 亿元"
    if unit == "%":
        return f"{actual:.2f}%"
    return f"{actual:.4g}"


def _action_badge(action: str) -> str:
    cls = {
        "consider": "b-gold",
        "watch": "b-pass",
        "skip": "b-fail",
        "insufficient_evidence": "b-no",
    }.get(action, "b-watch")
    return f'<span class="badge {cls}">{_esc(ACTION_LABELS.get(action, action))}</span>'


def _check_badge(status: str) -> str:
    cls = {"passed": "b-pass", "failed": "b-fail", "missing": "b-no"}.get(status, "b-watch")
    return f'<span class="badge {cls}">{_esc(CHECK_STATUS_LABELS.get(status, status))}</span>'


def _obs_badge(status: str) -> str:
    cls = {"observed": "b-pass", "pending": "b-watch", "missing": "b-no"}.get(status, "b-watch")
    return f'<span class="badge {cls}">{_esc(OBSERVATION_STATUS_LABELS.get(status, status))}</span>'


def _exit_badge(action: str) -> str:
    cls = {"hold": "b-pass", "exit": "b-no", "reduce": "b-fail", "insufficient_evidence": "b-watch"}.get(action, "b-watch")
    return f'<span class="badge {cls}">{_esc(EXIT_ACTION_LABELS.get(action, action))}</span>'


def _search_toolbar(
    target_id: str,
    label: str,
    *,
    status_label: str | None = None,
    status_options: tuple[tuple[str, str], ...] = (),
) -> str:
    select_html = ""
    if status_label and status_options:
        opts = "".join(f'<option value="{_esc(k)}">{_esc(v)}</option>' for k, v in status_options)
        select_html = (
            f'<label class="filter-lbl" for="status-{_esc(target_id)}">{_esc(status_label)}</label>'
            f'<select id="status-{_esc(target_id)}" data-status-filter="{_esc(target_id)}">'
            f'<option value="">全部</option>{opts}</select>'
        )
    return (
        f'<div class="toolbar">'
        f'<label class="filter-lbl" for="search-{_esc(target_id)}">{_esc(label)}</label>'
        f'<input id="search-{_esc(target_id)}" type="search" data-filter="{_esc(target_id)}" '
        f'placeholder="输入代码、名称、条件或关键词实时筛选">'
        f'{select_html}'
        f'<button type="button" class="btn-reset" data-reset-filter="{_esc(target_id)}">清空</button>'
        f'<span class="count-pill" data-count="{_esc(target_id)}" role="status" aria-live="polite"></span>'
        f'</div>'
    )


def _bar_chart(title: str, rows: list[tuple[str, int, str]], caption: str) -> str:
    if not rows:
        return f'<div class="empty">{_esc(title)}：暂无记录。</div>'
    max_val = max(1, *(cnt for _, cnt, _ in rows))
    bars = []
    for lbl, cnt, tone in rows:
        pct = (cnt / max_val) * 100.0 if cnt > 0 else 0.0
        bars.append(
            f'<div class="chart-row">'
            f'<span class="chart-lbl" title="{_esc(lbl)}">{_esc(lbl)}</span>'
            f'<div class="chart-track" aria-hidden="true"><i class="{_esc(tone)}" style="width:{pct:.1f}%"></i></div>'
            f'<b>{cnt}</b>'
            f'</div>'
        )
    return (
        f'<figure class="distribution">'
        f'<figcaption>{_esc(title)}</figcaption>'
        f'<div class="chart-bars">{"".join(bars)}</div>'
        f'<p class="chart-caption">{_esc(caption)}</p>'
        f'</figure>'
    )


def _render_sec1_review_and_account(
    prior: PriorReviewData | None,
    account: AccountSummaryData | None,
    *,
    strategy_name: str | None = None,
    strategy_version: str | None = None,
    hide_technical_ids: bool = False,
) -> str:
    parts: list[str] = []

    parts.append('<h3>1.1 原名单价格观察复盘</h3>')
    if prior is None:
        parts.append(
            '<div class="empty">此前交易日暂无同策略版本的已归档原名单。本份为首期观察记录，后续运行将自动关联此前冻结原名单进行 T+N 复盘。</div>'
        )
    else:
        stage_cn = STAGE_LABELS.get(prior.stage, prior.stage)
        rev_txt = f"第 {prior.latest_revision} 版" if prior.latest_revision is not None else "尚未复盘"
        parts.append(
            f'<p class="notice-bar"><strong>口径声明</strong>：{_esc(prior.disclaimer)}；冻结原名单一经归档永不改写。</p>'
        )
        parts.append(
            '<dl class="facts">'
            f'<div><dt>复盘范围</dt><dd>{_esc(prior.scope_label)}</dd></div>'
            f'<div><dt>原计划批次</dt><dd><code>{_esc(_short_batch_id(prior.run_id))}</code></dd></div>'
            f'<div><dt>原计划日期 / 阶段</dt><dd>{_esc(prior.plan_date)} · {_esc(stage_cn)}</dd></div>'
            f'<div><dt>原名单数量</dt><dd>{prior.original_candidate_count} 只</dd></div>'
            f'<div><dt>观察修订版</dt><dd>{_esc(rev_txt)}</dd></div>'
            '</dl>'
        )

        if prior.rows:
            kpis: list[str] = []
            for h in prior.horizons:
                hs = prior.summary_by_horizon[h]
                kpis.append(
                    f'<div class="env gold"><div class="v">{_fmt_pct_span(hs["mean_return_pct"])}</div>'
                    f'<div class="k">T+{h} 观察均涨跌（已观察 {hs["observed_count"]} / 共 {hs["total_count"]}）</div></div>'
                )
                win_str = f"{hs['win_rate_pct']:.1f}%" if hs["win_rate_pct"] is not None else "—"
                kpis.append(
                    f'<div class="env"><div class="v">{_esc(win_str)}</div>'
                    f'<div class="k">T+{h} 红盘率 · 触发入场 {hs["triggered_count"]} 只</div></div>'
                )
            parts.append(f'<div class="env-grid">{"".join(kpis)}</div>')

            h0 = prior.horizons[0]
            hs0 = prior.summary_by_horizon[h0]
            chart_status = _bar_chart(
                f"T+{h0} 观察状态分布",
                [
                    ("已观察", hs0["observed_count"], "gold"),
                    ("待到达", hs0["pending_count"], "slate"),
                    ("缺数/停牌", hs0["missing_count"], "amber"),
                ],
                f"T+{h0} 合计 {hs0['total_count']} 条记录，与下表 T+{h0} 明细严格一致。",
            )
            chart_dir = _bar_chart(
                f"T+{h0} 涨跌方向分布（红涨绿跌）",
                [
                    ("上涨", hs0["up_count"], "rise"),
                    ("下跌", hs0["down_count"], "fall"),
                    ("持平", hs0["flat_count"], "slate"),
                ],
                f"基于 {hs0['observed_count']} 条已观察记录统计；价格观察非账户成交收益。",
            )
            parts.append(f'<div class="chart-grid">{chart_status}{chart_dir}</div>')

            parts.append(
                _search_toolbar(
                    "review-table",
                    "筛选原名单复盘",
                    status_label="观察状态",
                    status_options=(("observed", "已观察"), ("pending", "待到达"), ("missing", "缺数/停牌")),
                )
            )
            obs_rows_html: list[str] = []
            for row in prior.rows:
                trig_txt = (
                    "已触发" if row.entry_triggered is True else ("未触发" if row.entry_triggered is False else "未判定")
                )
                search_blob = " ".join(
                    str(x)
                    for x in (
                        row.symbol,
                        row.name or "",
                        f"T+{row.horizon}",
                        row.target_date or "",
                        OBSERVATION_STATUS_LABELS.get(row.status, row.status),
                        trig_txt,
                        row.trigger_detail or "",
                        row.missing_reason or "",
                        _fmt_source(row.source),
                        row.source or "",
                    )
                )
                detail_txt = row.missing_reason or row.trigger_detail or "—"
                obs_rows_html.append(
                    f'<tr data-search="{_esc(search_blob)}" data-state="{_esc(row.status)}">'
                    f'<td class="stock"><b>{_esc(row.name or "—")}</b><small>{_esc(row.symbol)}</small></td>'
                    f'<td class="num">T+{row.horizon}</td>'
                    f'<td class="num">{_esc(row.target_date or "—")}</td>'
                    f'<td class="num">{_esc(_fmt_num(row.base_price))} → {_esc(_fmt_num(row.target_price))}</td>'
                    f'<td class="num">{_fmt_pct_span(row.return_pct)}</td>'
                    f'<td>{_obs_badge(row.status)}</td>'
                    f'<td>{_esc(trig_txt)}<div class="sub-note">{_esc(detail_txt)}</div></td>'
                    f'<td>{_esc(_fmt_source(row.source))}</td>'
                    f'</tr>'
                )
            parts.append(
                '<div class="table-wrap"><table id="review-table">'
                '<thead><tr><th>标的</th><th class="num">观察期</th><th class="num">目标日</th>'
                '<th class="num">基准价 → 观察价（元）</th><th class="num">复权观察涨跌</th>'
                '<th>状态</th><th>最高买入价触发 / 说明</th><th>来源</th></tr></thead>'
                f'<tbody>{"".join(obs_rows_html)}</tbody></table></div>'
            )
        elif prior.unreviewed_candidates:
            parts.append(
                '<p class="note">该前次原名单已冻结归档，但尚未运行 T+N 价格观察复盘；以下按原顺序保留冻结名单以供追溯：</p>'
            )
            unrev_rows = "".join(
                f'<tr><td class="stock"><b>{_esc(c.get("name") or "—")}</b><small>{_esc(c.get("symbol"))}</small></td>'
                f'<td>{_action_badge(str(c.get("action") or ""))}</td>'
                f'<td class="num">{_esc(_fmt_num(c.get("reference_price")))}</td>'
                f'<td class="num">{_esc(_fmt_num(c.get("max_entry_price")))}</td>'
                f'<td>{_esc(c.get("summary") or "—")}</td></tr>'
                for c in prior.unreviewed_candidates
            )
            parts.append(
                '<div class="table-wrap"><table><thead><tr><th>标的</th><th>原动作</th>'
                '<th class="num">参考价（元）</th><th class="num">最高可接受价（元）</th><th>原理由</th></tr></thead>'
                f'<tbody>{unrev_rows}</tbody></table></div>'
            )
        else:
            parts.append('<div class="empty">该前次归档原名单为空（0 只候选）。</div>')

    parts.append('<h3>1.2 前向模拟账户概况（独立扣费账本）</h3>')
    if account is None:
        parts.append(
            '<div class="empty">当前策略版本尚未初始化独立前向模拟账户。前向模拟账本与原名单价格观察严格分账核算。</div>'
        )
    else:
        redact_msg = "默认已剥离个人绝对本金、现金余额、持仓市值与股数，仅展示收益率与仓位比例。" if account.amounts_redacted else "当前为显式包含金额视图，仅限本人本地查看。"
        unsettled_badge = (
            ' <span class="badge b-watch">含当日未结算新成交（待盘后盯市）</span>'
            if account.has_unsettled_activity
            else ""
        )
        parts.append(
            f'<p class="notice-bar"><strong>账本声明</strong>：{_esc(account.disclaimer)}；{_esc(redact_msg)}{unsettled_badge}</p>'
        )
        ret_html = _fmt_pct_span(account.total_return_pct) if account.total_return_pct is not None else '<span class="muted">尚无净值快照</span>'
        pos_ratio = f"{account.position_ratio_pct:.1f}%" if account.position_ratio_pct is not None else "—"
        cash_ratio = f"{account.cash_ratio_pct:.1f}%" if account.cash_ratio_pct is not None else "—"
        ret_sub = (
            f"累计收益率（截至 {account.latest_nav_day} 收盘净值快照）"
            if account.latest_nav_day
            else "累计收益率（直接读取已保存净值快照，绝不重算）"
        )
        pos_sub = (
            f"当前模拟持仓标的数（截至 {account.last_trading_day}）"
            if account.has_unsettled_activity and account.last_trading_day
            else "当前模拟持仓标的数"
        )
        ratio_sub = (
            f"持仓占比 / 现金占比（截至 {account.latest_nav_day} 收盘净值，盘中未重算）"
            if account.has_unsettled_activity and account.latest_nav_day
            else "持仓占比 / 现金占比"
        )
        parts.append(
            '<div class="env-grid">'
            f'<div class="env gold"><div class="v">{ret_html}</div><div class="k">{_esc(ret_sub)}</div></div>'
            f'<div class="env"><div class="v">{account.positions_count}<small> 只</small></div><div class="k">{_esc(pos_sub)}</div></div>'
            f'<div class="env"><div class="v">{_esc(pos_ratio)} / {_esc(cash_ratio)}</div><div class="k">{_esc(ratio_sub)}</div></div>'
            f'<div class="env"><div class="v">{account.filled_count} / {account.rejected_count}</div><div class="k">累计成交 / 风控拒单（共 {account.events_count} 条流水）</div></div>'
            '</div>'
        )
        fees = account.fees
        if hide_technical_ids:
            display_acct = (
                f"{_esc(strategy_name)} · v{_esc(strategy_version)}"
                if strategy_name and strategy_version
                else (_esc(strategy_name or f"v{strategy_version or ''}"))
            )
        else:
            display_acct = f"<code>{_esc(account.account_id)}</code>"
        parts.append(
            '<dl class="facts">'
            f'<div><dt>账户标识</dt><dd>{display_acct}</dd></div>'
            f'<div><dt>最近交易日 / 净值日</dt><dd>{_esc(account.last_trading_day or "—")} / {_esc(account.latest_nav_day or "—")}</dd></div>'
            f'<div><dt>扣费口径</dt><dd>佣金万分之 {_esc(fees["commission_rate_bps"])}（最低 {_esc(fees["min_commission_yuan"])} 元）· '
            f'卖出印花税万分之 {_esc(fees["stamp_tax_sell_bps"])} · 双边滑点万分之 {_esc(fees["slippage_bps"])}</dd></div>'
            f'<div><dt>缺价按成本暂估标的</dt><dd>{_esc(", ".join(account.missing_price_symbols) if account.missing_price_symbols else "无")}</dd></div>'
            '</dl>'
        )

        if account.positions:
            pos_rows = []
            for p in account.positions:
                wt = f"{p.cost_weight_pct:.2f}%" if p.cost_weight_pct is not None else "—"
                extra_cols = ""
                if not account.amounts_redacted:
                    extra_cols = (
                        f'<td class="num">{_esc(p.total_shares)} / {_esc(p.sellable_shares)}</td>'
                        f'<td class="num">{_esc(_fmt_num(p.cost_basis_yuan))}</td>'
                    )
                pos_rows.append(
                    f'<tr><td><b>{_esc(p.symbol)}</b></td>'
                    f'<td class="num">{_esc(_fmt_num(p.avg_cost_yuan))}</td>'
                    f'<td class="num">{_esc(wt)}</td>'
                    f'<td><span class="badge b-pass">{_esc(p.t1_status)}</span></td>'
                    f'<td class="num">{_esc(p.first_buy_day)}</td>'
                    f'<td class="num">{_esc(p.last_buy_day)}</td>'
                    f'{extra_cols}</tr>'
                )
            extra_heads = "" if account.amounts_redacted else '<th class="num">总股数/可卖</th><th class="num">成本总额（元）</th>'
            parts.append(
                '<h4>当前模拟持仓</h4><div class="table-wrap"><table>'
                f'<thead><tr><th>代码</th><th class="num">每股均成本（元）</th><th class="num">成本占初始本金</th>'
                f'<th>T+1 状态</th><th class="num">首次买入日</th><th class="num">最近买入日</th>{extra_heads}</tr></thead>'
                f'<tbody>{"".join(pos_rows)}</tbody></table></div>'
            )
        else:
            parts.append('<p class="note">当前模拟账户空仓（0 只持仓）。</p>')

        if account.nav_history:
            nav_rows = "".join(
                f'<tr><td class="num">{_esc(pt.trading_day)}</td>'
                f'<td class="num">{_fmt_pct_span(pt.total_return_pct)}</td>'
                f'<td class="num">{pt.nav_index:.4f}</td>'
                f'<td class="num">{_esc(_fmt_num(pt.position_ratio_pct, 1, "%"))}</td>'
                f'<td class="num">{_esc(_fmt_num(pt.cash_ratio_pct, 1, "%"))}</td>'
                f'<td>{_esc(", ".join(pt.missing_price_symbols) if pt.missing_price_symbols else "完整估值")}</td></tr>'
                for pt in account.nav_history
            )
            parts.append(
                '<h4>净值曲线记录（按已保存快照）</h4><div class="table-wrap"><table>'
                '<thead><tr><th class="num">交易日</th><th class="num">累计收益率</th><th class="num">归一化净值</th>'
                '<th class="num">持仓占比</th><th class="num">现金占比</th><th>估值完整性</th></tr></thead>'
                f'<tbody>{nav_rows}</tbody></table></div>'
            )

        if account.recent_events:
            ev_rows = []
            for ev in account.recent_events:
                ev_type_cn = EVENT_TYPE_LABELS.get(ev.event_type, ev.event_type)
                side_cn = {"buy": "买入", "sell": "卖出"}.get(ev.side or "", "—")
                detail = ev.reject_reason or ev.note or "—"
                if ev.reject_code:
                    detail = f"[{ev.reject_code}] {detail}"
                ev_rows.append(
                    f'<tr><td class="num">#{ev.seq}</td>'
                    f'<td class="num">{_esc(ev.trading_day)}</td>'
                    f'<td>{_esc(ev_type_cn)}</td>'
                    f'<td>{_esc(ev.symbol or "—")}</td>'
                    f'<td>{_esc(side_cn)}</td>'
                    f'<td class="num">{_esc(_fmt_num(ev.raw_price))}</td>'
                    f'<td>{_esc(detail)}</td></tr>'
                )
            parts.append(
                '<details class="record"><summary>最近模拟流水（按序号倒序，最多 30 条 · 展开查看）</summary>'
                '<div class="record-body"><div class="table-wrap"><table>'
                '<thead><tr><th class="num">序号</th><th class="num">交易日</th><th>事件类型</th>'
                '<th>标的</th><th>方向</th><th class="num">原始价（元）</th><th>说明 / 拒单原因</th></tr></thead>'
                f'<tbody>{"".join(ev_rows)}</tbody></table></div></div></details>'
            )

    return "".join(parts)


def _render_sec2_market_and_context(bundle: ReportBundle) -> str:
    run = bundle.run
    plan = run.plan
    stage_cn = STAGE_LABELS.get(plan.stage, plan.stage)
    parts: list[str] = []

    if run.retrospective:
        parts.append(
            '<div class="danger"><div class="t">事后补查标记</div>'
            '<p>本次记录为事后补查运行，不能证明原定交易窗口时刻已完成筛选或已收到该时刻行情。</p></div>'
        )

    parts.append(
        '<dl class="facts">'
        f'<div><dt>业务交易日</dt><dd>{_esc(plan.as_of_date)}</dd></div>'
        f'<div><dt>执行阶段</dt><dd>{_esc(stage_cn)}</dd></div>'
        f'<div><dt>计划生成时间</dt><dd>{_esc(_fmt_dt(plan.generated_at))}</dd></div>'
        f'<div><dt>不可变归档时间</dt><dd>{_esc(_fmt_dt(run.archived_at))}</dd></div>'
        f'<div><dt>筛选标的池规模</dt><dd>{bundle.stats.universe_count} 只</dd></div>'
        f'<div><dt>AI 证据调用次数</dt><dd>{plan.ai_calls} 次{"（纯代码确定性策略）" if plan.ai_calls == 0 else ""}</dd></div>'
        '</dl>'
    )

    if bundle.source_draft_summary:
        sd = bundle.source_draft_summary
        if sd.get("missing"):
            parts.append(
                f'<p class="note">关联盘后初选批次 <code>{_esc(_short_batch_id(str(sd.get("run_id") or "")))}</code>：{_esc(sd.get("note"))}。</p>'
            )
        else:
            parts.append(
                f'<p class="note">本次交易前复核基于冻结初选批次 <code>{_esc(_short_batch_id(str(sd.get("run_id") or "")))}</code>'
                f'（初选日期 {_esc(sd.get("as_of_date"))}，初选标的池 {_esc(sd.get("universe_count"))} 只，入选 {_esc(sd.get("candidate_count"))} 只）。</p>'
            )
    elif plan.source_draft_date:
        parts.append(f'<p class="note">关联初选日期：{_esc(plan.source_draft_date)}。</p>')

    parts.append('<h3>2.1 市场环境快照</h3>')
    mc = bundle.market_context
    if mc:
        cards: list[str] = []
        if any(k in mc for k in ("advancing", "declining", "flat")):
            adv = mc.get("advancing", "—")
            dec = mc.get("declining", "—")
            flt = mc.get("flat", "—")
            cards.append(f'<div class="env"><div class="v">{_esc(adv)} / {_esc(dec)} / {_esc(flt)}</div><div class="k">上涨 / 下跌 / 平盘</div></div>')
        if mc.get("total_amount_cny") is not None:
            amt_yi = float(mc["total_amount_cny"]) / 1e8
            cards.append(f'<div class="env"><div class="v">{amt_yi:.1f}<small> 亿元</small></div><div class="k">市场成交额合计</div></div>')
        if mc.get("source"):
            cards.append(f'<div class="env"><div class="v">{_esc(_fmt_source(mc["source"]))}</div><div class="k">快照来源</div></div>')
        if mc.get("as_of"):
            cards.append(f'<div class="env"><div class="v" style="font-size:15px;">{_esc(mc["as_of"])}</div><div class="k">观测时间</div></div>')
        if cards:
            parts.append(f'<div class="env-grid">{"".join(cards)}</div>')
        indices = mc.get("indices") or []
        if isinstance(indices, list) and indices:
            idx_rows = "".join(
                f'<tr><td><b>{_esc(it.get("name") or it.get("symbol"))}</b></td>'
                f'<td class="num">{_esc(_fmt_num(it.get("last")))}</td>'
                f'<td class="num">{_fmt_pct_span(it.get("change_pct"))}</td></tr>'
                for it in indices
                if isinstance(it, dict)
            )
            parts.append(
                '<div class="table-wrap"><table><thead><tr><th>主要指数</th><th class="num">点位</th><th class="num">涨跌幅</th></tr></thead>'
                f'<tbody>{idx_rows}</tbody></table></div>'
            )
        elif not cards:
            parts.append(f'<pre>{_esc(json.dumps(mc, ensure_ascii=False, indent=2))}</pre>')
    else:
        parts.append(
            '<div class="empty">本次运行档案未附带独立大盘指数与涨跌家数快照；本报告严格只读归档事实，不事后补拉行情，仅展示归档内全市场覆盖与实际数据源口径。</div>'
        )

    parts.append('<h3>2.2 本次运行数据来源口径</h3>')
    if plan.data_sources:
        ds_rows = "".join(
            f'<tr><td><b>{_esc(DATASET_LABELS.get(ds, ds))}</b></td>'
            f'<td>{_esc(_fmt_source(src) if src else "无可用源")}</td></tr>'
            for ds, src in sorted(plan.data_sources.items())
        )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>数据类型</th><th>实际采用数据源</th></tr></thead>'
            f'<tbody>{ds_rows}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">本次归档未记录数据源映射。</div>')

    if plan.notes:
        note_items = "".join(f"<li>{_esc(n)}</li>" for n in plan.notes)
        parts.append(f'<h3>2.3 策略运行说明</h3><ul class="bullet-list">{note_items}</ul>')

    return "".join(parts)


def _render_sec3_candidates(bundle: ReportBundle) -> str:
    plan = bundle.run.plan
    parts: list[str] = [
        '<p class="lead">本清单仅面向人工手动交易计划参考，系统永不连接券商自动下单。所有价格均为不复权原始人民币价格，超过最高可接受价不追高。</p>'
    ]
    if not plan.candidates:
        if is_empty_confirm_without_blocking_gaps(plan):
            extra = (
                f"（另记录 {bundle.stats.gap_count} 条非阻断字段缺口，详见第 7 章）"
                if bundle.stats.gap_count > 0
                else ""
            )
            parts.append(
                f'<div class="empty">前日冻结初选名单为空（0 只），本期无可复核候选标的{extra}。</div>'
            )
        elif bundle.stats.gap_count > 0:
            parts.append(
                f'<div class="danger"><div class="t">无候选标的且存在 {bundle.stats.gap_count} 条数据缺口</div>'
                '<p>严禁将数据缺失包装为“今日无候选”，请先查阅第 7 章数据缺口核实数据源覆盖情况。</p></div>'
            )
        else:
            parts.append(
                f'<div class="empty">本期全标的池（{bundle.stats.universe_count} 只）筛选后无候选标的。</div>'
            )
        return "".join(parts)

    parts.append(
        _search_toolbar(
            "candidate-table",
            "筛选候选清单",
            status_label="行动结论",
            status_options=tuple((act, ACTION_LABELS[act]) for act in ACTION_TYPES),
        )
    )
    rows_html: list[str] = []
    for idx, cand in enumerate(plan.candidates, start=1):
        total_chk = len(cand.checks)
        pass_chk = sum(1 for c in cand.checks if c.status == "passed")
        chk_badge_cls = "b-pass" if total_chk and pass_chk == total_chk else ("b-no" if any(c.status == "missing" for c in cand.checks) else "b-watch")
        chk_str = f"{pass_chk} / {total_chk}" if total_chk else "0 / 0"
        search_blob = " ".join(
            str(x)
            for x in (
                cand.symbol,
                cand.name or "",
                ACTION_LABELS.get(cand.action, cand.action),
                cand.summary,
                cand.entry_condition or "",
                " ".join(cand.exit_rules),
                " ".join(c.name for c in cand.checks),
            )
        )
        rows_html.append(
            f'<tr data-search="{_esc(search_blob)}" data-state="{_esc(cand.action)}">'
            f'<td class="num">{idx}</td>'
            f'<td class="stock"><b>{_esc(cand.name or "—")}</b><small>{_esc(cand.symbol)}</small></td>'
            f'<td>{_action_badge(cand.action)}</td>'
            f'<td class="num">{_esc(_fmt_num(cand.score))}</td>'
            f'<td class="num">{_esc(_fmt_num(cand.reference_price))}</td>'
            f'<td class="num"><b>{_esc(_fmt_num(cand.max_entry_price))}</b></td>'
            f'<td class="num">{_esc(_fmt_num(cand.target_weight_pct, 1, "%"))}</td>'
            f'<td class="reason">{_esc(cand.entry_condition or "未设定")}</td>'
            f'<td><span class="badge {chk_badge_cls}">{_esc(chk_str)}</span></td>'
            f'<td class="reason">{_esc(cand.summary)}</td>'
            f'</tr>'
        )
    parts.append(
        '<div class="table-wrap"><table id="candidate-table">'
        '<thead><tr><th class="num">#</th><th>标的</th><th>行动结论</th><th class="num">得分</th>'
        '<th class="num">参考价（元）</th><th class="num">最高可接受价（元）</th><th class="num">参考仓位</th>'
        '<th>手动入场条件</th><th>条件通过</th><th>中文理由</th></tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )
    return "".join(parts)


def _render_sec4_check_evidences(bundle: ReportBundle) -> str:
    plan = bundle.run.plan
    cc = bundle.stats.check_counts
    parts: list[str] = [
        f'<p class="lead">完整保留全部候选标的的逐项判定与原始数值依据（共 {cc["total"]} 条：'
        f'通过 {cc["passed"]}、未通过 {cc["failed"]}、缺失 {cc["missing"]}），缺数绝不填零。</p>'
    ]
    if cc["total"] == 0:
        parts.append('<div class="empty">本期候选清单无逐项条件检查记录。</div>')
        return "".join(parts)

    parts.append(
        _search_toolbar(
            "checks-table",
            "筛选逐股证据",
            status_label="判定结果",
            status_options=(("passed", "通过"), ("failed", "未通过"), ("missing", "缺失")),
        )
    )
    rows_html: list[str] = []
    for cand in plan.candidates:
        for chk in cand.checks:
            unit_cn = UNIT_LABELS.get(chk.unit, chk.unit) if chk.unit else "—"
            actual_str = _fmt_check_actual(chk.actual, chk.unit)
            search_blob = " ".join(
                str(x)
                for x in (
                    cand.symbol,
                    cand.name or "",
                    chk.name,
                    CHECK_STATUS_LABELS.get(chk.status, chk.status),
                    actual_str,
                    chk.threshold,
                    _fmt_source(chk.source),
                    chk.source or "",
                    chk.reason,
                )
            )
            rows_html.append(
                f'<tr data-search="{_esc(search_blob)}" data-state="{_esc(chk.status)}">'
                f'<td class="stock"><b>{_esc(cand.name or "—")}</b><small>{_esc(cand.symbol)}</small></td>'
                f'<td><b>{_esc(chk.name)}</b></td>'
                f'<td>{_check_badge(chk.status)}</td>'
                f'<td class="num">{_esc(actual_str)}</td>'
                f'<td class="num">{_esc(chk.threshold)}</td>'
                f'<td>{_esc(unit_cn)}</td>'
                f'<td>{_esc(_fmt_source(chk.source))}</td>'
                f'<td class="small">{_esc(_fmt_dt(chk.as_of))}</td>'
                f'<td class="reason">{_esc(chk.reason)}</td>'
                f'</tr>'
            )
    parts.append(
        '<div class="table-wrap"><table id="checks-table">'
        '<thead><tr><th>标的</th><th>检查项</th><th>结果</th><th class="num">实际值</th>'
        '<th class="num">门槛</th><th>单位</th><th>来源</th><th>可用时间</th><th>中文说明</th></tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )
    return "".join(parts)


def _render_sec5_funnel_and_rejections(bundle: ReportBundle) -> str:
    plan = bundle.run.plan
    stats = bundle.stats
    ac = stats.action_counts

    tiers = (
        '<div class="tiers">'
        f'<div class="tier t1"><div class="th">可考虑 · {ac.get("consider", 0)} 只</div>'
        '<p>满足当前阶段全部核心门槛，结合第 3 章最高可接受价与仓位上限手动决策。</p></div>'
        f'<div class="tier t2"><div class="th">观察等待 · {ac.get("watch", 0)} 只 ｜ 放弃 · {ac.get("skip", 0)} 只</div>'
        '<p>复核触发不追高、涨停拦截或等待形态进一步确认，暂不直接入场。</p></div>'
        f'<div class="tier t3"><div class="th">证据不足 · {ac.get("insufficient_evidence", 0)} 只</div>'
        '<p>存在缺失报价、缺失涨停价或关键因子缺数，按“绝不填零”口径挂起，不贸然交易。</p></div>'
        '</div>'
    )

    reconcile_cls = "b-pass" if stats.universe_reconciled else "b-fail"
    reconcile_txt = (
        "严格一致"
        if stats.universe_reconciled
        else f"差额 {stats.unaccounted_count} 只（策略未全部归桶）"
    )
    funnel_html = (
        '<div class="funnel">'
        f'<div class="fstep"><div class="n">{stats.universe_count}</div><div class="d"><b>输入标的池总数</b>本阶段进入策略评估的标的规模</div></div>'
        f'<div class="fstep hot"><div class="n">{stats.candidate_count}</div><div class="d"><b>输出候选名单总数</b>可考虑 {ac.get("consider", 0)} / 观察 {ac.get("watch", 0)} / 放弃 {ac.get("skip", 0)} / 证据不足 {ac.get("insufficient_evidence", 0)}</div></div>'
        f'<div class="fstep"><div class="n">{stats.rejected_total}</div><div class="d"><b>淘汰原因汇总总数</b>按淘汰分类聚合（对账：候选 {stats.candidate_count} + 淘汰 {stats.rejected_total} = {stats.accounted_universe} / 标的池 {stats.universe_count} <span class="badge {reconcile_cls}">{_esc(reconcile_txt)}</span>）</div></div>'
        '</div>'
    )

    rej_parts: list[str] = ['<h3>5.1 淘汰原因聚合明细</h3>']
    if plan.rejected_summary:
        bar_rows = [(r.reason, r.count, "slate" if "证据不足" not in r.reason else "amber") for r in plan.rejected_summary]
        rej_parts.append(
            _bar_chart(
                "淘汰原因数量分布",
                bar_rows,
                f"淘汰汇总合计 {stats.rejected_total} 只，严格来自归档 rejected_summary。",
            )
        )
        tbl_rows = []
        for r in plan.rejected_summary:
            share = (r.count / stats.universe_count * 100.0) if stats.universe_count > 0 else None
            samples = "、".join(r.sample_symbols) if r.sample_symbols else "—"
            tbl_rows.append(
                f'<tr><td><b>{_esc(r.reason)}</b></td>'
                f'<td class="num">{r.count}</td>'
                f'<td class="num">{_esc(_fmt_num(share, 2, "%"))}</td>'
                f'<td class="small">{_esc(samples)}</td></tr>'
            )
        rej_parts.append(
            '<div class="table-wrap"><table><thead><tr><th>淘汰原因</th><th class="num">数量（只）</th>'
            '<th class="num">占标的池比例</th><th>示例标的（最多 5 只）</th></tr></thead>'
            f'<tbody>{"".join(tbl_rows)}</tbody></table></div>'
        )
    else:
        empty_note = (
            "交易前复核阶段全部冻结初选标的均保留在第 3 章候选中并标明各自行动结论（含放弃与证据不足），故无单独淘汰聚合。"
            if plan.stage == "confirm"
            else "本次归档未记录淘汰聚合条目。"
        )
        rej_parts.append(f'<div class="empty">{_esc(empty_note)}</div>')

    return (
        '<p class="lead">所有统计数字由单一事实源从同一份冻结归档严格计算，汇总计数与明细条目完全一致。</p>'
        + tiers
        + funnel_html
        + "".join(rej_parts)
    )


def _render_sec6_exit_and_params(bundle: ReportBundle) -> str:
    plan = bundle.run.plan
    parts: list[str] = []

    parts.append('<h3>6.1 候选退出与风控规则</h3>')
    unique_rules: list[str] = []
    seen_rules: set[str] = set()
    for cand in plan.candidates:
        for rule in cand.exit_rules:
            if rule not in seen_rules:
                seen_rules.add(rule)
                unique_rules.append(rule)
    if unique_rules:
        items = "".join(f"<li>{_esc(r)}</li>" for r in unique_rules)
        parts.append(f'<div class="cond"><div class="t">手动交易退出纪律</div><ol>{items}</ol></div>')
    else:
        parts.append('<div class="empty">本期候选未附带显式退出规则条目。</div>')

    parts.append('<h3>6.2 现有持仓退出检查提醒</h3>')
    if bundle.exit_advices:
        ex_rows = "".join(
            f'<tr><td class="stock"><b>{_esc(a.name or "—")}</b><small>{_esc(a.symbol)}</small></td>'
            f'<td>{_exit_badge(a.action)}</td>'
            f'<td class="num">{_esc(_fmt_num(a.current_price))}</td>'
            f'<td class="num">{_fmt_pct_span(a.return_pct)}</td>'
            f'<td class="reason">{_esc(a.reason)}</td>'
            f'<td>{_esc(_fmt_source(a.source))}</td></tr>'
            for a in bundle.exit_advices
        )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>标的</th><th>建议动作</th>'
            '<th class="num">参考现价（元）</th><th class="num">持仓收益率</th><th>依据与 T+1 限制说明</th><th>来源</th></tr></thead>'
            f'<tbody>{ex_rows}</tbody></table></div>'
        )
    else:
        parts.append(
            '<div class="empty">本次归档未附带实时持仓退出检查结果；模拟账户当前持仓状态请见第 1.2 节。</div>'
        )

    parts.append('<h3>6.3 冻结策略版本与参数快照</h3>')
    parts.append(
        '<dl class="facts">'
        f'<div><dt>策略名称</dt><dd>{_esc(plan.strategy_name)}</dd></div>'
        f'<div><dt>策略版本</dt><dd>第 {_esc(plan.strategy_version)} 版</dd></div>'
        f'<div><dt>规则校验状态</dt><dd>{"已冻结校验（指纹与原始代号收于末尾附录）" if plan.strategy_sha256 else "未记录指纹"}</dd></div>'
        '</dl>'
    )
    if plan.params:
        param_items = [_fmt_param_row(k, v, plan.param_labels) for k, v in sorted(plan.params.items())]
        p_rows = "".join(
            f'<tr><td><b>{_esc(lbl)}</b></td><td class="num">{_esc(val_str)}</td></tr>'
            for lbl, val_str in param_items
        )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>参数说明</th><th class="num">本次使用阈值</th></tr></thead>'
            f'<tbody>{p_rows}</tbody></table></div>'
        )
    else:
        parts.append('<div class="empty">该策略无额外可调参数。</div>')

    parts.append(
        '<p class="note">风险边界：本研报仅用于个人策略跟踪与人工手动交易计划参考，不构成任何投资建议，系统永不接入券商实盘自动下单。</p>'
    )
    return "".join(parts)


def _render_sec7_gaps_and_privacy(bundle: ReportBundle) -> str:
    plan = bundle.run.plan
    stats = bundle.stats
    parts: list[str] = [
        '<div class="env-grid">'
        f'<div class="env"><div class="v">{stats.gap_count}</div><div class="k">归档数据缺口条目</div></div>'
        f'<div class="env"><div class="v">{stats.action_counts.get("insufficient_evidence", 0)}</div><div class="k">证据不足候选数</div></div>'
        f'<div class="env"><div class="v">{stats.check_counts["missing"]}</div><div class="k">缺失条件检查项</div></div>'
        '</div>'
    ]
    if plan.gaps:
        g_rows = "".join(
            f'<tr><td><b>{_esc(GAP_CODES.get(g.code, g.code))}</b></td>'
            f'<td>{_esc(_fmt_source(g.source))}</td>'
            f'<td>{_esc(_fmt_field(g.field))}</td>'
            f'<td>{_esc(g.symbol or "全范围")}</td>'
            f'<td class="reason">{_esc(g.message)}</td></tr>'
            for g in plan.gaps
        )
        parts.append(
            '<div class="table-wrap"><table><thead><tr><th>缺口类型</th><th>数据源</th><th>涉及字段</th><th>标的</th><th>详细说明</th></tr></thead>'
            f'<tbody>{g_rows}</tbody></table></div>'
        )
    else:
        parts.append(
            '<div class="empty">本次运行未记录数据缺口条目（不代表证明上游数据源绝对完整）。</div>'
        )

    privacy_desc = (
        "本文件导出前已执行自动脱敏与泄漏自检：剥离全部本机绝对路径、工作区路径、API 凭据密钥以及个人模拟账户绝对资金额/股数，可离线保存并在必要时直接分享。"
        if bundle.amounts_redacted
        else "本文件已剥离全部本机绝对路径与 API 凭据密钥，但因显式启用了金额展示开关而包含模拟账户金额，仅供本人本地查阅。"
    )
    parts.append(f'<p class="note"><strong>脱敏与隐私边界</strong>：{_esc(privacy_desc)}</p>')
    return "".join(parts)


def _render_appendix(bundle: ReportBundle) -> str:
    sections: list[str] = []
    for title, key in (
        ("主运行归档与计划（PlanResult，已脱敏）", "run"),
        ("单一事实源统计汇总（ReportStats）", "stats"),
        ("原名单价格观察复盘原始记录（PriorReview）", "prior_review"),
        ("前向模拟账本原始摘要（已脱敏）", "account"),
        ("关联初选 / 市场上下文 / 退出建议", "__extra__"),
    ):
        if key == "__extra__":
            payload = {
                "source_draft": bundle.raw_appendix.get("source_draft"),
                "market_context": bundle.raw_appendix.get("market_context"),
                "exit_advices": bundle.raw_appendix.get("exit_advices"),
            }
        else:
            payload = bundle.raw_appendix.get(key)
        pretty = json.dumps(payload, ensure_ascii=False, indent=2)
        sections.append(
            f'<details class="record"><summary>{_esc(title)}</summary>'
            f'<div class="record-body"><pre>{_esc(pretty)}</pre></div></details>'
        )

    return (
        f'<details class="archive" id="sec-appendix">'
        f'<summary>完整原始证据与追溯附录（默认折叠 · 已脱敏 · 候选 {bundle.stats.candidate_count} 只 / '
        f'检查项 {bundle.stats.check_counts["total"]} 条 / 缺口 {bundle.stats.gap_count} 条 · 点击展开）</summary>'
        f'<div class="archive-body">{"".join(sections)}</div>'
        f'</details>'
    )


_CSS = """
:root{color-scheme:light;--ink:#0f172a;--ink2:#334155;--ink3:#64748b;--line:#e2e8f0;--bg:#f5f7fa;--card:#ffffff;--up:#e11d48;--down:#16a34a;--gold:#b45309;--goldbg:#fffbeb;--blue:#2563eb;--amber:#d97706}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);line-height:1.72;font-size:14.5px;padding:0 0 56px}
.wrap{max-width:1100px;margin:0 auto;padding:24px 18px 0}
header.hero{background:linear-gradient(135deg,#0f172a 0%,#7f1d1d 100%);color:#fff;border-radius:16px;padding:28px 30px;box-shadow:0 10px 28px rgba(15,23,42,.18);margin-bottom:18px}
header.hero .brand{font-size:12.5px;letter-spacing:1.8px;color:#fca5a5;font-weight:700;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header.hero h1{margin:8px 0 6px;font-size:25px;font-weight:800;letter-spacing:.3px;color:#fff;line-height:1.35}
header.hero .meta{font-size:13px;color:#cbd5e1;margin-top:8px;line-height:1.85}
header.hero .meta b{color:#fff;font-weight:600}
header.hero code{background:rgba(255,255,255,.12);color:#fef3c7;border:1px solid rgba(255,255,255,.18)}
.hero-verdict{margin-top:16px;background:rgba(255,255,255,.09);border:1px solid rgba(252,211,77,.42);border-radius:12px;padding:14px 18px;font-size:14px;line-height:1.75;color:#f1f5f9}
.hero-verdict .v-title{color:#fcd34d;font-weight:800;font-size:15px;margin-bottom:6px}
.hero-verdict ul{margin:6px 0 0 18px}
.hero-verdict li{margin-bottom:3px;font-size:13.5px;color:#e2e8f0}
.pill-warn{display:inline-block;background:#f59e0b;color:#111827;font-size:11.5px;font-weight:800;padding:1px 8px;border-radius:999px;letter-spacing:0}
.pill-safe{display:inline-block;background:rgba(255,255,255,.16);color:#fef3c7;font-size:11.5px;font-weight:600;padding:1px 8px;border-radius:999px;letter-spacing:0}
.jump-links{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 18px}
.jump-links a{border:1px solid var(--line);background:#fff;color:var(--ink2);border-radius:7px;padding:6px 12px;font-size:12.5px;text-decoration:none;font-weight:600}
.jump-links a:hover{border-color:#94a3b8;color:var(--ink)}
section{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:24px 26px;margin-bottom:18px}
section h2{font-size:18.5px;font-weight:800;margin-bottom:10px;display:flex;align-items:center;gap:10px;color:var(--ink)}
section h2 .num{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:6px;background:var(--ink);color:#fff;font-size:13px;font-weight:700;flex:0 0 auto}
section h3{font-size:15px;font-weight:700;margin:20px 0 10px;color:var(--ink)}
h4{font-size:13.5px;font-weight:700;margin:14px 0 8px;color:var(--ink2)}
.lead{color:var(--ink3);font-size:13.5px;margin-bottom:14px}
p{margin-bottom:10px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;background:#f1f5f9;color:var(--ink);padding:1px 6px;border-radius:4px;border:1px solid var(--line)}
.up{color:var(--up);font-weight:700}
.down{color:var(--down);font-weight:700}
.muted{color:var(--ink3)}
.small{font-size:12.5px}
.sub-note{font-size:12px;color:var(--ink3);margin-top:2px;line-height:1.5}
.notice-bar{border:1px solid #f5d08a;background:linear-gradient(180deg,#fffdf7,#fffbeb);border-radius:8px;padding:10px 14px;font-size:13px;color:var(--ink2);margin:10px 0 14px}
.note,.empty{font-size:13px;color:var(--ink3);background:#f8fafc;border:1px dashed #cbd5e1;border-radius:8px;padding:10px 14px;margin:10px 0}
.cond{background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:14px 16px;margin:10px 0}
.cond .t{font-weight:700;color:#1e40af;font-size:14px;margin-bottom:6px}
.cond ol{margin-left:18px}
.cond li{font-size:13.5px;color:#1e3a8a;margin-bottom:4px}
.danger{border:1px solid #fecaca;background:#fef2f2;border-radius:8px;padding:12px 16px;margin:10px 0 14px}
.danger .t{font-weight:700;color:#b91c1c;font-size:14px;margin-bottom:4px}
.danger p{color:#7f1d1d;font-size:13.5px;margin:0}
.bullet-list{margin:8px 0 12px 20px;font-size:13.5px;color:var(--ink2)}
.bullet-list li{margin-bottom:5px}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px 20px;margin:12px 0 14px;padding:12px 14px;background:#f8fafc;border:1px solid var(--line);border-radius:8px}
.facts dt{color:var(--ink3);font-size:12px}
.facts dd{margin-top:2px;font-weight:600;color:var(--ink);overflow-wrap:anywhere}
.env-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;margin:14px 0}
.env{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.env.gold{background:var(--goldbg);border-color:#fcd34d}
.env .v{font-size:21px;font-weight:800;letter-spacing:-.2px;color:var(--ink)}
.env .v small{font-size:12px;font-weight:500;color:var(--ink3)}
.env .k{font-size:12px;color:var(--ink3);margin-top:3px;line-height:1.45}
.table-wrap{overflow-x:auto;margin:12px 0 8px}
table{width:100%;border-collapse:collapse;font-size:13.2px}
th{background:#f1f5f9;color:var(--ink2);font-weight:700;text-align:left;padding:9px 10px;border-bottom:2px solid var(--line);white-space:nowrap;font-size:12.3px}
td{padding:9px 10px;border-bottom:1px solid #eef2f7;vertical-align:top}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:#fafbfd}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.stock{white-space:nowrap}
.stock small{display:block;font-size:11.8px;color:var(--ink3);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.reason{min-width:190px;max-width:360px;font-size:12.8px}
.badge{display:inline-block;font-size:11.5px;padding:1px 7px;border-radius:4px;font-weight:700;white-space:nowrap;background:#f1f5f9;color:#475569}
.b-pass{background:#dbeafe;color:#1e40af}
.b-fail{background:#fef3c7;color:#92400e}
.b-no{background:#fee2e2;color:#b91c1c}
.b-gold{background:#fef9c3;color:#854d0e}
.b-watch{background:#f1f5f9;color:#475569}
.tiers{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:14px 0}
.tier{border-radius:9px;padding:14px 16px;border:1px solid var(--line)}
.tier .th{font-size:14.5px;font-weight:800;margin-bottom:5px}
.tier p{font-size:13px;color:var(--ink2);margin:0}
.t1{background:#fffbeb;border-color:#fcd34d}.t1 .th{color:#92400e}
.t2{background:#f8fafc;border-color:#cbd5e1}.t2 .th{color:#334155}
.t3{background:#fef2f2;border-color:#fecaca}.t3 .th{color:#b91c1c}
.funnel{display:flex;flex-direction:column;gap:8px;margin:14px 0}
.fstep{display:flex;align-items:center;gap:14px;background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:11px 16px}
.fstep.hot{background:var(--goldbg);border-color:#fcd34d}
.fstep .n{font-size:22px;font-weight:800;color:var(--ink);min-width:64px;text-align:right;font-variant-numeric:tabular-nums}
.fstep.hot .n{color:var(--gold)}
.fstep .d{font-size:13px;color:var(--ink2)}
.fstep .d b{display:block;font-size:13.5px;color:var(--ink)}
.chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:14px 0}
.distribution{border:1px solid var(--line);border-radius:9px;padding:14px 16px;background:#fff;margin:12px 0}
.distribution figcaption{font-weight:700;font-size:14px;margin-bottom:12px;color:var(--ink)}
.chart-bars{display:grid;gap:10px}
.chart-row{display:grid;grid-template-columns:minmax(100px,170px) minmax(0,1fr) 48px;gap:10px;align-items:center;font-size:12.8px}
.chart-lbl{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chart-row>b{text-align:right;font-variant-numeric:tabular-nums}
.chart-track{height:15px;border-radius:4px;background:#f1f5f9;overflow:hidden}
.chart-track i{display:block;height:100%;border-radius:4px}
.chart-track .gold{background:#b45309}
.chart-track .slate{background:#64748b}
.chart-track .amber{background:#d97706}
.chart-track .rise{background:#e11d48}
.chart-track .fall{background:#16a34a}
.chart-caption{font-size:12px;color:var(--ink3);margin:10px 0 0}
.toolbar{display:none;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0;font-size:12.5px}
.js .toolbar{display:flex}
.filter-lbl{color:var(--ink2);font-weight:600}
.toolbar input{font:inherit;padding:7px 10px;border:1px solid #cbd5e1;border-radius:6px;min-width:230px;max-width:100%;background:#fff;color:var(--ink)}
.toolbar select{font:inherit;padding:7px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:var(--ink)}
.btn-reset{font:inherit;padding:6px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;color:var(--ink2);cursor:pointer}
.btn-reset:hover{background:#e2e8f0}
.count-pill{color:var(--ink3);margin-left:auto}
[hidden]{display:none!important}
.record,.archive{border:1px solid var(--line);border-radius:9px;margin:12px 0;background:#fff}
.archive{margin-top:20px}
summary{cursor:pointer;padding:12px 16px;font-size:13.5px;font-weight:700;color:var(--ink);overflow-wrap:anywhere}
.record-body,.archive-body{padding:0 16px 16px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#f8fafc;padding:12px;border-radius:6px;border:1px solid var(--line);margin-top:6px;max-height:480px;overflow:auto}
footer{text-align:center;font-size:12.2px;color:var(--ink3);padding:22px 14px 0;border-top:1px solid var(--line);margin-top:14px;line-height:1.8}
@media(max-width:640px){.chart-grid{grid-template-columns:1fr}.wrap{padding:14px 10px 0}header.hero{padding:20px 18px}header.hero h1{font-size:21px}section{padding:18px 14px}.toolbar input{min-width:0;width:100%}.count-pill{margin-left:0}}
@media print{body{background:#fff;padding:0}.wrap{max-width:none;padding:0}header.hero{box-shadow:none;print-color-adjust:exact;-webkit-print-color-adjust:exact}.toolbar,.jump-links{display:none!important}.table-wrap{overflow:visible}thead{display:table-header-group}tr{break-inside:avoid}pre{max-height:none;overflow:visible}[hidden]{display:revert!important}}
""".strip()

_SCRIPT = """
(() => {
  document.documentElement.classList.add('js');
  for (const input of document.querySelectorAll('[data-filter]')) {
    const targetId = input.dataset.filter;
    const root = document.getElementById(targetId);
    if (!root) continue;
    const entries = Array.from(root.querySelectorAll('[data-search]'), (el) => ({
      el,
      text: (el.dataset.search || '').toLocaleLowerCase(),
      state: el.dataset.state || '',
    }));
    const statusSel = document.querySelector('[data-status-filter="' + targetId + '"]');
    const resetBtn = document.querySelector('[data-reset-filter="' + targetId + '"]');
    const counter = document.querySelector('[data-count="' + targetId + '"]');
    const apply = () => {
      const q = input.value.trim().toLocaleLowerCase();
      const st = statusSel ? statusSel.value : '';
      let shown = 0;
      for (const item of entries) {
        const matchText = q === '' || item.text.includes(q);
        const matchState = st === '' || item.state === st;
        const visible = matchText && matchState;
        item.el.hidden = !visible;
        if (visible) shown += 1;
      }
      if (counter) {
        counter.textContent = '显示 ' + shown + ' / ' + entries.length + ' 条';
      }
    };
    input.addEventListener('input', apply);
    if (statusSel) statusSel.addEventListener('change', apply);
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        input.value = '';
        if (statusSel) statusSel.value = '';
        apply();
      });
    }
    apply();
  }
})();
""".strip()


def render_report_html(
    bundle: ReportBundle,
    *,
    site_nav_root: str | None = None,
    home_href: str | None = None,
    backtest_href: str | None = None,
    dashboard_href: str | None = None,
    account_report_href: str | None = None,
    hide_technical_ids: bool = False,
) -> str:
    """将单一事实源 ReportBundle 渲染为离线单文件 HTML 研报（零外部依赖）。"""
    run = bundle.run
    plan = run.plan
    stage_cn = STAGE_LABELS.get(plan.stage, plan.stage)
    title = f"{plan.strategy_name} · {stage_cn}研报（{plan.as_of_date}）"
    retro_pill = '<span class="pill-warn">事后补查</span>' if run.retrospective else ""
    privacy_pill = (
        '<span class="pill-safe">已自动脱敏 · 无本机路径/密钥/个人资金额</span>'
        if bundle.amounts_redacted
        else '<span class="pill-warn">本地含金额视图</span>'
    )
    verdict_items = "".join(f"<li>{_esc(b)}</li>" for b in bundle.verdict_bullets)

    site_nav_html = ""
    extra_css = ""
    if any(x is not None for x in (site_nav_root, home_href, backtest_href, dashboard_href)):
        extra_css = "\n" + SITE_NAV_CSS
        crumbs: list[tuple[str, str | None]] = [
            ("模拟盘中心", dashboard_href),
            (f"{plan.strategy_name} v{plan.strategy_version}", account_report_href),
            (f"{plan.as_of_date} {stage_cn}", None),
        ]
        sub_links: list[tuple[str, str]] = []
        if account_report_href:
            sub_links.append(("← 返回所属策略累计模拟报告", account_report_href))
        if dashboard_href:
            sub_links.append(("← 返回模拟盘总览", dashboard_href))
        site_nav_html = (
            render_site_nav(
                site_nav_root or "",
                active="paper",
                breadcrumbs=crumbs,
                extra_links=sub_links,
                home_href=home_href,
                backtest_href=backtest_href,
                paper_href=dashboard_href,
            )
            + "\n"
        )

    chapters = (
        (
            "sec-1",
            "1",
            "原名单复盘与前向模拟账本",
            _render_sec1_review_and_account(
                bundle.prior_review,
                bundle.account,
                strategy_name=plan.strategy_name,
                strategy_version=plan.strategy_version,
                hide_technical_ids=hide_technical_ids,
            ),
        ),
        ("sec-2", "2", "市场环境与数据口径", _render_sec2_market_and_context(bundle)),
        ("sec-3", "3", "候选名单与手动行动清单", _render_sec3_candidates(bundle)),
        ("sec-4", "4", "逐股条件核验与证据明细", _render_sec4_check_evidences(bundle)),
        ("sec-5", "5", "筛选结果、行动分组与淘汰统计", _render_sec5_funnel_and_rejections(bundle)),
        ("sec-6", "6", "退出规则、持仓提醒与策略参数", _render_sec6_exit_and_params(bundle)),
        ("sec-7", "7", "数据缺口与脱敏边界说明", _render_sec7_gaps_and_privacy(bundle)),
    )

    jump_links = "".join(
        f'<a href="#{cid}">{num}. {_esc(ctitle)}</a>' for cid, num, ctitle, _ in chapters
    ) + '<a href="#sec-appendix">原始证据附录</a>'

    sections_html = "".join(
        f'<section id="{cid}"><h2><span class="num">{num}</span>{_esc(ctitle)}</h2>{body}</section>'
        for cid, num, ctitle, body in chapters
    )
    appendix_html = _render_appendix(bundle)

    ai_text = "0 次（纯代码规则）" if plan.ai_calls == 0 else f"{plan.ai_calls} 次"
    batch_id = _short_batch_id(run.run_id)
    return (
        "<!doctype html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        f'<meta name="{META_RUN_ID_NAME}" content="{_esc(run.run_id)}">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>\n{_CSS}{extra_css}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="wrap">\n'
        f"{site_nav_html}"
        '<header class="hero">\n'
        f'  <div class="brand">离线脱敏研报 {retro_pill} {privacy_pill}</div>\n'
        f'  <h1>{_esc(plan.strategy_name)} · {_esc(stage_cn)}研报</h1>\n'
        f'  <div class="meta">'
        f'交易日：<b>{_esc(plan.as_of_date)}</b>　|　'
        f'阶段：<b>{_esc(stage_cn)}</b>　|　'
        f'策略版本：<b>第 {_esc(plan.strategy_version)} 版</b>　|　'
        f'批次：<code title="完整归档编号：{_esc(run.run_id)}">{_esc(batch_id)}</code><br>'
        f'计划生成：<b>{_esc(_fmt_dt(plan.generated_at))}</b>　|　'
        f'报告导出：<b>{_esc(_fmt_dt(bundle.generated_at))}</b>　|　'
        f'AI 调用：<b>{_esc(ai_text)}</b>'
        f"</div>\n"
        '  <div class="hero-verdict">\n'
        f'    <div class="v-title">一句话结论：{_esc(bundle.verdict_headline)}</div>\n'
        f"    <ul>{verdict_items}</ul>\n"
        "  </div>\n"
        "</header>\n"
        f'<nav class="jump-links" aria-label="章节导航">{jump_links}</nav>\n'
        f"{sections_html}\n"
        f"{appendix_html}\n"
        "<footer>"
        "本研报为纯单文件离线 HTML，严格只读不可变归档与账本快照生成，不联网拉取行情、不重算账户收益、永不自动下单。完整技术归档号与原始数据收于上方「完整原始证据与追溯附录」。<br>"
        f"批次 <code>{_esc(batch_id)}</code> · 导出时间 {_esc(_fmt_dt(bundle.generated_at))}"
        "</footer>\n"
        "</main>\n"
        f"<script>\n{_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def _resolve_confirm_window_for_report(
    settings: Settings,
    strategy_id: str,
    *,
    confirm_window: str | None = None,
    strategy_meta: Mapping[str, Any] | None = None,
) -> str | None:
    if confirm_window is not None and str(confirm_window).strip():
        return str(confirm_window).strip()
    meta_entry = strategy_meta
    if meta_entry is None:
        from report.backtest_report import get_strategy_meta_from_provider

        all_meta = get_strategy_meta_from_provider(settings)
        if isinstance(all_meta, Mapping):
            raw_m = all_meta.get(strategy_id)
            if isinstance(raw_m, Mapping):
                meta_entry = raw_m
    if isinstance(meta_entry, Mapping):
        sched = meta_entry.get("schedule")
        if isinstance(sched, Mapping):
            raw_win = sched.get("confirm")
            if isinstance(raw_win, str) and raw_win.strip():
                return raw_win.strip()
        raw_direct = meta_entry.get("confirm_window")
        if isinstance(raw_direct, str) and raw_direct.strip():
            return raw_direct.strip()
    return None


def _allocate_output_path(
    settings: Settings,
    run_id: str,
    *,
    output_path: str | Path | None,
    overwrite: bool,
    bundle: ReportBundle | None = None,
    confirm_window: str | None = None,
) -> Path:
    if output_path is not None:
        dest = Path(output_path)
        if dest.exists() and not overwrite:
            raise ReportError(f"目标报告文件已存在，拒绝覆盖: {dest.name}")
        return dest

    cfg = settings.report_display_config()
    reports_dir = settings.path("reports").expanduser().resolve()
    if cfg.daily_layout == "by_date" and bundle is not None:
        safe_day = sanitize_filename_component(bundle.run.as_of_date, fallback="undated")
        target_dir = reports_dir / Path(*cfg.daily_subdir.split("/")) / safe_day
    else:
        target_dir = reports_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    if cfg.filename_style == "readable" and bundle is not None:
        plan = bundle.run.plan
        stage_cn = resolve_daily_stage_label(plan.stage, confirm_window=confirm_window)
        strat_cn = sanitize_filename_component(plan.strategy_name or plan.strategy_id, fallback=plan.strategy_id)
        stem = f"{stage_cn}_{strat_cn}"
        if overwrite:
            idx = load_report_index(reports_dir)
            existing_rel = idx["runs"].get(run_id)
            if existing_rel:
                existing_path = (reports_dir / existing_rel).resolve()
                if existing_path.parent == target_dir.resolve() and existing_path.is_file():
                    return existing_path
            base = target_dir / f"{stem}.html"
            if not base.exists():
                return base
            meta_rid = extract_html_meta(base, META_RUN_ID_NAME)
            if meta_rid is None or meta_rid == run_id:
                return base
            ver = 2
            while True:
                cand = target_dir / f"{stem}_第{ver}版.html"
                if not cand.exists():
                    return cand
                cand_rid = extract_html_meta(cand, META_RUN_ID_NAME)
                if cand_rid is None or cand_rid == run_id:
                    return cand
                ver += 1

        base = target_dir / f"{stem}.html"
        if not base.exists():
            return base
        ver = 2
        while True:
            cand = target_dir / f"{stem}_第{ver}版.html"
            if not cand.exists():
                return cand
            ver += 1

    base = target_dir / f"{run_id}.html"
    if overwrite or not base.exists():
        return base
    rev = 2
    while True:
        candidate = target_dir / f"{run_id}_r{rev}.html"
        if not candidate.exists():
            return candidate
        rev += 1


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time_mod.time_ns()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def export_report(
    settings: Settings,
    run_id: str,
    *,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    prior_run_id: str | None = None,
    include_account: bool = True,
    include_account_amounts: bool = False,
    market_context: dict[str, Any] | None = None,
    exit_advices: Iterable[ExitAdvice] | None = None,
    confirm_window: str | None = None,
    strategy_meta: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> ExportedReport:
    """生成并导出经过一致性校验与防泄漏自检的离线单文件 HTML 研报及对话摘要。"""
    bundle = build_report_bundle(
        settings,
        run_id,
        prior_run_id=prior_run_id,
        include_account=include_account,
        include_account_amounts=include_account_amounts,
        market_context=market_context,
        exit_advices=exit_advices,
        now=now,
    )
    inconsistencies = verify_bundle_consistency(bundle)
    if inconsistencies:
        raise ReportError("报告统计一致性校验失败: " + "；".join(inconsistencies))

    cfg = settings.report_display_config()
    plan = bundle.run.plan
    eff_confirm_window = (
        _resolve_confirm_window_for_report(
            settings,
            plan.strategy_id,
            confirm_window=confirm_window,
            strategy_meta=strategy_meta,
        )
        if plan.stage == "confirm"
        else None
    )

    dest = _allocate_output_path(
        settings,
        bundle.run.run_id,
        output_path=output_path,
        overwrite=overwrite,
        bundle=bundle,
        confirm_window=eff_confirm_window,
    )
    resolved_dest = dest.expanduser().resolve()
    reports_dir = settings.path("reports").expanduser().resolve()
    in_reports_tree = resolved_dest.parent == reports_dir or reports_dir in resolved_dest.parents

    home_href: str | None = None
    backtest_href: str | None = None
    dashboard_href: str | None = None
    account_report_href: str | None = None
    if in_reports_tree:
        nav_hrefs = site_nav_hrefs(settings, resolved_dest.parent)
        home_href = nav_hrefs["home_href"]
        backtest_href = nav_hrefs["backtest_href"]
        dashboard_href = nav_hrefs["paper_href"]
        if account_exists(settings, plan.strategy_id, plan.strategy_version):
            acc_id = account_id_for(plan.strategy_id, plan.strategy_version)
            acc_target = resolve_account_report_path(settings, acc_id)
            if acc_target is None:
                all_meta_names: dict[str, str] = {plan.strategy_id: plan.strategy_name}
                if strategy_meta is not None and strategy_meta.get("name"):
                    all_meta_names[plan.strategy_id] = str(strategy_meta["name"])
                else:
                    from report.backtest_report import get_strategy_meta_from_provider

                    prov_meta = get_strategy_meta_from_provider(settings)
                    if isinstance(prov_meta, Mapping):
                        for mk, mv in prov_meta.items():
                            if isinstance(mv, Mapping) and mv.get("name"):
                                all_meta_names[str(mk)] = str(mv["name"])
                acc_target = resolve_account_report_target_path(
                    settings,
                    plan.strategy_id,
                    plan.strategy_version,
                    strategy_name=all_meta_names.get(plan.strategy_id, plan.strategy_name),
                    all_accounts=list_accounts(settings),
                    strategy_names_map=all_meta_names,
                )
            account_report_href = rel_href(resolved_dest.parent, acc_target)

    resolved_root = settings.root.expanduser().resolve()
    rel_from_root = (
        rel_href(resolved_root, resolved_dest)
        if resolved_root in resolved_dest.parents
        else None
    )
    chat_report_ref = (
        rel_from_root
        if (rel_from_root and (cfg.hide_technical_ids or resolved_dest.parent != reports_dir))
        else resolved_dest.name
    )

    html_text = render_report_html(
        bundle,
        home_href=home_href,
        backtest_href=backtest_href,
        dashboard_href=dashboard_href,
        account_report_href=account_report_href,
        hide_technical_ids=cfg.hide_technical_ids,
    )
    chat_summary = render_chat_summary(
        bundle,
        report_filename=chat_report_ref,
        hide_technical_ids=cfg.hide_technical_ids,
    )

    ctx = build_sanitize_context(settings, include_account_amounts=include_account_amounts)
    html_leaks = find_leaks(html_text, ctx)
    summary_leaks = find_leaks(chat_summary, ctx)
    all_leaks = [*(f"HTML: {m}" for m in html_leaks), *(f"摘要: {m}" for m in summary_leaks)]
    if all_leaks:
        raise ReportError("报告脱敏自检未通过，已中止导出: " + "；".join(all_leaks))

    _atomic_write_text(dest, html_text)
    if in_reports_tree:
        record_run_report(reports_dir, bundle.run.run_id, resolved_dest)
    return ExportedReport(
        run_id=bundle.run.run_id,
        html_path=dest,
        html_filename=dest.name,
        chat_summary=chat_summary,
        bundle=bundle,
        leaks=(),
        rel_path=rel_from_root,
    )
