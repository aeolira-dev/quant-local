"""数据集定义、标准字段单位与渠道通用标准化辅助函数。"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import math
import re
from typing import Any, Iterable

from core.models import GAP_CODES, Gap
from data.http import SourceError

BOARD_TYPES = ("concept", "industry", "region", "feature")
TAXONOMIES = ("ths", "dc")
LIMIT_POOL_TYPES = ("all", "limit_up", "limit_down", "limit_break")
AUCTION_STAGES = ("final", "live")
TOP10_SCOPES = ("float", "all")
NORTHBOUND_TURNOVER_CUTOVER = "2024-08-19"
NORTHBOUND_DISCLOSURE_ERAS = ("net_buy", "turnover")
DRAGON_TIGER_SIDES = ("buy", "sell")

_BOARD_CODE_RE = re.compile(r"^[A-Z0-9]{4,12}\.(TI|DC|SH|SZ|BJ|CSI)$")
_CLOCK_COLON_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_ISO_DATE_CACHE: dict[str, date] = {}
_NORM_BOARD_CACHE: dict[str, str] = {}

UNITS: dict[str, str] = {
    "open": "CNY/share",
    "high": "CNY/share",
    "low": "CNY/share",
    "close": "CNY/share",
    "last": "CNY/share",
    "prev_close": "CNY/share",
    "limit_up": "CNY/share",
    "limit_down": "CNY/share",
    "bid1": "CNY/share",
    "ask1": "CNY/share",
    "auction_price": "CNY/share",
    "deal_price": "CNY/share",
    "volume": "shares",
    "bid1_volume": "shares",
    "ask1_volume": "shares",
    "auction_volume": "shares",
    "auction_unmatched": "shares",
    "total_share": "shares",
    "float_share": "shares",
    "top10_hold_shares": "shares",
    "top10_hold_change_shares": "shares",
    "net_trade_shares": "shares",
    "unrest_pledge": "shares",
    "rest_pledge": "shares",
    "upcoming_float_shares": "shares",
    "short_volume": "shares",
    "short_sell_volume": "shares",
    "short_repay_volume": "shares",
    "amount": "CNY",
    "auction_amount": "CNY",
    "seal_amount": "CNY",
    "max_seal_amount": "CNY",
    "total_mv": "CNY",
    "float_mv": "CNY",
    "net_inflow": "CNY",
    "elg_net_inflow": "CNY",
    "lg_net_inflow": "CNY",
    "md_net_inflow": "CNY",
    "sm_net_inflow": "CNY",
    "deducted_profit_ttm": "CNY",
    "net_profit_attr_p_ttm": "CNY",
    "revenue_ttm": "CNY",
    "ocf_ttm": "CNY",
    "equity_attr_p": "CNY",
    "prev_deducted_profit_ttm": "CNY",
    "billboard_buy_amount": "CNY",
    "billboard_sell_amount": "CNY",
    "billboard_net_amount": "CNY",
    "billboard_amount": "CNY",
    "inst_buy_amount": "CNY",
    "inst_sell_amount": "CNY",
    "inst_net_amount": "CNY",
    "financing_balance": "CNY",
    "financing_buy": "CNY",
    "financing_repay": "CNY",
    "financing_net_buy": "CNY",
    "short_balance": "CNY",
    "margin_total_balance": "CNY",
    "sh_net_buy": "CNY",
    "sz_net_buy": "CNY",
    "total_net_buy": "CNY",
    "sh_buy_amount": "CNY",
    "sh_sell_amount": "CNY",
    "sz_buy_amount": "CNY",
    "sz_sell_amount": "CNY",
    "sh_turnover": "CNY",
    "sz_turnover": "CNY",
    "total_turnover": "CNY",
    "pct_change": "%",
    "turnover_rate": "%",
    "seal_rate_pct": "%",
    "two_board_promo_pct": "%",
    "three_board_promo_pct": "%",
    "four_board_promo_pct": "%",
    "five_plus_promo_pct": "%",
    "auction_pct": "%",
    "auction_turnover_pct": "%",
    "auction_yesterday_ratio_pct": "%",
    "net_inflow_rate": "%",
    "elg_net_inflow_rate": "%",
    "lg_net_inflow_rate": "%",
    "md_net_inflow_rate": "%",
    "sm_net_inflow_rate": "%",
    "roe_ttm": "%",
    "prev_roe_ttm": "%",
    "revenue_yoy": "%",
    "prev_revenue_yoy": "%",
    # 历史向后兼容衍生字段（数据层禁止再新增带截尾阈值的衍生因子列）
    "pead_profit_accel": "%",
    "pead_rev_accel": "%",
    "debt_to_assets": "%",
    "holder_num_change_pct": "%",
    "top10_float_ratio": "%",
    "top10_hold_ratio": "%",
    "prev_top10_float_ratio": "%",
    "top10_float_ratio_change": "%",
    "net_trade_ratio_pct": "%",
    "pledge_ratio": "%",
    "upcoming_float_ratio_pct": "%",
    "billboard_net_ratio_pct": "%",
    "billboard_amount_ratio_pct": "%",
    "financing_mv_ratio_pct": "%",
    "premium_pct": "%",
    "volume_ratio": "ratio",
    "auction_volume_ratio": "ratio",
    "pe_ttm": "ratio",
    "pb": "ratio",
    "adj_factor": "ratio",
    "earnings_cash_content_ttm": "ratio",
    "prev_earnings_cash_content_ttm": "ratio",
    "member_count": "count",
    "open_times": "count",
    "limit_times": "count",
    "limit_up_count": "count",
    "limit_break_count": "count",
    "touched_limit_up_count": "count",
    "one_board_count": "count",
    "two_board_count": "count",
    "three_board_count": "count",
    "four_board_count": "count",
    "five_plus_board_count": "count",
    "max_board_height": "count",
    "rank": "count",
    "holder_num": "count",
    "prev_holder_num": "count",
    "holder_record_count": "count",
    "window_days": "count",
    "increase_count": "count",
    "decrease_count": "count",
    "event_count": "count",
    "pledge_count": "count",
    "unlock_event_count": "count",
    "seat_count": "count",
    "inst_seat_count": "count",
    "is_st": "bool",
    "is_new": "bool",
    "symbol": "text",
    "name": "text",
    "industry": "text",
    "industry_code": "text",
    "industry_name": "text",
    "board_code": "text",
    "board_name": "text",
    "board_type": "text",
    "taxonomy": "text",
    "pool_type": "text",
    "first_limit_time": "text",
    "last_limit_time": "text",
    "limit_stat_text": "text",
    "limit_reason": "text",
    "auction_phase": "text",
    "data_status": "text",
    "trade_date": "text",
    "list_date": "text",
    "in_date": "text",
    "out_date": "text",
    "report_period": "text",
    "prev_report_period": "text",
    "ann_date": "text",
    "restatement_ann_date": "text",
    "end_date": "text",
    "prev_end_date": "text",
    "effective_date": "text",
    "latest_ann_date": "text",
    "next_float_date": "text",
    "scope": "text",
    "observed_at": "text",
    "source_time_label": "text",
    "reason": "text",
    "disclosure_era": "text",
    "buyer_seat": "text",
    "seller_seat": "text",
    "seats": "records",
}

DATASETS: dict[str, dict[str, Any]] = {
    "trade_calendar": {
        "label": "交易日历",
        "fields": ("trade_date",),
        "shapes": ("range",),
    },
    "market_snapshot": {
        "label": "全市场快照",
        "fields": (
            "symbol",
            "name",
            "last",
            "prev_close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
            "pct_change",
            "turnover_rate",
            "total_mv",
            "float_mv",
        ),
        "shapes": ("all",),
    },
    "realtime_quote": {
        "label": "实时个股报价",
        "fields": (
            "symbol",
            "name",
            "last",
            "prev_close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
            "pct_change",
            "turnover_rate",
            "total_mv",
            "float_mv",
            "limit_up",
            "limit_down",
            "bid1",
            "bid1_volume",
            "ask1",
            "ask1_volume",
            "observed_at",
        ),
        "shapes": ("by_symbols",),
    },
    "daily_bars": {
        "label": "日线行情",
        "fields": (
            "symbol",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "prev_close",
            "volume",
            "amount",
            "pct_change",
            "adj_factor",
        ),
        "shapes": ("by_date", "by_symbol", "by_symbols"),
    },
    "daily_metrics": {
        "label": "日线指标",
        "fields": (
            "symbol",
            "trade_date",
            "turnover_rate",
            "volume_ratio",
            "pe_ttm",
            "pb",
            "total_mv",
            "float_mv",
            "total_share",
            "float_share",
        ),
        "shapes": ("by_date",),
    },
    "stock_list": {
        "label": "股票基础列表",
        "fields": ("symbol", "name", "industry", "list_date"),
        "shapes": ("all",),
    },
    "concept_list": {
        "label": "板块目录",
        "fields": ("board_code", "board_name", "board_type", "taxonomy", "member_count", "list_date"),
        "shapes": ("all", "dc_by_date"),
    },
    "concept_members": {
        "label": "板块成分映射",
        "fields": ("board_code", "board_name", "board_type", "taxonomy", "symbol", "name", "trade_date"),
        "shapes": ("by_concept", "by_symbols", "dc_by_concept", "dc_by_symbols"),
    },
    "board_index_snapshot": {
        "label": "板块指数快照",
        "fields": (
            "board_code",
            "last",
            "prev_close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
            "pct_change",
        ),
        "shapes": ("by_symbols",),
        "unit_overrides": {
            "last": "points",
            "prev_close": "points",
            "open": "points",
            "high": "points",
            "low": "points",
        },
    },
    "board_index_bars": {
        "label": "板块指数日线",
        "fields": (
            "board_code",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "prev_close",
            "volume",
            "amount",
            "pct_change",
            "turnover_rate",
            "total_mv",
            "float_mv",
        ),
        "shapes": ("by_symbol", "by_symbols", "by_date", "dc_by_symbol", "dc_by_symbols", "dc_by_date"),
        "unit_overrides": {
            "open": "points",
            "high": "points",
            "low": "points",
            "close": "points",
            "prev_close": "points",
        },
    },
    "limit_pool": {
        "label": "涨跌停与炸板池",
        "fields": (
            "symbol",
            "name",
            "trade_date",
            "pool_type",
            "close",
            "pct_change",
            "amount",
            "turnover_rate",
            "seal_amount",
            "max_seal_amount",
            "first_limit_time",
            "last_limit_time",
            "open_times",
            "limit_times",
            "limit_stat_text",
            "limit_reason",
            "is_st",
            "is_new",
            "industry",
            "total_mv",
            "float_mv",
        ),
        "shapes": ("by_date",),
    },
    "limit_stats": {
        "label": "涨停统计",
        "fields": (
            "trade_date",
            "seal_rate_pct",
            "limit_up_count",
            "limit_break_count",
            "touched_limit_up_count",
            "one_board_count",
            "two_board_count",
            "three_board_count",
            "four_board_count",
            "five_plus_board_count",
            "two_board_promo_pct",
            "three_board_promo_pct",
            "four_board_promo_pct",
            "five_plus_promo_pct",
            "max_board_height",
        ),
        "shapes": ("by_date",),
    },
    "price_limits": {
        "label": "每日涨跌停价",
        "fields": ("symbol", "trade_date", "prev_close", "limit_up", "limit_down"),
        "shapes": ("by_date", "by_symbol"),
    },
    "auction_snapshot": {
        "label": "集合竞价快照",
        "fields": (
            "symbol",
            "name",
            "auction_price",
            "auction_pct",
            "auction_volume",
            "auction_amount",
            "auction_unmatched",
            "auction_turnover_pct",
            "auction_yesterday_ratio_pct",
            "auction_volume_ratio",
            "prev_close",
            "open",
            "last",
            "float_mv",
            "auction_phase",
            "data_status",
        ),
        "shapes": ("by_symbols",),
    },
    "stock_moneyflow": {
        "label": "个股资金流",
        "fields": (
            "symbol",
            "name",
            "trade_date",
            "close",
            "pct_change",
            "net_inflow",
            "net_inflow_rate",
            "elg_net_inflow",
            "elg_net_inflow_rate",
            "lg_net_inflow",
            "lg_net_inflow_rate",
            "md_net_inflow",
            "md_net_inflow_rate",
            "sm_net_inflow",
            "sm_net_inflow_rate",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "board_moneyflow": {
        "label": "板块资金流",
        "fields": (
            "board_code",
            "board_name",
            "board_type",
            "taxonomy",
            "trade_date",
            "close",
            "pct_change",
            "net_inflow",
            "net_inflow_rate",
            "elg_net_inflow",
            "elg_net_inflow_rate",
            "lg_net_inflow",
            "lg_net_inflow_rate",
            "md_net_inflow",
            "md_net_inflow_rate",
            "sm_net_inflow",
            "sm_net_inflow_rate",
            "rank",
        ),
        "shapes": ("by_date", "by_symbol"),
        "unit_overrides": {
            "close": "points",
        },
    },
    "financial_ttm": {
        "label": "财报 PIT TTM 指标",
        # 数据层只负责提供无偏原始本期与 prev_* 跨期基础字段，禁止再硬编码新的因子级截尾公式或策略口径；
        # pead_profit_accel / pead_rev_accel 仅作历史向后兼容衍生字段保留。
        "fields": (
            "symbol",
            "trade_date",
            "report_period",
            "prev_report_period",
            "ann_date",
            "restatement_ann_date",
            "deducted_profit_ttm",
            "prev_deducted_profit_ttm",
            "net_profit_attr_p_ttm",
            "revenue_ttm",
            "ocf_ttm",
            "equity_attr_p",
            "roe_ttm",
            "prev_roe_ttm",
            "revenue_yoy",
            "prev_revenue_yoy",
            "debt_to_assets",
            "earnings_cash_content_ttm",
            "prev_earnings_cash_content_ttm",
            # 历史向后兼容衍生字段（新 PEAD/景气进攻因子一律放到因子层基于上述原始字段编写）
            "pead_profit_accel",
            "pead_rev_accel",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "shareholder_count": {
        "label": "股东户数（PIT）",
        "fields": (
            "symbol",
            "trade_date",
            "end_date",
            "ann_date",
            "holder_num",
            "prev_end_date",
            "prev_holder_num",
            "holder_num_change_pct",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "top10_holders": {
        "label": "前十大股东（PIT）",
        "fields": (
            "symbol",
            "trade_date",
            "scope",
            "end_date",
            "ann_date",
            "top10_float_ratio",
            "top10_hold_ratio",
            "prev_end_date",
            "prev_top10_float_ratio",
            "top10_float_ratio_change",
            "top10_hold_shares",
            "top10_hold_change_shares",
            "holder_record_count",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "holder_trade": {
        "label": "重要股东增减持（PIT）",
        "fields": (
            "symbol",
            "trade_date",
            "window_days",
            "ann_date",
            "latest_ann_date",
            "net_trade_shares",
            "net_trade_ratio_pct",
            "increase_count",
            "decrease_count",
            "event_count",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "equity_pledge": {
        "label": "股权质押周报（PIT）",
        "fields": (
            "symbol",
            "trade_date",
            "end_date",
            "effective_date",
            "pledge_count",
            "unrest_pledge",
            "rest_pledge",
            "total_share",
            "pledge_ratio",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "share_float": {
        "label": "限售股解禁计划（PIT）",
        "fields": (
            "symbol",
            "trade_date",
            "window_days",
            "ann_date",
            "latest_ann_date",
            "next_float_date",
            "upcoming_float_shares",
            "upcoming_float_ratio_pct",
            "unlock_event_count",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "sw_industry": {
        "label": "申万一级行业分类",
        "fields": (
            "symbol",
            "trade_date",
            "industry_code",
            "industry_name",
            "in_date",
            "out_date",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "dragon_tiger": {
        "label": "龙虎榜与营业部席位",
        "fields": (
            "symbol",
            "name",
            "trade_date",
            "reason",
            "close",
            "pct_change",
            "turnover_rate",
            "amount",
            "billboard_buy_amount",
            "billboard_sell_amount",
            "billboard_net_amount",
            "billboard_amount",
            "billboard_net_ratio_pct",
            "billboard_amount_ratio_pct",
            "float_mv",
            "seat_count",
            "inst_seat_count",
            "inst_buy_amount",
            "inst_sell_amount",
            "inst_net_amount",
            "seats",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "margin_trading": {
        "label": "融资融券明细",
        "fields": (
            "symbol",
            "name",
            "trade_date",
            "financing_balance",
            "financing_buy",
            "financing_repay",
            "financing_net_buy",
            "short_balance",
            "short_volume",
            "short_sell_volume",
            "short_repay_volume",
            "margin_total_balance",
            "financing_mv_ratio_pct",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
    "northbound_flow": {
        "label": "北向资金",
        "fields": (
            "trade_date",
            "disclosure_era",
            "sh_net_buy",
            "sz_net_buy",
            "total_net_buy",
            "sh_buy_amount",
            "sh_sell_amount",
            "sz_buy_amount",
            "sz_sell_amount",
            "sh_turnover",
            "sz_turnover",
            "total_turnover",
        ),
        "shapes": ("range", "by_date"),
    },
    "southbound_flow": {
        "label": "港股通南向资金",
        "fields": (
            "trade_date",
            "sh_net_buy",
            "sz_net_buy",
            "total_net_buy",
            "sh_buy_amount",
            "sh_sell_amount",
            "sz_buy_amount",
            "sz_sell_amount",
            "sh_turnover",
            "sz_turnover",
            "total_turnover",
        ),
        "shapes": ("range", "by_date"),
        "unit_overrides": {
            "sh_net_buy": "HKD",
            "sz_net_buy": "HKD",
            "total_net_buy": "HKD",
            "sh_buy_amount": "HKD",
            "sh_sell_amount": "HKD",
            "sz_buy_amount": "HKD",
            "sz_sell_amount": "HKD",
            "sh_turnover": "HKD",
            "sz_turnover": "HKD",
            "total_turnover": "HKD",
        },
    },
    "block_trades": {
        "label": "大宗交易",
        "fields": (
            "symbol",
            "name",
            "trade_date",
            "deal_price",
            "close",
            "premium_pct",
            "volume",
            "amount",
            "buyer_seat",
            "seller_seat",
        ),
        "shapes": ("by_date", "by_symbol"),
    },
}


def units_for(fields: Iterable[str], *, dataset: str | None = None) -> dict[str, str]:
    """提取指定标准字段集合的单位映射；若指定数据集则套用该数据集的单位覆写。"""
    overrides: dict[str, str] = (
        DATASETS[dataset].get("unit_overrides", {})
        if dataset and dataset in DATASETS
        else {}
    )
    return {
        name: overrides.get(name, UNITS[name])
        for name in fields
        if name in overrides or name in UNITS
    }


def missing_field_gaps(
    dataset: str,
    provided_fields: Iterable[str],
    source: str,
    custom_messages: dict[str, str] | None = None,
) -> list[Gap]:
    """按数据集声明为未提供的标准字段逐字段生成 FIELD_NOT_PROVIDED 缺口。"""
    provided = set(provided_fields)
    messages = custom_messages or {}
    gaps: list[Gap] = []
    for name in DATASETS[dataset]["fields"]:
        if name not in provided:
            gaps.append(
                Gap(
                    code="FIELD_NOT_PROVIDED",
                    message=messages.get(name, f"{GAP_CODES['FIELD_NOT_PROVIDED']}: {name}"),
                    source=source,
                    field=name,
                )
            )
    return gaps


def parse_number(value: Any, *, multiplier: int | float | str = 1) -> float | None:
    """将上游数值（含数值字符串）转为 float 并精确乘以换算倍数；空值返回 None。"""
    if value is None:
        return None
    if isinstance(value, bool):
        raise SourceError("SOURCE_RESPONSE", f"预期数值类型，收到布尔值: {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        raw_str = text
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise SourceError("SOURCE_RESPONSE", f"收到非有限浮点数: {value!r}")
        raw_str = str(value)
    else:
        raise SourceError("SOURCE_RESPONSE", f"预期数值类型，收到: {type(value).__name__}")

    try:
        dec = Decimal(raw_str) * Decimal(str(multiplier))
        result = float(dec)
    except (InvalidOperation, ValueError) as exc:
        raise SourceError("SOURCE_RESPONSE", f"数值解析失败: {value!r}") from exc

    if not math.isfinite(result):
        raise SourceError("SOURCE_RESPONSE", f"换算后数值非有限: {value!r}")
    return result


def parse_price(value: Any) -> float | None:
    """解析价格字段；空值或 <=0（如停牌/未成交占位）转为 None，禁止填 0。"""
    num = parse_number(value)
    if num is None or num <= 0:
        return None
    return num


def parse_iso_date(value: Any, name: str = "date") -> date:
    """校验并返回 YYYY-MM-DD 格式日期。"""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        cached = _ISO_DATE_CACHE.get(value)
        if cached is not None:
            return cached
        text = value.strip()
        try:
            parsed = date.fromisoformat(text)
            if parsed.isoformat() == text:
                if len(_ISO_DATE_CACHE) < 16384:
                    _ISO_DATE_CACHE[value] = parsed
                return parsed
        except ValueError:
            pass
    raise ValueError(f"{name} 必须是 YYYY-MM-DD 格式的日期，收到: {value!r}")


def parse_compact_date(value: Any, *, optional: bool = False) -> str | None:
    """将上游 YYYYMMDD 日期转为标准 YYYY-MM-DD。"""
    if optional and (value is None or (isinstance(value, str) and not value.strip())):
        return None
    if isinstance(value, str):
        text = value.strip()
        if len(text) == 8 and text.isdigit():
            try:
                return datetime.strptime(text, "%Y%m%d").date().isoformat()
            except ValueError:
                pass
    raise SourceError("SOURCE_RESPONSE", f"无法解析上游日期: {value!r}")


def normalize_board_code(raw: Any) -> str:
    """将同花顺/东财板块或交易所指数代码标准化为大写完整形式（如 886042.TI、BK1184.DC、000001.SH）。"""
    if not isinstance(raw, str):
        raise ValueError(f"板块或指数代码必须为字符串: {raw!r}")
    cached = _NORM_BOARD_CACHE.get(raw)
    if cached is not None:
        return cached
    text = raw.strip().upper()
    if not text or not _BOARD_CODE_RE.match(text):
        raise ValueError(f"无法识别的板块或指数代码: {raw!r}")
    if len(_NORM_BOARD_CACHE) < 8192:
        _NORM_BOARD_CACHE[raw] = text
    return text


def parse_int(value: Any) -> int | None:
    """解析整数字段；空值返回 None，布尔或非整数值抛 SourceError。"""
    if value is None:
        return None
    if isinstance(value, bool):
        raise SourceError("SOURCE_RESPONSE", f"预期整数类型，收到布尔值: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        raise SourceError("SOURCE_RESPONSE", f"预期整数类型，收到非整浮点: {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            dec = Decimal(text)
        except InvalidOperation as exc:
            raise SourceError("SOURCE_RESPONSE", f"整数解析失败: {value!r}") from exc
        if dec == dec.to_integral_value():
            return int(dec)
        raise SourceError("SOURCE_RESPONSE", f"预期整数类型，收到非整字符串: {value!r}")
    raise SourceError("SOURCE_RESPONSE", f"预期整数类型，收到: {type(value).__name__}")


def parse_clock_time(value: Any) -> str | None:
    """将 HH:MM / HH:MM:SS / HMMSS / HHMMSS 时刻标准化为 HH:MM 或 HH:MM:SS；空值返回 None。"""
    if value is None:
        return None
    if isinstance(value, bool):
        raise SourceError("SOURCE_RESPONSE", f"预期时刻字符串，收到布尔值: {value!r}")
    text = str(value).strip()
    if not text:
        return None
    if m := _CLOCK_COLON_RE.match(text):
        hh, mm, ss = int(m.group(1)), int(m.group(2)), m.group(3)
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            if ss is None:
                return f"{hh:02d}:{mm:02d}"
            sec = int(ss)
            if 0 <= sec <= 59:
                return f"{hh:02d}:{mm:02d}:{sec:02d}"
        raise SourceError("SOURCE_RESPONSE", f"时刻取值越界: {value!r}")
    if text.isdigit() and len(text) in (5, 6):
        padded = text.zfill(6)
        hh, mm, sec = int(padded[:2]), int(padded[2:4]), int(padded[4:6])
        if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= sec <= 59:
            return f"{hh:02d}:{mm:02d}:{sec:02d}"
        raise SourceError("SOURCE_RESPONSE", f"时刻取值越界: {value!r}")
    raise SourceError("SOURCE_RESPONSE", f"无法解析上游时刻: {value!r}")


def clean_text(value: Any) -> str | None:
    """清理文本字段；None 或去空白后为空串统一返回 None。"""
    if value is None:
        return None
    if isinstance(value, bool):
        raise SourceError("SOURCE_RESPONSE", f"预期文本类型，收到布尔值: {value!r}")
    text = str(value).strip()
    return text or None


def parse_trade_date(value: Any, *, optional: bool = False) -> str | None:
    """将 YYYY-MM-DD / YYYY-MM-DD HH:MM:SS / YYYYMMDD / date 标准化为 YYYY-MM-DD。"""
    if value is None:
        if optional:
            return None
        raise SourceError("SOURCE_RESPONSE", f"无法解析上游交易日期: {value!r}")
    if isinstance(value, bool):
        raise SourceError("SOURCE_RESPONSE", f"预期交易日期，收到布尔值: {value!r}")
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            if optional:
                return None
            raise SourceError("SOURCE_RESPONSE", f"无法解析上游交易日期: {value!r}")
        if len(text) == 8 and text.isdigit():
            return parse_compact_date(text)
        date_part = text[:10] if len(text) >= 10 and (len(text) == 10 or text[10] in (" ", "T")) else text
        try:
            return parse_iso_date(date_part, "trade_date").isoformat()
        except ValueError:
            pass
    raise SourceError("SOURCE_RESPONSE", f"无法解析上游交易日期: {value!r}")


def northbound_disclosure_era(trade_date: str | date) -> str:
    """按 2024-08-19 沪深港通披露口径分界返回 'net_buy' 或 'turnover'。"""
    iso = parse_trade_date(trade_date)
    assert iso is not None
    return "turnover" if iso >= NORTHBOUND_TURNOVER_CUTOVER else "net_buy"
