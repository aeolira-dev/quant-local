"""单策略历史回测因果归因与自动体检引擎（纯标准库，零外链、零绝对金额）。

设计约束：
- 严格遵循 `report/` 单向依赖红线：仅导入 Python 标准库与 `report.sanitize`，
  严禁导入 `research`/`backtest`/`data`/`factors`/`strategies`/`entry`/`polars`/`pandas`/`sqlite3`/`urllib`；
- 所有输出严格脱敏，仅返回百分比、占比、次数、胜率、交易日数、代码与中文名称，
  严禁在返回数据结构中包含任何 `*_cents` 字段或绝对人民币金额。
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date
import math
from typing import Any, Mapping, Sequence

from report.sanitize import SanitizeContext, sanitize_text

TRADING_DAYS_PER_YEAR = 252

CLASSIC_ASHARE_WINDOWS: tuple[dict[str, str], ...] = (
    {
        "name": "2015 杠杆股灾",
        "start": "2015-06-12",
        "end": "2015-09-15",
        "anchor": "peak_close",
        "tag": "极端熊市",
    },
    {
        "name": "2017 蓝筹白马抱团",
        "start": "2017-01-03",
        "end": "2017-12-29",
        "anchor": "prior_close",
        "tag": "大盘价值牛",
    },
    {
        "name": "2018 去杠杆单边熊",
        "start": "2018-01-29",
        "end": "2018-12-28",
        "anchor": "peak_close",
        "tag": "单边熊市",
    },
    {
        "name": "2020 核心资产结构牛",
        "start": "2020-01-02",
        "end": "2020-12-31",
        "anchor": "prior_close",
        "tag": "结构牛市",
    },
    {
        "name": "2022 宏观加息熊",
        "start": "2022-01-04",
        "end": "2022-10-31",
        "anchor": "prior_close",
        "tag": "宏观熊市",
    },
    {
        "name": "2024.01 微盘流动性踩踏",
        "start": "2024-01-02",
        "end": "2024-02-07",
        "anchor": "prior_close",
        "tag": "流动性踩踏",
    },
    {
        "name": "2025 科技成长主升浪",
        "start": "2025-01-02",
        "end": "2025-12-31",
        "anchor": "prior_close",
        "tag": "成长主升浪",
    },
)

_BENCHMARK_DEFAULT_NAMES: dict[str, str] = {
    "H00852.CSI": "中证1000全收益",
    "H00300.CSI": "沪深300全收益",
    "000852.SH": "中证1000",
    "000300.SH": "沪深300",
    "000688.SH": "科创50",
}

_TIMING_PARAM_HINTS: tuple[str, ...] = (
    "enable_regime_switch",
    "regime_switch",
    "timing",
    "ma_fast",
    "ma_slow",
    "ma_window",
    "floor_position",
    "min_position",
    "hysteresis",
    "macro_exit",
)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _calendar_days_between(d1: str, d2: str) -> int:
    try:
        return (date.fromisoformat(d2) - date.fromisoformat(d1)).days
    except ValueError:
        return 0


def extract_normalized_nav(
    nav_series: Sequence[Mapping[str, Any]],
    initial_cash_cents: float | None = None,
) -> list[tuple[str, float]]:
    """从原始 nav_series 提取完整逐日归一化净值（优先 equity_cents，退化 1 + total_return_pct/100）。"""
    if not nav_series:
        return []
    ordered = sorted(
        (p for p in nav_series if isinstance(p, Mapping) and p.get("trading_day")),
        key=lambda p: str(p["trading_day"]),
    )
    if not ordered:
        return []

    explicit_init = _opt_float(initial_cash_cents)
    if explicit_init is not None and explicit_init <= 0.0:
        explicit_init = None

    all_have_equity = all(_opt_float(p.get("equity_cents")) is not None for p in ordered)
    if all_have_equity:
        anchor = explicit_init
        if anchor is None:
            eq0 = _opt_float(ordered[0].get("equity_cents"))
            tot0 = _opt_float(ordered[0].get("total_return_pct"))
            if eq0 is not None and eq0 > 0.0:
                if tot0 is not None and (1.0 + tot0 / 100.0) > 1e-9:
                    anchor = eq0 / (1.0 + tot0 / 100.0)
                else:
                    anchor = eq0
        if anchor is not None and anchor > 0.0:
            out: list[tuple[str, float]] = []
            for p in ordered:
                eq = _opt_float(p.get("equity_cents"))
                if eq is not None and eq >= 0.0:
                    nav = eq / anchor
                    if math.isfinite(nav):
                        out.append((str(p["trading_day"]), nav))
            if out:
                return out

    out_fb: list[tuple[str, float]] = []
    for p in ordered:
        d = str(p["trading_day"])
        eq = _opt_float(p.get("equity_cents"))
        tot = _opt_float(p.get("total_return_pct"))
        if explicit_init is not None and eq is not None and eq >= 0.0:
            nav = eq / explicit_init
        elif tot is not None:
            nav = 1.0 + tot / 100.0
        else:
            continue
        if math.isfinite(nav):
            out_fb.append((d, nav))
    return out_fb


def derive_drawdown_stats(
    nav_series: Sequence[Mapping[str, Any]],
    initial_cash_cents: float | None = None,
) -> tuple[str | None, str | None, int | None, int | None, str | None]:
    """从原始 nav_series 推导 (dd_start, dd_end, dd_recovery_days, max_underwater_days, dd_recovery_date)。

    兼容脱敏剥离 `initial_cash_cents` 或 `equity_cents` 的旧档案：优先 `equity_cents`（缺初始资金时由首日反推锚点），
    退化使用 `1 + total_return_pct / 100`。
    """
    if not nav_series:
        return None, None, None, None, None
    ordered = sorted(
        (p for p in nav_series if isinstance(p, Mapping) and p.get("trading_day")),
        key=lambda p: str(p["trading_day"]),
    )
    if not ordered:
        return None, None, None, None, None

    explicit_init = _opt_float(initial_cash_cents)
    if explicit_init is not None and explicit_init <= 0.0:
        explicit_init = None

    vals: list[tuple[str, float]] = []
    all_have_equity = all(_opt_float(p.get("equity_cents")) is not None for p in ordered)
    if all_have_equity:
        for p in ordered:
            eq = _opt_float(p.get("equity_cents"))
            if eq is not None:
                vals.append((str(p["trading_day"]), eq))
        if not vals:
            return None, None, None, None, None
        if explicit_init is not None:
            peak_val = explicit_init
        else:
            tot0 = _opt_float(ordered[0].get("total_return_pct"))
            if tot0 is not None and (1.0 + tot0 / 100.0) > 1e-9:
                peak_val = vals[0][1] / (1.0 + tot0 / 100.0)
            else:
                peak_val = vals[0][1]
    else:
        peak_val = 1.0
        for p in ordered:
            eq = _opt_float(p.get("equity_cents"))
            tot = _opt_float(p.get("total_return_pct"))
            if explicit_init is not None and eq is not None:
                v = eq / explicit_init
            elif tot is not None:
                v = 1.0 + tot / 100.0
            else:
                continue
            if math.isfinite(v):
                vals.append((str(p["trading_day"]), v))
    if not vals:
        return None, None, None, None, None

    peak_day: str | None = vals[0][0]
    max_dd = 0.0
    dd_start: str | None = None
    dd_end: str | None = None
    dd_peak_val = peak_val
    dd_end_idx: int | None = None
    cur_uw = 0
    max_uw = 0
    for idx, (day, v) in enumerate(vals):
        if v >= peak_val * (1.0 - 1e-12):
            if v > peak_val:
                peak_val = v
                peak_day = day
            cur_uw = 0
        elif peak_val > 0.0:
            cur_uw += 1
            if cur_uw > max_uw:
                max_uw = cur_uw
            dd = (1.0 - v / peak_val) * 100.0
            if dd > max_dd:
                max_dd = dd
                dd_start = peak_day
                dd_end = day
                dd_peak_val = peak_val
                dd_end_idx = idx

    dd_rec: int | None = None
    dd_rec_date: str | None = None
    if dd_end_idx is None:
        dd_rec = 0
    else:
        for j in range(dd_end_idx + 1, len(vals)):
            if vals[j][1] >= dd_peak_val * (1.0 - 1e-12):
                dd_rec = j - dd_end_idx
                dd_rec_date = vals[j][0]
                break
    return dd_start, dd_end, dd_rec, max_uw, dd_rec_date


def _sw_version_rank(industry_code: str) -> int:
    code = industry_code.strip().upper()
    if code.startswith("8019"):
        return 3
    if code.startswith(("8017", "8018")):
        return 2
    return 1


def resolve_symbol_industry(
    symbol: str,
    trade_date: str,
    sw_by_sym: Mapping[str, Sequence[tuple[str, str | None, str, str]]],
    fallback_ind: Mapping[str, str],
) -> str | None:
    """按 PIT 区间与申万版本优先级解析标的在指定交易日所属申万一级行业（缺表返回 None）。"""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    entries = sw_by_sym.get(sym)
    if entries:
        best_key: tuple[str, int, int, str] | None = None
        best_name: str | None = None
        for entry in entries:
            if len(entry) < 4:
                continue
            in_d, out_d, code, name = entry[0], entry[1], entry[2], entry[3]
            if not name:
                continue
            if in_d and trade_date and in_d > trade_date:
                continue
            if out_d and trade_date and trade_date > out_d:
                continue
            key = (in_d or "", _sw_version_rank(str(code)), 1 if not out_d else 0, str(code))
            if best_key is None or key > best_key:
                best_key = key
                best_name = str(name)
        if best_name:
            return best_name
        # 若交易日早于记录的最早 in_date，退化取该标的已知最稳妥记录避免大量无归属
        valid_entries = [e for e in entries if len(e) >= 4 and e[3]]
        if valid_entries:
            latest = max(
                valid_entries,
                key=lambda e: (e[0] or "", _sw_version_rank(str(e[2])), 1 if not e[1] else 0),
            )
            return str(latest[3])
    fb = fallback_ind.get(sym)
    return str(fb) if fb else None


def pick_benchmark_series(
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    *,
    preferred_codes: Sequence[str] = ("H00852.CSI", "H00300.CSI", "000852.SH", "000300.SH"),
    benchmark_names: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """从本地基准日线字典中按优先级选出一条完整有序的 (days, close_by_day) 基准序列。"""
    if not isinstance(benchmark_bars_by_code, Mapping) or not benchmark_bars_by_code:
        return None
    upper_map: dict[str, Sequence[Mapping[str, Any]]] = {
        str(k).strip().upper(): v
        for k, v in benchmark_bars_by_code.items()
        if str(k).strip() and isinstance(v, Sequence)
    }
    if not upper_map:
        return None

    ordered_codes: list[str] = []
    for c in preferred_codes:
        cu = str(c).strip().upper()
        if cu and cu in upper_map and cu not in ordered_codes:
            ordered_codes.append(cu)
    for c in sorted(upper_map.keys()):
        if c not in ordered_codes:
            ordered_codes.append(c)

    name_lookup = {
        **_BENCHMARK_DEFAULT_NAMES,
        **({str(k).strip().upper(): str(v) for k, v in benchmark_names.items() if v} if benchmark_names else {}),
    }

    for code in ordered_codes:
        rows = upper_map.get(code) or ()
        close_by_day: dict[str, float] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            td = str(row.get("trade_date") or "").strip()
            cv = _opt_float(row.get("close"))
            if td and cv is not None and cv > 0.0:
                close_by_day[td] = cv
        if len(close_by_day) >= 2:
            days = sorted(close_by_day.keys())
            return {
                "code": code,
                "name": name_lookup.get(code, code),
                "days": days,
                "close_by_day": close_by_day,
            }
    return None


def calc_benchmark_window_return(
    start_d: str,
    end_d: str,
    bench_info: Mapping[str, Any] | None,
    *,
    anchor_mode: str = "peak_close",
) -> float | None:
    """计算基准在 [start_d, end_d] 区间的涨跌幅（%）；缺数返回 None 绝不填零。"""
    if not bench_info or not start_d or not end_d or start_d > end_d:
        return None
    days: list[str] = bench_info["days"]
    close_by_day: Mapping[str, float] = bench_info["close_by_day"]
    if not days:
        return None

    # 确定起点锚定收盘价
    anchor_day: str | None = None
    if anchor_mode == "prior_close":
        pos = bisect_left(days, start_d)
        if pos > 0:
            anchor_day = days[pos - 1]
        elif pos < len(days) and days[pos] <= end_d:
            anchor_day = days[pos]
    else:
        pos = bisect_right(days, start_d) - 1
        if pos >= 0:
            anchor_day = days[pos]
        else:
            pos_in = bisect_left(days, start_d)
            if pos_in < len(days) and days[pos_in] <= end_d:
                anchor_day = days[pos_in]

    end_pos = bisect_right(days, end_d) - 1
    if anchor_day is None or end_pos < 0:
        return None
    end_day = days[end_pos]
    if end_day <= anchor_day:
        return None
    # 防止 benchmark 数据远早/远晚于窗口边界导致失真
    if abs(_calendar_days_between(end_day, end_d)) > 20 or abs(_calendar_days_between(anchor_day, start_d)) > 20:
        return None
    c0 = close_by_day.get(anchor_day)
    c1 = close_by_day.get(end_day)
    if c0 is None or c1 is None or c0 <= 0.0:
        return None
    return round((c1 / c0 - 1.0) * 100.0, 4)


def enrich_stage_breakdown_with_benchmark(
    stage_breakdown: Sequence[Mapping[str, Any]],
    bench_info: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], ...]:
    """为前后半段分段指标补充同期主基准年化收益与年化超额（无基准日线时保持原样）。"""
    out: list[dict[str, Any]] = []
    for seg in stage_breakdown:
        row = dict(seg)
        if bench_info is not None:
            sd = str(row.get("start_date") or "")
            ed = str(row.get("end_date") or "")
            tdays = _opt_int(row.get("trading_days")) or 0
            s_ann = _opt_float(row.get("annualized_return_pct"))
            b_tot = calc_benchmark_window_return(sd, ed, bench_info, anchor_mode="prior_close")
            if b_tot is not None and tdays > 0 and s_ann is not None:
                b_mult = 1.0 + b_tot / 100.0
                if b_mult > 0.0:
                    b_ann = (b_mult ** (TRADING_DAYS_PER_YEAR / tdays) - 1.0) * 100.0
                    row["bench_annualized_return_pct"] = round(b_ann, 2)
                    row["excess_annualized_return_pct"] = round(s_ann - b_ann, 2)
        out.append(row)
    return tuple(out)


def _extract_closed_trades(
    raw_trades: Sequence[Mapping[str, Any]],
    sw_by_sym: Mapping[str, Sequence[tuple[str, str | None, str, str]]],
    fallback_ind: Mapping[str, str],
) -> list[dict[str, Any]]:
    """提取全周期已平仓卖出记录（含 FIFO 入场日匹配与 PIT 申万一级行业），仅在内部计算占比。"""
    ordered = sorted(
        (tr for tr in raw_trades if isinstance(tr, Mapping)),
        key=lambda tr: (str(tr.get("trading_day") or ""), 0 if str(tr.get("side") or "").lower() == "buy" else 1),
    )
    open_buy_days: dict[str, list[str]] = defaultdict(list)
    closed: list[dict[str, Any]] = []
    for tr in ordered:
        rej = tr.get("reject_code")
        filled = _opt_int(tr.get("filled_shares")) or 0
        if rej is not None or filled <= 0:
            continue
        side = str(tr.get("side") or "").strip().lower()
        sym = str(tr.get("symbol") or "").strip().upper()
        td = str(tr.get("trading_day") or "").strip()
        if not sym or not td:
            continue
        if side == "buy":
            open_buy_days[sym].append(td)
        elif side == "sell":
            pnl = _opt_float(tr.get("realized_pnl_delta_cents"))
            if pnl is None:
                continue
            buy_day = open_buy_days[sym].pop(0) if open_buy_days.get(sym) else td
            ind = resolve_symbol_industry(sym, td, sw_by_sym, fallback_ind)
            closed.append(
                {
                    "symbol": sym,
                    "buy_day": buy_day,
                    "sell_day": td,
                    "pnl_units": pnl,  # 仅内部相对加权使用，绝不输出绝对数值
                    "industry": ind,
                }
            )
    return closed


def _attribute_wave_trades(
    closed_trades: Sequence[Mapping[str, Any]],
    start_d: str,
    end_d: str,
    *,
    direction: str,  # "loss" | "gain"
    has_industry_map: bool,
    stock_names: Mapping[str, str],
    ctx: SanitizeContext,
) -> dict[str, Any]:
    """统计指定波段 [start_d, end_d] 内拖累/贡献最多的前 3 个申万行业与前 5 只个股（仅返回占比 %）。"""
    weighted: list[tuple[Mapping[str, Any], float]] = []
    used_overlap = False
    for tr in closed_trades:
        sd = str(tr["sell_day"])
        if start_d <= sd <= end_d:
            weighted.append((tr, 1.0))

    if not weighted and closed_trades:
        # 区间内无直接平仓时，降级按持有重叠天数比例分摊跨段持仓
        for tr in closed_trades:
            bd = str(tr["buy_day"])
            sd = str(tr["sell_day"])
            if bd <= end_d and sd >= start_d:
                ov_start = max(bd, start_d)
                ov_end = min(sd, end_d)
                ov_days = max(1, _calendar_days_between(ov_start, ov_end) + 1)
                tot_days = max(1, _calendar_days_between(bd, sd) + 1)
                weighted.append((tr, min(1.0, ov_days / tot_days)))
        if weighted:
            used_overlap = True

    sym_net: dict[str, float] = defaultdict(float)
    ind_net: dict[str, float] = defaultdict(float)
    for tr, w in weighted:
        val = float(tr["pnl_units"]) * w
        sym_net[str(tr["symbol"])] += val
        if has_industry_map:
            ind_label = str(tr.get("industry") or "未分类")
            ind_net[ind_label] += val

    if direction == "loss":
        sym_filtered = [(s, -v) for s, v in sym_net.items() if v < -1e-9]
        ind_filtered = [(ind, -v) for ind, v in ind_net.items() if v < -1e-9]
    else:
        sym_filtered = [(s, v) for s, v in sym_net.items() if v > 1e-9]
        ind_filtered = [(ind, v) for ind, v in ind_net.items() if v > 1e-9]

    sym_filtered.sort(key=lambda kv: (-kv[1], kv[0]))
    ind_filtered.sort(key=lambda kv: (-kv[1], kv[0]))

    sym_total = sum(v for _, v in sym_filtered)
    ind_total = sum(v for _, v in ind_filtered)

    top_stocks: list[dict[str, Any]] = []
    if sym_total > 1e-9:
        for sym, mag in sym_filtered[:5]:
            raw_name = stock_names.get(sym, "")
            top_stocks.append(
                {
                    "symbol": sanitize_text(sym, ctx),
                    "name": sanitize_text(raw_name, ctx) if raw_name else "",
                    "share_pct": round(mag / sym_total * 100.0, 1),
                }
            )

    top_industries: list[dict[str, Any]] = []
    if has_industry_map and ind_total > 1e-9:
        for ind, mag in ind_filtered[:3]:
            top_industries.append(
                {
                    "industry": sanitize_text(ind, ctx),
                    "share_pct": round(mag / ind_total * 100.0, 1),
                }
            )

    return {
        "top_industries": tuple(top_industries),
        "top_stocks": tuple(top_stocks),
        "matched_trades": len(weighted),
        "used_overlap_fallback": used_overlap,
        "has_industry_map": has_industry_map,
    }


def _classify_drawdown_tag(depth_pct: float, bench_ret_pct: float | None) -> tuple[str, str]:
    """根据策略回撤深度与同期主基准涨跌幅自动生成定性归因标签与样式类。"""
    if bench_ret_pct is None:
        return "缺基准对照", "b-muted"
    bench_drop = -bench_ret_pct
    if bench_ret_pct > 0.0:
        return "风格逆风 / 策略失效", "b-no"
    if bench_ret_pct >= -5.0:
        if depth_pct >= 8.0 or (depth_pct - bench_drop) >= 5.0:
            return "风格逆风 / 策略失效", "b-no"
        return "系统性大盘拖累", "b-watch"
    # bench_ret_pct < -5.0：大盘明显下跌
    if depth_pct >= bench_drop * 1.35 and (depth_pct - bench_drop) >= 6.0:
        return "高弹性放大波动", "b-gold"
    return "系统性大盘拖累", "b-watch"


def compute_top_drawdown_waves(
    nav_points: Sequence[tuple[str, float]],
    closed_trades: Sequence[Mapping[str, Any]],
    bench_info: Mapping[str, Any] | None,
    *,
    has_industry_map: bool,
    stock_names: Mapping[str, str],
    ctx: SanitizeContext,
    top_k: int = 3,
) -> tuple[dict[str, Any], ...]:
    """递归切出互不重叠的历史最狠 Top K 回撤段，并附加基准对照、自动归因标签与行业/个股拖累拆解。"""
    n = len(nav_points)
    if n < 2:
        return ()

    def _find_best_dd(lo: int, hi: int) -> tuple[float, int, int, float] | None:
        if hi - lo < 1:
            return None
        peak_i = lo
        peak_v = nav_points[lo][1]
        best_dd = 0.0
        best_p = lo
        best_t = lo
        best_peak_v = peak_v
        # 若区间从全周期首日开始且首日已跌破初始净值 1.0，允许以 1.0 为参考峰
        if lo == 0 and peak_v < 1.0:
            peak_v = 1.0
        for idx in range(lo, hi + 1):
            v = nav_points[idx][1]
            if v >= peak_v:
                peak_v = v
                peak_i = idx
            elif peak_v > 1e-12:
                dd = (1.0 - v / peak_v) * 100.0
                if dd > best_dd:
                    best_dd = dd
                    best_p = peak_i
                    best_t = idx
                    best_peak_v = peak_v
        if best_dd <= 0.01 or best_t <= best_p:
            return None
        return best_dd, best_p, best_t, best_peak_v

    intervals: list[tuple[int, int]] = [(0, n - 1)]
    picked: list[tuple[float, int, int, float]] = []
    min_threshold = 0.01

    for _ in range(top_k):
        best_cand: tuple[float, int, int, float] | None = None
        best_iv_idx = -1
        for iv_idx, (lo, hi) in enumerate(intervals):
            cand = _find_best_dd(lo, hi)
            if cand is not None and cand[0] >= min_threshold:
                if best_cand is None or cand[0] > best_cand[0]:
                    best_cand = cand
                    best_iv_idx = iv_idx
        if best_cand is None:
            break
        picked.append(best_cand)
        lo, hi = intervals.pop(best_iv_idx)
        _, p_idx, t_idx, _ = best_cand
        if p_idx - lo >= 1:
            intervals.append((lo, p_idx))
        if hi - t_idx >= 1:
            intervals.append((t_idx, hi))
        # 第 2/3 波段要求回撤幅度至少有意义（主回撤 >= 5% 时次级过滤 >= 1%）
        if len(picked) == 1 and best_cand[0] >= 5.0:
            min_threshold = 1.0

    waves: list[dict[str, Any]] = []
    for rank, (depth_pct, p_idx, t_idx, peak_v) in enumerate(picked, start=1):
        start_d = nav_points[p_idx][0]
        end_d = nav_points[t_idx][0]
        rec_days: int | None = None
        rec_date: str | None = None
        for j in range(t_idx + 1, n):
            if nav_points[j][1] >= peak_v * (1.0 - 1e-12):
                rec_days = j - t_idx
                rec_date = nav_points[j][0]
                break

        bench_ret = calc_benchmark_window_return(start_d, end_d, bench_info, anchor_mode="peak_close")
        strat_ret = -round(depth_pct, 2)
        excess_ret = round(strat_ret - bench_ret, 2) if bench_ret is not None else None
        tag_lbl, tag_cls = _classify_drawdown_tag(depth_pct, bench_ret)
        attr = _attribute_wave_trades(
            closed_trades,
            start_d,
            end_d,
            direction="loss",
            has_industry_map=has_industry_map,
            stock_names=stock_names,
            ctx=ctx,
        )
        waves.append(
            {
                "rank": rank,
                "start_date": start_d,
                "end_date": end_d,
                "depth_pct": round(depth_pct, 2),
                "trading_days": t_idx - p_idx,
                "recovery_days": rec_days,
                "recovery_date": rec_date,
                "bench_ret_pct": round(bench_ret, 2) if bench_ret is not None else None,
                "excess_ret_pct": excess_ret,
                "tag_label": tag_lbl,
                "tag_badge_cls": tag_cls,
                "top_industries": attr["top_industries"],
                "top_stocks": attr["top_stocks"],
                "used_overlap_fallback": attr["used_overlap_fallback"],
                "has_industry_map": has_industry_map,
            }
        )
    return tuple(waves)


def _extract_zigzag_up_legs(
    nav_points: Sequence[tuple[str, float]],
    rev_pct: float,
) -> list[tuple[float, int, int]]:
    """通过自适应回撤反转阈值切分互不重叠的主升浪（防止长周期单边拉升吞并熊市回撤）。"""
    n = len(nav_points)
    if n < 2:
        return []
    rev_frac = max(0.002, rev_pct / 100.0)
    up_legs: list[tuple[float, int, int]] = []

    mode = 0  # 0=未定方向, 1=上升波段, -1=下降波段
    low_i = 0
    low_v = nav_points[0][1]
    high_i = 0
    high_v = nav_points[0][1]

    for i in range(1, n):
        v = nav_points[i][1]
        if mode == 0:
            if v < low_v:
                low_v, low_i = v, i
            if v > high_v:
                high_v, high_i = v, i
            if low_v > 1e-12 and (v / low_v - 1.0) >= rev_frac:
                mode = 1
                high_v, high_i = v, i
            elif high_v > 1e-12 and (1.0 - v / high_v) >= rev_frac:
                mode = -1
                low_v, low_i = v, i
        elif mode == 1:
            if v >= high_v:
                high_v, high_i = v, i
            elif high_v > 1e-12 and (1.0 - v / high_v) >= rev_frac:
                if high_i > low_i and low_v > 1e-12 and high_v > low_v:
                    up_legs.append(((high_v / low_v - 1.0) * 100.0, low_i, high_i))
                mode = -1
                low_v, low_i = v, i
        else:  # mode == -1
            if v <= low_v:
                low_v, low_i = v, i
            elif low_v > 1e-12 and (v / low_v - 1.0) >= rev_frac:
                mode = 1
                high_v, high_i = v, i

    # 收尾闭合最后一个上升波段
    if mode == 1 and high_i > low_i and low_v > 1e-12 and high_v > low_v:
        up_legs.append(((high_v / low_v - 1.0) * 100.0, low_i, high_i))
    elif mode == 0 and high_i > low_i and low_v > 1e-12 and high_v > low_v:
        up_legs.append(((high_v / low_v - 1.0) * 100.0, low_i, high_i))
    elif mode == -1:
        # 末段若自最终低点已有反弹但尚未达到反转阈值，仍作为候选上行段
        tail_high_i = low_i
        tail_high_v = low_v
        for j in range(low_i + 1, n):
            if nav_points[j][1] > tail_high_v:
                tail_high_v = nav_points[j][1]
                tail_high_i = j
        if tail_high_i > low_i and low_v > 1e-12 and tail_high_v > low_v:
            up_legs.append(((tail_high_v / low_v - 1.0) * 100.0, low_i, tail_high_i))

    return up_legs


def compute_top_rally_waves(
    nav_points: Sequence[tuple[str, float]],
    closed_trades: Sequence[Mapping[str, Any]],
    bench_info: Mapping[str, Any] | None,
    *,
    overall_mdd_pct: float | None,
    has_industry_map: bool,
    stock_names: Mapping[str, str],
    ctx: SanitizeContext,
    top_k: int = 3,
) -> tuple[dict[str, Any], ...]:
    """切出互不重叠的历史最猛 Top K 主升浪，并附加同期基准、超额与核心贡献行业/个股。"""
    n = len(nav_points)
    if n < 2:
        return ()

    mdd_mag = abs(overall_mdd_pct) if overall_mdd_pct is not None else 0.0
    if mdd_mag >= 3.0:
        rev_pct = min(15.0, max(3.0, mdd_mag * 0.45))
    elif mdd_mag > 0.2:
        rev_pct = max(0.35, mdd_mag * 0.5)
    else:
        rev_pct = 1.0

    legs = _extract_zigzag_up_legs(nav_points, rev_pct)
    # 若仅提取出 1 段但全周期有明显波动，适当收紧反转阈值以识别多个主升浪
    if len(legs) < 2 and rev_pct > 2.0 and n >= 60:
        alt_legs = _extract_zigzag_up_legs(nav_points, max(1.5, rev_pct * 0.5))
        if len(alt_legs) > len(legs):
            legs = alt_legs

    # 仅保留正涨幅波段并按涨幅降序取 Top K
    legs = [lg for lg in legs if lg[0] > 0.05]
    legs.sort(key=lambda lg: (-lg[0], lg[1]))
    picked = legs[:top_k]

    waves: list[dict[str, Any]] = []
    for rank, (gain_pct, lo_i, hi_i) in enumerate(picked, start=1):
        start_d = nav_points[lo_i][0]
        end_d = nav_points[hi_i][0]
        bench_ret = calc_benchmark_window_return(start_d, end_d, bench_info, anchor_mode="peak_close")
        excess_ret = round(gain_pct - bench_ret, 2) if bench_ret is not None else None
        attr = _attribute_wave_trades(
            closed_trades,
            start_d,
            end_d,
            direction="gain",
            has_industry_map=has_industry_map,
            stock_names=stock_names,
            ctx=ctx,
        )
        waves.append(
            {
                "rank": rank,
                "start_date": start_d,
                "end_date": end_d,
                "gain_pct": round(gain_pct, 2),
                "trading_days": hi_i - lo_i,
                "bench_ret_pct": round(bench_ret, 2) if bench_ret is not None else None,
                "excess_ret_pct": excess_ret,
                "top_industries": attr["top_industries"],
                "top_stocks": attr["top_stocks"],
                "used_overlap_fallback": attr["used_overlap_fallback"],
                "has_industry_map": has_industry_map,
            }
        )
    return tuple(waves)


def compute_classic_history_windows(
    nav_points: Sequence[tuple[str, float]],
    bench_info: Mapping[str, Any] | None,
    *,
    windows: Sequence[Mapping[str, str]] | None = None,
) -> tuple[dict[str, Any], ...]:
    """对回测覆盖的 A 股经典历史环境关口（或自定义压力窗口）计算区间涨跌、最大回撤、同期基准与相对超额。"""
    if len(nav_points) < 5:
        return ()
    bt_start = nav_points[0][0]
    bt_end = nav_points[-1][0]
    nav_days = [d for d, _ in nav_points]

    results: list[dict[str, Any]] = []
    for spec in (windows if windows is not None else CLASSIC_ASHARE_WINDOWS):
        w_start = str(spec.get("start") or spec.get("start_date") or "").strip()
        w_end = str(spec.get("end") or spec.get("end_date") or "").strip()
        w_name = str(spec.get("name") or "").strip()
        if not (w_start and w_end and w_name):
            continue
        ov_start = max(bt_start, w_start)
        ov_end = min(bt_end, w_end)
        if ov_start >= ov_end:
            continue
        w_cal = max(1, _calendar_days_between(w_start, w_end))
        ov_cal = _calendar_days_between(ov_start, ov_end)
        cov_ratio = ov_cal / w_cal
        if cov_ratio < 0.70:
            continue

        lo_i = bisect_left(nav_days, w_start)
        hi_i = bisect_right(nav_days, w_end) - 1
        if hi_i - lo_i + 1 < 5:
            continue

        anchor_mode = str(spec.get("anchor") or "prior_close").strip() or "prior_close"
        if anchor_mode == "prior_close":
            anchor_nav = nav_points[lo_i - 1][1] if lo_i > 0 else 1.0
            bench_start = nav_points[lo_i][0]
        else:
            # peak_close：以窗口起点（或其前最近交易日）收盘净值为峰值锚点
            if nav_points[lo_i][0] == w_start or lo_i == 0:
                anchor_nav = nav_points[lo_i][1]
                bench_start = nav_points[lo_i][0]
            else:
                anchor_nav = nav_points[lo_i - 1][1]
                bench_start = nav_points[lo_i - 1][0]

        end_nav = nav_points[hi_i][1]
        if anchor_nav <= 1e-12:
            continue
        strat_ret = (end_nav / anchor_nav - 1.0) * 100.0

        # 窗口内最大回撤（从 anchor_nav 起算）
        peak_v = anchor_nav
        win_mdd = 0.0
        for idx in range(lo_i, hi_i + 1):
            nv = nav_points[idx][1]
            if nv > peak_v:
                peak_v = nv
            elif peak_v > 1e-12:
                dd = (1.0 - nv / peak_v) * 100.0
                if dd > win_mdd:
                    win_mdd = dd

        actual_end = nav_points[hi_i][0]
        bench_ret = calc_benchmark_window_return(
            bench_start,
            actual_end,
            bench_info,
            anchor_mode=anchor_mode,
        )
        excess_ret = round(strat_ret - bench_ret, 2) if bench_ret is not None else None
        results.append(
            {
                "name": w_name,
                "tag": str(spec.get("tag") or ""),
                "window_start": w_start,
                "window_end": w_end,
                "actual_start": nav_points[lo_i][0],
                "actual_end": actual_end,
                "partial_coverage": cov_ratio < 0.95,
                "trading_days": hi_i - lo_i + 1,
                "strategy_ret_pct": round(strat_ret, 2),
                "max_dd_pct": round(win_mdd, 2),
                "bench_ret_pct": round(bench_ret, 2) if bench_ret is not None else None,
                "excess_ret_pct": excess_ret,
            }
        )
    return tuple(results)


def compute_yearly_benchmark_returns(
    nav_points: Sequence[tuple[str, float]],
    bench_info: Mapping[str, Any] | None,
) -> dict[str, float]:
    """计算主基准在回测覆盖的各个自然年的同期涨跌幅（%），供逐年拆解与硬伤诊断对照。"""
    if not nav_points or not bench_info:
        return {}
    by_year: dict[str, list[str]] = defaultdict(list)
    for d, _ in nav_points:
        by_year[d[:4]].append(d)
    out: dict[str, float] = {}
    for yr, days in sorted(by_year.items()):
        if len(days) < 2:
            continue
        b_ret = calc_benchmark_window_return(days[0], days[-1], bench_info, anchor_mode="prior_close")
        if b_ret is not None:
            out[yr] = round(b_ret, 2)
    return out


def compute_market_regime_breakdown(
    nav_points: Sequence[tuple[str, float]],
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    *,
    benchmark_names: Mapping[str, str] | None = None,
    preferred_codes: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """按主基准（优先策略匹配主基准，默认 H00852.CSI，退化 000300.SH）季度涨跌幅划分牛/熊/震荡三态并统计策略表现。"""
    if len(nav_points) < 10:
        return None
    eff_pref = (
        tuple(preferred_codes)
        if preferred_codes
        else ("H00852.CSI", "000300.SH", "H00300.CSI", "000852.SH")
    )
    bench_info = pick_benchmark_series(
        benchmark_bars_by_code,
        preferred_codes=eff_pref,
        benchmark_names=benchmark_names,
    )
    if bench_info is None:
        return None

    # 按自然季度分组，每组记录 (quarter_key, prev_nav, end_nav, first_day, last_day, n_days)
    quarters: list[dict[str, Any]] = []
    by_q: dict[str, list[tuple[int, str, float]]] = defaultdict(list)
    for idx, (d, nv) in enumerate(nav_points):
        if len(d) < 7 or not d[5:7].isdigit():
            continue
        q_num = (int(d[5:7]) - 1) // 3 + 1
        q_key = f"{d[:4]}-Q{q_num}"
        by_q[q_key].append((idx, d, nv))

    valid_min_days = 10
    candidate_keys = [qk for qk in sorted(by_q.keys()) if len(by_q[qk]) >= valid_min_days]
    if len(candidate_keys) < 2:
        valid_min_days = 5
        candidate_keys = [qk for qk in sorted(by_q.keys()) if len(by_q[qk]) >= valid_min_days]

    for qk in candidate_keys:
        grp = by_q[qk]
        first_idx, first_d, _ = grp[0]
        _, last_d, end_nv = grp[-1]
        anchor_nv = nav_points[first_idx - 1][1] if first_idx > 0 else 1.0
        if anchor_nv <= 1e-12:
            continue
        s_ret = (end_nv / anchor_nv - 1.0) * 100.0
        b_ret = calc_benchmark_window_return(first_d, last_d, bench_info, anchor_mode="prior_close")
        if b_ret is None:
            continue
        if b_ret > 10.0:
            regime = "bull"
        elif b_ret < -10.0:
            regime = "bear"
        else:
            regime = "sideways"
        quarters.append(
            {
                "quarter": qk,
                "regime": regime,
                "days": len(grp),
                "strat_ret_pct": s_ret,
                "bench_ret_pct": b_ret,
                "excess_pct": s_ret - b_ret,
            }
        )

    if not quarters:
        return None

    total_days = sum(int(q["days"]) for q in quarters)
    regime_specs = (
        ("bull", "牛市（基准季度 > +10%）", "b-pass"),
        ("sideways", "震荡市（基准季度 -10% ~ +10%）", "b-watch"),
        ("bear", "熊市（基准季度 < -10%）", "b-no"),
    )
    rows: list[dict[str, Any]] = []
    for code, label, badge_cls in regime_specs:
        grp = [q for q in quarters if q["regime"] == code]
        q_cnt = len(grp)
        r_days = sum(int(q["days"]) for q in grp)
        if q_cnt == 0:
            rows.append(
                {
                    "code": code,
                    "label": label,
                    "badge_cls": badge_cls,
                    "quarters_count": 0,
                    "trading_days": 0,
                    "time_share_pct": 0.0,
                    "cum_ret_pct": None,
                    "ann_ret_pct": None,
                    "avg_quarter_ret_pct": None,
                    "bench_cum_ret_pct": None,
                    "cum_excess_pct": None,
                    "avg_quarter_excess_pct": None,
                    "win_rate_pct": None,
                    "excess_win_rate_pct": None,
                }
            )
            continue

        s_comp = 1.0
        b_comp = 1.0
        for q in grp:
            s_comp *= max(0.0, 1.0 + q["strat_ret_pct"] / 100.0)
            b_comp *= max(0.0, 1.0 + q["bench_ret_pct"] / 100.0)
        s_cum = (s_comp - 1.0) * 100.0
        b_cum = (b_comp - 1.0) * 100.0
        if r_days >= 10 and s_comp > 0.0:
            s_ann: float | None = round((s_comp ** (TRADING_DAYS_PER_YEAR / r_days) - 1.0) * 100.0, 2)
        elif s_comp <= 0.0:
            s_ann = -100.0
        else:
            s_ann = None
        avg_s = sum(q["strat_ret_pct"] for q in grp) / q_cnt
        avg_ex = sum(q["excess_pct"] for q in grp) / q_cnt
        win_r = sum(1 for q in grp if q["strat_ret_pct"] > 1e-9) / q_cnt * 100.0
        ex_win_r = sum(1 for q in grp if q["excess_pct"] > 1e-9) / q_cnt * 100.0
        rows.append(
            {
                "code": code,
                "label": label,
                "badge_cls": badge_cls,
                "quarters_count": q_cnt,
                "trading_days": r_days,
                "time_share_pct": round(r_days / total_days * 100.0, 1) if total_days > 0 else 0.0,
                "cum_ret_pct": round(s_cum, 2),
                "ann_ret_pct": s_ann,
                "avg_quarter_ret_pct": round(avg_s, 2),
                "bench_cum_ret_pct": round(b_cum, 2),
                "cum_excess_pct": round(s_cum - b_cum, 2),
                "avg_quarter_excess_pct": round(avg_ex, 2),
                "win_rate_pct": round(win_r, 1),
                "excess_win_rate_pct": round(ex_win_r, 1),
            }
        )

    return {
        "benchmark_code": bench_info["code"],
        "benchmark_name": bench_info["name"],
        "total_quarters": len(quarters),
        "total_days": total_days,
        "regimes": tuple(rows),
    }


def compute_industry_and_stock_attribution(
    closed_trades: Sequence[Mapping[str, Any]],
    *,
    has_industry_map: bool,
    stock_names: Mapping[str, str],
    ctx: SanitizeContext,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """计算全周期申万一级行业盈亏贡献榜与个股盈利集中度体检（严格仅返回占比/次数/胜率，零绝对金额）。"""
    # 1) 申万一级行业贡献
    if not closed_trades:
        empty_ind = {
            "has_industry_map": has_industry_map,
            "closed_sell_count": 0,
            "covered_industries": 0,
            "profitable_industries": 0,
            "net_pnl_positive": False,
            "share_basis_label": "占总已实现净盈利比例",
            "top3_pos_share_pct": None,
            "top_profit": (),
            "bottom_drag": (),
        }
        empty_conc = {
            "closed_sell_count": 0,
            "total_symbols": 0,
            "winners_count": 0,
            "losers_count": 0,
            "net_pnl_positive": False,
            "top5_pos_share_pct": None,
            "top10_pos_share_pct": None,
            "ex_top5_net_ratio_pct": None,
            "alert_level": "na",
            "alert_text": "无已实现平仓成交记录，跳过个股集中度体检。",
            "top5_stocks": (),
        }
        return empty_ind, empty_conc

    ind_stats: dict[str, dict[str, Any]] = {}
    sym_stats: dict[str, dict[str, Any]] = {}
    for tr in closed_trades:
        sym = str(tr["symbol"])
        pnl = float(tr["pnl_units"])
        ind = str(tr.get("industry") or "未分类") if has_industry_map else ""

        ss = sym_stats.get(sym)
        if ss is None:
            ss = {"pnl": 0.0, "sells": 0, "wins": 0, "industry": ind}
            sym_stats[sym] = ss
        ss["pnl"] += pnl
        ss["sells"] += 1
        if pnl > 1e-9:
            ss["wins"] += 1
        if ind:
            ss["industry"] = ind

        if has_industry_map:
            ist = ind_stats.get(ind)
            if ist is None:
                ist = {"pnl": 0.0, "sells": 0, "wins": 0, "symbols": set()}
                ind_stats[ind] = ist
            ist["pnl"] += pnl
            ist["sells"] += 1
            if pnl > 1e-9:
                ist["wins"] += 1
            ist["symbols"].add(sym)

    # 行业贡献榜组装
    if has_industry_map and ind_stats:
        total_ind_net = sum(v["pnl"] for v in ind_stats.values())
        pos_inds = [(k, v) for k, v in ind_stats.items() if v["pnl"] > 1e-9]
        neg_inds = [(k, v) for k, v in ind_stats.items() if v["pnl"] < -1e-9]
        pos_inds.sort(key=lambda kv: (-kv[1]["pnl"], kv[0]))
        neg_inds.sort(key=lambda kv: (kv[1]["pnl"], kv[0]))

        total_pos_ind = sum(v["pnl"] for _, v in pos_inds)
        total_abs_ind = sum(abs(v["pnl"]) for v in ind_stats.values())
        net_pos_ind = total_ind_net > 1e-9
        denom = total_ind_net if net_pos_ind else max(total_abs_ind, 1.0)
        basis_lbl = "占总已实现净盈利" if net_pos_ind else "占各行业绝对盈亏之和"
        top3_pos_share = (
            round(sum(v["pnl"] for _, v in pos_inds[:3]) / total_pos_ind * 100.0, 1)
            if total_pos_ind > 1e-9
            else None
        )

        def _fmt_ind_rows(items: list[tuple[str, dict[str, Any]]]) -> tuple[dict[str, Any], ...]:
            rows: list[dict[str, Any]] = []
            for ind_name, st in items[:5]:
                sells = int(st["sells"])
                win_r = round(st["wins"] / sells * 100.0, 1) if sells > 0 else None
                rows.append(
                    {
                        "industry": sanitize_text(ind_name, ctx),
                        "sell_count": sells,
                        "symbol_count": len(st["symbols"]),
                        "win_rate_pct": win_r,
                        "share_pct": round(st["pnl"] / denom * 100.0, 1),
                    }
                )
            return tuple(rows)

        ind_result: dict[str, Any] = {
            "has_industry_map": True,
            "closed_sell_count": len(closed_trades),
            "covered_industries": len(ind_stats),
            "profitable_industries": len(pos_inds),
            "net_pnl_positive": net_pos_ind,
            "share_basis_label": basis_lbl,
            "top3_pos_share_pct": top3_pos_share,
            "top_profit": _fmt_ind_rows(pos_inds),
            "bottom_drag": _fmt_ind_rows(neg_inds),
        }
    else:
        ind_result = {
            "has_industry_map": False,
            "closed_sell_count": len(closed_trades),
            "covered_industries": 0,
            "profitable_industries": 0,
            "net_pnl_positive": False,
            "share_basis_label": "占总已实现净盈利",
            "top3_pos_share_pct": None,
            "top_profit": (),
            "bottom_drag": (),
        }

    # 2) 个股盈利集中度体检（防妖股幸存偏差）
    winners = sorted(
        ((sym, st) for sym, st in sym_stats.items() if st["pnl"] > 1e-9),
        key=lambda kv: (-kv[1]["pnl"], kv[0]),
    )
    losers_cnt = sum(1 for st in sym_stats.values() if st["pnl"] < -1e-9)
    total_pos_sym = sum(st["pnl"] for _, st in winners)
    total_net_sym = sum(st["pnl"] for st in sym_stats.values())
    top5_pnl = sum(st["pnl"] for _, st in winners[:5])
    top10_pnl = sum(st["pnl"] for _, st in winners[:10])

    top5_share = round(top5_pnl / total_pos_sym * 100.0, 1) if total_pos_sym > 1e-9 else None
    top10_share = round(top10_pnl / total_pos_sym * 100.0, 1) if total_pos_sym > 1e-9 else None
    net_pos_sym = total_net_sym > 1e-9
    ex_top5_ratio = (
        round((total_net_sym - top5_pnl) / total_net_sym * 100.0, 1)
        if net_pos_sym
        else None
    )

    if top5_share is None:
        alert_level = "na"
        alert_text = "全周期无正盈利平仓标的。"
    elif len(winners) <= 5 and len(sym_stats) < 10:
        alert_level = "warn" if len(winners) > 0 else "na"
        alert_text = f"全周期仅产生 {len(winners)} 只正盈利标的（总交易标的 {len(sym_stats)} 只），样本宽度较窄。"
    elif top5_share > 60.0 or (ex_top5_ratio is not None and ex_top5_ratio <= 0.0):
        alert_level = "danger"
        alert_text = (
            f"高危集中：Top 5 个股贡献全部正盈利的 {top5_share:.1f}%"
            + (
                f"，剔除前 5 大盈利股后剩余净盈亏占原净盈利 {ex_top5_ratio:.1f}%，存在显著妖股幸存偏差风险。"
                if ex_top5_ratio is not None
                else "，存在显著妖股幸存偏差风险。"
            )
        )
    elif top5_share > 40.0:
        alert_level = "warn"
        alert_text = (
            f"集中度偏高：Top 5 个股占全部正盈利的 {top5_share:.1f}%"
            + (
                f"（剔除后剩余净盈利留存 {ex_top5_ratio:.1f}%），需警惕收益过度依赖少数大牛股。"
                if ex_top5_ratio is not None
                else "，需警惕收益过度依赖少数大牛股。"
            )
        )
    else:
        alert_level = "ok"
        alert_text = (
            f"盈利分布均衡：Top 5 个股仅占全部正盈利 {top5_share:.1f}%（Top 10 占 {top10_share:.1f}%）"
            + (
                f"，剔除前 5 大盈利股后仍留存 {ex_top5_ratio:.1f}% 净盈利，非单一妖股驱动。"
                if ex_top5_ratio is not None
                else "。"
            )
        )

    top5_rows: list[dict[str, Any]] = []
    if total_pos_sym > 1e-9:
        for sym, st in winners[:5]:
            sells = int(st["sells"])
            win_r = round(st["wins"] / sells * 100.0, 1) if sells > 0 else None
            raw_name = stock_names.get(sym, "")
            top5_rows.append(
                {
                    "symbol": sanitize_text(sym, ctx),
                    "name": sanitize_text(raw_name, ctx) if raw_name else "",
                    "industry": sanitize_text(str(st["industry"]), ctx) if st.get("industry") else "",
                    "sell_count": sells,
                    "win_rate_pct": win_r,
                    "pos_share_pct": round(st["pnl"] / total_pos_sym * 100.0, 1),
                }
            )

    conc_result: dict[str, Any] = {
        "closed_sell_count": len(closed_trades),
        "total_symbols": len(sym_stats),
        "winners_count": len(winners),
        "losers_count": losers_cnt,
        "net_pnl_positive": net_pos_sym,
        "top5_pos_share_pct": top5_share,
        "top10_pos_share_pct": top10_share,
        "ex_top5_net_ratio_pct": ex_top5_ratio,
        "alert_level": alert_level,
        "alert_text": alert_text,
        "top5_stocks": tuple(top5_rows),
    }
    return ind_result, conc_result


def _has_timing_or_exposure_control(
    params: Mapping[str, Any],
    position_distribution: Mapping[str, Any] | None,
) -> bool:
    for k, v in params.items():
        kl = str(k).strip().lower()
        if any(h in kl for h in _TIMING_PARAM_HINTS):
            if isinstance(v, bool):
                if v:
                    return True
            elif v is not None:
                return True
    if isinstance(position_distribution, Mapping):
        cash_pct = _opt_float(position_distribution.get("cash_pct")) or 0.0
        mid_low = _opt_float(position_distribution.get("mid_low_pct")) or 0.0
        if (cash_pct + mid_low) >= 12.0:
            return True
    return False


def build_auto_diagnosis(
    *,
    trading_days: int,
    ann_ret: float | None,
    total_ret: float | None,
    mdd_pct: float | None,
    dd_start: str | None,
    dd_end: str | None,
    dd_rec_days: int | None,
    dd_rec_date: str | None,
    max_uw_days: int | None,
    sharpe: float | None,
    calmar: float | None,
    bilateral_turnover: float | None,
    total_fees_ratio_pct: float | None,
    filled_orders: int,
    rejected_orders: int,
    sell_count: int,
    win_rate_pct: float | None,
    pl_ratio: float | None,
    reject_counts_by_code: Mapping[str, int],
    reject_code_labels: Mapping[str, str],
    has_delisted_stocks: bool,
    primary_benchmark: Mapping[str, Any] | None,
    stress_2x_summary: Mapping[str, Any] | None,
    stage_breakdown: Sequence[Mapping[str, Any]],
    yearly_breakdown: Sequence[Mapping[str, Any]],
    yearly_bench_returns: Mapping[str, float],
    position_distribution: Mapping[str, Any] | None,
    params: Mapping[str, Any],
    market_regime: Mapping[str, Any] | None,
    stock_concentration: Mapping[str, Any] | None,
) -> dict[str, tuple[dict[str, str], ...]]:
    """严格基于真实回测数值生成规则化核心优点与真实硬伤（禁止空话套话，绝不报喜不报忧）。"""
    pros: list[dict[str, str]] = []
    cons: list[dict[str, str]] = []

    # --- 核心优点（严格由硬阈值触发） ---
    # 1) 前后半段双阶段稳健
    if len(stage_breakdown) >= 2:
        s0, s1 = stage_breakdown[0], stage_breakdown[1]
        a0 = _opt_float(s0.get("annualized_return_pct"))
        a1 = _opt_float(s1.get("annualized_return_pct"))
        ex0 = _opt_float(s0.get("excess_annualized_return_pct"))
        ex1 = _opt_float(s1.get("excess_annualized_return_pct"))
        if a0 is not None and a1 is not None and a0 > 0.0 and a1 > 0.0:
            if ex0 is not None and ex1 is not None and ex0 > 0.0 and ex1 > 0.0:
                pros.append(
                    {
                        "title": "前后半段双阶段正年化且双正超额",
                        "detail": (
                            f"前半段年化 {a0:+.2f}%（超额 {ex0:+.2f}%），"
                            f"后半段年化 {a1:+.2f}%（超额 {ex1:+.2f}%），跨周期延续性扎实。"
                        ),
                        "severity": "pro",
                    }
                )
            else:
                sh0 = _opt_float(s0.get("sharpe_ratio"))
                sh1 = _opt_float(s1.get("sharpe_ratio"))
                sh_txt = (
                    f"（夏普 {sh0:+.2f} / {sh1:+.2f}）"
                    if (sh0 is not None and sh1 is not None)
                    else ""
                )
                pros.append(
                    {
                        "title": "前后半段双阶段均获正收益",
                        "detail": f"前半段年化 {a0:+.2f}%、后半段年化 {a1:+.2f}%{sh_txt}，未依赖单一早期阶段。",
                        "severity": "pro",
                    }
                )

    # 2) 2× 滑点抗压性强
    if (
        isinstance(stress_2x_summary, Mapping)
        and ann_ret is not None
        and ann_ret > 0.0
    ):
        st_ann = _opt_float(stress_2x_summary.get("annualized_return_pct"))
        if st_ann is not None and st_ann > 0.0:
            drop_pp = ann_ret - st_ann
            retention = (st_ann / ann_ret) * 100.0
            if retention >= 75.0 or drop_pp <= 3.0:
                drop_txt = f"衰减 {drop_pp:.2f} 个百分点" if drop_pp >= 0.0 else f"提升 {-drop_pp:.2f} 个百分点"
                pros.append(
                    {
                        "title": "2× 滑点压测收益留存高",
                        "detail": (
                            f"滑点加倍后年化由 {ann_ret:+.2f}% 变为 {st_ann:+.2f}%"
                            f"（{drop_txt}，收益留存率 {retention:.1f}%）。"
                        ),
                        "severity": "pro",
                    }
                )

    # 3) 相对全收益/主基准 IR 显著
    if isinstance(primary_benchmark, Mapping):
        pb_name = str(primary_benchmark.get("name") or primary_benchmark.get("board_code") or "主基准")
        pb_ex = _opt_float(primary_benchmark.get("excess_annualized_return_pct"))
        pb_ir = _opt_float(primary_benchmark.get("information_ratio"))
        pb_mwin = _opt_float(primary_benchmark.get("monthly_excess_win_rate_pct"))
        if pb_ex is not None and pb_ir is not None and pb_ex > 0.0 and pb_ir >= 0.8:
            mwin_txt = f"，月度超额胜率 {pb_mwin:.1f}%" if pb_mwin is not None else ""
            pros.append(
                {
                    "title": f"相对 {pb_name} 超额显著（IR ≥ 0.8）",
                    "detail": f"年化超额 {pb_ex:+.2f}%，信息比率 IR = {pb_ir:+.2f}{mwin_txt}。",
                    "severity": "pro",
                }
            )

    # 4) 胜率 × 盈亏比结构健康
    if sell_count >= 10 and win_rate_pct is not None and pl_ratio is not None:
        exp_edge = (win_rate_pct / 100.0) * pl_ratio - (1.0 - win_rate_pct / 100.0)
        if exp_edge >= 0.25 and ((win_rate_pct >= 50.0 and pl_ratio >= 1.25) or (pl_ratio >= 1.75 and win_rate_pct >= 40.0)):
            pros.append(
                {
                    "title": "胜率 × 盈亏比结构健康",
                    "detail": f"已实现平仓 {sell_count} 笔，胜率 {win_rate_pct:.1f}% × 盈亏比 {pl_ratio:.2f}（单笔期望赔率 +{exp_edge:.2f}R）。",
                    "severity": "pro",
                }
            )

    # 5) 控仓/低回撤或低换手优势
    if mdd_pct is not None and mdd_pct <= 22.0 and trading_days >= 120 and (ann_ret or 0.0) > 0.0:
        has_pos_ctrl = (
            isinstance(position_distribution, Mapping)
            and position_distribution.get("has_exposure_ratio")
            and ((_opt_float(position_distribution.get("cash_pct")) or 0.0)
                 + (_opt_float(position_distribution.get("mid_low_pct")) or 0.0)) >= 12.0
        )
        if has_pos_ctrl:
            assert isinstance(position_distribution, Mapping)
            avg_exp = _opt_float(position_distribution.get("avg_exposure_pct")) or 0.0
            def_pct = (_opt_float(position_distribution.get("cash_pct")) or 0.0) + (
                _opt_float(position_distribution.get("mid_low_pct")) or 0.0
            )
            pros.append(
                {
                    "title": "控仓防守有效压低回撤",
                    "detail": f"最大回撤控制在 -{abs(mdd_pct):.2f}%，日均股票仓位 {avg_exp:.1f}%（低/空仓防守占 {def_pct:.1f}%）。",
                    "severity": "pro",
                }
            )
        else:
            rec_txt = f"（修复 {dd_rec_days} 交易日）" if dd_rec_days is not None else ""
            pros.append(
                {
                    "title": "全周期回撤控制稳健",
                    "detail": f"最大回撤仅 -{abs(mdd_pct):.2f}%{rec_txt}，卡玛比率 {_fmt_opt(calmar, signed=True)}。",
                    "severity": "pro",
                }
            )

    if (
        bilateral_turnover is not None
        and bilateral_turnover <= 600.0
        and trading_days >= 120
        and (ann_ret or 0.0) > 0.0
    ):
        fees_txt = f"，累计费用仅占初始资金 {total_fees_ratio_pct:.2f}%" if total_fees_ratio_pct is not None else ""
        pros.append(
            {
                "title": "换手克制、交易摩擦低",
                "detail": f"双边年化换手仅 {bilateral_turnover:.1f}%{fees_txt}，实盘容量与执行友好度高。",
                "severity": "pro",
            }
        )

    # 6) 盈利分布广谱均衡（非单一妖股）
    if (
        isinstance(stock_concentration, Mapping)
        and (stock_concentration.get("winners_count") or 0) >= 15
        and stock_concentration.get("net_pnl_positive")
    ):
        t5 = _opt_float(stock_concentration.get("top5_pos_share_pct"))
        ex5 = _opt_float(stock_concentration.get("ex_top5_net_ratio_pct"))
        if t5 is not None and t5 <= 25.0 and (ex5 is None or ex5 >= 65.0):
            pros.append(
                {
                    "title": "盈利广谱分散、无单一妖股依赖",
                    "detail": (
                        f"Top 5 盈利股仅占全部正盈利 {t5:.1f}%，"
                        + (f"剔除后仍留存 {ex5:.1f}% 净盈利。" if ex5 is not None else "盈利来源分散。")
                    ),
                    "severity": "pro",
                }
            )

    # 7) 熊市抗跌/正超额
    if isinstance(market_regime, Mapping):
        for rg in market_regime.get("regimes") or ():
            if rg.get("code") == "bear" and (rg.get("quarters_count") or 0) >= 2:
                b_ex = _opt_float(rg.get("cum_excess_pct"))
                s_c = _opt_float(rg.get("cum_ret_pct"))
                b_c = _opt_float(rg.get("bench_cum_ret_pct"))
                if s_c is not None and b_c is not None and ((b_ex is not None and b_ex >= 10.0) or s_c > 0.0):
                    pros.append(
                        {
                            "title": "熊市环境具备显著超额韧性",
                            "detail": (
                                f"在 {rg['quarters_count']} 个熊市季度中策略累计 {s_c:+.1f}%"
                                f"（同期基准 {b_c:+.1f}%，超额 {(b_ex or 0.0):+.1f}%）。"
                            ),
                            "severity": "pro",
                        }
                    )

    # --- 真实硬伤与风险提醒（红/琥珀灯直报，绝不回避短板） ---
    # 1) 深度回撤或超长水下煎熬
    has_timing = _has_timing_or_exposure_control(params, position_distribution)
    dd_mag = abs(mdd_pct) if mdd_pct is not None else 0.0
    unrec_deep = mdd_pct is not None and dd_mag >= 20.0 and dd_rec_days is None
    if dd_mag >= 35.0 or (max_uw_days is not None and max_uw_days >= 250) or unrec_deep:
        sev = "danger" if (dd_mag >= 45.0 or (max_uw_days is not None and max_uw_days >= 400) or unrec_deep) else "warn"
        rng_txt = f"{dd_start} ~ {dd_end}" if (dd_start and dd_end) else "回测期内"
        rec_txt = (
            f"修复耗时 {dd_rec_days} 交易日（{dd_rec_date} 站上前高）"
            if (dd_rec_days is not None and dd_rec_date)
            else (f"修复耗时 {dd_rec_days} 交易日" if dd_rec_days is not None else "截至期末尚未修复")
        )
        uw_txt = f"，最长水下煎熬 {max_uw_days} 交易日" if max_uw_days is not None else ""
        timing_txt = "；策略未启用大盘择时/控仓开关，单边熊市中满仓硬抗回撤" if not has_timing else ""
        cons.append(
            {
                "title": "回撤偏深或水下修复期漫长" if sev == "warn" else "深度回撤 / 漫长水下高危硬伤",
                "detail": f"最大回撤 -{dd_mag:.2f}%（发生于 {rng_txt}，{rec_txt}{uw_txt}）{timing_txt}。",
                "severity": sev,
            }
        )

    # 2) 高换手摩擦吞噬收益
    st_drop_pp: float | None = None
    st_ann_2x: float | None = None
    if isinstance(stress_2x_summary, Mapping) and ann_ret is not None:
        st_ann_2x = _opt_float(stress_2x_summary.get("annualized_return_pct"))
        if st_ann_2x is not None:
            st_drop_pp = ann_ret - st_ann_2x
    high_turn = bilateral_turnover is not None and bilateral_turnover >= 1500.0
    heavy_slip_erosion = (
        (st_drop_pp is not None and st_drop_pp >= 5.0)
        or (ann_ret is not None and ann_ret > 0.0 and st_ann_2x is not None and st_ann_2x <= 0.0)
    )
    if high_turn or heavy_slip_erosion:
        sev = (
            "danger"
            if (
                (bilateral_turnover is not None and bilateral_turnover >= 2500.0)
                or (ann_ret is not None and ann_ret > 0.0 and st_ann_2x is not None and st_ann_2x <= 0.0)
                or (st_drop_pp is not None and st_drop_pp >= 10.0)
            )
            else "warn"
        )
        parts_f: list[str] = []
        if bilateral_turnover is not None:
            parts_f.append(f"双边年化换手 {bilateral_turnover:.1f}%")
        if total_fees_ratio_pct is not None:
            parts_f.append(f"累计费用占初始资金 {total_fees_ratio_pct:.2f}%")
        if st_drop_pp is not None and st_ann_2x is not None:
            parts_f.append(f"1×→2× 滑点年化损耗 {st_drop_pp:.2f} 个百分点（2× 年化 {st_ann_2x:+.2f}%）")
        cons.append(
            {
                "title": "高频换手与滑点摩擦显著吞噬收益",
                "detail": "，".join(parts_f) + "，实盘冲击成本敏感。",
                "severity": sev,
            }
        )

    # 3) 拒单率偏高
    tot_orders = filled_orders + rejected_orders
    if tot_orders > 0 and rejected_orders >= 5:
        rej_rate = rejected_orders / tot_orders * 100.0
        if rej_rate >= 15.0:
            sev = "danger" if rej_rate >= 30.0 else "warn"
            top_clause = ""
            if reject_counts_by_code:
                top_code, top_cnt = max(reject_counts_by_code.items(), key=lambda kv: (kv[1], kv[0]))
                top_lbl = reject_code_labels.get(top_code, top_code)
                top_share = top_cnt / rejected_orders * 100.0 if rejected_orders > 0 else 0.0
                top_clause = f"，第一大拒单原因为「{top_lbl}」（{top_cnt} 笔，占拒单 {top_share:.1f}%）"
            cons.append(
                {
                    "title": "撮合拒单率偏高（执行摩擦大）",
                    "detail": f"总拒单率 {rej_rate:.1f}%（拒单 {rejected_orders} / 申报 {tot_orders} 笔）{top_clause}。",
                    "severity": sev,
                }
            )

    # 4) 盈利高度依赖少数牛股（防妖股幸存偏差）
    if isinstance(stock_concentration, Mapping):
        t5 = _opt_float(stock_concentration.get("top5_pos_share_pct"))
        ex5 = _opt_float(stock_concentration.get("ex_top5_net_ratio_pct"))
        w_cnt = int(stock_concentration.get("winners_count") or 0)
        if t5 is not None and t5 > 40.0 and (w_cnt >= 6 or trading_days >= 120):
            sev = "danger" if (t5 > 60.0 or (ex5 is not None and ex5 <= 0.0)) else "warn"
            ex5_txt = f"，剔除前 5 只后剩余净盈亏仅占原净盈利 {ex5:.1f}%" if ex5 is not None else ""
            cons.append(
                {
                    "title": "盈利高度依赖少数牛股（集中度预警）",
                    "detail": f"Top 5 最赚钱个股合计贡献全部正盈利的 {t5:.1f}%{ex5_txt}，需防范妖股幸存偏差。",
                    "severity": sev,
                }
            )

    # 5) 显著弱势年份或明显跑输基准的市场状态
    weak_parts: list[str] = []
    if yearly_breakdown:
        worst_yr = min(yearly_breakdown, key=lambda r: _opt_float(r.get("ret_pct")) or 0.0)
        w_yr_code = str(worst_yr.get("year") or "")
        w_ret = _opt_float(worst_yr.get("ret_pct"))
        w_mdd = _opt_float(worst_yr.get("max_dd_pct"))
        w_bret = yearly_bench_returns.get(w_yr_code)
        if w_ret is not None and w_ret <= -15.0:
            b_txt = f"（同期基准 {w_bret:+.1f}%，超额 {w_ret - w_bret:+.1f}%）" if w_bret is not None else ""
            weak_parts.append(
                f"最弱年份为 {w_yr_code} 年（当年 {w_ret:+.1f}%，年内回撤 -{abs(w_mdd or 0.0):.1f}%）{b_txt}"
            )
        # 找出跑输基准最严重的年份（即使绝对收益不是最差）
        if yearly_bench_returns:
            ex_years: list[tuple[float, str, float, float]] = []
            for r in yearly_breakdown:
                yc = str(r.get("year") or "")
                sr = _opt_float(r.get("ret_pct"))
                br = yearly_bench_returns.get(yc)
                if sr is not None and br is not None:
                    ex_years.append((sr - br, yc, sr, br))
            if ex_years:
                ex_years.sort(key=lambda t: t[0])
                lag_ex, lag_yr, lag_sr, lag_br = ex_years[0]
                if lag_ex <= -12.0 and lag_yr != w_yr_code:
                    weak_parts.append(
                        f"{lag_yr} 年大幅跑输基准（策略 {lag_sr:+.1f}% vs 基准 {lag_br:+.1f}%，超额 {lag_ex:+.1f}%）"
                    )

    if isinstance(market_regime, Mapping):
        weak_rg: list[tuple[float, str, float, float]] = []
        for rg in market_regime.get("regimes") or ():
            if (rg.get("quarters_count") or 0) <= 0:
                continue
            r_ex = _opt_float(rg.get("cum_excess_pct"))
            r_sc = _opt_float(rg.get("cum_ret_pct"))
            r_bc = _opt_float(rg.get("bench_cum_ret_pct"))
            if r_sc is not None and r_bc is not None and ((r_ex is not None and r_ex <= -10.0) or r_sc <= -25.0):
                weak_rg.append((r_ex if r_ex is not None else r_sc, str(rg.get("label") or ""), r_sc, r_bc))
        if weak_rg:
            weak_rg.sort(key=lambda t: t[0])
            _, rg_lbl, rg_sc, rg_bc = weak_rg[0]
            weak_parts.append(f"弱势市场状态为「{rg_lbl}」（累计 {rg_sc:+.1f}% vs 基准 {rg_bc:+.1f}%）")

    if weak_parts:
        cons.append(
            {
                "title": "存在显著弱势年份或逆风市场环境",
                "detail": "；".join(weak_parts) + "。",
                "severity": "warn",
            }
        )

    # 6) 后半段明显衰减
    if len(stage_breakdown) >= 2:
        a0 = _opt_float(stage_breakdown[0].get("annualized_return_pct"))
        a1 = _opt_float(stage_breakdown[1].get("annualized_return_pct"))
        if a0 is not None and a1 is not None and (a1 < 0.0 or (a0 >= 12.0 and a1 < a0 * 0.4)):
            cons.append(
                {
                    "title": "后半段（近年区间）收益明显衰减",
                    "detail": f"前半段年化 {a0:+.2f}%，后半段降至 {a1:+.2f}%，需核查因子拥挤或市场结构变迁。",
                    "severity": "danger" if a1 < 0.0 else "warn",
                }
            )

    # 7) 全周期负收益或跑输主基准
    if ann_ret is not None and ann_ret <= 0.0:
        cons.append(
            {
                "title": "全周期绝对年化收益为负",
                "detail": f"扣费后全周期年化 {ann_ret:+.2f}%（累计 {_fmt_opt(total_ret, signed=True, suffix='%')}），尚未形成正收益期望。",
                "severity": "danger",
            }
        )
    elif isinstance(primary_benchmark, Mapping):
        pb_ex = _opt_float(primary_benchmark.get("excess_annualized_return_pct"))
        pb_name = str(primary_benchmark.get("name") or primary_benchmark.get("board_code") or "主基准")
        if pb_ex is not None and pb_ex < 0.0:
            cons.append(
                {
                    "title": f"全周期跑输主基准（{pb_name}）",
                    "detail": f"相对 {pb_name} 年化超额为 {pb_ex:+.2f}%，长期未能战胜基准指数。",
                    "severity": "warn",
                }
            )

    # 8) 未含退市股幸存者偏差
    if not has_delisted_stocks:
        cons.append(
            {
                "title": "样本池未含已退市标的（幸存者偏差）",
                "detail": "历史回测未纳入已退市股票，长周期收益率可能系统性偏乐观。",
                "severity": "warn",
            }
        )

    return {"pros": tuple(pros), "cons": tuple(cons)}


def _fmt_opt(val: float | None, *, digits: int = 2, signed: bool = False, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"{fmt.format(val)}{suffix}"


def run_backtest_attribution(
    *,
    raw_nav: Sequence[Mapping[str, Any]],
    raw_trades: Sequence[Mapping[str, Any]],
    explicit_init_cents: float | None,
    primary_benchmark: Mapping[str, Any] | None,
    benchmarks: Sequence[Mapping[str, Any]],
    benchmark_bars_by_code: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    aux_metadata: Mapping[str, Any] | None,
    overall_mdd_pct: float | None,
    ctx: SanitizeContext,
    classic_windows_spec: Sequence[Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """一次遍历完成单策略回测的波段归因、经典关口、市场三态、行业贡献与个股集中度体检。"""
    nav_points = extract_normalized_nav(raw_nav, explicit_init_cents)

    bench_names: dict[str, str] = {}
    for b in benchmarks:
        if isinstance(b, Mapping):
            code = str(b.get("board_code") or "").strip().upper()
            name = str(b.get("name") or "").strip()
            if code and name:
                bench_names[code] = name

    pb_code = (
        str(primary_benchmark.get("board_code") or "").strip().upper()
        if isinstance(primary_benchmark, Mapping)
        else ""
    )
    pref_codes = tuple(
        dict.fromkeys(
            c
            for c in (pb_code, "H00852.CSI", "H00300.CSI", "000852.SH", "000300.SH")
            if c
        )
    )
    primary_bench_series = pick_benchmark_series(
        benchmark_bars_by_code,
        preferred_codes=pref_codes,
        benchmark_names=bench_names,
    )

    aux = aux_metadata if isinstance(aux_metadata, Mapping) else {}
    raw_names = aux.get("stock_names") if isinstance(aux.get("stock_names"), Mapping) else {}
    stock_names = {str(k).strip().upper(): str(v).strip() for k, v in raw_names.items() if str(k).strip() and v}
    raw_fb_ind = (
        aux.get("stock_fallback_industry")
        if isinstance(aux.get("stock_fallback_industry"), Mapping)
        else {}
    )
    fallback_ind = {str(k).strip().upper(): str(v).strip() for k, v in raw_fb_ind.items() if str(k).strip() and v}
    raw_sw = aux.get("sw_industry") if isinstance(aux.get("sw_industry"), Mapping) else {}
    sw_by_sym: dict[str, Sequence[tuple[str, str | None, str, str]]] = {
        str(k).strip().upper(): v
        for k, v in raw_sw.items()
        if str(k).strip() and isinstance(v, Sequence)
    }
    has_industry_map = bool(sw_by_sym or fallback_ind)

    closed_trades = _extract_closed_trades(raw_trades, sw_by_sym, fallback_ind)

    dd_waves = compute_top_drawdown_waves(
        nav_points,
        closed_trades,
        primary_bench_series,
        has_industry_map=has_industry_map,
        stock_names=stock_names,
        ctx=ctx,
    )
    rally_waves = compute_top_rally_waves(
        nav_points,
        closed_trades,
        primary_bench_series,
        overall_mdd_pct=overall_mdd_pct,
        has_industry_map=has_industry_map,
        stock_names=stock_names,
        ctx=ctx,
    )
    classic_windows = compute_classic_history_windows(
        nav_points,
        primary_bench_series,
        windows=classic_windows_spec,
    )
    yearly_bench_returns = compute_yearly_benchmark_returns(nav_points, primary_bench_series)
    market_regime = compute_market_regime_breakdown(
        nav_points,
        benchmark_bars_by_code,
        benchmark_names=bench_names,
        preferred_codes=pref_codes,
    )
    ind_attr, stock_conc = compute_industry_and_stock_attribution(
        closed_trades,
        has_industry_map=has_industry_map,
        stock_names=stock_names,
        ctx=ctx,
    )

    return {
        "bench_series_name": sanitize_text(str(primary_bench_series["name"]), ctx) if primary_bench_series else None,
        "bench_series_code": sanitize_text(str(primary_bench_series["code"]), ctx) if primary_bench_series else None,
        "drawdown_waves": dd_waves,
        "rally_waves": rally_waves,
        "classic_windows": classic_windows,
        "yearly_bench_returns": yearly_bench_returns,
        "market_regime": market_regime,
        "industry_attribution": ind_attr,
        "stock_concentration": stock_conc,
        "bench_info": primary_bench_series,
    }
