"""纯标准库复权因子与除权参考价计算（扶摇 REST 与本地历史库共用）。"""

from __future__ import annotations

from typing import Any


def _as_float(value: Any) -> float:
    if value is None:
        return 0.0
    return float(value)


def apply_events(bars: list[dict[str, Any]], events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """按单只股票时间升序应用分红/送股/配股事件，生成相对后复权因子与复权涨跌幅。

    说明：`adj_factor` 为返回区间内的相对后复权因子（起始为 1.0），只有比值有意义。
    每根 K 线写入 `adj_factor`、`prev_close`（除权日为除权参考价，第一根为 None）与
    `pct_change`（按复权收盘价计算，百分比保留 4 位小数）。返回 `(处理后 K 线列表, 跳过事件数)`。
    """
    if not bars:
        return [], 0

    sorted_bars = sorted(bars, key=lambda item: str(item["trade_date"]))
    sorted_events = sorted(events, key=lambda item: str(item["ex_date"]))

    first_date = str(sorted_bars[0]["trade_date"])
    last_date = str(sorted_bars[-1]["trade_date"])

    skipped = 0
    pending_events: list[dict[str, Any]] = []
    for ev in sorted_events:
        ex_date = str(ev["ex_date"])
        if ex_date <= first_date:
            skipped += 1
            continue
        if ex_date > last_date:
            continue
        pending_events.append(ev)

    factor = 1.0
    ev_idx = 0
    last_close: float | None = None
    last_factor: float | None = None
    out: list[dict[str, Any]] = []

    for idx, raw_bar in enumerate(sorted_bars):
        bar = dict(raw_bar)
        bar_date = str(bar["trade_date"])

        while ev_idx < len(pending_events) and str(pending_events[ev_idx]["ex_date"]) <= bar_date:
            ev = pending_events[ev_idx]
            ev_idx += 1
            if idx == 0 or last_close is None or last_close <= 0:
                skipped += 1
                continue
            div = _as_float(ev.get("dividend_per_share"))
            bonus = _as_float(ev.get("per_share_bonus"))
            ar = _as_float(ev.get("allotment_ratio"))
            ap = _as_float(ev.get("allotment_price"))
            denom = 1.0 + bonus + ar
            ref = (last_close - div + ap * ar) / denom if denom > 0 else 0.0
            if ref <= 0:
                skipped += 1
                continue
            factor *= last_close / ref

        close_px = bar.get("close")
        prev_close: float | None = None
        pct_change: float | None = None
        if idx > 0 and last_close is not None and last_close > 0 and last_factor is not None:
            prev_close = last_close * last_factor / factor
            if close_px is not None and float(close_px) > 0:
                pct_change = round(((float(close_px) * factor) / (last_close * last_factor) - 1.0) * 100.0, 4)

        bar["adj_factor"] = factor
        bar["prev_close"] = prev_close
        bar["pct_change"] = pct_change
        out.append(bar)

        if close_px is not None and float(close_px) > 0:
            last_close = float(close_px)
            last_factor = factor

    return out, skipped
