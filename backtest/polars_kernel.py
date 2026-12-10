"""Polars 向量化量价因子面板计算、信号生成与 CSR 行情打包核（函数内惰性导入 polars）。"""

from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Mapping
import ctypes
from dataclasses import dataclass
from datetime import date, timedelta
import math
import time as time_mod
from typing import Any, Callable, Iterable, Sequence

from backtest.data_feed import (
    SW2014_START_DATE,
    SW2021_START_DATE,
    HistoryPanel,
    compute_pead_accel_columns,
    resolve_pit_sw_industry,
)
from backtest.rust_bridge import (
    CBufferedRebalanceConfig,
    CBufferedSignalInput,
    CCorpAction,
    COrderInput,
    COrderOutput,
    CSymbolMigration,
    KernelCorpActionSpec,
    KernelMarketData,
    KernelRunOutput,
    KernelSignalSpec,
    KernelSymbolMigrationSpec,
    LIMIT_EPS_MICRO,
    MAIN_LOT_SHARES,
    PENDING_SELL_RETRY_NOTE,
    PRICE_SCALE,
    REJECT_INSUFFICIENT_CASH,
    REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL,
    REJECT_LIMIT_DOWN,
    REJECT_NONE,
    REJECT_SUSPENDED,
    SIDE_BUY,
    SIDE_SELL,
    STAR_MIN_SHARES,
    _PyEngineState,
    _c_nav_to_point,
    _c_order_out_to_record,
    _compute_target_buy_shares,
    _fee_to_c,
    _pack_corp_actions,
    _pack_symbol_migrations,
    _resolve_backend,
    _round_div_half_up,
    run_buffered_rebalance_rust,
    to_micro,
    to_signed_micro,
)
from factors.preprocess import DEFAULT_MAD_N, DEFAULT_MAD_SCALE
from ledger.account import FeeConfig, validate_participation_pct

DEFAULT_MOMENTUM_LIQUID_PARAMS: dict[str, Any] = {
    "exclude_st": True,
    "exclude_bj": False,
    "min_price": 3.0,
    "min_amount_mean_20d": 100_000_000.0,
    "min_ret_20d": 5.0,
    "max_ret_20d": 35.0,
    "min_ma20_bias": 0.0,
    "max_ma20_bias": 10.0,
    "max_positions": 5,
    "single_weight_pct": 20.0,
    "max_gap_up_pct": 3.0,
    "stop_loss_pct": -6.0,
    "take_profit_pct": 15.0,
}


def compute_price_volume_panel(
    bars_df: Any,
    *,
    extra_exprs: Sequence[Any] | None = None,
) -> Any:
    """使用 Polars 批量计算多年全市场全局后复权量价因子面板（严禁前复权与静默填零）。

    输入 `bars_df` 须含 `symbol, trade_date, open, high, low, close, prev_close, volume, amount, adj_factor, adj_close, suspended`。
    所有滚动窗口均严格使用 `min_samples=window`，预热不足或存在缺失时保留 `null`。
    """
    import polars as pl

    if bars_df is None or bars_df.height == 0:
        return bars_df

    df = bars_df.sort(["symbol", "trade_date"])
    if "adj_close" not in df.columns:
        df = df.with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))

    adj_c = pl.col("adj_close")
    amt = pl.col("amount")
    vol = pl.col("volume")

    # 仅基于严格历史及当日后复权价计算滚动量价因子（零未来函数；分步避免嵌套 over）
    df = (
        df.with_columns(
            (pl.col("high") * pl.col("adj_factor")).alias("_adj_high"),
            vol.shift(1).over("symbol").alias("_prev_vol"),
            (
                pl.when(adj_c.is_not_null() & (adj_c.shift(5).over("symbol") > 0))
                .then((adj_c / adj_c.shift(5).over("symbol") - 1.0) * 100.0)
                .otherwise(None)
                .alias("ret_5d")
            ),
            (
                pl.when(adj_c.is_not_null() & (adj_c.shift(20).over("symbol") > 0))
                .then((adj_c / adj_c.shift(20).over("symbol") - 1.0) * 100.0)
                .otherwise(None)
                .alias("ret_20d")
            ),
            (
                pl.when(
                    adj_c.is_not_null()
                    & adj_c.shift(21).over("symbol").is_not_null()
                    & (adj_c.shift(252).over("symbol") > 0)
                )
                .then((adj_c.shift(21).over("symbol") / adj_c.shift(252).over("symbol") - 1.0) * 100.0)
                .otherwise(None)
                .alias("momentum_12_1")
            ),
            adj_c.rolling_mean(window_size=10, min_samples=10).over("symbol").alias("_ma10_adj"),
            adj_c.rolling_mean(window_size=20, min_samples=20).over("symbol").alias("_ma20_adj"),
            adj_c.rolling_mean(window_size=60, min_samples=60).over("symbol").alias("_ma60_adj"),
            amt.rolling_mean(window_size=20, min_samples=20).over("symbol").alias("amount_mean_20d"),
            (
                pl.when(adj_c.is_not_null() & (adj_c.shift(1).over("symbol") > 0))
                .then(adj_c / adj_c.shift(1).over("symbol") - 1.0)
                .otherwise(None)
                .alias("_daily_ret")
            ),
        )
        .with_columns(
            pl.col("_prev_vol").rolling_mean(window_size=5, min_samples=5).over("symbol").alias("_vol_ma5_prev"),
            pl.col("_adj_high").rolling_max(window_size=10, min_samples=10).over("symbol").alias("_high10_adj"),
        )
        .with_columns(
            (
                pl.when(adj_c.is_not_null() & (pl.col("_ma10_adj") > 0))
                .then((adj_c / pl.col("_ma10_adj") - 1.0) * 100.0)
                .otherwise(None)
                .alias("ma10_bias")
            ),
            (
                pl.when(adj_c.is_not_null() & (pl.col("_ma20_adj") > 0))
                .then((adj_c / pl.col("_ma20_adj") - 1.0) * 100.0)
                .otherwise(None)
                .alias("ma20_bias")
            ),
            (
                pl.when(adj_c.is_not_null() & (pl.col("_ma60_adj") > 0))
                .then((adj_c / pl.col("_ma60_adj") - 1.0) * 100.0)
                .otherwise(None)
                .alias("ma60_bias")
            ),
            (
                pl.col("_daily_ret").rolling_std(window_size=20, min_samples=20).over("symbol") * 100.0
            ).alias("volatility_20d"),
            (
                pl.when(vol.is_not_null() & (pl.col("_vol_ma5_prev") > 0))
                .then(vol / pl.col("_vol_ma5_prev"))
                .otherwise(None)
                .alias("volume_ratio_5d")
            ),
            (
                pl.when(adj_c.is_not_null() & (pl.col("_high10_adj") > 0))
                .then((adj_c / pl.col("_high10_adj") - 1.0) * 100.0)
                .otherwise(None)
                .alias("pullback_high_10d")
            ),
        )
        .drop(
            [
                "_adj_high",
                "_prev_vol",
                "_ma10_adj",
                "_ma20_adj",
                "_ma60_adj",
                "_daily_ret",
                "_vol_ma5_prev",
                "_high10_adj",
            ]
        )
    )

    if extra_exprs:
        df = df.with_columns(list(extra_exprs))
    return df


_FIN_TTM_COLS = (
    "deducted_profit_ttm",
    "net_profit_attr_p_ttm",
    "revenue_ttm",
    "ocf_ttm",
    "roe_ttm",
    "revenue_yoy",
    "earnings_cash_content_ttm",
    "prev_deducted_profit_ttm",
    "prev_revenue_yoy",
    "prev_roe_ttm",
    "prev_earnings_cash_content_ttm",
    # 历史向后兼容衍生字段（回测核禁止再新增带截尾阈值的衍生因子列）
    "pead_profit_accel",
    "pead_rev_accel",
)
_FIN_STR_TTM_COLS = ("prev_report_period",)
_FIN_ALL_STR_COLS = (
    "report_period",
    "ann_date",
    "public_date",
    "effective_date",
    "ttm_effective_date",
    "prev_report_period",
)
_FIN_ALL_VALUE_COLS = (
    "report_period",
    "ann_date",
    "public_date",
    "effective_date",
    "ttm_effective_date",
    "prev_report_period",
    *_FIN_TTM_COLS,
    "equity_attr_p",
    "debt_to_assets",
)


def join_pit_financial_events(panel_df: Any, fin_events_df: Any) -> Any:
    """在 Polars 中对事件型 PIT 财报表做严格因果 `join_asof`（与 PITMemoryFetcher 零偏差）。

    守卫与分层边界：
    - 仅保留单调推进的最新 `report_period` 状态，防止旧报告期更正覆盖已披露的新一期财报；
    - 强制 `ann_date < trade_date` 且 `effective_date <= trade_date`；
    - 仅当 `ttm_effective_date <= trade_date` 时释放本期 TTM 与无偏原始跨期字段（`prev_report_period`、
      `prev_deducted_profit_ttm`、`prev_revenue_yoy`、`prev_roe_ttm`、`prev_earnings_cash_content_ttm`）
      以及历史向后兼容衍生列（`pead_profit_accel` / `pead_rev_accel`），基期未就绪保持 `null`；
    - 回测核只提供无偏原始基础列，禁止再硬编码新的因子级截尾公式或策略口径；
    - 若面板已含 `total_mv`，顺带向量化计算 `deducted_ep_ttm = deducted_profit_ttm / total_mv * 100`。
    """
    import polars as pl

    if panel_df is None or panel_df.height == 0:
        return panel_df
    if fin_events_df is None or fin_events_df.height == 0:
        out = panel_df.with_columns(
            [
                pl.lit(None, dtype=pl.String).alias(c)
                if c in _FIN_ALL_STR_COLS
                else pl.lit(None, dtype=pl.Float64).alias(c)
                for c in _FIN_ALL_VALUE_COLS
                if c not in panel_df.columns
            ]
        )
        if "total_mv" in out.columns and "deducted_ep_ttm" not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias("deducted_ep_ttm"))
        return out

    # 1. 构造与 PITMemoryFetcher 同口径的单调最新报告期事件序列（32万行约 0.2s）
    ev = fin_events_df
    if "public_date" not in ev.columns:
        ev = ev.with_columns(pl.col("ann_date").cast(pl.String).alias("public_date"))
    if "effective_date" not in ev.columns:
        ev = ev.with_columns(
            (pl.col("ann_date").cast(pl.String).str.to_date("%Y-%m-%d") + pl.duration(days=1))
            .dt.strftime("%Y-%m-%d")
            .alias("effective_date")
        )
    if "ttm_effective_date" not in ev.columns:
        ev = ev.with_columns(pl.col("effective_date").cast(pl.String).alias("ttm_effective_date"))

    def _clean_str_col(col_name: str) -> Any:
        if col_name not in ev.columns:
            return pl.lit(None, dtype=pl.String).alias(col_name)
        s_col = pl.col(col_name).cast(pl.String).str.strip_chars()
        return pl.when(s_col.is_not_null() & (s_col.str.len_chars() > 0)).then(s_col).otherwise(None).alias(col_name)

    base_input_cols = (
        "report_period",
        "ann_date",
        "public_date",
        "effective_date",
        "ttm_effective_date",
        "deducted_profit_ttm",
        "net_profit_attr_p_ttm",
        "revenue_ttm",
        "ocf_ttm",
        "roe_ttm",
        "revenue_yoy",
        "earnings_cash_content_ttm",
        "equity_attr_p",
        "debt_to_assets",
    )
    select_exprs: list[Any] = [pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol")]
    for c in base_input_cols:
        if c in _FIN_ALL_STR_COLS:
            select_exprs.append(_clean_str_col(c))
        else:
            select_exprs.append(
                pl.col(c).cast(pl.Float64).alias(c) if c in ev.columns else pl.lit(None, dtype=pl.Float64).alias(c)
            )
    ev = (
        ev.select(select_exprs)
        .with_columns(pl.coalesce([pl.col("ann_date"), pl.col("public_date")]).alias("ann_date"))
        .filter(pl.col("symbol").is_not_null() & (pl.col("symbol").str.len_chars() > 0) & pl.col("ann_date").is_not_null())
    )
    # 保证 effective_date 严格晚于 max(ann_date, public_date)
    ev = (
        ev.with_columns(
            pl.max_horizontal(
                [pl.col("ann_date"), pl.coalesce([pl.col("public_date"), pl.col("ann_date")])]
            ).alias("_min_ann"),
        )
        .with_columns(
            pl.when(pl.col("effective_date").is_null() | (pl.col("effective_date") <= pl.col("_min_ann")))
            .then(
                (pl.col("_min_ann").str.to_date("%Y-%m-%d") + pl.duration(days=1)).dt.strftime("%Y-%m-%d")
            )
            .otherwise(pl.col("effective_date"))
            .alias("effective_date"),
            pl.col("_min_ann").alias("ann_date"),
        )
        .drop("_min_ann")
        .sort(["symbol", "effective_date", "report_period", "ann_date"])
        # 按符号累计最大 report_period，过滤迟到旧报告期更正不倒退最新报告期
        .with_columns(
            pl.col("report_period").fill_null("").cum_max().over("symbol").alias("_cum_max_rp")
        )
        .filter(pl.col("report_period").fill_null("") >= pl.col("_cum_max_rp"))
        .drop("_cum_max_rp")
        .unique(subset=["symbol", "effective_date"], keep="last", maintain_order=True)
    )
    ev = (
        compute_pead_accel_columns(ev)
        .with_columns(pl.col("effective_date").str.to_date("%Y-%m-%d").alias("_eff_dt"))
        .sort(["_eff_dt", "symbol"])
    )

    drop_existing = [c for c in _FIN_ALL_VALUE_COLS if c in panel_df.columns]
    left = panel_df.drop(drop_existing) if drop_existing else panel_df
    left = left.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_td_dt")).sort(
        ["_td_dt", "symbol"]
    )

    joined = left.join_asof(
        ev,
        left_on="_td_dt",
        right_on="_eff_dt",
        by="symbol",
        strategy="backward",
        check_sortedness=False,
    )

    valid_pit = (
        pl.col("ann_date").is_not_null()
        & (pl.col("ann_date") < pl.col("trade_date"))
        & (pl.col("public_date").is_null() | (pl.col("public_date") < pl.col("trade_date")))
    )
    ttm_ready = (
        valid_pit
        & pl.col("ttm_effective_date").is_not_null()
        & (pl.col("ttm_effective_date").str.len_chars() > 0)
        & (pl.col("ttm_effective_date") <= pl.col("trade_date"))
    )

    clean_exprs: list[Any] = []
    for c in _FIN_ALL_VALUE_COLS:
        if c in _FIN_TTM_COLS or c in _FIN_STR_TTM_COLS:
            clean_exprs.append(pl.when(ttm_ready).then(pl.col(c)).otherwise(None).alias(c))
        else:
            clean_exprs.append(pl.when(valid_pit).then(pl.col(c)).otherwise(None).alias(c))

    out = joined.with_columns(clean_exprs).drop(["_td_dt", "_eff_dt"])
    if "total_mv" in out.columns:
        out = out.with_columns(
            pl.when(
                pl.col("deducted_profit_ttm").is_not_null()
                & pl.col("total_mv").is_not_null()
                & (pl.col("total_mv") > 0)
            )
            .then((pl.col("deducted_profit_ttm") / pl.col("total_mv")) * 100.0)
            .otherwise(None)
            .alias("deducted_ep_ttm")
        )
    return out.sort(["symbol", "trade_date"])


def join_pit_stock_st(panel_df: Any, st_df: Any) -> Any:
    """在 Polars 中按历史生效区间 `start_date <= trade_date <= end_date` 挂载真实名称与 ST/退市期标记。"""
    import polars as pl

    if panel_df is None or panel_df.height == 0:
        return panel_df
    if st_df is None or st_df.height == 0:
        return panel_df.with_columns(
            pl.lit(None, dtype=pl.String).alias("pit_name"),
            pl.lit(False, dtype=pl.Boolean).alias("is_st"),
            pl.lit(False, dtype=pl.Boolean).alias("is_delisting_period"),
            pl.lit(False, dtype=pl.Boolean).alias("is_risk_warning"),
        )

    st_clean = (
        st_df.select(
            [
                pl.col("symbol").cast(pl.String),
                pl.col("name").cast(pl.String).alias("_st_name"),
                pl.col("start_date").cast(pl.String).str.to_date("%Y-%m-%d").alias("_st_start_dt"),
                pl.col("end_date").cast(pl.String).str.to_date("%Y-%m-%d").alias("_st_end_dt"),
                pl.col("is_st").cast(pl.Boolean).fill_null(False).alias("_st_is_st"),
                pl.col("is_delisting_period").cast(pl.Boolean).fill_null(False).alias("_st_is_del"),
                pl.col("is_risk_warning").cast(pl.Boolean).fill_null(False).alias("_st_is_rw"),
            ]
        )
        .filter(pl.col("symbol").is_not_null() & pl.col("_st_start_dt").is_not_null())
        .unique(subset=["symbol", "_st_start_dt"], keep="last")
        .sort(["_st_start_dt", "symbol"])
    )

    drop_cols = [c for c in ("pit_name", "is_st", "is_delisting_period", "is_risk_warning") if c in panel_df.columns]
    left = panel_df.drop(drop_cols) if drop_cols else panel_df
    left = left.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_td_dt")).sort(
        ["_td_dt", "symbol"]
    )
    active = pl.col("_st_start_dt").is_not_null() & (
        pl.col("_st_end_dt").is_null() | (pl.col("_td_dt") <= pl.col("_st_end_dt"))
    )
    out = (
        left.join_asof(
            st_clean,
            left_on="_td_dt",
            right_on="_st_start_dt",
            by="symbol",
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(
            pl.when(active).then(pl.col("_st_name")).otherwise(None).alias("pit_name"),
            pl.when(active).then(pl.col("_st_is_st")).otherwise(False).alias("is_st"),
            pl.when(active).then(pl.col("_st_is_del")).otherwise(False).alias("is_delisting_period"),
            pl.when(active).then(pl.col("_st_is_rw")).otherwise(False).alias("is_risk_warning"),
        )
        .drop(["_td_dt", "_st_start_dt", "_st_end_dt", "_st_name", "_st_is_st", "_st_is_del", "_st_is_rw"])
        .sort(["symbol", "trade_date"])
    )
    return out


def join_pit_sw_industry(panel_df: Any, sw_df: Any) -> Any:
    """在 Polars 中按严格 PIT 区间与 SW2014/SW2021 版本门禁挂载每日申万一级行业（与 PITMemoryFetcher 完全同口径）。"""
    import polars as pl

    if panel_df is None or panel_df.height == 0:
        return panel_df
    if sw_df is None or sw_df.height == 0:
        return panel_df.with_columns(
            pl.lit(None, dtype=pl.String).alias("sw_industry_code"),
            pl.lit(None, dtype=pl.String).alias("sw_industry_name"),
        )

    by_sym: dict[str, list[tuple[str, str | None, str, str]]] = {}
    for row in sw_df.iter_rows(named=True):
        sym = row.get("symbol")
        in_d = row.get("in_date")
        code = row.get("industry_code")
        if not sym or not in_d or not code:
            continue
        out_raw = row.get("out_date")
        out_d = str(out_raw) if out_raw is not None and str(out_raw).strip() else None
        by_sym.setdefault(str(sym), []).append(
            (str(in_d), out_d, str(code).strip().upper(), str(row.get("industry_name") or "").strip())
        )

    # 将每只标的的申万区间按所有边界点（含版本门禁切换日）拆分为互不重叠的唯一生效分段
    seg_rows: list[dict[str, Any]] = []
    for sym, entries in by_sym.items():
        pts: set[str] = {SW2014_START_DATE, SW2021_START_DATE}
        for in_d, out_d, _, _ in entries:
            pts.add(in_d)
            if out_d is not None:
                try:
                    pts.add((date.fromisoformat(out_d) + timedelta(days=1)).isoformat())
                except ValueError:
                    pass
        sorted_pts = sorted(pts)
        prev_code: str | None = None
        prev_name: str | None = None
        prev_active = False
        for i, seg_start in enumerate(sorted_pts):
            matched = resolve_pit_sw_industry(entries, seg_start)
            cur_code = matched[0] if matched is not None else None
            cur_name = matched[1] if matched is not None else None
            cur_active = matched is not None
            if cur_active == prev_active and cur_code == prev_code and cur_name == prev_name:
                continue
            seg_rows.append(
                {
                    "symbol": sym,
                    "_seg_start": seg_start,
                    "sw_industry_code": cur_code,
                    "sw_industry_name": cur_name,
                }
            )
            prev_active, prev_code, prev_name = cur_active, cur_code, cur_name

    if not seg_rows:
        return panel_df.with_columns(
            pl.lit(None, dtype=pl.String).alias("sw_industry_code"),
            pl.lit(None, dtype=pl.String).alias("sw_industry_name"),
        )

    seg_df = (
        pl.DataFrame(
            seg_rows,
            schema={
                "symbol": pl.String,
                "_seg_start": pl.String,
                "sw_industry_code": pl.String,
                "sw_industry_name": pl.String,
            },
        )
        .with_columns(pl.col("_seg_start").str.to_date("%Y-%m-%d").alias("_seg_dt"))
        .drop("_seg_start")
        .sort(["_seg_dt", "symbol"])
    )

    drop_cols = [c for c in ("sw_industry_code", "sw_industry_name") if c in panel_df.columns]
    left = panel_df.drop(drop_cols) if drop_cols else panel_df
    left = left.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_td_dt")).sort(
        ["_td_dt", "symbol"]
    )
    return (
        left.join_asof(
            seg_df,
            left_on="_td_dt",
            right_on="_seg_dt",
            by="symbol",
            strategy="backward",
            check_sortedness=False,
        )
        .drop(["_td_dt", "_seg_dt"])
        .sort(["symbol", "trade_date"])
    )


def _norm_panel_syms_and_bounds(panel_df: Any) -> tuple[list[str], str, str]:
    syms = sorted({str(s) for s in panel_df["symbol"].unique().to_list() if s})
    min_td = str(panel_df["trade_date"].min())
    max_td = str(panel_df["trade_date"].max())
    return syms, min_td, max_td


def _panel_tds_by_symbol(panel_df: Any, target_syms: set[str]) -> dict[str, list[str]]:
    import polars as pl

    sub = (
        panel_df.filter(pl.col("symbol").is_in(list(target_syms)))
        .select(["symbol", "trade_date"])
        .unique()
        .sort(["symbol", "trade_date"])
    )
    out: dict[str, list[str]] = {}
    for sym, td in sub.iter_rows():
        out.setdefault(str(sym), []).append(str(td))
    return out


def join_pit_shareholder_count(
    panel_df: Any,
    sc_df: Any,
    *,
    lookback_days: int = 400,
) -> Any:
    """在 Polars 中严格按 `ann_date < trade_date` 及回看上限挂载 PIT 股东户数及环比变化率（绝不填零）。"""
    import polars as pl

    target_cols = ("holder_num", "prev_holder_num", "holder_num_change_pct")
    if panel_df is None or panel_df.height == 0:
        return panel_df
    if sc_df is None or sc_df.height == 0:
        return panel_df.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in target_cols if c not in panel_df.columns])

    syms, _, max_td = _norm_panel_syms_and_bounds(panel_df)
    sc_sub = (
        sc_df.filter(
            pl.col("symbol").is_in(syms)
            & pl.col("ann_date").is_not_null()
            & pl.col("end_date").is_not_null()
            & (pl.col("ann_date").cast(pl.String) < max_td)
        )
        .select(
            [
                pl.col("symbol").cast(pl.String).alias("symbol"),
                pl.col("ann_date").cast(pl.String).alias("ann_date"),
                pl.col("end_date").cast(pl.String).alias("end_date"),
                pl.col("holder_num").cast(pl.Float64).alias("holder_num"),
            ]
        )
        .sort(["symbol", "ann_date", "end_date"])
    )
    if sc_sub.height == 0:
        drop_c = [c for c in target_cols if c in panel_df.columns]
        base = panel_df.drop(drop_c) if drop_c else panel_df
        return base.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in target_cols])

    ev_rows: list[tuple[str, str, str, str | None, float | None, float | None, float | None]] = []
    cur_sym: str | None = None
    by_end: dict[str, tuple[str, float | None]] = {}
    cur_ann: str = ""

    def _flush_ann(sym_s: str, ann_s: str) -> None:
        if not by_end:
            return
        periods = sorted(((e, a, n) for e, (a, n) in by_end.items()), key=lambda x: (x[0], x[1]))
        _, latest_ann, latest_num = periods[-1]
        if len(periods) >= 2:
            _, prev_ann, prev_num = periods[-2]
            eff_prev_ann: str | None = prev_ann
        else:
            prev_num = None
            eff_prev_ann = None
        chg: float | None = None
        if latest_num is not None and prev_num is not None and prev_num > 0.0:
            chg = round(((latest_num - prev_num) / prev_num) * 100.0, 4)
        eff_d = (date.fromisoformat(ann_s) + timedelta(days=1)).isoformat()
        ev_rows.append((sym_s, eff_d, latest_ann, eff_prev_ann, latest_num, prev_num, chg))

    for sym_v, ann_v, end_v, num_v in sc_sub.iter_rows():
        sym_s, ann_s, end_s = str(sym_v), str(ann_v), str(end_v)
        if sym_s != cur_sym:
            if cur_sym is not None and cur_ann:
                _flush_ann(cur_sym, cur_ann)
            cur_sym = sym_s
            cur_ann = ann_s
            by_end = {}
        elif ann_s != cur_ann:
            if cur_ann:
                _flush_ann(sym_s, cur_ann)
            cur_ann = ann_s
        prev_e = by_end.get(end_s)
        if prev_e is None or ann_s > prev_e[0] or (ann_s == prev_e[0] and num_v is not None):
            by_end[end_s] = (ann_s, float(num_v) if num_v is not None else None)
    if cur_sym is not None and cur_ann:
        _flush_ann(cur_sym, cur_ann)

    if not ev_rows:
        drop_c = [c for c in target_cols if c in panel_df.columns]
        base = panel_df.drop(drop_c) if drop_c else panel_df
        return base.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in target_cols])

    ev_df = (
        pl.DataFrame(
            ev_rows,
            schema={
                "symbol": pl.String,
                "_eff_d": pl.String,
                "_sc_ann": pl.String,
                "_sc_prev_ann": pl.String,
                "holder_num": pl.Float64,
                "prev_holder_num": pl.Float64,
                "holder_num_change_pct": pl.Float64,
            },
            orient="row",
        )
        .with_columns(
            pl.col("_eff_d").str.to_date("%Y-%m-%d").alias("_eff_dt"),
            pl.col("_sc_ann").str.to_date("%Y-%m-%d").alias("_ann_dt"),
            pl.col("_sc_prev_ann").str.to_date("%Y-%m-%d").alias("_prev_ann_dt"),
        )
        .drop(["_eff_d", "_sc_ann", "_sc_prev_ann"])
        .sort(["_eff_dt", "symbol"])
    )

    drop_c = [c for c in target_cols if c in panel_df.columns]
    left = panel_df.drop(drop_c) if drop_c else panel_df
    left = left.with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_td_dt")).sort(["_td_dt", "symbol"])

    lb = max(1, int(lookback_days))
    joined = left.join_asof(
        ev_df, left_on="_td_dt", right_on="_eff_dt", by="symbol", strategy="backward", check_sortedness=False
    )
    latest_ok = pl.col("_ann_dt").is_not_null() & ((pl.col("_td_dt") - pl.col("_ann_dt")).dt.total_days() <= lb)
    prev_ok = (
        latest_ok
        & pl.col("_prev_ann_dt").is_not_null()
        & ((pl.col("_td_dt") - pl.col("_prev_ann_dt")).dt.total_days() <= lb)
    )
    return (
        joined.with_columns(
            pl.when(latest_ok).then(pl.col("holder_num")).otherwise(None).alias("holder_num"),
            pl.when(prev_ok).then(pl.col("prev_holder_num")).otherwise(None).alias("prev_holder_num"),
            pl.when(prev_ok).then(pl.col("holder_num_change_pct")).otherwise(None).alias("holder_num_change_pct"),
        )
        .drop(["_td_dt", "_eff_dt", "_ann_dt", "_prev_ann_dt"])
        .sort(["symbol", "trade_date"])
    )


def join_pit_top10_holders(
    panel_df: Any,
    top10_df: Any,
    *,
    scope: str = "float",
) -> Any:
    """严格按 `ann_date < trade_date` 及季度报告期窗口挂载 PIT 前十大股东指标（与 PITMemoryFetcher 同口径）。"""
    import polars as pl

    target_cols = (
        "top10_float_ratio",
        "top10_hold_ratio",
        "top10_float_ratio_change",
        "top10_hold_shares",
        "top10_hold_change_shares",
    )
    if panel_df is None or panel_df.height == 0:
        return panel_df
    if top10_df is None or top10_df.height == 0:
        return panel_df.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in target_cols if c not in panel_df.columns])

    syms, _, max_td = _norm_panel_syms_and_bounds(panel_df)
    sc_val = str(scope or "float").strip().lower()
    sub = (
        top10_df.filter(
            (pl.col("scope").cast(pl.String).str.strip_chars().str.to_lowercase() == sc_val)
            & pl.col("symbol").is_in(syms)
            & pl.col("ann_date").is_not_null()
            & pl.col("end_date").is_not_null()
            & (pl.col("ann_date").cast(pl.String) < max_td)
        )
        .select(
            [
                pl.col("symbol").cast(pl.String).alias("symbol"),
                pl.col("ann_date").cast(pl.String).alias("ann_date"),
                pl.col("end_date").cast(pl.String).alias("end_date"),
                pl.col("top10_float_ratio").cast(pl.Float64).alias("top10_float_ratio"),
                pl.col("top10_hold_ratio").cast(pl.Float64).alias("top10_hold_ratio"),
                pl.col("top10_hold_shares").cast(pl.Float64).alias("top10_hold_shares"),
                pl.col("top10_hold_change_shares").cast(pl.Float64).alias("top10_hold_change_shares"),
            ]
        )
        .sort(["symbol", "ann_date", "end_date"])
    )
    if sub.height == 0:
        drop_c = [c for c in target_cols if c in panel_df.columns]
        base = panel_df.drop(drop_c) if drop_c else panel_df
        return base.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in target_cols])

    by_sym_entries: dict[str, list[tuple[str, str, float | None, float | None, float | None, float | None]]] = {}
    for sym_v, ann_v, end_v, fr, hr, hs, hcs in sub.iter_rows():
        by_sym_entries.setdefault(str(sym_v), []).append(
            (str(ann_v), str(end_v), fr, hr, hs, hcs)
        )

    sym_tds = _panel_tds_by_symbol(panel_df, set(by_sym_entries))
    ym_periods_cache: dict[tuple[int, int], tuple[str, ...]] = {}

    def _periods_for_td(td_iso: str) -> set[str]:
        y = int(td_iso[:4])
        m = int(td_iso[5:7])
        ym = (y, m)
        raw = ym_periods_cache.get(ym)
        if raw is None:
            if m <= 4:
                raw = (f"{y}-03-31", f"{y - 1}-12-31", f"{y - 1}-09-30", f"{y - 1}-06-30")
            elif m <= 8:
                raw = (f"{y}-06-30", f"{y}-03-31", f"{y - 1}-12-31", f"{y - 1}-09-30")
            else:
                raw = (f"{y}-09-30", f"{y}-06-30", f"{y}-03-31", f"{y - 1}-12-31")
            ym_periods_cache[ym] = raw
        return {p for p in raw if p <= td_iso}

    out_rows: list[tuple[str, str, float | None, float | None, float | None, float | None, float | None]] = []
    for sym, tds in sym_tds.items():
        entries = by_sym_entries[sym]
        idx = 0
        n_ent = len(entries)
        by_end: dict[str, tuple[str, str, float | None, float | None, float | None, float | None]] = {}
        for td in tds:
            while idx < n_ent and entries[idx][0] < td:
                ent = entries[idx]
                prev_it = by_end.get(ent[1])
                if prev_it is None or ent[0] >= prev_it[0]:
                    by_end[ent[1]] = ent
                idx += 1
            if not by_end:
                continue
            allowed = _periods_for_td(td)
            matched = [v for e_d, v in by_end.items() if e_d in allowed]
            if not matched:
                continue
            matched.sort(key=lambda x: (x[1], x[0]))
            latest = matched[-1]
            prev = matched[-2] if len(matched) >= 2 else None
            chg = (
                round(latest[2] - prev[2], 4)
                if (prev is not None and latest[2] is not None and prev[2] is not None)
                else None
            )
            out_rows.append((sym, td, latest[2], latest[3], chg, latest[4], latest[5]))

    drop_c = [c for c in target_cols if c in panel_df.columns]
    base = panel_df.drop(drop_c) if drop_c else panel_df
    if not out_rows:
        return base.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in target_cols])
    res_df = pl.DataFrame(
        out_rows,
        schema={
            "symbol": pl.String,
            "trade_date": pl.String,
            "top10_float_ratio": pl.Float64,
            "top10_hold_ratio": pl.Float64,
            "top10_float_ratio_change": pl.Float64,
            "top10_hold_shares": pl.Float64,
            "top10_hold_change_shares": pl.Float64,
        },
        orient="row",
    )
    return base.join(res_df, on=["symbol", "trade_date"], how="left").sort(["symbol", "trade_date"])


def join_pit_holder_trade(
    panel_df: Any,
    ht_df: Any,
    *,
    window_days: int = 90,
) -> Any:
    """严格按 `ann_date in [td - window_days, td - 1d]` 聚合重要股东净增减持（覆盖期内无事件返回 0.0）。"""
    import polars as pl

    target_cols = ("holder_net_trade_shares_90d", "holder_net_trade_ratio_90d", "holder_trade_event_count")
    if panel_df is None or panel_df.height == 0:
        return panel_df
    if ht_df is None or ht_df.height == 0:
        return panel_df.with_columns(
            [
                pl.lit(None, dtype=pl.Int64 if c == "holder_trade_event_count" else pl.Float64).alias(c)
                for c in target_cols
                if c not in panel_df.columns
            ]
        )

    syms, min_td, max_td = _norm_panel_syms_and_bounds(panel_df)
    eff_win = max(1, int(window_days))
    min_ann_bound = (date.fromisoformat(min_td) - timedelta(days=eff_win)).isoformat()
    bounds_df = ht_df.filter(pl.col("ann_date").is_not_null()).select(
        [
            pl.col("ann_date").cast(pl.String).min().alias("min_a"),
            pl.col("ann_date").cast(pl.String).max().alias("max_a"),
        ]
    )
    min_a = bounds_df["min_a"][0]
    max_a = bounds_df["max_a"][0]
    if min_a is None or max_a is None:
        drop_c = [c for c in target_cols if c in panel_df.columns]
        base = panel_df.drop(drop_c) if drop_c else panel_df
        return base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("holder_net_trade_shares_90d"),
            pl.lit(None, dtype=pl.Float64).alias("holder_net_trade_ratio_90d"),
            pl.lit(None, dtype=pl.Int64).alias("holder_trade_event_count"),
        )
    cov_start = (date.fromisoformat(str(min_a)) + timedelta(days=1)).isoformat()
    cov_end = (date.fromisoformat(str(max_a)) + timedelta(days=1)).isoformat()

    sub = (
        ht_df.filter(
            pl.col("symbol").is_in(syms)
            & pl.col("ann_date").is_not_null()
            & (pl.col("ann_date").cast(pl.String) >= min_ann_bound)
            & (pl.col("ann_date").cast(pl.String) < max_td)
        )
        .select(
            [
                pl.col("symbol").cast(pl.String).alias("symbol"),
                pl.col("ann_date").cast(pl.String).alias("ann_date"),
                pl.col("in_de").cast(pl.String).alias("in_de"),
                pl.col("change_vol").cast(pl.Float64).alias("change_vol"),
                pl.col("change_ratio").cast(pl.Float64).alias("change_ratio"),
            ]
        )
        .sort(["symbol", "ann_date"])
    )

    by_sym_ev: dict[str, list[tuple[str, float | None, float | None]]] = {}
    for sym_v, ann_v, dir_v, vol_v, rat_v in sub.iter_rows():
        d_u = str(dir_v or "").strip().upper()
        if d_u == "IN":
            sgn = 1.0
        elif d_u == "DE":
            sgn = -1.0
        else:
            continue
        sv = sgn * abs(float(vol_v)) if vol_v is not None else None
        sr = sgn * abs(float(rat_v)) if rat_v is not None else None
        by_sym_ev.setdefault(str(sym_v), []).append((str(ann_v), sv, sr))

    sym_tds = _panel_tds_by_symbol(panel_df, set(by_sym_ev))
    all_tds = sorted({td for tds in sym_tds.values() for td in tds})
    win_start_by_td = {
        td: (date.fromisoformat(td) - timedelta(days=eff_win)).isoformat() for td in all_tds
    }

    ev_out: list[tuple[str, str, float | None, float | None, int]] = []
    for sym, tds in sym_tds.items():
        evs = by_sym_ev[sym]
        n_ev = len(evs)
        lo = 0
        hi = 0
        vol_sum = 0.0
        rat_sum = 0.0
        vol_miss = 0
        rat_miss = 0
        cnt = 0
        for td in tds:
            ws = win_start_by_td[td]
            while hi < n_ev and evs[hi][0] < td:
                _, sv, sr = evs[hi]
                cnt += 1
                if sv is None:
                    vol_miss += 1
                else:
                    vol_sum += sv
                if sr is None:
                    rat_miss += 1
                else:
                    rat_sum += sr
                hi += 1
            while lo < hi and evs[lo][0] < ws:
                _, sv, sr = evs[lo]
                cnt -= 1
                if sv is None:
                    vol_miss -= 1
                else:
                    vol_sum -= sv
                if sr is None:
                    rat_miss -= 1
                else:
                    rat_sum -= sr
                lo += 1
            if cnt > 0:
                ev_out.append(
                    (
                        sym,
                        td,
                        None if vol_miss > 0 else round(vol_sum, 2),
                        None if rat_miss > 0 else round(rat_sum, 4),
                        cnt,
                    )
                )

    drop_c = [c for c in target_cols if c in panel_df.columns]
    base = panel_df.drop(drop_c) if drop_c else panel_df
    if ev_out:
        ev_df = pl.DataFrame(
            ev_out,
            schema={
                "symbol": pl.String,
                "trade_date": pl.String,
                "_ht_vol": pl.Float64,
                "_ht_rat": pl.Float64,
                "_ht_cnt": pl.Int64,
            },
            orient="row",
        )
        joined = base.join(ev_df, on=["symbol", "trade_date"], how="left")
    else:
        joined = base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("_ht_vol"),
            pl.lit(None, dtype=pl.Float64).alias("_ht_rat"),
            pl.lit(None, dtype=pl.Int64).alias("_ht_cnt"),
        )

    in_cov = (pl.col("trade_date") >= cov_start) & (pl.col("trade_date") <= cov_end)
    has_ev = pl.col("_ht_cnt").is_not_null() & (pl.col("_ht_cnt") > 0)
    return (
        joined.with_columns(
            pl.when(has_ev)
            .then(pl.col("_ht_vol"))
            .when(in_cov)
            .then(0.0)
            .otherwise(None)
            .alias("holder_net_trade_shares_90d"),
            pl.when(has_ev)
            .then(pl.col("_ht_rat"))
            .when(in_cov)
            .then(0.0)
            .otherwise(None)
            .alias("holder_net_trade_ratio_90d"),
            pl.when(has_ev)
            .then(pl.col("_ht_cnt"))
            .when(in_cov)
            .then(0)
            .otherwise(None)
            .alias("holder_trade_event_count"),
        )
        .drop(["_ht_vol", "_ht_rat", "_ht_cnt"])
        .sort(["symbol", "trade_date"])
    )


def join_pit_equity_pledge(panel_df: Any, ep_df: Any) -> Any:
    """按最新生效中登周报快照（`effective_date <= trade_date`）挂载股权质押比（生效期内未上榜记 0.0）。"""
    import polars as pl

    target_cols = ("equity_pledge_ratio", "pledge_count", "unrest_pledge", "rest_pledge")
    if panel_df is None or panel_df.height == 0:
        return panel_df
    if ep_df is None or ep_df.height == 0:
        return panel_df.with_columns(
            [
                pl.lit(None, dtype=pl.Int64 if c == "pledge_count" else pl.Float64).alias(c)
                for c in target_cols
                if c not in panel_df.columns
            ]
        )

    syms, _, max_td = _norm_panel_syms_and_bounds(panel_df)
    ep_clean = (
        ep_df.filter(
            pl.col("end_date").is_not_null()
            & pl.col("effective_date").is_not_null()
            & (pl.col("effective_date").cast(pl.String) <= max_td)
        )
        .select(
            [
                pl.col("symbol").cast(pl.String).alias("symbol"),
                pl.col("end_date").cast(pl.String).alias("end_date"),
                pl.col("effective_date").cast(pl.String).alias("effective_date"),
                pl.col("pledge_ratio").cast(pl.Float64).alias("_ep_ratio"),
                pl.col("pledge_count").cast(pl.Int64).alias("_ep_cnt"),
                pl.col("unrest_pledge").cast(pl.Float64).alias("_ep_unrest"),
                pl.col("rest_pledge").cast(pl.Float64).alias("_ep_rest"),
            ]
        )
    )
    if ep_clean.height == 0:
        drop_c = [c for c in target_cols if c in panel_df.columns]
        base = panel_df.drop(drop_c) if drop_c else panel_df
        return base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("equity_pledge_ratio"),
            pl.lit(None, dtype=pl.Int64).alias("pledge_count"),
            pl.lit(None, dtype=pl.Float64).alias("unrest_pledge"),
            pl.lit(None, dtype=pl.Float64).alias("rest_pledge"),
        )

    snap_weeks = (
        ep_clean.group_by("end_date")
        .agg(pl.col("effective_date").max().alias("_eff_d"))
        .with_columns(pl.col("_eff_d").str.to_date("%Y-%m-%d").alias("_eff_dt"))
        .sort("_eff_dt")
        .rename({"end_date": "_matched_end"})
    )
    td_df = (
        panel_df.select("trade_date")
        .unique()
        .with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_td_dt"))
        .sort("_td_dt")
        .join_asof(snap_weeks, left_on="_td_dt", right_on="_eff_dt", strategy="backward", check_sortedness=False)
        .select(["trade_date", "_matched_end"])
    )

    ep_sym = (
        ep_clean.filter(pl.col("symbol").is_in(syms))
        .unique(subset=["symbol", "end_date"], keep="last")
        .select(["symbol", pl.col("end_date").alias("_matched_end"), "_ep_ratio", "_ep_cnt", "_ep_unrest", "_ep_rest"])
    )

    drop_c = [c for c in target_cols if c in panel_df.columns]
    base = panel_df.drop(drop_c) if drop_c else panel_df
    joined = base.join(td_df, on="trade_date", how="left").join(
        ep_sym, on=["symbol", "_matched_end"], how="left"
    )
    has_snap = pl.col("_matched_end").is_not_null()
    return (
        joined.with_columns(
            pl.when(pl.col("_ep_ratio").is_not_null())
            .then(pl.col("_ep_ratio"))
            .when(has_snap)
            .then(0.0)
            .otherwise(None)
            .alias("equity_pledge_ratio"),
            pl.when(pl.col("_ep_cnt").is_not_null())
            .then(pl.col("_ep_cnt"))
            .when(has_snap)
            .then(0)
            .otherwise(None)
            .alias("pledge_count"),
            pl.when(pl.col("_ep_unrest").is_not_null())
            .then(pl.col("_ep_unrest"))
            .when(has_snap)
            .then(0.0)
            .otherwise(None)
            .alias("unrest_pledge"),
            pl.when(pl.col("_ep_rest").is_not_null())
            .then(pl.col("_ep_rest"))
            .when(has_snap)
            .then(0.0)
            .otherwise(None)
            .alias("rest_pledge"),
        )
        .drop(["_matched_end", "_ep_ratio", "_ep_cnt", "_ep_unrest", "_ep_rest"])
        .sort(["symbol", "trade_date"])
    )


def join_pit_share_float(
    panel_df: Any,
    sf_df: Any,
    *,
    window_days: int = 90,
) -> Any:
    """严格按 `ann_date < trade_date` 与前瞻解禁窗口 `[td, td + window_days]` 挂载限售解禁比例（绝不填零）。"""
    import polars as pl

    target_cols = ("upcoming_float_shares_90d", "upcoming_float_unlock_ratio_90d", "unlock_event_count_90d")
    if panel_df is None or panel_df.height == 0:
        return panel_df
    if sf_df is None or sf_df.height == 0:
        return panel_df.with_columns(
            [
                pl.lit(None, dtype=pl.Int64 if c == "unlock_event_count_90d" else pl.Float64).alias(c)
                for c in target_cols
                if c not in panel_df.columns
            ]
        )

    syms, min_td, max_td = _norm_panel_syms_and_bounds(panel_df)
    eff_win = max(1, int(window_days))
    max_flt_bound = (date.fromisoformat(max_td) + timedelta(days=eff_win)).isoformat()
    bounds = sf_df.filter(pl.col("ann_date").is_not_null()).select(
        [
            pl.col("ann_date").cast(pl.String).min().alias("min_a"),
            pl.col("ann_date").cast(pl.String).max().alias("max_a"),
        ]
    )
    min_a, max_a = bounds["min_a"][0], bounds["max_a"][0]
    if min_a is None or max_a is None:
        drop_c = [c for c in target_cols if c in panel_df.columns]
        base = panel_df.drop(drop_c) if drop_c else panel_df
        return base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("upcoming_float_shares_90d"),
            pl.lit(None, dtype=pl.Float64).alias("upcoming_float_unlock_ratio_90d"),
            pl.lit(None, dtype=pl.Int64).alias("unlock_event_count_90d"),
        )
    cov_start = (date.fromisoformat(str(min_a)) + timedelta(days=1)).isoformat()
    cov_end = (date.fromisoformat(str(max_a)) + timedelta(days=1)).isoformat()

    sub = (
        sf_df.filter(
            pl.col("symbol").is_in(syms)
            & pl.col("ann_date").is_not_null()
            & pl.col("float_date").is_not_null()
            & (pl.col("ann_date").cast(pl.String) < max_td)
            & (pl.col("float_date").cast(pl.String) >= min_td)
            & (pl.col("float_date").cast(pl.String) <= max_flt_bound)
        )
        .with_columns(
            pl.col("symbol").cast(pl.String).alias("symbol"),
            pl.col("float_date").cast(pl.String).alias("float_date"),
            pl.col("ann_date").cast(pl.String).alias("ann_date"),
            pl.col("share_type").cast(pl.String).fill_null("").alias("share_type"),
            pl.col("holder_name").cast(pl.String).alias("holder_name"),
            pl.col("float_share").cast(pl.Float64).alias("float_share"),
            pl.col("float_ratio").cast(pl.Float64).alias("float_ratio"),
        )
    )

    by_sym_batches: dict[str, dict[str, dict[str, dict[str, list[tuple[str | None, float | None, float | None]]]]]] = {}
    for sym_v, flt_v, st_v, ann_v, hname_v, sh_v, rt_v in sub.select(
        ["symbol", "float_date", "share_type", "ann_date", "holder_name", "float_share", "float_ratio"]
    ).iter_rows():
        by_sym_batches.setdefault(str(sym_v), {}).setdefault(str(flt_v), {}).setdefault(str(st_v), {}).setdefault(
            str(ann_v), []
        ).append((str(hname_v) if hname_v is not None else None, sh_v, rt_v))

    sym_tds = _panel_tds_by_symbol(panel_df, set(by_sym_batches))
    ev_out: list[tuple[str, str, float | None, float | None, int]] = []

    for sym, tds in sym_tds.items():
        if not tds:
            continue
        flt_map = by_sym_batches[sym]
        n_t = len(tds)
        acc_sh = [0.0] * n_t
        acc_rt = [0.0] * n_t
        acc_cnt = [0] * n_t
        acc_sh_miss = [False] * n_t
        acc_rt_miss = [False] * n_t

        for flt_iso, st_map in flt_map.items():
            flt_d = date.fromisoformat(flt_iso)
            win_lo_iso = (flt_d - timedelta(days=eff_win)).isoformat()
            all_anns = sorted({a for by_ann in st_map.values() for a in by_ann})
            for k, ann_k in enumerate(all_anns):
                eff_lo = (date.fromisoformat(ann_k) + timedelta(days=1)).isoformat()
                seg_lo = max(win_lo_iso, eff_lo)
                seg_hi = flt_iso if k + 1 == len(all_anns) else min(flt_iso, all_anns[k + 1])
                if seg_lo > seg_hi:
                    continue
                i_lo = bisect_left(tds, seg_lo)
                i_hi = bisect_right(tds, seg_hi)
                if i_lo >= i_hi:
                    continue

                # 与 PITMemoryFetcher 完全一致：按 share_type 取 <= ann_k 最新 ann，再按 holder_name 取最新 ann
                dedup_items: list[tuple[str, str | None, float | None, float | None]] = []
                for by_ann in st_map.values():
                    avail_anns = [a for a in by_ann if a <= ann_k]
                    if not avail_anns:
                        continue
                    latest_st_ann = max(avail_anns)
                    named_idx: dict[str, int] = {}
                    batch_list: list[tuple[str, str | None, float | None, float | None]] = []
                    for hname, sh_v, rt_v in by_ann[latest_st_ann]:
                        rec_t = (latest_st_ann, hname, sh_v, rt_v)
                        if hname is None:
                            batch_list.append(rec_t)
                        elif hname in named_idx:
                            batch_list[named_idx[hname]] = rec_t
                        else:
                            named_idx[hname] = len(batch_list)
                            batch_list.append(rec_t)
                    dedup_items.extend(batch_list)

                max_ann_holder: dict[str, str] = {}
                for a_s, hname, _, _ in dedup_items:
                    if hname is not None:
                        prev_a = max_ann_holder.get(hname)
                        if prev_a is None or a_s > prev_a:
                            max_ann_holder[hname] = a_s

                seg_sh = 0.0
                seg_rt = 0.0
                seg_cnt = 0
                seg_sh_m = False
                seg_rt_m = False
                for a_s, hname, sh_v, rt_v in dedup_items:
                    if hname is not None and a_s != max_ann_holder[hname]:
                        continue
                    seg_cnt += 1
                    if sh_v is None:
                        seg_sh_m = True
                    else:
                        seg_sh += float(sh_v)
                    if rt_v is None:
                        seg_rt_m = True
                    else:
                        seg_rt += float(rt_v)

                if seg_cnt > 0:
                    for ti in range(i_lo, i_hi):
                        acc_cnt[ti] += seg_cnt
                        if seg_sh_m:
                            acc_sh_miss[ti] = True
                        else:
                            acc_sh[ti] += seg_sh
                        if seg_rt_m:
                            acc_rt_miss[ti] = True
                        else:
                            acc_rt[ti] += seg_rt

        for ti, td in enumerate(tds):
            if acc_cnt[ti] > 0:
                ev_out.append(
                    (
                        sym,
                        td,
                        None if acc_sh_miss[ti] else round(acc_sh[ti], 2),
                        None if acc_rt_miss[ti] else round(acc_rt[ti], 4),
                        acc_cnt[ti],
                    )
                )

    drop_c = [c for c in target_cols if c in panel_df.columns]
    base = panel_df.drop(drop_c) if drop_c else panel_df
    if ev_out:
        ev_df = pl.DataFrame(
            ev_out,
            schema={
                "symbol": pl.String,
                "trade_date": pl.String,
                "_sf_sh": pl.Float64,
                "_sf_rt": pl.Float64,
                "_sf_cnt": pl.Int64,
            },
            orient="row",
        )
        joined = base.join(ev_df, on=["symbol", "trade_date"], how="left")
    else:
        joined = base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("_sf_sh"),
            pl.lit(None, dtype=pl.Float64).alias("_sf_rt"),
            pl.lit(None, dtype=pl.Int64).alias("_sf_cnt"),
        )

    in_cov = (pl.col("trade_date") >= cov_start) & (pl.col("trade_date") <= cov_end)
    has_ev = pl.col("_sf_cnt").is_not_null() & (pl.col("_sf_cnt") > 0)
    return (
        joined.with_columns(
            pl.when(has_ev)
            .then(pl.col("_sf_sh"))
            .when(in_cov)
            .then(0.0)
            .otherwise(None)
            .alias("upcoming_float_shares_90d"),
            pl.when(has_ev)
            .then(pl.col("_sf_rt"))
            .when(in_cov)
            .then(0.0)
            .otherwise(None)
            .alias("upcoming_float_unlock_ratio_90d"),
            pl.when(has_ev)
            .then(pl.col("_sf_cnt"))
            .when(in_cov)
            .then(0)
            .otherwise(None)
            .alias("unlock_event_count_90d"),
        )
        .drop(["_sf_sh", "_sf_rt", "_sf_cnt"])
        .sort(["symbol", "trade_date"])
    )


def join_pit_dragon_tiger(panel_df: Any, dt_df: Any) -> Any:
    """按 `(symbol, trade_date)` 去重后挂载龙虎榜明细（保留 1 行/日，同日多原因取最大上榜成交额）。"""
    import polars as pl

    target_cols = (
        "dt_on_list",
        "dt_reason_count",
        "dt_billboard_net_amount",
        "dt_billboard_net_ratio_pct",
        "dt_billboard_amount_ratio_pct",
        "dt_inst_seat_count",
        "dt_inst_net_amount",
    )
    if panel_df is None or panel_df.height == 0:
        return panel_df
    drop_c = [c for c in target_cols if c in panel_df.columns]
    base = panel_df.drop(drop_c) if drop_c else panel_df
    if dt_df is None or dt_df.height == 0:
        return base.with_columns(
            pl.lit(None, dtype=pl.Boolean).alias("dt_on_list"),
            pl.lit(None, dtype=pl.Int64).alias("dt_reason_count"),
            pl.lit(None, dtype=pl.Float64).alias("dt_billboard_net_amount"),
            pl.lit(None, dtype=pl.Float64).alias("dt_billboard_net_ratio_pct"),
            pl.lit(None, dtype=pl.Float64).alias("dt_billboard_amount_ratio_pct"),
            pl.lit(None, dtype=pl.Int64).alias("dt_inst_seat_count"),
            pl.lit(None, dtype=pl.Float64).alias("dt_inst_net_amount"),
        )

    syms, min_td, max_td = _norm_panel_syms_and_bounds(base)
    cov_bounds = dt_df.select([pl.col("trade_date").min().alias("mn"), pl.col("trade_date").max().alias("mx")])
    cov_start = str(cov_bounds["mn"][0])
    cov_end = str(cov_bounds["mx"][0])
    agg = (
        dt_df.filter(
            pl.col("symbol").is_in(syms)
            & (pl.col("trade_date").cast(pl.String) >= min_td)
            & (pl.col("trade_date").cast(pl.String) <= max_td)
        )
        .sort(["symbol", "trade_date", "billboard_amount"], descending=[False, False, True], nulls_last=True)
        .group_by(["symbol", "trade_date"], maintain_order=True)
        .agg(
            pl.len().cast(pl.Int64).alias("_dt_rcnt"),
            pl.col("billboard_net_amount").first().cast(pl.Float64).alias("dt_billboard_net_amount"),
            pl.col("billboard_net_ratio_pct").first().cast(pl.Float64).alias("dt_billboard_net_ratio_pct"),
            pl.col("billboard_amount_ratio_pct").first().cast(pl.Float64).alias("dt_billboard_amount_ratio_pct"),
            pl.col("inst_seat_count").first().cast(pl.Int64).alias("dt_inst_seat_count"),
            pl.col("inst_net_amount").first().cast(pl.Float64).alias("dt_inst_net_amount"),
        )
    )
    in_cov = (pl.col("trade_date") >= cov_start) & (pl.col("trade_date") <= cov_end)
    on_list = pl.col("_dt_rcnt").is_not_null() & (pl.col("_dt_rcnt") > 0)
    return (
        base.join(agg, on=["symbol", "trade_date"], how="left")
        .with_columns(
            pl.when(on_list).then(True).when(in_cov).then(False).otherwise(None).alias("dt_on_list"),
            pl.when(on_list).then(pl.col("_dt_rcnt")).when(in_cov).then(0).otherwise(None).alias("dt_reason_count"),
        )
        .drop("_dt_rcnt")
        .sort(["symbol", "trade_date"])
    )


def join_pit_margin_trading(panel_df: Any, mt_df: Any) -> Any:
    """按 `(symbol, trade_date)` 左连接融资融券明细（非两融标的保持 null）。"""
    import polars as pl

    target_cols = (
        "financing_balance",
        "financing_buy",
        "financing_repay",
        "financing_net_buy",
        "short_balance",
        "short_volume",
        "margin_total_balance",
        "financing_mv_ratio_pct",
    )
    if panel_df is None or panel_df.height == 0:
        return panel_df
    drop_c = [c for c in target_cols if c in panel_df.columns]
    base = panel_df.drop(drop_c) if drop_c else panel_df
    if mt_df is None or mt_df.height == 0:
        return base.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in target_cols])

    syms, min_td, max_td = _norm_panel_syms_and_bounds(base)
    sel = [
        pl.col("symbol").cast(pl.String).alias("symbol"),
        pl.col("trade_date").cast(pl.String).alias("trade_date"),
        *[
            (pl.col(c).cast(pl.Float64).alias(c) if c in mt_df.columns else pl.lit(None, dtype=pl.Float64).alias(c))
            for c in target_cols
        ],
    ]
    mt_sub = (
        mt_df.filter(
            pl.col("symbol").is_in(syms)
            & (pl.col("trade_date").cast(pl.String) >= min_td)
            & (pl.col("trade_date").cast(pl.String) <= max_td)
        )
        .select(sel)
        .unique(subset=["symbol", "trade_date"], keep="last")
    )
    return base.join(mt_sub, on=["symbol", "trade_date"], how="left").sort(["symbol", "trade_date"])


def join_pit_block_trades(panel_df: Any, bt_df: Any) -> Any:
    """按 `(symbol, trade_date)` 聚合大宗交易（成交额加权折溢价率），保持 1 行/日。"""
    import polars as pl

    target_cols = ("bt_trade_count", "bt_volume_sum", "bt_amount_sum", "bt_vwap_premium_pct")
    if panel_df is None or panel_df.height == 0:
        return panel_df
    drop_c = [c for c in target_cols if c in panel_df.columns]
    base = panel_df.drop(drop_c) if drop_c else panel_df
    if bt_df is None or bt_df.height == 0:
        return base.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("bt_trade_count"),
            pl.lit(None, dtype=pl.Float64).alias("bt_volume_sum"),
            pl.lit(None, dtype=pl.Float64).alias("bt_amount_sum"),
            pl.lit(None, dtype=pl.Float64).alias("bt_vwap_premium_pct"),
        )

    syms, min_td, max_td = _norm_panel_syms_and_bounds(base)
    cov_bounds = bt_df.select([pl.col("trade_date").min().alias("mn"), pl.col("trade_date").max().alias("mx")])
    cov_start = str(cov_bounds["mn"][0])
    cov_end = str(cov_bounds["mx"][0])
    sub = bt_df.filter(
        pl.col("symbol").is_in(syms)
        & (pl.col("trade_date").cast(pl.String) >= min_td)
        & (pl.col("trade_date").cast(pl.String) <= max_td)
    ).with_columns(
        pl.when(pl.col("premium_pct").is_not_null() & pl.col("amount").is_not_null() & (pl.col("amount") > 0))
        .then(pl.col("premium_pct").cast(pl.Float64) * pl.col("amount").cast(pl.Float64))
        .otherwise(None)
        .alias("_w_prem"),
        pl.when(pl.col("premium_pct").is_not_null() & pl.col("amount").is_not_null() & (pl.col("amount") > 0))
        .then(pl.col("amount").cast(pl.Float64))
        .otherwise(0.0)
        .alias("_w_amt"),
    )
    agg = (
        sub.group_by(["symbol", "trade_date"], maintain_order=True)
        .agg(
            pl.len().cast(pl.Int64).alias("_bt_cnt"),
            pl.col("volume").cast(pl.Float64).sum().alias("bt_volume_sum"),
            pl.col("amount").cast(pl.Float64).sum().alias("bt_amount_sum"),
            pl.col("_w_prem").sum().alias("_sum_wp"),
            pl.col("_w_amt").sum().alias("_sum_wa"),
        )
        .with_columns(
            pl.when(pl.col("_sum_wa") > 0.0)
            .then(pl.col("_sum_wp") / pl.col("_sum_wa"))
            .otherwise(None)
            .alias("bt_vwap_premium_pct")
        )
        .select(["symbol", "trade_date", "_bt_cnt", "bt_volume_sum", "bt_amount_sum", "bt_vwap_premium_pct"])
    )
    in_cov = (pl.col("trade_date") >= cov_start) & (pl.col("trade_date") <= cov_end)
    has_bt = pl.col("_bt_cnt").is_not_null() & (pl.col("_bt_cnt") > 0)
    return (
        base.join(agg, on=["symbol", "trade_date"], how="left")
        .with_columns(
            pl.when(has_bt).then(pl.col("_bt_cnt")).when(in_cov).then(0).otherwise(None).alias("bt_trade_count")
        )
        .drop("_bt_cnt")
        .sort(["symbol", "trade_date"])
    )


def join_pit_market_flow(panel_df: Any, flow_df: Any, *, prefix: str) -> Any:
    """按 `trade_date` 左连接市场级北向（`prefix='nb_'`）或南向（`prefix='sb_'`）资金流量列。"""
    import polars as pl

    cols_map = {
        "total_net_buy": f"{prefix}total_net_buy",
        "total_turnover": f"{prefix}total_turnover",
        "sh_net_buy": f"{prefix}sh_net_buy",
        "sz_net_buy": f"{prefix}sz_net_buy",
    }
    if panel_df is None or panel_df.height == 0:
        return panel_df
    drop_c = [v for v in cols_map.values() if v in panel_df.columns]
    base = panel_df.drop(drop_c) if drop_c else panel_df
    if flow_df is None or flow_df.height == 0:
        return base.with_columns([pl.lit(None, dtype=pl.Float64).alias(v) for v in cols_map.values()])

    sel = [pl.col("trade_date").cast(pl.String).alias("trade_date")]
    for src_c, dst_c in cols_map.items():
        if src_c in flow_df.columns:
            sel.append(pl.col(src_c).cast(pl.Float64).alias(dst_c))
        else:
            sel.append(pl.lit(None, dtype=pl.Float64).alias(dst_c))
    f_sub = flow_df.select(sel).unique(subset=["trade_date"], keep="last")
    return base.join(f_sub, on="trade_date", how="left").sort(["symbol", "trade_date"])


def build_momentum_liquid_signals(
    panel_df: Any,
    trading_days: Sequence[str],
    *,
    params: dict[str, Any] | None = None,
    stock_metadata: dict[str, dict[str, Any]] | None = None,
    rebalance_every_n_days: int = 1,
) -> Any:
    """按 `demo_momentum_liquid` 口径在 Polars 中向量化生成 T 日盘后初选 -> T+1 执行的调仓信号表。

    防未来函数铁律：所有信号均在 `signal_date = T` 收盘后计算，严格映射至下一交易日
    `exec_date = T+1` 执行，绝不在当日收盘使用当日信号成交。
    """
    import polars as pl

    cfg = {**DEFAULT_MOMENTUM_LIQUID_PARAMS, **(params or {})}
    step = max(1, int(rebalance_every_n_days))

    empty_schema = {
        "signal_date": pl.String,
        "exec_date": pl.String,
        "symbol": pl.String,
        "score": pl.Float64,
        "target_weight_pct": pl.Float64,
        "max_price": pl.Float64,
    }
    if panel_df is None or panel_df.height == 0 or len(trading_days) < 2:
        return pl.DataFrame(schema=empty_schema)

    # 构建 signal_date -> exec_date（严格下一交易日）映射
    sig_days: list[str] = []
    exec_days: list[str] = []
    for idx in range(0, len(trading_days) - 1, step):
        sig_days.append(trading_days[idx])
        exec_days.append(trading_days[idx + 1])
    if not sig_days:
        return pl.DataFrame(schema=empty_schema)

    day_map_df = pl.DataFrame({"trade_date": sig_days, "exec_date": exec_days})

    cond = (
        (~pl.col("suspended"))
        & pl.col("close").is_not_null()
        & (pl.col("close") >= float(cfg["min_price"]))
        & pl.col("amount_mean_20d").is_not_null()
        & (pl.col("amount_mean_20d") >= float(cfg["min_amount_mean_20d"]))
        & pl.col("ret_20d").is_not_null()
        & (pl.col("ret_20d") >= float(cfg["min_ret_20d"]))
        & (pl.col("ret_20d") <= float(cfg["max_ret_20d"]))
        & pl.col("ma20_bias").is_not_null()
        & (pl.col("ma20_bias") >= float(cfg["min_ma20_bias"]))
        & (pl.col("ma20_bias") <= float(cfg["max_ma20_bias"]))
    )

    if cfg.get("exclude_bj"):
        cond = cond & (~pl.col("symbol").str.ends_with(".BJ"))

    if cfg.get("exclude_st") and stock_metadata:
        st_syms = [
            sym
            for sym, meta in stock_metadata.items()
            if meta.get("name") and ("ST" in str(meta["name"]).upper() or "退" in str(meta["name"]))
        ]
        if st_syms:
            cond = cond & (~pl.col("symbol").is_in(st_syms))

    max_pos = max(1, int(cfg["max_positions"]))
    weight_pct = float(cfg["single_weight_pct"])
    gap_up_mult = 1.0 + float(cfg["max_gap_up_pct"]) / 100.0

    filtered = (
        panel_df.join(day_map_df, on="trade_date", how="inner")
        .filter(cond)
        .with_columns(
            (pl.col("ret_20d") - 0.5 * pl.col("ma20_bias").abs()).round(6).alias("score"),
            (pl.col("close") * gap_up_mult).round(2).alias("max_price"),
        )
        .sort(["exec_date", "score", "symbol"], descending=[False, True, False])
        .with_columns(pl.col("symbol").cum_count().over("exec_date").alias("_rank"))
        .filter(pl.col("_rank") <= max_pos)
        .with_columns(pl.lit(weight_pct).alias("target_weight_pct"))
        .select(
            [
                pl.col("trade_date").alias("signal_date"),
                "exec_date",
                "symbol",
                "score",
                "target_weight_pct",
                "max_price",
            ]
        )
    )
    return filtered


class _ArrowArray(ctypes.Structure):
    pass


_ARROW_RELEASE_ARR_CB = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArray))
_ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowArray))),
    ("dictionary", ctypes.POINTER(_ArrowArray)),
    ("release", _ARROW_RELEASE_ARR_CB),
    ("private_data", ctypes.c_void_p),
]


class _ArrowArrayStream(ctypes.Structure):
    pass


_ARROW_GET_SCHEMA_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_ArrowArrayStream), ctypes.c_void_p)
_ARROW_GET_NEXT_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(_ArrowArrayStream), ctypes.POINTER(_ArrowArray)
)
_ARROW_GET_LAST_ERR_CB = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.POINTER(_ArrowArrayStream))
_ARROW_RELEASE_STREAM_CB = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArrayStream))
_ArrowArrayStream._fields_ = [
    ("get_schema", _ARROW_GET_SCHEMA_CB),
    ("get_next", _ARROW_GET_NEXT_CB),
    ("get_last_error", _ARROW_GET_LAST_ERR_CB),
    ("release", _ARROW_RELEASE_STREAM_CB),
    ("private_data", ctypes.c_void_p),
]

_PYCAPSULE_GET_POINTER = ctypes.pythonapi.PyCapsule_GetPointer
_PYCAPSULE_GET_POINTER.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PYCAPSULE_GET_POINTER.restype = ctypes.c_void_p


def _series_to_c_array(series: Any, typecode: str, elem_size: int) -> Any:
    """经由 Arrow C Stream PyCapsule 零装箱提取 Polars 数值列至 array('I'|'q') 或 bytearray。

    安全守卫：显式校验长度、空值数、slice 偏移、chunk 拼接与元素字节宽度；
    若遇不支持类型或异常情况自动回退 `to_list()` 保证正确性。
    """
    n = int(series.len())
    if n == 0:
        return bytearray() if typecode == "B" else array(typecode)

    def _fallback() -> Any:
        return bytearray(series.to_list()) if typecode == "B" else array(typecode, series.to_list())

    if int(series.null_count()) != 0 or not hasattr(series, "__arrow_c_stream__"):
        return _fallback()

    import polars as pl

    expected_dt = {"I": pl.UInt32, "q": pl.Int64, "B": pl.UInt8}.get(typecode)
    if expected_dt is not None and series.dtype != expected_dt:
        series = series.cast(expected_dt)

    if typecode == "B":
        out: Any = bytearray()
    else:
        out = array(typecode)
        if out.itemsize != elem_size:
            return _fallback()

    try:
        cap = series.__arrow_c_stream__()
        raw_ptr = _PYCAPSULE_GET_POINTER(cap, b"arrow_array_stream")
        if not raw_ptr:
            return _fallback()
        stream_ptr = ctypes.cast(raw_ptr, ctypes.POINTER(_ArrowArrayStream))
        while True:
            arr = _ArrowArray()
            rc = int(stream_ptr.contents.get_next(stream_ptr, ctypes.byref(arr)))
            if rc != 0:
                return _fallback()
            if not arr.release:
                break
            try:
                if arr.null_count != 0 or arr.n_buffers < 2 or not arr.buffers:
                    return _fallback()
                if arr.length > 0:
                    data_ptr = arr.buffers[1]
                    if not data_ptr:
                        return _fallback()
                    base_addr = int(data_ptr) + int(arr.offset) * elem_size
                    nbytes = int(arr.length) * elem_size
                    raw_buf = (ctypes.c_ubyte * nbytes).from_address(base_addr)
                    mv = memoryview(raw_buf)
                    try:
                        if typecode == "B":
                            out.extend(mv)
                        else:
                            out.frombytes(mv)
                    finally:
                        mv.release()
            finally:
                if arr.release:
                    arr.release(ctypes.byref(arr))
        if len(out) != n:
            return _fallback()
        return out
    except Exception:
        return _fallback()


def build_kernel_market_data(
    panel: HistoryPanel,
    *,
    execution_price_mode: str = "open",
    active_symbols: Iterable[str] | None = None,
    calendar_days: Sequence[str] | None = None,
    day_is_trading_flags: Sequence[bool] | None = None,
) -> tuple[KernelMarketData, list[KernelCorpActionSpec], dict[str, int], dict[str, int]]:
    """将 Polars HistoryPanel 高速打包为供 Rust ctypes 与 Python 核共享的 CSR 行情数组。"""
    import polars as pl

    if execution_price_mode not in ("open", "close"):
        raise ValueError(f"execution_price_mode 必须为 'open' 或 'close': {execution_price_mode!r}")

    dates = list(calendar_days) if calendar_days is not None else list(panel.trading_days)
    n_days = len(dates)
    day_to_idx = {d: i for i, d in enumerate(dates)}

    if day_is_trading_flags is not None:
        if len(day_is_trading_flags) != n_days:
            raise ValueError("day_is_trading_flags 长度必须与 calendar_days 一致")
        day_is_trading = bytearray(1 if f else 0 for f in day_is_trading_flags)
    else:
        day_is_trading = bytearray([1] * n_days)

    bars_df = panel.bars_df
    if n_days == 0 or bars_df is None or bars_df.height == 0:
        empty_mkt = KernelMarketData(
            dates=dates,
            symbols=sorted(set(active_symbols)) if active_symbols is not None else [],
            day_is_trading=day_is_trading,
            day_bar_offsets=array("I", [0] * (n_days + 1)),
            bar_sym_idx=array("I"),
            bar_exec_price_micro=array("q"),
            bar_high_price_micro=array("q"),
            bar_close_price_micro=array("q"),
            bar_limit_up_micro=array("q"),
            bar_limit_down_micro=array("q"),
            bar_suspended=bytearray(),
        )
        sym_to_idx = {s: i for i, s in enumerate(empty_mkt.symbols)}
        return empty_mkt, [], day_to_idx, sym_to_idx

    first_day, last_day = dates[0], dates[-1]
    need_bar_cols = ["trade_date", "symbol", "high", "close", "limit_up", "limit_down", "suspended"]
    if execution_price_mode == "open" and "open" in bars_df.columns:
        need_bar_cols.append("open")
    if "amount" in bars_df.columns:
        need_bar_cols.append("amount")
    date_cond = (pl.col("trade_date") >= first_day) & (pl.col("trade_date") <= last_day)

    if active_symbols is not None:
        symbols = sorted(set(active_symbols))
        if not symbols:
            sub = bars_df.head(0).select(need_bar_cols)
        else:
            sub = bars_df.filter(date_cond & pl.col("symbol").is_in(symbols)).select(need_bar_cols)
    else:
        sub = bars_df.filter(date_cond).select(need_bar_cols)
        symbols = sorted(str(s) for s in sub["symbol"].unique().to_list())

    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    if not symbols or sub.height == 0:
        empty_mkt = KernelMarketData(
            dates=dates,
            symbols=symbols,
            day_is_trading=day_is_trading,
            day_bar_offsets=array("I", [0] * (n_days + 1)),
            bar_sym_idx=array("I"),
            bar_exec_price_micro=array("q"),
            bar_high_price_micro=array("q"),
            bar_close_price_micro=array("q"),
            bar_limit_up_micro=array("q"),
            bar_limit_down_micro=array("q"),
            bar_suspended=bytearray(),
        )
        return empty_mkt, [], day_to_idx, sym_to_idx

    day_df = pl.DataFrame({"trade_date": dates, "_day_idx": list(range(n_days))}, schema={"trade_date": pl.String, "_day_idx": pl.UInt32})
    sym_df = pl.DataFrame({"symbol": symbols, "_sym_idx": list(range(len(symbols)))}, schema={"symbol": pl.String, "_sym_idx": pl.UInt32})

    exec_col = pl.coalesce([pl.col("open"), pl.col("close")]) if execution_price_mode == "open" else pl.col("close")

    def _to_micro_expr(expr: Any, alias: str) -> Any:
        return (
            pl.when(expr.is_not_null() & (expr > 0))
            .then((expr.round(6) * 1_000_000.0).round(0).cast(pl.Int64))
            .otherwise(0)
            .alias(alias)
        )

    if "amount" in sub.columns:
        amt_cents_expr = (
            pl.when(
                pl.col("amount").is_not_null()
                & pl.col("amount").is_finite()
                & (pl.col("amount") >= 0)
            )
            .then((pl.col("amount").cast(pl.Float64) * 100.0).round(0).cast(pl.Int64))
            .otherwise(-1)
            .alias("_amt_c")
        )
    else:
        amt_cents_expr = pl.lit(-1, dtype=pl.Int64).alias("_amt_c")

    packed = (
        sub.join(day_df, on="trade_date", how="inner")
        .join(sym_df, on="symbol", how="inner")
        .sort(["_day_idx", "_sym_idx"])
        .select(
            [
                pl.col("_day_idx"),
                pl.col("_sym_idx"),
                _to_micro_expr(exec_col, "_exec_m"),
                _to_micro_expr(pl.col("high"), "_high_m"),
                _to_micro_expr(pl.col("close"), "_close_m"),
                _to_micro_expr(pl.col("limit_up"), "_lu_m"),
                _to_micro_expr(pl.col("limit_down"), "_ld_m"),
                amt_cents_expr,
                pl.col("suspended").fill_null(False).cast(pl.UInt8).alias("_susp"),
            ]
        )
    )

    counts_df = packed.group_by("_day_idx").len().sort("_day_idx")
    day_counts = [0] * n_days
    for d_i, cnt in zip(counts_df["_day_idx"].to_list(), counts_df["len"].to_list()):
        day_counts[int(d_i)] = int(cnt)

    offsets = array("I", [0] * (n_days + 1))
    running = 0
    for d_i in range(n_days):
        offsets[d_i] = running
        running += day_counts[d_i]
    offsets[n_days] = running

    market = KernelMarketData(
        dates=dates,
        symbols=symbols,
        day_is_trading=day_is_trading,
        day_bar_offsets=offsets,
        bar_sym_idx=_series_to_c_array(packed["_sym_idx"], "I", 4),
        bar_exec_price_micro=_series_to_c_array(packed["_exec_m"], "q", 8),
        bar_high_price_micro=_series_to_c_array(packed["_high_m"], "q", 8),
        bar_close_price_micro=_series_to_c_array(packed["_close_m"], "q", 8),
        bar_limit_up_micro=_series_to_c_array(packed["_lu_m"], "q", 8),
        bar_limit_down_micro=_series_to_c_array(packed["_ld_m"], "q", 8),
        bar_suspended=_series_to_c_array(packed["_susp"], "B", 1),
        bar_amount_cents=_series_to_c_array(packed["_amt_c"], "q", 8),
    )

    # 同步打包除权事件
    corp_specs: list[KernelCorpActionSpec] = []
    if panel.events_df is not None and panel.events_df.height > 0:
        ev_sub = panel.events_df.filter(
            (pl.col("effective_trade_date") >= first_day)
            & (pl.col("effective_trade_date") <= last_day)
            & pl.col("symbol").is_in(symbols)
        ).sort(["effective_trade_date", "symbol", "ex_date"])
        for row in ev_sub.iter_rows(named=True):
            d_i = day_to_idx.get(str(row["effective_trade_date"]))
            s_i = sym_to_idx.get(str(row["symbol"]))
            if d_i is None or s_i is None:
                continue
            corp_specs.append(
                KernelCorpActionSpec(
                    day_idx=d_i,
                    sym_idx=s_i,
                    dividend_per_share=float(row.get("dividend_per_share") or 0.0),
                    per_share_bonus=float(row.get("per_share_bonus") or 0.0),
                    allotment_ratio=float(row.get("allotment_ratio") or 0.0),
                    allotment_price=float(row.get("allotment_price") or 0.0),
                    ref_price=float(row["ref_price"]) if row.get("ref_price") is not None else None,
                    prev_close=float(row["prev_close"]) if row.get("prev_close") is not None else None,
                )
            )

    return market, corp_specs, day_to_idx, sym_to_idx


def signals_df_to_kernel_specs(
    signals_df: Any,
    day_to_idx: dict[str, int],
    sym_to_idx: dict[str, int],
) -> list[KernelSignalSpec]:
    """将 Polars 信号表转为内核 `KernelSignalSpec` 列表。"""
    if signals_df is None or signals_df.height == 0:
        return []
    out: list[KernelSignalSpec] = []
    for row in signals_df.iter_rows(named=True):
        d_i = day_to_idx.get(str(row["exec_date"]))
        s_i = sym_to_idx.get(str(row["symbol"]))
        if d_i is None or s_i is None:
            continue
        out.append(
            KernelSignalSpec(
                day_idx=d_i,
                sym_idx=s_i,
                target_weight_pct=float(row["target_weight_pct"]),
                max_price=float(row["max_price"]) if row.get("max_price") is not None else None,
            )
        )
    return out


DEFAULT_BUFFERED_PANEL_PARAMS: dict[str, Any] = {
    "exclude_st": True,
    "exclude_bj": True,
    "min_price": 0.0,
    "min_amount_mean_20d": 0.0,
    "min_total_mv": 0.0,
    "winsorize_mad_n": DEFAULT_MAD_N,
    "mad_scale": DEFAULT_MAD_SCALE,
    "neutralize_industry": True,
    "neutralize_size": True,
    "ep_weight": 0.5,
    "low_turnover_weight": 0.5,
    "max_positions": 10,
    "buffer_size": 30,
    "max_per_industry": 3,
    "single_weight_pct": 9.0,
    "min_confirm_gain_pct": -100.0,
    "max_confirm_gain_pct": 100.0,
    # 可选质量与择时护栏（默认关闭）
    "require_positive_deducted_profit": False,
    "min_earnings_cash_content": None,
    "min_roe_ttm": None,
    "min_ma60_bias": None,
    "max_ma60_bias": None,
    "benchmark_index": None,
    "benchmark_ma_days": 60,
    "stop_loss_pct": None,
    "trailing_activate_pct": None,
    "trailing_drawdown_pct": None,
}


def attach_daily_metrics_and_turnover_20d(
    panel_df: Any,
    daily_metrics_df: Any,
    all_trading_days: Sequence[str],
) -> Any:
    """将 daily_metrics 与严格连续 20 个有效交易日换手率均值 `turnover_mean_20d` 挂载至面板。

    与公开因子 `factors/public/turnover_mean_20d.py` 完全同口径：
    仅当某标的在连续 20 个全市场交易日内每日均有有效 `turnover_rate > 0`（无停牌缺日）时输出均值，
    否则保留 `null`，绝不填零。
    """
    import polars as pl

    if panel_df is None or panel_df.height == 0:
        return panel_df
    if daily_metrics_df is None or daily_metrics_df.height == 0:
        return panel_df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("turnover_rate"),
            pl.lit(None, dtype=pl.Float64).alias("turnover_mean_20d"),
            pl.lit(None, dtype=pl.Float64).alias("total_mv"),
            pl.lit(None, dtype=pl.Float64).alias("float_mv"),
            pl.lit(None, dtype=pl.Float64).alias("pb"),
            pl.lit(None, dtype=pl.Float64).alias("pe_ttm"),
            pl.lit(None, dtype=pl.Float64).alias("volume_ratio"),
        )

    cal_sorted = sorted(set(str(d) for d in all_trading_days))
    cal_df = pl.DataFrame(
        {"trade_date": cal_sorted, "_td_idx": list(range(len(cal_sorted)))},
        schema={"trade_date": pl.String, "_td_idx": pl.Int32},
    )

    dm_cols = ["symbol", "trade_date", "turnover_rate", "volume_ratio", "pe_ttm", "pb", "total_mv", "float_mv"]
    sel = [
        pl.col(c).cast(pl.String) if c in ("symbol", "trade_date") else (
            pl.col(c).cast(pl.Float64) if c in daily_metrics_df.columns else pl.lit(None, dtype=pl.Float64).alias(c)
        )
        for c in dm_cols
    ]
    dm = (
        daily_metrics_df.select(sel)
        .unique(subset=["symbol", "trade_date"], keep="last", maintain_order=True)
        .join(cal_df, on="trade_date", how="inner")
    )

    # 仅在有效 turnover_rate > 0 的子集上校验连续 20 个全市场交易日跨度（_td_idx - shift(19) == 19）
    valid_to = (
        dm.filter(pl.col("turnover_rate").is_not_null() & pl.col("turnover_rate").is_finite() & (pl.col("turnover_rate") > 0))
        .sort(["symbol", "_td_idx"])
        .with_columns(
            pl.col("turnover_rate").rolling_mean(window_size=20, min_samples=20).over("symbol").alias("_to_m20"),
            (pl.col("_td_idx") - pl.col("_td_idx").shift(19).over("symbol")).alias("_td_span"),
        )
        .with_columns(
            pl.when(pl.col("_td_span") == 19)
            .then(pl.col("_to_m20").round(6))
            .otherwise(None)
            .alias("turnover_mean_20d")
        )
        .select(["symbol", "trade_date", "turnover_mean_20d"])
    )

    dm_full = dm.drop("_td_idx").join(valid_to, on=["symbol", "trade_date"], how="left")
    drop_existing = [c for c in dm_full.columns if c not in ("symbol", "trade_date") and c in panel_df.columns]
    left = panel_df.drop(drop_existing) if drop_existing else panel_df
    return left.join(dm_full, on=["symbol", "trade_date"], how="left").sort(["symbol", "trade_date"])


def build_buffered_signal_panel(
    hist_panel: HistoryPanel,
    signal_dates: Sequence[str],
    *,
    params: dict[str, Any] | None = None,
) -> Any:
    """低内存缓冲区信号面板构造器：仅计算 `params` 必需滚动列，先裁剪至信号日再挂接 PIT 辅助表。

    与 `build_enriched_factor_panel(hist_panel)` 在全部 `signal_dates` 上逐行数值完全等价，
    但将 `stock_st` / `sw_industry` / `financial_events` 的 `join_asof` 规模由千万行降至约 55 万行。
    """
    import polars as pl

    cfg = {**DEFAULT_BUFFERED_PANEL_PARAMS, **(params or {})}
    sig_day_list = sorted(set(str(d) for d in signal_dates))
    bars_df = hist_panel.bars_df

    if bars_df is None or bars_df.height == 0 or not sig_day_list:
        return pl.DataFrame(
            schema={
                "symbol": pl.String,
                "trade_date": pl.String,
                "close": pl.Float64,
                "suspended": pl.Boolean,
                "turnover_mean_20d": pl.Float64,
                "total_mv": pl.Float64,
                "deducted_ep_ttm": pl.Float64,
            }
        )

    max_sig_day = sig_day_list[-1]
    need_amount_mean_20d = float(cfg.get("min_amount_mean_20d") or 0.0) > 0.0
    need_ma60_bias = (cfg.get("min_ma60_bias") is not None) or (cfg.get("max_ma60_bias") is not None)

    base_cols = [c for c in ("symbol", "trade_date", "close", "suspended") if c in bars_df.columns]
    if not need_amount_mean_20d and not need_ma60_bias:
        panel_df = (
            bars_df.filter(pl.col("trade_date").is_in(sig_day_list))
            .select(base_cols)
        )
    else:
        sel_cols = list(base_cols)
        if need_amount_mean_20d and "amount" in bars_df.columns and "amount" not in sel_cols:
            sel_cols.append("amount")
        has_adj_close = "adj_close" in bars_df.columns
        if need_ma60_bias:
            if has_adj_close:
                if "adj_close" not in sel_cols:
                    sel_cols.append("adj_close")
            elif "adj_factor" in bars_df.columns and "adj_factor" not in sel_cols:
                sel_cols.append("adj_factor")

        sub_bars = (
            bars_df.filter(pl.col("trade_date") <= max_sig_day)
            .select(sel_cols)
            .sort(["symbol", "trade_date"])
        )
        roll_stage1: list[Any] = []
        out_roll_cols: list[str] = []
        if need_amount_mean_20d and "amount" in sub_bars.columns:
            roll_stage1.append(
                pl.col("amount")
                .rolling_mean(window_size=20, min_samples=20)
                .over("symbol")
                .alias("amount_mean_20d")
            )
            out_roll_cols.append("amount_mean_20d")
        if need_ma60_bias:
            if not has_adj_close and "adj_factor" in sub_bars.columns:
                sub_bars = sub_bars.with_columns(
                    (pl.col("close") * pl.col("adj_factor")).alias("adj_close")
                )
            if "adj_close" in sub_bars.columns:
                roll_stage1.append(
                    pl.col("adj_close")
                    .rolling_mean(window_size=60, min_samples=60)
                    .over("symbol")
                    .alias("_ma60_adj")
                )
                out_roll_cols.append("ma60_bias")
        if roll_stage1:
            sub_bars = sub_bars.with_columns(roll_stage1)
        if "ma60_bias" in out_roll_cols:
            sub_bars = sub_bars.with_columns(
                pl.when(pl.col("adj_close").is_not_null() & (pl.col("_ma60_adj") > 0))
                .then((pl.col("adj_close") / pl.col("_ma60_adj") - 1.0) * 100.0)
                .otherwise(None)
                .alias("ma60_bias")
            )
        panel_df = (
            sub_bars.filter(pl.col("trade_date").is_in(sig_day_list))
            .select([*base_cols, *out_roll_cols])
        )
        del sub_bars

    if panel_df.height == 0:
        return panel_df

    # 2. daily_metrics：总市值直接按信号日裁剪；20日连续换手率仅保留必需窗口并零哈希去重后立刻裁剪至信号日
    dm_raw = hist_panel.aux_tables.get("daily_metrics")
    if dm_raw is None or dm_raw.height == 0:
        panel_df = panel_df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("turnover_mean_20d"),
            pl.lit(None, dtype=pl.Float64).alias("total_mv"),
        )
    else:
        mv_expr = (
            pl.col("total_mv").cast(pl.Float64).alias("total_mv")
            if "total_mv" in dm_raw.columns
            else pl.lit(None, dtype=pl.Float64).alias("total_mv")
        )
        dm_mv = (
            dm_raw.filter(pl.col("trade_date").is_in(sig_day_list))
            .select(
                [
                    pl.col("symbol").cast(pl.String).alias("symbol"),
                    pl.col("trade_date").cast(pl.String).alias("trade_date"),
                    mv_expr,
                ]
            )
            .unique(subset=["symbol", "trade_date"], keep="last", maintain_order=True)
        )
        panel_df = panel_df.join(dm_mv, on=["symbol", "trade_date"], how="left")
        del dm_mv

        cal_src = hist_panel.all_loaded_days if hist_panel.all_loaded_days else hist_panel.trading_days
        cal_sorted = sorted(set(str(d) for d in cal_src))
        cal_idx_map = {d: i for i, d in enumerate(cal_sorted)}
        needed_indices: set[int] = set()
        sig_td_idx_list: list[int] = []
        for sd in sig_day_list:
            idx = cal_idx_map.get(sd)
            if idx is not None:
                sig_td_idx_list.append(idx)
                for k in range(max(0, idx - 19), idx + 1):
                    needed_indices.add(k)

        if "turnover_rate" in dm_raw.columns and needed_indices and sig_td_idx_list:
            sorted_needed_idx = sorted(needed_indices)
            needed_dates = [cal_sorted[i] for i in sorted_needed_idx]
            cal_needed_df = pl.DataFrame(
                {"trade_date": needed_dates, "_td_idx": sorted_needed_idx},
                schema={"trade_date": pl.String, "_td_idx": pl.Int32},
            )
            # 先按交易日索引映射并稳定排序去重（keep="last"），避免千万行字符串哈希表开销
            dm_to = (
                dm_raw.select(
                    [
                        pl.col("symbol").cast(pl.String).alias("symbol"),
                        pl.col("trade_date").cast(pl.String).alias("trade_date"),
                        pl.col("turnover_rate").cast(pl.Float64).alias("turnover_rate"),
                    ]
                )
                .join(cal_needed_df, on="trade_date", how="inner")
                .drop("trade_date")
                .sort(["symbol", "_td_idx"], maintain_order=True)
                .filter(
                    (
                        (pl.col("symbol") != pl.col("symbol").shift(-1))
                        | (pl.col("_td_idx") != pl.col("_td_idx").shift(-1))
                    ).fill_null(True)
                )
                .filter(
                    pl.col("turnover_rate").is_not_null()
                    & pl.col("turnover_rate").is_finite()
                    & (pl.col("turnover_rate") > 0)
                )
                .with_columns(
                    pl.col("turnover_rate")
                    .rolling_mean(window_size=20, min_samples=20)
                    .over("symbol")
                    .alias("_to_m20"),
                    (pl.col("_td_idx") - pl.col("_td_idx").shift(19).over("symbol")).alias("_td_span"),
                )
                .filter(pl.col("_td_idx").is_in(sig_td_idx_list))
                .with_columns(
                    pl.when(pl.col("_td_span") == 19)
                    .then(pl.col("_to_m20").round(6))
                    .otherwise(None)
                    .alias("turnover_mean_20d")
                )
                .join(cal_needed_df, on="_td_idx", how="inner")
                .select(["symbol", "trade_date", "turnover_mean_20d"])
            )
            panel_df = panel_df.join(dm_to, on=["symbol", "trade_date"], how="left")
            del dm_to
        else:
            panel_df = panel_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("turnover_mean_20d"))

    # 3. 仅在已缩减的信号日面板上挂接 ST、申万一级行业与 PIT 财报事件
    if "stock_st" in hist_panel.aux_tables:
        panel_df = join_pit_stock_st(panel_df, hist_panel.aux_tables["stock_st"])
    if "sw_industry" in hist_panel.aux_tables:
        panel_df = join_pit_sw_industry(panel_df, hist_panel.aux_tables["sw_industry"])
    if "financial_events" in hist_panel.aux_tables:
        panel_df = join_pit_financial_events(panel_df, hist_panel.aux_tables["financial_events"])
    elif "deducted_ep_ttm" not in panel_df.columns:
        panel_df = panel_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("deducted_ep_ttm"))

    return panel_df


def build_buffered_panel_signals(
    panel_df: Any,
    trading_days: Sequence[str],
    *,
    params: dict[str, Any] | None = None,
    rebalance_every_n_days: int = 20,
    signal_dates: Sequence[str] | None = None,
    benchmark_df: Any | None = None,
    restatement_cooldowns_df: Any | None = None,
) -> tuple[Any, dict[str, int]]:
    """在 Polars 面板上构建通用的 T 日盘后 Top-N 排序缓冲池 -> T+1 执行信号表（基于公开因子扣非 E/P 与 20 日换手率）。

    在 Polars 内向量化实现与 `factors/preprocess.py::preprocess_cross_section` 数学完全等价的
    三步截面预处理（3×MAD 去极值 -> 申万一级行业 + ln(total_mv) FWL OLS 中性化 -> ddof=1 Z-Score），
    并支持可选 PIT 财报更正冷却期表 `restatement_cooldowns_df` 严格买入排除。

    返回 `(signals_df, exec_day_caps)`，其中 `exec_day_caps[exec_date]` 记录当日有效持仓上限（含择时空仓 0）。
    """
    import polars as pl

    cfg = {**DEFAULT_BUFFERED_PANEL_PARAMS, **(params or {})}
    step = max(1, int(rebalance_every_n_days))

    empty_schema = {
        "signal_date": pl.String,
        "exec_date": pl.String,
        "symbol": pl.String,
        "rank": pl.Int32,
        "score": pl.Float64,
        "industry": pl.String,
        "target_weight_pct": pl.Float64,
        "ref_close": pl.Float64,
        "z_ep": pl.Float64,
        "z_neg_to": pl.Float64,
    }
    if panel_df is None or panel_df.height == 0 or len(trading_days) < 2:
        return pl.DataFrame(schema=empty_schema), {}

    td_list = list(trading_days)
    td_pos = {d: i for i, d in enumerate(td_list)}
    sig_to_exec: list[tuple[str, str]] = []
    if signal_dates is not None:
        for sd in signal_dates:
            idx = td_pos.get(str(sd))
            if idx is not None and idx < len(td_list) - 1:
                sig_to_exec.append((td_list[idx], td_list[idx + 1]))
    else:
        for idx in range(0, len(td_list) - 1, step):
            sig_to_exec.append((td_list[idx], td_list[idx + 1]))

    if not sig_to_exec:
        return pl.DataFrame(schema=empty_schema), {}

    # 可选宽基均线择时开关（严格 T 日收盘前已知，零未来函数）
    bench_ok_by_day: dict[str, bool] = {}
    bench_code = cfg.get("benchmark_index")
    if bench_code and benchmark_df is not None and benchmark_df.height > 0:
        ma_n = max(5, int(cfg.get("benchmark_ma_days") or 60))
        b_sub = (
            benchmark_df.filter(
                (pl.col("board_code") == str(bench_code).strip().upper())
                & pl.col("close").is_not_null()
                & (pl.col("close") > 0)
            )
            .sort("trade_date")
            .with_columns(
                pl.col("close").rolling_mean(window_size=ma_n, min_samples=ma_n).alias("_b_ma")
            )
        )
        for row in b_sub.select(["trade_date", "close", "_b_ma"]).iter_rows(named=True):
            if row["_b_ma"] is not None:
                bench_ok_by_day[str(row["trade_date"])] = float(row["close"]) >= float(row["_b_ma"])

    mad_n = cfg.get("winsorize_mad_n", DEFAULT_MAD_N)
    mad_scale = float(cfg.get("mad_scale", DEFAULT_MAD_SCALE))
    neu_ind = bool(cfg.get("neutralize_industry", True))
    neu_sz = bool(cfg.get("neutralize_size", True))
    w_ep = float(cfg.get("ep_weight", 0.5))
    w_to = float(cfg.get("low_turnover_weight", 0.5))
    buf_size = max(1, int(cfg.get("buffer_size", 30)))
    max_pos = max(0, int(cfg.get("max_positions", 10)))
    single_w = float(cfg.get("single_weight_pct", 9.0))

    exec_day_caps: dict[str, int] = {}
    active_sig_to_exec: list[tuple[str, str]] = []
    seen_active_sd: set[str] = set()
    for sd, ed in sig_to_exec:
        if bench_code and bench_ok_by_day.get(sd) is False:
            exec_day_caps[ed] = 0
            continue
        exec_day_caps[ed] = max_pos
        if sd not in seen_active_sd:
            seen_active_sd.add(sd)
            active_sig_to_exec.append((sd, ed))

    if not active_sig_to_exec:
        return pl.DataFrame(schema=empty_schema), exec_day_caps

    ind_col = "sw_industry_name" if "sw_industry_name" in panel_df.columns else None
    if neu_ind and ind_col is None:
        return pl.DataFrame(schema=empty_schema), exec_day_caps

    active_sig_days = [sd for sd, _ in active_sig_to_exec]

    # 先在 Polars 内一次性过滤所有信号日与基础排除条件
    cond = (
        pl.col("trade_date").is_in(active_sig_days)
        & (~pl.col("suspended").fill_null(False))
        & pl.col("close").is_not_null()
        & pl.col("close").is_finite()
        & (pl.col("close") > 0)
        & pl.col("deducted_ep_ttm").is_not_null()
        & pl.col("deducted_ep_ttm").is_finite()
        & pl.col("turnover_mean_20d").is_not_null()
        & pl.col("turnover_mean_20d").is_finite()
        & (pl.col("turnover_mean_20d") > 0)
        & pl.col("total_mv").is_not_null()
        & pl.col("total_mv").is_finite()
        & (pl.col("total_mv") > 0)
    )
    if cfg.get("exclude_bj", True):
        cond = cond & (~pl.col("symbol").str.ends_with(".BJ"))
    if cfg.get("exclude_st", True):
        if "is_st" in panel_df.columns:
            cond = cond & (~pl.col("is_st").fill_null(False))
        if "is_delisting_period" in panel_df.columns:
            cond = cond & (~pl.col("is_delisting_period").fill_null(False))
        if "is_risk_warning" in panel_df.columns:
            cond = cond & (~pl.col("is_risk_warning").fill_null(False))
    if float(cfg.get("min_price") or 0.0) > 0:
        cond = cond & (pl.col("close") >= float(cfg["min_price"]))
    if float(cfg.get("min_amount_mean_20d") or 0.0) > 0 and "amount_mean_20d" in panel_df.columns:
        cond = cond & pl.col("amount_mean_20d").is_not_null() & (pl.col("amount_mean_20d") >= float(cfg["min_amount_mean_20d"]))
    if float(cfg.get("min_total_mv") or 0.0) > 0:
        cond = cond & (pl.col("total_mv") >= float(cfg["min_total_mv"]))
    if cfg.get("require_positive_deducted_profit"):
        cond = cond & (pl.col("deducted_ep_ttm") > 0)
    if cfg.get("min_earnings_cash_content") is not None and "earnings_cash_content_ttm" in panel_df.columns:
        cond = cond & pl.col("earnings_cash_content_ttm").is_not_null() & (
            pl.col("earnings_cash_content_ttm") >= float(cfg["min_earnings_cash_content"])
        )
    if cfg.get("min_roe_ttm") is not None and "roe_ttm" in panel_df.columns:
        cond = cond & pl.col("roe_ttm").is_not_null() & (pl.col("roe_ttm") >= float(cfg["min_roe_ttm"]))
    if cfg.get("min_ma60_bias") is not None and "ma60_bias" in panel_df.columns:
        cond = cond & pl.col("ma60_bias").is_not_null() & (pl.col("ma60_bias") >= float(cfg["min_ma60_bias"]))
    if cfg.get("max_ma60_bias") is not None and "ma60_bias" in panel_df.columns:
        cond = cond & pl.col("ma60_bias").is_not_null() & (pl.col("ma60_bias") <= float(cfg["max_ma60_bias"]))

    if ind_col is not None:
        ind_stripped = pl.col(ind_col).cast(pl.String).str.strip_chars()
        ind_expr = (
            pl.when(ind_stripped.is_not_null() & (ind_stripped.str.len_chars() > 0))
            .then(ind_stripped)
            .otherwise(None)
            .alias("_ind")
        )
    else:
        ind_expr = pl.lit(None, dtype=pl.String).alias("_ind")

    sub = (
        panel_df.filter(cond)
        .select(
            [
                pl.col("trade_date").cast(pl.String).alias("trade_date"),
                pl.col("symbol").cast(pl.String).alias("symbol"),
                pl.col("close").cast(pl.Float64).alias("ref_close"),
                pl.col("deducted_ep_ttm").cast(pl.Float64).alias("_ep"),
                (-pl.col("turnover_mean_20d").cast(pl.Float64)).alias("_neg_to"),
                pl.col("total_mv").cast(pl.Float64).log().alias("_log_mv"),
                ind_expr,
            ]
        )
        .unique(subset=["trade_date", "symbol"], keep="last", maintain_order=True)
    )
    if neu_ind:
        sub = sub.filter(pl.col("_ind").is_not_null())

    # 可选严格 PIT 财报更正冷却期买入/选股排除（cooldown_start <= trade_date <= cooldown_end）
    if restatement_cooldowns_df is not None and restatement_cooldowns_df.height > 0 and sub.height > 0:
        cd = (
            restatement_cooldowns_df.select(
                [
                    pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
                    pl.col("cooldown_start").cast(pl.String).alias("_cd_start"),
                    pl.col("cooldown_end").cast(pl.String).alias("_cd_end"),
                ]
            )
            .filter(
                pl.col("symbol").is_not_null()
                & pl.col("_cd_start").is_not_null()
                & pl.col("_cd_end").is_not_null()
            )
        )
        if cd.height > 0:
            blocked = (
                sub.select(["trade_date", "symbol"])
                .join(cd, on="symbol", how="inner")
                .filter(
                    (pl.col("trade_date") >= pl.col("_cd_start"))
                    & (pl.col("trade_date") <= pl.col("_cd_end"))
                )
                .select(["trade_date", "symbol"])
                .unique()
            )
            if blocked.height > 0:
                sub = sub.join(blocked, on=["trade_date", "symbol"], how="anti")

    sub = sub.filter(pl.len().over("trade_date") >= 2)
    if sub.height == 0:
        return pl.DataFrame(schema=empty_schema), exec_day_caps

    # Step 1: 截面 3×MAD 去极值（MAD=0 时回退平均绝对偏差，与 factors/preprocess.py 完全一致）
    if mad_n is not None and float(mad_n) > 0.0:
        mad_mult = float(mad_n) * mad_scale
        sub = (
            sub.with_columns(
                pl.col("_ep").median().over("trade_date").alias("_med_ep"),
                pl.col("_neg_to").median().over("trade_date").alias("_med_to"),
            )
            .with_columns(
                (pl.col("_ep") - pl.col("_med_ep")).abs().alias("_ad_ep"),
                (pl.col("_neg_to") - pl.col("_med_to")).abs().alias("_ad_to"),
            )
            .with_columns(
                pl.col("_ad_ep").median().over("trade_date").alias("_mad_ep"),
                pl.col("_ad_ep").mean().over("trade_date").alias("_mean_ad_ep"),
                pl.col("_ad_to").median().over("trade_date").alias("_mad_to"),
                pl.col("_ad_to").mean().over("trade_date").alias("_mean_ad_to"),
            )
            .with_columns(
                pl.when(pl.col("_mad_ep") > 0.0)
                .then(pl.col("_mad_ep"))
                .otherwise(pl.col("_mean_ad_ep"))
                .alias("_sp_ep"),
                pl.when(pl.col("_mad_to") > 0.0)
                .then(pl.col("_mad_to"))
                .otherwise(pl.col("_mean_ad_to"))
                .alias("_sp_to"),
            )
            .with_columns(
                pl.when(pl.col("_sp_ep") > 0.0)
                .then(
                    pl.col("_ep").clip(
                        pl.col("_med_ep") - mad_mult * pl.col("_sp_ep"),
                        pl.col("_med_ep") + mad_mult * pl.col("_sp_ep"),
                    )
                )
                .otherwise(pl.col("_ep"))
                .alias("_w_ep"),
                pl.when(pl.col("_sp_to") > 0.0)
                .then(
                    pl.col("_neg_to").clip(
                        pl.col("_med_to") - mad_mult * pl.col("_sp_to"),
                        pl.col("_med_to") + mad_mult * pl.col("_sp_to"),
                    )
                )
                .otherwise(pl.col("_neg_to"))
                .alias("_w_to"),
            )
        )
    else:
        sub = sub.with_columns(
            pl.col("_ep").alias("_w_ep"),
            pl.col("_neg_to").alias("_w_to"),
        )

    # Step 2: 申万一级行业 + ln(total_mv) Frisch-Waugh-Lovell 精确 OLS 残差中性化
    if neu_ind or neu_sz:
        grp_keys: Any = ["trade_date", "_ind"] if neu_ind else "trade_date"
        demean_exprs: list[Any] = [
            (pl.col("_w_ep") - pl.col("_w_ep").mean().over(grp_keys)).alias("_y_ep"),
            (pl.col("_w_to") - pl.col("_w_to").mean().over(grp_keys)).alias("_y_to"),
        ]
        if neu_sz:
            demean_exprs.append((pl.col("_log_mv") - pl.col("_log_mv").mean().over(grp_keys)).alias("_s_tilde"))
        sub = sub.with_columns(demean_exprs)

        if neu_sz:
            sub = (
                sub.with_columns(
                    (pl.col("_s_tilde") * pl.col("_s_tilde")).sum().over("trade_date").alias("_ss_s"),
                    (pl.col("_s_tilde") * pl.col("_y_ep")).sum().over("trade_date").alias("_sp_sy_ep"),
                    (pl.col("_s_tilde") * pl.col("_y_to")).sum().over("trade_date").alias("_sp_sy_to"),
                )
                .with_columns(
                    pl.when(pl.col("_ss_s") > 1e-12)
                    .then(pl.col("_y_ep") - (pl.col("_sp_sy_ep") / pl.col("_ss_s")) * pl.col("_s_tilde"))
                    .otherwise(pl.col("_y_ep"))
                    .alias("_n_ep"),
                    pl.when(pl.col("_ss_s") > 1e-12)
                    .then(pl.col("_y_to") - (pl.col("_sp_sy_to") / pl.col("_ss_s")) * pl.col("_s_tilde"))
                    .otherwise(pl.col("_y_to"))
                    .alias("_n_to"),
                )
            )
        else:
            sub = sub.with_columns(
                pl.col("_y_ep").alias("_n_ep"),
                pl.col("_y_to").alias("_n_to"),
            )
    else:
        sub = sub.with_columns(
            pl.col("_w_ep").alias("_n_ep"),
            pl.col("_w_to").alias("_n_to"),
        )

    # Step 3: 截面样本标准差（ddof=1）Z-Score 标准化
    sub = (
        sub.with_columns(
            pl.col("_n_ep").mean().over("trade_date").alias("_zm_ep"),
            pl.col("_n_to").mean().over("trade_date").alias("_zm_to"),
            pl.len().over("trade_date").cast(pl.Float64).alias("_z_cnt"),
        )
        .with_columns(
            (
                ((pl.col("_n_ep") - pl.col("_zm_ep")) * (pl.col("_n_ep") - pl.col("_zm_ep")))
                .sum()
                .over("trade_date")
                / (pl.col("_z_cnt") - 1.0)
            ).alias("_zv_ep"),
            (
                ((pl.col("_n_to") - pl.col("_zm_to")) * (pl.col("_n_to") - pl.col("_zm_to")))
                .sum()
                .over("trade_date")
                / (pl.col("_z_cnt") - 1.0)
            ).alias("_zv_to"),
        )
        .with_columns(
            pl.when(pl.col("_zv_ep").is_not_null() & pl.col("_zv_ep").is_finite() & (pl.col("_zv_ep") > 1e-24))
            .then((pl.col("_n_ep") - pl.col("_zm_ep")) / pl.col("_zv_ep").sqrt())
            .otherwise(None)
            .alias("_z_ep"),
            pl.when(pl.col("_zv_to").is_not_null() & pl.col("_zv_to").is_finite() & (pl.col("_zv_to") > 1e-24))
            .then((pl.col("_n_to") - pl.col("_zm_to")) / pl.col("_zv_to").sqrt())
            .otherwise(None)
            .alias("_z_to"),
        )
        .filter(pl.col("_z_ep").is_not_null() & pl.col("_z_to").is_not_null())
    )

    if sub.height == 0:
        return pl.DataFrame(schema=empty_schema), exec_day_caps

    day_map_df = pl.DataFrame(
        {
            "trade_date": [sd for sd, _ in active_sig_to_exec],
            "exec_date": [ed for _, ed in active_sig_to_exec],
        },
        schema={"trade_date": pl.String, "exec_date": pl.String},
    )

    out = (
        sub.with_columns(
            (w_ep * pl.col("_z_ep") + w_to * pl.col("_z_to")).round(8).alias("score"),
            pl.col("_z_ep").round(6).alias("z_ep"),
            pl.col("_z_to").round(6).alias("z_neg_to"),
        )
        .sort(["trade_date", "score", "symbol"], descending=[False, True, False])
        .with_columns(pl.col("symbol").cum_count().over("trade_date").cast(pl.Int32).alias("rank"))
        .filter(pl.col("rank") <= buf_size)
        .join(day_map_df, on="trade_date", how="inner")
        .with_columns(pl.lit(single_w, dtype=pl.Float64).alias("target_weight_pct"))
        .select(
            [
                pl.col("trade_date").alias("signal_date"),
                pl.col("exec_date"),
                pl.col("symbol"),
                pl.col("rank"),
                pl.col("score"),
                pl.col("_ind").alias("industry"),
                pl.col("target_weight_pct"),
                pl.col("ref_close"),
                pl.col("z_ep"),
                pl.col("z_neg_to"),
            ]
        )
        .sort(["signal_date", "rank"])
    )
    return out, exec_day_caps


@dataclass(frozen=True)
class BufferedSignalItem:
    """单条缓冲区调仓候选信号（用于整数分内核执行）。"""

    day_idx: int
    sym_idx: int
    rank: int
    industry: str | None
    target_weight_pct: float
    ref_close: float | None = None
    max_price: float | None = None


def run_buffered_rebalance_kernel(
    market: KernelMarketData,
    signals: Sequence[BufferedSignalItem],
    rebalance_day_caps: dict[int, int],
    *,
    buffer_size: int = 30,
    max_per_industry: int = 3,
    min_confirm_gain_pct: float | None = None,
    max_confirm_gain_pct: float | None = None,
    stop_loss_pct: float | None = None,
    trailing_activate_pct: float | None = None,
    trailing_drawdown_pct: float | None = None,
    prev_close_by_day_sym: dict[tuple[int, int], float] | None = None,
    sym_industry_lookup: Callable[[int, int], str | None] | None = None,
    extra_exit_predicate: Callable[[int, int, int, int], str | None] | None = None,
    initial_cash_cents: int = 100_000_000,
    fees: FeeConfig = FeeConfig(),
    corp_actions: Sequence[KernelCorpActionSpec] = (),
    carry_pending_sells: bool = False,
    symbol_migrations: Sequence[KernelSymbolMigrationSpec] = (),
    backend: str = "auto",
    max_daily_amount_participation_pct: float | None = None,
) -> KernelRunOutput:
    """整数分确定性 Top-N 缓冲区调仓内核（Rust C-ABI 优先，同契约纯 Python 回退，0 分误差对齐）。

    执行顺序（严格 T+1、主板 100 股整手 / 科创板 200 股起 1 股递增、涨停不买/跌停不卖/停牌拒单、分红送转守恒）：
    1. 跨日解锁 T+1 -> 1:1 证券代码迁移 -> 除权分红送转结算；
    2. （开启 `carry_pending_sells` 时）按代码升序顺延重试前序跌停/停牌未成交的全额清仓卖单；
    3. 每日硬退出检查（止损 / 移动止盈 / 可选自定义退出回调）；
    4. 在调仓执行日：
       - 先卖出跌出前 `buffer_size` 名缓冲区或超出单行业 `max_per_industry` 上限的持仓（或当日上限=0清仓）；
       - 再按卖出后真实持仓与行业占位，严格按 `rank 1..max_pos` 优先、不足顺延至 `max_pos+1..buffer_size` 补位，
         校验尾盘涨跌幅区间、单行业上限与持仓总数上限后提交买单。
    """
    t0 = time_mod.monotonic()
    norm_backend = backend.strip().lower()
    if norm_backend not in ("auto", "rust", "rust_cdylib", "python"):
        raise ValueError(f"不支持的回测撮合后端: {backend!r}（仅支持 'auto' / 'rust' / 'python'）")

    has_py_callbacks = extra_exit_predicate is not None or sym_industry_lookup is not None
    if has_py_callbacks:
        if norm_backend in ("rust", "rust_cdylib"):
            raise ValueError(
                "Rust 缓冲区调仓核暂不支持 Python 回调（extra_exit_predicate / sym_industry_lookup），请改用 backend='auto' 或 'python'"
            )
        actual_backend, lib = "python", None
    else:
        actual_backend, lib = _resolve_backend(norm_backend)

    c_fees = _fee_to_c(fees)
    ca_buf, n_ca = _pack_corp_actions(corp_actions)
    mig_buf, n_mig = _pack_symbol_migrations(symbol_migrations)

    if market.n_days == 0:
        return KernelRunOutput(
            backend=actual_backend,
            nav_points=[],
            trades=[],
            elapsed_sec=round(time_mod.monotonic() - t0, 6),
        )

    sl_bps = int(round(stop_loss_pct * 100)) if stop_loss_pct is not None else 0
    ta_bps = int(round(trailing_activate_pct * 100)) if trailing_activate_pct is not None else 0
    td_bps = int(round(trailing_drawdown_pct * 100)) if trailing_drawdown_pct is not None else 0
    max_ind = max(0, int(max_per_industry or 0))
    buf_n = max(1, int(buffer_size))
    has_min_cg = min_confirm_gain_pct is not None
    has_max_cg = max_confirm_gain_pct is not None
    min_cg_micro = to_signed_micro(min_confirm_gain_pct) if has_min_cg else 0
    max_cg_micro = to_signed_micro(max_confirm_gain_pct) if has_max_cg else 0
    cap_pct = validate_participation_pct(max_daily_amount_participation_pct)
    cap_micro = to_micro(cap_pct) if cap_pct is not None else 0

    ca_ref_micro_by_day_sym: dict[tuple[int, int], int] = {}
    for i in range(n_ca):
        ca = ca_buf[i]
        d_i = int(ca.day_idx)
        if 0 <= d_i < market.n_days and int(ca.ref_price_micro) > 0:
            ca_ref_micro_by_day_sym[(d_i, int(ca.sym_idx))] = int(ca.ref_price_micro)

    if actual_backend == "rust_cdylib" and lib is not None:
        ind_to_id: dict[str, int] = {}
        n_sigs = len(signals)
        c_sigs = (
            (CBufferedSignalInput * n_sigs)()
            if n_sigs > 0
            else ctypes.POINTER(CBufferedSignalInput)()
        )
        for i, sg in enumerate(signals):
            ind_id = 0
            if sg.industry:
                ind_id = ind_to_id.get(sg.industry, 0)
                if ind_id == 0:
                    ind_id = len(ind_to_id) + 1
                    ind_to_id[sg.industry] = ind_id
            prev_c_m = 0
            if has_min_cg or has_max_cg:
                key = (sg.day_idx, sg.sym_idx)
                if prev_close_by_day_sym is not None:
                    prev_c_m = to_micro(prev_close_by_day_sym.get(key))
                if prev_c_m <= 0:
                    prev_c_m = ca_ref_micro_by_day_sym.get(key, 0)
                if prev_c_m <= 0:
                    prev_c_m = to_micro(sg.ref_close)
            c_sigs[i] = CBufferedSignalInput(
                day_idx=int(sg.day_idx),
                sym_idx=int(sg.sym_idx),
                rank=int(sg.rank),
                industry_id=ind_id,
                target_weight_scaled=to_micro(sg.target_weight_pct),
                prev_close_micro=prev_c_m,
                max_price_micro=to_micro(sg.max_price),
            )

        day_max_positions = [
            int(rebalance_day_caps[d]) if d in rebalance_day_caps else -1
            for d in range(market.n_days)
        ]
        c_cfg = CBufferedRebalanceConfig(
            buffer_size=buf_n,
            max_per_industry=max_ind,
            has_min_confirm_gain=1 if has_min_cg else 0,
            has_max_confirm_gain=1 if has_max_cg else 0,
            carry_pending_sells=1 if carry_pending_sells else 0,
            reserved=0,
            min_confirm_gain_micro=min_cg_micro,
            max_confirm_gain_micro=max_cg_micro,
            stop_loss_bps=sl_bps,
            trailing_activate_bps=ta_bps,
            trailing_drawdown_bps=td_bps,
            max_participation_pct_micro=cap_micro,
        )
        return run_buffered_rebalance_rust(
            lib,
            market,
            c_sigs,
            n_sigs,
            day_max_positions,
            c_cfg,
            initial_cash_cents=initial_cash_cents,
            c_fees=c_fees,
            ca_buf=ca_buf,
            n_ca=n_ca,
            mig_buf=mig_buf,
            n_mig=n_mig,
            t0=t0,
        )

    ca_by_day: list[list[CCorpAction]] = [[] for _ in range(market.n_days)]
    for i in range(n_ca):
        ca = ca_buf[i]
        d_i = int(ca.day_idx)
        if 0 <= d_i < market.n_days:
            ca_by_day[d_i].append(ca)

    mig_by_day: list[list[CSymbolMigration]] = [[] for _ in range(market.n_days)]
    for i in range(n_mig):
        mig = mig_buf[i]
        d_i = int(mig.day_idx)
        if 0 <= d_i < market.n_days:
            mig_by_day[d_i].append(mig)

    sig_by_day: list[list[BufferedSignalItem]] = [[] for _ in range(market.n_days)]
    for sg in signals:
        if 0 <= sg.day_idx < market.n_days:
            sig_by_day[sg.day_idx].append(sg)
    for d_list in sig_by_day:
        if d_list:
            d_list.sort(key=lambda x: (x.rank, x.sym_idx))

    def _trunc_div(a: int, b: int) -> int:
        return a // b if a >= 0 else -((-a) // b)

    eng = _PyEngineState(initial_cash_cents, c_fees, market.n_symbols)
    nav_pts: list[Any] = []
    emitted_out: list[tuple[COrderOutput, str]] = []
    # 记录建仓时的行业，若当日信号不含该持仓则回退 lookup 或建仓行业
    known_ind: dict[int, str | None] = {}

    for d in range(market.n_days):
        if market.day_is_trading[d] == 0:
            c_nav = eng.update_eod_peaks_and_snapshot(market, d, 0, 0)
            nav_pts.append(_c_nav_to_point(c_nav, market.dates, initial_cash_cents))
            continue

        eng.rollover_day()
        for mig in mig_by_day[d]:
            if eng.apply_symbol_migration(mig):
                old_s = int(mig.old_sym_idx)
                new_s = int(mig.new_sym_idx)
                old_ind = known_ind.pop(old_s, None)
                if not known_ind.get(new_s) and old_ind:
                    known_ind[new_s] = old_ind
        ca_applied = 0
        div_cash = 0
        for ca in ca_by_day[d]:
            applied, inflow = eng.apply_corp_action(ca)
            if applied:
                ca_applied += 1
                div_cash += inflow

        exited_today: set[int] = set()
        attempted_exit_today: set[int] = set()
        had_blocked_sell_today = False

        # 0. 顺延重试前序跌停/停牌未成交卖单（在代码迁移与除权送转之后，自动包含送转新增可卖股）
        if carry_pending_sells and eng.active_syms:
            for s in list(eng.active_syms):
                if eng.pending_sell_reason[s] == 0:
                    continue
                if eng.total_shares[s] <= 0:
                    eng.pending_sell_reason[s] = 0
                    continue
                sellable = eng.sellable_shares[s]
                if sellable <= 0:
                    continue
                ord_in = COrderInput(
                    day_idx=d, sym_idx=s, side=SIDE_SELL, reserved=0, shares=sellable, max_price_micro=0
                )
                res = eng.execute_order(market, ord_in)
                emitted_out.append((res, PENDING_SELL_RETRY_NOTE))
                if int(res.reject_code) == REJECT_NONE and int(res.filled_shares) > 0:
                    if eng.total_shares[s] == 0:
                        eng.pending_sell_reason[s] = 0
                    exited_today.add(s)
                    attempted_exit_today.add(s)
                else:
                    if int(res.reject_code) in (REJECT_LIMIT_DOWN, REJECT_SUSPENDED):
                        had_blocked_sell_today = True
                    attempted_exit_today.add(s)

        # 1. 每日硬止损 / 移动止盈 / 自定义退出检查
        if sl_bps < 0 or (ta_bps > 0 and td_bps > 0) or extra_exit_predicate is not None:
            for s in list(eng.active_syms):
                if carry_pending_sells and s in attempted_exit_today:
                    continue
                tot = eng.total_shares[s]
                sellable = eng.sellable_shares[s]
                if tot <= 0 or sellable <= 0:
                    continue
                b_idx = market.get_bar_idx(d, s)
                exit_reason: str | None = None
                if (
                    b_idx >= 0
                    and market.bar_suspended[b_idx] == 0
                    and market.bar_exec_price_micro[b_idx] > 0
                    and eng.cost_basis_cents[s] > 0
                ):
                    exec_px = int(market.bar_exec_price_micro[b_idx])
                    avg_cost_micro = _round_div_half_up(eng.cost_basis_cents[s] * 10_000, tot)
                    if avg_cost_micro > 0:
                        ret_bps = _trunc_div((exec_px - avg_cost_micro) * 10_000, avg_cost_micro)
                        if sl_bps < 0 and ret_bps <= sl_bps:
                            exit_reason = "硬止损退出"
                        elif ta_bps > 0 and td_bps > 0:
                            peak_px = max(eng.peak_price_micro[s], exec_px)
                            if peak_px > 0:
                                peak_gain_bps = _trunc_div((peak_px - avg_cost_micro) * 10_000, avg_cost_micro)
                                dd_bps = _trunc_div((exec_px - peak_px) * 10_000, peak_px)
                                if peak_gain_bps >= ta_bps and dd_bps <= -td_bps:
                                    exit_reason = "移动止盈退出"
                    if exit_reason is None and extra_exit_predicate is not None:
                        exit_reason = extra_exit_predicate(d, s, exec_px, eng.cost_basis_cents[s])
                if exit_reason is not None:
                    ord_in = COrderInput(
                        day_idx=d, sym_idx=s, side=SIDE_SELL, reserved=0, shares=sellable, max_price_micro=0
                    )
                    res = eng.execute_order(market, ord_in)
                    emitted_out.append((res, exit_reason))
                    if int(res.reject_code) == REJECT_NONE and int(res.filled_shares) > 0:
                        if eng.total_shares[s] == 0:
                            eng.pending_sell_reason[s] = 0
                        exited_today.add(s)
                    elif int(res.reject_code) in (REJECT_LIMIT_DOWN, REJECT_SUSPENDED):
                        had_blocked_sell_today = True
                        if carry_pending_sells:
                            eng.pending_sell_reason[s] = 1
                            attempted_exit_today.add(s)

        # 2. 调仓执行日：先执行前 buffer_size 缓冲区退出与单行业超限退出，再按 1..max_pos 优先 + 11..buffer_size 顺延补位
        if d in rebalance_day_caps:
            day_max_pos = int(rebalance_day_caps[d])
            day_sigs = sig_by_day[d]
            buf_map: dict[int, BufferedSignalItem] = {}
            for sg in day_sigs:
                if sg.rank <= buf_n and 0 <= sg.sym_idx < market.n_symbols:
                    buf_map[sg.sym_idx] = sg
                    if sg.industry:
                        known_ind[sg.sym_idx] = sg.industry

            # 2a. 缓冲区卖出判定
            if eng.active_syms:
                in_buf_held: list[tuple[int, int, str | None]] = []
                to_sell: list[tuple[int, str]] = []
                for s in list(eng.active_syms):
                    if eng.total_shares[s] <= 0:
                        continue
                    if day_max_pos <= 0:
                        to_sell.append((s, "择时空仓清仓退出"))
                        continue
                    sg_hit = buf_map.get(s)
                    if sg_hit is None:
                        to_sell.append((s, f"跌出前 {buf_n} 名缓冲区退出"))
                    else:
                        ind_s = sg_hit.industry or (sym_industry_lookup(d, s) if sym_industry_lookup else None) or known_ind.get(s)
                        in_buf_held.append((sg_hit.rank, s, ind_s))

                if max_ind > 0 and in_buf_held:
                    in_buf_held.sort(key=lambda item: (item[0], item[1]))
                    kept_ind_cnt: dict[str, int] = {}
                    for rk, s, ind_s in in_buf_held:
                        if ind_s and kept_ind_cnt.get(ind_s, 0) >= max_ind:
                            to_sell.append((s, f"超出单行业上限 {max_ind} 只退出"))
                        elif ind_s:
                            kept_ind_cnt[ind_s] = kept_ind_cnt.get(ind_s, 0) + 1

                for s, reason_txt in sorted(to_sell, key=lambda x: x[0]):
                    if carry_pending_sells and s in attempted_exit_today:
                        continue
                    sellable = eng.sellable_shares[s]
                    if sellable <= 0:
                        continue
                    ord_in = COrderInput(
                        day_idx=d, sym_idx=s, side=SIDE_SELL, reserved=0, shares=sellable, max_price_micro=0
                    )
                    res = eng.execute_order(market, ord_in)
                    emitted_out.append((res, reason_txt))
                    if int(res.reject_code) == REJECT_NONE and int(res.filled_shares) > 0:
                        if eng.total_shares[s] == 0:
                            eng.pending_sell_reason[s] = 0
                        exited_today.add(s)
                    elif int(res.reject_code) in (REJECT_LIMIT_DOWN, REJECT_SUSPENDED):
                        had_blocked_sell_today = True
                        if carry_pending_sells:
                            eng.pending_sell_reason[s] = 1
                            attempted_exit_today.add(s)

            # 2b. 按卖出后真实剩余持仓统计行业占位并依次补位（rank 1..max_pos 优先，不足顺延至 11..buffer_size）
            if day_max_pos > 0 and day_sigs:
                ind_counts_now: dict[str, int] = {}
                for s in eng.active_syms:
                    if eng.total_shares[s] <= 0:
                        continue
                    sg_hit = buf_map.get(s)
                    ind_s = (
                        (sg_hit.industry if sg_hit is not None else None)
                        or (sym_industry_lookup(d, s) if sym_industry_lookup else None)
                        or known_ind.get(s)
                    )
                    if ind_s:
                        ind_counts_now[ind_s] = ind_counts_now.get(ind_s, 0) + 1

                for sg in day_sigs:
                    if sg.rank > buf_n:
                        break
                    s = sg.sym_idx
                    if s < 0 or s >= market.n_symbols:
                        continue
                    if eng.total_shares[s] > 0 or s in exited_today:
                        continue
                    if len(eng.active_syms) >= day_max_pos:
                        break
                    ind_s = sg.industry
                    if max_ind > 0 and ind_s and ind_counts_now.get(ind_s, 0) >= max_ind:
                        continue
                    w_scaled = to_micro(sg.target_weight_pct)
                    if w_scaled <= 0:
                        continue

                    b_idx = market.get_bar_idx(d, s)
                    if b_idx < 0 or market.bar_suspended[b_idx] != 0 or market.bar_exec_price_micro[b_idx] <= 0:
                        continue

                    exec_px_m = int(market.bar_exec_price_micro[b_idx])
                    lu_m = int(market.bar_limit_up_micro[b_idx])
                    ld_m = int(market.bar_limit_down_micro[b_idx])

                    # T+1 复核区间检查（严格整数微单位口径，与 Rust 核零偏差）
                    eff_max_px_m = to_micro(sg.max_price)
                    if has_min_cg or has_max_cg:
                        prev_c_m = 0
                        if prev_close_by_day_sym is not None:
                            prev_c_m = to_micro(prev_close_by_day_sym.get((d, s)))
                        if prev_c_m <= 0:
                            prev_c_m = ca_ref_micro_by_day_sym.get((d, s), 0)
                        if prev_c_m <= 0:
                            prev_c_m = to_micro(sg.ref_close)
                        if prev_c_m > 0:
                            diff_scaled = (exec_px_m - prev_c_m) * 100_000_000
                            if has_min_cg and diff_scaled < min_cg_micro * prev_c_m:
                                continue
                            if has_max_cg and diff_scaled > max_cg_micro * prev_c_m:
                                continue
                            if lu_m > 0 and exec_px_m >= lu_m - LIMIT_EPS_MICRO:
                                continue
                            if ld_m > 0 and exec_px_m <= ld_m + LIMIT_EPS_MICRO:
                                continue
                            if has_max_cg and eff_max_px_m <= 0:
                                cap_cents = _round_div_half_up(
                                    prev_c_m * (100_000_000 + max_cg_micro),
                                    1_000_000_000_000,
                                )
                                cap_m = cap_cents * 10_000 if cap_cents > 0 else 0
                                if lu_m > 0:
                                    lu_cap_cents = _round_div_half_up(lu_m - 10_000, 10_000)
                                    lu_cap_m = lu_cap_cents * 10_000 if lu_cap_cents > 0 else 0
                                    cap_m = min(cap_m, lu_cap_m)
                                eff_max_px_m = cap_m

                    is_star = market.is_star(s)
                    min_sh = STAR_MIN_SHARES if is_star else MAIN_LOT_SHARES
                    eq = eng.compute_equity_with_exec_prices(market, d)
                    sh = _compute_target_buy_shares(eq, w_scaled, exec_px_m, is_star=is_star)
                    if sh < min_sh:
                        continue

                    ord_in = COrderInput(
                        day_idx=d,
                        sym_idx=s,
                        side=SIDE_BUY,
                        reserved=0,
                        shares=sh,
                        max_price_micro=eff_max_px_m,
                    )
                    res = eng.execute_order(market, ord_in, cap_micro)
                    if int(res.reject_code) == REJECT_INSUFFICIENT_CASH and had_blocked_sell_today:
                        res.reject_code = REJECT_INSUFFICIENT_CASH_LOCKED_BY_SELL
                    emitted_out.append((res, f"缓冲区第{sg.rank}名买入"))
                    if int(res.reject_code) == REJECT_NONE and int(res.filled_shares) > 0:
                        if ind_s:
                            ind_counts_now[ind_s] = ind_counts_now.get(ind_s, 0) + 1
                            known_ind[s] = ind_s

        c_nav = eng.update_eod_peaks_and_snapshot(market, d, ca_applied, div_cash)
        nav_pts.append(_c_nav_to_point(c_nav, market.dates, initial_cash_cents))

    trades_out = [
        _c_order_out_to_record(o, market.dates, market.symbols, note=note)
        for o, note in emitted_out
    ]
    return KernelRunOutput(
        backend="python",
        nav_points=nav_pts,
        trades=trades_out,
        elapsed_sec=round(time_mod.monotonic() - t0, 6),
    )


PRECOMPUTABLE_PUBLIC_FACTORS: dict[str, str] = {
    # 9 个纯日线量价因子
    "ret_5d": "%",
    "ret_20d": "%",
    "amount_mean_20d": "CNY",
    "ma10_bias": "%",
    "ma20_bias": "%",
    "ma60_bias": "%",
    "volatility_20d": "%",
    "pullback_high_10d": "%",
    "volume_ratio_5d": "ratio",
    # 3 个 daily_metrics 估值/规模/换手因子
    "turnover_mean_20d": "%",
    "book_to_market": "ratio",
    "log_market_cap": "ratio",
    # 5 个严格 PIT 财报事件因子
    "deducted_ep_ttm": "%",
    "roe_ttm": "%",
    "earnings_cash_content_ttm": "ratio",
    "revenue_growth_ttm": "%",
    "debt_to_assets": "%",
}

_PRECOMP_DAILY_BAR_FACTORS: tuple[str, ...] = (
    "ret_5d",
    "ret_20d",
    "amount_mean_20d",
    "ma10_bias",
    "ma20_bias",
    "ma60_bias",
    "volatility_20d",
    "pullback_high_10d",
    "volume_ratio_5d",
)
_PRECOMP_DAILY_METRICS_FACTORS: tuple[str, ...] = (
    "turnover_mean_20d",
    "book_to_market",
    "log_market_cap",
)
_PRECOMP_FINANCIAL_FACTORS: tuple[str, ...] = (
    "deducted_ep_ttm",
    "roe_ttm",
    "earnings_cash_content_ttm",
    "revenue_growth_ttm",
    "debt_to_assets",
)
_PRECOMP_FACTOR_WARMUP: dict[str, int] = {
    "ret_5d": 6,
    "ret_20d": 21,
    "amount_mean_20d": 20,
    "ma10_bias": 10,
    "ma20_bias": 20,
    "ma60_bias": 60,
    "volatility_20d": 21,
    "pullback_high_10d": 10,
    "volume_ratio_5d": 6,
    "turnover_mean_20d": 20,
    "book_to_market": 1,
    "log_market_cap": 1,
    "deducted_ep_ttm": 1,
    "roe_ttm": 1,
    "earnings_cash_content_ttm": 1,
    "revenue_growth_ttm": 1,
    "debt_to_assets": 1,
}
_PRECOMP_ROUND6_FACTORS: frozenset[str] = frozenset(
    {
        "ma60_bias",
        "volatility_20d",
        "pullback_high_10d",
        "turnover_mean_20d",
        "book_to_market",
        "log_market_cap",
        "deducted_ep_ttm",
        "roe_ttm",
        "earnings_cash_content_ttm",
        "revenue_growth_ttm",
        "debt_to_assets",
    }
)


_FIN_PRECOMP_CHUNK_DAYS = 64


def _build_day_slice_index(df: Any) -> tuple[Any, dict[str, tuple[int, int]]]:
    """将含 trade_date 列的 Polars 表按交易日排序并建立轻量 (offset, length) 行切片索引。"""
    if df is None or df.height == 0:
        return None, {}
    sorted_df = df.sort("trade_date")
    counts = sorted_df.group_by("trade_date", maintain_order=True).len()
    slices: dict[str, tuple[int, int]] = {}
    offset = 0
    for d_val, ln_val in zip(counts["trade_date"].to_list(), counts["len"].to_list()):
        ln_int = int(ln_val)
        slices[str(d_val)] = (offset, ln_int)
        offset += ln_int
    return sorted_df, slices


def _fill_day_bucket_from_slice(
    df: Any,
    slices: dict[str, tuple[int, int]],
    fids: Sequence[str],
    day_iso: str,
    bucket: dict[str, dict[str, float]],
) -> None:
    if df is None or not fids:
        return
    sl = slices.get(day_iso)
    if sl is None:
        return
    off, ln = sl
    part_df = df.slice(off, ln)
    syms_list = part_df["symbol"].to_list()
    for fid in fids:
        if fid not in part_df.columns:
            continue
        vals_list = part_df[fid].to_list()
        target = bucket[fid]
        if fid in _PRECOMP_ROUND6_FACTORS:
            for sym, v in zip(syms_list, vals_list):
                if v is not None and math.isfinite(v):
                    target[sym] = round(v, 6)
        else:
            for sym, v in zip(syms_list, vals_list):
                if v is not None and math.isfinite(v):
                    target[sym] = v


class PrecomputedFactorStore(Mapping[str, dict[str, dict[str, float]]]):
    """紧凑按日切片 + 分块惰性 PIT 财报的预计算因子容器（兼容 dict/Mapping 读写与 pop 语义）。

    仅在内存中持有紧凑 Polars 列式表及当前活跃的 64 日财报块，按日按需物化单日
    `{factor_id: {symbol: float}}`，避免 12 年全市场嵌套 Python 字典引发的 GB 级内存峰值。
    """

    def __init__(
        self,
        day_list: Sequence[str],
        active_fids: Sequence[str],
        *,
        daily_df: Any = None,
        daily_slices: dict[str, tuple[int, int]] | None = None,
        daily_fids: Sequence[str] = (),
        to_df: Any = None,
        to_slices: dict[str, tuple[int, int]] | None = None,
        val_df: Any = None,
        val_slices: dict[str, tuple[int, int]] | None = None,
        val_fids: Sequence[str] = (),
        fin_ev_df: Any = None,
        fin_syms_df: Any = None,
        fin_dm_mv_df: Any = None,
        fin_fids: Sequence[str] = (),
        fin_chunk_days: int = _FIN_PRECOMP_CHUNK_DAYS,
    ) -> None:
        self._days_order: list[str] = list(day_list)
        self._remaining: dict[str, None] = {d: None for d in self._days_order}
        self._active_fids: tuple[str, ...] = tuple(active_fids)
        self._daily_df = daily_df
        self._daily_slices: dict[str, tuple[int, int]] = daily_slices or {}
        self._daily_fids: tuple[str, ...] = tuple(daily_fids)
        self._to_df = to_df
        self._to_slices: dict[str, tuple[int, int]] = to_slices or {}
        self._val_df = val_df
        self._val_slices: dict[str, tuple[int, int]] = val_slices or {}
        self._val_fids: tuple[str, ...] = tuple(val_fids)

        self._fin_ev_df = fin_ev_df
        self._fin_syms_df = fin_syms_df
        self._fin_dm_mv_df = fin_dm_mv_df
        self._fin_fids: tuple[str, ...] = tuple(fin_fids)
        self._fin_chunks: list[list[str]] = []
        self._day_to_fin_chunk: dict[str, int] = {}
        self._fin_chunk_remaining: list[set[str]] = []
        self._fin_cur_idx: int = -1
        self._fin_cur_df: Any = None
        self._fin_cur_slices: dict[str, tuple[int, int]] = {}

        if self._fin_fids and self._fin_ev_df is not None and self._fin_syms_df is not None:
            sorted_days = sorted(self._days_order)
            step = max(1, int(fin_chunk_days))
            for start_i in range(0, len(sorted_days), step):
                chunk = sorted_days[start_i : start_i + step]
                c_idx = len(self._fin_chunks)
                self._fin_chunks.append(chunk)
                self._fin_chunk_remaining.append(set(chunk))
                for d in chunk:
                    self._day_to_fin_chunk[d] = c_idx

    def _ensure_fin_chunk(self, chunk_idx: int) -> None:
        if self._fin_cur_idx == chunk_idx and self._fin_cur_df is not None:
            return
        import polars as pl

        self._fin_cur_df = None
        self._fin_cur_slices = {}
        self._fin_cur_idx = chunk_idx
        chunk_days = self._fin_chunks[chunk_idx]
        if not chunk_days or self._fin_syms_df is None or self._fin_syms_df.height == 0:
            return
        draft_df = pl.DataFrame({"trade_date": chunk_days}, schema={"trade_date": pl.String})
        grid = self._fin_syms_df.join(draft_df, how="cross")
        if "deducted_ep_ttm" in self._fin_fids and self._fin_dm_mv_df is not None:
            c_start, c_end = chunk_days[0], chunk_days[-1]
            dm_sub = self._fin_dm_mv_df.filter(
                (pl.col("trade_date") >= c_start) & (pl.col("trade_date") <= c_end)
            )
            grid = grid.join(dm_sub, on=["symbol", "trade_date"], how="left")
        fin_joined = join_pit_financial_events(grid, self._fin_ev_df)
        if "revenue_growth_ttm" in self._fin_fids:
            fin_joined = fin_joined.with_columns(pl.col("revenue_yoy").alias("revenue_growth_ttm"))
        fin_out = fin_joined.select(["trade_date", "symbol", *self._fin_fids])
        self._fin_cur_df, self._fin_cur_slices = _build_day_slice_index(fin_out)

    def _materialize_day(self, day_iso: str) -> dict[str, dict[str, float]]:
        bucket: dict[str, dict[str, float]] = {fid: {} for fid in self._active_fids}
        if self._daily_df is not None and self._daily_fids:
            _fill_day_bucket_from_slice(self._daily_df, self._daily_slices, self._daily_fids, day_iso, bucket)
        if self._to_df is not None:
            _fill_day_bucket_from_slice(self._to_df, self._to_slices, ("turnover_mean_20d",), day_iso, bucket)
        if self._val_df is not None and self._val_fids:
            _fill_day_bucket_from_slice(self._val_df, self._val_slices, self._val_fids, day_iso, bucket)
        if self._fin_fids:
            c_idx = self._day_to_fin_chunk.get(day_iso)
            if c_idx is not None:
                self._ensure_fin_chunk(c_idx)
                _fill_day_bucket_from_slice(
                    self._fin_cur_df, self._fin_cur_slices, self._fin_fids, day_iso, bucket
                )
        return bucket

    def __getitem__(self, key: str) -> dict[str, dict[str, float]]:
        if key not in self._remaining:
            raise KeyError(key)
        return self._materialize_day(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._remaining)

    def __len__(self) -> int:
        return len(self._remaining)

    def __contains__(self, key: object) -> bool:
        return key in self._remaining

    def pop(self, key: str, default: Any = None) -> Any:
        if key not in self._remaining:
            return default
        data = self._materialize_day(key)
        del self._remaining[key]
        c_idx = self._day_to_fin_chunk.get(key)
        if c_idx is not None:
            rem_set = self._fin_chunk_remaining[c_idx]
            rem_set.discard(key)
            if not rem_set and self._fin_cur_idx == c_idx:
                self._fin_cur_df = None
                self._fin_cur_slices = {}
                self._fin_cur_idx = -1
        if not self._remaining:
            self.clear()
        return data

    def clear(self) -> None:
        self._remaining.clear()
        self._daily_df = None
        self._daily_slices.clear()
        self._to_df = None
        self._to_slices.clear()
        self._val_df = None
        self._val_slices.clear()
        self._fin_ev_df = None
        self._fin_syms_df = None
        self._fin_dm_mv_df = None
        self._fin_cur_df = None
        self._fin_cur_slices.clear()
        self._fin_cur_idx = -1


def precompute_public_factors_panel(
    hist_panel: HistoryPanel,
    factor_ids: Sequence[str],
    draft_days: Sequence[str],
    *,
    total_warmup: int | None = None,
) -> Mapping[str, dict[str, dict[str, float]]]:
    """在 Polars 中向量化预计算公开 v1.0.0 基础因子面板（紧凑按日切片存储、零前视偏差、与 factors/public/*.py 逐位等价）。

    返回兼容 `Mapping` 与 `.pop(day_iso)` 的 `PrecomputedFactorStore`（无可用组时返回空 `{}`）：
    - 缺失值、停牌缺日、非有限值及未满足预热窗口的标的一律省略，供调用方按缺数语义处理，绝不静默填零；
    - 9 个纯日线因子严格仅在非停牌日线上滚动，并按 `total_warmup * 2 + 20` 自然日回看边界与 `factors/engine.py` 对齐；
    - `turnover_mean_20d`、`book_to_market`、`log_market_cap` 仅在 `aux_tables["daily_metrics"]` 存在时预计算；
    - 5 个 PIT 财报因子仅在 `aux_tables["financial_events"]` 存在且无逐日 `financial_ttm` 覆盖表时按 64 日分块惰性计算
      （其中 `deducted_ep_ttm` 同时要求 `daily_metrics` 存在），显著降低长周期峰值内存。
    """
    import polars as pl

    req_fids = [
        fid
        for fid in dict.fromkeys(str(f) for f in factor_ids)
        if fid in PRECOMPUTABLE_PUBLIC_FACTORS
    ]
    day_list = list(dict.fromkeys(str(d) for d in draft_days))
    if not req_fids or not day_list:
        return {}

    max_draft_day = max(day_list)
    active_fids: list[str] = []
    any_group = False

    daily_df_sorted: Any = None
    daily_slices: dict[str, tuple[int, int]] = {}
    to_df_sorted: Any = None
    to_slices: dict[str, tuple[int, int]] = {}
    val_df_sorted: Any = None
    val_slices: dict[str, tuple[int, int]] = {}
    val_fids_used: list[str] = []

    # 1. 纯日线量价因子（9 个，仅在非停牌 K 线上计算）
    daily_fids = [fid for fid in req_fids if fid in _PRECOMP_DAILY_BAR_FACTORS]
    if daily_fids and hist_panel.bars_df is not None and hist_panel.bars_df.height > 0:
        any_group = True
        active_fids.extend(daily_fids)

        eff_warmup = (
            int(total_warmup)
            if total_warmup is not None
            else max(_PRECOMP_FACTOR_WARMUP[f] for f in req_fids)
        )
        win_back_days = eff_warmup * 2 + 20
        dfid_set = set(daily_fids)

        need_adj_c = bool(
            dfid_set
            & {
                "ret_5d",
                "ret_20d",
                "ma10_bias",
                "ma20_bias",
                "ma60_bias",
                "volatility_20d",
                "pullback_high_10d",
            }
        )
        need_adj_h = "pullback_high_10d" in dfid_set
        need_amt = "amount_mean_20d" in dfid_set
        need_vol = "volume_ratio_5d" in dfid_set

        active_bars = (
            hist_panel.bars_df.filter(
                (~pl.col("suspended").fill_null(False))
                & (pl.col("trade_date").cast(pl.String) <= max_draft_day)
            )
            .with_columns(
                pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
                pl.col("trade_date").cast(pl.String).alias("trade_date"),
            )
            .sort(["symbol", "trade_date"])
        )

        if active_bars.height > 0:
            base_exprs: list[Any] = [pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_td_dt")]
            if need_adj_c or need_adj_h:
                valid_c = (
                    pl.col("close").is_not_null()
                    & pl.col("close").is_finite()
                    & (pl.col("close") > 0)
                )
                valid_af = (
                    pl.col("adj_factor").is_not_null()
                    & pl.col("adj_factor").is_finite()
                    & (pl.col("adj_factor") > 0)
                )
                base_exprs.append(
                    pl.when(valid_c & valid_af)
                    .then(pl.col("close").cast(pl.Float64) * pl.col("adj_factor").cast(pl.Float64))
                    .otherwise(None)
                    .alias("_adj_c")
                )
                if need_adj_h:
                    valid_h = (
                        pl.col("high").is_not_null()
                        & pl.col("high").is_finite()
                        & (pl.col("high") > 0)
                    )
                    base_exprs.append(
                        pl.when(valid_h & valid_c & valid_af)
                        .then(pl.col("high").cast(pl.Float64) * pl.col("adj_factor").cast(pl.Float64))
                        .otherwise(None)
                        .alias("_adj_h")
                    )
            if need_amt:
                base_exprs.append(
                    pl.when(pl.col("amount").is_not_null() & pl.col("amount").is_finite())
                    .then(pl.col("amount").cast(pl.Float64))
                    .otherwise(None)
                    .alias("_amt")
                )
            if need_vol:
                base_exprs.append(
                    pl.when(pl.col("volume").is_not_null() & pl.col("volume").is_finite())
                    .then(pl.col("volume").cast(pl.Float64))
                    .otherwise(None)
                    .alias("_vol")
                )

            df_b = active_bars.with_columns(base_exprs)
            del active_bars

            stage1_exprs: list[Any] = []
            if "volatility_20d" in dfid_set:
                adj_c = pl.col("_adj_c")
                prev_adj_c = adj_c.shift(1).over("symbol")
                stage1_exprs.append(
                    pl.when(adj_c.is_not_null() & prev_adj_c.is_not_null())
                    .then((adj_c / prev_adj_c - 1.0) * 100.0)
                    .otherwise(None)
                    .alias("_daily_ret_pct")
                )
            if need_vol:
                stage1_exprs.append(pl.col("_vol").shift(1).over("symbol").alias("_prev_vol"))
            if stage1_exprs:
                df_b = df_b.with_columns(stage1_exprs)

            def _span_ok(shift_n: int) -> Any:
                return (
                    (pl.col("_td_dt") - pl.col("_td_dt").shift(shift_n).over("symbol")).dt.total_days()
                    <= win_back_days
                )

            stage2_exprs: list[Any] = []
            if "ret_5d" in dfid_set:
                v0 = pl.col("_adj_c").shift(5).over("symbol")
                v1 = pl.col("_adj_c")
                stage2_exprs.append(
                    pl.when(_span_ok(5) & v0.is_not_null() & v1.is_not_null())
                    .then((v1 / v0 - 1.0) * 100.0)
                    .otherwise(None)
                    .alias("ret_5d")
                )
            if "ret_20d" in dfid_set:
                v0 = pl.col("_adj_c").shift(20).over("symbol")
                v1 = pl.col("_adj_c")
                stage2_exprs.append(
                    pl.when(_span_ok(20) & v0.is_not_null() & v1.is_not_null())
                    .then((v1 / v0 - 1.0) * 100.0)
                    .otherwise(None)
                    .alias("ret_20d")
                )
            if "amount_mean_20d" in dfid_set:
                am20 = pl.col("_amt").rolling_mean(window_size=20, min_samples=20).over("symbol")
                stage2_exprs.append(
                    pl.when(_span_ok(19) & am20.is_not_null())
                    .then(am20)
                    .otherwise(None)
                    .alias("amount_mean_20d")
                )
            if "ma10_bias" in dfid_set:
                ma10 = pl.col("_adj_c").rolling_mean(window_size=10, min_samples=10).over("symbol")
                stage2_exprs.append(
                    pl.when(_span_ok(9) & pl.col("_adj_c").is_not_null() & (ma10 > 0))
                    .then((pl.col("_adj_c") / ma10 - 1.0) * 100.0)
                    .otherwise(None)
                    .alias("ma10_bias")
                )
            if "ma20_bias" in dfid_set:
                ma20 = pl.col("_adj_c").rolling_mean(window_size=20, min_samples=20).over("symbol")
                stage2_exprs.append(
                    pl.when(_span_ok(19) & pl.col("_adj_c").is_not_null() & (ma20 > 0))
                    .then((pl.col("_adj_c") / ma20 - 1.0) * 100.0)
                    .otherwise(None)
                    .alias("ma20_bias")
                )
            if "ma60_bias" in dfid_set:
                ma60 = pl.col("_adj_c").rolling_mean(window_size=60, min_samples=60).over("symbol")
                stage2_exprs.append(
                    pl.when(_span_ok(59) & pl.col("_adj_c").is_not_null() & (ma60 > 0))
                    .then((pl.col("_adj_c") / ma60 - 1.0) * 100.0)
                    .otherwise(None)
                    .alias("ma60_bias")
                )
            if "volatility_20d" in dfid_set:
                vol20 = (
                    pl.col("_daily_ret_pct")
                    .rolling_std(window_size=20, min_samples=20, ddof=1)
                    .over("symbol")
                )
                stage2_exprs.append(
                    pl.when(_span_ok(20) & vol20.is_not_null())
                    .then(vol20)
                    .otherwise(None)
                    .alias("volatility_20d")
                )
            if "pullback_high_10d" in dfid_set:
                peak10 = pl.col("_adj_h").rolling_max(window_size=10, min_samples=10).over("symbol")
                stage2_exprs.append(
                    pl.when(_span_ok(9) & pl.col("_adj_c").is_not_null() & (peak10 > 0))
                    .then((pl.col("_adj_c") / peak10 - 1.0) * 100.0)
                    .otherwise(None)
                    .alias("pullback_high_10d")
                )
            if "volume_ratio_5d" in dfid_set:
                vol_ma5 = pl.col("_prev_vol").rolling_mean(window_size=5, min_samples=5).over("symbol")
                stage2_exprs.append(
                    pl.when(
                        _span_ok(5)
                        & pl.col("_vol").is_not_null()
                        & (pl.col("_vol") >= 0.0)
                        & vol_ma5.is_not_null()
                        & (vol_ma5 > 0.0)
                    )
                    .then(pl.col("_vol") / vol_ma5)
                    .otherwise(None)
                    .alias("volume_ratio_5d")
                )

            df_b_out = (
                df_b.with_columns(stage2_exprs)
                .filter(pl.col("trade_date").is_in(day_list))
                .select(["trade_date", "symbol", *daily_fids])
            )
            del df_b
            daily_df_sorted, daily_slices = _build_day_slice_index(df_b_out)
            del df_b_out

    # 2. daily_metrics 因子（turnover_mean_20d / book_to_market / log_market_cap）
    dm_raw = hist_panel.aux_tables.get("daily_metrics")
    has_dm = dm_raw is not None and dm_raw.height > 0
    dm_fids = [fid for fid in req_fids if fid in _PRECOMP_DAILY_METRICS_FACTORS]
    dm_clean: Any | None = None

    if has_dm and (dm_fids or "deducted_ep_ttm" in req_fids):
        dm_sel: list[Any] = [
            pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("trade_date").cast(pl.String).alias("trade_date"),
        ]
        for col_name in ("turnover_rate", "pb", "total_mv"):
            if col_name in dm_raw.columns:
                dm_sel.append(pl.col(col_name).cast(pl.Float64).alias(col_name))
            else:
                dm_sel.append(pl.lit(None, dtype=pl.Float64).alias(col_name))
        dm_clean = (
            dm_raw.select(dm_sel)
            .filter(
                pl.col("symbol").is_not_null()
                & (pl.col("symbol").str.len_chars() > 0)
                & pl.col("trade_date").is_not_null()
                & (pl.col("trade_date") <= max_draft_day)
            )
            .unique(subset=["symbol", "trade_date"], keep="last", maintain_order=True)
        )

    if dm_fids and dm_clean is not None:
        any_group = True
        active_fids.extend(dm_fids)

        if "turnover_mean_20d" in dm_fids:
            cal_src = (
                list(hist_panel.all_loaded_days)
                if hist_panel.all_loaded_days
                else list(hist_panel.trading_days)
            )
            if cal_src:
                cal_sorted = sorted(set(str(d) for d in cal_src))
                cal_df = pl.DataFrame(
                    {"trade_date": cal_sorted, "_td_idx": list(range(len(cal_sorted)))},
                    schema={"trade_date": pl.String, "_td_idx": pl.Int32},
                )
                to_df = (
                    dm_clean.select(["symbol", "trade_date", "turnover_rate"])
                    .join(cal_df, on="trade_date", how="inner")
                    .filter(
                        pl.col("turnover_rate").is_not_null()
                        & pl.col("turnover_rate").is_finite()
                        & (pl.col("turnover_rate") > 0)
                    )
                    .sort(["symbol", "_td_idx"])
                    .with_columns(
                        pl.col("turnover_rate")
                        .rolling_mean(window_size=20, min_samples=20)
                        .over("symbol")
                        .alias("_to_m20"),
                        (pl.col("_td_idx") - pl.col("_td_idx").shift(19).over("symbol")).alias(
                            "_td_span"
                        ),
                    )
                    .with_columns(
                        pl.when(pl.col("_td_span") == 19)
                        .then(pl.col("_to_m20"))
                        .otherwise(None)
                        .alias("turnover_mean_20d")
                    )
                    .filter(pl.col("trade_date").is_in(day_list))
                    .select(["trade_date", "symbol", "turnover_mean_20d"])
                )
                to_df_sorted, to_slices = _build_day_slice_index(to_df)
                del to_df

        val_fids_used = [fid for fid in dm_fids if fid in ("book_to_market", "log_market_cap")]
        if val_fids_used:
            val_exprs: list[Any] = []
            if "book_to_market" in val_fids_used:
                val_exprs.append(
                    pl.when(
                        pl.col("pb").is_not_null() & pl.col("pb").is_finite() & (pl.col("pb") > 0)
                    )
                    .then(1.0 / pl.col("pb"))
                    .otherwise(None)
                    .alias("book_to_market")
                )
            if "log_market_cap" in val_fids_used:
                val_exprs.append(
                    pl.when(
                        pl.col("total_mv").is_not_null()
                        & pl.col("total_mv").is_finite()
                        & (pl.col("total_mv") > 0)
                    )
                    .then(pl.col("total_mv").log())
                    .otherwise(None)
                    .alias("log_market_cap")
                )
            val_df = (
                dm_clean.filter(pl.col("trade_date").is_in(day_list))
                .with_columns(val_exprs)
                .select(["trade_date", "symbol", *val_fids_used])
            )
            val_df_sorted, val_slices = _build_day_slice_index(val_df)
            del val_df

    # 3. 严格 PIT 财报事件因子（64 日分块惰性计算，不一次性物化全区间交叉网格与大字典）
    fin_ev_df = hist_panel.aux_tables.get("financial_events")
    fin_daily_df = hist_panel.aux_tables.get("financial_ttm")
    has_fin_events = (
        fin_ev_df is not None
        and fin_ev_df.height > 0
        and (fin_daily_df is None or fin_daily_df.height == 0)
    )
    fin_fids = [
        fid
        for fid in req_fids
        if fid in _PRECOMP_FINANCIAL_FACTORS and (fid != "deducted_ep_ttm" or dm_clean is not None)
    ]
    fin_syms_df: Any = None
    fin_dm_mv_df: Any = None
    if fin_fids and has_fin_events:
        any_group = True
        active_fids.extend(fin_fids)
        fin_syms_df = (
            fin_ev_df.select(
                pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol")
            )
            .filter(pl.col("symbol").is_not_null() & (pl.col("symbol").str.len_chars() > 0))
            .unique()
        )
        if "deducted_ep_ttm" in fin_fids and dm_clean is not None:
            fin_dm_mv_df = (
                dm_clean.filter(pl.col("trade_date").is_in(day_list))
                .select(
                    [
                        "symbol",
                        "trade_date",
                        pl.when(
                            pl.col("total_mv").is_not_null()
                            & pl.col("total_mv").is_finite()
                            & (pl.col("total_mv") > 0)
                        )
                        .then(pl.col("total_mv"))
                        .otherwise(None)
                        .alias("total_mv"),
                    ]
                )
                .sort("trade_date")
            )

    del dm_clean
    if not any_group:
        return {}
    return PrecomputedFactorStore(
        day_list,
        active_fids,
        daily_df=daily_df_sorted,
        daily_slices=daily_slices,
        daily_fids=daily_fids if daily_df_sorted is not None else (),
        to_df=to_df_sorted,
        to_slices=to_slices,
        val_df=val_df_sorted,
        val_slices=val_slices,
        val_fids=val_fids_used,
        fin_ev_df=fin_ev_df if (fin_fids and has_fin_events) else None,
        fin_syms_df=fin_syms_df,
        fin_dm_mv_df=fin_dm_mv_df,
        fin_fids=fin_fids if (fin_fids and has_fin_events) else (),
    )
