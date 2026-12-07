"""隔离式自动因子挖掘流水线（借鉴 RD-Agent 假设 -> 可解释表达式/代码 -> OOS 评估 -> 反馈留痕闭环）。

特性与隔离红线：
- 内置 12 组可解释经济/微观结构假设与确定性算子空间（零大模型成本、完全可复现），
  同时预留 `hypothesis_generator` 回调支持接入大模型进行多轮假设迭代；
- 全部 Polars 计算仅在函数体内惰性导入，模块顶层零 `polars` 加载；
- 严禁静默填零：缺数、停牌、零分母、非有限值严格返回 `null` / `FactorValue(value=None, missing_reason=...)`；
- 全量实验（含全部失败、覆盖不足、相关性过高、OOS 淘汰）不可变记录于 `<private>/data/research/`；
- 仅通过全部 OOS 闸门的候选因子导出为人类可审阅的独立 Python 草稿 `<private>/data/research/candidates/<factor_id>.py`
  （经 `validate_meta(..., expected_visibility="private")` 校验），绝不自动写入 `factors/` 目录。
"""

from __future__ import annotations

import math
import time as time_mod
from typing import Any, Callable, Sequence

from backtest.data_feed import HistoryPanel, load_history_panel
from backtest.polars_kernel import compute_price_volume_panel
from core.config import DEFAULT_ACCOUNT_INITIAL_CASH_CENTS, Settings
from core.market import now_shanghai
from ledger.account import FeeConfig
from research.evaluator import (
    BASELINE_PRICE_VOLUME_FACTORS,
    VALID_FORWARD_ENTRY_MODES,
    apply_oos_gates,
    evaluate_factor_panel,
    holm_bonferroni_adjust,
)
from research.models import (
    FactorEvaluationResult,
    FactorHypothesis,
    GateConfig,
    MiningRunResult,
    ResearchError,
    TemporalSplit,
)
from research.splits import build_temporal_split, validate_temporal_split
from research.store import (
    export_candidate_factor_draft,
    make_experiment_id,
    make_mining_run_id,
    save_experiment,
    save_mining_run,
)


def default_factor_hypotheses() -> list[FactorHypothesis]:
    """返回内置可解释经济/微观结构因子假设与确定性算子搜索空间（零模型成本可复现）。"""
    return [
        FactorHypothesis(
            factor_id="vol_adj_momentum_20d",
            name="20日波动率调整动量",
            hypothesis="单位波动率承载的趋势收益更能区分稳步上涨与高波投机脉冲，降低高波反转风险",
            formula_desc="ret_20d / volatility_20d（20日后复权收益除以20日日收益标准差，零波动返回缺失）",
            unit="ratio",
            warmup_days=21,
            required_fields=("close", "adj_factor"),
            operator_spec={"op": "vol_adj_momentum", "window": 20},
        ),
        FactorHypothesis(
            factor_id="price_volume_corr_10d",
            name="10日量价变动相关性",
            hypothesis="日收益率与对数成交量变化率的滚动相关性衡量量价共振或量价背离强度",
            formula_desc="corr_10(daily_ret, ln(volume_t / volume_{t-1}))（零成交量或零方差返回缺失）",
            unit="ratio",
            warmup_days=11,
            required_fields=("close", "volume", "adj_factor"),
            operator_spec={"op": "price_volume_corr", "window": 10},
        ),
        FactorHypothesis(
            factor_id="short_mid_trend_diff",
            name="短中期均线趋势差",
            hypothesis="短期均线斜率相对中期均线斜率的差值捕捉趋势加速或短线超买回归拐点",
            formula_desc="(MA5(adj_close)/MA20(adj_close) - 1)*100 - (MA20(adj_close)/MA60(adj_close) - 1)*100",
            unit="%",
            warmup_days=60,
            required_fields=("close", "adj_factor"),
            operator_spec={"op": "short_mid_trend_diff", "short": 5, "mid": 20, "long": 60},
        ),
        FactorHypothesis(
            factor_id="breakout_drawdown_ratio_20d",
            name="20日突破回撤比",
            hypothesis="收盘价在近20日后复权高低区间中的相对位置刻画向上突破承接力与回撤深度",
            formula_desc="(adj_close - min_20(adj_low)) / (max_20(adj_high) - min_20(adj_low))",
            unit="ratio",
            warmup_days=20,
            required_fields=("high", "low", "close", "adj_factor"),
            operator_spec={"op": "breakout_drawdown_ratio", "window": 20},
        ),
        FactorHypothesis(
            factor_id="amihud_illiquidity_20d",
            name="20日非流动性冲击",
            hypothesis="单位成交额引发的价格绝对波动幅度（Amihud）衡量流动性溢价与资金冲击成本",
            formula_desc="mean_20(|daily_ret| / (amount / 1e8))（成交额<=0返回缺失）",
            unit="ratio",
            warmup_days=21,
            required_fields=("close", "amount", "adj_factor"),
            operator_spec={"op": "amihud_illiquidity", "window": 20},
        ),
        FactorHypothesis(
            factor_id="amplitude_contraction_5_20",
            name="5/20日振幅收缩比",
            hypothesis="短期日内振幅相对中期平均振幅的收敛度刻画筹码锁定与变盘前波动压缩特征",
            formula_desc="mean_5((high - low) / close) / mean_20((high - low) / close)",
            unit="ratio",
            warmup_days=20,
            required_fields=("high", "low", "close"),
            operator_spec={"op": "amplitude_contraction", "short": 5, "long": 20},
        ),
        FactorHypothesis(
            factor_id="intraday_body_ret_10d",
            name="10日日内实体涨跌幅均值",
            hypothesis="剔除隔夜跳空后的日内开盘至收盘平均涨跌幅反映盘中真实主动买盘承接力",
            formula_desc="mean_10((close - open) / open * 100)",
            unit="%",
            warmup_days=10,
            required_fields=("open", "close"),
            operator_spec={"op": "intraday_body_ret", "window": 10},
        ),
        FactorHypothesis(
            factor_id="overnight_gap_mean_10d",
            name="10日隔夜跳空均值",
            hypothesis="隔夜复权开盘跳空幅度反映盘后公告与竞价情绪的持续性或过度反应反转",
            formula_desc="mean_10((adj_open_t / adj_close_{t-1} - 1) * 100)",
            unit="%",
            warmup_days=11,
            required_fields=("open", "close", "adj_factor"),
            operator_spec={"op": "overnight_gap_mean", "window": 10},
        ),
        FactorHypothesis(
            factor_id="trend_efficiency_20d",
            name="20日趋势路径效率",
            hypothesis="净位移与累计价格路径长度之比（Kaufman 效率比）区分流畅趋势与锯齿震荡",
            formula_desc="(adj_close_t - adj_close_{t-20}) / sum_20(|adj_close_i - adj_close_{i-1}|)",
            unit="ratio",
            warmup_days=21,
            required_fields=("close", "adj_factor"),
            operator_spec={"op": "trend_efficiency", "window": 20},
        ),
        FactorHypothesis(
            factor_id="downside_vol_ratio_20d",
            name="20日下行波动占比",
            hypothesis="下行半方差相对总平方收益的比重衡量收益偏态与下跌尾部风险暴露",
            formula_desc="sqrt(mean_20(min(r, 0)^2)) / sqrt(mean_20(r^2))",
            unit="ratio",
            warmup_days=21,
            required_fields=("close", "adj_factor"),
            operator_spec={"op": "downside_vol_ratio", "window": 20},
        ),
        FactorHypothesis(
            factor_id="amount_weighted_ret_10d",
            name="10日成交额加权收益共振",
            hypothesis="放量日赋予更高权重的加权收益衡量主力资金介入方向与量价健康度",
            formula_desc="mean_10(daily_ret_pct * (amount / mean_20(amount)))",
            unit="%",
            warmup_days=30,
            required_fields=("close", "amount", "adj_factor"),
            operator_spec={"op": "amount_weighted_ret", "window": 10, "base_window": 20},
        ),
        FactorHypothesis(
            factor_id="positive_ret_ratio_20d",
            name="20日上涨天数占比",
            hypothesis="近20日正收益交易日占比度量趋势持续广度，降低单日极端涨停干扰",
            formula_desc="mean_20(I(daily_ret > 0))",
            unit="ratio",
            warmup_days=21,
            required_fields=("close", "adj_factor"),
            operator_spec={"op": "positive_ret_ratio", "window": 20},
        ),
    ]


def compute_hypothesis_column(bars_df: Any, hypothesis: FactorHypothesis) -> Any:
    """在 Polars 面板上按确定性算子计算候选因子列（惰性导入 polars，严格不填零）。"""
    import polars as pl

    if hypothesis.panel_builder is not None:
        out_df = hypothesis.panel_builder(bars_df)
        if hypothesis.factor_id not in out_df.columns:
            raise ResearchError(
                f"自定义 panel_builder 未生成目标因子列: {hypothesis.factor_id!r}"
            )
        return out_df

    spec = hypothesis.operator_spec
    op = str(spec.get("op") or "").strip()
    fid = hypothesis.factor_id

    df = bars_df.sort(["symbol", "trade_date"])
    if "adj_close" not in df.columns:
        df = df.with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))

    adj_c = pl.col("adj_close")
    adj_o = pl.col("open") * pl.col("adj_factor")
    adj_h = pl.col("high") * pl.col("adj_factor")
    adj_l = pl.col("low") * pl.col("adj_factor")
    vol = pl.col("volume")
    amt = pl.col("amount")

    daily_ret_expr = (
        pl.when(adj_c.is_not_null() & (adj_c.shift(1).over("symbol") > 0))
        .then(adj_c / adj_c.shift(1).over("symbol") - 1.0)
        .otherwise(None)
        .alias("_r1")
    )

    if op == "vol_adj_momentum":
        w = int(spec.get("window", 20))
        return (
            df.with_columns(
                daily_ret_expr,
                pl.when(adj_c.is_not_null() & (adj_c.shift(w).over("symbol") > 0))
                .then((adj_c / adj_c.shift(w).over("symbol") - 1.0) * 100.0)
                .otherwise(None)
                .alias("_ret_w"),
            )
            .with_columns(
                (pl.col("_r1").rolling_std(window_size=w, min_samples=w).over("symbol") * 100.0).alias(
                    "_vol_w"
                )
            )
            .with_columns(
                pl.when(pl.col("_ret_w").is_not_null() & pl.col("_vol_w").is_not_null() & (pl.col("_vol_w") > 1e-8))
                .then(pl.col("_ret_w") / pl.col("_vol_w"))
                .otherwise(None)
                .alias(fid)
            )
            .drop(["_r1", "_ret_w", "_vol_w"])
        )

    if op == "price_volume_corr":
        w = int(spec.get("window", 10))
        prev_vol = vol.shift(1).over("symbol")
        return (
            df.with_columns(
                daily_ret_expr,
                pl.when(vol.is_not_null() & (vol > 0) & prev_vol.is_not_null() & (prev_vol > 0))
                .then((vol / prev_vol).log())
                .otherwise(None)
                .alias("_dvol"),
            )
            .with_columns(
                (pl.col("_r1") * pl.col("_dvol")).alias("_xy"),
                (pl.col("_r1") * pl.col("_r1")).alias("_x2"),
                (pl.col("_dvol") * pl.col("_dvol")).alias("_y2"),
            )
            .with_columns(
                pl.col("_r1").rolling_mean(window_size=w, min_samples=w).over("symbol").alias("_mx"),
                pl.col("_dvol").rolling_mean(window_size=w, min_samples=w).over("symbol").alias("_my"),
                pl.col("_xy").rolling_mean(window_size=w, min_samples=w).over("symbol").alias("_mxy"),
                pl.col("_x2").rolling_mean(window_size=w, min_samples=w).over("symbol").alias("_mx2"),
                pl.col("_y2").rolling_mean(window_size=w, min_samples=w).over("symbol").alias("_my2"),
                pl.col("_xy").is_not_null().cast(pl.Int32).rolling_sum(window_size=w, min_samples=w).over("symbol").alias("_valid_cnt"),
            )
            .with_columns(
                (pl.col("_mx2") - pl.col("_mx") * pl.col("_mx")).alias("_vx"),
                (pl.col("_my2") - pl.col("_my") * pl.col("_my")).alias("_vy"),
                (pl.col("_mxy") - pl.col("_mx") * pl.col("_my")).alias("_cov"),
            )
            .with_columns(
                pl.when(
                    (pl.col("_valid_cnt") == w)
                    & pl.col("_vx").is_not_null()
                    & pl.col("_vy").is_not_null()
                    & (pl.col("_vx") > 1e-14)
                    & (pl.col("_vy") > 1e-14)
                )
                .then((pl.col("_cov") / (pl.col("_vx") * pl.col("_vy")).sqrt()).clip(-1.0, 1.0))
                .otherwise(None)
                .alias(fid)
            )
            .drop(["_r1", "_dvol", "_xy", "_x2", "_y2", "_mx", "_my", "_mxy", "_mx2", "_my2", "_valid_cnt", "_vx", "_vy", "_cov"])
        )

    if op == "short_mid_trend_diff":
        ws = int(spec.get("short", 5))
        wm = int(spec.get("mid", 20))
        wl = int(spec.get("long", 60))
        return (
            df.with_columns(
                adj_c.rolling_mean(window_size=ws, min_samples=ws).over("symbol").alias("_ma_s"),
                adj_c.rolling_mean(window_size=wm, min_samples=wm).over("symbol").alias("_ma_m"),
                adj_c.rolling_mean(window_size=wl, min_samples=wl).over("symbol").alias("_ma_l"),
            )
            .with_columns(
                pl.when(
                    pl.col("_ma_s").is_not_null()
                    & (pl.col("_ma_m") > 0)
                    & (pl.col("_ma_l") > 0)
                )
                .then(
                    ((pl.col("_ma_s") / pl.col("_ma_m") - 1.0) - (pl.col("_ma_m") / pl.col("_ma_l") - 1.0))
                    * 100.0
                )
                .otherwise(None)
                .alias(fid)
            )
            .drop(["_ma_s", "_ma_m", "_ma_l"])
        )

    if op == "breakout_drawdown_ratio":
        w = int(spec.get("window", 20))
        return (
            df.with_columns(
                adj_h.alias("_ah"),
                adj_l.alias("_al"),
            )
            .with_columns(
                pl.col("_ah").rolling_max(window_size=w, min_samples=w).over("symbol").alias("_hi_w"),
                pl.col("_al").rolling_min(window_size=w, min_samples=w).over("symbol").alias("_lo_w"),
            )
            .with_columns(
                pl.when(
                    adj_c.is_not_null()
                    & pl.col("_hi_w").is_not_null()
                    & pl.col("_lo_w").is_not_null()
                    & ((pl.col("_hi_w") - pl.col("_lo_w")) > 1e-8)
                )
                .then((adj_c - pl.col("_lo_w")) / (pl.col("_hi_w") - pl.col("_lo_w")))
                .otherwise(None)
                .alias(fid)
            )
            .drop(["_ah", "_al", "_hi_w", "_lo_w"])
        )

    if op == "amihud_illiquidity":
        w = int(spec.get("window", 20))
        return (
            df.with_columns(daily_ret_expr)
            .with_columns(
                pl.when(pl.col("_r1").is_not_null() & amt.is_not_null() & (amt > 0))
                .then(pl.col("_r1").abs() / (amt / 1e8))
                .otherwise(None)
                .alias("_amihud_1d")
            )
            .with_columns(
                pl.col("_amihud_1d").rolling_mean(window_size=w, min_samples=w).over("symbol").alias(fid)
            )
            .drop(["_r1", "_amihud_1d"])
        )

    if op == "amplitude_contraction":
        ws = int(spec.get("short", 5))
        wl = int(spec.get("long", 20))
        return (
            df.with_columns(
                pl.when(
                    pl.col("high").is_not_null()
                    & pl.col("low").is_not_null()
                    & pl.col("close").is_not_null()
                    & (pl.col("close") > 0)
                    & (pl.col("high") >= pl.col("low"))
                )
                .then((pl.col("high") - pl.col("low")) / pl.col("close"))
                .otherwise(None)
                .alias("_amp")
            )
            .with_columns(
                pl.col("_amp").rolling_mean(window_size=ws, min_samples=ws).over("symbol").alias("_amp_s"),
                pl.col("_amp").rolling_mean(window_size=wl, min_samples=wl).over("symbol").alias("_amp_l"),
            )
            .with_columns(
                pl.when(
                    pl.col("_amp_s").is_not_null()
                    & pl.col("_amp_l").is_not_null()
                    & (pl.col("_amp_l") > 1e-8)
                )
                .then(pl.col("_amp_s") / pl.col("_amp_l"))
                .otherwise(None)
                .alias(fid)
            )
            .drop(["_amp", "_amp_s", "_amp_l"])
        )

    if op == "intraday_body_ret":
        w = int(spec.get("window", 10))
        return (
            df.with_columns(
                pl.when(
                    pl.col("open").is_not_null()
                    & pl.col("close").is_not_null()
                    & (pl.col("open") > 0)
                    & (pl.col("close") > 0)
                )
                .then((pl.col("close") / pl.col("open") - 1.0) * 100.0)
                .otherwise(None)
                .alias("_body")
            )
            .with_columns(
                pl.col("_body").rolling_mean(window_size=w, min_samples=w).over("symbol").alias(fid)
            )
            .drop(["_body"])
        )

    if op == "overnight_gap_mean":
        w = int(spec.get("window", 10))
        return (
            df.with_columns(
                adj_o.alias("_ao"),
                adj_c.shift(1).over("symbol").alias("_prev_ac"),
            )
            .with_columns(
                pl.when(
                    pl.col("_ao").is_not_null()
                    & (pl.col("_ao") > 0)
                    & pl.col("_prev_ac").is_not_null()
                    & (pl.col("_prev_ac") > 0)
                )
                .then((pl.col("_ao") / pl.col("_prev_ac") - 1.0) * 100.0)
                .otherwise(None)
                .alias("_gap")
            )
            .with_columns(
                pl.col("_gap").rolling_mean(window_size=w, min_samples=w).over("symbol").alias(fid)
            )
            .drop(["_ao", "_prev_ac", "_gap"])
        )

    if op == "trend_efficiency":
        w = int(spec.get("window", 20))
        return (
            df.with_columns(
                (adj_c - adj_c.shift(1).over("symbol")).abs().alias("_step"),
                (adj_c - adj_c.shift(w).over("symbol")).alias("_net"),
            )
            .with_columns(
                pl.col("_step").rolling_sum(window_size=w, min_samples=w).over("symbol").alias("_path")
            )
            .with_columns(
                pl.when(
                    pl.col("_net").is_not_null()
                    & pl.col("_path").is_not_null()
                    & (pl.col("_path") > 1e-8)
                )
                .then(pl.col("_net") / pl.col("_path"))
                .otherwise(None)
                .alias(fid)
            )
            .drop(["_step", "_net", "_path"])
        )

    if op == "downside_vol_ratio":
        w = int(spec.get("window", 20))
        return (
            df.with_columns(daily_ret_expr)
            .with_columns(
                pl.when(pl.col("_r1").is_not_null())
                .then(pl.when(pl.col("_r1") < 0).then(pl.col("_r1") * pl.col("_r1")).otherwise(0.0))
                .otherwise(None)
                .alias("_neg_sq"),
                pl.when(pl.col("_r1").is_not_null())
                .then(pl.col("_r1") * pl.col("_r1"))
                .otherwise(None)
                .alias("_tot_sq"),
            )
            .with_columns(
                pl.col("_neg_sq").rolling_mean(window_size=w, min_samples=w).over("symbol").alias("_m_neg"),
                pl.col("_tot_sq").rolling_mean(window_size=w, min_samples=w).over("symbol").alias("_m_tot"),
            )
            .with_columns(
                pl.when(
                    pl.col("_m_neg").is_not_null()
                    & pl.col("_m_tot").is_not_null()
                    & (pl.col("_m_tot") > 1e-14)
                )
                .then((pl.col("_m_neg") / pl.col("_m_tot")).sqrt())
                .otherwise(None)
                .alias(fid)
            )
            .drop(["_r1", "_neg_sq", "_tot_sq", "_m_neg", "_m_tot"])
        )

    if op == "amount_weighted_ret":
        w = int(spec.get("window", 10))
        bw = int(spec.get("base_window", 20))
        return (
            df.with_columns(
                daily_ret_expr,
                amt.rolling_mean(window_size=bw, min_samples=bw).over("symbol").alias("_amt_ma"),
            )
            .with_columns(
                pl.when(
                    pl.col("_r1").is_not_null()
                    & amt.is_not_null()
                    & (amt > 0)
                    & pl.col("_amt_ma").is_not_null()
                    & (pl.col("_amt_ma") > 0)
                )
                .then((pl.col("_r1") * 100.0) * (amt / pl.col("_amt_ma")))
                .otherwise(None)
                .alias("_wret")
            )
            .with_columns(
                pl.col("_wret").rolling_mean(window_size=w, min_samples=w).over("symbol").alias(fid)
            )
            .drop(["_r1", "_amt_ma", "_wret"])
        )

    if op == "positive_ret_ratio":
        w = int(spec.get("window", 20))
        return (
            df.with_columns(daily_ret_expr)
            .with_columns(
                pl.when(pl.col("_r1").is_not_null())
                .then((pl.col("_r1") > 0).cast(pl.Float64))
                .otherwise(None)
                .alias("_pos")
            )
            .with_columns(
                pl.col("_pos").rolling_mean(window_size=w, min_samples=w).over("symbol").alias(fid)
            )
            .drop(["_r1", "_pos"])
        )

    raise ResearchError(f"不支持的内置因子算子类型: {op!r}（factor_id={fid!r}）")


def _render_evidence_header(hypothesis: FactorHypothesis, evaluation: FactorEvaluationResult) -> str:
    tr = evaluation.train_metrics
    va = evaluation.valid_metrics
    te = evaluation.test_metrics
    bt = evaluation.oos_backtest
    lines = [
        f'"""隔离研究候选因子草稿：{hypothesis.name}（visibility="private"，仅供人工审阅后手动迁入）',
        "",
        f"因子编号: {hypothesis.factor_id}",
        f"经济假设: {hypothesis.hypothesis}",
        f"公式说明: {hypothesis.formula_desc}",
        f"实验编号: {evaluation.experiment_id}",
        f"前向窗口: H={evaluation.forward_horizon} 交易日（入场口径={evaluation.forward_entry_mode}） | "
        f"净化隔离带: embargo={evaluation.embargo_days} 交易日",
        f"推荐方向: {'正向 (+1)' if evaluation.direction > 0 else '负向 (-1)'}（严格由 Train 切分确定）",
        f"多重检验: method={evaluation.multiple_testing_method}, n_trials={evaluation.n_trials}, "
        f"p_adj={evaluation.adjusted_p_value}, 要求 |t|>={evaluation.required_abs_t_stat:.3f}",
        f"Train ({evaluation.split.train.start_date} ~ {evaluation.split.train.end_date}): "
        f"RankIC={tr.rank_ic_mean if tr else None}, ICIR={tr.icir if tr else None}, 覆盖率={tr.coverage_ratio if tr else None}",
        f"Valid ({evaluation.split.valid.start_date} ~ {evaluation.split.valid.end_date}): "
        f"RankIC={va.rank_ic_mean if va else None}, ICIR={va.icir if va else None}, 覆盖率={va.coverage_ratio if va else None}",
        f"Test(OOS) ({evaluation.split.test.start_date} ~ {evaluation.split.test.end_date}): "
        f"RankIC={te.rank_ic_mean if te else None}, ICIR={te.icir if te else None}, "
        f"t={te.rank_ic_t_stat if te else None}"
        + (f" (NW lag={te.newey_west_lag}, t_iid={te.rank_ic_t_stat_iid})" if (te and te.newey_west_lag > 0) else "")
        + f", 单调性={te.directional_monotonicity if te else None}, "
        f"子期一致率={te.yearly_direction_consistency if te else None}, 覆盖率={te.coverage_ratio if te else None}",
        f"既有因子最大相关: {evaluation.max_abs_corr_with_existing}（最相近: {evaluation.most_correlated_factor}）",
    ]
    if bt is not None:
        lines.append(
            f"OOS 扣费回测: 净收益={bt.total_return_pct:+.2f}%, 基准={bt.benchmark_return_pct}%, "
            f"超额={bt.excess_return_pct}%, 最大回撤={bt.max_drawdown_pct:.2f}%, "
            f"双边年化换手={bt.bilateral_annualized_turnover_pct:.1f}%（单边={bt.annualized_turnover_pct:.1f}%，退市股含否={bt.has_delisted_stocks}）"
        )
    lines.extend(
        [
            "",
            "隔离提示：本文件由 research/ 自动生成于 <private>/data/research/candidates/，",
            "请人工审阅代码逻辑与 OOS 证据后再决定是否手动复制至 <private>/factors/。",
            '"""',
        ]
    )
    return "\n".join(lines)


def _render_operator_compute_body(op: str, spec: dict[str, Any]) -> str:
    """为每种内置确定性算子生成纯标准库、严格不填零的 compute(ctx, universe) 实现。"""
    if op == "vol_adj_momentum":
        w = int(spec.get("window", 20))
        return f"""
        window, err = require_daily_window(ctx, sym, {w + 1}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_closes = _extract_adj_series(window, "close")
        if adj_closes is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内存在收盘价或复权因子缺失")
            continue
        ret_pct = (adj_closes[-1] / adj_closes[0] - 1.0) * 100.0
        rets = [(adj_closes[i] / adj_closes[i - 1] - 1.0) * 100.0 for i in range(1, len(adj_closes))]
        mean_r = sum(rets) / len(rets)
        vol = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1))
        if vol <= 1e-8:
            results[sym] = _missing(META["unit"], as_of, source, "窗口收益波动率为零，无法计算波动率调整动量")
            continue
        val = ret_pct / vol
"""

    if op == "price_volume_corr":
        w = int(spec.get("window", 10))
        return f"""
        window, err = require_daily_window(ctx, sym, {w + 1}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_closes = _extract_adj_series(window, "close")
        vols = _extract_pos_series(window, "volume")
        if adj_closes is None or vols is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内收盘价、复权因子或成交量缺失")
            continue
        xs = [adj_closes[i] / adj_closes[i - 1] - 1.0 for i in range(1, len(adj_closes))]
        ys = [math.log(vols[i] / vols[i - 1]) for i in range(1, len(vols))]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        vx = sum((x - mx) ** 2 for x in xs) / len(xs)
        vy = sum((y - my) ** 2 for y in ys) / len(ys)
        if vx <= 1e-14 or vy <= 1e-14:
            results[sym] = _missing(META["unit"], as_of, source, "收益或量变方差为零，量价相关性未定义")
            continue
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / len(xs)
        val = max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))
"""

    if op == "short_mid_trend_diff":
        ws = int(spec.get("short", 5))
        wm = int(spec.get("mid", 20))
        wl = int(spec.get("long", 60))
        return f"""
        window, err = require_daily_window(ctx, sym, {wl}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_closes = _extract_adj_series(window, "close")
        if adj_closes is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内存在收盘价或复权因子缺失")
            continue
        ma_s = sum(adj_closes[-{ws}:]) / {ws}
        ma_m = sum(adj_closes[-{wm}:]) / {wm}
        ma_l = sum(adj_closes[-{wl}:]) / {wl}
        if ma_m <= 0 or ma_l <= 0:
            results[sym] = _missing(META["unit"], as_of, source, "中长期复权均线非正，无法计算趋势差")
            continue
        val = ((ma_s / ma_m - 1.0) - (ma_m / ma_l - 1.0)) * 100.0
"""

    if op == "breakout_drawdown_ratio":
        w = int(spec.get("window", 20))
        return f"""
        window, err = require_daily_window(ctx, sym, {w}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_h = _extract_adj_series(window, "high")
        adj_l = _extract_adj_series(window, "low")
        adj_c = _extract_adj_series(window, "close")
        if adj_h is None or adj_l is None or adj_c is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内高低收盘价或复权因子缺失")
            continue
        hi_w = max(adj_h)
        lo_w = min(adj_l)
        span = hi_w - lo_w
        if span <= 1e-8:
            results[sym] = _missing(META["unit"], as_of, source, "窗口复权高低价差为零，区间位置未定义")
            continue
        val = (adj_c[-1] - lo_w) / span
"""

    if op == "amihud_illiquidity":
        w = int(spec.get("window", 20))
        return f"""
        window, err = require_daily_window(ctx, sym, {w + 1}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_c = _extract_adj_series(window, "close")
        amts = _extract_pos_series(window[1:], "amount")
        if adj_c is None or amts is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内收盘价、复权因子或成交额缺失")
            continue
        ratios = [abs(adj_c[i] / adj_c[i - 1] - 1.0) / (amts[i - 1] / 1e8) for i in range(1, len(adj_c))]
        val = sum(ratios) / len(ratios)
"""

    if op == "amplitude_contraction":
        ws = int(spec.get("short", 5))
        wl = int(spec.get("long", 20))
        return f"""
        window, err = require_daily_window(ctx, sym, {wl}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        amps = []
        ok = True
        for bar in window:
            h, l, c = bar.get("high"), bar.get("low"), bar.get("close")
            if h is None or l is None or c is None or float(c) <= 0 or float(h) < float(l):
                ok = False
                break
            amps.append((float(h) - float(l)) / float(c))
        if not ok:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内高低收盘价缺失或异常")
            continue
        amp_s = sum(amps[-{ws}:]) / {ws}
        amp_l = sum(amps) / len(amps)
        if amp_l <= 1e-8:
            results[sym] = _missing(META["unit"], as_of, source, "中期平均振幅为零，收缩比未定义")
            continue
        val = amp_s / amp_l
"""

    if op == "intraday_body_ret":
        w = int(spec.get("window", 10))
        return f"""
        window, err = require_daily_window(ctx, sym, {w}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        opens = _extract_pos_series(window, "open")
        closes = _extract_pos_series(window, "close")
        if opens is None or closes is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内开盘价或收盘价缺失")
            continue
        bodies = [(c / o - 1.0) * 100.0 for o, c in zip(opens, closes)]
        val = sum(bodies) / len(bodies)
"""

    if op == "overnight_gap_mean":
        w = int(spec.get("window", 10))
        return f"""
        window, err = require_daily_window(ctx, sym, {w + 1}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_o = _extract_adj_series(window[1:], "open")
        adj_c = _extract_adj_series(window[:-1], "close")
        if adj_o is None or adj_c is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内开盘价、收盘价或复权因子缺失")
            continue
        gaps = [(o / c - 1.0) * 100.0 for o, c in zip(adj_o, adj_c)]
        val = sum(gaps) / len(gaps)
"""

    if op == "trend_efficiency":
        w = int(spec.get("window", 20))
        return f"""
        window, err = require_daily_window(ctx, sym, {w + 1}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_c = _extract_adj_series(window, "close")
        if adj_c is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内收盘价或复权因子缺失")
            continue
        path = sum(abs(adj_c[i] - adj_c[i - 1]) for i in range(1, len(adj_c)))
        if path <= 1e-8:
            results[sym] = _missing(META["unit"], as_of, source, "窗口价格总路径为零，效率比未定义")
            continue
        val = (adj_c[-1] - adj_c[0]) / path
"""

    if op == "downside_vol_ratio":
        w = int(spec.get("window", 20))
        return f"""
        window, err = require_daily_window(ctx, sym, {w + 1}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_c = _extract_adj_series(window, "close")
        if adj_c is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内收盘价或复权因子缺失")
            continue
        rets = [adj_c[i] / adj_c[i - 1] - 1.0 for i in range(1, len(adj_c))]
        m_tot = sum(r * r for r in rets) / len(rets)
        if m_tot <= 1e-14:
            results[sym] = _missing(META["unit"], as_of, source, "窗口总平方收益为零，下行波动占比未定义")
            continue
        m_neg = sum((r * r if r < 0 else 0.0) for r in rets) / len(rets)
        val = math.sqrt(m_neg / m_tot)
"""

    if op == "amount_weighted_ret":
        w = int(spec.get("window", 10))
        bw = int(spec.get("base_window", 20))
        need = max(w + 1, bw + w)
        return f"""
        window, err = require_daily_window(ctx, sym, {need}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_c = _extract_adj_series(window, "close")
        amts = _extract_pos_series(window, "amount")
        if adj_c is None or amts is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内收盘价、复权因子或成交额缺失")
            continue
        wrets = []
        n_total = len(window)
        for idx in range(n_total - {w}, n_total):
            base_ma = sum(amts[idx - {bw} + 1 : idx + 1]) / {bw}
            if base_ma <= 0:
                wrets = []
                break
            dret_pct = (adj_c[idx] / adj_c[idx - 1] - 1.0) * 100.0
            wrets.append(dret_pct * (amts[idx] / base_ma))
        if len(wrets) != {w}:
            results[sym] = _missing(META["unit"], as_of, source, "基准成交额均值异常，无法计算加权收益")
            continue
        val = sum(wrets) / len(wrets)
"""

    if op == "positive_ret_ratio":
        w = int(spec.get("window", 20))
        return f"""
        window, err = require_daily_window(ctx, sym, {w + 1}, META["unit"])
        if err is not None:
            results[sym] = err
            continue
        assert window is not None
        adj_c = _extract_adj_series(window, "close")
        if adj_c is None:
            results[sym] = _missing(META["unit"], as_of, source, "窗口内收盘价或复权因子缺失")
            continue
        pos = sum(1 for i in range(1, len(adj_c)) if adj_c[i] > adj_c[i - 1])
        val = pos / (len(adj_c) - 1)
"""

    raise ResearchError(f"无法为未知算子 {op!r} 生成候选因子草稿代码")


def render_candidate_factor_code(
    hypothesis: FactorHypothesis,
    evaluation: FactorEvaluationResult,
) -> str:
    """生成符合 `factors/registry.py` `META` + `compute(ctx, universe)` 契约的独立 Python 草稿。"""
    header = _render_evidence_header(hypothesis, evaluation)
    if hypothesis.code_template:
        return f"{header}\n\n{hypothesis.code_template.lstrip()}"

    op = str(hypothesis.operator_spec.get("op") or "").strip()
    body = _render_operator_compute_body(op, hypothesis.operator_spec)
    # 针对 amount_weighted_ret 同步 warmup_days，确保与 compute 窗口一致
    warmup_eff = hypothesis.warmup_days
    if op == "amount_weighted_ret":
        w = int(hypothesis.operator_spec.get("window", 10))
        bw = int(hypothesis.operator_spec.get("base_window", 20))
        warmup_eff = max(warmup_eff, w + 1, bw + w)

    req_fields_repr = repr(tuple(hypothesis.required_fields))
    desc = f"{hypothesis.hypothesis}（公式: {hypothesis.formula_desc}）"

    return f'''{header}

from __future__ import annotations

import math
from typing import Any

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {{
    "id": {hypothesis.factor_id!r},
    "name": {hypothesis.name!r},
    "version": {hypothesis.version!r},
    "visibility": "private",
    "required_datasets": ("daily_bars",),
    "required_fields": {req_fields_repr},
    "warmup_days": {int(warmup_eff)},
    "depends_on": (),
    "unit": {hypothesis.unit!r},
    "description": {desc!r},
}}


def _missing(unit: str, as_of: Any, source: str | None, reason: str) -> FactorValue:
    return FactorValue(value=None, unit=unit, as_of=as_of, source=source, missing_reason=reason)


def _extract_pos_series(bars: list[dict[str, Any]], field: str) -> list[float] | None:
    out: list[float] = []
    for bar in bars:
        raw = bar.get(field)
        if raw is None or isinstance(raw, bool):
            return None
        val = float(raw)
        if not math.isfinite(val) or val <= 0:
            return None
        out.append(val)
    return out


def _extract_adj_series(bars: list[dict[str, Any]], field: str) -> list[float] | None:
    out: list[float] = []
    for bar in bars:
        raw = bar.get(field)
        af = bar.get("adj_factor")
        if raw is None or af is None or isinstance(raw, bool) or isinstance(af, bool):
            return None
        v_raw, v_af = float(raw), float(af)
        if not math.isfinite(v_raw) or not math.isfinite(v_af) or v_raw <= 0 or v_af <= 0:
            return None
        out.append(v_raw * v_af)
    return out


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    """按标的计算 {hypothesis.name}；缺数显式返回原因，绝不静默填零。"""
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    results: dict[str, FactorValue] = {{}}

    for sym in universe:
{body.rstrip()}
        if not math.isfinite(val):
            results[sym] = _missing(META["unit"], as_of, source, "计算结果非有限数值")
            continue
        results[sym] = FactorValue(
            value=round(float(val), 6),
            unit=META["unit"],
            as_of=as_of,
            source=source,
            details={{
                "experiment_id": {evaluation.experiment_id!r},
                "end_date": str(window[-1]["trade_date"]),
            }},
        )
    return results
'''


def _make_error_result(
    hypothesis: FactorHypothesis,
    split: TemporalSplit,
    *,
    n_trials: int,
    method: str,
    exc: Exception,
    forward_entry_mode: str = "next_open",
) -> FactorEvaluationResult:
    msg = f"候选因子 {hypothesis.factor_id} 计算或评估失败: {exc}"
    return FactorEvaluationResult(
        experiment_id=make_experiment_id(hypothesis.factor_id),
        factor_id=hypothesis.factor_id,
        name=hypothesis.name,
        hypothesis=hypothesis.hypothesis,
        formula_desc=hypothesis.formula_desc,
        forward_horizon=split.forward_horizon,
        embargo_days=split.embargo_days,
        n_trials=max(1, int(n_trials)),
        direction=hypothesis.expected_direction if hypothesis.expected_direction in (-1, 1) else 1,
        split=split,
        train_metrics=None,
        valid_metrics=None,
        test_metrics=None,
        max_abs_corr_with_existing=None,
        most_correlated_factor=None,
        existing_factor_corrs={},
        multiple_testing_method=method,
        adjusted_p_value=None,
        required_abs_t_stat=0.0,
        oos_backtest=None,
        gate_checks=[],
        passed=False,
        status="error",
        rejection_reasons=[msg],
        summary=msg,
        evaluated_at=now_shanghai(),
        error_message=str(exc),
        forward_entry_mode=forward_entry_mode,
    )


def mine_factors(
    settings: Settings,
    *,
    panel: HistoryPanel | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: Sequence[str] | None = None,
    split: TemporalSplit | None = None,
    forward_horizon: int = 5,
    forward_entry_mode: str = "next_open",
    embargo_days: int | None = None,
    train_ratio: float = 0.60,
    valid_ratio: float = 0.20,
    test_ratio: float = 0.20,
    min_split_days: int | None = None,
    hypotheses: Sequence[FactorHypothesis] | None = None,
    hypothesis_generator: Callable[[list[FactorEvaluationResult], int], Sequence[FactorHypothesis]] | None = None,
    rounds: int = 1,
    max_trials: int = 24,
    gate: GateConfig | None = None,
    baseline_factor_cols: Sequence[str] | None = BASELINE_PRICE_VOLUME_FACTORS,
    run_oos_backtest: bool = True,
    portfolio_top_k: int = 10,
    rebalance_every_n_days: int | None = None,
    initial_cash_cents: int = DEFAULT_ACCOUNT_INITIAL_CASH_CENTS,
    fees: FeeConfig | None = None,
    execution_price_mode: str = "open",
    backend: str = "auto",
    exclude_st: bool = True,
    save: bool = True,
    export_drafts: bool = True,
) -> MiningRunResult:
    """运行隔离式「假设 -> 可解释表达式 -> Train/Valid/OOS 评估 -> 反馈留痕 -> 草稿导出」闭环。

    - 全量实验记录（含全部失败、覆盖不足、相关性过高、OOS 淘汰）落盘至 `<private>/data/research/`；
    - 仅通过全部多重检验与 OOS 闸门的因子导出人类可审阅草稿至 `<private>/data/research/candidates/<factor_id>.py`；
    - 绝不触碰 `factors/`、`strategies/`、`runs/` 或 `accounts/`。
    """
    t0 = time_mod.monotonic()
    started_at = now_shanghai()
    if forward_entry_mode not in VALID_FORWARD_ENTRY_MODES:
        raise ResearchError(
            f"forward_entry_mode 必须为 {VALID_FORWARD_ENTRY_MODES} 之一: {forward_entry_mode!r}"
        )
    run_id = make_mining_run_id()
    eff_gate = gate if gate is not None else GateConfig()
    max_t = max(1, int(max_trials))
    n_rounds = max(1, int(rounds))

    hist_panel = (
        panel
        if panel is not None
        else load_history_panel(
            settings,
            start_date=start_date,
            end_date=end_date,
            warmup_calendar_days=180,
            symbols=symbols,
        )
    )
    if hist_panel.bars_df is None or hist_panel.bars_df.height == 0:
        raise ResearchError("历史面板为空，无法执行因子挖掘")

    if split is not None:
        eff_split = split
        validate_temporal_split(eff_split, hist_panel.trading_days if hist_panel.trading_days else None)
    else:
        eff_split = build_temporal_split(
            hist_panel.trading_days,
            forward_horizon=forward_horizon,
            embargo_days=embargo_days,
            train_ratio=train_ratio,
            valid_ratio=valid_ratio,
            test_ratio=test_ratio,
            min_split_days=min_split_days,
        )

    # 预先只算一次基线因子面板，避免多因子重复计算
    baseline_df = (
        compute_price_volume_panel(hist_panel.bars_df) if baseline_factor_cols else None
    )

    evaluated_pairs: list[tuple[FactorHypothesis, FactorEvaluationResult]] = []
    history_results: list[FactorEvaluationResult] = []
    seen_ids: set[str] = set()

    for round_idx in range(n_rounds):
        if len(evaluated_pairs) >= max_t:
            break
        if round_idx == 0:
            if hypotheses is not None:
                batch = list(hypotheses)
            elif hypothesis_generator is not None:
                batch = list(hypothesis_generator([], 0))
            else:
                batch = default_factor_hypotheses()
        else:
            if hypothesis_generator is None:
                break
            batch = list(hypothesis_generator(list(history_results), round_idx))

        if not batch:
            break

        # 过滤重复 factor_id 并截断至剩余额度
        remaining = max_t - len(evaluated_pairs)
        clean_batch: list[FactorHypothesis] = []
        for h in batch:
            if h.factor_id in seen_ids:
                continue
            seen_ids.add(h.factor_id)
            clean_batch.append(h)
            if len(clean_batch) >= remaining:
                break

        if not clean_batch:
            break

        provisional_trials = len(evaluated_pairs) + len(clean_batch)
        for hyp in clean_batch:
            try:
                factor_df = compute_hypothesis_column(hist_panel.bars_df, hyp)
                res = evaluate_factor_panel(
                    hist_panel,
                    factor_df,
                    hyp.factor_id,
                    eff_split,
                    name=hyp.name,
                    hypothesis=hyp.hypothesis,
                    formula_desc=hyp.formula_desc,
                    gate=eff_gate,
                    n_trials=provisional_trials,
                    expected_direction=hyp.expected_direction,
                    baseline_panel_df=baseline_df,
                    baseline_factor_cols=baseline_factor_cols,
                    forward_entry_mode=forward_entry_mode,
                    run_oos_backtest=run_oos_backtest,
                    portfolio_top_k=portfolio_top_k,
                    rebalance_every_n_days=rebalance_every_n_days,
                    initial_cash_cents=initial_cash_cents,
                    fees=fees,
                    execution_price_mode=execution_price_mode,
                    backend=backend,
                    exclude_st=exclude_st,
                )
            except Exception as exc:
                res = _make_error_result(
                    hyp,
                    eff_split,
                    n_trials=provisional_trials,
                    method=eff_gate.multiple_testing_method,
                    exc=exc,
                    forward_entry_mode=forward_entry_mode,
                )
            evaluated_pairs.append((hyp, res))
            history_results.append(res)

    # 使用本轮实际总尝试次数 total_trials 统一执行最终多重检验校正（杜绝多轮窥探低估 n_trials）
    total_trials = len(evaluated_pairs)
    if total_trials > 0:
        if eff_gate.multiple_testing_method == "holm":
            raw_ps = [
                res.test_metrics.rank_ic_p_value if (res.status != "error" and res.test_metrics) else None
                for _, res in evaluated_pairs
            ]
            holm_ps = holm_bonferroni_adjust(raw_ps, total_trials=total_trials)
            # 按 raw_p 升序确定 Holm 有效分母 (M - rank)
            valid_order = sorted(
                [
                    (i, float(p))
                    for i, p in enumerate(raw_ps)
                    if p is not None and math.isfinite(float(p))
                ],
                key=lambda item: item[1],
            )
            rank_by_idx = {orig_i: r for r, (orig_i, _) in enumerate(valid_order)}
        else:
            holm_ps = [None] * total_trials
            rank_by_idx = {}

        for idx, (hyp, res) in enumerate(evaluated_pairs):
            if res.status == "error" or res.train_metrics is None or res.valid_metrics is None or res.test_metrics is None:
                res.n_trials = total_trials
                continue
            denom = (
                max(1, total_trials - rank_by_idx[idx])
                if (eff_gate.multiple_testing_method == "holm" and idx in rank_by_idx)
                else total_trials
            )
            checks, passed, rej_reasons, adj_p, req_t, summary = apply_oos_gates(
                res.train_metrics,
                res.valid_metrics,
                res.test_metrics,
                max_abs_corr_with_existing=res.max_abs_corr_with_existing,
                most_correlated_factor=res.most_correlated_factor,
                oos_backtest=res.oos_backtest,
                gate=eff_gate,
                n_trials=total_trials,
                adjusted_p_override=holm_ps[idx] if eff_gate.multiple_testing_method == "holm" else None,
                effective_alpha_denom=denom,
            )
            res.n_trials = total_trials
            res.gate_checks = checks
            res.passed = passed
            res.status = "passed" if passed else "rejected"
            res.rejection_reasons = rej_reasons
            res.adjusted_p_value = adj_p
            res.required_abs_t_stat = req_t
            res.summary = summary

    # 导出通过全部 OOS 闸门的候选因子草稿 + 全量实验落盘留痕（含全部失败记录）
    passed_ids: list[str] = []
    draft_files: list[str] = []
    for hyp, res in evaluated_pairs:
        if res.passed:
            passed_ids.append(hyp.factor_id)
            if save and export_drafts:
                code_text = render_candidate_factor_code(hyp, res)
                draft_path, _ = export_candidate_factor_draft(settings, hyp, res, code_text)
                res.draft_path = f"candidates/{draft_path.name}"
                draft_files.append(res.draft_path)
        if save:
            save_experiment(settings, res, run_id=run_id)

    finished_at = now_shanghai()
    elapsed_sec = round(time_mod.monotonic() - t0, 4)
    all_exps = [res for _, res in evaluated_pairs]
    passed_count = sum(1 for r in all_exps if r.status == "passed")
    rejected_count = sum(1 for r in all_exps if r.status == "rejected")
    error_count = sum(1 for r in all_exps if r.status == "error")

    merged_warnings: list[str] = list(hist_panel.coverage.coverage_warnings)
    for exp in all_exps:
        if exp.oos_backtest is not None:
            for w in exp.oos_backtest.coverage_warnings:
                if w and w not in merged_warnings:
                    merged_warnings.append(w)

    mining_result = MiningRunResult(
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        elapsed_sec=elapsed_sec,
        split=eff_split,
        gate_config=eff_gate,
        total_trials=total_trials,
        passed_count=passed_count,
        rejected_count=rejected_count,
        error_count=error_count,
        experiments=all_exps,
        passed_factor_ids=passed_ids,
        draft_files=draft_files,
        coverage_warnings=merged_warnings,
    )
    if save:
        save_mining_run(settings, mining_result)
    return mining_result
