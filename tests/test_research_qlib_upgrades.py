"""research/ PIT ST 修复、Newey-West HAC 显著性、前向收益入场时点与 Qlib 启发式诊断单元测试。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import polars as pl

from backtest import HistoryPanel, compute_price_volume_panel, load_history_panel
from backtest.rust_bridge import RebalanceRules
from core.config import Settings
from core.market import SHANGHAI
from ledger import FeeConfig
from research import (
    PIT_ST_SKIPPED_WARNING,
    BacktestCompetitor,
    CompositeFactorResult,
    FactorEvaluationResult,
    GateConfig,
    IcDecayResult,
    RandomBaselineResult,
    ResearchError,
    SplitMetrics,
    SplitWindow,
    apply_oos_gates,
    build_factor_top_k_signals,
    build_temporal_split,
    compare_backtests,
    compute_ic_decay,
    compute_split_forward_returns,
    compute_split_metrics,
    evaluate_composite_factors,
    evaluate_factor_panel,
    mine_factors,
    newey_west_mean_se,
    run_oos_factor_backtest,
    run_random_selection_baseline,
    student_t_two_sided_p,
)


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _make_weekdays(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _make_settings(root: Path) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return Settings(root=root, config={}, _credentials={})


def _build_panel_with_aux(
    root: Path,
    *,
    n_symbols: int = 20,
    n_days: int = 120,
    start: date = date(2024, 1, 2),
    seed: int = 42,
    stock_names: dict[str, str] | None = None,
    aux_stock_st_rows: list[dict] | None = None,
    aux_sw_rows: list[dict] | None = None,
    include_daily_metrics: bool = False,
) -> tuple[Settings, HistoryPanel, list[str], list[str]]:
    """构造带可选 PIT aux/stock_st、aux/sw_industry 与 aux/daily_metrics 的合成 HistoryPanel。"""
    rng = random.Random(seed)
    settings = _make_settings(root)
    days = _make_weekdays(start, n_days)
    day_strs = [d.isoformat() for d in days]
    symbols = [f"60{1000 + i:04d}.SH" for i in range(n_symbols)]

    daily_rows: list[dict] = []
    dm_rows: list[dict] = []
    for s_idx, sym in enumerate(symbols):
        px = 10.0 + (s_idx % 7) * 2.0
        drift = (s_idx - n_symbols / 2.0) * 0.0003
        base_mv = 5e9 * (1.0 + (s_idx % 5) * 0.8)
        for d in days:
            open_px = round(max(2.0, px * (1.0 + rng.gauss(0.0, 0.005))), 2)
            close_px = round(max(2.0, open_px * (1.0 + rng.gauss(drift, 0.016))), 2)
            hi_px = round(max(open_px, close_px) * (1.0 + abs(rng.gauss(0.004, 0.003))), 2)
            lo_px = round(max(0.5, min(open_px, close_px) * (1.0 - abs(rng.gauss(0.004, 0.003)))), 2)
            vol = float(int(900_000 + (s_idx + 1) * 40_000 + rng.randint(0, 300_000)))
            amt = round(vol * close_px, 2)
            daily_rows.append(
                {
                    "thscode": sym,
                    "date_ms": _ms(d),
                    "open_price": open_px,
                    "high_price": hi_px,
                    "low_price": lo_px,
                    "close_price": close_px,
                    "volume": vol,
                    "turnover": amt,
                }
            )
            if include_daily_metrics:
                dm_rows.append(
                    {
                        "symbol": sym,
                        "trade_date": d.isoformat(),
                        "turnover_rate": round(1.5 + (s_idx % 4) * 0.4, 4),
                        "volume_ratio": 1.0,
                        "pe_ttm": 15.0 + s_idx,
                        "pb": 1.5 + s_idx * 0.1,
                        "total_mv": round(base_mv * (close_px / 10.0), 2),
                        "float_mv": round(base_mv * 0.7 * (close_px / 10.0), 2),
                    }
                )
            px = close_px

    hist_dir = root / "data" / "history"
    daily_dir = hist_dir / "daily_k"
    daily_dir.mkdir(parents=True, exist_ok=True)
    by_year: dict[int, list[dict]] = {}
    for row in daily_rows:
        yr = datetime.fromtimestamp(int(row["date_ms"]) / 1000.0, tz=SHANGHAI).year
        by_year.setdefault(yr, []).append(row)
    for yr, rows in by_year.items():
        pl.DataFrame(rows).sort(["thscode", "date_ms"]).write_parquet(
            daily_dir / f"year={yr}.parquet"
        )

    adj_schema = {
        "thscode": pl.String,
        "ex_date_ms": pl.Int64,
        "dividend_per_share": pl.Float64,
        "per_share_bonus": pl.Float64,
        "allotment_ratio": pl.Float64,
        "allotment_price": pl.Float64,
    }
    pl.DataFrame([], schema=adj_schema).write_parquet(hist_dir / "adjustment_events.parquet")

    aux_dir = hist_dir / "aux"
    aux_dir.mkdir(parents=True, exist_ok=True)
    load_aux: list[str] = []

    if aux_stock_st_rows is not None:
        st_schema = {
            "symbol": pl.String,
            "name": pl.String,
            "start_date": pl.String,
            "end_date": pl.String,
            "is_st": pl.Boolean,
            "is_delisting_period": pl.Boolean,
            "is_risk_warning": pl.Boolean,
        }
        pl.DataFrame(aux_stock_st_rows, schema=st_schema).write_parquet(
            aux_dir / "stock_st.parquet"
        )
        load_aux.append("stock_st")

    if aux_sw_rows is not None:
        sw_schema = {
            "symbol": pl.String,
            "industry_code": pl.String,
            "industry_name": pl.String,
            "in_date": pl.String,
            "out_date": pl.String,
        }
        pl.DataFrame(aux_sw_rows, schema=sw_schema).write_parquet(
            aux_dir / "sw_industry.parquet"
        )
        load_aux.append("sw_industry")

    if include_daily_metrics:
        pl.DataFrame(dm_rows).write_parquet(aux_dir / "daily_metrics.parquet")
        load_aux.append("daily_metrics")

    lg_dir = root / "data" / "last_good"
    lg_dir.mkdir(parents=True, exist_ok=True)
    name_map = stock_names or {}
    (lg_dir / "market_snapshot.json").write_text(
        json.dumps(
            {
                "records": [
                    {"symbol": sym, "name": name_map.get(sym, f"样例股{i}")}
                    for i, sym in enumerate(symbols)
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    panel = load_history_panel(
        settings,
        start_date=day_strs[0],
        end_date=day_strs[-1],
        warmup_calendar_days=0,
        load_aux=tuple(load_aux),
    )
    return settings, panel, symbols, day_strs


class TestResearchSubmoduleImportIsolation(unittest.TestCase):
    """核验 research 全子模块顶层零 polars / pandas 加载隔离。"""

    def test_all_research_submodules_zero_top_level_polars_or_pandas(self) -> None:
        code = (
            "import sys, research, research.models, research.splits, "
            "research.evaluator, research.arena, research.miner, "
            "research.store, research.diagnostics, research.factor_lab; "
            "assert 'polars' not in sys.modules, 'polars leaked into sys.modules'; "
            "assert 'pandas' not in sys.modules, 'pandas leaked into sys.modules'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestPitStAntiLeakage(unittest.TestCase):
    """核验 build_factor_top_k_signals / run_oos_factor_backtest / compare_backtests PIT ST 过滤。"""

    def test_pit_st_filters_only_active_interval_and_never_uses_static_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_days = 40
            days_d = _make_weekdays(date(2024, 1, 2), n_days)
            day_strs = [d.isoformat() for d in days_d]
            sym_st = "601000.SH"
            sym_del = "601001.SH"
            sym_rw = "601002.SH"

            # sym_st 在第 15~24 天处于 *ST，前后均为正常股；最新快照名称带 *ST
            st_rows = [
                {
                    "symbol": sym_st,
                    "name": "正常甲",
                    "start_date": day_strs[0],
                    "end_date": day_strs[14],
                    "is_st": False,
                    "is_delisting_period": False,
                    "is_risk_warning": False,
                },
                {
                    "symbol": sym_st,
                    "name": "*ST甲",
                    "start_date": day_strs[15],
                    "end_date": day_strs[24],
                    "is_st": True,
                    "is_delisting_period": False,
                    "is_risk_warning": True,
                },
                {
                    "symbol": sym_st,
                    "name": "摘帽甲",
                    "start_date": day_strs[25],
                    "end_date": None,
                    "is_st": False,
                    "is_delisting_period": False,
                    "is_risk_warning": False,
                },
                {
                    "symbol": sym_del,
                    "name": "退市乙",
                    "start_date": day_strs[20],
                    "end_date": None,
                    "is_st": False,
                    "is_delisting_period": True,
                    "is_risk_warning": False,
                },
                {
                    "symbol": sym_rw,
                    "name": "风险丙",
                    "start_date": day_strs[10],
                    "end_date": day_strs[19],
                    "is_st": False,
                    "is_delisting_period": False,
                    "is_risk_warning": True,
                },
            ]

            settings, panel_pit, symbols, days = _build_panel_with_aux(
                root / "with_pit",
                n_symbols=10,
                n_days=n_days,
                seed=11,
                stock_names={sym_st: "*ST甲", sym_del: "退市乙"},
                aux_stock_st_rows=st_rows,
            )

            # 给 sym_st 最高因子分（100），sym_del 次高（90），sym_rw 第三（80），其余递增
            score_map = {sym_st: 100.0, sym_del: 90.0, sym_rw: 80.0}
            f_df = panel_pit.bars_df.with_columns(
                pl.col("symbol").replace_strict(score_map, default=10.0).alias("my_alpha")
            )

            # 1. 有 PIT stock_st：仅在生效区间内剔除，生效前与摘帽后必须保留
            warns_pit: list[str] = []
            sigs_pit = build_factor_top_k_signals(
                f_df,
                "my_alpha",
                days,
                direction=1,
                top_k=2,
                rebalance_every_n_days=5,
                stock_metadata=panel_pit.stock_metadata,
                aux_stock_st_df=panel_pit.aux_tables["stock_st"],
                exclude_st=True,
                warnings_out=warns_pit,
            )
            self.assertEqual(warns_pit, [])
            by_sig_date = {
                str(r["signal_date"]): set(r["syms"])
                for r in sigs_pit.group_by("signal_date").agg(pl.col("symbol").alias("syms")).iter_rows(named=True)
            }
            # day 0, 5, 10: sym_st 尚未 ST -> 必须入选
            self.assertIn(sym_st, by_sig_date[days[0]])
            self.assertIn(sym_st, by_sig_date[days[5]])
            self.assertIn(sym_st, by_sig_date[days[10]])
            # day 15, 20: sym_st 处于 ST -> 必须被剔除
            self.assertNotIn(sym_st, by_sig_date[days[15]])
            self.assertNotIn(sym_st, by_sig_date[days[20]])
            # day 25, 30, 35: sym_st 已摘帽 -> 必须恢复入选
            self.assertIn(sym_st, by_sig_date[days[25]])
            self.assertIn(sym_st, by_sig_date[days[30]])
            # day 20, 25: sym_del 处于退市整理期 -> 必须被剔除；day 0~15 尚未进入 -> 必须入选
            self.assertIn(sym_del, by_sig_date[days[0]])
            self.assertIn(sym_del, by_sig_date[days[15]])
            self.assertNotIn(sym_del, by_sig_date[days[20]])
            self.assertNotIn(sym_del, by_sig_date[days[25]])
            # day 15: sym_rw 处于风险警示 -> 不得入选（top2 应为 sym_del + 1 只普通股）
            self.assertNotIn(sym_rw, by_sig_date[days[15]])

            # 2. factor_df 自带 PIT 列时直接生效且零告警
            f_with_cols = f_df.with_columns(
                (
                    (pl.col("symbol") == sym_st) & (pl.col("trade_date") >= days[15]) & (pl.col("trade_date") <= days[24])
                ).alias("is_st")
            )
            warns_inline: list[str] = []
            sigs_inline = build_factor_top_k_signals(
                f_with_cols,
                "my_alpha",
                days,
                direction=1,
                top_k=1,
                rebalance_every_n_days=5,
                exclude_st=True,
                warnings_out=warns_inline,
            )
            self.assertEqual(warns_inline, [])
            inline_by_date = {
                str(r["signal_date"]): str(r["symbol"])
                for r in sigs_inline.iter_rows(named=True)
            }
            self.assertEqual(inline_by_date[days[0]], sym_st)
            self.assertNotEqual(inline_by_date[days[15]], sym_st)
            self.assertEqual(inline_by_date[days[25]], sym_st)

            # 3. 缺失 PIT stock_st（即使 stock_metadata 含 *ST / 退市名称）：绝不倒滤，且发出显式中文告警
            settings_no, panel_no_st, _, days_no = _build_panel_with_aux(
                root / "without_pit",
                n_symbols=10,
                n_days=n_days,
                seed=11,
                stock_names={sym_st: "*ST甲", sym_del: "退市乙"},
                aux_stock_st_rows=None,
            )
            self.assertNotIn("stock_st", panel_no_st.aux_tables)
            f_no = panel_no_st.bars_df.with_columns(
                pl.col("symbol").replace_strict(score_map, default=10.0).alias("my_alpha")
            )
            warns_no: list[str] = []
            sigs_no = build_factor_top_k_signals(
                f_no,
                "my_alpha",
                days_no,
                direction=1,
                top_k=2,
                rebalance_every_n_days=5,
                stock_metadata=panel_no_st.stock_metadata,
                aux_stock_st_df=None,
                exclude_st=True,
                warnings_out=warns_no,
            )
            self.assertIn(PIT_ST_SKIPPED_WARNING, warns_no)
            no_by_date = {
                str(r["signal_date"]): set(r["syms"])
                for r in sigs_no.group_by("signal_date").agg(pl.col("symbol").alias("syms")).iter_rows(named=True)
            }
            # 不可拿静态 *ST / 退市名称倒滤，因此每期 top2 仍为 sym_st 与 sym_del
            self.assertEqual(no_by_date[days_no[0]], {sym_st, sym_del})
            self.assertEqual(no_by_date[days_no[15]], {sym_st, sym_del})

            # 4. run_oos_factor_backtest 与 compare_backtests 同步透传告警 / 使用 PIT stock_st
            win = SplitWindow("test", days[0], days[-1], tuple(days))
            bt_with_pit = run_oos_factor_backtest(
                panel_pit, f_df, "my_alpha", win, direction=1, top_k=2, rebalance_every_n_days=5, backend="python"
            )
            self.assertFalse(any(PIT_ST_SKIPPED_WARNING in w for w in bt_with_pit.coverage_warnings))

            bt_no_pit = run_oos_factor_backtest(
                panel_no_st, f_no, "my_alpha", win, direction=1, top_k=2, rebalance_every_n_days=5, backend="python"
            )
            self.assertTrue(any(PIT_ST_SKIPPED_WARNING in w for w in bt_no_pit.coverage_warnings))

            # compare_backtests factor_top_k 模式：无 PIT stock_st 时必透传告警；有 PIT stock_st 时不报告警
            comp = [
                BacktestCompetitor(
                    competitor_id="mom_top2",
                    label="动量Top2",
                    mode="factor_top_k",
                    factor_col="ret_5d",
                    factor_direction=1,
                    top_k=2,
                    rebalance_every_n_days=5,
                )
            ]
            arena_no_pit = compare_backtests(
                settings_no, comp, panel=panel_no_st, start_date=days[10], end_date=days[-1], backend="python"
            )
            self.assertTrue(any(PIT_ST_SKIPPED_WARNING in w for w in arena_no_pit["coverage_warnings"]))

            arena_pit = compare_backtests(
                settings, comp, panel=panel_pit, start_date=days[10], end_date=days[-1], backend="python"
            )
            self.assertFalse(any(PIT_ST_SKIPPED_WARNING in w for w in arena_pit["coverage_warnings"]))

            # exclude_st=False 时不报缺失 PIT ST 告警
            warns_off: list[str] = []
            build_factor_top_k_signals(
                f_no, "my_alpha", days_no, top_k=2, exclude_st=False, warnings_out=warns_off
            )
            self.assertEqual(warns_off, [])


class TestNeweyWestAndForwardEntryModes(unittest.TestCase):
    """核验 Newey-West HAC 均值标准误、重叠 t-stat 惩罚与三种前向收益入场时点。"""

    def test_newey_west_mean_se_hand_calculated_and_edge_cases(self) -> None:
        # 1. 手算样本校验：lag=0 与经典 s / sqrt(n) 逐位一致；lag=2 与 Bartlett 核手算一致
        xs = [0.02, 0.05, 0.08, 0.06, 0.01, -0.02, 0.03, 0.07, 0.09, 0.04]
        n = len(xs)
        mean_x = sum(xs) / n
        e = [x - mean_x for x in xs]
        s_iid = math.sqrt(sum(v * v for v in e) / (n - 1)) / math.sqrt(n)
        self.assertAlmostEqual(newey_west_mean_se(xs, 0), s_iid, places=12)

        gamma0 = sum(v * v for v in e) / n
        gamma1 = sum(e[t] * e[t - 1] for t in range(1, n)) / n
        gamma2 = sum(e[t] * e[t - 2] for t in range(2, n)) / n
        expected_nw2 = math.sqrt((gamma0 + 2.0 * (2.0 / 3.0) * gamma1 + 2.0 * (1.0 / 3.0) * gamma2) / (n - 1))
        self.assertAlmostEqual(newey_west_mean_se(xs, 2), expected_nw2, places=12)

        # 2. 强正自相关重叠序列（MA(4)）：HAC 标准误必显著大于 i.i.d. 标准误
        rng = random.Random(2026)
        eps = [rng.gauss(0.0, 1.0) for _ in range(120)]
        ma4 = [sum(eps[i : i + 5]) / 5.0 + 0.15 for i in range(100)]
        se_iid = newey_west_mean_se(ma4, 0)
        se_nw4 = newey_west_mean_se(ma4, 4)
        self.assertIsNotNone(se_iid)
        self.assertIsNotNone(se_nw4)
        self.assertGreater(se_nw4, se_iid * 1.4)

        # 3. 边界条件：短序列、常数序列、强负自相关交替序列
        self.assertIsNone(newey_west_mean_se([], 4))
        self.assertIsNone(newey_west_mean_se([0.05], 4))
        self.assertEqual(newey_west_mean_se([0.03, 0.03, 0.03, 0.03], 3), 0.0)
        short_se = newey_west_mean_se([0.1, 0.2], 10)
        self.assertIsNotNone(short_se)
        self.assertGreater(short_se, 0.0)
        alt_se = newey_west_mean_se([1.0, -1.0] * 10, 4)
        self.assertIsNotNone(alt_se)
        self.assertGreater(alt_se, 0.0)

    def test_overlapping_horizon_tstat_deflated_and_gates_enforce_nw(self) -> None:
        # 构造 12 只股票 × 65 天，给每只股票一个缓慢漂移的真实重叠 5 日趋势，使 daily_ics 强正自相关
        days = [d.isoformat() for d in _make_weekdays(date(2024, 1, 2), 65)]
        win = SplitWindow("test", days[0], days[-1], tuple(days))
        rng = random.Random(99)
        rows: list[dict] = []
        # 每日构造带有强正自相关(AR1)的目标 IC 信号驱动的次日收益
        for s_idx in range(12):
            sym = f"60{4000 + s_idx:04d}.SH"
            px = 10.0
            for d_idx, day in enumerate(days):
                # 周期性反转漂移导致 5 日重叠 IC 强正自相关，均值弱正
                phase = math.sin(d_idx / 5.0)
                f_val = float(s_idx - 5.5)
                ret = 0.001 + (0.0005 + 0.003 * phase) * (s_idx - 5.5) + rng.gauss(0.0, 0.015)
                rows.append(
                    {
                        "symbol": sym,
                        "trade_date": day,
                        "open": px,
                        "high": px * 1.01,
                        "low": px * 0.99,
                        "close": px,
                        "adj_factor": 1.0,
                        "adj_close": px,
                        "suspended": False,
                        "sig_f": f_val,
                    }
                )
                px = max(1.0, px * (1.0 + ret))

        df = pl.DataFrame(rows)
        labeled = compute_split_forward_returns(df, win, forward_horizon=5, entry_mode="close")
        m_h1, _ = compute_split_metrics(labeled, win, "sig_f", min_cross_section=10, forward_horizon=1)
        m_h5, _ = compute_split_metrics(labeled, win, "sig_f", min_cross_section=10, forward_horizon=5)

        self.assertEqual(m_h1.newey_west_lag, 0)
        self.assertEqual(m_h1.rank_ic_t_stat, m_h1.rank_ic_t_stat_iid)

        self.assertEqual(m_h5.newey_west_lag, 4)
        self.assertEqual(m_h5.rank_ic_t_stat_iid, m_h1.rank_ic_t_stat_iid)
        self.assertIsNotNone(m_h5.rank_ic_t_stat)
        self.assertIsNotNone(m_h5.rank_ic_t_stat_iid)
        # 正自相关重叠收益下，Newey-West |t| 必须显著低于虚高的 i.i.d. |t|
        self.assertLess(abs(m_h5.rank_ic_t_stat), abs(m_h5.rank_ic_t_stat_iid))
        self.assertGreater(m_h5.rank_ic_p_value, m_h1.rank_ic_p_value)

        # 验证 SplitMetrics 序列化往返及旧版无新字段 JSON 向后兼容
        restored = SplitMetrics.from_dict(m_h5.to_dict())
        self.assertEqual(restored, m_h5)
        legacy_dict = m_h5.to_dict()
        for k in (
            "rank_ic_t_stat_iid",
            "newey_west_lag",
            "missing_fwd_return_rows",
            "dropped_fwd_return_rows",
            "forward_return_coverage_ratio",
        ):
            legacy_dict.pop(k, None)
        legacy_restored = SplitMetrics.from_dict(legacy_dict)
        self.assertEqual(legacy_restored.newey_west_lag, 0)
        self.assertEqual(legacy_restored.rank_ic_t_stat_iid, m_h5.rank_ic_t_stat)

        # 闸门验证：当 t_iid=2.8（若不校正会通过）但 t_nw=1.5（校正后不显著），apply_oos_gates 必须拦截
        p_nw = student_t_two_sided_p(1.5, 49)
        borderline = SplitMetrics(
            split_name="test",
            start_date=days[0],
            end_date=days[49],
            trading_days=50,
            evaluated_days=50,
            active_rows=600,
            valid_factor_rows=600,
            missing_factor_rows=0,
            paired_rows=550,
            coverage_ratio=1.0,
            rank_ic_mean=0.04,
            rank_ic_std=0.10,
            icir=0.40,
            rank_ic_win_rate=0.65,
            rank_ic_positive_rate=0.65,
            rank_ic_t_stat=1.50,
            rank_ic_p_value=p_nw,
            quantile_returns={"Q1": -0.5, "Q2": 0.0, "Q3": 0.2, "Q4": 0.5, "Q5": 1.0},
            long_short_spread_pct=1.5,
            directional_spread_pct=1.5,
            monotonicity=1.0,
            directional_monotonicity=1.0,
            yearly_direction_consistency=1.0,
            subperiod_ics={"2024": 0.04},
            rank_ic_t_stat_iid=2.8284,
            newey_west_lag=4,
        )
        checks, passed, _, _, _, _ = apply_oos_gates(
            borderline,
            borderline,
            borderline,
            max_abs_corr_with_existing=0.1,
            most_correlated_factor="ret_5d",
            oos_backtest=None,
            gate=GateConfig(min_oos_t_stat_base=2.0),
            n_trials=1,
        )
        self.assertFalse(passed)
        mt_chk = [c for c in checks if c.name == "multiple_testing_t_stat"][0]
        self.assertFalse(mt_chk.passed)
        self.assertIn("Newey-West HAC lag=4", mt_chk.reason)

    def test_forward_return_entry_modes_exact_values_delisting_drops_and_anti_leakage(self) -> None:
        # 手算 6 日 2 股（含除权因子翻倍与第 2 股中途退市停牌）核验三种入场时点精确值
        days = [d.isoformat() for d in _make_weekdays(date(2025, 1, 2), 6)]
        win = SplitWindow("test", days[0], days[-1], tuple(days))

        # 股票 A 全程有效，第 3 天发生 2 倍除权（名义价减半、adj_factor 翻倍 -> 后复权连续）
        a_opens = [10.0, 11.0, 12.0, 7.0, 8.0, 9.0]
        a_closes = [10.5, 11.5, 12.5, 7.5, 8.5, 9.5]
        a_af = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]

        rows: list[dict] = []
        for idx, day in enumerate(days):
            rows.append(
                {
                    "symbol": "600001.SH",
                    "trade_date": day,
                    "open": a_opens[idx],
                    "close": a_closes[idx],
                    "adj_factor": a_af[idx],
                    "adj_close": a_closes[idx] * a_af[idx],
                    "suspended": False,
                    "f": 1.0,
                }
            )
            # 股票 B 仅交易前 3 天（第 3 天后退市消失），用于验证退市丢失前向收益被诚实计数
            if idx < 3:
                rows.append(
                    {
                        "symbol": "600002.SH",
                        "trade_date": day,
                        "open": 20.0 + idx,
                        "close": 20.5 + idx,
                        "adj_factor": 1.0,
                        "adj_close": 20.5 + idx,
                        "suspended": False,
                        "f": 2.0,
                    }
                )

        df = pl.DataFrame(rows)

        # H = 2:
        # close: T=0 -> close[2]/close[0] - 1; T=1 -> adj_close[3]/adj_close[1] - 1; T=4,5 null
        lab_close = compute_split_forward_returns(df, win, 2, entry_mode="close")
        a_close = {
            r["trade_date"]: r["_fwd_ret_pct"]
            for r in lab_close.filter(pl.col("symbol") == "600001.SH").iter_rows(named=True)
        }
        self.assertAlmostEqual(a_close[days[0]], (12.5 / 10.5 - 1.0) * 100.0, places=8)
        self.assertAlmostEqual(a_close[days[1]], ((7.5 * 2.0) / 11.5 - 1.0) * 100.0, places=8)
        self.assertIsNone(a_close[days[4]])
        self.assertIsNone(a_close[days[5]])

        # next_close: T=0 -> adj_close[3]/adj_close[1] - 1; T=2 -> adj_close[5]/adj_close[3] - 1; T=3,4,5 null
        lab_nc = compute_split_forward_returns(df, win, 2, entry_mode="next_close")
        a_nc = {
            r["trade_date"]: r["_fwd_ret_pct"]
            for r in lab_nc.filter(pl.col("symbol") == "600001.SH").iter_rows(named=True)
        }
        self.assertAlmostEqual(a_nc[days[0]], ((7.5 * 2.0) / 11.5 - 1.0) * 100.0, places=8)
        self.assertAlmostEqual(a_nc[days[2]], ((9.5 * 2.0) / (7.5 * 2.0) - 1.0) * 100.0, places=8)
        self.assertIsNone(a_nc[days[3]])
        self.assertIsNone(a_nc[days[4]])
        self.assertIsNone(a_nc[days[5]])

        # next_open: T=0 -> adj_open[3]/adj_open[1] - 1; T=2 -> adj_open[5]/adj_open[3] - 1; T=3,4,5 null
        lab_no = compute_split_forward_returns(df, win, 2, entry_mode="next_open")
        a_no = {
            r["trade_date"]: r["_fwd_ret_pct"]
            for r in lab_no.filter(pl.col("symbol") == "600001.SH").iter_rows(named=True)
        }
        self.assertAlmostEqual(a_no[days[0]], ((7.0 * 2.0) / 11.0 - 1.0) * 100.0, places=8)
        self.assertAlmostEqual(a_no[days[2]], ((9.0 * 2.0) / (7.0 * 2.0) - 1.0) * 100.0, places=8)
        self.assertIsNone(a_no[days[3]])

        # 股票 B 在可评估日 days[0], days[1], days[2] 均无法拿到 T+1+2 日开盘价（已退市）-> dropped_fwd_return_rows == 3
        m_no, _ = compute_split_metrics(lab_no, win, "f", min_cross_section=5, forward_horizon=2)
        self.assertEqual(m_no.valid_factor_rows, 9)
        self.assertEqual(m_no.paired_rows, 3)  # 仅 A 的前 3 天可配对
        self.assertEqual(m_no.missing_fwd_return_rows, 6)  # A 末尾 3 天 + B 退市 3 天
        self.assertEqual(m_no.dropped_fwd_return_rows, 3)  # 精准识别出窗内退市丢失的 3 行
        self.assertAlmostEqual(m_no.forward_return_coverage_ratio, 3 / 6, places=6)

        # 跨界防泄漏：在窗口之后追加极端价格行，next_open / next_close 标签逐行不变
        extra_day = (date.fromisoformat(days[-1]) + timedelta(days=3)).isoformat()
        extended = pl.concat(
            [
                df,
                pl.DataFrame(
                    [
                        {
                            "symbol": "600001.SH",
                            "trade_date": extra_day,
                            "open": 999999.0,
                            "close": 999999.0,
                            "adj_factor": 1.0,
                            "adj_close": 999999.0,
                            "suspended": False,
                            "f": 1.0,
                        }
                    ]
                ),
            ]
        )
        for mode in ("next_open", "next_close", "close"):
            base_out = compute_split_forward_returns(df, win, 2, entry_mode=mode)
            ext_out = compute_split_forward_returns(extended, win, 2, entry_mode=mode)
            self.assertEqual(base_out["_fwd_ret_pct"].to_list(), ext_out["_fwd_ret_pct"].to_list())

        with self.assertRaises(ResearchError):
            compute_split_forward_returns(df, win, 2, entry_mode="invalid_mode")

    def test_evaluate_factor_panel_defaults_to_next_open_and_wires_nw_lag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, panel, _, days = _build_panel_with_aux(Path(tmp), n_symbols=16, n_days=100, seed=17)
            sp = build_temporal_split(days, forward_horizon=5, embargo_days=5, min_split_days=15)
            base_df = compute_price_volume_panel(panel.bars_df)

            res = evaluate_factor_panel(
                panel,
                base_df,
                "ret_20d",
                sp,
                baseline_panel_df=base_df,
                baseline_factor_cols=("ret_5d",),
                run_oos_backtest=False,
            )
            self.assertEqual(res.forward_entry_mode, "next_open")
            self.assertEqual(res.train_metrics.newey_west_lag, 4)
            self.assertEqual(res.valid_metrics.newey_west_lag, 4)
            self.assertEqual(res.test_metrics.newey_west_lag, 4)
            self.assertIsNotNone(res.test_metrics.rank_ic_t_stat_iid)

            restored = FactorEvaluationResult.from_dict(res.to_dict())
            self.assertEqual(restored.forward_entry_mode, "next_open")
            self.assertEqual(restored.test_metrics.newey_west_lag, 4)

            legacy_payload = res.to_dict()
            legacy_payload.pop("forward_entry_mode", None)
            self.assertEqual(FactorEvaluationResult.from_dict(legacy_payload).forward_entry_mode, "close")

    def test_mine_factors_propagates_entry_mode_nw_lag_and_pit_st_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, panel, _, days = _build_panel_with_aux(Path(tmp), n_symbols=16, n_days=100, seed=23)
            sp = build_temporal_split(days, forward_horizon=5, embargo_days=5, min_split_days=15)
            mine_res = mine_factors(
                settings,
                panel=panel,
                split=sp,
                max_trials=2,
                portfolio_top_k=4,
                backend="python",
                save=False,
                export_drafts=False,
            )
            self.assertEqual(mine_res.total_trials, 2)
            self.assertTrue(any(PIT_ST_SKIPPED_WARNING in w for w in mine_res.coverage_warnings))
            for exp in mine_res.experiments:
                self.assertEqual(exp.forward_entry_mode, "next_open")
                self.assertIsNotNone(exp.test_metrics)
                self.assertEqual(exp.test_metrics.newey_west_lag, 4)

            with self.assertRaises(ResearchError):
                mine_factors(
                    settings,
                    panel=panel,
                    split=sp,
                    forward_entry_mode="bad_mode",
                    max_trials=1,
                    save=False,
                )


class TestQlibInspiredDiagnostics(unittest.TestCase):
    """核验 IC 衰减剖面、可解释等权多因子合成与固定风控随机选股对照基线。"""

    def test_compute_ic_decay_profile_and_half_life(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, panel, _, days = _build_panel_with_aux(Path(tmp), n_symbols=20, n_days=80, seed=21)
            win = SplitWindow("test", days[0], days[-1], tuple(days))

            # 构造强 1 日前向信号（对齐 next_open T+1->T+2），其随持有期 1 -> 5 -> 10 -> 20 自然衰减
            lab_1d = compute_split_forward_returns(
                panel.bars_df, win, 1, entry_mode="next_open"
            ).select(["symbol", "trade_date", pl.col("_fwd_ret_pct").alias("_ret1")])
            f_df = panel.bars_df.join(lab_1d, on=["symbol", "trade_date"], how="left").with_columns(
                pl.col("_ret1").alias("short_alpha")
            )

            decay = compute_ic_decay(
                f_df,
                "short_alpha",
                win,
                horizons=(1, 5, 10, 20),
                entry_mode="next_open",
                min_cross_section=10,
            )
            self.assertEqual(decay.entry_mode, "next_open")
            self.assertEqual(decay.horizons, (1, 5, 10, 20))
            self.assertEqual(len(decay.points), 4)
            self.assertEqual(decay.direction, 1)
            self.assertEqual(decay.peak_horizon, 1)
            self.assertIsNotNone(decay.half_life_horizon)
            self.assertGreater(decay.half_life_horizon, 1)

            by_h = {p.horizon: p for p in decay.points}
            self.assertEqual(by_h[1].newey_west_lag, 0)
            self.assertEqual(by_h[5].newey_west_lag, 4)
            self.assertEqual(by_h[10].newey_west_lag, 9)
            self.assertEqual(by_h[20].newey_west_lag, 19)
            self.assertAlmostEqual(by_h[1].rank_ic_mean, 1.0, places=5)
            self.assertGreater(by_h[1].rank_ic_mean, by_h[5].rank_ic_mean)
            self.assertGreater(by_h[5].rank_ic_mean, by_h[20].rank_ic_mean)

            # JSON 序列化往返
            restored = IcDecayResult.from_dict(json.loads(json.dumps(decay.to_dict())))
            self.assertEqual(restored, decay)

            # 窗口长度不足某些持有期时，对应持有期优雅返回 evaluated_days=0 不报错
            short_win = SplitWindow("short", days[0], days[9], tuple(days[:10]))
            short_decay = compute_ic_decay(f_df, "short_alpha", short_win, horizons=(1, 20))
            self.assertGreater(short_decay.points[0].evaluated_days, 0)
            self.assertEqual(short_decay.points[1].evaluated_days, 0)
            self.assertIsNone(short_decay.points[1].rank_ic_mean)

    def test_evaluate_composite_factors_equal_weight_no_leakage_and_preprocessing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_symbols = 24
            n_days = 100
            days_d = _make_weekdays(date(2024, 1, 2), n_days)
            day_strs = [d.isoformat() for d in days_d]
            symbols = [f"60{1000 + i:04d}.SH" for i in range(n_symbols)]

            # 3 个申万一级行业（均满足 SW2021 门禁）
            ind_codes = [("801910.SI", "行业A"), ("801920.SI", "行业B"), ("801930.SI", "行业C")]
            sw_rows = [
                {
                    "symbol": sym,
                    "industry_code": ind_codes[i % 3][0],
                    "industry_name": ind_codes[i % 3][1],
                    "in_date": "2022-01-01",
                    "out_date": None,
                }
                for i, sym in enumerate(symbols)
            ]
            st_rows = [
                {
                    "symbol": symbols[0],
                    "name": "样例股0",
                    "start_date": "2020-01-01",
                    "end_date": None,
                    "is_st": False,
                    "is_delisting_period": False,
                    "is_risk_warning": False,
                }
            ]

            _, panel, symbols, days = _build_panel_with_aux(
                root,
                n_symbols=n_symbols,
                n_days=n_days,
                seed=31,
                aux_stock_st_rows=st_rows,
                aux_sw_rows=sw_rows,
                include_daily_metrics=True,
            )
            sp = build_temporal_split(days, forward_horizon=3, embargo_days=3, min_split_days=18)

            # 构造两个互补低相关因子：
            # f_pos 与前向收益正相关（加独立噪声 A），f_neg 与前向收益负相关（加独立噪声 B）
            # 两者等权合成后噪声抵消，OOS RankIC 与 ICIR 均高于任一单因子！
            tr_lab = compute_split_forward_returns(panel.bars_df, sp.train, 3, entry_mode="next_open").select(["symbol", "trade_date", "_fwd_ret_pct"])
            va_lab = compute_split_forward_returns(panel.bars_df, sp.valid, 3, entry_mode="next_open").select(["symbol", "trade_date", "_fwd_ret_pct"])
            te_lab = compute_split_forward_returns(panel.bars_df, sp.test, 3, entry_mode="next_open").select(["symbol", "trade_date", "_fwd_ret_pct"])
            all_lab = pl.concat([tr_lab, va_lab, te_lab])

            rng = random.Random(777)
            n_rows = panel.bars_df.height
            noise_a = [rng.gauss(0.0, 2.5) for _ in range(n_rows)]
            noise_b = [rng.gauss(0.0, 2.5) for _ in range(n_rows)]

            fac_df = (
                panel.bars_df.join(all_lab, on=["symbol", "trade_date"], how="left")
                .with_columns(
                    pl.Series("_na", noise_a),
                    pl.Series("_nb", noise_b),
                )
                .with_columns(
                    (pl.col("_fwd_ret_pct") * 1.0 + pl.col("_na")).alias("f_pos"),
                    (-pl.col("_fwd_ret_pct") * 1.0 + pl.col("_nb")).alias("f_neg"),
                )
                .drop(["_fwd_ret_pct", "_na", "_nb"])
            )

            res_rank = evaluate_composite_factors(
                panel,
                fac_df,
                ["f_pos", "f_neg"],
                sp,
                combine_method="rank_equal",
                forward_entry_mode="next_open",
                run_oos_backtest=True,
                portfolio_top_k=5,
                backend="python",
            )
            # 1. 方向严格由 Train 确定（f_pos=+1, f_neg=-1）
            self.assertEqual(res_rank.directions, {"f_pos": 1, "f_neg": -1})
            # 2. 合成因子 OOS RankIC 高于最优单因子
            self.assertIsNotNone(res_rank.incremental_oos_rank_ic)
            self.assertGreater(res_rank.incremental_oos_rank_ic, 0.0)
            self.assertIsNotNone(res_rank.composite_oos_backtest)
            self.assertEqual(set(res_rank.single_factor_oos_backtests.keys()), {"f_pos", "f_neg"})
            self.assertIsNotNone(res_rank.incremental_oos_return_pct)
            # 3. 样本内相关性矩阵对称且对角线为 1.0
            self.assertEqual(res_rank.pairwise_in_sample_corr["f_pos"]["f_pos"], 1.0)
            self.assertEqual(res_rank.pairwise_in_sample_corr["f_neg"]["f_neg"], 1.0)
            self.assertEqual(
                res_rank.pairwise_in_sample_corr["f_pos"]["f_neg"],
                res_rank.pairwise_in_sample_corr["f_neg"]["f_pos"],
            )
            self.assertLess(res_rank.pairwise_in_sample_corr["f_pos"]["f_neg"], 0.0)

            # 4. 严格防泄漏核验：篡改 Test 切分中的 f_neg 符号后，directions 与 pairwise_in_sample_corr 必须纹丝不动
            mutated_test = fac_df.with_columns(
                pl.when(pl.col("trade_date") >= sp.test.start_date)
                .then(-pl.col("f_neg"))
                .otherwise(pl.col("f_neg"))
                .alias("f_neg")
            )
            res_mut = evaluate_composite_factors(
                panel,
                mutated_test,
                ["f_pos", "f_neg"],
                sp,
                combine_method="rank_equal",
                forward_entry_mode="next_open",
                run_oos_backtest=False,
            )
            self.assertEqual(res_mut.directions, res_rank.directions)
            self.assertEqual(res_mut.pairwise_in_sample_corr, res_rank.pairwise_in_sample_corr)

            # 5. zscore_equal + 3×MAD 去极值 + 申万行业/市值中性化 + 顺序正交化全链路
            res_preproc = evaluate_composite_factors(
                panel,
                fac_df,
                ["f_pos", "f_neg"],
                sp,
                combine_method="zscore_equal",
                winsorize_mad_n=3.0,
                neutralize_industry=True,
                neutralize_size=True,
                orthogonalize=True,
                forward_entry_mode="next_open",
                run_oos_backtest=False,
            )
            self.assertEqual(res_preproc.combine_method, "zscore_equal")
            self.assertGreater(res_preproc.composite_test_metrics.evaluated_days, 0)
            self.assertIn("f_pos", res_preproc.orthogonalize_summary)
            self.assertIn("f_neg", res_preproc.orthogonalize_summary)
            self.assertAlmostEqual(
                res_preproc.orthogonalize_summary["f_pos"]["mean_variance_retained"], 1.0, places=5
            )
            self.assertLess(
                res_preproc.orthogonalize_summary["f_neg"]["mean_variance_retained"], 1.0
            )

            # 6. JSON 序列化往返
            restored = CompositeFactorResult.from_dict(json.loads(json.dumps(res_rank.to_dict())))
            self.assertEqual(restored.directions, res_rank.directions)
            self.assertEqual(restored.incremental_oos_rank_ic, res_rank.incremental_oos_rank_ic)
            self.assertEqual(restored.pairwise_in_sample_corr, res_rank.pairwise_in_sample_corr)

            # 7. 缺数严禁静默填零：将部分标的的 f_neg 设为 NaN，合成因子覆盖率必须同步下降
            nan_fac_df = fac_df.with_columns(
                pl.when(pl.col("symbol").is_in(symbols[:6]))
                .then(pl.lit(float("nan")))
                .otherwise(pl.col("f_neg"))
                .alias("f_neg")
            )
            res_nan = evaluate_composite_factors(
                panel,
                nan_fac_df,
                ["f_pos", "f_neg"],
                sp,
                combine_method="rank_equal",
                forward_entry_mode="next_open",
                run_oos_backtest=False,
            )
            self.assertLess(
                res_nan.composite_test_metrics.valid_factor_rows,
                res_rank.composite_test_metrics.valid_factor_rows,
            )
            self.assertGreater(res_nan.composite_test_metrics.missing_factor_rows, 0)

            # 8. 严格共线因子顺序正交化：第二列 collinear_days_ratio == 1.0 且不崩溃
            collinear_df = fac_df.with_columns((pl.col("f_pos") * 2.0 + 3.0).alias("f_dup"))
            res_col = evaluate_composite_factors(
                panel,
                collinear_df,
                ["f_pos", "f_dup"],
                sp,
                combine_method="zscore_equal",
                orthogonalize=True,
                forward_entry_mode="next_open",
                run_oos_backtest=False,
            )
            self.assertAlmostEqual(
                res_col.orthogonalize_summary["f_dup"]["collinear_days_ratio"], 1.0, places=5
            )
            self.assertGreater(res_col.composite_test_metrics.evaluated_days, 0)

    def test_run_random_selection_baseline_determinism_pit_st_pool_fn_and_pvalues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_days = 55
            days_d = _make_weekdays(date(2024, 2, 1), n_days)
            day_strs = [d.isoformat() for d in days_d]
            sym_st = "601000.SH"
            st_rows = [
                {
                    "symbol": sym_st,
                    "name": "*ST样本",
                    "start_date": day_strs[0],
                    "end_date": day_strs[-1],
                    "is_st": True,
                    "is_delisting_period": False,
                    "is_risk_warning": True,
                }
            ]

            _, panel_pit, symbols, days = _build_panel_with_aux(
                root / "pit",
                n_symbols=14,
                n_days=n_days,
                start=date(2024, 2, 1),
                seed=51,
                stock_names={sym_st: "*ST样本"},
                aux_stock_st_rows=st_rows,
            )
            win = SplitWindow("oos", days[0], days[-1], tuple(days))

            # 1. 相同 seed 结果完全复现，不同 seed 分布不同
            base_a = run_random_selection_baseline(
                panel_pit,
                window=win,
                target_metrics={
                    "total_return_pct": 999.0,
                    "annualized_return_pct": 999.0,
                    "sharpe_ratio": 99.0,
                    "max_drawdown_pct": 0.0,
                },
                top_k=3,
                rebalance_every_n_days=5,
                n_trials=15,
                seed=42,
                backend="python",
            )
            base_b = run_random_selection_baseline(
                panel_pit,
                window=win,
                target_metrics={
                    "total_return_pct": 999.0,
                    "annualized_return_pct": 999.0,
                    "sharpe_ratio": 99.0,
                    "max_drawdown_pct": 0.0,
                },
                top_k=3,
                rebalance_every_n_days=5,
                n_trials=15,
                seed=42,
                backend="python",
            )
            base_diff_seed = run_random_selection_baseline(
                panel_pit,
                window=win,
                top_k=3,
                rebalance_every_n_days=5,
                n_trials=15,
                seed=123,
                backend="python",
            )
            self.assertEqual(base_a.trial_total_returns_pct, base_b.trial_total_returns_pct)
            self.assertNotEqual(base_a.trial_total_returns_pct, base_diff_seed.trial_total_returns_pct)
            # 有 PIT stock_st 且 sym_st 全程 ST：有效池为 13 只，不报 PIT 缺失告警
            self.assertAlmostEqual(base_a.avg_eligible_pool_size, 13.0, places=4)
            self.assertFalse(any(PIT_ST_SKIPPED_WARNING in w for w in base_a.coverage_warnings))

            # 2. 极端优异目标策略：经验 p 值 = 1 / (15 + 1) = 0.0625，经验分位 = 100.0
            m_ret = base_a.metrics["total_return_pct"]
            self.assertEqual(m_ret.valid_trials, 15)
            self.assertLessEqual(m_ret.p5, m_ret.p25)
            self.assertLessEqual(m_ret.p25, m_ret.median)
            self.assertLessEqual(m_ret.median, m_ret.p75)
            self.assertLessEqual(m_ret.p75, m_ret.p95)
            self.assertAlmostEqual(m_ret.empirical_p_value, 1.0 / 16.0, places=6)
            self.assertAlmostEqual(m_ret.target_percentile_rank, 100.0, places=4)

            # 最大回撤越小越优（higher_is_better=False）
            m_dd = base_a.metrics["max_drawdown_pct"]
            self.assertFalse(m_dd.higher_is_better)
            if min(base_a.trial_max_drawdowns_pct) > 0.0:
                self.assertAlmostEqual(m_dd.empirical_p_value, 1.0 / 16.0, places=6)
                self.assertAlmostEqual(m_dd.target_percentile_rank, 100.0, places=4)

            # 3. 极端落后目标策略：经验 p 值 = 1.0，经验分位 = 0.0
            base_loser = run_random_selection_baseline(
                panel_pit,
                window=win,
                target_metrics={"total_return_pct": -99.0},
                top_k=3,
                rebalance_every_n_days=5,
                n_trials=10,
                seed=42,
                backend="python",
            )
            self.assertAlmostEqual(base_loser.metrics["total_return_pct"].empirical_p_value, 1.0, places=6)
            self.assertAlmostEqual(base_loser.metrics["total_return_pct"].target_percentile_rank, 0.0, places=4)

            # 4. 择时/候选池回调（eligible_pool_fn）空仓日生效，且即使回调强行塞入 ST 股也被拦截
            def _timing_pool(sig_day: str, eligible: list[str]) -> list[str]:
                if sig_day >= days[25]:
                    return []  # 模拟大盘择时空仓期
                return list(eligible) + [sym_st]  # 尝试越权塞入 ST 股

            base_timed = run_random_selection_baseline(
                panel_pit,
                window=win,
                top_k=3,
                rebalance_every_n_days=5,
                n_trials=6,
                seed=42,
                rules=RebalanceRules(max_positions=3, sell_not_in_target=True),
                eligible_pool_fn=_timing_pool,
                backend="python",
            )
            self.assertGreater(base_timed.empty_rebalance_days, 0)
            self.assertLess(base_timed.avg_eligible_pool_size, 13.0)

            # 5. 无 PIT stock_st 时必透传告警，绝不用静态 stock_metadata 倒滤
            _, panel_no_st, _, _ = _build_panel_with_aux(
                root / "no_pit",
                n_symbols=14,
                n_days=n_days,
                start=date(2024, 2, 1),
                seed=51,
                stock_names={sym_st: "*ST样本"},
                aux_stock_st_rows=None,
            )
            base_no_st = run_random_selection_baseline(
                panel_no_st,
                window=win,
                top_k=3,
                rebalance_every_n_days=5,
                n_trials=5,
                seed=42,
                backend="python",
            )
            self.assertTrue(any(PIT_ST_SKIPPED_WARNING in w for w in base_no_st.coverage_warnings))
            self.assertAlmostEqual(base_no_st.avg_eligible_pool_size, 14.0, places=4)

            # 6. eligible_pool_df + OosBacktestSummary 作为 target_metrics
            pool_rows = [
                {"trade_date": d, "symbol": sym, "eligible": True}
                for d in days
                for sym in symbols[1:7]
            ]
            pool_df = pl.DataFrame(pool_rows)
            f_df = panel_pit.bars_df.with_columns(pl.col("close").alias("px_f"))
            target_bt = run_oos_factor_backtest(
                panel_pit, f_df, "px_f", win, direction=1, top_k=3, rebalance_every_n_days=5, backend="python"
            )
            base_pool_df = run_random_selection_baseline(
                panel_pit,
                window=win,
                target_metrics=target_bt,
                top_k=3,
                rebalance_every_n_days=5,
                n_trials=6,
                seed=42,
                eligible_pool_df=pool_df,
                backend="python",
            )
            self.assertAlmostEqual(base_pool_df.avg_eligible_pool_size, 6.0, places=4)
            self.assertAlmostEqual(
                base_pool_df.metrics["total_return_pct"].target_value,
                target_bt.total_return_pct,
                places=4,
            )

            # 7. JSON 序列化往返
            restored = RandomBaselineResult.from_dict(json.loads(json.dumps(base_a.to_dict())))
            self.assertEqual(restored, base_a)


if __name__ == "__main__":
    unittest.main()
