"""平级 research/ 自动因子挖掘、严格 OOS 防过拟合验证与多策略/AI 同场赛马离线单元测试。"""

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

from backtest import (
    SURVIVORSHIP_BIAS_WARNING,
    HistoryPanel,
    compute_price_volume_panel,
    load_history_panel,
)
from core.config import SOURCE_ROOT, Settings
from core.market import SHANGHAI, now_shanghai
from core.models import CandidateItem, DataResult, FactorValue, PlanResult
from factors.engine import compute_factors
from factors.registry import FactorRegistry, validate_meta
from ledger import (
    OBSERVATION_DISCLAIMER,
    FeeConfig,
    MarketQuote,
    ObservationRecord,
    OrderRequest,
    archive_plan,
    init_account,
    mark_to_market,
    save_observations,
    submit_order,
)
from report.sanitize import build_sanitize_context, find_leaks
from research import (
    BacktestCompetitor,
    FactorEvaluationResult,
    FactorHypothesis,
    GateConfig,
    ResearchError,
    ResearchIsolationError,
    SplitWindow,
    TemporalSplit,
    assert_isolated_research_path,
    bonferroni_adjust,
    build_temporal_split,
    candidates_dir,
    compare_backtests,
    compare_forward_accounts,
    compute_hypothesis_column,
    compute_split_forward_returns,
    compute_split_metrics,
    default_factor_hypotheses,
    evaluate_factor_panel,
    experiments_db_path,
    experiments_dir,
    export_candidate_factor_draft,
    holm_bonferroni_adjust,
    list_arena_reports,
    list_experiments,
    list_mining_runs,
    load_experiment,
    mine_factors,
    render_candidate_factor_code,
    research_root,
    save_experiment,
    spearman_rank_corr,
    student_t_critical,
    student_t_two_sided_p,
    validate_factor_draft_source,
    validate_temporal_split,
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


def _make_settings(root: Path, *, secrets: dict[str, str] | None = None) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    if secrets:
        lines = [f"{k}={v}" for k, v in secrets.items()]
        (root / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Settings(root=root, config={}, _credentials=dict(secrets or {}))


def _snapshot_tree(root: Path) -> set[tuple[str, int]]:
    if not root.exists():
        return set()
    items: set[tuple[str, int]] = set()
    for p in root.rglob("*"):
        if p.is_file():
            st = p.stat()
            items.add((str(p.relative_to(root)), st.st_size))
    return items


def _build_synthetic_history(
    root: Path,
    *,
    n_symbols: int = 20,
    n_days: int = 120,
    start: date = date(2024, 1, 2),
    seed: int = 42,
) -> tuple[Settings, HistoryPanel, list[str], list[str]]:
    """生成带有确定性横截面波动、价格趋势与多标的的合成 HistoryPanel。"""
    rng = random.Random(seed)
    settings = _make_settings(root)
    days = _make_weekdays(start, n_days)
    day_strs = [d.isoformat() for d in days]
    symbols = [f"60{1000 + i:04d}.SH" for i in range(n_symbols)]

    daily_rows: list[dict] = []
    for s_idx, sym in enumerate(symbols):
        px = 10.0 + (s_idx % 7) * 2.5
        # 给不同标的赋予略微不同的长期漂移与日内微观结构波动
        drift = (s_idx - n_symbols / 2.0) * 0.00025
        for d_idx, d in enumerate(days):
            shock = rng.gauss(drift, 0.018)
            open_px = round(max(2.0, px * (1.0 + rng.gauss(0.0, 0.004))), 2)
            close_px = round(max(2.0, px * (1.0 + shock)), 2)
            hi_px = round(max(open_px, close_px) * (1.0 + abs(rng.gauss(0.006, 0.004))), 2)
            lo_px = round(min(open_px, close_px) * (1.0 - abs(rng.gauss(0.006, 0.004))), 2)
            lo_px = max(0.5, lo_px)
            vol = float(int(800_000 + (s_idx + 1) * 50_000 + rng.randint(0, 400_000)))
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
            px = close_px

    hist_dir = root / "data" / "history"
    daily_dir = hist_dir / "daily_k"
    daily_dir.mkdir(parents=True, exist_ok=True)
    by_year: dict[int, list[dict]] = {}
    for row in daily_rows:
        yr = datetime.fromtimestamp(int(row["date_ms"]) / 1000.0, tz=SHANGHAI).year
        by_year.setdefault(yr, []).append(row)
    for yr, rows in by_year.items():
        pl.DataFrame(rows).sort(["thscode", "date_ms"]).write_parquet(daily_dir / f"year={yr}.parquet")

    adj_schema = {
        "thscode": pl.String,
        "ex_date_ms": pl.Int64,
        "dividend_per_share": pl.Float64,
        "per_share_bonus": pl.Float64,
        "allotment_ratio": pl.Float64,
        "allotment_price": pl.Float64,
    }
    pl.DataFrame([], schema=adj_schema).write_parquet(hist_dir / "adjustment_events.parquet")

    lg_dir = root / "data" / "last_good"
    lg_dir.mkdir(parents=True, exist_ok=True)
    (lg_dir / "market_snapshot.json").write_text(
        json.dumps(
            {"records": [{"symbol": sym, "name": f"样例股{i}"} for i, sym in enumerate(symbols)]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    panel = load_history_panel(
        settings,
        start_date=day_strs[0],
        end_date=day_strs[-1],
        warmup_calendar_days=0,
    )
    return settings, panel, symbols, day_strs


def _make_custom_factor_code(factor_id: str) -> str:
    return f'''from __future__ import annotations

from core.models import FactorValue
from factors.engine import FactorContext
from factors.public._common import as_of_close_time, daily_bars_source, require_daily_window

META = {{
    "id": {factor_id!r},
    "name": "合成检验候选因子",
    "version": "0.1.0",
    "visibility": "private",
    "required_datasets": ("daily_bars",),
    "required_fields": ("open", "close", "adj_factor"),
    "warmup_days": 5,
    "depends_on": (),
    "unit": "ratio",
    "description": "用于验证候选草稿契约校验的隔离合成因子",
}}


def compute(ctx: FactorContext, universe: list[str]) -> dict[str, FactorValue]:
    source = daily_bars_source(ctx)
    as_of = as_of_close_time(ctx.as_of_date)
    out: dict[str, FactorValue] = {{}}
    for sym in universe:
        window, err = require_daily_window(ctx, sym, 5, META["unit"])
        if err is not None:
            out[sym] = err
            continue
        assert window is not None
        o = window[-1].get("open")
        c = window[-1].get("close")
        if o is None or c is None or float(o) <= 0 or float(c) <= 0:
            out[sym] = FactorValue(value=None, unit=META["unit"], as_of=as_of, source=source, missing_reason="缺少有效开收盘价")
            continue
        out[sym] = FactorValue(value=round(float(c) / float(o) - 1.0, 6), unit=META["unit"], as_of=as_of, source=source)
    return out
'''


class TestResearchImportIsolation(unittest.TestCase):
    """核验 import research 零 polars 加载隔离。"""

    def test_import_research_does_not_load_polars(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, research; assert 'polars' not in sys.modules, 'polars leaked into sys.modules'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestTemporalSplitsAndAntiLeakage(unittest.TestCase):
    """核验严格时序三段切分、embargo_days 边界拦截与零跨界标签泄漏。"""

    def test_ratio_split_and_embargo_enforcement(self) -> None:
        days = [d.isoformat() for d in _make_weekdays(date(2024, 1, 2), 100)]
        sp = build_temporal_split(days, forward_horizon=5, embargo_days=7, min_split_days=10)

        self.assertEqual(sp.forward_horizon, 5)
        self.assertEqual(sp.embargo_days, 7)
        self.assertEqual(len(sp.train_valid_embargo), 7)
        self.assertEqual(len(sp.valid_test_embargo), 7)
        self.assertEqual(sp.train.count + sp.valid.count + sp.test.count + 14, 100)
        self.assertLess(sp.train.end_date, sp.train_valid_embargo[0])
        self.assertLess(sp.train_valid_embargo[-1], sp.valid.start_date)
        self.assertLess(sp.valid.end_date, sp.valid_test_embargo[0])
        self.assertLess(sp.valid_test_embargo[-1], sp.test.start_date)

        # 序列化往返一致性
        restored = TemporalSplit.from_dict(sp.to_dict())
        self.assertEqual(restored, sp)
        validate_temporal_split(restored, days)

    def test_explicit_split_rejects_overlap_inversion_and_small_embargo(self) -> None:
        days = [d.isoformat() for d in _make_weekdays(date(2024, 1, 2), 90)]

        # embargo_days < forward_horizon 立即报错
        with self.assertRaises(ResearchError):
            build_temporal_split(days, forward_horizon=5, embargo_days=4)

        # 日期重叠立即报错
        with self.assertRaises(ResearchError):
            build_temporal_split(
                days,
                forward_horizon=5,
                train_end=days[35],
                valid_start=days[34],
                valid_end=days[60],
                test_start=days[70],
            )

        # 间隔交易日不足 embargo_days 立即报错
        with self.assertRaises(ResearchError):
            build_temporal_split(
                days,
                forward_horizon=5,
                embargo_days=5,
                train_end=days[30],
                valid_start=days[33],  # 仅隔 2 天 < 5
                valid_end=days[60],
                test_start=days[70],
            )

        # 样本不足立即报错
        with self.assertRaises(ResearchError):
            build_temporal_split(days[:20], forward_horizon=5, embargo_days=5, min_split_days=10)

        # 合法显式日期通过
        sp = build_temporal_split(
            days,
            forward_horizon=5,
            embargo_days=5,
            train_end=days[34],
            valid_start=days[40],
            valid_end=days[60],
            test_start=days[66],
            min_split_days=10,
        )
        self.assertEqual(len(sp.train_valid_embargo), 5)
        self.assertEqual(len(sp.valid_test_embargo), 5)

        # 伪造越界 TemporalSplit 被 validate_temporal_split 拦截
        forged = TemporalSplit(
            train=sp.train,
            valid=SplitWindow("valid", days[35], days[55], tuple(days[35:56])),
            test=sp.test,
            forward_horizon=5,
            embargo_days=5,
            train_valid_embargo=(),
            valid_test_embargo=sp.valid_test_embargo,
            total_trading_days=len(days),
        )
        with self.assertRaises(ResearchError):
            validate_temporal_split(forged, days)

    def test_forward_returns_never_leak_across_split_or_embargo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, panel, _, days = _build_synthetic_history(Path(tmp), n_symbols=12, n_days=80, seed=7)
            sp = build_temporal_split(days, forward_horizon=5, embargo_days=5, min_split_days=10)

            base_train = compute_split_forward_returns(panel.bars_df, sp.train, sp.forward_horizon)

            # 篡改 train 结束之后（隔离带 + Valid + Test）全部后复权价格为 999999
            mutated_bars = panel.bars_df.with_columns(
                pl.when(pl.col("trade_date") > sp.train.end_date)
                .then(pl.lit(999999.0))
                .otherwise(pl.col("adj_close"))
                .alias("adj_close")
            )
            mutated_train = compute_split_forward_returns(mutated_bars, sp.train, sp.forward_horizon)

            # Train 内部标签必须逐行完全一致，且末尾 forward_horizon 天严格为 null
            self.assertEqual(base_train["_fwd_ret_pct"].to_list(), mutated_train["_fwd_ret_pct"].to_list())
            tail_days = set(sp.train.trading_days[-sp.forward_horizon :])
            tail_non_null = base_train.filter(
                pl.col("trade_date").is_in(list(tail_days)) & pl.col("_fwd_ret_pct").is_not_null()
            ).height
            self.assertEqual(tail_non_null, 0)


class TestEvaluatorMetricsMissingAndGates(unittest.TestCase):
    """核验缺数不填零、手算统计精度、符号反转、高相关与多重检验防过拟合拦截。"""

    def test_student_t_and_multiple_testing_textbook_values(self) -> None:
        # 教科书参考值：df=10 alpha=0.05 -> 2.2281；df=100 alpha=0.05 -> 1.9840
        self.assertAlmostEqual(student_t_critical(0.05, 10), 2.228139, places=4)
        self.assertAlmostEqual(student_t_critical(0.05, 100), 1.983972, places=4)
        self.assertAlmostEqual(student_t_two_sided_p(2.228139, 10), 0.05, places=4)
        self.assertAlmostEqual(bonferroni_adjust(0.01, 5), 0.05, places=6)
        self.assertAlmostEqual(bonferroni_adjust(0.2, 10), 1.0, places=6)

        # Holm-Bonferroni（4 次试验含 1 次 None 失败尝试）
        holm = holm_bonferroni_adjust([0.005, 0.02, None, 0.04])
        # M=4: rank0=0.005*4=0.02, rank1=0.02*3=0.06, rank2=0.04*2=0.08
        self.assertAlmostEqual(holm[0], 0.02, places=6)
        self.assertAlmostEqual(holm[1], 0.06, places=6)
        self.assertIsNone(holm[2])
        self.assertAlmostEqual(holm[3], 0.08, places=6)

        self.assertAlmostEqual(spearman_rank_corr([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0, places=8)
        self.assertAlmostEqual(spearman_rank_corr([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]), -1.0, places=8)

    def test_hand_calculated_rank_ic_icir_monotonicity_and_no_zero_fill(self) -> None:
        # 构造 10 只股票 × 6 天（前向 H=1，共 5 个有效截面）精确手算校验
        days = [d.isoformat() for d in _make_weekdays(date(2025, 1, 2), 6)]
        win = SplitWindow("test", days[0], days[-1], tuple(days))
        rows: list[dict] = []
        # 每天股票 i 的次日收益精确等于 (i + 1)%，且因子值精确等于 i（严格单调正相关 -> RankIC = 1.0）
        for s_idx in range(10):
            sym = f"60{2000 + s_idx:04d}.SH"
            price = 10.0
            for d_idx, day in enumerate(days):
                # 第 0 天给股票 0, 1 分别塞入 NaN 与 Inf，测试绝不填零
                if d_idx == 0 and s_idx == 0:
                    f_val = float("nan")
                elif d_idx == 0 and s_idx == 1:
                    f_val = float("inf")
                elif d_idx == 1 and s_idx == 2:
                    f_val = None
                else:
                    f_val = float(s_idx + 1)
                rows.append(
                    {
                        "symbol": sym,
                        "trade_date": day,
                        "open": price,
                        "high": price,
                        "low": price,
                        "close": price,
                        "adj_factor": 1.0,
                        "adj_close": price,
                        "suspended": False,
                        "cand_f": f_val,
                    }
                )
                # 明日收益严格递增，且不同天给一个微小噪声让日间 IC 仍为 1.0
                price = price * (1.0 + (s_idx + 1) * 0.01)

        df = pl.DataFrame(rows)
        labeled = compute_split_forward_returns(df, win, forward_horizon=1)
        metrics, eff_dir = compute_split_metrics(labeled, win, "cand_f", min_cross_section=8)

        # 总活跃行 60，缺失 3 行（1 NaN + 1 Inf + 1 None）-> 覆盖率 57/60 = 0.95
        self.assertEqual(metrics.active_rows, 60)
        self.assertEqual(metrics.valid_factor_rows, 57)
        self.assertEqual(metrics.missing_factor_rows, 3)
        self.assertAlmostEqual(metrics.coverage_ratio, 57 / 60, places=6)
        self.assertEqual(metrics.evaluated_days, 5)
        self.assertEqual(eff_dir, 1)
        self.assertAlmostEqual(metrics.rank_ic_mean, 1.0, places=6)
        self.assertAlmostEqual(metrics.monotonicity, 1.0, places=6)
        self.assertGreater(metrics.long_short_spread_pct, 7.0)

        # 反证：如果 NaN/Inf/None 被错误填零（值=0，排到最小），对股票 2（次日涨 3%）填 0 会破坏第 1 天的 1.0 RankIC！
        zero_filled = labeled.with_columns(
            pl.when(pl.col("cand_f").is_not_null() & pl.col("cand_f").is_finite())
            .then(pl.col("cand_f"))
            .otherwise(0.0)
            .alias("cand_f_zero")
        )
        zf_metrics, _ = compute_split_metrics(zero_filled, win, "cand_f_zero", min_cross_section=8)
        self.assertLess(zf_metrics.rank_ic_mean, 0.999)

        # 高缺失率（保留 idx % 5 < 2，其中 2 行本身是 NaN/Inf -> 22/60 = 0.366667）触发覆盖率拦截
        sparse = labeled.with_columns(
            pl.when(pl.int_range(0, pl.len()) % 5 < 2).then(pl.col("cand_f")).otherwise(None).alias("sparse_f")
        )
        sp_metrics, _ = compute_split_metrics(sparse, win, "sparse_f", min_cross_section=5)
        self.assertEqual(sp_metrics.valid_factor_rows, 22)
        self.assertAlmostEqual(sp_metrics.coverage_ratio, 22 / 60, places=6)

    def test_hand_calculated_varying_ic_icir_tstat_and_negative_direction(self) -> None:
        # 10 只股票 × 7 天（H=1，6 个有效截面），每日给定非恒定秩排列以精确手算 mean/std/ICIR/t-stat
        days = [d.isoformat() for d in _make_weekdays(date(2025, 2, 3), 7)]
        win = SplitWindow("test", days[0], days[-1], tuple(days))
        # 每日构造不同强度的负向因子（因子越小未来收益越高），精确手算每日 Spearman IC
        day_factor_orders = [
            [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],  # exact -1.0
            [8, 9, 7, 6, 5, 4, 3, 2, 1, 0],  # 1 adjacent swap
            [9, 8, 6, 7, 5, 4, 2, 3, 1, 0],  # 2 swaps
            [7, 8, 9, 6, 5, 4, 3, 2, 1, 0],  # mild noise
            [9, 8, 7, 5, 6, 4, 3, 1, 2, 0],  # 2 swaps
            [8, 7, 9, 6, 5, 3, 4, 2, 0, 1],  # 3 swaps
        ]
        expected_daily_ics = [
            spearman_rank_corr(order, list(range(10))) for order in day_factor_orders
        ]
        exp_mean = sum(expected_daily_ics) / len(expected_daily_ics)
        exp_std = math.sqrt(
            sum((x - exp_mean) ** 2 for x in expected_daily_ics) / (len(expected_daily_ics) - 1)
        )
        exp_icir = exp_mean / exp_std
        exp_t = exp_mean / (exp_std / math.sqrt(len(expected_daily_ics)))

        rows: list[dict] = []
        for s_idx in range(10):
            sym = f"60{3000 + s_idx:04d}.SH"
            px = 10.0
            for d_idx, day in enumerate(days):
                f_val = float(day_factor_orders[d_idx][s_idx]) if d_idx < len(day_factor_orders) else 0.0
                rows.append(
                    {
                        "symbol": sym,
                        "trade_date": day,
                        "open": px,
                        "high": px,
                        "low": px,
                        "close": px,
                        "adj_factor": 1.0,
                        "adj_close": px,
                        "suspended": False,
                        "neg_factor": f_val,
                    }
                )
                px = px * (1.0 + (s_idx + 1) * 0.008)

        labeled = compute_split_forward_returns(pl.DataFrame(rows), win, forward_horizon=1)
        metrics, eff_dir = compute_split_metrics(labeled, win, "neg_factor", min_cross_section=10)
        self.assertEqual(eff_dir, -1)
        self.assertAlmostEqual(metrics.rank_ic_mean, exp_mean, places=5)
        self.assertAlmostEqual(metrics.rank_ic_std, exp_std, places=5)
        self.assertAlmostEqual(metrics.icir, exp_icir, places=5)
        self.assertAlmostEqual(metrics.rank_ic_t_stat, exp_t, places=5)
        self.assertAlmostEqual(metrics.rank_ic_win_rate, 1.0, places=6)
        self.assertAlmostEqual(metrics.rank_ic_positive_rate, 0.0, places=6)
        self.assertAlmostEqual(metrics.monotonicity, -1.0, places=6)
        self.assertAlmostEqual(metrics.directional_monotonicity, 1.0, places=6)
        self.assertGreater(metrics.directional_spread_pct, 0.0)

    def test_sign_reversal_high_corr_and_multiple_testing_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, panel, _, days = _build_synthetic_history(Path(tmp), n_symbols=20, n_days=120, seed=101)
            sp = build_temporal_split(days, forward_horizon=5, embargo_days=5, min_split_days=15)

            # 1. 构造 Train 正相关、Test(OOS) 负相关的“样本外反转过拟合”因子
            base_df = compute_price_volume_panel(panel.bars_df)
            # 按 symbol 排序后构造每个切分自己的真实 H=5 前向方向信号（仅用于单元测试模拟反转场景）
            tr_lab = compute_split_forward_returns(panel.bars_df, sp.train, 5).select(["symbol", "trade_date", "_fwd_ret_pct"])
            va_lab = compute_split_forward_returns(panel.bars_df, sp.valid, 5).select(["symbol", "trade_date", "_fwd_ret_pct"])
            te_lab = compute_split_forward_returns(panel.bars_df, sp.test, 5).select(["symbol", "trade_date", "_fwd_ret_pct"])
            all_lab = pl.concat([tr_lab, va_lab, te_lab])

            rng = random.Random(12)
            noise_col = [rng.gauss(0.0, 2.0) for _ in range(panel.bars_df.height)]
            joined = (
                panel.bars_df.with_columns(pl.Series("_noise", noise_col))
                .join(all_lab, on=["symbol", "trade_date"], how="left")
                .with_columns(
                    # 反转因子：Train 正向，Valid/Test 反向
                    pl.when(pl.col("trade_date") <= sp.train.end_date)
                    .then(pl.col("_fwd_ret_pct") * 0.8 + pl.col("_noise"))
                    .otherwise(-pl.col("_fwd_ret_pct") * 0.8 + pl.col("_noise"))
                    .alias("reversed_factor"),
                    # 重复堆料因子：严格等于 ret_20d * 2.5 + 1.0
                    # （稍后从 base_df join）
                )
            )

            rev_res = evaluate_factor_panel(
                panel,
                joined,
                "reversed_factor",
                sp,
                gate=GateConfig(min_coverage_ratio=0.5, min_oos_net_return_pct=-99.0),
                n_trials=1,
                baseline_panel_df=base_df,
                run_oos_backtest=False,
            )
            self.assertFalse(rev_res.passed)
            sign_checks = [c for c in rev_res.gate_checks if c.name == "train_oos_sign_match"]
            self.assertEqual(len(sign_checks), 1)
            self.assertFalse(sign_checks[0].passed)

            # 2. 高相关性重复堆料拦截
            dup_df = base_df.with_columns((pl.col("ret_20d") * 2.5 + 1.0).alias("dup_ret20"))
            dup_res = evaluate_factor_panel(
                panel,
                dup_df,
                "dup_ret20",
                sp,
                gate=GateConfig(min_coverage_ratio=0.5, max_abs_corr_with_existing=0.70),
                n_trials=1,
                baseline_panel_df=base_df,
                run_oos_backtest=False,
            )
            self.assertIsNotNone(dup_res.max_abs_corr_with_existing)
            self.assertGreater(dup_res.max_abs_corr_with_existing, 0.99)
            self.assertEqual(dup_res.most_correlated_factor, "ret_20d")
            corr_check = [c for c in dup_res.gate_checks if c.name == "max_existing_correlation"][0]
            self.assertFalse(corr_check.passed)

            # 3. 多重检验惩罚：精确构造 t=2.50（df=24），n_trials=1 必通过，n_trials=30 必被 Bonferroni 拒绝
            from research import SplitMetrics, apply_oos_gates

            p_250 = student_t_two_sided_p(2.50, 24)
            mk_m = lambda sname: SplitMetrics(
                split_name=sname,
                start_date=days[0],
                end_date=days[24],
                trading_days=25,
                evaluated_days=25,
                active_rows=500,
                valid_factor_rows=480,
                missing_factor_rows=20,
                paired_rows=450,
                coverage_ratio=0.96,
                rank_ic_mean=0.05,
                rank_ic_std=0.10,
                icir=0.50,
                rank_ic_win_rate=0.68,
                rank_ic_positive_rate=0.68,
                rank_ic_t_stat=2.50,
                rank_ic_p_value=p_250,
                quantile_returns={"Q1": -0.5, "Q2": 0.0, "Q3": 0.3, "Q4": 0.7, "Q5": 1.2},
                long_short_spread_pct=1.7,
                directional_spread_pct=1.7,
                monotonicity=1.0,
                directional_monotonicity=1.0,
                yearly_direction_consistency=1.0,
                subperiod_ics={"2024": 0.05},
            )
            gate_mt = GateConfig(
                min_coverage_ratio=0.60,
                min_oos_abs_rank_ic=0.015,
                min_oos_abs_icir=0.15,
                min_oos_t_stat_base=2.0,
                multiple_testing_alpha=0.05,
                multiple_testing_method="bonferroni",
                min_abs_monotonicity=0.60,
                min_yearly_consistency=0.50,
                max_abs_corr_with_existing=0.70,
            )
            checks_1, passed_1, _, adj_p_1, req_t_1, _ = apply_oos_gates(
                mk_m("train"),
                mk_m("valid"),
                mk_m("test"),
                max_abs_corr_with_existing=0.25,
                most_correlated_factor="ret_20d",
                oos_backtest=None,
                gate=gate_mt,
                n_trials=1,
            )
            checks_30, passed_30, rej_30, adj_p_30, req_t_30, _ = apply_oos_gates(
                mk_m("train"),
                mk_m("valid"),
                mk_m("test"),
                max_abs_corr_with_existing=0.25,
                most_correlated_factor="ret_20d",
                oos_backtest=None,
                gate=gate_mt,
                n_trials=30,
            )
            self.assertTrue(passed_1)
            self.assertFalse(passed_30)
            self.assertGreater(req_t_30, 3.0)
            self.assertGreater(req_t_30, req_t_1)
            self.assertLess(adj_p_1, 0.05)
            self.assertGreater(adj_p_30, 0.05)
            mt_30 = [c for c in checks_30 if c.name == "multiple_testing_t_stat"][0]
            self.assertFalse(mt_30.passed)
            self.assertTrue(any("多重检验" in r for r in rej_30))

            # 4. 覆盖率不足显式拦截（严禁填零）
            low_cov_df = base_df.with_columns(
                pl.when(pl.int_range(0, pl.len()) % 3 == 0)
                .then(pl.col("ret_5d"))
                .otherwise(float("nan"))
                .alias("nan_heavy_f")
            )
            cov_res = evaluate_factor_panel(
                panel,
                low_cov_df,
                "nan_heavy_f",
                sp,
                gate=GateConfig(min_coverage_ratio=0.60),
                n_trials=1,
                baseline_panel_df=base_df,
                run_oos_backtest=False,
            )
            self.assertFalse(cov_res.passed)
            self.assertTrue(any("覆盖率" in r for r in cov_res.rejection_reasons))


class TestMinerIsolationAndDraftValidation(unittest.TestCase):
    """核验自动因子挖掘全量失败留痕、草稿 validate_meta 校验、代码等价性与硬隔离红线。"""

    def test_hard_isolation_path_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            ok_path = assert_isolated_research_path(
                settings, research_root(settings) / "candidates" / "demo_f.py"
            )
            self.assertTrue(str(ok_path).endswith("demo_f.py"))

            forbidden_targets = [
                SOURCE_ROOT / "factors" / "public" / "evil.py",
                SOURCE_ROOT / "strategies" / "public" / "evil.py",
                settings.path("factors") / "evil.py",
                settings.path("strategies") / "evil.py",
                settings.path("runs") / "evil.json",
                settings.path("accounts") / "evil.json",
                settings.path("reports") / "evil.html",
                settings.path("data") / "history" / "evil.parquet",
                settings.path("data") / "backtests" / "evil.json",
                research_root(settings) / ".." / ".." / "factors" / "escape.py",
            ]
            for target in forbidden_targets:
                with self.assertRaises(ResearchIsolationError, msg=f"应拦截受保护路径: {target}"):
                    assert_isolated_research_path(settings, target)

    def test_all_builtin_hypotheses_compute_and_match_python_drafts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, panel, symbols, days = _build_synthetic_history(Path(tmp), n_symbols=6, n_days=80, seed=55)
            sp = build_temporal_split(days, forward_horizon=5, embargo_days=5, min_split_days=10)
            as_of = days[-1]
            hyps = default_factor_hypotheses()
            self.assertGreaterEqual(len(hyps), 10)

            # 构造离线的 daily_bars DataResult 供 factors.engine.compute_factors 执行草稿核对
            bars_records = panel.bars_df.to_dicts()

            def _offline_fetcher(dataset: str, _settings: Settings | None, **_kwargs) -> DataResult:
                self.assertEqual(dataset, "daily_bars")
                return DataResult(
                    dataset="daily_bars",
                    source="synthetic_test",
                    endpoint="memory",
                    requested_at=now_shanghai(),
                    records=bars_records,
                )

            dummy_eval = FactorEvaluationResult(
                experiment_id="exp_check_001",
                factor_id="dummy",
                name="dummy",
                hypothesis="h",
                formula_desc="f",
                forward_horizon=5,
                embargo_days=5,
                n_trials=len(hyps),
                direction=1,
                split=sp,
                train_metrics=None,
                valid_metrics=None,
                test_metrics=None,
                max_abs_corr_with_existing=0.1,
                most_correlated_factor="ret_5d",
                existing_factor_corrs={"ret_5d": 0.1},
                multiple_testing_method="bonferroni",
                adjusted_p_value=0.01,
                required_abs_t_stat=2.5,
                oos_backtest=None,
                gate_checks=[],
                passed=True,
                status="passed",
                rejection_reasons=[],
                summary="ok",
                evaluated_at=now_shanghai(),
            )

            for hyp in hyps:
                polars_df = compute_hypothesis_column(panel.bars_df, hyp)
                self.assertIn(hyp.factor_id, polars_df.columns)

                code_text = render_candidate_factor_code(hyp, dummy_eval)
                spec = validate_factor_draft_source(code_text, Path(tmp) / f"{hyp.factor_id}.py")
                self.assertEqual(spec.id, hyp.factor_id)
                self.assertEqual(spec.visibility, "private")

                # 将草稿注册至内存 FactorRegistry（绝不写入硬盘 factors/），验证 compute_factors 数值与 Polars 精确一致
                reg = FactorRegistry()
                reg.register(spec)
                run_res = compute_factors(
                    [hyp.factor_id],
                    symbols[:3],
                    as_of,
                    registry=reg,
                    fetcher=_offline_fetcher,
                )
                polars_day = {
                    str(r["symbol"]): r[hyp.factor_id]
                    for r in polars_df.filter(pl.col("trade_date") == as_of).iter_rows(named=True)
                }
                for sym in symbols[:3]:
                    fv = run_res.values[hyp.factor_id][sym]
                    pl_val = polars_day[sym]
                    if pl_val is None or not math.isfinite(float(pl_val)):
                        self.assertIsNone(fv.value, msg=f"{hyp.factor_id} {sym} 缺数不得填零")
                        self.assertTrue(bool(fv.missing_reason))
                    else:
                        self.assertIsNotNone(fv.value, msg=f"{hyp.factor_id} {sym} 应输出有效值")
                        self.assertAlmostEqual(
                            float(fv.value),
                            float(pl_val),
                            places=4,
                            msg=f"{hyp.factor_id} {sym} Python草稿与Polars数值不一致",
                        )

    def test_mine_factors_logs_all_failures_exports_draft_and_never_touches_protected_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings, panel, symbols, days = _build_synthetic_history(root, n_symbols=20, n_days=120, seed=77)
            sp = build_temporal_split(days, forward_horizon=5, embargo_days=5, min_split_days=15)

            # 预先记录受保护目录基线快照
            pub_factors_before = _snapshot_tree(SOURCE_ROOT / "factors" / "public")
            pub_strats_before = _snapshot_tree(SOURCE_ROOT / "strategies" / "public")
            priv_factors_before = _snapshot_tree(settings.path("factors"))
            priv_strats_before = _snapshot_tree(settings.path("strategies"))
            priv_runs_before = _snapshot_tree(settings.path("runs"))
            priv_accounts_before = _snapshot_tree(settings.path("accounts"))

            # 构造 1 个能稳定通过闸门的合成测试因子、1 个低覆盖被淘汰因子、1 个抛异常的错误因子
            tr_lab = compute_split_forward_returns(panel.bars_df, sp.train, 5).select(["symbol", "trade_date", "_fwd_ret_pct"])
            va_lab = compute_split_forward_returns(panel.bars_df, sp.valid, 5).select(["symbol", "trade_date", "_fwd_ret_pct"])
            te_lab = compute_split_forward_returns(panel.bars_df, sp.test, 5).select(["symbol", "trade_date", "_fwd_ret_pct"])
            all_lab = pl.concat([tr_lab, va_lab, te_lab])

            def _good_builder(bars_df: pl.DataFrame) -> pl.DataFrame:
                return bars_df.join(all_lab, on=["symbol", "trade_date"], how="left").with_columns(
                    pl.when(pl.col("_fwd_ret_pct").is_not_null())
                    .then(pl.col("_fwd_ret_pct") * 1.0)
                    .otherwise(0.01)
                    .alias("synth_winner")
                )

            def _low_cov_builder(bars_df: pl.DataFrame) -> pl.DataFrame:
                return bars_df.with_columns(
                    pl.when(pl.int_range(0, pl.len()) % 10 == 0)
                    .then(pl.col("close"))
                    .otherwise(None)
                    .alias("synth_low_cov")
                )

            def _broken_builder(_bars_df: pl.DataFrame) -> pl.DataFrame:
                raise RuntimeError("模拟算子计算崩溃")

            round_feedback_seen: list[int] = []

            def _gen(history: list[FactorEvaluationResult], round_idx: int) -> list[FactorHypothesis]:
                round_feedback_seen.append(len(history))
                if round_idx == 0:
                    return [
                        FactorHypothesis(
                            factor_id="synth_winner",
                            name="合成胜出候选因子",
                            hypothesis="用于验证全流程通过闸门并导出私有草稿",
                            formula_desc="synthetic_signal",
                            unit="ratio",
                            warmup_days=5,
                            required_fields=("open", "close", "adj_factor"),
                            panel_builder=_good_builder,
                            code_template=_make_custom_factor_code("synth_winner"),
                        ),
                        FactorHypothesis(
                            factor_id="synth_low_cov",
                            name="低覆盖失败因子",
                            hypothesis="仅 10% 覆盖率，必须被覆盖率闸门淘汰且留痕",
                            formula_desc="sparse_10pct",
                            unit="ratio",
                            warmup_days=5,
                            required_fields=("close",),
                            panel_builder=_low_cov_builder,
                        ),
                    ]
                return [
                    FactorHypothesis(
                        factor_id="synth_broken",
                        name="异常崩溃因子",
                        hypothesis="验证计算异常也被不可变记录为 error",
                        formula_desc="broken()",
                        unit="ratio",
                        warmup_days=5,
                        required_fields=("close",),
                        panel_builder=_broken_builder,
                    )
                ]

            mine_res = mine_factors(
                settings,
                panel=panel,
                split=sp,
                hypothesis_generator=_gen,
                rounds=2,
                max_trials=10,
                gate=GateConfig(
                    min_coverage_ratio=0.60,
                    min_oos_abs_rank_ic=0.02,
                    min_oos_abs_icir=0.20,
                    min_oos_t_stat_base=2.0,
                    multiple_testing_method="holm",
                    min_abs_monotonicity=0.60,
                    min_yearly_consistency=0.50,
                    max_abs_corr_with_existing=0.80,
                    min_oos_net_return_pct=-50.0,
                ),
                portfolio_top_k=5,
                save=True,
                export_drafts=True,
            )

            # 反馈闭环确认触发 2 轮，第 2 轮拿到了第 1 轮的 2 条实验历史
            self.assertEqual(round_feedback_seen, [0, 2])
            self.assertEqual(mine_res.total_trials, 3)
            self.assertEqual(mine_res.passed_count, 1)
            self.assertEqual(mine_res.rejected_count, 1)
            self.assertEqual(mine_res.error_count, 1)
            self.assertEqual(mine_res.passed_factor_ids, ["synth_winner"])

            # 全量失败与通过实验全部留痕于 SQLite 与不可变目录
            self.assertTrue(experiments_db_path(settings).is_file())
            logged = list_experiments(settings, run_id=mine_res.run_id)
            self.assertEqual(len(logged), 3)
            statuses = {item["factor_id"]: item["status"] for item in logged}
            self.assertEqual(
                statuses,
                {"synth_winner": "passed", "synth_low_cov": "rejected", "synth_broken": "error"},
            )
            for item in logged:
                loaded_exp = load_experiment(settings, item["experiment_id"])
                self.assertEqual(loaded_exp.factor_id, item["factor_id"])
                self.assertEqual(loaded_exp.n_trials, 3)

            runs = list_mining_runs(settings)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["run_id"], mine_res.run_id)

            # 禁止原地覆盖既有实验记录
            with self.assertRaises(ResearchError):
                save_experiment(settings, mine_res.experiments[0], run_id=mine_res.run_id)

            # 候选草稿仅落盘于 <private>/data/research/candidates/synth_winner.py 并通过 validate_meta
            draft_file = candidates_dir(settings) / "synth_winner.py"
            self.assertTrue(draft_file.is_file())
            self.assertFalse((candidates_dir(settings) / "synth_low_cov.py").exists())
            draft_src = draft_file.read_text(encoding="utf-8")
            self.assertIn('visibility": "private"', draft_src)
            self.assertIn("Test(OOS)", draft_src)
            spec = validate_factor_draft_source(draft_src, draft_file)
            self.assertEqual(spec.id, "synth_winner")
            self.assertEqual(spec.visibility, "private")

            # 拒绝导出未通过 OOS 闸门的因子草稿
            rejected_exp = [e for e in mine_res.experiments if e.factor_id == "synth_low_cov"][0]
            with self.assertRaises(ResearchError):
                export_candidate_factor_draft(
                    settings,
                    FactorHypothesis("synth_low_cov", "x", "h", "f", "ratio", 5, ("close",)),
                    rejected_exp,
                    _make_custom_factor_code("synth_low_cov"),
                )

            # 硬隔离红线核验：受保护目录零变动
            self.assertEqual(_snapshot_tree(SOURCE_ROOT / "factors" / "public"), pub_factors_before)
            self.assertEqual(_snapshot_tree(SOURCE_ROOT / "strategies" / "public"), pub_strats_before)
            self.assertEqual(_snapshot_tree(settings.path("factors")), priv_factors_before)
            self.assertEqual(_snapshot_tree(settings.path("strategies")), priv_strats_before)
            self.assertEqual(_snapshot_tree(settings.path("runs")), priv_runs_before)
            self.assertEqual(_snapshot_tree(settings.path("accounts")), priv_accounts_before)


class TestForwardAndBacktestArenas(unittest.TestCase):
    """核验多策略/AI 独立账户前向赛马（共同窗口对齐、两本账分栏、脱敏零泄漏）与离线回测赛马。"""

    def test_compare_forward_accounts_alignment_two_ledgers_and_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_token = "TUSHARE_SUPER_SECRET_TOKEN_987654321"
            settings = _make_settings(root, secrets={"TUSHARE_TOKEN": secret_token})
            days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]

            # 账户 1（代码策略，从 01-05 起跑，初始本金 100 万）
            init_account(settings, "demo_momentum_liquid", "1.0.0", initial_cash_cents=100_000_000)
            submit_order(
                settings,
                "demo_momentum_liquid",
                "1.0.0",
                OrderRequest("600000.SH", "buy", 10_000, days[0], reason="建仓"),
                MarketQuote(price=10.0),
            )
            mark_to_market(settings, "demo_momentum_liquid", "1.0.0", days[0], {"600000.SH": 10.5})
            mark_to_market(settings, "demo_momentum_liquid", "1.0.0", days[1], {"600000.SH": 11.0})
            mark_to_market(settings, "demo_momentum_liquid", "1.0.0", days[2], {"600000.SH": 10.8})
            mark_to_market(settings, "demo_momentum_liquid", "1.0.0", days[3], {"600000.SH": 11.5})

            # 账户 2（AI 自主选股独立账户，从 01-06 起跑，初始本金 50 万）
            init_account(settings, "ai_autonomous_alpha", "1.0.0", initial_cash_cents=50_000_000)
            submit_order(
                settings,
                "ai_autonomous_alpha",
                "1.0.0",
                OrderRequest("000001.SZ", "buy", 5_000, days[1], reason="AI 自主选股"),
                MarketQuote(price=20.0),
            )
            mark_to_market(settings, "ai_autonomous_alpha", "1.0.0", days[1], {"000001.SZ": 20.0})
            mark_to_market(settings, "ai_autonomous_alpha", "1.0.0", days[2], {"000001.SZ": 21.0})
            mark_to_market(settings, "ai_autonomous_alpha", "1.0.0", days[3], {"000001.SZ": 22.0})

            # 写入原名单与 T+1 / T+3 / T+5 观察记录
            for sid, ret1, ret3, ret5 in (
                ("demo_momentum_liquid", 2.5, 5.0, 7.5),
                ("ai_autonomous_alpha", 4.0, 6.0, -1.0),
            ):
                plan = PlanResult(
                    strategy_id=sid,
                    strategy_name=sid,
                    strategy_version="1.0.0",
                    strategy_sha256=None,
                    stage="confirm",
                    as_of_date=days[1],
                    generated_at=now_shanghai(),
                    params={},
                    universe_count=10,
                    candidates=[
                        CandidateItem(
                            symbol="600000.SH",
                            name="浦发银行",
                            action="consider",
                            score=1.0,
                            summary="ok",
                            checks=(),
                            target_weight_pct=20.0,
                        )
                    ],
                    rejected_summary=[],
                    data_sources={"daily_bars": "test"},
                )
                archived = archive_plan(settings, plan)
                obs = [
                    ObservationRecord(
                        run_id=archived.run_id,
                        symbol="600000.SH",
                        horizon=h,
                        revision=1,
                        target_date=days[min(3, 1 + h)],
                        status="observed",
                        base_price=10.0,
                        target_price=10.0 * (1.0 + r / 100.0),
                        return_pct=r,
                        entry_triggered=True,
                        trigger_detail="已触发",
                        missing_reason=None,
                        source="test",
                        checked_at=now_shanghai(),
                    )
                    for h, r in ((1, ret1), (3, ret3), (5, ret5))
                ]
                save_observations(settings, archived.run_id, obs)

            acc_before = _snapshot_tree(settings.path("accounts"))
            runs_before = _snapshot_tree(settings.path("runs"))

            report = compare_forward_accounts(
                settings,
                strategy_labels={"ai_autonomous_alpha": f"AI独立选股({root})"},
                save=True,
            )

            # 共同重叠交易日窗口必须严格为 [01-06, 01-07, 01-08]
            self.assertEqual(report["common_trading_days"], ["2026-01-06", "2026-01-07", "2026-01-08"])
            self.assertEqual(report["nav_base"], 1.0)
            self.assertTrue(report["two_ledgers_separated"])
            self.assertTrue(report["amounts_redacted"])
            self.assertEqual(len(report["participants"]), 2)

            by_sid = {p["strategy_id"]: p for p in report["participants"]}
            self.assertEqual(by_sid["ai_autonomous_alpha"]["strategy_kind"], "ai_autonomous")
            self.assertEqual(by_sid["demo_momentum_liquid"]["strategy_kind"], "code_strategy")

            # 归一化净值首日严格等于 1.0000，且两本账物理分栏
            for sid in ("demo_momentum_liquid", "ai_autonomous_alpha"):
                p = by_sid[sid]
                acc_l = p["account_ledger"]
                obs_l = p["observation_ledger"]
                self.assertEqual(acc_l["ledger_type"], "forward_simulated_account")
                self.assertEqual(obs_l["ledger_type"], "original_list_observations")
                self.assertEqual(obs_l["disclaimer"], OBSERVATION_DISCLAIMER)
                self.assertAlmostEqual(acc_l["aligned_nav_series"][0]["normalized_nav"], 1.0, places=4)
                self.assertIn("T+1", obs_l["horizons"])
                self.assertIn("T+3", obs_l["horizons"])
                self.assertIn("T+5", obs_l["horizons"])
                self.assertGreater(acc_l["total_fee_drag_pct"], 0.0)
            self.assertEqual(by_sid["demo_momentum_liquid"]["account_ledger"]["fee_drag_pct"], 0.0)
            self.assertGreater(by_sid["ai_autonomous_alpha"]["account_ledger"]["fee_drag_pct"], 0.0)

            self.assertAlmostEqual(
                by_sid["ai_autonomous_alpha"]["observation_ledger"]["horizons"]["T+1"]["mean_return_pct"],
                4.0,
                places=4,
            )

            # 强制零泄漏自检：不含个人本金分/路径/密钥
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            dumped = json.dumps(report, ensure_ascii=False)
            self.assertEqual(find_leaks(dumped, ctx), [])
            self.assertNotIn(secret_token, dumped)
            self.assertNotIn(str(root), dumped)
            self.assertNotIn("100000000", dumped)
            self.assertNotIn("50000000", dumped)

            # 只读保证：accounts/ 与 runs/ 零修改，报告落盘于 data/research/arenas/
            self.assertEqual(_snapshot_tree(settings.path("accounts")), acc_before)
            self.assertEqual(_snapshot_tree(settings.path("runs")), runs_before)
            self.assertEqual(len(list_arena_reports(settings)), 1)

    def test_compare_backtests_shared_panel_survivorship_warning_and_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings, panel, _, days = _build_synthetic_history(root, n_symbols=12, n_days=70, seed=33)

            competitors = [
                BacktestCompetitor(
                    competitor_id="mom_fast",
                    label="20日动量 Top3",
                    mode="factor_top_k",
                    factor_col="ret_20d",
                    factor_direction=1,
                    top_k=3,
                    rebalance_every_n_days=5,
                ),
                BacktestCompetitor(
                    competitor_id="low_vol",
                    label="20日低波动 Top3",
                    mode="factor_top_k",
                    factor_col="volatility_20d",
                    factor_direction=-1,
                    top_k=3,
                    rebalance_every_n_days=5,
                ),
                BacktestCompetitor(
                    competitor_id="panel_demo",
                    label="公开动量流动性面板策略",
                    mode="panel",
                    signal_params={"min_amount_mean_20d": 1_000_000.0, "min_ret_20d": -50.0, "max_ret_20d": 100.0, "min_ma20_bias": -20.0, "max_ma20_bias": 30.0},
                    rebalance_every_n_days=5,
                ),
                BacktestCompetitor(
                    competitor_id="reuse_demo",
                    label="公开策略精确复用回测",
                    mode="strategy_reuse",
                    strategy_id="demo_momentum_liquid",
                    param_overrides={"min_amount_mean_20d": 1_000_000.0, "min_ret_20d": -50.0, "max_ret_20d": 100.0, "min_ma20_bias": -20.0, "max_ma20_bias": 30.0},
                    rebalance_every_n_days=5,
                ),
            ]

            arena = compare_backtests(
                settings,
                competitors,
                panel=panel,
                start_date=days[25],
                end_date=days[-1],
                fees=FeeConfig(),
                backend="python",
                save=True,
            )

            self.assertEqual(arena["arena_type"], "offline_backtests")
            self.assertEqual(arena["start_date"], days[25])
            self.assertEqual(arena["end_date"], days[-1])
            self.assertEqual(len(arena["participants"]), 4)
            self.assertFalse(arena["has_delisted_stocks"])
            self.assertTrue(
                any(SURVIVORSHIP_BIAS_WARNING in w for w in arena["coverage_warnings"]),
                "0 退市股时必须自动透传幸存者偏差告警",
            )
            # 确认严格脱敏且无个人金额字段
            ctx = build_sanitize_context(settings, include_account_amounts=False)
            dumped = json.dumps(arena, ensure_ascii=False)
            self.assertEqual(find_leaks(dumped, ctx), [])
            self.assertEqual(len(list_arena_reports(settings)), 1)


if __name__ == "__main__":
    unittest.main()
