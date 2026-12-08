"""research/factor_lab.py 单元测试：标准初池、10 张扩展表 PIT 挂载、预处理等价性、正交化与 CLI 端到端。"""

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
    PITMemoryFetcher,
    join_pit_block_trades,
    join_pit_dragon_tiger,
    join_pit_equity_pledge,
    join_pit_financial_events,
    join_pit_holder_trade,
    join_pit_margin_trading,
    join_pit_market_flow,
    join_pit_share_float,
    join_pit_shareholder_count,
    join_pit_top10_holders,
    load_history_panel,
)
from core.config import Settings
from core.market import SHANGHAI
from entry.cli import build_parser, main as cli_main
from factors.preprocess import preprocess_cross_section
from research import (
    BufferedBacktestSpec,
    PreprocessSpec,
    UniverseSpec,
    build_orthogonalized_composite,
    build_standard_universe,
    preprocess_factor_columns,
    run_single_factor_study,
)


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _make_weekdays(start: date, count: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_settings(root: Path) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "config.toml").write_text("", encoding="utf-8")
    return Settings(root=root, config={}, _credentials={})


def _write_synthetic_full_workspace(
    root: Path,
    *,
    n_days: int = 220,
    start: date = date(2023, 6, 1),
    seed: int = 7,
) -> tuple[Settings, list[str], list[str]]:
    """构建含主板/双创/北交所、新股、PIT ST、申万行业、daily_metrics、H00852.CSI 与扩展表样本的合成库。"""
    rng = random.Random(seed)
    settings = _make_settings(root)
    days = _make_weekdays(start, n_days)
    day_strs = [d.isoformat() for d in days]

    # 30 只标准池股 + 1 只北交所 + 1 只近期次新(<180天)
    main_syms = (
        [f"60{1000 + i:04d}.SH" for i in range(20)]
        + [f"30{1000 + i:04d}.SZ" for i in range(6)]
        + [f"688{100 + i:03d}.SH" for i in range(4)]
    )
    bj_sym = "920001.BJ"
    ipo_sym = "002999.SZ"
    all_syms = [*main_syms, bj_sym, ipo_sym]

    daily_rows: list[dict] = []
    dm_rows: list[dict] = []
    sl_rows: list[dict] = []
    sw_rows: list[dict] = []

    ipo_list_d = days[120].isoformat()  # 窗口后半才上市，前180天应被剔除
    for idx, sym in enumerate(all_syms):
        list_d = ipo_list_d if sym == ipo_sym else "2018-01-02"
        sl_rows.append(
            {
                "symbol": sym,
                "name": f"测试股{idx}",
                "industry": "电子" if idx % 2 == 0 else "机械设备",
                "list_date": list_d,
                "delist_date": None,
                "list_status": "L",
            }
        )
        sw_code = f"8019{10 + (idx % 3)}.SI"
        sw_name = ["电子", "机械设备", "计算机"][idx % 3]
        sw_rows.append(
            {
                "symbol": sym,
                "industry_code": sw_code,
                "industry_name": sw_name,
                "in_date": "2021-07-30",
                "out_date": None,
            }
        )
        px = 10.0 + (idx % 5) * 3.0
        base_mv = 4e9 * (1.0 + (idx % 4) * 0.6)
        for d_i, d in enumerate(days):
            if sym == ipo_sym and d < days[120]:
                continue
            ret_shock = rng.gauss(0.0005, 0.018)
            open_px = round(max(2.0, px * (1.0 + rng.gauss(0.0, 0.004))), 2)
            close_px = round(max(2.0, open_px * (1.0 + ret_shock)), 2)
            hi_px = round(max(open_px, close_px) * 1.01, 2)
            lo_px = round(min(open_px, close_px) * 0.99, 2)
            # 故意让 idx==0 的股成交额极低，落在每日后 20% 且低于 3,000 万门槛；idx>=1 确保日均成交额 >= 4,000 万
            if idx == 0:
                vol = 50_000.0
            elif idx == 1:
                vol = 4_500_000.0
            else:
                vol = float(4_000_000 + idx * 120_000 + rng.randint(0, 150_000))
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
            dm_rows.append(
                {
                    "symbol": sym,
                    "trade_date": d.isoformat(),
                    "turnover_rate": round(1.2 + (idx % 5) * 0.5 + abs(ret_shock) * 10.0, 4),
                    "volume_ratio": 1.0,
                    "pe_ttm": 20.0 + idx,
                    "pb": 2.0 + idx * 0.1,
                    "total_mv": round(base_mv * (close_px / 10.0), 2),
                    "float_mv": round(base_mv * 0.7 * (close_px / 10.0), 2),
                }
            )
            px = close_px

    hist_dir = root / "data" / "history"
    daily_dir = hist_dir / "daily_k"
    daily_dir.mkdir(parents=True, exist_ok=True)
    by_yr: dict[int, list[dict]] = {}
    for row in daily_rows:
        yr = datetime.fromtimestamp(int(row["date_ms"]) / 1000.0, tz=SHANGHAI).year
        by_yr.setdefault(yr, []).append(row)
    for yr, rows in by_yr.items():
        pl.DataFrame(rows).sort(["thscode", "date_ms"]).write_parquet(daily_dir / f"year={yr}.parquet")

    pl.DataFrame(
        [],
        schema={
            "thscode": pl.String,
            "ex_date_ms": pl.Int64,
            "dividend_per_share": pl.Float64,
            "per_share_bonus": pl.Float64,
            "allotment_ratio": pl.Float64,
            "allotment_price": pl.Float64,
        },
    ).write_parquet(hist_dir / "adjustment_events.parquet")

    aux_dir = hist_dir / "aux"
    aux_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(sl_rows).write_parquet(aux_dir / "stock_list_full.parquet")
    pl.DataFrame(sw_rows).write_parquet(aux_dir / "sw_industry.parquet")
    pl.DataFrame(dm_rows).write_parquet(aux_dir / "daily_metrics.parquet")

    # PIT ST: 第 2 只股票仅在中间第 100..115 天处于 ST，前后恢复正常
    st_sym = main_syms[1]
    pl.DataFrame(
        [
            {
                "symbol": st_sym,
                "name": "正常乙",
                "start_date": day_strs[0],
                "end_date": day_strs[99],
                "is_st": False,
                "is_delisting_period": False,
                "is_risk_warning": False,
            },
            {
                "symbol": st_sym,
                "name": "*ST乙",
                "start_date": day_strs[100],
                "end_date": day_strs[115],
                "is_st": True,
                "is_delisting_period": False,
                "is_risk_warning": True,
            },
            {
                "symbol": st_sym,
                "name": "正常乙",
                "start_date": day_strs[116],
                "end_date": None,
                "is_st": False,
                "is_delisting_period": False,
                "is_risk_warning": False,
            },
        ]
    ).write_parquet(aux_dir / "stock_st.parquet")

    # H00852.CSI & 000852.SH 基准日线
    bb_rows: list[dict] = []
    for code in ("H00852.CSI", "000852.SH"):
        b_px = 5000.0
        for d_s in day_strs:
            prev_b = b_px
            b_px = round(b_px * (1.0 + rng.gauss(0.0002, 0.01)), 4)
            bb_rows.append(
                {
                    "board_code": code,
                    "trade_date": d_s,
                    "open": prev_b,
                    "high": max(prev_b, b_px),
                    "low": min(prev_b, b_px),
                    "close": b_px,
                    "prev_close": prev_b,
                }
            )
    pl.DataFrame(bb_rows).write_parquet(aux_dir / "board_index_bars.parquet")

    return settings, all_syms, day_strs


class TestFactorLabTopLevelIsolation(unittest.TestCase):
    """确认 research.factor_lab 顶层零 polars / pandas 加载。"""

    def test_zero_top_level_polars_or_pandas(self) -> None:
        code = (
            "import sys, research, research.factor_lab; "
            "assert 'polars' not in sys.modules, 'polars leaked into sys.modules'; "
            "assert 'pandas' not in sys.modules, 'pandas leaked into sys.modules'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestStandardUniversePreprocessAndOrthogonalization(unittest.TestCase):
    """核验标准初池锁死规则、预处理等价性与 Rust 顺序正交化。"""

    def test_universe_filters_and_preprocess_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings, all_syms, day_strs = _write_synthetic_full_workspace(root, n_days=220)
            eval_start = day_strs[70]
            eval_end = day_strs[-1]
            _, u_df = build_standard_universe(
                settings,
                start_date=eval_start,
                end_date=eval_end,
                spec=UniverseSpec(),
                attach_datasets=("daily_metrics",),
            )
            # 1. 北交所 920001.BJ 必须彻底剔除
            self.assertNotIn("920001.BJ", u_df["symbol"].unique().to_list())
            # 2. 次新股 002999.SZ（第120天上市）在上市满180自然日前不可入池
            self.assertEqual(u_df.filter(pl.col("symbol") == "002999.SZ").height, 0)
            # 3. 流动性最差 idx==0 (601000.SH) 落在每日成交额后20%，被剔除
            self.assertEqual(u_df.filter(pl.col("symbol") == "601000.SH").height, 0)
            # 4. ST 股仅在 100..115 期间被剔除，前后正常入池
            st_sym = "601001.SH"
            st_active_dates = set(u_df.filter(pl.col("symbol") == st_sym)["trade_date"].to_list())
            self.assertIn(day_strs[99], st_active_dates)
            self.assertNotIn(day_strs[105], st_active_dates)
            self.assertIn(day_strs[116], st_active_dates)

            # 5. 校验 preprocess_factor_columns 与 factors/preprocess.py 逐位等价
            u_clean = preprocess_factor_columns(u_df, ("ma20_bias",), suffix="_clean", spec=PreprocessSpec())
            sample_day = day_strs[150]
            day_rows = u_clean.filter(pl.col("trade_date") == sample_day)
            raw_map = {}
            ind_map = {}
            mv_map = {}
            pl_map = {}
            for r in day_rows.select(["symbol", "ma20_bias", "ma20_bias_clean", "sw_industry_code", "total_mv"]).iter_rows(named=True):
                s = r["symbol"]
                raw_map[s] = r["ma20_bias"]
                ind_map[s] = r["sw_industry_code"]
                mv_map[s] = r["total_mv"]
                if r["ma20_bias_clean"] is not None:
                    pl_map[s] = float(r["ma20_bias_clean"])
            py_map = preprocess_cross_section(raw_map, industries=ind_map, total_mv=mv_map)
            self.assertEqual(set(pl_map.keys()), set(py_map.keys()))
            self.assertGreater(len(pl_map), 5)
            max_diff = max(abs(pl_map[k] - py_map[k]) for k in py_map)
            self.assertLess(max_diff, 1e-10)

            # 6. 校验顺序正交化：添加 100% 共线因子后被正确识别剔除，保留正交残差零相关性
            df_orth_in = u_clean.with_columns(
                (pl.col("ma20_bias_clean") * 2.0 + pl.col("ret_5d") * 0.1).alias("f_mix"),
                (pl.col("ma20_bias_clean") * 3.0).alias("f_dup"),
            )
            df_orth_out, orth_sum = build_orthogonalized_composite(
                df_orth_in,
                ("ma20_bias_clean", "f_mix", "f_dup"),
                use_rust=False,
                keep_orth_columns=True,
            )
            self.assertTrue(orth_sum["f_dup"]["collinear_days"] > 0)
            self.assertLess(orth_sum["f_mix"]["mean_variance_retained"], 0.5)
            d_sample = df_orth_out.filter(pl.col("trade_date") == sample_day)
            xs = d_sample["_orth_ma20_bias_clean"].to_list()
            ys = d_sample["_orth_f_mix"].to_list()
            dot = sum(float(a) * float(b) for a, b in zip(xs, ys) if a is not None and b is not None)
            self.assertLess(abs(dot), 1e-8)

    def test_locked_universe_liquidity_mv_and_blacklists(self) -> None:
        from research.models import ResearchError

        with self.assertRaises(ResearchError):
            UniverseSpec(max_float_mv_quantile=1.5)
        with self.assertRaises(ResearchError):
            UniverseSpec(min_amount_mean_20d=-1.0)
        with self.assertRaises(ResearchError):
            UniverseSpec(restatement_cooldown_days=-1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            days = _make_weekdays(date(2023, 6, 1), 220)
            day_strs = [d.isoformat() for d in days]
            settings = _make_settings(root)
            syms = [f"60{2000 + i:04d}.SH" for i in range(12)]
            # syms[0]: 20d均额约1500万(<3000万); syms[1]: float_mv=12亿(<15亿); syms[2]: 重述冷却;
            # syms[3]: 高质押>=50%; syms[4]: 高解禁>=20%; syms[11]: 全池最大流通市值(>P90); syms[5..10]: 正常中盘
            daily_rows: list[dict] = []
            dm_rows: list[dict] = []
            sl_rows: list[dict] = []
            sw_rows: list[dict] = []
            for idx, sym in enumerate(syms):
                sl_rows.append(
                    {
                        "symbol": sym,
                        "name": f"标的{idx}",
                        "industry": "电子",
                        "list_date": "2018-01-02",
                        "delist_date": None,
                        "list_status": "L",
                    }
                )
                sw_rows.append(
                    {
                        "symbol": sym,
                        "industry_code": "801910.SI",
                        "industry_name": "电子",
                        "in_date": "2021-07-30",
                        "out_date": None,
                    }
                )
                if idx == 0:
                    vol = 1_500_000.0  # 1,500万 < 3,000万
                else:
                    vol = float(5_000_000 + idx * 100_000)
                if idx == 1:
                    fmv = 1.2e9  # < 15亿
                elif idx == len(syms) - 1:
                    fmv = 80.0e9  # 最大市值 > P90
                else:
                    fmv = 2.0e9 + idx * 0.5e9
                for d in days:
                    daily_rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": 10.0,
                            "high_price": 10.2,
                            "low_price": 9.8,
                            "close_price": 10.0,
                            "volume": vol,
                            "turnover": vol * 10.0,
                        }
                    )
                    dm_rows.append(
                        {
                            "symbol": sym,
                            "trade_date": d.isoformat(),
                            "turnover_rate": 2.0,
                            "volume_ratio": 1.0,
                            "pe_ttm": 20.0,
                            "pb": 2.0,
                            "total_mv": fmv * 1.2,
                            "float_mv": fmv,
                        }
                    )

            hist_dir = root / "data" / "history"
            daily_dir = hist_dir / "daily_k"
            daily_dir.mkdir(parents=True, exist_ok=True)
            aux_dir = hist_dir / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            by_yr: dict[int, list[dict]] = {}
            for r in daily_rows:
                yr = datetime.fromtimestamp(int(r["date_ms"]) / 1000.0, tz=SHANGHAI).year
                by_yr.setdefault(yr, []).append(r)
            for yr, rs in by_yr.items():
                pl.DataFrame(rs).sort(["thscode", "date_ms"]).write_parquet(daily_dir / f"year={yr}.parquet")
            pl.DataFrame(
                [],
                schema={
                    "thscode": pl.String,
                    "ex_date_ms": pl.Int64,
                    "dividend_per_share": pl.Float64,
                    "per_share_bonus": pl.Float64,
                    "allotment_ratio": pl.Float64,
                    "allotment_price": pl.Float64,
                },
            ).write_parquet(hist_dir / "adjustment_events.parquet")
            pl.DataFrame(sl_rows).write_parquet(aux_dir / "stock_list_full.parquet")
            pl.DataFrame(sw_rows).write_parquet(aux_dir / "sw_industry.parquet")
            pl.DataFrame(dm_rows).write_parquet(aux_dir / "daily_metrics.parquet")

            # 黑名单1：syms[2] 在 days[100] 公告追溯重述 Q1 扣非利润（冷静期 days[100]+1..+180自然日）
            restate_ann = day_strs[100]
            pl.DataFrame(
                [
                    {
                        "symbol": syms[2],
                        "report_period": "2023-03-31",
                        "ann_date": "2023-04-28",
                        "public_date": "2023-04-28",
                        "effective_date": "2023-04-29",
                        "deducted_profit_ttm": 100.0,
                        "net_profit_attr_p_ttm": 100.0,
                        "revenue_ttm": 500.0,
                        "ocf_ttm": 80.0,
                        "equity_attr_p": 400.0,
                        "revenue_yoy": 10.0,
                        "roe_ttm": 10.0,
                        "debt_to_assets": 40.0,
                    },
                    {
                        "symbol": syms[2],
                        "report_period": "2023-03-31",
                        "ann_date": restate_ann,
                        "public_date": restate_ann,
                        "effective_date": (date.fromisoformat(restate_ann) + timedelta(days=1)).isoformat(),
                        "deducted_profit_ttm": 60.0,
                        "net_profit_attr_p_ttm": 100.0,
                        "revenue_ttm": 500.0,
                        "ocf_ttm": 80.0,
                        "equity_attr_p": 400.0,
                        "revenue_yoy": 10.0,
                        "roe_ttm": 10.0,
                        "debt_to_assets": 40.0,
                    },
                ]
            ).write_parquet(aux_dir / "financial_events.parquet")

            # 黑名单2：syms[3] 在 days[110] 生效质押比例 52.0% (>=50%)，之前为 35.0%
            pl.DataFrame(
                [
                    {
                        "symbol": syms[3],
                        "end_date": day_strs[80],
                        "ann_date": day_strs[81],
                        "effective_date": day_strs[82],
                        "pledge_count": 3,
                        "unrest_pledge": 10.0,
                        "rest_pledge": 0.0,
                        "pledge_ratio": 35.0,
                    },
                    {
                        "symbol": syms[3],
                        "end_date": day_strs[108],
                        "ann_date": day_strs[109],
                        "effective_date": day_strs[110],
                        "pledge_count": 4,
                        "unrest_pledge": 20.0,
                        "rest_pledge": 0.0,
                        "pledge_ratio": 52.0,
                    },
                ]
            ).write_parquet(aux_dir / "equity_pledge.parquet")

            # 黑名单3：syms[4] 未来90日有 25.0% (>=20%) 限售股解禁（ann=day[75], 解禁日=day[140]，90日窗口覆盖 day[76..140]）
            pl.DataFrame(
                [
                    {
                        "symbol": syms[4],
                        "ann_date": day_strs[75],
                        "float_date": day_strs[140],
                        "float_share": 1000.0,
                        "float_ratio": 25.0,
                        "share_type": "首发",
                        "holder_name": "股东甲",
                    },
                    {
                        "symbol": syms[5],
                        "ann_date": day_strs[75],
                        "float_date": day_strs[140],
                        "float_share": 500.0,
                        "float_ratio": 19.5,  # < 20% 保留
                        "share_type": "首发",
                        "holder_name": "股东乙",
                    },
                ]
            ).write_parquet(aux_dir / "share_float.parquet")

            eval_start = day_strs[60]
            eval_end = day_strs[-1]
            # 先关闭分位剔除仅校验 3,000 万绝对成交额下限、15亿下限与P90上限与黑名单
            _, u_df = build_standard_universe(
                settings,
                start_date=eval_start,
                end_date=eval_end,
                spec=UniverseSpec(liquidity_bottom_quantile=0.0),
                attach_datasets=("daily_metrics",),
            )
            kept_syms = set(u_df["symbol"].unique().to_list())
            # 1) <3000万 与 <15亿 与 >P90 最大市值全部被剔除
            self.assertNotIn(syms[0], kept_syms)
            self.assertNotIn(syms[1], kept_syms)
            self.assertNotIn(syms[11], kept_syms)
            # 2) 未请求 equity_pledge / share_float 列时不泄露临时辅助列
            self.assertNotIn("equity_pledge_ratio", u_df.columns)
            self.assertNotIn("upcoming_float_unlock_ratio_90d", u_df.columns)
            # 3) 正常标的且低于19.5%解禁 / 无质押无重述数据的标的保留（缺数不误删）
            self.assertIn(syms[5], kept_syms)
            self.assertIn(syms[6], kept_syms)
            # 4) 财报重述冷静期：公告前在池，冷静期内被剔除
            s2_dates = set(u_df.filter(pl.col("symbol") == syms[2])["trade_date"].to_list())
            self.assertIn(restate_ann, s2_dates)
            self.assertNotIn(day_strs[105], s2_dates)
            # 5) 质押 >=50%：days[109](35%) 在池，days[110](52%) 起被剔除
            s3_dates = set(u_df.filter(pl.col("symbol") == syms[3])["trade_date"].to_list())
            self.assertIn(day_strs[109], s3_dates)
            self.assertNotIn(day_strs[110], s3_dates)
            # 6) 未来90日解禁 >=20%：公告次日且距解禁<=90天在冷静排除窗，解禁日后恢复入池
            s4_dates = set(u_df.filter(pl.col("symbol") == syms[4])["trade_date"].to_list())
            self.assertIn(day_strs[75], s4_dates)
            self.assertNotIn(day_strs[130], s4_dates)
            self.assertIn(day_strs[145], s4_dates)

            # 请求附带 equity_pledge 时保留辅助列，并校验 P90 关闭时最大市值可入池
            _, u_ep = build_standard_universe(
                settings,
                start_date=eval_start,
                end_date=eval_end,
                spec=UniverseSpec(liquidity_bottom_quantile=0.0, max_float_mv_quantile=None),
                attach_datasets=("daily_metrics", "equity_pledge"),
            )
            self.assertIn("equity_pledge_ratio", u_ep.columns)
            self.assertIn(syms[11], set(u_ep["symbol"].unique().to_list()))


class TestExtendedPitAuxJoins(unittest.TestCase):
    """核验 10 张扩展辅助表与 PEAD 向量化 PIT 挂载与 PITMemoryFetcher 零偏差。"""

    def test_extended_pit_joins_and_pead_match_pit_fetcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root)
            days = ["2024-08-15", "2024-08-16", "2024-08-19", "2024-08-20"]
            syms = ["000001.SZ", "600000.SH"]
            hist_dir = root / "data" / "history"
            daily_dir = hist_dir / "daily_k"
            daily_dir.mkdir(parents=True, exist_ok=True)
            aux_dir = hist_dir / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)

            bars = []
            for sym in syms:
                for d_s in days:
                    bars.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(date.fromisoformat(d_s)),
                            "open_price": 10.0,
                            "high_price": 10.2,
                            "low_price": 9.8,
                            "close_price": 10.1,
                            "volume": 500_000.0,
                            "turnover": 5_000_000.0,
                        }
                    )
            pl.DataFrame(bars).write_parquet(daily_dir / "year=2024.parquet")
            pl.DataFrame(
                [],
                schema={
                    "thscode": pl.String,
                    "ex_date_ms": pl.Int64,
                    "dividend_per_share": pl.Float64,
                    "per_share_bonus": pl.Float64,
                    "allotment_ratio": pl.Float64,
                    "allotment_price": pl.Float64,
                },
            ).write_parquet(hist_dir / "adjustment_events.parquet")

            # financial_events (含 PEAD)
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2024-03-31",
                        "ann_date": "2024-04-20",
                        "public_date": "2024-04-20",
                        "effective_date": "2024-04-21",
                        "ttm_effective_date": "2024-04-21",
                        "deducted_profit_ttm": 10_000_000.0,
                        "net_profit_attr_p_ttm": 11_000_000.0,
                        "revenue_ttm": 50_000_000.0,
                        "ocf_ttm": 12_000_000.0,
                        "equity_attr_p": 100_000_000.0,
                        "roe_ttm": 10.0,
                        "revenue_yoy": 5.0,
                        "debt_to_assets": 60.0,
                        "earnings_cash_content_ttm": 1.1,
                    },
                    {
                        "symbol": "000001.SZ",
                        "report_period": "2024-06-30",
                        "ann_date": "2024-08-16",
                        "public_date": "2024-08-16",
                        "effective_date": "2024-08-19",
                        "ttm_effective_date": "2024-08-20",
                        "deducted_profit_ttm": 12_500_000.0,
                        "net_profit_attr_p_ttm": 13_000_000.0,
                        "revenue_ttm": 55_000_000.0,
                        "ocf_ttm": 14_000_000.0,
                        "equity_attr_p": 110_000_000.0,
                        "roe_ttm": 12.5,
                        "revenue_yoy": 11.0,
                        "debt_to_assets": 58.0,
                        "earnings_cash_content_ttm": 1.2,
                    },
                ]
            ).write_parquet(aux_dir / "financial_events.parquet")

            # shareholder_count
            pl.DataFrame(
                [
                    {"symbol": "000001.SZ", "end_date": "2024-03-31", "ann_date": "2024-04-20", "holder_num": 10000},
                    {"symbol": "000001.SZ", "end_date": "2024-06-30", "ann_date": "2024-08-16", "holder_num": 12000},
                ]
            ).write_parquet(aux_dir / "shareholder_count.parquet")

            # top10_holders
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "scope": "float",
                        "end_date": "2024-03-31",
                        "ann_date": "2024-04-20",
                        "top10_float_ratio": 50.0,
                        "top10_hold_ratio": 55.0,
                        "top10_hold_shares": 1e8,
                        "top10_hold_change_shares": 1e6,
                        "holder_record_count": 10,
                    },
                    {
                        "symbol": "000001.SZ",
                        "scope": "float",
                        "end_date": "2024-06-30",
                        "ann_date": "2024-08-16",
                        "top10_float_ratio": 52.5,
                        "top10_hold_ratio": 57.0,
                        "top10_hold_shares": 1.05e8,
                        "top10_hold_change_shares": 5e6,
                        "holder_record_count": 10,
                    },
                ]
            ).write_parquet(aux_dir / "top10_holders.parquet")

            # holder_trade (600000.SH 于 2024-08-15 公告 -> cov_start=2024-08-16；000001.SZ 于 2024-08-16 公告 -> 08-19 可见)
            pl.DataFrame(
                [
                    {
                        "symbol": "600000.SH",
                        "ann_date": "2024-08-15",
                        "holder_name": "李四",
                        "holder_type": "P",
                        "in_de": "DE",
                        "change_vol": 50_000.0,
                        "change_ratio": 0.2,
                        "after_share": 1_000_000.0,
                        "after_ratio": 5.0,
                        "avg_price": 10.0,
                        "total_share": 20_000_000.0,
                    },
                    {
                        "symbol": "000001.SZ",
                        "ann_date": "2024-08-16",
                        "holder_name": "张三",
                        "holder_type": "P",
                        "in_de": "IN",
                        "change_vol": 100_000.0,
                        "change_ratio": 0.5,
                        "after_share": 1_000_000.0,
                        "after_ratio": 5.0,
                        "avg_price": 10.0,
                        "total_share": 20_000_000.0,
                    },
                ]
            ).write_parquet(aux_dir / "holder_trade.parquet")

            # equity_pledge (仅 000001.SZ 有质押，600000.SH 在有效快照期应为 0.0)
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "end_date": "2024-08-09",
                        "effective_date": "2024-08-14",
                        "pledge_count": 5,
                        "unrest_pledge": 1e6,
                        "rest_pledge": 0.0,
                        "total_share": 1e8,
                        "pledge_ratio": 1.0,
                    },
                    {
                        "symbol": "000001.SZ",
                        "end_date": "2024-08-16",
                        "effective_date": "2024-08-20",
                        "pledge_count": 6,
                        "unrest_pledge": 2e6,
                        "rest_pledge": 0.0,
                        "total_share": 1e8,
                        "pledge_ratio": 2.0,
                    },
                ]
            ).write_parquet(aux_dir / "equity_pledge.parquet")

            # share_float
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "ann_date": "2024-08-16",
                        "float_date": "2024-09-01",
                        "holder_name": "大股东",
                        "share_type": "首发原股东限售股份",
                        "float_share": 5e6,
                        "float_ratio": 5.0,
                    }
                ]
            ).write_parquet(aux_dir / "share_float.parquet")

            # dragon_tiger (同日双原因不膨胀行数), margin_trading, block_trades (同日2笔聚合), northbound/southbound
            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "name": "平安",
                        "trade_date": "2024-08-16",
                        "reason": "涨幅偏离",
                        "close": 10.1,
                        "pct_change": 10.0,
                        "turnover_rate": 5.0,
                        "amount": 1e8,
                        "billboard_buy_amount": 3e7,
                        "billboard_sell_amount": 1e7,
                        "billboard_net_amount": 2e7,
                        "billboard_amount": 4e7,
                        "billboard_net_ratio_pct": 20.0,
                        "billboard_amount_ratio_pct": 40.0,
                        "float_mv": 1e10,
                        "seat_count": 5,
                        "inst_seat_count": 2,
                        "inst_buy_amount": 1.5e7,
                        "inst_sell_amount": 0.0,
                        "inst_net_amount": 1.5e7,
                        "seats": [],
                    },
                    {
                        "symbol": "000001.SZ",
                        "name": "平安",
                        "trade_date": "2024-08-16",
                        "reason": "换手率",
                        "close": 10.1,
                        "pct_change": 10.0,
                        "turnover_rate": 5.0,
                        "amount": 1e8,
                        "billboard_buy_amount": 2e7,
                        "billboard_sell_amount": 1e7,
                        "billboard_net_amount": 1e7,
                        "billboard_amount": 3e7,
                        "billboard_net_ratio_pct": 10.0,
                        "billboard_amount_ratio_pct": 30.0,
                        "float_mv": 1e10,
                        "seat_count": 5,
                        "inst_seat_count": 1,
                        "inst_buy_amount": 1e7,
                        "inst_sell_amount": 0.0,
                        "inst_net_amount": 1e7,
                        "seats": [],
                    },
                ]
            ).write_parquet(aux_dir / "dragon_tiger.parquet")

            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "name": "平安",
                        "trade_date": "2024-08-16",
                        "financing_balance": 1e9,
                        "financing_buy": 1e8,
                        "financing_repay": 8e7,
                        "financing_net_buy": 2e7,
                        "short_balance": 1e6,
                        "short_volume": 1e5,
                        "short_sell_volume": 1e4,
                        "short_repay_volume": 1e4,
                        "margin_total_balance": 1.001e9,
                        "financing_mv_ratio_pct": 2.5,
                    }
                ]
            ).write_parquet(aux_dir / "margin_trading.parquet")

            pl.DataFrame(
                [
                    {
                        "symbol": "000001.SZ",
                        "name": "平安",
                        "trade_date": "2024-08-16",
                        "deal_price": 9.5,
                        "close": 10.1,
                        "premium_pct": -5.0,
                        "volume": 1e5,
                        "amount": 1e6,
                        "buyer_seat": "A",
                        "seller_seat": "B",
                    },
                    {
                        "symbol": "000001.SZ",
                        "name": "平安",
                        "trade_date": "2024-08-16",
                        "deal_price": 10.0,
                        "close": 10.1,
                        "premium_pct": -1.0,
                        "volume": 2e5,
                        "amount": 3e6,
                        "buyer_seat": "C",
                        "seller_seat": "D",
                    },
                ]
            ).write_parquet(aux_dir / "block_trades.parquet")

            pl.DataFrame(
                [
                    {
                        "trade_date": "2024-08-16",
                        "disclosure_era": "pre_2024_08_19",
                        "sh_net_buy": 1e9,
                        "sz_net_buy": 5e8,
                        "total_net_buy": 1.5e9,
                        "sh_buy_amount": 2e10,
                        "sh_sell_amount": 1.9e10,
                        "sz_buy_amount": 2e10,
                        "sz_sell_amount": 1.95e10,
                        "sh_turnover": 3.9e10,
                        "sz_turnover": 3.95e10,
                        "total_turnover": 7.85e10,
                    },
                    {
                        "trade_date": "2024-08-19",
                        "disclosure_era": "post_2024_08_19",
                        "sh_net_buy": None,
                        "sz_net_buy": None,
                        "total_net_buy": None,
                        "sh_buy_amount": None,
                        "sh_sell_amount": None,
                        "sz_buy_amount": None,
                        "sz_sell_amount": None,
                        "sh_turnover": 4e10,
                        "sz_turnover": 4e10,
                        "total_turnover": 8e10,
                    },
                ]
            ).write_parquet(aux_dir / "northbound_flow.parquet")
            pl.DataFrame(
                [
                    {
                        "trade_date": "2024-08-16",
                        "sh_net_buy": 2e9,
                        "sz_net_buy": 1e9,
                        "total_net_buy": 3e9,
                        "sh_buy_amount": 1e10,
                        "sh_sell_amount": 8e9,
                        "sz_buy_amount": 8e9,
                        "sz_sell_amount": 7e9,
                        "sh_turnover": 1.8e10,
                        "sz_turnover": 1.5e10,
                        "total_turnover": 3.3e10,
                    }
                ]
            ).write_parquet(aux_dir / "southbound_flow.parquet")

            panel = load_history_panel(
                settings,
                start_date="2024-08-15",
                end_date="2024-08-20",
                warmup_calendar_days=0,
                load_aux=(
                    "financial_events",
                    "shareholder_count",
                    "top10_holders",
                    "holder_trade",
                    "equity_pledge",
                    "share_float",
                    "dragon_tiger",
                    "margin_trading",
                    "block_trades",
                    "northbound_flow",
                    "southbound_flow",
                ),
            )
            p_df = panel.bars_df.with_columns(pl.lit(1e8).alias("total_mv"))
            p_df = join_pit_financial_events(p_df, panel.aux_tables["financial_events"])
            p_df = join_pit_shareholder_count(p_df, panel.aux_tables["shareholder_count"])
            p_df = join_pit_top10_holders(p_df, panel.aux_tables["top10_holders"])
            p_df = join_pit_holder_trade(p_df, panel.aux_tables["holder_trade"])
            p_df = join_pit_equity_pledge(p_df, panel.aux_tables["equity_pledge"])
            p_df = join_pit_share_float(p_df, panel.aux_tables["share_float"])
            p_df = join_pit_dragon_tiger(p_df, panel.aux_tables["dragon_tiger"])
            p_df = join_pit_margin_trading(p_df, panel.aux_tables["margin_trading"])
            p_df = join_pit_block_trades(p_df, panel.aux_tables["block_trades"])
            p_df = join_pit_market_flow(p_df, panel.aux_tables["northbound_flow"], prefix="nb_")
            p_df = join_pit_market_flow(p_df, panel.aux_tables["southbound_flow"], prefix="sb_")

            # 严禁行数膨胀：仍保持 2 只股票 * 4 天 = 8 行
            self.assertEqual(p_df.height, 8)

            pit = PITMemoryFetcher(panel, strict_future_error=True)
            rows_01 = {r["trade_date"]: r for r in p_df.filter(pl.col("symbol") == "000001.SZ").iter_rows(named=True)}
            rows_60 = {r["trade_date"]: r for r in p_df.filter(pl.col("symbol") == "600000.SH").iter_rows(named=True)}

            # 2024-08-16 当日公告，不可当日可见；2024-08-19 仅存量可见，PEAD 须到 2024-08-20 ttm_effective_date 才释放
            self.assertIsNone(rows_01["2024-08-16"]["pead_profit_accel"])
            self.assertIsNone(rows_01["2024-08-19"]["pead_profit_accel"])
            self.assertAlmostEqual(rows_01["2024-08-20"]["pead_profit_accel"], 25.0)
            self.assertAlmostEqual(rows_01["2024-08-20"]["pead_rev_accel"], 6.0)

            # 对账 2024-08-19 所有 5 个股东指标与 PITMemoryFetcher 完全一致
            pit.set_clock("2024-08-19", "draft")
            sc_pit = pit("shareholder_count", trade_date="2024-08-19", symbol="000001.SZ").records[0]
            t10_pit = pit("top10_holders", trade_date="2024-08-19", symbol="000001.SZ").records[0]
            ht_pit = pit("holder_trade", trade_date="2024-08-19", symbol="000001.SZ").records[0]
            sf_pit = pit("share_float", trade_date="2024-08-19", symbol="000001.SZ").records[0]

            self.assertIsNone(rows_01["2024-08-16"]["holder_num_change_pct"])  # 尚未公告 Q2，且只有 Q1
            self.assertAlmostEqual(rows_01["2024-08-19"]["holder_num_change_pct"], sc_pit["holder_num_change_pct"])
            self.assertAlmostEqual(rows_01["2024-08-19"]["top10_float_ratio"], t10_pit["top10_float_ratio"])
            self.assertAlmostEqual(rows_01["2024-08-19"]["top10_float_ratio_change"], t10_pit["top10_float_ratio_change"])
            self.assertIsNone(rows_01["2024-08-15"]["holder_net_trade_ratio_90d"])  # 尚无任何有效 PIT 截面，禁止填零
            self.assertAlmostEqual(rows_01["2024-08-16"]["holder_net_trade_ratio_90d"], 0.0)
            self.assertAlmostEqual(rows_60["2024-08-16"]["holder_net_trade_ratio_90d"], -0.2)
            self.assertAlmostEqual(rows_01["2024-08-19"]["holder_net_trade_ratio_90d"], ht_pit["net_trade_ratio_pct"])
            self.assertAlmostEqual(rows_01["2024-08-19"]["upcoming_float_unlock_ratio_90d"], sf_pit["upcoming_float_ratio_pct"])

            # equity_pledge: 08-19 走 08-14 (1.0%), 08-20 切 08-20 (2.0%); 未上榜 600000.SH 为 0.0
            self.assertAlmostEqual(rows_01["2024-08-19"]["equity_pledge_ratio"], 1.0)
            self.assertAlmostEqual(rows_01["2024-08-20"]["equity_pledge_ratio"], 2.0)
            self.assertAlmostEqual(rows_60["2024-08-19"]["equity_pledge_ratio"], 0.0)

            # dragon_tiger / block_trades / northbound
            self.assertTrue(rows_01["2024-08-16"]["dt_on_list"])
            self.assertEqual(rows_01["2024-08-16"]["dt_reason_count"], 2)
            self.assertAlmostEqual(rows_01["2024-08-16"]["dt_billboard_net_amount"], 2e7)
            self.assertEqual(rows_01["2024-08-16"]["bt_trade_count"], 2)
            self.assertAlmostEqual(rows_01["2024-08-16"]["bt_vwap_premium_pct"], -2.0)
            self.assertAlmostEqual(rows_01["2024-08-16"]["nb_total_net_buy"], 1.5e9)
            self.assertIsNone(rows_01["2024-08-19"]["nb_total_net_buy"])


class TestEndToEndFactorStudyAndCli(unittest.TestCase):
    """核验完整单因子 7 步研究流水线、无限制行业回测与 CLI 入口。"""

    def test_single_factor_study_and_cli_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings, _, day_strs = _write_synthetic_full_workspace(root, n_days=280)
            # 切分 280 天: 留足 H=20 + embargo=20 所需窗口长度
            eval_start = day_strs[70]
            train_end = day_strs[160]
            valid_end = day_strs[215]
            eval_end = day_strs[-1]

            res = run_single_factor_study(
                settings,
                "ma20_bias",
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                horizons=(1, 5),
                direction_horizon=5,
                embargo_days=5,
                backtest_spec=BufferedBacktestSpec(
                    top_n=5,
                    buffer_size=10,
                    max_per_industry=0,
                    rebalance_every_n_days=2,
                    slippage_multipliers=(1.0, 2.0),
                    backend="python",
                ),
                save=True,
            )
            self.assertIn(res.direction, (-1, 1))
            self.assertEqual(res.evaluated_col, "ma20_bias_clean")
            self.assertIn("test", res.ic_decay_by_split)
            self.assertIn(5, res.quantiles_5["test"])
            self.assertEqual(len(res.quantiles_5["test"][5].group_mean_returns_pct), 5)
            self.assertIn(5, res.quantiles_10["test"])
            # IS/OOS/Full * 2 slippage = 6 backtest summaries
            self.assertEqual(len(res.backtests), 6)
            for bt in res.backtests:
                self.assertEqual(bt.benchmark_code, "H00852.CSI")
                self.assertIsNotNone(bt.excess_annualized_return_pct)
            # 确认结果落在隔离目录且未写入受保护目录
            saved = list((root / "data" / "research" / "factor_studies").glob("study_*.json"))
            self.assertEqual(len(saved), 1)
            self.assertEqual(list((root / "factors").glob("*.py")), [])
            summary_txt = res.format_summary()
            self.assertIn("单因子七步研究报告", summary_txt)
            self.assertIn(">=3000万", summary_txt)
            self.assertIn("<=P90", summary_txt)
            self.assertIn("排雷(重述180d/质押>=50%/90d解禁>=20%)", summary_txt)

            # 测试 CLI factor-study --json
            rc = cli_main(
                [
                    "--root",
                    str(root),
                    "research",
                    "factor-study",
                    "ret_5d",
                    "--start",
                    eval_start,
                    "--end",
                    eval_end,
                    "--train-end",
                    train_end,
                    "--valid-end",
                    valid_end,
                    "--top-n",
                    "5",
                    "--buffer-size",
                    "10",
                    "--max-per-industry",
                    "0",
                    "--no-backtest",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)

            parsed_defaults = build_parser().parse_args(["research", "factor-study", "ma60_bias"])
            self.assertEqual(parsed_defaults.start, "2015-01-01")
            self.assertEqual(parsed_defaults.train_end, "2020-12-31")
            self.assertEqual(parsed_defaults.valid_end, "2023-12-31")
            self.assertEqual(parsed_defaults.end, "2026-11-27")

    def test_momentum_12_1_polars_and_python_equivalence(self) -> None:
        from backtest import compute_price_volume_panel
        from factors.engine import compute_factors as compute_py_factors
        from factors.registry import discover_factors

        days = _make_weekdays(date(2023, 1, 2), 260)
        day_strs = [d.isoformat() for d in days]
        sym = "600519.SH"
        rows = []
        for idx, td in enumerate(day_strs):
            close_v = 100.0 + idx * 0.5
            adj_v = 1.0 if idx < 100 else 1.2
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": td,
                    "open": close_v,
                    "high": close_v * 1.01,
                    "low": close_v * 0.99,
                    "close": close_v,
                    "prev_close": close_v - 0.5 if idx > 0 else close_v,
                    "volume": 1_000_000.0,
                    "amount": close_v * 1_000_000.0,
                    "adj_factor": adj_v,
                    "adj_close": close_v * adj_v,
                    "suspended": False,
                }
            )
        pv_df = compute_price_volume_panel(pl.DataFrame(rows))
        # 前 252 日（index 0..251）窗口不足 253 日，必须保持 null 不填零
        self.assertIsNone(pv_df["momentum_12_1"][251])
        val_252 = pv_df["momentum_12_1"][252]
        self.assertIsNotNone(val_252)

        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            reg = discover_factors(settings)
            bars_py = [
                {
                    "symbol": sym,
                    "trade_date": r["trade_date"],
                    "open": r["open"],
                    "high": r["high"],
                    "low": r["low"],
                    "close": r["close"],
                    "volume": r["volume"],
                    "amount": r["amount"],
                    "adj_factor": r["adj_factor"],
                }
                for r in rows
            ]

            def _fetch(ds_name: str, _settings: Any = None, **kwargs):
                from core.models import DataResult

                now_ts = datetime.now(SHANGHAI)
                if ds_name == "daily_bars":
                    end_s = str(kwargs.get("end") or "")
                    sub = [b for b in bars_py if not end_s or b["trade_date"] <= end_s]
                    return DataResult(dataset="daily_bars", source="test", endpoint="mock", requested_at=now_ts, records=sub)
                return DataResult(dataset=ds_name, source="test", endpoint="mock", requested_at=now_ts, records=[])

            as_of_ok = days[252].isoformat()
            res_ok = compute_py_factors(
                ("momentum_12_1",),
                [sym],
                as_of_ok,
                settings=settings,
                registry=reg,
                fetcher=_fetch,
            )
            self.assertAlmostEqual(res_ok.values["momentum_12_1"][sym].value, float(val_252), places=10)

            as_of_short = days[251].isoformat()
            res_short = compute_py_factors(
                ("momentum_12_1",),
                [sym],
                as_of_short,
                settings=settings,
                registry=reg,
                fetcher=_fetch,
            )
            self.assertIsNone(res_short.values["momentum_12_1"][sym].value)
            self.assertIn("253", res_short.values["momentum_12_1"][sym].missing_reason or "")

    def test_private_compute_panel_receives_full_panel_without_gap(self) -> None:
        from backtest.data_feed import HistoryCoverageReport, HistoryPanel
        from factors.registry import discover_factors
        from research.factor_lab import resolve_factor_column

        days = _make_weekdays(date(2024, 1, 2), 10)
        day_strs = [d.isoformat() for d in days]
        sym = "600519.SH"
        full_rows = [
            {
                "symbol": sym,
                "trade_date": td,
                "open": 10.0 + i,
                "high": 10.5 + i,
                "low": 9.5 + i,
                "close": 10.0 + i,
                "prev_close": 10.0 + max(0, i - 1),
                "volume": 1_000_000.0,
                "amount": (10.0 + i) * 1_000_000.0,
                "adj_factor": 1.0,
                "adj_close": 10.0 + i,
                "suspended": False,
            }
            for i, td in enumerate(day_strs)
        ]
        bars_df = pl.DataFrame(full_rows)
        # 模拟初池：裁掉前 5 天预热期，且中途第 7 天（index 7）掉出初池
        u_df = bars_df.filter(pl.col("trade_date").is_in([day_strs[5], day_strs[6], day_strs[8], day_strs[9]]))
        panel = HistoryPanel(
            bars_df=bars_df,
            events_df=pl.DataFrame(),
            trading_days=list(day_strs[5:]),
            all_loaded_days=list(day_strs),
            stock_metadata={},
            aux_tables={},
            coverage=HistoryCoverageReport(
                min_date=day_strs[0],
                max_date=day_strs[-1],
                trading_days_count=5,
                total_symbols=1,
                active_symbols_in_window=1,
                has_delisted_stocks=False,
                delisted_symbol_count=0,
                delisted_detection_method="none",
                aux_datasets_available=(),
                aux_datasets_missing=(),
                calendar_source="test",
                stock_names_source="test",
                price_limits_source="test",
            ),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            priv_dir = root / "factors"
            priv_dir.mkdir(parents=True, exist_ok=True)
            # 两参数 compute_panel(universe_df, panel)：基于完整连续 panel.bars_df 算 1 日复权收益率
            (priv_dir / "priv_ret1_full.py").write_text(
                "\n".join(
                    [
                        "from core.models import FactorValue",
                        "META = {",
                        "    'id': 'priv_ret1_full', 'name': '测试连续1日收益', 'version': '1.0.0',",
                        "    'visibility': 'private', 'required_datasets': ('daily_bars',),",
                        "    'required_fields': ('close', 'adj_factor'), 'warmup_days': 2,",
                        "    'depends_on': (), 'unit': 'ratio', 'description': 'test',",
                        "}",
                        "def compute(ctx, universe): return {}",
                        "def compute_panel(universe_df, panel):",
                        "    import polars as pl",
                        "    b = panel.bars_df.filter(~pl.col('suspended').fill_null(False)).sort(['symbol', 'trade_date'])",
                        "    b = b.with_columns((pl.col('close') * pl.col('adj_factor')).alias('_ac'))",
                        "    b = b.with_columns((pl.col('_ac') / pl.col('_ac').shift(1).over('symbol') - 1.0).alias('priv_ret1_full'))",
                        "    return universe_df.join(b.select(['symbol', 'trade_date', 'priv_ret1_full']), on=['symbol', 'trade_date'], how='left')",
                    ]
                ),
                encoding="utf-8",
            )
            # 旧单参数 compute_panel(universe_df) 向后兼容校验
            (priv_dir / "priv_legacy_onearg.py").write_text(
                "\n".join(
                    [
                        "META = {",
                        "    'id': 'priv_legacy_onearg', 'name': '测试单参兼容', 'version': '1.0.0',",
                        "    'visibility': 'private', 'required_datasets': ('daily_bars',),",
                        "    'required_fields': ('close',), 'warmup_days': 1,",
                        "    'depends_on': (), 'unit': 'ratio', 'description': 'test',",
                        "}",
                        "def compute(ctx, universe): return {}",
                        "def compute_panel(universe_df):",
                        "    import polars as pl",
                        "    return universe_df.with_columns((pl.col('close') * 2.0).alias('priv_legacy_onearg'))",
                    ]
                ),
                encoding="utf-8",
            )

            settings = _make_settings(root)
            reg = discover_factors(settings)

            out_full, warns_full = resolve_factor_column(settings, panel, u_df, "priv_ret1_full", factor_registry=reg)
            self.assertEqual(warns_full, [])
            vals = dict(out_full.select(["trade_date", "priv_ret1_full"]).iter_rows())
            # 起始首日 day_strs[5] 必须能用到预热期 day_strs[4]: 15/14 - 1
            self.assertAlmostEqual(vals[day_strs[5]], 15.0 / 14.0 - 1.0, places=10)
            # 跨过掉出初池的 day_strs[7]，day_strs[8] 必须仍是 18/17 - 1 而非错误跨档的 18/16 - 1
            self.assertAlmostEqual(vals[day_strs[8]], 18.0 / 17.0 - 1.0, places=10)

            out_leg, warns_leg = resolve_factor_column(settings, panel, u_df, "priv_legacy_onearg", factor_registry=reg)
            self.assertEqual(warns_leg, [])
            self.assertAlmostEqual(float(out_leg["priv_legacy_onearg"][0]), 30.0, places=10)

    def test_private_financial_factor_auto_attaches_prev_columns_and_runs_studies(self) -> None:
        from factors.registry import discover_factors
        from research.factor_lab import (
            UniverseSpec,
            _infer_attach_datasets_for_factor,
            build_standard_universe,
            resolve_factor_column,
            run_single_factor_study,
        )
        from research.multifactor_lab import (
            FactorComponentSpec,
            MultiFactorSpec,
            run_multifactor_study,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "priv_fin_ws"
            settings, all_syms, day_strs = _write_synthetic_full_workspace(root, n_days=180, seed=17)

            # 写入覆盖全样本窗口的多报告期 financial_events.parquet（两期以上，保证 prev_* 充分覆盖）
            aux_dir = root / "data" / "history" / "aux"
            fe_rows: list[dict] = []
            for idx, sym in enumerate(all_syms):
                base_dp = 10_000_000.0 + idx * 1_500_000.0
                base_roe = 8.0 + (idx % 10) * 1.5
                base_cash = 0.8 + (idx % 5) * 0.15
                periods = [
                    ("2022-09-30", "2022-10-25", "2022-10-26", 1.0, 0.0, 0.0),
                    ("2022-12-31", "2023-03-15", "2023-03-16", 1.15 + (idx % 7) * 0.04, 1.5 + (idx % 6) * 0.4, 0.12),
                    ("2023-03-31", "2023-04-20", "2023-04-21", 1.30 + (idx % 7) * 0.06, 2.5 + (idx % 6) * 0.6, 0.20),
                ]
                for rp, ann, eff, dp_mult, roe_add, cash_add in periods:
                    fe_rows.append(
                        {
                            "symbol": sym,
                            "report_period": rp,
                            "ann_date": ann,
                            "public_date": ann,
                            "effective_date": eff,
                            "ttm_effective_date": eff,
                            "deducted_profit_ttm": round(base_dp * dp_mult, 2),
                            "net_profit_attr_p_ttm": round(base_dp * dp_mult * 1.05, 2),
                            "revenue_ttm": round(base_dp * 8.0, 2),
                            "ocf_ttm": round(base_dp * dp_mult * (base_cash + cash_add), 2),
                            "equity_attr_p": round(base_dp * 10.0, 2),
                            "roe_ttm": round(base_roe + roe_add, 4),
                            "revenue_yoy": round(10.0 + roe_add * 2.0, 4),
                            "debt_to_assets": 42.0,
                            "earnings_cash_content_ttm": round(base_cash + cash_add, 4),
                        }
                    )
            pl.DataFrame(fe_rows).write_parquet(aux_dir / "financial_events.parquet")

            # 写入私人自定义因子（同时提供 compute_panel 与 FactorContext compute），仅声明 required_datasets=('financial_ttm',)
            priv_dir = root / "factors"
            priv_dir.mkdir(parents=True, exist_ok=True)
            (priv_dir / "priv_pead_roe_combo.py").write_text(
                "\n".join(
                    [
                        "from core.models import FactorValue",
                        "from factors.public._common import as_of_close_time",
                        "META = {",
                        "    'id': 'priv_pead_roe_combo',",
                        "    'name': '私人扣非与ROE边际加速',",
                        "    'version': '1.0.0',",
                        "    'visibility': 'private',",
                        "    'required_datasets': ('financial_ttm',),",
                        "    'required_fields': (",
                        "        'deducted_profit_ttm', 'prev_deducted_profit_ttm',",
                        "        'roe_ttm', 'prev_roe_ttm',",
                        "        'earnings_cash_content_ttm', 'prev_earnings_cash_content_ttm',",
                        "    ),",
                        "    'warmup_days': 1,",
                        "    'depends_on': (),",
                        "    'unit': 'ratio',",
                        "    'description': '基于原始本期与 prev_* 财务字段构建无偏边际改善复合分',",
                        "}",
                        "def compute(ctx, universe):",
                        "    as_of = as_of_close_time(ctx.as_of_date)",
                        "    out = {}",
                        "    for sym in universe:",
                        "        fin = ctx.financial_ttm(sym)",
                        "        if not fin:",
                        "            out[sym] = FactorValue(value=None, unit='ratio', as_of=as_of, missing_reason='缺财报')",
                        "            continue",
                        "        dp, pdp = fin.get('deducted_profit_ttm'), fin.get('prev_deducted_profit_ttm')",
                        "        roe, proe = fin.get('roe_ttm'), fin.get('prev_roe_ttm')",
                        "        if dp is None or pdp is None or abs(float(pdp)) <= 1e-9 or roe is None or proe is None:",
                        "            out[sym] = FactorValue(value=None, unit='ratio', as_of=as_of, missing_reason='缺上期原始列')",
                        "            continue",
                        "        val = (float(dp) - float(pdp)) / abs(float(pdp)) + (float(roe) - float(proe)) / 100.0",
                        "        out[sym] = FactorValue(value=val, unit='ratio', as_of=as_of)",
                        "    return out",
                        "def compute_panel(universe_df):",
                        "    import polars as pl",
                        "    needed = ('deducted_profit_ttm', 'prev_deducted_profit_ttm', 'roe_ttm', 'prev_roe_ttm', 'earnings_cash_content_ttm', 'prev_earnings_cash_content_ttm')",
                        "    for col in needed:",
                        "        if col not in universe_df.columns:",
                        "            raise KeyError(f'universe_df 缺少原始财务列: {col}')",
                        "    dp = pl.col('deducted_profit_ttm').cast(pl.Float64)",
                        "    pdp = pl.col('prev_deducted_profit_ttm').cast(pl.Float64)",
                        "    roe = pl.col('roe_ttm').cast(pl.Float64)",
                        "    proe = pl.col('prev_roe_ttm').cast(pl.Float64)",
                        "    valid = dp.is_not_null() & pdp.is_not_null() & (pdp.abs() > 1e-9) & roe.is_not_null() & proe.is_not_null()",
                        "    expr = pl.when(valid).then((dp - pdp) / pdp.abs() + (roe - proe) / 100.0).otherwise(None)",
                        "    return universe_df.with_columns(expr.alias('priv_pead_roe_combo'))",
                    ]
                ),
                encoding="utf-8",
            )
            # 再写一个仅通过 compute(ctx, universe) 回放的私人因子（无 compute_panel）与一个经 depends_on 间接依赖的因子
            (priv_dir / "priv_cash_delta_ctx.py").write_text(
                "\n".join(
                    [
                        "from core.models import FactorValue",
                        "from factors.public._common import as_of_close_time",
                        "META = {",
                        "    'id': 'priv_cash_delta_ctx',",
                        "    'name': '私人盈利现金含量边际变化(Context)',",
                        "    'version': '1.0.0',",
                        "    'visibility': 'private',",
                        "    'required_datasets': ('financial_ttm',),",
                        "    'required_fields': ('earnings_cash_content_ttm', 'prev_earnings_cash_content_ttm'),",
                        "    'warmup_days': 1,",
                        "    'depends_on': (),",
                        "    'unit': 'ratio',",
                        "    'description': '通过 FactorContext 读取 prev_earnings_cash_content_ttm',",
                        "}",
                        "def compute(ctx, universe):",
                        "    as_of = as_of_close_time(ctx.as_of_date)",
                        "    out = {}",
                        "    for sym in universe:",
                        "        fin = ctx.financial_ttm(sym)",
                        "        c = fin.get('earnings_cash_content_ttm') if fin else None",
                        "        pc = fin.get('prev_earnings_cash_content_ttm') if fin else None",
                        "        if c is None or pc is None:",
                        "            out[sym] = FactorValue(value=None, unit='ratio', as_of=as_of, missing_reason='缺现金含量')",
                        "        else:",
                        "            out[sym] = FactorValue(value=float(c) - float(pc), unit='ratio', as_of=as_of)",
                        "    return out",
                    ]
                ),
                encoding="utf-8",
            )
            (priv_dir / "priv_indirect_fin.py").write_text(
                "\n".join(
                    [
                        "from core.models import FactorValue",
                        "META = {",
                        "    'id': 'priv_indirect_fin',",
                        "    'name': '间接依赖财报因子',",
                        "    'version': '1.0.0',",
                        "    'visibility': 'private',",
                        "    'required_datasets': (),",
                        "    'required_fields': (),",
                        "    'warmup_days': 1,",
                        "    'depends_on': ('priv_pead_roe_combo',),",
                        "    'unit': 'ratio',",
                        "    'description': '间接依赖测试',",
                        "}",
                        "def compute(ctx, universe): return {}",
                    ]
                ),
                encoding="utf-8",
            )

            reg = discover_factors(settings)
            # 1) 锁死 _infer_attach_datasets_for_factor 映射：financial_ttm -> financial_events（含直接与传递依赖）
            inferred_direct = _infer_attach_datasets_for_factor(settings, "priv_pead_roe_combo", reg)
            self.assertIn("financial_events", inferred_direct)
            inferred_ctx = _infer_attach_datasets_for_factor(settings, "priv_cash_delta_ctx", reg)
            self.assertIn("financial_events", inferred_ctx)
            inferred_indirect = _infer_attach_datasets_for_factor(settings, "priv_indirect_fin", reg)
            self.assertIn("financial_events", inferred_indirect)

            eval_start = day_strs[40]
            train_end = day_strs[95]
            valid_end = day_strs[130]
            eval_end = day_strs[-1]
            u_spec = UniverseSpec(min_amount_mean_20d=0.0, min_float_mv=0.0, restatement_cooldown_days=0)

            # 2) 验证 build_standard_universe 自动挂载后 universe_df 直接可见全部本期与 prev_* 原始列
            hist_panel, u_df = build_standard_universe(
                settings,
                start_date=eval_start,
                end_date=eval_end,
                spec=u_spec,
                attach_datasets=inferred_direct,
            )
            for col in (
                "deducted_profit_ttm",
                "prev_deducted_profit_ttm",
                "revenue_yoy",
                "prev_revenue_yoy",
                "roe_ttm",
                "prev_roe_ttm",
                "earnings_cash_content_ttm",
                "prev_earnings_cash_content_ttm",
            ):
                self.assertIn(col, u_df.columns, msg=f"universe_df 缺少 {col}")
                self.assertGreater(u_df.filter(pl.col(col).is_not_null()).height, 0, msg=f"{col} 非空行数为 0")

            # 3) 验证纯 FactorContext 回放路径也能读到 prev_earnings_cash_content_ttm 且与 universe_df 面板差值误差 < 1e-9
            u_ctx, warns_ctx = resolve_factor_column(
                settings,
                hist_panel,
                u_df.filter(pl.col("trade_date") == day_strs[-1]),
                "priv_cash_delta_ctx",
                factor_registry=reg,
            )
            self.assertEqual(len(warns_ctx), 1)
            for row in u_ctx.select(
                ["symbol", "priv_cash_delta_ctx", "earnings_cash_content_ttm", "prev_earnings_cash_content_ttm"]
            ).iter_rows(named=True):
                expected = float(row["earnings_cash_content_ttm"]) - float(row["prev_earnings_cash_content_ttm"])
                self.assertLess(abs(float(row["priv_cash_delta_ctx"]) - expected), 1e-9)

            # 4) 不显式传 attach_datasets，直接跑通单因子研究（自动推断挂载 financial_events）
            sf_res = run_single_factor_study(
                settings,
                "priv_pead_roe_combo",
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                horizons=(5,),
                direction_horizon=5,
                embargo_days=5,
                universe_spec=u_spec,
                run_backtest=False,
                anchor_factors=(),
                style_factors=(),
            )
            self.assertEqual(sf_res.factor_id, "priv_pead_roe_combo")
            self.assertGreater(sf_res.raw_coverage_by_split["test"], 0.8)

            # 5) 不显式传 attach_datasets，直接跑通多因子研究（自动推断挂载 financial_events）
            mf_spec = MultiFactorSpec(
                scheme_id="mf_priv_fin_combo",
                name="私人原始财报复合多因子",
                stage="B",
                scoring_method="rank",
                components=(
                    FactorComponentSpec(factor_id="priv_pead_roe_combo", direction=1, weight=1.0, role="score"),
                    FactorComponentSpec(factor_id="turnover_mean_20d", direction=-1, weight=1.0, role="score"),
                ),
            )
            mf_res = run_multifactor_study(
                settings,
                mf_spec,
                start_date=eval_start,
                end_date=eval_end,
                train_end=train_end,
                valid_end=valid_end,
                horizons=(5,),
                primary_horizon=5,
                embargo_days=5,
                universe_spec=u_spec,
                top_n=5,
                buffer_size=10,
                max_per_industry=3,
                rebalance_freqs=(5,),
                run_backtest=False,
                save=False,
            )
            self.assertEqual(mf_res.scheme_id, "mf_priv_fin_combo")
            self.assertGreater(mf_res.coverage_by_split["test"], 0.8)


if __name__ == "__main__":
    unittest.main()
