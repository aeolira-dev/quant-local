"""A 股注册制新股无涨跌幅规则单元测试与端到端撮合验证。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import polars as pl

from backtest.data_feed import (
    _attach_price_limits,
    estimate_price_limits,
    ipo_no_limit_trading_days,
    load_history_panel,
)
from backtest.polars_kernel import build_kernel_market_data
from backtest.rust_bridge import KernelOrderSpec, run_orders_kernel
from core.config import Settings
from core.market import SHANGHAI
from ledger.account import FeeConfig


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _make_settings(root: Path) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return Settings(root=root, config={}, _credentials={})


def _make_weekdays(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _write_daily_and_adj(
    root: Path,
    daily_rows: list[dict],
    adj_rows: list[dict] | None = None,
) -> None:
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
    pl.DataFrame(adj_rows or [], schema=adj_schema).write_parquet(hist_dir / "adjustment_events.parquet")


class TestIpoNoLimitHelpers(unittest.TestCase):
    def test_ipo_no_limit_trading_days_all_boards_and_cutoffs(self) -> None:
        # 科创板：2019-07-22 起前 5 个交易日无涨跌幅限制
        self.assertEqual(ipo_no_limit_trading_days("688001.SH", "2019-07-22"), 5)
        self.assertEqual(ipo_no_limit_trading_days("689009.SH", "2020-10-29"), 5)
        self.assertEqual(ipo_no_limit_trading_days("688001.SH", "2019-07-21"), 0)

        # 创业板：2020-08-24 起前 5 个交易日无涨跌幅限制
        self.assertEqual(ipo_no_limit_trading_days("300866.SZ", "2020-08-24"), 5)
        self.assertEqual(ipo_no_limit_trading_days("301001.SZ", "2021-05-10"), 5)
        self.assertEqual(ipo_no_limit_trading_days("300865.SZ", "2020-08-23"), 0)

        # 主板（沪 60xxxx.SH / 深 00xxxx.SZ）：2023-04-10 全面注册制起前 5 个交易日无涨跌幅限制
        self.assertEqual(ipo_no_limit_trading_days("601083.SH", "2023-04-10"), 5)
        self.assertEqual(ipo_no_limit_trading_days("001366.SZ", "2023-04-10"), 5)
        self.assertEqual(ipo_no_limit_trading_days("601083.SH", "2023-04-07"), 0)
        self.assertEqual(ipo_no_limit_trading_days("001366.SZ", "2023-04-07"), 0)

        # 北交所：2021-11-15 起仅上市首日（1 个交易日）无涨跌幅限制
        self.assertEqual(ipo_no_limit_trading_days("920001.BJ", "2021-11-15"), 1)
        self.assertEqual(ipo_no_limit_trading_days("830001.BJ", "2022-03-01"), 1)
        self.assertEqual(ipo_no_limit_trading_days("830001.BJ", "2021-11-14"), 0)

        # 空值 / 空白 / 紧凑 8 位日期格式
        self.assertEqual(ipo_no_limit_trading_days("688001.SH", None), 0)
        self.assertEqual(ipo_no_limit_trading_days("688001.SH", "   "), 0)
        self.assertEqual(ipo_no_limit_trading_days("601083.SH", "20230410"), 5)

    def test_estimate_price_limits_ipo_window_and_boundaries(self) -> None:
        # 科创板：day 1 & day 5 -> (None, None)，day 6 -> 20%
        self.assertEqual(
            estimate_price_limits("688001.SH", 10.0, "2019-07-22", list_date="2019-07-22", trading_days_since_list=1),
            (None, None),
        )
        self.assertEqual(
            estimate_price_limits("688001.SH", 10.0, "2019-07-26", list_date="2019-07-22", trading_days_since_list=5),
            (None, None),
        )
        self.assertEqual(
            estimate_price_limits("688001.SH", 10.0, "2019-07-29", list_date="2019-07-22", trading_days_since_list=6),
            (12.0, 8.0),
        )

        # 创业板：注册制后 day 1..5 无涨跌停，day 6 恢复 20%；注册制前保持 10%
        self.assertEqual(
            estimate_price_limits("301001.SZ", 10.0, "2020-08-24", list_date="2020-08-24", trading_days_since_list=1),
            (None, None),
        )
        self.assertEqual(
            estimate_price_limits("301001.SZ", 10.0, "2020-08-28", list_date="2020-08-24", trading_days_since_list=5),
            (None, None),
        )
        self.assertEqual(
            estimate_price_limits("301001.SZ", 10.0, "2020-08-31", list_date="2020-08-24", trading_days_since_list=6),
            (12.0, 8.0),
        )
        self.assertEqual(
            estimate_price_limits("300865.SZ", 10.0, "2020-08-21", list_date="2020-08-21", trading_days_since_list=1),
            (11.0, 9.0),
        )

        # 主板：全面注册制后 day 1..5 无涨跌停，day 6 恢复 10%；注册制前保持 10%
        self.assertEqual(
            estimate_price_limits("601083.SH", 10.0, "2023-04-10", list_date="2023-04-10", trading_days_since_list=1),
            (None, None),
        )
        self.assertEqual(
            estimate_price_limits("001366.SZ", 10.0, "2023-04-14", list_date="2023-04-10", trading_days_since_list=5),
            (None, None),
        )
        self.assertEqual(
            estimate_price_limits("001366.SZ", 10.0, "2023-04-17", list_date="2023-04-10", trading_days_since_list=6),
            (11.0, 9.0),
        )
        self.assertEqual(
            estimate_price_limits("601083.SH", 10.0, "2023-04-07", list_date="2023-04-07", trading_days_since_list=1),
            (11.0, 9.0),
        )

        # 北交所：仅 day 1 无涨跌停，day 2 恢复 30%
        self.assertEqual(
            estimate_price_limits("920001.BJ", 10.0, "2021-11-15", list_date="2021-11-15", trading_days_since_list=1),
            (None, None),
        )
        self.assertEqual(
            estimate_price_limits("920001.BJ", 10.0, "2021-11-16", list_date="2021-11-15", trading_days_since_list=2),
            (13.0, 7.0),
        )

        # 未提供新参数或 trading_days_since_list <= 0 时保持向后兼容
        self.assertEqual(estimate_price_limits("688001.SH", 10.0, "2023-05-01"), (12.0, 8.0))
        self.assertEqual(
            estimate_price_limits("688001.SH", 10.0, "2019-07-19", list_date="2019-07-22", trading_days_since_list=0),
            (12.0, 8.0),
        )


class TestAttachPriceLimitsIpoRules(unittest.TestCase):
    def test_attach_price_limits_with_trading_calendar_all_boards(self) -> None:
        cal = [d.isoformat() for d in _make_weekdays(date(2023, 4, 10), 8)]
        # cal[0]=2023-04-10 (day 1) .. cal[4]=2023-04-14 (day 5), cal[5]=2023-04-17 (day 6)
        symbols = [
            "688100.SH",  # STAR reg
            "301100.SZ",  # ChiNext reg
            "603100.SH",  # Main SH reg
            "001300.SZ",  # Main SZ reg
            "920100.BJ",  # BSE reg (day 1 only)
            "600500.SH",  # Pre-reg Main
        ]
        rows = [
            {"symbol": sym, "trade_date": td, "prev_close": 10.0}
            for sym in symbols
            for td in cal[:6]
        ]
        bars_df = pl.DataFrame(rows)
        list_dates = {
            "688100.SH": cal[0],
            "301100.SZ": cal[0],
            "603100.SH": cal[0],
            "001300.SZ": cal[0],
            "920100.BJ": cal[0],
            "600500.SH": "2023-04-07",
        }

        out_df, src = _attach_price_limits(
            bars_df,
            None,
            set(),
            list_dates=list_dates,
            trading_calendar=cal,
        )
        self.assertEqual(src, "inferred_from_prev_close")
        lookup = {
            (r["symbol"], r["trade_date"]): (r["limit_up"], r["limit_down"])
            for r in out_df.iter_rows(named=True)
        }

        for sym, expected_day6 in (
            ("688100.SH", (12.0, 8.0)),
            ("301100.SZ", (12.0, 8.0)),
            ("603100.SH", (11.0, 9.0)),
            ("001300.SZ", (11.0, 9.0)),
        ):
            for idx in range(5):
                self.assertEqual(lookup[(sym, cal[idx])], (None, None), msg=f"{sym} day {idx + 1}")
            self.assertEqual(lookup[(sym, cal[5])], expected_day6, msg=f"{sym} day 6")

        # 北交所：仅 day 1 无涨跌停，day 2..6 为 30%
        self.assertEqual(lookup[("920100.BJ", cal[0])], (None, None))
        for idx in range(1, 6):
            self.assertEqual(lookup[("920100.BJ", cal[idx])], (13.0, 7.0), msg=f"BSE day {idx + 1}")

        # 核准制旧新股（2023-04-07 上市主板）：不受 5 日无涨跌停规则影响
        for idx in range(6):
            self.assertEqual(lookup[("600500.SH", cal[idx])], (11.0, 9.0))

    def test_attach_price_limits_mid_ipo_window_and_truncated_calendar(self) -> None:
        cal = [d.isoformat() for d in _make_weekdays(date(2023, 5, 8), 7)]
        # bars 仅从上市第 3 个交易日开始，但 trading_calendar 含完整上市日
        bars_df = pl.DataFrame(
            [{"symbol": "688200.SH", "trade_date": td, "prev_close": 20.0} for td in cal[2:6]]
            + [{"symbol": "603200.SH", "trade_date": td, "prev_close": 10.0} for td in cal[5:7]]
        )
        list_dates = {
            "688200.SH": cal[0],  # day 3,4,5 -> None; day 6 -> 20%
            "603200.SH": cal[5],  # 日历仅剩 2 天（<5），全部保持 None
        }
        out_df, _ = _attach_price_limits(
            bars_df,
            None,
            set(),
            list_dates=list_dates,
            trading_calendar=cal,
        )
        lookup = {
            (r["symbol"], r["trade_date"]): (r["limit_up"], r["limit_down"])
            for r in out_df.iter_rows(named=True)
        }
        for idx in (2, 3, 4):
            self.assertEqual(lookup[("688200.SH", cal[idx])], (None, None))
        self.assertEqual(lookup[("688200.SH", cal[5])], (24.0, 16.0))
        self.assertEqual(lookup[("603200.SH", cal[5])], (None, None))
        self.assertEqual(lookup[("603200.SH", cal[6])], (None, None))

    def test_attach_price_limits_without_trading_calendar_fallback_rank(self) -> None:
        days = [d.isoformat() for d in _make_weekdays(date(2023, 6, 5), 6)]
        # 故意打乱输入顺序，验证不依赖外部排序
        rows = [
            {"symbol": "603300.SH", "trade_date": days[5], "prev_close": 10.0},
            {"symbol": "603300.SH", "trade_date": days[1], "prev_close": 10.0},
            {"symbol": "603300.SH", "trade_date": days[0], "prev_close": 10.0},
            {"symbol": "603300.SH", "trade_date": days[4], "prev_close": 10.0},
            {"symbol": "603300.SH", "trade_date": days[2], "prev_close": 10.0},
            {"symbol": "603300.SH", "trade_date": days[3], "prev_close": 10.0},
            {"symbol": "920300.BJ", "trade_date": days[1], "prev_close": 10.0},
            {"symbol": "920300.BJ", "trade_date": days[0], "prev_close": 10.0},
        ]
        bars_df = pl.DataFrame(rows)
        out_df, _ = _attach_price_limits(
            bars_df,
            None,
            set(),
            list_dates={"603300.SH": days[0], "920300.BJ": days[0]},
            trading_calendar=None,
        )
        lookup = {
            (r["symbol"], r["trade_date"]): (r["limit_up"], r["limit_down"])
            for r in out_df.iter_rows(named=True)
        }
        for idx in range(5):
            self.assertEqual(lookup[("603300.SH", days[idx])], (None, None))
        self.assertEqual(lookup[("603300.SH", days[5])], (11.0, 9.0))
        self.assertEqual(lookup[("920300.BJ", days[0])], (None, None))
        self.assertEqual(lookup[("920300.BJ", days[1])], (13.0, 7.0))

    def test_attach_price_limits_aux_null_or_missing_stays_none_on_ipo_days(self) -> None:
        cal = [d.isoformat() for d in _make_weekdays(date(2023, 7, 3), 6)]
        bars_df = pl.DataFrame(
            [{"symbol": "688400.SH", "trade_date": td, "prev_close": 10.0} for td in cal]
        )
        # aux_price_limits 在 day 1 显式为 null、day 2..5 缺行、day 6 缺行（应回退 20%）
        aux_pl_df = pl.DataFrame(
            [
                {"symbol": "688400.SH", "trade_date": cal[0], "limit_up": None, "limit_down": None},
            ],
            schema={
                "symbol": pl.String,
                "trade_date": pl.String,
                "limit_up": pl.Float64,
                "limit_down": pl.Float64,
            },
        )
        out_df, src = _attach_price_limits(
            bars_df,
            aux_pl_df,
            set(),
            list_dates={"688400.SH": cal[0]},
            trading_calendar=cal,
        )
        self.assertEqual(src, "aux_price_limits")
        lookup = {
            (r["symbol"], r["trade_date"]): (r["limit_up"], r["limit_down"])
            for r in out_df.iter_rows(named=True)
        }
        for idx in range(5):
            self.assertEqual(lookup[("688400.SH", cal[idx])], (None, None), msg=f"day {idx + 1}")
        self.assertEqual(lookup[("688400.SH", cal[5])], (12.0, 8.0))

    def test_attach_price_limits_mature_post_reg_stock_predating_window_not_cleared(self) -> None:
        # 2020 年上市的注册制科创板/创业板/北交所成熟股，在 2024 年局部窗口/局部日历下不应被误判为新股无涨跌停
        cal_2024 = [d.isoformat() for d in _make_weekdays(date(2024, 1, 2), 6)]
        bars_df = pl.DataFrame(
            [
                {"symbol": sym, "trade_date": td, "prev_close": 10.0}
                for sym in ("688001.SH", "301001.SZ", "603001.SH", "920001.BJ")
                for td in cal_2024
            ]
        )
        list_dates = {
            "688001.SH": "2020-07-22",
            "301001.SZ": "2020-08-24",
            "603001.SH": "2023-04-10",
            "920001.BJ": "2021-11-15",
        }
        expected = {
            "688001.SH": (12.0, 8.0),
            "301001.SZ": (12.0, 8.0),
            "603001.SH": (11.0, 9.0),
            "920001.BJ": (13.0, 7.0),
        }

        # 路径 1：带局部 trading_calendar（list_date < cal_sorted[0]）
        out_cal, _ = _attach_price_limits(
            bars_df,
            None,
            set(),
            list_dates=list_dates,
            trading_calendar=cal_2024,
        )
        lookup_cal = {
            (r["symbol"], r["trade_date"]): (r["limit_up"], r["limit_down"])
            for r in out_cal.iter_rows(named=True)
        }
        for sym, exp in expected.items():
            for td in cal_2024:
                self.assertEqual(lookup_cal[(sym, td)], exp, msg=f"with calendar: {sym} {td}")

        # 路径 2：无 trading_calendar（bars_df 起始日晚于 list_date）
        out_nocal, _ = _attach_price_limits(
            bars_df,
            None,
            set(),
            list_dates=list_dates,
            trading_calendar=None,
        )
        lookup_nocal = {
            (r["symbol"], r["trade_date"]): (r["limit_up"], r["limit_down"])
            for r in out_nocal.iter_rows(named=True)
        }
        for sym, exp in expected.items():
            for td in cal_2024:
                self.assertEqual(lookup_nocal[(sym, td)], exp, msg=f"without calendar: {sym} {td}")


class TestEndToEndIpoMatchingAndIsolation(unittest.TestCase):
    def test_end_to_end_load_history_panel_and_run_orders_kernel_ipo_surge(self) -> None:
        with tempfile.TemporaryDirectory() as td_str:
            root = Path(td_str)
            settings = _make_settings(root)
            days = _make_weekdays(date(2023, 5, 8), 6)
            day_isos = [d.isoformat() for d in days]

            # 构造 4 只同日上市的注册制新股：
            # day 1 (idx=0): 收盘 10.0
            # day 2 (idx=1): 科创/创业/主板暴涨 +80% 至 18.0（无涨跌停应成交）；北交所暴涨 +30% 至 13.0（触及 30% 涨停应拒单）
            # day 3..5 (idx=2..4): 企稳 10.0
            # day 6 (idx=5): 科创/创业涨 +20% 至 12.0（触及 20% 涨停应拒单）；主板涨 +10% 至 11.0（触及 10% 涨停应拒单）
            price_paths = {
                "688999.SH": [10.0, 18.0, 10.0, 10.0, 10.0, 12.0],
                "301999.SZ": [10.0, 18.0, 10.0, 10.0, 10.0, 12.0],
                "603999.SH": [10.0, 18.0, 10.0, 10.0, 10.0, 11.0],
                "920999.BJ": [10.0, 13.0, 10.0, 10.0, 10.0, 10.5],
            }
            daily_rows: list[dict] = []
            for sym, closes in price_paths.items():
                for d, px in zip(days, closes):
                    daily_rows.append(
                        {
                            "thscode": sym,
                            "date_ms": _ms(d),
                            "open_price": px,
                            "high_price": px,
                            "low_price": px,
                            "close_price": px,
                            "volume": 100_000.0,
                            "turnover": px * 100_000.0,
                        }
                    )
            _write_daily_and_adj(root, daily_rows)

            aux_dir = root / "data" / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "symbol": sym,
                        "name": f"新股{sym[:6]}",
                        "industry": "测试行业",
                        "list_date": day_isos[0],
                        "delist_date": None,
                        "list_status": "L",
                    }
                    for sym in price_paths
                ]
            ).write_parquet(aux_dir / "stock_list_full.parquet")
            pl.DataFrame(
                [{"trade_date": iso, "is_open": 1} for iso in day_isos]
            ).write_parquet(aux_dir / "trade_cal.parquet")

            panel = load_history_panel(
                settings,
                start_date=day_isos[0],
                end_date=day_isos[-1],
                warmup_calendar_days=0,
            )

            # 校验告警文本准确反映注册制规则与核准制旧新股边界
            self.assertTrue(
                any("前 5 个交易日" in w and "北交所上市首日" in w and "+44%/-36%" in w for w in panel.coverage.coverage_warnings),
                msg=f"unexpected warnings: {panel.coverage.coverage_warnings}",
            )

            market, _, day_to_idx, sym_to_idx = build_kernel_market_data(panel, execution_price_mode="open")
            day2_idx = day_to_idx[day_isos[1]]
            day6_idx = day_to_idx[day_isos[5]]

            orders = [
                # day 2: 暴涨 +80% 的注册制三板应正常成交
                KernelOrderSpec(day_idx=day2_idx, sym_idx=sym_to_idx["688999.SH"], side="buy", shares=200, note="star_d2"),
                KernelOrderSpec(day_idx=day2_idx, sym_idx=sym_to_idx["301999.SZ"], side="buy", shares=100, note="chinext_d2"),
                KernelOrderSpec(day_idx=day2_idx, sym_idx=sym_to_idx["603999.SH"], side="buy", shares=100, note="main_d2"),
                # day 2: 北交所已恢复 30% 涨跌停，+30% 应被 LIMIT_UP 拒单
                KernelOrderSpec(day_idx=day2_idx, sym_idx=sym_to_idx["920999.BJ"], side="buy", shares=100, note="bse_d2"),
                # day 6: 科创/创业 20% 涨停、主板 10% 涨停，应被 LIMIT_UP 拒单
                KernelOrderSpec(day_idx=day6_idx, sym_idx=sym_to_idx["688999.SH"], side="buy", shares=200, note="star_d6"),
                KernelOrderSpec(day_idx=day6_idx, sym_idx=sym_to_idx["301999.SZ"], side="buy", shares=100, note="chinext_d6"),
                KernelOrderSpec(day_idx=day6_idx, sym_idx=sym_to_idx["603999.SH"], side="buy", shares=100, note="main_d6"),
            ]

            out = run_orders_kernel(
                market,
                orders,
                initial_cash_cents=10_000_000,
                fees=FeeConfig(),
            )
            by_note = {t.note: t for t in out.trades}

            for note in ("star_d2", "chinext_d2", "main_d2"):
                self.assertTrue(by_note[note].is_filled, msg=f"{note} should fill on IPO day 2: {by_note[note]}")
                self.assertIsNone(by_note[note].reject_code)

            for note in ("bse_d2", "star_d6", "chinext_d6", "main_d6"):
                self.assertFalse(by_note[note].is_filled, msg=f"{note} should be rejected: {by_note[note]}")
                self.assertEqual(by_note[note].reject_code, "LIMIT_UP_NO_BUY", msg=f"{note} rejection code")

    def test_zero_top_level_polars_and_pandas_import(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest; "
                    "from backtest.data_feed import ipo_no_limit_trading_days, estimate_price_limits; "
                    "assert ipo_no_limit_trading_days('688001.SH', '2019-07-22') == 5; "
                    "assert estimate_price_limits('688001.SH', 10.0, '2019-07-22', list_date='2019-07-22', trading_days_since_list=1) == (None, None); "
                    "assert 'polars' not in sys.modules, 'polars leaked at top-level import'; "
                    "assert 'pandas' not in sys.modules, 'pandas leaked at top-level import'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
