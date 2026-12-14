"""A 股 1:1 更名换码连续性、派生缓存 v2 失效升级与财报追溯重述 PIT 冷却期单元测试。"""

from __future__ import annotations

from datetime import date, datetime, time
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from backtest.data_feed import (
    _DERIVED_CACHE_VERSION,
    FutureDataLeakError,
    HistoryCoverageReport,
    HistoryPanel,
    PITMemoryFetcher,
    compute_global_backward_adjusted_bars,
    load_history_panel,
)
from backtest.symbol_continuity import (
    VERIFIED_SYMBOL_MIGRATIONS,
    SymbolMigrationRule,
    active_symbol_migrations,
    detect_financial_restatement_cooldowns,
    migrate_account_position,
)
from core.config import Settings
from core.market import SHANGHAI
from ledger.account import AccountState, FeeConfig, PositionState


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _make_settings(root: Path) -> Settings:
    for sub in ("factors", "strategies", "data", "runs", "accounts", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return Settings(root=root, config={}, _credentials={})


def _write_history(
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


def _build_300114_302132_fixture() -> tuple[list[dict], list[dict]]:
    """构造 300114.SZ -> 302132.SZ 跨 2025-02-17 的合成全链路样本（含非法时代重复行与除权事件）。"""
    pre_days = [
        (date(2025, 2, 11), 69.50, 70.00),
        (date(2025, 2, 12), 68.50, 69.00),  # 2025-02-12 触发每股 1.00 元现金分红（参考价 69.00）
        (date(2025, 2, 13), 69.20, 70.70),
        (date(2025, 2, 14), 71.00, 72.18),
    ]
    post_days = [
        (date(2025, 2, 17), 73.98, 68.01),
        (date(2025, 2, 18), 68.00, 64.02),
        (date(2025, 2, 19), 63.00, 65.90),
    ]
    daily_rows: list[dict] = []

    def _bar(sym: str, d: date, op: float, cl: float) -> dict:
        return {
            "thscode": sym,
            "date_ms": _ms(d),
            "open_price": op,
            "high_price": round(max(op, cl) * 1.02, 2),
            "low_price": round(min(op, cl) * 0.98, 2),
            "close_price": cl,
            "volume": 1_000_000.0,
            "turnover": round(cl * 1_000_000.0, 2),
        }

    # 真实历史库现象：2025-02-17 之前 300114.SZ 与 302132.SZ 同时存在重复行
    for d, op, cl in pre_days:
        daily_rows.append(_bar("300114.SZ", d, op, cl))
        daily_rows.append(_bar("302132.SZ", d, op, cl))
        daily_rows.append(_bar("600000.SH", d, 10.00, 10.10))

    # 2025-02-17 起只有 302132.SZ 合法；额外塞入一条非法 300114.SZ 行验证严格剔除
    for d, op, cl in post_days:
        daily_rows.append(_bar("302132.SZ", d, op, cl))
        daily_rows.append(_bar("600000.SH", d, 10.10, 10.20))
    daily_rows.append(_bar("300114.SZ", date(2025, 2, 17), 73.98, 68.01))

    # 真实历史库现象：2025-02-12 除权事件挂在新代码 302132.SZ 名下，但发生在更名前
    adj_rows = [
        {
            "thscode": "302132.SZ",
            "ex_date_ms": _ms(date(2025, 2, 12)),
            "dividend_per_share": 1.0,
            "per_share_bonus": 0.0,
            "allotment_ratio": 0.0,
            "allotment_price": 0.0,
        },
        {
            "thscode": "302132.SZ",
            "ex_date_ms": _ms(date(2025, 2, 18)),
            "dividend_per_share": 0.5,
            "per_share_bonus": 0.0,
            "allotment_ratio": 0.0,
            "allotment_price": 0.0,
        },
    ]
    return daily_rows, adj_rows


class TestTopLevelPolarsIsolation(unittest.TestCase):
    def test_import_backtest_and_symbol_continuity_zero_polars(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest, backtest.symbol_continuity, backtest.data_feed; "
                    "assert 'polars' not in sys.modules, 'polars leaked at top-level import'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestSymbolMigrationRulesAndAccountMigration(unittest.TestCase):
    def test_verified_rules_and_active_window_filter(self) -> None:
        self.assertEqual(len(VERIFIED_SYMBOL_MIGRATIONS), 3)
        triples = [(r.old_symbol, r.new_symbol, r.effective_date) for r in VERIFIED_SYMBOL_MIGRATIONS]
        self.assertEqual(
            triples,
            [
                ("000022.SZ", "001872.SZ", "2018-12-26"),
                ("000043.SZ", "001914.SZ", "2019-12-16"),
                ("300114.SZ", "302132.SZ", "2025-02-17"),
            ],
        )

        # 标准化与边界校验
        rule = SymbolMigrationRule("300114.sz", "302132.sz", "2025-02-17", "test")
        self.assertEqual(rule.old_symbol, "300114.SZ")
        self.assertEqual(rule.new_symbol, "302132.SZ")
        with self.assertRaises(ValueError):
            SymbolMigrationRule("300114.SZ", "300114.SZ", "2025-02-17")

        # 区间筛选含端点
        self.assertEqual(len(active_symbol_migrations("2018-12-26", "2019-12-16")), 2)
        self.assertEqual(
            [r.new_symbol for r in active_symbol_migrations("2025-02-17", "2025-02-17")],
            ["302132.SZ"],
        )
        self.assertEqual(active_symbol_migrations("2020-01-01", "2024-12-31"), [])

        # config.toml [[backtest.symbol_migrations]] 自定义换码扩展与去重
        from backtest.symbol_continuity import resolve_symbol_migrations

        class _DummySettings:
            def __init__(self, cfg):
                self.config = cfg

        merged = resolve_symbol_migrations(
            _DummySettings(
                {
                    "backtest": {
                        "symbol_migrations": [
                            {
                                "old_symbol": "600001.sh",
                                "new_symbol": "601999.sh",
                                "effective_date": "2024-06-03",
                                "note": "示例换码",
                            },
                            {
                                "old_symbol": "300114.SZ",
                                "new_symbol": "302132.SZ",
                                "effective_date": "2025-02-17",
                            },
                        ]
                    }
                }
            )
        )
        self.assertEqual(len(merged), 4)
        self.assertEqual(
            [r.new_symbol for r in active_symbol_migrations("2024-01-01", "2024-12-31", rules=merged)],
            ["601999.SH"],
        )

    def test_migrate_account_position_zero_fee_zero_cent_conservation(self) -> None:
        rule = VERIFIED_SYMBOL_MIGRATIONS[2]  # 300114.SZ -> 302132.SZ
        old_pos = PositionState(
            symbol="300114.SZ",
            total_shares=500,
            sellable_shares=400,
            locked_today_shares=100,
            cost_basis_cents=3_512_345,
            first_buy_day="2025-02-10",
            last_buy_day="2025-02-14",
        )
        other_pos = PositionState(
            symbol="600000.SH",
            total_shares=1000,
            sellable_shares=1000,
            locked_today_shares=0,
            cost_basis_cents=1_000_000,
            first_buy_day="2025-02-05",
            last_buy_day="2025-02-05",
        )
        state = AccountState(
            account_id="acc_1",
            strategy_id="strat_1",
            strategy_version="1.0.0",
            initial_cash_cents=10_000_000,
            cash_cents=5_487_655,
            realized_pnl_cents=12_300,
            fees=FeeConfig(),
            last_trading_day="2025-02-17",
            positions={"300114.SZ": old_pos, "600000.SH": other_pos},
            order_seq=7,
        )
        orig_peaks = {"300114.SZ": 73.50, "600000.SH": 10.50}
        orig_pending = {"300114.SZ": "跌停待卖", "600000.SH": "止损待卖"}

        new_state, record, new_peaks, new_pending = migrate_account_position(
            state,
            rule,
            peak_prices=orig_peaks,
            pending_sells=orig_pending,
        )

        # 不修改调用方输入（纯函数）
        self.assertIn("300114.SZ", state.positions)
        self.assertIn("300114.SZ", orig_peaks)
        self.assertIn("300114.SZ", orig_pending)

        # 0 费用、0 换手、0 已实现盈亏、整数分严格守恒
        self.assertEqual(new_state.cash_cents, state.cash_cents)
        self.assertEqual(new_state.realized_pnl_cents, state.realized_pnl_cents)
        self.assertEqual(new_state.order_seq, state.order_seq)
        self.assertNotIn("300114.SZ", new_state.positions)
        self.assertIn("302132.SZ", new_state.positions)
        self.assertEqual(new_state.positions["600000.SH"], other_pos)

        migrated = new_state.positions["302132.SZ"]
        self.assertEqual(migrated.symbol, "302132.SZ")
        self.assertEqual(migrated.total_shares, 500)
        self.assertEqual(migrated.sellable_shares, 400)
        self.assertEqual(migrated.locked_today_shares, 100)
        self.assertEqual(migrated.cost_basis_cents, 3_512_345)
        self.assertEqual(migrated.first_buy_day, "2025-02-10")
        self.assertEqual(migrated.last_buy_day, "2025-02-14")

        # peak_prices 与 pending_sells 完整迁移
        self.assertNotIn("300114.SZ", new_peaks)
        self.assertEqual(new_peaks["302132.SZ"], 73.50)
        self.assertEqual(new_peaks["600000.SH"], 10.50)
        self.assertNotIn("300114.SZ", new_pending)
        self.assertEqual(new_pending["302132.SZ"], "跌停待卖")
        self.assertEqual(new_pending["600000.SH"], "止损待卖")

        # 可审计迁移记录
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record["event_type"], "symbol_migration")
        self.assertEqual(record["old_symbol"], "300114.SZ")
        self.assertEqual(record["new_symbol"], "302132.SZ")
        self.assertEqual(record["effective_date"], "2025-02-17")
        self.assertEqual(record["total_shares"], 500)
        self.assertEqual(record["cost_basis_cents"], 3_512_345)
        self.assertEqual(record["fee_cents"], 0)
        self.assertEqual(record["net_cash_delta_cents"], 0)
        self.assertEqual(record["realized_pnl_delta_cents"], 0)
        self.assertTrue(record["peak_price_migrated"])
        self.assertTrue(record["pending_sell_migrated"])

        # 未持有旧代码时为纯空操作
        noop_state, noop_rec, noop_peaks, noop_pending = migrate_account_position(
            new_state,
            rule,
            peak_prices=new_peaks,
            pending_sells=new_pending,
        )
        self.assertIsNone(noop_rec)
        self.assertEqual(noop_state, new_state)
        self.assertEqual(noop_peaks, new_peaks)
        self.assertEqual(noop_pending, new_pending)


class TestSymbolContinuityBarsAndDerivedCacheV2(unittest.TestCase):
    def test_continuity_drops_invalid_aliases_and_preserves_seamless_adj_and_pct_change(self) -> None:
        daily_rows, adj_rows = _build_300114_302132_fixture()
        bars_df, ev_df = compute_global_backward_adjusted_bars(
            pl.DataFrame(daily_rows),
            pl.DataFrame(adj_rows),
            apply_symbol_continuity=True,
        )

        # 不应残留内部辅助列
        self.assertNotIn("_canonical_symbol", bars_df.columns)

        # 严格剔除非法时代别名行
        invalid_new = bars_df.filter((pl.col("symbol") == "302132.SZ") & (pl.col("trade_date") < "2025-02-17"))
        invalid_old = bars_df.filter((pl.col("symbol") == "300114.SZ") & (pl.col("trade_date") >= "2025-02-17"))
        self.assertEqual(invalid_new.height, 0)
        self.assertEqual(invalid_old.height, 0)

        rows_old = {r["trade_date"]: r for r in bars_df.filter(pl.col("symbol") == "300114.SZ").to_dicts()}
        rows_new = {r["trade_date"]: r for r in bars_df.filter(pl.col("symbol") == "302132.SZ").to_dicts()}
        self.assertEqual(sorted(rows_old.keys()), ["2025-02-11", "2025-02-12", "2025-02-13", "2025-02-14"])
        self.assertEqual(sorted(rows_new.keys()), ["2025-02-17", "2025-02-18", "2025-02-19"])

        # 2025-02-12 分红（原挂 302132.SZ）应正确映射至 300114.SZ 并在 2025-02-17 无缝延续至 302132.SZ
        expected_af_12 = 70.00 / (70.00 - 1.00)
        self.assertAlmostEqual(rows_old["2025-02-11"]["adj_factor"], 1.0, places=12)
        self.assertAlmostEqual(rows_old["2025-02-12"]["adj_factor"], expected_af_12, places=12)
        self.assertAlmostEqual(rows_old["2025-02-14"]["adj_factor"], expected_af_12, places=12)
        # 2025-02-17 跨换码日：adj_factor 无断崖、prev_close == 72.18、pct_change 精确衔接
        self.assertAlmostEqual(rows_new["2025-02-17"]["adj_factor"], expected_af_12, places=12)
        self.assertAlmostEqual(rows_new["2025-02-17"]["prev_close"], 72.18, places=12)
        expected_pct_17 = round(((68.01 / 72.18) - 1.0) * 100.0, 4)
        self.assertAlmostEqual(rows_new["2025-02-17"]["pct_change"], expected_pct_17, places=4)

        # 2025-02-18 换码后分红在原累积 adj_factor 基础上继续连乘
        expected_af_18 = expected_af_12 * (68.01 / (68.01 - 0.50))
        self.assertAlmostEqual(rows_new["2025-02-18"]["adj_factor"], expected_af_18, places=12)

        # mapped_events_df 保留事件发生日真实历史代码（2025-02-12 为 300114.SZ，2025-02-18 为 302132.SZ）
        ev_map = {r["effective_trade_date"]: r["symbol"] for r in ev_df.to_dicts()}
        self.assertEqual(ev_map, {"2025-02-12": "300114.SZ", "2025-02-18": "302132.SZ"})

        # 关闭 apply_symbol_continuity=False 保持原始未过滤行为
        raw_bars, _ = compute_global_backward_adjusted_bars(
            pl.DataFrame(daily_rows),
            pl.DataFrame(adj_rows),
            apply_symbol_continuity=False,
        )
        self.assertEqual(
            raw_bars.filter((pl.col("symbol") == "302132.SZ") & (pl.col("trade_date") < "2025-02-17")).height,
            4,
        )

    def test_derived_cache_v2_auto_invalidation_aux_filter_and_pit_stock_list(self) -> None:
        daily_rows, adj_rows = _build_300114_302132_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            settings = _make_settings(Path(tmp))
            _write_history(settings.root, daily_rows, adj_rows)
            aux_dir = settings.path("data") / "history" / "aux"
            aux_dir.mkdir(parents=True, exist_ok=True)

            # 写入含历史重复别名的 stock_list_full 与日期型 aux 表
            pl.DataFrame(
                [
                    {
                        "symbol": "300114.SZ",
                        "name": "中航电测",
                        "industry": "航空装备",
                        "list_date": "2010-08-27",
                        "delist_date": None,  # 故意留空，验证 PIT stock_list 仍按换码规则在 >=2025-02-17 剔除旧代码
                        "list_status": "L",
                    },
                    {
                        "symbol": "302132.SZ",
                        "name": "中航成飞",
                        "industry": "航空",
                        "list_date": "2010-08-27",
                        "delist_date": None,
                        "list_status": "L",
                    },
                    {
                        "symbol": "600000.SH",
                        "name": "浦发银行",
                        "industry": "银行",
                        "list_date": "1999-11-10",
                        "delist_date": None,
                        "list_status": "L",
                    },
                ]
            ).write_parquet(aux_dir / "stock_list_full.parquet")

            for ds_name, extra in (
                ("daily_metrics", {"total_mv": 1e10, "turnover_rate": 2.5}),
                ("price_limits", {"prev_close": 70.0, "limit_up": 84.0, "limit_down": 56.0}),
                ("stock_moneyflow", {"net_mf_amount": 5e6}),
                ("limit_pool", {"pool_type": "limit_up"}),
            ):
                pl.DataFrame(
                    [
                        {"symbol": "300114.SZ", "trade_date": "2025-02-14", **extra},
                        {"symbol": "302132.SZ", "trade_date": "2025-02-14", **extra},  # 非法未来别名
                        {"symbol": "300114.SZ", "trade_date": "2025-02-17", **extra},  # 非法退役旧码
                        {"symbol": "302132.SZ", "trade_date": "2025-02-17", **extra},
                    ]
                ).write_parquet(aux_dir / f"{ds_name}.parquet")

            # 预置旧版 v1 派生缓存，验证 load_history_panel 自动失效并升级重建为 v2
            cache_dir = settings.path("data") / "history" / "_derived" / "adjusted_daily"
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "meta.json").write_text(
                json.dumps({"version": 1, "fingerprint": [], "years": [], "all_trade_dates": [], "symbol_ranges": {}}),
                encoding="utf-8",
            )

            panel_cold = load_history_panel(
                settings,
                start_date="2025-02-12",
                end_date="2025-02-19",
                warmup_calendar_days=10,
                load_aux=("daily_metrics", "stock_moneyflow", "limit_pool"),
            )
            meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["version"], _DERIVED_CACHE_VERSION)
            self.assertGreaterEqual(meta["version"], 3)
            self.assertIn("continuity_rules", meta)

            # HistoryPanel.symbol_migrations 命中窗口内换码规则
            self.assertEqual(panel_cold.symbol_migrations, [VERIFIED_SYMBOL_MIGRATIONS[2]])

            # 四类日期型 aux 表均已剔除非时代别名行
            for ds_name in ("daily_metrics", "price_limits", "stock_moneyflow", "limit_pool"):
                df_aux = panel_cold.aux_tables[ds_name]
                pairs = sorted((r["symbol"], r["trade_date"]) for r in df_aux.select(["symbol", "trade_date"]).to_dicts())
                self.assertEqual(
                    pairs,
                    [("300114.SZ", "2025-02-14"), ("302132.SZ", "2025-02-17")],
                    msg=f"aux dataset {ds_name} leaked invalid alias rows: {pairs}",
                )

            # 二次加载命中 v2 缓存且逐行 bit-exact 一致
            scanned: list[str] = []
            orig_scan = pl.scan_parquet

            def spy_scan(source, *args, **kwargs):
                if isinstance(source, (list, tuple)):
                    scanned.extend(str(s) for s in source)
                else:
                    scanned.append(str(source))
                return orig_scan(source, *args, **kwargs)

            with patch("polars.scan_parquet", side_effect=spy_scan):
                panel_warm = load_history_panel(
                    settings,
                    start_date="2025-02-12",
                    end_date="2025-02-19",
                    warmup_calendar_days=10,
                    load_aux=("daily_metrics", "stock_moneyflow", "limit_pool"),
                )
            self.assertFalse(any("daily_k" in s for s in scanned), msg=str(scanned))
            self.assertEqual(panel_warm.bars_df.to_dicts(), panel_cold.bars_df.to_dicts())
            self.assertEqual(panel_warm.events_df.to_dicts(), panel_cold.events_df.to_dicts())
            self.assertEqual(panel_warm.symbol_migrations, panel_cold.symbol_migrations)
            self.assertEqual(panel_warm.coverage, panel_cold.coverage)

            # 单独请求 symbols=["302132.SZ"] 时，冷路径与缓存路径同样无缝衔接 prev_close 与 adj_factor
            (cache_dir / "meta.json").unlink()
            panel_single_cold = load_history_panel(
                settings,
                start_date="2025-02-17",
                end_date="2025-02-19",
                warmup_calendar_days=10,
                symbols=["302132.SZ"],
            )
            r17 = panel_single_cold.bars_df.filter(pl.col("trade_date") == "2025-02-17").to_dicts()[0]
            self.assertAlmostEqual(r17["prev_close"], 72.18, places=12)
            self.assertAlmostEqual(r17["adj_factor"], 70.00 / 69.00, places=12)

            # 非换码股票池或窗口不含生效日时 symbol_migrations 为空
            panel_other = load_history_panel(
                settings,
                start_date="2025-02-12",
                end_date="2025-02-19",
                symbols=["600000.SH"],
            )
            self.assertEqual(panel_other.symbol_migrations, [])
            panel_pre_only = load_history_panel(
                settings,
                start_date="2025-02-11",
                end_date="2025-02-14",
            )
            self.assertEqual(panel_pre_only.symbol_migrations, [])

            # apply_symbol_continuity=False 不读取且不覆写 v2 缓存
            panel_disabled = load_history_panel(
                settings,
                start_date="2025-02-12",
                end_date="2025-02-19",
                warmup_calendar_days=10,
                apply_symbol_continuity=False,
            )
            self.assertEqual(panel_disabled.symbol_migrations, [])
            self.assertGreater(
                panel_disabled.bars_df.filter(
                    (pl.col("symbol") == "302132.SZ") & (pl.col("trade_date") < "2025-02-17")
                ).height,
                0,
            )

            # PITMemoryFetcher._pit_stock_list_records 严格按生效日切换旧/新代码
            fetcher = PITMemoryFetcher(panel_warm)
            fetcher.set_clock("2025-02-14", "draft")
            sl_pre = {r["symbol"] for r in fetcher("stock_list").records}
            self.assertIn("300114.SZ", sl_pre)
            self.assertNotIn("302132.SZ", sl_pre)
            self.assertIn("600000.SH", sl_pre)

            fetcher.set_clock("2025-02-17", "draft")
            sl_post = {r["symbol"] for r in fetcher("stock_list").records}
            self.assertNotIn("300114.SZ", sl_post)
            self.assertIn("302132.SZ", sl_post)
            self.assertIn("600000.SH", sl_post)


class TestFinancialRestatementCooldownsAndPIT(unittest.TestCase):
    def _build_fin_events_fixture(self) -> pl.DataFrame:
        return pl.DataFrame(
            [
                # 000001.SZ 2023 年报：真实利润重述（1e8 -> 7e7），次交易日 2024-08-22 生效冷却
                {
                    "symbol": "000001.SZ",
                    "report_period": "2023-12-31",
                    "ann_date": "2024-04-20",
                    "public_date": "2024-04-20",
                    "effective_date": "2024-04-22",
                    "deducted_profit_ttm": 100_000_000.0,
                    "net_profit_attr_p_ttm": 120_000_000.0,
                    "revenue_ttm": 500_000_000.0,
                    "ocf_ttm": 80_000_000.0,
                    "equity_attr_p": 900_000_000.0,
                },
                {
                    "symbol": "000001.SZ",
                    "report_period": "2023-12-31",
                    "ann_date": "2024-08-21",
                    "public_date": "2024-08-21",
                    "effective_date": "2024-08-22",
                    "deducted_profit_ttm": 70_000_000.0,
                    "net_profit_attr_p_ttm": 120_000_000.0,
                    "revenue_ttm": 500_000_000.0,
                    "ocf_ttm": 80_000_000.0,
                    "equity_attr_p": 900_000_000.0,
                },
                # 000002.SZ 2023 年报：首次 null -> 非空补齐，绝不能误报为重述
                {
                    "symbol": "000002.SZ",
                    "report_period": "2023-12-31",
                    "ann_date": "2024-04-15",
                    "public_date": "2024-04-15",
                    "effective_date": "2024-04-16",
                    "deducted_profit_ttm": None,
                    "net_profit_attr_p_ttm": None,
                    "revenue_ttm": None,
                    "ocf_ttm": None,
                    "equity_attr_p": 600_000_000.0,
                },
                {
                    "symbol": "000002.SZ",
                    "report_period": "2023-12-31",
                    "ann_date": "2024-08-15",
                    "public_date": "2024-08-15",
                    "effective_date": "2024-08-16",
                    "deducted_profit_ttm": 50_000_000.0,
                    "net_profit_attr_p_ttm": 55_000_000.0,
                    "revenue_ttm": 300_000_000.0,
                    "ocf_ttm": 40_000_000.0,
                    "equity_attr_p": 600_000_000.0,
                },
                # 000003.SZ：微小浮点噪声（<= rel_tol）不触发重述；且 value -> null 不触发
                {
                    "symbol": "000003.SZ",
                    "report_period": "2023-12-31",
                    "ann_date": "2024-04-10",
                    "public_date": "2024-04-10",
                    "effective_date": "2024-04-11",
                    "deducted_profit_ttm": 100_000_000.0,
                    "net_profit_attr_p_ttm": 100_000_000.0,
                    "revenue_ttm": 200_000_000.0,
                    "ocf_ttm": 30_000_000.0,
                    "equity_attr_p": 400_000_000.0,
                },
                {
                    "symbol": "000003.SZ",
                    "report_period": "2023-12-31",
                    "ann_date": "2024-06-10",
                    "public_date": "2024-06-10",
                    "effective_date": "2024-06-11",
                    "deducted_profit_ttm": 100_000_010.0,  # 相对差 1e-7 <= 1e-6
                    "net_profit_attr_p_ttm": None,
                    "revenue_ttm": 200_000_000.0,
                    "ocf_ttm": 30_000_000.0,
                    "equity_attr_p": 400_000_000.0,
                },
                # 000004.SZ：三期公告（值 -> null -> 变更值）且输入 effective_date <= ann_date 时强制次日生效（零前视）
                {
                    "symbol": "000004.SZ",
                    "report_period": "2023-06-30",
                    "ann_date": "2023-08-25",
                    "public_date": "2023-08-25",
                    "effective_date": "2023-08-28",
                    "deducted_profit_ttm": 40_000_000.0,
                    "net_profit_attr_p_ttm": 42_000_000.0,
                    "revenue_ttm": 150_000_000.0,
                    "ocf_ttm": 20_000_000.0,
                    "equity_attr_p": 300_000_000.0,
                },
                {
                    "symbol": "000004.SZ",
                    "report_period": "2023-06-30",
                    "ann_date": "2023-10-10",
                    "public_date": "2023-10-10",
                    "effective_date": "2023-10-11",
                    "deducted_profit_ttm": None,
                    "net_profit_attr_p_ttm": 42_000_000.0,
                    "revenue_ttm": 150_000_000.0,
                    "ocf_ttm": 20_000_000.0,
                    "equity_attr_p": 300_000_000.0,
                },
                {
                    "symbol": "000004.SZ",
                    "report_period": "2023-06-30",
                    "ann_date": "2024-04-28",
                    "public_date": "2024-04-28",
                    "effective_date": "2024-04-28",  # 非法等于 ann_date，必须自动顺延至 2024-04-29
                    "deducted_profit_ttm": 25_000_000.0,
                    "net_profit_attr_p_ttm": 42_000_000.0,
                    "revenue_ttm": 150_000_000.0,
                    "ocf_ttm": 20_000_000.0,
                    "equity_attr_p": 300_000_000.0,
                },
            ]
        )

    def test_detect_restatement_cooldowns_precision_and_zero_lookahead(self) -> None:
        fe = self._build_fin_events_fixture()
        cd_df = detect_financial_restatement_cooldowns(fe, cooldown_days=180)
        self.assertEqual(
            cd_df.columns,
            ["symbol", "report_period", "orig_ann_date", "restatement_ann_date", "cooldown_start", "cooldown_end"],
        )
        rows = cd_df.to_dicts()
        self.assertEqual(len(rows), 2)

        r1, r4 = rows[0], rows[1]
        self.assertEqual(r1["symbol"], "000001.SZ")
        self.assertEqual(r1["report_period"], "2023-12-31")
        self.assertEqual(r1["orig_ann_date"], "2024-04-20")
        self.assertEqual(r1["restatement_ann_date"], "2024-08-21")
        self.assertEqual(r1["cooldown_start"], "2024-08-22")
        self.assertEqual(r1["cooldown_end"], "2025-02-17")  # 2024-08-21 + 180d
        self.assertGreater(r1["cooldown_start"], r1["restatement_ann_date"])

        self.assertEqual(r4["symbol"], "000004.SZ")
        self.assertEqual(r4["orig_ann_date"], "2023-08-25")
        self.assertEqual(r4["restatement_ann_date"], "2024-04-28")
        self.assertEqual(r4["cooldown_start"], "2024-04-29")  # 强制 > restatement_ann_date
        self.assertEqual(r4["cooldown_end"], "2024-10-25")  # 2024-04-28 + 180d
        self.assertGreater(r4["cooldown_start"], r4["restatement_ann_date"])

        # cooldown_days <= 0 或空输入返回带完整 schema 的空表
        empty_zero = detect_financial_restatement_cooldowns(fe, cooldown_days=0)
        self.assertEqual(empty_zero.height, 0)
        self.assertEqual(empty_zero.columns, cd_df.columns)
        empty_none = detect_financial_restatement_cooldowns(None, cooldown_days=180)
        self.assertEqual(empty_none.height, 0)
        self.assertEqual(empty_none.columns, cd_df.columns)

    def test_pit_fetcher_restatement_cooldown_boundaries_and_future_leak_error(self) -> None:
        fe = self._build_fin_events_fixture()
        bars_df = pl.DataFrame(
            [
                {
                    "symbol": "000001.SZ",
                    "trade_date": td,
                    "open": 10.0,
                    "high": 10.2,
                    "low": 9.8,
                    "close": 10.0,
                    "prev_close": 10.0,
                    "volume": 100_000.0,
                    "amount": 1_000_000.0,
                    "pct_change": 0.0,
                    "adj_factor": 1.0,
                    "limit_up": 11.0,
                    "limit_down": 9.0,
                    "suspended": False,
                }
                for td in ("2024-08-20", "2024-08-21", "2024-08-22", "2024-12-01", "2025-02-17", "2025-02-18")
            ]
        )
        cov = HistoryCoverageReport(
            min_date="2024-08-20",
            max_date="2025-02-18",
            trading_days_count=6,
            total_symbols=1,
            active_symbols_in_window=1,
            has_delisted_stocks=False,
            delisted_symbol_count=0,
            delisted_detection_method="test",
            aux_datasets_available=("financial_events",),
            aux_datasets_missing=(),
            calendar_source="test",
            stock_names_source="none",
            price_limits_source="test",
        )
        panel = HistoryPanel(
            bars_df=bars_df,
            events_df=pl.DataFrame(),
            trading_days=["2024-08-20", "2024-08-21", "2024-08-22", "2024-12-01", "2025-02-17", "2025-02-18"],
            all_loaded_days=["2024-08-20", "2024-08-21", "2024-08-22", "2024-12-01", "2025-02-17", "2025-02-18"],
            stock_metadata={},
            aux_tables={"financial_events": fe},
            coverage=cov,
        )
        fetcher = PITMemoryFetcher(panel)

        # 严格 PIT 边界：重述公告前与公告当日均不处于冷却期
        fetcher.set_clock("2024-08-20", "draft")
        self.assertFalse(fetcher.is_in_financial_restatement_cooldown("000001.SZ", cooldown_days=180))

        # 禁止查询晚于 current_date 的未来日期
        with self.assertRaises(FutureDataLeakError):
            fetcher.is_in_financial_restatement_cooldown("000001.SZ", "2024-08-22", cooldown_days=180)
        self.assertEqual(fetcher.future_leak_attempts, 1)

        fetcher.set_clock("2024-08-21", "draft")
        self.assertFalse(fetcher.is_in_financial_restatement_cooldown("000001.SZ", "2024-08-21", cooldown_days=180))

        # 次交易日（cooldown_start）进入冷却期
        fetcher.set_clock("2024-08-22", "draft")
        self.assertTrue(fetcher.is_in_financial_restatement_cooldown("000001.SZ", cooldown_days=180))
        self.assertFalse(fetcher.is_in_financial_restatement_cooldown("000002.SZ", cooldown_days=180))
        self.assertFalse(fetcher.is_in_financial_restatement_cooldown("000003.SZ", cooldown_days=180))
        self.assertFalse(fetcher.is_in_financial_restatement_cooldown("000001.SZ", cooldown_days=0))

        # 冷却末日（含边界）仍在冷却期内，次日解除
        fetcher.set_clock("2025-02-17", "draft")
        self.assertTrue(fetcher.is_in_financial_restatement_cooldown("000001.SZ", "2025-02-17", cooldown_days=180))
        fetcher.set_clock("2025-02-18", "draft")
        self.assertFalse(fetcher.is_in_financial_restatement_cooldown("000001.SZ", "2025-02-18", cooldown_days=180))

        # 非严格模式下记录未来泄漏尝试并返回 False
        non_strict = PITMemoryFetcher(panel, strict_future_error=False)
        non_strict.set_clock("2024-08-20", "draft")
        self.assertFalse(non_strict.is_in_financial_restatement_cooldown("000001.SZ", "2024-08-22", cooldown_days=180))
        self.assertEqual(non_strict.future_leak_attempts, 1)


if __name__ == "__main__":
    unittest.main()
