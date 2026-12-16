"""扩展辅助表（股东 5 表 + 资金交易 5 表）增量回填、PIT 查询、体检门禁与云端分钟线归档单测。"""

from __future__ import annotations

from datetime import date, datetime, time
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from backtest import (
    PITMemoryFetcher,
    archive_minute_bars_to_gdrive,
    audit_history_quality,
    audit_minute_month_parquet,
    backfill_aux_datasets,
    export_cloud_archive,
    list_available_minute_months,
    load_history_panel,
)
from core.config import Settings
from core.market import SHANGHAI
from core.models import DataResult
from data.history import update_history
from data.tushare import _map_tushare_error
from entry import init_workspace
from entry.cli import main as cli_main


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _setup_ws_with_history(root: Path, *, days: list[date], symbols: tuple[str, ...] = ("600519.SH", "000001.SZ")) -> Settings:
    init_workspace(root)
    settings = Settings(root=root, config={}, _credentials={})
    src_dir = root / "_src"
    src_dir.mkdir(parents=True, exist_ok=True)

    dk_rows = [
        {
            "thscode": sym,
            "currency": "CNY",
            "interval": "1d",
            "adjusted": "none",
            "date_ms": _ms(d),
            "open_price": 10.0,
            "high_price": 10.5,
            "low_price": 9.8,
            "close_price": 10.2,
            "volume": 1000.0,
            "turnover": 10100.0,
        }
        for d in days
        for sym in symbols
    ]
    adj_rows: list[dict] = []
    pl.DataFrame(dk_rows).write_parquet(src_dir / "dk.parquet")
    pl.DataFrame(
        adj_rows,
        schema={
            "thscode": pl.String,
            "ex_date_ms": pl.Int64,
            "dividend_per_share": pl.Float64,
            "per_share_bonus": pl.Float64,
            "allotment_ratio": pl.Float64,
            "allotment_price": pl.Float64,
        },
    ).write_parquet(src_dir / "adj.parquet")

    update_history(
        settings,
        download=lambda k, d: d.write_bytes((src_dir / ("dk.parquet" if k == "daily-k" else "adj.parquet")).read_bytes()),
        now=datetime(2026, 6, 30, 16, 5, tzinfo=SHANGHAI),
    )

    aux = settings.path("data") / "history" / "aux"
    aux.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"trade_date": [d.isoformat() for d in days], "is_open": [1] * len(days)},
        schema={"trade_date": pl.String, "is_open": pl.Int8},
    ).write_parquet(aux / "trade_cal.parquet")
    pl.DataFrame(
        [
            {"symbol": sym, "name": f"样本{idx}", "industry": "金融", "list_date": "2010-01-01", "delist_date": None, "list_status": "L"}
            for idx, sym in enumerate(symbols)
        ],
        schema={
            "symbol": pl.String,
            "name": pl.String,
            "industry": pl.String,
            "list_date": pl.String,
            "delist_date": pl.String,
            "list_status": pl.String,
        },
    ).write_parquet(aux / "stock_list_full.parquet")
    dm_by_yr: dict[int, list[dict]] = {}
    for d in days:
        for sym in symbols:
            dm_by_yr.setdefault(d.year, []).append(
                {
                    "symbol": sym,
                    "trade_date": d.isoformat(),
                    "turnover_rate": 1.2,
                    "volume_ratio": 1.0,
                    "pe_ttm": 10.0,
                    "pb": 1.2,
                    "total_mv": 1e10,
                    "float_mv": 5e9,
                    "total_share": 1e9,
                    "float_share": 5e8,
                }
            )
    dm_dir = aux / "daily_metrics"
    dm_dir.mkdir(parents=True, exist_ok=True)
    for yr, rows in dm_by_yr.items():
        pl.DataFrame(rows).write_parquet(dm_dir / f"year={yr}.parquet")
    return settings


class BackfillExtAndMinuteArchiveTests(unittest.TestCase):
    def test_zero_top_level_polars_and_baostock(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, backtest, backtest.backfill, backtest.backfill_ext, "
                    "backtest.archive, backtest.minute_archive, backtest.data_feed, entry; "
                    "assert 'polars' not in sys.modules; assert 'baostock' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_shareholder_and_capital_ext_backfill_pit_and_audit(self) -> None:
        days = [date(2024, 8, 16), date(2024, 8, 19)]
        now_dt = datetime(2024, 8, 20, 16, 0, tzinfo=SHANGHAI)

        with tempfile.TemporaryDirectory() as tmp:
            settings = _setup_ws_with_history(Path(tmp) / "ws", days=days)

            def fake_fetcher(ds: str, _s: Settings, **kw) -> DataResult:
                if ds == "stk_holdernumber":
                    return DataResult(
                        dataset=ds,
                        source="tushare",
                        endpoint=ds,
                        requested_at=now_dt,
                        records=[
                            {"ts_code": "600519.SH", "ann_date": "20240715", "end_date": "20240630", "holder_num": 100000},
                            {"ts_code": "600519.SH", "ann_date": "20240815", "end_date": "20240810", "holder_num": 90000},
                            # 2024-08-19 当日公告：在 08-19 必须被 PIT 拦截，08-16 更不可见
                            {"ts_code": "600519.SH", "ann_date": "20240819", "end_date": "20240815", "holder_num": 80000},
                            # 空 holder_num 绝不填零
                            {"ts_code": "000001.SZ", "ann_date": "20240815", "end_date": "20240810", "holder_num": None},
                        ],
                    )
                if ds in ("top10_floatholders", "top10_holders"):
                    sc = kw.get("scope", "float")
                    period = kw.get("period")
                    if period == "20240630":
                        recs = [
                            {"ts_code": "600519.SH", "ann_date": "20240818", "end_date": "20240630", "holder_name": "甲", "hold_amount": 1000.0, "hold_ratio": 10.0, "hold_float_ratio": 12.0 if sc == "float" else None, "hold_change": 100.0},
                            {"ts_code": "600519.SH", "ann_date": "20240818", "end_date": "20240630", "holder_name": "乙", "hold_amount": 500.0, "hold_ratio": 5.0, "hold_float_ratio": 6.0 if sc == "float" else None, "hold_change": None},
                            # 同批重复姓名去重
                            {"ts_code": "600519.SH", "ann_date": "20240818", "end_date": "20240630", "holder_name": "乙", "hold_amount": 600.0, "hold_ratio": 6.0, "hold_float_ratio": 7.0 if sc == "float" else None, "hold_change": None},
                        ]
                    elif period == "20240331":
                        recs = [
                            {"ts_code": "600519.SH", "ann_date": "20240425", "end_date": "20240331", "holder_name": "甲", "hold_amount": 900.0, "hold_ratio": 9.0, "hold_float_ratio": 15.0 if sc == "float" else None, "hold_change": 0.0},
                        ]
                    else:
                        recs = []
                    return DataResult(dataset=ds, source="tushare", endpoint=ds, requested_at=now_dt, records=recs)
                if ds == "stk_holdertrade":
                    return DataResult(
                        dataset=ds,
                        source="tushare",
                        endpoint=ds,
                        requested_at=now_dt,
                        records=[
                            {"ts_code": "600519.SH", "ann_date": "20240810", "holder_name": "高管A", "in_de": "IN", "change_vol": 10000.0, "change_ratio": 0.5},
                            {"ts_code": "600519.SH", "ann_date": "20240810", "holder_name": "高管B", "in_de": "DE", "change_vol": 4000.0, "change_ratio": 0.2},
                            {"ts_code": "600519.SH", "ann_date": "20240819", "holder_name": "未来增持", "in_de": "IN", "change_vol": 99999.0, "change_ratio": 5.0},
                        ],
                    )
                if ds == "pledge_stat":
                    ed = kw.get("end_date")
                    if ed == "2024-08-09":  # effective_date = 2024-08-14 <= 08-16 & 08-19
                        recs = [{"ts_code": "000001.SZ", "end_date": "20240809", "pledge_count": 3, "unrest_pledge": 10.0, "rest_pledge": 5.0, "total_share": 1000.0, "pledge_ratio": 1.5}]
                    elif ed == "2024-08-16":  # effective_date = 2024-08-21 > 08-19 -> 不得在 08-19 泄露
                        recs = [{"ts_code": "000001.SZ", "end_date": "20240816", "pledge_count": 9, "unrest_pledge": 50.0, "rest_pledge": 0.0, "total_share": 1000.0, "pledge_ratio": 5.0}]
                    else:
                        recs = []
                    return DataResult(dataset=ds, source="tushare", endpoint=ds, requested_at=now_dt, records=recs)
                if ds == "share_float_raw":
                    return DataResult(
                        dataset=ds,
                        source="tushare",
                        endpoint="share_float",
                        requested_at=now_dt,
                        records=[
                            {"ts_code": "600519.SH", "ann_date": "20240801", "float_date": "20240901", "holder_name": "股东1", "share_type": "首发", "float_share": 1000000.0, "float_ratio": 1.0},
                            # 同一股东更新公告日在 08-19（在 08-16 与 08-19 均尚未生效）
                            {"ts_code": "600519.SH", "ann_date": "20240819", "float_date": "20240901", "holder_name": "股东1", "share_type": "首发修订", "float_share": 2000000.0, "float_ratio": 2.0},
                        ],
                    )
                if ds == "northbound_flow":
                    return DataResult(
                        dataset=ds,
                        source="eastmoney",
                        endpoint="em",
                        requested_at=now_dt,
                        records=[
                            {"trade_date": "2024-08-16", "disclosure_era": "net_buy", "sh_net_buy": 1e9, "sz_net_buy": -2e8, "total_net_buy": 8e8, "sh_turnover": 5e10, "sz_turnover": 4e10, "total_turnover": 9e10},
                            {"trade_date": "2024-08-19", "disclosure_era": "turnover", "sh_net_buy": 999.0, "sz_net_buy": None, "total_net_buy": None, "sh_turnover": 6e10, "sz_turnover": 5e10, "total_turnover": 1.1e11},
                        ],
                    )
                if ds == "southbound_flow":
                    return DataResult(
                        dataset=ds,
                        source="eastmoney",
                        endpoint="em",
                        requested_at=now_dt,
                        records=[
                            {"trade_date": "2024-08-16", "sh_net_buy": 5e8, "sz_net_buy": 3e8, "total_net_buy": 8e8, "sh_turnover": 1e10, "sz_turnover": 8e9, "total_turnover": 1.8e10},
                            {"trade_date": "2024-08-19", "sh_net_buy": 4e8, "sz_net_buy": 2e8, "total_net_buy": 6e8, "sh_turnover": 1.1e10, "sz_turnover": 9e9, "total_turnover": 2.0e10},
                        ],
                    )
                if ds == "dragon_tiger":
                    td = kw["trade_date"]
                    return DataResult(
                        dataset=ds,
                        source="tushare",
                        endpoint="top_list+top_inst",
                        requested_at=now_dt,
                        records=[
                            {
                                "symbol": "000001.SZ",
                                "name": "平安银行",
                                "trade_date": td,
                                "reason": "涨幅偏离",
                                "close": 10.2,
                                "pct_change": 10.0,
                                "billboard_amount": 1e8,
                                "amount": 5e8,
                                "seat_count": 1,
                                "inst_seat_count": 1,
                                "inst_buy_amount": 5e7,
                                "inst_sell_amount": 0.0,
                                "inst_net_amount": 5e7,
                                "seats": [{"seat_name": "机构专用", "side": "buy", "rank": 1, "buy_amount": 5e7, "sell_amount": 0.0, "net_amount": 5e7, "buy_ratio_pct": 10.0, "sell_ratio_pct": None, "is_institution": True}],
                            },
                            # 同股同日第二条上榜原因，不得被去重覆盖
                            {
                                "symbol": "000001.SZ",
                                "name": "平安银行",
                                "trade_date": td,
                                "reason": "三日累计",
                                "close": 10.2,
                                "pct_change": 10.0,
                                "billboard_amount": 2e8,
                                "amount": 5e8,
                                "seat_count": 0,
                                "inst_seat_count": 0,
                                "inst_buy_amount": 0.0,
                                "inst_sell_amount": 0.0,
                                "inst_net_amount": 0.0,
                                "seats": [],
                            },
                        ],
                    )
                if ds == "margin_trading":
                    td = kw["trade_date"]
                    return DataResult(
                        dataset=ds,
                        source="tushare",
                        endpoint="margin_detail",
                        requested_at=now_dt,
                        records=[
                            {"symbol": "600519.SH", "name": None, "trade_date": td, "financing_balance": 1e8, "financing_buy": 2e7, "financing_repay": 1e7, "financing_net_buy": 1e7, "short_balance": 1e6, "short_volume": 100000.0, "margin_total_balance": 1.01e8, "financing_mv_ratio_pct": None}
                        ],
                    )
                if ds == "block_trades":
                    td = kw["trade_date"]
                    return DataResult(
                        dataset=ds,
                        source="eastmoney",
                        endpoint="em",
                        requested_at=now_dt,
                        records=[
                            {"symbol": "600519.SH", "name": "贵州茅台", "trade_date": td, "deal_price": 10.0, "close": 10.2, "premium_pct": -1.96, "volume": 100000.0, "amount": 1e6, "buyer_seat": "机构A", "seller_seat": "机构B"},
                            {"symbol": "600519.SH", "name": "贵州茅台", "trade_date": td, "deal_price": 9.9, "close": 10.2, "premium_pct": -2.94, "volume": 50000.0, "amount": 495000.0, "buyer_seat": "营业部C", "seller_seat": "营业部D"},
                        ],
                    )
                raise AssertionError(f"unexpected dataset: {ds}")

            all_10 = [
                "shareholder_count",
                "top10_holders",
                "holder_trade",
                "equity_pledge",
                "share_float",
                "northbound_flow",
                "southbound_flow",
                "dragon_tiger",
                "margin_trading",
                "block_trades",
            ]
            res = backfill_aux_datasets(
                settings,
                all_10,
                "2024-08-16",
                "2024-08-19",
                fetcher=fake_fetcher,
            )
            self.assertEqual(set(res.keys()), set(all_10))

            # 验证本地补齐占流通市值比 (1e8 / 5e9 * 100 = 2.0%) 与股票名称
            aux = settings.path("data") / "history" / "aux"
            mt_df = pl.read_parquet(aux / "margin_trading" / "year=2024.parquet")
            self.assertAlmostEqual(mt_df["financing_mv_ratio_pct"][0], 2.0, places=4)
            self.assertEqual(mt_df["name"][0], "样本0")

            # 验证北向 2024-08-19 强制置 None 清洗
            nb_df = pl.read_parquet(aux / "northbound_flow.parquet").sort("trade_date")
            r_19 = nb_df.filter(pl.col("trade_date") == "2024-08-19").to_dicts()[0]
            self.assertEqual(r_19["disclosure_era"], "turnover")
            self.assertIsNone(r_19["sh_net_buy"])

            # 全库体检必须通过 (stop=0)
            audit_ok = audit_history_quality(settings, write_report=True)
            self.assertTrue(audit_ok["ok"], audit_ok["issues"])

            # 验证 PITMemoryFetcher 严格防未来函数（在 2024-08-19 不可见当日公告）
            panel = load_history_panel(
                settings,
                start_date="2024-08-16",
                end_date="2024-08-19",
                load_aux=all_10,
            )
            pit = PITMemoryFetcher(panel, execution_price_mode="open", strict_future_error=True)
            pit.set_clock("2024-08-19", "draft")

            sc_res = pit("shareholder_count", trade_date="2024-08-19")
            sc_map = {r["symbol"]: r for r in sc_res.records}
            self.assertEqual(sc_map["600519.SH"]["holder_num"], 90000)
            self.assertAlmostEqual(sc_map["600519.SH"]["holder_num_change_pct"], -10.0, places=4)
            self.assertIsNone(sc_map["000001.SZ"]["holder_num"])

            t10_res = pit("top10_holders", trade_date="2024-08-19", scope="float")
            self.assertEqual(len(t10_res.records), 1)
            self.assertAlmostEqual(t10_res.records[0]["top10_float_ratio"], 19.0, places=4)
            self.assertAlmostEqual(t10_res.records[0]["top10_float_ratio_change"], 4.0, places=4)
            t10_all = pit("top10_holders", trade_date="2024-08-19", scope="all")
            self.assertEqual(len(t10_all.records), 1)
            self.assertAlmostEqual(t10_all.records[0]["top10_hold_ratio"], 16.0, places=4)

            # 物理截断不变性：2024-08-16 截止加载时 2024-08-19 公告必须物理不可见
            panel_early = load_history_panel(
                settings,
                start_date="2024-08-16",
                end_date="2024-08-16",
                load_aux=all_10,
            )
            pit_early = PITMemoryFetcher(panel_early, execution_price_mode="open", strict_future_error=True)
            pit_early.set_clock("2024-08-16", "draft")
            sc_early = pit_early("shareholder_count", trade_date="2024-08-16")
            self.assertEqual({r["symbol"]: r["holder_num"] for r in sc_early.records}["600519.SH"], 90000)

            ht_res = pit("holder_trade", trade_date="2024-08-19", window_days=90)
            self.assertAlmostEqual(ht_res.records[0]["net_trade_shares"], 6000.0, places=2)
            self.assertEqual(ht_res.records[0]["event_count"], 2)

            ep_res = pit("equity_pledge", trade_date="2024-08-19")
            self.assertEqual(ep_res.records[0]["end_date"], "2024-08-09")
            self.assertAlmostEqual(ep_res.records[0]["unrest_pledge"], 100000.0, places=2)

            sf_res = pit("share_float", trade_date="2024-08-19", window_days=90)
            self.assertAlmostEqual(sf_res.records[0]["upcoming_float_shares"], 1000000.0, places=2)

            dt_res = pit("dragon_tiger", trade_date="2024-08-19")
            self.assertEqual(len(dt_res.records), 2)
            by_reason = {r["reason"]: r for r in dt_res.records}
            self.assertEqual(by_reason["涨幅偏离"]["seats"][0]["seat_name"], "机构专用")
            self.assertEqual(by_reason["三日累计"]["seats"], [])

            bt_res = pit("block_trades", trade_date="2024-08-19")
            self.assertEqual(len(bt_res.records), 2)

            nb_range = pit("northbound_flow", start="2024-08-16", end="2024-08-19")
            self.assertEqual(len(nb_range.records), 2)
            sb_range = pit("southbound_flow", start="2024-08-16", end="2024-08-19")
            self.assertEqual(len(sb_range.records), 2)

            # 导出归档并验证 README 含分钟线示例
            exp = export_cloud_archive(settings, include_adjusted_daily=True, run_audit=True)
            readme = (Path(exp["archive_dir"]) / "COLAB_README.md").read_text(encoding="utf-8")
            self.assertIn("minute_bars/5m", readme)
            self.assertIn("northbound_flow.parquet", readme)

            # 篡改 equity_pledge 生效日滞后 < 5 日应触发 stop
            orig_ep = pl.read_parquet(aux / "equity_pledge.parquet")
            bad_ep = orig_ep.with_columns(pl.col("end_date").alias("effective_date"))
            bad_ep.write_parquet(aux / "equity_pledge.parquet")
            audit_bad = audit_history_quality(settings, write_report=False)
            self.assertFalse(audit_bad["ok"])
            self.assertGreaterEqual(audit_bad["stop_count"], 1)
            orig_ep.write_parquet(aux / "equity_pledge.parquet")

            # 篡改北向资金 2024-08-19 净买入非空应触发 stop
            bad_nb = nb_df.with_columns(
                pl.when(pl.col("trade_date") == "2024-08-19")
                .then(pl.lit(123.0))
                .otherwise(pl.col("sh_net_buy"))
                .alias("sh_net_buy")
            )
            bad_nb.write_parquet(aux / "northbound_flow.parquet")
            audit_bad_nb = audit_history_quality(settings, write_report=False)
            self.assertFalse(audit_bad_nb["ok"])
            self.assertGreaterEqual(audit_bad_nb["stop_count"], 1)

    def test_minute_archive_audit_upload_verify_cleanup_and_resume(self) -> None:
        days = [date(2025, 11, 3), date(2025, 11, 4)]
        with tempfile.TemporaryDirectory() as tmp:
            settings = _setup_ws_with_history(Path(tmp) / "min_ws", days=days, symbols=("600519.SH", "000001.SZ"))
            months = list_available_minute_months(settings)
            self.assertEqual(months, ["2025-11"])

            fetch_calls: list[tuple[str, str, int]] = []

            def fake_min_fetcher(syms, day_iso: str, ts_freq: str):
                fetch_calls.append((day_iso, ts_freq, len(syms)))
                out = []
                for sym in syms:
                    out.append(
                        {
                            "ts_code": sym,
                            "trade_time": f"{day_iso} 09:35:00",
                            "open": 10.0,
                            "high": 10.5,
                            "low": 9.8,
                            "close": 10.2,
                            "vol": 1000.0,
                            "amount": 10100.0,
                        }
                    )
                    # 纯空价+零量额占位行应被自动过滤
                    out.append(
                        {
                            "ts_code": sym,
                            "trade_time": f"{day_iso} 09:40:00",
                            "open": 0.0,
                            "high": None,
                            "low": None,
                            "close": 0.0,
                            "vol": 0.0,
                            "amount": 0.0,
                        }
                    )
                return out

            remote_items: dict[str, dict[str, dict]] = {"root": {}}
            file_sizes: dict[str, int] = {}
            next_id = [1]

            def fake_gdrive(args: list[str]) -> tuple[int, str, str]:
                if args[:2] == ["readonly", "ls"]:
                    fid = "root" if len(args) < 3 or args[2].startswith("--") else args[2]
                    return 0, json.dumps(list(remote_items.get(fid, {}).values())), ""
                if args[:2] == ["mutate", "mkdir"]:
                    name = args[2]
                    pid = args[args.index("--parent") + 1] if "--parent" in args else "root"
                    nid = f"fld_{next_id[0]}"
                    next_id[0] += 1
                    remote_items.setdefault(pid, {})[name] = {
                        "id": nid,
                        "name": name,
                        "mimeType": "application/vnd.google-apps.folder",
                    }
                    remote_items[nid] = {}
                    return 0, f"Created folder: {name} (ID: {nid})", ""
                if args[:2] == ["mutate", "upload"]:
                    fpath = Path(args[2])
                    pid = args[args.index("--parent") + 1]
                    nid = f"file_{next_id[0]}"
                    next_id[0] += 1
                    sz = fpath.stat().st_size
                    file_sizes[nid] = sz
                    remote_items[pid][fpath.name] = {"id": nid, "name": fpath.name, "mimeType": "application/octet-stream", "size": str(sz)}
                    return 0, f"Uploaded: {fpath.name} (ID: {nid})", ""
                if args[:2] == ["mutate", "update"]:
                    fid = args[2]
                    fpath = Path(args[3])
                    file_sizes[fid] = fpath.stat().st_size
                    return 0, json.dumps({"id": fid, "updated": True}), ""
                if args[:2] == ["readonly", "info"]:
                    fid = args[2]
                    return 0, json.dumps({"id": fid, "size": str(file_sizes[fid])}), ""
                raise AssertionError(f"unexpected args: {args}")

            res1 = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                minute_fetcher=fake_min_fetcher,
                gdrive_runner=fake_gdrive,
            )
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["completed_count"], 1)
            self.assertEqual(res1["total_rows_processed"], 4)
            # 上传校验后本地临时目录必须清理干净，不占本地磁盘
            self.assertFalse((settings.path("data") / "_tmp_minute_archive").exists())

            # 断点续传重跑：已归档月份 0 次请求直接跳过
            fetch_calls.clear()
            res2 = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                minute_fetcher=fake_min_fetcher,
                gdrive_runner=fake_gdrive,
            )
            self.assertEqual(res2["completed_count"], 0)
            self.assertEqual(res2["skipped_count"], 1)
            self.assertEqual(fetch_calls, [])

            # 仅本地体检坏 OHLC 测试
            bad_pq = Path(tmp) / "bad.parquet"
            pl.DataFrame(
                [{"symbol": "000001.SZ", "trade_time": "2025-11-03 09:35:00", "open": 10.0, "high": 9.5, "low": 9.8, "close": 10.0, "volume": 10.0, "amount": 100.0}]
            ).write_parquet(bad_pq)
            bad_audit = audit_minute_month_parquet(bad_pq)
            self.assertFalse(bad_audit["ok"])
            self.assertEqual(bad_audit["bad_ohlc_rows"], 1)

            # 验证 CLI backtest minute-sync 仅本地生成保留模式
            buf = io.StringIO()
            with patch("sys.stdout", buf), patch("entry.workspace.archive_minute_bars_to_gdrive", return_value=res1):
                rc = cli_main(["--root", str(settings.root), "backtest", "minute-sync", "--freq", "5m", "--skip-upload", "--json"])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])

    def test_tushare_40203_rate_limit_vs_access_denied_mapping(self) -> None:
        rl_err = _map_tushare_error(40203, "抱歉，您访问接口(share_float)频率超限(500次/分钟)")
        self.assertEqual(rl_err.code, "RATE_LIMITED")
        ad_err = _map_tushare_error(40203, "抱歉，您没有接口(anns_d)访问权限")
        self.assertEqual(ad_err.code, "ACCESS_DENIED")

    def test_minute_archive_remote_cloud_daily_k_and_manifest_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "remote_ws"
            init_workspace(ws)
            settings = Settings(root=ws, config={}, _credentials={})

            # 云端已存在 2025-11 统一 daily_k 及 2025-11 已完成的 minute_manifest.json，但远端同时有 2025-10 需要接续拉取
            cloud_dk = Path(tmp) / "drive_dk_2025.parquet"
            pl.DataFrame(
                [
                    {"symbol": "000001.SZ", "trade_date": "2025-10-10", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "volume": 1000.0, "amount": 10100.0},
                    {"symbol": "000001.SZ", "trade_date": "2025-11-03", "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "volume": 1000.0, "amount": 10200.0},
                ]
            ).write_parquet(cloud_dk)
            cloud_mf = Path(tmp) / "drive_mf.json"
            cloud_mf.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "files": {
                            "minute_bars/5m/year=2025/month=2025-11.parquet": {
                                "freq": "5m",
                                "month": "2025-11",
                                "file_id": "file_existing_nov",
                                "bytes": 123,
                                "rows": 1,
                                "audit_ok": True,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            remote_items: dict[str, dict[str, dict]] = {
                "root": {"Colab Notebooks": {"id": "fld_colab", "name": "Colab Notebooks", "mimeType": "application/vnd.google-apps.folder"}},
                "fld_colab": {"quant_data": {"id": "fld_qd", "name": "quant_data", "mimeType": "application/vnd.google-apps.folder"}},
                "fld_qd": {
                    "daily_k": {"id": "fld_dk", "name": "daily_k", "mimeType": "application/vnd.google-apps.folder"},
                    "minute_bars": {"id": "fld_mb", "name": "minute_bars", "mimeType": "application/vnd.google-apps.folder"},
                },
                "fld_dk": {"year=2025.parquet": {"id": "file_dk_2025", "name": "year=2025.parquet", "mimeType": "application/octet-stream"}},
                "fld_mb": {"minute_manifest.json": {"id": "file_mf", "name": "minute_manifest.json", "mimeType": "application/octet-stream"}},
            }
            file_blobs: dict[str, Path] = {"file_dk_2025": cloud_dk, "file_mf": cloud_mf}
            file_sizes: dict[str, int] = {"file_dk_2025": cloud_dk.stat().st_size, "file_mf": cloud_mf.stat().st_size}
            next_id = [1]

            def fake_gdrive(args: list[str]) -> tuple[int, str, str]:
                if args[:2] == ["readonly", "ls"]:
                    fid = "root" if len(args) < 3 or args[2].startswith("--") else args[2]
                    return 0, json.dumps(list(remote_items.get(fid, {}).values())), ""
                if args[:2] == ["readonly", "download"]:
                    fid = args[2]
                    out_p = Path(args[args.index("--out") + 1])
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_bytes(file_blobs[fid].read_bytes())
                    return 0, "", ""
                if args[:2] == ["mutate", "mkdir"]:
                    name = args[2]
                    pid = args[args.index("--parent") + 1]
                    nid = f"fld_{next_id[0]}"
                    next_id[0] += 1
                    remote_items.setdefault(pid, {})[name] = {"id": nid, "name": name, "mimeType": "application/vnd.google-apps.folder"}
                    remote_items[nid] = {}
                    return 0, f"Created folder: {name} (ID: {nid})", ""
                if args[:2] == ["mutate", "upload"]:
                    fpath = Path(args[2])
                    pid = args[args.index("--parent") + 1]
                    nid = f"file_{next_id[0]}"
                    next_id[0] += 1
                    sz = fpath.stat().st_size
                    file_sizes[nid] = sz
                    remote_items[pid][fpath.name] = {"id": nid, "name": fpath.name, "mimeType": "application/octet-stream", "size": str(sz)}
                    return 0, f"Uploaded: {fpath.name} (ID: {nid})", ""
                if args[:2] == ["mutate", "update"]:
                    fid = args[2]
                    fpath = Path(args[3])
                    file_sizes[fid] = fpath.stat().st_size
                    return 0, json.dumps({"id": fid, "updated": True}), ""
                if args[:2] == ["readonly", "info"]:
                    fid = args[2]
                    return 0, json.dumps({"id": fid, "size": str(file_sizes[fid])}), ""
                raise AssertionError(f"unexpected args: {args}")

            seen_days: list[str] = []

            def fake_min_fetcher(syms, day_iso: str, ts_freq: str):
                seen_days.append(day_iso)
                return [
                    {"ts_code": sym, "trade_time": f"{day_iso} 09:35:00", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "vol": 1000.0, "amount": 10100.0}
                    for sym in syms
                ]

            res = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                minute_fetcher=fake_min_fetcher,
                gdrive_runner=fake_gdrive,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(seen_days, ["2025-10-10"])
            self.assertEqual(res["skipped_months"], ["minute_bars/5m/year=2025/month=2025-11.parquet"])
            self.assertEqual(res["completed_months"], ["minute_bars/5m/year=2025/month=2025-10.parquet"])
            self.assertFalse((settings.path("data") / "_tmp_minute_archive").exists())

    def test_minute_archive_incremental_active_month_append_and_skip(self) -> None:
        days_initial = [date(2026, 12, 1), date(2026, 12, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "inc_ws"
            settings = _setup_ws_with_history(ws, days=days_initial, symbols=("600519.SH", "000001.SZ"))

            fetch_calls: list[str] = []

            def fake_min_fetcher(syms, day_iso: str, ts_freq: str):
                fetch_calls.append(day_iso)
                return [
                    {
                        "ts_code": sym,
                        "trade_time": f"{day_iso} 09:35:00",
                        "open": 10.0,
                        "high": 10.2,
                        "low": 9.9,
                        "close": 10.1,
                        "vol": 1000.0,
                        "amount": 10100.0,
                    }
                    for sym in syms
                ]

            remote_items: dict[str, dict[str, dict]] = {"root": {}}
            file_blobs: dict[str, bytes] = {}
            next_id = [1]

            def fake_gdrive(args: list[str]) -> tuple[int, str, str]:
                if args[:2] == ["readonly", "ls"]:
                    fid = "root" if len(args) < 3 or args[2].startswith("--") else args[2]
                    return 0, json.dumps(list(remote_items.get(fid, {}).values())), ""
                if args[:2] == ["readonly", "download"]:
                    fid = args[2]
                    out_p = Path(args[args.index("--out") + 1])
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_bytes(file_blobs[fid])
                    return 0, "", ""
                if args[:2] == ["mutate", "mkdir"]:
                    name = args[2]
                    pid = args[args.index("--parent") + 1] if "--parent" in args else "root"
                    nid = f"fld_{next_id[0]}"
                    next_id[0] += 1
                    remote_items.setdefault(pid, {})[name] = {"id": nid, "name": name, "mimeType": "application/vnd.google-apps.folder"}
                    remote_items[nid] = {}
                    return 0, f"Created folder: {name} (ID: {nid})", ""
                if args[:2] == ["mutate", "upload"]:
                    fpath = Path(args[2])
                    pid = args[args.index("--parent") + 1]
                    nid = f"file_{next_id[0]}"
                    next_id[0] += 1
                    blob = fpath.read_bytes()
                    file_blobs[nid] = blob
                    remote_items[pid][fpath.name] = {"id": nid, "name": fpath.name, "mimeType": "application/octet-stream", "size": str(len(blob))}
                    return 0, f"Uploaded: {fpath.name} (ID: {nid})", ""
                if args[:2] == ["mutate", "update"]:
                    fid = args[2]
                    fpath = Path(args[3])
                    blob = fpath.read_bytes()
                    file_blobs[fid] = blob
                    return 0, json.dumps({"id": fid, "updated": True}), ""
                if args[:2] == ["readonly", "info"]:
                    fid = args[2]
                    return 0, json.dumps({"id": fid, "size": str(len(file_blobs[fid]))}), ""
                raise AssertionError(f"unexpected args: {args}")

            # 1) 首次同步 2026-12-01..02
            res1 = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                minute_fetcher=fake_min_fetcher,
                gdrive_runner=fake_gdrive,
            )
            self.assertEqual(res1["completed_count"], 1)
            self.assertEqual(fetch_calls, ["2026-12-01", "2026-12-02"])

            # 2) daily_k 新增 2026-12-03：当月未完结必须触发增量补齐且只拉 2026-12-03（不重拉 12-01/12-02）
            dk_p = settings.path("data") / "history" / "daily_k" / "year=2026.parquet"
            old_dk = pl.read_parquet(dk_p)
            ts_ms = int(datetime(2026, 12, 3, tzinfo=SHANGHAI).timestamp() * 1000)
            extra = pl.DataFrame(
                [
                    {
                        "thscode": sym,
                        "date_ms": ts_ms,
                        "open_price": 10.0,
                        "high_price": 10.5,
                        "low_price": 9.8,
                        "close_price": 10.2,
                        "volume": 1000.0,
                        "turnover": 10100.0,
                    }
                    for sym in ("600519.SH", "000001.SZ")
                ]
            )
            pl.concat([old_dk, extra]).write_parquet(dk_p)

            fetch_calls.clear()
            res2 = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                minute_fetcher=fake_min_fetcher,
                gdrive_runner=fake_gdrive,
            )
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["completed_count"], 1)
            self.assertEqual(fetch_calls, ["2026-12-03"])
            state = json.loads((settings.path("data") / ".gdrive_minute_sync_state.json").read_text(encoding="utf-8"))
            rec = state["files"]["minute_bars/5m/year=2026/month=2026-12.parquet"]
            self.assertEqual(rec["rows"], 6)
            self.assertEqual(rec["covered_days"], ["2026-12-01", "2026-12-02", "2026-12-03"])

            # 3) 再次重跑：已覆盖 12-03，必须 0 次请求直接跳过
            fetch_calls.clear()
            res3 = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                minute_fetcher=fake_min_fetcher,
                gdrive_runner=fake_gdrive,
            )
            self.assertEqual(res3["completed_count"], 0)
            self.assertEqual(res3["skipped_count"], 1)
            self.assertEqual(fetch_calls, [])

    def test_minute_archive_dual_sync_with_existing_local_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws_dual_min"
            settings = _setup_ws_with_history(
                ws,
                days=[date(2026, 12, 1), date(2026, 12, 2)],
                symbols=("600519.SH", "000001.SZ"),
            )

            # 预置本地 data/history/minute_bars/5m/year=2026/month=2026-12.parquet（仅含 2026-12-01）
            local_p = settings.path("data") / "history" / "minute_bars" / "5m" / "year=2026" / "month=2026-12.parquet"
            local_p.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                [
                    {
                        "symbol": sym,
                        "trade_time": "2026-12-01 09:35:00",
                        "open": 10.0,
                        "high": 10.5,
                        "low": 9.8,
                        "close": 10.2,
                        "volume": 1000.0,
                        "amount": 10100.0,
                    }
                    for sym in ("600519.SH", "000001.SZ")
                ]
            ).write_parquet(local_p)

            fetch_calls: list[str] = []

            def fake_min_fetcher(syms, day_iso: str, ts_freq: str) -> list[dict]:
                fetch_calls.append(day_iso)
                return [
                    {
                        "ts_code": s,
                        "trade_time": f"{day_iso} 09:35:00",
                        "open": 10.0,
                        "high": 10.5,
                        "low": 9.8,
                        "close": 10.2,
                        "vol": 1000.0,
                        "amount": 10100.0,
                    }
                    for s in syms
                ]

            remote_items: dict[str, dict[str, dict]] = {"root": {}}
            file_blobs: dict[str, bytes] = {}
            next_id = [1]

            def fake_gdrive(args: list[str]) -> tuple[int, str, str]:
                if args[:2] == ["readonly", "ls"]:
                    pid = args[2] if len(args) > 2 and not args[2].startswith("-") else "root"
                    return 0, json.dumps(list(remote_items.get(pid, {}).values())), ""
                if args[:2] == ["mutate", "mkdir"]:
                    name = args[2]
                    pid = args[args.index("--parent") + 1] if "--parent" in args else "root"
                    nid = f"fld_{next_id[0]}"
                    next_id[0] += 1
                    remote_items.setdefault(pid, {})[name] = {"id": nid, "name": name, "mimeType": "application/vnd.google-apps.folder"}
                    remote_items[nid] = {}
                    return 0, f"Created folder: {name} (ID: {nid})", ""
                if args[:2] == ["mutate", "upload"]:
                    fpath = Path(args[2])
                    pid = args[args.index("--parent") + 1]
                    nid = f"file_{next_id[0]}"
                    next_id[0] += 1
                    blob = fpath.read_bytes()
                    file_blobs[nid] = blob
                    remote_items[pid][fpath.name] = {"id": nid, "name": fpath.name, "mimeType": "application/octet-stream", "size": str(len(blob))}
                    return 0, f"Uploaded: {fpath.name} (ID: {nid})", ""
                if args[:2] == ["readonly", "info"]:
                    fid = args[2]
                    return 0, json.dumps({"id": fid, "size": str(len(file_blobs[fid]))}), ""
                raise AssertionError(f"unexpected args: {args}")

            res = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                minute_fetcher=fake_min_fetcher,
                gdrive_runner=fake_gdrive,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["sync_local_history"])
            # 必须直接复用本地 12-01 seed，仅拉取缺失的 12-02
            self.assertEqual(fetch_calls, ["2026-12-02"])
            # 本地分钟线月表必须同步更新包含 12-01 与 12-02 共 4 行
            updated_local = pl.read_parquet(local_p)
            self.assertEqual(updated_local.height, 4)
            self.assertEqual(
                sorted(set(str(t)[:10] for t in updated_local["trade_time"].to_list())),
                ["2026-12-01", "2026-12-02"],
            )

    def test_minute_archive_two_stage_local_then_upload_fast_path(self) -> None:
        import time as time_mod

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws_two_stage_min"
            settings = _setup_ws_with_history(
                ws,
                days=[date(2026, 12, 1), date(2026, 12, 2)],
                symbols=("600519.SH", "000001.SZ"),
            )
            # 启用本地 history/minute_bars 双端目录
            local_min_root = settings.path("data") / "history" / "minute_bars"
            local_min_root.mkdir(parents=True, exist_ok=True)
            local_p = local_min_root / "5m" / "year=2026" / "month=2026-12.parquet"

            fetch_calls: list[str] = []

            def fake_min_fetcher(syms, day_iso: str, ts_freq: str) -> list[dict]:
                fetch_calls.append(day_iso)
                return [
                    {
                        "ts_code": s,
                        "trade_time": f"{day_iso} 09:35:00",
                        "open": 10.0,
                        "high": 10.5,
                        "low": 9.8,
                        "close": 10.2,
                        "vol": 1000.0,
                        "amount": 10100.0,
                    }
                    for s in syms
                ]

            remote_items: dict[str, dict[str, dict]] = {"root": {}}
            file_blobs: dict[str, bytes] = {}
            next_id = [1]

            def fake_gdrive(args: list[str]) -> tuple[int, str, str]:
                if args[:2] == ["readonly", "ls"]:
                    pid = args[2] if len(args) > 2 and not args[2].startswith("-") else "root"
                    return 0, json.dumps(list(remote_items.get(pid, {}).values())), ""
                if args[:2] == ["mutate", "mkdir"]:
                    name = args[2]
                    pid = args[args.index("--parent") + 1] if "--parent" in args else "root"
                    nid = f"fld_{next_id[0]}"
                    next_id[0] += 1
                    remote_items.setdefault(pid, {})[name] = {
                        "id": nid,
                        "name": name,
                        "mimeType": "application/vnd.google-apps.folder",
                    }
                    remote_items[nid] = {}
                    return 0, f"Created folder: {name} (ID: {nid})", ""
                if args[:2] == ["mutate", "upload"]:
                    fpath = Path(args[2])
                    pid = args[args.index("--parent") + 1]
                    nid = f"file_{next_id[0]}"
                    next_id[0] += 1
                    blob = fpath.read_bytes()
                    file_blobs[nid] = blob
                    remote_items[pid][fpath.name] = {
                        "id": nid,
                        "name": fpath.name,
                        "mimeType": "application/octet-stream",
                        "size": str(len(blob)),
                    }
                    return 0, f"Uploaded: {fpath.name} (ID: {nid})", ""
                if args[:2] == ["mutate", "update"]:
                    fid = args[2]
                    fpath = Path(args[3])
                    blob = fpath.read_bytes()
                    file_blobs[fid] = blob
                    return 0, json.dumps({"id": fid, "updated": True}), ""
                if args[:2] == ["readonly", "info"]:
                    fid = args[2]
                    return 0, json.dumps({"id": fid, "size": str(len(file_blobs[fid]))}), ""
                raise AssertionError(f"unexpected args: {args}")

            # 阶段 1：仅本地落盘 (upload=False)
            res1 = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                upload=False,
                minute_fetcher=fake_min_fetcher,
            )
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["completed_count"], 1)
            self.assertTrue(local_p.is_file())
            self.assertEqual(fetch_calls, ["2026-12-01", "2026-12-02"])
            mtime_stage1 = local_p.stat().st_mtime_ns
            state1 = json.loads((settings.path("data") / ".gdrive_minute_sync_state.json").read_text(encoding="utf-8"))
            rec1 = state1["files"]["minute_bars/5m/year=2026/month=2026-12.parquet"]
            self.assertIsNone(rec1["file_id"])
            self.assertTrue(rec1["audit_ok"])

            # 阶段 2：upload=True 补传云端 -> 0 次上游请求、跳过重合并/重体检、本地 mtime_ns 原封不动、记录真实 file_id
            fetch_calls.clear()
            time_mod.sleep(0.02)
            with patch(
                "backtest.minute_archive.audit_minute_month_parquet",
                side_effect=AssertionError("fast path should skip re-auditing local parquet"),
            ):
                res2 = archive_minute_bars_to_gdrive(
                    settings,
                    freqs=("5m",),
                    upload=True,
                    minute_fetcher=fake_min_fetcher,
                    gdrive_runner=fake_gdrive,
                )
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["completed_count"], 1)
            self.assertEqual(fetch_calls, [])
            self.assertEqual(local_p.stat().st_mtime_ns, mtime_stage1)
            self.assertFalse((settings.path("data") / "_tmp_minute_archive").exists())

            state2 = json.loads((settings.path("data") / ".gdrive_minute_sync_state.json").read_text(encoding="utf-8"))
            rec2 = state2["files"]["minute_bars/5m/year=2026/month=2026-12.parquet"]
            self.assertTrue(rec2["file_id"])
            self.assertIn(rec2["file_id"], file_blobs)
            self.assertEqual(file_blobs[rec2["file_id"]], local_p.read_bytes())

            # 阶段 3：已上传且本地覆盖完整 -> 直接跳过
            res3 = archive_minute_bars_to_gdrive(
                settings,
                freqs=("5m",),
                upload=True,
                minute_fetcher=fake_min_fetcher,
                gdrive_runner=fake_gdrive,
            )
            self.assertEqual(res3["completed_count"], 0)
            self.assertEqual(res3["skipped_count"], 1)
            self.assertEqual(fetch_calls, [])


if __name__ == "__main__":
    unittest.main()
