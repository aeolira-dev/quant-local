"""历史库行级体检、统一字段云端导出、Google Drive 增量同步与盘后调度测试。"""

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
    audit_history_quality,
    backfill_stock_st,
    backfill_sw_industry,
    export_cloud_archive,
    sync_archive_to_gdrive,
    sync_daily_cloud_pipeline,
)
from core.config import Settings
from core.market import SHANGHAI
from core.models import DataResult
from data.history import update_history
from entry import build_schedule_specs, execute_cloud_sync, init_workspace
from entry.cli import main as cli_main
from entry.workspace import EntryError


def _ms(d: date) -> int:
    return int(datetime.combine(d, time.min, SHANGHAI).timestamp() * 1000)


def _setup_sample_history(root: Path, *, bad_ohlc: bool = False, bj_vwap_bad: bool = False) -> Settings:
    init_workspace(root)
    settings = Settings(root=root, config={}, _credentials={})
    src_dir = root / "_src"
    src_dir.mkdir(parents=True, exist_ok=True)

    d1, d2 = date(2026, 6, 11), date(2026, 6, 12)
    dk_rows = [
        {
            "thscode": "603883.SH",
            "currency": "CNY",
            "interval": "1d",
            "adjusted": "none",
            "date_ms": _ms(d1),
            "open_price": 26.5,
            "high_price": 26.8,
            "low_price": 26.4,
            "close_price": 26.56,
            "volume": 1000.0,
            "turnover": 26560.0,
        },
        {
            "thscode": "603883.SH",
            "currency": "CNY",
            "interval": "1d",
            "adjusted": "none",
            "date_ms": _ms(d2),
            "open_price": 19.8,
            "high_price": 19.0 if bad_ohlc else 20.0,  # bad_ohlc: high < open
            "low_price": 19.1,
            "close_price": 19.20,
            "volume": 2000.0,
            "turnover": 39000.0,
        },
        {
            "thscode": "920523.BJ",
            "currency": "CNY",
            "interval": "1d",
            "adjusted": "none",
            "date_ms": _ms(d2),
            "open_price": 11.7,
            "high_price": 12.0,
            "low_price": 11.2,
            "close_price": 11.34,
            "volume": 2000.0,
            "turnover": 19000.0 if bj_vwap_bad else 22800.0,  # 19000/2000=9.5 < 0.98*11.2
        },
    ]
    adj_rows = [
        {
            "thscode": "603883.SH",
            "ex_date_ms": _ms(d2),
            "dividend_per_share": 0.16,
            "per_share_bonus": 0.0,
            "allotment_ratio": 0.0,
            "allotment_price": 0.0,
        },
        {
            "thscode": "603883.SH",
            "ex_date_ms": _ms(d2),
            "dividend_per_share": 0.50,
            "per_share_bonus": 0.30,
            "allotment_ratio": 0.0,
            "allotment_price": 0.0,
        },
    ]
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
        now=datetime(2026, 6, 12, 16, 5, tzinfo=SHANGHAI),
    )

    aux = settings.path("data") / "history" / "aux"
    aux.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"trade_date": ["2026-06-11", "2026-06-12"], "is_open": [1, 1]}, schema={"trade_date": pl.String, "is_open": pl.Int8}).write_parquet(
        aux / "trade_cal.parquet"
    )
    pl.DataFrame(
        [
            {"symbol": "603883.SH", "name": "老百姓", "industry": "医药", "list_date": "2015-04-23", "delist_date": None, "list_status": "L"},
            {"symbol": "920523.BJ", "name": "示例京市", "industry": "制造", "list_date": "2023-01-01", "delist_date": None, "list_status": "L"},
        ],
        schema={"symbol": pl.String, "name": pl.String, "industry": pl.String, "list_date": pl.String, "delist_date": pl.String, "list_status": pl.String},
    ).write_parquet(aux / "stock_list_full.parquet")
    pl.DataFrame(
        [{"symbol": "603883.SH", "name": "老百姓", "start_date": "2026-06-01", "end_date": None, "ann_date": "2026-05-30", "change_reason": "其他", "is_st": False, "is_delisting_period": False, "is_risk_warning": False}],
        schema={"symbol": pl.String, "name": pl.String, "start_date": pl.String, "end_date": pl.String, "ann_date": pl.String, "change_reason": pl.String, "is_st": pl.Boolean, "is_delisting_period": pl.Boolean, "is_risk_warning": pl.Boolean},
    ).write_parquet(aux / "stock_st.parquet")
    return settings


class ArchiveAndSyncTests(unittest.TestCase):
    def test_import_backtest_archive_zero_polars(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, backtest, backtest.archive, entry; assert 'polars' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_backfill_stock_st_and_sw_industry_clean_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            settings = Settings(root=ws, config={}, _credentials={})
            aux = settings.path("data") / "history" / "aux"
            aux.mkdir(parents=True, exist_ok=True)
            # 预埋 1 条倒挂 sw_industry 与 1 条未收口 stock_st
            pl.DataFrame(
                [{"symbol": "000820.SZ", "industry_code": "801970.SI", "industry_name": "环保", "in_date": "2021-07-30", "out_date": "2011-04-27"}]
            ).write_parquet(aux / "sw_industry.parquet")
            pl.DataFrame(
                [{"symbol": "000877.SZ", "name": "天山股份", "start_date": "2020-01-01", "end_date": None, "ann_date": "2020-01-01", "change_reason": "其他", "is_st": False, "is_delisting_period": False, "is_risk_warning": False}]
            ).write_parquet(aux / "stock_st.parquet")

            def fake_fetcher(ds: str, st: Settings, **kwargs) -> DataResult:
                now_dt = datetime(2026, 12, 3, 16, 0, tzinfo=SHANGHAI)
                if ds == "namechange":
                    return DataResult(
                        dataset="namechange",
                        source="tushare",
                        endpoint="namechange",
                        requested_at=now_dt,
                        records=[
                            {"ts_code": "000877.SZ", "name": "ST天山", "start_date": "20261204", "end_date": None, "ann_date": "20261203", "change_reason": "ST"},
                            {"ts_code": "688555.SH", "name": "退市泽达", "start_date": "20230608", "end_date": None, "ann_date": "20230601", "change_reason": "退市整理期"},
                        ],
                    )
                if ds == "sw_industry_all":
                    return DataResult(
                        dataset="sw_industry",
                        source="tushare",
                        endpoint="index_member_all",
                        requested_at=now_dt,
                        records=[
                            {"ts_code": "600519.SH", "l1_code": "801120.SI", "l1_name": "食品饮料", "in_date": "20010827", "out_date": None},
                            {"ts_code": "600187.SH", "l1_code": "801970.SI", "l1_name": "环保", "in_date": "20210730", "out_date": "20061207"},
                        ],
                    )
                raise AssertionError(ds)

            st_sum = backfill_stock_st(settings, start_date="2020-01-01", end_date="2026-12-31", fetcher=fake_fetcher)
            self.assertEqual(st_sum["rows"], 3)
            st_df = pl.read_parquet(aux / "stock_st.parquet").sort(["symbol", "start_date"])
            old_ts = st_df.filter((pl.col("symbol") == "000877.SZ") & (pl.col("start_date") == "2020-01-01")).to_dicts()[0]
            new_ts = st_df.filter((pl.col("symbol") == "000877.SZ") & (pl.col("start_date") == "2026-12-04")).to_dicts()[0]
            self.assertEqual(old_ts["end_date"], "2026-12-03")
            self.assertTrue(new_ts["is_st"])
            del_zd = st_df.filter(pl.col("symbol") == "688555.SH").to_dicts()[0]
            self.assertTrue(del_zd["is_delisting_period"])
            self.assertFalse(del_zd["is_st"])

            sw_sum = backfill_sw_industry(settings, fetcher=fake_fetcher)
            self.assertEqual(sw_sum["removed_inverted_rows"], 2)
            self.assertEqual(sw_sum["rows"], 1)

    def test_audit_detects_stop_and_bj_review_and_blocks_bad_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_bad = _setup_sample_history(Path(tmp) / "bad_ws", bad_ohlc=True, bj_vwap_bad=True)
            audit_bad = audit_history_quality(settings_bad, write_report=True)
            self.assertFalse(audit_bad["ok"])
            self.assertEqual(audit_bad["stop_count"], 1)
            self.assertEqual(audit_bad["daily_k"]["bad_ohlc_rows"], 1)
            self.assertEqual(audit_bad["daily_k"]["vwap_mismatch_bj_rows"], 1)
            self.assertTrue(Path(audit_bad["report_file"]).is_file())
            with self.assertRaises(ValueError):
                export_cloud_archive(settings_bad, run_audit=True)

    def test_export_unified_archive_and_incremental_gdrive_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _setup_sample_history(Path(tmp) / "ok_ws", bad_ohlc=False, bj_vwap_bad=True)
            exp1 = export_cloud_archive(settings, include_adjusted_daily=True, run_audit=True)
            self.assertTrue(exp1["audit"]["ok"])
            self.assertEqual(exp1["audit"]["review_count"], 1)

            arch = Path(exp1["archive_dir"])
            dk_out = pl.read_parquet(arch / "daily_k" / "year=2026.parquet")
            self.assertEqual(dk_out.columns, ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"])
            adj_out = pl.read_parquet(arch / "adjustment_events.parquet")
            self.assertEqual(adj_out.columns, ["symbol", "ex_date", "dividend_per_share", "per_share_bonus", "allotment_ratio", "allotment_price"])
            self.assertAlmostEqual(adj_out["dividend_per_share"][0], 0.66, places=6)
            self.assertAlmostEqual(adj_out["per_share_bonus"][0], 0.30, places=6)

            der_out = pl.read_parquet(arch / "adjusted_daily" / "year=2026.parquet").filter(
                (pl.col("symbol") == "603883.SH") & (pl.col("trade_date") == "2026-06-12")
            )
            expected_ref = (26.56 - 0.66) / 1.30
            self.assertAlmostEqual(der_out["prev_close"][0], expected_ref, places=6)
            self.assertAlmostEqual(der_out["pct_change"][0], round((19.20 / expected_ref - 1.0) * 100.0, 4), places=4)

            manifest = json.loads((arch / "archive_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["max_trade_date"], "2026-06-12")
            self.assertIn("daily_k/year=2026.parquet", manifest["files"])
            self.assertFalse((arch / "aux" / "manifest.json").exists())

            # 再次导出：源文件未变时日线/除权/aux 分区应跳过重写
            exp2 = export_cloud_archive(settings, include_adjusted_daily=True, run_audit=True)
            self.assertIn("daily_k/year=2026.parquet", exp2["skipped_files"])

            # 模拟 gdrive CLI 测试增量上传、跳过与原地 update
            remote_items: dict[str, dict[str, dict]] = {"root": {}}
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
                    remote_items[pid][fpath.name] = {
                        "id": nid,
                        "name": fpath.name,
                        "mimeType": "application/octet-stream",
                    }
                    return 0, f"Uploaded: {fpath.name} (ID: {nid})", ""
                if args[:2] == ["mutate", "update"]:
                    fid = args[2]
                    return 0, json.dumps({"id": fid, "updated": True}), ""
                raise AssertionError(f"unexpected args: {args}")

            sync1 = sync_archive_to_gdrive(settings, arch, runner=fake_gdrive)
            self.assertGreater(sync1["uploaded_count"], 5)
            self.assertEqual(sync1["updated_count"], 0)
            self.assertEqual(sync1["skipped_count"], 0)

            sync2 = sync_archive_to_gdrive(settings, arch, runner=fake_gdrive)
            self.assertEqual(sync2["uploaded_count"], 0)
            self.assertEqual(sync2["updated_count"], 0)
            self.assertEqual(sync2["skipped_count"], sync1["uploaded_count"])

            # 修改一个文件后再次同步：仅触发 1 次 mutate update
            (arch / "COLAB_README.md").write_text("# modified", encoding="utf-8")
            sync3 = sync_archive_to_gdrive(settings, arch, runner=fake_gdrive)
            self.assertEqual(sync3["uploaded_count"], 0)
            self.assertEqual(sync3["updated"], ["COLAB_README.md"])
            self.assertEqual(sync3["skipped_count"], sync1["uploaded_count"] - 1)

    def test_scheduled_cloud_sync_claim_intraday_guard_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _setup_sample_history(Path(tmp) / "sched_ws")
            # 盘中禁止触发含日线更新的 cloud-sync
            with self.assertRaises(EntryError):
                execute_cloud_sync(
                    settings,
                    as_of_date="2026-06-12",
                    now=datetime(2026, 6, 12, 10, 30, tzinfo=SHANGHAI),
                )

            def ok_cal_fetcher(ds: str, st: Settings, **kwargs) -> DataResult:
                return DataResult(
                    dataset="trade_calendar",
                    source="tushare",
                    endpoint="trade_cal",
                    requested_at=datetime(2026, 6, 12, 16, 12, tzinfo=SHANGHAI),
                    records=[{"trade_date": "2026-06-12"}],
                )

            res1 = execute_cloud_sync(
                settings,
                as_of_date="2026-06-12",
                scheduled=True,
                skip_update=True,
                skip_aux=True,
                skip_upload=True,
                fetcher=ok_cal_fetcher,
                now=datetime(2026, 6, 12, 16, 12, tzinfo=SHANGHAI),
            )
            self.assertFalse(res1["skipped"])
            self.assertTrue(res1["claimed"])

            res2 = execute_cloud_sync(
                settings,
                as_of_date="2026-06-12",
                scheduled=True,
                skip_update=True,
                skip_aux=True,
                skip_upload=True,
                fetcher=ok_cal_fetcher,
                now=datetime(2026, 6, 12, 16, 15, tzinfo=SHANGHAI),
            )
            self.assertTrue(res2["skipped"])

            specs = build_schedule_specs(settings)
            task_names = [s.task_name for s in specs]
            self.assertIn("QuantLocal_cloud_archive_sync", task_names)
            self.assertIn("QuantLocal_cloud_catchup_sync", task_names)
            catchup_spec = next(s for s in specs if s.task_name == "QuantLocal_cloud_catchup_sync")
            self.assertEqual(catchup_spec.trigger_time, "20:30")
            self.assertIn("--catchup", catchup_spec.command_args)

            # 同一交易日：16:12 cloud_archive 认领后，20:30 cloud_catchup 仍可独立认领并防重复
            res_cu1 = execute_cloud_sync(
                settings,
                as_of_date="2026-06-12",
                scheduled=True,
                catchup=True,
                skip_aux=True,
                skip_upload=True,
                include_minute=False,
                fetcher=ok_cal_fetcher,
                now=datetime(2026, 6, 12, 20, 30, tzinfo=SHANGHAI),
            )
            # catchup 默认开启 include_minute，在无 minute_fetcher / 无 tushare token 下由测试单独覆盖；这里测试独立 claim 即可
            self.assertFalse(res_cu1["skipped"])
            self.assertTrue(res_cu1["claimed"])
            res_cu2 = execute_cloud_sync(
                settings,
                as_of_date="2026-06-12",
                scheduled=True,
                catchup=True,
                skip_aux=True,
                skip_upload=True,
                include_minute=False,
                fetcher=ok_cal_fetcher,
                now=datetime(2026, 6, 12, 20, 35, tzinfo=SHANGHAI),
            )
            self.assertTrue(res_cu2["skipped"])

            # 验证 sync_daily_cloud_pipeline(include_minute=True) 在日配额耗尽时不阻断日线与辅助归档主流程
            from backtest.minute_archive import MinuteDailyQuotaError

            def quota_min_fetcher(syms, day_iso: str, ts_freq: str):
                raise MinuteDailyQuotaError("quota full")

            pipe_res = sync_daily_cloud_pipeline(
                settings,
                update_daily_history=False,
                backfill_aux=False,
                upload=False,
                include_minute=True,
                minute_freqs=("5m",),
                minute_fetcher=quota_min_fetcher,
            )
            self.assertTrue(pipe_res["ok"])
            self.assertFalse(pipe_res["minute_sync"]["ok"])
            self.assertIn("quota full", pipe_res["minute_sync"]["quota_exhausted"])

            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["--root", str(settings.root), "backtest", "audit", "--json"])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])

    def test_gdrive_403_quota_retry_failed_claim_recovery_and_financial_periods(self) -> None:
        from backtest.archive import _default_gdrive_runner
        from backtest.migrate_legacy import _recent_closed_report_periods
        from ledger.store import acquire_claim, get_claim, mark_claim_completed, mark_claim_failed

        # 1) 验证 Google Drive 403 配额超限会触发重试，而权限不足 403 不重试
        quota_err = (
            "googleapi: Error 403: Quota exceeded for quota metric 'Queries' "
            "and limit 'Previous quota: Requests per minute' of service 'drive.googleapis.com'."
        )
        calls = [0]

        class _FakeProc:
            def __init__(self, rc: int, out: str = "", err: str = "") -> None:
                self.returncode = rc
                self.stdout = out
                self.stderr = err

        def fake_run_quota(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 1:
                return _FakeProc(1, "", quota_err)
            return _FakeProc(0, '{"id":"ok"}', "")

        with (
            patch("backtest.archive.shutil.which", return_value="/usr/bin/gdrive"),
            patch("backtest.archive.time_mod.sleep", return_value=None),
            patch("backtest.archive.subprocess.run", side_effect=fake_run_quota),
        ):
            rc, out, _ = _default_gdrive_runner(["mutate", "update", "f1", "a.parquet"])
            self.assertEqual(rc, 0)
            self.assertIn("ok", out)
            self.assertEqual(calls[0], 2)

        perm_calls = [0]

        def fake_run_perm(*args, **kwargs):
            perm_calls[0] += 1
            return _FakeProc(1, "", "googleapi: Error 403: Insufficient Permission")

        with (
            patch("backtest.archive.shutil.which", return_value="/usr/bin/gdrive"),
            patch("backtest.archive.time_mod.sleep", return_value=None),
            patch("backtest.archive.subprocess.run", side_effect=fake_run_perm),
        ):
            rc, _, _ = _default_gdrive_runner(["mutate", "update", "f1", "a.parquet"])
            self.assertEqual(rc, 1)
            self.assertEqual(perm_calls[0], 1)

        # 2) 验证基础设施失败 claim 允许重认领、completed 严格防重
        with tempfile.TemporaryDirectory() as tmp:
            settings = _setup_sample_history(Path(tmp) / "retry_ws")
            t0 = datetime(2026, 6, 12, 16, 12, tzinfo=SHANGHAI)
            self.assertTrue(acquire_claim(settings, "cloud_archive", "1.0.0", "2026-06-12", "cloud_sync", t0, now=t0))
            mark_claim_failed(settings, "cloud_archive", "1.0.0", "2026-06-12", "cloud_sync", "quota 403", now=t0)
            # 默认不允许重认领
            self.assertFalse(acquire_claim(settings, "cloud_archive", "1.0.0", "2026-06-12", "cloud_sync", t0, now=t0))
            # 基础设施显式允许重试 failed 记录
            self.assertTrue(
                acquire_claim(
                    settings, "cloud_archive", "1.0.0", "2026-06-12", "cloud_sync", t0, allow_retry_failed=True, now=t0
                )
            )
            self.assertEqual(get_claim(settings, "cloud_archive", "1.0.0", "2026-06-12", "cloud_sync").status, "running")
            mark_claim_completed(settings, "cloud_archive", "1.0.0", "2026-06-12", "cloud_sync", "cloud_sync_20260612", now=t0)
            # completed 即使 allow_retry_failed=True 也不允许重认领
            self.assertFalse(
                acquire_claim(
                    settings, "cloud_archive", "1.0.0", "2026-06-12", "cloud_sync", t0, allow_retry_failed=True, now=t0
                )
            )

        # 3) 验证动态报告期跨年推导
        self.assertEqual(
            _recent_closed_report_periods(date(2026, 12, 14), count=4),
            ("20251231", "20260331", "20260630", "20260930"),
        )
        self.assertEqual(
            _recent_closed_report_periods(date(2027, 1, 5), count=4),
            ("20260331", "20260630", "20260930", "20261231"),
        )

        # 4) 验证混合大小写瞬时网络错误（Timed out / Connection reset）可正确命中重试
        net_calls = [0]

        def fake_run_mixed_case(*args, **kwargs):
            net_calls[0] += 1
            if net_calls[0] == 1:
                return _FakeProc(1, "", "dial tcp: Connection Reset by peer")
            if net_calls[0] == 2:
                return _FakeProc(1, "", "request Timed Out waiting for response")
            return _FakeProc(0, '{"id":"ok2"}', "")

        with (
            patch("backtest.archive.shutil.which", return_value="/usr/bin/gdrive"),
            patch("backtest.archive.time_mod.sleep", return_value=None),
            patch("backtest.archive.subprocess.run", side_effect=fake_run_mixed_case),
        ):
            rc, out, _ = _default_gdrive_runner(["readonly", "ls", "root"])
            self.assertEqual(rc, 0)
            self.assertIn("ok2", out)
            self.assertEqual(net_calls[0], 3)

    def test_weekly_financial_refresh_graceful_vip_fallback_and_manifest_interval(self) -> None:
        from backtest.migrate_legacy import refresh_recent_financial_events
        from data.http import SourceError

        with tempfile.TemporaryDirectory() as tmp:
            base_settings = _setup_sample_history(Path(tmp) / "fin_ws")
            settings = Settings(root=base_settings.root, config={}, _credentials={"TUSHARE_TOKEN": "dummy-token"})
            # 删除预设 financial_events.parquet 触发首次周频刷新
            fe_file = settings.path("data") / "history" / "aux" / "financial_events.parquet"
            if fe_file.is_file():
                fe_file.unlink()

            # 1) 无 Tushare VIP 权限时显式降级跳过，不阻断主归档导出
            with patch(
                "backtest.migrate_legacy.refresh_recent_financial_events",
                side_effect=SourceError("ACCESS_DENIED", "vip permission required"),
            ):
                res = sync_daily_cloud_pipeline(
                    settings,
                    aux_datasets=(),
                    update_daily_history=False,
                    backfill_aux=True,
                    refresh_financial_events=True,
                    upload=False,
                    now=datetime(2026, 6, 12, 16, 15, tzinfo=SHANGHAI),
                )
            self.assertTrue(res["ok"])
            fe_stat = (res.get("aux_backfill") or {}).get("financial_events") or {}
            self.assertFalse(fe_stat.get("ok"))
            self.assertTrue(fe_stat.get("skipped"))
            self.assertEqual(fe_stat.get("code"), "ACCESS_DENIED")

            # 2) 显式关闭 refresh_financial_events=False 时不触发调用
            with patch("backtest.migrate_legacy.refresh_recent_financial_events") as mock_refresh:
                res_off = sync_daily_cloud_pipeline(
                    settings,
                    aux_datasets=(),
                    update_daily_history=False,
                    backfill_aux=True,
                    refresh_financial_events=False,
                    upload=False,
                    now=datetime(2026, 6, 12, 16, 15, tzinfo=SHANGHAI),
                )
            self.assertTrue(res_off["ok"])
            mock_refresh.assert_not_called()

            # 3) refresh_recent_financial_events 成功后落 manifest，6 日间隔内不重复触发
            with patch(
                "backtest.migrate_legacy.supplement_2026_financial_events",
                return_value={
                    "periods": ["20250630", "20250930", "20251231", "20260331"],
                    "new_2026_events": 2,
                    "new_events": 2,
                    "total_events": 2,
                    "max_period": "2026-03-31",
                    "max_effective_date": "2026-04-30",
                    "file": str(fe_file),
                },
            ) as mock_supp:
                fe_res = refresh_recent_financial_events(settings, as_of_date="2026-06-12")
            self.assertEqual(fe_res["total_events"], 2)
            mock_supp.assert_called_once()
            fe_file.write_bytes(b"PAR1")  # 仅标记文件存在以检验间隔门禁

            with (
                patch("backtest.migrate_legacy.refresh_recent_financial_events") as mock_refresh2,
                patch("backtest.archive.export_cloud_archive", return_value={"archive_dir": tmp, "total_files": 0, "total_bytes": 0}),
            ):
                sync_daily_cloud_pipeline(
                    settings,
                    aux_datasets=(),
                    update_daily_history=False,
                    backfill_aux=True,
                    refresh_financial_events=True,
                    financial_refresh_interval_days=6,
                    upload=False,
                    end_date="2026-06-12",
                    now=datetime(2026, 6, 12, 16, 20, tzinfo=SHANGHAI),
                )
            mock_refresh2.assert_not_called()

    def test_evening_catchup_recovers_missed_or_failed_afternoon_and_cli_flag(self) -> None:
        from ledger.store import acquire_claim, mark_claim_completed, mark_claim_failed

        with tempfile.TemporaryDirectory() as tmp:
            settings = _setup_sample_history(Path(tmp) / "cu_ws")
            captured: list[dict] = []

            def fake_pipeline(_st, **kwargs):
                captured.append(kwargs)
                return {
                    "ok": True,
                    "as_of_date": kwargs.get("end_date") or "2026-06-15",
                    "archive_export": {"archive_dir": tmp, "total_files": 1, "total_bytes": 100},
                    "aux_backfill": {},
                    "duration_sec": 0.01,
                }

            # 1) 盘后任务从未运行（如关机/休眠）且本地 daily_k max_date (2026-06-12) < 目标日 (2026-06-15)：晚间 catchup 自动补日线
            with patch("entry.workspace.sync_daily_cloud_pipeline", side_effect=fake_pipeline):
                execute_cloud_sync(
                    settings,
                    as_of_date="2026-06-15",
                    catchup=True,
                    skip_aux=True,
                    skip_upload=True,
                    include_minute=False,
                    now=datetime(2026, 6, 15, 20, 30, tzinfo=SHANGHAI),
                )
            self.assertTrue(captured[-1]["update_daily_history"])

            # 2) 若 16:05 local_history 已完成：晚间 catchup 跳过日线拉取
            t_hist = datetime(2026, 6, 15, 16, 5, tzinfo=SHANGHAI)
            self.assertTrue(acquire_claim(settings, "local_history", "1.0.0", "2026-06-15", "history_update", t_hist, now=t_hist))
            mark_claim_completed(settings, "local_history", "1.0.0", "2026-06-15", "history_update", "hist_20260615", now=t_hist)
            with patch("entry.workspace.sync_daily_cloud_pipeline", side_effect=fake_pipeline):
                execute_cloud_sync(
                    settings,
                    as_of_date="2026-06-15",
                    catchup=True,
                    skip_aux=True,
                    skip_upload=True,
                    include_minute=False,
                    now=datetime(2026, 6, 15, 20, 31, tzinfo=SHANGHAI),
                )
            self.assertFalse(captured[-1]["update_daily_history"])

            # 3) 若 16:12 cloud_archive 失败：晚间 catchup 接手补日线
            t_main = datetime(2026, 6, 15, 16, 12, tzinfo=SHANGHAI)
            self.assertTrue(acquire_claim(settings, "cloud_archive", "1.0.0", "2026-06-15", "cloud_sync", t_main, now=t_main))
            mark_claim_failed(settings, "cloud_archive", "1.0.0", "2026-06-15", "cloud_sync", "network error", now=t_main)
            with patch("entry.workspace.sync_daily_cloud_pipeline", side_effect=fake_pipeline):
                execute_cloud_sync(
                    settings,
                    as_of_date="2026-06-15",
                    catchup=True,
                    skip_aux=True,
                    skip_upload=True,
                    include_minute=False,
                    now=datetime(2026, 6, 15, 20, 32, tzinfo=SHANGHAI),
                )
            self.assertTrue(captured[-1]["update_daily_history"])

            # 4) CLI --no-refresh-financial-events 与 --skip-update 正确透传
            buf = io.StringIO()
            with (
                patch("entry.workspace.sync_daily_cloud_pipeline", side_effect=fake_pipeline),
                patch("sys.stdout", buf),
            ):
                rc = cli_main(
                    [
                        "--root",
                        str(settings.root),
                        "backtest",
                        "cloud-sync",
                        "--date",
                        "2026-06-12",
                        "--skip-update",
                        "--skip-aux",
                        "--skip-upload",
                        "--no-refresh-financial-events",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertFalse(captured[-1]["refresh_financial_events"])
            self.assertFalse(captured[-1]["update_daily_history"])


if __name__ == "__main__":
    unittest.main()
