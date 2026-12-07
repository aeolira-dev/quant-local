"""core.market 与 core.models 单元测试。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import unittest

from core.market import SHANGHAI, normalize_symbol, now_shanghai, split_symbol
from core.models import DataResult, Gap, SourceAttempt


class MarketUtilsTests(unittest.TestCase):
    def test_shanghai_timezone_and_now(self) -> None:
        self.assertEqual(SHANGHAI.utcoffset(None), timedelta(hours=8))
        now = now_shanghai()
        self.assertEqual(now.tzinfo, SHANGHAI)

    def test_normalize_symbol_valid_cases(self) -> None:
        cases = {
            "600000": "600000.SH",
            "sh600000": "600000.SH",
            "SH600000": "600000.SH",
            "600000.SH": "600000.SH",
            "600000.sh": "600000.SH",
            " 688981 ": "688981.SH",
            "689009.sh": "689009.SH",
            "000001": "000001.SZ",
            "sz300750": "300750.SZ",
            "920000": "920000.BJ",
            "430047": "430047.BJ",
            "830799": "830799.BJ",
            "873169.bj": "873169.BJ",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_symbol(raw), expected)

        self.assertEqual(split_symbol("sh600000"), ("600000", "SH"))

    def test_normalize_symbol_rejects_non_a_shares(self) -> None:
        invalid = [
            "",
            "   ",
            "900901",
            "900901.SH",
            "510050",
            "510050.SH",
            "159915",
            "200002.SZ",
            "sh000001",
            "600000.SZ",
            "ABC123",
            "60000",
        ]
        for raw in invalid:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    normalize_symbol(raw)
        with self.assertRaises(ValueError):
            normalize_symbol(600000)  # type: ignore[arg-type]


class DataModelsTests(unittest.TestCase):
    def test_gap_rejects_unknown_code(self) -> None:
        with self.assertRaises(ValueError):
            Gap(code="UNKNOWN_CODE", message="bad")

    def test_data_result_status_and_json_roundtrip(self) -> None:
        req_at = datetime(2026, 11, 26, 15, 0, 0, tzinfo=SHANGHAI)
        recv_at = datetime(2026, 11, 26, 15, 0, 1, tzinfo=SHANGHAI)
        as_of = datetime(2026, 11, 26, 15, 0, 0, tzinfo=timezone(timedelta(hours=8)))

        ok_res = DataResult(
            dataset="market_snapshot",
            source="sina",
            endpoint="/hq",
            requested_at=req_at,
            received_at=recv_at,
            as_of=as_of,
            units={"last": "CNY/share"},
            records=[{"symbol": "600000.SH", "last": 10.72}],
            attempts=[SourceAttempt(source="sina", ok=True, duration_sec=0.5)],
            notes=["note1"],
        )
        self.assertEqual(ok_res.status, "ok")

        partial_gap = DataResult(
            dataset="market_snapshot",
            source="fuyao",
            endpoint="/snap",
            requested_at=req_at,
            records=[{"symbol": "600000.SH"}],
            gaps=[Gap(code="FIELD_NOT_PROVIDED", message="no name", source="fuyao", field="name")],
        )
        self.assertEqual(partial_gap.status, "partial")

        partial_stale = DataResult(
            dataset="market_snapshot",
            source="fuyao",
            endpoint="/snap",
            requested_at=req_at,
            records=[{"symbol": "600000.SH"}],
            stale=True,
        )
        self.assertEqual(partial_stale.status, "partial")

        err_res = DataResult(
            dataset="daily_metrics",
            source=None,
            endpoint=None,
            requested_at=req_at,
            records=[],
        )
        self.assertEqual(err_res.status, "error")

        payload = partial_gap.to_dict()
        restored = DataResult.from_dict(payload)
        self.assertEqual(restored, partial_gap)

        payload_ok = ok_res.to_dict()
        restored_ok = DataResult.from_dict(payload_ok)
        self.assertEqual(restored_ok, ok_res)


if __name__ == "__main__":
    unittest.main()
