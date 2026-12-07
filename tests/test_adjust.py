"""data.adjust 纯标准库复权因子计算单元测试。"""

from __future__ import annotations

import unittest

from data.adjust import apply_events


class AdjustTests(unittest.TestCase):
    def test_cash_dividend_and_bonus_hand_calculation(self) -> None:
        bars = [
            {"symbol": "600000.SH", "trade_date": "2026-06-11", "close": 10.0},
            {"symbol": "600000.SH", "trade_date": "2026-06-12", "close": 8.0},
        ]
        events = [
            {
                "ex_date": "2026-06-12",
                "dividend_per_share": 0.5,
                "per_share_bonus": 0.2,
                "allotment_ratio": 0.0,
                "allotment_price": 0.0,
            }
        ]
        out, skipped = apply_events(bars, events)
        self.assertEqual(skipped, 0)
        self.assertIsNone(out[0]["prev_close"])
        self.assertIsNone(out[0]["pct_change"])
        self.assertEqual(out[0]["adj_factor"], 1.0)

        expected_ref = (10.0 - 0.5) / 1.2
        expected_r = 10.0 / expected_ref
        expected_pct = round(((8.0 * expected_r) / 10.0 - 1.0) * 100.0, 4)
        self.assertAlmostEqual(out[1]["adj_factor"], expected_r, places=6)
        self.assertAlmostEqual(out[1]["prev_close"], expected_ref, places=6)
        self.assertEqual(out[1]["pct_change"], expected_pct)

    def test_allotment_rights_issue_hand_calculation(self) -> None:
        bars = [
            {"symbol": "000001.SZ", "trade_date": "2026-07-01", "close": 10.0},
            {"symbol": "000001.SZ", "trade_date": "2026-07-02", "close": 9.5},
        ]
        events = [
            {
                "ex_date": "2026-07-02",
                "dividend_per_share": 0.0,
                "per_share_bonus": 0.0,
                "allotment_ratio": 0.3,
                "allotment_price": 6.0,
            }
        ]
        out, skipped = apply_events(bars, events)
        self.assertEqual(skipped, 0)
        expected_ref = (10.0 + 6.0 * 0.3) / 1.3
        self.assertAlmostEqual(out[1]["prev_close"], expected_ref, places=6)
        self.assertAlmostEqual(out[1]["adj_factor"], 10.0 / expected_ref, places=6)

    def test_skips_event_on_first_bar_and_treats_missing_fields_as_zero(self) -> None:
        bars = [
            {"symbol": "600000.SH", "trade_date": "2026-06-11", "close": 10.0},
            {"symbol": "600000.SH", "trade_date": "2026-06-12", "close": 10.5},
        ]
        events = [
            {"ex_date": "2026-06-11", "dividend_per_share": 0.5},
            {"ex_date": "2026-06-12", "dividend_per_share": 0.5},
        ]
        out, skipped = apply_events(bars, events)
        self.assertEqual(skipped, 1)
        self.assertEqual(out[0]["adj_factor"], 1.0)
        self.assertAlmostEqual(out[1]["prev_close"], 9.5, places=6)
        self.assertAlmostEqual(out[1]["adj_factor"], 10.0 / 9.5, places=6)


if __name__ == "__main__":
    unittest.main()
