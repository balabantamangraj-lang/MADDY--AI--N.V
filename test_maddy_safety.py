"""
test_maddy_safety.py — Automated Safe Pack Unit Tests for Maddy AI.
Run: python -m unittest test_maddy_safety -v

Tests:
  - Updated Indian Delivery charges (0.00297% NSE exchange txn fee, GST, STT, DP)
  - Risk Gate valid sizing, duplicate ticker, Kill-Switch DD, Heat/Sector/Correlation caps
  - Strict NaN / Inf / inverted SL / invalid open-position data guards
  - Minimum 2.2:1 RR lock & Break-Even trailing stop trigger at +1.0R
"""

import math
import unittest
import numpy as np
import pandas as pd

from journal_sync import compute_indian_delivery_bill
from risk import (
    RiskConfig,
    enforce_min_rr,
    update_chandelier_stop,
    evaluate_trade_gate,
)


class TestMaddySafety(unittest.TestCase):
    def test_indian_delivery_bill_updated_nse_fee(self):
        bill = compute_indian_delivery_bill(entry_price=100.0, exit_price=110.0, qty=10, is_nse=True)
        turnover = 1000.0 + 1100.0  # 2100
        expected_stt = turnover * 0.001
        expected_stamp = 1000.0 * 0.00015
        expected_exch = turnover * 0.0000297
        expected_sebi = turnover * 0.000001
        expected_gst = (expected_exch + expected_sebi) * 0.18
        expected_total = expected_stt + expected_stamp + expected_exch + expected_sebi + expected_gst + 15.93

        self.assertAlmostEqual(bill["stt"], expected_stt, places=4)
        self.assertAlmostEqual(bill["total_charges"], expected_total, places=2)
        self.assertAlmostEqual(bill["net_in_hand"], bill["gross_pnl"] - bill["total_charges"], places=2)

    def test_gate_approves_valid_trade(self):
        ok, qty, reason = evaluate_trade_gate(
            ticker="INFY.NS",
            entry_price=1500.0,
            stop_loss=1425.0,
            equity=100000.0,
            peak_equity=100000.0,
            open_positions={},
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "APPROVED")
        # 1% of 100k = 1000 risk; risk/share = 75 -> min(13, floor(20000/1500)=13) = 13
        self.assertEqual(qty, 13)

    def test_gate_blocks_nan_inf_and_invalid_prices(self):
        cases = [
            (float("nan"), 95.0, 100000.0, 100000.0),
            (100.0, float("inf"), 100000.0, 100000.0),
            (100.0, 105.0, 100000.0, 100000.0),  # inverted SL
            (100.0, 0.0, 100000.0, 100000.0),    # zero SL
            (100.0, 95.0, 0.0, 100000.0),        # zero equity
        ]
        for entry, sl, eq, peak in cases:
            ok, qty, _ = evaluate_trade_gate("TCS.NS", entry, sl, eq, peak, {})
            self.assertFalse(ok)
            self.assertEqual(qty, 0)

    def test_gate_blocks_invalid_open_position(self):
        bad_open = {"TCS.NS": {"entry": float("nan"), "stop_loss": 95.0, "qty": 10, "sector": "IT"}}
        ok, qty, reason = evaluate_trade_gate("INFY.NS", 100.0, 95.0, 100000.0, 100000.0, bad_open)
        self.assertFalse(ok)
        self.assertEqual(qty, 0)
        self.assertIn("Invalid Open Position", reason)

    def test_gate_blocks_duplicate_and_kill_switch(self):
        open_pos = {"TCS.NS": {"entry": 100.0, "stop_loss": 95.0, "qty": 10, "sector": "IT"}}
        ok_dup, _, r_dup = evaluate_trade_gate("TCS.NS", 100.0, 95.0, 100000.0, 100000.0, open_pos)
        self.assertFalse(ok_dup)
        self.assertIn("Already in Position", r_dup)

        ok_dd, _, r_dd = evaluate_trade_gate("INFY.NS", 100.0, 95.0, 74000.0, 100000.0, {})
        self.assertFalse(ok_dd)
        self.assertIn("Kill-Switch", r_dd)

    def test_gate_blocks_portfolio_heat_and_sector_cap(self):
        # 5 positions each risking ~1000 (1% of 100k) = 5% heat full
        full_heat = {
            f"S{i}.NS": {"entry": 100.0, "stop_loss": 90.0, "qty": 100, "sector": f"Sec{i}"}
            for i in range(5)
        }
        ok_h, _, r_h = evaluate_trade_gate("INFY.NS", 100.0, 95.0, 100000.0, 100000.0, full_heat)
        self.assertFalse(ok_h)
        self.assertIn("Portfolio Heat Cap", r_h)

        # IT sector already at 28% (28,000 / 100,000); new ~20,000 breaches 30%
        it_pos = {"TCS.NS": {"entry": 100.0, "stop_loss": 95.0, "qty": 280, "sector": "IT"}}
        ok_s, _, r_s = evaluate_trade_gate("INFY.NS", 100.0, 95.0, 100000.0, 100000.0, it_pos)
        self.assertFalse(ok_s)
        self.assertIn("Sector Cap", r_s)

    def test_gate_blocks_high_correlation(self):
        rng = np.random.default_rng(42)
        base = rng.normal(0.001, 0.01, 30)
        rets = pd.DataFrame({
            "TCS.NS": base,
            "INFY.NS": base * 0.99 + rng.normal(0, 0.0005, 30),
        })
        open_pos = {"TCS.NS": {"entry": 100.0, "stop_loss": 95.0, "qty": 10, "sector": "IT"}}
        ok, _, reason = evaluate_trade_gate("INFY.NS", 100.0, 95.0, 100000.0, 100000.0, open_pos, returns_df=rets)
        self.assertFalse(ok)
        self.assertIn("High Correlation", reason)

    def test_min_rr_and_breakeven_trail(self):
        tp = enforce_min_rr(entry_price=100.0, stop_loss=95.0, target=106.0, min_rr=2.2)
        self.assertAlmostEqual(tp, 111.0, places=2)

        new_sl, tag = update_chandelier_stop(
            entry_price=100.0,
            current_sl=95.0,
            highest_high=106.0,  # > +1.0R (105)
            atr_now=2.0,
            init_risk=5.0,
            config=RiskConfig(),
        )
        self.assertGreaterEqual(new_sl, 100.0)
        self.assertTrue(len(tag) > 0)


if __name__ == "__main__":
    unittest.main()
