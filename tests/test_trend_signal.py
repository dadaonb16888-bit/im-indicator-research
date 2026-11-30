import unittest
from dataclasses import replace

import pandas as pd

from intraday_lab.config import StudyConfig
from intraday_lab.trend import trend_signals

from support import timestamp


def state(hm, opening, high, low, close, previous, side=1, **overrides):
    bar_end = timestamp(hm)
    row = {"bar_end": bar_end, "date": bar_end.normalize(), "contract": "IM2601",
           "open": opening, "high": high, "low": low, "close": close, "previous_close_5m": previous,
           "session": int(bar_end.hour >= 13), "rolling_high": 101.0, "rolling_low": 99.0,
           "opening_high": 101.0, "opening_low": 99.0, "bias": side, "atr": 2.0, "vwap": 100.0,
           "volume": 180.0, "volume_ref": 100.0, "minute_fast": 100 + side, "minute_slow": 100.0,
           "volatility": "mid"}
    return {**row, **overrides}


def breakout(side=1):
    rows = [state("10:05", 100.8, 102.2, 100.8, 102.0, 100.8),
            state("10:10", 102, 102.1, 100.8, 101.2, 102),
            state("10:15", 101.2, 103, 101.1, 102.8, 101.2)]
    if side == -1:
        for row in rows:
            row.update(high=200 - row["low"], low=200 - row["high"], bias=-1, minute_fast=99)
            for field in ("open", "close", "previous_close_5m"):
                row[field] = 200 - row[field]
    return rows


class TrendTests(unittest.TestCase):
    def setUp(self):
        self.config = StudyConfig()

    def test_long_rolling_breakout_and_retest(self):
        signals = trend_signals(pd.DataFrame(breakout()), self.config, "rolling")
        signal = signals[timestamp("10:15")]
        self.assertEqual(len(signals), 1)
        self.assertEqual(signal.side, 1)
        self.assertAlmostEqual(signal.structure_stop, 100.6)
        self.assertEqual(signal.setup_time, timestamp("10:05"))
        self.assertEqual(signal.pullback_time, timestamp("10:10"))

    def test_short_opening_breakout(self):
        signals = trend_signals(pd.DataFrame(breakout(-1)), self.config, "opening")
        self.assertEqual(signals[timestamp("10:15")].side, -1)
        self.assertAlmostEqual(signals[timestamp("10:15")].structure_stop, 99.4)

    def test_immediate_reversal_cancels_setup(self):
        rows = breakout()
        rows[1].update(low=98.1, close=98.8, bias=0)
        self.assertFalse(trend_signals(pd.DataFrame(rows), self.config, "rolling"))

    def test_volume_filter_and_one_minute_confirmation(self):
        rows = breakout()
        rows[0]["volume"] = 120
        self.assertFalse(trend_signals(pd.DataFrame(rows), self.config, "rolling"))
        rows[0]["volume"] = 180
        rows[2]["minute_fast"] = 99
        self.assertFalse(trend_signals(pd.DataFrame(rows), self.config, "rolling"))
        ablation = replace(self.config, signals=replace(self.config.signals, use_minute_ema=False))
        self.assertTrue(trend_signals(pd.DataFrame(rows), ablation, "rolling"))

    def test_afternoon_continuation_requires_morning_direction(self):
        morning_end = pd.date_range(timestamp("09:35"), timestamp("11:30"), freq="5min")
        morning = [state(ts.strftime("%H:%M"), 100, 112, 100, 110, 110, volume_ref=float("nan")) for ts in morning_end]
        afternoon = [state("14:05", 111, 112, 109.8, 111, 111, vwap=110),
                     state("14:10", 111, 114, 110.2, 113.5, 111, vwap=110)]
        signals = trend_signals(pd.DataFrame(morning + afternoon), self.config, "opening")
        self.assertEqual(signals[timestamp("14:10")].kind, "afternoon_continuation")
        self.assertFalse(trend_signals(pd.DataFrame(afternoon), self.config, "opening"))
