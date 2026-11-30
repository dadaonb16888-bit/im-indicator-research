import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from intraday_lab.backtest import replay
from intraday_lab.config import StudyConfig
from intraday_lab.indicators import aggregate, prepare_features
from intraday_lab.trend import trend_signals

from support import intent, minutes, replace_bar, timestamp


class CausalityTests(unittest.TestCase):
    def test_prefix_and_mutated_future_produce_identical_confirmed_features(self):
        config = StudyConfig()
        config = replace(config, signals=replace(config.signals, fast_ema=2, slow_ema=4))
        bars = pd.concat([minutes(day.date().isoformat()) for day in pd.bdate_range("2026-01-05", periods=8)], ignore_index=True)
        prices = 100 + np.sin(np.arange(len(bars)) / 20) * 4 + np.arange(len(bars)) / 100
        for column, offset in [("open", 0), ("high", 0.4), ("low", -0.4), ("close", 0.2)]:
            bars[column] = prices + offset
        cutoff = timestamp("14:17", "2026-01-12")
        prefix = bars.loc[bars["bar_end"] <= cutoff]
        future = bars.copy()
        columns = ["open", "high", "low", "close", "volume"]
        future.loc[future["bar_end"] > cutoff, columns] *= 10
        base, cropped, mutated = [prepare_features(input_bars, config.signals) for input_bars in (bars, prefix, future)]
        for output in (cropped, mutated):
            pd.testing.assert_frame_equal(base.loc[base["bar_end"] <= cutoff].reset_index(drop=True),
                                          output.loc[output["bar_end"] <= cutoff].reset_index(drop=True))
        for mode in ("rolling", "opening"):
            expected = {ts: signal for ts, signal in trend_signals(base, config, mode).items() if ts <= cutoff}
            self.assertEqual({ts: signal for ts, signal in trend_signals(mutated, config, mode).items() if ts <= cutoff}, expected)

    def test_open_capacity_is_invariant_to_current_full_volume(self):
        config = StudyConfig()
        bars = minutes()
        replace_bar(bars, "09:35", volume=25)
        order = intent()
        options = (pd.DataFrame(), {order.time: order}, config, config.costs["normal"], "2026-01-05", "2026-01-05")
        baseline = replay(bars, *options)
        replace_bar(bars, "09:36", volume=25000, high=105)
        changed = replay(bars, *options)
        self.assertEqual(baseline.fills[0], changed.fills[0])
        self.assertEqual(changed.fills[0]["lots"], 1)

    def test_multiframe_bars_do_not_straddle_lunch(self):
        bars = minutes().assign(vwap=100.0, ema_fast=100.0, ema_slow=100.0)
        aggregation = aggregate(bars, 30)
        self.assertEqual(aggregation["bar_end"].dt.strftime("%H:%M").tolist(),
                         ["10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30", "15:00"])
