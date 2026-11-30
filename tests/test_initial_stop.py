import unittest

import pandas as pd

from intraday_lab.backtest import replay
from intraday_lab.config import StudyConfig
from intraday_lab.exits import initial_stop

from support import intent, minutes, replace_bar


class InitialStopTests(unittest.TestCase):
    def setUp(self):
        self.config = StudyConfig()

    def run_day(self, bars, order):
        return replay(bars, pd.DataFrame(), {order.time: order}, self.config, self.config.costs["normal"],
                      "2026-01-05", "2026-01-05")

    def test_atr_distance_filters_both_sides_and_rounds_outward(self):
        ext = self.config.exits
        self.assertEqual(initial_stop(100, intent(stop=98.91), ext, 0.2), 98.8)
        self.assertEqual(initial_stop(100, intent(side=-1, stop=101.09), ext, 0.2), 101.2)
        self.assertIsNone(initial_stop(100, intent(stop=99.9), ext, 0.2))
        self.assertIsNone(initial_stop(100, intent(side=-1, stop=104), ext, 0.2))

    def test_stop_wins_if_profit_threshold_and_initial_stop_share_a_bar(self):
        bars = minutes()
        replace_bar(bars, "09:36", low=98.4, high=104.0)
        sim = self.run_day(bars, intent())
        self.assertEqual(sim.trades[0]["exit_reason"], "initial_stop")
        self.assertFalse(any(event["action"] == "reached_protection_r" for event in sim.events))
        self.assertEqual(sim.fills[-1]["reference"], 98.8)

    def test_gap_stop_uses_worse_open_and_charges_adverse_cost(self):
        bars = minutes()
        replace_bar(bars, "09:37", open=97, low=96, high=98, close=97)
        sim = self.run_day(bars, intent())
        self.assertEqual(sim.trades[0]["exit_reason"], "gap_stop")
        self.assertEqual(sim.fills[-1]["reference"], 97)
        self.assertEqual(sim.fills[-1]["price"], 96.6)

    def test_break_even_does_not_retroactively_stop_the_trigger_bar(self):
        bars = minutes()
        replace_bar(bars, "09:36", high=104, low=99.4)
        sim = self.run_day(bars, intent())
        trade = sim.trades[0]
        self.assertEqual(trade["exit_bar"].strftime("%H:%M"), "09:37")
        self.assertEqual(trade["final_stop"], trade["entry_price"])
        self.assertGreaterEqual(trade["mfe_points"], 2 * trade["initial_r_points"])
        self.assertTrue(any(event["action"] == "reached_2r" for event in sim.events))
