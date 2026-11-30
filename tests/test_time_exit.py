import unittest

import pandas as pd

from intraday_lab.backtest import replay
from intraday_lab.config import StudyConfig

from support import feature, intent, minutes, replace_bar, timestamp


class TimeExitTests(unittest.TestCase):
    def setUp(self):
        self.config = StudyConfig()

    def run_day(self, bars, order, features=None):
        rows = pd.DataFrame([vars(item) for item in features or []])
        return replay(bars, rows, {order.time: order}, self.config, self.config.costs["normal"], "2026-01-05", "2026-01-05")

    def test_no_progress_at_twenty_minutes(self):
        simulation = self.run_day(minutes(), intent("09:35"), [feature("09:55", bias=0, trend15=0)])
        self.assertEqual(simulation.trades[0]["exit_reason"], "time_no_progress")
        self.assertEqual(simulation.trades[0]["exit_time"], timestamp("09:55"))
        self.assertTrue(any(event["action"] == "progress_check" for event in simulation.events))

    def test_thirty_trading_minutes_exclude_lunch(self):
        simulation = self.run_day(minutes(), intent("11:20"))
        self.assertEqual(simulation.trades[0]["exit_time"], timestamp("13:20"))
        self.assertEqual(simulation.trades[0]["exit_reason"], "time_expiry")
        self.assertEqual(simulation.trades[0]["held_minutes"], 30)

    def test_end_of_day_forced_exit(self):
        bars = minutes()
        replace_bar(bars, "14:35", high=101.2)
        simulation = self.run_day(bars, intent("14:35"))
        self.assertEqual(simulation.trades[0]["exit_time"], timestamp("14:50"))
        self.assertEqual(simulation.trades[0]["exit_reason"], "day_flat")

    def test_no_tail_print_is_recorded_as_unresolved(self):
        bars = minutes()
        bars.loc[bars["datetime"] >= timestamp("14:50"), "volume"] = 0
        replace_bar(bars, "14:35", high=101.2)
        simulation = self.run_day(bars, intent("14:35"))
        self.assertFalse(simulation.trades)
        self.assertEqual(simulation.unresolved[0]["lots"], 2)
        self.assertTrue(any(item["action"] == "no_print" for item in simulation.events))
