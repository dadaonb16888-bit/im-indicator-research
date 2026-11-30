import unittest
from dataclasses import replace
from datetime import date

import pandas as pd

from intraday_lab.backtest import replay
from intraday_lab.config import StudyConfig

from support import feature, intent, minutes, replace_bar, timestamp


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.config = StudyConfig()

    def run_day(self, bars, orders, cost="normal", config=None, features=()):
        config = config or self.config
        return replay(bars, pd.DataFrame([vars(item) for item in features]), {order.time: order for order in orders},
                      config, config.costs[cost], "2026-01-05", "2026-01-05")

    def test_continued_advance_reaches_two_r_and_exits_afterward(self):
        bars = minutes()
        for hm, level in (("09:36", 101.0), ("09:37", 102.2), ("09:38", 104.0), ("09:39", 107.0)):
            replace_bar(bars, hm, open=level, high=level + 0.2, low=level - 0.2, close=level)
        sim = self.run_day(bars, [intent(atr=3)], features=(feature("09:40", atr=1.0),))
        self.assertEqual(len(sim.trades), 1)
        self.assertGreaterEqual(sim.trades[0]["mfe_points"], 2 * sim.trades[0]["initial_r_points"])
        self.assertTrue(any(item["action"] == "chandelier" for item in sim.events))

    def test_duplicate_signal_is_cancelled_while_holding(self):
        sim = self.run_day(minutes(), [intent(), intent("09:37")])
        self.assertEqual(len(sim.trades), 1)
        self.assertTrue(any(item["action"] == "position_busy" and item["state"] == "CANCELLED" for item in sim.events))

    def test_fee_effective_date_and_stressed_execution_costs(self):
        bars = minutes()
        replace_bar(bars, "09:35", volume=300)
        replace_bar(bars, "09:36", volume=300)
        replace_bar(bars, "09:37", open=97, low=96, high=98, close=97)
        baseline = self.run_day(bars, [intent(atr=3)]).trades[0]
        stress = self.run_day(bars, [intent(atr=3)], "stress").trades[0]
        self.assertLess(stress["net_pnl"], baseline["net_pnl"])
        self.assertGreater(stress["impact"], baseline["impact"])
        self.assertGreater(self.config.fee_on(date(2023, 3, 17)).close_today_rate,
                           self.config.fee_on(date(2023, 3, 20)).close_today_rate)
        self.assertAlmostEqual(baseline["net_pnl"], baseline["gross_pnl"] - sum(baseline[key] for key in ["slippage", "spread", "impact", "fee"]))

    def test_different_contract_is_cancelled_on_roll(self):
        sim = self.run_day(minutes(contract="IM2602"), [intent()])
        self.assertFalse(sim.fills)
        self.assertEqual(sim.events[-1]["action"], "session_contract_or_cutoff")

    def test_missing_next_minute_and_lunch_do_not_carry_entry(self):
        bars = minutes()
        bars = bars.loc[bars["datetime"] != timestamp("09:36")]
        sim = self.run_day(bars, [intent(), intent("09:37"), intent("11:30"), intent("13:00")])
        self.assertFalse(sim.fills)
        failures = [item["action"] for item in sim.events if item["state"] == "CANCELLED"]
        self.assertEqual(failures, ["missing_execution_bar", "session_contract_or_cutoff",
                                   "missing_execution_bar", "session_contract_or_cutoff"])

    def test_partial_entry_is_cancelled_after_available_capacity(self):
        bars = minutes()
        replace_bar(bars, "09:35", volume=25)
        sim = self.run_day(bars, [intent()])
        entry = next(item for item in sim.events if item["action"] == "entry_fill")
        self.assertEqual((entry["requested_lots"], entry["lots"], entry["ioc_unfilled"]), (2, 1, 1))

    def test_partial_profit_uses_next_open_and_reconciles_lots(self):
        bars = minutes()
        replace_bar(bars, "09:36", high=102.8, close=102.4)
        replace_bar(bars, "09:37", open=102, high=102.6, low=102, close=102.4)
        replace_bar(bars, "09:38", open=97, high=98, low=96, close=97)
        config = replace(self.config, exits=replace(self.config.exits, protection="partial"))
        sim = self.run_day(bars, [intent()], config=config)
        self.assertEqual([(row["reason"], row["lots"]) for row in sim.fills], [("entry", 2), ("partial_profit", 1), ("gap_stop", 1)])
        self.assertEqual(sim.fills[1]["time"], timestamp("09:37"))
        self.assertAlmostEqual(sim.daily[0]["cash_change"], sim.trades[0]["net_pnl"])

    def test_limit_blocks_stop_and_then_executes_recovery(self):
        bars = minutes()
        replace_bar(bars, "09:37", open=90, high=90, low=90, close=90)
        replace_bar(bars, "09:38", open=92, high=93, low=91, close=92)
        sim = self.run_day(bars, [intent()])
        self.assertTrue(any(item["action"] == "indicative_price_limit" for item in sim.events))
        self.assertEqual(sim.trades[0]["exit_time"], timestamp("09:38"))
        self.assertEqual(sim.fills[-1]["reference"], 92)

    def test_single_trade_at_a_time_allows_an_afternoon_reentry(self):
        bars = minutes()
        replace_bar(bars, "09:37", open=97, high=98, low=96, close=97)
        afternoon = replace(intent("14:05"), kind="afternoon_continuation")
        sim = self.run_day(bars, [intent(), afternoon])
        self.assertEqual([row["kind"] for row in sim.trades], ["rolling_breakout", "afternoon_continuation"])
