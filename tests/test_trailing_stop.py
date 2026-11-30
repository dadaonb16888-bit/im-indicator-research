import unittest
from dataclasses import replace
from types import SimpleNamespace

from intraday_lab.config import ExitConfig
from intraday_lab.exits import ExitEngine, TrendPosition

from support import feature, intent, timestamp


class TrailingTests(unittest.TestCase):
    def check_trailing(self, side):
        rules = replace(ExitConfig(), protection="original", chandelier_bars=2, chandelier_multiple=2.0,
                        structure_exit=False, reversal_exit=False, vwap_exit=False)
        engine = ExitEngine(rules, 0.2, 200)
        pos = TrendPosition(intent(side=side), 1, timestamp("09:36"), 100, 100 - 2 * side, 2, 6000)
        price_path = [(106, 99), (108, 105), (107, 105), (107, 105)] if side == 1 else [(101, 94), (95, 92), (95, 93), (95, 93)]
        stops = []
        for index, ((high, low), atr) in enumerate(zip(price_path, (1.0, 1.0, 1.0, 10.0)), 1):
            time = f"09:{35 + index * 5:02d}"
            candle = SimpleNamespace(high=high, low=low, close=(high + low) / 2, bar_end=timestamp(time), volume=100)
            engine.close_minute(pos, candle, feature(time, atr=atr))
            stops.append(pos.stop)
        self.assertEqual(stops, [100 + 4 * side, 100 + 6 * side, 100 + 6 * side, 100 + 6 * side])
        self.assertEqual(pos.state, "TRAILING")
        self.assertEqual(len(pos.completed_extremes), 2)

    def test_long_chandelier_tightens_without_widening(self):
        self.check_trailing(1)

    def test_short_chandelier_tightens_without_widening(self):
        self.check_trailing(-1)
