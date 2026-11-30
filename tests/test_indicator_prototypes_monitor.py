import json
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from intraday_lab.backtest import replay
from intraday_lab.config import StudyConfig
from intraday_lab.indicator_exchange_daily import previous_winner
from intraday_lab.indicator_monitor import check_current_day, latest_snapshots, run
from intraday_lab.indicator_prototype_signals import walk_windows
from support import feature, intent, minutes, replace_bar, timestamp


class PrototypeMonitorTests(unittest.TestCase):
    def test_walk_forward_windows_use_prior_days_and_do_not_repeat_tests(self):
        dates = pd.date_range("2026-01-01", periods=15)
        cfg = {"train_days": 6, "test_days": 4, "embargo_days": 1, "minimum_test_days": 2}
        folds = list(walk_windows(dates, cfg))
        self.assertEqual(len(folds), 2)
        self.assertEqual(folds[0][1].tolist(), dates[7:10].tolist())
        self.assertEqual(folds[1][1].tolist(), dates[11:14].tolist())
        for train, test in folds:
            self.assertLess(train[-1], test[0])

    def test_delayed_target_and_stop_priority(self):
        bars = minutes()
        config = StudyConfig()
        order = replace(intent("09:35"), target=101.0)
        order_time = timestamp("09:36")
        committed = pd.DataFrame([vars(feature("09:40"))])
        sim = replay(bars, committed, {order_time: order}, config, config.costs["normal"],
                     "2026-01-05", "2026-01-05")
        self.assertEqual(sim.trades[0]["signal_time"], timestamp("09:35"))
        self.assertEqual(sim.trades[0]["order_time"], order_time)
        self.assertEqual(sim.trades[0]["exit_time"], timestamp("09:40"))
        self.assertEqual(sim.trades[0]["exit_reason"], "target_confirmed")
        replace_bar(bars, "09:39", high=102, low=98, close=101)
        stopped = replay(bars, committed, {order_time: order}, config, config.costs["normal"],
                         "2026-01-05", "2026-01-05")
        self.assertEqual(stopped.trades[0]["exit_reason"], "initial_stop")

    def test_morning_exit_removes_lunch_exposure(self):
        config = StudyConfig()
        start = timestamp("11:21")
        order = intent("11:20")
        sim = replay(minutes(), pd.DataFrame(), {start: order}, config, config.costs["normal"],
                     "2026-01-05", "2026-01-05", morning_force_exit=time(11, 25))
        self.assertEqual(sim.trades[0]["exit_time"], timestamp("11:25"))

    def test_monitor_reports_mapping_and_quality_failures(self):
        day = timestamp("00:00")
        q = pd.DataFrame({"date": day, "contract": ["000852", "IM2601"], "issues": ["missing_minutes", ""],
                          "feature_rows": [180, 240], "daily_reference": [False, False]})
        mapping = pd.DataFrame({"date": [day], "contract": ["IM2601"]})
        self.assertEqual(check_current_day(q, mapping, day),
                         ("IM2601", ["spot_minutes_incomplete", "dominant_daily_reference_unavailable"]))
        mapping["contract"] = None
        self.assertIn("dominant_mapping_unavailable", check_current_day(q, mapping, day)[1])

    def test_monitor_pre_close_emits_alert_without_a_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, manifest = root / "config.json", root / "manifest.json"
            config.write_text(json.dumps({"calendar": "cal.csv"}))
            manifest.write_text(json.dumps({"thresholds": {}}))
            (root / "cal.csv").write_text("exchange,cal_date,is_open\nCFFEX,20260105,1\n")
            out = root / "out"
            status = run(root, config, manifest, out, "2026-01-05 14:59")
            self.assertEqual(status["alerts"], ["session_not_completed"])
            self.assertFalse((out / "snapshots.csv").exists())

    def test_snapshot_keeps_only_completed_bars(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.sqlite"
            base = pd.DataFrame({"date": [str(timestamp("00:00"))] * 2, "contract": "IM2601",
                                 "bar_end": [str(timestamp("10:00")), str(timestamp("10:05"))],
                                 "close": [100, 101], "adx": 30, "ema_ratio": 0.5, "natr": 0.2,
                                 "vwap": 100, "rvol_median": 1.5, "open_interest": 100, "basis": 0, "core_ready": 1})
            with closing(sqlite3.connect(path)) as db:
                for frame in (5, 15, 30, 60):
                    base.to_sql(f"features_{frame}m", db, index=False)
            rows = latest_snapshots(path, timestamp("00:00"), timestamp("10:01"), {})
            self.assertEqual([row["close"] for row in rows], [100] * 4)

    def test_exchange_archive_winner_uses_prior_date_and_verified_eligibility(self):
        def xml(code, volume):
            return (f"<dailydata><productid>IM</productid><instrumentid>{code}</instrumentid>"
                    "<tradingday>20260105</tradingday><openprice>100</openprice><highestprice>110</highestprice>"
                    "<lowestprice>90</lowestprice><closeprice>101</closeprice>"
                    f"<volume>{volume}</volume><openinterest>1000</openinterest></dailydata>")

        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "exchange.xml"
            previous, current = timestamp("00:00"), timestamp("00:00", "2026-01-06")
            meta = pd.DataFrame({"contract": ["IM2601"], "list_date": [20251201], "last_trade_date": [20260116]})
            archive.write_text("<dailydatas>" + xml("IM2601", 300) + xml("IM2602", 100) + "</dailydatas>")
            picked = previous_winner(archive, previous, current, meta, "volume")
            self.assertEqual(picked["contract"], "IM2601")
            self.assertEqual(picked["roster"], {"IM2601": 300, "IM2602": 100})
            archive.write_text("<dailydatas>" + xml("IM2601", 300) + xml("IM2602", 400) + "</dailydatas>")
            with self.assertRaisesRegex(ValueError, "verified eligibility"):
                previous_winner(archive, previous, current, meta, "volume")
            with self.assertRaisesRegex(ValueError, "Invalid IM daily roster"):
                previous_winner(archive, current, current, meta, "volume")
