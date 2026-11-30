import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from intraday_lab.market import load_market

from support import minutes, timestamp


class MarketTests(unittest.TestCase):
    def test_inferred_labels_require_opt_in_and_end_labels_are_quarantined(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            minute = root / "期货/股指期货/分钟_当月下月_拼接/中证1000_IM_1分钟_当月下月拼接.csv"
            daily = root / "期货/股指期货/日线_当月下月_拼接/中证1000_IM_日线_当月下月拼接.csv"
            calendar = root / "指数/股指/日线_指数/中证1000_000852_指数日线.csv"
            for file in (minute, daily, calendar):
                file.parent.mkdir(parents=True, exist_ok=True)
            raw = pd.concat([minutes(), minutes("2026-01-06"), minutes("2026-01-07").iloc[:-1]])
            raw.loc[raw["date"] == timestamp("00:00", "2026-01-06"), "datetime"] += pd.Timedelta(minutes=1)
            raw["datetime"] = raw["datetime"].dt.tz_localize(None)
            raw.to_csv(minute, index=False)
            roster = pd.DataFrame({"datetime": ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"],
                                   "contract": "IM2601", "close": 100.0})
            roster.to_csv(daily, index=False)
            roster[["datetime"]].to_csv(calendar, index=False)
            strict = load_market(root, "IM", timestamp("00:00", "2026-01-08"), allow_grid_inference=False)
            self.assertTrue(strict.minute.empty)
            self.assertEqual(strict.coverage["issue"].iloc[0], "unverified_start_label_provenance")
            diagnostic = load_market(root, "IM", timestamp("00:00", "2026-01-08"), allow_grid_inference=True)
            self.assertEqual(len(diagnostic.minute), 240)
            self.assertEqual(diagnostic.coverage["issue"].iloc[1:].tolist(),
                             ["unverified_end_label", "incomplete_or_unaligned_minutes", "missing_session"])
            evidence = root / "reviewed.json"
            manifest = {"minute_sha256": hashlib.sha256(minute.read_bytes()).hexdigest(),
                        "calendar_source": "synthetic calendar fixture",
                        "dates": [{"date": "2026-01-06", "contract": "IM2601", "label": "end",
                                   "lower_limit": 90.0, "upper_limit": 110.0, "source": "synthetic vendor fixture"}]}
            evidence.write_text(json.dumps(manifest), encoding="utf-8")
            reviewed = load_market(root, "IM", timestamp("00:00", "2026-01-08"), reviewed_rules=evidence)
            self.assertEqual(len(reviewed.minute), 240)
            self.assertEqual(reviewed.minute["datetime"].iloc[0], timestamp("09:30", "2026-01-06"))
            self.assertEqual(reviewed.minute["source_datetime"].iloc[0], timestamp("09:31", "2026-01-06"))
            self.assertEqual(reviewed.minute["upper_limit"].iloc[0], 110.0)
            manifest["minute_sha256"] = "wrong"
            evidence.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "snapshot SHA-256"):
                load_market(root, "IM", timestamp("00:00", "2026-01-08"), reviewed_rules=evidence)
