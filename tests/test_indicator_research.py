import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from intraday_lab.indicator_data import audit_minutes, dominant_map
from intraday_lab.indicator_features import aggregate_bars, align_features, profile, segment_features
from intraday_lab.indicator_run import build
from support import minutes, timestamp


CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/indicator_research.json").read_bytes())


def sample(day="2026-01-05", number=0):
    frame = minutes(day).assign(day_no=number, turnover=np.nan)
    frame["close"] = np.arange(100.0, 340.0)
    frame["open"] = frame.close
    frame["high"], frame["low"] = frame.close + 1, frame.close - 1
    frame["open_interest"] = frame.close + 1000
    return frame


class FeatureTests(unittest.TestCase):
    def test_reference_values_and_warmup(self):
        bars = aggregate_bars(sample(), 1)
        b = segment_features(bars.assign(spot_close=100.0, if_close=200.0), CFG)
        self.assertTrue(np.isnan(b.rsi[13]))
        self.assertEqual(b.rsi[14], 100)
        self.assertEqual(b.atr[13], 2)
        self.assertAlmostEqual(b.natr[13], 200 / 113)
        self.assertEqual(b.adx.first_valid_index(), 27)
        self.assertEqual(b.adx[27], 100)
        self.assertEqual(b.plus_di[14], 50)
        self.assertEqual(b.minus_di[14], 0)
        self.assertAlmostEqual(b.ema_fast[19], 119 - 9.5 * (1 - (19 / 21) ** 19))
        self.assertAlmostEqual(b.macd_hist[239], 0, places=6)
        self.assertAlmostEqual(b.bb_high[19], 109.5 + 2 * np.sqrt(33.25))
        self.assertAlmostEqual(b.cci[19], 9.5 / (0.015 * 5))
        self.assertEqual(b.oi_change_5[5], 5)
        self.assertEqual(b.basis[50], 50)
        self.assertAlmostEqual(b.rs_im_if[1], 0.01)
        self.assertEqual(b.donchian_high_20[20], 120)
        self.assertEqual(b.index[b.core_ready][0], 59)

    def test_profiles_reset_and_same_slot_volume(self):
        frames = [sample(day, idx) for idx, day in enumerate(["2026-01-05", "2026-01-06", "2026-01-07"])]
        for idx, frame in enumerate(frames):
            frame.loc[0, "volume"] = (idx + 1) * 100
        minute = pd.concat(frames, ignore_index=True)
        levels = profile(frames[0].iloc[:3], 1, 0.70)
        self.assertEqual(levels.loc[2, ["poc", "val", "vah"]].tolist(), [100, 100, 102])
        bars = aggregate_bars(minute, 1)
        b = segment_features(bars.assign(spot_close=np.nan, if_close=np.nan), {**CFG, "rvol_days": 2})
        self.assertEqual(b.vwap.iloc[480], 100)
        self.assertAlmostEqual(b.rvol_median.iloc[480], 2)
        self.assertTrue(b.rvol_mean.iloc[:480].isna().all())
        self.assertTrue(b.basis.isna().all())

    def test_future_mutation_session_grid_and_alignment(self):
        minute = sample()
        future = minute.bar_end.gt(timestamp("10:00"))
        changed = minute.copy()
        changed.loc[future, ["open", "high", "low", "close", "volume"]] *= 100
        def minute_features(source):
            return segment_features(aggregate_bars(source, 1).assign(spot_close=100, if_close=200), CFG)
        pd.testing.assert_frame_equal(minute_features(minute).iloc[:30], minute_features(changed).iloc[:30])
        def compute(source):
            high = segment_features(aggregate_bars(source, 30).assign(spot_close=100, if_close=200), CFG)
            return align_features(aggregate_bars(source, 5), high, ["close"], "m30_")
        base, altered = compute(minute), compute(changed)
        pd.testing.assert_frame_equal(base.iloc[:6], altered.iloc[:6])
        self.assertTrue(base.m30_close.iloc[:5].isna().all())
        self.assertEqual(base.m30_close.iloc[5], 129)
        self.assertEqual(list(aggregate_bars(minute, 60).bar_end.dt.strftime("%H:%M")),
                         ["10:30", "11:30", "14:00", "15:00"])

    def test_duplicates_missing_and_invalid_are_auditable(self):
        raw = sample().iloc[:6].copy()
        raw.datetime = raw.datetime.dt.tz_localize(None)
        raw.loc[4, "low"] = 200
        days = pd.DatetimeIndex([timestamp("00:00")])
        issues = []
        g = audit_minutes(pd.concat([raw, raw.iloc[[3]]]), "000852", days, days,
                          None, pd.DataFrame(), None, issues)
        self.assertEqual(len(g), 3)
        self.assertEqual([issues[0][k] for k in ("duplicate", "missing", "invalid")], [1, 234, 1])

    def test_contract_mapping_ignores_today_and_blocks_missing_candidate(self):
        days = pd.date_range(timestamp("00:00"), periods=3)
        meta = pd.DataFrame({"list_date": days[0], "last_trade_date": days[-1]}, index=["IM2601", "IM2602"])
        keys = pd.MultiIndex.from_product([days, meta.index], names=["date", "contract"])
        daily = pd.DataFrame({"volume": [100, 40, 30, 200, 10000, 1]}, index=keys)
        mapped = dominant_map(days, days[1:], meta, daily, "volume")
        self.assertEqual(mapped.contract.tolist(), ["IM2601", "IM2602"])
        daily = daily.drop((days[0], "IM2602"))
        self.assertTrue(pd.isna(dominant_map(days, days[1:], meta, daily, "volume").contract.iloc[0]))

    def test_csv_to_sqlite_and_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(CFG, calendar="calendar.csv", metadata="meta.csv", daily="daily.csv", raw=".", spot="spot.csv")
            config = root / "cfg.json"
            config.write_text(json.dumps(cfg), encoding="utf-8")
            pd.DataFrame({"exchange": "CFFEX", "cal_date": [20260105, 20260106], "is_open": 1}).to_csv(root / cfg["calendar"], index=False)
            pd.DataFrame([["IM2601", 20260101, 20260116]], columns=["contract", "list_date", "last_trade_date"]).to_csv(root / cfg["metadata"], index=False)
            pd.DataFrame([["IM2601", 20260105, 500]], columns=["contract", "date", "volume"]).to_csv(root / cfg["daily"], index=False)
            raw = sample("2026-01-06").iloc[:10].copy()
            raw.datetime = raw.datetime.dt.tz_localize(None)
            raw[["datetime", "open", "high", "low", "close", "volume"]].to_csv(root / cfg["spot"], index=False)
            (root / "IM2601_1分钟.csv").write_bytes((root / cfg["spot"]).read_bytes())
            runs = []
            for name in ["one", "two"]:
                out = root / name
                counts = build(config, root, "2026-01-06", "2026-01-06", out)
                self.assertEqual(counts, {1: 10, 5: 2, 15: 0, 30: 0, 60: 0})
                db = sqlite3.connect(out / "features.sqlite")
                try:
                    runs.append(pd.read_sql("select * from features_1m order by bar_end", db))
                finally:
                    db.close()
            pd.testing.assert_frame_equal(*runs)
            self.assertTrue(runs[0].open_interest.isna().all())
            self.assertTrue(runs[0].basis.eq(0).all())
