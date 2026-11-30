import unittest

import numpy as np
import pandas as pd

from intraday_lab.indicator_incremental import KEYS, evaluate, prepare, ridge
from intraday_lab.market import SHANGHAI


class IncrementalStudyTests(unittest.TestCase):
    def test_previous_returns_and_states_are_available_at_decision_time(self):
        times = pd.DatetimeIndex(["2026-01-05 09:35", "2026-01-05 09:40", "2026-01-05 09:50",
                                  "2026-01-06 09:35", "2026-01-06 09:40"], tz=SHANGHAI)
        features = pd.DataFrame({"bar_end": times, "date": times.normalize(), "contract": "IM2601",
                                 "split": ["train"] * 3 + ["test"] * 2, "timeframe": 5,
                                 "adx": [10, 20, 30, 40, 80], "natr": [1, 2, 3, 4, 8],
                                 "ema_ratio": [-1, 1, 1, -1, 1]})
        labels = features.loc[[0, 0, 3], KEYS].reset_index(drop=True)
        labels["horizon"] = [5, 15, 5]
        labels["diagnostic_end"] = times[[1, 2, 4]]
        labels["diagnostic_return"] = [0.01, 0.05, -0.02]
        base, thresholds = prepare(features, labels)
        self.assertTrue(pd.isna(base.past_return_5m.iloc[0]))
        self.assertEqual(base.past_return_5m.iloc[1], 0.01)
        self.assertEqual(base.past_return_15m.iloc[2], 0.05)
        self.assertEqual(base.trend.tolist(), ["range", "up", "up", "down", "up"])
        features.loc[features.split.eq("test"), ["adx", "natr"]] *= 100
        labels.loc[2, "diagnostic_return"] = 10
        changed, changed_thresholds = prepare(features, labels)
        self.assertEqual(thresholds, changed_thresholds)
        pd.testing.assert_frame_equal(changed.iloc[:3], base.iloc[:3])

    def test_ridge_a_point_prediction_is_independent_of_other_queries(self):
        train = np.arange(12.0).reshape(6, 2)
        y = train[:, 0] - 12
        a = np.array([[5, 6], [9, 4]])
        b = np.array([[5, 6], [-1e8, 1e8]])
        self.assertAlmostEqual(ridge(train, y, a, 0.01)[0], ridge(train, y, b, 0.01)[0])

    def test_paired_sample_and_ablations(self):
        frames = []
        for i, split in enumerate(["train", "train", "validation", "validation", "test", "test"]):
            date = pd.Timestamp("2026-01-05", tz=SHANGHAI) + pd.Timedelta(days=i)
            x = np.array([-1, -0.3, 0.3, 1]) * (-1) ** i
            frames.append(pd.DataFrame({
                "contract": "IM2601", "date": date, "bar_end": date + pd.to_timedelta([575, 580, 585, 590], unit="min"),
                "split": split, "timeframe": 5, "clock_minute": [575, 580, 585, 590],
                "past_return_5m": 0.0, "past_return_15m": 0.0, "predictor": x,
                "missing": [0.1, np.nan, 0.3, 0.4], "trend": "range", "volatility": "middle"}))
        features = pd.concat(frames, ignore_index=True)
        labels = features[KEYS].assign(horizon=5, execution_return=features.predictor / 100)
        parent = {"indicators": ["predictor", "missing"], "min_ic_days": 2, "hac_lags": 1, "seed": 7,
                  "bootstrap_block_days": 1, "bootstrap_draws": 10, "fdr_alpha": 0.05}
        cfg = {"groups": {"a": ["predictor"], "b": ["missing"]}, "targets": ["execution_return"],
               "ridge_alpha": 0.01, "min_days_per_split": 2}
        results, strata = evaluate(features, labels, parent, cfg)
        test = results.loc[results.split.eq("test")].set_index("variant")
        self.assertEqual(test.at["predictor", "n"], 8)
        self.assertGreater(test.at["predictor", "delta_r2"], 0.9)
        self.assertEqual(test.loc[["all_groups", "a", "b"], "n"].tolist(), [6, 6, 6])
        self.assertGreater(test.at["a", "delta_r2"], test.at["b", "delta_r2"])
        self.assertEqual(set(strata.state), {"range", "middle"})
