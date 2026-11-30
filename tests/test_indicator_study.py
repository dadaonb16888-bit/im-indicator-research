import unittest

import numpy as np
import pandas as pd

from intraday_lab.indicator_data import audit_minutes
from intraday_lab.indicator_labels import build_forward_labels
from intraday_lab.indicator_statistics import adjust_fdr, daily_ic, infer_mean, split_dates, study
from intraday_lab.market import SHANGHAI
from support import minutes


class SingleIndicatorStudyTests(unittest.TestCase):
    def test_label_horizons_session_boundaries_and_execution_prices(self):
        sample = minutes()
        sample["close"] = np.arange(100.0, 340.0)
        sample["open"] = sample.close - 0.25
        sample["high"], sample["low"] = sample.close + 1, sample.close - 1
        sample.loc[3, "volume"] = 0
        labels = build_forward_labels(sample, [5, 15, 30, 60], 1)
        day = labels[(labels.horizon == 5) & (labels.session == 0)].reset_index(drop=True)
        first = day.iloc[0]
        self.assertEqual(first.entry_time, first.bar_end + pd.Timedelta(minutes=1))
        self.assertEqual(first.exit_time, first.entry_time + pd.Timedelta(minutes=5))
        self.assertAlmostEqual(first.diagnostic_return, np.log(105 / 100))
        self.assertAlmostEqual(first.execution_return, 106 / 101.75 - 1)
        self.assertAlmostEqual(first.long_mfe, 107 / 101.75 - 1)
        self.assertAlmostEqual(first.short_mae, -(107 / 101.75 - 1))
        self.assertTrue(pd.isna(day.entry_time.iloc[1]))
        self.assertTrue(pd.isna(day.entry_time.iloc[-1]))
        self.assertEqual(day.diagnostic_end.iloc[-1].strftime("%H:%M"), "11:30")
        self.assertEqual(len(labels), sum(2 * (120 - h) for h in [5, 15, 30, 60]))
        with self.assertRaises(ValueError):
            build_forward_labels(sample.drop(index=22), [5], 1)

    def test_split_embargo_and_fdr(self):
        days = pd.date_range("2026-01-01", periods=10, tz=SHANGHAI)
        result = split_dates(days[::-1], [0.6, 0.2], 1)
        self.assertEqual([result[d] for d in days], ["train"] * 6 + ["embargo", "validation", "embargo", "test"])
        np.testing.assert_allclose(adjust_fdr([0.02, 0.001, 0.03, np.nan]), [0.04, 0.004, 0.04, np.nan])

    def test_daily_ic_controls_for_level_and_inference_is_repeatable(self):
        data = pd.DataFrame({
            "date": np.repeat(pd.date_range("2026-01-01", periods=3), 4),
            "feature": [1, 2, 3, 4] * 3,
            "diagnostic_return": [0, 2, 1, 3, 4, 3, 2, 1, 5, 5, 5, 5],
        })
        ic = daily_ic(data, 4)
        np.testing.assert_allclose(ic, [0.8, -1])
        cfg = {"min_ic_days": 2, "hac_lags": 1, "bootstrap_block_days": 1, "bootstrap_draws": 100, "seed": 7}
        self.assertEqual(infer_mean(ic, cfg), infer_mean(ic, cfg))

    def test_only_fully_blank_undated_rows_are_ignored(self):
        source = minutes()
        source["datetime"] = source.datetime.dt.tz_localize(None)
        days = pd.DatetimeIndex(source.date.unique())
        source = pd.concat([source, pd.DataFrame(index=[len(source)], columns=source.columns)], ignore_index=True)
        got = audit_minutes(source, "000852", days, days, None, pd.DataFrame(), None, [])
        self.assertEqual(len(got), 240)
        source.loc[240, "close"] = 100
        with self.assertRaisesRegex(ValueError, "missing timestamp"):
            audit_minutes(source, "000852", days, days, None, pd.DataFrame(), None, [])

    def test_study_uses_frozen_training_bins_and_preserves_split(self):
        observed = []
        for i, split in enumerate(["train", "train", "validation", "test"]):
            source = minutes(f"2026-01-{5 + i:02}", "IM2601").assign(split=split)
            observed.append(source)
        source = pd.concat(observed, ignore_index=True)
        keys = ["contract", "date", "bar_end", "split"]
        labels = build_forward_labels(source, [5], 1).merge(source[keys], on=keys[:-1])
        labels["diagnostic_return"] = labels.bar_end.dt.minute / 10000
        features = source[keys].assign(timeframe=5, year=2026, roll="other", trend="range", volatility="middle")
        features["score"] = features.bar_end.dt.minute + np.where(features.split.eq("test"), 100, 0)
        cfg = {"indicators": ["score"], "quantiles": 5, "min_ic_pairs": 4, "min_ic_days": 2,
               "hac_lags": 1, "bootstrap_block_days": 1, "bootstrap_draws": 10, "seed": 7, "cost_bps": [1, 3]}
        summary, quantiles, _, _, _ = study(features, labels, cfg)
        self.assertEqual(summary.n_days.tolist(), [2, 1, 1])
        self.assertEqual(quantiles.loc[quantiles.split.eq("test"), "quantile"].unique().tolist(), [5])
