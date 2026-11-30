"""Causal completed-bar inputs and entry rules for the three IM prototypes."""

import numpy as np
import pandas as pd

from .indicator_features import aggregate_bars, align_features, segment_features
from .trend import EntryIntent


PROTOTYPES = ("breakout", "pullback", "range_reversal")


def build_signal_bars(minutes, config, window):
    enriched = {}
    for size in (5, 30, 60):
        bars = aggregate_bars(minutes, size).assign(spot_close=np.nan, if_close=np.nan)
        features = [segment_features(group, config) for _, group in bars.groupby("segment")]
        enriched[size] = pd.concat(features, ignore_index=True)
    base = enriched[5]
    base["session"] = base.bucket // 24
    groups = base.groupby(["date", "contract", "session"])
    for column in ["high", "low", "volume", "close", "vwap", "atr", "rsi", "bb_pct"]:
        base[f"previous_{column}"] = groups[column].shift()
    base["volume_before_pullback"] = groups.volume.shift(2)
    base["breakout_high"] = groups.high.transform(lambda x: x.shift().rolling(window).max())
    base["breakout_low"] = groups.low.transform(lambda x: x.shift().rolling(window).min())
    base = align_features(base, enriched[30], ["adx", "di_spread"], "m30_")
    return align_features(base, enriched[60], ["ema_ratio"], "m60_")


def fit_thresholds(train, cfg):
    return {
        "trend": train.m30_adx.quantile(cfg["trend_adx_quantile"]),
        "range": train.m30_adx.quantile(cfg["range_adx_quantile"]),
        "rvol": train.rvol_median.quantile(cfg["breakout_volume_quantile"]),
        "natr_low": train.natr.quantile(1 / 3),
        "natr_high": train.natr.quantile(2 / 3),
    }


def signal_intents(bars, cfg, thresholds):
    test = bars.copy()
    trend = test.m30_adx.ge(thresholds["trend"])
    up, down = trend & test.m60_ema_ratio.gt(0) & test.m30_di_spread.gt(0), trend & test.m60_ema_ratio.lt(0) & test.m30_di_spread.lt(0)
    test["bias"] = np.select([up, down], [1, -1], default=0)
    test["trend15"] = test.bias
    test["trend_strength"] = trend
    ranging = test.m30_adx.le(thresholds["range"])
    test["regime"] = np.select([up, down, ranging], ["trend_up", "trend_down", "range"], default="mixed")
    test["volatility"] = np.select(
        [test.natr.isna(), test.natr.le(thresholds["natr_low"]), test.natr.ge(thresholds["natr_high"])],
        ["unknown", "low", "high"], default="middle")
    rvol = test.rvol_median.ge(thresholds["rvol"])
    pullback = (test.previous_close.sub(test.previous_vwap).abs().le(cfg["pullback_band_atr"] * test.previous_atr)
                & test.previous_volume.lt(test.volume_before_pullback) & test.volume.gt(test.previous_volume))
    low_rsi = cfg["range_rsi_oversold"]
    candidates = {
        "breakout": (up & rvol & test.close.gt(test.breakout_high), down & rvol & test.close.lt(test.breakout_low)),
        "pullback": (up & pullback & test.close.gt(test.previous_high) & test.close.gt(test.vwap),
                     down & pullback & test.close.lt(test.previous_low) & test.close.lt(test.vwap)),
        "range_reversal": (
            ranging & test.previous_bb_pct.lt(0) & test.previous_rsi.le(low_rsi)
            & test.bb_pct.gt(0) & test.close.lt(test.vwap) & test.close.gt(test.previous_close),
            ranging & test.previous_bb_pct.gt(1) & test.previous_rsi.ge(100 - low_rsi)
            & test.bb_pct.lt(1) & test.close.gt(test.vwap) & test.close.lt(test.previous_close)),
    }
    eligible = (test.atr.gt(0) & ~test.bucket.isin([23, 47]))
    delay = pd.Timedelta(minutes=cfg["signal_delay_minutes"])
    period = pd.Timedelta(minutes=5)
    results = {}
    for name, (long, short) in candidates.items():
        side = np.select([long, short], [1, -1], default=0)
        chosen = test.assign(side=side).loc[(side != 0) & eligible]
        intents = {}
        for row in chosen.itertuples():
            target = row.vwap if name == "range_reversal" else None
            if name == "breakout":
                invalidation = row.breakout_high if row.side == 1 else row.breakout_low
            elif name == "pullback":
                invalidation = row.previous_low if row.side == 1 else row.previous_high
            else:
                invalidation = row.close - row.side * row.atr * cfg["stop_atr"]
            setup = row.bar_end if name == "breakout" else row.bar_end - period
            intents[row.bar_end + delay] = EntryIntent(
                row.bar_end, row.contract, row.side, row.close - row.side * row.atr * cfg["stop_atr"],
                row.atr, invalidation, name, setup, setup, row.rvol_median, row.volatility, row.regime, target)
        results[name] = intents
    return test, results


def walk_windows(admitted, settings):
    train_size, width = settings["train_days"], settings["test_days"]
    purge = settings["embargo_days"]
    for stop in range(train_size, len(admitted), width):
        train = admitted[stop - train_size:stop]
        test = admitted[stop + purge:stop + width]
        if len(test) >= settings["minimum_test_days"]:
            yield train, test
