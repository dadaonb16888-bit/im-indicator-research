"""Causal minute and multi-timeframe indicators for the trend strategy."""

import numpy as np
import pandas as pd

from .config import SignalConfig


def wilder_atr(tr: pd.Series, period: int) -> pd.Series:
    # Same seed and recurrence as the workspace's reproducible IM backtest.
    values = tr.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    if len(values) >= period:
        result[period - 1] = values[:period].mean()
        for index in range(period, len(values)):
            result[index] = (result[index - 1] * (period - 1) + values[index]) / period
    return pd.Series(result, index=tr.index)


def add_emas(bars: pd.DataFrame, config: SignalConfig) -> None:
    groups = bars.groupby("contract")["close"]
    for key, period in (("ema_fast", config.fast_ema), ("ema_slow", config.slow_ema)):
        bars[key] = groups.transform(lambda close: close.ewm(span=period, adjust=False, min_periods=period).mean())


def aggregate(minute: pd.DataFrame, size: int) -> pd.DataFrame:
    groups = minute.assign(bucket=minute["slot"] // size).groupby(["date", "contract", "session", "bucket"], sort=True)
    bars = groups.agg(
        bar_end=("bar_end", "last"), open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), vwap=("vwap", "last"), count=("slot", "size"),
        minute_fast=("ema_fast", "last"), minute_slow=("ema_slow", "last"),
    ).reset_index()
    return bars.loc[bars["count"] == size].reset_index(drop=True)


def prepare_features(source: pd.DataFrame, config: SignalConfig) -> pd.DataFrame:
    minute = source.copy()
    typical = (minute["high"] + minute["low"] + minute["close"]) / 3
    cumulative_volume = minute["volume"].groupby(minute["date"]).cumsum()
    minute["vwap"] = (typical * minute["volume"]).groupby(minute["date"]).cumsum() / cumulative_volume.replace(0, np.nan)
    add_emas(minute, config)
    bars = aggregate(minute, 5)
    previous = bars.groupby("contract")["close"].shift(1)
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - previous).abs(), (bars["low"] - previous).abs()], axis=1).max(axis=1)
    bars["atr"] = tr.groupby(bars["contract"]).transform(lambda series: wilder_atr(series, config.atr_period))
    day = bars.groupby("date")
    bars["vwap_slope"] = day["vwap"].diff(config.slope_bars) / config.slope_bars
    bars["previous_close_5m"] = day["close"].shift(1)
    session = bars.groupby(["date", "session"])
    bars["rolling_high"] = session["high"].transform(lambda x: x.shift(1).rolling(config.breakout_bars).max())
    bars["rolling_low"] = session["low"].transform(lambda x: x.shift(1).rolling(config.breakout_bars).min())
    first = bars.loc[bars["bucket"] < config.opening_range_bars].groupby("date").agg(opening_high=("high", "max"), opening_low=("low", "min"))
    bars = bars.join(first, on="date")
    bars.loc[bars["bucket"] < config.opening_range_bars, ["opening_high", "opening_low"]] = np.nan
    bars["volume_ref"] = bars.groupby(["contract", "bucket"])["volume"].transform(
        lambda series: series.where(series > 0).shift(1).rolling(config.volume_days, min_periods=config.min_volume_days).median()
    )
    for size in (15, 30):
        higher = aggregate(minute, size)
        add_emas(higher, config)
        columns = ["bar_end", "contract", "close", "ema_fast", "ema_slow"]
        higher = higher[columns].rename(columns={key: f"m{size}_{key}" for key in columns[2:]})
        bars = pd.merge_asof(bars, higher, on="bar_end", by="contract", direction="backward")
    for size in (15, 30):
        last = bars[f"m{size}_close"]
        fast, slow = bars[f"m{size}_ema_fast"], bars[f"m{size}_ema_slow"]
        bars[f"trend{size}"] = np.select([(last > fast) & (fast > slow), (last < fast) & (fast < slow)], [1, -1], default=0)
    diff = bars["close"] - bars["vwap"]
    bars["bias"] = np.select([
        (diff > 0) & (bars["vwap_slope"] > 0) & bars["trend15"].eq(1) & bars["trend30"].eq(1),
        (diff < 0) & (bars["vwap_slope"] < 0) & bars["trend15"].eq(-1) & bars["trend30"].eq(-1),
    ], [1, -1], default=0)
    atr_ratio = bars["atr"] / bars["close"]
    prior = atr_ratio.groupby(bars["contract"]).shift(1).groupby(bars["contract"])
    low, high = [prior.transform(lambda x: x.rolling(48, min_periods=24).quantile(q)) for q in (1 / 3, 2 / 3)]
    bars["volatility"] = np.select([low.isna(), atr_ratio < low, atr_ratio > high], ["unknown", "low", "high"], default="mid")
    return bars
