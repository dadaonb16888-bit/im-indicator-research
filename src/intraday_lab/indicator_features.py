"""Contract-local features computed at completed bar times."""

import numpy as np
import pandas as pd

from .indicators import wilder_atr


def aggregate_bars(minute, size):
    if size not in (1, 5, 15, 30, 60):
        raise ValueError("Unsupported timeframe")
    minute = minute.sort_values(["contract", "bar_end"]).copy()
    typical = minute[["high", "low", "close"]].mean(axis=1)
    keys = [minute.contract, minute.date]
    volume = minute.volume.groupby(keys).cumsum()
    minute["vwap"] = (typical * minute.volume).groupby(keys).cumsum().div(volume.where(volume > 0))
    minute["bucket"] = minute.slot // size
    grouped = minute.groupby(["contract", "date", "day_no", "bucket"], sort=True)
    bars = grouped.agg(bar_end=("bar_end", "last"), open=("open", "first"), high=("high", "max"),
                       low=("low", "min"), close=("close", "last"), volume=("volume", "sum"),
                       vwap=("vwap", "last"), count=("slot", "size"))
    # nth/last can silently skip a missing final snapshot.
    last = minute.drop_duplicates(["contract", "date", "day_no", "bucket"], keep="last")
    bars["open_interest"] = last.set_index(bars.index.names).open_interest
    bars["turnover"] = grouped.turnover.sum(min_count=size)
    bars = bars[bars["count"].eq(size)].reset_index()
    ordinal = bars.day_no * (240 // size) + bars.bucket
    bars["segment"] = (ordinal.diff().ne(1) | bars.contract.ne(bars.contract.shift())).cumsum()
    return bars


def wilder(series, n):
    valid = series.dropna()
    return wilder_atr(valid, n).reindex(series.index)


def ema(series, n):
    return series.ewm(span=n, adjust=False, min_periods=n).mean()


def profile(minute, tick, coverage):
    """Approximate running profile, one minute's volume at rounded typical price."""
    results = []
    for _, group in minute.groupby(["contract", "date"], sort=False):
        volumes = {}
        for row in group.itertuples():
            level = round((row.high + row.low + row.close) / (3 * tick))
            if row.volume > 0:
                volumes[level] = volumes.get(level, 0) + row.volume
            if volumes:
                levels = sorted(volumes)
                poc = max(levels, key=volumes.get)
                lo = hi = levels.index(poc)
                total = volumes[poc]
                target = sum(volumes.values()) * coverage
                while total < target and (lo > 0 or hi + 1 < len(levels)):
                    left = volumes[levels[lo - 1]] if lo else -1
                    right = volumes[levels[hi + 1]] if hi + 1 < len(levels) else -1
                    if left >= right:
                        lo -= 1
                        total += left
                    else:
                        hi += 1
                        total += right
                values = (poc * tick, levels[lo] * tick, levels[hi] * tick)
            else:
                values = (np.nan,) * 3
            results.append((row.contract, row.bar_end, *values))
    return pd.DataFrame(results, columns=["contract", "bar_end", "poc", "val", "vah"])


def segment_features(b, cfg):
    b = b.copy()
    c, h, l = b.close, b.high, b.low
    prev = c.shift()
    fast, slow = cfg["ema"]
    b["ema_fast"], b["ema_slow"] = ema(c, fast), ema(c, slow)
    b["ema_spread"] = b.ema_fast - b.ema_slow
    b["ema_ratio"] = b.ema_fast / b.ema_slow - 1
    b["ema_slope"] = b.ema_fast.diff()
    fast, slow, signal = cfg["macd"]
    b["dif"] = ema(c, fast) - ema(c, slow)
    b["dea"] = ema(b.dif, signal)
    b["macd_hist"] = b.dif - b.dea
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    n = cfg["wilder"]
    b["atr"] = wilder(tr, n)
    b["natr"] = 100 * b.atr / c
    b["close_ema_atr"] = (c - b.ema_fast) / b.atr.replace(0, np.nan)
    up, down = h.diff(), -l.diff()
    dm_tr = wilder(tr.where(prev.notna()), n)
    for name, move, other in [("plus_di", up, down), ("minus_di", down, up)]:
        dm = move.where((move > other) & (move > 0), 0).where(prev.notna())
        b[name] = (100 * wilder(dm, n) / dm_tr).mask(dm_tr.eq(0), 0)
    total = b.plus_di + b.minus_di
    dx = (100 * (b.plus_di - b.minus_di).abs() / total).mask(total.eq(0), 0)
    b["adx"] = wilder(dx, n)
    b["di_spread"] = b.plus_di - b.minus_di
    b["adx_change"] = b.adx.diff()
    gain, loss = wilder(c.diff().clip(lower=0), n), wilder(-c.diff().clip(upper=0), n)
    b["rsi"] = (100 * gain / (gain + loss)).mask((gain + loss).eq(0), 50)
    for k in cfg["roc"]:
        b[f"roc_{k}"] = c.pct_change(k, fill_method=None)
    tp = (h + l + c) / 3
    window = tp.rolling(cfg["cci"])
    mad = window.apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    b["cci"] = (tp - window.mean()) / (0.015 * mad.replace(0, np.nan))
    period, width = cfg["bollinger"]
    window = c.rolling(period)
    b["bb_mid"] = window.mean()
    band = width * window.std(ddof=0)
    b["bb_high"], b["bb_low"] = b.bb_mid + band, b.bb_mid - band
    b["bb_width"] = 2 * band / b.bb_mid
    b["bb_pct"] = (c - b.bb_low) / (2 * band.replace(0, np.nan))
    b["bb_width_rank"] = b.bb_width.rolling(cfg["bandwidth_rank"]).rank(pct=True)
    for k in cfg["donchian"]:
        b[f"donchian_high_{k}"] = h.shift().rolling(k).max()
        b[f"donchian_low_{k}"] = l.shift().rolling(k).min()
    b["close_vs_vwap"] = c / b.vwap - 1
    b["vwap_slope"] = b.groupby("date").vwap.diff()
    b["close_vwap_atr"] = (c - b.vwap) / b.atr.replace(0, np.nan)
    for method in ("mean", "median"):
        reference = b.groupby("bucket").volume.transform(
            lambda x: getattr(x.shift().rolling(cfg["rvol_days"]), method)())
        b[f"rvol_{method}"] = b.volume / reference.replace(0, np.nan)
    for k in cfg["oi_lags"]:
        change = b.open_interest.diff(k)
        b[f"oi_change_{k}"] = change
        b[f"oi_pct_{k}"] = change / b.open_interest.shift(k).replace(0, np.nan)
        b[f"price_direction_{k}"] = np.sign(c.diff(k))
        b[f"oi_direction_{k}"] = np.sign(change)
    b["volume_to_oi"] = b.volume / b.open_interest.replace(0, np.nan)
    b["basis"] = c - b.spot_close
    b["relative_basis"] = c / b.spot_close - 1
    b["rs_im_if"] = c.pct_change(fill_method=None) - b.if_close.pct_change(fill_method=None)
    b["core_ready"] = b[["ema_slow", "macd_hist", "adx", "rsi", "atr", "bb_mid", "cci"]].notna().all(axis=1)
    return b


def align_features(base, higher, columns, prefix):
    source = higher[["contract", "date", "bar_end", *columns]].rename(
        columns={col: prefix + col for col in ["bar_end", *columns]})
    return pd.merge_asof(base.sort_values("bar_end"), source.sort_values(prefix + "bar_end"),
                         left_on="bar_end", right_on=prefix + "bar_end", by=["contract", "date"],
                         direction="backward")
