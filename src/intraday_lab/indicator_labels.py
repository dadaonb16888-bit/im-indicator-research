"""Forward observations on one audited contract-session at a time."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def build_forward_labels(minutes, horizons, entry_delay_minutes):
    """Use minute closes for diagnostics and later traded bars for execution scenarios."""
    if entry_delay_minutes < 1 or not horizons or min(horizons) < 1:
        raise ValueError("Use positive horizons and at least one minute of entry delay")
    groups = minutes.groupby(["contract", "date", minutes.slot // 120], sort=True)
    outputs = []
    for (contract, day, session), source in groups:
        source = source.sort_values("slot")
        if not np.array_equal(source.slot.to_numpy(), np.arange(session * 120, (session + 1) * 120)):
            raise ValueError("Forward labels require a complete audited session")
        opening, high, low, close, volume = source[["open", "high", "low", "close", "volume"]].to_numpy().T
        ends = source.bar_end.array
        for horizon in horizons:
            if horizon >= len(source):
                continue
            signal = np.arange(len(source) - horizon)
            target = signal + horizon
            row = pd.DataFrame({
                "contract": contract, "date": day, "session": session, "bar_end": ends[signal],
                "horizon": horizon, "diagnostic_end": ends[target],
                "diagnostic_return": np.log(close[target] / close[signal]),
                "direction": np.sign(close[target] - close[signal]).astype(int),
            })
            entries = signal + 1 + entry_delay_minutes
            exits = entries + horizon - 1
            index = np.flatnonzero(exits < len(source))
            index = index[(volume[entries[index]] > 0) & (volume[exits[index]] > 0)]
            e, x = entries[index], exits[index]
            entry_price = opening[e]
            row["entry_time"] = pd.Series(pd.NaT, index=row.index, dtype=ends.dtype)
            row["exit_time"] = row.entry_time.copy()
            row.loc[index, "entry_time"] = ends[e] - pd.Timedelta(minutes=1)
            row.loc[index, "exit_time"] = ends[x]
            future_high = sliding_window_view(high, horizon).max(axis=1)[e] / entry_price - 1
            future_low = sliding_window_view(low, horizon).min(axis=1)[e] / entry_price - 1
            values = {"entry_price": entry_price, "exit_price": close[x],
                      "execution_return": close[x] / entry_price - 1,
                      "long_mfe": np.maximum(future_high, 0), "long_mae": np.minimum(future_low, 0),
                      "short_mfe": np.maximum(-future_low, 0), "short_mae": np.minimum(-future_high, 0)}
            for name, data in values.items():
                row[name] = np.nan
                row.loc[index, name] = data
            outputs.append(row)
    return pd.concat(outputs, ignore_index=True)
