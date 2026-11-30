from types import SimpleNamespace

import pandas as pd

from intraday_lab.market import SHANGHAI, trading_minutes
from intraday_lab.trend import EntryIntent


def timestamp(hm, day="2026-01-05"):
    return pd.Timestamp(f"{day} {hm}", tz=SHANGHAI)


def minutes(day="2026-01-05", contract="IM2601"):
    start = timestamp("00:00", day)
    labels = trading_minutes(start)
    return pd.DataFrame({"date": start, "contract": contract, "datetime": labels,
                         "bar_end": labels + pd.Timedelta(minutes=1), "slot": range(240),
                         "session": [0] * 120 + [1] * 120, "previous_close": 100.0,
                         "open": 100.0, "high": 100.2, "low": 99.8, "close": 100.0, "volume": 100.0})


def intent(hm="09:36", side=1, contract="IM2601", atr=2.0, stop=None):
    end = timestamp(hm)
    return EntryIntent(end, contract, side, (98.8 if side == 1 else 101.2) if stop is None else stop,
                       atr, 98.0 if side == 1 else 102.0, "rolling_breakout",
                       end - pd.Timedelta(minutes=10), end - pd.Timedelta(minutes=5), 1.8, "mid")


def replace_bar(frame, hm, **changes):
    for key, value in changes.items():
        frame.loc[frame["datetime"] == timestamp(hm), key] = value


def feature(end="09:40", **values):
    return SimpleNamespace(**{"bar_end": timestamp(end), "atr": 1.0, "close": 101.0, "bias": 1,
                              "trend15": 1, "vwap": 100.0, "vwap_slope": 0.5, **values})
