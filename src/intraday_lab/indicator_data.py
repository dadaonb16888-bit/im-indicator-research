"""Source snapshots, market calendar, contract-day audit and prior-day mapping."""

import hashlib
import io

import numpy as np
import pandas as pd

from .market import PRICE, SHANGHAI, trading_minutes


def snapshot(path, manifest):
    content = path.read_bytes()
    manifest[str(path)] = hashlib.sha256(content).hexdigest()
    return pd.read_csv(io.BytesIO(content))


def dates(series):
    return pd.to_datetime(series.astype(str), format="%Y%m%d").dt.tz_localize(SHANGHAI)


def reference_data(root, cfg, manifest):
    cal = snapshot(root / cfg["calendar"], manifest)
    days = pd.DatetimeIndex(dates(cal.loc[cal.exchange.eq("CFFEX") & cal.is_open.eq(1), "cal_date"])).sort_values()
    meta = snapshot(root / cfg["metadata"], manifest).set_index("contract")
    for col in ["list_date", "last_trade_date"]:
        meta[col] = dates(meta[col])
    daily = snapshot(root / cfg["daily"], manifest)
    daily["date"] = dates(daily.date)
    daily = daily.set_index(["date", "contract"]).sort_index()
    if not days.is_unique or not meta.index.is_unique or not daily.index.is_unique:
        raise ValueError("Duplicate calendar, contract or daily reference key")
    return days, meta, daily


def dominant_map(days, requested, meta, daily, metric):
    if metric not in {"volume", "open_interest"}:
        raise ValueError("map_by must be volume or open_interest")
    rows = []
    for day in requested:
        pos = days.get_loc(day)
        previous = days[pos - 1] if pos else pd.NaT
        eligible = meta.index[(meta.list_date <= previous) & (meta.last_trade_date >= day)]
        previous_rows = daily.xs(previous) if previous in daily.index.levels[0] else daily.iloc[:0].droplevel(0)
        scores = previous_rows[metric].reindex(eligible)
        known = previous_rows.index.difference(meta.index).empty
        valid = known and len(scores) and np.isfinite(scores).all() and scores.ge(0).all() and scores.max() > 0
        contract = scores.sort_index().idxmax() if valid else None
        rows.append({"date": day, "source_date": previous, "contract": contract, "metric": metric,
                     "score": scores[contract] if contract else None,
                     "status": "ok" if contract else "incomplete_previous_reference"})
    return pd.DataFrame(rows)


def audit_minutes(frame, symbol, calendar, requested, tick, daily, meta_row, audits):
    frame = frame.dropna(how="all").rename(
        columns={"datetime": "timestamp", "amount": "turnover", "close_oi": "open_interest"})
    frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="raise", format="mixed").dt.tz_localize(SHANGHAI)
    if frame.timestamp.isna().any():
        raise ValueError(f"{symbol}: missing timestamp")
    frame["date"] = frame.timestamp.dt.normalize()
    frame = frame[frame.date.between(requested[0], requested[-1])].sort_values("timestamp")
    for col in [*PRICE, "volume", "turnover", "open_interest"]:
        frame[col] = pd.to_numeric(frame.get(col, np.nan), errors="coerce")
    groups = {d: g for d, g in frame.groupby("date")}
    expected = requested
    if meta_row is not None:
        expected = requested[(requested >= meta_row.list_date) & (requested <= meta_row.last_trade_date)]
    elif symbol != "000852":
        expected = pd.DatetimeIndex(list(groups))
    accepted = []
    for day in sorted(set(expected) | set(groups)):
        g = groups.get(day, frame.iloc[:0]).copy()
        grid = trading_minutes(day)
        ts = pd.DatetimeIndex(g.timestamp)
        missing = grid.difference(ts)
        duplicate = int(ts.duplicated().sum())
        prices = g[PRICE]
        invalid = (~np.isfinite(prices).all(axis=1) | prices.le(0).any(axis=1)
                   | g.high.lt(prices.max(axis=1)) | g.low.gt(prices.min(axis=1))
                   | ~np.isfinite(g.volume) | g.volume.lt(0)
                   | g[["turnover", "open_interest"]].lt(0).any(axis=1)
                   | np.isinf(g[["turnover", "open_interest"]]).any(axis=1))
        if tick:
            invalid |= ((prices / tick - (prices / tick).round()).abs() > 1e-6).any(axis=1)
        issues = []
        if len(missing):
            issues.append("missing_minutes")
        if duplicate:
            issues.append("duplicate")
        if len(ts.difference(grid)):
            issues.append("off_grid_or_end_label")
        if invalid.any():
            issues.append("invalid_values")
        if day not in calendar or day not in expected:
            issues.append("outside_calendar_or_lifetime")
        if symbol.startswith("IM") and meta_row is None:
            issues.append("missing_metadata")
        key = (day, symbol)
        if not issues and key in daily.index:
            actual = [g.open.iloc[0], g.high.max(), g.low.min(), g.close.iloc[-1], g.volume.sum()]
            if not np.allclose(actual, daily.loc[key, [*PRICE, "volume"]].to_numpy(dtype=float), atol=1e-5, rtol=0):
                issues.append("daily_ohlcv_mismatch")
        # Emit only the prefix for which each minute was observable on time.
        # End-of-day reconciliation is an audit result, never an intraday signal.
        bad_times = ts[ts.duplicated(keep=False) | invalid.to_numpy()].union(ts.difference(grid)).union(missing)
        stop = bad_times.min() if len(bad_times) else grid[-1] + pd.Timedelta(minutes=1)
        prefix = g.loc[g.timestamp.lt(stop)].copy()
        if day not in calendar or day not in expected or "missing_metadata" in issues:
            prefix = prefix.iloc[:0]
        audits.append({"date": day, "contract": symbol, "rows": len(g), "missing": len(missing),
                       "duplicate": duplicate, "invalid": int(invalid.sum()), "zero_volume": int(g.volume.eq(0).sum()),
                       "first_missing": str(missing[0]) if len(missing) else "",
                       "first_invalid": str(g.loc[invalid, "timestamp"].iloc[0]) if invalid.any() else "",
                       "daily_reference": key in daily.index, "issues": ",".join(issues),
                       "feature_rows": len(prefix), "action": "exclude_from_formal_study" if issues else "engineering_sample"})
        if len(prefix):
            prefix["contract"] = symbol
            prefix["slot"] = np.arange(len(prefix))
            prefix["day_no"] = calendar.get_loc(day)
            prefix["bar_end"] = prefix.timestamp + pd.Timedelta(minutes=1)
            accepted.append(prefix)
    return pd.concat(accepted, ignore_index=True) if accepted else frame.iloc[:0]
