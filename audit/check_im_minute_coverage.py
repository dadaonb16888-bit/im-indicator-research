"""Compare the local near-month series and prior-day-volume mapping by session."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from intraday_lab.indicator_data import dominant_map, reference_data, snapshot
from intraday_lab.market import PRICE, ROOT, SHANGHAI, trading_minutes


LINKED = "中证1000_IM_1分钟_当月下月拼接.csv"
FIELDS = [*PRICE, "volume"]


def minute_sessions(frame, value, days, daily, tick=None):
    timestamps = pd.to_datetime(frame.datetime, format="mixed").dt.tz_localize(SHANGHAI)
    frame = frame.assign(timestamp=timestamps, date=timestamps.dt.normalize(), contract=value).sort_values("timestamp")
    for (day, contract), group in frame.groupby(["date", "contract"], sort=False):
        labels = pd.DatetimeIndex(group.timestamp)
        expected = trading_minutes(day)
        grid = ("start" if labels.equals(expected) else
                "end" if labels.equals(expected + pd.Timedelta(minutes=1)) else "incomplete_or_mixed")
        key = (day, contract)
        row = {"date": day, "contract": contract, "rows": len(group), "grid": grid,
               "duplicate": int(labels.duplicated().sum()), "volume": group.volume.sum(),
               "daily_volume": None, "daily_match": None, "valid": False}
        values = group[FIELDS].to_numpy(dtype=float)
        prices = values[:, :4]
        tick_ok = tick is None or np.allclose(prices / tick, np.round(prices / tick), atol=1e-6, rtol=0)
        row["valid"] = bool(day in days and np.isfinite(values).all() and (prices > 0).all()
                            and (values[:, 4] >= 0).all() and tick_ok
                            and (prices[:, 1] >= prices.max(axis=1)).all()
                            and (prices[:, 2] <= prices.min(axis=1)).all())
        if key in daily.index:
            reference = daily.loc[key, FIELDS].to_numpy(dtype=float)
            actual = [group.open.iloc[0], group.high.max(), group.low.min(), group.close.iloc[-1], row["volume"]]
            row["daily_match"] = bool(np.allclose(actual, reference, atol=1e-5, rtol=0))
            row["daily_volume"] = reference[-1]
        yield row


def audit(config, root, out):
    cfg = json.loads(config.read_bytes())
    manifest = {}
    days, meta, daily = reference_data(root, cfg, manifest)
    raw_dir = root / cfg["raw"]
    linked = snapshot(raw_dir.parent / LINKED, manifest)
    spot = snapshot(root / cfg["spot"], manifest)
    linked_days = pd.DataFrame(minute_sessions(linked, linked.contract, days, daily, cfg["tick_size"]))
    spot_days = pd.DataFrame(minute_sessions(spot, "000852", days, daily))
    paths = sorted(raw_dir.glob("IM[0-9][0-9][0-9][0-9]_1分钟.csv"))
    raw_days = pd.DataFrame(
        row for path in paths for row in minute_sessions(
            snapshot(path, manifest), path.name.split("_")[0], days, daily, cfg["tick_size"]))
    requested = days[(days >= linked_days.date.min()) & (days <= linked_days.date.max())]
    mapping = dominant_map(days, requested, meta, daily, cfg["map_by"])
    coverage = mapping.merge(raw_days, on=["date", "contract"], how="left", validate="1:1")
    coverage = coverage.merge(linked_days.add_prefix("near_"), left_on="date", right_on="near_date",
                              how="left", validate="1:1").drop(columns="near_date")
    coverage["near_same_contract"] = coverage.contract.eq(coverage.near_contract)
    coverage = coverage.merge(spot_days[["date", "grid"]].rename(columns={"grid": "spot_grid"}),
                              on="date", how="left", validate="1:1")
    out.mkdir(parents=True, exist_ok=False)
    coverage.to_csv(out / "daily_coverage.csv", index=False)
    raw_days.to_csv(out / "raw_contract_days.csv", index=False)
    (out / "source_sha256.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("raw contracts/rows/days", len(paths), raw_days.rows.sum(), raw_days.date.nunique())
    print("near rows/days", len(linked), len(linked_days), "missing calendar days", coverage.near_contract.isna().sum())
    print("near grid/daily", linked_days.groupby(["grid", "daily_match"], dropna=False).size().to_dict())
    print("spot rows/days/grid", len(spot), len(spot_days), spot_days.grid.value_counts().to_dict())
    print("mapped/raw grid/daily", coverage.groupby(["status", "grid", "daily_match"], dropna=False).size().to_dict())
    print("different contract on mapped dates", (coverage.contract.notna() & ~coverage.near_same_contract).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/indicator_research.json"))
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.config, args.data_root, args.out)
