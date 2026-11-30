"""Build an immutable offline indicator run from local contract snapshots."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .indicator_data import audit_minutes, dominant_map, reference_data, snapshot
from .indicator_features import aggregate_bars, align_features, profile, segment_features
from .market import ROOT, SHANGHAI


def build(config, root, start, end, out):
    cfg_bytes = config.read_bytes()
    cfg = json.loads(cfg_bytes)
    if cfg["timezone"] != SHANGHAI or set(cfg["frames"]) != {1, 5, 15, 30, 60}:
        raise ValueError("Expected Shanghai normal sessions and five research timeframes")
    if out.exists():
        raise FileExistsError(out)
    inputs, audits = {}, []
    days, meta, daily = reference_data(root, cfg, inputs)
    start, end = (pd.Timestamp(x, tz=SHANGHAI) for x in (start, end))
    if start < days.min() or end > days.max():
        raise ValueError("Range exceeds calendar coverage")
    requested = days[(days >= start) & (days <= end)]
    if requested.empty:
        raise ValueError("No trading dates selected")
    # Keep the preceding effective day for a roll on the first requested date.
    prior = days[days < requested[0]][-1:]
    mapping = dominant_map(days, prior.append(requested), meta, daily, cfg["map_by"])
    mapping["old_contract"] = mapping.contract.shift()
    mapping = mapping[mapping.date.isin(requested)].copy()
    changed = mapping.old_contract.notna() & mapping.contract.notna() & mapping.contract.ne(mapping.old_contract)
    rolls = mapping.loc[changed, ["date", "source_date", "old_contract", "contract"]].copy()
    rolls["prior_close_gap"] = [
        daily.at[(r.source_date, r.contract), "close"] - daily.at[(r.source_date, r.old_contract), "close"]
        if (r.source_date, r.old_contract) in daily.index else None for r in rolls.itertuples()]
    directory = root / cfg["raw"]
    paths = {p.name.split("_")[0]: p for p in directory.glob("IM[0-9][0-9][0-9][0-9]_1分钟.csv")}
    active = meta.index[(meta.list_date <= end) & (meta.last_trade_date >= start)]
    im, peers = [], []
    empty = pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
    spot = audit_minutes(snapshot(root / cfg["spot"], inputs), "000852", days, requested, None, daily, None, audits)
    for symbol in sorted(set(active) | set(paths)):
        row = meta.loc[symbol] if symbol in meta.index else None
        if row is not None and symbol not in active:
            continue
        frame = snapshot(paths[symbol], inputs) if symbol in paths else empty
        good = audit_minutes(frame, symbol, days, requested, cfg["tick_size"], daily, row, audits)
        if good.empty:
            continue
        im.append(good)
        peer = "IF" + symbol[2:]
        path = directory / f"{peer}_1分钟.csv"
        if path.exists():
            comp = audit_minutes(snapshot(path, inputs), peer, days, requested, None, daily, None, audits)
            if not comp.empty:
                peers.append(comp.assign(contract=symbol))
    if not im:
        # Publish the quality report even when no contract passes.
        minute = None
    else:
        minute = pd.concat(im, ignore_index=True)
    quality = pd.DataFrame(audits)
    quality["severity"] = np.where(quality.issues.eq(""), "info", "error")
    cov = quality.set_index(["date", "contract"]).feature_rows
    mapping["minute_rows_available"] = [cov.get((r.date, r.contract), 0) for r in mapping.itertuples()]
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=out.name + ".", dir=out.parent))
    try:
        quality.to_csv(temp / "data_quality_report.csv", index=False)
        mapping.to_csv(temp / "dominant_contract_map.csv", index=False)
        rolls.to_csv(temp / "rolls.csv", index=False)
        (temp / "config.json").write_bytes(cfg_bytes)
        counts = {}
        if minute is not None:
            levels = profile(minute, cfg["tick_size"], cfg["value_area"])
            peer = pd.concat(peers, ignore_index=True) if peers else None
            all_bars = {}
            db = sqlite3.connect(temp / "features.sqlite")
            try:
                for size in sorted(set(cfg["frames"])):
                    bars = aggregate_bars(minute, size).merge(levels, on=["contract", "bar_end"], validate="1:1")
                    if not spot.empty:
                        s = aggregate_bars(spot, size).set_index("bar_end").close
                        bars["spot_close"] = bars.bar_end.map(s)
                    else:
                        bars["spot_close"] = float("nan")
                    if peer is not None:
                        comp = aggregate_bars(peer, size)[["contract", "bar_end", "close"]]
                        bars = bars.merge(comp.rename(columns={"close": "if_close"}), on=["contract", "bar_end"],
                                          how="left", validate="1:1")
                    else:
                        bars["if_close"] = float("nan")
                    pieces = [segment_features(g, cfg) for _, g in bars.groupby("segment")]
                    enriched = pd.concat(pieces, ignore_index=True) if pieces else segment_features(bars, cfg)
                    expiry = enriched.contract.map(meta.last_trade_date)
                    enriched["days_to_expiry"] = (expiry - enriched.date).dt.days
                    enriched["annual_basis_365"] = enriched.relative_basis * 365 / enriched.days_to_expiry.replace(0, np.nan)
                    enriched["expiry_day"] = enriched.days_to_expiry.eq(0)
                    enriched.to_sql(f"features_{size}m", db, index=False)
                    db.execute(f"CREATE UNIQUE INDEX idx_{size}m ON features_{size}m(contract, bar_end)")
                    counts[size] = len(enriched)
                    all_bars[size] = enriched
                aligned = all_bars[5][["contract", "date", "bar_end", "close"]]
                for size in (15, 30, 60):
                    aligned = align_features(aligned, all_bars[size], ["ema_slow", "adx", "natr"], f"m{size}_")
                aligned.to_sql("aligned_5m", db, index=False)
                db.commit()
            finally:
                db.close()
        manifest = {"purpose": "engineering_validation", "start": str(start), "end": str(end),
                    "created_at": str(pd.Timestamp.now(tz=SHANGHAI)), "rows_by_minutes": counts,
                    "source_sha256": inputs, "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
                    "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                    Path(__file__).parent.glob("*.py")},
                    "numpy": np.__version__, "pandas": pd.__version__,
                    "vwap_method": "bar_approx_1m", "profile_method": "typical_price_nearest_tick"}
        (temp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(build(args.config, args.data_root, args.start, args.end, args.out))


if __name__ == "__main__":
    main()
