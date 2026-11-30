"""Produce an end-of-day IM research snapshot and local data alerts."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import pandas as pd

from .indicator_data import dates
from .indicator_exchange_daily import previous_winner, verify_current_archive
from .indicator_run import build
from .market import ROOT, SHANGHAI


def local_time(value):
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize(SHANGHAI) if timestamp.tz is None else timestamp.tz_convert(SHANGHAI)


def market_state(view, threshold):
    adx, ema_ratio, natr = view["adx"], view["ema_ratio"], view["natr"]
    trend = "unknown"
    if adx is not None and ema_ratio is not None:
        trend = "range"
        if adx >= threshold["adx_median"] and ema_ratio:
            trend = "up" if ema_ratio > 0 else "down"
    volatility = "unknown" if natr is None else (
        "low" if natr <= threshold["natr_low"] else "high" if natr >= threshold["natr_high"] else "middle")
    return trend, volatility


def check_current_day(quality, mapping, day):
    today = quality.loc[quality.date.eq(day)]
    selected = mapping.loc[mapping.date.eq(day)]
    issues = []
    spot = today.loc[today.contract.eq("000852")]
    if len(spot) != 1 or spot.iloc[0].issues or spot.iloc[0].feature_rows != 240:
        issues.append("spot_minutes_incomplete")
    if selected.empty or pd.isna(selected.iloc[0].contract):
        contract = None
        issues.append("dominant_mapping_unavailable")
    else:
        contract = selected.iloc[0].contract
        item = today.loc[today.contract.eq(contract)]
        if len(item) != 1 or item.iloc[0].issues or item.iloc[0].feature_rows != 240:
            issues.append("dominant_minutes_incomplete_or_invalid")
        elif not item.iloc[0].daily_reference:
            issues.append("dominant_daily_reference_unavailable")
    im = today.loc[today.contract.str.startswith("IM")]
    if im.loc[im.issues.eq("") & im.feature_rows.eq(240)].empty:
        issues.append("no_complete_im_session")
    return contract, issues


def latest_snapshots(database, day, as_of, thresholds):
    snapshots = []
    if not database.exists():
        return snapshots
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        for frame in (5, 15, 30, 60):
            fields = "contract, bar_end, close, ema_ratio, adx, natr, vwap, rvol_median, open_interest, basis, core_ready"
            recent = conn.execute(f"""SELECT {fields} FROM features_{frame}m
                WHERE date = ? AND bar_end <= ? ORDER BY bar_end DESC, contract""",
                                  (str(day), str(as_of)))
            seen = set()
            for raw in recent:
                row = dict(raw)
                if row["contract"] in seen:
                    continue
                seen.add(row["contract"])
                thresholds_for_frame = thresholds.get(str(frame))
                trend, volatility = (market_state(row, thresholds_for_frame) if thresholds_for_frame
                                     else ("unconfigured", "unconfigured"))
                snapshots.append({"timeframe": frame, "trend": trend, "volatility": volatility, **row})
    return snapshots


def refresh_sources(updater):
    run = subprocess.run([sys.executable, "-B", "-X", "utf8", str(updater)], cwd=updater.parent,
                         timeout=900, check=False)
    return run.returncode


def run(data_root, config, phase4_manifest, out, as_of, trading_day=None, refresh=False, exchange_daily=None):
    if out.exists():
        raise FileExistsError(out)
    as_of = local_time(as_of)
    day = local_time(trading_day).normalize() if trading_day else as_of.normalize()
    close_at = day + pd.Timedelta(hours=15)
    status = {"date": str(day.date()), "as_of": str(as_of), "status": "ok", "alerts": [],
              "updater_returncode": None, "dominant_contract": None, "snapshot_rows": 0}
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=out.name + ".", dir=out.parent))
    try:
        try:
            config_bytes = config.read_bytes()
            cfg = json.loads(config_bytes)
            regime_ref = phase4_manifest.read_bytes()
            thresholds = json.loads(regime_ref)["thresholds"]
            status["regime_manifest_sha256"] = hashlib.sha256(regime_ref).hexdigest()
            status["feature_config_sha256"] = hashlib.sha256(config_bytes).hexdigest()
            calendar = pd.read_csv(data_root / cfg["calendar"])
            valid_days = dates(calendar.loc[calendar.exchange.eq("CFFEX") & calendar.is_open.eq(1), "cal_date"])
            if day not in set(valid_days):
                status["alerts"].append("date_not_in_open_calendar")
            elif as_of < close_at:
                status["alerts"].append("session_not_completed")
            else:
                if refresh:
                    if day != pd.Timestamp.now(tz=SHANGHAI).normalize():
                        raise ValueError("The existing downloader refreshes the current Shanghai date only")
                    updater = (data_root / "更新工具/daily_update.py").resolve()
                    try:
                        status["updater_returncode"] = refresh_sources(updater)
                        if status["updater_returncode"]:
                            status["alerts"].append("upstream_refresh_failed")
                    except (OSError, subprocess.TimeoutExpired) as error:
                        status["alerts"].append("upstream_refresh_failed")
                        status["refresh_error"] = str(error)
                first = valid_days.loc[valid_days.lt(day)].sort_values().tail(60)
                start = first.iloc[0] if len(first) else day
                daily_output = temp / "features"
                build(config, data_root, str(start.date()), str(day.date()), daily_output)
                quality = pd.read_csv(daily_output / "data_quality_report.csv", parse_dates=["date"], keep_default_na=False)
                mapping = pd.read_csv(daily_output / "dominant_contract_map.csv", parse_dates=["date", "source_date"],
                                      dtype={"contract": "string"})
                if exchange_daily and not mapping.loc[mapping.date.eq(day), "contract"].notna().any():
                    try:
                        previous_day = valid_days.loc[valid_days.lt(day)].max()
                        metadata = pd.read_csv(data_root / cfg["metadata"])
                        winner = previous_winner(exchange_daily[0], previous_day, day, metadata, cfg["map_by"])
                        status["exchange_daily_mapping"] = winner
                        selected_day = mapping.date.eq(day)
                        mapping.loc[selected_day, ["contract", "status", "source_date", "score"]] = [
                            winner["contract"], "exchange_archive", previous_day, winner["score"]]
                        with closing(sqlite3.connect((daily_output / "features.sqlite").resolve().as_uri() + "?mode=ro",
                                                     uri=True)) as connection:
                            matched, evidence = verify_current_archive(connection, day, winner["contract"], exchange_daily[1])
                        status["exchange_current_daily"] = evidence
                        selected = quality.date.eq(day) & quality.contract.eq(winner["contract"])
                        quality.loc[selected, "daily_reference"] = matched
                        if not matched:
                            quality.loc[selected, "issues"] = "exchange_daily_ohlcv_mismatch"
                        mapping.loc[selected_day, "minute_rows_available"] = quality.loc[selected, "feature_rows"].sum()
                    except (OSError, ValueError, sqlite3.Error) as error:
                        status["alerts"].append("exchange_daily_verification_failed")
                        status["exchange_daily_error"] = str(error)
                status["dominant_contract"], issues = check_current_day(quality, mapping, day)
                status["alerts"].extend(issues)
                others = quality.loc[quality.date.eq(day) & quality.contract.str.startswith("IM") & quality.issues.ne("")]
                status["im_coverage_notes"] = dict(zip(others.contract, others.issues))
                roster = set(status.get("exchange_current_daily", {}).get("roster", []))
                absent = roster.difference(quality.loc[quality.date.eq(day), "contract"])
                for symbol in sorted(absent):
                    status["im_coverage_notes"][symbol] = "no_local_minute_or_metadata_record"
                mapping.loc[mapping.date.eq(day)].to_csv(temp / "effective_mapping.csv", index=False)
                quality.loc[quality.date.eq(day)].to_csv(temp / "effective_quality.csv", index=False)
                snapshots = latest_snapshots(daily_output / "features.sqlite", day, as_of, thresholds)
                by_contract = quality.loc[quality.date.eq(day)].set_index("contract")
                for row in snapshots:
                    quality_row = by_contract.loc[row["contract"]]
                    row["quality_issue"] = quality_row.issues
                    row["qualified_daily_reference"] = bool(quality_row.daily_reference and not quality_row.issues)
                pd.DataFrame(snapshots, columns=None if snapshots else ["timeframe", "contract", "bar_end"]).to_csv(
                    temp / "snapshots.csv", index=False)
                status["snapshot_rows"] = len(snapshots)
        except (OSError, ValueError, KeyError, sqlite3.Error) as error:
            status["alerts"].append("monitor_inputs_or_pipeline_failed")
            status["error"] = str(error)
        if status["alerts"]:
            status["status"] = "alert"
        (temp / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/indicator_research.json"))
    parser.add_argument("--phase4-manifest", type=Path, required=True)
    parser.add_argument("--date")
    parser.add_argument("--as-of", default=str(pd.Timestamp.now(tz=SHANGHAI)))
    parser.add_argument("--refresh", action="store_true", help="Run the existing current-day updater before auditing")
    parser.add_argument("--exchange-daily", nargs=2, type=Path, metavar=("PREVIOUS", "CURRENT"),
                        help="Local CFFEX daily XML archives for the preceding and requested trading days")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    status = run(args.data_root, args.config, args.phase4_manifest, args.out, args.as_of, args.date, args.refresh,
                 args.exchange_daily)
    print(json.dumps(status, ensure_ascii=False), file=sys.stderr if status["alerts"] else sys.stdout)
    raise SystemExit(2 if status["alerts"] else 0)


if __name__ == "__main__":
    main()
