"""Phase 1 market-data adapter and local coverage diagnostics."""

import hashlib
import io
import json
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3] / "数据"
PRODUCT_NAMES = {"IM": "中证1000", "IH": "上证50", "IC": "中证500"}
SHANGHAI = "Asia/Shanghai"
START_GRID = np.r_[570:690, 780:900]
PRICE = ["open", "high", "low", "close"]


@dataclass(frozen=True)
class MarketData:
    minute: pd.DataFrame
    coverage: pd.DataFrame
    sources: dict


@dataclass(frozen=True)
class DailyRule:
    contract: str
    label: str
    lower_limit: float
    upper_limit: float
    source: str


def read_daily_rules(path: Path, dataset: dict, product: str) -> tuple[dict, dict]:
    content = path.read_bytes()
    document = json.loads(content)
    if document["minute_sha256"] != dataset["sha256"]:
        raise ValueError("Reviewed market rules do not match the minute snapshot SHA-256")
    if not document["calendar_source"].strip():
        raise ValueError("A reviewed calendar source is required")
    rules = {}
    for row in document["dates"]:
        day = pd.Timestamp(row["date"], tz=SHANGHAI)
        rule = DailyRule(**{key: value for key, value in row.items() if key != "date"})
        if day in rules or day != day.normalize() or not re.fullmatch(product + r"\d{4}", rule.contract):
            raise ValueError(f"Invalid or duplicate reviewed date/contract: {day}")
        if rule.label not in {"start", "end"} or not rule.source.strip():
            raise ValueError(f"Reviewed label evidence is required on {day}")
        if not 0 < rule.lower_limit < rule.upper_limit or not isfinite(rule.upper_limit):
            raise ValueError(f"Invalid price limits on {day}")
        rules[day] = rule
    if not rules:
        raise ValueError("The reviewed market rules contain no dates")
    return rules, {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "source": document["calendar_source"]}


def read_snapshot(path: Path, fields: list[str]) -> tuple[pd.DataFrame, dict]:
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if b"\x00" in content:
        raise ValueError(f"NUL bytes in normalized input {path}")
    if digest != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Input changed during snapshot read: {path}")
    return pd.read_csv(io.BytesIO(content), usecols=fields), {"path": str(path), "sha256": digest}


def trading_minutes(day: pd.Timestamp) -> pd.DatetimeIndex:
    """Normal session, start-labelled, Shanghai local time."""
    return day.normalize() + pd.to_timedelta(START_GRID, unit="min")


def load_market(data_root: Path, product: str, end: pd.Timestamp, *, allow_grid_inference: bool = False,
                reviewed_rules: Path | None = None) -> MarketData:
    name = PRODUCT_NAMES[product]
    future = data_root / "期货" / "股指期货"
    minute_path = future / "分钟_当月下月_拼接" / f"{name}_{product}_1分钟_当月下月拼接.csv"
    slate_path = future / "日线_当月下月_拼接" / f"{name}_{product}_日线_当月下月拼接.csv"
    index_name, index_code = {"IM": ("中证1000", "000852"), "IH": ("上证50", "000016"), "IC": ("中证500", "000905")}[product]
    index_path = data_root / "指数" / "股指" / "日线_指数" / f"{index_name}_{index_code}_指数日线.csv"
    minutes, minute_ref = read_snapshot(minute_path, ["datetime", "contract", "volume", *PRICE])
    slate, slate_ref = read_snapshot(slate_path, ["datetime", "contract", "close"])
    rules = None
    if reviewed_rules is not None:
        rules, calendar_ref = read_daily_rules(reviewed_rules, minute_ref, product)
        reference_dates = pd.DatetimeIndex(list(rules))
    else:
        calendar, calendar_ref = read_snapshot(index_path, ["datetime"])
        reference_dates = pd.to_datetime(calendar["datetime"], format="mixed", errors="raise").dt.tz_localize(SHANGHAI).dt.normalize()
    for frame in (minutes, slate):
        frame["datetime"] = pd.to_datetime(frame["datetime"], format="mixed", errors="raise").dt.tz_localize(SHANGHAI)
        if frame["datetime"].isna().any():
            raise ValueError("Null time label in input")
        frame["date"] = frame["datetime"].dt.normalize()
    slate = slate.set_index("date").sort_index()
    if not slate.index.is_unique:
        raise ValueError("Duplicate daily date in futures roster")
    slate["previous_close"] = slate.groupby("contract")["close"].shift(1)
    minutes = minutes.loc[minutes["date"] <= end].sort_values("datetime")
    if minutes.empty:
        raise ValueError("No minute observations within the requested range")
    observed_start = minutes["date"].min()
    observed_end = minutes["date"].max()
    reference_set = {day for day in reference_dates if observed_start <= day <= end}
    groups = minutes.groupby("date", sort=True)
    expected_days = reference_set | set(groups.indices) | set(slate.loc[observed_start:end].index)
    valid, coverage = [], []
    for day in sorted(expected_days):
        expected = trading_minutes(day)
        bars = groups.get_group(day).copy() if day in groups.indices else minutes.iloc[0:0]
        stored = pd.DatetimeIndex(bars["datetime"])
        contract = slate.at[day, "contract"] if day in slate.index else None
        start_like = stored.equals(expected)
        end_like = stored.equals(expected + pd.Timedelta(minutes=1))
        rule = rules.get(day) if rules is not None else None
        reason = None
        if day not in reference_set:
            reason = "missing_reviewed_market_rule" if rules is not None else "missing_index_calendar_reference"
        elif bars.empty:
            reason = "missing_session"
        elif not isinstance(contract, str) or not re.fullmatch(product + r"\d{4}", contract) or not bars["contract"].eq(contract).all():
            reason = "contract_inconsistent"
        elif rule is not None:
            if rule.contract != contract:
                reason = "reviewed_contract_mismatch"
            elif not (start_like if rule.label == "start" else end_like):
                reason = "reviewed_grid_mismatch"
        elif not start_like:
            reason = "unverified_end_label" if end_like else "incomplete_or_unaligned_minutes"
        elif not allow_grid_inference:
            reason = "unverified_start_label_provenance"
        if reason is None:
            values = bars[[*PRICE, "volume"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            opening, high, low, close, volume = values.T
            if (not np.isfinite(values).all() or (low <= 0).any() or (volume < 0).any()
                    or (high < np.maximum(opening, close)).any() or (low > np.minimum(opening, close)).any()):
                reason = "invalid_ohlcv"
        coverage.append({"date": day, "contract": contract, "rows": len(bars), "issue": reason,
                         "label_source": rule.source if rule else None})
        if reason is None:
            bars["source_datetime"] = bars["datetime"]
            bars["datetime"] = expected
            bars["bar_end"] = bars["datetime"] + pd.Timedelta(minutes=1)
            bars["slot"] = np.arange(len(START_GRID))
            bars["session"] = (bars["slot"] >= 120).astype(int)
            bars["previous_close"] = slate.at[day, "previous_close"]
            bars["lower_limit"] = rule.lower_limit if rule else np.nan
            bars["upper_limit"] = rule.upper_limit if rule else np.nan
            valid.append(bars)
    return MarketData(
        pd.concat(valid, ignore_index=True) if valid else pd.DataFrame(), pd.DataFrame(coverage),
        {"minute": minute_ref, "slate": slate_ref, "calendar": calendar_ref,
         "first_observed": str(observed_start), "last_observed": str(observed_end),
         "label_status": "supplied_reviewed_rules" if rules is not None else "grid_inferred" if allow_grid_inference else "blocked"},
    )
