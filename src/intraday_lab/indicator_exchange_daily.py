"""Validate a local CFFEX daily archive for a single monitor date."""

import hashlib
import math
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .indicator_data import dates


def read_archive(path, day):
    raw = path.read_bytes()
    day_code = day.strftime("%Y%m%d")
    try:
        doc = ET.fromstring(raw)
    except ET.ParseError as error:
        raise ValueError(f"Invalid exchange daily XML: {path.name}") from error
    items = {}
    for node in doc.findall("dailydata"):
        if node.findtext("productid") != "IM":
            continue
        code = node.findtext("instrumentid")
        if node.findtext("tradingday") != day_code or re.fullmatch(r"IM\d{4}", code or "") is None or code in items:
            raise ValueError(f"Invalid IM daily roster in {path.name}")
        fields = ("openprice", "highestprice", "lowestprice", "closeprice", "volume", "openinterest")
        values = [float(node.findtext(field) or "nan") for field in fields]
        opening, high, low, close, volume, oi = values
        if not all(math.isfinite(v) for v in values) or not (0 < low <= min(opening, close) <= max(opening, close) <= high
                                                           and volume >= 0 and oi >= 0):
            raise ValueError(f"Invalid IM daily prices or activity for {code}")
        items[code] = dict(zip(["open", "high", "low", "close", "volume", "open_interest"], values))
    if not items:
        raise ValueError(f"No IM contracts in {path.name}")
    return items, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "date": str(day.date())}


def previous_winner(previous_path, prev_day, day, metadata, metric):
    if metric not in {"volume", "open_interest"}:
        raise ValueError("Unsupported mapping metric")
    prev, receipt = read_archive(previous_path, prev_day)
    metadata = metadata.set_index("contract")
    if not metadata.index.is_unique:
        raise ValueError("Duplicate contract metadata")
    listed = dates(metadata.list_date)
    last_trade = dates(metadata.last_trade_date)
    known = metadata.index[(listed <= prev_day) & (last_trade >= day)]
    if not set(known) <= prev.keys():
        raise ValueError("Exchange archive omits known eligible contracts")
    eligible = {k: v for k, v in prev.items() if k not in metadata.index or k in known}
    if not eligible:
        raise ValueError("No candidate in previous-day exchange archive")
    winner = min(eligible, key=lambda symbol: (-eligible[symbol][metric], symbol))
    # Unverified lower-scoring contracts cannot displace a verified winner.
    if winner not in known or eligible[winner][metric] <= 0:
        raise ValueError("Highest-scoring exchange contract lacks verified eligibility")
    return {"contract": winner, "score": eligible[winner][metric], "metric": metric,
            "previous_archive": receipt, "roster": {k: v[metric] for k, v in sorted(prev.items())}}


def verify_current_archive(db, day, contract, path):
    data, receipt = read_archive(path, day)
    if contract not in data:
        raise ValueError("Current-day archive lacks the selected contract")
    rows = pd.read_sql_query(
        "SELECT open, high, low, close, volume FROM features_1m WHERE date = ? AND contract = ? ORDER BY bar_end",
        db, params=(str(day), contract))
    if len(rows) != 240:
        raise ValueError("Expected 240 complete minute bars for exchange comparison")
    ohlcv = [float(x) for x in [rows.open.iloc[0], rows.high.max(), rows.low.min(), rows.close.iloc[-1], rows.volume.sum()]]
    official = [data[contract][col] for col in ("open", "high", "low", "close", "volume")]
    matched = bool(np.allclose(ohlcv, official, atol=1e-5, rtol=0))
    return matched, {**receipt, "roster": sorted(data), "official_ohlcv": official, "minute_ohlcv": ohlcv}
