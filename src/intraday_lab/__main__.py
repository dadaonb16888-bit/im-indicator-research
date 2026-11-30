"""Run and export the IM Phase 1 chronological replay."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import __version__
from .backtest import replay
from .config import load_config
from .indicators import prepare_features
from .market import ROOT, SHANGHAI, load_market
from .reporting import breakdowns
from .research import MODELS, forward_tests, split_metrics, variants
from .trend import trend_signals


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, records: list, empty_key="date") -> None:
    fields = list(dict.fromkeys(key for row in records for key in row)) or [empty_key]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_simulation(folder, simulation):
    folder.mkdir()
    for name in ("trades", "fills", "events", "daily", "unresolved"):
        write_csv(folder / f"{name}.csv", getattr(simulation, name), "date" if name == "daily" else "trade_id")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args) -> None:
    config = load_config(args.config)
    start, end = date.fromisoformat(args.start).isoformat(), date.fromisoformat(args.end).isoformat()
    if start > end:
        raise ValueError("End precedes start")
    target = args.out.resolve()
    if target.exists():
        raise FileExistsError(target)
    bars = load_market(args.data_root.resolve(), config.contract.product, pd.Timestamp(end, tz=SHANGHAI),
                       allow_grid_inference=args.allow_inferred_labels, reviewed_rules=args.market_rules)
    if bars.minute.empty:
        issues = bars.coverage["issue"].value_counts().to_dict()
        raise ValueError(f"No admitted sessions. For a diagnostic replay, see --allow-inferred-labels. {issues}")
    first, last = bars.minute["date"].iloc[[0, -1]]
    if start > last.date().isoformat() or end < first.date().isoformat():
        raise ValueError("No admitted sessions within the requested output dates")
    features = prepare_features(bars.minute, config.signals)
    base_intents = {mode: trend_signals(features, config, mode) for mode in MODELS}
    intent_cache = {(mode, config.signals): values for mode, values in base_intents.items()}
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        staged.mkdir()
        bars.coverage.to_csv(staged / "coverage.csv", index=False, encoding="utf-8-sig")
        study_rows, by_group, study_config = [], [], {}
        for name, mode, cost, scenario in variants(config):
            key = (mode, scenario.signals)
            if key not in intent_cache:
                intent_cache[key] = trend_signals(features, scenario, mode)
            simulation = replay(bars.minute, features, intent_cache[key], scenario, scenario.costs[cost], start, end)
            write_simulation(staged / name, simulation)
            tags = {"scenario": name, "breakout": mode, "cost_case": cost, "product": config.contract.product}
            splits = split_metrics(simulation, scenario, start, end)
            study_rows.extend({**tags, **row} for row in splits)
            by_group.extend({**tags, **row} for row in breakdowns(simulation, scenario.initial_capital))
            study_config[name] = {**tags, **asdict(scenario), "unresolved": len(simulation.unresolved)}
            print(f"{name}: {len(simulation.trades)} closed, {len(simulation.unresolved)} unresolved", flush=True)
        forward = []
        for result, simulation in forward_tests(bars.minute, features, base_intents, config, start, end):
            forward.append(result)
            write_simulation(staged / result["fold"], simulation)
        write_csv(staged / "summary.csv", study_rows)
        write_csv(staged / "breakdowns.csv", by_group)
        write_csv(staged / "walk_forward.csv", forward)
        write_json(staged / "manifest.json", {
            "version": __version__, "config_path": str(args.config.resolve()), "config_sha256": file_hash(args.config),
            "source_hashes": {file.name: file_hash(file) for file in sorted(Path(__file__).parent.glob("*.py"))},
            "libraries": {"pandas": pd.__version__, "numpy": np.__version__},
            "sources": bars.sources, "start": start, "end": end,
            "data_status": bars.sources["label_status"],
            "calendar_status": "provided_rules_manifest" if args.market_rules else "index_daily_proxy",
            "execution_status": "ohlcv_assumptions",
            "scenarios": study_config,
        })
        staged.rename(target)
    print(target, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--start", default="2022-07-22")
    parser.add_argument("--end", required=True)
    parser.add_argument("--out", type=Path, required=True)
    admission = parser.add_mutually_exclusive_group()
    admission.add_argument("--allow-inferred-labels", action="store_true", help="Run a research diagnostic on full start-like grids")
    admission.add_argument("--market-rules", type=Path, help="Supply reviewed contract, calendar, price-limit and bar-label evidence")
    try:
        run(parser.parse_args())
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
