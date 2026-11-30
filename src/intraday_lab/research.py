"""Predeclared experiments and forward validation for Phase 1."""

from dataclasses import replace
from datetime import date, timedelta

from .backtest import replay
from .reporting import period


MODELS = ("rolling", "opening")


def next_day(label: str) -> str:
    return (date.fromisoformat(label) + timedelta(days=1)).isoformat()


def variants(config):
    exits, signals = config.exits, config.signals
    for mode in MODELS:
        for cost in config.costs:
            yield f"{mode}_{cost}", mode, cost, config
        for window in (10, 15, 20):
            for multiple in (2.0, 2.5, 3.0):
                if (window, multiple) != (exits.chandelier_bars, exits.chandelier_multiple):
                    case = replace(config, exits=replace(exits, chandelier_bars=window, chandelier_multiple=multiple))
                    yield f"{mode}_chandelier_{window}_{multiple:g}", mode, "normal", case
        for protection in ("original", "break_even", "partial"):
            if protection != exits.protection:
                yield f"{mode}_protect_{protection}", mode, "normal", replace(config, exits=replace(exits, protection=protection))
        yield f"{mode}_atr_uncapped", mode, "normal", replace(config, exits=replace(exits, max_stop_atr=None))
        if signals.use_minute_ema:
            yield f"{mode}_no_minute_ema", mode, "normal", replace(config, signals=replace(signals, use_minute_ema=False))
        if signals.enable_afternoon:
            yield f"{mode}_no_afternoon", mode, "normal", replace(config, signals=replace(signals, enable_afternoon=False))


def split_metrics(simulation, config, start, end):
    bounds = [
        ("all", start, end),
        ("development", start, min(end, config.development_end)),
        ("validation", max(start, next_day(config.development_end)), min(end, config.validation_end)),
        ("holdout", max(start, next_day(config.validation_end)), end),
    ]
    return [{"sample": name, **period(simulation, first, last, config.initial_capital)}
            for name, first, last in bounds if first <= last]


def forward_tests(minute, features, intents, config, start, end):
    # Only the two target definitions compete. Exit parameters are held fixed.
    train_ends = ((date.fromisoformat(config.development_end).year - 1), date.fromisoformat(config.development_end).year)
    folds = [(f"forward_{year + 1}", f"{year - 1}-01-01", f"{year}-12-31", f"{year + 1}-12-31") for year in train_ends]
    folds.append(("selected_holdout", start, config.validation_end, end))
    for name, train_start, train_end, test_end in folds:
        first, test_start, test_end = max(start, train_start), next_day(train_end), min(end, test_end)
        if first > train_end or test_start > test_end:
            continue
        training = {}
        for mode in MODELS:
            simulation = replay(minute, features, intents[mode], config, config.costs["normal"], first, train_end)
            training[mode] = period(simulation, first, train_end, config.initial_capital)
        if any(not item["sessions"] or item["unresolved_sessions"] for item in training.values()):
            continue
        mode = max(MODELS, key=lambda candidate: training[candidate]["net_pnl"])
        selected = replay(minute, features, intents[mode], config, config.costs["normal"], test_start, test_end)
        result = period(selected, test_start, test_end, config.initial_capital)
        if result["sessions"]:
            yield ({"fold": name, "selected": mode, "criterion": "higher training net PnL at normal costs; rolling breaks ties",
                    "train_start": first, "train_end": train_end,
                    "training_rolling_net": training["rolling"]["net_pnl"], "training_opening_net": training["opening"]["net_pnl"],
                    **result}, selected)
