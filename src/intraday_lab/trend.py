"""IM trend breakout and afternoon continuation intents."""

from dataclasses import dataclass, replace
from datetime import time
from math import isfinite

import pandas as pd

from .config import StudyConfig


@dataclass(frozen=True)
class EntryIntent:
    time: pd.Timestamp
    contract: str
    side: int
    structure_stop: float
    atr: float
    invalidation: float
    kind: str
    setup_time: pd.Timestamp
    pullback_time: pd.Timestamp
    volume_ratio: float | None
    volatility: str
    regime: str = "aligned_trend"
    target: float | None = None


@dataclass
class Setup:
    side: int
    level: float
    created: pd.Timestamp
    index: int
    session: int
    volume_ratio: float | None
    pullback_time: pd.Timestamp | None = None
    extreme: float | None = None
    trigger: float | None = None


def morning_direction(rows: list, config: StudyConfig) -> int:
    morning = [row for row in rows if row.session == 0]
    if len(morning) != 24:
        return 0
    close = morning[-1]
    side = close.bias
    movement = (close.close - morning[0].open) * side
    if side and movement >= config.signals.morning_min_move_atr * close.atr:
        if sum(row.bias == side for row in morning) >= config.signals.morning_min_bars:
            return side
    return 0


def advance(setup: Setup, row, level: float, config: StudyConfig, kind: str) -> EntryIntent | None:
    """Advance a setup using one completed signal bar."""
    side = setup.side
    if row.bias != side or not isfinite(row.atr):
        return None
    band = row.atr * config.signals.pullback_band_atr
    extreme = row.low if side == 1 else row.high
    opposing = row.high if side == 1 else row.low
    if setup.pullback_time is not None:
        ema_confirmed = not config.signals.use_minute_ema or (row.minute_fast - row.minute_slow) * side > 0
        structure_holds = (extreme - setup.extreme) * side >= 0
        if (row.close - setup.trigger) * side > 0 and (row.close - level) * side > 0 and ema_confirmed and structure_holds:
            stop = setup.extreme - side * config.signals.stop_buffer_ticks * config.contract.tick
            return EntryIntent(row.bar_end, row.contract, side, stop, row.atr, level, kind, setup.created,
                               setup.pullback_time, setup.volume_ratio, row.volatility)
    retest = (extreme - level) * side <= band and (row.close - level) * side >= -band
    if retest:
        if setup.pullback_time is None:
            setup.pullback_time, setup.extreme, setup.trigger = row.bar_end, extreme, opposing
        elif (extreme - setup.extreme) * side < 0:
            setup.extreme, setup.trigger = extreme, opposing
    return None


def trend_signals(features: pd.DataFrame, config: StudyConfig, breakout: str) -> dict[pd.Timestamp, EntryIntent]:
    if breakout not in {"opening", "rolling"}:
        raise ValueError(f"Unknown breakout definition: {breakout}")
    result = {}
    cutoff = time.fromisoformat(config.exits.entry_cutoff)
    pm_start = time.fromisoformat(config.signals.afternoon_start)
    for _, day in features.groupby("date", sort=False):
        rows = list(day.itertuples(index=False))
        morning_side = morning_direction(rows, config)
        setup, pm = None, None
        for index, row in enumerate(rows):
            now = row.bar_end.time()
            if now >= cutoff:
                break
            if row.session == 0 and now == time(11, 30):
                setup = None
                continue
            if setup and (setup.session != row.session or index - setup.index > config.signals.pullback_bars
                          or (row.close - setup.level) * setup.side < -row.atr * config.signals.pullback_band_atr):
                setup = None
            if setup:
                signal = advance(setup, row, setup.level, config, f"{breakout}_breakout")
                if signal:
                    result[row.bar_end] = with_regime(signal, rows, index)
                    setup = None
            if pm and (index - pm.index > config.signals.pullback_bars or row.bias != pm.side
                       or (row.close - row.vwap) * pm.side <= 0):
                pm = None
            if pm:
                signal = advance(pm, row, row.vwap, config, "afternoon_continuation")
                if signal:
                    result[row.bar_end] = with_regime(signal, rows, index)  # Prefer explicit continuation at a tie.
                    pm = None
            if not row.bias or not isfinite(row.atr) or row.atr <= 0:
                continue
            side = row.bias
            extreme = row.low if side == 1 else row.high
            if config.signals.enable_afternoon and pm is None and now >= pm_start and side == morning_side:
                if (extreme - row.vwap) * side <= row.atr * config.signals.pullback_band_atr:
                    pm = Setup(side, row.vwap, row.bar_end, index, row.session, None, row.bar_end,
                               extreme, row.high if side == 1 else row.low)
            level = getattr(row, f"{breakout}_{'high' if side == 1 else 'low'}")
            crossed = (row.close - level) * side > 0 and (row.previous_close_5m - level) * side <= 0
            if setup is None and crossed and row.volume_ref > 0 and row.volume >= config.signals.volume_multiple * row.volume_ref:
                setup = Setup(side, level, row.bar_end, index, row.session, row.volume / row.volume_ref)
    return result


def with_regime(signal: EntryIntent, rows: list, index: int) -> EntryIntent:
    recent = rows[max(0, index - 5):index + 1]
    persistent = sum(row.bias == signal.side for row in recent) >= 4
    return replace(signal, regime="persistent_trend" if persistent else "emerging_trend")
