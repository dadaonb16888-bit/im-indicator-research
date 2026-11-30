"""Position state and independent protective, time and structure exits."""

from collections import deque
from dataclasses import dataclass, field
from math import ceil, floor, isfinite

import pandas as pd

from .config import ExitConfig
from .trend import EntryIntent


def round_stop(price: float, side: int, tick: float) -> float:
    ticks = floor(price / tick + 1e-9) if side == 1 else ceil(price / tick - 1e-9)
    return round(ticks * tick, 10)


def initial_stop(entry: float, intent: EntryIntent, rules: ExitConfig, tick: float) -> float | None:
    stop = round_stop(intent.structure_stop, intent.side, tick)
    risk = (entry - stop) * intent.side
    if risk <= 0 or not isfinite(intent.atr) or intent.atr <= 0:
        return None
    multiple = risk / intent.atr
    if multiple + 1e-9 < rules.min_stop_atr or (rules.max_stop_atr is not None and multiple - 1e-9 > rules.max_stop_atr):
        return None
    return stop


@dataclass(frozen=True)
class ExitDecision:
    reason: str
    lots: int


@dataclass
class TrendPosition:
    intent: EntryIntent
    trade_id: int
    entry_time: pd.Timestamp
    entry_price: float
    initial_stop: float
    initial_lots: int
    margin: float
    lots: int = field(init=False)
    stop: float = field(init=False)
    risk: float = field(init=False)
    state: str = "OPEN"
    protected: bool = False
    minutes: int = 0
    mfe: float = 0.0
    mae: float = 0.0
    mark: float = field(init=False)
    peak_margin: float = field(init=False)
    completed_extremes: deque = field(default_factory=deque)
    current_extreme: float | None = None
    planned: ExitDecision | None = None
    events: list = field(default_factory=list)
    exit_fills: list = field(default_factory=list)
    adverse_cash: float = 0.0
    peak_notional: float = 0.0

    def __post_init__(self):
        self.lots = self.initial_lots
        self.stop = self.initial_stop
        self.risk = abs(self.entry_price - self.initial_stop)
        self.mark = self.entry_price
        self.peak_margin = self.margin

    @property
    def side(self) -> int:
        return self.intent.side

    def event(self, timestamp, action, *, state=None, **details):
        previous = self.state
        if state:
            self.state = state
        self.events.append({"trade_id": self.trade_id, "time": timestamp, "action": action,
                            "previous_state": previous, "state": self.state, **details})


class ExitEngine:
    def __init__(self, rules: ExitConfig, tick: float, multiplier: int):
        self.rules = rules
        self.tick = tick
        self.multiplier = multiplier

    @staticmethod
    def stop_hit(position: TrendPosition, price: float) -> bool:
        return (price - position.stop) * position.side <= 1e-9

    def schedule(self, position: TrendPosition, timestamp, order: ExitDecision) -> None:
        position.planned = order
        position.event(timestamp, order.reason, state="EXIT_PENDING", lots=order.lots)

    def tighten(self, position: TrendPosition, price: float, timestamp, action: str, state=None) -> None:
        new_stop = round_stop(price, position.side, self.tick)
        if (new_stop - position.stop) * position.side > 1e-9:
            old = position.stop
            position.stop = new_stop
            position.event(timestamp, action, state=state, old_stop=old, new_stop=new_stop)

    def observe_stop(self, position: TrendPosition, price: float) -> None:
        excursion = (price - position.entry_price) * position.side
        position.mae = max(position.mae, -excursion)
        position.adverse_cash = max(position.adverse_cash, -excursion * position.lots * self.multiplier)

    def close_minute(self, position: TrendPosition, bar, feature) -> None:
        """Called after any already-active stop has been checked for the minute."""
        rules = self.rules
        side = position.side
        position.minutes += 1
        if bar.volume > 0:
            adverse = bar.low if side == 1 else bar.high
            favorable = bar.high if side == 1 else bar.low
            self.observe_stop(position, adverse)
            old_mfe = position.mfe
            position.mfe = max(old_mfe, (favorable - position.entry_price) * side)
            if old_mfe < 2 * position.risk <= position.mfe:
                position.event(bar.bar_end, "reached_2r", mfe=position.mfe)
            if position.current_extreme is None or (favorable - position.current_extreme) * side > 0:
                position.current_extreme = favorable
            position.mark = bar.close
        if position.planned is not None:
            return
        if rules.max_hold_minutes is not None and position.minutes >= rules.max_hold_minutes:
            return self.schedule(position, bar.bar_end, ExitDecision("max_hold", position.lots))
        if position.minutes == rules.check_minutes:
            position.event(bar.bar_end, "progress_check", mfe_r=position.mfe / position.risk)
        if feature is not None:
            if position.intent.target is not None and (feature.close - position.intent.target) * side >= 0:
                return self.schedule(position, bar.bar_end, ExitDecision("target_confirmed", position.lots))
            if position.intent.target is not None and getattr(feature, "trend_strength", False):
                return self.schedule(position, bar.bar_end, ExitDecision("range_invalidated", position.lots))
            reversal = feature.trend15 == -side
            in_range = (feature.close - position.intent.invalidation) * side <= 0
            vwap_flip = feature.vwap_slope * side < 0 and (feature.close - feature.vwap) * side <= 0
            if rules.structure_exit and in_range:
                return self.schedule(position, bar.bar_end, ExitDecision("structure_failure", position.lots))
            if rules.reversal_exit and reversal:
                return self.schedule(position, bar.bar_end, ExitDecision("structure_reversal", position.lots))
            if rules.vwap_exit and vwap_flip:
                return self.schedule(position, bar.bar_end, ExitDecision("vwap_reversal", position.lots))
        if position.mfe < rules.min_progress_r * position.risk:
            expired = position.minutes >= rules.expiry_minutes
            no_continuation = position.minutes >= rules.progress_minutes and feature is not None and feature.bias != side
            if expired or no_continuation:
                return self.schedule(position, bar.bar_end, ExitDecision("time_expiry" if expired else "time_no_progress", position.lots))
        if not position.protected and position.mfe >= rules.protect_r * position.risk:
            position.protected = True
            position.event(bar.bar_end, "reached_protection_r", state="PROFIT_PROTECT", mfe=position.mfe)
            if rules.protection == "break_even":
                self.tighten(position, position.entry_price, bar.bar_end, "break_even")
            elif rules.protection == "partial" and position.lots >= 2:
                quantity = min(position.lots - 1, max(1, floor(position.lots * rules.partial_fraction)))
                self.schedule(position, bar.bar_end, ExitDecision("partial_profit", quantity))
        if feature is not None and position.current_extreme is not None:
            highs = position.completed_extremes
            highs.append(position.current_extreme)
            if len(highs) > rules.chandelier_bars:
                highs.popleft()
            position.current_extreme = None
            if position.protected and isfinite(feature.atr) and feature.atr > 0 and position.planned is None:
                extreme = max(highs) if side == 1 else min(highs)
                price = extreme - side * feature.atr * rules.chandelier_multiple
                self.tighten(position, price, bar.bar_end, "chandelier", state="TRAILING")
