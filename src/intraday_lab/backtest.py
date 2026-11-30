"""Chronological minute replay for the Phase 1 trend strategy."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import time

import pandas as pd

from .config import CostCase, StudyConfig
from .execution import Fill, capacity, fill, model_price, risk_lots, tradeable
from .exits import ExitDecision, ExitEngine, TrendPosition, initial_stop
from .trend import EntryIntent


@dataclass(frozen=True)
class Simulation:
    trades: list
    fills: list
    events: list
    daily: list
    unresolved: list


def execution_event(trade_id, timestamp, action, previous, state, **details) -> dict:
    return {"trade_id": trade_id, "time": timestamp, "action": action,
            "previous_state": previous, "state": state, **details}


def trade_record(position: TrendPosition, entry: Fill, config: StudyConfig) -> dict:
    intent = position.intent
    last = position.exit_fills[-1]
    unit = config.contract.multiplier
    all_fills = [entry, *position.exit_fills]
    gross = sum((item.reference - entry.reference) * intent.side * item.lots * unit for item in position.exit_fills)
    trading_costs = {key: sum(getattr(item, key) for item in all_fills) for key in ("spread", "slippage", "impact", "fee")}
    return {
        "trade_id": entry.trade_id, "date": str(entry.time.date()), "contract": intent.contract,
        "kind": intent.kind, "direction": "long" if intent.side == 1 else "short", "volatility": intent.volatility,
        "regime": intent.regime, "setup_time": intent.setup_time, "pullback_time": intent.pullback_time,
        "signal_time": intent.time, "order_time": entry.bar_start, "entry_time": entry.time, "entry_bar": entry.bar_start,
        "exit_time": last.time, "exit_bar": last.bar_start, "exit_reason": last.reason,
        "entry_price": entry.price, "exit_price": sum(item.price * item.lots for item in position.exit_fills) / entry.lots,
        "lots": entry.lots, "initial_stop": position.initial_stop, "final_stop": position.stop, "atr": intent.atr,
        "initial_r_points": position.risk, "volume_ratio": intent.volume_ratio,
        "mae_points": position.mae, "mfe_points": position.mfe, "held_minutes": position.minutes,
        "peak_notional": position.peak_notional, "peak_margin": position.peak_margin,
        "max_adverse_cash": position.adverse_cash, "exit_fills": len(position.exit_fills),
        "gross_pnl": gross, **trading_costs, "net_pnl": gross - sum(trading_costs.values()),
    }


def replay(minute: pd.DataFrame, features: pd.DataFrame, intents: dict, config: StudyConfig,
           case: CostCase, start: str, end: str, *, morning_force_exit: time | None = None) -> Simulation:
    sim = Simulation([], [], [], [], [])
    spec = config.contract
    engine = ExitEngine(config.exits, spec.tick, spec.multiplier)
    cash = config.initial_capital
    cutoff = time.fromisoformat(config.exits.entry_cutoff)
    force = time.fromisoformat(config.exits.force_exit)
    feature_lookup = {row.bar_end: row for row in features.itertuples(index=False)}
    id_sequence = 0
    signal_days = defaultdict(dict)
    for timestamp, intent in intents.items():
        signal_days[timestamp.date().isoformat()][timestamp] = intent
    for date, rows in minute.groupby("date", sort=False):
        day = date.date().isoformat()
        if not start <= day <= end:
            continue
        starting_cash = cash
        minimum, maximum = cash, cash
        running_high, intraday_drawdown = cash, 0.0
        position, entry = None, None
        previous_bar = None
        signals = signal_days.get(day, {})
        unmatched = signals.copy()
        fee = config.fee_on(date.date())
        for bar in rows.itertuples(index=False) if signals else ():
            budget = capacity(previous_bar.volume, case) if previous_bar is not None else 0
            now = bar.datetime.time()
            occupied_at_open = position is not None
            gap_stop = False

            if position is not None:
                gap_stop = engine.stop_hit(position, bar.open) and bar.volume > 0
                if gap_stop:
                    engine.observe_stop(position, bar.open)
                    decision = ExitDecision("gap_stop", position.lots)
                elif now >= force or (morning_force_exit is not None and now >= morning_force_exit and bar.slot < 120):
                    decision = ExitDecision("day_flat", position.lots)
                else:
                    decision = position.planned
                if decision is not None:
                    closed = execute_close(sim, engine, position, bar, decision, bar.open, budget, config, case, fee, "open")
                    if closed is not None:
                        budget -= closed.lots
                        cash += (closed.price - entry.price) * position.side * closed.lots * spec.multiplier - closed.fee
                        if position.lots == 0:
                            sim.trades.append(trade_record(position, entry, config))
                            position, entry = None, None

            intent: EntryIntent | None = unmatched.pop(bar.datetime, None)
            if intent is not None:
                id_sequence += 1
                trade_id = id_sequence
                sim.events.append(execution_event(trade_id, intent.time, "signal_confirmed", None, "CREATED", contract=intent.contract, kind=intent.kind))
                sim.events.append(execution_event(trade_id, bar.datetime, "entry_requested", "CREATED", "ENTRY_PENDING"))
                price = model_price(bar.open, intent.side, spec, case)
                stop = initial_stop(price, intent, config.exits, spec.tick)
                rejection = None
                requested = 0
                if occupied_at_open:
                    rejection = "position_busy"
                elif (intent.contract != bar.contract or bar.slot in {0, 120} or now >= cutoff
                      or (morning_force_exit is not None and now >= morning_force_exit and bar.slot < 120)
                      or previous_bar is None
                      or previous_bar.bar_end != bar.datetime or previous_bar.contract != bar.contract):
                    rejection = "session_contract_or_cutoff"
                else:
                    rejection = tradeable(bar, bar.open, intent.side, config, case)
                    if rejection is None:
                        if stop is None:
                            rejection = "atr_stop_filter"
                        else:
                            requested = risk_lots(cash, price, stop, config)
                            if not requested or not budget:
                                rejection = "risk_or_capacity"
                if rejection:
                    sim.events.append(execution_event(trade_id, bar.datetime, rejection, "ENTRY_PENDING", "CANCELLED"))
                else:
                    lots = min(requested, budget)
                    budget -= lots
                    entry = fill(trade_id, bar, "entry", bar.open, intent.side, lots, spec, case, fee, "open")
                    sim.fills.append(entry.record())
                    cash -= entry.fee
                    notional = entry.price * spec.multiplier * lots
                    position = TrendPosition(intent, trade_id, bar.datetime, entry.price, stop, lots,
                                             notional * spec.margin_rate, events=sim.events)
                    position.peak_notional = notional
                    sim.events.append(execution_event(trade_id, bar.datetime, "entry_fill", "ENTRY_PENDING", "OPEN",
                                                       lots=lots, requested_lots=requested, ioc_unfilled=requested - lots, stop=stop))

            if position is not None:
                adverse = bar.low if position.side == 1 else bar.high
                if not gap_stop and bar.volume > 0 and engine.stop_hit(position, adverse):
                    reference = min(bar.open, position.stop) if position.side == 1 else max(bar.open, position.stop)
                    engine.observe_stop(position, reference)
                    reason = "protective_stop" if position.protected else "initial_stop"
                    decision = ExitDecision(reason, position.lots)
                    closed = execute_close(sim, engine, position, bar, decision, reference, budget, config, case, fee, "intrabar")
                    if closed is not None:
                        cash += (closed.price - entry.price) * position.side * closed.lots * spec.multiplier - closed.fee
                        if position.lots == 0:
                            position.minutes += 1
                            sim.trades.append(trade_record(position, entry, config))
                            position, entry = None, None
                if position is not None:
                    engine.close_minute(position, bar, feature_lookup.get(bar.bar_end))

            equity = cash
            if position is not None:
                notional = position.mark * position.lots * spec.multiplier
                position.peak_notional = max(position.peak_notional, notional)
                position.peak_margin = max(position.peak_margin, notional * spec.margin_rate)
                equity += (position.mark - position.entry_price) * position.side * position.lots * spec.multiplier
            minimum, maximum = min(minimum, equity), max(maximum, equity)
            running_high = max(running_high, equity)
            if running_high > 0:
                intraday_drawdown = min(intraday_drawdown, equity / running_high - 1)
            previous_bar = bar

        for scheduled, intent in unmatched.items():
            id_sequence += 1
            sim.events.append(execution_event(id_sequence, intent.time, "signal_confirmed", None, "CREATED", contract=intent.contract, kind=intent.kind))
            sim.events.append(execution_event(id_sequence, scheduled, "entry_requested", "CREATED", "ENTRY_PENDING"))
            sim.events.append(execution_event(id_sequence, scheduled, "missing_execution_bar", "ENTRY_PENDING", "CANCELLED"))

        if position is not None:
            mark = (position.mark - position.entry_price) * position.side * position.lots * spec.multiplier
            sim.unresolved.append({"date": day, "trade_id": position.trade_id, "contract": position.intent.contract,
                                   "lots": position.lots, "marked_pnl": mark, "last_mark": position.mark})
        sim.daily.append({"date": day, "cash_change": cash - starting_cash, "cash": cash,
                          "minimum_equity": minimum, "maximum_equity": maximum, "intraday_drawdown": intraday_drawdown,
                          "unresolved_lots": position.lots if position is not None else 0})
        if position is not None:
            break  # Keep the unresolved position auditable and halt this scenario's replay.
    sim.events.sort(key=lambda event: event["time"])
    for sequence, event in enumerate(sim.events, 1):
        event["sequence"] = sequence
    return sim


def execute_close(sim, engine, position, bar, decision, reference, budget, config, case, fee, phase):
    timestamp = bar.datetime if phase == "open" else bar.bar_end
    if position.planned != decision:
        engine.schedule(position, timestamp, decision)
    reason = tradeable(bar, reference, -position.side, config, case)
    lots = min(decision.lots, budget, position.lots)
    if reason or lots == 0:
        position.event(timestamp, reason or "insufficient_exit_capacity", requested_lots=decision.lots, phase=phase)
        return None
    closed = fill(position.trade_id, bar, decision.reason, reference, -position.side, lots,
                  config.contract, case, fee, phase)
    position.adverse_cash = max(position.adverse_cash, max(0, (position.entry_price - closed.price) * position.side)
                                * position.lots * config.contract.multiplier)
    position.exit_fills.append(closed)
    sim.fills.append(closed.record())
    position.lots -= lots
    remainder = decision.lots - lots
    if position.lots == 0:
        position.planned = None
        state = "CLOSED"
    elif remainder == 0:
        position.planned = None
        state = "PROFIT_PROTECT"
    else:
        position.planned = ExitDecision(decision.reason, remainder)
        state = "EXIT_PENDING"
    position.event(timestamp, "exit_fill", state=state, reason=decision.reason, lots=lots, price=closed.price, phase=phase)
    return closed
