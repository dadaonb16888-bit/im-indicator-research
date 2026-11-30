"""Auditable replay metrics and breakdowns."""

import math

import numpy as np

from .backtest import Simulation


def metrics(trades: list, daily: list, capital: float, *, annual_days=244) -> dict:
    pnl = np.array([trade["net_pnl"] for trade in trades], dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    mean_win = float(wins.mean()) if len(wins) else None
    mean_loss = float(losses.mean()) if len(losses) else None
    day_pnl = np.array([row["cash_change"] for row in daily], dtype=float)
    starting = capital + np.r_[0.0, np.cumsum(day_pnl)[:-1]] if len(daily) else np.array([])
    day_returns = day_pnl / starting if len(daily) and (starting > 0).all() else np.array([])
    sigma = float(day_returns.std(ddof=1)) if len(day_returns) > 1 else 0.0
    downside = float(np.sqrt(np.square(np.minimum(day_returns, 0)).mean())) if len(day_returns) else 0.0
    gross = sum(trade["gross_pnl"] for trade in trades)
    cost = sum(sum(trade[key] for key in ("spread", "slippage", "impact", "fee")) for trade in trades)
    gross_abs = sum(abs(trade["gross_pnl"]) for trade in trades)
    return {
        "sessions": len(daily), "trades": len(trades), "gross_pnl": gross, "cost": cost, "net_pnl": float(pnl.sum()),
        "return": float(day_pnl.sum() / capital) if len(daily) else None,
        "expectancy": float(pnl.mean()) if len(trades) else None,
        "win_rate": len(wins) / len(trades) if len(trades) else None,
        "average_win": mean_win, "average_loss": mean_loss,
        "payoff": mean_win / abs(mean_loss) if mean_win is not None and mean_loss is not None else None,
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "max_drawdown": drawdown(daily, capital) if len(daily) else None,
        "sharpe": float(day_returns.mean() / sigma * math.sqrt(annual_days)) if sigma else None,
        "sortino": float(day_returns.mean() / downside * math.sqrt(annual_days)) if downside else None,
        "mean_mae_points": float(np.mean([trade["mae_points"] for trade in trades])) if trades else None,
        "mean_mfe_points": float(np.mean([trade["mfe_points"] for trade in trades])) if trades else None,
        "mean_held_minutes": float(np.mean([trade["held_minutes"] for trade in trades])) if trades else None,
        "peak_margin": max((trade["peak_margin"] for trade in trades), default=0.0),
        "max_adverse_cash": max((trade["max_adverse_cash"] for trade in trades), default=0.0),
        "cost_to_absolute_gross": cost / gross_abs if gross_abs else None,
        "unresolved_sessions": sum(row["unresolved_lots"] > 0 for row in daily),
    }


def drawdown(daily: list, capital: float) -> float:
    previous_peak = capital
    result = 0.0
    for row in daily:
        result = min(result, row["minimum_equity"] / previous_peak - 1, row["intraday_drawdown"])
        previous_peak = max(previous_peak, row["maximum_equity"])
    return result


def period(simulation: Simulation, start: str, end: str, initial_capital: float) -> dict:
    daily = [row for row in simulation.daily if start <= row["date"] <= end]
    capital = daily[0]["cash"] - daily[0]["cash_change"] if daily else initial_capital
    trades = [trade for trade in simulation.trades if start <= trade["date"] <= end]
    return {"start": start, "end": end, "starting_capital": capital, **metrics(trades, daily, capital)}


def breakdowns(simulation: Simulation, capital: float) -> list[dict]:
    rows = []
    for dimension, length in (("year", 4), ("month", 7)):
        keys = {row["date"][:length] for row in simulation.daily}
        for key in sorted(keys):
            selected = [row["date"] for row in simulation.daily if row["date"].startswith(key)]
            rows.append({"dimension": dimension, "key": key, **period(simulation, selected[0], selected[-1], capital)})
    for dimension in ("direction", "kind", "regime", "volatility", "exit_reason", "entry_hour"):
        groups = {}
        for trade in simulation.trades:
            key = trade["entry_time"].strftime("%H:00") if dimension == "entry_hour" else trade[dimension]
            groups.setdefault(key, []).append(trade)
        for key, trades in sorted(groups.items()):
            rows.append({"dimension": dimension, "key": key, **metrics(trades, [], capital)})
    return rows
