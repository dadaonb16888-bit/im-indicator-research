"""Conservative minute-OHLC execution, costs and single-contract exposure."""

from dataclasses import asdict, dataclass
from math import floor, isfinite

from .config import ContractSpec, CostCase, FeeRule, StudyConfig


@dataclass(frozen=True)
class Fill:
    trade_id: int
    time: object
    bar_start: object
    phase: str
    contract: str
    reason: str
    side: int
    lots: int
    reference: float
    price: float
    spread: float
    slippage: float
    impact: float
    fee: float

    def record(self) -> dict:
        return asdict(self)


def model_price(reference: float, side: int, spec: ContractSpec, case: CostCase) -> float:
    ticks = case.half_spread_ticks + case.slippage_ticks + case.impact_ticks
    return round(reference + side * spec.tick * ticks, 10)


def fill(trade_id, bar, reason, reference, side, lots, spec, case, fees: FeeRule, phase) -> Fill:
    price = model_price(reference, side, spec, case)
    units = spec.multiplier * lots
    rate = fees.open_rate if reason == "entry" else fees.close_today_rate
    timestamp = bar.datetime if phase == "open" else bar.bar_end
    return Fill(trade_id, timestamp, bar.datetime, phase, bar.contract, reason, side, lots, reference, price,
                case.half_spread_ticks * spec.tick * units, case.slippage_ticks * spec.tick * units,
                case.impact_ticks * spec.tick * units, price * units * rate * case.fee_multiplier)


def capacity(previous_volume: float, case: CostCase) -> int:
    return max(0, floor(previous_volume * case.participation))


def tradeable(bar, reference: float, side: int, config: StudyConfig, case: CostCase) -> str | None:
    # Volume == 0 identifies a historical bar with no print. Positive current
    # volume is never used to infer how many contracts were available at its open.
    if bar.volume == 0:
        return "no_print"
    price = model_price(reference, side, config.contract, case)
    if not isfinite(price) or price <= 0:
        return "invalid_execution_price"
    market_limit = getattr(bar, "upper_limit" if side == 1 else "lower_limit", float("nan"))
    if isfinite(market_limit):
        return "price_limit" if (price - market_limit) * side >= 0 else None
    if isfinite(bar.previous_close):
        limit = bar.previous_close * (1 + config.indicative_limit_fraction * side)
        if (price - limit) * side >= 0:
            return "indicative_price_limit"
    return None


def risk_lots(capital: float, price: float, stop: float, config: StudyConfig) -> int:
    units = config.contract.multiplier
    notional = price * units
    margin = notional * config.contract.margin_rate
    return max(0, min(config.max_lots,
                      floor(capital * config.risk_fraction / (abs(price - stop) * units)),
                      floor(capital * config.leverage_limit / notional),
                      floor(capital * config.margin_fraction / margin)))
