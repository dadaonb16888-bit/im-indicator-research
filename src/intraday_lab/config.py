"""Frozen, serializable Phase 1 configuration."""

import json
from dataclasses import dataclass, field
from datetime import date, time
from pathlib import Path


@dataclass(frozen=True)
class ContractSpec:
    product: str = "IM"
    multiplier: int = 200
    tick: float = 0.2
    margin_rate: float = 0.15


@dataclass(frozen=True)
class FeeRule:
    effective: str
    open_rate: float
    close_today_rate: float


@dataclass(frozen=True)
class CostCase:
    half_spread_ticks: int
    slippage_ticks: int
    impact_ticks: int
    fee_multiplier: float
    participation: float


@dataclass(frozen=True)
class SignalConfig:
    fast_ema: int = 20
    slow_ema: int = 60
    atr_period: int = 14
    slope_bars: int = 3
    breakout_bars: int = 6
    opening_range_bars: int = 6
    volume_days: int = 10
    min_volume_days: int = 5
    volume_multiple: float = 1.5
    use_minute_ema: bool = True
    pullback_bars: int = 5
    pullback_band_atr: float = 0.35
    stop_buffer_ticks: int = 1
    afternoon_start: str = "14:00"
    morning_min_bars: int = 6
    morning_min_move_atr: float = 0.5
    enable_afternoon: bool = True


@dataclass(frozen=True)
class ExitConfig:
    min_stop_atr: float = 0.5
    max_stop_atr: float | None = 1.5
    protect_r: float = 1.0
    protection: str = "break_even"
    partial_fraction: float = 0.5
    chandelier_bars: int = 15
    chandelier_multiple: float = 2.5
    check_minutes: int = 10
    progress_minutes: int = 20
    expiry_minutes: int = 30
    min_progress_r: float = 0.3
    structure_exit: bool = True
    reversal_exit: bool = True
    vwap_exit: bool = True
    entry_cutoff: str = "14:45"
    force_exit: str = "14:50"
    max_hold_minutes: int | None = None


@dataclass(frozen=True)
class StudyConfig:
    contract: ContractSpec = field(default_factory=ContractSpec)
    signals: SignalConfig = field(default_factory=SignalConfig)
    exits: ExitConfig = field(default_factory=ExitConfig)
    fees: tuple[FeeRule, ...] = (
        FeeRule("2022-07-22", 0.000023, 0.000345),
        FeeRule("2023-03-20", 0.000023, 0.00023),
    )
    costs: dict[str, CostCase] = field(default_factory=lambda: {
        "normal": CostCase(1, 1, 0, 1.0, 0.05),
        "conservative": CostCase(1, 2, 1, 1.25, 0.025),
        "stress": CostCase(2, 3, 2, 1.5, 0.01),
    })
    initial_capital: float = 2_000_000.0
    max_lots: int = 2
    risk_fraction: float = 0.0035
    leverage_limit: float = 2.0
    margin_fraction: float = 0.6
    indicative_limit_fraction: float = 0.1
    development_end: str = "2024-12-31"
    validation_end: str = "2025-12-31"

    def fee_on(self, day: date) -> FeeRule:
        rule = next((rule for rule in reversed(self.fees) if rule.effective <= day.isoformat()), None)
        if rule is None:
            raise ValueError(f"No configured fee schedule on {day}")
        return rule

    def validate(self) -> None:
        sig, ext, spec = self.signals, self.exits, self.contract
        if not 0 < sig.fast_ema < sig.slow_ema or not 0 < sig.min_volume_days <= sig.volume_days:
            raise ValueError("Invalid EMA or volume history windows")
        if min(sig.atr_period, sig.slope_bars, sig.breakout_bars, sig.opening_range_bars, sig.pullback_bars, sig.morning_min_bars) <= 0:
            raise ValueError("Signal windows must be positive")
        if max(sig.breakout_bars, sig.opening_range_bars, sig.morning_min_bars) >= 24:
            raise ValueError("Breakout and morning validation windows must fit one session")
        if min(sig.volume_multiple, sig.pullback_band_atr, sig.morning_min_move_atr) <= 0 or sig.stop_buffer_ticks < 0:
            raise ValueError("Invalid signal thresholds")
        if not time(13) <= time.fromisoformat(sig.afternoon_start) < time.fromisoformat(ext.entry_cutoff) < time.fromisoformat(ext.force_exit) < time(15):
            raise ValueError("Invalid afternoon and liquidation times")
        if not 0 < ext.check_minutes < ext.progress_minutes < ext.expiry_minutes:
            raise ValueError("Time checkpoints must be ordered")
        if min(ext.min_stop_atr, ext.protect_r, ext.chandelier_multiple, ext.chandelier_bars, ext.min_progress_r) <= 0:
            raise ValueError("Exit thresholds must be positive")
        if ext.max_stop_atr is not None and ext.max_stop_atr < ext.min_stop_atr:
            raise ValueError("Invalid ATR stop bounds")
        if ext.protection not in {"original", "break_even", "partial"} or not 0 < ext.partial_fraction < 1:
            raise ValueError("Invalid protection rule")
        if ext.max_hold_minutes is not None and ext.max_hold_minutes <= 0:
            raise ValueError("Invalid maximum hold time")
        if min(spec.tick, spec.multiplier, self.initial_capital, self.max_lots, self.leverage_limit) <= 0:
            raise ValueError("Invalid capital, lot or contract specification")
        if not all(0 < x <= 1 for x in (spec.margin_rate, self.risk_fraction, self.margin_fraction, self.indicative_limit_fraction)):
            raise ValueError("Invalid margin, risk or price-limit parameter")
        boundaries = [date.fromisoformat(rule.effective) for rule in self.fees]
        if not boundaries or boundaries != sorted(set(boundaries)) or any(min(rule.open_rate, rule.close_today_rate) < 0 for rule in self.fees):
            raise ValueError("Invalid fee schedule")
        if date.fromisoformat(self.development_end) >= date.fromisoformat(self.validation_end):
            raise ValueError("Chronological sample boundaries are required")
        for costs in self.costs.values():
            if min(costs.half_spread_ticks, costs.slippage_ticks, costs.impact_ticks) < 0 or not 0 < costs.participation <= 1 or costs.fee_multiplier <= 0:
                raise ValueError("Invalid execution costs")


def load_config(path: Path) -> StudyConfig:
    values = json.loads(path.read_text(encoding="utf-8"))
    config = StudyConfig(
        contract=ContractSpec(**values.pop("contract")), signals=SignalConfig(**values.pop("signals")),
        exits=ExitConfig(**values.pop("exits")), fees=tuple(FeeRule(**rule) for rule in values.pop("fees")),
        costs={name: CostCase(**case) for name, case in values.pop("costs").items()}, **values,
    )
    config.validate()
    if set(config.costs) != {"normal", "conservative", "stress"}:
        raise ValueError("The Phase 1 report requires normal, conservative and stress scenarios")
    return config
