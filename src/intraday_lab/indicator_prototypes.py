"""Walk-forward replay of three fixed IM strategy prototypes."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import replace
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import replay
from .config import load_config
from .indicator_data import audit_minutes, reference_data, snapshot
from .indicator_prototype_signals import build_signal_bars, fit_thresholds, signal_intents, walk_windows
from .market import ROOT, SHANGHAI
from .reporting import breakdowns, period


def market_snapshot(data_root, study, planned, receipt, cfg):
    feature_cfg = study["features"]
    manifest = {}
    calendar, metadata, daily = reference_data(data_root, feature_cfg, manifest)
    first, last = (pd.Timestamp(study["study"][key], tz=SHANGHAI) for key in ("start", "end"))
    requested = calendar[(calendar >= first) & (calendar <= last)]
    history, replay_days = [], []
    for contract, dates in planned.groupby("contract"):
        path = data_root / feature_cfg["raw"] / f"{contract}_1分钟.csv"
        checks = []
        raw = audit_minutes(snapshot(path, manifest), contract, calendar, requested, feature_cfg["tick_size"],
                            daily, metadata.loc[contract], checks)
        clean = {r["date"] for r in checks if not r["issues"] and r["daily_reference"] and r["feature_rows"] == 240}
        if not set(dates.date) <= clean:
            raise ValueError(f"Source qualification changed for {contract}")
        history.append(raw.loc[raw.date.isin(clean)])
        frame = raw.loc[raw.date.isin(dates.date)].copy()
        settlements = daily.xs(contract, level="contract").pre_settle
        frame["previous_close"] = frame.date.map(settlements)
        if not np.isfinite(frame.previous_close).all() or not frame.previous_close.gt(0).all():
            raise ValueError(f"Missing previous settlement for {contract}")
        expiry = frame.date.eq(metadata.at[contract, "last_trade_date"])
        fraction = np.where(expiry, cfg["indicative_expiry_limit"], cfg["indicative_regular_limit"])
        step = feature_cfg["tick_size"]
        frame["lower_limit"] = np.ceil(frame.previous_close * (1 - fraction) / step - 1e-8) * step
        frame["upper_limit"] = np.floor(frame.previous_close * (1 + fraction) / step + 1e-8) * step
        replay_days.append(frame.rename(columns={"timestamp": "datetime"}))
    for path, digest in manifest.items():
        expected = receipt.get(Path(path).resolve())
        if expected != digest:
            raise ValueError(f"Input differs from Phase 3 snapshot: {path}")
    minute = pd.concat(replay_days, ignore_index=True).sort_values(["date", "datetime"])
    bars = build_signal_bars(pd.concat(history, ignore_index=True), feature_cfg, cfg["breakout_bars"])
    bars = bars.merge(planned[["date", "contract"]], on=["date", "contract"], validate="m:1")
    return minute, bars, manifest


def extended_metrics(simulation, first, last, capital, annual_days=244):
    result = period(simulation, first, last, capital)
    days = len(simulation.daily)
    pnl = np.array([row["cash_change"] for row in simulation.daily])
    opening = capital + np.r_[0.0, np.cumsum(pnl)[:-1]] if days else np.array([])
    daily_returns = pnl / opening if days and (opening > 0).all() else np.array([])
    valid_equity = len(daily_returns) > 1
    annual = (1 + result["return"]) ** (annual_days / days) - 1 if (
        valid_equity and days >= annual_days and result["return"] > -1) else None
    peak, duration, longest = capital, 0, 0
    for row in simulation.daily:
        peak = max(peak, row["maximum_equity"])
        duration = duration + 1 if row["cash"] < peak else 0
        longest = max(longest, duration)
    turnover = sum(fill["price"] * fill["lots"] for fill in simulation.fills)
    return {**result, "annual_return": annual, "annual_volatility": float(daily_returns.std(ddof=1) * math.sqrt(annual_days))
            if valid_equity else None, "calmar": annual / abs(result["max_drawdown"]) if (
                annual is not None and result["max_drawdown"]) else None, "drawdown_sessions": longest,
            "turnover_points_lots": turnover, "last_cash": simulation.daily[-1]["cash"] if days else capital}


def walk_replay(minute, bars, admitted, settings, config):
    results = {name: [] for name in ["folds", "metrics", "trades", "fills", "events", "equity", "unresolved", "breakdowns"]}
    morning = time.fromisoformat(settings["morning_force_exit"])
    for fold, (train, test) in enumerate(walk_windows(admitted, settings), 1):
        first, last = test[0].date().isoformat(), test[-1].date().isoformat()
        levels = fit_thresholds(bars.loc[bars.date.isin(train)], settings)
        results["folds"].append({"fold": fold, "train_start": train[0].date(), "train_end": train[-1].date(),
                                 "test_start": first, "test_end": last, "test_days": len(test), **levels})
        test_bars, intents = signal_intents(bars.loc[bars.date.isin(test)], settings, levels)
        cohort = minute.loc[minute.date.isin(test)]
        for name, orders in intents.items():
            exit_cfg = replace(config.exits, max_hold_minutes=settings["max_holding_minutes"][name],
                               vwap_exit=name != "range_reversal")
            rules = replace(config, exits=exit_cfg)
            rules.validate()
            for cost_name, cost in config.costs.items():
                index = {"fold": fold, "prototype": name, "cost_case": cost_name}
                sim = replay(cohort, test_bars, orders, rules, cost, first, last, morning_force_exit=morning)
                stats = extended_metrics(sim, first, last, config.initial_capital)
                results["metrics"].append({**index, **stats, "signals": len(orders), "turnover_ratio":
                                           stats["turnover_points_lots"] * config.contract.multiplier / config.initial_capital})
                for table, rows in (("trades", sim.trades), ("fills", sim.fills), ("events", sim.events),
                                    ("equity", sim.daily), ("unresolved", sim.unresolved),
                                    ("breakdowns", breakdowns(sim, config.initial_capital))):
                    results[table].extend({**index, **row} for row in rows)
    if not results["folds"]:
        raise ValueError("No walk-forward fold meets the configured coverage")
    return results


def write_report(output, metrics, folds, phase4):
    totals = metrics.groupby(["prototype", "cost_case"])[["sessions", "trades", "gross_pnl", "net_pnl",
                                                          "unresolved_sessions"]].sum()
    lines = [
        "# IM 三类策略原型离线回放", "",
        f"按时间运行 {len(folds)} 个走步窗口。每个窗口先用此前的准入交易日估计阈值，再回放后续交易日。"
        "每个原型和成本情景独立计资，各折从同一起始权益开始。累计损益为各折金额之和。",
        "",
        "| 原型 | 成本情景 | 回放日 | 平仓笔数 | 毛损益（元） | 净损益（元） | 未平仓中止日 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (model, cost), row in totals.iterrows():
        lines.append(f"| {model} | {cost} | {int(row.sessions)} | {int(row.trades)} | {row.gross_pnl:,.0f} | "
                     f"{row.net_pnl:,.0f} | {int(row.unresolved_sessions)} |")
    lines.extend([
        "", "## 口径", "",
        "- 三个原型使用已完成的 5 分钟信号。突破和回调使用已完成的 30 分钟与 60 分钟过滤。"
        "突破额外要求同时间槽相对成交量，回调用缩量回踩和放量恢复，震荡反转以 VWAP 为退出参考。",
        "- 信号后按配置延迟提交第一次可成交分钟的市价模拟。先处理已生效的止损。"
        "成交量参与率使用上一完整分钟的成交量，平仓手续费按平今情景计。"
        "旧合约和新合约持仓各自撮合，换月没有跨日持仓或连续价格拼接损益。",
        "- 涨跌停由独立日线前结算价和配置区间近似。三档费率和价差、滑点、冲击来自现有离线模型配置，"
        "属于研究情景。走步窗口仍在已研究过的历史数据范围内。",
        f"- Phase 4 可通过稳定改善条件的增量对照为 {phase4} 组。以下策略结果仍按规格书固定原型计算。",
        "", "[分折绩效](metrics.csv) · [多空与市场状态统计](breakdowns.csv) · [逐笔](trades.csv) · "
        "[逐成交](fills.csv) · [订单事件](events.csv) · [权益](equity.csv) · [换月记录](rolls.csv)",
    ])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(data_root, phase3, phase4, prototypes, execution, out):
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads(prototypes.read_bytes())
    if min(cfg[k] for k in ["train_days", "test_days", "minimum_test_days", "breakout_bars"]) < 1 or not (
            0 <= cfg["embargo_days"] < cfg["test_days"] and 1 <= cfg["signal_delay_minutes"] < 5):
        raise ValueError("Invalid backtest window or signal delay")
    parent_manifest = phase3 / "manifest.json"
    sample = phase3 / "sample_days.csv"
    incremental = phase4 / "incremental.csv"
    parent = json.loads(parent_manifest.read_bytes())
    receipt = {Path(path).resolve(): digest for path, digest in parent["source_sha256"].items()}
    control = pd.read_csv(sample, parse_dates=["date", "source_date"])
    planned = control.loc[control.split.ne("excluded")].sort_values("date")
    active = pd.DatetimeIndex(planned.date)
    config = load_config(execution)
    minute, bars, inputs = market_snapshot(data_root.resolve(), parent, planned, receipt, cfg)
    if len(minute) != 240 * len(active):
        raise ValueError("Unexpected replay minute coverage")
    tables = walk_replay(minute, bars, active, cfg, config)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=out.name + ".", dir=out.parent))
    try:
        for key, rows in tables.items():
            pd.DataFrame(rows, columns=None if rows else ["fold", "prototype", "cost_case"]).to_csv(
                temp / f"{key}.csv", index=False)
        prior = control.contract.shift()
        changed = control.contract.notna() & prior.notna() & control.contract.ne(prior)
        control.loc[changed, ["date", "source_date", "contract", "score", "split"]].assign(
            previous_contract=prior[changed], carry_policy="daily_flat").to_csv(temp / "rolls.csv", index=False)
        write_report(temp, pd.DataFrame(tables["metrics"]), tables["folds"], int(pd.read_csv(incremental).supported.sum()))
        receipt = {"config": cfg, "source_sha256": inputs, "dependencies_sha256":
                   {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (parent_manifest, sample, incremental, execution)},
                   "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in Path(__file__).parent.glob("*.py")},
                   "numpy": np.__version__, "pandas": pd.__version__}
        (temp / "manifest.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--phase4", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/indicator_prototypes.json"))
    parser.add_argument("--execution", type=Path, default=Path("configs/phase1.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_root, args.phase3, args.phase4, args.config, args.execution, args.out)


if __name__ == "__main__":
    main()
