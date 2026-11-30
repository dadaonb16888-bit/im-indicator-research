"""Paired out-of-sample tests for incremental prediction of IM returns."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from .indicator_statistics import SPLITS, adjust_fdr, find_regimes, infer_mean


KEYS = ["contract", "date", "bar_end", "split"]
RETURN_CONTROLS = ["past_return_5m", "past_return_15m"]
OOS = ("validation", "test")


def prepare(features, labels):
    features = features.drop(columns=["trend", "volatility"], errors="ignore")
    for minutes, name in zip((5, 15), RETURN_CONTROLS):
        lag = labels.loc[labels.horizon.eq(minutes), ["contract", "date", "split", "diagnostic_end", "diagnostic_return"]]
        lag = lag.rename(columns={"diagnostic_end": "bar_end", "diagnostic_return": name})
        features = features.merge(lag, on=KEYS, how="left", validate="m:1")
    # Calendar time is known when the decision is made.
    features["clock_minute"] = features.bar_end.dt.hour * 60 + features.bar_end.dt.minute
    return find_regimes(features)


def ridge(train_x, train_y, query_x, alpha):
    """Fit the scale, intercept and coefficients using only the training fold."""
    center, scale = train_x.mean(axis=0), train_x.std(axis=0)
    scale = np.where(scale > 0, scale, 1)
    x = (train_x - center) / scale
    y_mean = train_y.mean()
    penalty = alpha * len(train_y) * np.eye(x.shape[1])
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ (train_y - y_mean))
    return y_mean + (query_x - center) / scale @ coefficients


def score(frame, anchor, cfg):
    actual = frame.actual.to_numpy()
    reduced_error = np.square(actual - frame.reduced)
    full_error = np.square(actual - frame.full)
    reference = np.square(actual - anchor).sum()
    gain = reduced_error - full_error
    daily = gain.groupby(frame.date).mean()
    scale = 10000 ** 2
    r2_reduced = 1 - reduced_error.sum() / reference if reference > 0 else np.nan
    r2_full = 1 - full_error.sum() / reference if reference > 0 else np.nan
    sp = frame[["actual", "reduced", "full"]].rank().corr()
    inf = infer_mean(daily * scale, cfg)
    return {"n": len(frame), "days": len(daily), "r2_reduced": r2_reduced, "r2_full": r2_full,
            "delta_r2": gain.sum() / reference if reference > 0 else np.nan,
            "rank_ic_reduced": sp.at["actual", "reduced"], "rank_ic_full": sp.at["actual", "full"],
            "daily_mse_gain_bps2": daily.mean() * scale, **inf}


def comparisons(candidates, groups):
    for feature in candidates:
        yield "single", feature, [], [feature]
    pool = list(dict.fromkeys(f for members in groups.values() for f in members))
    yield "joint", "all_groups", [], pool
    for group, members in groups.items():
        yield "ablation", group, [f for f in pool if f not in members], pool


def evaluate(features, labels, parent_cfg, cfg):
    scores, strata = [], []
    variants = list(comparisons(parent_cfg["indicators"], cfg["groups"]))
    for timeframe, rows in features.groupby("timeframe"):
        for horizon, responses in labels.groupby("horizon"):
            merged = rows.merge(responses[KEYS + cfg["targets"]], on=KEYS, validate="1:1")
            for target in cfg["targets"]:
                for family, variant, reduced, full in variants:
                    factors = [target, *RETURN_CONTROLS, *full]
                    sample = merged.loc[np.isfinite(merged[factors]).all(axis=1)].copy().reset_index(drop=True)
                    training = sample.split.eq("train")
                    sizes = sample.groupby("split").date.nunique()
                    ready = all(sizes.get(split, 0) >= cfg["min_days_per_split"] for split in SPLITS)
                    ident = {"timeframe": int(timeframe), "horizon": int(horizon), "target": target,
                             "family": family, "variant": variant,
                             "status": "ok" if ready else "insufficient_days",
                             "train_days": sizes.get("train", 0)}
                    if ready:
                        y = sample.loc[training, target].to_numpy()
                        anchor = y.mean()
                        # Seen training clock slots establish the encoding for both models.
                        clock = pd.Categorical(sample.clock_minute, categories=sorted(sample.loc[training, "clock_minute"].unique()))
                        dummies = pd.get_dummies(clock, dtype=float).to_numpy()
                        for model, fields in (("reduced", reduced), ("full", full)):
                            x = np.column_stack([sample[[*RETURN_CONTROLS, *fields]].to_numpy(), dummies])
                            sample[model] = ridge(x[training], y, x, cfg["ridge_alpha"])
                        sample = sample.rename(columns={target: "actual"})
                    for split in OOS:
                        sliced = sample[sample.split.eq(split)]
                        dims = {**ident, "split": split}
                        metrics = score(sliced, anchor, parent_cfg) if ready else {
                            "n": len(sliced), "days": sizes.get(split, 0)}
                        scores.append({**dims, **metrics})
                        if not ready or split != "test":
                            continue
                        for layer in ("trend", "volatility"):
                            for state, group in sliced.groupby(layer):
                                strata.append({**dims, "layer": layer, "state": state, **score(group, anchor, parent_cfg)})
    result = pd.DataFrame(scores)
    for column in ("p_value", "delta_r2", "daily_mse_gain_bps2"):
        if column not in result:
            result[column] = np.nan
    result["q_value"] = result.groupby(["family", "split"]).p_value.transform(adjust_fdr)
    stats = ["delta_r2", "daily_mse_gain_bps2"]
    keys = ["timeframe", "horizon", "target", "family", "variant"]
    validation = result.loc[result.split.eq("validation"), [*keys, *stats]].set_index(keys).add_prefix("validation_")
    result = result.join(validation, on=keys)
    result["supported"] = (result.split.eq("test") & result.q_value.le(parent_cfg["fdr_alpha"])
                           & result.delta_r2.gt(0) & result.daily_mse_gain_bps2.gt(0)
                           & result.validation_delta_r2.gt(0) & result.validation_daily_mse_gain_bps2.gt(0))
    return result, pd.DataFrame(strata)


def regime_coverage(features):
    tables = []
    for layer in ("trend", "volatility"):
        density = features.groupby(["timeframe", "split", layer], dropna=False).agg(
            observations=("date", "size"), days=("date", "nunique")).reset_index()
        tables.append(density.rename(columns={layer: "state"}).assign(layer=layer))
    return pd.concat(tables, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/indicator_incremental.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.phase3, args.config, args.out)


def run(source, config, out):
    if out.exists():
        raise FileExistsError(out)
    manifest = source / "manifest.json"
    db_file = source / "study.sqlite"
    parent = json.loads(manifest.read_bytes())
    cfg = json.loads(config.read_bytes())
    if cfg["ridge_alpha"] <= 0 or cfg["min_days_per_split"] < 1:
        raise ValueError("Use a positive ridge penalty and minimum sample size")
    with closing(sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Phase 3 study database failed its integrity check")
        features = pd.read_sql("SELECT * FROM features", db, parse_dates=["bar_end", "date"])
        labels = pd.read_sql("SELECT * FROM labels", db, parse_dates=["bar_end", "date", "diagnostic_end"])
    # Recalculate states independently of the stored classification.
    features, thresholds = prepare(features, labels)
    if thresholds != {int(k): v for k, v in parent["regime_thresholds"].items()}:
        raise ValueError("Recomputed state thresholds differ from Phase 3")
    summary, strata = evaluate(features, labels, parent["study"], cfg)
    coverage = regime_coverage(features)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=out.name + ".", dir=out.parent))
    try:
        summary.to_csv(temp / "incremental.csv", index=False)
        strata.to_csv(temp / "regime_results.csv", index=False)
        coverage.to_csv(temp / "regime_coverage.csv", index=False)
        features[["contract", "date", "bar_end", "timeframe", "split", "trend", "volatility",
                  *RETURN_CONTROLS]].to_csv(temp / "states.csv", index=False)
        lineage = {"phase3_inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (manifest, db_file)},
                   "config": cfg, "thresholds": thresholds, "pandas": pd.__version__, "numpy": np.__version__,
                   "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in Path(__file__).parent.glob("indicator_*.py")}}
        (temp / "manifest.json").write_text(json.dumps(lineage, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(temp / "REPORT.md", summary, strata, coverage, parent["study"], cfg)
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def write_report(path, summary, strata, coverage, parent, cfg):
    test = summary[summary.split.eq("test")]
    single = test[test.family.eq("single")]
    supported = test[test.supported]
    text = [
        "# IM 市场状态与增量信息研究", "",
        "沿用 Phase 3 的准入日期、特征参数和时间切分。Phase 3 已经查看过同一个测试窗口。"
        "本报告的样本外结果用于回顾性比较，独立确认需要新的留出窗口。", "",
        "| 收益目标 | 单项组合 | 达到样本门槛 | 稳定改善组合 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for target, group in single.groupby("target", sort=False):
        text.append(f"| {target} | {len(group)} | {group.status.eq('ok').sum()} | {group.supported.sum()} |")
    text.extend([
        "", "基准特征使用决策时已完成的过去 5 分钟和 15 分钟收益以及日内时点。"
        "基准和扩展模型在每个比较中共享完全相同的训练和评估行。岭回归的中心、尺度与系数只用训练数据。"
        f"两模型的日均平方损失差采用 HAC 检验和分块 Bootstrap。按比较类型及阶段在两类收益目标上统一校正 FDR。"
        f"稳定改善要求验证和测试的 ΔR²、日均损失改善都为正，且测试 q ≤ {parent['fdr_alpha']:.2f}。",
        "", "## 稳定改善与消融", "",
        "消融列中的正 ΔR² 表示保留该组优于移除该组。各消融使用同一完整特征样本。",
        "", "| 收益目标 | 比较 | 特征或特征组 | 周期 | 期限 | 验证 ΔR² | 测试 ΔR² | 测试天数 | q 值 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in supported.sort_values(["target", "family", "q_value"]).itertuples():
        text.append(f"| {r.target} | {r.family} | {r.variant} | {r.timeframe}m | {r.horizon}m | "
                    f"{r.validation_delta_r2:.4%} | {r.delta_r2:.4%} | {r.days} | {r.q_value:.4g} |")
    if supported.empty:
        text.extend(["", "本轮没有组合同时达到上述判定条件。"])
    weak = test.loc[test.family.eq("ablation") & test.status.eq("ok") & ~test.supported]
    text.extend([
        "", f"可评估的 {test.family.eq('ablation').mul(test.status.eq('ok')).sum()} 组消融中，"
        f"{len(weak)} 组未观察到稳定贡献。该结果只适用于本次基准、特征组合和样本。",
        "", "## 市场状态", "",
        "趋势状态使用训练集 ADX 中位数和当时 EMA 快慢比的符号判定。"
        "波动状态使用训练集 NATR 的三分位阈值。趋势和波动各自标记，预热不足时留在 unknown。"
        "状态分层结果用于描述，未对状态内的结果筛选显著性。"
        f"结果覆盖 {len(strata)} 个状态比较。每个训练、验证、测试分段至少需要 {cfg['min_days_per_split']} 个有完整输入的交易日才拟合。",
        "", "| 周期 | 维度 | 测试集判定状态 | 决策时点数 |",
        "| ---: | --- | --- | ---: |",
    ])
    for r in coverage.loc[coverage.split.eq("test")].itertuples():
        text.append(f"| {r.timeframe}m | {r.layer} | {r.state} | {r.observations} |")
    text.extend(["", "[增量检验及消融](incremental.csv) · [状态结果](regime_results.csv) · "
                 "[状态覆盖](regime_coverage.csv) · [运行清单](manifest.json)"])
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
