"""Run the predeclared IM single-indicator experiment on audited local minutes."""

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

from .indicator_data import audit_minutes, dominant_map, reference_data, snapshot
from .indicator_features import aggregate_bars, segment_features
from .indicator_labels import build_forward_labels
from .indicator_statistics import find_regimes, split_dates, study
from .market import ROOT, SHANGHAI


def prepare_samples(root, feature_cfg, cfg, manifest):
    days, meta, daily = reference_data(root, feature_cfg, manifest)
    start, end = (pd.Timestamp(cfg[k], tz=SHANGHAI) for k in ("start", "end"))
    if start < days.min() or end > days.max() or start > end:
        raise ValueError("Study dates must be inside calendar coverage")
    requested = days[(days >= start) & (days <= end)]
    mapping = dominant_map(days, requested, meta, daily, feature_cfg["map_by"])
    selected = mapping.contract.dropna().unique()
    spot_rows = []
    spot = audit_minutes(snapshot(root / feature_cfg["spot"], manifest), "000852",
                         days, requested, None, daily, None, spot_rows)
    clean_spot_days = {r["date"] for r in spot_rows if not r["issues"] and r["feature_rows"] == 240}
    spot = spot[spot.date.isin(clean_spot_days)] if not spot.empty else spot
    spot_close = spot.set_index("bar_end").close if not spot.empty else pd.Series(dtype=float)

    audits, features, minutes = [], [], []
    raw = root / feature_cfg["raw"]
    for contract in sorted(selected):
        file = raw / f"{contract}_1分钟.csv"
        if not file.exists():
            continue
        actual = []
        minute = audit_minutes(snapshot(file, manifest), contract, days, requested, feature_cfg["tick_size"],
                               daily, meta.loc[contract], actual)
        audits.extend(actual)
        clean = {r["date"] for r in actual if not r["issues"] and r["daily_reference"] and r["feature_rows"] == 240}
        study_days = clean & set(mapping.loc[mapping.contract.eq(contract), "date"])
        if not study_days:
            continue
        # Independently verified non-dominant sessions can supply a contract's causal warm-up.
        minute = minute.loc[minute.date.isin(clean)]
        minutes.append(minute.loc[minute.date.isin(study_days)])
        for size in cfg["frames"]:
            bars = aggregate_bars(minute, size)
            bars["spot_close"] = bars.bar_end.map(spot_close)
            bars["if_close"] = np.nan
            for _, segment in bars.groupby("segment"):
                relevant = segment.date.isin(study_days)
                if relevant.any():
                    result = segment_features(segment, feature_cfg)
                    cols = ["contract", "date", "bar_end", *dict.fromkeys([*cfg["indicators"], "adx", "natr", "ema_ratio"])]
                    features.append(result.loc[relevant, cols].assign(timeframe=size))
    if not features:
        raise ValueError("No study samples passed the source checks")
    decisions = pd.concat(features, ignore_index=True)
    assignments = split_dates(decisions.date, cfg["split_fractions"], cfg["embargo_days"])
    mapping = mapping.merge(pd.DataFrame(audits), on=["date", "contract"], how="left", validate="1:1")
    mapping["split"] = mapping.date.map(assignments).fillna("excluded")
    mapping["sample_status"] = np.select(
        [mapping.split.ne("excluded"), mapping.contract.isna(), mapping.rows.isna(), mapping.issues.ne("")],
        ["admitted", "no_dominant_reference", "missing_contract_file", mapping.issues.fillna("")],
        default="unverified_minutes")
    previous = mapping.contract.shift()
    rolls = mapping.index[mapping.contract.notna() & previous.notna() & mapping.contract.ne(previous)]
    neighbor = set(np.ravel([rolls - 1, rolls, rolls + 1]))
    decisions["roll"] = np.where(decisions.date.isin(mapping.loc[mapping.index.isin(neighbor), "date"]),
                                 "within_one_day", "other")
    decisions["split"] = decisions.date.map(assignments)
    decisions["year"] = decisions.date.dt.year
    decisions, thresholds = find_regimes(decisions)
    tradable = pd.concat(minutes, ignore_index=True)
    tradable = tradable.loc[~tradable.date.map(assignments).eq("embargo")]
    labels = build_forward_labels(tradable, cfg["horizons"], cfg["entry_delay_minutes"])
    keys = ["contract", "date", "bar_end"]
    labels = labels.merge(decisions[keys].drop_duplicates(), on=keys, validate="m:1")
    labels["split"] = labels.date.map(assignments)
    return decisions, labels, mapping, thresholds


def write_report(path, summary, buckets, mapping, cfg):
    test = summary[summary.split.eq("test")]
    significant = test[test.q_value.le(cfg["fdr_alpha"])].sort_values(["q_value", "timeframe", "horizon"])
    examined = int(test.p_value.notna().sum())
    sample_size = mapping.groupby("split").size()
    selected = significant.merge(summary[summary.split.eq("train")][["indicator", "timeframe", "horizon", "rank_ic"]],
                                 on=["indicator", "timeframe", "horizon"], suffixes=("", "_train"))
    selected = selected.merge(summary[summary.split.eq("validation")][["indicator", "timeframe", "horizon", "rank_ic"]],
                              on=["indicator", "timeframe", "horizon"]).rename(columns={"rank_ic_y": "rank_ic_validation",
                                                                                      "rank_ic_x": "rank_ic"})
    selected["same_sign"] = (np.sign(selected.rank_ic).eq(np.sign(selected.rank_ic_train))
                             & np.sign(selected.rank_ic).eq(np.sign(selected.rank_ic_validation)))
    text = [
        "# IM 单指标样本外研究",
        "",
        f"研究窗口为 {cfg['start']} 至 {cfg['end']}。通过准入的交易日共 {mapping.split.ne('excluded').sum()} 天，"
        f"其中训练 {sample_size.get('train', 0)} 天，验证 {sample_size.get('validation', 0)} 天，"
        f"最终测试 {sample_size.get('test', 0)} 天，隔离 {sample_size.get('embargo', 0)} 天。",
        "",
        f"最终测试预先定义 {len(test)} 组指标、周期和预测期限组合。其中 {examined} 组达到统计样本要求，"
        f"{len(significant)} 组通过 BH FDR {cfg['fdr_alpha']:.0%} 门槛，"
        f"其中 {selected.same_sign.sum()} 组在训练、验证和最终测试中的 Rank IC 同号。",
        "",
        "## 最终测试结果",
        "",
        "以下按校正后显著性排序，供描述性查看。所有检验结果均可在完整结果表中查询。",
        "",
        "| 指标 | 周期 | 预测期限 | IC 天数 | Rank IC | 95% 区间 | FDR q 值 |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for r in test.sort_values("q_value").head(12).itertuples():
        text.append(f"| {r.indicator} | {r.timeframe}m | {r.horizon}m | {r.ic_days} | {r.rank_ic:.4f} | "
                    f"[{r.ci_low:.4f}, {r.ci_high:.4f}] | {r.q_value:.4g} |")
    text.extend([
        "", "## 执行成本情景", "",
        "下表仅覆盖通过最终测试 FDR 且三段 Rank IC 同号的组合。方向按训练 IC 符号确定。"
        "多头取训练分位切点对应的高预期收益尾部，空头取另一尾部。每条信号独立计算，允许持有期重叠。"
        "结果采用往返成本假设，缺少逐笔账户成本和逐笔成交约束。",
        "", "| 指标 | 周期 | 期限 | 方向 | 执行情景样本 | 毛收益（bps） | " +
        " | ".join(f"净收益，成本 {cost} bps" for cost in cfg["cost_bps"]) + " |",
        "| --- | ---: | ---: | --- | ---: | ---: |" + " ---: |" * len(cfg["cost_bps"]),
    ])
    if buckets.empty:
        path.write_text("\n".join(text) + "\n", encoding="utf-8")
        return
    for r in selected[selected.same_sign].itertuples():
        for side in ("long", "short"):
            high = bool(r.rank_ic_train > 0) == (side == "long")
            group = buckets[buckets.indicator.eq(r.indicator) & buckets.timeframe.eq(r.timeframe)
                            & buckets.horizon.eq(r.horizon) & buckets.split.eq("test")
                            & buckets.side.eq(side) & buckets["quantile"].eq(cfg["quantiles"] if high else 1)]
            if not group.empty:
                v = group.iloc[0]
                net = " | ".join(f"{v[f'net_{cost}bps'] * 10000:.2f}" for cost in cfg["cost_bps"])
                text.append(f"| {r.indicator} | {r.timeframe}m | {r.horizon}m | {side} | {v.n_execution} | "
                            f"{v.execution_mean * 10000:.2f} | {net} |")
    text.extend([
        "", "## 统计口径与数据限制", "",
        "- 每天先计算一次横跨日内决策时点的 Spearman IC，再对日级 IC 等权汇总。"
        "显著性采用日级 Newey–West HAC 正态近似，置信区间采用日级循环分块 Bootstrap。",
        "- 两处分割各留一整个准入交易日。标签仅使用同一天、同一交易时段和同一真实合约的后续行情。"
        "分位切点与状态阈值只用训练样本确定。",
        "- 期现指标依赖本地现货分钟线，其样本覆盖以结果表为准。实盘成交和收益结论还需成本与撮合验证。",
        "- 样本准入基于完整分钟网格、字段检查与同合约独立日线核对。分钟来源逐条核证与本地合约覆盖仍有限。",
        "", "[完整检验结果](hypotheses.csv) · [分位及成本](quantiles.csv) · [最终测试分层](strata.csv) · "
        "[逐日样本准入](sample_days.csv) · [运行清单](manifest.json)",
    ])
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def run(root, feature_config, study_config, out):
    if out.exists():
        raise FileExistsError(out)
    source = {}
    feature_cfg, cfg = (json.loads(p.read_bytes()) for p in (feature_config, study_config))
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=out.name + ".", dir=out.parent))
    try:
        features, labels, mapping, thresholds = prepare_samples(root, feature_cfg, cfg, source)
        print(f"Admitted days: {mapping.split.ne('excluded').sum()}; diagnostic labels: {len(labels)}", flush=True)
        tables = study(features, labels, cfg)
        for name, table in zip(("hypotheses", "quantiles", "thresholds", "strata", "daily_ic"), tables):
            table.to_csv(temp / f"{name}.csv", index=False)
        mapping.to_csv(temp / "sample_days.csv", index=False)
        with closing(sqlite3.connect(temp / "study.sqlite")) as db, db:
            features.to_sql("features", db, index=False)
            labels.to_sql("labels", db, index=False)
            db.execute("CREATE UNIQUE INDEX idx_features ON features(contract, bar_end, timeframe)")
            db.execute("CREATE UNIQUE INDEX idx_labels ON labels(contract, bar_end, horizon)")
        manifest = {"study": cfg, "features": feature_cfg, "regime_thresholds": thresholds,
                    "source_sha256": source, "pandas": pd.__version__, "numpy": np.__version__,
                    "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in Path(__file__).parent.glob("*.py")}}
        (temp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(temp / "REPORT.md", tables[0], tables[1], mapping, cfg)
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--feature-config", type=Path, default=Path("configs/indicator_research.json"))
    parser.add_argument("--study-config", type=Path, default=Path("configs/indicator_study.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_root, args.feature_config, args.study_config, args.out)


if __name__ == "__main__":
    main()
