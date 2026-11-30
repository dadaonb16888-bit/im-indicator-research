"""Training-frozen groups and daily inference for overlapping intraday labels."""

from math import erfc, sqrt

import numpy as np
import pandas as pd


SPLITS = ("train", "validation", "test")


def split_dates(dates, fractions, embargo):
    days = pd.Index(dates).unique().sort_values()
    train = int(len(days) * fractions[0])
    valid = int(len(days) * sum(fractions))
    if not 0 <= embargo < min(train, valid - train, len(days) - valid):
        raise ValueError("Too few days for the configured split and embargo")
    parts = [(0, train), (train + embargo, valid), (valid + embargo, len(days))]
    result = dict.fromkeys(days, "embargo")
    for split, (begin, end) in zip(SPLITS, parts):
        result.update(dict.fromkeys(days[begin:end], split))
    return result


def daily_ic(data, min_pairs, rank=True):
    pair = data[["date", "feature", "diagnostic_return"]]
    groups = pair.groupby("date", sort=True)
    columns = ["feature", "diagnostic_return"]
    values = groups[columns].rank() if rank else pair[columns]
    by = values.groupby(pair.date, sort=True)
    centered = values - by.transform("mean")
    x, y = centered.feature, centered.diagnostic_return
    sums = pd.DataFrame({"xy": x * y, "x2": x * x, "y2": y * y}).groupby(pair.date).sum()
    denominator = np.sqrt(sums.x2 * sums.y2)
    return (sums.xy / denominator.where(denominator.gt(0))).where(groups.size().ge(min_pairs)).dropna()


def infer_mean(series, cfg):
    value = series.to_numpy()
    n = len(value)
    keys = ["t_stat_hac", "p_value", "ci_low", "ci_high"]
    if n < cfg["min_ic_days"]:
        return dict.fromkeys(keys, np.nan)
    centered = value - value.mean()
    lag_count = min(cfg["hac_lags"], n - 1)
    variance = np.dot(centered, centered) / n
    for lag in range(1, lag_count + 1):
        variance += 2 * (1 - lag / (lag_count + 1)) * np.dot(centered[lag:], centered[:-lag]) / n
    t = value.mean() / sqrt(variance / n) if variance > 0 else np.nan
    block = min(n, cfg["bootstrap_block_days"])
    rng = np.random.default_rng(cfg["seed"])
    starts = rng.integers(0, n, (cfg["bootstrap_draws"], (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[:, :n] % n
    low, high = np.quantile(value[indices].mean(axis=1), [0.025, 0.975])
    return dict(zip(keys, [t, erfc(abs(t) / sqrt(2)), low, high]))


def adjust_fdr(scores):
    """Benjamini-Hochberg with untestable predeclared hypotheses counted as p=1."""
    p = np.asarray(scores, dtype=float)
    order = np.argsort(np.where(np.isfinite(p), p, 1))
    sized = np.where(np.isfinite(p[order]), p[order], 1) * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.minimum.accumulate(sized[::-1])[::-1])
    return np.where(np.isfinite(p), adjusted, np.nan)


def group_metrics(frame, side, cfg):
    sign = 1 if side == "long" else -1
    gross = sign * frame.execution_return.dropna()
    raw = frame.diagnostic_return
    row = {"side": side, "n_samples": len(frame), "n_execution": len(gross), "n_days": frame.date.nunique(),
           "mean_return": raw.mean(), "median_return": raw.median(), "std_return": raw.std(),
           "up_probability": raw.gt(0).mean(), "down_probability": raw.lt(0).mean(),
           "win_rate": gross.gt(0).mean(), "execution_mean": gross.mean(),
           "mean_mfe": frame[f"{side}_mfe"].mean(), "mean_mae": frame[f"{side}_mae"].mean()}
    row.update({f"net_{cost}bps": gross.mean() - cost / 10000 for cost in cfg["cost_bps"]})
    return row


def find_regimes(features):
    feature = features.copy()
    thresholds = {}
    for size, frame in feature.groupby("timeframe"):
        train = frame[frame.split.eq("train")]
        adx = train.adx.quantile(0.50)
        low, high = train.natr.quantile([1 / 3, 2 / 3])
        thresholds[int(size)] = {"adx_median": adx, "natr_low": low, "natr_high": high}
        trend = np.select([frame.adx.isna() | frame.ema_ratio.isna() | pd.isna(adx),
                           frame.adx.ge(adx) & frame.ema_ratio.gt(0),
                           frame.adx.ge(adx) & frame.ema_ratio.lt(0)], ["unknown", "up", "down"], default="range")
        vol = np.select([frame.natr.isna() | pd.isna(low), frame.natr.le(low), frame.natr.ge(high)],
                        ["unknown", "low", "high"], default="middle")
        feature.loc[frame.index, "trend"] = trend
        feature.loc[frame.index, "volatility"] = vol
    return feature, thresholds


def study(features, labels, cfg):
    summaries, bins, cuts, strata, ic_series = [], [], [], [], []
    keys = ["contract", "date", "bar_end", "split"]
    for size, series in features.groupby("timeframe"):
        for horizon, targets in labels.groupby("horizon"):
            merged = series.merge(targets, on=keys, validate="1:1")
            for indicator in cfg["indicators"]:
                key = {"indicator": indicator, "timeframe": size, "horizon": horizon}
                data = merged.rename(columns={indicator: "feature"})
                train = data.loc[data.split.eq("train") & np.isfinite(data.feature), "feature"]
                probabilities = np.arange(1, cfg["quantiles"]) / cfg["quantiles"]
                boundaries = np.unique(train.quantile(probabilities).dropna())
                cuts.append({**key, "quantile_boundaries": ",".join(str(float(v)) for v in boundaries)})
                for split in SPLITS:
                    eligible = data[data.split.eq(split)]
                    sample = eligible.loc[np.isfinite(eligible.feature)].copy()
                    ic = daily_ic(sample, cfg["min_ic_pairs"])
                    if split == "train":
                        top, bottom = (cfg["quantiles"], 1) if ic.mean() >= 0 else (1, cfg["quantiles"])
                    linear = daily_ic(sample, cfg["min_ic_pairs"], rank=False)
                    ic_std = ic.std()
                    dims = {**key, "split": split}
                    summaries.append({**dims, "eligible_labels": len(eligible), "n_samples": len(sample),
                                      "missing_rate": 1 - len(sample) / len(eligible) if len(eligible) else np.nan,
                                      "feature_min": sample.feature.min(), "feature_max": sample.feature.max(),
                                      "feature_mean": sample.feature.mean(), "feature_std": sample.feature.std(),
                                      "n_days": sample.date.nunique(), "ic_days": len(ic), "rank_ic": ic.mean(),
                                      "pearson_ic": linear.mean(), "ic_std": ic_std,
                                      "icir": ic.mean() / ic_std if pd.notna(ic_std) and ic_std > 0 else np.nan,
                                      **infer_mean(ic, cfg)})
                    ic_series.extend({**dims, "date": d, "rank_ic": v} for d, v in ic.items())
                    if len(boundaries) != cfg["quantiles"] - 1 or train.nunique() < cfg["quantiles"]:
                        continue
                    sample["quantile"] = np.searchsorted(boundaries, sample.feature, side="left") + 1
                    for bucket, group in sample.groupby("quantile"):
                        bins.extend({**dims, "quantile": bucket, **group_metrics(group, side, cfg)}
                                    for side in ("long", "short"))
                    if split != "test":
                        continue
                    for layer in ("session", "year", "contract", "roll", "trend", "volatility"):
                        for value, group in sample.groupby(layer):
                            local = daily_ic(group, cfg["min_ic_pairs"])
                            inference = infer_mean(local, cfg)
                            for side, bucket in (("long", top), ("short", bottom)):
                                tail = group[group["quantile"].eq(bucket)]
                                strata.append({**dims, "layer": layer, "level": value, "ic_days": len(local),
                                               "rank_ic": local.mean(), "ci_low": inference["ci_low"],
                                               "ci_high": inference["ci_high"], **group_metrics(tail, side, cfg)})
    summary = pd.DataFrame(summaries)
    summary["q_value"] = summary.groupby("split").p_value.transform(adjust_fdr)
    return summary, pd.DataFrame(bins), pd.DataFrame(cuts), pd.DataFrame(strata), pd.DataFrame(ic_series)
