"""Uncalibrated, device-balanced N4-A1 comparison tables."""
import json

import numpy as np
import pandas as pd
import torch

from retention_moe.analysis.lifetime_revision import observed_weibull_crps
from retention_moe.models.shared.weibull import survival_nll


def score_a0(outputs, batch):
    shape, scale = outputs["weibull_shape"][:, 0], outputs["weibull_scale_h"][:, 0]
    y = batch["rul"]
    nll = survival_nll(outputs, y, batch["known"], per_window=True, exact=True)
    crps = observed_weibull_crps(*(v.cpu().numpy() for v in (y, outputs["rul_mu"][:, 0], shape, scale)))
    return {"nll": nll, "crps_h": torch.from_numpy(crps), "pit": -torch.expm1(-(y / scale)**shape)}


def device_metrics(name, variant, pred, cfg, params, trainable, latency):
    y = pred["rul"].ravel()
    t = pred["anchor_time_h"].ravel()
    known = pred["known"].ravel()
    late = known & (t >= 0.8 * (t + y))
    error = abs(pred["rul_mu"].ravel() - y)
    lo, hi = pred["rul_interval_raw"].T
    pit = pred["pit"].ravel()[known]
    edges = np.arange(1, cfg.hazard_bins + 1) * cfg.hazard_bin_width_h
    usable = known[:, None] | (edges <= y[:, None])
    event = known[:, None] & (edges >= y[:, None])
    brier = (pred["failure_cdf"] - event)**2

    def mean(values):
        return values.mean() if values.size else np.nan

    row = dict(seed=cfg.seed, device=name, variant=variant, anchors=len(y),
               late_anchors=int(late.sum()), mae_h=mean(error[known]), late_mae_h=mean(error[late]),
               nll=mean(pred["nll"]), crps_h=mean(pred["crps_h"][known]), ibs=mean(brier[usable]),
               coverage80=mean(((lo <= y) & (y <= hi))[known]), width80_h=mean((hi - lo)[known]),
               pit_mean=mean(pit), pit_std=pit.std() if pit.size else np.nan,
               parameters=params, trainable=trainable, inference_ms_per_anchor=latency)
    counts = np.histogram(pit, bins=10, range=(0., 1.))[0]
    row.update({f"pit_bin_{i}": n / len(pit) if pit.size else np.nan for i, n in enumerate(counts)})
    return row


def correction_metrics(pred):
    result = {}
    for key in ("a", "c"):
        values = pred[key].astype(float)
        result[f"{key}_mean"] = values.mean()
        result[f"{key}_device_std"] = values.std()
    return result


def device_average(devices):
    groups = devices.drop(columns=["device", "anchors", "late_anchors"]).groupby(["seed", "variant"], sort=False)
    averages = groups.mean()
    for key in ("a", "c"):
        if f"{key}_device_std" in devices:
            # Total variance with equal mass per device, regardless of window count.
            within = groups[f"{key}_device_std"].agg(lambda s: (s ** 2).mean())
            between = groups[f"{key}_mean"].var(ddof=0)
            averages[f"{key}_group_std"] = np.sqrt(within + between)
    return averages


def comparison(rows, directory):
    devices = pd.DataFrame(rows)
    devices.to_csv(directory / "devices.csv", index=False)
    device_average(devices).to_csv(directory / "comparison.csv")


def summarize_seeds(root, seeds):
    tables, configs = [], []
    for seed in seeds:
        folder = root / f"seed_{seed}"
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config["smoke"] or config["seed"] != seed:
            raise ValueError(f"Expected a formal run for seed {seed}.")
        configs.append(config["n4"])
        table = pd.read_csv(folder / "test" / "comparison.csv")
        if sorted(table["variant"]) != ["A0", "A1", "A1-S"] or not (table["seed"] == seed).all():
            raise ValueError(f"Incomplete or mismatched comparison for seed {seed}.")
        tables.append(table)
    if any(config != configs[0] for config in configs):
        raise ValueError("N4-A1 settings differ across splits. Rerun the affected seeds.")
    write_summary(tables, root)


def write_summary(tables, root, *, display=("mae_h", "crps_h")):
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(root / "per_seed.csv", index=False)
    grouped = combined.drop(columns="seed").groupby("variant", sort=False)
    summary = pd.concat([grouped.mean().add_suffix("_mean"), grouped.std(ddof=1).add_suffix("_std")], axis=1)
    summary.to_csv(root / "summary.csv")
    print(summary[[f"{key}_{stat}" for key in display for stat in ("mean", "std")]].to_string())
    return summary
