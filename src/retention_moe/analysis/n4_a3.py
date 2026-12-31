"""Read-only anchor matching and device-balanced N4-A3 comparisons."""
import json

import numpy as np
import pandas as pd

from retention_moe.analysis.n4_a1 import correction_metrics, device_average, write_summary
from retention_moe.analysis.n4_a2b import check_calibration_devices
from retention_moe.models.retnet.model import N4A3

PAIRS = (("A3-CFP", "A2C"), ("A3", "A2C"), ("A3", "A3-CFP"), ("A3", "A3-NoProj"))
METRICS = ["mae_h", "crps_h", "rmse_h", "late_mae_h", "bias_h", "abs_bias_h",
           "picp80_raw", "mpiw80_raw_h", "interval_score80_raw_h",
           "picp80_calibrated", "mpiw80_calibrated_h", "interval_score80_calibrated_h",
           "a_group_std", "c_group_std", "a_device_std", "c_device_std"]
LOWER_IS_BETTER = ["mae_h", "crps_h", "rmse_h", "late_mae_h", "abs_bias_h",
                   "interval_score80_raw_h", "interval_score80_calibrated_h"]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _paired_split(folders, seed, lr_scheduler):
    baseline = _read(folders["A2C"] / "config.json")
    info = _read(folders["A2C"] / "A0" / "split_info.json")
    split = info["device_split"]
    auxiliary = None
    for name, folder in folders.items():
        config = _read(folder / "config.json")
        if config["smoke"] or config["seed"] != seed or config["variant"] != name:
            raise ValueError(f"{folder}: expected a formal {name} run for seed {seed}.")
        settings = config["n4"].copy()
        if name != "A2C":
            if N4A3.variants[settings.pop("aux_variant")] != name:
                raise ValueError(f"{folder}: mismatched ablation.")
            # Older fixed-rate runs have no N4 scheduler fields. The archived seed
            # configuration describes the frozen model, not the A3 optimizer.
            if settings.pop("lr_scheduler", "none") != lr_scheduler:
                raise ValueError(f"{folder}: expected lr_scheduler={lr_scheduler}.")
            extra = {k: settings.pop(k) for k in ("hi_window_h", "hi_tau_h", "aux_rho")}
            for key in ("min_lr", "lr_patience", "lr_decay_factor"):
                value = settings.pop(key, None)
                if lr_scheduler == "plateau" or (lr_scheduler == "cosine" and key == "min_lr"):
                    extra[key] = value
            if auxiliary is not None and extra != auxiliary:
                raise ValueError(f"{folder}: auxiliary or scheduler settings differ.")
            auxiliary = extra
        if (settings != baseline["n4"] or settings["rate_only"]
                or any(config[k] != baseline[k] for k in ("seed_config", "fractions"))):
            raise ValueError(f"{folder}: training settings differ from A2C.")
        current = _read(folder / "A0" / "split_info.json")
        if any(current[k] != info[k] for k in ("device_split", "feature_export_id", "window_strides")):
            raise ValueError(f"{folder}: split, feature export or stride differs from A2C.")
        calibration = _read(folder / "interval_calibration.json")
        check_calibration_devices(split, calibration["calibration_devices"])
    return split, (baseline["n4"], auxiliary)


def _match_anchors(folders, split):
    for role in ("train", "calibration", "val", "test"):
        keys = ["rul", "known", "anchors" if role == "train" else "anchor_index"]
        if role == "train":
            keys += ["training_ids"]
        if role in ("val", "test"):
            keys += ["anchor_time_h", "forecast_mu"]
        for device in split[role]:
            reference = None
            for name, folder in folders.items():
                path = (folder / "cache" / "train" / f"{device}.npz" if role == "train"
                        else folder / role / f"{device}_{name}.npz")
                with np.load(path) as pred:
                    if reference is None:
                        reference = {k: pred[k] for k in keys}
                    else:
                        for k, expected in reference.items():
                            message = f"{path}: unmatched {k}"
                            if k == "forecast_mu":
                                np.testing.assert_allclose(pred[k], expected, atol=1e-4, rtol=1e-4, err_msg=message)
                            else:
                                np.testing.assert_array_equal(pred[k], expected, err_msg=message)


def _devices(folder, role, variant, seed, names):
    rows = pd.read_csv(folder / role / "devices.csv")
    rows = rows[rows.variant == variant].set_index("device", verify_integrity=True)
    if set(rows.index) != set(names) or not (rows.seed == seed).all():
        raise ValueError(f"{folder}: incomplete {role} device results.")
    for name in names:
        with np.load(folder / role / f"{name}_{variant}.npz") as pred:
            if rows.loc[name, "anchors"] != len(pred["anchor_index"]):
                raise ValueError(f"{folder}: inconsistent anchor count for {name}.")
            for k, value in correction_metrics(pred).items():
                rows.loc[name, k] = value
    return rows.reset_index()


def _training_summary(folder, seed, variant):
    history = _read(folder / "training.json")["history"]
    train = pd.DataFrame([epoch["train"] for epoch in history])
    batches = train.aux_batches.sum()
    return dict(seed=seed, variant=variant, epochs=len(train), ranking_pairs=train.ranking_pairs.sum(),
                boundary_constraints=train.boundary_constraints.sum(), aux_batches=batches,
                conflict_rate=train.conflicts.sum() / max(1, batches),
                aux_grad_ratio=train.aux_grad_ratio.dot(train.aux_batches) / max(1, batches))


def pareto(delta):
    return (delta.mae_h <= 0) & (delta.crps_h <= 0) & ((delta.mae_h < 0) | (delta.crps_h < 0))


def paired_results(averages):
    deltas, summaries = [], []
    for variant, reference in PAIRS:
        diff = (averages.xs(variant, level="variant")[METRICS]
                - averages.xs(reference, level="variant")[METRICS])
        if not np.isfinite(diff[["mae_h", "crps_h"]]).all().all():
            raise ValueError("Paired MAE and CRPS must be finite for every split.")
        improved = pareto(diff)
        deltas.append(diff.assign(variant=variant, reference=reference, pareto=improved).reset_index())
        mean = diff.mean()
        summaries.append(dict(variant=variant, reference=reference, splits=len(diff),
                              pareto_splits=improved.sum(), pareto_on_means=pareto(mean),
                              **mean.add_suffix("_mean"), **diff.std(ddof=1).add_suffix("_std"),
                              **(diff[LOWER_IS_BETTER] < 0).sum().add_suffix("_improved")))
    return pd.concat(deltas, ignore_index=True), pd.DataFrame(summaries)


def _write_report(output, models, pairs, lr_scheduler):
    def score(row, metric):
        return f"{row[metric + '_mean']:.2f} ± {row[metric + '_std']:.2f}"

    lines = [f"# N4-A3 · {output.name}", "",
             f"三个 A3 变体的学习率策略为 `{lr_scheduler}`，A2C 使用固定学习率。", "",
             "各器件与各划分分别等权。下表按划分报告均值 ± 样本标准差，单位为小时。", "",
             "| 模型 | RUL MAE | CRPS | RMSE | Late MAE | Bias | 器件绝对偏差 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in models.iterrows():
        lines.append(f"| {name} | " + " | ".join(score(row, m) for m in METRICS[:6]) + " |")
    lines.extend(["", "配对差值取前者减后者。两项均不升且至少一项下降时，记为 Pareto 改善。", "",
                  "| 模型对 | ΔMAE | MAE 下降组数 | ΔCRPS | CRPS 下降组数 | Pareto 改善组数 | 均值 Pareto 改善 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for _, row in pairs.iterrows():
        n = row.splits
        lines.append(f"| {row.variant} − {row.reference} | {score(row, 'mae_h')} | {row.mae_h_improved}/{n} "
                     f"| {score(row, 'crps_h')} | {row.crps_h_improved}/{n} | {row.pareto_splits}/{n} "
                     f"| {'是' if row.pareto_on_means else '否'} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_seeds(root, seeds, a2c_root, *, lr_scheduler="none"):
    tables = {"val": [], "test": []}
    diagnostics = []
    settings = None
    for seed in seeds:
        subdir = f"seed_{seed}"
        folders = {"A2C": a2c_root / subdir}
        folders.update({v: root / f"N4-{v}" / subdir for v in N4A3.variants.values()})
        split, current = _paired_split(folders, seed, lr_scheduler)
        if settings is not None and settings != current:
            raise ValueError("Lifetime, auxiliary or scheduler settings differ across seeds.")
        settings = current
        _match_anchors(folders, split)
        for variant, folder in folders.items():
            if variant != "A2C":
                diagnostics.append(_training_summary(folder, seed, variant))
            for role, rows in tables.items():
                rows.append(_devices(folder, role, variant, seed, split[role]))

    for role, rows in tables.items():
        devices = pd.concat(rows, ignore_index=True)
        averages = device_average(devices)
        deltas, summary = paired_results(averages)
        output = root / "N4-A3" / role
        output.mkdir(exist_ok=True)
        devices.to_csv(output / "devices.csv", index=False)
        per_seed = averages.reset_index().merge(pd.DataFrame(diagnostics), on=["seed", "variant"], how="left")
        print(role)
        models = write_summary([per_seed], output, display=("mae_h", "crps_h", "late_mae_h", "abs_bias_h"))
        deltas.to_csv(output / "paired_deltas.csv", index=False)
        summary.to_csv(output / "paired_summary.csv", index=False)
        _write_report(output, models, summary, lr_scheduler)
        print(summary[["variant", "reference", "mae_h_mean", "mae_h_improved", "crps_h_mean",
                       "crps_h_improved", "pareto_splits", "pareto_on_means"]].to_string(index=False))
