"""Render N4 diagnostics from completed evaluations."""
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter
from torch.utils.data import DataLoader

from retention_moe.analysis.trajectory_horizons import write_horizon_scores
from retention_moe.models.retnet.task_grouped import history_statistics
from retention_moe.visualization.cfp_hi import (
    BLUE, DOUBLE_COLUMN, GRAY, GREEN, ORANGE, _save, _title, publication_style,
)
from retention_moe.visualization.forecast_figures import plot_anchor_fan_charts, plot_device_forecast_overview
from retention_moe.visualization.lifetime import plot_rul_scatter_plus
from retention_moe.visualization.reliability import plot_reliability_curves_plus
from retention_moe.visualization.rul_intervals import plot_rul_intervals

COLORS = (GRAY, ORANGE, BLUE)
DPI = 300


def _read_predictions(directory, dataset, variant, trained):
    fields = ["anchor_index", "anchor_time_h", "rul", "known", "rul_mu", "rul_interval_raw",
              "failure_cdf", "pit"]
    if trained != "A1":
        fields.append("rul_interval_calibrated")
    if variant == trained:
        fields.extend(["forecast_mu", "forecast_logvar"])
    arrays = defaultdict(list)
    for device in dataset.devices:
        with np.load(directory / f"{device.sample_id}_{variant}.npz") as saved:
            for key in fields:
                arrays[key].append(saved[key])
            arrays["sample_id"].append(np.repeat(device.sample_id, len(saved["anchor_index"])))
    pred = {key: np.concatenate(values) for key, values in arrays.items()}
    pred["rul_valid"] = pred.pop("known").astype(bool).ravel()
    return pred


def _attach_targets(pred, dataset, window):
    """Match saved forecasts to original windows. Never pass future targets to the model."""
    indices = {(dataset.devices[i].sample_id, start + dataset.seq_len - 1): row
               for row, (i, start) in enumerate(dataset.index)}
    rows = [indices[key] for key in zip(pred["sample_id"], pred["anchor_index"].ravel())]
    arrays = defaultdict(list)
    for batch in DataLoader(dataset, batch_size=16, sampler=rows):
        last, mean, _ = history_statistics(batch["x_enc"], window, batch["original_history"])
        arrays["history_last"].append(last.numpy())
        arrays["history_mean"].append(mean.numpy())
        for key in ("future_events", "future_indices", "raw_future", "y_future", "future_observed",
                    "norm_offset", "norm_scale", "norm_scale_abs", "anchor_time_h"):
            arrays[key].append(batch[key].numpy())
    np.testing.assert_allclose(np.concatenate(arrays.pop("anchor_time_h")).ravel(), pred["anchor_time_h"].ravel())
    pred.update({key: np.concatenate(values) for key, values in arrays.items()})


def _pit_distribution(pred):
    """Every device with an observed failure contributes the same total mass."""
    valid = pred["rul_valid"]
    ids = pred["sample_id"][valid]
    values = pred["pit"].ravel()[valid]
    _, index, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1. / (len(counts) * counts[index])
    return values, weights


def _plot_calibration(predictions, directory):
    if not predictions["A0"]["rul_valid"].any():
        return
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COLUMN, 4.2), layout="constrained",
                             sharex=True, sharey="row")
    _title(fig, "RUL distribution calibration · equal weight per device")
    edges = np.linspace(0., 1., 11)
    for i, (variant, color) in enumerate(zip(predictions, COLORS)):
        pit, weights = _pit_distribution(predictions[variant])
        hist, curve = axes[:, i]
        hist.hist(pit, bins=edges, weights=weights, color=color, rwidth=0.88)
        hist.axhline(0.1, color="black", ls="--", lw=0.9)
        hist.set_title(variant, fontweight="bold")
        order = np.argsort(pit)
        curve.plot([0., 1.], [0., 1.], color="black", ls="--", lw=0.9)
        curve.step(np.r_[0., pit[order], 1.], np.r_[0., weights[order].cumsum(), 1.],
                   where="post", color=color, lw=1.5)
        curve.set(xlabel="Nominal probability", ylim=(-0.02, 1.02), xlim=(0., 1.))
        for ax in (hist, curve):
            ax.set_axisbelow(True)
            ax.grid(axis="y")
            ax.set_xticks(np.linspace(0., 1., 5))
            ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
        hist.yaxis.set_major_locator(MaxNLocator(4))
        curve.set_yticks(np.linspace(0., 1., 5))
    axes[0, 0].set_ylabel("PIT bin frequency")
    axes[1, 0].set_ylabel("Empirical probability")
    _save(fig, directory, "pit_calibration", DPI, False)


def _plot_training(directory, trained):
    log = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    epochs = [item["epoch"] for item in log["history"]]
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(DOUBLE_COLUMN, 4.1), layout="constrained")
    _title(fig, f"N4-{trained} training · selected epoch {log['best_epoch']}")
    metrics = [("loss", "Objective"), ("nll", "NLL"), ("crps_h", "CRPS (h)"), ("gate", "Mean gate")]
    for ax, (key, label) in zip(axes.flat, metrics):
        for role, color, style in (("train", BLUE, "-"), ("val", GREEN, "--")):
            values = [item[role][key] for item in log["history"]]
            ax.plot(epochs, values, color=color, ls=style, label=role.title(),
                    marker="o" if len(epochs) == 1 else None, markersize=4)
        ax.axvline(log["best_epoch"], color=GRAY, ls=":", lw=0.9)
        ax.set_ylabel(label)
        if len(epochs) <= 5:
            ax.set_xticks(epochs)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.grid(axis="y")
    axes[0, 0].legend()
    fig.supxlabel("Epoch", fontsize=9)
    _save(fig, directory, "training_curves", DPI, False)


def _plot_split(directory, dataset, cfg, trained):
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    predictions = {v: _read_predictions(directory, dataset, v, trained) for v in ("A0", "A1-S", trained)}
    shared = predictions[trained]
    _attach_targets(shared, dataset, cfg.history_window)
    write_horizon_scores(directory / "trajectory_horizons.csv", shared, dataset.target_channels)
    plot_device_forecast_overview(shared, dataset, output, dpi=DPI)
    plot_anchor_fan_charts(shared, dataset, output, anchors_per_device=3, dpi=DPI)
    for variant, pred in predictions.items():
        for key in ("sample_id", "anchor_index", "rul_valid"):
            np.testing.assert_array_equal(pred[key], shared[key])
        target = output / variant
        target.mkdir(exist_ok=True)
        plot_rul_scatter_plus(pred, target, max_points_per_device=len(pred["rul"]), dpi=DPI)
        intervals = {"raw": {}}
        if "rul_interval_calibrated" in pred:
            intervals["calibrated"] = {}
        plot_rul_intervals(pred, target, intervals, dpi=DPI, variant=variant if trained != "A1" else None)
        # Common bin endpoints for all variants, including A0. No Weibull assumption for A1.
        plot_reliability_curves_plus(pred, target, cfg.hazard_bin_width_h, dpi=DPI)
    _plot_calibration(predictions, output)


def plot_run(directory, cfg, val, test, trained="A1"):
    with publication_style():
        _plot_training(directory, trained)
        for role, dataset in (("val", val), ("test", test)):
            print(f"Rendering {role} figures and trajectory scores", flush=True)
            _plot_split(directory / role, dataset, cfg, trained)
