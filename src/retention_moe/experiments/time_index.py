"""Fit an offline trajectory time-index fusion on a frozen task-grouped checkpoint."""

import argparse
import csv
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from retention_moe.analysis.interval_calibration import (
    evaluate_intervals,
    fit_intervals,
    save_experiment_intervals,
)
from retention_moe.analysis.retnet_performance import measure_forward, synchronize
from retention_moe.analysis.trajectory_horizons import write_horizon_scores
from retention_moe.configuration import config_directory, defaults_for, read_config
from retention_moe.experiments.continual import fit_time_basis, point_metrics
from retention_moe.experiments.exp_retnet import ExpRetNet
from retention_moe.models.retnet.adaptation import observed_history
from retention_moe.paths import artifact_directory
from retention_moe.training.loss_diagnostics import channel_names
from retention_moe.training.optimization import (
    load_forecast_weights,
    move_batch_to_device,
    save_json,
)
from retention_moe.visualization.continual import plot_paired_errors
from retention_moe.visualization.forecast_figures import plot_device_forecast_overview


def paired_predictions(experiment, loader, fusion):
    adapted = experiment.collect_predictions(loader, trajectory_fusion=fusion)
    frozen_mean = adapted.pop("frozen_forecast_mu")
    frozen = dict(adapted, forecast_mu=frozen_mean)
    return {"frozen": frozen, "time_index": adapted}


def paired_forward_performance(experiment, fusion):
    loader = experiment.test_loader
    device = experiment.device
    window = {name: values[:1] for name, values in next(iter(loader)).items()}
    batch = experiment._apply_input_feature_mask(move_batch_to_device(window, device))

    def frozen():
        return experiment._forward_batch(batch, {})["forecast_mu"]

    def adapted():
        mean = frozen()
        history, observed = observed_history(batch["x_enc"], loader.dataset, batch.get("original_history"))
        return fusion(mean, history, observed)

    return {
        "scope": "Same single test window, forward only, with fresh lifetime state.",
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "sample_id": window["sample_id"][0],
        "anchor_index": window["anchor_index"].item(),
        "time_index_parameters": sum(param.numel() for param in fusion.parameters()),
        "frozen": measure_forward(frozen, device, warmup=1, repeats=5),
        "time_index": measure_forward(adapted, device, warmup=1, repeats=5),
    }


def run(run_dir, output, *, epochs=None, feature_dir=None, device=None):
    checkpoint = artifact_directory(run_dir) / "checkpoints" / "best_model.pt"
    output = artifact_directory(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Time-index output must be a new or empty directory.")

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = defaults_for("retnet") | saved["args"]
    if (settings["architecture"] != "task_grouped" or settings["model_module"] != "RetNet_Prob"
            or settings["feature_mask_mode"] != "full" or not settings["return_dict"]):
        raise ValueError("Time-index needs a full-input, task-grouped RetNet_Prob checkpoint.")
    feature_dir = feature_dir or settings["feature_dir"]
    manifest = read_config(artifact_directory(feature_dir) / "device_split.json")
    for key in ("device_split", "feature_export_id"):
        if saved.get(key) != manifest.get(key):
            raise ValueError("Use the original CFP-HI export for this checkpoint.")
    if not manifest.get("fixed_bin_width_h", 0):
        raise ValueError("Time-index requires a uniform CFP-HI time grid.")
    epoch = saved["epoch"]
    del saved

    settings.update(train=False, use_optuna=False, output_dir=str(output), feature_dir=feature_dir,
                    device=device or settings["device"])
    exp = ExpRetNet(SimpleNamespace(**settings))
    load_forecast_weights(exp, checkpoint)
    exp.model.eval().requires_grad_(False)

    defaults = read_config(config_directory() / "continual" / "adaptation.json")
    cfg = SimpleNamespace(**{key: defaults[key] for key in ("basis_width", "ridge", "meta_epochs", "meta_lr")})
    if epochs is not None:
        cfg.meta_epochs = epochs

    def forward(batch, state, device):
        batch = exp._apply_input_feature_mask(move_batch_to_device(batch, device))
        return exp._forward_batch(batch, state)["forecast_mu"]

    synchronize(exp.device)
    start = perf_counter()
    fusion, history = fit_time_basis(forward, exp.train_loader, exp.val_loader, cfg, exp.args, exp.device,
                                     use_original_history=True)
    synchronize(exp.device)
    history["fit_wall_s"] = perf_counter() - start

    levels = exp.args.rul_quantiles_tuple
    split = exp.split_info["device_split"]
    fits = {"frozen": None, "time_index": None}
    if exp.calibration_loader is not None:
        calibration = paired_predictions(exp, exp.calibration_loader, fusion)
        fits = {arm: fit_intervals(pred, levels) for arm, pred in calibration.items()}
        np.savez_compressed(
            output / "calibration_predictions.npz", **calibration["time_index"],
            calibration_source=np.asarray("independent_devices"),
            rul_quantile_levels=np.asarray(levels),
            feature_export_id=np.asarray(manifest["feature_export_id"]),
        )

    pairs = paired_predictions(exp, exp.test_loader, fusion)
    channels = channel_names(exp.test_loader.dataset)
    rows, intervals = [], {}
    for arm, pred in pairs.items():
        pred.update(trajectory_channels=np.asarray(channels), rul_quantile_levels=np.asarray(levels),
                    feature_export_id=np.asarray(manifest["feature_export_id"]))
        if arm == "time_index":
            source = "independent_devices" if exp.calibration_loader is not None else "none"
            intervals[arm] = save_experiment_intervals(
                exp, pred, (source, split.get("calibration", []), fits[arm]), str(checkpoint),
            )
            if "weibull_shape" in pred:
                exp._lifetime_scores(pred, "test_lifetime_by_device.csv")
        else:
            intervals[arm] = evaluate_intervals(pred, levels, fits[arm], channels)
        rows.extend({"arm": arm, **row} for row in point_metrics(pred))
        name = "test_predictions" if arm == "time_index" else "frozen_predictions"
        np.savez_compressed(output / f"{name}.npz", **pred)
        if "history_last" in pred:
            write_horizon_scores(output / f"{arm}_horizons.csv", pred, channels)
    with (output / "paired_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    torch.save({"state_dict": fusion.state_dict(), "feature_export_id": manifest["feature_export_id"],
                "checkpoint": str(checkpoint), "settings": vars(cfg)}, output / "time_index.pt")
    save_json(output / "comparison.json", {
        "checkpoint": str(checkpoint), "checkpoint_epoch": epoch, "feature_export_id": manifest["feature_export_id"],
        "device_split": split, "settings": vars(cfg), "time_index_fit": history,
        "forward_performance": paired_forward_performance(exp, fusion),
        "calibration": fits, "test_intervals": intervals, "point_metrics": rows,
    })
    figures = output / "figures"
    plot_paired_errors(rows, figures / "paired_mae.png")
    plot_device_forecast_overview(pairs["time_index"], exp.test_loader.dataset, figures)
    print(f"Time-index results saved to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Full-input task-grouped run with best_model.pt.")
    parser.add_argument("--output", required=True, help="New output directory for the paired evaluation.")
    parser.add_argument("--epochs", type=int, help="Override meta_epochs from the continual configuration.")
    parser.add_argument("--feature-dir", help="Current location of the original CFP-HI export.")
    parser.add_argument("--device", help="Compute device override.")
    opts = parser.parse_args(argv)
    if opts.epochs is not None and opts.epochs < 1:
        parser.error("--epochs must be positive.")
    run(opts.run_dir, opts.output, epochs=opts.epochs, feature_dir=opts.feature_dir, device=opts.device)
