"""Window-level post-hoc intervals for frozen lifetime forecasts."""

import math

import numpy as np

from retention_moe.cfp_hi.schema import target_channel_names
from retention_moe.training.optimization import save_json


def quantile_indices(levels):
    levels = np.asarray(levels, dtype=float)
    if not (np.all(np.diff(levels) > 0) and np.all((levels > 0) & (levels < 1))):
        raise ValueError("RUL quantile levels must increase strictly between zero and one")
    indices = [np.flatnonzero(np.isclose(levels, p, atol=1e-8, rtol=0)) for p in (0.1, 0.9)]
    return [int(i[0]) for i in indices] if all(len(i) == 1 for i in indices) else None


def _rul_bounds(pred, indices):
    bounds = pred["rul_quantiles"][:, indices].astype(float)
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Crossing RUL quantiles")
    return bounds


def fit_rul_intervals(cal, levels):
    """Expansion-only window CQR for the central 80% lifetime interval."""
    indices = quantile_indices(levels)
    result = {"rul_offset_h": None, "rul_scores": 0}
    if indices is not None:
        lower, upper = _rul_bounds(cal, indices).T
        truth = cal["rul"].ravel()
        mask = (cal["rul_valid"].ravel() > 0.5) & np.isfinite(truth + lower + upper)
        scores = np.maximum(lower[mask] - truth[mask], truth[mask] - upper[mask])
        n = scores.size
        rank = math.ceil((n + 1) * 0.8)
        result.update(rul_scores=n, rul_rank=rank)
        if rank > n:
            result["rul_unavailable"] = "Insufficient valid calibration windows for finite 80% rank"
        if rank <= n:
            # Expansion only. The RUL lower endpoint will be clipped at zero.
            result["rul_offset_h"] = max(0.0, float(np.partition(scores, rank - 1)[rank - 1]))
    else:
        result["rul_unavailable"] = "Both Q10 and Q90 are required"
    return result


def expand_rul_interval(raw, offset):
    return np.maximum(0.0, raw + np.array([-offset, offset]))


def fit_intervals(cal, levels):
    """Estimate both corrections without access to any test targets."""
    result = fit_rul_intervals(cal, levels)
    result["trajectory"] = []
    sigma = np.exp(0.5 * cal["forecast_logvar"])
    residual = (cal["y_future"] - cal["forecast_mu"]) / sigma
    for c in range(residual.shape[-1]):
        mask = cal["future_observed"][..., c] & np.isfinite(residual[..., c])
        values = residual[..., c][mask]
        record = {"observations": int(values.size), "lower_z": None, "upper_z": None}
        if values.size:
            left, right = np.quantile(values, [0.025, 0.975])
            record.update(lower_z=max(0.0, float(-left)), upper_z=max(0.0, float(right)))
        result["trajectory"].append(record)
    return result


def interval_metrics(truth, lower, upper, mask, alpha):
    valid = mask & np.isfinite(truth) & np.isfinite(lower) & np.isfinite(upper)
    y, lo, hi = truth[valid], lower[valid], upper[valid]
    result = {
        "eligible": int(np.count_nonzero(mask)),
        "scored": int(y.size),
        "covered": 0,
        "coverage": None,
        "mean_width": None,
        "interval_score": None,
    }
    if y.size:
        hits = (lo <= y) & (y <= hi)
        score = hi - lo + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        result.update(
            covered=int(hits.sum()),
            coverage=float(hits.mean()),
            mean_width=float((hi - lo).mean()),
            interval_score=float(score.mean()),
        )
    return result


def evaluate_intervals(pred, levels, fit, channel_names):
    """Add named interval endpoints alongside the original model outputs."""
    report = {"rul_80": {}, "trajectory_95_observed_normalized": {}}
    indices = quantile_indices(levels)
    if indices is not None:
        raw = _rul_bounds(pred, indices)
        pred["rul_interval_raw"] = raw
        intervals = {"raw": raw}
        if fit is not None and fit["rul_offset_h"] is not None:
            offset = fit["rul_offset_h"]
            calibrated = expand_rul_interval(raw, offset)
            pred["rul_interval_calibrated"] = calibrated
            intervals["calibrated"] = calibrated
        ids = pred["sample_id"]
        y = pred["rul"].ravel()
        known = pred["rul_valid"].ravel() > 0.5
        for key, bounds in intervals.items():
            lo, hi = bounds.T
            stats = interval_metrics(y, lo, hi, known, 0.2)
            stats["by_device"] = {
                str(d): interval_metrics(y, lo, hi, known & (ids == d), 0.2) for d in np.unique(ids)
            }
            report["rul_80"][key] = stats
    mu = pred["forecast_mu"]
    sigma = np.exp(0.5 * pred["forecast_logvar"])
    if fit is not None:
        left = np.array([s["lower_z"] for s in fit["trajectory"]], dtype=float)
        right = np.array([s["upper_z"] for s in fit["trajectory"]], dtype=float)
        pred["forecast_lower_calibrated"] = mu - left * sigma
        pred["forecast_upper_calibrated"] = mu + right * sigma
    bounds = {"raw": (mu - 1.96 * sigma, mu + 1.96 * sigma)}
    if fit is not None:
        bounds["calibrated"] = pred["forecast_lower_calibrated"], pred["forecast_upper_calibrated"]
    y, observed = pred["y_future"], pred["future_observed"]
    trajectory = report["trajectory_95_observed_normalized"]
    for key, (lo, hi) in bounds.items():
        stats = interval_metrics(y, lo, hi, observed, 0.05)
        ids = pred["sample_id"]
        stats["by_device"] = {
            str(d): interval_metrics(y[ids == d], lo[ids == d], hi[ids == d],
                                      observed[ids == d], 0.05)
            for d in np.unique(ids)
        }
        trajectory.setdefault("all", {})[key] = stats
        for c, name in enumerate(channel_names):
            trajectory.setdefault(name, {})[key] = interval_metrics(
                y[..., c], lo[..., c], hi[..., c], observed[..., c], 0.05
            )
    return report


def fit_experiment_intervals(experiment, *, predictions_path=None):
    """Fit on dedicated calibration devices or the legacy validation fallback."""
    split = experiment.split_info["device_split"]
    loader = experiment.calibration_loader
    source = "independent_devices"
    ids = split.get("calibration", split["val"])
    if loader is None:
        loader = experiment.val_loader
        source = "model_selection_validation" if loader is not None else "none"
    fit = None
    if loader is not None:
        predictions = experiment.collect_predictions(loader)
        if not set(predictions["sample_id"]).issubset(ids) or set(ids) & set(split["test"] + split["train"]):
            raise ValueError("Calibration predictions conflict with the device split.")
        levels = experiment.args.rul_quantiles_tuple
        fit = fit_intervals(predictions, levels)
        if predictions_path is not None:
            predictions.update(
                calibration_source=np.asarray(source),
                rul_quantile_levels=np.asarray(levels),
                feature_export_id=np.asarray(experiment.split_info["feature_export_id"]),
                checkpoint=np.asarray("best_model.pt"),
                trajectory_channels=np.asarray(target_channel_names(loader.dataset)),
            )
            np.savez_compressed(predictions_path, **predictions)
    return source, ids, fit


def save_experiment_intervals(experiment, preds, calibration, checkpoint_name):
    """Save paired before/after scores and the calibrated test endpoints."""
    source, ids, fit = calibration
    levels = experiment.args.rul_quantiles_tuple
    preds["rul_quantile_levels"] = np.asarray(levels)
    channels = target_channel_names(experiment.test_loader.dataset)
    preds["trajectory_channels"] = np.asarray(channels)
    report = evaluate_intervals(preds, levels, fit, channels)
    split = experiment.split_info["device_split"]
    save_json(experiment.output_dir / "interval_calibration.json", {
        "source": source, "calibration_devices": ids, "test_devices": split["test"],
        "device_split": split, "feature_export_id": experiment.split_info["feature_export_id"],
        "checkpoint": checkpoint_name, "rul_quantile_levels": levels, "trajectory_channels": channels,
        "method": "Expansion-only window CQR for RUL and signed residual quantiles for observed trajectories.",
        "interpretation": "Empirical window coverage. Anchors within a device overlap.",
        "fit": fit, "test": report,
    })
    return report
