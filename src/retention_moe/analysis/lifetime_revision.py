"""Device-level diagnostics for a single conditional Weibull on remaining hours."""
import csv

import numpy as np
import torch
from scipy.special import gammainc

from retention_moe.analysis.interval_calibration import interval_metrics, quantile_indices
from retention_moe.data.retnet_dataset import EXT_REJECTION_FLAGS
from retention_moe.models.shared.weibull import survival_nll
from retention_moe.training.optimization import save_json


def training_eol_median(devices):
    hours = [d.failure_time_h for d in devices if d.event_observed_device
             and d.failure_time_h is not None and np.isfinite(d.failure_time_h) and d.failure_time_h > 0]
    if not hours:
        raise ValueError("An EOL reference requires observed failure times on training devices.")
    return float(np.median(hours))


def write_correction_diagnostics(output, name, pred, reference_h, gain_logit, *, channels=("Von", "Rth")):
    """Score frozen candidates on common anchors and retain the causal intermediate outputs."""
    known = pred["rul_valid"].ravel().astype(bool)
    t = pred["anchor_time_h"].ravel().astype(float)
    rul = pred["rul"].ravel()
    observed_eol = pred["true_eol_h"].ravel()
    columns = {key: pred[key].ravel() for key in (
        "dl_eol_h", "ext_eol_h", "fused_eol_h", "corrected_eol_h", "rul_mu", "ext_valid",
        "ext_confidence", "dl_weight", "correction_gain",
    )}
    columns.update(anchor_time_h=t, true_eol_h=observed_eol,
                   ext_weight=1 - columns["dl_weight"], fixed_reference_rul_h=np.maximum(reference_h - t, 0))
    pred.update(ext_weight=columns["ext_weight"], fixed_reference_rul_h=columns["fixed_reference_rul_h"])
    rejected = pred.get("ext_rejection")
    if rejected is not None:
        for c, channel in enumerate(channels):
            columns[f"ext_rejection_{channel.lower()}"] = [
                "|".join(flag for bit, flag in enumerate(EXT_REJECTION_FLAGS) if code & (1 << bit))
                for code in rejected[:, c]
            ]
    with (output / f"{name}_anchors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("device", "anchor_index", *columns))
        writer.writerows(zip(pred["sample_id"], pred["anchor_index"].ravel(), *columns.values()))

    comparisons = {key: columns[f"{key}_eol_h"] - observed_eol
                   for key in ("dl", "ext", "fused", "corrected")}
    comparisons.update(final_rul=columns["rul_mu"] - rul, fixed_reference_rul=columns["fixed_reference_rul_h"] - rul)

    def scores(mask):
        return {name: dict(mae_h=float(np.abs(error[mask]).mean()),
                           rmse_h=float(np.sqrt(np.mean(error[mask] ** 2))), bias_h=float(error[mask].mean()))
                for name, error in comparisons.items() if mask.any() and np.isfinite(error[mask]).all()}

    def summarize(mask):
        ext = mask & columns["ext_valid"]
        report = {
            "anchors": int(mask.sum()), "known": int((known & mask).sum()),
            "ext_valid": int(ext.sum()), "ext_coverage": float(ext.sum() / mask.sum()),
            "mean_ext_weight": float(columns["ext_weight"][mask].mean()),
            "corrected_at_or_before_anchor": int((mask & (columns["corrected_eol_h"] <= t)).sum()),
            "rul_at_floor": int((mask & (columns["rul_mu"] <= 1.0001e-12)).sum()),
            "all_known": scores(mask & known),
            "common_ext_known": scores(ext & known),
        }
        report["all_known"].pop("ext", None)
        if rejected is not None:
            report["channel_rejections"] = {
                channel.lower(): {flag: int((mask & ((rejected[:, c] & (1 << bit)) != 0)).sum())
                          for bit, flag in enumerate(EXT_REJECTION_FLAGS)}
                for c, channel in enumerate(channels)
            }
        return report

    ids = pred["sample_id"]
    save_json(output / f"{name}_summary.json", {
        "training_reference_h": reference_h, "gain_logit": gain_logit,
        "all_windows": summarize(np.ones(len(ids), dtype=bool)),
        "by_device": {str(device): summarize(ids == device) for device in np.unique(ids)},
    })


def observed_weibull_crps(y, mu, k, scale):
    with np.errstate(over="ignore"):
        partial = gammainc(1 / k, (y / scale) ** k)
    return y - 2 * mu * partial + mu * 2 ** (-1 / k)


def write_lifetime_scores(path, pred, bin_h, levels):
    bounds = quantile_indices(levels)
    rows = []
    for device in np.unique(pred["sample_id"]):
        idx = np.flatnonzero(pred["sample_id"] == device)
        idx = idx[np.argsort(pred["anchor_index"][idx].ravel())]
        t, y, mu, known = [pred[key][idx].ravel() for key in ("anchor_time_h", "rul", "rul_mu", "rul_valid")]
        known = known.astype(bool)
        err = (mu - y)[known]
        # Evaluation-only last fifth of true life, using only exact labels.
        late = known & (t >= 0.8 * (t + y))
        eol = pred["corrected_eol_h"][idx].ravel() if "corrected_eol_h" in pred else t + mu
        params = {k: torch.from_numpy(pred[k][idx]) for k in ("weibull_shape", "weibull_scale_h", "weibull_log_weights")}
        nll = survival_nll(params, torch.from_numpy(y), torch.from_numpy(known), exact=True)
        cdf = pred["failure_cdf"][idx]
        edges = np.arange(1, cdf.shape[1] + 1) * bin_h
        scoreable = known[:, None] | (edges <= y[:, None])
        event = known[:, None] & (edges >= y[:, None])
        brier = (cdf - event) ** 2
        k = pred["weibull_shape"][idx, 0][known]
        scale = pred["weibull_scale_h"][idx, 0][known]
        crps = observed_weibull_crps(y[known], mu[known], k, scale)
        row = dict(device=device, anchors=len(idx), known=int(known.sum()), late_known=int(late.sum()),
                   mae_h=np.abs(err).mean() if err.size else None,
                   rmse_h=np.sqrt(np.mean(err**2)) if err.size else None,
                   bias_h=err.mean() if err.size else None,
                   late_mae_h=np.abs((mu - y)[late]).mean() if late.any() else None,
                   late_bias_h=(mu - y)[late].mean() if late.any() else None,
                   mean_abs_eol_step_h=np.abs(np.diff(eol)).mean() if len(eol) > 1 else None,
                   net_eol_drift_h=eol[-1] - eol[0] if len(eol) > 1 else None,
                   exact_nll=float(nll), observed_crps_h=crps.mean() if err.size else None,
                   known_bin_ibs=brier[scoreable].mean() if scoreable.any() else None)
        if bounds is not None:
            lo, hi = pred["rul_quantiles"][idx][:, bounds].T
            interval = interval_metrics(y, lo, hi, known, 0.2)
            row.update(raw_80_coverage=interval["coverage"], raw_80_width_h=interval["mean_width"])
        if "ext_valid" in pred:
            valid = pred["ext_valid"][idx].ravel()
            row.update(ext_valid_anchors=int(valid.sum()), mean_ext_weight=float((1 - pred["dl_weight"][idx]).mean()))
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
