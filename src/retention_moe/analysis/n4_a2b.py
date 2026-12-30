"""Independent RUL calibration and paired N4-A2B diagnostics."""
import json

import numpy as np
import pandas as pd

from retention_moe.analysis.interval_calibration import fit_rul_intervals, interval_metrics
from retention_moe.analysis.n4_a1 import write_summary


def check_calibration_devices(split, devices):
    ids = set(split.get("calibration", []))
    other = set(split["train"] + split["val"] + split["test"])
    if len(ids) != 2 or ids & other or set(devices) != ids:
        raise ValueError("Window CQR requires exactly two independent calibration devices.")


def fit_cqr(predictions, levels):
    """Pool eligible windows across the two calibration devices, separately per model."""
    fits = {}
    for variant, devices in predictions.items():
        cal = {key: np.concatenate([pred[key] for pred in devices])
               for key in ("rul", "known", "rul_quantiles")}
        cal["rul_valid"] = cal.pop("known")
        fit = fit_rul_intervals(cal, levels)
        if fit["rul_offset_h"] is None:
            raise ValueError(f"{variant}: {fit['rul_unavailable']}")
        fits[variant] = fit
    return fits


def rul_metrics(pred):
    y, known = pred["rul"].ravel(), pred["known"].ravel()
    error = (pred["rul_mu"].ravel() - y)[known]
    result = dict(bias_h=error.mean() if error.size else np.nan,
                  rmse_h=np.sqrt(np.mean(error**2)) if error.size else np.nan)
    for kind in ("raw", "calibrated"):
        key = f"rul_interval_{kind}"
        if key not in pred:
            continue
        lo, hi = pred[key].T
        stats = interval_metrics(y, lo, hi, known, 0.2)
        result[f"picp80_{kind}"] = stats["coverage"]
        result[f"mpiw80_{kind}_h"] = stats["mean_width"]
        result[f"interval_score80_{kind}_h"] = stats["interval_score"]
    return result


def matched_model(folder, old, role, variant, archived):
    """Include archived results only after checking provenance and every paired anchor."""
    def split_info(path):
        return json.loads((path / "A0" / "split_info.json").read_text(encoding="utf-8"))

    now, previous = split_info(folder), split_info(old)
    if any(now[k] != previous[k] for k in ("device_split", "feature_export_id")):
        raise ValueError(f"{old}: {archived} split or feature export differs.")
    rows = pd.read_csv(old / role / "devices.csv")
    rows = rows[rows.variant == archived].set_index("device", verify_integrity=True)
    current = pd.read_csv(folder / role / "devices.csv")
    current = current[current.variant == variant].set_index("device", verify_integrity=True)
    devices = now["device_split"][role]
    if set(rows.index) != set(devices) or set(current.index) != set(devices):
        raise ValueError(f"{role}: incomplete device comparison for {archived} and {variant}.")
    for name in devices:
        saved = old / role / f"{name}_{archived}.npz"
        with np.load(saved) as prior, np.load(folder / role / f"{name}_{variant}.npz") as pred:
            for key in ("anchor_index", "anchor_time_h", "known", "rul"):
                np.testing.assert_array_equal(prior[key], pred[key], err_msg=f"{name}: unmatched {key}")
            np.testing.assert_allclose(prior["forecast_mu"], pred["forecast_mu"], atol=1e-4, rtol=1e-4)
            for key, value in rul_metrics(prior).items():
                rows.loc[name, key] = value
            if archived == "A1":
                for key in ("trajectory_rmse", "trajectory_mae"):
                    rows.loc[name, key] = current.loc[name, key]
    if archived in ("A2B", "A2C"):
        rows["abs_bias_h"] = rows["bias_h"].abs()
    return rows.drop(columns=["anchors", "late_anchors"]).groupby(["seed", "variant"], as_index=False).mean()


def summarize_seeds(root, seeds, a1_root=None):
    tables = {"val": [], "test": []}
    settings = None
    for seed in seeds:
        folder = root / f"seed_{seed}"
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config["smoke"] or config["seed"] != seed:
            raise ValueError(f"Expected a formal run for seed {seed}.")
        if settings is not None and settings != config["n4"]:
            raise ValueError("N4-A2B settings differ across splits.")
        settings = config["n4"]
        variant = "A2B-mu" if settings["mean_only"] else "A2B"
        for role, results in tables.items():
            table = pd.read_csv(folder / role / "comparison.csv")
            if sorted(table.variant) != ["A0", "A1-S", variant] or not (table.seed == seed).all():
                raise ValueError(f"Incomplete {role} comparison for seed {seed}.")
            results.append(table)
            if a1_root is not None:
                results.append(matched_model(folder, a1_root / folder.name, role, variant, "A1"))
    for role, results in tables.items():
        output = root / role
        output.mkdir(exist_ok=True)
        print(role)
        write_summary(results, output)
