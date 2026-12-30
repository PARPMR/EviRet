"""Validation objectives, Pareto selection and paired N4-A2C reporting."""
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from retention_moe.analysis.n4_a1 import device_metrics, write_summary
from retention_moe.analysis.n4_a2b import matched_model, rul_metrics
from retention_moe.analysis.n4_a2c import _formal_settings
from retention_moe.training.optimization import move_batch_to_device
from retention_moe.visualization.cfp_hi import BLUE, GRAY, ORANGE, publication_style

VARIANT = "A2C-HYPER"
OBJECTIVES = ["mae_h", "crps_h"]
METRICS = OBJECTIVES + ["late_mae_h", "bias_h", "abs_bias_h", "rmse_h", "nll", "picp80_raw",
                        "mpiw80_raw_h", "interval_score80_raw_h"]
INTERRUPTED = "Interrupted before SQLite commit"


@torch.no_grad()
def validation_metrics(model, val, cfg):
    """Use the same observed anchors and device means as the final comparison."""
    rows, offset = [], 0
    for name, indices in val.indices.items():
        buffers = defaultdict(list)
        device = val.records[name][0]
        samples = range(offset, offset + len(indices))
        offset += len(indices)
        for batch in DataLoader(val, min(cfg.batch_size, cfg.micro_batch_size), sampler=samples):
            buffers["anchor_time_h"].append(device.events[batch["anchor_index"].numpy()].astype(np.float32))
            batch = move_batch_to_device(batch, model.grid.device)
            out = model(batch)
            out.update(model.scores(out, batch))
            for key in ("rul", "known"):
                buffers[key].append(batch[key].cpu().numpy())
            for key in ("rul_mu", "rul_interval_raw", "failure_cdf", "pit", "nll", "crps_h"):
                buffers[key].append(out[key].cpu().numpy())
        pred = {k: np.concatenate(v) for k, v in buffers.items()}
        row = device_metrics(name, VARIANT, pred, cfg, 0, 0, 0.)
        row.update(rul_metrics(pred))
        row["abs_bias_h"] = abs(row["bias_h"])
        rows.append(row)
    means = pd.DataFrame(rows)[METRICS].mean()
    if not np.isfinite(means[OBJECTIVES]).all():
        raise FloatingPointError("No finite validation MAE and CRPS.")
    return {k: float(v) if np.isfinite(v) else None for k, v in means.items()}


def rank_front(front):
    """Min-max scale only the nondominated set. A constant column contributes zero."""
    values = front[OBJECTIVES]
    scaled = (values - values.min()) / (values.max() - values.min()).replace(0., 1.)
    return front.assign(mae_norm=scaled.mae_h, crps_norm=scaled.crps_h,
                        distance=np.hypot(scaled.mae_h, scaled.crps_h)).sort_values(["distance", "trial"])


def export_trials(directory, study, *, locked):
    numbers = {t.number for t in study.best_trials}
    rows, details = [], []
    for t in study.trials:
        attrs = t.user_attrs.copy()
        per_seed = attrs.pop("per_seed", {})
        details.extend(dict(trial=t.number, state=t.state.name, seed=seed, **metrics)
                       for seed, metrics in per_seed.items())
        row = dict(trial=t.number, state=t.state.name, pareto=t.number in numbers,
                   seconds=t.duration.total_seconds() if t.duration else None, **t.params, **attrs)
        if t.state.name == "FAIL":
            row.setdefault("failure", INTERRUPTED)
        if t.values is not None:
            row.update(zip(OBJECTIVES, t.values))
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(directory / "trials.csv", index=False)
    pd.DataFrame(details).to_csv(directory / "trial_seeds.csv", index=False)
    if not numbers:
        return None
    front = rank_front(table[table.pareto])
    front.to_csv(directory / "pareto.csv", index=False)
    best = front.iloc[0]
    with publication_style():
        fig, ax = plt.subplots(figsize=(4.6, 3.3), layout="constrained")
        other = table[~table.pareto & (table.state == "COMPLETE")]
        if len(other):
            ax.scatter(other.mae_h, other.crps_h, s=18, color=GRAY, alpha=.45, label="Dominated")
        ax.scatter(front.mae_h, front.crps_h, s=36, color=BLUE, label="Pareto front")
        if locked:
            ax.scatter(best.mae_h, best.crps_h, marker="*", s=135, color=ORANGE, edgecolor="white",
                       linewidth=.5, label=f"Selected trial {best.trial}", zorder=3)
        count = len(study.best_trials[0].user_attrs["per_seed"])
        label = f"Mean over {count} splits" if count > 1 else "Seed 42 smoke test"
        ax.set(xlabel="Mean validation RUL MAE (h)", ylabel="Mean validation CRPS (h)",
               title=f"N4-{VARIANT} · {label}")
        ax.ticklabel_format(useOffset=False)
        ax.set_axisbelow(True)
        ax.grid()
        ax.legend()
        fig.savefig(directory / "pareto.png", dpi=300)
        plt.close(fig)
    return int(best.trial)


def summarize_seeds(root, seeds, a2c_root):
    tables = {"val": [], "test": []}
    chosen = json.loads((root / "selected.json").read_text(encoding="utf-8"))
    if set(chosen["per_seed"]) != {str(seed) for seed in seeds}:
        raise ValueError("Expected a joint selection covering all formal splits.")
    for seed in seeds:
        folder = root / f"seed_{seed}"
        old = a2c_root / folder.name
        settings = _formal_settings(folder, seed, VARIANT)
        baseline = _formal_settings(old, seed, "A2C")
        evaluated = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        epoch = chosen["per_seed"][str(seed)]["best_epoch"]
        if evaluated != dict(seed=seed, trial=chosen["trial"], best_epoch=epoch):
            raise ValueError(f"{folder}: evaluation does not match the selected trial.")
        if settings != chosen["n4"] or settings["rate_only"] or baseline["rate_only"]:
            raise ValueError(f"{folder}: inconsistent lifetime settings.")
        for role, results in tables.items():
            table = pd.read_csv(folder / role / "comparison.csv")
            if sorted(table.variant) != ["A0", "A1-S", VARIANT] or not (table.seed == seed).all():
                raise ValueError(f"Incomplete {role} comparison for seed {seed}.")
            paired = matched_model(folder, old, role, VARIANT, "A2C")
            if paired.seed.tolist() != [seed]:
                raise ValueError(f"Wrong A2C seed for {old}.")
            results.extend([table, paired])
    pd.DataFrame([dict(trial=chosen["trial"], **chosen["params"])]).to_csv(root / "selected_params.csv", index=False)
    for role, results in tables.items():
        output = root / role
        output.mkdir(exist_ok=True)
        print(role)
        write_summary(results, output, display=("mae_h", "crps_h", "abs_bias_h", "picp80_calibrated"))
