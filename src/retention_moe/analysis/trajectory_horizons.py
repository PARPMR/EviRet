"""Observed-only Gaussian scores in normalized precursor units at each forecast lead."""
import csv
import math

import numpy as np
from scipy.special import ndtr


def write_horizon_scores(path, predictions, channels):
    ids = predictions["sample_id"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("device", "lead_step", "channel", "observations", "rmse", "persistence_rmse",
                         "recent_mean_rmse", "skill_vs_persistence", "gaussian_crps",
                         "gaussian_nll_without_constant", "coverage_95", "mean_width_95"))
        for device in np.unique(ids):
            selected = ids == device
            y = predictions["y_future"][selected]
            mu = predictions["forecast_mu"][selected]
            sigma = np.exp(0.5 * predictions["forecast_logvar"][selected])
            observed = predictions["future_observed"][selected].astype(bool)
            error = mu - y
            z = error / sigma
            crps = sigma * (z * (2 * ndtr(z) - 1) + math.sqrt(2 / math.pi) *
                            np.exp(-0.5 * z**2) - 1 / math.sqrt(math.pi))
            metrics = (error**2, (predictions["history_last"][selected, None] - y)**2,
                       (predictions["history_mean"][selected, None] - y)**2, crps,
                       np.log(sigma) + 0.5 * z**2, np.abs(z) <= 1.95996398454, 3.91992796908 * sigma)
            count = observed.sum(0)
            means = [np.where(observed, m, 0).sum(0, dtype=float) / count.clip(min=1) for m in metrics]
            for lead in range(y.shape[1]):
                for c, channel in enumerate(channels):
                    n = count[lead, c]
                    row = [device, lead + 1, channel, n]
                    if n:
                        mse, last, recent, *scores = [m[lead, c] for m in means]
                        rmse = math.sqrt(mse)
                        row.extend([rmse, math.sqrt(last), math.sqrt(recent),
                                    1 - rmse / math.sqrt(last) if last > 0 else None, *scores])
                    else:
                        row.extend([None] * 8)
                    writer.writerow(row)
