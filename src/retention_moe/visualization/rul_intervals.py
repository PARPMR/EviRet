"""Publication-size device-wise RUL intervals over the anchor timeline."""

from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np

from retention_moe.visualization.cfp_hi import (
    BLUE,
    DOUBLE_COLUMN,
    INK,
    ORANGE,
    _save,
    publication_style,
)


def plot_rul_intervals(preds, output, report, *, max_devices=None, dpi=600, variant=None):
    if "rul_interval_raw" not in preds:
        return
    with publication_style():
        for device in np.unique(preds["sample_id"])[:max_devices]:
            take = np.flatnonzero(preds["sample_id"] == device)
            time = preds["anchor_time_h"].ravel()
            take = take[np.argsort(time[take], kind="stable")]
            x = time[take]
            fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN, 3.35), constrained_layout=True)
            title = f"Remaining useful life · {device}"
            fig.suptitle(f"{variant} · {title}" if variant else title)
            calibrated = "Calibrated 80% interval"
            if variant and "calibrated" in report:
                offset = preds["rul_interval_calibrated"][take[0], 1] - preds["rul_interval_raw"][take[0], 1]
                calibrated = f"CQR 80% (+{offset:.2f} h)" if offset else "CQR 80% (same as raw)"
            for key, color, alpha, label in [
                ("calibrated", BLUE, 0.22, calibrated),
                ("raw", ORANGE, 0.32, "Raw Q10–Q90"),
            ]:
                if key not in report:
                    continue
                lo, hi = preds[f"rul_interval_{key}"][take].T
                ax.fill_between(x, lo, hi, color=color, alpha=alpha, label=label)
                ax.plot(x, lo, color=color, lw=0.6)
                ax.plot(x, hi, color=color, lw=0.6)
            ax.plot(x, preds["rul_mu"].ravel()[take], color=BLUE, label="Predicted mean")
            truth = np.where(
                preds["rul_valid"].ravel()[take] > 0.5, preds["rul"].ravel()[take], np.nan
            )
            if np.isfinite(truth).any():
                ax.plot(x, truth, "--", color=INK, label="Observed RUL")
            ax.set(xlabel="Anchor time (h)", ylabel="Remaining useful life (h)", ylim=(0, None))
            ax.grid(axis="y")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
            _save(fig, output, "rul_interval_" + quote(str(device), safe=""), dpi, False)
