"""Matched differences in forecasting error on individual held-out devices."""
import matplotlib.pyplot as plt
import numpy as np

from retention_moe.visualization.cfp_hi import publication_style


def plot_paired_errors(rows, path):
    labels = {
        "time_index": "Time index", "output_online": "Output adapter",
        "time_index_online": "Time index + output", "hidden_finetune": "Decoder affine",
    }
    present = {r["arm"] for r in rows}
    labels = {arm: label for arm, label in labels.items() if arm in present}
    by_key = {(r["arm"], r["device"]): r for r in rows}
    devices = [r["device"] for r in rows if r["arm"] == "frozen" and r["device"] != "ALL"]
    with publication_style():
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65), sharey=True, layout="constrained")
        positions = np.arange(len(labels))[::-1]
        for ax, metric, title, unit in zip(
            axes, ("trajectory_mae", "rul_mae_h"),
            ("(a) Precursor trajectories", "(b) Remaining useful life"),
            ("normalized units", "h"),
        ):
            ax.axvline(0, lw=0.8, ls="--", color="0.45")
            for device, dy in zip([*devices, "ALL"], np.linspace(-0.24, 0.24, len(devices) + 1)):
                delta = []
                for arm in labels:
                    baseline, adapted = (by_key[key, device][metric] for key in ("frozen", arm))
                    delta.append(np.nan if baseline is None or adapted is None else adapted - baseline)
                pooled = device == "ALL"
                ax.plot(delta, positions + dy, marker="D" if pooled else "o", ls="none",
                        ms=4.5, color="black" if pooled else None, label="Pooled" if pooled else device)
            ax.set_title(title)
            ax.set_xlabel(f"Change in MAE ({unit})")
            ax.set_yticks(positions, labels.values())
            ax.set_ylim(-0.55, len(labels) - 0.45)
            ax.grid(axis="x", alpha=0.2)
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.30),
                       ncol=min(4, len(devices) + 1), handletextpad=0.2, columnspacing=0.7)
        fig.savefig(path, dpi=600)
        plt.close(fig)
