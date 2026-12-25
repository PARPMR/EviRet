"""Device-wise continuous Weibull profiles and shape-preserving displays of binned predictions."""

from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter, StrMethodFormatter

from retention_moe.visualization.cfp_hi import (
    GRAY,
    INK,
    ORANGE,
    _save,
    _title,
    publication_style,
)
from retention_moe.visualization.forecast_utils import _get_sample_ids, _select_anchor_indices


def _anchor_colors(count):
    return plt.get_cmap("viridis")(np.linspace(0.12, 0.77, count))


def _cdf_quantiles(cdf, edges, levels=(0.1, 0.5, 0.9)):
    """Return first bin end reaching each quantile, with NaN past the model horizon."""
    quantiles = np.full((len(cdf), len(levels)), np.nan)
    for i, curve in enumerate(cdf):
        for j, level in enumerate(levels):
            crossing = np.flatnonzero(curve >= level)
            if crossing.size:
                quantiles[i, j] = edges[crossing[0] + 1]
    return quantiles


def _profiles(preds, rows, edges):
    """Evaluate the continuous model, or reconstruct legacy bin endpoints for display."""
    centers = (edges[:-1] + edges[1:]) / 2
    grid = np.unique(np.r_[edges, centers, np.linspace(0, edges[-1], max(801, 12 * len(edges) + 1))])
    if "weibull_scale_h" in preds:
        scale = preds["weibull_scale_h"][rows, None, :].astype(float)
        shape = preds["weibull_shape"][rows, None, :].astype(float)
        weights = preds["weibull_log_weights"][rows, None, :]
        # Also resolve narrow peaks near zero on the same grid as long-lived components.
        landmarks = scale * np.geomspace(1e-5, 8, 180)[None, :, None] ** (1 / shape)
        grid = np.unique(np.r_[grid, landmarks[(landmarks > 0) & (landmarks < edges[-1])]])
        t = grid[None, 1:, None]
        power = (t / scale) ** shape
        log_terms = weights - power
        log_s = logsumexp(log_terms, axis=-1)
        log_rate = np.log(shape / scale) + (shape - 1) * np.log(t / scale)
        rate = np.exp(logsumexp(log_terms - log_s[:, :, None] + log_rate, axis=-1))
        survival = np.column_stack((np.ones(len(rows)), np.exp(log_s)))
        cdf = np.column_stack((np.zeros(len(rows)), -np.expm1(np.minimum(log_s, 0))))
        # A shape below one permits an infinite instantaneous density at the origin.
        origin_rate = np.sum(np.where(shape == 1, np.exp(weights) / scale, 0), axis=(1, 2))
        origin_rate[(shape < 1).any(axis=(1, 2))] = np.nan
        return (grid, survival, cdf, np.column_stack((origin_rate, rate)),
                np.column_stack((origin_rate, rate * np.exp(log_s))))

    cdf_edges = np.column_stack((np.zeros(len(rows)), preds["failure_cdf"][rows]))
    interpolator = PchipInterpolator(edges, np.maximum.accumulate(cdf_edges.clip(0, 1), axis=1), axis=1)
    cdf = interpolator(grid)
    density = np.maximum(0, interpolator.derivative()(grid))
    hazard = None
    if "hazard" in preds:
        # Per-bin probabilities are displayed at their centers. Hold endpoints at the outer half bins.
        h = preds["hazard"][rows]
        hazard = PchipInterpolator(np.r_[0, centers, edges[-1]], np.column_stack((h[:, 0], h, h[:, -1])), axis=1)(grid)
    return grid, 1 - cdf, cdf, hazard, density


def _plot_probability_pair(output, name, title, edges, anchor, cdf, survival, labels,
                           truth, time_axis, dpi):
    colors = _anchor_colors(len(anchor))
    fig = plt.figure(figsize=(7.16, 3.2), layout="constrained")
    _title(fig, title)
    grid = fig.add_gridspec(2, 2, height_ratios=(0.26, 1))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    axes = [fig.add_subplot(grid[1, j]) for j in range(2)]
    handles = []
    for start, dist, surv, color, label in zip(anchor, cdf, survival, colors, labels):
        time = edges + start if time_axis == "absolute" else edges
        line, = axes[0].plot(time, surv, color=color, label=label)
        axes[1].plot(time, dist, color=color)
        handles.append(line)
    if truth.size:
        if time_axis == "absolute":
            # All known RULs of a device refer to the same observed failure.
            for ax in axes:
                ax.axvline(np.median(truth), color=GRAY, ls="--", lw=0.9)
            handles.append(Line2D([], [], color=GRAY, ls="--", label="Observed failure"))
        elif np.isfinite(truth).any():
            for ax in axes:
                ax.plot(truth, np.full_like(truth, 0.03), ls="none", marker="x",
                        ms=4, color=ORANGE, zorder=4)
            handles.append(Line2D([], [], color=ORANGE, ls="none", marker="x", label="Observed RUL"))
    legend.legend(handles=handles, loc="center", ncols=min(4, len(handles)),
                  columnspacing=1.0, handlelength=1.5, handletextpad=0.5)
    xlabel = "Elapsed test time (h)" if time_axis == "absolute" else "Remaining useful life (h)"
    for ax, panel in zip(axes, ("(a) Survival probability", "(b) Failure CDF")):
        ax.set(title=panel, ylim=(-0.025, 1.035))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks(np.linspace(0, 1, 5))
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    fig.supxlabel(xlabel, fontsize=9)
    _save(fig, output, name, dpi, False)


def _plot_waterfall(output, name, title, zlabel, edges, anchors, values, observed_rul, dpi, *,
                    zmax=None, quantiles=None):
    fig = plt.figure(figsize=(5.4, 3.9))
    ax = fig.add_axes((0.07, 0.12, 0.87, 0.79), projection="3d")
    _title(fig, title)
    ax.set_proj_type("ortho")
    ax.view_init(elev=26, azim=-57)
    ax.set_box_aspect((1.65, 1.35, 0.85), zoom=1.13)
    x = edges
    for profile, anchor, color in zip(values, anchors, _anchor_colors(len(anchors))):
        ax.plot(x, np.full(x.size, anchor), profile, color=color, lw=1.35)
    handles = []
    if quantiles is not None:
        low, median, high = quantiles.T
        for anchor, lo, hi in zip(anchors, low, high):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [anchor, anchor], [0, 0], color="#D7A737",
                        lw=3.2, solid_capstyle="butt")
        ax.plot(median, anchors, np.zeros_like(anchors), ls="none", color=INK, marker="o", ms=3.4)
        if np.any(np.isfinite(low) & np.isfinite(high)):
            handles.append(Line2D([], [], color="#D7A737", lw=3.2, label="Model Q10–Q90"))
        if np.any(np.isfinite(median)):
            handles.append(Line2D([], [], color=INK, ls="none", marker="o", ms=3.4,
                                  label="Model median"))
    known = np.isfinite(observed_rul) & (observed_rul >= 0) & (observed_rul <= edges[-1])
    if known.any():
        ax.plot(observed_rul[known], anchors[known], np.zeros(known.sum()), ls="none",
                marker="x", color=ORANGE, ms=4.5)
        handles.append(Line2D([], [], color=ORANGE, ls="none", marker="x", label="Observed RUL"))
    if zmax is None:
        zmax = max(1e-12, np.nanmax(values) * 1.06)
    ax.set(xlim=(0, edges[-1]), zlim=(0, zmax))
    if len(anchors) == 1:
        ax.set_ylim(anchors[0] - 1, anchors[0] + 1)
    else:
        pad = 0.04 * (anchors[-1] - anchors[0])
        ax.set_ylim(anchors[0] - pad, anchors[-1] + pad)
    if len(anchors) <= 6:
        ax.set_yticks(anchors)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel("Remaining useful life (h)", labelpad=5)
    ax.set_ylabel("Forecast origin (h)", labelpad=5)
    ax.set_zlabel(zlabel, labelpad=4)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.zaxis.set_major_locator(MaxNLocator(4))
    ax.zaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.tick_params(axis="both", labelsize=8, pad=1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#CDD5DA")
    if handles:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
                   ncols=len(handles), columnspacing=1.2, handlelength=1.5)
    _save(fig, output, name, dpi, False)


def plot_reliability_curves_plus(
    preds, output_dir, hazard_bin_width_h=20.0, max_devices=8, anchors_per_device=3,
    time_axis="absolute", save_summary=True, *, dpi=600, save_pdf=False,
):
    """Export per-device 2D probabilities and 3D hazard, CDF and density profiles."""
    if time_axis not in {"absolute", "relative"}:
        raise ValueError("time_axis must be 'relative' or 'absolute'.")
    if not np.isfinite(hazard_bin_width_h) or hazard_bin_width_h <= 0:
        raise ValueError("Hazard bin width must be finite and positive.")
    if max_devices < 1 or anchors_per_device < 1:
        return
    output_dir = Path(output_dir)
    device_dir = output_dir / "reliability_by_device"
    device_dir.mkdir(parents=True, exist_ok=True)
    cdf = np.asarray(preds["failure_cdf"])
    origins = np.asarray(preds["anchor_time_h"]).ravel()
    rul = np.where(np.asarray(preds["rul_valid"]).ravel() > 0.5, np.asarray(preds["rul"]).ravel(), np.nan)
    edges = np.arange(cdf.shape[1] + 1, dtype=float) * hazard_bin_width_h
    ids = _get_sample_ids(preds, len(origins))
    summary = []
    with publication_style(save_pdf=save_pdf):
        for device in list(dict.fromkeys(ids))[:max_devices]:
            rows = np.flatnonzero(ids == device)
            selected = rows[_select_anchor_indices(origins[rows], anchors_per_device)]
            anchors, observed = origins[selected], rul[selected]
            truth = anchors + observed if time_axis == "absolute" else observed
            truth = truth[np.isfinite(truth)]
            if time_axis == "relative":
                truth = truth[(truth >= 0) & (truth <= edges[-1])]
            stem = "reliability_" + quote(str(device), safe="")
            grid, surv, dist, risk, pdf = _profiles(preds, selected, edges)
            continuous = "weibull_scale_h" in preds
            source = ("Weibull" if preds["weibull_shape"].shape[1] == 1 else "Weibull mixture") if continuous else "bin interpolation"
            _plot_probability_pair(
                device_dir, stem, f"{device} · Reliability ({source})", grid, anchors,
                dist, surv, [f"{t:.1f} h" for t in anchors], truth, time_axis, dpi,
            )
            summary.append(rows[_select_anchor_indices(origins[rows], 1)[0]])
            if risk is not None:
                quantiles = _cdf_quantiles(cdf[selected], edges)
                if continuous:
                    quantiles = _cdf_quantiles(dist[:, 1:], grid)
                    levels = list(preds.get("rul_quantile_levels", []))
                    if all(q in levels for q in (0.1, 0.5, 0.9)):
                        quantiles = preds["rul_quantiles"][selected][:, [levels.index(q) for q in (0.1, 0.5, 0.9)]]
                        quantiles = np.where(quantiles <= edges[-1], quantiles, np.nan)
                for key, title, label, values, limit in (
                    ("hazard", "Hazard rate" if continuous else "Discrete hazard",
                     r"Hazard (h$^{-1}$)" if continuous else "Probability per bin", risk, None if continuous else 1),
                    ("cdf", "Failure CDF", "Cumulative probability", dist, 1),
                    ("pdf", "Failure PDF", r"Density (h$^{-1}$)", pdf, None),
                ):
                    _plot_waterfall(
                        device_dir, f"{stem}_{key}_3d", f"{device} · {title} ({source})", label,
                        grid, anchors, values, observed, dpi, zmax=limit,
                        quantiles=quantiles if key == "pdf" else None,
                    )
        if save_summary and summary:
            grid, surv, dist, _, _ = _profiles(preds, summary, edges)
            _plot_probability_pair(
                output_dir, "reliability_curves_by_device_summary",
                f"Reliability at mid-record forecast origins ({source})", grid, origins[summary],
                dist, surv, list(ids[summary]), np.array([]), time_axis, dpi,
            )
