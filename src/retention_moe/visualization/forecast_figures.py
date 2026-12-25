"""Device trajectories at fixed lead times and local forecasts at individual origins."""

from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from retention_moe.visualization.cfp_hi import (
    BLUE,
    CHANNELS,
    GRAY,
    INK,
    ORANGE,
    _axis,
    _failure,
    _legend_row,
    _save,
    _title,
    publication_style,
)
from retention_moe.visualization.forecast_utils import (
    _select_anchor_indices,
    calibrated_raw_bounds,
    inverse_norm_interval,
)

UNITS = ("V", "V", "V", "K/W")
MANUSCRIPT_WIDTH = 7.16


def _device_windows(preds, dataset, max_devices):
    """Pair the arrays by device ID and sort windows by forecast origin."""
    ids = np.asarray(preds["sample_id"]).ravel().astype(str)
    plotted = 0
    anchor = np.asarray(preds["anchor_time_h"]).ravel()
    for device in dataset.devices:
        if plotted >= max_devices:
            break
        rows = np.flatnonzero(ids == str(device.sample_id))
        if rows.size:
            yield device, rows[np.argsort(anchor[rows], kind="stable")]
            plotted += 1


def _target_channels(dataset, count, names):
    indices = tuple(getattr(dataset, "target_indices", range(count)))
    labels = tuple(
        names[c] if names is not None and c < len(names) else f"{CHANNELS[i]} ({UNITS[i]})"
        for c, i in enumerate(indices)
    )
    return indices, labels


def _forecast_panels(title, xlabel, labels, handles):
    ncols = min(2, len(labels))
    nrows = (len(labels) + ncols - 1) // ncols
    fig = plt.figure(figsize=(MANUSCRIPT_WIDTH, 0.65 + 1.62 * nrows), layout="constrained")
    _title(fig, title)
    grid = fig.add_gridspec(nrows + 1, ncols, height_ratios=[0.22] + [1] * nrows)
    _legend_row(fig, grid[0, :], handles)
    axes = []
    for channel, label in enumerate(labels):
        row, col = divmod(channel, ncols)
        ax = fig.add_subplot(grid[row + 1, col], sharex=axes[0] if axes else None)
        ax.set_title(f"({chr(97 + channel)}) {label}", loc="left")
        if row < nrows - 1 and channel + ncols < len(labels):
            ax.tick_params(labelbottom=False)
        axes.append(ax)
    fig.supxlabel(xlabel, fontsize=9)
    return fig, axes


def _raw_band(preds, rows, z=1.96, step=slice(None)):
    mu, lo, hi, _ = inverse_norm_interval(
        preds["forecast_mu"][rows, step], preds["forecast_logvar"][rows, step],
        preds["norm_offset"][rows], preds["norm_scale"][rows], preds["norm_scale_abs"][rows], z,
    )
    if np.isclose(z, 1.96):
        label = "Nominal 95% PI"
        if {"forecast_lower_calibrated", "forecast_upper_calibrated"} <= preds.keys():
            cal_lo, cal_hi = calibrated_raw_bounds(preds, rows, step)
            if np.all(np.isfinite(cal_lo) & np.isfinite(cal_hi)):
                lo, hi = cal_lo, cal_hi
                label = "Calibrated nominal 95% PI"
    else:
        label = f"±{z:g}σ interval"
    return mu, lo, hi, label


def _uncertainty(ax, time, mu, lower, upper):
    ax.fill_between(time, lower, upper, color=BLUE, alpha=0.17, linewidth=0, zorder=1)
    if len(time) == 1:
        ax.vlines(time[0], lower[0], upper[0], color=BLUE, alpha=0.5)
    ax.plot(time, mu, color=BLUE, lw=1.3, marker="." if len(time) == 1 else None, zorder=4)


def _measurements(ax, time, values, measured, *, color=GRAY, size=3.5, alpha=0.58):
    ax.scatter(time[measured], values[measured], color=color, s=size, alpha=alpha,
               linewidths=0, zorder=3)


def _device_failure(device):
    failure = device.failure_time_h
    if failure is not None and np.isfinite(failure):
        return float(failure)
    return None


def plot_device_forecast_overview(
    preds, dataset, output_dir, max_devices=8, channel_names=None, z=1.96, *,
    lead_steps=None, dpi=600, save_pdf=False,
):
    """Plot one forecast per origin for each requested lead. Lead steps are one-based."""
    if "sample_id" not in preds:
        return
    horizon = preds["forecast_mu"].shape[1]
    leads = (horizon,) if lead_steps is None else tuple(dict.fromkeys(lead_steps))
    if not leads or any(lead < 1 or lead > horizon for lead in leads):
        raise ValueError(f"Forecast lead steps must be between 1 and {horizon}.")
    channels, labels = _target_channels(dataset, preds["forecast_mu"].shape[-1], channel_names)
    directory = Path(output_dir) / "device_forecasts"
    directory.mkdir(parents=True, exist_ok=True)
    origin = np.asarray(preds["anchor_time_h"]).ravel()
    with publication_style(save_pdf=save_pdf):
        for dev, rows in _device_windows(preds, dataset, max_devices):
            failure = _device_failure(dev)
            timeline = np.asarray(dev.events)
            for lead in leads:
                step = lead - 1
                time = preds["future_events"][rows, step]
                mu, lo, hi, band = _raw_band(preds, rows, z, step)
                delays = time - origin[rows]
                shortest, longest = delays.min(), delays.max()
                duration = (f"{np.median(delays):.3g} h" if np.isclose(shortest, longest, atol=1e-3)
                            else f"{shortest:.3g}–{longest:.3g} h")
                handles = [
                    Line2D([], [], marker="o", ls="none", color=GRAY, ms=4, label="Measurements"),
                    Line2D([], [], color=BLUE, label="Forecast mean"),
                    Patch(facecolor=BLUE, alpha=0.17, label=band),
                ]
                if failure is not None and timeline[0] <= failure <= timeline[-1]:
                    handles.append(Line2D([], [], color=GRAY, ls=":", label="Failure"))
                fig, axes = _forecast_panels(
                    f"{dev.sample_id} · Fixed-lead forecast ({lead} steps, {duration})",
                    "Elapsed test time (h)", labels, handles,
                )
                for c, (ax, precursor) in enumerate(zip(axes, channels)):
                    measured = dev.features[:, dev.mask_start + precursor] > 0.5
                    _measurements(ax, timeline, dev.raw_values[:, precursor], measured)
                    _uncertainty(ax, time, mu[:, c], lo[:, c], hi[:, c])
                    _failure(ax, failure)
                    _axis(ax, timeline)
                    ax.ticklabel_format(axis="y", useOffset=False)
                name = quote(str(dev.sample_id), safe="") + "_forecast_overview"
                if len(leads) > 1:
                    name += f"_lead_{lead}"
                _save(fig, directory, name, dpi, False)


def plot_anchor_fan_charts(
    preds, dataset, output_dir, max_devices=16, anchors_per_device=3, channel_names=None,
    z=1.96, history_alpha=0.58, future_alpha=0.87, *, dpi=600, save_pdf=False,
):
    """Show one forecast from its origin with up to one horizon of observed history."""
    if "sample_id" not in preds or anchors_per_device < 1:
        return
    directory = Path(output_dir) / "anchor_fan_charts"
    origins = np.asarray(preds["anchor_time_h"]).ravel()
    indices = np.asarray(preds["anchor_index"]).ravel().astype(int)
    channels, labels = _target_channels(dataset, preds["forecast_mu"].shape[-1], channel_names)
    with publication_style(save_pdf=save_pdf):
        for dev, rows in _device_windows(preds, dataset, max_devices):
            device_dir = directory / quote(str(dev.sample_id), safe="")
            device_dir.mkdir(parents=True, exist_ok=True)
            selected = rows[_select_anchor_indices(origins[rows], anchors_per_device)]
            for row in selected:
                origin = origins[row]
                end = indices[row] + 1
                future = np.asarray(preds["future_events"][row], dtype=float) - origin
                horizon = future[-1]
                history_left = max(0, end - getattr(dataset, "seq_len", end))
                start = max(history_left, np.searchsorted(dev.events, origin - horizon))
                history = np.asarray(dev.events[start:end], dtype=float) - origin
                raw_future = preds["raw_future"][row]
                future_grid = preds["future_indices"][row]
                mu, lo, hi, band = _raw_band(preds, row, z)
                handles = [
                    Line2D([], [], marker="o", ls="none", color=GRAY, ms=4, label="History"),
                    Line2D([], [], marker="o", ls="none", color=ORANGE, ms=4, label="Future measurements"),
                    Line2D([], [], color=BLUE, label="Forecast mean"),
                    Patch(facecolor=BLUE, alpha=0.17, label=band),
                ]
                fig, axes = _forecast_panels(
                    f"{dev.sample_id} · Forecast issued at {origin:.2f} h",
                    "Time relative to forecast origin (h)", labels, handles,
                )
                left = min(float(history[0]) if history.size else 0.0, -horizon * 0.04)
                failure = _device_failure(dev)
                for c, (ax, precursor) in enumerate(zip(axes, channels)):
                    mask_col = dev.mask_start + precursor
                    _measurements(ax, history, dev.raw_values[start:end, precursor],
                                  dev.features[start:end, mask_col] > 0.5, alpha=history_alpha)
                    _measurements(ax, future, raw_future[:, c], dev.features[future_grid, mask_col] > 0.5,
                                  color=ORANGE, size=7, alpha=future_alpha)
                    _uncertainty(ax, future, mu[:, c], lo[:, c], hi[:, c])
                    ax.axvline(0, color=INK, ls="--", lw=0.8)
                    if failure is not None and left <= failure - origin <= horizon:
                        _failure(ax, failure - origin)
                        if c == 0:
                            ax.text(failure - origin, 0.98, "Failure", ha="right", va="top",
                                    transform=ax.get_xaxis_transform(), fontsize=8)
                    _axis(ax, [left, horizon * 1.025])
                    ax.ticklabel_format(axis="y", useOffset=False)
                name = f"{device_dir.name}_anchor_{origin:.2f}h_fan_chart"
                _save(fig, device_dir, name, dpi, False)
