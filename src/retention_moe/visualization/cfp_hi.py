"""Publication figures for the CFP-HI report."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from retention_moe.cfp_hi.features import TrainableHIPriorNet
from retention_moe.cfp_hi.schema import RETNET_FEATURE_NAMES

SINGLE_COLUMN = 3.5
DOUBLE_COLUMN = 7.0625  # TPEL double-column width, in inches.
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#BC4D00", "#007B61", "#803D89"
INK, GRAY = "#202930", "#57636B"
HEALTHY, FAILED = "#E3F0F7", "#FBE8D7"
CHANNELS = [r"$V_{on}$", r"$V_F$", r"$V_{th}$", r"$R_{th}$"]
FAILURE = Line2D([], [], color=GRAY, linestyle=":", label="Observed failure")


_EXTRA_FORMATS = ContextVar("cfp_hi_formats", default=(False, False))


@contextmanager
def publication_style(save_pdf=False, save_tiff=False):
    token = _EXTRA_FORMATS.set((save_pdf, save_tiff))
    with mpl.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "medium",
            "axes.labelsize": 9,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRAY,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "lines.linewidth": 1.15,
            "grid.color": "#D8DFE5",
            "grid.linewidth": 0.55,
            "pdf.fonttype": 42,
        }
    ):
        try:
            yield
        finally:
            _EXTRA_FORMATS.reset(token)


def _save(fig, output_dir: Path, name: str, dpi: int, show: bool) -> None:
    try:
        fig.savefig(output_dir / f"{name}.png", dpi=dpi, facecolor="white")
        pdf, tiff = _EXTRA_FORMATS.get()
        if pdf:
            fig.savefig(output_dir / f"{name}.pdf", dpi=dpi, facecolor="white")
        if tiff:
            fig.savefig(output_dir / f"{name}.tiff", dpi=dpi, facecolor="white",
                        pil_kwargs={"compression": "tiff_lzw"})
        if show:
            plt.show()
    finally:
        plt.close(fig)


def _title(fig, title):
    fig.suptitle(title, fontsize=11, fontweight="semibold")


def _legend_row(fig, cell, handles):
    ax = fig.add_subplot(cell)
    ax.set_axis_off()
    ax.legend(handles=handles, loc="center", ncol=len(handles), columnspacing=1.2, handlelength=1.8)


def _line(name, color, style="-"):
    return Line2D([], [], color=color, linestyle=style, label=name)


def _axis(ax, time):
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    if time[-1] > time[0]:
        ax.set_xlim(time[0], time[-1])


def _failure(ax, failure_time):
    if failure_time is not None:
        ax.axvline(failure_time, color=GRAY, linestyle=":", linewidth=1, zorder=2)


def _pages(items, size, stem):
    for start in range(0, len(items), size):
        suffix = "" if start == 0 else f"_p{start // size + 1:02d}"
        yield items[start : start + size], stem + suffix


def _numpy(tensor):
    return tensor.detach().cpu().numpy().reshape(-1)


def _cohort(role):
    return "Device overview" if role == "all" else f"{role.title()} devices"


def _curve_page(title, rows, handles, cols=2):
    fig = plt.figure(figsize=(DOUBLE_COLUMN, 0.68 + rows * 1.65), layout="constrained")
    _title(fig, title)
    grid = fig.add_gridspec(rows + 1, cols, height_ratios=[0.26] + [1] * rows)
    _legend_row(fig, grid[0, :], handles)
    fig.supxlabel("Elapsed time (h)", fontsize=9)
    return fig, grid


def plot_loss(history, best_epoch, output_dir, dpi, show=False):
    fig = plt.figure(figsize=(SINGLE_COLUMN, 2.75), layout="constrained")
    _title(fig, "CFP-HI training")
    grid = fig.add_gridspec(2, 1, height_ratios=[0.2, 1])
    ax = fig.add_subplot(grid[1, 0])
    epochs = np.arange(1, len(history["train"]) + 1)
    ax.plot(epochs, history["train"], color=BLUE, label="Train")
    if history["val"]:
        ax.plot(epochs, history["val"], color=ORANGE, linestyle="--", label="Validation")
        ax.axvline(best_epoch, linestyle=":", color=GRAY, linewidth=1, label="Selected epoch")
    _axis(ax, epochs)
    ax.set(xlabel="Epoch", ylabel="Objective")
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    _legend_row(fig, grid[0, 0], ax.get_legend_handles_labels()[0])
    _save(fig, output_dir, "training_loss", dpi, show)


def plot_cfp_hi_curves(items, output_dir, role, dpi, show=False):
    """Separate pseudo-labels and learned outputs while preserving comparable axes."""
    for targets, stem, title in (
        (True, f"diag_{role}_target_construction", "CFP and HI pseudo-labels"),
        (False, f"trained_hi_{role}", "CFP and HI model outputs"),
    ):
        handles = [FAILURE]
        if targets:
            handles += [
                Patch(facecolor=HEALTHY, label="Healthy"),
                Patch(facecolor=FAILED, label="Failed"),
            ]
        for page, filename in _pages(items, 3, stem):
            fig, grid = _curve_page(f"{title}  |  {_cohort(role)}", len(page), handles)
            for row, (item, data) in enumerate(page, 1):
                t = data.events
                for col, quantity in enumerate(("CFP", "HI")):
                    ax = fig.add_subplot(grid[row, col])
                    if targets:
                        for mask, color in (
                            (item.healthy_mask, HEALTHY),
                            (item.failure_mask, FAILED),
                        ):
                            ax.fill_between(
                                t,
                                0,
                                1,
                                where=_numpy(mask).astype(bool),
                                transform=ax.get_xaxis_transform(),
                                color=color,
                                lw=0,
                            )
                        value = _numpy(item.target_cfp if col == 0 else item.target_hi)
                    else:
                        value = data.features[:, 6 + col]
                    ax.plot(t, value, color=(BLUE, ORANGE)[col], zorder=3)
                    _failure(ax, item.failure_time_h if item.event_observed else None)
                    _axis(ax, t)
                    ax.set_title(f"{item.name}  /  {quantity}", loc="left")
                    ax.set(ylim=(-0.05, 1.05), yticks=[0, 0.5, 1])
            _save(fig, output_dir, filename, dpi, show)


@torch.no_grad()
def trace_hi_state_dynamics(
    model: TrainableHIPriorNet,
    batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Re-run the CFP layer and explicitly trace the internal state-space variables.

    This function does not change model outputs or training behavior. It only
    exposes lambda, rho, z_prior and update terms for visualization.
    """
    model.eval()

    cfp = model.cfp_layer(
        x_norm=batch["x_norm"],
        u_von=batch["u_von"],
        u_rth=batch["u_rth"],
        mask=batch["mask"],
        age=batch["age"],
    )

    cfp_obs = cfp["cfp_obs"]
    delta_t = batch["delta_t"]
    mask = batch["mask"]
    age = batch["age"]

    if cfp_obs.ndim != 3 or cfp_obs.shape[-1] != 1:
        raise ValueError("cfp_obs must have shape [B, L, 1].")
    if delta_t.shape != cfp_obs.shape:
        raise ValueError("delta_t must have shape [B, L, 1].")

    B, L, _ = cfp_obs.shape
    device = cfp_obs.device
    dtype = cfp_obs.dtype
    min_delta_t = float(getattr(model.state_layer, "min_delta_t", 1e-6))

    z = torch.zeros(B, 1, device=device, dtype=dtype)
    mean_mask = mask.mean(dim=-1, keepdim=True)
    mean_age = age.mean(dim=-1, keepdim=True)

    z_prior_seq: List[torch.Tensor] = []
    hi_seq: List[torch.Tensor] = []
    lambda_seq: List[torch.Tensor] = []
    rho_seq: List[torch.Tensor] = []
    update_seq: List[torch.Tensor] = []

    for k in range(L):
        o_k = cfp_obs[:, k, :]
        dt_k = torch.clamp(delta_t[:, k, :], min=min_delta_t)

        rate_context = torch.cat(
            [
                z,
                o_k,
                dt_k,
                mean_mask[:, k, :],
                mean_age[:, k, :],
            ],
            dim=-1,
        )
        lam = F.softplus(model.state_layer.rate_net(rate_context))
        z_prior = 1.0 - (1.0 - z) * torch.exp(-lam * dt_k)

        update_context = torch.cat(
            [
                z_prior,
                o_k,
                dt_k,
                mean_mask[:, k, :],
                mean_age[:, k, :],
            ],
            dim=-1,
        )
        rho = torch.sigmoid(model.state_layer.update_net(update_context))
        update = rho * F.relu(o_k - z_prior)
        z_new = torch.clamp(z_prior + update, 0.0, 1.0)

        z_prior_seq.append(z_prior.unsqueeze(1))
        hi_seq.append(z_new.unsqueeze(1))
        lambda_seq.append(lam.unsqueeze(1))
        rho_seq.append(rho.unsqueeze(1))
        update_seq.append(update.unsqueeze(1))

        z = z_new

    hi = torch.cat(hi_seq, dim=1)
    z_prior = torch.cat(z_prior_seq, dim=1)
    lam = torch.cat(lambda_seq, dim=1)
    rho = torch.cat(rho_seq, dim=1)
    update = torch.cat(update_seq, dim=1)

    return {
        "e_von": cfp["e_von"],
        "e_rth": cfp["e_rth"],
        "e_vf": cfp["e_vf"],
        "e_vth": cfp["e_vth"],
        "hi": hi,
        "z_prior": z_prior,
        "lambda": lam,
        "rho": rho,
        "state_update": update,
    }


def plot_evidence_and_dynamics(items, traces, target_builder, output_dir, role, dpi, show=False):
    for page, filename in _pages(items, 3, f"diag_{role}_cfp_evidence_components"):
        handles = [
            _line(CHANNELS[0], BLUE),
            _line(CHANNELS[3], ORANGE, "--"),
            _line(CHANNELS[1], GREEN, "-."),
            _line(CHANNELS[2], PURPLE, ":"),
            FAILURE,
        ]
        fig, grid = _curve_page(f"CFP evidence  |  {_cohort(role)}", len(page), handles, cols=3)
        for row, (item, data) in enumerate(page, 1):
            roles = target_builder.roles or ("strong", "weak", "weak", "strong")
            inputs = [item.u_von, item.x_norm[:, 1].abs(), item.x_norm[:, 2].abs(), item.u_rth]
            colors = (BLUE, GREEN, PURPLE, ORANGE)
            styles = ("-", "-.", ":", "--")
            strong = [i for i, role in enumerate(roles) if role == "strong"]
            prior = [_numpy(target_builder.bounded_phi(inputs[i])) for i in strong]
            trace = traces[item.name]
            for col, (values, caption, colors, styles) in enumerate((
                (prior, "Target evidence", [colors[i] for i in strong], [styles[i] for i in strong]),
                ([trace["e_von"], trace["e_rth"]], "Von / Rth", (BLUE, ORANGE), ("-", "--")),
                ([trace["e_vf"], trace["e_vth"]], "VF / Vth", (GREEN, PURPLE), ("-.", ":")),
            )):
                ax = fig.add_subplot(grid[row, col])
                for value, color, style in zip(values, colors, styles):
                    ax.plot(data.events, value, color=color, linestyle=style, linewidth=0.9)
                _failure(ax, item.failure_time_h if item.event_observed else None)
                _axis(ax, data.events)
                ax.set_title(f"{item.name}  /  {caption}", loc="left")
                ax.set(ylim=(-0.05, 1.05), yticks=[0, 0.5, 1])
        _save(fig, output_dir, filename, dpi, show)

    panels = [
        ("State", (("z_prior", GRAY, "--"), ("hi", BLUE, "-"))),
        ("State correction", (("state_update", ORANGE, "-"),)),
        (r"Transition rate $\lambda$", (("lambda", BLUE, "-"),)),
        (r"Update weight $\rho$", (("rho", GREEN, "-"),)),
    ]
    for page, filename in _pages(items, 2, f"diag_{role}_hi_state_dynamics"):
        fig, grid = _curve_page(
            f"HI state dynamics  |  {_cohort(role)}",
            2 * len(page),
            [_line("Prior state", GRAY, "--"), _line("HI", BLUE), FAILURE],
        )
        for row, (item, data) in enumerate(page):
            for idx, (caption, curves) in enumerate(panels):
                ax = fig.add_subplot(grid[1 + 2 * row + idx // 2, idx % 2])
                for key, color, style in curves:
                    ax.plot(data.events, traces[item.name][key], color=color, linestyle=style)
                _failure(ax, item.failure_time_h if item.event_observed else None)
                _axis(ax, data.events)
                ax.set_title(f"{item.name}  /  {caption}", loc="left")
        _save(fig, output_dir, filename, dpi, show)


def _time_edges(time):
    if len(time) == 1:
        return np.array([time[0] - 0.5, time[0] + 0.5])
    return np.r_[time[0], time[:-1] + np.diff(time) / 2, time[-1]]


def _observation_quality(data, time_scale):
    mask, age = data.features[:, 10:14], data.features[:, 14:18]
    reliability = mask + (1.0 - mask) * np.exp(-np.maximum(age, 0))
    return mask, age * time_scale, reliability


def observation_norms(devices, time_scale):
    quality = [_observation_quality(data, time_scale) for data in devices]
    max_age = max(np.max(age) for _, age, _ in quality)
    min_weight = min(np.min(weight) for _, _, weight in quality)
    return Normalize(0, max_age or 1), Normalize(min_weight if min_weight < 1 else 0.99, 1)


def plot_observation_quality(items, output_dir, role, norms, time_scale, dpi, show=False):
    """Use physical time and one comparable color scale per metric."""
    cmaps = (ListedColormap(["#E9EEF2", "#23658A"]), "magma_r", "cividis")
    scales = (BoundaryNorm([-0.5, 0.5, 1.5], 2), *norms)
    for page, filename in _pages(items, 2, f"diag_{role}_observation_quality"):
        fig, axes = plt.subplots(
            len(page),
            3,
            squeeze=False,
            layout="constrained",
            figsize=(DOUBLE_COLUMN, 1.45 + 1.46 * len(page)),
        )
        _title(fig, f"Observation quality  |  {_cohort(role)}")
        for row, (_, data) in enumerate(page):
            edges = _time_edges(data.events.astype(float))
            for col, (arr, cmap, scale) in enumerate(
                zip(
                    _observation_quality(data, time_scale),
                    cmaps,
                    scales,
                )
            ):
                ax = axes[row, col]
                ax.pcolormesh(
                    edges,
                    np.arange(5),
                    arr.T,
                    cmap=cmap,
                    norm=scale,
                    shading="flat",
                    rasterized=True,
                )
                ax.set(ylim=(4, 0), xlim=(edges[0], edges[-1]), yticks=np.arange(4) + 0.5)
                ax.set_yticklabels(CHANNELS if col == 0 else [""] * 4)
                ax.tick_params(axis="y", length=0)
                ax.xaxis.set_major_locator(MaxNLocator(4))
                if row == 0:
                    ax.set_title(("Observation mask", "Observation age", "Reliability")[col])
                if col == 0:
                    ax.set_ylabel(data.sample_id)
                if row == len(page) - 1:
                    ax.set_xlabel("Elapsed time (h)")
        for col, (label, cmap, scale) in enumerate(
            zip(
                ("", "Age (h)", "Reliability weight"),
                cmaps,
                scales,
            )
        ):
            bar = fig.colorbar(
                mpl.cm.ScalarMappable(norm=scale, cmap=cmap),
                ax=axes[:, col],
                orientation="horizontal",
                aspect=22,
                fraction=0.11,
                pad=0.075,
            )
            bar.set_label(label)
            if col == 0:
                bar.set_ticks([0, 1], labels=["Carried", "Observed"])
            else:
                bar.set_ticks(np.linspace(scale.vmin, scale.vmax, 3))
                bar.formatter = FormatStrFormatter("%.1f" if col == 1 else "%.3f")
        _save(fig, output_dir, filename, dpi, show)


def plot_feature_profiles(data, output_dir, dpi, show=False):
    """Plot the exported columns on individual native-scale axes."""
    for stem, caption, columns, ncols in (
        ("signals", "Normalized signals and learned states", [*range(10), *range(19, data.features.shape[1])], 2),
        ("sampling", "Observation masks and timing", range(10, 19), 3),
    ):
        rows = (len(columns) + ncols - 1) // ncols
        fig, axes = plt.subplots(
            rows,
            ncols,
            squeeze=False,
            figsize=(DOUBLE_COLUMN, 0.5 + 1.25 * rows),
            layout="constrained",
        )
        _title(fig, f"{data.sample_id} ({data.split_role})  |  {caption}")
        for ax, col in zip(axes.flat, columns):
            value = data.features[:, col]
            if 10 <= col < 14:
                ax.step(data.events, value, where="post", color=GREEN, linewidth=0.8)
            else:
                ax.plot(data.events, value, color=BLUE if col < 4 else ORANGE)
            _failure(ax, data.failure_time_h if data.event_observed_device else None)
            _axis(ax, data.events)
            if 10 <= col < 14:
                ax.set(ylim=(-0.12, 1.12), yticks=[0, 1])
            name = RETNET_FEATURE_NAMES[col]
            if name == "HI_rate":
                # The first point uses the model's clamped zero interval.
                ax.set_yscale("symlog", linthresh=1)
                ax.set_ylim(bottom=0)
                ax.yaxis.get_major_locator().set_params(numticks=4)
                name += " (symlog)"
            else:
                ax.ticklabel_format(
                    axis="y", style="sci", scilimits=(-2, 3), useMathText=True, useOffset=False
                )
            ax.set_title(name, loc="left")
        for ax in axes.flat[len(columns) :]:
            ax.set_axis_off()
        fig.supxlabel("Elapsed time (h)", fontsize=9)
        _save(fig, output_dir, f"{data.path.stem.removesuffix('_hi_prior')}_{stem}", dpi, show)


def plot_association_matrix(
    matrix, output_dir, role, count, horizon_h, landmark_h, dpi, show=False
):
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN, 6.25), layout="constrained")
    _title(fig, f"Feature–target associations  |  {_cohort(role)} (N = {count})")
    labels = [
        "RUL within\ndevice",
        f"RUL at\n{landmark_h:g} h",
        *[r"$\Delta$" + name + f"\n{horizon_h:g} h" for name in CHANNELS],
    ]
    cmap = mpl.colormaps["RdBu_r"].with_extremes(bad="#EAEDEF")
    img = ax.imshow(matrix, vmin=-1, vmax=1, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set_yticks(np.arange(len(matrix)), RETNET_FEATURE_NAMES[:len(matrix)])
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.tick_params(axis="both", length=0, pad=5)
    ax.xaxis.tick_top()
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            label = (
                f"{(round(float(value), 2) + 0.0):.2f}".replace("-", "−")
                if np.isfinite(value)
                else "NA"
            )
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if abs(value) >= 0.60 else INK,
            )
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(matrix), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.55)
    ax.tick_params(which="minor", length=0)
    bar = fig.colorbar(
        img, ax=ax, pad=0.025, fraction=0.045, shrink=0.85, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    bar.set_label(r"Spearman $\rho$")
    fig.supxlabel(
        "Within-device and trajectory coefficients are medians across devices.", fontsize=8.5
    )
    _save(fig, output_dir, f"feature_associations_{role}", dpi, show)
