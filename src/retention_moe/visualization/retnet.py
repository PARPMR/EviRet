"""Diagnostics of the position and signed retention kernels in the evaluated model."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import default_collate

from retention_moe.data.retnet_dataset import FHMR_SCALES
from retention_moe.training.optimization import move_batch_to_device
from retention_moe.visualization.cfp_hi import (
    BLUE,
    DOUBLE_COLUMN,
    GREEN,
    ORANGE,
    _save,
    publication_style,
)
from retention_moe.visualization.xpos import plot_xpos_correlation_vs_distance


def _plot_xpos_kernel(block, length, output):
    plot_xpos_correlation_vs_distance(
        block.head_dim,
        max(1, length - 1),
        block.xpos.base,
        block.xpos.scale_base,
        save_path=output / "xpos_rope.png",
    )


@torch.no_grad()
def plot_encoder_kernels(model, batch, output):
    if getattr(model, "grouped", None) is None:
        layer = model.encoder.layers[0]
        tokens = model.enc_embedding(batch["x_enc"][:1], batch["x_mark_enc"][:1])
    else:
        layer = model.global_encoder.layers[0]
        context = {k: batch[k][:1] for k in ("lifetime_features",) if k in batch}
        tokens = model.grouped.global_tokens(batch["x_enc"][:1], batch["x_mark_enc"][:1], context)
    block = layer.retention
    x = layer.norm_ret(tokens)
    q, k = block.xpos(block._shape(block.q_proj(x)), block._shape(block.k_proj(x)))
    length = x.shape[1]
    idx = torch.linspace(0, length - 1, min(96, length), device=x.device).long()
    delta = idx[:, None] - torch.arange(length, device=x.device)
    distance = delta.clamp_min(0) if block.causal else delta.abs()
    rates = block._get_decay_rates(x.device, x.dtype)
    decay = torch.exp(-rates[:, None, None] * distance)
    if block.causal:
        decay = decay.masked_fill(delta < 0, 0)
    weights = (q[0, :, idx] @ k[0, :, idx].transpose(-1, -2)) * decay[:, :, idx]
    weights /= block.head_dim**0.5 * decay.sum(-1, keepdim=True).clamp_min(1)
    heads = sorted({0, block.n_heads - 1})
    data = weights[heads].cpu().numpy()
    tokens = idx.cpu().numpy()
    device = str(batch["sample_id"][0])
    anchor = float(batch["anchor_time_h"].flatten()[0])
    np.savez_compressed(
        output / "encoder_retention_kernel.npz",
        weights=data,
        token_indices=tokens,
        heads=heads,
        device_id=device,
        anchor_h=anchor,
    )
    with publication_style():
        _plot_xpos_kernel(block, length, output)
        fig, axes = plt.subplots(
            1, len(heads), squeeze=False, figsize=(7.06, 3.3), constrained_layout=True
        )
        limit = max(float(np.abs(data).max()), 1e-12)
        for ax, head, matrix in zip(axes[0], heads, data):
            image = ax.imshow(
                matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest"
            )
            ticks = np.unique(np.linspace(0, len(tokens) - 1, min(4, len(tokens)), dtype=int))
            ax.set_xticks(ticks, tokens[ticks])
            ax.set_yticks(ticks, tokens[ticks])
            ax.set(title=f"Head {head + 1}", xlabel="Key token", ylabel="Query token")
        fig.colorbar(image, ax=list(axes[0]), label="Signed kernel weight", shrink=0.8)
        fig.suptitle(f"Encoder layer 1  |  {device}  |  anchor {anchor:.1f} h")
        fig.savefig(output / "encoder_retention_kernel.png", dpi=600)
        plt.close(fig)


def plot_fhmr_coverage(preds, output):
    devices = list(dict.fromkeys(preds["sample_id"]))
    times = preds["anchor_time_h"].reshape(-1)
    ncols = min(3, len(devices))
    nrows = (len(devices) + ncols - 1) // ncols
    scales = preds.get("fhmr_scale_names", FHMR_SCALES)
    styles = {"base": ("Base", BLUE, ":"), "fine": ("Fine", BLUE, ":"),
              "medium": ("Medium", ORANGE, "--"), "full": ("Full history", GREEN, "-")}
    with publication_style(save_pdf=True):
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharey=True,
                                 figsize=(DOUBLE_COLUMN, 2.1 * nrows + 0.3), constrained_layout=True)
        for ax, device in zip(axes.flat, devices):
            indices = np.flatnonzero(preds["sample_id"] == device)
            indices = indices[np.argsort(times[indices])]
            spans = preds["fhmr_span_h"][indices]
            for values, scale in zip(spans.T, scales):
                label, color, style = styles[scale]
                ax.plot(times[indices], values, color=color, ls=style, label=label)
            ax.set(title=str(device))
            ax.grid(axis="y")
        for ax in list(axes.flat)[len(devices):]:
            ax.set_visible(False)
        axes[0, 0].legend(loc="upper left")
        fig.supxlabel("Anchor time (h)")
        fig.supylabel("History span (h)")
        _save(fig, output, "fhmr_coverage", dpi=600, show=False)


def retention_lag_mass(layer, tokens, queries=32):
    """Value-weighted contribution magnitudes before the first layer's output projection."""
    block = layer.retention
    x = layer.norm_ret(tokens)
    q, k = block.xpos(block._shape(block.q_proj(x)), block._shape(block.k_proj(x)))
    v = block._shape(block.v_proj(x))
    length = tokens.shape[1]
    rows = torch.arange(max(0, length - queries), length, device=x.device)
    lag = rows[:, None] - torch.arange(length, device=x.device)
    decay = torch.exp(-block._get_decay_rates(x.device, x.dtype)[:, None, None] * lag.clamp_min(0))
    decay = decay.masked_fill(lag < 0, 0)
    kernel = (q[0, :, rows] @ k[0].transpose(-1, -2)) * decay
    kernel /= block.head_dim**0.5 * decay.sum(-1, keepdim=True).clamp_min(1)
    magnitude = kernel.abs() * v[0].norm(dim=-1)[:, None, :]
    total = magnitude.sum(-1, keepdim=True)
    magnitude = magnitude / total.clamp_min(torch.finfo(magnitude.dtype).tiny)
    bands = x.new_zeros(block.n_heads, length)
    lag_index = lag.clamp_min(0).reshape(1, -1).expand(block.n_heads, -1)
    bands.scatter_add_(1, lag_index, magnitude.flatten(1))
    return bands / (total > 0).sum(1).clamp_min(1)


def _block_sensitivity(experiment, batch, tokens, reference):
    delta = []
    encoder = experiment.model.global_encoder
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    for block in positions.tensor_split(4):
        keep = ~torch.isin(positions, block)
        perturbed = tokens.clone()
        perturbed[:, block] = tokens[:, keep].mean(dim=1, keepdim=True)
        hook = encoder.register_forward_pre_hook(lambda _module, args: (perturbed, *args[1:]))
        try:
            estimate = experiment._forward_batch(batch, {})["dl_eol_h"].item()
        finally:
            hook.remove()
        delta.append(estimate - reference)
    return delta


@torch.no_grad()
def plot_retention_tokens(experiment, dataset, output):
    model = experiment.model
    layer = model.global_encoder.layers[0]
    groups = {}
    for row, (device, _) in enumerate(dataset.index):
        groups.setdefault(device, []).append(row)
    records, profiles, sensitivities = [], [], []
    for rows in groups.values():
        for stage, fraction in enumerate((0.1, 0.5, 0.9)):
            sample = dataset[rows[round(fraction * (len(rows) - 1))]]
            batch = move_batch_to_device(default_collate([sample]), experiment.device)
            batch = experiment._apply_input_feature_mask(batch)
            tokens = model.grouped.global_tokens(batch["x_enc"], batch["x_mark_enc"], batch)
            profile = retention_lag_mass(layer, tokens)
            reference = experiment._forward_batch(batch, {})["dl_eol_h"].item()
            records.append((sample["sample_id"], sample["anchor_index"].item(),
                            sample["anchor_time_h"].item(), stage, reference))
            profiles.append(profile.cpu().numpy())
            sensitivities.append(_block_sensitivity(experiment, batch, tokens, reference))

    mass = np.stack(profiles)
    delta = np.asarray(sensitivities)
    ids, anchor_indices, times, stages, references = map(np.asarray, zip(*records))
    # CFP-HI experiments use a uniform cycle grid with one retention token per bin.
    bin_h = experiment.split_info.get("fixed_bin_width_h")
    lag = np.arange(mass.shape[-1]) * (bin_h or 1)
    lag_unit = "h" if bin_h else "tokens"
    np.savez_compressed(output / "retention_token_profile.npz", sample_id=ids, anchor_index=anchor_indices,
                        anchor_h=times, stage=stages,
                        lag=lag, lag_unit=lag_unit, lag_mass=mass,
                        dl_eol_h=references, quarter_delta_eol_h=delta)
    with publication_style(save_pdf=True):
        fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.7), layout="constrained")
        for i, (name, color, style, marker) in enumerate(zip(
            ("Early", "Middle", "Late"), (BLUE, ORANGE, GREEN), ("-", "--", "-."), ("o", "s", "^"),
        )):
            stage = stages == i
            cumulative = mass[stage].cumsum(axis=-1)
            # Average devices first, so each head gets a single light trace.
            left.plot(lag, cumulative.mean(axis=0).T, color=color, alpha=0.17, lw=0.65)
            left.plot(lag, cumulative.mean(axis=(0, 1)), color=color, ls=style, lw=1.5, label=name)
            quartiles = np.quantile(np.abs(delta[stage]), (0.25, 0.5, 0.75), axis=0)
            right.errorbar(range(4), quartiles[1], yerr=np.diff(quartiles, axis=0), color=color,
                           ls=style, marker=marker, ms=3, capsize=2)
        left.set(title="(a) First-layer retention", xlabel=f"Key lag behind query ({lag_unit})",
                 ylabel="Cumulative contribution fraction", ylim=(0, 1.02))
        left.legend(loc="lower right")
        right.set(title="(b) Segment replacement", xlabel="Input segment (oldest to newest)",
                  ylabel=r"$|\Delta T_{\mathrm{DL}}|$ (h)", ylim=(0, None))
        right.set_xticks(range(4), ["1", "2", "3", "4"])
        for ax in (left, right):
            ax.grid(axis="y")
        _save(fig, output, "retention_token_profile", 600, False)
        _plot_xpos_kernel(layer.retention, mass.shape[-1], output)
