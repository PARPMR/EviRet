from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from retention_moe.visualization.forecast_figures import (
    plot_anchor_fan_charts as plot_anchor_fan_charts,
)
from retention_moe.visualization.forecast_figures import (
    plot_device_forecast_overview as plot_device_forecast_overview,
)
from retention_moe.visualization.forecast_utils import (
    _as_1d,
    _axis_limits,
    _get_sample_ids,
    _rul_metrics,
    _select_anchor_indices,
    _unique_ordered,
    calibrated_raw_bounds,
    inverse_norm_interval,
)
from retention_moe.visualization.reliability import (
    plot_reliability_curves_plus as plot_reliability_curves_plus,
)


# ---------------------------------------------------------
# loss parts ratio plot
# ---------------------------------------------------------
def plot_loss_curves(history: Dict[str, List[float]], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for key in ["train", "val"]:
        if key in history and len(history[key]) > 0:
            ax.plot(np.arange(1, len(history[key]) + 1), history[key], label=key)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training / validation loss")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curves.png", dpi=600)
    plt.close(fig)


def plot_loss_parts_curves(history: Dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    part_keys = ["w_traj", "w_rul", "w_quantile", "w_survival", "w_weibull", "moe"]

    for split in ["train_parts", "val_parts"]:
        if split not in history or len(history[split]) == 0:
            continue

        fig, ax = plt.subplots(figsize=(9, 5))
        epochs = np.arange(1, len(history[split]) + 1)

        for key in part_keys:
            values = [ep.get(key, 0.0) for ep in history[split]]
            ax.plot(epochs, values, label=key)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weighted loss")
        ax.set_title(f"{split} weighted loss parts")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{split}_weighted_loss_parts.png", dpi=600)
        plt.close(fig)


def plot_loss_parts_ratio(history: Dict, output_dir: str | Path, split: str = "train") -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    key_name = f"{split}_parts"
    if key_name not in history or len(history[key_name]) == 0:
        return

    signed_keys = ["w_traj", "w_rul", "w_quantile", "w_survival", "w_weibull", "moe"]
    abs_keys = ["abs_w_traj", "abs_w_rul", "abs_w_quantile", "abs_w_survival", "abs_w_weibull", "abs_moe"]
    labels = ["traj", "rul", "quantile", "survival", "weibull", "moe"]
    epochs = np.arange(1, len(history[key_name]) + 1)

    # Prefer explicitly saved abs_w_*. If absent, compute abs(w_*) here.
    has_abs = all(abs_keys[0] in ep for ep in history[key_name])
    if has_abs:
        arr = np.array(
            [[float(ep.get(k, 0.0)) for k in abs_keys] for ep in history[key_name]],
            dtype=float,
        )
    else:
        arr_signed = np.array(
            [[float(ep.get(k, 0.0)) for k in signed_keys] for ep in history[key_name]],
            dtype=float,
        )
        arr = np.abs(arr_signed)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    denom = arr.sum(axis=1, keepdims=True)
    valid = denom[:, 0] > 1e-12
    ratio = np.zeros_like(arr)
    ratio[valid] = arr[valid] / denom[valid]

    # arr = np.array([[ep.get(k, 0.0) for k in part_keys] for ep in history[key_name]], dtype=float)
    # denom = np.clip(arr.sum(axis=1, keepdims=True), 1e-12, None)
    # ratio = arr / denom

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(epochs, ratio.T, labels=labels, alpha=0.85)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss contribution ratio")
    ax.set_title(f"{split} weighted loss ratio")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / f"{split}_weighted_loss_ratio.png", dpi=600)
    plt.close(fig)


# ---------------------------------------------------------
# trajectory plot
# ---------------------------------------------------------
def plot_forecast_examples(
        preds: Dict[str, np.ndarray], 
        output_dir: str | Path, 
        max_examples: int = 4,
        *,
        dpi: int = 600,
    ) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = preds["y_future"]
    y_pred = preds["forecast_mu"]
    n = min(max_examples, y_true.shape[0])
    c_out = y_true.shape[-1]

    fig, axes = plt.subplots(n, c_out, figsize=(4.0 * c_out, 2.8 * n), squeeze=False)
    for i in range(n):
        for c in range(c_out):
            ax = axes[i, c]
            ax.plot(y_true[i, :, c], label="true")
            ax.plot(y_pred[i, :, c], label="pred")
            ax.set_title(f"Example {i + 1}, channel {c}")
            ax.grid(True)
            if i == 0 and c == 0:
                ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "forecast_examples.png", dpi=dpi)
    plt.close(fig)


def plot_forecast_examples_raw(
    preds: Dict[str, np.ndarray],
    output_dir: str | Path,
    max_examples: int = 4,
    channel_names: tuple[str, ...] = ("Von", "VF", "Vth", "Rth"),
    *,
    dpi: int = 600,
) -> None:
    """
    Modified plot_forecast_examples
    Plot forecast examples in raw space, with uncertainty intervals.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required = [
        "raw_future",
        "forecast_mu",
        "forecast_logvar",
        "norm_offset",
        "norm_scale",
        "norm_scale_abs",
    ]
    if any(k not in preds for k in required):
        return

    y_true = preds["raw_future"]
    mu_raw, lower, upper, _ = inverse_norm_interval(
        preds["forecast_mu"],
        preds["forecast_logvar"],
        preds["norm_offset"],
        preds["norm_scale"],
        preds["norm_scale_abs"],
    )
    calibrated = "forecast_lower_calibrated" in preds
    if calibrated:
        lower, upper = calibrated_raw_bounds(preds)
    n = min(max_examples, y_true.shape[0])
    c_out = y_true.shape[-1]

    fig, axes = plt.subplots(n, c_out, figsize=(4.2 * c_out, 2.8 * n), squeeze=False)
    for i in range(n):
        x = np.arange(y_true.shape[1])
        for c in range(c_out):
            ax = axes[i, c]
            ax.plot(x, y_true[i, :, c], label="true", linewidth=1.4)
            ax.plot(x, mu_raw[i, :, c], label="pred μ", linewidth=1.4)
            ax.fill_between(
                x,
                lower[i, :, c],
                upper[i, :, c],
                alpha=0.2,
                label=("Calibrated 95% interval" if calibrated else "Raw 95% interval") if i == 0 and c == 0 else None,
            )
            name = channel_names[c] if c < len(channel_names) else f"ch{c}"
            ax.set_title(f"Example {i + 1}, {name}")
            ax.grid(True)
            if i == 0 and c == 0:
                ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "forecast_examples_raw_uncertainty.png", dpi=dpi)
    plt.close(fig)


def _safe_model_name(name: str) -> str:
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace(" ", "_")
    )


def export_device_forecast_overview_data(
    preds: Dict[str, np.ndarray],
    dataset,
    output_dir: str | Path,
    model_name: str,
    channel_names: tuple[str, ...] = ("Von", "VF", "Vth", "Rth"),
    z: float = 1.96,
    max_devices: Optional[int] = None,
) -> None:
    """
    Export device-level aggregated trajectory predictions.

    Save the historical aggregate format for cross-model comparison scripts.

    Saved files
    -----------
    output_dir / model_name / device_npz / {sample_id}.npz
        One file per device.

    output_dir / model_name / all_devices_forecast_overview.npz
        Object-array container for all devices.

    output_dir / model_name / manifest.json
        Lightweight metadata.
    """
    output_dir = Path(output_dir)
    model_dir = output_dir / _safe_model_name(model_name)
    device_dir = model_dir / "device_npz"
    device_dir.mkdir(parents=True, exist_ok=True)

    if "sample_id" not in preds:
        print("Device trajectory export skipped: missing key 'sample_id'.")
        return

    records = []
    plotted = 0

    for dev in dataset.devices:
        if max_devices is not None and plotted >= max_devices:
            break

        sample_id = str(dev.sample_id)
        agg = _aggregate_device_predictions(sample_id, preds)
        if agg is None:
            continue

        full_time = np.asarray(dev.events, dtype=np.float32)
        full_raw = np.asarray(dev.raw_values, dtype=np.float32)

        pred_mu = np.asarray(agg["pred_mu"], dtype=np.float32)
        pred_std = np.asarray(agg["pred_std"], dtype=np.float32)
        pred_time = np.asarray(agg["time"], dtype=np.float32)

        pred_lower = pred_mu - float(z) * pred_std
        pred_upper = pred_mu + float(z) * pred_std

        failure_time_h = getattr(dev, "failure_time_h", np.nan)
        if failure_time_h is None:
            failure_time_h = np.nan

        safe_id = _safe_model_name(sample_id)

        np.savez_compressed(
            device_dir / f"{safe_id}.npz",
            model_name=np.asarray(model_name),
            sample_id=np.asarray(sample_id),
            channel_names=np.asarray(channel_names),

            # complete raw trajectory from dataset
            full_time=full_time,                    # [T]
            full_raw=full_raw,                      # [T, C]

            # prediction-covered aggregated region
            pred_indices=np.asarray(agg["indices"], dtype=np.int64),  # [M]
            pred_time=pred_time,                    # [M]
            pred_count=np.asarray(agg["count"], dtype=np.float32),    # [M]
            true_agg=np.asarray(agg["true"], dtype=np.float32),       # [M, C]
            pred_mu=pred_mu,                        # [M, C]
            pred_std=pred_std,                      # [M, C]
            pred_lower=pred_lower,                  # [M, C]
            pred_upper=pred_upper,                  # [M, C]

            failure_time_h=np.asarray(float(failure_time_h), dtype=np.float32),
        )

        records.append(
            {
                "model_name": model_name,
                "sample_id": sample_id,
                "channel_names": list(channel_names),
                "full_time": full_time,
                "full_raw": full_raw,
                "pred_indices": np.asarray(agg["indices"], dtype=np.int64),
                "pred_time": pred_time,
                "pred_count": np.asarray(agg["count"], dtype=np.float32),
                "true_agg": np.asarray(agg["true"], dtype=np.float32),
                "pred_mu": pred_mu,
                "pred_std": pred_std,
                "pred_lower": pred_lower,
                "pred_upper": pred_upper,
                "failure_time_h": float(failure_time_h),
            }
        )

        plotted += 1

    if len(records) == 0:
        print("Device trajectory export skipped: no valid device aggregation.")
        return

    np.savez_compressed(
        model_dir / "all_devices_forecast_overview.npz",
        records=np.asarray(records, dtype=object),
        model_name=np.asarray(model_name),
        channel_names=np.asarray(channel_names),
    )

    manifest = {
        "model_name": model_name,
        "num_devices": len(records),
        "channel_names": list(channel_names),
        "z": float(z),
        "description": (
            "Device-level aggregated trajectory prediction export. "
            "full_time/full_raw are original device trajectories. "
            "pred_time/pred_mu/pred_std are aggregated predictions over sliding windows."
        ),
        "device_files": [
            f"device_npz/{_safe_model_name(str(r['sample_id']))}.npz"
            for r in records
        ],
    }

    with open(model_dir / "manifest.json", "w", encoding="utf-8") as f:
        import json
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        

def _aggregate_device_predictions(
    sample_id: str,
    preds: Dict[str, np.ndarray],
):
    mask = preds["sample_id"] == sample_id
    if not np.any(mask):
        return None

    future_indices = preds["future_indices"][mask]       # [N, pred_len]
    future_events = preds["future_events"][mask]         # [N, pred_len]
    raw_true = preds["raw_future"][mask]                 # [N, pred_len, C]

    mu_raw, _, _, std_raw = inverse_norm_interval(
        preds["forecast_mu"][mask],
        preds["forecast_logvar"][mask],
        preds["norm_offset"][mask],
        preds["norm_scale"][mask],
        preds["norm_scale_abs"][mask],
    )

    N, P, C = mu_raw.shape

    # Welford algorithm
    store = {}
    for n in range(N):
        for p in range(P):
            idx = int(future_indices[n, p])
            if idx not in store:
                store[idx] = {
                    "time": float(future_events[n, p]),
                    "count": 0,
                    "sum_mu": np.zeros(C, dtype=np.float64),
                    "sum_m2": np.zeros(C, dtype=np.float64),
                    "sum_true": np.zeros(C, dtype=np.float64),
                }

            store[idx]["count"] += 1
            store[idx]["sum_mu"] += mu_raw[n, p]
            store[idx]["sum_m2"] += std_raw[n, p] ** 2 + mu_raw[n, p] ** 2
            store[idx]["sum_true"] += raw_true[n, p]

    keys = np.array(sorted(store.keys()), dtype=np.int64)
    time = np.array([store[k]["time"] for k in keys], dtype=np.float32)
    count = np.array([store[k]["count"] for k in keys], dtype=np.float32)

    pred_mu = np.stack([store[k]["sum_mu"] / store[k]["count"] for k in keys], axis=0)
    pred_m2 = np.stack([store[k]["sum_m2"] / store[k]["count"] for k in keys], axis=0)
    true = np.stack([store[k]["sum_true"] / store[k]["count"] for k in keys], axis=0)

    pred_var = np.maximum(pred_m2 - pred_mu ** 2, 0.0)  # Var(X) = E[X²] - (E[X])²
    pred_std = np.sqrt(pred_var)

    return {
        "indices": keys,
        "time": time,
        "count": count,
        "true": true,   # [count, C]
        "pred_mu": pred_mu,
        "pred_std": pred_std,
    }


# ---------------------------------------------------------
# RUL scatter plot
# ---------------------------------------------------------
def plot_rul_scatter(preds: Dict[str, np.ndarray], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    valid = preds["rul_valid"].reshape(-1) > 0.5
    if not np.any(valid):
        return

    y = preds["rul"].reshape(-1)[valid]
    mu = preds["rul_mu"].reshape(-1)[valid]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, mu, s=20, alpha=0.75)
    lo = float(min(y.min(), mu.min()))
    hi = float(max(y.max(), mu.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0)
    ax.set_xlabel("True RUL")
    ax.set_ylabel("Predicted RUL mean")
    ax.set_title("RUL prediction")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / "rul_scatter.png", dpi=600)
    plt.close(fig)


def plot_rul_scatter_plus(
    preds: Dict[str, np.ndarray],
    output_dir: str | Path,
    max_devices: Optional[int] = None,
    max_points_per_device: Optional[int] = None,
    *,
    dpi: int = 600,
) -> None:
    """
    Plot RUL prediction scatter by device.

    Each subplot is one device.
    Point color indicates anchor_time_h.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required = ["rul", "rul_mu", "rul_valid", "anchor_time_h"]
    if any(k not in preds for k in required):
        return

    y_all = _as_1d(preds["rul"])
    pred_all = _as_1d(preds["rul_mu"])
    valid_all = _as_1d(preds["rul_valid"]) > 0.5
    anchor_all = _as_1d(preds["anchor_time_h"])
    sample_ids = _get_sample_ids(preds, len(y_all))

    valid = (valid_all & np.isfinite(y_all) & np.isfinite(pred_all) & np.isfinite(anchor_all))
    if not np.any(valid):
        return

    y_all = y_all[valid]
    pred_all = pred_all[valid]
    anchor_all = anchor_all[valid]
    sample_ids = sample_ids[valid]

    devices = _unique_ordered(sample_ids)
    if max_devices is not None:
        devices = devices[:max_devices]

    if len(devices) == 0:
        return

    lo, hi = _axis_limits(y_all, pred_all)

    cmin, cmax = float(anchor_all.min()), float(anchor_all.max())
    if abs(cmax - cmin) < 1e-12:
        cmax = cmin + 1.0

    n_cols = min(3, len(devices))
    n_rows = math.ceil(len(devices) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.0 * n_cols, 4.6 * n_rows), squeeze=False)
    last_scatter = None
    for i, dev_id in enumerate(devices):
        ax = axes[i // n_cols][i % n_cols]

        dev_mask = sample_ids == dev_id
        dev_indices = np.where(dev_mask)[0]

        selected_local = _select_anchor_indices(anchor_all[dev_indices], max_points_per_device)
        selected = dev_indices[selected_local]

        y = y_all[selected]
        pred = pred_all[selected]
        anchor = anchor_all[selected]

        mae, rmse = _rul_metrics(y, pred)

        last_scatter = ax.scatter(
            y, pred, c=anchor, cmap="viridis", vmin=cmin, vmax=cmax,
            s=28, alpha=0.85, edgecolors="none",
        )
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0)  # 参考线
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)

        ax.set_title(
            f"{dev_id}\n"
            f"N={len(y)}, MAE={mae:.2f} h, RMSE={rmse:.2f} h"
        )
        ax.set_xlabel("True RUL [h]")
        ax.set_ylabel("Predicted RUL mean [h]")

    for j in range(len(devices), n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    if last_scatter is not None:
        cbar = fig.colorbar(last_scatter, ax=axes.ravel().tolist(), shrink=0.92, pad=0.015)
        cbar.set_label("Anchor time [h]")

    fig.suptitle("RUL prediction by device", fontsize=16)
    fig.savefig(output_dir / "rul_scatter_by_device.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------
# Reliability and survival curves
# ---------------------------------------------------------
def plot_reliability_curves(preds: Dict[str, np.ndarray], output_dir: str | Path, max_examples: int = 6) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    survival = preds["survival"]
    cdf = preds["failure_cdf"]
    n = min(max_examples, survival.shape[0])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i in range(n):
        axes[0].plot(survival[i], alpha=0.8)
        axes[1].plot(cdf[i], alpha=0.8)
    axes[0].set_title("Predicted survival curves")
    axes[0].set_xlabel("Hazard bin")
    axes[0].set_ylabel("Survival probability")
    axes[1].set_title("Predicted failure CDF curves")
    axes[1].set_xlabel("Hazard bin")
    axes[1].set_ylabel("Cumulative failure probability")
    for ax in axes:
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / "reliability_curves.png", dpi=600)
    plt.close(fig)


# ---------------------------------------------------------
# Parameter histogram
# ---------------------------------------------------------
def plot_parameter_histogram(model: torch.nn.Module, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vals = []
    for _, p in model.named_parameters():
        if p.requires_grad and p.ndim > 1:
            arr = p.detach().float().cpu().numpy().reshape(-1)
            if arr.size > 0:
                vals.append(arr)
    if not vals:
        return

    vals = np.concatenate(vals)
    if vals.size > 300000:
        rng = np.random.default_rng(42)
        vals = rng.choice(vals, size=300000, replace=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(vals, bins=80)
    ax.set_title("Trainable weight distribution")
    ax.set_xlabel("Parameter value")
    ax.set_ylabel("Count")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / "parameter_histogram.png", dpi=600)
    plt.close(fig)


# ---------------------------------------------------------
# MoE router heatmap
# ---------------------------------------------------------
def plot_router_usage(
    outputs: Dict[str, torch.Tensor], 
    output_dir: str | Path
) -> None:
    """
    RetNet itself does not necessarily expose a softmax attention matrix.
    This function visualizes MoE router probabilities as an attention-like
    expert allocation map when available.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    router_list = []
    for aux_key in ["encoder_aux", "decoder_aux"]:
        aux = outputs.get(aux_key, None)
        if isinstance(aux, dict) and "router_probs" in aux:
            for rp in aux["router_probs"]:
                if torch.is_tensor(rp):
                    router_list.append(rp.detach().float().cpu())

    if not router_list:
        return

    # 只取第一个窗口的路由概率
    # rp = router_list[0]  # [B, L, E]
    # usage = rp.mean(dim=(0, 1)).numpy()

    # 全部 MoE 层汇总
    all_usage = []
    for rp in router_list:
        all_usage.append(rp.mean(dim=(0, 1)).numpy())  # [E]
    usage = np.stack(all_usage, axis=0).mean(axis=0)   # [E]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(np.arange(len(usage)), usage)
    ax.set_xlabel("Expert index")
    ax.set_ylabel("Mean router probability")
    ax.set_title("MoE expert usage")
    ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(output_dir / "moe_expert_usage.png", dpi=600)
    plt.close(fig)

    heat = rp.mean(dim=0).numpy()  # [L, E]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(heat.T, aspect="auto", origin="lower")
    fig.colorbar(im, ax=ax, label="Router probability")
    ax.set_xlabel("Token index")
    ax.set_ylabel("Expert index")
    ax.set_title("MoE router heatmap")
    fig.tight_layout()
    fig.savefig(output_dir / "moe_router_heatmap.png", dpi=600)
    plt.close(fig)


def plot_router_usage_plus(outputs: Dict[str, torch.Tensor], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    enc_list = []
    dec_list = []

    enc_aux = outputs.get("encoder_aux", None)
    if isinstance(enc_aux, dict) and "router_probs" in enc_aux:
        for rp in enc_aux["router_probs"]:
            if torch.is_tensor(rp):
                enc_list.append(rp.detach().float().cpu())

    dec_aux = outputs.get("decoder_aux", None)
    if isinstance(dec_aux, dict) and "router_probs" in dec_aux:
        for rp in dec_aux["router_probs"]:
            if torch.is_tensor(rp):
                dec_list.append(rp.detach().float().cpu())

    def _plot_group(router_list, prefix):
        if not router_list:
            return

        # usage: all layers aggregated
        usage = np.stack([rp.mean(dim=(0, 1)).numpy() for rp in router_list], axis=0).mean(axis=0)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(np.arange(len(usage)), usage)
        ax.set_xlabel("Expert index")
        ax.set_ylabel("Mean router probability")
        ax.set_title(f"{prefix} MoE expert usage")
        ax.grid(True, axis="y")
        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix}_moe_expert_usage.png", dpi=600)
        plt.close(fig)

        # heatmap: plot each layer separately
        for i, rp in enumerate(router_list):
            heat = rp.mean(dim=0).numpy()   # [L, E]
            fig, ax = plt.subplots(figsize=(8, 4.5))
            im = ax.imshow(heat.T, aspect="auto", origin="lower")
            fig.colorbar(im, ax=ax, label="Router probability")
            ax.set_xlabel("Token index")
            ax.set_ylabel("Expert index")
            ax.set_title(f"{prefix} MoE router heatmap - layer {i}")
            fig.tight_layout()
            fig.savefig(output_dir / f"{prefix}_moe_router_heatmap_layer{i}.png", dpi=600)
            plt.close(fig)

    _plot_group(enc_list, "encoder")
    _plot_group(dec_list, "decoder")


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Return device-level mean and percentile bootstrap 95% CI."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if values.size == 1 or samples <= 0:
        return mean, mean, mean
    draw_indices = rng.integers(0, values.size, size=(samples, values.size))
    boot_means = values[draw_indices].mean(axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(low), float(high)


def plot_router_stage_analysis(
    router_data: Dict[str, np.ndarray],
    output_dir: str | Path,
    *,
    stage_boundaries: tuple[float, float] = (0.5, 0.8),
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """Summarize Encoder routing over the full test set.

    Aggregation treats devices, rather than overlapping windows, as independent
    units. Only devices with known failure time enter relative-life analyses.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    probs = np.asarray(router_data["router_probs"], dtype=np.float64)
    if probs.ndim != 4:
        raise ValueError(
            "router_probs must have shape [windows, layers, tokens, experts], "
            f"got {probs.shape}."
        )
    n_windows, n_layers, _, n_experts = probs.shape
    device_idx = np.asarray(router_data["device_idx"]).reshape(-1).astype(np.int64)
    life_fraction = np.asarray(router_data["life_fraction"]).reshape(-1).astype(np.float64)
    event_observed_device = (
        np.asarray(router_data["event_observed_device"]).reshape(-1).astype(bool)
    )
    sample_ids = np.asarray(router_data["sample_id"]).astype(str).reshape(-1)
    if not all(len(x) == n_windows for x in [device_idx, life_fraction, event_observed_device, sample_ids]):
        raise ValueError("Router metadata length does not match router_probs windows.")

    early_end, middle_end = (float(stage_boundaries[0]), float(stage_boundaries[1]))
    if not 0.0 < early_end < middle_end < 1.0:
        raise ValueError("stage_boundaries must satisfy 0 < early < middle < 1.")

    stage_names = ("early", "middle", "late")
    stage_labels = np.full(n_windows, -1, dtype=np.int64)
    valid_life = event_observed_device & np.isfinite(life_fraction)
    stage_labels[valid_life & (life_fraction < early_end)] = 0
    stage_labels[
        valid_life & (life_fraction >= early_end) & (life_fraction < middle_end)
    ] = 1
    stage_labels[valid_life & (life_fraction >= middle_end)] = 2

    device_rows: List[Dict[str, object]] = []
    unique_devices = np.unique(device_idx)
    eps = np.finfo(np.float64).tiny
    for dev in unique_devices:
        for stage_id, stage_name in enumerate(stage_names):
            window_mask = (device_idx == dev) & (stage_labels == stage_id)
            window_count = int(window_mask.sum())
            if window_count == 0:
                continue
            dev_sample_ids = np.unique(sample_ids[window_mask])
            sample_id = "|".join(dev_sample_ids.tolist())
            for layer in range(n_layers):
                layer_probs = probs[window_mask, layer]  # [windows, tokens, experts]
                soft_usage = layer_probs.mean(axis=(0, 1))
                top1 = layer_probs.argmax(axis=-1)
                top1_usage = np.asarray(
                    [(top1 == expert).mean() for expert in range(n_experts)]
                )
                token_entropy = -np.sum(
                    layer_probs * np.log(np.clip(layer_probs, eps, 1.0)),
                    axis=-1,
                )
                mean_entropy = float(token_entropy.mean())
                effective_experts = float(np.exp(mean_entropy))
                for expert in range(n_experts):
                    device_rows.append(
                        {
                            "device_idx": int(dev),
                            "sample_id": sample_id,
                            "stage": stage_name,
                            "stage_id": stage_id,
                            "layer": layer,
                            "expert": expert,
                            "window_count": window_count,
                            "token_count": int(layer_probs.shape[0] * layer_probs.shape[1]),
                            "mean_router_probability": float(soft_usage[expert]),
                            "top1_usage": float(top1_usage[expert]),
                            "mean_router_entropy": mean_entropy,
                            "effective_experts": effective_experts,
                        }
                    )

    device_csv = output_dir / "router_device_stage.csv"
    device_fields = [
        "device_idx", "sample_id", "stage", "stage_id", "layer", "expert",
        "window_count", "token_count", "mean_router_probability", "top1_usage",
        "mean_router_entropy", "effective_experts",
    ]
    with device_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=device_fields)
        writer.writeheader()
        writer.writerows(device_rows)

    rng = np.random.default_rng(seed)
    summary_rows: List[Dict[str, object]] = []
    for layer in range(n_layers):
        for stage_id, stage_name in enumerate(stage_names):
            for expert in range(n_experts):
                group = [
                    row for row in device_rows
                    if row["layer"] == layer
                    and row["stage_id"] == stage_id
                    and row["expert"] == expert
                ]
                if not group:
                    continue
                for metric in ("mean_router_probability", "top1_usage"):
                    values = np.asarray([row[metric] for row in group], dtype=np.float64)
                    mean, ci_low, ci_high = _bootstrap_mean_ci(
                        values, samples=bootstrap_samples, rng=rng
                    )
                    summary_rows.append(
                        {
                            "layer": layer,
                            "stage": stage_name,
                            "stage_id": stage_id,
                            "expert": expert,
                            "metric": metric,
                            "device_count": len(group),
                            "mean": mean,
                            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                            "ci95_low": ci_low,
                            "ci95_high": ci_high,
                        }
                    )
            entropy_group = [
                row for row in device_rows
                if row["layer"] == layer
                and row["stage_id"] == stage_id
                and row["expert"] == 0
            ]
            for metric in ("mean_router_entropy", "effective_experts"):
                values = np.asarray(
                    [row[metric] for row in entropy_group], dtype=np.float64
                )
                if values.size == 0:
                    continue
                mean, ci_low, ci_high = _bootstrap_mean_ci(
                    values, samples=bootstrap_samples, rng=rng
                )
                summary_rows.append(
                    {
                        "layer": layer,
                        "stage": stage_name,
                        "stage_id": stage_id,
                        "expert": -1,
                        "metric": metric,
                        "device_count": len(entropy_group),
                        "mean": mean,
                        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                    }
                )

    summary_csv = output_dir / "router_stage_summary.csv"
    summary_fields = [
        "layer", "stage", "stage_id", "expert", "metric",
        "device_count", "mean", "std", "ci95_low", "ci95_high",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Per-layer stage heatmaps. Expert identities are never averaged across layers.
    for layer in range(n_layers):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        for ax, metric, title in [
            (axes[0], "mean_router_probability", "Mean soft routing probability"),
            (axes[1], "top1_usage", "Top-1 expert usage"),
        ]:
            heat = np.full((len(stage_names), n_experts), np.nan, dtype=np.float64)
            for row in summary_rows:
                if row["layer"] == layer and row["metric"] == metric:
                    heat[int(row["stage_id"]), int(row["expert"])] = float(row["mean"])
            image = ax.imshow(heat, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
            fig.colorbar(image, ax=ax, label="Device-weighted mean")
            ax.set_xticks(np.arange(n_experts), [f"E{i}" for i in range(n_experts)])
            ax.set_yticks(np.arange(len(stage_names)), [s.title() for s in stage_names])
            ax.set_xlabel("Expert")
            ax.set_ylabel("Relative-life stage")
            ax.set_title(title)
        fig.suptitle(f"Encoder MoE routing by health stage — layer {layer}")
        fig.savefig(output_dir / f"encoder_router_stage_heatmap_layer{layer}.png", dpi=600)
        plt.close(fig)

    # Routing concentration complements the expert-wise usage heatmaps.
    for layer in range(n_layers):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        for ax, metric, ylabel in [
            (axes[0], "mean_router_entropy", "Router entropy"),
            (axes[1], "effective_experts", "Effective experts"),
        ]:
            group = [
                row for row in summary_rows
                if row["layer"] == layer and row["metric"] == metric
            ]
            means = np.full(len(stage_names), np.nan)
            lower = np.full(len(stage_names), np.nan)
            upper = np.full(len(stage_names), np.nan)
            for row in group:
                stage_id = int(row["stage_id"])
                means[stage_id] = float(row["mean"])
                lower[stage_id] = float(row["ci95_low"])
                upper[stage_id] = float(row["ci95_high"])
            valid = np.isfinite(means)
            yerr = np.vstack([means[valid] - lower[valid], upper[valid] - means[valid]])
            ax.bar(
                np.arange(len(stage_names))[valid],
                means[valid],
                yerr=yerr,
                capsize=4,
            )
            ax.set_xticks(np.arange(len(stage_names)), [s.title() for s in stage_names])
            ax.set_xlabel("Relative-life stage")
            ax.set_ylabel(ylabel)
            ax.grid(True, axis="y", alpha=0.3)
        fig.suptitle(f"Encoder routing concentration by health stage — layer {layer}")
        fig.savefig(output_dir / f"encoder_router_concentration_layer{layer}.png", dpi=600)
        plt.close(fig)

    # Expert use across normalized life, with devices receiving equal weight.
    bin_edges = np.linspace(0.0, 1.0, 11)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    for layer in range(n_layers):
        fig, ax = plt.subplots(figsize=(7.06, 3.25), constrained_layout=True)
        for expert in range(n_experts):
            means = np.full(len(bin_centers), np.nan)
            lows = np.full(len(bin_centers), np.nan)
            highs = np.full(len(bin_centers), np.nan)
            for bin_id in range(len(bin_centers)):
                if bin_id == len(bin_centers) - 1:
                    bin_mask = (
                        valid_life
                        & (life_fraction >= bin_edges[bin_id])
                        & (life_fraction <= bin_edges[bin_id + 1])
                    )
                else:
                    bin_mask = (
                        valid_life
                        & (life_fraction >= bin_edges[bin_id])
                        & (life_fraction < bin_edges[bin_id + 1])
                    )
                device_values = []
                for dev in np.unique(device_idx[bin_mask]):
                    mask = bin_mask & (device_idx == dev)
                    top1 = probs[mask, layer].argmax(axis=-1)
                    device_values.append(float((top1 == expert).mean()))
                if device_values:
                    means[bin_id], lows[bin_id], highs[bin_id] = _bootstrap_mean_ci(
                        np.asarray(device_values), samples=bootstrap_samples, rng=rng
                    )
            ax.plot(bin_centers, means, marker=("o", "s", "^", "D")[expert % 4], markersize=4, label=f"Expert {expert}")
            ax.fill_between(bin_centers, lows, highs, alpha=0.15)
        ax.axvline(early_end, color="0.4", linestyle="--", linewidth=1)
        ax.axvline(middle_end, color="0.4", linestyle="--", linewidth=1)
        ax.set(xlabel="Normalized lifetime fraction", ylabel="Top-1 usage")
        ax.set_ylim(0.0, 1.0)
        ax.set_title(f"Preferred expert by lifetime fraction  |  layer {layer + 1}  |  95% device bootstrap CI")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=min(4, n_experts), loc="lower center", bbox_to_anchor=(0.5, 1.10))
        fig.savefig(output_dir / f"encoder_router_life_progress_layer{layer}.png", dpi=600)
        plt.close(fig)

    # Deterministic representative windows nearest each stage center.
    target_fractions = (
        early_end / 2.0,
        0.5 * (early_end + middle_end),
        0.5 * (middle_end + 1.0),
    )
    for layer in range(n_layers):
        fig, axes = plt.subplots(1, 3, figsize=(7.06, 2.70), constrained_layout=True)
        last_image = None
        for stage_id, (ax, target) in enumerate(zip(axes, target_fractions)):
            candidates = np.flatnonzero(stage_labels == stage_id)
            if candidates.size == 0:
                ax.axis("off")
                ax.set_title(f"{stage_names[stage_id].title()}: no eligible window")
                continue
            chosen = candidates[np.argmin(np.abs(life_fraction[candidates] - target))]
            heat = probs[chosen, layer].T
            last_image = ax.imshow(heat, interpolation="nearest", aspect="auto", origin="lower", vmin=0.0, vmax=1.0)
            ax.set_xlabel("Token index")
            ax.set_ylabel("Expert")
            ax.set_yticks(np.arange(n_experts))
            ax.set_title(
                f"{stage_names[stage_id].title()}\n"
                f"{sample_ids[chosen]}, life={life_fraction[chosen]:.3f}"
            )
        if last_image is not None:
            fig.colorbar(last_image, ax=axes, label="Router probability", shrink=0.85)
        fig.suptitle(f"Token routing across degradation stages  |  layer {layer + 1}")
        fig.savefig(output_dir / f"encoder_router_representatives_layer{layer}.png", dpi=600)
        plt.close(fig)

    return {
        "eligible_windows": int(valid_life.sum()),
        "total_windows": int(n_windows),
        "eligible_devices": int(np.unique(device_idx[valid_life]).size),
        "layers": int(n_layers),
        "experts": int(n_experts),
        "stage_boundaries": [early_end, middle_end],
        "device_stage_csv": str(device_csv),
        "stage_summary_csv": str(summary_csv),
    }
