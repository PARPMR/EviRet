from typing import Dict

import numpy as np


def _as_1d(x) -> np.ndarray:
    return np.asarray(x).reshape(-1)


def _get_sample_ids(preds: Dict[str, np.ndarray], n: int) -> np.ndarray:
    if "sample_id" in preds:
        return np.asarray(preds["sample_id"]).astype(str).reshape(-1)
    if "device_idx" in preds:
        return np.asarray(preds["device_idx"]).astype(str).reshape(-1)
    return np.asarray([f"device_{i}" for i in range(n)])


def _unique_ordered(x: np.ndarray) -> list[str]:
    out = []
    for item in x:
        if item not in out:
            out.append(item)
    return out


def _axis_limits(*arrays: np.ndarray, margin_ratio: float = 0.05) -> tuple[float, float]:
    values = np.concatenate([np.asarray(a).reshape(-1) for a in arrays])
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return 0.0, 1.0

    lo, hi = float(values.min()), float(values.max())
    margin = margin_ratio * max(hi - lo, 1.0)
    return lo - margin, hi + margin


def _rul_metrics(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    err = pred - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return mae, rmse


def inverse_norm_mu(
    mu_norm: np.ndarray,
    norm_offset: np.ndarray,
    norm_scale: np.ndarray,
) -> np.ndarray:
    """
    mu_norm:
        [B, pred_len, C] or [pred_len, C]
    norm_offset:
        [B, C] or [C]
    norm_scale:
        [B, C] or [C]
    """
    if norm_offset.ndim == 2 and mu_norm.ndim == 3:
        norm_offset = norm_offset[:, None, :]
    if norm_scale.ndim == 2 and mu_norm.ndim == 3:
        norm_scale = norm_scale[:, None, :]

    return mu_norm * norm_scale + norm_offset


def calibrated_raw_bounds(preds, row=slice(None), step=slice(None)):
    offset, scale = preds["norm_offset"][row], preds["norm_scale"][row]
    a = inverse_norm_mu(preds["forecast_lower_calibrated"][row, step], offset, scale)
    b = inverse_norm_mu(preds["forecast_upper_calibrated"][row, step], offset, scale)
    return np.minimum(a, b), np.maximum(a, b)


def inverse_norm_std(
    logvar_norm: np.ndarray,
    norm_scale_abs: np.ndarray,
) -> np.ndarray:
    """
    Convert normalized log variance to raw-space standard deviation.
    """
    std_norm = np.exp(0.5 * logvar_norm)

    if norm_scale_abs.ndim == 2 and std_norm.ndim == 3:
        norm_scale_abs = norm_scale_abs[:, None, :]

    return std_norm * norm_scale_abs


def inverse_norm_interval(
    mu_norm: np.ndarray,
    logvar_norm: np.ndarray,
    norm_offset: np.ndarray,
    norm_scale: np.ndarray,
    norm_scale_abs: np.ndarray,
    z: float = 1.96,
):
    mu_raw = inverse_norm_mu(mu_norm, norm_offset, norm_scale)
    std_raw = inverse_norm_std(logvar_norm, norm_scale_abs)
    lower = mu_raw - z * std_raw
    upper = mu_raw + z * std_raw
    return mu_raw, lower, upper, std_raw


def _select_anchor_indices(anchor_time: np.ndarray, anchors_per_device: int) -> np.ndarray:
    """
    Select representative anchors from one device: early / middle / late.
    """
    order = np.argsort(anchor_time.reshape(-1), kind="stable")
    if anchors_per_device == 1 and order.size:
        return order[order.size // 2 : order.size // 2 + 1]
    if len(order) <= anchors_per_device:
        return order

    pos = np.linspace(0, len(order) - 1, anchors_per_device).round().astype(int)
    return order[pos]
