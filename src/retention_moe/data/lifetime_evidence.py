"""Causal, per-device summaries from an existing 21-column CFP-HI export."""
from collections import deque

import numpy as np
import torch
from scipy.special import expit

from retention_moe.cfp_hi.schema import RETNET_FEATURE_NAMES


def export_mapping(directory, export_id):
    # These are the fitted CFP evidence curves from this split's training devices.
    saved = torch.load(directory.parent / "trained_hi_net.pt", map_location="cpu", weights_only=True)
    if saved.get("feature_export_id") != export_id:
        raise ValueError("Evidence preparation requires the CFP-HI checkpoint matching the feature export.")
    cfg, weights = saved["args"], saved["model_state_dict"]
    strong = np.array([cfg[f"{c}_role"] == "strong" for c in ("von", "vf", "vth", "rth")])
    fractions = np.array([cfg["von_failure_ratio"] - 1, cfg["vf_threshold_fraction"],
                          cfg["vth_threshold_fraction"], cfg["rth_failure_ratio"] - 1])
    beta = torch.cat([weights["cfp_layer.beta_von"].reshape(1), weights["cfp_layer.beta_voltage"],
                      weights["cfp_layer.beta_rth"].reshape(1)])
    return strong, fractions, (torch.nn.functional.softplus(beta) + 1e-6).numpy(), cfg["time_scale"]


def trend_crossing(times, values, trend_window_h):
    """Require positive, consistent short/long slopes, and signal exceeding fit noise."""
    if len(times) < 8:
        return np.nan, 0.0
    slopes, fits = [], []
    short_start = min(len(times) - 4, np.searchsorted(times, times[-1] - trend_window_h / 4))
    for start in (short_start, 0):
        t, y = times[start:], values[start:]
        dt = t - t.mean()
        slope = np.dot(dt, y - y.mean()) / np.dot(dt, dt)
        if slope <= 0:
            return np.nan, 0.0
        residual = np.sqrt(np.mean((y - y.mean() - slope * dt) ** 2))
        signal = slope * (t[-1] - t[0])
        fits.append(signal / (signal + 4 * residual + 1e-8))
        slopes.append(slope)
    agreement = min(slopes) / max(slopes)
    if min(fits) < 0.65 or agreement < 0.25 or values[-1] <= 0:
        return np.nan, 0.0
    horizon = max(0.0, 1 - values[-1]) / np.mean(slopes)
    span = times[-1] - times[0]
    confidence = min(fits) * agreement * min(1.0, values[-1]) * span / (span + horizon)
    return times[-1] + horizon, confidence


def device_evidence(dev, mapping, *, median_count, tau_h, extrapolate, trend_window_h=48.):
    strong, fractions, betas, time_scale = mapping
    if median_count < 1 or not np.isfinite(tau_h) or tau_h <= 0 or time_scale <= 0:
        raise ValueError("Evidence median length, EMA hours and export time scale must be positive.")
    if not np.isfinite(trend_window_h) or trend_window_h <= 0:
        raise ValueError("The trend window requires a positive finite duration in hours.")
    threshold_scale = np.abs(dev.norm_offset) * fractions
    if np.any(threshold_scale <= 0):
        raise ValueError("Relative thresholds require nonzero healthy baselines.")
    relative = dev.norm_scale / threshold_scale
    events = dev.events.astype(float)
    smooth = np.zeros((len(events), 4))
    crossing = np.full((len(events), 2), np.nan)
    reliability = np.zeros_like(crossing)
    for channel, name in enumerate(("Von", "VF", "Vth", "Rth")):
        measured = dev.features[:, RETNET_FEATURE_NAMES.index(f"mask_{name}")] > 0.5
        ages = dev.features[:, RETNET_FEATURE_NAMES.index(f"age_{name}")] * time_scale
        indices = np.flatnonzero(measured)
        raw = deque(maxlen=median_count)
        times, values = deque(), deque()
        estimate = 0.
        for j, i in enumerate(indices):
            t = events[i] - float(ages[i])
            stop = indices[j + 1] if j + 1 < len(indices) else len(events)
            if times and t <= times[-1]:
                raise ValueError(f"{dev.sample_id}/{name}: new observations must advance in time.")
            raw.append(dev.features[i, channel])
            median = np.median(raw)
            gain = -np.expm1(-(t - times[-1]) / tau_h) if times else 1.
            estimate += gain * (median - estimate)
            smooth[i:stop, channel] = estimate
            times.append(t)
            values.append(estimate * relative[channel])
            while len(times) > 8 and times[0] < t - trend_window_h:
                times.popleft()
                values.popleft()
            # The device labels use the first Von/Rth crossing. VF and Vth still
            # contribute to the learned lifetime representation.
            if extrapolate and channel in (0, 3):
                ts = np.asarray(times)
                prediction, score = trend_crossing(ts, np.asarray(values), trend_window_h)
                if score > 0:
                    col = int(channel == 3)
                    age = np.maximum(events[i:stop] - t, 0)
                    cadence = np.median(np.diff(ts))
                    valid = (age <= 3 * cadence) & (prediction >= events[i:stop])
                    crossing[i:stop, col] = np.where(valid, prediction, np.nan)
                    reliability[i:stop, col] = np.where(valid, score * np.exp(-age / cadence), 0)
    u = smooth * relative
    u[:, 1:3] = np.abs(u[:, 1:3])
    evidence = np.where(strong, np.log1p(betas * np.clip(u, 0, 1)) / np.log1p(betas), expit(smooth))
    features = np.concatenate([evidence, 1 - u], axis=1).astype(np.float32)
    first = np.where(np.isfinite(crossing), crossing, np.inf).argmin(axis=1)
    rows = np.arange(len(events))
    ext = np.stack([crossing[rows, first], reliability[rows, first]], axis=-1)
    return features, ext.astype(np.float32)
