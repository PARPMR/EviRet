from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from retention_moe.cfp_hi.schema import (
    CHANNELS,
    RETNET_FEATURE_NAMES,
    cpakf_feature_names,
    feature_names_for_width,
)
from retention_moe.configuration import WINDOW_SPLITS, window_stride
from retention_moe.data.device_split import make_device_split
from retention_moe.data.lifetime_evidence import device_evidence, export_mapping
from retention_moe.paths import artifact_directory
from retention_moe.training.selection import initial_seed

HI_FEATURE_INDEX = RETNET_FEATURE_NAMES.index("HI")
EXT_REJECTION_FLAGS = ("rate_below_uncertainty", "fewer_than_eight_observations",
                       "threshold_progress", "nonfinite", "zero_confidence")
FHMR_SCALES = ("fine", "medium", "full")
RESIDUAL_FHMR_SCALES = ("base", "full")
FHMR_GAP_KEYS = ("fhmr_gap_min_h", "fhmr_gap_mean_h", "fhmr_gap_max_h")


def lifetime_context_from_batch(batch):
    features = ("lifetime_features", "ext_estimate", "filter_variance",
                "fhmr_x", "fhmr_marks", "fhmr_valid", "fhmr_lifetime_features")
    if any(key in batch for key in features):
        return {key: batch[key] for key in (*features, "sample_id", "anchor_index") if key in batch}
    return None


@dataclass
class DeviceArray:
    path: Path
    sample_id: str
    events: np.ndarray
    features: np.ndarray
    delta_t: np.ndarray
    failure_time_h: Optional[float]
    record_end_h: float
    event_observed_device: bool

    raw_values: np.ndarray
    norm_offset: np.ndarray
    norm_scale: np.ndarray
    norm_scale_abs: np.ndarray
    split_role: str | None = None
    baseline_ready_h: float | None = None
    lifetime_features: np.ndarray | None = None
    ext_estimates: np.ndarray | None = None
    original_norm: np.ndarray | None = None
    filter_covariance: np.ndarray | None = None
    ext_rejection: np.ndarray | None = None
    channels: tuple[str, ...] = CHANNELS

    @property
    def feature_names(self):
        if self.channels != CHANNELS:
            return cpakf_feature_names(self.channels)
        return feature_names_for_width(self.features.shape[1])

    @property
    def mask_start(self) -> int:
        return self.feature_names.index(f"mask_{self.channels[0]}")


def _to_float_scalar(x, default: float = np.nan) -> float:
    try:
        arr = np.asarray(x)
        if arr.size == 0:
            return default
        return float(arr.reshape(-1)[0])
    except Exception:
        return default
    

def _to_bool_scalar(x, default: bool = False) -> bool:
    try:
        arr = np.asarray(x)
        if arr.size == 0:
            return default
        v = arr.reshape(-1)[0]
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, str):
            return v.lower() in {"1", "true", "yes", "event", "observed"}
        return bool(v)
    except Exception:
        return default
    

def discover_feature_files(feature_dir: str | Path, pattern: str = "*_hi_prior.npz") -> List[Path]:
    feature_dir = Path(feature_dir)
    files = sorted(feature_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No feature files matched: {feature_dir / pattern}")
    return files


def load_device_npz(path: str | Path, expected_export_id: str | None = None) -> DeviceArray:
    path = Path(path)
    with np.load(path, allow_pickle=True) as obj:
        if expected_export_id is not None and (
            "feature_export_id" not in obj or obj["feature_export_id"].item() != expected_export_id
            or "sample_id" not in obj
        ):
            raise ValueError(f"{path}: features do not belong to the CFP-HI export in device_split.json.")
        return _read_device_arrays(path, obj)


def _read_device_arrays(path: Path, obj) -> DeviceArray:
    if "retnet_features" not in obj:
        raise KeyError(f"{path} does not contain 'retnet_features'.")
    if "events" not in obj:
        raise KeyError(f"{path} does not contain 'events'.")
    
    # features and events
    features = np.asarray(obj["retnet_features"], dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"{path}: retnet_features must be [L, F], got {features.shape}.")
    channels = tuple(obj["precursor_channels"].astype(str)) if "precursor_channels" in obj else CHANNELS
    if channels != CHANNELS:
        schema = cpakf_feature_names(channels)
        if features.shape[1] != len(schema):
            raise ValueError(f"{path}: CPAKF feature width does not match {channels}.")
        filtered = True
    else:
        schema = feature_names_for_width(features.shape[1])
        filtered = schema == cpakf_feature_names(CHANNELS)
    if filtered and "feature_names" not in obj:
        raise ValueError(f"{path}: missing filter feature names.")
    if "feature_names" in obj and (filtered or features.shape[1] == len(RETNET_FEATURE_NAMES)):
        names = obj["feature_names"].astype(str).tolist()
        if names != schema:
            if len(names) != len(schema) or set(names) != set(schema):
                raise ValueError(f"{path}: feature_names do not match the {len(schema)}-column CFP-HI schema.")
            features = features[:, [names.index(name) for name in schema]]
    events = np.asarray(obj["events"], dtype=np.float32).reshape(-1)
    if len(events) != features.shape[0]:
        raise ValueError(f"{path}: events length {len(events)} != feature length {features.shape[0]}.")

    # delta_t
    if "delta_t" in obj:
        delta_t = np.asarray(obj["delta_t"], dtype=np.float32).reshape(-1, 1)
    elif filtered or features.shape[1] == len(RETNET_FEATURE_NAMES):
        delta_t = features[:, [schema.index("delta_t")]]
    else:
        delta_t = np.zeros((len(events), 1), dtype=np.float32)
        delta_t[1:, 0] = np.diff(events)
    if delta_t.shape[0] != features.shape[0]:
        raise ValueError(f"{path}: delta_t length mismatch.")
    
    # sample_id
    if "sample_id" in obj:
        sample_id = str(np.asarray(obj["sample_id"]).reshape(-1)[0])
    else:
        sample_id = path.stem

    # failure_time_h and record_end_h
    if "failure_time_h" in obj:
        ft = _to_float_scalar(obj["failure_time_h"], np.nan)
        failure_time_h = None if not np.isfinite(ft) else float(ft)
    else:
        failure_time_h = None
    record_end_h = _to_float_scalar(obj["record_end_h"], float(events[-1])) if "record_end_h" in obj else float(events[-1])

    # event_observed
    if "event_observed" in obj:
        event_observed_device =  _to_bool_scalar(obj["event_observed"], failure_time_h is not None)
    else:
        event_observed_device = failure_time_h is not None

    # Raw aligned values use the declared precursor order.
    if "raw_values" in obj:
        raw_values = np.asarray(obj["raw_values"], dtype=np.float32)
    elif "values" in obj:
        raw_values = np.asarray(obj["values"], dtype=np.float32)
    else:
        raise KeyError(f"{path} does not contain 'raw_values' or 'values'.")
    channel_count = len(channels)
    if raw_values.shape != (len(events), channel_count):
        raise ValueError(f"{path}: invalid raw observations for {channels}.")
    # norm_offset / norm_scale / norm_scale_abs
    for key in ["norm_offset", "norm_scale", "norm_scale_abs"]:
        if key not in obj:
            raise KeyError(
                f"{path} does not contain '{key}'. "
                "Please re-run HI_net_aggregation_test_completed.py and export norm metadata."
            )
    norm_offset = np.asarray(obj["norm_offset"], dtype=np.float32).reshape(-1)
    norm_scale = np.asarray(obj["norm_scale"], dtype=np.float32).reshape(-1)
    norm_scale_abs = np.asarray(obj["norm_scale_abs"], dtype=np.float32).reshape(-1)
    if any(len(field) != channel_count for field in (norm_offset, norm_scale, norm_scale_abs)):
        raise ValueError(f"{path}: invalid normalization metadata for {channels}.")

    original = covariance = ext = rejection = None
    if filtered:
        original = np.asarray(obj["x_norm"], dtype=np.float32)
        covariance = np.asarray(obj["filter_covariance"], dtype=np.float32)
        if (original.shape != (len(events), channel_count)
                or covariance.shape != (len(events), channel_count, 2, 2)):
            raise ValueError(f"{path}: invalid original observations or filter covariance.")
        ext, rejection = filtered_crossings(
            features, events, obj["filter_rate"], covariance, obj["relative_scale"],
            channels=channels, return_rejection=True,
        )
    return DeviceArray(
        path=path,
        sample_id=sample_id,
        baseline_ready_h=float(obj["baseline_ready_h"].item()) if "baseline_ready_h" in obj else None,
        split_role=str(obj["split_role"].item()) if "split_role" in obj else None,
        events=events,
        features=features,
        delta_t=delta_t,
        failure_time_h=failure_time_h,
        record_end_h=float(record_end_h),
        event_observed_device=bool(event_observed_device),
        raw_values=raw_values,
        norm_offset=norm_offset,
        norm_scale=norm_scale,
        norm_scale_abs=norm_scale_abs,
        original_norm=original,
        filter_covariance=covariance,
        ext_estimates=ext,
        ext_rejection=rejection,
        channels=channels,
    )


def filtered_crossings(
    features, events, rate, covariance, relative_scale, *, channels=CHANNELS, return_rejection=False
):
    schema = cpakf_feature_names(channels)
    candidates, weights, rejection = [], [], []
    for c, channel in enumerate(channels):
        if channel not in ("Von", "Rth"):
            continue
        slope = rate[:, c] * relative_scale[c]
        distance = features[:, schema.index(f"distance_{channel}")]
        mask = features[:, schema.index(f"mask_{channel}")]
        # Require an identifiable rising rate, recent evidence and progress toward the threshold.
        sd = np.sqrt(np.maximum(0., covariance[:, c, 1, 1])) * abs(relative_scale[c])
        rate_ok, sample_ok, progress_ok = slope > sd, mask.cumsum() >= 8, distance < 1
        valid = rate_ok & sample_ok & progress_ok
        horizon = np.maximum(distance, 0) / np.where(valid, slope, 1.)
        age = features[:, schema.index(f"age_{channel}")]
        noise = np.sqrt(np.maximum(0., covariance[:, c, 0, 0])) * abs(relative_scale[c])
        weight = np.clip(1-distance, 0, 1) * np.exp(-age) / (1 + noise + sd / np.where(valid, slope, 1.))
        candidates.append(np.where(valid, events + horizon, np.inf))
        weights.append(np.where(valid, weight, 0.))
        if return_rejection:
            finite = np.isfinite(slope) & np.isfinite(sd) & np.isfinite(distance) & np.isfinite(weight)
            flags = (~rate_ok, ~sample_ok, ~progress_ok, ~finite, valid & (weight <= 0))
            rejection.append(sum(flag.astype(np.uint8) << bit for bit, flag in enumerate(flags)))
    if not candidates:
        raise ValueError("C5 extrapolation needs a retained Von or Rth precursor.")
    times = np.stack(candidates, axis=1)
    first = times.argmin(axis=1)
    best = times.min(axis=1)
    estimate = np.column_stack((np.where(np.isfinite(best), best, np.nan),
                                np.stack(weights, axis=1)[np.arange(len(events)), first])).astype(np.float32)
    return (estimate, np.column_stack(rejection)) if return_rejection else estimate
    

def full_history_indices(anchor: int, capacity: int) -> np.ndarray:
    """Uniformly sample distinct indices from a device's prefix, including its anchor."""
    count = min(anchor + 1, capacity)
    if count == 1:
        return np.array([anchor], dtype=np.int64)
    return np.arange(count, dtype=np.int64) * anchor // (count - 1)


def fhmr_scale_indices(anchor: int, capacity: int, medium_stride: int) -> tuple[np.ndarray, ...]:
    """Select only indices in the same device's prefix ending at the anchor."""
    fine = np.arange(max(0, anchor - capacity + 1), anchor + 1)
    medium = np.arange(anchor, max(-1, anchor - capacity * medium_stride), -medium_stride)[::-1]
    return fine, medium, full_history_indices(anchor, capacity)


class RetNetWindowDataset(Dataset):
    """
    Sliding-window dataset based on exported HI-prior .npz files.

    Each sample is one forecasting anchor:
        x_enc           [seq_len, F]
        x_dec           [label_len + pred_len, F]
        y_future        [pred_len, c_out]
        event_bin       scalar int
        event_observed  scalar float
    """
    def __init__(
        self,
        files: Sequence[str | Path | DeviceArray],
        seq_len: int,
        label_len: int,
        pred_len: int,
        target_indices: Sequence[int] = (0, 1, 2, 3),
        stride: int = 16,
        hazard_bins: int = 64,
        hazard_bin_width_h: float = 20.0,
        time_norm_h: Optional[float] = None,
        drop_post_failure: bool = True,
        fhmr_enabled: bool = False,
        scale_tokens: int = 512,
        medium_stride: int = 4,
        token_gap_norm_h: Optional[float] = None,
        fhmr_residual: bool = False,
        device_balanced_lifetime_loss: bool = False,
    ):
        super().__init__()
        if seq_len <= 0 or pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive.")
        if label_len < 0:
            raise ValueError("label_len must be non-negative.")
        if hazard_bins <= 0 or hazard_bin_width_h <= 0:
            raise ValueError("hazard_bins and hazard_bin_width_h must be positive.")
        if fhmr_residual and not fhmr_enabled:
            raise ValueError("Residual FHMR requires fhmr_enabled.")
        if fhmr_enabled:
            if not fhmr_residual and (scale_tokens < 2 or medium_stride < 1):
                raise ValueError("FHMR requires at least two tokens per scale and a positive medium_stride.")
            if time_norm_h is None or not np.isfinite(time_norm_h) or time_norm_h <= 0:
                raise ValueError("FHMR requires a fixed, positive time_norm_h.")
        
        self.devices = [f if isinstance(f, DeviceArray) else load_device_npz(f) for f in files]
        if not self.devices:
            raise RuntimeError("No devices were provided for window construction.")
        self.files = [device.path for device in self.devices]
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        channels = self.devices[0].channels
        if any(device.channels != channels for device in self.devices):
            raise ValueError("Window datasets require a common precursor ordering.")
        self.target_indices = tuple(int(i) for i in target_indices)
        if not self.target_indices or any(i not in range(len(channels)) for i in self.target_indices):
            raise ValueError(f"Forecast indices must identify channels in {channels}.")
        self.target_channels = tuple(channels[i] for i in self.target_indices)
        self.feature_names = self.devices[0].feature_names
        self.mask_indices = [self.devices[0].mask_start + i for i in self.target_indices]
        self.stride = max(1, int(stride))
        self.hazard_bins = int(hazard_bins)
        self.hazard_bin_width_h = float(hazard_bin_width_h)
        self.hazard_horizon_h = self.hazard_bins * self.hazard_bin_width_h
        self.time_norm_h = time_norm_h
        self.drop_post_failure = bool(drop_post_failure)
        self.fhmr_enabled = fhmr_enabled
        self.fhmr_residual = fhmr_residual
        self.scale_tokens = scale_tokens
        self.medium_stride = medium_stride
        self.token_gap_norm_h = time_norm_h if token_gap_norm_h is None else token_gap_norm_h
        if fhmr_enabled and (not np.isfinite(self.token_gap_norm_h) or self.token_gap_norm_h <= 0):
            raise ValueError("FHMR token gap normalization must be positive and finite.")

        self.index: List[Tuple[int, int]] = []
        self._build_index()

        if not self.index:
            raise RuntimeError("No windows were built. Check seq_len/pred_len/stride and feature sequence lengths.")
        self.lifetime_weights = {}
        self.lifetime_weight_summary = {}
        if device_balanced_lifetime_loss:
            self._build_lifetime_weights()
        
    def _build_index(self) -> None:
        self.post_eol_windows = 0
        for dev_idx, dev in enumerate(self.devices):
            L = dev.features.shape[0]
            max_start = L - self.seq_len - self.pred_len
            if max_start < 0:
                continue

            starts = range(0, max_start + 1, self.stride)
            final_anchor = float(dev.events[max_start + self.seq_len - 1])
            if (not self.drop_post_failure and max_start % self.stride
                    and self._at_or_after_eol(dev, final_anchor)):
                starts = (*starts, max_start)
            for s in starts:
                anchor_idx = s + self.seq_len - 1
                anchor_time = float(dev.events[anchor_idx])

                if dev.baseline_ready_h is not None and anchor_time < dev.baseline_ready_h:
                    continue
                post_eol = self._at_or_after_eol(dev, anchor_time)
                if self.drop_post_failure and post_eol:
                    continue
                self.index.append((dev_idx, s))
                self.post_eol_windows += post_eol

    @staticmethod
    def _at_or_after_eol(dev: DeviceArray, anchor_time: float) -> bool:
        return (dev.event_observed_device and dev.failure_time_h is not None
                and anchor_time >= dev.failure_time_h)

    def lifetime_windows(self):
        for device_idx, start in self.index:
            device = self.devices[device_idx]
            anchor = start + self.seq_len - 1
            if not self._at_or_after_eol(device, float(device.events[anchor])):
                yield device_idx, start

    def _build_lifetime_weights(self):
        """Count usable training windows for point and survival supervision separately."""
        devices = np.array([device_idx for device_idx, _ in self.index], dtype=np.int64)
        eligible = np.zeros((len(self.index), 2), dtype=bool)
        for row, (device_idx, start) in enumerate(self.index):
            device = self.devices[device_idx]
            anchor = float(device.events[start + self.seq_len - 1])
            if not np.isfinite(anchor) or self._at_or_after_eol(device, anchor):
                continue
            _, _, time, known = self._survival_label(device, anchor)
            if 0 <= time <= np.finfo(np.float32).max:
                eligible[row] = bool(known), True

        for task, valid in zip(("rul", "survival"), eligible.T):
            counts = np.bincount(devices[valid], minlength=len(self.devices))
            active = counts > 0
            active_count = int(active.sum())
            weights = np.zeros(len(self.devices), dtype=np.float64)
            if active_count:
                weights[active] = len(self.index) / (active_count * counts[active])
            self.lifetime_weights[f"{task}_weight"] = torch.from_numpy(np.where(valid, weights[devices], 0.0))
            self.lifetime_weight_summary[task] = {
                "effective_devices": active_count,
                "by_device": {
                    device.sample_id: {"valid_windows": int(count), "weight_per_window": float(weight),
                                       "total_weight": float(count * weight)}
                    for device, count, weight in zip(self.devices, counts, weights)
                },
            }

    def __len__(self) -> int:
        return len(self.index)
    
    def _time_mark(self, dev: DeviceArray, start: int, end: int) -> np.ndarray:
        events = dev.events[start:end].astype(np.float32)
        delta_t = dev.delta_t[start:end].astype(np.float32).reshape(-1)
        if self.time_norm_h is not None and self.time_norm_h > 0:
            time_pos = events / float(self.time_norm_h)
        else:
            time_pos = events / max(float(dev.record_end_h), 1e-8)
        return np.stack([time_pos, delta_t], axis=-1).astype(np.float32)

    def _fhmr_sample(self, dev: DeviceArray, anchor: int) -> dict[str, torch.Tensor]:
        # Base already exists as x_enc/x_mark_enc. Only the sampled Full row is materialized here.
        capacity = self.seq_len if self.fhmr_residual else self.scale_tokens
        scales = ((full_history_indices(anchor, capacity),) if self.fhmr_residual
                  else fhmr_scale_indices(anchor, capacity, self.medium_stride))
        shape = (len(scales), capacity)
        features = np.zeros((*shape, dev.features.shape[1]), dtype=np.float32)
        marks = np.zeros((*shape, 2), dtype=np.float32)
        valid = np.zeros(shape, dtype=bool)
        evidence = None
        if dev.lifetime_features is not None:
            evidence = np.zeros((*shape, dev.lifetime_features.shape[1]), dtype=np.float32)

        times = [dev.events[indices].astype(np.float64) for indices in scales]
        for scale, (indices, times_h) in enumerate(zip(scales, times)):
            n = len(indices)
            features[scale, :n] = dev.features[indices]
            marks[scale, :n, 0] = times_h / self.time_norm_h
            marks[scale, 1:n, 1] = np.diff(times_h) / self.token_gap_norm_h
            valid[scale, :n] = True
            if evidence is not None:
                evidence[scale, :n] = dev.lifetime_features[indices]

        if self.fhmr_residual:
            base_start = max(0, anchor - self.seq_len + 1)
            times.insert(0, dev.events[base_start:anchor + 1].astype(np.float64))
        sample = {
            "fhmr_x": torch.from_numpy(features),
            "fhmr_marks": torch.from_numpy(marks),
            "fhmr_valid": torch.from_numpy(valid),
            "fhmr_start_time_h": torch.tensor([row[0] for row in times], dtype=torch.float64),
            "fhmr_span_h": torch.tensor([row[-1] - row[0] for row in times], dtype=torch.float64),
        }
        if evidence is not None:
            sample["fhmr_lifetime_features"] = torch.from_numpy(evidence)
        if self.fhmr_residual:
            sample["fhmr_token_count"] = torch.tensor([len(row) for row in times])
            gaps = [np.diff(row) if len(row) > 1 else np.zeros(1) for row in times]
            for key, stat in zip(FHMR_GAP_KEYS, (np.min, np.mean, np.max)):
                sample[key] = torch.tensor([stat(gap) for gap in gaps], dtype=torch.float64)
        return sample
    
    def _survival_label(self, dev: DeviceArray, anchor_time_h: float) -> Tuple[int, float, float, float]:
        """
        Outputs:

        event_bin, event_observed, rul, rul_valid
        """
        failure_known = (
            dev.failure_time_h is not None
            and np.isfinite(float(dev.failure_time_h))
            and dev.event_observed_device
        )
        if failure_known:
            rul = float(dev.failure_time_h) - anchor_time_h
            if rul <= 0:
                return 0, 1.0, 0.0, 1.0
            if rul <= self.hazard_horizon_h:
                event_bin = int(np.floor(rul / self.hazard_bin_width_h))
                event_bin = int(np.clip(event_bin, 0, self.hazard_bins - 1))
                return event_bin, 1.0, float(rul), 1.0
            return self.hazard_bins - 1, 0.0, float(rul), 1.0
        
        # device-level right-censoring
        censor_rul = max(float(dev.record_end_h) - anchor_time_h, 0.0)
        if not np.isfinite(censor_rul):
            return self.hazard_bins - 1, 0.0, float(censor_rul), 0.0
        event_bin = int(np.floor(min(censor_rul, self.hazard_horizon_h) / self.hazard_bin_width_h))
        event_bin = int(np.clip(event_bin, 0, self.hazard_bins - 1))
        return event_bin, 0.0, float(censor_rul), 0.0
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        dev_idx, s = self.index[idx]
        dev = self.devices[dev_idx]

        enc_start = s
        enc_end = s + self.seq_len
        dec_start = enc_end - self.label_len
        dec_end = enc_end + self.pred_len

        # model inputs
        x_enc = dev.features[enc_start:enc_end].astype(np.float32)
        x_dec = np.zeros((self.label_len + self.pred_len, dev.features.shape[1]), dtype=np.float32)
        if self.label_len > 0:
            x_dec[:self.label_len] = dev.features[dec_start:enc_end].astype(np.float32)

        x_mark_enc = self._time_mark(dev, enc_start, enc_end)
        x_mark_dec = self._time_mark(dev, dec_start, dec_end)

        # Observed values in the declared precursor order.
        observations = dev.features if dev.original_norm is None else dev.original_norm
        y_future = observations[enc_end:enc_end + self.pred_len, self.target_indices].astype(np.float32)

        # anchor time and raw values at anchor time
        anchor_index = enc_end - 1
        anchor_time = float(dev.events[anchor_index])
        anchor_raw = dev.raw_values[anchor_index, self.target_indices].astype(np.float32)   # [target_indices]
        schema = self.feature_names
        anchor_hi = float(dev.features[anchor_index, schema.index("HI")]) if "HI" in schema else np.nan

        failure_time_h = (
            float(dev.failure_time_h)
            if dev.failure_time_h is not None and np.isfinite(float(dev.failure_time_h))
            else np.nan
        )
        life_fraction = (
            float(np.clip(anchor_time / failure_time_h, 0.0, 1.0))
            if dev.event_observed_device and np.isfinite(failure_time_h) and failure_time_h > 0
            else np.nan
        )

        # survival label
        event_bin, event_observed, rul, rul_valid = self._survival_label(dev, anchor_time)

        # single device info
        future_start = enc_end
        future_end = enc_end + self.pred_len

        future_indices = np.arange(future_start, future_end, dtype=np.int64)
        future_events = dev.events[future_start:future_end].astype(np.float32)

        raw_future = dev.raw_values[future_start:future_end, self.target_indices].astype(np.float32)

        norm_offset = dev.norm_offset[list(self.target_indices)].astype(np.float32)
        norm_scale = dev.norm_scale[list(self.target_indices)].astype(np.float32)
        norm_scale_abs = dev.norm_scale_abs[list(self.target_indices)].astype(np.float32)

        sample = {
            "x_enc": torch.from_numpy(x_enc),
            "x_mark_enc": torch.from_numpy(x_mark_enc),
            "x_dec": torch.from_numpy(x_dec),
            "x_mark_dec": torch.from_numpy(x_mark_dec),

            # normalized-space forecast target
            "y_future": torch.from_numpy(y_future),
            "future_observed": torch.from_numpy(
                dev.features[enc_end:future_end, self.mask_indices] > 0.5
            ),

            # raw-space forecast target and inverse-normalization metadata
            "raw_future": torch.from_numpy(raw_future),
            "norm_offset": torch.from_numpy(norm_offset),
            "norm_scale": torch.from_numpy(norm_scale),
            "norm_scale_abs": torch.from_numpy(norm_scale_abs),

            # absolute time / device aggregation metadata
            "device_idx": torch.tensor(dev_idx, dtype=torch.long),
            "start_idx": torch.tensor(s, dtype=torch.long),
            "enc_end": torch.tensor(enc_end, dtype=torch.long),
            "future_indices": torch.from_numpy(future_indices),
            "future_events": torch.from_numpy(future_events),
            "sample_id": dev.sample_id,
            "failure_time_h": torch.tensor([failure_time_h], dtype=torch.float32),
            "record_end_h": torch.tensor([dev.record_end_h], dtype=torch.float32),
            "event_observed_device": torch.tensor(
                [float(dev.event_observed_device)], dtype=torch.float32
            ),
            "life_fraction": torch.tensor([life_fraction], dtype=torch.float32),
            "anchor_hi": torch.tensor([anchor_hi], dtype=torch.float32),

            # lifetime labels
            "rul": torch.tensor([rul], dtype=torch.float32),
            "rul_valid": torch.tensor([rul_valid], dtype=torch.float32),
            "event_bin": torch.tensor(event_bin, dtype=torch.long),
            "event_observed": torch.tensor(event_observed, dtype=torch.float32),
            "anchor_time_h": torch.tensor([anchor_time], dtype=torch.float32),
            "anchor_index": torch.tensor(anchor_index, dtype=torch.long),   # anchor information for fan chart1
            "anchor_raw": torch.from_numpy(anchor_raw), # anchor information for fan chart2
        }
        if dev.original_norm is not None:
            sample["original_history"] = torch.from_numpy(dev.original_norm[enc_start:enc_end])
            sample["filter_variance"] = torch.from_numpy(dev.filter_covariance[anchor_index, :, 0, 0].copy())
        if dev.lifetime_features is not None:
            sample["lifetime_features"] = torch.from_numpy(dev.lifetime_features[enc_start:enc_end])
        if dev.ext_estimates is not None:
            sample["ext_estimate"] = torch.from_numpy(dev.ext_estimates[anchor_index])
            if dev.ext_rejection is not None:
                sample["ext_rejection"] = torch.from_numpy(dev.ext_rejection[anchor_index])
        if self.fhmr_enabled:
            sample.update(self._fhmr_sample(dev, anchor_index))
        if not self.drop_post_failure:
            eligible = not self._at_or_after_eol(dev, anchor_time)
            sample["lifetime_eligible"] = torch.tensor(eligible)
            if not eligible:
                sample["rul_valid"].zero_()
                sample["event_observed"].zero_()
        sample.update({key: weights[idx] for key, weights in self.lifetime_weights.items()})
        return sample


class DeviceInterleavedBatchSampler(Sampler[list[int]]):
    """Round-robin across device queues without changing window order within a device."""

    def __init__(self, dataset, batch_size, seed):
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.windows = len(dataset.index)
        groups = defaultdict(list)
        for row, (device, start) in enumerate(dataset.index):
            groups[device].append((start, row))
        self.device_rows = [tuple(row for _, row in sorted(groups[device])) for device in sorted(groups)]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        order = self.device_rows.copy()
        Random(self.seed + self.epoch).shuffle(order)
        active = deque(map(iter, order))
        batch = []
        while active:
            windows = active.popleft()
            row = next(windows, None)
            if row is None:
                continue
            active.append(windows)
            batch.append(row)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def __len__(self):
        return (self.windows + self.batch_size - 1) // self.batch_size


def build_dataloaders(args, *, include_calibration=False, train_post_eol_trajectory=False):
    strides = {role: window_stride(vars(args), role) for role in WINDOW_SPLITS}
    feature_dir = artifact_directory(args.feature_dir)
    manifest_path = feature_dir / "device_split.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing CFP-HI split manifest {manifest_path}. Run preprocess with the same seed "
            "and split settings to train CFP-HI and export compatible features."
        )
    with manifest_path.open(encoding="utf-8") as stream:
        provenance = json.load(stream)
    export_id = provenance.get("feature_export_id")
    if not isinstance(export_id, str) or not export_id:
        raise ValueError(f"Missing feature_export_id in {manifest_path}.")

    files = discover_feature_files(feature_dir, args.feature_pattern)
    devices = [load_device_npz(f, expected_export_id=export_id) for f in files]
    split = provenance.get("device_split")
    if split != make_device_split((d.sample_id for d in devices), args):
        raise ValueError(
            f"Device IDs or split settings differ from {manifest_path}. "
            "Use the matching feature export, seed and split ratios."
        )
    channels = tuple(getattr(args, "active_precursors", CHANNELS))
    if channels != tuple(provenance.get("precursor_channels", CHANNELS)):
        raise ValueError(f"{manifest_path}: exported precursors differ from {channels}.")
    for data in devices:
        if data.channels != channels:
            raise ValueError(f"{data.path}: precursor names conflict with the split manifest.")
        if "fixed_bin_width_h" in provenance:
            width = provenance["fixed_bin_width_h"]
            if (not np.isfinite(width) or width <= 0 or data.baseline_ready_h is None
                    or not np.isfinite(data.baseline_ready_h)
                    or not np.allclose(np.diff(data.events), width, rtol=1e-4, atol=1e-4)):
                raise ValueError(f"{data.path}: invalid fixed-grid export or missing baseline availability.")
        if hasattr(args, "enc_in") and data.features.shape[1] != args.enc_in:
            raise ValueError(f"{data.path}: exported {data.features.shape[1]} features, model expects "
                             f"{args.enc_in}. Use matching features or set enc_in and dec_in.")
    enhanced = getattr(args, "lifetime_inputs", "") == "degradation16"
    correction = getattr(args, "dynamic_lifetime", False)
    if devices[0].original_norm is not None:
        if not correction:
            for data in devices:
                data.ext_estimates = None
    elif enhanced or correction:
        mapping = export_mapping(feature_dir, export_id)
        for data in devices:
            evidence, ext = device_evidence(data, mapping, median_count=args.evidence_median_count,
                                            tau_h=args.evidence_tau_h, extrapolate=correction,
                                            trend_window_h=args.ext_trend_window_h)
            if enhanced:
                data.lifetime_features = evidence
            if correction:
                data.ext_estimates = ext
    by_id = {d.sample_id: d for d in devices}
    groups = {role: [by_id[name] for name in split[role]] for role in WINDOW_SPLITS if role in split}
    for role, group in groups.items():
        if any(device.split_role != role for device in group):
            raise ValueError(f"Saved CFP-HI device role conflicts with the {role} group in {manifest_path}.")
    train_subset = getattr(args, "train_device_subset", None)
    if train_subset is not None:
        selected = tuple(train_subset)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(split["train"]):
            raise ValueError("Training device subset must contain unique devices from the original training role.")
        groups["train"] = [by_id[name] for name in selected]
    target_indices = tuple(int(x.strip()) for x in args.target_indices.split(",") if x.strip())

    def make_ds(role, *, drop_post_failure=True):
        return RetNetWindowDataset(
            files=groups[role],
            seq_len=args.seq_len,
            label_len=args.label_len,
            pred_len=args.pred_len,
            target_indices=target_indices,
            stride=strides[role],
            hazard_bins=args.hazard_bins,
            hazard_bin_width_h=args.hazard_bin_width_h,
            time_norm_h=args.time_norm_h,
            drop_post_failure=drop_post_failure,
            fhmr_enabled=getattr(args, "fhmr_enabled", False),
            scale_tokens=getattr(args, "scale_tokens", 512),
            medium_stride=getattr(args, "medium_stride", 4),
            token_gap_norm_h=provenance.get("time_scale"),
            fhmr_residual=getattr(args, "fhmr_residual", False),
            device_balanced_lifetime_loss=role == "train" and getattr(args, "device_balanced_lifetime_loss", False),
        )
    
    train_set = make_ds("train", drop_post_failure=not train_post_eol_trajectory)
    val_set = make_ds("val") if groups["val"] else None
    test_set = make_ds("test")

    interleaved = getattr(args, "device_interleaved_sampling", False)
    if interleaved:
        train_batching = {"batch_sampler": DeviceInterleavedBatchSampler(train_set, args.batch_size, initial_seed(args))}
    else:
        train_batching = dict(batch_size=args.batch_size, drop_last=False,
                              shuffle=not (correction or getattr(args, "ordered_lifetime_windows", False)))
    train_loader = DataLoader(train_set, num_workers=args.num_workers, pin_memory=args.pin_memory, **train_batching)
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
    ) if val_set is not None else None
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        # shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
    )
    split_info = {
        "device_split": split,
        "feature_export_id": export_id,
        "fixed_bin_width_h": provenance.get("fixed_bin_width_h"),
        "raw_data_dir": provenance.get("raw_data_dir"),
        "window_strides": strides,
        "device_interleaved_sampling": interleaved,
        "train_files": [str(d.path) for d in groups["train"]],
        "val_files": [str(d.path) for d in groups["val"]],
        "test_files": [str(d.path) for d in groups["test"]],
        "train_windows": len(train_set),
        "val_windows": 0 if val_set is None else len(val_set),
        "test_windows": len(test_set),
    }

    if train_subset is not None:
        split_info["device_split"] = split | {"train": list(selected)}
        split_info["source_device_split"] = split
    if channels != CHANNELS:
        split_info["precursor_channels"] = list(channels)
        split_info["source_feature_export_id"] = provenance["source_feature_export_id"]
    if train_set.fhmr_enabled:
        split_info["fhmr_token_gap_norm_h"] = train_set.token_gap_norm_h
    if train_set.fhmr_residual:
        split_info["fhmr_stream_tokens"] = dict.fromkeys(RESIDUAL_FHMR_SCALES, train_set.seq_len)
    if train_post_eol_trajectory:
        split_info["train_post_eol_windows"] = train_set.post_eol_windows
    if train_set.lifetime_weight_summary:
        split_info["lifetime_training_weights"] = train_set.lifetime_weight_summary
    if include_calibration:
        cal_loader = None
        if groups.get("calibration"):
            cal_loader = DataLoader(make_ds("calibration"), batch_size=args.batch_size,
                                    num_workers=args.num_workers, pin_memory=args.pin_memory)
        split_info["calibration_windows"] = 0 if cal_loader is None else len(cal_loader.dataset)
        return train_loader, val_loader, test_loader, split_info, cal_loader
    return train_loader, val_loader, test_loader, split_info
