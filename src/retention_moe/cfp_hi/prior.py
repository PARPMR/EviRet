"""
hi_prior.py

CFP observation layer + bounded monotone state-space HI prior.

Purpose
-------
Given asynchronous precursor measurements:
    [(t_on,  Von), (t_th,  Vth), (t_rth, Rth), (t_vf, VF)]

this module builds a unified event-time sequence and computes:
    - normalized precursor features
    - mask / age / delta-time features
    - CFP observation prior o_k in [0, 1]
    - latent health index prior z_k in [0, 1]
    - HI rate dz/dt

The resulting feature tensor can be used as the input to RetNet or any
other long-sequence model.

Feature convention
------------------
Raw feature order:
    [Von, VF, Vth, Rth]

Output feature order for RetNet:
    [
        Von_norm,
        VF_norm,
        Vth_norm,
        Rth_norm,
        e_Von,
        e_Rth,
        CFP_obs,
        HI,
        HI_rate,
        obs_state_residual,
        mask_Von,
        mask_VF,
        mask_Vth,
        mask_Rth,
        age_Von,
        age_VF,
        age_Vth,
        age_Rth,
        delta_t, e_VF, e_Vth
    ]

Notes
-----
1. HI is a causal prior feature, not the final RUL output.
2. Von and Rth use explicit threshold normalization:
       Von failure threshold: 105% of Von_0
       Rth failure threshold: 120% of Rth_0
3. Strong VF and Vth use two-sided relative drift. Weak precursors use
   direction-adjusted healthy-prefix z-scores.
4. The state-space layer enforces bounded monotone HI evolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from retention_moe.cfp_hi.schema import RETNET_FEATURE_NAMES

ArrayLike = Union[np.ndarray, Sequence[float], torch.Tensor]
ChannelInput = Tuple[ArrayLike, ArrayLike]


RAW_FEATURE_NAMES = ["Von", "VF", "Vth", "Rth"]



@dataclass
class BaselineStats:
    """
    Baseline statistics for a single device or a device population.

    The simplest and most common use is to estimate these statistics from the
    first few healthy measurements of each channel.

    Attributes
    ----------
    von0, vf0, vth0, rth0:
        Healthy baseline mean for each precursor.
    vf_std, vth_std:
        Healthy baseline standard deviation for VF and Vth.
    vf_direction, vth_direction:
        Direction correction. Use +1 if the precursor increases with degradation,
        -1 if it decreases with degradation.
    """

    von0: float
    vf0: float
    vth0: float
    rth0: float
    vf_std: float = 1.0
    vth_std: float = 1.0
    vf_direction: float = 1.0
    vth_direction: float = 1.0

    von_std: float = 1.0
    rth_std: float = 1.0

    @classmethod
    def from_healthy_prefix(
        cls,
        ton: ArrayLike,
        von: ArrayLike,
        t_th: ArrayLike,
        vth: ArrayLike,
        t_rth: ArrayLike,
        rth: ArrayLike,
        t_vf: ArrayLike,
        vf: ArrayLike,
        n_healthy: int = 10,
        vf_direction: float = 1.0,
        vth_direction: float = 1.0,
        eps: float = 1e-8,
    ) -> "BaselineStats":
        """Estimate baseline statistics from the first n_healthy points."""

        del ton, t_th, t_rth, t_vf  # timestamps are not needed for baseline means

        von_np = _to_numpy_1d(von)
        vf_np = _to_numpy_1d(vf)
        vth_np = _to_numpy_1d(vth)
        rth_np = _to_numpy_1d(rth)

        if min(len(von_np), len(vf_np), len(vth_np), len(rth_np)) == 0:
            raise ValueError("Each precursor must contain at least one measurement.")

        def prefix_mean(x: np.ndarray) -> float:
            return float(np.mean(x[: max(1, min(n_healthy, len(x)))]))

        def prefix_std(x: np.ndarray) -> float:
            xh = x[: max(1, min(n_healthy, len(x)))]
            if len(xh) <= 1:
                return 1.0
            return float(max(np.std(xh, ddof=1), eps))

        return cls(
            von0=prefix_mean(von_np),
            vf0=prefix_mean(vf_np),
            vth0=prefix_mean(vth_np),
            rth0=prefix_mean(rth_np),
            von_std=prefix_std(von_np),
            rth_std=prefix_std(rth_np),
            vf_std=prefix_std(vf_np),
            vth_std=prefix_std(vth_np),
            vf_direction=float(vf_direction),
            vth_direction=float(vth_direction),
        )


@dataclass
class HIPriorConfig:
    """
    Configuration for HI-prior construction.

    time_scale:
        Divisor for delta_t and age. Use a physically meaningful unit such as
        one sampling interval, 250 cycles, 1 hour, or 1 day.
    von_failure_ratio:
        Failure threshold ratio for Von. 1.05 means 105% of Von_0.
    rth_failure_ratio:
        Failure threshold ratio for Rth. 1.20 means 120% of Rth_0.
    max_event_points:
        Optional downsampling cap for very long union timestamp sequences.
    """

    time_scale: float = 1.0 # 归一化时间
    von_failure_ratio: float = 1.05
    rth_failure_ratio: float = 1.20
    n_healthy: int = 10
    eps: float = 1e-8
    max_event_points: Optional[int] = None


    roles: tuple[str, ...] | None = ("strong", "strong", "strong", "strong")
    vf_threshold_fraction: float = 0.20
    vth_threshold_fraction: float = 0.20

    def __post_init__(self):
        if self.roles is None:
            return
        if len(self.roles) != 4 or set(self.roles) - {"strong", "weak"} or "strong" not in self.roles:
            raise ValueError("Specify four strong/weak roles, including at least one strong precursor.")
        thresholds = (self.von_failure_ratio - 1, self.vf_threshold_fraction,
                      self.vth_threshold_fraction, self.rth_failure_ratio - 1)
        if not all(np.isfinite(v) and v > 0 for v in thresholds):
            raise ValueError("All relative thresholds must be positive and finite.")


def evidence_distance(x, index):
    """VF and Vth have two-sided relative limits. Von and Rth use upward drift."""
    return x.abs() if index in (1, 2) else x


def _to_numpy_1d(x: ArrayLike) -> np.ndarray:
    """Convert list / numpy / torch tensor to a 1-D float numpy array."""

    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    return arr


def _validate_time_value_pair(t: np.ndarray, v: np.ndarray, name: str) -> None:
    # validate length, finite, sorted
    if len(t) != len(v):
        raise ValueError(f"{name}: timestamp length and value length differ: {len(t)} vs {len(v)}.")
    if len(t) == 0:
        raise ValueError(f"{name}: empty input.")
    if np.any(~np.isfinite(t)) or np.any(~np.isfinite(v)):
        raise ValueError(f"{name}: timestamps and values must be finite.")
    if np.any(np.diff(t) < 0):
        raise ValueError(f"{name}: timestamps must be sorted in non-decreasing order.")


def _as_sorted_unique_events(
    channels: Dict[str, ChannelInput],
    max_event_points: Optional[int] = None,
) -> np.ndarray:
    """Build union event timestamps."""

    times: List[np.ndarray] = []
    for name, (t, v) in channels.items():
        t_np = _to_numpy_1d(t)
        v_np = _to_numpy_1d(v)
        _validate_time_value_pair(t_np, v_np, name)
        times.append(t_np)

    events = np.unique(np.concatenate(times))
    events.sort()

    if max_event_points is not None and len(events) > max_event_points:
        idx = np.linspace(0, len(events) - 1, max_event_points).round().astype(int)
        events = events[idx]

    return events

def build_reference_events(
    channels,
    mode="fixed_length",
    target_len=1024,
    bin_width=None,
    max_event_points=None,
):
    """
    Modified _as_sorted_unique_events
    Build reference event timestamps.

    mode:
        "union"        : original strict union timestamp
        "fixed_length" : linspace(t_min, t_max, target_len)
        "fixed_width"  : arange(t_min, t_max, bin_width)
        "cycle"        : grid from test time zero through the end of the final cycle
    """
    times = []
    for name, (t, v) in channels.items():
        t_np = _to_numpy_1d(t)
        v_np = _to_numpy_1d(v)
        _validate_time_value_pair(t_np, v_np, name)
        times.append(t_np)

    t_min = min(t[0] for t in times)
    t_max = max(t[-1] for t in times)

    if mode == "union":
        events = np.unique(np.concatenate(times))
        events.sort()

    elif mode == "fixed_length":
        events = np.linspace(t_min, t_max, target_len)

    elif mode == "fixed_width":
        if bin_width is None or not np.isfinite(bin_width) or bin_width <= 0:
            raise ValueError("bin_width must be positive when mode='fixed_width'.")
        events = t_min + np.arange(int(np.floor((t_max - t_min) / bin_width)) + 1) * bin_width

    elif mode == "cycle":
        if bin_width is None or not np.isfinite(bin_width) or bin_width <= 0:
            raise ValueError("Cycle width must be finite and positive.")
        if not np.isfinite(t_min) or not np.isfinite(t_max) or t_min < 0:
            raise ValueError("Cycle alignment needs finite, non-negative elapsed test timestamps.")
        cycle_count = math.ceil(t_max / bin_width)
        # Keep float64 boundaries for assigning observations to cycles.
        events = np.arange(cycle_count + 1, dtype=np.float64) * bin_width
        if events[-1] < t_max:
            events[-1] = t_max
        if max_event_points is not None and len(events) > max_event_points:
            raise ValueError("Cycle alignment cannot subsample the regular cycle grid.")
        return events
    else:
        raise ValueError("mode must be one of ['union', 'fixed_length', 'fixed_width', 'cycle'].")

    if max_event_points is not None and len(events) > max_event_points:
        idx = np.linspace(0, len(events) - 1, max_event_points).round().astype(int)
        events = events[idx]

    return events.astype(np.float32)


class WindowEventAligner:
    """
    Modified AsyncEventAligner
    Align asynchronous measurements to a reference time axis using causal windows.

    For each reference event t_k, observations in (t_{k-1}, t_k] are aggregated.
    If no observation exists in the window, the latest previous value is carried forward.
    """

    def __init__(
        self,
        config,
        mode="fixed_length",
        target_len=1024,
        bin_width=None,
        aggregate="last",
    ):
        self.config = config
        self.mode = mode
        self.target_len = target_len
        self.bin_width = bin_width
        self.aggregate = aggregate

    def _aggregate_window(self, t_win, v_win):
        if self.aggregate == "last":
            return float(v_win[-1]), float(t_win[-1])
        if self.aggregate == "mean":
            return float(np.mean(v_win)), float(t_win[-1])
        if self.aggregate == "median":
            return float(np.median(v_win)), float(t_win[-1])
        raise ValueError("aggregate must be one of ['last', 'mean', 'median'].")

    def align(
        self,
        ton_von,
        t_th_vth,
        t_rth_rth,
        t_vf_vf,
        *,
        initial_values=None,
        reference_events=None,
    ):
        channels = {
            "Von": ton_von,
            "VF": t_vf_vf,
            "Vth": t_th_vth,
            "Rth": t_rth_rth,
        }

        if reference_events is None:
            events = build_reference_events(
                channels,
                mode=self.mode,
                target_len=self.target_len,
                bin_width=self.bin_width,
                max_event_points=self.config.max_event_points,
            )
        else:
            events = np.asarray(reference_events, dtype=np.float64)
            if (self.mode != "cycle" or self.bin_width is None or not np.isfinite(self.bin_width)
                    or self.bin_width <= 0 or events.ndim != 1 or not len(events)
                    or not np.array_equal(events, np.arange(len(events)) * self.bin_width)):
                raise ValueError("Reference events must match the regular cycle grid.")

        L = len(events)
        C = len(RAW_FEATURE_NAMES)

        values = np.zeros((L, C), dtype=np.float32)
        mask = np.zeros((L, C), dtype=np.float32)
        age = np.zeros((L, C), dtype=np.float32)

        for c_idx, name in enumerate(RAW_FEATURE_NAMES):
            t_np = _to_numpy_1d(channels[name][0])
            v_np = _to_numpy_1d(channels[name][1])
            _validate_time_value_pair(t_np, v_np, name)

            ptr = 0
            if self.mode == "cycle":
                last_value = float(initial_values[c_idx]) if initial_values is not None else 0.0
                last_time = 0.0
            else:
                last_value = float(v_np[0])
                last_time = float(t_np[0])

            for k, tk in enumerate(events):
                if k == 0:
                    left = -np.inf
                else:
                    left = events[k - 1]

                right = tk

                start_ptr = ptr
                while ptr < len(t_np) and t_np[ptr] <= right:
                    ptr += 1

                # 当前窗口内观测：(left, right]
                win_mask = t_np[start_ptr:ptr] > left
                t_win = t_np[start_ptr:ptr][win_mask]
                v_win = v_np[start_ptr:ptr][win_mask]

                if len(t_win) > 0:
                    last_value, last_time = self._aggregate_window(t_win, v_win)
                    mask[k, c_idx] = 1.0
                else:
                    mask[k, c_idx] = 0.0

                values[k, c_idx] = last_value
                age[k, c_idx] = max(0.0, float(tk - last_time)) / max(self.config.time_scale, self.config.eps)

        delta_t = np.zeros((L, 1), dtype=np.float32)
        if L > 1:
            delta_t[1:, 0] = np.diff(events).astype(np.float32) / max(self.config.time_scale, self.config.eps)

        return {
            "events": events.astype(np.float32),
            "values": values,
            "mask": mask,
            "age": age,
            "delta_t": delta_t,
        }


class AsyncEventAligner:
    """
    Align asynchronous precursor measurements to a union event-time sequence.

    At each event time, the latest available observation is carried forward.
    The module also returns:
        - mask: whether the channel has a true observation at the current event
        - age: elapsed time since the latest true observation of the channel
        - delta_t: elapsed time since previous event
    """

    def __init__(self, config: HIPriorConfig):
        self.config = config

    def align(
        self,
        ton_von: ChannelInput,
        t_th_vth: ChannelInput,
        t_rth_rth: ChannelInput,
        t_vf_vf: ChannelInput,
    ) -> Dict[str, np.ndarray]:
        """
        Parameters
        ----------
        ton_von:
            Tuple (t_on, Von).
        t_th_vth:
            Tuple (t_th, Vth).
        t_rth_rth:
            Tuple (t_rth, Rth).
        t_vf_vf:
            Tuple (t_vf, VF).

        Returns
        -------
        A dictionary with:
            events: [L]
            values: [L, 4], order [Von, VF, Vth, Rth]
            mask:   [L, 4]
            age:    [L, 4], normalized by config.time_scale
            delta_t:[L, 1], normalized by config.time_scale
        """

        channels: Dict[str, ChannelInput] = {
            "Von": ton_von,
            "VF": t_vf_vf,
            "Vth": t_th_vth,
            "Rth": t_rth_rth,
        }

        events = _as_sorted_unique_events(channels, self.config.max_event_points)
        L = len(events)
        C = len(RAW_FEATURE_NAMES)

        values = np.zeros((L, C), dtype=np.float32)
        mask = np.zeros((L, C), dtype=np.float32)
        age = np.zeros((L, C), dtype=np.float32)

        for c_idx, name in enumerate(RAW_FEATURE_NAMES):
            t_np = _to_numpy_1d(channels[name][0])
            v_np = _to_numpy_1d(channels[name][1])

            ptr = 0
            last_value = float(v_np[0])
            last_time = float(t_np[0])

            for k, tk in enumerate(events):
                # Move pointer to the latest observation at or before tk.
                has_current_observation = False
                while ptr < len(t_np) and t_np[ptr] <= tk:
                    if math.isclose(float(t_np[ptr]), float(tk), rel_tol=0.0, abs_tol=1e-12):
                        has_current_observation = True
                    last_value = float(v_np[ptr])
                    last_time = float(t_np[ptr])
                    ptr += 1

                values[k, c_idx] = last_value
                mask[k, c_idx] = 1.0 if has_current_observation else 0.0
                age[k, c_idx] = max(0.0, float(tk - last_time)) / max(self.config.time_scale, self.config.eps)

        delta_t = np.zeros((L, 1), dtype=np.float32)
        if L > 1:
            delta_t[1:, 0] = np.diff(events).astype(np.float32) / max(self.config.time_scale, self.config.eps)

        return {
            "events": events.astype(np.float32),
            "values": values,
            "mask": mask,
            "age": age,
            "delta_t": delta_t,
        }


class PrecursorNormalizer:
    """
    Convert raw precursor values into normalized features and threshold evidence.

    Raw feature order:
        [Von, VF, Vth, Rth]

    Normalized feature order:
        [Von_norm, VF_norm, Vth_norm, Rth_norm]

    Evidence:
        e_Von and e_Rth use explicit failure thresholds.
    """

    def __init__(self, baseline: BaselineStats, config: HIPriorConfig):
        self.baseline = baseline
        self.config = config

    def affine(self):
        b, c = self.baseline, self.config
        if c.roles is None:
            return [0., b.vf0, b.vth0, 0.], [b.von0, b.vf_std/b.vf_direction,
                                               b.vth_std/b.vth_direction, b.rth0]
        centers = (b.von0, b.vf0, b.vth0, b.rth0)
        fractions = (c.von_failure_ratio - 1, c.vf_threshold_fraction,
                     c.vth_threshold_fraction, c.rth_failure_ratio - 1)
        weak_scales = (b.von_std, b.vf_std/b.vf_direction, b.vth_std/b.vth_direction, b.rth_std)
        scales = []
        for center, fraction, weak_scale, role in zip(centers, fractions, weak_scales, c.roles):
            if role == "strong" and abs(center) < c.eps:
                raise ValueError("Relative threshold normalization requires a nonzero healthy baseline.")
            scales.append(abs(center) * fraction if role == "strong" else weak_scale)
        return centers, scales

    def transform_numpy(self, values: np.ndarray) -> Dict[str, np.ndarray]:
        x = torch.as_tensor(values, dtype=torch.float32).unsqueeze(0)
        out = self.transform_torch(x)
        return {k: v.squeeze(0).detach().cpu().numpy() for k, v in out.items()}

    def transform_torch(self, values: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        values:
            Tensor [B, L, 4], raw order [Von, VF, Vth, Rth].
        """

        if values.ndim != 3 or values.shape[-1] != 4:
            raise ValueError("values must have shape [B, L, 4] in order [Von, VF, Vth, Rth].")

        if self.config.roles is not None:
            centers, scales = self.affine()
            x = (values - values.new_tensor(centers)) / values.new_tensor(scales)
            return {"x_norm": x, "u_von": x[..., :1], "u_rth": x[..., 3:4]}

        eps = self.config.eps
        b = self.baseline

        von = values[..., 0]
        vf = values[..., 1]
        vth = values[..., 2]
        rth = values[..., 3]

        von_ratio = von / max(b.von0, eps)
        rth_ratio = rth / max(b.rth0, eps)
        vf_std = b.vf_direction * (vf - b.vf0) / max(b.vf_std, eps)
        vth_std = b.vth_direction * (vth - b.vth0) / max(b.vth_std, eps)

        x_norm = torch.stack([von_ratio, vf_std, vth_std, rth_ratio], dim=-1)

        u_von = (von_ratio - 1.0) / max(self.config.von_failure_ratio - 1.0, eps)
        u_rth = (rth_ratio - 1.0) / max(self.config.rth_failure_ratio - 1.0, eps)

        return {
            "x_norm": x_norm,
            "u_von": u_von.unsqueeze(-1),
            "u_rth": u_rth.unsqueeze(-1),
        }


class CFPObservationLayer(nn.Module):
    """
    Learnable CFP observation layer.

    Inputs
    ------
    x_norm:
        [B, L, 4], normalized features [Von_norm, VF_norm, Vth_norm, Rth_norm].
    u_von, u_rth:
        [B, L, 1], threshold-normalized distances.
    mask:
        [B, L, 4], observation mask.
    age:
        [B, L, 4], normalized observation age.

    Outputs
    -------
    cfp_obs:
        [B, L, 1], current degradation evidence in [0, 1].
    e_von, e_rth:
        [B, L, 1], bounded threshold evidence.
    """

    def __init__(self, hidden_dim: int = 32, roles=None):
        super().__init__()

        self.roles = roles
        if roles is not None:
            self.beta_voltage = nn.Parameter(torch.ones(2))
        self.beta_von = nn.Parameter(torch.tensor(1.0))
        self.beta_rth = nn.Parameter(torch.tensor(1.0))

        # Inputs:
        #   evidence 4: e_von, e_vf, e_vth, e_rth
        #   interactions 4
        #   mask 4
        #   reliability 4
        #   age 4
        self.net = nn.Sequential(
            nn.Linear(20 if roles is None else 24, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _bounded_phi(u: torch.Tensor, beta_raw: torch.Tensor) -> torch.Tensor:
        u_clip = torch.clamp(u, 0.0, 1.0)
        beta = F.softplus(beta_raw) + 1e-6
        return torch.log1p(beta * u_clip) / torch.log1p(beta)

    def forward(
        self,
        x_norm: torch.Tensor,
        u_von: torch.Tensor,
        u_rth: torch.Tensor,
        mask: torch.Tensor,
        age: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if x_norm.shape[-1] != 4:
            raise ValueError("x_norm must have shape [B, L, 4].")

        if self.roles is None:
            e_von = self._bounded_phi(u_von, self.beta_von)
            e_rth = self._bounded_phi(u_rth, self.beta_rth)
            e_vf, e_vth = torch.sigmoid(x_norm[..., 1:3]).split(1, dim=-1)
        else:
            betas = (self.beta_von, *self.beta_voltage.unbind(), self.beta_rth)
            evidence_terms = []
            for i, (role, beta) in enumerate(zip(self.roles, betas)):
                x = x_norm[..., i:i+1]
                if role == "strong":
                    evidence_terms.append(self._bounded_phi(evidence_distance(x, i), beta))
                else:
                    evidence_terms.append(torch.sigmoid(x))
            e_von, e_vf, e_vth, e_rth = evidence_terms

        evidence = torch.cat([e_von, e_vf, e_vth, e_rth], dim=-1)

        # Interaction terms capture joint degradation information.
        interactions = torch.cat(
            [
                e_von * e_rth,
                e_von * e_vth,
                e_rth * e_vf,
                e_vth * e_vf,
            ],
            dim=-1,
        )

        # Reliability decays when a carried-forward value becomes old.
        reliability = mask + (1.0 - mask) * torch.exp(-torch.clamp(age, min=0.0))

        inp = torch.cat([evidence, interactions, mask, reliability, age], dim=-1)   # [B, L, 20]
        if self.roles is not None:
            inp = torch.cat([inp, x_norm], dim=-1)
        cfp_obs = torch.sigmoid(self.net(inp))  # [B, L, 1]

        return {
            "cfp_obs": cfp_obs,
            "e_von": e_von,
            "e_rth": e_rth,
            "e_vf": e_vf,
            "e_vth": e_vth,
            "aux_evidence": torch.cat([e_vf, e_vth], dim=-1),
        }


class BoundedMonotoneStateSpaceHI(nn.Module):
    """
    Bounded monotone continuous-time state-space HI layer.

    State transition:
        z_prior = 1 - (1 - z_prev) * exp(-lambda_k * delta_t_k)

    Observation correction:
        z_k = z_prior + rho_k * ReLU(o_k - z_prior)

    This enforces:
        0 <= z_k <= 1
        z_k is non-decreasing under non-negative delta_t
    """

    def __init__(self, hidden_dim: int = 32, min_delta_t: float = 1e-6):
        super().__init__()
        self.min_delta_t = min_delta_t

        # Inputs: z_prev, cfp_obs, delta_t, mean_mask, mean_age
        self.rate_net = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.update_net = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        cfp_obs: torch.Tensor,
        delta_t: torch.Tensor,
        mask: torch.Tensor,
        age: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if cfp_obs.ndim != 3 or cfp_obs.shape[-1] != 1:
            raise ValueError("cfp_obs must have shape [B, L, 1].")
        if delta_t.shape != cfp_obs.shape:
            raise ValueError("delta_t must have shape [B, L, 1].")

        B, L, _ = cfp_obs.shape
        device = cfp_obs.device
        dtype = cfp_obs.dtype

        z = torch.zeros(B, 1, device=device, dtype=dtype)   # [B, 1]
        z_seq: List[torch.Tensor] = []
        rate_seq: List[torch.Tensor] = []

        mean_mask = mask.mean(dim=-1, keepdim=True)
        mean_age = age.mean(dim=-1, keepdim=True)

        for k in range(L):
            o_k = cfp_obs[:, k, :]
            dt_k = torch.clamp(delta_t[:, k, :], min=self.min_delta_t)

            context = torch.cat(
                [
                    z,
                    o_k,
                    dt_k,
                    mean_mask[:, k, :],
                    mean_age[:, k, :],
                ],
                dim=-1,
            )

            lam = F.softplus(self.rate_net(context))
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
            rho = torch.sigmoid(self.update_net(update_context))

            z_new = z_prior + rho * F.relu(o_k - z_prior)
            z_new = torch.clamp(z_new, 0.0, 1.0)

            hi_rate = (z_new - z) / dt_k

            z = z_new
            z_seq.append(z.unsqueeze(1))
            rate_seq.append(hi_rate.unsqueeze(1))

        hi = torch.cat(z_seq, dim=1)    # [B, L, 1]
        hi_rate = torch.cat(rate_seq, dim=1)    # [B, L, 1]

        return {
            "hi": hi,
            "hi_rate": hi_rate,
        }


class HIPriorModule(nn.Module):
    """
    End-to-end HI prior module.

    This module assumes data have already been aligned into:
        values  [B, L, 4]
        mask    [B, L, 4]
        age     [B, L, 4]
        delta_t [B, L, 1]

    For raw asynchronous arrays, use HIPriorBuilder.
    """

    def __init__(
        self,
        baseline: BaselineStats,
        config: Optional[HIPriorConfig] = None,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.config = config or HIPriorConfig()
        self.baseline = baseline
        self.normalizer = PrecursorNormalizer(baseline, self.config)
        self.cfp_layer = CFPObservationLayer(hidden_dim=hidden_dim, roles=self.config.roles)
        self.state_layer = BoundedMonotoneStateSpaceHI(hidden_dim=hidden_dim)

    def forward(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        age: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        norm = self.normalizer.transform_torch(values)

        cfp = self.cfp_layer(
            x_norm=norm["x_norm"],
            u_von=norm["u_von"],
            u_rth=norm["u_rth"],
            mask=mask,
            age=age,
        )
        state = self.state_layer(
            cfp_obs=cfp["cfp_obs"],
            delta_t=delta_t,
            mask=mask,
            age=age,
        )

        hi = state["hi"]
        hi_rate = state["hi_rate"]
        obs_state_residual = cfp["cfp_obs"] - hi    # 当前观测证据与隐含退化状态之间的偏差

        retnet_features = torch.cat(
            [
                norm["x_norm"],
                cfp["e_von"],
                cfp["e_rth"],
                cfp["cfp_obs"],
                hi,
                hi_rate,
                obs_state_residual,
                mask,
                age,
                delta_t,
                cfp["e_vf"],
                cfp["e_vth"],
            ],
            dim=-1,
        )

        return {
            "retnet_features": retnet_features,
            "x_norm": norm["x_norm"],
            "e_von": cfp["e_von"],
            "e_rth": cfp["e_rth"],
            "e_vf": cfp["e_vf"],
            "e_vth": cfp["e_vth"],
            "cfp_obs": cfp["cfp_obs"],
            "hi": hi,
            "hi_rate": hi_rate,
            "obs_state_residual": obs_state_residual,
            "mask": mask,
            "age": age,
            "delta_t": delta_t,
        }


class HIPriorBuilder:
    """
    High-level API from asynchronous arrays to RetNet-ready HI-prior features.
    """

    def __init__(
        self,
        baseline: BaselineStats,
        config: Optional[HIPriorConfig] = None,
        hidden_dim: int = 32,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.config = config or HIPriorConfig()
        self.baseline = baseline
        # self.aligner = AsyncEventAligner(self.config)
        self.aligner = WindowEventAligner(
            config=self.config,
            mode="fixed_length",
            target_len=1024,
            bin_width=None,
            aggregate="last",
        )
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.module = HIPriorModule(
            baseline=baseline,
            config=self.config,
            hidden_dim=hidden_dim,
        ).to(self.device)

    def build_numpy(
        self,
        ton_von: ChannelInput,
        t_th_vth: ChannelInput,
        t_rth_rth: ChannelInput,
        t_vf_vf: ChannelInput,
        no_grad: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Build HI-prior features from asynchronous numpy/list inputs.

        Returns numpy arrays. Shapes:
            events:          [L]
            retnet_features: [L, 21]
            hi:              [L, 1]
            cfp_obs:         [L, 1]
        """

        aligned = self.aligner.align(
            ton_von=ton_von,
            t_th_vth=t_th_vth,
            t_rth_rth=t_rth_rth,
            t_vf_vf=t_vf_vf,
        )

        values = torch.as_tensor(aligned["values"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask = torch.as_tensor(aligned["mask"], dtype=torch.float32, device=self.device).unsqueeze(0)
        age = torch.as_tensor(aligned["age"], dtype=torch.float32, device=self.device).unsqueeze(0)
        delta_t = torch.as_tensor(aligned["delta_t"], dtype=torch.float32, device=self.device).unsqueeze(0)

        if no_grad:
            with torch.no_grad():
                out = self.module(values, mask, age, delta_t)
        else:
            out = self.module(values, mask, age, delta_t)

        result: Dict[str, np.ndarray] = {"events": aligned["events"]}
        for k, v in out.items():
            result[k] = v.squeeze(0).detach().cpu().numpy()
        result["raw_values"] = aligned["values"]
        return result

    def build_torch(
        self,
        ton_von: ChannelInput,
        t_th_vth: ChannelInput,
        t_rth_rth: ChannelInput,
        t_vf_vf: ChannelInput,
        no_grad: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Build HI-prior features from asynchronous inputs and return torch tensors.

        This method is useful when the HI prior module is trained jointly with
        the downstream RetNet model.
        """

        aligned = self.aligner.align(
            ton_von=ton_von,
            t_th_vth=t_th_vth,
            t_rth_rth=t_rth_rth,
            t_vf_vf=t_vf_vf,
        )

        values = torch.as_tensor(aligned["values"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask = torch.as_tensor(aligned["mask"], dtype=torch.float32, device=self.device).unsqueeze(0)
        age = torch.as_tensor(aligned["age"], dtype=torch.float32, device=self.device).unsqueeze(0)
        delta_t = torch.as_tensor(aligned["delta_t"], dtype=torch.float32, device=self.device).unsqueeze(0)

        if no_grad:
            with torch.no_grad():
                out = self.module(values, mask, age, delta_t)
        else:
            out = self.module(values, mask, age, delta_t)

        out["events"] = torch.as_tensor(aligned["events"], dtype=torch.float32, device=self.device).unsqueeze(0)
        out["raw_values"] = values
        return out


def hi_regularization_loss(
    hi: torch.Tensor,
    cfp_obs: Optional[torch.Tensor] = None,
    healthy_mask: Optional[torch.Tensor] = None,
    failure_mask: Optional[torch.Tensor] = None,
    lambda_obs: float = 0.1,
    lambda_smooth: float = 0.1,
    lambda_healthy: float = 1.0,
    lambda_failure: float = 1.0,
) -> torch.Tensor:
    """
    Optional regularization loss for pretraining or weakly constraining HI.

    Parameters
    ----------
    hi:
        [B, L, 1]
    cfp_obs:
        [B, L, 1], optional CFP observation. If given, a weak observation
        consistency loss is applied.
    healthy_mask:
        [B, L, 1] boolean / float mask. HI is encouraged to be 0.
    failure_mask:
        [B, L, 1] boolean / float mask. HI is encouraged to be 1.

    Returns
    -------
    Scalar tensor.
    """

    loss = hi.new_tensor(0.0)

    # State monotonicity is already enforced by the layer, but this protects
    # against future modifications.
    diff = hi[:, 1:, :] - hi[:, :-1, :]
    monotone_penalty = F.relu(-diff).mean() # 惩罚 diff 为负的情况
    loss = loss + monotone_penalty

    if hi.shape[1] > 2:
        d1 = hi[:, 1:, :] - hi[:, :-1, :]
        d2 = d1[:, 1:, :] - d1[:, :-1, :]   # 二阶差分 d2 越小，说明 hi 越平滑
        loss = loss + lambda_smooth * torch.abs(d2).mean()

    if cfp_obs is not None:
        # Allow HI to be smoother than cfp_obs, so this is deliberately weak.
        loss = loss + lambda_obs * F.smooth_l1_loss(hi, cfp_obs)

    if healthy_mask is not None:
        hm = healthy_mask.to(dtype=hi.dtype)
        denom = hm.sum().clamp_min(1.0)
        loss = loss + lambda_healthy * ((hi ** 2) * hm).sum() / denom

    if failure_mask is not None:
        fm = failure_mask.to(dtype=hi.dtype)
        denom = fm.sum().clamp_min(1.0)
        loss = loss + lambda_failure * (((hi - 1.0) ** 2) * fm).sum() / denom

    return loss


def make_demo_data() -> Tuple[ChannelInput, ChannelInput, ChannelInput, ChannelInput]:
    """
    Create a small asynchronous synthetic example.

    Returns
    -------
    ton_von, t_th_vth, t_rth_rth, t_vf_vf
    """

    rng = np.random.default_rng(42)

    # ton = np.arange(0, 5001, 250)
    # t_th = np.arange(0, 5001, 500)
    # t_rth = np.arange(0, 5001, 750)
    # t_vf = np.arange(0, 5001, 400)

    ton = np.sort(rng.uniform(low=0.0, high=5000.0, size=1000))
    t_th = np.sort(rng.uniform(low=0.0, high=5000.0, size=950))
    t_rth = np.sort(rng.uniform(low=0.0, high=5000.0, size=900))
    t_vf = np.sort(rng.uniform(low=0.0, high=5000.0, size=1100))

    # Synthetic degradation signals.
    von = 2.00 * (1.0 + 0.05 * (ton / ton.max()) ** 2.2) + rng.normal(0, 0.002, len(ton))
    rth = 1.50 * (1.0 + 0.20 * (t_rth / t_rth.max()) ** 1.7) + rng.normal(0, 0.003, len(t_rth))
    vth = 3.20 - 0.12 * (t_th / t_th.max()) ** 1.4 + rng.normal(0, 0.01, len(t_th))
    vf = 1.10 + 0.04 * (t_vf / t_vf.max()) ** 1.2 + rng.normal(0, 0.004, len(t_vf))

    ton_von = (ton, von)
    t_th_vth = (t_th, vth)
    t_rth_rth = (t_rth, rth)
    t_vf_vf = (t_vf, vf)
    print(f"Generated synthetic data with lengths: Von={len(ton)}, Vth={len(t_th)}, Rth={len(t_rth)}, VF={len(t_vf)}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(ton, von, "o-")
    axes[0, 0].set_xlabel("Time [ms]")
    axes[0, 0].set_ylabel("Von [V]")
    axes[0, 0].grid()

    axes[0, 1].plot(t_th, vth, "o-")
    axes[0, 1].set_xlabel("Time [ms]")
    axes[0, 1].set_ylabel("Vth [V]")
    axes[0, 1].grid()

    axes[1, 0].plot(t_rth, rth, "o-")
    axes[1, 0].set_xlabel("Time [ms]")
    axes[1, 0].set_ylabel("Rth [V]")
    axes[1, 0].grid()

    axes[1, 1].plot(t_vf, vf, "o-")
    axes[1, 1].set_xlabel("Time [ms]")
    axes[1, 1].set_ylabel("VF [V]")
    axes[1, 1].grid()

    plt.tight_layout()
    plt.show()

    return ton_von, t_th_vth, t_rth_rth, t_vf_vf


if __name__ == "__main__":
    ton_von, t_th_vth, t_rth_rth, t_vf_vf = make_demo_data()    # generate synthetic data

    baseline = BaselineStats.from_healthy_prefix(
        ton=ton_von[0],
        von=ton_von[1],
        t_th=t_th_vth[0],
        vth=t_th_vth[1],
        t_rth=t_rth_rth[0],
        rth=t_rth_rth[1],
        t_vf=t_vf_vf[0],
        vf=t_vf_vf[1],
        n_healthy=3,
        vf_direction=1.0,
        vth_direction=-1.0,
    )

    config = HIPriorConfig(
        time_scale=250.0,
        von_failure_ratio=1.05,
        rth_failure_ratio=1.20,
        n_healthy=3,
    )

    builder = HIPriorBuilder(
        baseline=baseline,
        config=config,
        hidden_dim=32,
        device="cuda:0",   # "cuda:0", "cpu"
    )

    result = builder.build_numpy(
        ton_von=ton_von,
        t_th_vth=t_th_vth,
        t_rth_rth=t_rth_rth,
        t_vf_vf=t_vf_vf,
        no_grad=True,
    )

    print("events shape:", result["events"].shape)
    print("RetNet feature names:", RETNET_FEATURE_NAMES)
    print("retnet_features shape:", result["retnet_features"].shape)
    print("HI first 5:", result["hi"][:5].reshape(-1))
    print("HI last 5:", result["hi"][-5:].reshape(-1))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(result["events"], result["hi"], "o-", label="HI Prior")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("HI")
    ax.grid()
    ax.legend()
    plt.tight_layout()
    plt.show()
