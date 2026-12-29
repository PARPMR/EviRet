from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from retention_moe.cfp_hi.kalman import filter_precursors
from retention_moe.cfp_hi.prior import (
    AsyncEventAligner,
    BaselineStats,
    BoundedMonotoneStateSpaceHI,
    CFPObservationLayer,
    HIPriorConfig,
    PrecursorNormalizer,
    WindowEventAligner,
    evidence_distance,
)
from retention_moe.cfp_hi.schema import (
    DISTANCE,
    FILTER_FEATURE_NAMES,
    LifetimeSchema,
    OBSERVATION_FEATURE_NAMES,
    RESIDUAL,
    RETNET_FEATURE_NAMES,
    TREND,
)
from retention_moe.training.optimization import build_scheduler, current_lr, step_scheduler


@dataclass(frozen=True)
class Measurements:
    """Aligned physical observations. Labels and filtered/HI states are excluded."""

    name: str
    time: np.ndarray
    raw: np.ndarray
    mask: np.ndarray
    baseline: np.ndarray
    threshold: np.ndarray
    ready_h: float

    @property
    def observed(self):
        return self.mask & (self.time[:, None] >= self.ready_h) & np.isfinite(self.raw)

    @property
    def degradation(self):
        delta = np.where(self.observed, self.raw - self.baseline, 0.)
        return delta / self.threshold


def lifetime_measurements(device, schema: LifetimeSchema, fractions, *, stop=None):
    indices = [device.channels.index(name) for name in schema.channels]
    mask_columns = [device.feature_names.index(f"mask_{name}") for name in schema.channels]
    baseline = device.norm_offset[indices].astype(float)
    threshold = np.abs(baseline) * [fractions[name] for name in schema.channels]
    if not np.isfinite(threshold).all() or np.any(threshold <= 0):
        raise ValueError(f"{device.sample_id}: invalid healthy baseline or threshold.")
    if device.baseline_ready_h is None or not np.isfinite(device.baseline_ready_h):
        raise ValueError(f"{device.sample_id}: missing healthy prefix availability.")
    return Measurements(
        device.sample_id, device.events[:stop].astype(float), device.raw_values[:stop, indices],
        device.features[:stop, mask_columns] > 0.5, baseline, threshold, device.baseline_ready_h,
    )


@dataclass
class PreparedDevice:
    """One device after alignment, normalization, and target construction."""

    name: str
    events: torch.Tensor  # [L, 1]
    values: torch.Tensor  # [L, 4], order [Von, VF, Vth, Rth]
    x_norm: torch.Tensor  # [L, 4]
    u_von: torch.Tensor  # [L, 1]
    u_rth: torch.Tensor  # [L, 1]
    mask: torch.Tensor  # [L, 4]
    age: torch.Tensor  # [L, 4]
    delta_t: torch.Tensor  # [L, 1]
    target_cfp: torch.Tensor  # [L, 1]
    target_hi: torch.Tensor  # [L, 1]
    healthy_mask: torch.Tensor  # [L, 1]
    failure_mask: torch.Tensor  # [L, 1]

    norm_offset: np.ndarray
    norm_scale: np.ndarray
    baseline: BaselineStats | None  # Required only for the legacy feature exporter.

    failure_time_h: Optional[float]
    record_end_h: float
    failure_mode: Optional[str]
    event_observed: bool
    source_type: Optional[str] = None
    baseline_ready_h: float | None = None
    filtered: dict | None = None


class HITargetBuilder:
    """
    Build physically constrained pseudo targets for HI-net training.

    Because the aggregation samples have target_exponent=None, the HI target is
    built from failure_time_h / record_end_h and threshold evidence from Von/Rth.
    """

    def __init__(
        self,
        hi_target_gamma: float = 2.0,
        cfp_weight_in_hi: float = 0.30,
        von_evidence_weight: float = 0.50,
        rth_evidence_weight: float = 0.50,
        phi_beta: float = 2.0,
        healthy_fraction: float = 0.05,
        censored_terminal_hi: float = 0.85,
        roles=None,
    ):
        self.roles = roles
        self.hi_target_gamma = hi_target_gamma
        self.cfp_weight_in_hi = cfp_weight_in_hi
        self.von_evidence_weight = von_evidence_weight
        self.rth_evidence_weight = rth_evidence_weight
        self.phi_beta = phi_beta
        self.healthy_fraction = healthy_fraction  # The top healthy_fraction% are in good health
        self.censored_terminal_hi = censored_terminal_hi

    def bounded_phi(self, u: torch.Tensor) -> torch.Tensor:
        """Map threshold distance to bounded evidence in [0, 1]."""
        u = torch.clamp(u, 0.0, 1.0)
        beta = torch.as_tensor(self.phi_beta, dtype=u.dtype, device=u.device)
        return torch.log1p(beta * u) / torch.log1p(beta)

    def build_target_cfp(self, u_von: torch.Tensor, u_rth: torch.Tensor, x_norm=None) -> torch.Tensor:
        """
        Combine strong-channel evidence using the geometric mean of its complements.

        Historical two-channel checkpoints retain their original weights.
        """
        if self.roles is not None:
            terms = [self.bounded_phi(evidence_distance(x_norm[..., i:i+1], i))
                     for i, role in enumerate(self.roles) if role == "strong"]
            complement = torch.stack([1.0 - term for term in terms], dim=-1)
            return 1.0 - complement.prod(dim=-1).pow(1.0 / len(terms))
        e_von = self.bounded_phi(u_von)
        e_rth = self.bounded_phi(u_rth)
        target_cfp = 1.0 - torch.pow(1.0 - e_von, self.von_evidence_weight) * torch.pow(
            1.0 - e_rth, self.rth_evidence_weight
        )
        return torch.clamp(target_cfp, 0.0, 1.0)

    @staticmethod
    def _is_finite_positive(x: Optional[float]) -> bool:
        return x is not None and np.isfinite(float(x)) and float(x) > 0.0

    def build_target_hi(
        self,
        events: torch.Tensor,
        target_cfp: torch.Tensor,
        failure_time_h: Optional[float],
        record_end_h: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """
        Return target_hi, healthy_mask, failure_mask, event_observed.

        events:     [L, 1]
        target_cfp: [L, 1]
        """
        if record_end_h <= 0 or not np.isfinite(record_end_h):
            raise ValueError(f"record_end_h must be positive and finite, got {record_end_h}.")

        has_failure_time = self._is_finite_positive(failure_time_h)
        tf = float(failure_time_h) if has_failure_time else float(record_end_h)

        # Observed event means the failure threshold is reached within the record.
        event_observed = bool(has_failure_time and tf <= float(record_end_h) + 1e-6)

        progress = torch.clamp(events / max(tf, 1e-8), 0.0, 1.0)
        time_target = torch.pow(progress, self.hi_target_gamma)

        # For right-censored samples without observed failure, do not force HI=1 at the end.
        if not event_observed:
            time_target = time_target * self.censored_terminal_hi

        target_hi = (1.0 - self.cfp_weight_in_hi) * time_target + self.cfp_weight_in_hi * target_cfp

        if event_observed:
            target_hi = torch.where(events >= tf, torch.ones_like(target_hi), target_hi)

        # Enforce monotone target, since HI is a cumulative degradation state.
        target_hi = torch.cummax(target_hi, dim=0).values
        target_hi = torch.clamp(target_hi, 0.0, 1.0)

        healthy_end = self.healthy_fraction * min(tf, float(record_end_h))
        healthy_mask = (events <= healthy_end).float()

        if event_observed:
            failure_mask = (events >= tf).float()
        else:
            failure_mask = torch.zeros_like(events)

        return target_hi, healthy_mask, failure_mask, event_observed


class TrainableHIPriorNet(nn.Module):
    """Shared CFP observation layer + bounded monotone state-space HI layer."""

    def __init__(self, hidden_dim: int = 32, roles=None, *, cfp_layer=None):
        super().__init__()
        self.cfp_layer = CFPObservationLayer(hidden_dim=hidden_dim, roles=roles) if cfp_layer is None else cfp_layer
        self.state_layer = BoundedMonotoneStateSpaceHI(hidden_dim=hidden_dim)
        self._conservative_initialize()

    def _conservative_initialize(self) -> None:
        """Avoid untrained sigmoid≈0.5 and softplus≈0.693 causing early saturation."""
        if hasattr(self.cfp_layer, "net"):
            last = self.cfp_layer.net[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.constant_(last.bias, -6.0)  # sigmoid(-6) ≈ 0.0025

        if hasattr(self.state_layer, "rate_net"):
            last = self.state_layer.rate_net[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.constant_(last.bias, -7.0)  # softplus(-7) ≈ 0.0009

        if hasattr(self.state_layer, "update_net"):
            last = self.state_layer.update_net[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.constant_(last.bias, -4.0)  # sigmoid(-4) ≈ 0.018

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cfp = self.cfp_layer(
            x_norm=batch["x_norm"],
            u_von=batch["u_von"],
            u_rth=batch["u_rth"],
            mask=batch["mask"],
            age=batch["age"],
        )
        state = self.state_layer(
            cfp_obs=cfp["cfp_obs"],
            delta_t=batch["delta_t"],
            mask=batch["mask"],
            age=batch["age"],
        )
        hi = state["hi"]
        hi_rate = state["hi_rate"]
        obs_state_residual = cfp["cfp_obs"] - hi
        if "evidence" in cfp:
            return dict(cfp, **state, obs_state_residual=obs_state_residual)

        retnet_features = torch.cat(
            [
                batch["x_norm"],
                cfp["e_von"],
                cfp["e_rth"],
                cfp["cfp_obs"],
                hi,
                hi_rate,
                obs_state_residual,
                batch["mask"],
                batch["age"],
                batch["delta_t"],
                cfp["e_vf"],
                cfp["e_vth"],
            ],
            dim=-1,
        )

        return {
            "cfp_obs": cfp["cfp_obs"],
            "e_von": cfp["e_von"],
            "e_rth": cfp["e_rth"],
            "e_vf": cfp["e_vf"],
            "e_vth": cfp["e_vth"],
            "hi": hi,
            "hi_rate": hi_rate,
            "obs_state_residual": obs_state_residual,
            "retnet_features": retnet_features,
        }


def _max_time_from_device(dev: Any) -> float:
    times = [dev.ton_von[0], dev.t_th_vth[0], dev.t_rth_rth[0], dev.t_vf_vf[0]]
    return float(max(np.max(np.asarray(t, dtype=float)) for t in times if len(t) > 0))


def _record_end_from_device(dev: Any) -> float:
    if getattr(dev, "record_end_h", None) is not None and np.isfinite(float(dev.record_end_h)):
        return float(dev.record_end_h)
    if getattr(dev, "t_end", None) is not None and np.isfinite(float(dev.t_end)):
        return float(dev.t_end)
    return _max_time_from_device(dev)


def prepare_one_device(
    dev: Any,
    config: HIPriorConfig,
    target_builder: HITargetBuilder,
    torch_device: torch.device,
    target_len: int = 1024,
    aggregate: str = "last",
    align_mode: str = "fixed_length",
    aligner_type: str = "window",
    bin_width_h: float = 1.0,
    filter_config=None,
    *,
    baseline_device=None,
    reference_events=None,
) -> PreparedDevice:
    """Convert raw SyntheticDevice to fixed-length tensors for HI-net training."""
    baseline_ready_h = None
    health = dev if baseline_device is None else baseline_device
    if health.name != dev.name:
        raise ValueError(f"{dev.name}: healthy prefix must belong to the same device.")
    if reference_events is not None and (aligner_type != "window" or align_mode != "cycle"):
        raise ValueError("External reference events require the causal cycle aligner.")
    if filter_config is not None and aligner_type == "window" and align_mode == "fixed_length":
        raise ValueError("Causal precursor filtering requires a time grid independent of the record end; use cycle alignment.")
    if filter_config is not None or (aligner_type == "window" and align_mode in {"fixed_width", "cycle"}):
        channels = (health.ton_von, health.t_th_vth, health.t_rth_rth, health.t_vf_vf)
        if config.n_healthy < 1 or any(len(t) < config.n_healthy for t, _ in channels):
            raise ValueError(f"{dev.name}: insufficient measurements for the healthy baseline.")
        baseline_ready_h = max(float(t[config.n_healthy - 1]) for t, _ in channels)
    baseline = BaselineStats.from_healthy_prefix(
        ton=health.ton_von[0],
        von=health.ton_von[1],
        t_th=health.t_th_vth[0],
        vth=health.t_th_vth[1],
        t_rth=health.t_rth_rth[0],
        rth=health.t_rth_rth[1],
        t_vf=health.t_vf_vf[0],
        vf=health.t_vf_vf[1],
        n_healthy=config.n_healthy,
        vf_direction=1.0,
        vth_direction=-1.0,
    )
    if aligner_type == "window":
        aligner = WindowEventAligner(
            config=config,
            mode=align_mode,
            target_len=target_len,
            bin_width=bin_width_h,
            aggregate=aggregate,
        )
    else:
        aligner = AsyncEventAligner(config)
    alignment_options = {}
    if aligner_type == "window" and align_mode == "cycle":
        alignment_options["initial_values"] = (baseline.von0, baseline.vf0, baseline.vth0, baseline.rth0)
        alignment_options["reference_events"] = reference_events
    aligned = aligner.align(
        ton_von=dev.ton_von,
        t_th_vth=dev.t_th_vth,
        t_rth_rth=dev.t_rth_rth,
        t_vf_vf=dev.t_vf_vf,
        **alignment_options,
    )

    values_b = torch.as_tensor(
        aligned["values"], dtype=torch.float32, device=torch_device
    ).unsqueeze(0)
    mask_b = torch.as_tensor(aligned["mask"], dtype=torch.float32, device=torch_device).unsqueeze(0)
    age_b = torch.as_tensor(aligned["age"], dtype=torch.float32, device=torch_device).unsqueeze(0)
    delta_t_b = torch.as_tensor(
        aligned["delta_t"], dtype=torch.float32, device=torch_device
    ).unsqueeze(0)
    events = torch.as_tensor(aligned["events"], dtype=torch.float32, device=torch_device).view(
        -1, 1
    )

    normalizer = PrecursorNormalizer(baseline, config)
    norm = normalizer.transform_torch(values_b)
    x_norm = norm["x_norm"].squeeze(0)
    u_von = norm["u_von"].squeeze(0)
    u_rth = norm["u_rth"].squeeze(0)

    filtered = None
    if filter_config is not None:
        raw = x_norm.detach().cpu().numpy()
        filtered = filter_precursors(raw, aligned["events"], aligned["mask"], aligned["age"] * config.time_scale,
                                     filter_config)
        offset, scale = normalizer.affine()
        fractions = np.array([config.von_failure_ratio - 1, config.vf_threshold_fraction,
                              config.vth_threshold_fraction, config.rth_failure_ratio - 1])
        threshold = np.abs(offset) * fractions
        if np.any(threshold <= 0):
            raise ValueError("Filtered relative distances require nonzero healthy baselines.")
        relative_scale = np.asarray(scale) / threshold
        u = filtered["trend"] * relative_scale
        u[:, 1:3] = np.abs(u[:, 1:3])
        filtered.update(x_norm=raw, threshold_distance=(1-u).astype(np.float32),
                        relative_scale=relative_scale.astype(np.float32))
        x_norm = torch.as_tensor(filtered["trend"], device=torch_device)
        u_von, u_rth = x_norm[:, :1], x_norm[:, 3:4]
    target_cfp = target_builder.build_target_cfp(u_von, u_rth, x_norm)
    record_end_h = _record_end_from_device(dev)
    target_hi, healthy_mask, failure_mask, event_observed = target_builder.build_target_hi(
        events=events,
        target_cfp=target_cfp,
        failure_time_h=getattr(dev, "failure_time_h", None),
        record_end_h=record_end_h,
    )

    offset, scale = normalizer.affine()
    return PreparedDevice(
        norm_offset=np.asarray(offset, dtype=np.float32),
        norm_scale=np.asarray(scale, dtype=np.float32),
        name=str(dev.name),
        events=events,
        values=values_b.squeeze(0),
        x_norm=x_norm,
        u_von=u_von,
        u_rth=u_rth,
        mask=mask_b.squeeze(0),
        age=age_b.squeeze(0),
        delta_t=delta_t_b.squeeze(0),
        target_cfp=target_cfp,
        target_hi=target_hi,
        healthy_mask=healthy_mask,
        failure_mask=failure_mask,
        baseline=baseline,
        baseline_ready_h=baseline_ready_h,
        filtered=filtered,
        failure_time_h=getattr(dev, "failure_time_h", None),
        record_end_h=record_end_h,
        failure_mode=getattr(dev, "failure_mode", None),
        event_observed=event_observed,
        source_type=getattr(dev, "source_type", None),
    )


def prepare_devices(
    devices: Sequence[Any],
    config: HIPriorConfig,
    target_builder: HITargetBuilder,
    torch_device: torch.device,
    target_len: int,
    aggregate: str,
    align_mode: str,
    aligner_type: str,
    bin_width_h: float = 1.0,
    filter_config=None,
) -> List[PreparedDevice]:
    return [
        prepare_one_device(
            dev=d,
            config=config,
            target_builder=target_builder,
            torch_device=torch_device,
            target_len=target_len,
            aggregate=aggregate,
            align_mode=align_mode,
            aligner_type=aligner_type,
            bin_width_h=bin_width_h,
            filter_config=filter_config,
        )
        for d in devices
    ]


def collate_prepared(items: Sequence[PreparedDevice]) -> Dict[str, Any]:
    """Stack fixed-length PreparedDevice objects into a mini-batch."""
    tensor_keys = [
        "events",
        "values",
        "x_norm",
        "u_von",
        "u_rth",
        "mask",
        "age",
        "delta_t",
        "target_cfp",
        "target_hi",
        "healthy_mask",
        "failure_mask",
    ]
    batch: Dict[str, Any] = {}
    for key in tensor_keys:
        batch[key] = torch.stack([getattr(item, key) for item in items], dim=0)
    batch["name"] = [item.name for item in items]
    batch["event_observed"] = torch.as_tensor(
        [item.event_observed for item in items], device=batch["events"].device
    )
    return batch


def make_minibatches(
    items: Sequence[PreparedDevice], batch_size: int, shuffle: bool, seed: int
) -> List[List[PreparedDevice]]:
    indices = np.arange(len(items))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
    return [
        list(items[i] for i in indices[start : start + batch_size])
        for start in range(0, len(indices), batch_size)
    ]


def smoothness_loss(hi: torch.Tensor) -> torch.Tensor:
    if hi.shape[1] < 3:
        return hi.new_tensor(0.0)
    d1 = hi[:, 1:, :] - hi[:, :-1, :]
    d2 = d1[:, 1:, :] - d1[:, :-1, :]
    return torch.abs(d2).mean()


def compute_hi_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    lambda_cfp: float = 1.0,
    lambda_hi: float = 2.0,
    lambda_smooth: float = 0.02,
    lambda_healthy: float = 1.0,
    lambda_failure: float = 1.0,
) -> tuple[torch.Tensor, Dict[str, float]]:
    loss_cfp = F.mse_loss(out["cfp_obs"], batch["target_cfp"])
    loss_hi = F.mse_loss(out["hi"], batch["target_hi"])
    loss_smooth = smoothness_loss(out["hi"])

    healthy_mask = batch["healthy_mask"]
    failure_mask = batch["failure_mask"]

    loss_healthy = ((out["hi"] ** 2) * healthy_mask).sum() / healthy_mask.sum().clamp_min(1.0)

    if failure_mask.sum() > 0:
        loss_failure = (
            ((out["hi"] - 1.0) ** 2) * failure_mask
        ).sum() / failure_mask.sum().clamp_min(1.0)
    else:
        loss_failure = out["hi"].new_tensor(0.0)

    loss = (
        lambda_cfp * loss_cfp
        + lambda_hi * loss_hi
        + lambda_smooth * loss_smooth
        + lambda_healthy * loss_healthy
        + lambda_failure * loss_failure
    )

    parts = {
        "loss": float(loss.detach().cpu()),
        "cfp": float(loss_cfp.detach().cpu()),
        "hi": float(loss_hi.detach().cpu()),
        "smooth": float(loss_smooth.detach().cpu()),
        "healthy": float(loss_healthy.detach().cpu()),
        "failure": float(loss_failure.detach().cpu()),
    }
    return loss, parts


def train_hi_net(
    model: TrainableHIPriorNet,
    train_items: Sequence[PreparedDevice],
    val_items: Sequence[PreparedDevice],
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    lambda_cfp: float,
    lambda_hi: float,
    lambda_smooth: float,
    lambda_healthy: float,
    lambda_failure: float,
    *,
    scheduler_args=None,
    patience: int = 0,
    use_tqdm: bool = True,
) -> tuple[Dict[str, List[float]], int]:
    """Fit the network and record the learning rate used at the start of each epoch."""
    if epochs < 1:
        raise ValueError("CFP-HI training requires at least one epoch.")
    if patience < 0:
        raise ValueError("CFP-HI early-stopping patience must be nonnegative.")
    best_loss = float("inf")
    best_epoch = epochs
    best_state = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = build_scheduler(optimizer, scheduler_args) if scheduler_args is not None else None
    history: Dict[str, List[float]] = {"train": [], "val": [], "lr": []}

    for epoch in range(1, epochs + 1):
        epoch_lr = current_lr(optimizer)
        history["lr"].append(epoch_lr)
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        batches = make_minibatches(
            train_items, batch_size=batch_size, shuffle=True, seed=seed + epoch
        )
        for items in tqdm(batches, desc=f"CFP-HI train {epoch}/{epochs}", unit="batch",
                          leave=False, disable=not use_tqdm):
            batch = collate_prepared(items)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            loss, _ = compute_hi_loss(
                out,
                batch,
                lambda_cfp=lambda_cfp,
                lambda_hi=lambda_hi,
                lambda_smooth=lambda_smooth,
                lambda_healthy=lambda_healthy,
                lambda_failure=lambda_failure,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += float(loss.detach().cpu()) * len(items)
            train_count += len(items)

        train_loss = train_loss_sum / max(train_count, 1)
        history["train"].append(train_loss)
        monitor_loss = train_loss
        if val_items:
            val_loss = evaluate_hi_net(
                model,
                val_items,
                batch_size=batch_size,
                lambda_cfp=lambda_cfp,
                lambda_hi=lambda_hi,
                lambda_smooth=lambda_smooth,
                lambda_healthy=lambda_healthy,
                lambda_failure=lambda_failure,
                use_tqdm=use_tqdm,
                description=f"CFP-HI val {epoch}/{epochs}",
            )
            history["val"].append(val_loss)
            monitor_loss = val_loss
            if np.isfinite(val_loss) and val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())

        step_scheduler(scheduler, monitor_loss)
        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            summary = f"Epoch {epoch:04d}/{epochs} | train={train_loss:.6f}"
            if val_items:
                summary += f" | val={val_loss:.6f}"
            print(f"{summary} | lr={epoch_lr:.3e}")
        if val_items and patience and best_state is not None and epoch - best_epoch >= patience:
            print(f"CFP-HI early stopping at epoch {epoch}; best epoch {best_epoch}.")
            break

    if val_items and best_state is None:
        raise RuntimeError("CFP-HI validation loss was non-finite in every epoch.")
    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_epoch


@torch.no_grad()
def evaluate_hi_net(
    model: TrainableHIPriorNet,
    items: Sequence[PreparedDevice],
    batch_size: int,
    lambda_cfp: float,
    lambda_hi: float,
    lambda_smooth: float,
    lambda_healthy: float,
    lambda_failure: float,
    *,
    use_tqdm: bool = True,
    description: str = "CFP-HI eval",
) -> float:
    if len(items) == 0:
        return float("nan")
    model.eval()
    total = 0.0
    count = 0
    batches = make_minibatches(items, batch_size=batch_size, shuffle=False, seed=0)
    for b_items in tqdm(batches, desc=description, unit="batch", leave=False, disable=not use_tqdm):
        batch = collate_prepared(b_items)
        out = model(batch)
        loss, _ = compute_hi_loss(
            out,
            batch,
            lambda_cfp=lambda_cfp,
            lambda_hi=lambda_hi,
            lambda_smooth=lambda_smooth,
            lambda_healthy=lambda_healthy,
            lambda_failure=lambda_failure,
        )
        total += float(loss.detach().cpu()) * len(b_items)
        count += len(b_items)
    return total / max(count, 1)


def feature_filename(device_id: str) -> str:
    safe_name = device_id.replace("/", "_").replace("\\", "_")
    return f"{safe_name}_hi_prior.npz"


@torch.no_grad()
def export_retnet_features(
    model: TrainableHIPriorNet,
    items: Sequence[PreparedDevice],
    output_dir: Path,
    feature_export_id: str,
    split_role: str,
    *,
    export_raw: bool = False,
) -> None:
    feature_dir = output_dir / "hi_features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    for item in items:
        batch = collate_prepared([item])
        out = model(batch)

        # Normalized info
        b = item.baseline
        norm_offset, norm_scale = item.norm_offset, item.norm_scale
        norm_scale_abs = np.abs(norm_scale).astype(np.float32)

        metadata = dict(
            sample_id=np.array(item.name),
            feature_export_id=np.array(feature_export_id),
            split_role=np.array(split_role),
            **({"baseline_ready_h": item.baseline_ready_h} if item.baseline_ready_h is not None else {}),
            events=item.events.detach().cpu().numpy(),
            values=item.values.detach().cpu().numpy(),  # 原始对齐数据
            x_norm=item.x_norm.detach().cpu().numpy(),  # 归一化四通道
            # 反归一化信息
            norm_offset=norm_offset,
            norm_scale=norm_scale,
            norm_scale_abs=norm_scale_abs,
            # 基线信息
            baseline=np.array(b),
            baseline_von0=np.array(b.von0, dtype=np.float32),
            baseline_vf0=np.array(b.vf0, dtype=np.float32),
            baseline_vth0=np.array(b.vth0, dtype=np.float32),
            baseline_rth0=np.array(b.rth0, dtype=np.float32),
            baseline_vf_std=np.array(b.vf_std, dtype=np.float32),
            baseline_vth_std=np.array(b.vth_std, dtype=np.float32),
            baseline_vf_direction=np.array(b.vf_direction, dtype=np.float32),
            baseline_vth_direction=np.array(b.vth_direction, dtype=np.float32),
            mask=item.mask.detach().cpu().numpy(),
            age=item.age.detach().cpu().numpy(),
            delta_t=item.delta_t.detach().cpu().numpy(),
            failure_time_h=np.array(
                np.nan if item.failure_time_h is None else float(item.failure_time_h)
            ),
            record_end_h=np.array(float(item.record_end_h)),
            event_observed=np.array(item.event_observed),
            failure_mode=np.array("" if item.failure_mode is None else item.failure_mode),
            source_type=np.array("" if item.source_type is None else item.source_type),
        )
        features = out["retnet_features"].squeeze(0).detach().cpu().numpy()
        names = RETNET_FEATURE_NAMES
        if item.filtered is not None:
            metadata.update(item.filtered)
            names = FILTER_FEATURE_NAMES
            extra = np.column_stack((item.filtered["trend"], item.filtered["filter_residual"],
                                     item.filtered["threshold_distance"]))
            values = dict(zip(RETNET_FEATURE_NAMES, features.T))
            values.update(zip(TREND + RESIDUAL + DISTANCE, extra.T))
            features = np.column_stack([values[n] for n in names])
        np.savez_compressed(
            feature_dir / feature_filename(item.name),
            **metadata,
            retnet_features=features,
            feature_names=np.array(names),
            cfp_obs=out["cfp_obs"].squeeze(0).detach().cpu().numpy(),
            hi=out["hi"].squeeze(0).detach().cpu().numpy(),
            hi_rate=out["hi_rate"].squeeze(0).detach().cpu().numpy(),
            target_cfp=item.target_cfp.detach().cpu().numpy(),
            target_hi=item.target_hi.detach().cpu().numpy(),
        )
        if export_raw:
            raw_dir = output_dir / "raw_features"
            raw_dir.mkdir(exist_ok=True)
            raw = item.x_norm if item.filtered is None else torch.as_tensor(item.filtered["x_norm"], device=item.mask.device)
            observations = torch.cat((raw, item.mask, item.age, item.delta_t), dim=-1)
            np.savez_compressed(
                raw_dir / feature_filename(item.name),
                **metadata,
                retnet_features=observations.detach().cpu().numpy(),
                feature_names=np.array(OBSERVATION_FEATURE_NAMES),
            )
