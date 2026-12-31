from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from retention_moe.configuration import FHMR_OPTIMIZATION_DEFAULTS, WEIBULL_STABILIZATION_DEFAULTS
from retention_moe.training.dynamic_weighting import DYNAMIC_WEIGHT_DEFAULTS


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def save_json(path: str | Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, (np.integer, np.floating)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=default)


def save_forecast_setup(output_dir, args, split_info) -> None:
    training = getattr(args, "train", True) or getattr(args, "use_optuna", False)
    if training or not (output_dir / "checkpoints" / "best_model.pt").exists():
        save_json(output_dir / "split_info.json", split_info)
        save_json(output_dir / "args.json", vars(args))


def load_forecast_weights(experiment, path: Path) -> dict:
    """Evaluate weights only on the device partition used to train them."""
    checkpoint = torch.load(path, map_location=experiment.device)
    if checkpoint.get("device_split") != experiment.split_info["device_split"]:
        raise ValueError(
            f"{path}: missing or incompatible training device split. "
            "Use a checkpoint trained on the current CFP-HI partition."
        )
    if checkpoint.get("feature_export_id") != experiment.split_info["feature_export_id"]:
        raise ValueError(
            f"{path}: the checkpoint was trained on a different CFP-HI feature export. "
            "Use the original feature directory or retrain the forecasting model."
        )
    saved = checkpoint.get("args", {})
    method = getattr(getattr(experiment, "args", None), "rul_method", "legacy")
    if method != saved.get("rul_method", "legacy"):
        raise ValueError("RUL method differs from the trained checkpoint.")
    if method != "legacy":
        keys = ["weibull_components", "hazard_bin_width_h", "rul_quantiles", "time_norm_h"]
        if method == "hi_weibull":
            keys += ["hi_terminal", "hi_rate_window", "hi_rate_prior_hours", "hi_base_max_hours"]
        for key in keys:
            if getattr(experiment.args, key) != saved[key]:
                raise ValueError(f"{key} differs from the trained Weibull checkpoint.")
    if saved.get("architecture", "joint") != getattr(getattr(experiment, "args", None), "architecture", "joint"):
        raise ValueError("Architecture differs from the trained checkpoint.")
    if saved.get("architecture") == "task_grouped":
        revision_keys = ["lifetime_absolute_time", "lifetime_decoupled", "lifetime_softplus",
                         "dynamic_lifetime", "lifetime_time_only", "lifetime_train_eol_ref", "fhmr_enabled",
                         "fhmr_residual", "fhmr_min_residual_ratio", "cross_attention", "share_task_encoder",
                         "relative_time_encoding", "use_local_encoder_moe", "use_global_encoder_moe"]
        if any(saved.get(k, False) or getattr(experiment.args, k, False)
               for k in ("use_local_encoder_moe", "use_global_encoder_moe")):
            revision_keys.extend(("use_moe", "use_encoder_moe", "use_decoder_moe",
                                  "moe_num_experts", "moe_top_k", "moe_shared_expert"))
        if {saved.get("feature_mask_mode"), getattr(experiment.args, "feature_mask_mode", None)} & {
            "trend_distance", "no_threshold_distance"
        }:
            revision_keys.append("feature_mask_mode")
        if saved.get("fhmr_enabled"):
            revision_keys.extend(["seq_len"] if saved.get("fhmr_residual") else ["scale_tokens", "medium_stride"])
        separate = (getattr(experiment.args, "lifetime_separate_heads", False)
                    or getattr(experiment.args, "lifetime_decoupled", False))
        old_separate = saved.get("lifetime_separate_heads", False) or saved.get("lifetime_decoupled", False)
        if separate != old_separate:
            raise ValueError("The Weibull head layout differs from the task-grouped checkpoint.")
        if saved.get("lifetime_softplus"):
            revision_keys.append("lifetime_softplus_h")
            if getattr(experiment.args, "lifetime_eol_residual_h", 0.) != saved.get("lifetime_eol_residual_h", 0.):
                raise ValueError("The EOL residual scale differs from the task-grouped checkpoint.")
        if saved.get("dynamic_lifetime"):
            revision_keys.append("ext_trend_window_h")
        if saved.get("dynamic_lifetime") or saved.get("lifetime_inputs") == "degradation16":
            revision_keys.extend(["evidence_median_count", "evidence_tau_h"])
        for key in revision_keys:
            if getattr(experiment.args, key, False) != saved.get(key, False):
                raise ValueError(f"{key} differs from the task-grouped checkpoint.")
        for key in ("local_mode", "local_quality", "local_evidence", "local_delta_t",
                    "lifetime_inputs", "lifetime_source", "history_window", "trajectory_baseline",
                    "target_indices", "channel_fusion", "health_injection", "task_fusion",
                    "cross_task_expert", "variance_context", "shape_context", "label_len", "pred_len"):
            if getattr(experiment.args, key) != saved[key]:
                raise ValueError(f"{key} differs from the task-grouped checkpoint.")
    configuration_defaults = WEIBULL_STABILIZATION_DEFAULTS | DYNAMIC_WEIGHT_DEFAULTS | FHMR_OPTIMIZATION_DEFAULTS
    for key, default in configuration_defaults.items():
        if getattr(getattr(experiment, "args", None), key, default) != saved.get(key, default):
            raise ValueError(f"{key} differs from the trained checkpoint configuration.")
    experiment.model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint.get("args", {})


def build_optimizer(model: torch.nn.Module, args):
    return _adamw(model.parameters(), args)


def _adamw(parameters, args):
    return torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)


def build_scheduler(optimizer, args, *, steps_per_epoch=1, plateau_threshold=1e-4):
    name = args.lr_scheduler.lower()
    if name == "none":
        return None
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.lr_decay_factor,
            patience=args.lr_patience,
            threshold=plateau_threshold,
            min_lr=args.min_lr,
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs) * steps_per_epoch, eta_min=args.min_lr,
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, args.lr_step_size) * steps_per_epoch, gamma=args.lr_decay_factor,
        )
    raise ValueError(f"Unsupported lr_scheduler: {args.lr_scheduler}")


def step_scheduler(scheduler, val_loss: float) -> None:
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_loss)
    else:
        scheduler.step()


class TaskOptimizer:
    """An AdamW and scheduler clock for one mutually exclusive parameter group."""

    def __init__(self, parameters, args, batches_per_epoch):
        self.parameters = tuple(parameters)
        self.optimizer = _adamw(self.parameters, args)
        self.scheduler = build_scheduler(self.optimizer, args, steps_per_epoch=batches_per_epoch)
        self.plateau = isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
        self.updates = 0
        self.executed_updates = 0
        self.epoch_start_updates = 0
        self.last_update_lr = None
        self.last_update_base_lr = None
        self.sampled_update_norm = None

    def lr(self):
        return current_lr(self.optimizer)

    def begin_epoch(self):
        self.epoch_start_updates = self.executed_updates
        self.last_update_lr = None
        self.last_update_base_lr = None
        self.sampled_update_norm = None

    def step(self, *, lr_multiplier=1.0, measure_update=False):
        if not any(param.grad is not None for param in self.parameters):
            return
        groups = self.optimizer.param_groups
        base = [group["lr"] for group in groups]
        before = [(p, p.detach().to(device="cpu", copy=True)) for p in self.parameters
                  if measure_update and p.grad is not None]
        if lr_multiplier == 1.0:
            self.optimizer.step()
        else:
            for group, rate in zip(groups, base, strict=True):
                group["lr"] = rate * lr_multiplier
            try:
                self.optimizer.step()
            finally:
                for group, rate in zip(groups, base, strict=True):
                    group["lr"] = rate
        if before:
            self.sampled_update_norm = sum(float(torch.linalg.vector_norm(p.detach().cpu() - old)) ** 2
                                           for p, old in before) ** 0.5
        self.last_update_base_lr = base[0]
        self.last_update_lr = base[0] * lr_multiplier
        self.updates += 1
        self.executed_updates += 1
        if self.scheduler is not None and not self.plateau:
            self.scheduler.step()

    def step_validation(self, score):
        if self.plateau and self.executed_updates > self.epoch_start_updates:
            self.scheduler.step(score)

    def summary(self):
        return {
            "lr": self.lr(),
            "last_update_lr": self.last_update_lr,
            "checkpoint_updates": self.updates,
            "executed_updates": self.executed_updates,
            "epoch_updates": self.executed_updates - self.epoch_start_updates,
        }

    def state_dict(self):
        return {
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": None if self.scheduler is None else self.scheduler.state_dict(),
            "updates": self.updates,
        }

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.updates = state["updates"]


class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 0.0):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.count = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        if value < self.best - self.min_delta:
            self.best = float(value)
            self.count = 0
            return True
        self.count += 1
        if self.count >= self.patience:
            self.should_stop = True
        return False
    

def current_lr(optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])
    

def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


# Denormalize features
def inverse_norm_mu(mu_norm, norm_offset, norm_scale):
    """
    mu_norm: [..., 4]
    norm_offset: [4]
    norm_scale: [4]
    """
    return mu_norm * norm_scale + norm_offset


def inverse_norm_std(std_norm, norm_scale_abs):
    """
    std_norm: [..., 4]
    norm_scale_abs: [4]
    """
    return std_norm * norm_scale_abs


def inverse_norm_interval(mu_norm, logvar_norm, norm_offset, norm_scale, norm_scale_abs, z=1.96):
    std_norm = np.exp(0.5 * logvar_norm)

    mu_raw = inverse_norm_mu(mu_norm, norm_offset, norm_scale)
    std_raw = inverse_norm_std(std_norm, norm_scale_abs)

    lower = mu_raw - z * std_raw
    upper = mu_raw + z * std_raw

    return mu_raw, lower, upper, std_raw
