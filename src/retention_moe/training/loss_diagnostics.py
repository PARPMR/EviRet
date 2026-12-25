"""Observed validation scores and optional probes of the joint training gradients."""

from itertools import combinations
from math import isfinite

import numpy as np
import torch

from retention_moe.analysis.interval_calibration import interval_metrics, quantile_indices
from retention_moe.cfp_hi.schema import target_channel_names
from retention_moe.models.shared.lifetime_heads import (
    LEGACY_RUL_LOGVAR_LIMITS,
    TRAJECTORY_LOGVAR_LIMITS,
    gaussian_nll,
)
from retention_moe.models.shared.weibull import survival_nll
from retention_moe.training.losses import select_lifetime_windows, weibull_training_loss


def _array(tensor):
    return tensor.detach().cpu().numpy()


def _finite(value):
    value = float(value)
    return value if isfinite(value) else None


def channel_names(dataset):
    return target_channel_names(dataset)


class ValidationDiagnostics:
    """Pool trajectory scores by observed element and retain scalar RUL predictions."""

    def __init__(self, channels, levels, legacy):
        self.channels = channels
        self.quantiles = quantile_indices(levels)
        self.legacy = legacy
        self.trajectory = np.zeros((6, len(channels)), dtype=np.float64)
        self.rul = []

    @torch.no_grad()
    def update(self, outputs, batch):
        """Use the same Gaussian NLL as training, scored on observed elements."""
        y, mu, s = batch["y_future"], outputs["forecast_mu"], outputs["forecast_logvar"]
        observed = batch["future_observed"].bool()
        valid = observed & torch.isfinite(y) & torch.isfinite(mu) & torch.isfinite(s)
        lower, upper = TRAJECTORY_LOGVAR_LIMITS
        sums = torch.stack((
            observed.sum((0, 1)),
            valid.sum((0, 1)),
            (y - mu).abs().masked_fill(~valid, 0).sum((0, 1)),
            gaussian_nll(y, mu, s).masked_fill(~valid, 0).sum((0, 1)),
            (valid & (s <= lower)).sum((0, 1)),
            (valid & (s >= upper)).sum((0, 1)),
        ))
        self.trajectory += _array(sums)
        values = [_array(t).ravel() for t in (
            batch["rul"], outputs["rul_mu"], outputs["rul_logvar"], batch["rul_valid"],
        )]
        if self.quantiles is not None:
            values.extend(_array(outputs["rul_quantiles"][:, self.quantiles]).T)
        self.rul.append((np.asarray(batch["sample_id"]), np.stack(values, axis=1)))

    def summary(self):
        trajectory = {}
        for name, (eligible, count, ae, nll, low, high) in zip(self.channels, self.trajectory.T):
            trajectory[name] = {
                "observed": int(eligible), "scored": int(count),
                "mae_normalized": ae / count if count else None,
                "gaussian_nll_normalized": nll / count if count else None,
                "logvar_lower_hit_rate": low / count if count else None,
                "logvar_upper_hit_rate": high / count if count else None,
            }
        if not self.rul:
            return {"trajectory": trajectory, "rul": None}
        ids = np.concatenate([ids for ids, _ in self.rul])
        truth, mu, s, observed, *bounds = np.concatenate([x for _, x in self.rul]).T
        known = (observed > 0.5) & np.isfinite(truth)
        lower, upper = LEGACY_RUL_LOGVAR_LIMITS

        def scores(mask):
            valid = mask & np.isfinite(mu)
            result = {"eligible": int(mask.sum()), "scored": int(valid.sum()),
                      "mae_h": float(np.mean(np.abs(truth[valid] - mu[valid]))) if valid.any() else None}
            if bounds:
                result["interval_80_raw"] = interval_metrics(truth, *bounds, mask, 0.2)
            if self.legacy:
                finite = mask & np.isfinite(s)
                result["logvar_scored"] = int(finite.sum())
                result["logvar_lower_hit_rate"] = float(np.mean(s[finite] <= lower)) if finite.any() else None
                result["logvar_upper_hit_rate"] = float(np.mean(s[finite] >= upper)) if finite.any() else None
            return result

        by_device = {str(d): scores(known & (ids == d)) for d in np.unique(ids)}
        device_mae = [r["mae_h"] for r in by_device.values() if r["mae_h"] is not None]
        return {"trajectory": trajectory, "rul": {
            "all_windows": scores(known), "by_device": by_device,
            "device_mean_mae_h": float(np.mean(device_mae)) if device_mae else None,
        }}


def weighted_backbone_gradients(terms, parameters):
    """Evaluate the un-clipped task gradients of one forward pass."""
    return _gradient_summary(_task_gradients(terms, parameters))


def _task_gradients(terms, parameters):
    return {name: (torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
                   if loss.requires_grad else (None,) * len(parameters))
            for name, loss in terms.items()}


def _norm(grads):
    return _finite(sum(g.detach().double().square().sum() for g in grads if g is not None) ** 0.5)


def _gradient_summary(gradients):
    norms = {name: _norm(grads) for name, grads in gradients.items()}
    cosines, shared_cosines, shared_counts = {}, {}, {}
    for left, right in combinations(gradients, 2):
        pairs = [(a.detach().double(), b.detach().double()) for a, b in zip(gradients[left], gradients[right])
                 if a is not None and b is not None]
        key = f"{left}/{right}"
        shared_counts[key] = sum(a.numel() for a, _ in pairs)
        dot = sum((a * b).sum() for a, b in pairs)
        cosines[key] = _finite(dot / (norms[left] * norms[right])) if norms[left] and norms[right] else None
        shared_cosines[key] = None
        if pairs:
            denominator = (sum(a.square().sum() for a, _ in pairs)
                           * sum(b.square().sum() for _, b in pairs)).sqrt()
            if denominator > 0:
                shared_cosines[key] = _finite(dot / denominator)
    return {"weighted_l2_norm": norms, "cosine": cosines, "shared_cosine": shared_cosines,
            "shared_parameter_count": shared_counts}


class JointLossProbe:
    """Keep the worst lifetime NLL batch and sample backbone gradients sparsely per epoch."""

    def __init__(self, model, gradient_every, args):
        self.args = args
        self.gradient_every = gradient_every
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        self.parameters = tuple(p for _, p in named)
        self.backbone = [i for i, (name, _) in enumerate(named) if not name.startswith("output_heads.")]
        prefixes = {
            "global_encoder": ("global_encoder.",),
            "location_head": ("output_heads.continuous_head.location.", "output_heads.continuous_head.location_age."),
            "shape_head": ("output_heads.continuous_head.shape.", "grouped.shape_encoder."),
            "correction": ("output_heads.continuous_head.gain_logit",),
            "weibull_head": ("output_heads.continuous_head.net.",),
        }
        if getattr(args, "fhmr_residual", False):
            prefixes["residual_fhmr"] = ("grouped.fhmr_gamma", "grouped.fhmr_residual_projection.",
                                         "grouped.scale_embedding.", "grouped.fhmr_gate.")
        self.lifetime_groups = {
            group: [(i, ...) for i, (name, _) in enumerate(named) if name.startswith(prefix)]
            for group, prefix in prefixes.items()
        }
        head = model.output_heads.continuous_head
        if hasattr(head, "separate_heads") and not head.separate_heads:
            # The original single-Weibull MLP shares a hidden layer but has distinct output rows.
            readout = set(head.net[-1].parameters())
            for i, (_, p) in enumerate(named):
                if p in readout:
                    self.lifetime_groups["location_head"].append((i, slice(2, 3)))
                    self.lifetime_groups["shape_head"].append((i, slice(1, 2)))
        self.worst = None
        self.worst_rank = -float("inf")
        self.gradients = []

    def wants_gradients(self, batch_index):
        return bool(self.parameters and self.gradient_every and (batch_index - 1) % self.gradient_every == 0)

    def record(self, index, outputs, batch, parts, terms):
        name = "survival" if "weibull_scale_h" in outputs else "rul"
        nll = parts[name]
        exact = parts.get("weibull_exact_nll", nll)
        nll_rank = exact if isfinite(exact) else float("inf")
        eligible = name == "survival" or bool(batch["rul_valid"].any())
        lifetime_eligible = batch.get("lifetime_eligible")
        if lifetime_eligible is not None:
            eligible = eligible and bool(lifetime_eligible.any())
        if eligible and nll_rank > self.worst_rank:
            self.worst_rank = nll_rank
            devices = batch["sample_id"]
            if lifetime_eligible is not None:
                devices = [d for d, keep in zip(devices, _array(lifetime_eligible)) if keep]
            outputs, batch = select_lifetime_windows(outputs, batch)
            y, observed = batch["rul"], batch["rul_valid"]
            mu, logvar = outputs["rul_mu"].detach(), outputs["rul_logvar"].detach()
            with torch.no_grad():
                scores = (weibull_training_loss(outputs, batch, self.args, per_window=True)
                          if name == "survival" else gaussian_nll(y, mu, logvar))
                exact_scores = (survival_nll(outputs, y, observed, per_window=True)
                                if "weibull_exact_nll" in parts else scores)
            data = zip(devices, *[_array(t).ravel() for t in (
                batch["anchor_time_h"], y, observed, mu, logvar, scores, exact_scores,
            )])
            self.worst = {
                "batch": index, "component": name,
                "nll": _finite(nll), "weighted_nll": _finite(parts[f"w_{name}"]),
                "windows": [
                    {"device": device, "anchor_time_h": _finite(anchor), "rul_or_censor_h": _finite(y),
                     "failure_observed": bool(observed), "rul_mu_h": _finite(mu),
                     "residual_h": _finite(y - mu) if observed else None, "rul_logvar": _finite(s),
                     "nll": _finite(score) if observed or name == "survival" else None,
                     "exact_nll": _finite(raw) if observed or name == "survival" else None}
                    for device, anchor, y, observed, mu, s, score, raw in data
                ],
            }
            if name == "survival":
                self.worst["exact_nll"] = _finite(exact)
                if "weibull_tail_component_fraction" in parts:
                    self.worst["tail_component_fraction"] = parts["weibull_tail_component_fraction"]
                for key in ("weibull_shape", "weibull_scale_h"):
                    for window, parameters in zip(self.worst["windows"], _array(outputs[key])):
                        window[key] = [_finite(value) for value in parameters]
        if terms is not None:
            gradients = _task_gradients(terms, self.parameters)
            backbone = {name: [grads[i] for i in self.backbone] for name, grads in gradients.items()}
            entry = {"batch": index, **_gradient_summary(backbone)}
            if "weibull_scale_h" in outputs:
                entry["lifetime_gradients"] = {
                    group: _gradient_summary({name: [grads[i][rows] if grads[i] is not None else None
                                                     for i, rows in indices]
                                              for name, grads in gradients.items()
                                              if name != "trajectory"})
                    for group, indices in self.lifetime_groups.items() if indices
                }
            self.gradients.append(entry)

    def record_step(self, optimizer, clipping, *, task_lrs=None):
        self.gradients[-1].update(
            learning_rates=task_lrs if task_lrs is not None else [group["lr"] for group in optimizer.param_groups],
            clipping=clipping,
        )

    @staticmethod
    def clipped_norm(parameters, before):
        return {"before": _finite(before), "after": _norm(p.grad for p in parameters)}

    def summary(self):
        return {"max_lifetime_nll_batch": self.worst, "backbone_gradients": self.gradients}
