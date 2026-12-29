from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
from torch.nn import functional as F

from retention_moe.models.shared.lifetime_heads import (
    gaussian_nll,
)
from retention_moe.models.shared.rul_cdf import distribution_scores


def n4_objective(outputs, batch, scores=None, correction_l2=0.):
    """Use fixed dataset weights so mini-batch composition cannot reweight devices."""
    if scores is None:
        scores = distribution_scores(outputs["weights"], batch)
    gate = outputs["gate_penalty"]
    loss = scores["nll"] + scores["crps_h"] / 100. + 0.01 * gate
    if correction_l2:
        loss = loss + correction_l2 * (outputs["a"].square() + outputs["c"].square())
    parts = dict(loss=loss, nll=scores["nll"], crps_h=scores["crps_h"], gate=gate)
    return {name: (value * batch["weight"]).mean() for name, value in parts.items()}


def weibull_conditional_prior_loss(
    outputs: Dict[str, torch.Tensor],
    anchor_time_h: torch.Tensor,
    beta: float,
    eta: float,
    hazard_bin_width_h: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    beta: shape parameter of the Weibull distribution
    eta: scale parameter of the Weibull distribution
    """
    if beta <= 0 or eta <= 0:
        raise ValueError("beta and eta must be positive.")

    pmf = outputs["failure_pmf"]
    surv_tail = outputs["survival"][:, -1:].clamp_min(eps)
    pred = torch.cat([pmf, surv_tail], dim=-1).clamp_min(eps)
    pred = pred / pred.sum(dim=-1, keepdim=True).clamp_min(eps)

    B, K = pmf.shape
    t0 = anchor_time_h.view(B, 1).to(device=pmf.device, dtype=pmf.dtype)

    edges = torch.arange(K + 1, device=pmf.device, dtype=pmf.dtype).view(1, -1) * float(hazard_bin_width_h)
    t_edges = t0 + edges
    beta_t = torch.as_tensor(beta, device=pmf.device, dtype=pmf.dtype)
    eta_t = torch.as_tensor(eta, device=pmf.device, dtype=pmf.dtype)

    S_edges = torch.exp(-torch.pow(torch.clamp(t_edges, min=0.0) / eta_t, beta_t))
    S0 = S_edges[:, :1].clamp_min(eps)

    q_bins = (S_edges[:, :-1] - S_edges[:, 1:]) / S0
    q_tail = S_edges[:, -1:] / S0
    target = torch.cat([q_bins, q_tail], dim=-1).clamp_min(0.0)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(eps)

    return -(target * torch.log(pred)).sum(dim=-1).mean()


def hazard_to_pmf(hazard: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    B, K = hazard.shape
    survival_prev = torch.cat(
        [
            torch.ones(B, 1, device=hazard.device, dtype=hazard.dtype), 
            torch.cumprod(1.0 - hazard[:, :-1] + eps, dim=-1),
        ],
        dim=-1,
    )
    return survival_prev * hazard


def discrete_survival_nll(
    hazard: torch.Tensor,
    event_bin: torch.Tensor,
    event_observed: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    B, K = hazard.shape
    event_bin = event_bin.long().clamp(0, K - 1)
    event_observed = event_observed.float().view(-1)

    pmf = hazard_to_pmf(hazard, eps=eps)
    survival = hazard_to_survival(hazard, eps=eps)

    idx = torch.arange(B, device=hazard.device)
    p_event = pmf[idx, event_bin].clamp_min(eps)
    s_censor = survival[idx, event_bin].clamp_min(eps)

    loss_event = -torch.log(p_event)
    loss_censor = -torch.log(s_censor)

    return (event_observed * loss_event + (1.0 - event_observed) * loss_censor).mean()


def pinball_loss_per_sample(
    target: torch.Tensor,
    pred_quantiles: torch.Tensor,
    quantiles: Sequence[float],
) -> torch.Tensor:
    if target.ndim == 1:
        target = target.unsqueeze(-1)
    losses = []
    for idx, tau in enumerate(quantiles):
        err = target - pred_quantiles[:, idx:idx + 1]
        losses.append(torch.maximum(tau * err, (tau - 1.0) * err))
    return torch.cat(losses, dim=-1).mean(dim=-1, keepdim=True)


def hazard_to_survival(hazard: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.cumprod(1.0 - hazard + eps, dim=-1)


def trajectory_loss(outputs, batch, args):
    trajectory_nll = gaussian_nll(batch["y_future"], outputs["forecast_mu"], outputs["forecast_logvar"])
    if getattr(args, "observed_trajectory_only", False):
        observed = batch["future_observed"]
        loss_traj = trajectory_nll.masked_fill(~observed, 0).sum() / observed.sum().clamp_min(1)
    else:
        loss_traj = trajectory_nll.mean()
    return loss_traj


def legacy_rul_losses(outputs, batch, args):
    rul_valid = batch["rul_valid"].to(outputs["rul_mu"].device)
    loss_rul_each = gaussian_nll(batch["rul"], outputs["rul_mu"], outputs["rul_logvar"])
    loss_rul = (loss_rul_each * rul_valid).sum() / rul_valid.sum().clamp_min(1.0)

    # Quantile loss
    q_each = pinball_loss_per_sample(batch["rul"], outputs["rul_quantiles"], args.rul_quantiles_tuple)
    loss_quantile = (q_each * rul_valid).sum() / rul_valid.sum().clamp_min(1.0)
    return loss_rul, loss_quantile


def weibull_prior_loss(outputs, batch, args):
    if getattr(args, "use_weibull_prior", False):
        return weibull_conditional_prior_loss(
            outputs, batch["anchor_time_h"], args.weibull_beta, args.weibull_eta,
            args.hazard_bin_width_h,
        )
    return outputs["rul_mu"].new_zeros(())


def weibull_training_loss(outputs, batch, args, *, per_window=False):
    from retention_moe.models.shared.weibull import survival_nll

    if "nll_scale_h" in outputs:
        outputs = dict(outputs, weibull_scale_h=outputs["nll_scale_h"])
    return survival_nll(
        outputs, batch["rul"], batch["rul_valid"], per_window=per_window,
        cumhaz_cap=getattr(args, "weibull_cumhaz_cap", 0.0),
    )


def weibull_crps_midpoints(outputs, batch, points):
    """Single-Weibull 2× integrated pinball loss in hours on exact events."""
    time = batch["rul"].reshape(-1)
    known = batch["rul_valid"].reshape(-1).bool() & time.isfinite() & (time >= 0)
    rows = known.nonzero(as_tuple=True)[0]
    # The mean used to construct nll_scale_h is already detached from location.
    scale = outputs["nll_scale_h"][rows].double()
    shape = outputs["weibull_shape"][rows].double()
    q = (torch.arange(points, device=time.device, dtype=torch.float64) + 0.5) / points
    predicted = scale * (-torch.log1p(-q)).pow(shape.reciprocal())
    error = time[rows, None].double() - predicted
    score = 2 * torch.maximum(q * error, (q - 1) * error).mean(dim=-1)
    return score.new_zeros(time.numel()).index_copy(0, rows, score)


def select_lifetime_windows(outputs, batch, *, eligible=None):
    """Select EOL-eligible anchors, retaining genuinely right-censored anchors."""
    if eligible is None:
        eligible = batch.get("lifetime_eligible")
        if eligible is None:
            return outputs, batch
    indices = eligible.nonzero(as_tuple=True)[0]
    prediction_keys = (
        "rul_mu", "rul_logvar", "rul_quantiles", "hazard", "failure_pmf", "survival",
        "weibull_scale_h", "weibull_shape", "weibull_log_weights", "nll_scale_h",
        "dl_eol_h", "corrected_eol_h",
    )
    label_keys = ("rul", "rul_valid", "event_bin", "event_observed", "anchor_time_h",
                  "rul_weight", "survival_weight")
    return (
        {key: outputs[key].index_select(0, indices) for key in prediction_keys if key in outputs},
        {key: batch[key].index_select(0, indices) for key in label_keys if key in batch},
    )


def weibull_point_loss(outputs, labels, args, target, *, batch_size=None):
    rul = labels["rul"]
    valid = labels["rul_valid"].bool() & rul.isfinite() & (rul >= 0)
    if batch_size is not None:
        weights = labels["rul_weight"].reshape_as(rul)
        valid = valid & (weights > 0)
    if target == "rul":
        error_h = outputs["rul_mu"][valid] - rul[valid]
    else:
        anchor = labels["anchor_time_h"]
        valid = valid & anchor.isfinite()
        error_h = outputs[f"{target}_h"][valid] - (anchor[valid].double() + rul[valid])
    if not error_h.numel():
        return error_h.new_zeros(())
    scale = args.rul_loss_scale_h
    error = error_h / scale
    if getattr(args, "rul_point_loss", "mse") == "huber":
        per_window = F.huber_loss(error, torch.zeros_like(error), delta=args.rul_huber_delta_h / scale,
                                  reduction="none")
    else:
        per_window = error.square()
    if batch_size is None:
        return per_window.mean()
    return (per_window * weights[valid]).sum() / batch_size


def compute_total_loss(
    outputs: Dict[str, torch.Tensor], 
    batch: Dict[str, torch.Tensor], 
    args,
    *,
    task_terms=None,
    loss_multipliers=None,
    point_only=False,
    device_balanced=False,
    shape_weights=None,
):
    lifetime, labels = select_lifetime_windows(outputs, batch)
    # Include trajectory-only rows and retain the actual size of the final batch.
    batch_size = batch["rul"].size(0) if device_balanced else None
    nll_outputs, nll_labels = lifetime, labels
    if device_balanced:
        nll_outputs, nll_labels = select_lifetime_windows(
            lifetime, labels, eligible=labels["survival_weight"].reshape(-1) > 0,
        )
    if point_only:
        error = (outputs["forecast_mu"] - batch["y_future"]).square()
        if getattr(args, "observed_trajectory_only", False):
            observed = batch["future_observed"]
            loss_traj = error.masked_fill(~observed, 0).sum() / observed.sum().clamp_min(1)
        else:
            loss_traj = error.mean()
    else:
        loss_traj = trajectory_loss(outputs, batch, args)
    loss_rul = loss_point = loss_quantile = loss_survival = loss_weibull = loss_traj.new_zeros(())
    loss_crps = loss_traj.new_zeros(())
    beta_crps = getattr(args, "weibull_crps_beta", 0.0)
    if shape_weights is not None and not nll_labels["rul"].numel():
        shape_weights.no_events += 1
    has_lifetime = labels["rul"].numel() > 0
    decoupled = "nll_scale_h" in outputs
    point_target = getattr(args, "rul_point_target", "legacy")
    explicit_point = point_target != "legacy" and "weibull_scale_h" in outputs
    legacy_decoupled = decoupled and not explicit_point
    if has_lifetime and point_only:
        valid = labels["rul_valid"].bool()
        rul_error = (lifetime["rul_mu"] - labels["rul"]).abs()
        loss_rul = rul_error.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
        loss_point = loss_rul
    elif has_lifetime:
        if "weibull_scale_h" in lifetime:
            # rul_valid denotes a known exact event even beyond the discrete plotting horizon.
            if nll_labels["rul"].numel():
                loss_survival = weibull_training_loss(nll_outputs, nll_labels, args, per_window=device_balanced)
                if beta_crps:
                    score_crps = weibull_crps_midpoints(nll_outputs, nll_labels, args.weibull_crps_quantiles)
                    if device_balanced:
                        loss_crps = (score_crps * nll_labels["survival_weight"].reshape(-1)).sum() / batch_size
                    else:
                        loss_crps = score_crps.mean()
                if device_balanced:
                    loss_survival = (loss_survival.reshape(-1) * nll_labels["survival_weight"].reshape(-1)).sum() / batch_size
                if shape_weights is not None:
                    loss_survival, loss_crps = shape_weights.combine(loss_survival, nll_outputs, nll_labels, batch_size)
                if beta_crps:
                    loss_survival = loss_survival + beta_crps * loss_crps / args.rul_loss_scale_h
            if explicit_point:
                loss_rul = loss_point = weibull_point_loss(lifetime, labels, args, point_target, batch_size=batch_size)
            elif legacy_decoupled:
                valid = labels["rul_valid"].bool()
                if valid.any():
                    target = labels["rul"][valid]
                    error_sq = ((lifetime["rul_mu"][valid] - target) / args.time_norm_h).square()
                    loss_rul = error_sq.mean()
                    loss_point = loss_rul
                    if getattr(args, "lifetime_eol_residual_h", 0.):
                        gap = lifetime["corrected_eol_h"][valid] - labels["anchor_time_h"][valid]
                        softness = args.lifetime_softplus_h
                        cutoff_rul = softness * math.log1p(math.exp(-1))
                        recover = (gap < -softness) & (target > cutoff_rul)
                        # Extend the training map by its tangent at gap=-softness.
                        # A clearly premature EOL can then move even if the reported mean has saturated.
                        extended_mean = cutoff_rul + (gap + softness) / (1 + math.e)
                        extended_sq = ((extended_mean - target) / args.time_norm_h).square()
                        loss_point = torch.where(recover, extended_sq, error_sq).mean()
        else:
            loss_rul, loss_quantile = legacy_rul_losses(lifetime, labels, args)
            loss_survival = discrete_survival_nll(
                lifetime["hazard"], labels["event_bin"], labels["event_observed"],
            )
        loss_weibull = weibull_prior_loss(lifetime, labels, args)

    # MoE loss
    moe_loss = outputs.get("moe_aux_loss_weighted", outputs["forecast_mu"].new_tensor(0.0))

    weights = loss_multipliers or {}
    w_traj = (args.lambda_traj * weights.get("trajectory", 1.0)) * loss_traj
    w_rul = loss_point if legacy_decoupled else (args.lambda_rul * weights.get("location", 1.0)) * loss_rul
    w_quantile = args.lambda_quantile * loss_quantile
    w_survival = (loss_survival if legacy_decoupled else
                  (args.lambda_survival * weights.get("shape", 1.0)) * loss_survival)
    w_weibull = args.lambda_weibull * loss_weibull
    loss = w_traj + w_rul + w_quantile + w_survival + w_weibull + moe_loss
    if task_terms is not None:
        task_terms["trajectory"] = w_traj
        if explicit_point or decoupled or point_only or "weibull_scale_h" not in outputs:
            task_terms["rul_point_quantile"] = w_rul + w_quantile
        task_terms["survival_with_prior"] = w_survival + w_weibull
    parts = {
        "total": float(loss.detach().cpu()),
        # raw parts
        "traj": float(loss_traj.detach().cpu()),
        "rul": float(loss_rul.detach().cpu()),
        "quantile": float(loss_quantile.detach().cpu()),
        "survival": float(loss_survival.detach().cpu()),
        "weibull": float(loss_weibull.detach().cpu()),
        "moe": float(moe_loss.detach().cpu()) if torch.is_tensor(moe_loss) else float(moe_loss),
        # weighted parts
        "w_traj": float(w_traj.detach().cpu()),
        "w_rul": float(w_rul.detach().cpu()),
        "w_quantile": float(w_quantile.detach().cpu()),
        "w_survival": float(w_survival.detach().cpu()),
        "w_weibull": float(w_weibull.detach().cpu()),
    }
    if beta_crps or shape_weights is not None:
        parts["shape_crps_h"] = float(loss_crps.detach().cpu())
    if not explicit_point and getattr(args, "lifetime_eol_residual_h", 0.):
        parts["rul_recovery"] = parts["w_rul"] - parts["rul"]

    cap = getattr(args, "weibull_cumhaz_cap", 0.0)
    if cap and nll_labels["rul"].numel() and "weibull_scale_h" in nll_outputs:
        from retention_moe.models.shared.weibull import survival_nll, tail_fraction

        with torch.no_grad():
            parts["weibull_exact_nll"] = float(survival_nll(nll_outputs, nll_labels["rul"], nll_labels["rul_valid"]))
            parts["weibull_tail_component_fraction"] = float(tail_fraction(nll_outputs, nll_labels["rul"], cap))

    return loss, parts
