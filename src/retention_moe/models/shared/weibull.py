"""A conditional Weibull mixture on remaining hours from the forecast origin."""
import math

import torch
from torch import nn


def _log_time_ratio(time, scale):
    return time.double().clamp_min(1e-30).log().unsqueeze(-1) - scale.double().log().unsqueeze(1)


def log_components(time, shape, scale, *, cumhaz_cap=0.0, exact=False):
    """Return component log survival and log density, with an optional training surrogate."""
    log_ratio = _log_time_ratio(time, scale)
    k = shape.double().unsqueeze(1)
    z = k * log_ratio
    if cumhaz_cap:
        if not math.isfinite(cumhaz_cap) or cumhaz_cap <= 0:
            raise ValueError("Weibull cumulative-hazard cutoff must be positive and finite.")
        z0 = math.log(cumhaz_cap)
        # Continue exp(z) along its tangent beyond z0, limiting dH/dz while
        # retaining a gradient for a badly underestimated scale.
        hazard = torch.where(z > z0, cumhaz_cap * (1 + z - z0), z.clamp_max(z0).exp())
    else:
        hazard = z.exp() if exact else z.clamp_max(500).exp()
    log_s = -hazard
    log_f = k.log() - scale.double().log().unsqueeze(1) + (k - 1) * log_ratio + log_s
    return log_s, log_f


def survival_nll(outputs, time, observed, *, per_window=False, cumhaz_cap=0.0, exact=False):
    log_s, log_f = log_components(
        time.reshape(-1, 1), outputs["weibull_shape"], outputs["weibull_scale_h"],
        cumhaz_cap=cumhaz_cap, exact=exact,
    )
    terms = torch.where(observed.reshape(-1, 1, 1).bool(), log_f, log_s)
    log_weight = outputs["weibull_log_weights"].double().unsqueeze(1)
    nll = -torch.logsumexp(log_weight + terms, dim=-1).squeeze(-1)
    return nll if per_window else nll.mean()


def tail_fraction(outputs, time, cumhaz_cap):
    ratio = _log_time_ratio(time.reshape(-1, 1), outputs["weibull_scale_h"])
    z = outputs["weibull_shape"].double().unsqueeze(1) * ratio
    return (z > math.log(cumhaz_cap)).double().mean()


def observed_rul_nll(predictions, valid):
    """Score saved continuous distributions on the same observed anchors as point metrics."""
    params = {key: torch.as_tensor(predictions[key][valid])
              for key in ("weibull_log_weights", "weibull_scale_h", "weibull_shape")}
    time = torch.as_tensor(predictions["rul"][valid])
    return float(survival_nll(params, time, torch.ones_like(time)))


class WeibullLifetime(nn.Module):
    def __init__(self, d_model, hidden_dim, components, width, bins, levels):
        super().__init__()
        if components not in (1, 2) or width <= 0 or not levels or any(not 0 < q < 1 for q in levels):
            raise ValueError("Invalid Weibull components, time bins or quantile levels.")
        self.components = components
        self.register_buffer("edges", torch.arange(1, bins + 1, dtype=torch.float64) * width)
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float64))
        self.net = nn.Sequential(nn.Linear(d_model, hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, components * 3))

    def quantiles(self, shape, scale, weights):
        q = self.levels[None, :, None]
        component_q = scale[:, None] * (-torch.log1p(-q)).pow(1 / shape[:, None])
        if self.components == 1:
            return component_q.squeeze(-1)
        # Quantiles are diagnostics. The differentiable training objective is the mixture likelihood.
        with torch.no_grad():
            low, high = component_q.amin(-1), component_q.amax(-1)
            for _ in range(36):
                mid = (low + high) / 2
                cdf = (weights[:, None] * -torch.expm1(-(mid[:, :, None] / scale[:, None]).pow(shape[:, None]))).sum(-1)
                below = cdf < q.squeeze(-1)
                low, high = torch.where(below, mid, low), torch.where(below, high, mid)
            return (low + high) / 2

    def forward(self, hidden, baseline, *, shape_offset=None):
        logits, raw_shape, delta = self.net(hidden).double().chunk(3, dim=-1)
        if shape_offset is not None:
            raw_shape = raw_shape + shape_offset
        # Preserve multiplicative corrections even when HI reaches its terminal level early.
        mean = baseline * delta.clamp(-20, 20).exp()
        return self.distribution(logits, raw_shape, mean)

    def distribution(self, logits, raw_shape, mean):
        shape = 0.6 + 5.4 * raw_shape.sigmoid()
        return self.distribution_from_shape(logits, shape, mean)

    def distribution_from_shape(self, logits, shape, mean, *, scale_floor=0.0, exact_variance=False):
        log_w = logits.log_softmax(-1)
        weights = log_w.exp()
        log_gamma = torch.lgamma(1 + 1 / shape)
        gamma = log_gamma.exp()
        raw_scale = mean / gamma
        scale = raw_scale.clamp_min(scale_floor) if scale_floor else raw_scale
        component_mean = torch.where(raw_scale < scale_floor, scale * gamma, mean) if scale_floor else mean
        mu = (weights * component_mean).sum(-1, keepdim=True)
        log_gamma2 = torch.lgamma(1 + 2 / shape)
        if exact_variance:
            if self.components != 1:
                raise ValueError("The exact log-variance calculation requires one Weibull.")
            logvar = 2 * scale.log() + log_gamma2 + (-torch.expm1(2 * log_gamma - log_gamma2)).log()
        else:
            second = (weights * scale.square() * log_gamma2.exp()).sum(-1, keepdim=True)
            logvar = (second - mu.square()).clamp_min(1e-12).log()
        log_s, _ = log_components(self.edges[None], shape, scale)
        log_s = torch.logsumexp(log_s + log_w[:, None], dim=-1)
        prev = torch.cat((torch.zeros_like(log_s[:, :1]), log_s[:, :-1]), dim=1)
        hazard = -torch.expm1((log_s - prev).clamp_max(0))
        return {"rul_mu": mu, "rul_logvar": logvar,
                "rul_quantiles": self.quantiles(shape, scale, weights),
                "weibull_log_weights": log_w, "weibull_shape": shape, "weibull_scale_h": scale,
                "survival": log_s.exp(), "failure_cdf": -torch.expm1(log_s.clamp_max(0)),
                "failure_pmf": prev.exp() * hazard, "hazard": hazard}
