"""Location and shape of a conditional Weibull, with optional ordered EOL correction."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from retention_moe.models.shared.weibull import WeibullLifetime


def update_eol(fused, gain, devices, indices, state):
    """Differentiate through this ordered batch; carry only detached history across batches."""
    estimates, gains = [], []
    for i, (device, index) in enumerate(zip(devices, indices)):
        previous = state.get(device)
        if previous is None:
            estimate, k = fused[i], torch.ones_like(gain[i])
        else:
            last_index, last = previous
            if index <= last_index:
                raise ValueError("Dynamic lifetime requires strictly increasing anchors per device and a fresh state per pass.")
            k = gain[i]
            estimate = last + k * (fused[i] - last)
        estimates.append(estimate)
        gains.append(k)
        state[device] = (index, estimate)
    for device in set(devices):
        index, value = state[device]
        state[device] = (index, value.detach())
    return torch.stack(estimates), torch.stack(gains)


def stabilized_distribution(head, shape, gap, time, *, tau=0.0, floor=0.0):
    positive = tau * F.softplus(gap / tau) if tau else gap
    mean = positive.clamp_min(1e-12)
    out = head.distribution_from_shape(torch.zeros_like(shape), shape, mean,
                                       scale_floor=floor, exact_variance=bool(tau or floor))
    gamma = torch.lgamma(1 + 1 / shape).exp()
    raw_scale = mean / gamma
    nll_scale = mean.detach() / gamma
    if floor:
        nll_scale = nll_scale.clamp_min(floor)
    return dict(out, nll_scale_h=nll_scale, rul_gap_h=gap, rul_mapping_time_h=time,
                rul_pre_floor_h=mean, rul_mean_clipped=positive < 1e-12,
                weibull_scale_raw_h=raw_scale, weibull_floor_active=raw_scale < floor,
                effective_eol_h=time + out["rul_mu"])


class GroupedWeibull(WeibullLifetime):
    def __init__(self, cfg, levels):
        super().__init__(cfg.d_model, cfg.head_hidden_dim, cfg.weibull_components,
                         cfg.hazard_bin_width_h, cfg.hazard_bins, levels)
        self.absolute = cfg.lifetime_absolute_time
        self.decoupled = cfg.lifetime_decoupled
        self.separate_heads = self.decoupled or getattr(cfg, "lifetime_separate_heads", False)
        self.softplus = cfg.lifetime_softplus
        self.dynamic = cfg.dynamic_lifetime
        self.post_correction_tau = (cfg.rul_post_correction_softplus_h
                                    if getattr(cfg, "rul_post_correction_softplus", False) else 0.0)
        self.weibull_scale_floor = getattr(cfg, "weibull_scale_floor_h", 0.0)
        self.time_only = getattr(cfg, "lifetime_time_only", False)
        self.norm_h, self.softness_h = cfg.time_norm_h, cfg.lifetime_softplus_h
        self.residual_h = getattr(cfg, "lifetime_eol_residual_h", 0.0)
        self.train_reference = getattr(cfg, "lifetime_train_eol_ref", False)
        self.location_uses_age = (
            self.absolute and not self.train_reference
            and not getattr(cfg, "relative_time_encoding", False)
        )
        if self.components != 1:
            raise ValueError("The revised lifetime head models one conditional Weibull.")
        if not all(x is not None and math.isfinite(x) and x > 0 for x in (self.norm_h, self.softness_h)):
            raise ValueError("Lifetime time normalization and Softplus scale require positive fixed hours.")
        if not math.isfinite(self.residual_h) or self.residual_h < 0 or (self.residual_h and not self.softplus):
            raise ValueError("The EOL residual scale requires nonnegative finite hours and the Softplus head.")
        if self.train_reference:
            if not (self.residual_h and self.softplus and self.separate_heads):
                raise ValueError("Train-referenced EOL requires a positive residual scale and separate Softplus heads.")
            self.register_buffer("eol_reference_h", torch.tensor(float("nan"), dtype=torch.float64))
        if self.decoupled:
            if cfg.use_weibull_prior or cfg.point_warmup_epochs or cfg.head_finetune_epochs:
                raise ValueError("Decoupled lifetime training uses simultaneous point and shape losses in one stage.")
        if self.separate_heads:
            del self.net
            self.location = nn.Sequential(nn.Linear(cfg.d_model + int(self.location_uses_age), cfg.head_hidden_dim),
                                          nn.GELU(), nn.Linear(cfg.head_hidden_dim, 1))
            self.shape = nn.Sequential(nn.Linear(cfg.d_model, cfg.head_hidden_dim), nn.GELU(),
                                       nn.Linear(cfg.head_hidden_dim, 1))
        elif self.location_uses_age:
            self.location_age = nn.Linear(1, 1, bias=False)
        if self.softplus:
            # Start the absolute EOL candidate one normalization unit from time zero.
            # This bias is trainable and imposes no floor on the predicted lifetime.
            with torch.no_grad():
                (self.location[-1] if self.separate_heads else self.net[-1]).bias[-1].fill_(0. if self.residual_h else 1.)
        if self.dynamic:
            self.gain_logit = nn.Parameter(torch.zeros(()))

    def forward(self, hidden, age, *, shape_offset=None, context=None, state=None):
        if self.separate_heads:
            loc_input = torch.cat([hidden, age], -1) if self.location_uses_age else hidden
            delta = self.location(loc_input).double()
            raw_shape = self.shape(hidden.detach() if self.decoupled else hidden).double()
        else:
            _, raw_shape, delta = self.net(hidden).double().chunk(3, -1)
            if self.location_uses_age:
                delta = delta + self.location_age(age)
        if shape_offset is not None:
            raw_shape = raw_shape + shape_offset
        t = age.double() * self.norm_h
        direct_mean = 100 * delta.clamp(-20, 20).exp() if not self.softplus else None
        if self.residual_h:
            reference = self.eol_reference_h if self.train_reference else self.norm_h
            dl = reference + delta * self.residual_h
        else:
            dl = delta * self.norm_h if self.softplus else t + direct_mean
        corrected = dl
        diagnostics = {"dl_eol_h": dl}
        if self.dynamic:
            if self.time_only:
                ext, confidence = dl.new_full(dl.shape, float("nan")), torch.zeros_like(dl)
            else:
                ext, confidence = context["ext_estimate"].double().split(1, -1)
            valid = torch.isfinite(ext) & (confidence > 0)
            confidence = torch.where(valid, confidence.clamp(0, 1), 0.)
            alpha = 1 - 0.95 * confidence
            fused = dl + (1 - alpha) * (torch.where(valid, ext, dl) - dl)
            gain = (self.gain_logit + confidence).sigmoid()
            corrected, gain = update_eol(fused, gain, context["sample_id"],
                                         context["anchor_index"].tolist(), state if state is not None else {})
            diagnostics.update(ext_eol_h=ext, ext_valid=valid, ext_confidence=confidence,
                               dl_weight=alpha, fused_eol_h=fused, correction_gain=gain)
        if self.post_correction_tau or self.weibull_scale_floor:
            out = stabilized_distribution(self, 0.6 + 5.4 * raw_shape.sigmoid(), corrected - t, t,
                                          tau=self.post_correction_tau, floor=self.weibull_scale_floor)
            return dict(out, corrected_eol_h=corrected, **diagnostics)
        if self.softplus:
            mean = self.softness_h * F.softplus((corrected - t) / self.softness_h)
        else:
            mean = corrected - t if self.dynamic else direct_mean
        mean = mean.clamp_min(1e-12)
        out = self.distribution(torch.zeros_like(raw_shape), raw_shape, mean)
        if self.decoupled:
            out["nll_scale_h"] = mean.detach() / torch.lgamma(1 + 1 / out["weibull_shape"]).exp()
        return dict(out, corrected_eol_h=corrected, **diagnostics)
