"""Lightweight trajectory and decoder-state adapters for a frozen RetNet."""
import math

import torch
from torch import nn


def observed_history(x, dataset, original_history=None):
    """Return the original measured channels and their observation mask."""
    values = x if original_history is None else original_history
    return values[..., list(dataset.target_indices)], x[..., dataset.mask_indices] > 0.5


class TimeIndexFusion(nn.Module):
    """Fit a channel-wise masked ridge readout on the current lookback window."""

    def __init__(self, width, channels, ridge):
        super().__init__()
        self.register_buffer("frequency", torch.tensor([0.5, 1.0, 2.0, 4.0]))
        self.basis = nn.Sequential(nn.Linear(9, width), nn.ReLU(), nn.Linear(width, width))
        self.gate = nn.Parameter(torch.zeros(channels))
        self.ridge = ridge

    def forward(self, base, history, observed):
        length, horizon = history.shape[1], base.shape[1]
        t = torch.linspace(0, 1, length + horizon, device=base.device)[:, None]
        angle = 2 * math.pi * t * self.frequency
        z = self.basis(torch.cat((t, angle.sin(), angle.cos()), dim=-1))
        z = torch.cat((torch.ones_like(t), z), dim=-1)
        past, future = z.split([length, horizon])
        weight = observed.transpose(1, 2).to(base.dtype)
        weighted = past.T * weight.unsqueeze(-2)
        gram = weighted @ past
        rhs = weighted @ history.transpose(1, 2).unsqueeze(-1)
        eye = torch.eye(z.shape[-1], device=z.device, dtype=z.dtype)
        coef = torch.linalg.solve(gram + self.ridge * eye, rhs)
        trend = (future @ coef).squeeze(-1).transpose(1, 2)
        gate = self.gate.sigmoid() * observed.any(dim=1)
        return base + gate[:, None] * (trend - base)


def observation_context(history, observed):
    """Mean, spread and latest measured value of each channel in the lookback."""
    weight = observed.to(history.dtype)
    n = weight.sum(dim=1).clamp_min(1)
    mean = (history * weight).sum(dim=1) / n
    std = (((history - mean[:, None]).square() * weight).sum(dim=1) / n).sqrt()
    index = torch.arange(history.shape[1], device=history.device)[None, :, None]
    last = (index * observed).amax(dim=1, keepdim=True)
    latest = history.gather(1, last).squeeze(1) * observed.any(dim=1)
    return torch.stack((mean, std, latest), dim=-1)


class OutputAdapter(nn.Module):
    """Identity-initialized, gated horizon correction with shared channel weights."""

    def __init__(self, horizon, channels):
        super().__init__()
        self.residual = nn.Linear(horizon + 3, horizon)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.gate = nn.Parameter(torch.zeros(channels))

    def forward(self, prediction, context):
        x = torch.cat((prediction.transpose(1, 2), context), dim=-1)
        return prediction + self.gate.sigmoid() * self.residual(x).transpose(1, 2)


class DecoderAffine(nn.Module):
    """Fine-tune scale and bias before the shared trajectory and lifetime heads."""

    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, hidden):
        return self.scale * hidden + self.bias
