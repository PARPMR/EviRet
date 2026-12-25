"""
Multi-task probabilistic output heads for power-device lifetime prediction.

The decoder hidden states are mapped to:
    1. future trajectory distribution: mean + log variance
    2. RUL Gaussian head: mean + log variance
    3. RUL quantile head
    4. hazard / survival distribution over future time bins
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


TRAJECTORY_LOGVAR_LIMITS = (-10.0, 5.0)
LEGACY_RUL_LOGVAR_LIMITS = (-10.0, 8.0)


class LifetimeOutputHeads(nn.Module):
    """
    Multi-output heads for RUL, hazard, survival, and trajectory prediction.

    Parameters
    ----------
    d_model:
        Decoder hidden dimension.
    c_out:
        Number of trajectory output variables.
    pred_len:
        Forecast horizon.
    hazard_bins:
        Number of discrete future bins for hazard modeling.
    quantiles:
        Quantile levels for RUL interval prediction.
    hidden_dim:
        Hidden dimension inside heads.
    """
    def __init__(
        self,
        d_model: int,
        c_out: int,
        pred_len: int,
        hazard_bins: int = 64,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        hidden_dim: int = 128,
        continuous_head=None,
    ):
        super().__init__()
        self.c_out = c_out
        self.pred_len = pred_len
        self.hazard_bins = hazard_bins
        self.quantiles = tuple(float(q) for q in quantiles)

        self.traj_mu = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, c_out),
        )
        self.traj_logvar = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, c_out),
        )

        self.continuous_head = continuous_head
        if continuous_head is not None:
            return

        self.rul_mu = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.rul_logvar = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.rul_quantile = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(self.quantiles)),
        )

        self.hazard_head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hazard_bins),
        )

    @staticmethod
    def hazard_to_survival(hazard: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        Convert discrete hazard h_k to survival S_k.
        S_k = Π(1 - h_i) for i=1..k
        """
        return torch.cumprod(1.0 - hazard + eps, dim=-1)
    
    @staticmethod
    def hazard_to_pmf(hazard: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        Convert discrete hazard h_k to failure probability mass p_k.
        output: S_k-1 * h_k
        """
        B, K = hazard.shape
        survival_prev = torch.cat(
            [
                torch.ones(B, 1, device=hazard.device, dtype=hazard.dtype),
                torch.cumprod(1.0 - hazard[:, :-1] + eps, dim=-1),
            ],
            dim=-1,
        )
        return survival_prev * hazard


    def trajectory_outputs(self, pred_hidden):
        return {
            "forecast_mu": self.traj_mu(pred_hidden),
            "forecast_logvar": self.traj_logvar(pred_hidden).clamp(*TRAJECTORY_LOGVAR_LIMITS),
        }

    def rul_outputs(self, pooled):
        rul_mu = F.softplus(self.rul_mu(pooled))    # RUL的均值预测 [B, 1]
        rul_logvar = self.rul_logvar(pooled).clamp(*LEGACY_RUL_LOGVAR_LIMITS) # RUL的方差预测 [B, 1]

        rul_quantiles = F.softplus(self.rul_quantile(pooled))   # RUL分位数预测 [B, num_quantiles]
        rul_quantiles, _ = torch.sort(rul_quantiles, dim=-1)

        return {"rul_mu": rul_mu, "rul_logvar": rul_logvar, "rul_quantiles": rul_quantiles}

    def forward(self, dec_hidden: torch.Tensor, baseline=None) -> Dict[str, torch.Tensor]:
        pred_hidden = dec_hidden[:, -self.pred_len:, :]
        pooled = pred_hidden[:, -1, :]
        trajectory = self.trajectory_outputs(pred_hidden)
        if self.continuous_head is not None:
            return {**trajectory, **self.continuous_head(pooled, baseline)}

        hazard = torch.sigmoid(self.hazard_head(pooled))    # [B, hazard_bins]
        survival = self.hazard_to_survival(hazard)  # [B, hazard_bins]
        failure_pmf = self.hazard_to_pmf(hazard)
        failure_cdf = torch.cumsum(failure_pmf, dim=-1).clamp(max=1.0)  # [B,]

        return {
            **trajectory,
            **self.rul_outputs(pooled),
            "hazard": hazard,
            "survival": survival,
            "failure_pmf": failure_pmf,
            "failure_cdf": failure_cdf,
        }
    

def gaussian_nll(y: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Gaussian negative log likelihood without constants.
    Loss function for <forecast_mu> and <forecast_logvar>
    """
    return 0.5 * torch.exp(-logvar) * (y - mu).pow(2) + 0.5 * logvar


def pinball_loss(
    target: torch.Tensor,
    pred_quantiles: torch.Tensor,
    quantiles: Sequence[float],
) -> torch.Tensor:
    """
    Quantile regression loss for RUL interval prediction.

    target:
        [B, 1] or [B]
    pred_quantiles:
        [B, Q]
    """
    if target.ndim == 1:
        target = target.unsqueeze(-1)   # [B, 1]

    losses = []
    for idx, tau in enumerate(quantiles):
        err = target - pred_quantiles[:, idx:idx+1]
        losses.append(torch.max(tau * err, (tau - 1.0) * err))
    return torch.cat(losses, dim=-1).mean()


def discrete_survival_nll(
    hazard: torch.Tensor,
    event_bin: torch.Tensor,
    event_observed: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Discrete-time survival negative log likelihood.

    hazard:
        [B, K]
    event_bin:
        [B], integer bin index in [0, K-1]
    event_observed:
        [B], 1 if failure observed, 0 if right-censored
    """
    B, K = hazard.shape
    event_bin = event_bin.long().clamp(0, K - 1)   # 确保区间索引在合法范围
    event_observed = event_observed.float()

    pmf = LifetimeOutputHeads.hazard_to_pmf(hazard, eps=eps)   # [B, K]
    survival = LifetimeOutputHeads.hazard_to_survival(hazard, eps=eps)

    p_event = pmf[torch.arange(B, device=hazard.device), event_bin].clamp_min(eps)
    s_censor = survival[torch.arange(B, device=hazard.device), event_bin].clamp_min(eps)
    loss_event = -torch.log(p_event)
    loss_censor = -torch.log(s_censor)

    return (event_observed * loss_event + (1.0 - event_observed) * loss_censor).mean()