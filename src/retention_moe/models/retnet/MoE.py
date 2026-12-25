"""
Mixture-of-Experts feed-forward layer.

The MoE layer replaces the standard FFN. In lifetime prediction, experts can
specialize in different degradation regimes, such as healthy stage, slow drift,
accelerated degradation, and abnormal thermal/electrical stress.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name in {"silu", "swish"}:
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


class DenseFFN(nn.Module):
    """Standard position-wise FFN used when MoE is disabled."""
    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        if activation == "gelu":
            act = nn.GELU()
        elif activation == "relu":
            act = nn.ReLU()
        elif activation in {"silu", "swish"}:
            act = nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        
        d_ff = d_model * 4 if d_ff is None else d_ff

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            act,
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeedForwardExpert(nn.Module):
    """Single FFN expert."""

    def __init__(self, d_model: int, d_ff: int, dropout: float, activation: str = "gelu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            _activation(activation),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    

class SparseMoE(nn.Module):
    """
    Token-level top-k routing with an optional always-on shared expert.

    Parameters
    ----------
    d_model:
        Hidden dimension.
    d_ff:
        Expert hidden dimension.
    num_experts:
        Number of routed experts.
    top_k:
        Number of routed experts selected per token.
    dropout:
        Dropout in each expert.
    activation:
        Expert activation.
    router_noise:
        Optional Gaussian noise added to router logits during training.
    use_shared_expert:
        Add a separate FFN whose output contributes to every token.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.1,
        activation: str = "gelu",
        router_noise: float = 0.0,
        use_shared_expert: bool = False,
        sparse_dispatch: bool = False,
    ):
        super().__init__()
        self.num_experts = 1 if num_experts < 1 else num_experts
        self.top_k = min(top_k, self.num_experts) if top_k < 1 or top_k > num_experts else top_k
        self.router_noise = router_noise
        self.sparse_dispatch = sparse_dispatch
        self.routing_mode = "normal"
        self.fixed_expert_index = 0
        self._fixed_prior: Optional[torch.Tensor] = None
        self._routing_permutation: Optional[torch.Tensor] = None

        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList(
            [FeedForwardExpert(d_model, d_ff, dropout, activation) for _ in range(num_experts)]
        )
        self.shared_expert = (
            FeedForwardExpert(d_model, d_ff, dropout, activation)
            if use_shared_expert else None
        )

    def set_routing_intervention(
        self,
        mode: str = "normal",
        *,
        seed: int = 0,
        fixed_expert_index: int = 0,
        fixed_prior: Optional[torch.Tensor] = None,
    ) -> None:
        """Configure an evaluation-only routing intervention.

        ``permuted`` preserves the learned gate weights but sends each selected
        route to a different expert. ``fixed_expert`` routes every token to the
        same expert set. ``fixed_prior`` uses one token-independent probability
        vector. Call with ``normal`` to restore learned dynamic routing.
        """
        valid_modes = {"normal", "permuted", "fixed_expert", "fixed_prior"}
        if mode not in valid_modes:
            raise ValueError(f"Unknown routing intervention: {mode}")

        self.routing_mode = mode
        self.fixed_expert_index = int(fixed_expert_index) % self.num_experts
        self._fixed_prior = None
        self._routing_permutation = None

        if mode == "fixed_prior":
            if fixed_prior is None:
                raise ValueError("fixed_prior mode requires a probability vector.")
            prior = torch.as_tensor(
                fixed_prior,
                dtype=self.router.weight.dtype,
                device=self.router.weight.device,
            ).reshape(-1)
            if prior.numel() != self.num_experts:
                raise ValueError(
                    f"fixed_prior has {prior.numel()} entries; expected {self.num_experts}."
                )
            if torch.any(prior < 0) or float(prior.sum()) <= 0:
                raise ValueError("fixed_prior must be non-negative with a positive sum.")
            self._fixed_prior = prior / prior.sum()

        if mode == "permuted":
            if self.num_experts < 2:
                raise ValueError("permuted routing requires at least two experts.")
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed))
            base = torch.arange(self.num_experts)
            permutation = None
            for _ in range(128):
                candidate = torch.randperm(self.num_experts, generator=generator)
                if torch.all(candidate != base):
                    permutation = candidate
                    break
            if permutation is None:
                permutation = torch.roll(base, shifts=1)
            self._routing_permutation = permutation.to(self.router.weight.device)

    def _dispatch(self, x, indices, weights):
        tokens = x.flatten(0, 1)
        indices = indices.flatten(0, 1)
        weights = weights.flatten(0, 1)
        output = torch.zeros_like(tokens)
        for expert_index, expert in enumerate(self.experts):
            rows, slots = torch.where(indices == expert_index)
            if rows.numel():
                routed = expert(tokens.index_select(0, rows)) * weights[rows, slots, None]
                output.index_add_(0, rows, routed.to(output.dtype))
        return output.reshape_as(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, object]]:
        """
        ---------- Parameters ----------
        x: [B, L, D]

        ---------- Returns ----------
        y: [B, L, D]
        aux: Dictionary with router probabilities and load-balance loss.
        """
        logits = self.router(x)
        # Random shuffing and forced diversion can load balancing
        if self.training and self.router_noise > 0:
            logits = logits + torch.randn_like(logits) * self.router_noise

        if self.training and self.routing_mode != "normal":
            raise RuntimeError("Routing interventions are evaluation-only; restore mode='normal' before training.")

        learned_probs = F.softmax(logits, dim=-1)
        routing_probs = learned_probs
        if self.routing_mode == "fixed_prior":
            routing_probs = self._fixed_prior.view(1, 1, -1).expand_as(learned_probs)

        top_probs, top_idx = torch.topk(routing_probs, k=self.top_k, dim=-1)    # [B, L, top_k]
        if self.training and self.top_k == 1:
            # Straight-through gate: unit forward weight, selected probability gradient.
            top_probs = 1.0 + (top_probs - top_probs.detach())
        else:
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        if self.routing_mode == "fixed_expert":
            fixed = (
                self.fixed_expert_index
                + torch.arange(self.top_k, device=x.device)
            ) % self.num_experts
            top_idx = fixed.view(1, 1, -1).expand(*x.shape[:2], -1)
            top_probs = torch.full_like(top_probs, 1.0 / self.top_k)
        elif self.routing_mode == "permuted":
            top_idx = self._routing_permutation[top_idx]

        effective_probs = torch.zeros_like(learned_probs)
        effective_probs.scatter_add_(dim=-1, index=top_idx, src=top_probs)

        if self.sparse_dispatch:
            y = self._dispatch(x, top_idx, top_probs)
        else:
            expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-2)
            selected = torch.gather(
                expert_outputs, dim=-2,
                index=top_idx.unsqueeze(-1).expand(*top_idx.shape, x.shape[-1]),
            )
            y = (selected * top_probs.unsqueeze(-1)).sum(dim=-2)

        if self.shared_expert is not None:
            y = y + self.shared_expert(x)

        # Load balancing applies to the routed experts.
        mean_prob = learned_probs.mean(dim=[0, 1])    # [num_experts]
        hard_selection = F.one_hot(top_idx, num_classes=self.num_experts).float().mean(dim=-2)  # [B, L, num_experts]
        mean_usage = hard_selection.mean(dim=(0, 1))  # [num_experts]
        load_balance_loss = self.num_experts * torch.sum(mean_prob * mean_usage)

        aux = {
            "router_probs": learned_probs,
            "router_logits": logits,
            "selected_expert_indices": top_idx,
            "selected_expert_weights": top_probs,
            "effective_router_probs": effective_probs,
            "routing_mode": self.routing_mode,
            "load_balance_loss": load_balance_loss,
        }
        return y, aux

        
if __name__ == "__main__":
    # Simple test
    moe = SparseMoE(d_model=512, d_ff=512*4, num_experts=4, top_k=2)
    x = torch.randn(10, 2000, 512)
    y, aux = moe(x)
    print("Output shape:", y.shape)
    print("Aux keys:", aux.keys())
