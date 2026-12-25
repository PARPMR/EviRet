"""
RetNet-style encoder/decoder blocks for lifetime prediction.

Time-aware version
------------------
This file upgrades the retention decay from token-index distance

    exp[-alpha_h * (i - j)]

to optional physical-time / cycle-distance decay

    exp[-alpha_h * (tau_i - tau_j)]

where tau can be actual aging time, cycle count, accumulated operating time,
or the cumulative sum of normalized delta_t.

Important:
    - XPos is not changed here. It still works on token order.
    - time_pos only modifies the exponential decay term.
    - If time_pos is None, the module falls back to standard index-based decay.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .LocalTrendConv import DepthwiseSeparableConv1d
from .MoE import DenseFFN, SparseMoE
from .xpos import XPosRotaryEmbedding


def _empty_moe_aux(x: torch.Tensor) -> Dict[str, torch.Tensor | None]:
    return {
        "load_balance_loss": x.new_tensor(0.0),
        "router_probs": None,
    }


class MultiScaleRetention(nn.Module):
    """
    Multi-head retention with XPos and exponential temporal decay.

    Standard index-based kernel:
        R_h(i, j) = <q_i, k_j> / sqrt(d_head) * exp(-alpha_h * (i - j))

    Time-aware kernel:
        R_h(i, j) = <q_i, k_j> / sqrt(d_head) * exp(-alpha_h * (tau_i - tau_j))
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        causal: bool = True,
        xpos_base: float = 10000.0,
        xpos_scale_base: float = 512.0,
        retention_decay_min: float = 1.0 / 512.0,
        retention_decay_max: float = 1.0 / 16.0,
        learnable_decay: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal
        self.inference_mode = "parallel"
        self.chunk_size = 64
        self.learnable_decay = learnable_decay

        if self.head_dim % 2 != 0:
            raise ValueError("d_model / n_heads must be even for XPos rotary embedding.")

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.xpos = XPosRotaryEmbedding(
            head_dim=self.head_dim,
            base=xpos_base,
            scale_base=xpos_scale_base,
        )

        init_rates = torch.logspace(
            start=torch.log10(torch.tensor(retention_decay_min)),
            end=torch.log10(torch.tensor(retention_decay_max)),
            steps=n_heads,
        )

        if learnable_decay:
            init_param = torch.log(torch.expm1(init_rates).clamp_min(1e-8))
            self.decay_param = nn.Parameter(init_param)
        else:
            self.register_buffer("decay_rates", init_rates, persistent=False)

        self.dropout = nn.Dropout(dropout)

    def _get_decay_rates(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.learnable_decay:
            return F.softplus(self.decay_param).to(device=device, dtype=dtype)
        return self.decay_rates.to(device=device, dtype=dtype)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

    @staticmethod
    def _format_time_pos(
        time_pos: Optional[torch.Tensor],
        batch_size: int,
        length: int,
        device: torch.device,
        dtype: torch.dtype,
        name: str,
    ) -> Optional[torch.Tensor]:
        if time_pos is None:
            return None

        if time_pos.ndim == 1:
            if time_pos.shape[0] != length:
                raise ValueError(f"{name} length mismatch: expected {length}, got {time_pos.shape[0]}.")
            time_pos = time_pos[None, :].expand(batch_size, -1)
        elif time_pos.ndim == 2:
            if time_pos.shape != (batch_size, length):
                raise ValueError(f"{name} must have shape [B, L] = {(batch_size, length)}, got {tuple(time_pos.shape)}.")
        elif time_pos.ndim == 3:
            if time_pos.shape != (batch_size, length, 1):
                raise ValueError(f"{name} must have shape [B, L, 1] = {(batch_size, length, 1)}, got {tuple(time_pos.shape)}.")
            time_pos = time_pos.squeeze(-1)
        else:
            raise ValueError(f"{name} must be None, [L], [B, L], or [B, L, 1].")

        return time_pos.to(device=device, dtype=dtype)

    def _index_distance(
        self,
        length_q: int,
        length_k: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_pos = torch.arange(length_q, device=device)
        k_pos = torch.arange(length_k, device=device)
        distance = q_pos[:, None] - k_pos[None, :]

        if self.causal:
            valid = distance >= 0
            distance = torch.clamp(distance, min=0)
        else:
            valid = torch.ones_like(distance, dtype=torch.bool)
            distance = torch.abs(distance)

        return distance.to(dtype=dtype).unsqueeze(0), valid.unsqueeze(0)

    def _time_distance(
        self,
        time_q: torch.Tensor,
        time_k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        distance = time_q[:, :, None] - time_k[:, None, :]

        if self.causal:
            Lq = time_q.shape[1]
            Lk = time_k.shape[1]
            q_idx = torch.arange(Lq, device=time_q.device)
            k_idx = torch.arange(Lk, device=time_q.device)
            idx_valid = (q_idx[:, None] - k_idx[None, :]) >= 0
            valid = idx_valid[None, :, :].expand(time_q.shape[0], -1, -1)
            distance = torch.clamp(distance, min=0.0)
        else:
            valid = torch.ones_like(distance, dtype=torch.bool)
            distance = torch.abs(distance)

        return distance, valid

    def _decay_mask(
        self,
        length_q: int,
        length_k: int,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        time_q: Optional[torch.Tensor] = None,
        time_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if time_q is None or time_k is None:
            distance, valid = self._index_distance(length_q, length_k, device, dtype)
        else:
            distance, valid = self._time_distance(time_q, time_k)

        rates = self._get_decay_rates(device, dtype)    # [n_heads]
        decay = torch.exp(-rates[None, :, None, None] * distance[:, None, :, :])
        decay = decay.masked_fill(~valid[:, None, :, :], 0.0)
        return decay

    def _read_chunk(self, q, k, v, times, state):
        """Combine within-chunk retention with decayed sufficient statistics."""
        rates = self._get_decay_rates(q.device, q.dtype)[None, :, None]
        length = q.shape[2]
        if length == 1:
            kv = k.transpose(-1, -2) @ v
            mass = torch.ones_like(q[..., :1, 0])
            if state is not None:
                previous_kv, previous_mass, previous_time = state
                carry = torch.exp(-rates * (times - previous_time)[:, None, :])
                kv = kv + carry.unsqueeze(-1) * previous_kv
                mass = mass + carry * previous_mass
            y = (q @ kv) / (self.head_dim ** 0.5 * mass.unsqueeze(-1))
            return y, (kv, mass, times)
        decay = self._decay_mask(length, length, q.device, q.dtype, q.shape[0], times, times)
        scores = (q @ k.transpose(-1, -2)) * decay
        numerator = scores @ v
        mass = decay.sum(dim=-1)
        tail = decay[:, :, -1, :]
        kv = k.transpose(-1, -2) @ (v * tail.unsqueeze(-1))
        if state is not None:
            previous_kv, previous_mass, previous_time = state
            carry = torch.exp(-rates * (times - previous_time)[:, None, :])
            numerator = numerator + (q @ previous_kv) * carry.unsqueeze(-1)
            mass = mass + carry * previous_mass
            kv = kv + carry[..., -1:, None] * previous_kv
        result = numerator / (self.head_dim ** 0.5 * mass.clamp_min(1).unsqueeze(-1))
        return result, (kv, mass[..., -1:], times[:, -1:])

    def forward_chunk(self, x, state=None, time_pos=None):
        """Evaluate one causal block and return the state to pass to the next block.

        Start each independent window with state=None. Use one time coordinate
        system throughout. State belongs to this layer and this batch of streams.
        """
        if self.training or not self.causal or x.shape[1] == 0:
            raise ValueError("forward_chunk requires a nonempty causal block in eval mode.")
        offset, previous_center, statistics = (0, 0., None) if state is None else state
        length = x.shape[1]
        center = offset + (length - 1) / 2
        times = self._format_time_pos(time_pos, x.shape[0], length, x.device, x.dtype, "time_pos")
        if times is None:
            times = torch.arange(offset, offset + length, device=x.device, dtype=x.dtype)[None, :]
        elif (times.diff() < 0).any() or (statistics is not None and (times[:, :1] < statistics[2]).any()):
            raise ValueError("Recurrent retention requires nondecreasing time positions.")
        q, k = self.xpos(self._shape(self.q_proj(x)), self._shape(self.k_proj(x)), start_pos=offset)
        v = self._shape(self.v_proj(x))
        if statistics is not None:
            kv, mass, last_time = statistics
            # Express previously accumulated keys in the current block's XPos scale.
            factor = self.xpos.scale.pow((center - previous_center) / self.xpos.scale_base)
            kv = kv * factor.repeat_interleave(2).to(kv.dtype)[:, None]
            statistics = kv, mass, last_time
        y, statistics = self._read_chunk(q, k, v, times, statistics)
        y = y.transpose(1, 2).reshape_as(x)
        return self.out_proj(y * F.silu(self.g_proj(x))), (offset + length, center, statistics)

    def forward(
        self,
        x: torch.Tensor,
        time_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x:
            [B, L, D]
        time_pos:
            Optional [B, L], [B, L, 1], or [L]. If provided, exponential decay
            uses physical-time distance. If None, decay uses token-index distance.
        """

        B, L, _ = x.shape
        if not self.training and self.causal and self.inference_mode != "parallel":
            size = 1 if self.inference_mode == "recurrent" else self.chunk_size
            outputs, state = [], None
            times = self._format_time_pos(time_pos, B, L, x.device, x.dtype, "time_pos")
            for start in range(0, L, size):
                block = slice(start, start + size)
                y, state = self.forward_chunk(x[:, block], state, None if times is None else times[:, block])
                outputs.append(y)
            return torch.cat(outputs, dim=1)

        q = self._shape(self.q_proj(x))
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x))

        # XPos remains token-position based. Time-awareness enters only through
        # the exponential decay term below.
        q, k = self.xpos(q, k)

        formatted_time = self._format_time_pos(
            time_pos=time_pos,
            batch_size=B,
            length=L,
            device=x.device,
            dtype=x.dtype,
            name="time_pos",
        )

        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)

        decay = self._decay_mask(
            length_q=L,
            length_k=L,
            device=x.device,
            dtype=x.dtype,
            batch_size=B,
            time_q=formatted_time,
            time_k=formatted_time,
        )

        scores = scores * decay
        denom = decay.sum(dim=-1).clamp_min(1.0).unsqueeze(-1)
        y = torch.matmul(scores, v) / denom

        y = y.transpose(1, 2).contiguous().view(B, L, self.d_model)

        # RetNet-style swish gate
        # gate = torch.sigmoid(self.g_proj(x))
        gate = F.silu(self.g_proj(x))
        y = self.out_proj(self.dropout(y * gate))
        return y


class RetNetEncoderLayer(nn.Module):
    """RetNet encoder layer with optional local convolution and MoE FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        num_experts: int = 4,
        top_k: int = 2,
        use_local_conv: bool = True,
        local_kernel_size: int = 5,
        causal: bool = True,
        router_noise: float = 0.0,
        learnable_decay: bool = False,
        use_moe: bool = True,
        use_shared_expert: bool = False,
    ):
        super().__init__()

        self.norm_ret = nn.LayerNorm(d_model)
        self.retention = MultiScaleRetention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            causal=causal,
            learnable_decay=learnable_decay,
        )
        self.dropout = nn.Dropout(dropout)

        self.local_conv = (
            DepthwiseSeparableConv1d(
                d_model=d_model,
                kernel_size=local_kernel_size,
                dropout=dropout,
                causal=causal,
            )
            if use_local_conv
            else None
        )

        self.use_moe = use_moe
        self.norm_moe = nn.LayerNorm(d_model)
        if self.use_moe:
            self.moe = SparseMoE(
                d_model=d_model,
                d_ff=d_ff,
                num_experts=num_experts,
                top_k=top_k,
                dropout=dropout,
                activation=activation,
                router_noise=router_noise,
                use_shared_expert=use_shared_expert,
            )
        else:
            self.ffn = DenseFFN(d_model, d_ff, dropout, activation)

    def forward(
        self,
        x: torch.Tensor,
        time_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = x + self.dropout(self.retention(self.norm_ret(x), time_pos=time_pos))

        if self.local_conv is not None:
            x = self.local_conv(x)

        h = self.norm_moe(x)
        if self.use_moe:
            moe_out, aux = self.moe(h)
        else:
            moe_out = self.ffn(h)
            aux = _empty_moe_aux(x)

        x = x + self.dropout(moe_out)
        return x, aux


class RetNetEncoder(nn.Module):
    """Stacked RetNet encoder."""

    def __init__(
        self,
        layers: List[RetNetEncoderLayer],
        norm_layer: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(
        self,
        x: torch.Tensor,
        time_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        aux_losses = []
        router_probs = []
        routes = []

        for layer in self.layers:
            x, aux = layer(x, time_pos=time_pos)

            # aux_losses.append(aux["load_balance_loss"])
            # router_probs.append(aux["router_probs"])

            if "load_balance_loss" in aux and torch.is_tensor(aux["load_balance_loss"]):
                aux_losses.append(aux["load_balance_loss"])
            rp = aux.get("router_probs", None)
            if torch.is_tensor(rp):
                router_probs.append(rp)
                if not self.training and getattr(layer.moe, "sparse_dispatch", False):
                    routes.append(aux["selected_expert_indices"])

        if self.norm is not None:
            x = self.norm(x)

        aux_out = {
            "moe_aux_loss": torch.stack(aux_losses).mean() if aux_losses else x.new_tensor(0.0),
            "router_probs": router_probs,
            "routes": routes,
        }
        return x, aux_out


class RetNetDecoderLayer(nn.Module):
    """
    Decoder layer.

    Uses RetNet causal self-retention plus standard cross-attention over encoder
    states. Cross-attention itself is not time-aware in this implementation.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        num_experts: int = 4,
        top_k: int = 2,
        use_local_conv: bool = True,
        local_kernel_size: int = 5,
        router_noise: float = 0.0,
        learnable_decay: bool = False,
        use_moe: bool = True,
        use_shared_expert: bool = False,
    ):
        super().__init__()

        self.norm_self = nn.LayerNorm(d_model)
        self.self_retention = MultiScaleRetention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            causal=True,
            learnable_decay=learnable_decay,
        )
        self.dropout = nn.Dropout(dropout)

        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.local_conv = (
            DepthwiseSeparableConv1d(
                d_model=d_model,
                kernel_size=local_kernel_size,
                dropout=dropout,
                causal=True,
            )
            if use_local_conv
            else None
        )

        self.use_moe = use_moe
        self.norm_moe = nn.LayerNorm(d_model)
        if self.use_moe:
            self.moe = SparseMoE(
                d_model=d_model,
                d_ff=d_ff,
                num_experts=num_experts,
                top_k=top_k,
                dropout=dropout,
                activation=activation,
                router_noise=router_noise,
                use_shared_expert=use_shared_expert,
            )
        else:
            self.ffn = DenseFFN(d_model, d_ff, dropout, activation)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        self_time_pos: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = x + self.dropout(self.self_retention(self.norm_self(x), time_pos=self_time_pos))

        q = self.norm_cross(x)
        cross_out, cross_weights = self.cross_attn(
            query=q,
            key=enc_out,
            value=enc_out,
            need_weights=need_weights,
        )
        x = x + self.dropout(cross_out)

        if self.local_conv is not None:
            x = self.local_conv(x)

        h = self.norm_moe(x)
        if self.use_moe:
            moe_out, aux = self.moe(h)
        else:
            moe_out = self.ffn(h)
            aux = _empty_moe_aux(x)
            
        x = x + self.dropout(moe_out)

        if need_weights:
            aux["cross_attn_weights"] = cross_weights
        return x, aux


class RetNetDecoder(nn.Module):
    """Stacked RetNet decoder."""

    def __init__(
        self,
        layers: List[RetNetDecoderLayer],
        norm_layer: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        self_time_pos: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        aux_losses = []
        router_probs = []
        cross_weights = []

        for layer in self.layers:
            x, aux = layer(
                x,
                enc_out,
                self_time_pos=self_time_pos,
                need_weights=need_weights,
            )
            # aux_losses.append(aux["load_balance_loss"])
            # router_probs.append(aux["router_probs"])

            if "load_balance_loss" in aux and torch.is_tensor(aux["load_balance_loss"]):
                aux_losses.append(aux["load_balance_loss"])
            rp = aux.get("router_probs", None)
            if torch.is_tensor(rp):
                router_probs.append(rp)

            if need_weights and "cross_attn_weights" in aux:
                cross_weights.append(aux["cross_attn_weights"])

        if self.norm is not None:
            x = self.norm(x)

        aux_out = {
            "moe_aux_loss": torch.stack(aux_losses).mean() if aux_losses else x.new_tensor(0.0),
            "router_probs": router_probs,
        }
        if need_weights:
            aux_out["cross_attn_weights"] = cross_weights

        return x, aux_out


if __name__ == "__main__":
    B, L, D = 2, 64, 128
    H = 4

    x = torch.randn(B, L, D)
    delta_t = torch.rand(B, L, 1) * 0.5 + 0.5
    time_pos = torch.cumsum(delta_t, dim=1)

    block = MultiScaleRetention(d_model=D, n_heads=H, learnable_decay=True)
    y_index = block(x)
    y_time = block(x, time_pos=time_pos)

    print("index-based output:", y_index.shape)
    print("time-aware output:", y_time.shape)
