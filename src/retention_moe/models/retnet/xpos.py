"""
XPos rotary relative position embedding.

This module provides a compact XPos-style rotary embedding for RetNet-style
multi-scale retention. It applies a relative rotary phase to q/k and uses
opposite exponential scale factors on q and k, which improves length
extrapolation compared with absolute positional embeddings.

Tensor convention used here:
    q, k: [B, H, L, D_head]
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate the last dimension by half for RoPE/XPos.
    return [-x_1, x0, -x_3, x_2, ...]
    d//2 pairs of (x_0, x_1), (x_2, x_3), ... rotated to (-x_1, x_0), (-x_3, x_2), ...
    the output then conduct with rotation matrix [cosθ, sinθ; -sinθ, cosθ]
    """
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    x_rot = torch.stack((-x_odd, x_even), dim=-1)
    return x_rot.flatten(-2)

class XPosRotaryEmbedding(nn.Module):
    """
    XPos-style rotary embedding.

    Parameters
    ----------
    head_dim:
        Per-head dimension. Must be even.
    base:
        Frequency base for rotary embeddings.
    scale_base:
        Base for the XPos exponential scale. Larger values make the scale
        change more slowly with position.
    """
    def __init__(self, head_dim: int, base: float = 10000.0, scale_base: float = 512.0):
        super().__init__()
        """
        scale_base = seq_len // 2 is a common choice
        """
        if head_dim % 2 != 0:
            raise ValueError("XPosRotaryEmbedding requires an even head_dim.")
        
        self.head_dim = head_dim
        self.base = base
        self.scale_base = scale_base

        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # 让最低频维度缩放约 0.286，使这些维度的注意力分布更“局部”，减少长距离的噪声
        # 高频维度保持接近 1 的缩放，保留细节匹配能力
        # 有些维度衰减快，用来捕捉局部相关性；有些维度衰减慢，用来保留长距离依赖
        # REF: <<A Length-Extrapolatable Transformer>>
        scale = (torch.arange(0, head_dim, 2).float() + 0.4 * head_dim) / (1.4 * head_dim)
        self.register_buffer("scale", scale, persistent=False)

    def _build_cache(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        positions = torch.arange(start_pos, start_pos + seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", positions, self.inv_freq.to(device))    # [L, D/2]
        # emb = torch.cat([freqs, freqs], dim=-1) # [L, D]
        emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)

        cos = emb.cos().to(dtype=dtype)[None, None, :, :]
        sin = emb.sin().to(dtype=dtype)[None, None, :, :]
        
        # Center positions to avoid very large/small scale values for long contexts.
        centered_pos = positions - positions.mean()
        scale = self.scale.to(device)   # [D/2]
        scale = scale ** (centered_pos[:, None] / self.scale_base)
        scale = torch.repeat_interleave(scale, repeats=2, dim=-1)  # [L, D]
        # scale = torch.cat([scale, scale], dim=-1).to(dtype=dtype)[None, None, :, :]
        scale = scale.to(dtype=dtype)[None, None, :, :]

        return cos, sin, scale
        
    def forward(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply XPos to q/k.

        Parameters
        ----------
        q, k:
            [B, H, L, D_head]

        Returns
        -------
        q_pos, k_pos:
            Position-enhanced q/k tensors with the same shape.
        """
        # examine shapes
        if q.shape != k.shape:
            raise ValueError(f"q and k must have the same shape, got {q.shape} and {k.shape}.")
        if q.shape[-1] != self.head_dim:
            raise ValueError(f"Expected head_dim={self.head_dim}, got {q.shape[-1]}.")
        
        B, H, seq_len, D_head = q.shape
        cos, sin, scale = self._build_cache(seq_len, q.device, q.dtype, start_pos=start_pos)

        q_rot = (q * cos + _rotate_half(q) * sin) * scale
        k_rot = (k * cos + _rotate_half(k) * sin) / scale

        return q_rot, k_rot
