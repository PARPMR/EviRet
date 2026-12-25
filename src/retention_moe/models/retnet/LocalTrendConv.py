"""
Local trend convolution for degradation sequences.

A lightweight depthwise separable convolution can be used after retention to
capture local slope, curvature, and short-term precursor fluctuations without
adding a separate TCN branch.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(module: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


class DepthwiseSeparableConv1d(nn.Module):
    """
    Depthwise separable 1-D convolution for [B, L, D] tensors.

    Parameters
    ----------
    d_model:
        Channel dimension.
    kernel_size:
        Temporal kernel size.
    dropout:
        Dropout applied after pointwise projection.
    causal:
        If True, only uses current and previous tokens. Use True for decoder
        self modules and optional causal encoder settings.
    """
    def __init__(
        self,
        d_model: int,
        kernel_size: int = 5,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.causal = causal

        self.norm = nn.LayerNorm(d_model)
        self.sequential = nn.Sequential(
            nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=kernel_size,
                groups=d_model,
                bias=True,
            ),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=1,
                bias=True,
            ),
        )
        self.dropout = nn.Dropout(dropout)
        
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x:
            [B, L, D]

        Returns
        -------
        Tensor with shape [B, L, D].
        """
        residual = x
        y = self.norm(x).transpose(1, 2)  # [B, D, L]

        if self.causal:
            y = F.pad(y, (self.kernel_size - 1, 0))
        else:
            left = (self.kernel_size - 1) // 2
            right = self.kernel_size - 1 - left
            y = F.pad(y, (left, right))

        y = self.sequential(y).transpose(1, 2)  # [B, L, D]
        y = self.dropout(y)

        return y + residual
    

if __name__ == '__main__':
    # test
    B, L, D = 10, 2000, 512
    x = torch.randn(B, L, D)
    conv = DepthwiseSeparableConv1d(d_model=D, kernel_size=5, causal=True)
    out = conv(x)
    print(out.shape)

    # count params
    total, trainable = count_params(conv)
    print(f"total params: {total}")
    print(f"trainable params: {trainable}")
