from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from retention_moe.models.retnet.xpos import XPosRotaryEmbedding


def compute_xpos_correlation_vs_distance(
    head_dim: int = 128,
    max_distance: int = 2000,
    base: float = 10000.0,
    scale_base: float = 512.0,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    计算 RoPE/XPos 相对位置相关性随 causal distance 的变化。

    这里的 distance 定义为：
        distance = query_position - key_position >= 0
    因而对应自回归/RetNet 中 query 关注历史 key 的情形。

    对每个二维旋转子空间，RoPE 的相对相关项为：
        cos(distance * inv_freq_i)

    XPos 在 RoPE 的基础上引入 Q/K 反向指数缩放：
        q_i *= scale_i ** (pos_q / scale_base)
        k_i /= scale_i ** (pos_k / scale_base)
    因此对于 causal distance，其相对相关项近似为：
        scale_i ** (distance / scale_base) * cos(distance * inv_freq_i)

    返回
    ----
    distances:
        [max_distance + 1]
    rope_corr:
        RoPE 平均相对相关性。
    xpos_corr:
        XPos 平均相对相关性。
    xpos_envelope:
        XPos 指数缩放包络，用于观察长距离衰减趋势。
    """
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even.")
    if max_distance < 1:
        raise ValueError("max_distance must be positive.")

    device = torch.device("cpu")
    xpos = XPosRotaryEmbedding(head_dim=head_dim, base=base, scale_base=scale_base).to(device)

    distances = torch.arange(max_distance + 1, device=device, dtype=torch.float32)  # [L]
    inv_freq = xpos.inv_freq.to(device)  # [D/2]
    scale_coeff = xpos.scale.to(device)  # [D/2]

    phase = distances[:, None] * inv_freq[None, :]  # [L, D/2]
    rope_corr = torch.cos(phase).mean(dim=-1)  # [L]

    # causal distance 下，XPos 的 Q/K scale ratio 为 scale_coeff ** (distance / scale_base)
    xpos_decay = scale_coeff[None, :] ** (distances[:, None] / scale_base)  # [L, D/2]
    xpos_corr = (xpos_decay * torch.cos(phase)).mean(dim=-1)  # [L]
    xpos_envelope = xpos_decay.mean(dim=-1)  # [L]

    if normalize:
        eps = 1e-12
        rope_corr = rope_corr / rope_corr[0].clamp_min(eps)
        xpos_corr = xpos_corr / xpos_corr[0].clamp_min(eps)
        xpos_envelope = xpos_envelope / xpos_envelope[0].clamp_min(eps)

    return (
        distances.cpu().numpy(),
        rope_corr.cpu().numpy(),
        xpos_corr.cpu().numpy(),
        xpos_envelope.cpu().numpy(),
    )


def plot_xpos_correlation_vs_distance(
    head_dim: int = 128,
    max_distance: int = 2000,
    base: float = 10000.0,
    scale_base: float = 512.0,
    normalize: bool = True,
    show_envelope: bool = True,
    save_path: Optional[str] = None,
):
    """
    绘制 XPos 相关性随 causal distance 的变化，并与普通 RoPE 对比。

    该图用于说明：
    - RoPE 主要提供相对相位差，相关性随 distance 呈振荡变化；
    - XPos 在相对相位差上叠加指数缩放，使远距离 key 的相对相关性整体衰减，
      从而更适合 RetNet/长序列外推中的局部退化趋势建模。
    """
    distances, rope_corr, xpos_corr, xpos_envelope = compute_xpos_correlation_vs_distance(
        head_dim=head_dim,
        max_distance=max_distance,
        base=base,
        scale_base=scale_base,
        normalize=normalize,
    )

    fig, ax = plt.subplots(figsize=(7.06, 3.0), constrained_layout=True)
    if show_envelope:
        ax.fill_between(distances, -xpos_envelope, xpos_envelope,
                        color="0.91", label="XPos envelope")
    ax.plot(distances, rope_corr, lw=0.9, color="#0072B2", label="RoPE")
    ax.plot(distances, xpos_corr, lw=0.9, color="#B84A00", label="XPos")
    ax.axhline(0, lw=0.5, color="0.5")
    ax.set(xlabel="Query–key distance (tokens)", ylabel="Relative correlation",
           title=f"Position kernel  |  head dimension {head_dim}")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.11), ncol=3)
    if save_path is None:
        plt.show()
    else:
        fig.savefig(save_path, dpi=600)
    plt.close(fig)

    return distances, rope_corr, xpos_corr, xpos_envelope


if __name__ == "__main__":
    """
    x = torch.randn(1, 100, 128)
    x_rot = _rotate_half(x)
    print(f"x_rot: {x_rot.shape}")
    """

    q = torch.randn(10, 4, 2000, 128)
    k = torch.randn(10, 4, 2000, 128)
    xpos_embed = XPosRotaryEmbedding(head_dim=128, base=10000, scale_base=256)
    q_rot, k_rot = xpos_embed(q, k, start_pos=0)
    print(f"q_rot: {q_rot.shape}, k_rot: {k_rot.shape}")

    plot_xpos_correlation_vs_distance(
        head_dim=128,
        max_distance=2000,
        base=10000,
        scale_base=512,
        normalize=True,
        show_envelope=True,
    )
