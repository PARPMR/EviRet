from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from retention_moe.configuration import fhmr_residual_floor
from retention_moe.models.retnet.corrected_lifetime import GroupedWeibull

# from legacy.layers.Embed import DataEmbedding    # ori
# from legacy.layers.Embed_modified import DataEmbedding   # modified 1
from retention_moe.models.retnet.embedding import (
    DataEmbedding,  # modified 2, need auxiliary configs  
)
from retention_moe.models.retnet.hi_baseline import HIBaseline
from retention_moe.models.retnet.MoE import SparseMoE
from retention_moe.models.retnet.RetNet_encdec2 import (
    MultiScaleRetention,
    RetNetDecoder,
    RetNetDecoderLayer,
    RetNetEncoder,
    RetNetEncoderLayer,
)
from retention_moe.models.retnet.task_grouped import GatedLifetime, TaskGrouped
from retention_moe.models.shared.gamma_process import GammaProcess, batch_gamma
from retention_moe.models.shared.lifetime_heads import LifetimeOutputHeads, TRAJECTORY_LOGVAR_LIMITS
from retention_moe.models.shared.power_time import PowerTime
from retention_moe.models.shared.rul_cdf import distribution_scores, mixture_weights, summarize_cdf
from retention_moe.models.shared.weibull import WeibullLifetime


def _cfg(configs: Any, name: str, default: Any) -> Any:
    """Safe config getter."""
    return getattr(configs, name, default)


class Model(nn.Module):
    """
    RetNet-MoE model for power-device lifetime prediction.

    Returned dictionary fields include:
        forecast_mu, forecast_logvar
        rul_mu, rul_logvar, rul_quantiles
        hazard, survival, failure_pmf, failure_cdf
        moe_aux_loss
        encoder_aux, decoder_aux

    If configs.return_dict is False, forward returns forecast_mu for compatibility.
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        minimum_fhmr_ratio = fhmr_residual_floor(configs)
        self.configs = configs
        self.task_name = _cfg(configs, "task_name", "long_term_forecast")
        self.label_len = _cfg(configs, "label_len", 0)
        self.pred_len = _cfg(configs, "pred_len", 1)
        self.return_dict = _cfg(configs, "return_dict", True)

        d_model = _cfg(configs, "d_model", 256)
        d_ff = _cfg(configs, "d_ff", 1024)
        n_heads = _cfg(configs, "n_heads", 4)
        dropout = _cfg(configs, "dropout", 0.1)
        activation = _cfg(configs, "activation", "gelu")

        num_experts = _cfg(configs, "moe_num_experts", 4)
        top_k = _cfg(configs, "moe_top_k", 2)
        use_shared_expert = _cfg(configs, "moe_shared_expert", False)
        router_noise = _cfg(configs, "router_noise", 0.0)

        # MoE placement control
        global_use_moe = _cfg(configs, "use_moe", True)
        use_encoder_moe = _cfg(configs, "use_encoder_moe", global_use_moe)
        use_decoder_moe = _cfg(configs, "use_decoder_moe", False)
        if not global_use_moe:
            use_encoder_moe = False
            use_decoder_moe = False
        grouped = _cfg(configs, "architecture", "joint") == "task_grouped"
        local_override = _cfg(configs, "use_local_encoder_moe", None)
        global_override = _cfg(configs, "use_global_encoder_moe", None)
        if (local_override is not None or global_override is not None) and not grouped:
            raise ValueError("Branch-specific MoE requires task_grouped RetNet.")
        if not global_use_moe and (local_override or global_override):
            raise ValueError("Branch-specific encoder MoE requires use_moe.")
        self.use_local_encoder_moe = use_encoder_moe if local_override is None else local_override
        self.use_global_encoder_moe = use_encoder_moe if global_override is None else global_override
        self.use_encoder_moe = self.use_local_encoder_moe or self.use_global_encoder_moe
        self.use_decoder_moe = use_decoder_moe
        self.share_task_encoder = _cfg(configs, "share_task_encoder", False)
        if self.share_task_encoder and (
            not grouped or self.use_encoder_moe
            or _cfg(configs, "independent_task_optimization", False)
        ):
            raise ValueError("Shared task encoders require a dense FFN and a single optimizer.")

        # Local convolution control
        use_local_conv = _cfg(configs, "use_local_conv", True)
        local_kernel_size = _cfg(configs, "local_kernel_size", 5)
        encoder_causal = _cfg(configs, "encoder_causal", True)

        self.router_aux_loss_weight = _cfg(configs, "router_aux_loss_weight", 0.01)

        # Embedding
        self.grouped = TaskGrouped(configs) if grouped else None
        if self.grouped is None:
            self.enc_embedding = DataEmbedding(
                configs,
                c_in=_cfg(configs, "enc_in", 1),
                d_model=d_model,
                freq=_cfg(configs, "freq", 'h'),
                dropout=dropout
            )
            self.dec_embedding = DataEmbedding(
                configs,
                c_in=_cfg(configs, "dec_in", 1),
                d_model=d_model,
                freq=_cfg(configs, "freq", 'h'),
                dropout=dropout
            )

        # Encoder-Decoder
        def make_encoder(use_moe):
            return RetNetEncoder(
                layers=[
                    RetNetEncoderLayer(
                        d_model=d_model,
                        n_heads=n_heads,
                        d_ff=d_ff,
                        dropout=dropout,
                        activation=activation,
                        num_experts=num_experts,
                        top_k=top_k,
                        use_local_conv=use_local_conv,
                        local_kernel_size=local_kernel_size,
                        causal=encoder_causal,
                        router_noise=router_noise,
                        use_shared_expert=use_shared_expert,
                        use_moe=use_moe,
                    )
                    for _ in range(_cfg(configs, "e_layers", 2))
                ],
                norm_layer=nn.LayerNorm(d_model),
            )

        def make_decoder():
            return RetNetDecoder(
                layers=[
                    RetNetDecoderLayer(
                        d_model=d_model,
                        n_heads=n_heads,
                        d_ff=d_ff,
                        dropout=dropout,
                        activation=activation,
                        num_experts=num_experts,
                        top_k=top_k,
                        use_local_conv=use_local_conv,
                        local_kernel_size=local_kernel_size,
                        router_noise=router_noise,
                        use_shared_expert=use_shared_expert,
                        use_moe=use_decoder_moe,
                    )
                    for _ in range(_cfg(configs, "d_layers", 1))
                ],
                norm_layer=nn.LayerNorm(d_model),
            )

        self.encoder = make_encoder(self.use_local_encoder_moe and local_override is None)
        self.decoder = make_decoder()
        if self.grouped is not None:
            if not self.share_task_encoder:
                self.global_encoder = make_encoder(self.use_global_encoder_moe and global_override is None)
            if configs.lifetime_source == "decoder":
                self.global_decoder = make_decoder()

        mode = _cfg(configs, "inference_mode", "parallel")
        size = _cfg(configs, "chunk_size", 64)
        if mode not in {"parallel", "recurrent", "chunkwise"} or size < 1:
            raise ValueError("Invalid retention inference mode or chunk size.")
        for block in self.modules():
            if isinstance(block, MultiScaleRetention):
                block.inference_mode = mode
                block.chunk_size = size

        quantiles = _cfg(configs, "rul_quantiles", (0.1, 0.5, 0.9))
        if isinstance(quantiles, str):
            quantiles = tuple(float(q.strip()) for q in quantiles.split(","))
        mode = _cfg(configs, "rul_method", "legacy")
        self.hi_baseline = HIBaseline(configs) if mode == "hi_weibull" else None
        continuous = None
        revised_head = any(_cfg(configs, flag, False) for flag in (
            "lifetime_absolute_time", "lifetime_softplus", "lifetime_decoupled", "dynamic_lifetime",
            "lifetime_eol_residual_h", "lifetime_separate_heads", "lifetime_time_only",
            "lifetime_train_eol_ref"))
        if (revised_head or _cfg(configs, "lifetime_inputs", "") == "degradation16") and self.grouped is None:
            raise ValueError("The lifetime revision requires the task_grouped RetNet.")
        if revised_head:
            continuous = GroupedWeibull(configs, quantiles)
        elif mode in {"weibull", "hi_weibull"}:
            continuous = WeibullLifetime(d_model, configs.head_hidden_dim, configs.weibull_components,
                                         configs.hazard_bin_width_h, configs.hazard_bins, quantiles)
        self.output_heads = LifetimeOutputHeads(
            continuous_head=continuous,
            d_model=d_model,
            c_out=1 if self.grouped is not None else _cfg(configs, "c_out", _cfg(configs, "dec_in", 1)),
            pred_len=self.pred_len,
            hazard_bins=_cfg(configs, "hazard_bins", 64),
            quantiles=quantiles,
            hidden_dim=_cfg(configs, "head_hidden_dim", 128),
        )
        if _cfg(configs, "fhmr_residual", False) and not _cfg(configs, "fhmr_enabled", False):
            raise ValueError("Residual FHMR requires fhmr_enabled.")
        if _cfg(configs, "fhmr_enabled", False):
            if (self.grouped is None or configs.lifetime_source != "encoder"
                    or not configs.lifetime_absolute_time or configs.task_fusion or configs.health_injection):
                raise ValueError("FHMR requires independent task-grouped encoder pooling with absolute time.")
            if not encoder_causal or use_local_conv or self.use_global_encoder_moe:
                raise ValueError("FHMR padding requires causal Global retention without batch-normalized convolution or Global MoE.")
            # Initialize additions after all baseline modules so paired runs share their starting weights.
            self.grouped.enable_full_history(minimum_fhmr_ratio)
        if _cfg(configs, "cross_attention", False):
            if (self.grouped is None or not _cfg(configs, "fhmr_residual", False)
                    or configs.local_mode != "independent" or configs.cross_task_expert
                    or _cfg(configs, "lifetime_time_only", False)):
                raise ValueError("Cross-attention requires the independent Local and residual FHMR Global encoders.")
            self.grouped.enable_cross_attention(n_heads)

        # Initialize shared dense components in baseline order before replacing the selected FFNs.
        if self.grouped is not None:
            for enabled, encoder in (
                (local_override, self.encoder),
                (global_override and not self.share_task_encoder, self.lifetime_encoder()),
            ):
                if enabled:
                    for layer in encoder.layers:
                        layer.moe = SparseMoE(
                            d_model, d_ff, num_experts, top_k, dropout, activation,
                            router_noise, use_shared_expert, sparse_dispatch=True,
                        )
                        del layer.ffn
                        layer.use_moe = True

    def lifetime_encoder(self):
        return self.encoder if self.share_task_encoder else self.global_encoder

    def decode_outputs(self, hidden, features, marks):
        if self.output_heads.continuous_head is None:
            return self.output_heads(hidden)
        diagnostics = self.hi_baseline(features, marks) if self.hi_baseline is not None else {}
        # Direct model uses a fixed unit of 100 h for its log-scale intercept.
        reference = diagnostics.get("rul_base_h", 100.0)
        return {**diagnostics, **self.output_heads(hidden, reference)}

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, lifetime_context=None, lifetime_state=None):
        """
        Parameters
        ----------
        x_enc:
            [B, seq_len, enc_in]
        x_mark_enc:
            Optional time features used by DataEmbedding.
        x_dec:
            [B, label_len + pred_len, dec_in]. If None, a zero decoder input is
            created from the last encoder token.
        x_mark_dec:
            Optional decoder time features.

        Returns
        -------
        Dictionary by default. Set configs.return_dict=False to return forecast_mu.
        """
        if self.grouped is not None:
            outputs = self.grouped(self, x_enc, x_mark_enc, lifetime_context, lifetime_state)
            return outputs if self.return_dict else outputs["forecast_mu"]
        if x_dec is None:
            B = x_enc.shape[0]
            dec_in = _cfg(self.configs, "dec_in", x_enc.shape[-1])
            x_dec = torch.zeros(
                B,
                self.label_len + self.pred_len,
                dec_in,
                device=x_enc.device,
                dtype=x_enc.dtype,
            )
            copy_dim = min(dec_in, x_enc.shape[-1])
            if self.label_len > 0:
                x_dec[:, : self.label_len, :copy_dim] = x_enc[:, -self.label_len :, :copy_dim]

        # Encoder
        enc_hidden = self.enc_embedding(x_enc, x_mark_enc)
        enc_hidden, enc_aux = self.encoder(enc_hidden)
        # Decoder
        dec_hidden = self.dec_embedding(x_dec, x_mark_dec)
        dec_hidden, dec_aux = self.decoder(dec_hidden, enc_hidden)
        # Output
        outputs = self.decode_outputs(dec_hidden, x_enc, x_mark_enc)

        zero = enc_hidden.new_tensor(0.0)
        enc_moe_aux = enc_aux.get("moe_aux_loss", zero)
        dec_moe_aux = dec_aux.get("moe_aux_loss", zero)
        moe_aux_loss = enc_moe_aux + dec_moe_aux

        outputs.update(
            {
                "decoder_hidden": dec_hidden,
                "encoder_hidden": enc_hidden,
                "moe_aux_loss": moe_aux_loss,
                "moe_aux_loss_weighted": self.router_aux_loss_weight * moe_aux_loss,
                "encoder_aux": enc_aux,
                "decoder_aux": dec_aux,
            }
        )

        if self.return_dict:
            return outputs
        return outputs["forecast_mu"]

    

class FrozenTrajectory(nn.Module):
    """Only the independent N3-A3 local modules, including its time adapter."""

    def __init__(self, archived, fusion, dataset):
        super().__init__()
        group = archived.grouped
        cfg = archived.configs
        if (group.mixed or not group.filtered or cfg.channel_fusion or cfg.cross_task_expert
                or cfg.variance_context or cfg.health_injection or cfg.task_fusion or cfg.cross_attention
                or cfg.trajectory_baseline != "none" or group.targets != (0, 1, 2, 3)):
            raise ValueError("N4-A1 requires the original independent four-channel N3-A3 trajectory.")
        self.columns, self.mask_indices = group.local_columns, dataset.mask_indices
        self.embedding, self.channel_id, self.queries = group.local_embedding, group.channel_id, group.queries
        self.encoder, self.decoder = archived.encoder, archived.decoder
        self.mu, self.logvar = archived.output_heads.traj_mu, archived.output_heads.traj_logvar
        self.fusion = fusion
        self.label_len = cfg.label_len
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, batch):
        x = batch["x_enc"]
        values = x[:, :, self.columns].transpose(1, 2)
        tokens = (self.embedding(values) + self.channel_id[None, :, None]).flatten(0, 1)
        local, _ = self.encoder(tokens)
        prefix = tokens[:, tokens.shape[1] - self.label_len:]
        queries = self.queries.expand(len(tokens), -1, -1)
        hidden, _ = self.decoder(torch.cat((prefix, queries), dim=1), local)
        length = len(self.queries)
        future = hidden[:, -length:].reshape(len(x), 4, length, -1).transpose(1, 2)
        mu = self.fusion(self.mu(future).squeeze(-1), batch["original_history"], x[..., self.mask_indices] > 0.5)
        logvar = self.logvar(future).squeeze(-1).clamp(*TRAJECTORY_LOGVAR_LIMITS)
        return {"forecast_mu": mu, "forecast_logvar": logvar}


class N4A1(nn.Module):
    """Train the lifetime branch alone. Optionally predict both tasks in one pass."""

    variant = "A1"

    def __init__(self, trajectory, cfg, grid, edge_indices):
        super().__init__()
        self.trajectory = trajectory
        self.lifetime = GatedLifetime(cfg, len(cfg.candidates))
        self.register_buffer("grid", torch.as_tensor(grid))
        self.register_buffer("edge_indices", torch.as_tensor(edge_indices))
        self.levels = cfg.rul_quantiles_tuple

    def train(self, mode=True):
        super().train(mode)
        self.trajectory.eval()
        return self

    def corrections(self, batch, statistical_only):
        outputs = self.trajectory(batch) if "x_enc" in batch else {}
        if statistical_only:
            zero = batch["base"].new_zeros(len(batch["base"]))
            outputs.update(a=zero, c=zero, gate_penalty=zero)
        else:
            outputs.update(self.lifetime(batch["history"], batch["marks"]))
        return outputs

    def forward(self, batch, *, statistical_only=False, summarize=True):
        outputs = self.corrections(batch, statistical_only)
        weights = mixture_weights(outputs["a"], outputs["c"])
        outputs["weights"] = weights
        if summarize and "base" in batch:
            outputs.update(summarize_cdf(self.grid, batch["base"], weights, self.edge_indices, self.levels))
        return outputs

    @staticmethod
    def scores(outputs, batch):
        return distribution_scores(outputs["weights"], batch)


class N4A2B(N4A1):
    """Use the same frozen trajectory and two gated encodings with a power time transform."""

    def __init__(self, trajectory, cfg, grid, edge_indices):
        super().__init__(trajectory, cfg, grid, edge_indices)
        self.mean_only = cfg.mean_only
        self.variant = "A2B-mu" if self.mean_only else "A2B"
        if self.mean_only:
            self.lifetime.readouts[1].requires_grad_(False)

    def forward(self, batch, *, statistical_only=False, summarize=True):
        outputs = self.corrections(batch, statistical_only)
        if self.mean_only:
            outputs["c"] = torch.zeros_like(outputs["a"])
        dist = PowerTime(self.grid, batch["base"], outputs["a"], outputs["c"])
        outputs["distribution"] = dist
        if summarize:
            outputs.update(dist.summarize(self.edge_indices, self.levels))
        return outputs

    @staticmethod
    def scores(outputs, batch):
        return outputs["distribution"].scores(batch["rul"], batch["known"], batch_gamma(batch["gamma"]))


class N4A2C(N4A1):
    """Correct the future conditional Gamma rate and scale at the prediction anchor."""

    def __init__(self, trajectory, cfg, grid, edge_indices):
        super().__init__(trajectory, cfg, grid, edge_indices)
        self.rate_only = cfg.rate_only
        self.variant = "A2C-rate" if self.rate_only else "A2C"
        if self.rate_only:
            self.lifetime.readouts[1].requires_grad_(False)

    def forward(self, batch, *, statistical_only=False, summarize=True):
        outputs = self.corrections(batch, statistical_only)
        if self.rate_only:
            outputs["c"] = torch.zeros_like(outputs["a"])
        dist = GammaProcess(self.grid, batch_gamma(batch["gamma"]), outputs["a"], outputs["c"],
                            base=batch["base"] if statistical_only else None)
        outputs["distribution"] = dist
        if summarize:
            outputs.update(dist.summarize(self.edge_indices, self.levels))
        return outputs

    @staticmethod
    def scores(outputs, batch):
        return outputs["distribution"].scores(batch["rul"], batch["known"])


class N4A3(N4A2C):
    """A2C with one training-only readout from the shared fused representations."""

    variants = {"full": "A3", "cfp": "A3-CFP", "no-proj": "A3-NoProj"}

    def __init__(self, trajectory, cfg, grid, edge_indices):
        super().__init__(trajectory, cfg, grid, edge_indices)
        self.variant = self.variants[cfg.aux_variant]
        # Preserve A2C's random stream for dropout and data loading.
        with torch.random.fork_rng(devices=[]):
            self.lifetime.hi_head = nn.Sequential(nn.Linear(2 * cfg.d_model, 1), nn.Sigmoid())


if __name__ == '__main__':
    # model = Model(configs=None)

    """
    quantiles = (0.1, 0.5, 0.9)
    print(f"Quantiles: {quantiles}")
    if isinstance(quantiles, str):
        quantiles = tuple(float(q.strip()) for q in quantiles.split(","))
        print(f"Quantiles: {quantiles}")
    """

    class Configs:
        task_name = "long_term_forecast"
        enc_in = 21
        dec_in = 21
        c_out = 4
        d_model = 256
        d_ff = 512
        n_heads = 4
        e_layers = 2
        d_layers = 1
        seq_len = 256
        label_len = 64
        pred_len = 128
        freq = "h"
        dropout = 0.1
        activation = "gelu"
        moe_num_experts = 4
        moe_top_k = 2
        hazard_bins = 50
        return_dict = True
        lstm_layers = 2
        model = "RetNet"

        mark_in = 2
        temporal_embedding_type = 'hybrid'  # 'calendar', 'hybrid', 'continuous'
        temporal_mark_order = ['month', 'day', 'weekday', 'hour']
        use_temporal_embedding = True
        use_position_embedding = False
        embed_type = 'fixed'

    configs = Configs()
    model = Model(configs)
    x_enc = torch.randn(2, configs.seq_len, configs.enc_in)
    x_dec = torch.randn(2, configs.label_len + configs.pred_len, configs.dec_in)
    print(f"Input shapes: x_enc={x_enc.shape}, x_dec={x_dec.shape}")

    out = model(x_enc, None, x_dec, None)
    # print(f"Output: {out}")
    print("forecast_mu:", out["forecast_mu"].shape)
    print("rul_quantiles:", out["rul_quantiles"].shape)
    print("hazard:", out["hazard"].shape)
