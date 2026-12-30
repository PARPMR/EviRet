"""Task-specific inputs and readouts for the existing RetNet encoder and decoder."""
from math import isfinite

import torch
import torch.nn.functional as F
from torch import nn

from retention_moe.cfp_hi.schema import (
    CHANNELS,
    DISTANCE,
    FILTER_FEATURE_NAMES,
    RESIDUAL,
    RETNET_FEATURE_NAMES,
    TREND,
    cpakf_feature_names,
    feature_names_for_width,
)
from retention_moe.models.retnet.corrected_lifetime import GroupedWeibull
from retention_moe.models.retnet.embedding import ContinuousTemporalEmbedding
from retention_moe.models.retnet.MoE import FeedForwardExpert
from retention_moe.models.retnet.RetNet_encdec2 import RetNetEncoder, RetNetEncoderLayer
from retention_moe.models.shared.lifetime_heads import TRAJECTORY_LOGVAR_LIMITS
from retention_moe.statistics.bfre import FEATURES

RAW = [f"{c}_norm" for c in CHANNELS]
EVIDENCE = [f"e_{c}" for c in CHANNELS]
HEALTH = ["CFP_obs", "HI", "HI_rate", "obs_state_residual"]
MASK = [f"mask_{c}" for c in CHANNELS]
AGE = [f"age_{c}" for c in CHANNELS]
GROUPS = [RAW, EVIDENCE, HEALTH, MASK, AGE, ["delta_t"]]
LIFETIME_INPUTS = {
    "primary2": [RAW[0], RAW[3]], "raw4": RAW,
    "degradation8": [RAW[0], RAW[3], EVIDENCE[0], EVIDENCE[3], *HEALTH],
    "degradation12": RAW + EVIDENCE + HEALTH, "full21": list(RETNET_FEATURE_NAMES),
    "mask": MASK, "age": AGE, "metadata": MASK + AGE + ["delta_t"],
}
CA_MAX_BLOCKS = 32
CA_DIAGNOSTIC_KEYS = (
    "ca_global_to_local_gate", "ca_global_to_local_residual_ratio",
    "ca_local_to_global_gate", "ca_local_to_global_residual_ratio",
)


def columns(names, schema=RETNET_FEATURE_NAMES):
    return [schema.index(name) for name in names]


def history_statistics(x, window, raw=None, *, channels=CHANNELS):
    """Last valid value, recent observed mean and variance; zero if no observation exists."""
    schema = cpakf_feature_names(channels) if channels != CHANNELS else feature_names_for_width(x.shape[-1])
    if raw is None:
        if f"trend_{channels[0]}" in schema:
            raw = x[..., columns([f"trend_{c}" for c in channels], schema)]
            raw = raw + x[..., columns([f"residual_{c}" for c in channels], schema)]
        else:
            raw = x[..., columns(RAW)]
    valid = x[..., columns([f"mask_{c}" for c in channels], schema)] > 0.5
    steps = torch.arange(raw.size(1), device=x.device)[None, :, None]
    last = steps.masked_fill(~valid, -1).amax(1)
    persistence = raw.gather(1, last.clamp_min(0)[:, None]).squeeze(1).masked_fill(last < 0, 0)
    recent = raw[:, -window:]
    observed = valid[:, -window:]
    count = observed.sum(1)
    mean = recent.masked_fill(~observed, 0).sum(1) / count.clamp_min(1)
    variance = (recent - mean[:, None]).square().masked_fill(~observed, 0).sum(1) / count.clamp_min(1)
    return persistence, torch.where(count > 0, mean, persistence), variance


class GroupEmbedding(nn.Module):
    def __init__(self, names, width, schema=RETNET_FEATURE_NAMES):
        super().__init__()
        self.indices = [columns([n for n in group if n in names], schema) for group in [*GROUPS, TREND, DISTANCE]]
        self.indices = [group for group in self.indices if group]
        self.layers = nn.ModuleList(nn.Linear(len(group), width) for group in self.indices)

    def forward(self, x):
        return sum(layer(x[..., idx]) for layer, idx in zip(self.layers, self.indices))


def pool_cross_attention_source(tokens, valid):
    """Pool [batch, channel, time, width] into at most 32 causal blocks per channel."""
    length = tokens.size(2)
    block_size = (length + CA_MAX_BLOCKS - 1) // CA_MAX_BLOCKS
    padding = -length % block_size
    blocks = F.pad(tokens.detach(), (0, 0, 0, padding)).unflatten(2, (-1, block_size))
    mask = F.pad(valid, (0, padding), value=False).unflatten(2, (-1, block_size))
    count = mask.sum(-1)
    pooled = blocks.masked_fill(~mask.unsqueeze(-1), 0).sum(3) / count.clamp_min(1).unsqueeze(-1)
    # Availability depends on the fixed block boundary, even if future rows are missing.
    ends = (torch.arange(pooled.size(2), device=tokens.device) + 1) * block_size - 1
    return pooled, count > 0, ends.clamp(max=length - 1)


class ResidualHistoryAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, query, source, source_valid, query_steps, source_ends):
        blocked = (source_ends > query_steps[:, None]) | ~source_valid[:, None, :]
        available = (~blocked).any(dim=-1)
        # Give otherwise fully masked rows one placeholder key, then zero their residual.
        blocked[..., 0] &= available
        attn_mask = blocked.repeat_interleave(self.attn.num_heads, dim=0)
        update, _ = self.attn(self.query_norm(query), source, source, attn_mask=attn_mask, need_weights=False)
        return self.gate * update.masked_fill(~available.unsqueeze(-1), 0)


def relative_marks(marks):
    return torch.cat((marks[..., :1] - marks[:, :1, :1], marks[..., 1:]), dim=-1)


def pool_history(history, window, pool):
    recent = history[:, -window:].mean(1)
    return pool(torch.cat((history[:, -1], recent, history.mean(1)), -1))


class GatedLifetime(nn.Module):
    """Two gated sets × Base/Full, encoded by one causal Retention stack."""

    def __init__(self, cfg, channels):
        super().__init__()
        width = cfg.d_model
        self.window = cfg.history_window
        self.relative_time = cfg.relative_time_encoding
        self.channel_id = nn.Parameter(torch.randn(channels, width) * 0.02)
        self.embedding = nn.Sequential(nn.Linear(len(FEATURES), width), nn.GELU(), nn.Linear(width, width))
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(len(FEATURES), 32), nn.GELU(), nn.Linear(32, 1))
            for _ in range(2)
        ])
        for gate in self.gates:
            nn.init.constant_(gate[-1].bias, 0.5)
        self.temporal = ContinuousTemporalEmbedding(width, input_dim=2, dropout=cfg.dropout)
        self.full_embedding = nn.Parameter(torch.randn(width) * 0.02)
        self.encoder = RetNetEncoder([
            RetNetEncoderLayer(width, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout,
                               use_local_conv=False, use_moe=False, causal=True)
            for _ in range(cfg.e_layers)
        ], norm_layer=nn.LayerNorm(width))
        self.pool = nn.Linear(3 * width, width)
        self.gamma = nn.Parameter(torch.tensor(cfg.fhmr_gamma_init))
        self.projection = nn.Linear(width, width)
        self.readouts = nn.ModuleList([nn.Linear(width, 1) for _ in range(2)])
        self.hi_head = None
        for head in self.readouts:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, history, marks):
        # [batch, Base/Full, time, candidate, feature]
        batch, streams, length, _, _ = history.shape
        observed = history[..., FEATURES.index("available")]
        gates = torch.cat([gate(history) for gate in self.gates], -1).clamp(0., 1.)
        gates = gates * observed[..., None]
        values = self.embedding(history) + self.channel_id
        tokens = gates.transpose(-1, -2) @ values
        tokens = tokens / gates.sum(-2).clamp_min(1.)[..., None]
        marks = marks.flatten(0, 1)
        if self.relative_time:
            marks = relative_marks(marks)
        time = self.temporal(marks).reshape(batch, streams, length, -1)
        time = torch.stack((time[:, 0], time[:, 1] + self.full_embedding), dim=1)
        tokens = (tokens + time.unsqueeze(-2)).transpose(2, 3)
        encoded, _ = self.encoder(tokens.flatten(0, 2))
        pooled = pool_history(encoded, self.window, self.pool).reshape(batch, streams, 2, -1)
        fused = pooled[:, 0] + self.gamma * self.projection(pooled[:, 1])
        outputs = {}
        if self.training and self.hi_head is not None:
            outputs["q"] = self.hi_head(fused.flatten(1)).squeeze(-1)
        active = gates.amax(dim=(1, 2, 3)) > 0
        correction = torch.cat([head(fused[:, j]) for j, head in enumerate(self.readouts)], -1)
        a, c = correction.masked_fill(~active, 0.).unbind(-1)
        return dict(outputs, a=a, c=c, gate_penalty=gates.mean(dim=(1, 2, 3, 4)))


class TaskGrouped(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channels = tuple(getattr(cfg, "active_precursors", CHANNELS))
        self.n_channels = len(self.channels)
        self.filtered = self.channels != CHANNELS or cfg.enc_in == len(FILTER_FEATURE_NAMES)
        self.schema = cpakf_feature_names(self.channels) if self.filtered else RETNET_FEATURE_NAMES
        self.masks = [f"mask_{c}" for c in self.channels]
        self.ages = [f"age_{c}" for c in self.channels]
        self.residual = getattr(cfg, "filter_residual_input", False)
        self.covariance = getattr(cfg, "filter_shape_covariance", False)
        if cfg.enc_in != len(self.schema) or cfg.rul_method != "weibull":
            raise ValueError("Task-grouped RetNet requires a named CFP-HI export and rul_method=weibull.")
        if self.filtered and (cfg.lifetime_inputs != "degradation16" or cfg.local_mode != "independent"):
            raise ValueError("Filtered exports use degradation16 with independent local channels.")
        if (self.residual or self.covariance) and not self.filtered:
            raise ValueError("Residual/covariance inputs require a CPAKF export.")
        if self.covariance and not cfg.shape_context:
            raise ValueError("Filter covariance requires shape_context.")
        self.targets = tuple(int(i) for i in cfg.target_indices.split(","))
        if len(self.targets) != cfg.c_out or any(i not in range(self.n_channels) for i in self.targets):
            raise ValueError("c_out and target_indices must identify the forecast channels.")
        if cfg.history_window < 1 or not 0 <= cfg.label_len <= cfg.seq_len:
            raise ValueError("Invalid historical context length.")
        self.cfg = cfg
        self.time_only = getattr(cfg, "lifetime_time_only", False)
        if self.time_only and (not cfg.lifetime_absolute_time or cfg.task_fusion or cfg.shape_context):
            raise ValueError("Time-only lifetime requires absolute time and independent lifetime inputs.")
        width = cfg.d_model
        fields = [[f"trend_{c}" for c in self.channels] if self.filtered else RAW]
        if self.residual:
            fields.append([f"residual_{c}" for c in self.channels])
        if cfg.local_evidence:
            fields.append([f"e_{c}" for c in self.channels])
        if cfg.local_quality:
            fields.extend([self.masks, self.ages])
        if cfg.local_delta_t:
            fields.append(["delta_t"] * self.n_channels)
        self.local_columns = [columns(group, self.schema) for group in zip(*fields)]
        self.mixed = cfg.local_mode == "mixed"
        inputs = len(fields) * (self.n_channels if self.mixed else 1)
        self.local_embedding = nn.Linear(inputs, width)
        self.channel_id = nn.Parameter(torch.randn(self.n_channels, width) * 0.02)
        self.queries = nn.Parameter(torch.randn(cfg.pred_len, width) * 0.02)
        self.enhanced = cfg.lifetime_inputs == "degradation16" and not self.filtered
        if self.filtered:
            global_fields = [name for name in TREND + EVIDENCE + HEALTH + DISTANCE if name in self.schema]
            self.global_embedding = GroupEmbedding(global_fields, width, self.schema)
        else:
            self.global_embedding = GroupEmbedding(RAW + HEALTH if self.enhanced else LIFETIME_INPUTS[cfg.lifetime_inputs], width)
        if self.enhanced:
            self.smooth_embedding = nn.Linear(4, width)
            self.distance_embedding = nn.Linear(4, width)
        if getattr(cfg, "lifetime_absolute_time", False):
            self.temporal_embedding = ContinuousTemporalEmbedding(width, input_dim=2, dropout=cfg.dropout)
        if cfg.lifetime_source == "encoder":
            self.pool = nn.Linear(3 * width, width)
        else:
            self.lifetime_queries = nn.Parameter(torch.randn(cfg.pred_len, width) * 0.02)
        if cfg.cross_task_expert:
            self.shared_expert = FeedForwardExpert(width, cfg.head_hidden_dim, cfg.dropout, cfg.activation)
        if cfg.channel_fusion:
            self.channel_projection = nn.Linear(width, width)
        if cfg.task_fusion:
            self.to_global = nn.Linear(width, width)
        if cfg.health_injection or cfg.task_fusion:
            self.to_local = nn.Linear(width, width)
        if cfg.variance_context:
            self.variance_encoder = nn.Sequential(nn.Linear(4, width), nn.GELU())
        if cfg.shape_context:
            shape_inputs = 1 + self.n_channels * (2 + int(self.residual) + int(self.covariance))
            self.shape_encoder = nn.Sequential(nn.Linear(shape_inputs, cfg.head_hidden_dim), nn.GELU(),
                                               nn.Linear(cfg.head_hidden_dim, cfg.weibull_components))

    def local_tokens(self, x):
        values = x[:, :, self.local_columns].transpose(1, 2)  # B,C,L,F
        if self.mixed:
            return self.local_embedding(values.transpose(1, 2).flatten(2))
        return (self.local_embedding(values) + self.channel_id[None, :, None]).flatten(0, 1)

    def decoder_input(self, tokens, queries):
        prefix = tokens[:, tokens.shape[1] - self.cfg.label_len:]
        return torch.cat((prefix, queries.expand(tokens.shape[0], -1, -1)), dim=1)

    def global_tokens(self, x, marks, context):
        tokens = self.global_embedding(torch.zeros_like(x) if self.time_only else x)
        if self.enhanced:
            if self.time_only:
                smooth = distance = x.new_zeros((*x.shape[:2], 4))
            else:
                smooth, distance = context["lifetime_features"].split(4, -1)
            tokens = tokens + self.smooth_embedding(smooth) + self.distance_embedding(distance)
        if hasattr(self, "temporal_embedding"):
            if getattr(self.cfg, "relative_time_encoding", False):
                marks = relative_marks(marks)
            tokens = tokens + self.temporal_embedding(marks)
        return tokens

    def enable_cross_attention(self, heads):
        self.ca_mask_columns = columns(self.masks, self.schema)
        width, dropout = self.cfg.d_model, self.cfg.dropout
        self.ca_global_to_local = ResidualHistoryAttention(width, heads, dropout)
        self.ca_local_to_global = ResidualHistoryAttention(width, heads, dropout)

    def _cross_attend(self, local, history, observed):
        batch, length, width = history.shape
        channels = self.n_channels
        local_queries = local.reshape(batch, channels, length, width)
        local_kv, local_valid, ends = pool_cross_attention_source(local_queries, observed)
        global_kv, global_valid, _ = pool_cross_attention_source(history[:, None], observed.any(dim=1, keepdim=True))
        local_kv = local_kv + self.channel_id.detach()[None, :, None, :]
        steps = torch.arange(length, device=history.device)
        # Queries are packed per device, so all channels reuse the same projected Global K/V.
        local_residual = self.ca_global_to_local(local_queries.flatten(1, 2), global_kv[:, 0], global_valid[:, 0],
                                                 steps.repeat(channels), ends).reshape_as(local)
        global_residual = self.ca_local_to_global(history, local_kv.flatten(1, 2), local_valid.flatten(1, 2),
                                                  steps, ends.repeat(channels))
        with torch.no_grad():
            diagnostics = {}
            for direction, module, state, residual in (
                ("global_to_local", self.ca_global_to_local, local, local_residual),
                ("local_to_global", self.ca_local_to_global, history, global_residual),
            ):
                base_norm = state.float().reshape(batch, -1).norm(dim=-1)
                residual_norm = residual.float().reshape(batch, -1).norm(dim=-1)
                diagnostics[f"ca_{direction}_gate"] = module.gate.expand(batch).clone()
                diagnostics[f"ca_{direction}_residual_ratio"] = residual_norm / base_norm.clamp_min(1e-8)
        return local + local_residual, history + global_residual, diagnostics

    def enable_full_history(self, min_residual_ratio=0.0):
        width = self.cfg.d_model
        residual = getattr(self.cfg, "fhmr_residual", False)
        self.fhmr_min_residual_ratio = min_residual_ratio
        self.fhmr_mode = getattr(self.cfg, "fhmr_residual_fusion", "base")
        self.scale_embedding = nn.Embedding(1 if residual else 3, width)
        nn.init.normal_(self.scale_embedding.weight, std=0.02)
        if residual:
            gamma = float(getattr(self.cfg, "fhmr_gamma_init", 0.01))
            if not isfinite(gamma):
                raise ValueError("Residual FHMR requires a finite initial gamma.")
            # In normalized fusion the stored parameter is the excess above the floor.
            # Consume the original projection draws to preserve shared initialization and training RNG.
            projection = nn.Linear(width, width)
            if self.fhmr_mode == "adaptive":
                with torch.random.fork_rng(devices=[]):
                    self.fhmr_gate = nn.Sequential(nn.Linear(2 * width, 32), nn.GELU(), nn.Linear(32, 1))
                nn.init.zeros_(self.fhmr_gate[-1].weight)
                nn.init.zeros_(self.fhmr_gate[-1].bias)
            else:
                self.fhmr_gamma = nn.Parameter(torch.tensor(gamma - min_residual_ratio))
                self.fhmr_residual_projection = projection
        else:
            self.scale_fusion = nn.Linear(3 * width, width)

    def _encode_sampled_history(self, encoder, context):
        if context is None or "fhmr_x" not in context:
            raise ValueError("FHMR requires full-history inputs from RetNetWindowDataset.")
        features = context["fhmr_x"]
        batch, scales, length, _ = features.shape
        valid = context["fhmr_valid"].flatten(0, 1)
        padding = ~valid.unsqueeze(-1)
        sampled_context = {}
        if "fhmr_lifetime_features" in context:
            evidence = context["fhmr_lifetime_features"].flatten(0, 1)
            sampled_context["lifetime_features"] = evidence.masked_fill(padding, 0)
        tokens = self.global_tokens(features.flatten(0, 1).masked_fill(padding, 0),
                                    context["fhmr_marks"].flatten(0, 1).masked_fill(padding, 0),
                                    sampled_context)
        scale_vectors = self.scale_embedding(torch.arange(scales, device=tokens.device))
        tokens = tokens.reshape(batch, scales, length, -1) + scale_vectors[None, :, None]
        # Each scale is its own batch row. Causal retention keeps the valid prefix
        # independent of right padding, including the decay normalization.
        encoded, aux = encoder(tokens.flatten(0, 1).masked_fill(padding, 0))
        history = encoded.masked_fill(padding, 0)
        counts = valid.sum(1)  # Every stream contains the anchor.
        last = history[torch.arange(batch * scales, device=tokens.device), counts - 1]
        steps = torch.arange(length, device=tokens.device)
        recent_counts = counts.clamp(max=self.cfg.history_window)
        before_recent = steps[None, :] < (counts - recent_counts)[:, None]
        recent = history.masked_fill(before_recent.unsqueeze(-1), 0).sum(1) / recent_counts[:, None]
        pooled = self.pool(torch.cat((last, recent, history.sum(1) / counts[:, None]), -1))
        return pooled.reshape(batch, scales, -1), history.reshape(batch, scales, length, -1), aux

    def _full_history(self, encoder, context):
        pooled, history, aux = self._encode_sampled_history(encoder, context)
        return self.scale_fusion(pooled.flatten(1)), history, aux

    def _full_history_residual(self, primary, complement):
        projected = self.fhmr_residual_projection(complement)
        floor = self.fhmr_min_residual_ratio
        if floor == 0:
            return self.fhmr_gamma * projected, self.fhmr_gamma

        gate = floor + self.fhmr_gamma.abs()
        dtype = torch.promote_types(projected.dtype, torch.float32)
        direction = projected.to(dtype)
        # Use the complementary stream direction if its projection degenerates.
        usable = direction.norm(dim=-1, keepdim=True) > torch.finfo(dtype).eps
        direction = torch.where(usable, direction, complement.to(dtype))
        peak = direction.abs().amax(dim=-1, keepdim=True)
        direction = direction / torch.where(peak > 0, peak, 1.0)
        unit = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1.0)
        primary_norm = primary.norm(dim=-1, keepdim=True, dtype=dtype)
        return (gate * primary_norm * unit).to(primary.dtype), gate

    def _fuse_residual_fhmr(self, base, full):
        if self.fhmr_mode == "adaptive":
            norm = (base.shape[-1],)
            alpha = self.fhmr_gate(torch.cat((F.layer_norm(full, norm), F.layer_norm(base, norm)), -1)).sigmoid()
            return alpha * full + (1 - alpha) * base, {"fhmr_alpha": alpha.detach().squeeze(-1)}
        primary, complement = (full, base) if self.fhmr_mode == "full" else (base, full)
        residual, gate = self._full_history_residual(primary, complement)
        with torch.no_grad():
            denominator = primary.norm(dim=-1)
            if self.fhmr_min_residual_ratio > 0:
                denominator = torch.where(denominator > 0, denominator, 1.0)
            else:
                denominator = denominator + 1e-8
            diagnostics = {
                "fhmr_gamma": gate.expand(primary.size(0)).clone(),
                "fhmr_residual_ratio": residual.norm(dim=-1) / denominator,
            }
        return primary + residual, diagnostics

    def forward(self, model, x, marks, context, state):
        cfg = self.cfg
        b = x.size(0)
        local_tokens = self.local_tokens(x)
        local, local_aux = model.encoder(local_tokens)
        global_encoder = model.lifetime_encoder()
        fhmr_diagnostics = {}
        ca_diagnostics = {}
        if hasattr(self, "scale_fusion"):
            lifetime, history, global_aux = self._full_history(global_encoder, context)
            global_aux_loss = global_aux["moe_aux_loss"]
        else:
            global_tokens = self.global_tokens(x, marks, context)
            history, global_aux = global_encoder(global_tokens)
            global_aux_loss = global_aux["moe_aux_loss"]
            if hasattr(self, "ca_global_to_local"):
                observed = x[..., self.ca_mask_columns].transpose(1, 2) > 0.5
                local, history, ca_diagnostics = self._cross_attend(local, history, observed)
            if cfg.lifetime_source == "decoder":
                decoded, aux = model.global_decoder(self.decoder_input(global_tokens, self.lifetime_queries), history)
                lifetime = decoded[:, -1]
                global_aux_loss = global_aux_loss + aux["moe_aux_loss"]
            else:
                lifetime = pool_history(history, cfg.history_window, self.pool)
            if hasattr(self, "fhmr_mode"):
                if context is not None and "fhmr_x" in context and context["fhmr_x"].shape[1:3] != (1, x.size(1)):
                    raise ValueError("Residual FHMR requires one Full stream with the Base input length.")
                full, _, full_aux = self._encode_sampled_history(global_encoder, context)
                lifetime, fhmr_diagnostics = self._fuse_residual_fhmr(lifetime, full[:, 0])
                global_aux_loss = global_aux_loss + full_aux["moe_aux_loss"]
        hidden, dec_aux = model.decoder(self.decoder_input(local_tokens, self.queries), local)
        future = hidden[:, -cfg.pred_len:]
        if self.mixed:
            future = future[:, :, None] + self.channel_id
        else:
            future = future.reshape(b, self.n_channels, cfg.pred_len, -1).transpose(1, 2)
        if cfg.channel_fusion:
            future = future + self.channel_projection(future.mean(2, keepdim=True))
        if cfg.cross_task_expert:
            future = future + self.shared_expert(future)
            lifetime = lifetime + self.shared_expert(lifetime)
        global_state = lifetime
        if cfg.task_fusion:
            lifetime = lifetime + self.to_global(local.reshape(b, -1, local.size(-1)).mean(1))
        if cfg.health_injection or cfg.task_fusion:
            future = future + self.to_local(global_state)[:, None, None]

        heads = model.output_heads
        mu = heads.traj_mu(future).squeeze(-1)
        variance_hidden = future
        if cfg.trajectory_baseline != "none" or cfg.variance_context or (cfg.shape_context and self.residual):
            signal = None
            if self.filtered:
                names = [name for name in (RESIDUAL if self.residual else TREND) if name in self.schema]
                signal = x[..., columns(names, self.schema)]
            last, mean, variance = history_statistics(x, cfg.history_window, signal, channels=self.channels)
            if self.filtered and cfg.trajectory_baseline != "none":
                last, mean, _ = history_statistics(x, cfg.history_window, channels=self.channels)
            if cfg.trajectory_baseline == "recent_mean":
                mu = mu + mean[:, None]
            elif cfg.trajectory_baseline == "persistence":
                mu = mu + last[:, None]
            if cfg.variance_context:
                quality = torch.stack((x[:, -1, columns(self.masks, self.schema)], x[:, -1, columns(self.ages, self.schema)], variance), -1)
                quality = quality[:, None].expand(-1, cfg.pred_len, -1, -1)
                span = torch.arange(1, cfg.pred_len + 1, device=x.device) / cfg.pred_len
                span = span[None, :, None, None].expand(b, -1, self.n_channels, 1)
                variance_hidden = future + self.variance_encoder(torch.cat((quality, span), -1))
        logvar = heads.traj_logvar(variance_hidden).squeeze(-1).clamp(*TRAJECTORY_LOGVAR_LIMITS)
        shape_offset = None
        if cfg.shape_context:
            quality = [x[:, -1, columns(self.masks + self.ages + ["obs_state_residual"], self.schema)]]
            if self.residual:
                quality.append(variance)
            if self.covariance:
                quality.append(context["filter_variance"])
            shape_offset = self.shape_encoder(torch.cat(quality, dim=-1))
        if isinstance(heads.continuous_head, GroupedWeibull):
            outputs = heads.continuous_head(lifetime, marks[:, -1, :1], shape_offset=shape_offset,
                                            context=context, state=state)
        else:
            outputs = heads.continuous_head(lifetime, 100.0, shape_offset=shape_offset)
        trajectory_aux_loss = local_aux["moe_aux_loss"] + dec_aux["moe_aux_loss"]
        moe = trajectory_aux_loss + global_aux_loss
        # Preserve the historical Global router interface and expose Local separately.
        return dict(outputs, forecast_mu=mu[..., self.targets], forecast_logvar=logvar[..., self.targets],
                    encoder_hidden=history, decoder_hidden=hidden, encoder_aux=global_aux,
                    decoder_aux=dec_aux, local_encoder_aux=local_aux,
                    trajectory_moe_aux_loss=trajectory_aux_loss, location_moe_aux_loss=global_aux_loss,
                    moe_aux_loss=moe, moe_aux_loss_weighted=model.router_aux_loss_weight * moe,
                    **fhmr_diagnostics, **ca_diagnostics)
