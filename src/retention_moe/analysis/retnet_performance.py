"""Single-window forward profiling, separate from end-to-end loader timings."""

from statistics import mean, median, stdev
from time import perf_counter

import numpy as np
import torch
from torch import nn

from retention_moe.data.retnet_dataset import RESIDUAL_FHMR_SCALES, lifetime_context_from_batch
from retention_moe.models.retnet.MoE import SparseMoE


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency_statistics(samples):
    return {
        "latency_ms_samples": samples,
        "latency_ms_mean": mean(samples),
        "latency_ms_sd": stdev(samples) if len(samples) > 1 else None,
        "latency_ms_median": median(samples),
        "latency_ms_p95": float(np.percentile(samples, 95)),
    }


def cuda_memory_baseline(device):
    if device.type != "cuda":
        return None, None
    torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)


def cuda_memory_peaks(device, baseline):
    base, reserved_base = baseline
    peak = torch.cuda.max_memory_allocated(device) if base is not None else None
    reserved = torch.cuda.max_memory_reserved(device) if base is not None else None
    return {
        "cuda_base_allocated_bytes": base,
        "cuda_peak_allocated_bytes": peak,
        "cuda_peak_extra_bytes": peak - base if peak is not None else None,
        "cuda_base_reserved_bytes": reserved_base,
        "cuda_peak_reserved_bytes": reserved,
        "cuda_peak_extra_reserved_bytes": reserved - reserved_base if reserved is not None else None,
    }


@torch.no_grad()
def measure_forward(forward, device, *, warmup, repeats):
    for _ in range(warmup):
        forward()
    synchronize(device)
    baseline = cuda_memory_baseline(device)
    duration_ms = []
    for _ in range(repeats):
        start = perf_counter()
        forward()
        synchronize(device)
        duration_ms.append(1000 * (perf_counter() - start))
    return latency_statistics(duration_ms) | cuda_memory_peaks(device, baseline)


@torch.no_grad()
def profile_operations(model, inputs):
    executed = set()

    def observe(module, args):
        # MultiheadAttention uses out_proj weights through a functional call.
        executed.update(module.parameters(recurse=isinstance(module, nn.MultiheadAttention)))

    hooks = [m.register_forward_pre_hook(observe) for m in model.modules()]
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True
        ) as profile:
            model(*inputs)
    finally:
        for hook in hooks:
            hook.remove()
    params = list(model.parameters())
    active = sum(p.numel() for p in executed)
    moe_layers = [m for m in model.modules() if isinstance(m, SparseMoE)]
    executed_routes = [m for m in moe_layers if m.router.weight in executed]
    routed_parameters = {p for m in executed_routes for p in m.experts.parameters()}
    executed_routed = sum(p.numel() for p in executed & routed_parameters)
    top_k_parameters = sum(
        m.top_k * sum(p.numel() for p in m.experts[0].parameters()) for m in executed_routes
    )
    shared_experts = [m.shared_expert for m in moe_layers if m.shared_expert is not None]
    return {
        "parameters": sum(p.numel() for p in params),
        "trainable_parameters": sum(p.numel() for p in params if p.requires_grad),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in params),
        "shared_expert_count": len(shared_experts),
        "shared_expert_parameters": sum(p.numel() for m in shared_experts for p in m.parameters()),
        "state_dict_bytes": sum(t.numel() * t.element_size() for t in model.state_dict().values()),
        "executed_module_parameters_per_window": active,
        "shared_plus_top_k_parameters_per_token_path": active - executed_routed + top_k_parameters,
        "forward_profiler_supported_flops": sum(e.flops or 0 for e in profile.key_averages()),
        "flops_scope": "One window, forward only, supported PyTorch operators; fused kernels and other unsupported operations may be omitted.",
    }


@torch.no_grad()
def forward_profile(model, batch, device):
    inputs = [batch[k][:1] for k in ("x_enc", "x_mark_enc", "x_dec", "x_mark_dec")]
    context = lifetime_context_from_batch(batch)
    if context is not None:
        inputs.append({key: value[:1] for key, value in context.items()})
    timing = measure_forward(lambda: model(*inputs), device, warmup=1, repeats=5)
    report = {
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "dtype": str(inputs[0].dtype),
        "encoder_input_shape": list(inputs[0].shape),
        "decoder_input_shape": list(inputs[2].shape),
        "sample_id": batch["sample_id"][0],
        "anchor_index": batch["anchor_index"][0].item(),
        "peak_cuda_allocated_bytes_single_forward": timing["cuda_peak_allocated_bytes"],
        **profile_operations(model, inputs),
        "peak_extra_cuda_allocated_bytes_single_forward": timing["cuda_peak_extra_bytes"],
        "forward_latency_ms_median_5": timing["latency_ms_median"],
    }
    if "fhmr_x" in batch:
        counts = batch.get("fhmr_token_count")
        if counts is None:
            counts = batch["fhmr_valid"].sum(-1)
        report.update(fhmr_input_shape=list(batch["fhmr_x"][:1].shape),
                      fhmr_valid_tokens=counts[0].tolist(),
                      fhmr_sample_id=batch["sample_id"][0],
                      fhmr_anchor_index=batch["anchor_index"][0].item())
        if "fhmr_token_count" in batch:
            report["fhmr_stream_token_budget"] = dict(zip(
                RESIDUAL_FHMR_SCALES, (batch["x_enc"].size(1), batch["fhmr_x"].size(2)),
            ))
    return report
