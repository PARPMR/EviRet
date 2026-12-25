"""Matched, device-isolated online adaptation for RetNet-MoE."""
import argparse
import csv
import hashlib
import math
from collections import defaultdict, deque
from copy import deepcopy
from itertools import groupby
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from retention_moe.analysis.interval_calibration import evaluate_intervals, fit_intervals
from retention_moe.analysis.retnet_performance import synchronize
from retention_moe.configuration import config_directory, read_config
from retention_moe.data.retnet_dataset import build_dataloaders
from retention_moe.models.retnet.adaptation import (
    DecoderAffine,
    OutputAdapter,
    TimeIndexFusion,
    observation_context,
    observed_history,
)
from retention_moe.models.retnet.model import Model
from retention_moe.paths import artifact_directory
from retention_moe.training.optimization import save_json, set_seed
from retention_moe.visualization.continual import plot_paired_errors

ARMS = ("frozen", "time_index", "output_online", "time_index_online", "hidden_finetune")
INPUTS = ("x_enc", "x_mark_enc", "x_dec", "x_mark_dec")
PREDICTIONS = ("forecast_mu", "forecast_logvar", "rul_mu", "rul_quantiles")


@torch.no_grad()
def meta_batches(forward, loader, device, *, use_original_history):
    """Cache frozen forecasts once for training or validation devices."""
    batches = []
    state = {}
    for batch in loader:
        pred = forward(batch, state, device)
        raw_history = batch.get("original_history") if use_original_history else None
        hist, mask = observed_history(batch["x_enc"], loader.dataset, raw_history)
        batches.append(tuple(t.cpu() for t in (
            pred, hist, mask, batch["y_future"], batch["future_observed"]
        )))
    return batches


def fit_time_basis(forward, train, val, cfg, args, device, *, use_original_history=False):
    if val is None:
        raise ValueError("Time-index model selection needs separate validation devices.")
    fusion = TimeIndexFusion(cfg.basis_width, args.c_out, cfg.ridge).to(device)
    opt = torch.optim.Adam(fusion.parameters(), lr=cfg.meta_lr)
    train_batches = meta_batches(forward, train, device, use_original_history=use_original_history)
    val_batches = meta_batches(forward, val, device, use_original_history=use_original_history)
    best_loss, best_state, history = math.inf, None, []
    for epoch in range(1, cfg.meta_epochs + 1):
        for train_pass, batches in ((True, train_batches), (False, val_batches)):
            total, count = 0.0, 0
            with torch.set_grad_enabled(train_pass):
                for group in batches:
                    base, hist, observed, target, valid = (t.to(device) for t in group)
                    if not valid.any():
                        continue
                    pred = fusion(base, hist, observed)
                    errors = (pred[valid] - target[valid]).square()
                    if train_pass:
                        opt.zero_grad()
                        errors.mean().backward()
                        torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0)
                        opt.step()
                    total += errors.detach().sum().item()
                    count += errors.numel()
            if not count or not math.isfinite(total):
                raise ValueError("Time-index fit requires finite measured targets in train and val.")
            if not train_pass:
                val_loss = total / count
                history.append(val_loss)
                if val_loss < best_loss:
                    best_loss, best_state, best_epoch = val_loss, deepcopy(fusion.state_dict()), epoch
    fusion.load_state_dict(best_state)
    return fusion.eval().requires_grad_(False), {"best_epoch": best_epoch, "val_mse": history}


class DeviceSession:
    """Queue forecasts by their origin. Feedback contains only matured observations."""

    def __init__(self, model, fusion, args, cfg, device, update_times=None):
        self.model, self.fusion = model, fusion
        self.device = device
        self.update_times = update_times
        self.horizon = args.pred_len
        self.output = OutputAdapter(args.pred_len, args.c_out).to(device)
        self.combined = deepcopy(self.output)
        self.hidden = DecoderAffine(args.d_model).to(device)
        self.optimizers = [
            torch.optim.Adam(self.output.parameters(), lr=cfg.adapter_lr),
            torch.optim.Adam(self.combined.parameters(), lr=cfg.adapter_lr),
            torch.optim.Adam(self.hidden.parameters(), lr=cfg.hidden_lr),
        ]
        self.pending = deque()
        self.updates = 0
        self.last_feedback = -1

    def release(self, anchor, read_observed):
        while self.pending and self.pending[0][0] + self.horizon <= anchor:
            origin, base, trend, context, hidden = self.pending.popleft()
            y, mask = read_observed(origin + 1, origin + self.horizon + 1)
            if not mask.any():
                continue
            estimates = (
                ("output_online", lambda: self.output(base, context)),
                ("time_index_online", lambda: self.combined(trend, context)),
                ("hidden_finetune", lambda: self.model.output_heads.traj_mu(self.hidden(hidden))),
            )
            for (name, estimate), opt in zip(estimates, self.optimizers):
                if self.update_times is not None:
                    synchronize(self.device)
                    start = perf_counter()
                loss = (estimate()[mask] - y[mask]).square().mean()
                if not loss.isfinite():
                    raise ValueError("Nonfinite observed feedback loss.")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0)
                opt.step()
                if self.update_times is not None:
                    synchronize(self.device)
                    self.update_times[name].append(1000 * (perf_counter() - start))
            self.updates += 1
            self.last_feedback = origin + self.horizon

    @torch.no_grad()
    def predict(self, anchor, inputs, dataset):
        result = self.model(*inputs)
        base = result["forecast_mu"]
        hidden = result["decoder_hidden"][:, -self.horizon:]
        hist, mask = observed_history(inputs[0], dataset)
        context = observation_context(hist, mask)
        trend = self.fusion(base, hist, mask)
        self.pending.append((anchor, base, trend, context, hidden))
        arms = {name: {key: result[key] for key in PREDICTIONS} for name in ARMS}
        arms["time_index"]["forecast_mu"] = trend
        arms["output_online"]["forecast_mu"] = self.output(base, context)
        arms["time_index_online"]["forecast_mu"] = self.combined(trend, context)
        tuned = self.model.decode_outputs(self.hidden(hidden), inputs[0], inputs[1])
        arms["hidden_finetune"] = {key: tuned[key] for key in PREDICTIONS}
        return arms


def replay(dataset, model, fusion, args, cfg, device, update_times=None):
    common = defaultdict(list)
    predictions = {arm: defaultdict(list) for arm in ARMS}
    rows = enumerate(dataset.index)
    for dev_idx, entries in groupby(rows, key=lambda pair: pair[1][0]):
        dev = dataset.devices[dev_idx]
        session = DeviceSession(model, fusion, args, cfg, device, update_times)

        def read_observed(start, stop):
            x = torch.as_tensor(dev.features[start:stop], device=device)[None]
            return observed_history(x, dataset)

        prev = -1
        for i, (_, start) in entries:
            anchor = start + dataset.seq_len - 1
            if anchor <= prev:
                raise ValueError("Device replay needs strictly increasing forecast origins.")
            prev = anchor
            session.release(anchor, read_observed)
            sample = dataset[i]
            inputs = [sample[k][None].to(device) for k in INPUTS]
            issued = session.predict(anchor, inputs, dataset)
            for arm, values in issued.items():
                for k, v in values.items():
                    predictions[arm][k].append(v[0].cpu().numpy())
            for k in ("anchor_index", "anchor_time_h", "rul", "rul_valid", "y_future", "future_observed"):
                common[k].append(sample[k].numpy())
            common["sample_id"].append(dev.sample_id)
            common["online_updates"].append(session.updates)
            common["last_feedback_index"].append(session.last_feedback)
    common = {k: np.asarray(v) for k, v in common.items()}
    return {arm: {**common, **{k: np.stack(v) for k, v in values.items()}}
            for arm, values in predictions.items()}


def point_metrics(pred):
    result = []
    for group in ["ALL", *dict.fromkeys(pred["sample_id"])]:
        take = np.ones(len(pred["sample_id"]), dtype=bool) if group == "ALL" else pred["sample_id"] == group
        observed = pred["future_observed"][take]
        errors = (pred["forecast_mu"][take] - pred["y_future"][take])[observed]
        known = pred["rul_valid"][take].ravel() > 0.5
        rul_errors = (pred["rul_mu"][take] - pred["rul"][take]).ravel()[known]
        result.append({
            "device": group, "windows": int(take.sum()), "observed_targets": errors.size,
            "trajectory_mae": float(np.abs(errors).mean()) if errors.size else None,
            "trajectory_rmse": float(np.sqrt(np.mean(errors**2))) if errors.size else None,
            "known_rul_windows": rul_errors.size,
            "rul_mae_h": float(np.abs(rul_errors).mean()) if rul_errors.size else None,
        })
    return result


def run(checkpoint, output, cfg, device, *, profile_updates=False):
    checkpoint = artifact_directory(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args = SimpleNamespace(**state["args"])
    if getattr(args, "architecture", "joint") == "task_grouped":
        raise ValueError("The online hidden-state adaptation arm requires the joint decoder checkpoint.")
    if args.model_module != "RetNet_Prob" or args.feature_mask_mode != "full" or not args.return_dict:
        raise ValueError("This paired experiment requires a full-input RetNet-MoE checkpoint.")
    if not args.time_norm_h or not math.isfinite(args.time_norm_h) or args.time_norm_h <= 0:
        raise ValueError("Train with fixed time_norm_h to avoid using a device's eventual record end.")
    set_seed(args.seed)
    train, val, test, split, cal = build_dataloaders(args, include_calibration=True)
    if not split["fixed_bin_width_h"]:
        raise ValueError("Use the continual fixed-width CFP-HI export and a matching checkpoint.")
    if any(state.get(key) != split[key] for key in ("device_split", "feature_export_id")):
        raise ValueError("Checkpoint and feature export must match by device split and export ID.")
    model = Model(args).to(device).eval().requires_grad_(False)
    model.load_state_dict(state["model_state_dict"])
    del state
    def forward(batch, _state, device):
        return model(*(batch[k].to(device) for k in INPUTS))["forecast_mu"]

    fusion, fit_history = fit_time_basis(forward, train, val, cfg, args, device)
    levels = args.rul_quantiles_tuple
    fits = dict.fromkeys(ARMS)
    if cal is not None:
        calibration = replay(cal.dataset, model, fusion, args, cfg, device)
        fits = {arm: fit_intervals(pred, levels) for arm, pred in calibration.items()}
        del calibration
    update_times = defaultdict(list) if profile_updates else None
    test_predictions = replay(test.dataset, model, fusion, args, cfg, device, update_times)
    channels = [("Von", "VF", "Vth", "Rth")[i] for i in test.dataset.target_indices]
    output = artifact_directory(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, intervals = [], {}
    for arm, pred in test_predictions.items():
        intervals[arm] = evaluate_intervals(pred, levels, fits[arm], channels)
        rows.extend({"arm": arm, **row} for row in point_metrics(pred))
        np.savez_compressed(output / f"{arm}.npz", **pred)
    with (output / "paired_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_paired_errors(rows, output / "paired_mae.png")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    signature = {"checkpoint_sha256": digest.hexdigest(), "feature_export_id": split["feature_export_id"]}
    torch.save({"state_dict": fusion.state_dict(), **signature, "settings": vars(cfg)},
               output / "time_index.pt")
    save_json(output / "comparison.json", {
        **signature, "checkpoint": str(checkpoint), "device_split": split["device_split"],
        "fixed_bin_width_h": split["fixed_bin_width_h"], "time_norm_h": args.time_norm_h,
        "seq_len": args.seq_len, "pred_len": args.pred_len, "stride": args.stride,
        "device": str(device), "settings": vars(cfg), "time_index_fit": fit_history,
        "calibration": fits, "test_intervals": intervals, "point_metrics": rows,
        "protocol": "Per-device reset. Full horizon released at origin + pred_len. "
                    "Measured trajectory entries only. RUL and failure metadata used only for scoring and offline calibration.",
    })
    if update_times is not None:
        save_json(output / "online_update_timing.json", {
            "device": str(device),
            "scope": "Adapter forward, backward and optimizer step on resident feedback tensors.",
            "arms": {arm: {"updates": len(values), "median_ms": float(np.median(values)),
                           "p95_ms": float(np.quantile(values, 0.95))}
                     for arm, values in update_times.items()},
        })
    for row in rows:
        if row["device"] == "ALL":
            print(row)
    print(f"Saved paired forecasts and reports to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Override settings from configs/continual/adaptation.json.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--profile-updates", action="store_true",
                        help="Measure the median and p95 latency of test-time adaptation updates.")
    opts = parser.parse_args(argv)
    settings = read_config(config_directory() / "continual" / "adaptation.json")
    if opts.config:
        override = read_config(opts.config)
        if unknown := override.keys() - settings.keys():
            parser.error(f"Unknown adaptation options: {sorted(unknown)}")
        settings.update(override)
    for key, value in settings.items():
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            parser.error(f"{key} must be positive and finite")
        if key in {"basis_width", "meta_epochs"} and type(value) is not int:
            parser.error(f"{key} must be an integer")
    run(opts.checkpoint, opts.output, SimpleNamespace(**settings), torch.device(opts.device),
        profile_updates=opts.profile_updates)


if __name__ == "__main__":
    main()
