"""Shared N4 training and matched-anchor evaluation with the archived A0."""
import json
from collections import defaultdict
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from retention_moe.analysis.interval_calibration import expand_rul_interval, quantile_indices
from retention_moe.analysis.n4_a1 import comparison, correction_metrics, device_metrics, score_a0
from retention_moe.analysis.n4_a2b import check_calibration_devices, fit_cqr, rul_metrics
from retention_moe.analysis.retnet_performance import synchronize
from retention_moe.cfp_hi.schema import LifetimeSchema
from retention_moe.data.n4_a1 import LifetimeWindows, fit_folds, integration_grid
from retention_moe.data.retnet_dataset import build_dataloaders
from retention_moe.experiments.exp_retnet import ExpRetNet
from retention_moe.models.retnet.adaptation import observed_history
from retention_moe.models.retnet.model import FrozenTrajectory, N4A1, N4A2B, N4A2C, N4A3
from retention_moe.training.optimization import move_batch_to_device, save_json, set_seed
from retention_moe.training.taskwise import train_n4_lifetime
from retention_moe.visualization.n4_a1 import plot_run


def _count(module):
    return sum(p.numel() for p in module.parameters())


@torch.no_grad()
def evaluate(archive, fusion, model, windows, cfg, directory, stats, fits=None):
    directory.mkdir(parents=True, exist_ok=True)
    source, device = windows.source, archive.device
    statistical = sum(v.size for part in (stats.bfre, stats.clock) for v in vars(part).values())
    shared = _count(model.trajectory) + statistical
    trained = sum(p.numel() for p in model.lifetime.parameters() if p.requires_grad)
    counts = {"A0": _count(archive.model) + _count(fusion), "A1-S": shared,
              model.variant: shared + _count(model.lifetime)}
    if isinstance(model, N4A3):
        counts[model.variant] -= _count(model.lifetime.hi_head)
    calibrating = windows.role == "calibration"
    calibration = defaultdict(list)
    bounds = quantile_indices(cfg.rul_quantiles_tuple)
    summaries, offset = [], 0
    for name, indices in windows.indices.items():
        old = DataLoader(source, batch_size=cfg.batch_size, sampler=indices)
        new = DataLoader(windows, batch_size=cfg.batch_size, sampler=range(offset, offset + len(indices)))
        offset += len(indices)
        state = {}
        buffers = {key: defaultdict(list) for key in counts}
        elapsed = defaultdict(float)
        errors = []

        def timed(key, forward):
            synchronize(device)
            start = perf_counter()
            result = forward()
            synchronize(device)
            elapsed[key] += (perf_counter() - start) * 1000.
            return result

        for raw, data in zip(old, new, strict=True):
            raw = move_batch_to_device(raw, device)
            data = move_batch_to_device(data, device)
            if any(sample != name for sample in raw["sample_id"]):
                raise ValueError("Mismatched devices in A0 and N4.")
            torch.testing.assert_close(raw["anchor_index"], data["anchor_index"], rtol=0, atol=0)
            torch.testing.assert_close(raw["rul_valid"].ravel().bool(), data["known"])
            torch.testing.assert_close(raw["rul"].ravel(), data["rul"].float(), rtol=1e-5, atol=1e-4)

            def archived_prediction():
                out = archive._forward_batch(raw, state)
                history, observed = observed_history(raw["x_enc"], source, raw["original_history"])
                out["forecast_mu"] = fusion(out["forecast_mu"], history, observed)
                return out

            a0 = timed("A0", archived_prediction)
            trajectory = timed("trajectory", lambda: model.trajectory(raw))
            for key, value in trajectory.items():
                torch.testing.assert_close(value, a0[key], rtol=1e-4, atol=1e-4)
            if fits is not None:
                error = trajectory["forecast_mu"] - raw["y_future"]
                errors.append(error[raw["future_observed"]].cpu().numpy())
            if not calibrating:
                a0.update(score_a0(a0, data))
            a0["rul_interval_raw"] = a0["rul_quantiles"][:, bounds]
            for variant in counts:
                if variant == "A0":
                    out = a0
                else:
                    out = timed(variant, lambda: model(data, statistical_only=variant == "A1-S"))
                    out.update(trajectory)
                    if not calibrating:
                        out.update(model.scores(out, data))
                for key in ("anchor_index", "anchor_time_h"):
                    buffers[variant][key].append(raw[key].cpu().numpy())
                for key in ("rul", "known"):
                    buffers[variant][key].append(data[key].cpu().numpy())
                for key in ("forecast_mu", "forecast_logvar", "rul_mu", "rul_logvar", "rul_variance",
                            "rul_quantiles", "rul_interval_raw", "failure_cdf", "failure_pmf", "survival",
                            "hazard", "pit", "crps_h", "nll", "weights", "a", "c", "gate_penalty",
                            "weibull_shape", "weibull_scale_h"):
                    if key in out:
                        buffers[variant][key].append(out[key].cpu().numpy())
            del a0, out

        if fits is not None:
            error = np.concatenate(errors).astype(float)
            trajectory_metrics = dict(trajectory_rmse=np.sqrt(np.mean(error**2)), trajectory_mae=np.mean(abs(error)))
        for variant, buffer in buffers.items():
            pred = {key: np.concatenate(values) for key, values in buffer.items()}
            if not all(np.isfinite(v).all() for v in pred.values()):
                raise FloatingPointError(f"{name} {variant}: non-finite predictions or scores.")
            if calibrating:
                sample = {key: pred[key] for key in ("anchor_index", "rul", "known", "rul_quantiles")}
                if isinstance(model, N4A2C) and variant == model.variant:
                    sample.update(a=pred["a"], c=pred["c"])
                calibration[variant].append(sample)
                np.savez_compressed(directory / f"{name}_{variant}.npz", **sample)
                continue
            if fits is not None:
                expansion = fits[variant]["rul_offset_h"]
                pred["rul_interval_calibrated"] = expand_rul_interval(pred["rul_interval_raw"], expansion)
            np.savez_compressed(directory / f"{name}_{variant}.npz", **pred)
            latency = elapsed[variant] / len(indices)
            if variant != "A0":
                latency += windows.statistics_ms[name] + elapsed["trajectory"] / len(indices)
            row = device_metrics(name, variant, pred, cfg, counts[variant],
                                 trained if variant == model.variant else 0, latency)
            if fits is not None:
                row.update(trajectory_metrics, rul_offset_h=expansion, **rul_metrics(pred))
                if isinstance(model, N4A2C):
                    row["abs_bias_h"] = abs(row["bias_h"])
                if isinstance(model, N4A3) and variant == model.variant:
                    row.update(correction_metrics(pred))
            summaries.append(row)
        print(f"{directory.name} {name}: {len(indices)} matched anchors", flush=True)
    if calibrating:
        return fit_cqr(calibration, cfg.rul_quantiles_tuple)
    comparison(summaries, directory)


def replot_experiment(root, directory):
    """Read the recorded configuration and original data without loading any weights."""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    saved = json.loads((directory / "A0" / "split_info.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**config["seed_config"])
    cfg.feature_dir = str(root / cfg.feature_dir)
    _, val, test, split = build_dataloaders(cfg)
    for key in ("device_split", "feature_export_id"):
        if split[key] != saved[key]:
            raise ValueError(f"Cannot replot: {key} differs from the original run.")
    plot_run(directory, cfg, val.dataset, test.dataset, config.get("variant", "A1"))


def run_experiment(root, directory, seed, device, smoke, settings, command, *, model_class=N4A1, log_every=1,
                   selected=None):
    name = f"seed_{seed}"
    original = json.loads((root / "configs" / f"{name}.json").read_text(encoding="utf-8"))
    feature_dir = root / original["feature_dir"]
    required = (feature_dir / "device_split.json", root / "weights" / f"{name}.pt",
                root / "weights" / f"{name}_time.pt")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Copy the matching data and N3-A3 weights before training:\n"
                                + "\n".join(missing))
    manifest = json.loads((feature_dir / "device_split.json").read_text(encoding="utf-8"))
    fractions = manifest["precursor_threshold_fractions"]
    cfg = SimpleNamespace(**(original | settings))
    if smoke:
        cfg.epochs = 1
    schema = LifetimeSchema(tuple(cfg.candidates), tuple(cfg.failure_criteria))
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(seed=seed, n4=settings, seed_config=original.copy(), smoke=smoke,
                  device=device, epochs=cfg.epochs, fractions=fractions)
    (directory / "command.txt").write_text(command + "\n", encoding="utf-8")
    original.update(feature_dir=str(feature_dir), output_dir=str(directory / "A0"),
                    train=False, device=device, use_tqdm=False)
    archive = ExpRetNet(SimpleNamespace(**original))
    fusion = archive.load_archive(root / "weights", name)
    archive.model.requires_grad_(False)
    trajectory = FrozenTrajectory(archive.model, fusion, archive.train_loader.dataset)
    grid, edge_indices = integration_grid(cfg)
    set_seed(cfg.train_seed)
    model = model_class(trajectory, cfg, grid, edge_indices).to(archive.device)
    if selected is not None:
        saved = torch.load(directory / "lifetime.pt", map_location=archive.device, weights_only=True)
        if saved["seed"] != seed or saved["epoch"] != selected["best_epoch"] or saved["trial"] != selected["trial"]:
            raise ValueError("Selected split, trial or epoch differs from the lifetime checkpoint.")
        model.lifetime.load_state_dict(saved["state_dict"])
        model.variant = selected["variant"]
        model.eval()
        # Keep the archived trajectory's evaluation batch size across all searches.
        cfg.batch_size = original["batch_size"]
        config.update(trial=selected["trial"], evaluation_batch_size=cfg.batch_size)
    use_cqr = isinstance(model, (N4A2B, N4A2C))
    if use_cqr:
        config["variant"] = model.variant
        split = archive.split_info["device_split"]
        loader = archive.calibration_loader
        check_calibration_devices(split, [] if loader is None else [d.sample_id for d in loader.dataset.devices])
    save_json(directory / "config.json", config)
    cache = directory / "cache"
    if selected is None:
        print(f"{name}: fitting statistical models on training devices", flush=True)
    folds = fit_folds(archive.train_loader.dataset, schema, fractions, cache, reuse=selected is not None)
    if selected is None:
        np.savez(cache / "grid.npz", grid=grid, edge_indices=edge_indices)

    def windows(role):
        dataset = getattr(archive, role + "_loader").dataset
        return LifetimeWindows(dataset, role, cfg, schema, fractions, folds, grid, cache / role,
                               quick=smoke == "quick", beta_cache=not use_cqr, reuse=selected is not None)

    if selected is None:
        train, val = windows("train"), windows("val")
        print(f"Training on {len(train)} anchors, validating on {len(val)}", flush=True)
        train_n4_lifetime(model, train, val, cfg, directory, log_every=log_every)
    else:
        val = windows("val")
    fits = None
    if use_cqr:
        fits = evaluate(archive, fusion, model, windows("calibration"), cfg, directory / "calibration", folds[None])
        save_json(directory / "interval_calibration.json", dict(
            calibration_devices=split["calibration"], feature_export_id=archive.split_info["feature_export_id"],
            rul_quantile_levels=cfg.rul_quantiles_tuple, method="Expansion-only window CQR", fit=fits))
    evaluate(archive, fusion, model, val, cfg, directory / "val", folds[None], fits)
    evaluate(archive, fusion, model, windows("test"), cfg, directory / "test", folds[None], fits)
    plot_run(directory, cfg, archive.val_loader.dataset, archive.test_loader.dataset, model.variant)
    print(f"Completed {name} in {directory}", flush=True)
