"""N4-A1 training and matched-anchor evaluation with the archived A0."""
import json
from collections import defaultdict
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from retention_moe.analysis.n4_a1 import comparison, device_metrics, score_a0
from retention_moe.analysis.retnet_performance import synchronize
from retention_moe.cfp_hi.schema import LifetimeSchema
from retention_moe.data.n4_a1 import LifetimeWindows, fit_folds, integration_grid
from retention_moe.data.retnet_dataset import build_dataloaders
from retention_moe.experiments.exp_retnet import ExpRetNet
from retention_moe.models.retnet.adaptation import observed_history
from retention_moe.models.retnet.model import FrozenTrajectory, N4A1
from retention_moe.models.shared.rul_cdf import distribution_scores
from retention_moe.training.optimization import move_batch_to_device, save_json, set_seed
from retention_moe.training.taskwise import train_n4_lifetime
from retention_moe.visualization.n4_a1 import plot_run


def _count(module):
    return sum(p.numel() for p in module.parameters())


@torch.no_grad()
def evaluate(archive, fusion, model, windows, cfg, directory, stats):
    directory.mkdir(parents=True, exist_ok=True)
    source, device = windows.source, archive.device
    statistical = sum(v.size for part in (stats.bfre, stats.clock) for v in vars(part).values())
    shared = _count(model.trajectory) + statistical
    trained = _count(model.lifetime)
    counts = {"A0": _count(archive.model) + _count(fusion), "A1-S": shared, "A1": shared + trained}
    summaries, offset = [], 0
    for name, indices in windows.indices.items():
        old = DataLoader(source, batch_size=cfg.batch_size, sampler=indices)
        new = DataLoader(windows, batch_size=cfg.batch_size, sampler=range(offset, offset + len(indices)))
        offset += len(indices)
        state = {}
        buffers = {key: defaultdict(list) for key in counts}
        elapsed = defaultdict(float)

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
                raise ValueError("Mismatched devices in A0 and N4-A1.")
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
            a0.update(score_a0(a0, data))
            a0["rul_interval_raw"] = a0["rul_quantiles"][:, [0, -1]]
            for variant in counts:
                if variant == "A0":
                    out = a0
                else:
                    out = timed(variant, lambda: model(data, statistical_only=variant == "A1-S"))
                    out.update(trajectory)
                    out.update(distribution_scores(out["weights"], data))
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

        for variant, buffer in buffers.items():
            pred = {key: np.concatenate(values) for key, values in buffer.items()}
            if not all(np.isfinite(v).all() for v in pred.values()):
                raise FloatingPointError(f"{name} {variant}: non-finite predictions or scores.")
            np.savez_compressed(directory / f"{name}_{variant}.npz", **pred)
            latency = elapsed[variant] / len(indices)
            if variant != "A0":
                latency += windows.statistics_ms[name] + elapsed["trajectory"] / len(indices)
            summaries.append(device_metrics(name, variant, pred, cfg, counts[variant],
                                             trained if variant == "A1" else 0, latency))
        print(f"{directory.name} {name}: {len(indices)} matched anchors", flush=True)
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
    plot_run(directory, cfg, val.dataset, test.dataset)


def run_experiment(root, directory, seed, device, smoke, settings, command):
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
    save_json(directory / "config.json", dict(seed=seed, n4=settings, seed_config=original,
                                              smoke=smoke, device=device, epochs=cfg.epochs, fractions=fractions))
    (directory / "command.txt").write_text(command + "\n", encoding="utf-8")
    original.update(feature_dir=str(feature_dir), output_dir=str(directory / "A0"),
                    train=False, device=device, use_tqdm=False)
    archive = ExpRetNet(SimpleNamespace(**original))
    fusion = archive.load_archive(root / "weights", name)
    archive.model.requires_grad_(False)
    trajectory = FrozenTrajectory(archive.model, fusion, archive.train_loader.dataset)
    grid, edge_indices = integration_grid(cfg)
    set_seed(cfg.train_seed)
    model = N4A1(trajectory, cfg, grid, edge_indices).to(archive.device)
    cache = directory / "cache"
    print(f"{name}: fitting statistical models on training devices", flush=True)
    folds = fit_folds(archive.train_loader.dataset, schema, fractions, cache)
    np.savez(cache / "grid.npz", grid=grid, edge_indices=edge_indices)

    def windows(role):
        dataset = getattr(archive, role + "_loader").dataset
        return LifetimeWindows(dataset, role, cfg, schema, fractions, folds, grid, cache / role,
                               quick=smoke == "quick")

    train, val = windows("train"), windows("val")
    print(f"Training on {len(train)} anchors, validating on {len(val)}", flush=True)
    train_n4_lifetime(model, train, val, cfg, directory)
    evaluate(archive, fusion, model, val, cfg, directory / "val", folds[None])
    evaluate(archive, fusion, model, windows("test"), cfg, directory / "test", folds[None])
    plot_run(directory, cfg, archive.val_loader.dataset, archive.test_loader.dataset)
    print(f"Completed {name} in {directory}", flush=True)
