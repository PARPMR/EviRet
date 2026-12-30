"""One multi-objective study, with separate N4-A2C fits for each device split."""
import json
import shutil
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import optuna
import torch
from optuna.trial import TrialState
from torch.utils.data import DataLoader

from retention_moe.analysis.n4_a2c_hyper import (
    INTERRUPTED, OBJECTIVES, VARIANT, export_trials, validation_metrics,
)
from retention_moe.cfp_hi.schema import LifetimeSchema
from retention_moe.configuration import window_stride
from retention_moe.data.device_split import make_device_split
from retention_moe.data.n4_a1 import LifetimeWindows, fit_folds, integration_grid
from retention_moe.data.retnet_dataset import RetNetWindowDataset, load_device_npz
from retention_moe.models.retnet.model import N4A2C
from retention_moe.training.losses import n4_objective
from retention_moe.training.optimization import move_batch_to_device, save_json, set_seed
from retention_moe.training.taskwise import train_n4_lifetime


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _split_plan(root, seed):
    original = _read(root / "configs" / f"seed_{seed}.json")
    manifest = _read(root / original["feature_dir"] / "device_split.json")
    split = manifest["device_split"]
    names = [name for role in ("train", "val", "calibration", "test") for name in split[role]]
    if original["seed"] != seed or split != make_device_split(names, SimpleNamespace(**original)):
        raise ValueError(f"Unexpected split for seed {seed}.")
    return dict(seed=seed, seed_config=original, split=split,
                export_id=manifest["feature_export_id"], fractions=manifest["precursor_threshold_fractions"],
                time_scale=manifest.get("time_scale"))


def search_plan(root, seeds, smoke):
    settings = _read(root / "configs" / "n4_a2c.json")
    hyper = _read(root / "configs" / "n4_a2c_hyper.json")
    if smoke:
        settings["epochs"] = 1
        hyper["trials"] = 2
        seeds = (42,)
    return dict(smoke=smoke, n4=settings, hyper=hyper, splits=[_split_plan(root, seed) for seed in seeds])


def search_windows(root, directory, plan, group):
    cfg = SimpleNamespace(**(group["seed_config"] | plan["n4"]))
    schema = LifetimeSchema(tuple(cfg.candidates), tuple(cfg.failure_criteria))
    cache = directory / f"seed_{group['seed']}" / "cache"

    def source(role):
        devices = []
        for name in group["split"][role]:
            path = root / cfg.feature_dir / f"{name}_hi_prior.npz"
            device = load_device_npz(path, expected_export_id=group["export_id"])
            if device.sample_id != name or device.split_role != role:
                raise ValueError(f"{path}: unexpected {role} device.")
            devices.append(device)
        return RetNetWindowDataset(devices, cfg.seq_len, cfg.label_len, cfg.pred_len,
                                   stride=window_stride(vars(cfg), role), time_norm_h=cfg.time_norm_h,
                                   token_gap_norm_h=group["time_scale"])

    train, val = source("train"), source("val")
    folds = fit_folds(train, schema, group["fractions"], cache, reuse=True)
    grid, edges = integration_grid(cfg)
    if not (cache / "grid.npz").exists():
        np.savez(cache / "grid.npz", grid=grid, edge_indices=edges)

    def windows(dataset, role):
        return LifetimeWindows(dataset, role, cfg, schema, group["fractions"], folds, grid, cache / role,
                               quick=plan["smoke"], beta_cache=False, reuse=True)

    return windows(train, "train"), windows(val, "val")


def suggest(trial, hyper):
    params = {key: trial.suggest_categorical(key, values) for key, values in hyper["space"].items()}
    if params["lr_scheduler"] == "plateau":
        params["lr_patience"] = trial.suggest_int("lr_patience", *hyper["plateau_patience"])
    return params


def _settings(plan, params, micro_batch):
    return plan["n4"] | params | dict(d_ff=2 * params["d_model"], micro_batch_size=micro_batch,
                                      min_lr=params["lr"] * .01)


def _lifetime(cfg, device):
    # LifetimeWindows contains no trajectory inputs. The archive is only opened after selection.
    set_seed(cfg.train_seed)
    return N4A2C(torch.nn.Identity(), cfg, *integration_grid(cfg)).to(device)


def _probe_batch(train, cfg, device, size):
    model = _lifetime(cfg, device)
    optimizer = torch.optim.AdamW(model.lifetime.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    indices = [i % len(train) for i in range(size)]
    batch = move_batch_to_device(next(iter(DataLoader(train, size, sampler=indices))), device)
    out = model(batch, summarize=False)
    parts = n4_objective(out, batch, model.scores(out, batch), cfg.correction_l2)
    parts["loss"].backward()
    optimizer.step()
    torch.cuda.synchronize(device)


def preflight(directory, train, plan, device):
    """Measure the largest network before sampling, keeping the optimizer batch unchanged."""
    path = directory / "preflight.json"
    if path.exists():
        return _read(path)["micro_batch_size"]
    hyper = plan["hyper"]
    largest = {k: max(hyper["space"][k]) for k in ("d_model", "e_layers", "batch_size", "dropout")}
    size = largest["batch_size"]
    report = dict(device=device, **largest)
    if device.startswith("cuda"):
        settings = _settings(plan, hyper["first_trial"] | largest, size)
        cfg = SimpleNamespace(**(plan["splits"][0]["seed_config"] | settings))
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        report.update(free_bytes=free, total_bytes=total, gpu=torch.cuda.get_device_name(device))
        # Avoid paging on small GPUs. Start with one window and test the largest projected fit.
        def probe(n):
            torch.cuda.reset_peak_memory_stats(device)
            _probe_batch(train, cfg, device, n)
            return torch.cuda.max_memory_allocated(device)

        peak = probe(1)
        while size > 1 and size * peak > .9 * free:
            size //= 2
        while size > 1:
            try:
                peak = probe(size)
                break
            except torch.cuda.OutOfMemoryError:
                size //= 2
        torch.cuda.empty_cache()
        report.update(peak_bytes=peak)
        print(f"CUDA preflight: {largest['d_model']} x {largest['e_layers']}, "
              f"micro-batch={size}, peak={peak / 2**20:.0f} MiB", flush=True)
    save_json(path, dict(report, micro_batch_size=size))
    return size


def _folder(directory, number):
    return directory / "trials" / f"trial_{number:03d}"


def clean_weights(directory, keep):
    retained = {_folder(directory, number) for number in keep}
    for path in (directory / "trials").glob("trial_*/seed_*/lifetime.pt"):
        if path.parent.parent not in retained:
            path.unlink()


def _train_seed(cfg, folder, train, val, device, log_every):
    model = _lifetime(cfg, device)
    train_n4_lifetime(model, train, val, cfg, folder, log_every=log_every, tune=True)
    return validation_metrics(model, val, cfg)


def _epochs(folder):
    log = _read(folder / "training.json")
    info = dict(best_epoch=log["best_epoch"], epochs=len(log["history"]))
    if log["best_epoch"]:
        best = log["history"][log["best_epoch"] - 1]
        info["val_loss"] = best["val"]["loss"]
    return info


def _progress(study, trial, budget, count):
    finished = [t for t in study.trials if t.state.is_finished()]
    seconds = trial.duration.total_seconds()
    eta = (budget - len(finished)) * sum(t.duration.total_seconds() for t in finished) / len(finished)
    info = trial.user_attrs
    epochs = " ".join(f"{seed}={row['best_epoch']}/{row['epochs']}"
                      for seed, row in info.get("per_seed", {}).items())
    mae, crps = trial.values or (float("nan"), float("nan"))
    reason = info.get("failure", INTERRUPTED if trial.state == TrialState.FAIL else "")
    print(f"{len(finished)}/{budget} trial={trial.number} {trial.state.name} "
          f"seed(best/epochs) {epochs} mean_MAE={mae:.4f} mean_CRPS={crps:.4f} "
          f"Pareto={count} time={seconds:.1f}s ETA={timedelta(seconds=round(eta))} {reason}".rstrip(),
          flush=True)


def _complete_trial(study, trial, per_seed):
    """Give each split equal weight regardless of its validation window count."""
    values = np.array([[row[k] for k in OBJECTIVES] for row in per_seed.values()])
    if len(values) > 1:
        for key, std in zip(OBJECTIVES, values.std(axis=0, ddof=1)):
            trial.set_user_attr(f"{key}_std", float(std))
    return study.tell(trial, values.mean(axis=0).tolist())


def run_trial(study, directory, plan, windows, device, micro_batch, log_every):
    trial = study.ask()
    params = suggest(trial, plan["hyper"])
    settings = _settings(plan, params, micro_batch)
    per_seed = {}
    interrupted = False
    for split in plan["splits"]:
        seed = split["seed"]
        cfg = SimpleNamespace(**(split["seed_config"] | settings))
        folder = _folder(directory, trial.number) / f"seed_{seed}"
        save_json(folder / "training.json", dict(best_epoch=0, history=[]))
        if log_every:
            print(f"trial={trial.number} seed={seed}", flush=True)
        try:
            metrics = _train_seed(cfg, folder, *windows[seed], device, log_every)
        except (ValueError, RuntimeError, ArithmeticError, KeyboardInterrupt) as exc:
            reason = f"seed={seed} {type(exc).__name__}: {' '.join(str(exc).splitlines())}"
            trial.set_user_attr("failure", reason)
            interrupted = isinstance(exc, KeyboardInterrupt)
            metrics = None
        per_seed[str(seed)] = _epochs(folder) | (metrics or {})
        trial.set_user_attr("per_seed", per_seed.copy())
        if metrics is None:
            result = study.tell(trial, state=TrialState.FAIL)
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            break
    else:
        result = _complete_trial(study, trial, per_seed)
    front = {t.number for t in study.best_trials}
    clean_weights(directory, front)
    _progress(study, result, plan["hyper"]["trials"], len(front))
    if interrupted:
        raise KeyboardInterrupt


def _lock_selection(directory, plan, trial):
    size = _read(directory / "preflight.json")["micro_batch_size"]
    settings = _settings(plan, trial.params, size)
    selected = dict(variant=VARIANT, trial=trial.number, params=trial.params, n4=settings,
                    **dict(zip(OBJECTIVES, trial.values)), **trial.user_attrs)
    for split in plan["splits"]:
        seed = split["seed"]
        folder = _folder(directory, trial.number) / f"seed_{seed}"
        target = directory / f"seed_{seed}"
        saved = torch.load(folder / "lifetime.pt", map_location="cpu", weights_only=True)
        torch.save(dict(saved, seed=seed, trial=trial.number), target / "lifetime.pt")
        saved = torch.load(target / "lifetime.pt", map_location="cpu", weights_only=True)
        cfg = SimpleNamespace(**(split["seed_config"] | settings))
        _lifetime(cfg, "cpu").lifetime.load_state_dict(saved["state_dict"])
        if saved["epoch"] != selected["per_seed"][str(seed)]["best_epoch"]:
            raise ValueError(f"seed={seed}: selected epoch and checkpoint differ.")
        shutil.copyfile(folder / "training.json", target / "training.json")
    # Commit the shared selection only after all five checkpoints have loaded successfully.
    pending = directory / "selected.tmp"
    save_json(pending, selected)
    pending.replace(directory / "selected.json")
    clean_weights(directory, set())
    print(f"Selected trial={trial.number} mean_MAE={trial.values[0]:.4f} mean_CRPS={trial.values[1]:.4f}",
          flush=True)
    return selected


def search(root, directory, plan, device, log_every=0, max_trials=None):
    """The caller holds the study lock, so outstanding RUNNING trials were interrupted."""
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    hyper = plan["hyper"]
    budget = hyper["trials"]
    study = optuna.create_study(study_name=f"N4-{VARIANT}-joint", load_if_exists=True,
                                storage=f"sqlite:///{(directory / 'study.sqlite3').as_posix()}",
                                directions=["minimize", "minimize"], pruner=optuna.pruners.NopPruner())
    for t in study.get_trials(states=(TrialState.RUNNING,)):
        result = study.tell(t.number, state=TrialState.FAIL)
        _progress(study, result, budget, len(study.best_trials))
    clean_weights(directory, {t.number for t in study.best_trials})
    done = sum(t.state.is_finished() for t in study.trials)
    if done < budget:
        windows = {s["seed"]: search_windows(root, directory, plan, s) for s in plan["splits"]}
        first_train, _ = windows[plan["splits"][0]["seed"]]
        size = preflight(directory, first_train, plan, device)
        if not study.trials:
            study.enqueue_trial(hyper["first_trial"])
        for index in range(done, min(budget, done + (max_trials or budget))):
            # A stable stream per proposal avoids replaying startup draws after a restart.
            study.sampler = optuna.samplers.TPESampler(seed=hyper["sampler_seed"] * 1000 + index,
                                                       n_startup_trials=hyper["startup_trials"])
            run_trial(study, directory, plan, windows, device, size, log_every)
            done += 1
    winner = export_trials(directory, study, locked=done == budget)
    if done < budget:
        return None
    if winner is None:
        raise RuntimeError("No successful trials. See trials.csv for failure reasons.")
    return _lock_selection(directory, plan, study.trials[winner])
