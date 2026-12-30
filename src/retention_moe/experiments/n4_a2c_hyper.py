"""Independent, resumable multi-objective studies for the N4-A2C lifetime branch."""
import json
import shutil
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import optuna
import torch
from optuna.trial import TrialState
from torch.utils.data import DataLoader

from retention_moe.analysis.n4_a2c_hyper import INTERRUPTED, OBJECTIVES, VARIANT, export_trials, validation_metrics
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


def search_plan(root, seed, smoke):
    configs = root / "configs"
    original = _read(configs / f"seed_{seed}.json")
    settings = _read(configs / "n4_a2c.json")
    hyper = _read(configs / "n4_a2c_hyper.json")
    if smoke:
        settings["epochs"] = 1
        hyper["trials"] = 2
    manifest = _read(root / original["feature_dir"] / "device_split.json")
    split = manifest["device_split"]
    names = [name for role in ("train", "val", "calibration", "test") for name in split[role]]
    if original["seed"] != seed or split != make_device_split(names, SimpleNamespace(**original)):
        raise ValueError(f"Unexpected split for seed {seed}.")
    return dict(seed=seed, smoke=smoke, seed_config=original, n4=settings, hyper=hyper, split=split,
                export_id=manifest["feature_export_id"], fractions=manifest["precursor_threshold_fractions"],
                time_scale=manifest.get("time_scale"))


def search_windows(root, directory, plan):
    cfg = SimpleNamespace(**(plan["seed_config"] | plan["n4"]))
    schema = LifetimeSchema(tuple(cfg.candidates), tuple(cfg.failure_criteria))
    cache = directory / "cache"

    def source(role):
        devices = []
        for name in plan["split"][role]:
            path = root / cfg.feature_dir / f"{name}_hi_prior.npz"
            device = load_device_npz(path, expected_export_id=plan["export_id"])
            if device.sample_id != name or device.split_role != role:
                raise ValueError(f"{path}: unexpected {role} device.")
            devices.append(device)
        return RetNetWindowDataset(devices, cfg.seq_len, cfg.label_len, cfg.pred_len,
                                   stride=window_stride(vars(cfg), role), time_norm_h=cfg.time_norm_h,
                                   token_gap_norm_h=plan["time_scale"])

    train, val = source("train"), source("val")
    folds = fit_folds(train, schema, plan["fractions"], cache, reuse=True)
    grid, edges = integration_grid(cfg)
    if not (cache / "grid.npz").exists():
        np.savez(cache / "grid.npz", grid=grid, edge_indices=edges)

    def windows(dataset, role):
        return LifetimeWindows(dataset, role, cfg, schema, plan["fractions"], folds, grid, cache / role,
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
        cfg = SimpleNamespace(**(plan["seed_config"] | _settings(plan, hyper["first_trial"] | largest, size)))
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
    for path in (directory / "trials").glob("trial_*/lifetime.pt"):
        if path.parent not in retained:
            path.unlink()


def _train_trial(trial, folder, plan, train, val, device, micro_batch, log_every):
    params = suggest(trial, plan["hyper"])
    cfg = SimpleNamespace(**(plan["seed_config"] | _settings(plan, params, micro_batch)))
    model = _lifetime(cfg, device)
    train_n4_lifetime(model, train, val, cfg, folder, log_every=log_every, tune=True)
    return validation_metrics(model, val, cfg)


def _record_epochs(trial, folder):
    log = _read(folder / "training.json")
    trial.set_user_attr("best_epoch", log["best_epoch"])
    trial.set_user_attr("epochs", len(log["history"]))
    if log["best_epoch"]:
        best = log["history"][log["best_epoch"] - 1]
        trial.set_user_attr("val_loss", best["val"]["loss"])


def _progress(study, trial, seed, budget, count):
    finished = [t for t in study.trials if t.state.is_finished()]
    seconds = trial.duration.total_seconds()
    eta = (budget - len(finished)) * sum(t.duration.total_seconds() for t in finished) / len(finished)
    info = trial.user_attrs
    mae, crps = trial.values or (float("nan"), float("nan"))
    reason = info.get("failure", INTERRUPTED if trial.state == TrialState.FAIL else "")
    print(f"seed={seed} {len(finished)}/{budget} trial={trial.number} {trial.state.name} "
          f"best/epochs={info.get('best_epoch', 0)}/{info.get('epochs', 0)} "
          f"MAE={mae:.4f} CRPS={crps:.4f} Pareto={count} time={seconds:.1f}s "
          f"ETA={timedelta(seconds=round(eta))} {reason}".rstrip(), flush=True)


def run_trial(study, directory, plan, train, val, device, micro_batch, log_every):
    trial = study.ask()
    folder = _folder(directory, trial.number)
    save_json(folder / "training.json", dict(best_epoch=0, history=[]))
    interrupted = False
    try:
        metrics = _train_trial(trial, folder, plan, train, val, device, micro_batch, log_every)
    except (ValueError, RuntimeError, ArithmeticError, KeyboardInterrupt) as exc:
        trial.set_user_attr("failure", f"{type(exc).__name__}: {' '.join(str(exc).splitlines())}")
        interrupted = isinstance(exc, KeyboardInterrupt)
        metrics = None
    _record_epochs(trial, folder)
    if metrics is None:
        result = study.tell(trial, state=TrialState.FAIL)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    else:
        for key, value in metrics.items():
            trial.set_user_attr(key, value)
        result = study.tell(trial, [metrics[k] for k in OBJECTIVES])
    front = {t.number for t in study.best_trials}
    clean_weights(directory, front)
    _progress(study, result, plan["seed"], plan["hyper"]["trials"], len(front))
    if interrupted:
        raise KeyboardInterrupt


def _lock_selection(directory, plan, trial):
    folder = _folder(directory, trial.number)
    size = _read(directory / "preflight.json")["micro_batch_size"]
    settings = _settings(plan, trial.params, size)
    saved = torch.load(folder / "lifetime.pt", map_location="cpu", weights_only=True)
    torch.save(dict(saved, trial=trial.number), directory / "lifetime.pt")
    saved = torch.load(directory / "lifetime.pt", map_location="cpu", weights_only=True)
    cfg = SimpleNamespace(**(plan["seed_config"] | settings))
    _lifetime(cfg, "cpu").lifetime.load_state_dict(saved["state_dict"])
    if saved["epoch"] != trial.user_attrs["best_epoch"]:
        raise ValueError("Selected epoch and checkpoint differ.")
    shutil.copyfile(folder / "training.json", directory / "training.json")
    selected = dict(seed=plan["seed"], variant=VARIANT, trial=trial.number, params=trial.params,
                    n4=settings, **trial.user_attrs)
    pending = directory / "selected.tmp"
    save_json(pending, selected)
    pending.replace(directory / "selected.json")
    clean_weights(directory, set())
    print(f"seed={plan['seed']} selected trial={trial.number} epoch={saved['epoch']}", flush=True)
    return selected


def search(root, directory, plan, device, log_every=0, max_trials=None):
    """The caller holds the seed lock, so outstanding RUNNING trials were interrupted."""
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    seed, hyper = plan["seed"], plan["hyper"]
    budget = hyper["trials"]
    study = optuna.create_study(study_name=f"N4-{VARIANT}-seed_{seed}", load_if_exists=True,
                                storage=f"sqlite:///{(directory / 'study.sqlite3').as_posix()}",
                                directions=["minimize", "minimize"], pruner=optuna.pruners.NopPruner())
    for t in study.get_trials(states=(TrialState.RUNNING,)):
        result = study.tell(t.number, state=TrialState.FAIL)
        _progress(study, result, seed, budget, len(study.best_trials))
    clean_weights(directory, {t.number for t in study.best_trials})
    done = sum(t.state.is_finished() for t in study.trials)
    if done < budget:
        train, val = search_windows(root, directory, plan)
        size = preflight(directory, train, plan, device)
        if not study.trials:
            study.enqueue_trial(hyper["first_trial"])
        for index in range(done, min(budget, done + (max_trials or budget))):
            # Key the sampler stream to the split and trial so SQLite restarts do not replay startup draws.
            study.sampler = optuna.samplers.TPESampler(seed=seed * 1000 + index,
                                                       n_startup_trials=hyper["startup_trials"])
            run_trial(study, directory, plan, train, val, device, size, log_every)
            done += 1
    winner = export_trials(directory, study, locked=done == budget)
    if done < budget:
        return None
    if winner is None:
        raise RuntimeError("No successful trials. See trials.csv for failure reasons.")
    return _lock_selection(directory, plan, study.trials[winner])
