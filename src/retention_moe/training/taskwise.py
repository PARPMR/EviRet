"""Task ownership, optimizer clocks, checkpoint selection and training diagnostics."""
from collections import defaultdict
from math import isfinite, log
from time import perf_counter

import numpy as np
import torch

from retention_moe.analysis.interval_calibration import interval_metrics, quantile_indices
from retention_moe.analysis.lifetime_revision import observed_weibull_crps
from retention_moe.configuration import read_config, window_stride
from retention_moe.data.retnet_dataset import FHMR_GAP_KEYS, RESIDUAL_FHMR_SCALES
from retention_moe.models.retnet.task_grouped import CA_DIAGNOSTIC_KEYS
from retention_moe.models.shared.weibull import survival_nll
from retention_moe.paths import artifact_directory
from retention_moe.training.dynamic_weighting import (
    ValidationWeights,
    controller_settings,
    validate_dynamic_weighting,
)
from retention_moe.training.hi import HIEpoch
from retention_moe.training.losses import n4_objective, weibull_training_loss
from retention_moe.training.optimization import (
    EarlyStopping, TaskOptimizer, build_scheduler, current_lr, move_batch_to_device, save_json, step_scheduler,
)
from retention_moe.training.shape_crps import ShapeCRPSWeights

PREFIXES = {
    "trajectory": ("encoder.", "decoder.", "output_heads.traj_", "grouped.local_embedding.",
                   "grouped.channel_id", "grouped.queries", "grouped.channel_projection.",
                   "grouped.variance_encoder.", "grouped.ca_global_to_local."),
    "location": ("global_encoder.", "grouped.global_embedding.", "grouped.temporal_embedding.",
                 "grouped.pool.", "grouped.scale_embedding.", "grouped.scale_fusion.",
                 "grouped.smooth_embedding.", "grouped.distance_embedding.",
                 "grouped.fhmr_gamma", "grouped.fhmr_residual_projection.", "grouped.fhmr_gate.", "grouped.ca_local_to_global.",
                 "output_heads.continuous_head."),
    "shape": ("output_heads.continuous_head.shape.", "grouped.shape_encoder."),
}
TASK_METRICS = {
    "trajectory": "observed_rmse",
    "location": "rul_device_mae_h",
    "shape": "raw_device_crps_h",
}
TASK_LOSSES = {
    "trajectory": ("lambda_traj", "traj", "w_traj"),
    "location": ("lambda_rul", "rul", "w_rul"),
    "shape": ("lambda_survival", "survival", "w_survival"),
}
JOINT_METRIC = "joint_normalized_rmse_mae"


def _owner(name):
    # The shape MLP is a child of the continuous lifetime head.
    for group in ("shape", "location", "trajectory"):
        if name.startswith(PREFIXES[group]):
            return group
    return None


def owner(name):
    group = _owner(name)
    if group is None:
        raise ValueError(f"No training task owns {name}")
    return group


def _search_scheduler(optimizer, cfg):
    if cfg.lr_scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=cfg.lr_patience, factor=0.5, threshold=0., min_lr=cfg.lr * .01)
    if cfg.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=cfg.lr * .01)


def train_n4_lifetime(model, train, val, cfg, directory, *, log_every=1, tune=False):
    """One optimizer for both corrections. Restore the best validation objective."""
    params = [p for p in model.lifetime.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _search_scheduler(optimizer, cfg) if tune else None
    if hasattr(cfg, "aux_variant"):
        # A3 tracks the same strict improvement in validation L_R as early stopping.
        scheduler = build_scheduler(optimizer, cfg, plateau_threshold=0.)
    generator = torch.Generator().manual_seed(cfg.train_seed)
    # The CUDA probe chooses a divisor of the logical batch size.
    size = min(cfg.batch_size, cfg.micro_batch_size) if tune else cfg.batch_size
    train_loader = torch.utils.data.DataLoader(train, size, shuffle=True, generator=generator)
    val_loader = torch.utils.data.DataLoader(val, size)
    checkpoint = directory / "lifetime.pt"

    def epoch(loader, training):
        model.train(training)
        hi = HIEpoch(model.lifetime, cfg) if training and hasattr(cfg, "aux_variant") else None
        totals = defaultdict(float)
        seen = 0
        for batch in loader:
            batch = move_batch_to_device(batch, model.grid.device)
            n = len(batch["history"])
            with torch.set_grad_enabled(training):
                if training and seen % cfg.batch_size == 0:
                    optimizer.zero_grad(set_to_none=True)
                    group_size = min(cfg.batch_size, len(loader.dataset) - seen)
                outputs = model(batch, summarize=False)
                parts = n4_objective(outputs, batch, model.scores(outputs, batch), getattr(cfg, "correction_l2", 0.))
                if not torch.isfinite(parts["loss"]):
                    raise FloatingPointError(f"Non-finite N4-{model.variant} loss.")
                seen += n
                if training:
                    if hi is None:
                        (parts["loss"] * (n / group_size)).backward()
                    else:
                        hi.backward(parts["loss"], outputs["q"], batch)
                    if seen % cfg.batch_size == 0 or seen == len(loader.dataset):
                        main = params if hi is None else hi.main
                        torch.nn.utils.clip_grad_norm_(main, cfg.grad_clip, error_if_nonfinite=True)
                        optimizer.step()
            for key, value in parts.items():
                totals[key] += value.item() * n / len(loader.dataset)
        if hi is not None:
            totals.update(hi.metrics())
        if tune and not training:
            totals["loss"] = totals["nll"] + totals["crps_h"] / 100.
        return dict(totals)

    best, best_epoch = float("inf"), 0
    history = []
    for step in range(1, cfg.epochs + 1):
        train_metrics = epoch(train_loader, True)
        val_metrics = epoch(val_loader, False)
        history.append(dict(epoch=step, lr=current_lr(optimizer), train=train_metrics, val=val_metrics))
        if val_metrics["loss"] < best:
            best, best_epoch = val_metrics["loss"], step
            torch.save(dict(epoch=step, state_dict=model.lifetime.state_dict()), checkpoint)
        pending = directory / "training.tmp"
        save_json(pending, dict(best_epoch=best_epoch, history=history))
        pending.replace(directory / "training.json")
        stop = step - best_epoch >= cfg.patience
        if log_every and (step == 1 or step % log_every == 0 or step == cfg.epochs or stop):
            print(f"Epoch {step}/{cfg.epochs} lr={optimizer.param_groups[0]['lr']:.3g} "
                  f"train={train_metrics['loss']:.5f} val={val_metrics['loss']:.5f} "
                  f"best={best_epoch} ({best:.5f})", flush=True)
        step_scheduler(scheduler, val_metrics["loss"])
        if stop:
            break
    saved = torch.load(checkpoint, map_location=model.grid.device, weights_only=True)
    model.lifetime.load_state_dict(saved["state_dict"])
    model.eval()


class TaskwiseTraining:
    def __init__(self, exp):
        self.exp = exp
        args = exp.args
        if not (args.lifetime_decoupled and args.rul_point_target == "dl_eol"):
            raise ValueError("Taskwise training requires the decoupled P6 Weibull head.")
        shared_paths = [flag for flag in ("task_fusion", "cross_task_expert", "health_injection") if getattr(args, flag)]
        if shared_paths:
            raise ValueError(f"Taskwise training requires disjoint gradient paths. Enabled: {', '.join(shared_paths)}")
        if not 0 <= args.shape_adapt_epochs <= 10 or args.weibull_cumhaz_cap <= 0:
            raise ValueError("Expected 0–10 adaptation epochs and a positive cumulative hazard cutoff.")
        self.groups = {name: {} for name in PREFIXES}
        seen = {}
        for name, param in exp.model.named_parameters(remove_duplicate=False):
            group = owner(name)
            if param in seen:
                if seen[param] != group:
                    raise ValueError(f"Shared parameter {name} belongs to {seen[param]} and {group}")
                continue
            self.groups[group][name] = param
            seen[param] = group
        if set(seen) != set(exp.model.parameters()) or not all(self.groups.values()):
            raise ValueError("Task ownership must cover every parameter and all three groups.")
        self.module_roots = []
        for name, module in exp.model.named_modules():
            group = _owner(name + ".")
            parent = _owner(name.rpartition(".")[0] + ".")
            if group is not None and group != parent:
                self.module_roots.append((group, module))
        self.optimizers = {}
        if getattr(args, "independent_task_optimization", False):
            self.optimizers = {group: TaskOptimizer(params.values(), args, len(exp.train_loader))
                               for group, params in self.groups.items()}
        self.stoppers = {k: EarlyStopping(args.patience, args.min_delta) for k in ("trajectory", "location")}
        self.epochs = {}
        self.stopped_epochs = {}
        self.path = exp.output_dir / "checkpoints"
        self.adapting = False
        self.cross_attention = getattr(args, "cross_attention", False)
        self.shared_encoder = getattr(args, "share_task_encoder", False)
        self.coupled = self.cross_attention or self.shared_encoder
        self.metric_epochs = self.epochs
        self.dynamic_loss = getattr(args, "dynamic_loss_weighting", False)
        self.dynamic_lr = getattr(args, "dynamic_lr_weighting", False)
        validate_dynamic_weighting(args)
        self.controller = (ValidationWeights(self.groups, controller_settings(args))
                           if self.dynamic_loss or self.dynamic_lr else None)
        self.record_weights = bool(self.controller or getattr(exp, "record_task_weights", False))
        shape_crps = getattr(args, "shape_crps_controller", None)
        self.shape_weights = None
        if shape_crps is not None:
            if not (self.dynamic_loss and self.dynamic_lr and self.optimizers
                    and args.device_balanced_lifetime_loss and not getattr(args, "weibull_crps_beta", 0.0)):
                raise ValueError("N3 requires the device-balanced D3 path without an additional CRPS loss.")
            self.shape_weights = ShapeCRPSWeights(shape_crps, self.groups["shape"].values())
        if self.cross_attention and not self.optimizers:
            raise ValueError("Cross-attention requires independent task optimizers.")
        if self.shared_encoder and self.optimizers:
            raise ValueError("A shared encoder requires a single optimizer.")
        if self.coupled:
            self.metric_epochs = {}
            self.joint_path = self.path / "best_joint_model.pt"
            self.joint_metrics = tuple(TASK_METRICS[g] for g in self.stoppers)
            self.joint_reference = self._load_joint_reference()
            self.best_joint_score = float("inf")

    def _load_joint_reference(self):
        baseline = getattr(self.exp.args, "cross_attention_baseline_dir", "")
        if not baseline:
            return None
        directory = artifact_directory(baseline)
        scores_path = directory / "taskwise_selection.json"
        split_path = directory / "split_info.json"
        if not scores_path.is_file() or not split_path.is_file():
            return None
        metrics = read_config(scores_path).get("final_validation", {})
        values = {metric: metrics.get(metric) for metric in self.joint_metrics}
        if any(value is None or not isfinite(value) or value <= 0 for value in values.values()):
            return None
        split = read_config(split_path)
        if any(split.get(key) != self.exp.split_info[key] for key in ("device_split", "feature_export_id")):
            raise ValueError("Cross-attention and its baseline must use the same split and CFP-HI export.")
        args_path = directory / "args.json"
        if args_path.is_file():
            saved = read_config(args_path)
            current = vars(self.exp.args)
            if (any(saved.get(key) != current[key] for key in ("seq_len", "pred_len"))
                    or window_stride(saved, "val") != window_stride(current, "val")):
                raise ValueError("Cross-attention and its baseline must score the same validation windows.")
        return dict(source="baseline_validation", run_dir=baseline, values=values)

    def active_groups(self):
        if self.adapting:
            return ("shape",)
        return tuple(group for group in self.groups if group not in self.stopped_epochs)

    def set_mode(self, train):
        self.exp.model.train(train and not self.adapting)
        if train:
            active = self.active_groups()
            # Traverse parents first so Shape can train inside the frozen lifetime head.
            for group, module in self.module_roots:
                module.train(group in active)
            for optimizer in self.optimizers.values():
                optimizer.begin_epoch()

    def loss_multipliers(self):
        return self.controller.multipliers if self.dynamic_loss and not self.adapting else None

    def _lr_multiplier(self, group):
        return self.controller.multipliers[group] if self.dynamic_lr and not self.adapting else 1.0

    def learning_rates(self):
        return {group: optimizer.lr() * self._lr_multiplier(group)
                for group, optimizer in self.optimizers.items()}

    def learning_rate_log(self):
        entries = []
        for group, optimizer in self.optimizers.items():
            lr = optimizer.last_update_lr
            if group in self.stopped_epochs:
                entries.append(f"{group}=frozen")
            elif lr is None:
                entries.append(f"{group}=no_updates")
            else:
                entries.append(f"{group}_lr_used={lr:.3e}")
        return " ".join(entries)

    def optimization_summary(self):
        return {group: optimizer.summary() for group, optimizer in self.optimizers.items()}

    def optimization_checkpoint(self):
        result = {
            "task_optimizer_states": {group: optimizer.state_dict() for group, optimizer in self.optimizers.items()},
            "stopped_epochs": self.stopped_epochs.copy(),
        }
        if self.controller:
            result["dynamic_weight_controller"] = self.controller.state_dict()
            result["dynamic_weight_stage"] = "shape" if self.adapting else "joint"
        if self.record_weights:
            result["task_learning_rates"] = {
                group: dict(base=opt.lr(), last_update_base=opt.last_update_base_lr,
                            last_update_effective=opt.last_update_lr) for group, opt in self.optimizers.items()
            }
        return result

    def zero_grad(self):
        for group in self.active_groups():
            self.optimizers[group].optimizer.zero_grad(set_to_none=True)

    def step(self):
        for group in self.active_groups():
            optimizer = self.optimizers[group]
            measure = self.record_weights and optimizer.executed_updates == optimizer.epoch_start_updates
            optimizer.step(lr_multiplier=self._lr_multiplier(group), measure_update=measure)

    def step_validation(self, parts):
        for group in self.active_groups():
            if group in self.optimizers:
                self.optimizers[group].step_validation(parts[TASK_METRICS[group]])

    def clip(self):
        result = {}
        active = self.active_groups()
        for group, params in self.groups.items():
            try:
                norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), self.exp.args.grad_clip,
                                                           error_if_nonfinite=True))
            except RuntimeError as error:
                raise RuntimeError(f"Gradient clipping failed for {group}: {error}") from error
            coefficient = min(1., self.exp.args.grad_clip / (norm + 1e-6))
            lr = (self.optimizers[group].lr() * self._lr_multiplier(group)
                  if self.optimizers else current_lr(self.exp.optimizer))
            result[group] = dict(before=norm, after=norm * coefficient, coefficient=coefficient,
                                 hit=float(coefficient < 1), lr=lr)
            if self.optimizers:
                result[group]["active"] = group in active
        return result

    def trace_train(self, parts, clipping, seconds):
        trace = self.exp.history.setdefault("dynamic_weights", [])
        epoch = self.exp.revision_epoch
        loss_weights = self.loss_multipliers() or {}
        current = self.controller.multipliers if self.controller and not self.adapting else {}
        active = self.active_groups()
        trace.append(dict(epoch=epoch, phase="shape" if self.adapting else "joint",
                          train_seconds=seconds, tasks={}))
        for group, (field, raw, weighted) in TASK_LOSSES.items():
            opt = self.optimizers[group]
            base = getattr(self.exp.args, field)
            clip = clipping.get(group, {})
            trace[-1]["tasks"][group] = dict(
                active=group in active, multiplier=current.get(group, 1.0),
                base_lambda=base, effective_lambda=base * loss_weights.get(group, 1.0),
                raw_loss=parts[raw], weighted_loss=parts[weighted],
                base_lr=opt.last_update_base_lr if opt.last_update_base_lr is not None else opt.lr(),
                effective_lr=opt.last_update_lr, updates=opt.executed_updates - opt.epoch_start_updates,
                update_l2=opt.sampled_update_norm, grad_norm_before=clip.get("before"),
                grad_norm_after=clip.get("after"), clip_fraction=clip.get("hit"),
            )

    def trace_val(self, parts, feedback=None):
        if not self.record_weights:
            return
        row = self.exp.history["dynamic_weights"][-1]
        feedback = feedback or {}
        active = self.active_groups()
        for group, values in row["tasks"].items():
            metric = TASK_METRICS[group]
            values.update(validation_metric=metric, validation_value=parts[metric],
                          validation_loss=parts[TASK_LOSSES[group][2]], active_next=group in active,
                          ema=None, rate=None, cap=None, safeguard="", next_multiplier=1.0)
            values.update(feedback.get(group, {}))

    def _save_best(self, group, epoch, score):
        groups = (group, "shape") if group == "location" else (group,)
        # Include running buffers and the Shape state that was evaluated with this Location.
        state = {key: value for key, value in self.exp.model.state_dict().items() if owner(key) in groups}
        snapshot = dict(epoch=epoch, score=score, state=state)
        if self.optimizers:
            snapshot["task_optimizer_states"] = {g: self.optimizers[g].state_dict() for g in groups}
        elif group == "location":
            snapshot["shape_optimizer"] = {key: self.exp.optimizer.state[p] for key, p in self.groups["shape"].items()}
        torch.save(snapshot, self.path / f"best_{group}.pt")

    def _load_best(self, group):
        return torch.load(self.path / f"best_{group}.pt", map_location="cpu" if self.optimizers else self.exp.device)

    def _stop_group(self, group, epoch):
        snapshot = self._load_best(group)
        weights = {key: value for key, value in snapshot["state"].items() if owner(key) == group}
        self.exp.model.load_state_dict(weights, strict=False)
        self.optimizers[group].load_state_dict(snapshot["task_optimizer_states"][group])
        for param in self.groups[group].values():
            param.requires_grad_(False)
            param.grad = None
        self.stopped_epochs[group] = epoch
        print(f"Epoch {epoch}: {group} frozen after restoring epoch {snapshot['epoch']} "
              f"(checkpoint LR {self.optimizers[group].lr():.3e}).")

    def _select_joint(self, epoch, parts):
        if self.joint_reference is None:
            values = {metric: parts[metric] for metric in self.joint_metrics}
            if any(value <= 0 for value in values.values()):
                raise ValueError("Joint selection requires positive validation RMSE and MAE references.")
            self.joint_reference = dict(source="first_validation", epoch=epoch, values=values)
        normalized = {metric: parts[metric] / self.joint_reference["values"][metric]
                      for metric in self.joint_metrics}
        self.joint_score = 0.5 * sum(normalized.values())
        if self.joint_score < self.best_joint_score:
            exp = self.exp
            optimization = (self.optimization_checkpoint() if self.optimizers
                            else {"optimizer_state_dict": exp.optimizer.state_dict()})
            torch.save(dict(model_state_dict=exp.model.state_dict(), epoch=epoch,
                            val_loss=parts.get("total"), selection_metric=JOINT_METRIC,
                            selection_score=self.joint_score, joint_reference=self.joint_reference,
                            args=vars(exp.args), device_split=exp.split_info["device_split"],
                            feature_export_id=exp.split_info["feature_export_id"],
                            **optimization), self.joint_path)
            self.best_joint_score = self.joint_score
            self.epochs.update(dict.fromkeys(self.stoppers, epoch))
        return dict(score=self.joint_score, normalized=normalized, best=self.best_joint_score,
                    best_epoch=self.epochs["location"])

    def select(self, epoch, parts):
        metrics = TASK_METRICS.values() if self.optimizers else (TASK_METRICS[g] for g in self.stoppers)
        for metric in metrics:
            if metric not in parts or not isfinite(parts[metric]):
                raise ValueError(f"Missing or non-finite validation {metric} at epoch {epoch}")
        if self.optimizers:
            self.step_validation(parts)
        for group, stopper in self.stoppers.items():
            if group in self.stopped_epochs:
                continue
            score = parts[TASK_METRICS[group]]
            if stopper.step(score):
                stopper.should_stop = False
                self.metric_epochs[group] = epoch
                if not self.coupled:
                    self._save_best(group, epoch, score)
            elif self.optimizers and stopper.should_stop and not self.coupled:
                self._stop_group(group, epoch)
        status = {
            group: dict(best_epoch=self.metric_epochs[group], best=stopper.best, stale_epochs=stopper.count,
                        patience_reached=stopper.should_stop)
            for group, stopper in self.stoppers.items()
        }
        if self.coupled:
            status["joint"] = self._select_joint(epoch, parts)
        status["raw_device_crps_h"] = parts["raw_device_crps_h"]
        if self.optimizers:
            status["stopped_epochs"] = self.stopped_epochs.copy()
            status["optimization"] = self.optimization_summary()
        self.exp.history.setdefault("task_selection", []).append(status)
        feedback = (self.controller.update(epoch, {g: parts[m] for g, m in TASK_METRICS.items()},
                                           self.active_groups()) if self.controller else None)
        self.trace_val(parts, feedback)
        return all(s.should_stop for s in self.stoppers.values())

    def _restore_joint_stage(self):
        exp = self.exp
        if self.coupled:
            checkpoint = torch.load(self.joint_path, map_location="cpu")
            exp.model.load_state_dict(checkpoint["model_state_dict"])
            if self.optimizers:
                for name, optimizer_state in checkpoint["task_optimizer_states"].items():
                    self.optimizers[name].load_state_dict(optimizer_state)
            else:
                exp.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            return
        state = exp.model.state_dict()
        for group in ("trajectory", "location"):
            snapshot = self._load_best(group)
            state.update(snapshot["state"])
            if self.optimizers:
                for name, optimizer_state in snapshot["task_optimizer_states"].items():
                    self.optimizers[name].load_state_dict(optimizer_state)
        exp.model.load_state_dict(state)
        if not self.optimizers:
            for name, p in self.groups["shape"].items():
                exp.optimizer.state[p] = snapshot["shape_optimizer"][name]

    def finalize(self, best_path):
        exp = self.exp
        started = perf_counter()
        joint_epochs = len(exp.history["task_selection"])
        self._restore_joint_stage()
        for optimizer in self.optimizers.values():
            optimizer.begin_epoch()
        if self.optimizers and exp.args.shape_adapt_epochs:
            print(f"Shape adaptation starts from joint epoch {self.epochs['location']} "
                  f"with restored LR {self.optimizers['shape'].lr():.3e}.")
        self.adapting = True
        if self.controller:
            self.controller.reset(self.active_groups())
        flags = {p: p.requires_grad for p in exp.model.parameters()}
        for group, params in self.groups.items():
            for p in params.values():
                p.requires_grad_(group == "shape" and flags[p])
                p.grad = None
        try:
            trace = []
            best = float("inf")
            for epoch in range(exp.args.shape_adapt_epochs + 1):
                exp.revision_epoch = f"shape_{epoch}"
                if epoch:
                    exp._run_one_epoch(exp.train_loader, train=True, sampling_epoch=joint_epochs + epoch)
                    exp.history.setdefault("shape_adaptation_train_performance", []).append(exp.last_pass)
                loss, parts = exp.evaluate(exp.val_loader)
                entry = {metric: parts[metric] for metric in TASK_METRICS.values()}
                score = entry[TASK_METRICS["shape"]]
                if not isfinite(score):
                    raise ValueError(f"Non-finite shape validation CRPS at adaptation epoch {epoch}")
                if self.optimizers:
                    if epoch:
                        self.step_validation(parts)
                    entry["optimization"] = self.optimization_summary()
                trace.append(entry)
                if epoch:
                    self.trace_val(parts)
                if score < best:
                    best = score
                    self.epochs["shape_adaptation"] = epoch
                    torch.save(dict(model_state_dict=exp.model.state_dict(), epoch=self.epochs["location"],
                                    source_epochs=self.epochs.copy(), val_loss=loss, selection_score=score,
                                    selection_metric="raw_device_crps_h", args=vars(exp.args),
                                    device_split=exp.split_info["device_split"],
                                    feature_export_id=exp.split_info["feature_export_id"],
                                    **(self.optimization_checkpoint() if self.optimizers else {})), best_path)
        finally:
            self.adapting = False
            for p, flag in flags.items():
                p.requires_grad_(flag)
        checkpoint = torch.load(best_path, map_location="cpu" if self.optimizers else exp.device)
        exp.model.load_state_dict(checkpoint["model_state_dict"])
        scheduler_report = dict(shared_scheduler=exp.args.lr_scheduler,
                                plateau_metric=exp.args.selection_metric if exp.args.lr_scheduler == "plateau" else None)
        if self.optimizers:
            for group, state in checkpoint["task_optimizer_states"].items():
                self.optimizers[group].load_state_dict(state)
            scheduler_report = dict(
                scheduler=exp.args.lr_scheduler,
                plateau_metrics={group: TASK_METRICS[group] for group, opt in self.optimizers.items() if opt.plateau},
                joint_epochs=joint_epochs, stopped_epochs=self.stopped_epochs,
                final_optimization=self.optimization_summary(),
                amp_enabled=False, nonfinite_gradient_policy="abort before all optimizer steps in the batch",
            )
        if self.coupled:
            scheduler_report["joint_selection"] = dict(
                metric=JOINT_METRIC, reference=self.joint_reference, score=self.best_joint_score,
                epoch=self.epochs["location"], checkpoint=self.joint_path.name,
                individual_best_epochs=self.metric_epochs,
            )
        if self.shared_encoder:
            scheduler_report["plateau_metric"] = JOINT_METRIC if exp.args.lr_scheduler == "plateau" else None
        exp.revision_epoch = "combined_final"
        _, final = exp.evaluate(exp.val_loader)
        save_json(exp.output_dir / "taskwise_selection.json", dict(
            source_epochs=self.epochs, shape_initial_epoch=self.epochs["location"], adaptation_validation=trace,
            final_validation=final, assembly_adaptation_validation_seconds=perf_counter() - started,
            **scheduler_report))


class EpochDiagnostics:
    def __init__(self, args):
        self.args = args
        self.bounds = quantile_indices(args.rul_quantiles_tuple)
        self.columns = defaultdict(list)
        self.worst = {}
        self.sse = self.count = 0
        self.clip_stats = defaultdict(list)
        self.missing = defaultdict(int)
        self.fhmr = defaultdict(list)
        self.cross_attention = defaultdict(list)

    @torch.no_grad()
    def record(self, i, out, batch, parts):
        mask = batch["future_observed"].bool()
        error = (out["forecast_mu"] - batch["y_future"])[mask]
        self.sse += float(error.double().square().sum())
        self.count += error.numel()
        def array(t):
            return t.detach().reshape(-1).cpu().numpy()
        if "fhmr_gamma" in out or "fhmr_alpha" in out:
            for key in ("fhmr_gamma", "fhmr_residual_ratio", "fhmr_alpha"):
                if key in out:
                    self.fhmr[key].append(array(out[key]))
            for key in ("fhmr_token_count", "fhmr_start_time_h", "fhmr_span_h", *FHMR_GAP_KEYS):
                self.fhmr[key].append(batch[key].detach().cpu().numpy())
        for key in CA_DIAGNOSTIC_KEYS:
            if key in out:
                self.cross_attention[key].append(array(out[key]))
        k, scale = out["weibull_shape"], out["weibull_scale_h"]
        y, known = batch["rul"], batch["rul_valid"]
        exact = survival_nll(out, y, known, exact=True, per_window=True)
        stable = weibull_training_loss(out, batch, self.args, per_window=True)
        rows = dict(device=np.asarray(batch["sample_id"]), anchor=array(batch["anchor_time_h"]),
                    true_rul=array(y), known=array(known).astype(bool), dl_eol=array(out["dl_eol_h"]),
                    corrected_eol=array(out["corrected_eol_h"]), final_rul=array(out["rul_mu"]),
                    shape=array(k), scale=array(scale), exact_nll=array(exact), stable_nll=array(stable),
                    log_h=array(k.double() * (y.reshape_as(k).double().clamp_min(1e-30).log() - scale.double().log())))
        if self.bounds is not None:
            lower, upper = out["rul_quantiles"][:, self.bounds].unbind(dim=1)
            rows.update(lower=array(lower), upper=array(upper))
        eligible = array(batch["lifetime_eligible"]).astype(bool) if "lifetime_eligible" in batch else np.ones(len(exact), bool)
        if "survival_weight" in batch:
            eligible = eligible & (array(batch["survival_weight"]) > 0)
        rows["eligible"] = eligible
        for key, val in rows.items():
            self.columns[key].append(val[eligible])
        ranked = {key: parts[key] for key in ("traj", "rul", "survival", "total")}
        if eligible.any():
            ranked["exact_nll"] = float(rows["exact_nll"][eligible].mean())
        for term, value in ranked.items():
            if term not in self.worst or value > self.worst[term]["loss"]:
                self.worst[term] = dict(batch=i, loss=value, windows=[
                    {key: (v[j].item() if np.isfinite(v[j]) else str(v[j])) if key != "device" else str(v[j])
                     for key, v in rows.items()} for j in range(len(exact))])

    def finish(self):
        c = {k: np.concatenate(v) for k, v in self.columns.items()}
        k, scale, y = c["shape"], c["scale"], c["true_rul"]
        known = c["known"]
        floor = c["corrected_eol"] <= c["anchor"]
        crps = observed_weibull_crps(y[known], c["final_rul"][known], k[known], scale[known])
        ids = c["device"][known]
        scores = [crps[ids == d].mean() for d in np.unique(ids)]
        exact = c["exact_nll"]
        metrics = dict(observed_rmse=float(np.sqrt(self.sse/self.count)) if self.count else float("nan"),
                       raw_device_crps_h=float(np.mean(scores)) if scores else float("nan"),
                       corrected_at_or_before_anchor_count=int(floor.sum()), lifetime_windows=len(k),
                       exact_nll_overflow_count=int((~np.isfinite(exact)).sum()))
        if self.bounds is not None:
            interval = interval_metrics(y, c["lower"], c["upper"], known, 0.2)
            metrics.update(raw_80_coverage=interval["coverage"], raw_80_width_h=interval["mean_width"])
        if len(k):
            metrics.update(weibull_exact_nll=float((exact / len(exact)).sum()) if np.isfinite(exact).all() else None, stable_nll=float(c["stable_nll"].mean()),
                           weibull_tail_component_fraction=float(np.mean(c["log_h"] > log(self.args.weibull_cumhaz_cap))),
                           shape_low_rate=float(np.mean(k <= .601)), shape_high_rate=float(np.mean(k >= 5.999)),
                           corrected_at_or_before_anchor_rate=float(floor.mean()))
            for name in ("shape", "scale"):
                for q in (5, 50, 95):
                    metrics[f"{name}_p{q}"] = float(np.percentile(c[name], q))
        details = dict(worst_batches=self.worst, floor_known_true_rul_h=y[floor & known].tolist(),
                       batches_without_gradient=dict(self.missing),
                       clipping={g: {key: float(np.mean([row[key] for row in vals])) for key in vals[0]}
                                 for g, vals in self.clip_stats.items()})
        if self.fhmr:
            fhmr = {key: np.concatenate(batches, axis=0) for key, batches in self.fhmr.items()}
            if "fhmr_alpha" in fhmr:
                alpha = fhmr.pop("fhmr_alpha")
                metrics.update(fhmr_alpha_mean=float(alpha.mean()), fhmr_alpha_p05=float(np.percentile(alpha, 5)),
                               fhmr_alpha_p95=float(np.percentile(alpha, 95)))
            else:
                gamma = fhmr.pop("fhmr_gamma")
                ratio = fhmr.pop("fhmr_residual_ratio")
                metrics.update(fhmr_gamma=float(gamma[-1]), fhmr_residual_ratio_mean=float(ratio.mean()),
                               fhmr_residual_ratio_p95=float(np.percentile(ratio, 95)))
            details["fhmr"] = {
                stream: {key: dict(min=float(values[:, i].min()), mean=float(values[:, i].mean()),
                                   max=float(values[:, i].max())) for key, values in fhmr.items()}
                for i, stream in enumerate(RESIDUAL_FHMR_SCALES)
            }
        for key, batches in self.cross_attention.items():
            if key.endswith("_gate"):
                metrics[key] = float(batches[-1][-1])
            else:
                ratio = np.concatenate(batches)
                metrics[f"{key}_mean"] = float(ratio.mean())
                metrics[f"{key}_p95"] = float(np.percentile(ratio, 95))
        return metrics, details


def plot_taskwise_gradients(history, directory):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    for ax, group in zip(axes, PREFIXES):
        for key in ("before", "after"):
            values = [row[group][key] for row in history["task_gradient_norms"]]
            ax.plot(np.arange(1, len(values) + 1), values, label=key)
        ax.set(title=group, xlabel="Joint epoch", ylabel="Mean gradient norm", yscale="symlog")
        ax.legend()
    fig.savefig(directory / "task_gradient_norms.png", dpi=200)
    plt.close(fig)
