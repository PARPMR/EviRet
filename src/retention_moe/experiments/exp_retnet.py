from __future__ import annotations

import importlib
from time import perf_counter
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from retention_moe.analysis.interval_calibration import (
    fit_experiment_intervals,
    save_experiment_intervals,
)
from retention_moe.analysis.lifetime_revision import (
    training_eol_median,
    write_correction_diagnostics,
    write_lifetime_scores,
)
from retention_moe.analysis.retnet_performance import forward_profile, synchronize
from retention_moe.analysis.trajectory_horizons import write_horizon_scores
from retention_moe.cfp_hi.schema import DISTANCE, FILTER_FEATURE_NAMES, RESIDUAL, TREND
from retention_moe.data.retnet_dataset import (
    FHMR_GAP_KEYS,
    FHMR_SCALES,
    RESIDUAL_FHMR_SCALES,
    DeviceInterleavedBatchSampler,
    build_dataloaders,
    lifetime_context_from_batch,
)
from retention_moe.models.retnet.adaptation import TimeIndexFusion, observed_history
from retention_moe.models.retnet.model import Model
from retention_moe.models.retnet.task_grouped import CA_DIAGNOSTIC_KEYS, history_statistics
from retention_moe.paths import artifact_directory
from retention_moe.training.head_finetune import finetune_cached_heads, validate_head_finetune
from retention_moe.training.loss_diagnostics import (
    JointLossProbe,
    ValidationDiagnostics,
    channel_names,
)
from retention_moe.training.losses import (
    compute_total_loss,
)
from retention_moe.training.optimization import (
    EarlyStopping,
    build_optimizer,
    build_scheduler,
    current_lr,
    load_forecast_weights,
    move_batch_to_device,
    save_forecast_setup,
    save_json,
    set_seed,
    step_scheduler,
)
from retention_moe.training.selection import (
    DeviceRULMAE,
    initial_seed,
    validation_score,
)
from retention_moe.training.taskwise import (
    JOINT_METRIC,
    EpochDiagnostics,
    TaskwiseTraining,
    plot_taskwise_gradients,
)
from retention_moe.visualization.cfp_hi import publication_style
from retention_moe.visualization.lifetime import (
    export_device_forecast_overview_data,  # new function to export forecast data for external visualization
    plot_anchor_fan_charts,  # fan chart
    plot_device_forecast_overview,
    plot_forecast_examples,
    plot_forecast_examples_raw,
    plot_loss_curves,
    plot_loss_parts_curves,
    plot_loss_parts_ratio,
    plot_parameter_histogram,
    plot_reliability_curves_plus,  # modified reliability curve
    plot_router_stage_analysis,
    plot_rul_scatter_plus,  # modified RUL scatter with anchor coloring
)
from retention_moe.visualization.retnet import (
    plot_encoder_kernels,
    plot_fhmr_coverage,
    plot_retention_tokens,
)
from retention_moe.visualization.rul_intervals import plot_rul_intervals
from retention_moe.visualization.validation import plot_validation_predictions


class ExpRetNet:
    """Experiment manager for RetNet lifetime prediction."""
    def __init__(self, args):
        self.args = args
        set_seed(initial_seed(args))
        
        # Device setup
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(args.device)

        # output directories
        self.output_dir = artifact_directory(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "figures").mkdir(parents=True, exist_ok=True)

        # dataset and dataloader
        (self.train_loader, self.val_loader, self.test_loader, self.split_info,
         self.calibration_loader) = build_dataloaders(
             args, include_calibration=True,
             train_post_eol_trajectory=(
                 bool(args.lambda_traj) and getattr(args, "train_post_eol_trajectory", False)
             ),
         )
        save_forecast_setup(self.output_dir, args, self.split_info)

        # ablation A0, A1, A4
        self.input_feature_mask = self._build_input_feature_mask().to(self.device)
        print(
            f"Feature mask mode: {getattr(args, 'feature_mask_mode', 'full')} | "
            f"kept dims: {torch.where(self.input_feature_mask.view(-1) > 0.5)[0].tolist()}"
        )

        # model setup
        self.model = self._import_model().to(self.device)
        if getattr(args, "lifetime_train_eol_ref", False) or getattr(args, "lifetime_correction_diagnostics", False):
            self.eol_reference_h = training_eol_median(self.train_loader.dataset.devices)
            head = self.model.output_heads.continuous_head
            if getattr(head, "train_reference", False):
                head.eol_reference_h.fill_(self.eol_reference_h)
        
        # optimizer and scheduler
        self.optimizer = self.scheduler = None
        if not getattr(args, "independent_task_optimization", False):
            self.optimizer = build_optimizer(self.model, args)
            self.scheduler = build_scheduler(self.optimizer, args)
        self.early_stopping = EarlyStopping(patience=args.patience, min_delta=args.min_delta)

        # history
        self.history: Dict[str, List[float]] = {"train": [], "val": [], "lr": [], "train_parts": [], "val_parts": []}


    def load_archive(self, weights, name):
        """Load the matching uncalibrated N3-A3 and its separate time adapter."""
        load_forecast_weights(self, weights / f"{name}.pt")
        self.model.eval()
        saved = torch.load(weights / f"{name}_time.pt", map_location="cpu", weights_only=True)
        if saved["feature_export_id"] != self.split_info["feature_export_id"]:
            raise ValueError("Time-index feature mismatch")
        cfg = saved["settings"]
        fusion = TimeIndexFusion(cfg["basis_width"], saved["state_dict"]["gate"].numel(), cfg["ridge"])
        fusion.load_state_dict(saved["state_dict"])
        return fusion.to(self.device).eval()

    def _build_input_feature_mask(self):
        n_features = int(self.args.enc_in)
        mode = getattr(self.args, "feature_mask_mode", "full")
        mask = torch.ones(n_features, dtype=torch.float32)
        if mode == "full":
            pass
        elif mode in ("trend_distance", "no_threshold_distance"):
            if n_features != len(FILTER_FEATURE_NAMES):
                raise ValueError(f"{mode} requires the named CPAKF feature export.")
            keep = TREND + DISTANCE if mode == "trend_distance" else set(FILTER_FEATURE_NAMES) - set(DISTANCE)
            mask = torch.tensor([float(name in keep) for name in FILTER_FEATURE_NAMES])
        elif n_features == len(FILTER_FEATURE_NAMES) and mode in ("no_hi_cfp", "obs4_only"):
            keep = set(TREND + RESIDUAL)
            if mode == "no_hi_cfp":
                keep.update(n for n in FILTER_FEATURE_NAMES if n.startswith(("mask_", "age_")) or n == "delta_t")
            mask = torch.tensor([float(n in keep) for n in FILTER_FEATURE_NAMES])
        elif mode == "no_hi_cfp":
            # Remove HI/CFP prior features.
            idx = [*range(4, 10), *range(19, n_features)]
            mask[idx] = 0.0
        elif mode == "obs4_only":
            # Keep only four normalized degradation observations.
            mask[:] = 0.0
            mask[[0, 1, 2, 3]] = 1.0
        else:
            raise ValueError(f"Unknown feature_mask_mode: {mode}")
        return mask.view(1, 1, -1)


    def _apply_input_feature_mask(self, batch):
        """
        Apply the input feature mask to the local windows and any FHMR samples.

        This keeps feature dimension unchanged. Masked dimensions are filled
        with args.feature_mask_fill, usually 0.0.

        y_future, raw_future, survival labels, and visualization metadata are
        intentionally not masked.
        """
        if self.input_feature_mask is None:
            return batch
        fill = float(getattr(self.args, "feature_mask_fill", 0.0))
        mask = self.input_feature_mask.to(batch["x_enc"].device)
        for key in ("x_enc", "x_dec", "fhmr_x"):
            if key not in batch:
                continue
            x = batch[key]
            if x.shape[-1] != mask.shape[-1]:
                raise ValueError(
                    f"{key} feature dimension mismatch: "
                    f"x has {x.shape[-1]}, mask has {mask.shape[-1]}."
                )
            batch[key] = x * mask + fill * (1.0 - mask)
        return batch


    def _import_model(self):
        if self.args.model_module == "RetNet_Prob":
            return Model(self.args)

        # Historical configurations can still select these archived backbones.
        legacy_models = {
            "CLA": "CLA", "LSTM": "LSTM", "Transformer": "Transformer_LSTM",
            "Transformer_LSTM": "Transformer_LSTM", "TCN": "TCNpro", "Informer": "Informer",
        }
        module = importlib.import_module(f"legacy.models.{legacy_models[self.args.model_module]}")
        return module.Model(self.args)

    def _forward_batch(self, batch, state):
        inputs = [batch[k] for k in ("x_enc", "x_mark_enc", "x_dec", "x_mark_dec")]
        context = lifetime_context_from_batch(batch)
        if context is not None:
            return self.model(*inputs, lifetime_context=context, lifetime_state=state)
        return self.model(*inputs)

    def _clip_gradients(self, *, measure=False):
        if getattr(self, "taskwise", None):
            return self.taskwise.clip()
        parameters = list(self.model.parameters())
        groups = {"global": parameters}
        head = getattr(getattr(self.model, "output_heads", None), "continuous_head", None)
        if getattr(head, "separate_heads", False):
            shape = set(head.shape.parameters())
            if self.args.shape_context:
                shape.update(self.model.grouped.shape_encoder.parameters())
            groups = {"other": [p for p in parameters if p not in shape],
                      "shape": [p for p in parameters if p in shape]}
        norms = {}
        for name, group in groups.items():
            before = torch.nn.utils.clip_grad_norm_(group, self.args.grad_clip)
            if measure:
                norms[name] = JointLossProbe.clipped_norm(group, before)
        return norms

    def _run_one_epoch(self, loader, train: bool, *, validation=None, probe=None, sampling_epoch=0):
        synchronize(self.device)
        track_memory = getattr(self.args, "fhmr_enabled", False) and self.device.type == "cuda"
        if track_memory:
            torch.cuda.reset_peak_memory_stats(self.device)
        started = perf_counter()
        revision = getattr(self.args, "taskwise_training", False)
        recorder = EpochDiagnostics(self.args) if revision else None
        taskwise = getattr(self, "taskwise", None)
        adapting = taskwise is not None and taskwise.adapting
        independent = taskwise is not None and bool(taskwise.optimizers)
        device_balanced = train and getattr(self.args, "device_balanced_lifetime_loss", False)
        optimizer = taskwise if independent else self.optimizer
        loss_multipliers = taskwise.loss_multipliers() if train and taskwise else None
        shape_weights = taskwise.shape_weights if train and taskwise else None
        if taskwise is not None:
            taskwise.set_mode(train)
        else:
            self.model.train(train)
        total_loss = 0.0
        count = 0
        parts_accum: Dict[str, float] = {}
        rul_metric = DeviceRULMAE() if not train else None
        sampler = getattr(loader, "batch_sampler", None)
        interleaved = train and isinstance(sampler, DeviceInterleavedBatchSampler)
        if interleaved:
            sampler.set_epoch(sampling_epoch)
        device_counts = []
        monitor_routes = not train and loader is self.val_loader and any(
            getattr(self.args, flag, False)
            for flag in ("use_local_encoder_moe", "use_global_encoder_moe")
        )
        route_counts = {}

        iterator = tqdm(loader, desc=("train" if train else "eval"), leave=False) if self.args.use_tqdm else loader
        state = {}
        for batch_index, batch in enumerate(iterator, start=1):
            if train:
                device_counts.append(len(set(batch["sample_id"])))
            batch = move_batch_to_device(batch, self.device)
            # print(f"batch y_future size: {batch['y_future'].shape}")
            batch = self._apply_input_feature_mask(batch)   # ablation feature masking

            with torch.set_grad_enabled(train):
                outputs = self._forward_batch(batch, state)
                if monitor_routes:
                    self._collect_expert_counts(outputs, len(batch["sample_id"]), route_counts)
                terms = {} if probe is not None and probe.wants_gradients(batch_index) else None
                loss, parts = compute_total_loss(outputs, batch, self.args, task_terms=terms,
                                                 loss_multipliers=loss_multipliers,
                                                 point_only=train and getattr(self, "point_only", False),
                                                 device_balanced=device_balanced, shape_weights=shape_weights)

                if recorder is not None:
                    recorder.record(batch_index, outputs, batch, parts)
                    if not np.isfinite(parts["total"]):
                        self._training_failure(batch_index, batch, parts, "non-finite total loss")
                if probe is not None:
                    probe.record(batch_index, outputs, batch, parts, terms)
                if train:
                    optimizer.zero_grad()
                    # An adaptation batch can contain only post-EOL trajectory examples.
                    if loss.requires_grad or not (adapting or independent):
                        loss.backward()
                    try:
                        clipping = self._clip_gradients(measure=terms is not None)
                    except RuntimeError as error:
                        if recorder is not None:
                            self._training_failure(batch_index, batch, parts, str(error))
                        raise
                    if recorder is not None:
                        for group, values in clipping.items():
                            recorder.clip_stats[group].append(values)
                            for name, param in self.taskwise.groups[group].items():
                                if param.grad is None:
                                    recorder.missing[name] += 1
                    if terms is not None:
                        probe.record_step(self.optimizer, clipping,
                                          task_lrs=taskwise.learning_rates() if independent else None)
                    optimizer.step()

            bsz = int(batch["x_enc"].shape[0])
            total_loss += float(loss.detach().cpu()) * bsz
            count += bsz
            if validation is not None:
                validation.update(outputs, batch)
            if rul_metric is not None:
                rul_metric.update(outputs, batch)
            for k, v in parts.items():
                parts_accum[k] = parts_accum.get(k, 0.0) + float(v) * bsz

        avg = total_loss / max(count, 1)
        parts_avg = {k: v / max(count, 1) for k, v in parts_accum.items()}
        if rul_metric is not None and rul_metric.counts:
            parts_avg["rul_device_mae_h"] = rul_metric.value()
        for branch, batches in route_counts.items():
            layer_counts = np.concatenate(batches, axis=0).sum(axis=(0, 1))
            for layer, counts in enumerate(layer_counts, 1):
                prefix = f"{branch.removesuffix('_counts')}_layer_{layer}"
                parts_avg[f"{prefix}_active"] = int(np.count_nonzero(counts))
                parts_avg[f"{prefix}_max_share"] = float(counts.max() / counts.sum())
        if recorder is not None:
            metrics, details = recorder.finish()
            parts_avg.update(metrics)
            if hasattr(self, "revision_epoch"):
                split = "train" if train else ("val" if loader is self.val_loader else "test")
                details.update(epoch=self.revision_epoch, split=split, metrics=parts_avg)
                if independent and train:
                    details["optimization"] = taskwise.optimization_summary()
                save_json(self.output_dir / "diagnostics" / f"{self.revision_epoch}_{split}.json", details)
                if train and not adapting:
                    self.history.setdefault("task_gradient_norms", []).append(details["clipping"])

        synchronize(self.device)
        seconds = perf_counter() - started
        self.last_pass = {"seconds": seconds, "windows": count, "windows_per_second": count / seconds}
        if train:
            self.last_pass["unique_devices_per_batch"] = device_counts
        if interleaved:
            self.last_pass["sampling_epoch"] = sampling_epoch
        if track_memory:
            self.last_pass["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            self.last_pass["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
        if shape_weights is not None:
            trace = shape_weights.finish_epoch()
            trace.update(epoch=self.revision_epoch, phase="shape" if adapting else "joint",
                         outer_shape_multiplier=(loss_multipliers or {}).get("shape", 1.0),
                         base_shape_loss=self.args.lambda_survival,
                         effective_shape_lr=taskwise.optimizers["shape"].last_update_lr,
                         shape_low_rate=parts_avg.get("shape_low_rate"), shape_high_rate=parts_avg.get("shape_high_rate"))
            self.history.setdefault("shape_crps_weights", []).append(trace)
        if train and taskwise and taskwise.record_weights:
            taskwise.trace_train(parts_avg, details.get("clipping", {}), seconds)
        return avg, parts_avg
    
    def _training_failure(self, index, batch, parts, reason):
        save_json(self.output_dir / "nonfinite_batch.json", dict(
            epoch=getattr(self, "revision_epoch", None), batch=index, devices=batch["sample_id"],
            anchor_time_h=batch["anchor_time_h"].detach().cpu().flatten().tolist(), parts=parts, reason=reason,
            optimizer_steps_applied_in_batch=0))
        raise FloatingPointError(f"{reason} at batch {index}; see nonfinite_batch.json")

    @torch.no_grad()
    def evaluate(self, loader):
        return self._run_one_epoch(loader, train=False)

    def _validation_diagnostics(self):
        return ValidationDiagnostics(
            channel_names(self.val_loader.dataset), self.args.rul_quantiles_tuple,
            self.model.output_heads.continuous_head is None,
        )

    def _export_validation_predictions(self, stage, checkpoint, epoch, head_epochs=None):
        preds = self.collect_predictions(self.val_loader)
        if not set(preds["sample_id"]).issubset(self.split_info["device_split"]["val"]):
            raise ValueError("Validation predictions conflict with the device split.")
        preds.update(
            trajectory_channels=np.asarray(channel_names(self.val_loader.dataset)),
            rul_quantile_levels=np.asarray(self.args.rul_quantiles_tuple),
            checkpoint=np.asarray(checkpoint),
            joint_epoch=np.asarray(epoch),
            feature_export_id=np.asarray(self.split_info["feature_export_id"]),
        )
        if head_epochs is not None:
            preds.update(trajectory_head_epoch=np.asarray(head_epochs["trajectory"]),
                         rul_head_epoch=np.asarray(head_epochs["rul"]))
        if getattr(self.args, "independent_task_optimization", False):
            preds["shape_adaptation_epoch"] = np.asarray(self.taskwise.epochs["shape_adaptation"])
        self._export_correction(preds, f"val_correction_{stage}")
        np.savez_compressed(self.output_dir / f"val_predictions_{stage}.npz", **preds)
        self._lifetime_scores(preds, f"val_lifetime_{stage}.csv")
        if "history_last" in preds:
            write_horizon_scores(self.output_dir / f"val_horizons_{stage}.csv", preds, channel_names(self.val_loader.dataset))
        if getattr(self.args, "validation_figures", False):
            plot_validation_predictions(
                preds, self.output_dir / "figures" / f"val_{stage}", self.args.max_plot_examples,
            )

    def _lifetime_scores(self, preds, name):
        if (getattr(self.model, "grouped", None) is not None and
                preds["weibull_shape"].shape[-1] == 1):
            write_lifetime_scores(self.output_dir / name, preds, self.args.hazard_bin_width_h,
                                  self.args.rul_quantiles_tuple)

    def _export_correction(self, preds, name):
        if getattr(self.args, "lifetime_correction_diagnostics", False):
            gain = self.model.output_heads.continuous_head.gain_logit.detach().item()
            channels = tuple(c for c in self.model.grouped.channels if c in ("Von", "Rth"))
            write_correction_diagnostics(self.output_dir, name, preds, self.eol_reference_h, gain,
                                         channels=channels)

    def train(self, *, search_only=False, record_task_weights=False):
        self.record_task_weights = record_task_weights
        validate_head_finetune(self)
        cap = getattr(self.args, "weibull_cumhaz_cap", 0.0)
        if not np.isfinite(cap) or cap < 0:
            raise ValueError("The Weibull cumulative-hazard cutoff must be nonnegative and finite.")
        if cap and getattr(getattr(self.model, "output_heads", None), "continuous_head", None) is None:
            raise ValueError("A cumulative-hazard cutoff requires a continuous Weibull RUL head.")
        diagnostics = getattr(self.args, "loss_diagnostics", False)
        taskwise_training = getattr(self.args, "taskwise_training", False)
        independent = getattr(self.args, "independent_task_optimization", False)
        if independent and not taskwise_training:
            raise ValueError("Independent task optimization requires taskwise_training.")
        correction_diagnostics = getattr(self.args, "lifetime_correction_diagnostics", False)
        export_validation = diagnostics or getattr(self.args, "validation_figures", False) or correction_diagnostics
        gradient_every = getattr(self.args, "loss_gradient_every", 0)
        if gradient_every < 0 or (gradient_every and not diagnostics):
            raise ValueError("Set a nonnegative loss_gradient_every and enable loss_diagnostics to sample gradients.")
        if (export_validation or taskwise_training) and (
            not isinstance(self.model, Model) or not self.model.return_dict
            or self.val_loader is None or not len(self.val_loader.dataset)
        ):
            raise ValueError("Validation exports and taskwise selection require RetNet_Prob and held-out validation windows.")
        if getattr(self.model, "hi_baseline", None) is not None:
            self.model.hi_baseline.fit(self.train_loader.dataset)
        best_path = self.output_dir / "checkpoints" / "best_model.pt"
        last_path = self.output_dir / "checkpoints" / "last_model.pt"

        self.taskwise = TaskwiseTraining(self) if taskwise_training else None
        coupled = self.taskwise is not None and self.taskwise.coupled
        best_epoch = None
        if correction_diagnostics:
            gain_logit = self.model.output_heads.continuous_head.gain_logit
            self.history["correction_gain_logit"] = [gain_logit.detach().item()]
        warmup = getattr(self.args, "point_warmup_epochs", 0)
        if not 0 <= warmup < self.args.epochs:
            raise ValueError("point_warmup_epochs must leave at least one joint training epoch.")
        for epoch in range(1, self.args.epochs + 1):
            if self.taskwise:
                self.revision_epoch = epoch
            self.point_only = epoch <= warmup
            if diagnostics:
                probe = JointLossProbe(self.model, gradient_every, self.args)
                train_loss, train_parts = self._run_one_epoch(self.train_loader, train=True, probe=probe,
                                                              sampling_epoch=epoch)
                self.history.setdefault("train_loss_diagnostics", []).append(probe.summary())
            else:
                train_loss, train_parts = self._run_one_epoch(self.train_loader, train=True, sampling_epoch=epoch)

            self.history.setdefault("train_performance", []).append(self.last_pass)

            # val
            if diagnostics:
                validation = self._validation_diagnostics()
                val_loss, val_parts = self._run_one_epoch(self.val_loader, train=False, validation=validation)
                self.history.setdefault("validation_diagnostics", []).append(validation.summary())
            elif self.val_loader is not None:
                val_loss, val_parts = self._run_one_epoch(self.val_loader, train=False)
            else:
                val_loss, val_parts = train_loss, train_parts

            self.history["train"].append(train_loss)
            self.history["val"].append(val_loss)
            lr = self.taskwise.optimizers["location"].last_update_lr if independent else current_lr(self.optimizer)
            self.history["lr"].append(lr)
            self.history["train_parts"].append(train_parts)
            self.history["val_parts"].append(val_parts)
            if correction_diagnostics:
                self.history["correction_gain_logit"].append(gain_logit.detach().item())
            score = None if coupled else validation_score(self.args, val_loss, val_parts)
            if not independent and not self.point_only and not coupled:
                step_scheduler(self.scheduler, score)

            if self.taskwise:
                stop = self.taskwise.select(epoch, val_parts)
                best_epoch = self.taskwise.epochs["location"]
                if coupled:
                    score = self.taskwise.joint_score
                    if not independent and not self.point_only:
                        step_scheduler(self.scheduler, score)
                is_best = False
            else:
                is_best = not self.point_only and self.early_stopping.step(score)
                stop = self.early_stopping.should_stop
            self.history.setdefault("selection_score", []).append(score)
            if is_best:
                best_epoch = epoch
                torch.save(
                    {
                        "device_split": self.split_info["device_split"],
                        "feature_export_id": self.split_info["feature_export_id"],
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "selection_score": score,
                        "args": vars(self.args),
                    },
                    best_path,
                )

            if not search_only or (self.taskwise and self.taskwise.controller):
                if independent:
                    optimization_state = self.taskwise.optimization_checkpoint()
                    optimization_state["validation_before_task_restore"] = epoch in self.taskwise.stopped_epochs.values()
                else:
                    optimization_state = {"optimizer_state_dict": self.optimizer.state_dict()}
                if coupled:
                    optimization_state["selection_metric"] = JOINT_METRIC
                torch.save(
                    {
                        "device_split": self.split_info["device_split"],
                        "feature_export_id": self.split_info["feature_export_id"],
                        "model_state_dict": self.model.state_dict(),
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "selection_score": score,
                        "args": vars(self.args),
                        **optimization_state,
                    },
                    last_path,
                )

            if epoch == 1 or epoch % self.args.log_interval == 0 or epoch == self.args.epochs:
                rates = self.taskwise.learning_rate_log() if independent else f"lr={current_lr(self.optimizer):.3e}"
                selection = (f" | joint={score:.6f} | best_joint={self.taskwise.best_joint_score:.6f}"
                             if coupled else "")
                route_shares = [
                    f"{value:.1%}" for key, value in val_parts.items()
                    if key.endswith("_max_share") and "_expert_layer_" in key
                ]
                routes = f" | val_top_expert_shares={','.join(route_shares)}" if route_shares else ""
                print(
                    f"Epoch {epoch:04d}/{self.args.epochs} | "
                    f"train={train_loss:.6f} | val={val_loss:.6f}{selection} | {rates}{routes}"
                )

            if stop:
                print(f"Early stopping at epoch {epoch}.")
                break

        if self.taskwise:
            self.taskwise.finalize(best_path)
            if search_only:
                save_json(self.output_dir / "history.json", self.history)
                return float(self.taskwise.stoppers["location"].best)
            plot_taskwise_gradients(self.history, self.output_dir / "figures")
        # save and plot history
        save_json(self.output_dir / "history.json", self.history)
        plot_loss_curves(self.history, self.output_dir / "figures")
        plot_loss_parts_curves(self.history, self.output_dir / "figures")
        plot_loss_parts_ratio(self.history, self.output_dir / "figures", split="train")
        plot_loss_parts_ratio(self.history, self.output_dir / "figures", split="val")

        if best_path.exists():
            load_forecast_weights(self, best_path)

        tune_heads = bool(getattr(self.args, "head_finetune_epochs", 0))
        if (export_validation or tune_heads) and best_epoch is None:
            raise ValueError("Joint training did not produce a finite validation checkpoint.")
        if export_validation:
            name = "best_joint_model.pt" if tune_heads else best_path.name
            stage = "final" if self.taskwise else "joint"
            self._export_validation_predictions(stage, name, best_epoch,
                dict(trajectory=self.taskwise.epochs["trajectory"], rul=best_epoch) if self.taskwise else None)
        if tune_heads:
            score = finetune_cached_heads(
                self, best_path, trajectory_only=getattr(self.args, "head_finetune_trajectory_only", False),
            )
            if export_validation:
                self._export_validation_predictions("final", best_path.name, best_epoch, self.head_epochs)
            return score
        if coupled:
            return self.taskwise.best_joint_score
        return float(self.taskwise.stoppers["location"].best if self.taskwise else self.early_stopping.best)


    @torch.no_grad()
    def test(self, *, figures=True, export_routes=False):
        best_path = self.output_dir / "checkpoints" / "best_model.pt"
        if not best_path.is_file():
            raise FileNotFoundError(f"Missing RetNet checkpoint {best_path}. Train first or select the trained output directory.")
        saved_args = load_forecast_weights(self, best_path)
        levels = self.args.rul_quantiles_tuple
        saved_levels = saved_args.get("rul_quantiles_tuple")
        if saved_levels is not None and tuple(saved_levels) != tuple(levels):
            raise ValueError("RUL quantile levels differ from the checkpoint training configuration.")
        calibration = fit_experiment_intervals(
            self, predictions_path=self.output_dir / "calibration_predictions.npz"
            if getattr(self.args, "loss_diagnostics", False) else None,
        )

        if getattr(self.args, "taskwise_training", False):
            self.revision_epoch = "final"
        # calc test loss
        test_loss, test_parts = self._run_one_epoch(self.test_loader, train=False)
        print(f"Test loss={test_loss:.6f} | parts={test_parts}")

        if isinstance(self.model, Model):
            test_pass = self.last_pass
            batch = self._apply_input_feature_mask(move_batch_to_device(next(iter(self.test_loader)), self.device))
            report = forward_profile(self.model, batch, self.device)
            report.update(inference_mode=self.args.inference_mode, chunk_size=self.args.chunk_size,
                          encoder_causal=self.args.encoder_causal, test_loss_pass=test_pass)
            if getattr(self.args, "cross_attention", False):
                report["cross_attention"] = True
            name = f"performance_{self.args.inference_mode}"
            if self.args.inference_mode == "chunkwise":
                name += f"_{self.args.chunk_size}"
            save_json(self.output_dir / f"{name}.json", report)

        # collect predictions
        preds = self.collect_predictions(self.test_loader, export_routes=export_routes)
        if "history_last" in preds:
            write_horizon_scores(self.output_dir / "test_horizons.csv", preds, channel_names(self.test_loader.dataset))
        intervals = save_experiment_intervals(self, preds, calibration, best_path.name)
        print("RUL 80% interval: " + ", ".join(
            f"{k} {v['covered']}/{v['scored']} scored" for k, v in intervals["rul_80"].items()))
        self._export_correction(preds, "test_correction")
        preds["feature_export_id"] = np.asarray(self.split_info["feature_export_id"])
        np.savez_compressed(self.output_dir / "test_predictions.npz", **preds)
        self._lifetime_scores(preds, "test_lifetime_by_device.csv")
        metrics = {"test_loss": test_loss, **test_parts}
        if "fhmr_span_h" in preds:
            error = (preds["forecast_mu"] - preds["y_future"])[preds["future_observed"]]
            metrics["trajectory_rmse_normalized_observed"] = float(np.sqrt(np.mean(error**2))) if error.size else None
        save_json(self.output_dir / "test_metrics.json", metrics)

        if not figures:
            return test_loss

        # visualize
        fig_dir = self.output_dir / "figures"
        if "fhmr_span_h" in preds:
            plot_fhmr_coverage(preds, fig_dir)
        elif isinstance(self.model, Model):
            if getattr(self.args, "retention_token_figures", False):
                plot_retention_tokens(self, self.test_loader.dataset, fig_dir)
            else:
                plot_encoder_kernels(self.model, batch, fig_dir)
        if self.args.max_plot_examples > 0:
            plot_forecast_examples(preds, fig_dir, max_examples=self.args.max_plot_examples)
            plot_forecast_examples_raw(preds, fig_dir, max_examples=self.args.max_plot_examples)
        plot_device_forecast_overview(preds, self.test_loader.dataset, fig_dir, max_devices=getattr(self.args, "max_plot_devices", 8))
        export_device_forecast_overview_data(preds, self.test_loader.dataset, fig_dir, model_name="RetNet", max_devices=16)

        plot_anchor_fan_charts(
            preds=preds,
            dataset=self.test_loader.dataset,
            output_dir=fig_dir,
            max_devices=16,
            anchors_per_device=3,
        )   # fan chart

        # plot_rul_scatter(preds, fig_dir)
        plot_rul_scatter_plus(preds, fig_dir, max_devices=16, max_points_per_device=100)
        plot_rul_intervals(preds, fig_dir, intervals["rul_80"])

        # plot_reliability_curves(preds, fig_dir, max_examples=self.args.max_plot_examples)
        plot_reliability_curves_plus(
            preds, fig_dir, self.args.hazard_bin_width_h, 
            max_devices=16, anchors_per_device=6, time_axis="absolute", save_summary=True,
        )
        plot_parameter_histogram(self.model, fig_dir)

        if not getattr(self.args, "disable_router_analysis", False):
            try:
                router_data = self.collect_router_statistics(self.test_loader)
                router_path = self.output_dir / "router_statistics.npz"
                np.savez_compressed(router_path, **router_data)
                stage_boundaries = tuple(
                    float(value.strip())
                    for value in self.args.router_stage_boundaries.split(",")
                    if value.strip()
                )
                if len(stage_boundaries) != 2:
                    raise ValueError("--router_stage_boundaries requires two comma-separated values.")
                with publication_style():
                    router_summary = plot_router_stage_analysis(
                        router_data,
                        fig_dir / "router_analysis",
                        stage_boundaries=stage_boundaries,
                        bootstrap_samples=self.args.router_bootstrap_samples,
                        seed=self.args.seed,
                    )
                router_summary["statistics_path"] = str(router_path)
                save_json(self.output_dir / "router_analysis_summary.json", router_summary)
                print(
                    "Router analysis complete: "
                    f"{router_summary['eligible_windows']}/{router_summary['total_windows']} "
                    "windows have known relative-life stage."
                )
            except Exception as exc:
                print(f"Router analysis skipped: {exc}")

        if getattr(self.args, "run_router_interventions", False):
            intervention_results = self.evaluate_router_interventions(
                self.test_loader,
                baseline_loss=test_loss,
                baseline_parts=test_parts,
            )
            save_json(
                self.output_dir / "router_intervention_metrics.json",
                intervention_results,
            )

        return test_loss
        

    @torch.no_grad()
    def collect_predictions(self, loader, *, trajectory_fusion=None, export_routes=False,
                            export_mapping_time=False):
        self.model.eval()
        buffers: Dict[str, List[np.ndarray]] = {
            "y_future": [],
            "raw_future": [],
            "future_observed": [],

            "forecast_mu": [],
            "forecast_logvar": [],

            "rul": [],
            "rul_valid": [],
            "rul_mu": [],
            "rul_logvar": [],
            "rul_quantiles": [],

            "hazard": [],
            "survival": [],
            "failure_pmf": [],
            "failure_cdf": [],

            "event_bin": [],
            "event_observed": [],
            "anchor_time_h": [],
            "anchor_index": [], # auxiliary for fan chart
            "anchor_raw": [],   # auxiliary for fan chart

            "device_idx": [],
            "start_idx": [],
            "enc_end": [],
            "future_indices": [],
            "future_events": [],

            "norm_offset": [],  # auxiliary for inverse normalization
            "norm_scale": [],   # auxiliary for inverse normalization
            "norm_scale_abs": [],   # auxiliary for inverse normalization
        }
        sample_ids: List[str] = []

        state = {}
        for batch in loader:
            batch = move_batch_to_device(batch, self.device)
            if "fhmr_valid" in batch:
                counts = batch.get("fhmr_token_count")
                if counts is None:
                    counts = batch["fhmr_valid"].sum(-1)
                buffers.setdefault("fhmr_token_count", []).append(counts.cpu().numpy())
                for key in ("fhmr_start_time_h", "fhmr_span_h", *FHMR_GAP_KEYS):
                    if key in batch:
                        buffers.setdefault(key, []).append(batch[key].cpu().numpy())
            if getattr(self.args, "loss_diagnostics", False) and (
                self.args.enc_in in (21, 29) or "original_history" in batch
            ):
                channels = loader.dataset.devices[0].channels
                last, recent, _ = history_statistics(batch["x_enc"], getattr(self.args, "history_window", 32),
                                                     batch.get("original_history"), channels=channels)
                targets = loader.dataset.target_indices
                for key, values in (("history_last", last), ("history_mean", recent)):
                    buffers.setdefault(key, []).append(values[:, targets].cpu().numpy())
            batch = self._apply_input_feature_mask(batch)   # ablation feature masking
            outputs = self._forward_batch(batch, state)
            if export_routes:
                self._collect_expert_counts(outputs, len(batch["sample_id"]), buffers)
            if trajectory_fusion is not None:
                history, observed = observed_history(batch["x_enc"], loader.dataset, batch.get("original_history"))
                mean = outputs["forecast_mu"]
                buffers.setdefault("frozen_forecast_mu", []).append(mean.cpu().numpy())
                outputs["forecast_mu"] = trajectory_fusion(mean, history, observed)

            for key in [
                "forecast_mu", "forecast_logvar", "rul_mu", "rul_logvar",
                "rul_quantiles", "hazard", "survival", "failure_pmf", "failure_cdf",
            ]:
                buffers[key].append(outputs[key].detach().cpu().numpy())

            for key in ("weibull_log_weights", "weibull_shape", "weibull_scale_h",
                        "dl_eol_h", "ext_eol_h", "ext_valid", "dl_weight", "correction_gain", "corrected_eol_h",
                        "rul_base_h", "hi_at_anchor", "hi_slope_per_h", "hi_rate_used_per_h",
                        "rul_gap_h", "rul_mapping_time_h", "rul_pre_floor_h", "rul_mean_clipped",
                        "weibull_scale_raw_h", "weibull_floor_active", "effective_eol_h",
                        "fhmr_gamma", "fhmr_residual_ratio", "fhmr_alpha", *CA_DIAGNOSTIC_KEYS):
                if key in outputs:
                    buffers.setdefault(key, []).append(outputs[key].detach().cpu().numpy())

            if getattr(self.args, "lifetime_correction_diagnostics", False):
                for key in ("fused_eol_h", "ext_confidence"):
                    buffers.setdefault(key, []).append(outputs[key].detach().cpu().numpy())
                if "ext_rejection" in batch:
                    buffers.setdefault("ext_rejection", []).append(batch["ext_rejection"].cpu().numpy())
            if export_mapping_time and "rul_mapping_time_h" not in outputs:
                marks = batch["x_mark_enc"][:, -1, :1].double()
                buffers.setdefault("rul_mapping_time_h", []).append((marks * self.args.time_norm_h).cpu().numpy())
            if "corrected_eol_h" in outputs:
                true_eol = batch["failure_time_h"].masked_fill(~batch["rul_valid"].bool(), float("nan"))
                buffers.setdefault("true_eol_h", []).append(true_eol.cpu().numpy())

            for key in [
                "y_future", "raw_future", "future_observed",
                "rul", "rul_valid",
                "event_bin", "event_observed", "anchor_time_h", "anchor_index", "anchor_raw",
                "device_idx", "start_idx", "enc_end",
                "future_indices", "future_events",
                "norm_offset", "norm_scale", "norm_scale_abs",
                ]:
                buffers[key].append(batch[key].detach().cpu().numpy())
            sample_ids.extend(list(batch["sample_id"]))

        preds = {k: np.concatenate(v, axis=0) for k, v in buffers.items() if len(v) > 0}
        preds["sample_id"] = np.asarray(sample_ids)
        if "fhmr_span_h" in preds:
            scales = RESIDUAL_FHMR_SCALES if getattr(self.args, "fhmr_residual", False) else FHMR_SCALES
            preds["fhmr_scale_names"] = np.asarray(scales)

        return preds


    def _collect_expert_counts(self, outputs, batch_size, buffers):
        for branch, aux in (("local", "local_encoder_aux"), ("global", "encoder_aux")):
            routes = outputs.get(aux, {}).get("routes", ())
            if routes:
                layer_counts = [
                    torch.stack([(ids == expert).sum(dim=(1, 2))
                                 for expert in range(self.args.moe_num_experts)], dim=-1)
                    for ids in routes
                ]
                counts = torch.stack(layer_counts, dim=1)
                counts = counts.reshape(batch_size, -1, len(routes), self.args.moe_num_experts)
                buffers.setdefault(f"{branch}_expert_counts", []).append(counts.cpu().numpy())

    @torch.no_grad()
    def collect_router_statistics(self, loader):
        """Collect per-window, per-layer Encoder router probabilities."""
        self.model.eval()
        router_batches: List[np.ndarray] = []
        metadata_keys = [
            "device_idx",
            "anchor_time_h",
            "anchor_index",
            "failure_time_h",
            "record_end_h",
            "event_observed_device",
            "life_fraction",
            "anchor_hi",
        ]
        metadata: Dict[str, List[np.ndarray]] = {key: [] for key in metadata_keys}
        sample_ids: List[str] = []
        expected_layers = None

        state = {}
        for batch in loader:
            batch = move_batch_to_device(batch, self.device)
            batch = self._apply_input_feature_mask(batch)
            outputs = self._forward_batch(batch, state)
            encoder_aux = outputs.get("encoder_aux", {})
            router_list = encoder_aux.get("router_probs", []) if isinstance(encoder_aux, dict) else []
            router_list = [rp for rp in router_list if torch.is_tensor(rp)]
            if not router_list:
                continue
            if expected_layers is None:
                expected_layers = len(router_list)
            elif len(router_list) != expected_layers:
                raise RuntimeError(
                    f"Encoder router layer count changed from {expected_layers} "
                    f"to {len(router_list)} between batches."
                )

            batch_router = torch.stack(router_list, dim=1)
            router_batches.append(batch_router.detach().float().cpu().numpy())
            for key in metadata_keys:
                if key not in batch:
                    raise KeyError(f"Router analysis requires batch metadata '{key}'.")
                metadata[key].append(batch[key].detach().cpu().numpy())
            sample_ids.extend(str(value) for value in batch["sample_id"])

        if not router_batches:
            raise RuntimeError(
                "No Encoder router probabilities were returned. "
                "Check that use_encoder_moe is enabled."
            )

        router_data = {
            "router_probs": np.concatenate(router_batches, axis=0),
            "sample_id": np.asarray(sample_ids),
        }
        for key, values in metadata.items():
            router_data[key] = np.concatenate(values, axis=0)
        return router_data


    def _set_routing_intervention(
        self,
        mode: str,
        *,
        seed: int = 0,
        fixed_expert_index: int = 0,
    ) -> int:
        configured = 0
        for layer_index, module in enumerate(
            module for module in self.model.modules()
            if hasattr(module, "set_routing_intervention")
        ):
            module.set_routing_intervention(
                mode,
                seed=seed + 1009 * layer_index,
                fixed_expert_index=fixed_expert_index,
            )
            configured += 1
        if configured == 0:
            raise RuntimeError("The model does not contain configurable SparseMoE layers.")
        return configured


    @torch.no_grad()
    def evaluate_router_interventions(
        self,
        loader,
        *,
        baseline_loss: float,
        baseline_parts: Dict[str, float],
    ) -> Dict[str, object]:
        """Evaluate fixed and permuted routes without retraining the model."""
        results: List[Dict[str, object]] = [
            {
                "mode": "normal",
                "replicate": 0,
                "test_loss": float(baseline_loss),
                **{key: float(value) for key, value in baseline_parts.items()},
            }
        ]
        num_experts = int(self.args.moe_num_experts)
        repeats = max(1, int(self.args.router_intervention_repeats))

        try:
            for expert in range(num_experts):
                self._set_routing_intervention(
                    "fixed_expert",
                    fixed_expert_index=expert,
                )
                loss, parts = self._run_one_epoch(loader, train=False)
                results.append(
                    {
                        "mode": "fixed_expert",
                        "replicate": expert,
                        "fixed_expert": expert,
                        "test_loss": float(loss),
                        **{key: float(value) for key, value in parts.items()},
                    }
                )

            for repeat in range(repeats):
                intervention_seed = int(self.args.seed) + repeat
                self._set_routing_intervention("permuted", seed=intervention_seed)
                loss, parts = self._run_one_epoch(loader, train=False)
                results.append(
                    {
                        "mode": "permuted",
                        "replicate": repeat,
                        "seed": intervention_seed,
                        "test_loss": float(loss),
                        **{key: float(value) for key, value in parts.items()},
                    }
                )
        finally:
            self._set_routing_intervention("normal")

        return {
            "note": (
                "Each row reports the same test losses under evaluation-only routing "
                "interventions; compare task-specific loss parts with normal routing."
            ),
            "results": results,
        }
