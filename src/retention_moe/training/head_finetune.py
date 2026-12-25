"""Offline task-head specialization on frozen, window-aligned decoder states."""

from copy import deepcopy
from math import isfinite
from shutil import copyfile

import torch
from torch import nn

from retention_moe.training.losses import (
    compute_total_loss,
    legacy_rul_losses,
    select_lifetime_windows,
    trajectory_loss,
    weibull_prior_loss,
    weibull_training_loss,
)
from retention_moe.training.optimization import move_batch_to_device, save_json
from retention_moe.training.selection import DeviceRULMAE, validation_score


def validate_head_finetune(exp):
    epochs = getattr(exp.args, "head_finetune_epochs", 0)
    if epochs == 0:
        return
    if getattr(exp.model, "grouped", None) is not None:
        raise ValueError("Cached head fine-tuning requires the joint decoder representation.")
    if epochs < 0 or not isfinite(exp.args.head_finetune_lr) or exp.args.head_finetune_lr <= 0:
        raise ValueError("Head fine-tuning requires positive epochs and learning rate.")
    if exp.args.model_module != "RetNet_Prob" or not exp.model.return_dict:
        raise ValueError("Head fine-tuning requires RetNet_Prob with dictionary outputs.")
    if exp.val_loader is None or not len(exp.val_loader.dataset):
        raise ValueError("Head fine-tuning needs held-out validation windows for head selection.")


@torch.no_grad()
def _cache_batches(exp, loader, role):
    allowed = set(exp.split_info["device_split"][role])
    cached = []
    keys = ("y_future", "future_observed", "rul", "rul_valid", "event_bin",
            "event_observed", "anchor_time_h")
    for batch in loader:
        if not set(batch["sample_id"]).issubset(allowed):
            raise ValueError(f"Unexpected device in {role} head cache.")
        item = {key: batch[key].cpu() for key in keys}
        if "lifetime_eligible" in batch:
            item["lifetime_eligible"] = batch["lifetime_eligible"].cpu()
        item["sample_id"] = batch["sample_id"]
        inputs = {key: batch[key].to(exp.device) for key in
                  ("x_enc", "x_mark_enc", "x_dec", "x_mark_dec")}
        out = exp.model(**exp._apply_input_feature_mask(inputs))
        future = out["decoder_hidden"][:, -exp.model.pred_len:]
        # An owning CPU copy also releases the decoder prefix on CPU-only runs.
        item["hidden"] = future.to("cpu", copy=True, memory_format=torch.contiguous_format)
        item["moe_aux_loss_weighted"] = out["moe_aux_loss_weighted"].cpu()
        if "rul_base_h" in out:
            item["rul_base_h"] = out["rul_base_h"].cpu()
        cached.append(item)
    if not cached:
        raise ValueError(f"No {role} windows for head fine-tuning.")
    return cached


def _step(loss, modules, optimizer, clip):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(modules.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()


def _train_heads(exp, cache, modules, optimizers):
    args = exp.args
    heads = exp.model.output_heads
    for index in torch.randperm(len(cache)).tolist():
        batch = move_batch_to_device(cache[index], exp.device)
        hidden = batch["hidden"]
        if args.lambda_traj and (not args.observed_trajectory_only or batch["future_observed"].any()):
            out = heads.trajectory_outputs(hidden)
            loss = trajectory_loss(out, batch, args)
            _step(loss, modules["trajectory"], optimizers["trajectory"], args.grad_clip)

        if "rul" not in modules:
            continue
        if "lifetime_eligible" in batch and not batch["lifetime_eligible"].any():
            continue
        pooled = hidden[:, -1]
        if heads.continuous_head is not None:
            out = heads.continuous_head(pooled, batch.get("rul_base_h", 100.0))
            out, labels = select_lifetime_windows(out, batch)
            terms = []
            if args.lambda_survival:
                terms.append(args.lambda_survival * weibull_training_loss(out, labels, args))
            if args.use_weibull_prior and args.lambda_weibull:
                terms.append(args.lambda_weibull * weibull_prior_loss(out, labels, args))
        elif batch["rul_valid"].any():
            out, labels = select_lifetime_windows(heads.rul_outputs(pooled), batch)
            nll, pinball = legacy_rul_losses(out, labels, args)
            terms = [w * loss for w, loss in ((args.lambda_rul, nll), (args.lambda_quantile, pinball)) if w]
        else:
            terms = []
        if terms:
            _step(sum(terms), modules["rul"], optimizers["rul"], args.grad_clip)


@torch.no_grad()
def _validate_heads(exp, cache):
    args = exp.args
    heads = exp.model.output_heads
    rul_metric = DeviceRULMAE()
    validation = exp._validation_diagnostics() if getattr(args, "loss_diagnostics", False) else None
    traj_sum = rul_sum = total_sum = 0.0
    traj_count = rul_count = windows = 0
    for item in cache:
        batch = move_batch_to_device(item, exp.device)
        out = heads(batch["hidden"], batch.get("rul_base_h", 100.0))
        out["moe_aux_loss_weighted"] = batch["moe_aux_loss_weighted"]
        _, parts = compute_total_loss(out, batch, args)
        size = len(item["sample_id"])
        n = int(item["future_observed"].sum()) if args.observed_trajectory_only else item["y_future"].numel()
        traj_sum += parts["traj"] * n
        traj_count += n
        if heads.continuous_head is None:
            count = int(item["rul_valid"].sum())
            rul_sum += (parts["w_rul"] + parts["w_quantile"]) * count
        else:
            count = size
            rul_sum += (parts["w_survival"] + parts["w_weibull"]) * count
        rul_count += count
        rul_metric.update(out, batch)
        if validation is not None:
            validation.update(out, batch)
        total_sum += parts["total"] * size
        windows += size

    loss = total_sum / windows
    metrics = {"rul_device_mae_h": rul_metric.value()} if rul_metric.counts else {}
    rul = (metrics.get("rul_device_mae_h") if args.selection_metric == "rul_device_mae_h"
           else rul_sum / rul_count if rul_count else None)
    report = {"trajectory": traj_sum / traj_count if traj_count else None, "rul": rul,
              "val_loss": loss, "selection_score": validation_score(args, loss, metrics)}
    if validation is not None:
        report["validation_diagnostics"] = validation.summary()
    return report


def finetune_cached_heads(exp, best_path, *, trajectory_only=False):
    """The caller has restored the best joint checkpoint. Only train/val are read here."""
    exp.model.eval()
    exp.model.zero_grad(set_to_none=True)
    train = _cache_batches(exp, exp.train_loader, "train")
    val = _cache_batches(exp, exp.val_loader, "val")
    heads = exp.model.output_heads
    modules = {"trajectory": nn.ModuleList([heads.traj_mu, heads.traj_logvar])}
    if not trajectory_only:
        modules["rul"] = (heads.continuous_head if heads.continuous_head is not None else
                          nn.ModuleList([heads.rul_mu, heads.rul_logvar, heads.rul_quantile]))
    optimizers = {name: torch.optim.AdamW(group.parameters(), lr=exp.args.head_finetune_lr,
                                          weight_decay=exp.args.weight_decay)
                  for name, group in modules.items()}
    baseline = _validate_heads(exp, val)
    scores = {name: baseline[name] for name in modules}
    selected = {"trajectory": 0, "rul": 0}
    states = {name: deepcopy(group.state_dict()) for name, group in modules.items()}
    history = [dict(epoch=0, **baseline)]
    for epoch in range(1, exp.args.head_finetune_epochs + 1):
        _train_heads(exp, train, modules, optimizers)
        metrics = _validate_heads(exp, val)
        history.append(dict(epoch=epoch, **metrics))
        for name, group in modules.items():
            score = metrics[name]
            if score is not None and isfinite(score) and (scores[name] is None or score < scores[name]):
                selected[name], scores[name] = epoch, score
                states[name] = deepcopy(group.state_dict())

    for name, group in modules.items():
        group.load_state_dict(states[name])
    final = _validate_heads(exp, val)
    report = {"trajectory_only": trajectory_only, "selected_epochs": selected,
              "history": history, "final": final,
              "train_windows": sum(len(b["sample_id"]) for b in train),
              "val_windows": sum(len(b["sample_id"]) for b in val)}
    # Keep the original optimizer with its matching joint weights. Publish the
    # selected inference checkpoint atomically, retaining split/export provenance.
    joint_path = best_path.with_name("best_joint_model.pt")
    copyfile(best_path, joint_path)
    checkpoint = torch.load(joint_path, map_location="cpu")
    checkpoint.pop("optimizer_state_dict", None)
    checkpoint.update(model_state_dict=exp.model.state_dict(), training_stage="head_finetune",
                      head_epochs=selected, selection_score=final["selection_score"],
                      val_loss=final["val_loss"], args=vars(exp.args))
    staged = best_path.with_suffix(".pt.tmp")
    torch.save(checkpoint, staged)
    staged.replace(best_path)
    exp.head_epochs = selected
    save_json(exp.output_dir / "head_finetune.json", report)
    print(f"Head fine-tuning selected epochs: {selected}")
    return final["selection_score"]

