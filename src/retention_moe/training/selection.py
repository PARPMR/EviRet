"""Validation metrics independent of the training loss weights."""

from collections import Counter

import numpy as np


def initial_seed(args):
    seed = getattr(args, "train_seed", -1)
    return args.seed if seed < 0 else seed


class DeviceRULMAE:
    def __init__(self):
        self.counts = Counter()
        self.errors = Counter()

    def update(self, outputs, batch):
        valid = batch["rul_valid"].detach().cpu().numpy().ravel() > 0.5
        error = (outputs["rul_mu"] - batch["rul"]).detach().abs().cpu().numpy().ravel()
        if not np.all(np.isfinite(error[valid])):
            raise ValueError("Nonfinite RUL error on an observed event.")
        for device, value in zip(np.asarray(batch["sample_id"])[valid], error[valid]):
            self.counts[device] += 1
            self.errors[device] += float(value)

    def value(self):
        return float(np.mean([self.errors[d] / n for d, n in self.counts.items()]))


def validation_score(args, loss, parts):
    metric = getattr(args, "selection_metric", "loss")
    if metric == "loss":
        return loss
    score = parts.get(metric)
    if score is None or not np.isfinite(score):
        raise ValueError("RUL selection requires finite predictions on held-out validation devices with observed failures.")
    return score
