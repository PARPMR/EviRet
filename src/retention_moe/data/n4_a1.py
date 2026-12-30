"""Device-wise cross fitting and prefix sampling for N4 lifetime models."""
import json
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import Dataset

from retention_moe.cfp_hi.features import lifetime_measurements
from retention_moe.cfp_hi.weak_labels import weak_labels
from retention_moe.data.retnet_dataset import full_history_indices
from retention_moe.models.shared.rul_cdf import crps_matrix
from retention_moe.statistics.bfre import BFRE
from retention_moe.statistics.gamma_clock import GammaClock
from retention_moe.training.optimization import save_json


def integration_grid(cfg):
    edges = np.arange(1, cfg.hazard_bins + 1) * cfg.hazard_bin_width_h
    # Include exact reporting horizons, refine near zero and resolve the right tail.
    grid = np.unique(np.r_[np.arange(0., edges[-1], cfg.integration_step_h), edges,
                           np.geomspace(1e-4, cfg.integration_step_h, 32),
                           np.geomspace(edges[-1], max(20000., edges[-1] * 2), 256)])
    return grid, np.searchsorted(grid, edges)


@dataclass(frozen=True)
class Statistics:
    bfre: BFRE
    clock: GammaClock
    training_ids: tuple[str, ...]

    @classmethod
    def fit(cls, measurements, schema):
        bfre = BFRE.fit(measurements)
        clock = GammaClock.fit(measurements, bfre, schema.criterion_indices)
        return cls(bfre, clock, tuple(d.name for d in measurements))

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        bfre = BFRE(**{k: np.asarray(v) for k, v in data["bfre"].items()})
        clock = GammaClock(**{k: np.asarray(v) for k, v in data["clock"].items()})
        return cls(bfre, clock, tuple(data["training_ids"]))

    def predict(self, data, schema, anchors, cfg, grid):
        if data.name in self.training_ids:
            raise ValueError(f"{data.name}: statistical fit contains the prediction device.")
        history = self.bfre.filter(data)
        conditional = self.clock.condition(data.time, history, anchors, schema.criterion_indices,
                                           cfg.quadrature_nodes)
        base = conditional.integration_cdf(grid)
        return history.features[:, :len(schema.candidates)], base, conditional


def fit_folds(train, schema, fractions, directory, *, reuse=False):
    ids = [d.sample_id for d in train.devices]
    paths = {held: directory / f"fit_{'full' if held is None else 'without_' + held}.json"
             for held in [*ids, None]}
    if reuse and all(path.exists() for path in paths.values()):
        folds = {held: Statistics.load(path) for held, path in paths.items()}
        for held, stats in folds.items():
            if stats.training_ids != tuple(name for name in ids if name != held):
                raise ValueError(f"Unexpected training devices in {paths[held]}.")
        return folds
    measurements = []
    for d in train.devices:
        stop = np.searchsorted(d.events, d.failure_time_h) if d.event_observed_device else None
        measurements.append(lifetime_measurements(d, schema, fractions, stop=stop))
    folds = {}
    for held, path in paths.items():
        fitted = Statistics.fit([d for d in measurements if d.name != held], schema)
        save_json(path, asdict(fitted))
        folds[held] = fitted
    return folds


def scoring_cache(conditional, grid, base, y, known):
    """Only this step has access to the label, after predictions have been cached."""
    if np.any(y <= 0) or np.any(y > grid[-1]):
        raise ValueError("Scoring time must be positive and inside the integration grid.")
    pit, log_s, log_f = conditional.score_terms(y)
    matrix = crps_matrix(*(torch.from_numpy(v) for v in (grid, base, y, known)))
    cache = dict(base_pit=pit, log_survival=log_s, log_density=log_f,
                 crps_matrix=matrix.numpy(), known=known, rul=y)
    if not all(np.isfinite(value).all() for value in cache.values()):
        raise FloatingPointError("Non-finite Gamma likelihood or CRPS terms.")
    return cache


class LifetimeWindows(Dataset):
    """Store per-device arrays once. Materialize only the sampled prefixes per batch."""

    def __init__(self, source, role, cfg, schema, fractions, folds, grid, directory, quick=False,
                 *, beta_cache=True, reuse=False):
        self.source = source
        self.role = role
        self.training = role == "train"
        self.beta_cache = beta_cache
        self.records, self.rows, self.indices = {}, [], {}
        self.statistics_ms = {}
        directory.mkdir(parents=True, exist_ok=True)
        for i, device in enumerate(source.devices):
            name = device.sample_id
            indices = [j for j, (dev, _) in enumerate(source.index) if dev == i]
            if not indices:
                raise ValueError(f"No {role} windows for {name}.")
            if quick:
                # Two training updates, and a consecutive prefix for A0's stateful evaluation.
                indices = [indices[0], indices[-1]] if self.training and len(indices) > 1 else indices[:2]
            self.indices[name] = indices
            anchors = np.array([source.index[j][1] + source.seq_len - 1 for j in indices])
            stats = folds[name if self.training else None]
            path = directory / f"{name}.npz"
            self.rows.extend((name, j, anchor) for j, anchor in enumerate(anchors))
            if reuse and path.exists():
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["anchors"], anchors)
                    np.testing.assert_array_equal(saved["training_ids"], stats.training_ids)
                    self.statistics_ms[name] = float(saved["statistics_ms"])
                    keys = set(saved.files) - {"anchors", "training_ids", "statistics_ms", "features", "base"}
                    terms = {k: saved[k] for k in keys}
                    self.records[name] = (device, saved["features"], saved["base"], terms)
                continue
            data = lifetime_measurements(device, schema, fractions, stop=anchors[-1] + 1)
            start = perf_counter()
            features, base, conditional = stats.predict(data, schema, anchors, cfg, grid)
            self.statistics_ms[name] = 1000 * (perf_counter() - start) / len(indices)
            observed = device.event_observed_device
            end = device.failure_time_h if observed else device.record_end_h
            y = end - data.time[anchors]
            known = np.full(len(anchors), observed, dtype=bool)
            if beta_cache:
                terms = scoring_cache(conditional, grid, base, y, known)
            else:
                # A2B changes the query time and A2C changes the clock at every step.
                terms = dict(rul=y, known=known, **vars(conditional))
            if self.training and hasattr(cfg, "aux_variant"):
                terms.update(weak_labels(data, anchors, window_h=cfg.hi_window_h, tau_h=cfg.hi_tau_h))
                terms.update(device_index=np.full(len(anchors), i), anchor_time_h=data.time[anchors])
            np.savez(path, training_ids=stats.training_ids, features=features, statistics_ms=self.statistics_ms[name],
                     anchors=anchors, base=base, **terms)
            self.records[name] = (device, features, base, terms)
        self.weights = {name: len(self.rows) / (len(self.indices) * len(indices))
                        for name, indices in self.indices.items()}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name, j, anchor = self.rows[index]
        device, features, base, terms = self.records[name]
        length = self.source.seq_len
        start = anchor + 1 - length
        full = full_history_indices(anchor, length)
        base_marks = self.source._time_mark(device, start, anchor + 1)
        times = device.events[full].astype(float)
        full_marks = np.column_stack((times / self.source.time_norm_h,
                                      np.diff(times, prepend=times[0]) / self.source.token_gap_norm_h))
        result = dict(anchor_index=anchor, history=np.stack([features[start:anchor + 1], features[full]]),
                      marks=np.stack([base_marks, full_marks]).astype(np.float32), weight=self.weights[name])
        if self.beta_cache:
            result.update({key: value[j] for key, value in terms.items()})
        else:
            gamma = {key: terms[key] for key in ("growth", "scale", "weights")}
            gamma.update(rate=terms["rate"][j], gap=terms["gap"][j])
            result.update(rul=terms["rul"][j], known=terms["known"][j], gamma=gamma)
            if "hi_valid" in terms:
                result.update({k: terms[k][j] for k in ("cfp", "hi", "hi_valid", "device_index", "anchor_time_h")})
        if not self.training or not self.beta_cache:
            result["base"] = base[j]
        return result
