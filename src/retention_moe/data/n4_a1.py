"""Device-wise cross fitting and prefix sampling for N4 lifetime models."""
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import Dataset

from retention_moe.cfp_hi.features import lifetime_measurements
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

    def predict(self, data, schema, anchors, cfg, grid):
        if data.name in self.training_ids:
            raise ValueError(f"{data.name}: statistical fit contains the prediction device.")
        history = self.bfre.filter(data)
        conditional = self.clock.condition(data.time, history, anchors, schema.criterion_indices,
                                           cfg.quadrature_nodes)
        base = conditional.cdf(grid)
        if (not np.isfinite(base).all() or (np.diff(base) < -1e-10).any()
                or (base[:, 0] > 1e-10).any() or (base[:, -1] < 1 - 1e-9).any()):
            raise ValueError(f"{data.name}: invalid or truncated Gamma CDF. Check clock and grid.")
        base[:, 0], base[:, -1] = 0., 1.
        return history.features[:, :len(schema.candidates)], np.maximum.accumulate(base, axis=1), conditional


def fit_folds(train, schema, fractions, directory):
    measurements = []
    for d in train.devices:
        stop = np.searchsorted(d.events, d.failure_time_h) if d.event_observed_device else None
        measurements.append(lifetime_measurements(d, schema, fractions, stop=stop))
    folds = {}
    for held in [d.name for d in measurements] + [None]:
        fitted = Statistics.fit([d for d in measurements if d.name != held], schema)
        save_json(directory / f"fit_{'full' if held is None else 'without_' + held}.json", asdict(fitted))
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
                 *, beta_cache=True):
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
            data = lifetime_measurements(device, schema, fractions, stop=anchors[-1] + 1)
            stats = folds[name if self.training else None]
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
                # The inverse scoring time changes on every optimizer step.
                terms = dict(rul=y, known=known, **vars(conditional))
            np.savez(directory / f"{name}.npz", training_ids=stats.training_ids, features=features,
                     anchors=anchors, base=base, **terms)
            self.records[name] = (device, features, base, terms)
            self.rows.extend((name, j, anchor) for j, anchor in enumerate(anchors))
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
        if not self.training or not self.beta_cache:
            result["base"] = base[j]
        return result
