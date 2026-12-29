"""Rank-one Bayesian functional random effects with causal Gaussian filtering."""
from dataclasses import dataclass

import numpy as np

from retention_moe.cfp_hi.features import Measurements


def _basis(time):
    # Fixed physical time, independent of a device's eventual lifetime.
    return np.vander(time / 1000., 4, increasing=True)


def _window_sum(values, left):
    prefix = np.cumsum(values, axis=0, dtype=float)
    return prefix - np.vstack((np.zeros_like(prefix[:1]), prefix))[left]


def _local_fit(time, values, observed, hours):
    """Trailing least squares on observed points only, in units per hour."""
    left = np.searchsorted(time, time - hours)
    t = time[:, None]
    n = _window_sum(observed, left)
    count = n.clip(min=1)
    mt = _window_sum(t * observed, left) / count
    my = _window_sum(values, left) / count
    var = _window_sum(t**2 * observed, left) - n * mt**2
    cov = _window_sum(t * values, left) - n * mt * my
    slope = np.divide(cov, var, out=np.zeros_like(cov), where=(n >= 2) & (var > 1e-8))
    fraction = n / (np.arange(1, len(time) + 1) - left)[:, None]
    return my + (t - mt) * slope, slope, fraction, n, left


@dataclass(frozen=True)
class History:
    mean: np.ndarray
    variance: np.ndarray
    features: np.ndarray
    level: np.ndarray
    rate: np.ndarray
    confidence: np.ndarray


FEATURES = ("degradation", "deviation", "slope48", "slope192", "innovation",
            "abs_innovation48", "age", "fraction48", "posterior_sd", "observed", "available")


@dataclass(frozen=True)
class BFRE:
    population: np.ndarray
    loading: np.ndarray
    noise_var: np.ndarray

    @classmethod
    def fit(cls, devices: list[Measurements]):
        if len(devices) < 2:
            raise ValueError("Rank-one BFRE needs at least two fitting devices.")
        # Fit one regularized curve per device and channel, then take the first
        # functional principal component on a common physical-time grid.
        curves = []
        for d in devices:
            x, y = _basis(d.time), d.degradation
            coef = []
            for j, keep in enumerate(d.observed.T):
                if keep.sum() < 4:
                    raise ValueError(f"{d.name}: insufficient measurements in channel {j}.")
                z = x[keep]
                coef.append(np.linalg.solve(z.T @ z + 1e-3 * np.eye(4), z.T @ y[keep, j]))
            curves.append(np.stack(coef, axis=1))
        population = np.mean(curves, axis=0)
        centered = np.stack(curves) - population
        grid = _basis(np.linspace(0, min(d.time[-1] for d in devices), 64))
        samples = (grid @ centered).reshape(len(devices), -1)
        u, _, _ = np.linalg.svd(samples, full_matrices=False)
        scores = u[:, 0] * np.sqrt(len(devices) - 1)
        loading = np.einsum("i,ijk->jk", scores, centered) / (len(devices) - 1)
        noise = []
        for d, b in zip(devices, scores):
            residual = d.degradation - _basis(d.time) @ (population + loading * b)
            noise.append((residual**2 * d.observed).sum(0) / d.observed.sum(0))
        return cls(population, loading, np.mean(noise, axis=0).clip(min=1e-8))

    def filter(self, d: Measurements) -> History:
        x, y, mask = _basis(d.time), d.degradation, d.observed
        phi = x @ self.loading
        residual = y - x @ self.population
        # Natural parameters of N(0,1). All simultaneous innovations use q(t-).
        info = np.where(mask, phi / self.noise_var, 0.)
        variance = 1. / (1. + np.cumsum((info * phi).sum(1)))
        mean = variance * np.cumsum((info * residual).sum(1))
        predicted = phi * np.r_[0., mean[:-1]][:, None]
        scale = np.sqrt(self.noise_var + phi**2 * np.r_[1., variance[:-1]][:, None])
        innovation = np.where(mask, (residual - predicted) / scale, 0.)
        level, short, fraction, count, left = _local_fit(d.time, y, mask, 48.)
        _, long, _, _, _ = _local_fit(d.time, y, mask, 192.)
        abs_innovation = _window_sum(abs(innovation), left) / count.clip(min=1)
        last = np.maximum.accumulate(np.where(mask, np.arange(len(y))[:, None], -1), axis=0)
        available = last >= 0
        age = np.where(available, d.time[:, None] - d.time[last.clip(min=0)], 0.)
        current = np.take_along_axis(y, last.clip(min=0), axis=0) * available
        sd = np.broadcast_to(np.sqrt(variance[:, None]), y.shape)
        features = np.stack((
            current, phi * mean[:, None], short * 48., long * 192., innovation,
            abs_innovation, np.log1p(age), fraction, sd, mask, available,
        ), axis=-1).astype(np.float32)
        confidence = np.minimum(count / 32., 1.) * np.exp(-age / 48.)
        return History(mean, variance, features, level, (short + long) / 2., confidence)
