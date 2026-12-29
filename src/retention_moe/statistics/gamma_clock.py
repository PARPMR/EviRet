"""Conditional independent Gamma damage increments, mixed over one BFRE effect."""
from dataclasses import dataclass, replace

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import least_squares
from scipy.special import gammainc, gammaincc, gammaln, logsumexp


def _elapsed(growth, hours):
    # Integral of the unit-initial-rate exponential clock.
    return np.expm1(np.minimum(growth * hours, 80.)) / growth


def _fit_channel(devices, effects, channel):
    """Fit accumulated mean damage to 24 h medians, then dispersion by moments."""
    blocks = []
    for d, b in zip(devices, effects):
        valid = d.observed[:, channel]
        t, y = d.time[valid], d.degradation[valid, channel]
        groups = np.split(np.arange(len(t)), np.flatnonzero(np.diff(t // 24)) + 1)
        blocks.append((np.array([t[g].mean() for g in groups]),
                       np.array([np.median(y[g]) for g in groups]), b))

    def curve(params, t, b):
        log_rate, growth, loading = params
        return np.exp(log_rate + loading * b) * _elapsed(growth / 1000., t)

    def residual(params):
        errors = [(curve(params, t, b) - y) / np.sqrt(len(t)) for t, y, b in blocks]
        return np.concatenate([*errors, [0.05 * params[2]]])

    fit = least_squares(residual, [-9., 4., 0.], bounds=([-18., 0.1, -2.], [-3., 15., 2.]))
    if not fit.success:
        raise RuntimeError(f"Gamma clock fit failed: {fit.message}")
    dispersion = []
    for t, y, b in blocks:
        expected = np.diff(curve(fit.x, t, b))
        dispersion.append(np.sum((np.diff(y) - expected)**2) / max(expected.sum(), 1e-8))
    return (*fit.x, np.clip(np.mean(dispersion), 0.005, 0.5))


@dataclass(frozen=True)
class GammaClock:
    log_rate: np.ndarray
    growth: np.ndarray
    loading: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, devices, bfre, criteria):
        effects = [bfre.filter(d).mean[-1] for d in devices]
        params = np.array([_fit_channel(devices, effects, j) for j in criteria])
        return cls(params[:, 0], params[:, 1] / 1000., params[:, 2], params[:, 3])

    def condition(self, time, history, anchors, criteria, nodes):
        """Shapes are [anchor, Gauss-Hermite node, criterion]. No neural gates."""
        x, w = hermgauss(nodes)
        t = time[anchors, None, None]
        b = (history.mean[anchors, None] +
             np.sqrt(2 * history.variance[anchors, None]) * x[None])
        start = np.exp(self.log_rate + self.loading * b[..., None])
        rate = start * np.exp(self.growth * t)
        population_level = start * _elapsed(self.growth, t)
        idx = np.ix_(anchors, criteria)
        trust = history.confidence[idx][:, None]
        # As observations go stale, revert to each conditional clock. Keep
        # every criterion even with no observations over the entire prefix.
        level = trust * history.level[idx][:, None] + (1 - trust) * population_level
        local = history.rate[idx][:, None]
        ratio = np.clip(local / rate, 0.25, 4.)
        rate = rate * np.exp(0.5 * trust * np.log(ratio))
        # Condition on survival at the anchor despite measurement noise.
        gap = np.maximum(1. - level, 0.01)
        return ConditionalGamma(rate, gap, self.growth, self.scale, w / np.sqrt(np.pi))


def _log_lower_gamma(shape, threshold):
    """Log regularized lower Gamma, including very small survival tails."""
    lower = gammainc(shape, threshold)
    with np.errstate(divide="ignore"):
        log_s = np.where(lower > 0.5, np.log1p(-gammaincc(shape, threshold)), np.log(lower))
    rare = lower == 0
    if rare.any():
        a, z = shape[rare], np.broadcast_to(threshold, shape.shape)[rare]
        # Power series for P(a,z) in the far left tail, where a >> z.
        term = total = np.ones_like(a)
        for i in range(1, 64):
            term = term * z / (a + i)
            total = total + term
            if term.max() < 1e-15:
                break
        log_s[rare] = a * np.log(z) - z - gammaln(a + 1) + np.log(total)
    return log_s


@dataclass(frozen=True)
class ConditionalGamma:
    rate: np.ndarray
    gap: np.ndarray
    growth: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def corrected(self, a, c):
        """Scale the fused future clock once per anchor, across all nodes and criteria."""
        return replace(self, rate=self.rate * np.exp(a)[..., None, None],
                       scale=self.scale * np.exp(c)[..., None, None])

    def _shape(self, hours):
        return self.rate * _elapsed(self.growth, hours[:, None, None]) / self.scale

    def cdf(self, grid):
        """Multiply survival over K before averaging over b, in bounded chunks."""
        result = []
        # [K] for one fitted clock or [batch, 1, K] for mixed folds and corrections.
        growth = self.growth[..., None, :]
        scale = self.scale[..., None, :]
        threshold = self.gap[:, None] / scale
        for start in range(0, len(grid), 128):
            r = grid[start:start + 128, None, None]
            shape = self.rate[:, None] * _elapsed(growth, r) / scale
            survival = gammainc(shape, threshold).prod(axis=-1)
            result.append((1. - survival) @ self.weights)
        return np.concatenate(result, axis=1).clip(0., 1.)

    def integration_cdf(self, grid):
        """Check the actual remaining tail mass before closing the integration grid."""
        cdf = self.cdf(grid)
        if (not np.isfinite(cdf).all() or (np.diff(cdf) < -1e-10).any()
                or (cdf[:, 0] > 1e-10).any() or (cdf[:, -1] < 1 - 1e-9).any()):
            raise ValueError("Invalid or truncated Gamma CDF. Check clock and grid.")
        cdf[:, 0], cdf[:, -1] = 0., 1.
        return np.maximum.accumulate(cdf, axis=1)

    def score_terms(self, hours):
        """CDF, log survival and log density at the exact scoring time."""
        def log_survival(r):
            return _log_lower_gamma(self._shape(r), self.gap / self.scale).sum(-1)

        log_w = np.log(self.weights)
        log_s = logsumexp(log_survival(hours) + log_w, axis=1).clip(max=0.)
        # Symmetric derivative of survival before quadrature. expm1 retains
        # small differences, even when a direct CDF subtraction rounds to zero.
        h = np.minimum(1e-3, hours * 0.25)
        before, after = log_survival(hours - h), log_survival(hours + h)
        with np.errstate(divide="ignore"):
            log_f = before + np.log(-np.expm1(np.minimum(after - before, 0.)))
        density = logsumexp(log_f + log_w, axis=1) - np.log(2 * h)
        return -np.expm1(log_s), log_s, density
