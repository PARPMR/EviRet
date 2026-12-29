"""N4-A2B monotone transport of the conditional Gamma lifetime, in hours."""
import numpy as np
import torch

from retention_moe.statistics.gamma_clock import ConditionalGamma


class _GammaLikelihood(torch.autograd.Function):
    """Only the query time varies. SciPy evaluates the frozen Gamma mixture in log space."""

    @staticmethod
    def forward(ctx, log_time, gamma):
        ctx.gamma = gamma
        ctx.time = log_time.exp().cpu().numpy()
        _, log_s, log_f = gamma.score_terms(ctx.time)
        return log_time.new_tensor(np.stack([log_s, log_f]))

    @staticmethod
    def backward(ctx, grad):
        # Differentiate wrt log hours, keeping the centered stencil positive even near zero.
        step = 1e-5
        before = ctx.gamma.score_terms(ctx.time * np.exp(-step))[1:]
        after = ctx.gamma.score_terms(ctx.time * np.exp(step))[1:]
        slopes = (np.stack(after) - np.stack(before)) / (2 * step)
        return (grad * grad.new_tensor(slopes)).sum(0), None


def batch_gamma(params):
    """Reassemble a batch of distinct leave-one-out clocks with common quadrature nodes."""
    arrays = {key: value.numpy() for key, value in params.items()}
    return ConditionalGamma(arrays["rate"], arrays["gap"], arrays["growth"][:, None],
                            arrays["scale"][:, None], arrays["weights"][0])


class PowerTime:
    """Integrate powers exactly within each linear segment of the baseline CDF."""

    def __init__(self, grid, base, a, c):
        self.grid, self.base = grid, base
        self.c = c.double()[:, None]
        self.p = self.c.exp()
        mass = base.diff(dim=1)
        self.mu0 = (mass * ((grid[1:] + grid[:-1]) / 2)).sum(1, keepdim=True)
        self.mean = self.mu0 * a.double()[:, None].exp()
        self.z = grid / self.mu0
        self.density = mass / self.z.diff(dim=1)
        self.scale = self.mean / self._moment(self.p)

    def _moment(self, power):
        primitive = self.z.pow(power + 1) / (power + 1)
        return (self.density * primitive.diff(dim=1)).sum(1, keepdim=True)

    def inverse_log(self, time):
        return self.mu0.log() + (time.log() - self.scale.log()) / self.p

    def cdf(self, time):
        # Exclude log(0) from the gradient when querying a grid with the origin.
        x = self.inverse_log(torch.where(time > 0, time, 1.)).exp()
        x = torch.where(time > 0, x, 0.)
        hi = torch.searchsorted(self.grid, x).clamp(1, len(self.grid) - 1)
        lo = hi - 1
        fraction = (x - self.grid[lo]) / (self.grid[hi] - self.grid[lo])
        return torch.lerp(self.base.gather(1, lo), self.base.gather(1, hi), fraction.clamp(0., 1.))

    def summarize(self, edge_indices, levels):
        q = self.grid.new_tensor(levels).expand(len(self.base), -1).contiguous()
        hi = torch.searchsorted(self.base, q).clamp(1, len(self.grid) - 1)
        lo = hi - 1
        lower = self.base.gather(1, lo)
        fraction = (q - lower) / (self.base.gather(1, hi) - lower)
        x = torch.lerp(self.grid[lo], self.grid[hi], fraction)
        quantiles = self.scale * (x / self.mu0).pow(self.p)
        variance = (self.scale.square() * self._moment(2 * self.p) - self.mean.square()).clamp_min(0.)
        failure = self.cdf(self.grid[edge_indices])
        prev = torch.nn.functional.pad(failure[:, :-1], (1, 0))
        pmf = failure - prev
        return dict(rul_mu=self.mean, rul_variance=variance, rul_logvar=variance.clamp_min(1e-15).log(),
                    rul_quantiles=quantiles, rul_interval_raw=quantiles[:, [levels.index(0.1), levels.index(0.9)]],
                    failure_cdf=failure, survival=1 - failure, failure_pmf=pmf,
                    hazard=pmf / (1 - prev).clamp_min(1e-15))

    def crps(self, y, known, inverse):
        """Integrate F² dt up to y and, for events, (1-F)² dt above y.

        Integration by parts uses dt = d(scale * z**p). Within each cell
        F = intercept + density * z, so only two power integrals are needed.
        """
        left, right = self.z[:, :-1], self.z[:, 1:]
        split = (inverse / self.mu0).clamp(min=left, max=right)
        density = self.density
        intercept = self.base[:, :-1] - density * left
        pit = (density * (split - left)).sum(1, keepdim=True)

        def integrals(z):
            t = self.scale * z.pow(self.p)
            return t * z / (self.p + 1), t * z.square() / (self.p + 2)

        m0, m1 = integrals(self.z)
        s0, s1 = integrals(split)
        before = intercept * (s0 - m0[:, :-1]) + density * (s1 - m1[:, :-1])
        after = (1 - intercept) * (m0[:, 1:] - s0) - density * (m1[:, 1:] - s1)
        lower = y * pit.square() - 2 * (density * before).sum(1, keepdim=True)
        upper = 2 * (density * after).sum(1, keepdim=True) - y * (1 - pit).square()
        return lower + known * upper

    def scores(self, time, known, gamma):
        y = time.double()[:, None]
        log_x = self.inverse_log(y)
        log_s, log_f = _GammaLikelihood.apply(log_x.ravel(), gamma)
        # dx/dy = x / (p * y). Censoring contributes only S0(x).
        log_jac = (log_x - self.c - y.log()).ravel()
        return dict(nll=-torch.where(known, log_f + log_jac, log_s), pit=-log_s.expm1(),
                    crps_h=self.crps(y, known[:, None], log_x.exp()).ravel())
