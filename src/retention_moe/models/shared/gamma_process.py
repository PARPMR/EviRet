"""N4-A2C. Differentiate conditional Gamma predictions with respect to both log multipliers."""
import numpy as np
import torch

from retention_moe.models.shared.rul_cdf import summarize_grid
from retention_moe.statistics.gamma_clock import ConditionalGamma


def batch_gamma(params):
    """Reassemble distinct leave-one-out clocks with common quadrature nodes."""
    arrays = {key: value.numpy() for key, value in params.items()}
    return ConditionalGamma(arrays["rate"], arrays["gap"], arrays["growth"][:, None],
                            arrays["scale"][:, None], arrays["weights"][0])


class _GammaValues(torch.autograd.Function):
    """Each row depends only on its own (a, c), so perturb all rows together."""

    @staticmethod
    def forward(ctx, a, c, clock, evaluate):
        ctx.clock = clock.corrected(a.cpu().numpy(), c.cpu().numpy())
        ctx.evaluate = evaluate
        return a.new_tensor(evaluate(ctx.clock))

    @staticmethod
    def backward(ctx, grad):
        step = 1e-4

        def derivative(da, dc):
            plus = ctx.evaluate(ctx.clock.corrected(da, dc))
            minus = ctx.evaluate(ctx.clock.corrected(-da, -dc))
            slope = grad.new_tensor((plus - minus) / (2 * step))
            return (grad * slope).sum(dim=1)

        da = derivative(step, 0.) if ctx.needs_input_grad[0] else None
        dc = derivative(0., step) if ctx.needs_input_grad[1] else None
        return da, dc, None, None


def linear_crps(grid, cdf, time, known):
    """Integrate squared linear segments exactly, splitting each row at its label."""
    width = grid.diff()
    fraction = ((time[:, None] - grid[:-1]) / width).clamp(0., 1.)
    left, right = cdf[:, :-1], cdf[:, 1:]
    mid = torch.lerp(left, right, fraction)

    def square_mean(x, y):
        return (x.square() + x * y + y.square()) / 3

    before = fraction * square_mean(left, mid)
    after = (1 - fraction) * square_mean(1 - mid, 1 - right)
    return ((before + known[:, None] * after) * width).sum(1) + (time - grid[-1]).clamp_min(0.)


class GammaProcess:
    def __init__(self, grid, clock, a, c, *, base=None):
        self.grid, self.clock = grid, clock
        self.a, self.c = a.double(), c.double()
        hours = grid.cpu().numpy()
        self.cdf = base if base is not None else self._evaluate(lambda g: g.integration_cdf(hours))

    def _evaluate(self, evaluate):
        return _GammaValues.apply(self.a, self.c, self.clock, evaluate)

    def summarize(self, edge_indices, levels):
        return summarize_grid(self.grid, self.cdf, edge_indices, levels)

    def scores(self, time, known):
        hours, event = time.cpu().numpy(), known.cpu().numpy()

        def likelihood(clock):
            pit, log_s, log_f = clock.score_terms(hours)
            return np.column_stack((-np.where(event, log_f, log_s), pit))

        nll, pit = self._evaluate(likelihood).unbind(dim=1)
        return dict(nll=nll, pit=pit, crps_h=linear_crps(self.grid, self.cdf, time, known))
