"""N4-A1 distribution and scores. Time is always measured in hours."""
import torch


def mixture_weights(a, c):
    logits = torch.stack((-a + c, -2 * c, a + c), dim=-1).double()
    return 0.05 / 3 + 0.95 * logits.softmax(-1)


def beta_cdfs(u):
    return torch.stack((u * (3 - 3 * u + u.square()), u.square() * (3 - 2 * u), u**3), -1)


def corrected_cdf(base, weights):
    return (beta_cdfs(base) * weights[:, None, :]).sum(-1).clamp(0., 1.)


def crps_matrix(grid, base, time, known):
    """Cache integral (G-H)(G-H)' for each anchor, splitting exactly at y.

    Interpolate the three CDFs linearly. For right censoring integrate the
    observable part only, up to the censoring time.
    """
    components = beta_cdfs(base)
    left, right = components[:, :-1], components[:, 1:]
    width = grid.diff()
    fraction = ((time[:, None] - grid[:-1]) / width).clamp(0., 1.)
    mid = torch.lerp(left, right, fraction[..., None])

    def gram(start, end, length):
        avg, delta = (start + end) / 2, end - start
        return (avg.mT @ (length[..., None] * avg) +
                delta.mT @ (length[..., None] * delta) / 12)

    return (gram(left, mid, fraction * width)
            + gram(mid - 1, right - 1, (1 - fraction) * width * known[:, None]))


def distribution_scores(weights, terms):
    u = terms["base_pit"]
    derivative = torch.stack((3 * (1 - u)**2, 6 * u * (1 - u), 3 * u**2), -1)
    log_density = terms["log_density"] + (weights * derivative).sum(-1).log()
    # Factor S0 out of the three beta survival functions in the censored tail.
    ratio = torch.stack(((1 - u)**2, (1 - u) * (1 + 2*u), 1 + u + u**2), -1)
    log_survival = terms["log_survival"] + (weights * ratio).sum(-1).log()
    crps = ((weights[:, None] @ terms["crps_matrix"]).squeeze(1) * weights).sum(-1)
    return {"nll": -torch.where(terms["known"], log_density, log_survival),
            "crps_h": crps, "pit": (weights * beta_cdfs(u)).sum(-1).clamp(0., 1.)}


def summarize_cdf(grid, base, weights, edge_indices, levels):
    cdf = corrected_cdf(base, weights).cummax(dim=1).values
    return dict(summarize_grid(grid, cdf, edge_indices, levels), weights=weights)


def summarize_grid(grid, cdf, edge_indices, levels):
    """All RUL outputs use the same piecewise-linear predictive CDF."""
    mass = cdf.diff(dim=1)
    midpoint = (grid[1:] + grid[:-1]) * 0.5
    mean = (mass * midpoint).sum(1, keepdim=True)
    variance = (mass * ((midpoint - mean).square() + grid.diff().square() / 12)).sum(1, keepdim=True)
    q = grid.new_tensor(levels).expand(len(cdf), -1).contiguous()
    hi = torch.searchsorted(cdf, q).clamp(1, len(grid) - 1)
    lo = hi - 1
    lower = cdf.gather(1, lo)
    fraction = (q - lower) / (cdf.gather(1, hi) - lower).clamp_min(1e-15)
    quantiles = torch.lerp(grid[lo], grid[hi], fraction.clamp(0., 1.))
    failure = cdf[:, edge_indices]
    prev = torch.nn.functional.pad(failure[:, :-1], (1, 0))
    pmf = failure - prev
    return dict(rul_mu=mean, rul_variance=variance, rul_logvar=variance.clamp_min(1e-15).log(),
                rul_quantiles=quantiles, rul_interval_raw=quantiles[:, [levels.index(0.1), levels.index(0.9)]],
                failure_cdf=failure, survival=1 - failure, failure_pmf=pmf,
                hazard=pmf / (1 - prev).clamp_min(1e-15))
