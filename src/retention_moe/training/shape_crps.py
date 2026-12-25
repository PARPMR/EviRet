"""Differentiable Weibull CRPS and the lagged, within-task N3 controller."""
from functools import lru_cache
from math import isfinite
from statistics import mean

import torch


@lru_cache
def legendre_rule(points):
    """Gauss–Legendre nodes and weights on [0, 1], constructed without RNG."""
    i = torch.arange(1, points, dtype=torch.float64, device="cpu")
    off_diagonal = i / (4 * i.square() - 1).sqrt()
    nodes, vectors = torch.linalg.eigh(torch.diag(off_diagonal, 1) + torch.diag(off_diagonal, -1))
    return (nodes + 1) / 2, vectors[0].square()


def weibull_crps(time, shape, scale, rule):
    """Integrate pinball loss in FP64, splitting at the zero of its residual."""
    time, shape, scale = (x.reshape(-1, 1).double() for x in (time, shape, scale))
    nodes, weights = rule
    # The two integrands are zero at the moving split, so its boundary term vanishes.
    with torch.no_grad():
        negative_hazard = -(time / scale).pow(shape)
        upper_mass = negative_hazard.exp()
        lower_mass = -negative_hazard.expm1()
    lower_q = lower_mass * nodes
    upper_survival = upper_mass * (1 - nodes)
    low_quantile = scale * (-torch.log1p(-lower_q)).pow(shape.reciprocal())
    high_quantile = scale * (-upper_survival.clamp_min(torch.finfo(torch.float64).tiny).log()).pow(shape.reciprocal())
    low_loss = lower_mass * lower_q * (time - low_quantile)
    high_loss = upper_mass * upper_survival * (high_quantile - time)
    return 2 * ((low_loss + high_loss) * weights).sum(dim=1)


class ShapeCRPSWeights:
    def __init__(self, config, parameters):
        self.params = tuple(p for p in parameters if p.requires_grad)
        self.config = config
        self.rule = tuple(x.to(self.params[0].device) for x in legendre_rule(config["nodes"] // 2))
        self.epochs = 0
        self.lambda_nll = 1.0
        self.ema = None
        self.batches = []
        self.no_events = self.skipped = 0

    def _observe(self, nll, crps):
        gradients = [torch.autograd.grad(loss, self.params, retain_graph=True, allow_unused=True)
                     for loss in (nll, crps)]
        a, b = (torch.cat([g.detach().flatten().double() if g is not None else p.new_zeros(p.numel()).double()
                           for p, g in zip(self.params, values, strict=True)]) for values in gradients)
        g_n, g_c, dot = torch.stack((a.norm(), b.norm(), a.dot(b))).tolist()
        eps = self.config["eps"]
        if not all(map(isfinite, (g_n, g_c, dot))) or max(g_n, g_c) <= eps:
            self.skipped += 1
            return
        cosine = min(1., max(-1., dot / (g_n * g_c))) if min(g_n, g_c) > eps else None
        self.batches.append((g_n, g_c, cosine))

    def combine(self, nll, outputs, labels, batch_size):
        time = labels["rul"].reshape(-1)
        known = labels["rul_valid"].reshape(-1).bool() & time.isfinite() & (time >= 0)
        rows = known.nonzero(as_tuple=True)[0]
        if not rows.numel():
            self.no_events += 1
            return nll, nll.new_zeros(())
        each = weibull_crps(time[rows], outputs["weibull_shape"][rows], outputs["nll_scale_h"][rows], self.rule)
        crps_h = (each * labels["survival_weight"].reshape(-1)[rows]).sum() / batch_size
        scaled = crps_h / self.config["norm_h"]
        self._observe(nll, scaled)
        return self.lambda_nll * nll + (2 - self.lambda_nll) * scaled, crps_h

    def finish_epoch(self):
        """Log weights used in this epoch and update the detached state for the next."""
        cfg = self.config
        used = self.lambda_nll
        self.epochs += 1
        g_n = g_c = cosine = None
        if self.batches:
            a, b, angles = zip(*self.batches)
            g_n, g_c = mean(a), mean(b)
            valid_angles = [angle for angle in angles if angle is not None]
            cosine = mean(valid_angles) if valid_angles else None
            rate = cfg["ema"]
            self.ema = ((g_n, g_c) if self.ema is None else
                        tuple((1 - rate) * old + rate * new for old, new in zip(self.ema, (g_n, g_c), strict=True)))
            if self.epochs >= cfg["warmup"]:
                n, c = self.ema
                target = 2 * c / (n + c + cfg["eps"])
                value = cfg["momentum"] * used + (1 - cfg["momentum"]) * target
                self.lambda_nll = min(cfg["upper"], max(cfg["lower"], value))
        row = dict(lambda_nll=used, lambda_crps=2-used, next_lambda_nll=self.lambda_nll,
                   next_lambda_crps=2-self.lambda_nll, gradient_nll=g_n, gradient_crps=g_c,
                   gradient_cosine=cosine, ema_nll=self.ema[0] if self.ema else None,
                   ema_crps=self.ema[1] if self.ema else None, valid_batches=len(self.batches),
                   no_event_batches=self.no_events, skipped_gradient_batches=self.skipped)
        self.batches.clear()
        self.no_events = self.skipped = 0
        return row
