"""N4-A3 hinge constraints and main-task-priority gradients."""
import torch
from torch.nn.utils import clip_grad_norm_, parameters_to_vector


def hi_loss(q, batch, variant):
    target = batch["cfp" if variant == "cfp" else "hi"]
    valid, device, time = batch["hi_valid"], batch["device_index"], batch["anchor_time_h"]
    pairs = valid[:, None] & valid & (device[:, None] != device)
    pairs &= (time[:, None] - time).abs() <= 100.
    # Include decimal ties such as 0.3 - 0.2 at the ranking threshold.
    pairs &= target[:, None] - target >= .1 - torch.finfo(target.dtype).eps
    i, j = pairs.nonzero(as_tuple=True)
    low = valid & (target <= .1)
    high = valid & (target >= .8)
    violations = torch.cat((.1 - (q[i] - q[j]), q[low] - .2, .8 - q[high])).relu()
    loss = violations.mean() if len(violations) else None
    return loss, len(i), len(violations)


def auxiliary_gradient(g, h, rho, *, project):
    """One projection and one norm budget across the entire shared parameter vector."""
    dot = g.dot(h)
    conflict = dot.item() < 0.
    square = g.dot(g)
    if square.item() == 0.:
        return torch.zeros_like(g), conflict, 0.
    p = h - (dot / square) * g if project and conflict else h
    ratio = (p.norm() / square.sqrt()).item()
    if ratio > rho:
        p = p * (rho / ratio)
    return p, conflict, min(ratio, rho)


class HIEpoch:
    """Split private gradients, merge shared gradients and collect diagnostics for one epoch."""

    def __init__(self, lifetime, cfg):
        self.cfg = cfg
        self.head = list(lifetime.hi_head.parameters())
        private = set(self.head) | set(lifetime.readouts.parameters())
        self.shared = [p for p in lifetime.parameters() if p.requires_grad and p not in private]
        self.main = self.shared + list(lifetime.readouts.parameters())
        self.batches = self.pairs = self.constraints = self.conflicts = 0
        self.violation = self.ratio = 0.

    def backward(self, main_loss, q, batch):
        aux, pairs, count = hi_loss(q, batch, self.cfg.aux_variant)
        if aux is None:
            # With grad=None AdamW also skips momentum and weight decay on the HI head.
            main_loss.backward()
            return

        grads = torch.autograd.grad(aux, self.shared + self.head, retain_graph=True)
        main_loss.backward()
        for param, grad in zip(self.head, grads[len(self.shared):]):
            param.grad = grad
        clip_grad_norm_(self.head, self.cfg.grad_clip, error_if_nonfinite=True)

        g = parameters_to_vector([p.grad for p in self.shared])
        h = parameters_to_vector(grads[:len(self.shared)])
        v, conflict, ratio = auxiliary_gradient(g, h, self.cfg.aux_rho, project=self.cfg.aux_variant != "no-proj")
        for param, update in zip(self.shared, v.split([p.numel() for p in self.shared])):
            param.grad.add_(update.view_as(param))
        self.batches += 1
        self.pairs += pairs
        self.constraints += count
        self.conflicts += int(conflict)
        self.violation += aux.item() * count
        self.ratio += ratio

    def metrics(self):
        return dict(aux_loss=self.violation / max(self.constraints, 1), ranking_pairs=self.pairs,
                    boundary_constraints=self.constraints - self.pairs, aux_batches=self.batches,
                    conflicts=self.conflicts, conflict_rate=self.conflicts / max(self.batches, 1),
                    aux_grad_ratio=self.ratio / max(self.batches, 1))
