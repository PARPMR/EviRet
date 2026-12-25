"""Causal validation-driven task weighting for the independent P6 optimizers."""

import math

import numpy as np

SWITCHES = {"dynamic_loss_weighting": False, "dynamic_lr_weighting": False}
CONTROLLER_DEFAULTS = {
    "dynamic_weight_warmup": 5,
    "dynamic_weight_ema": 0.3,
    "dynamic_weight_lookback": 3,
    "dynamic_weight_temperature": 0.1,
    "dynamic_weight_smoothing": 0.5,
    "dynamic_weight_min": 0.5,
    "dynamic_weight_max": 1.5,
    "dynamic_weight_degradation": 1.05,
    "dynamic_weight_degradation_epochs": 3,
    "dynamic_weight_eps": 1e-12,
}
DYNAMIC_WEIGHT_DEFAULTS = SWITCHES | CONTROLLER_DEFAULTS


def controller_settings(args):
    return {key: getattr(args, key, default) for key, default in CONTROLLER_DEFAULTS.items()}


def validate_dynamic_weighting(args):
    if not any(getattr(args, key, default) for key, default in SWITCHES.items()):
        return
    required = dict(model_module="RetNet_Prob", architecture="task_grouped", dynamic_lifetime=True,
                    lifetime_decoupled=True, rul_method="weibull", weibull_components=1,
                    rul_point_target="dl_eol", taskwise_training=True, independent_task_optimization=True,
                    cross_attention=False, share_task_encoder=False, task_fusion=False,
                    health_injection=False, cross_task_expert=False, use_weibull_prior=False,
                    device_balanced_lifetime_loss=True, point_warmup_epochs=0)
    if any(getattr(args, key, False if value is False else None) != value for key, value in required.items()):
        raise ValueError("Dynamic weighting requires the independent E01 C5/P6 training path.")
    validate_controller(controller_settings(args))


def validate_controller(settings):
    def value(name):
        return settings[f"dynamic_weight_{name}"]

    for field in ("warmup", "lookback", "degradation_epochs"):
        if type(value(field)) is not int:
            raise ValueError(f"Dynamic weighting {field} must be an integer.")
    if not all(math.isfinite(v) for v in settings.values()):
        raise ValueError("Dynamic weighting settings must be finite.")
    if not (0 < value("min") <= 1 <= value("max") and 0 < value("ema") <= 1
            and 0 < value("smoothing") <= 1 and value("temperature") > 0 and value("eps") > 0
            and value("warmup") >= 0 and value("lookback") >= 1
            and value("degradation") > 1 and value("degradation_epochs") >= 1):
        raise ValueError("Invalid bounds, warm-up, or validation feedback settings.")


def project_weights(values, lower, upper):
    """Euclidean projection via the monotone equation sum(clip(x-shift)) = n."""
    values, upper = np.asarray(values, dtype=float), np.asarray(upper, dtype=float)
    count = len(values)
    if not count:
        return values
    lo, hi = float(np.min(values - upper)), float(np.max(values - lower))
    for _ in range(64):
        midpoint = (lo + hi) * 0.5
        if np.clip(values - midpoint, lower, upper).sum() > count:
            lo = midpoint
        else:
            hi = midpoint
    return np.clip(values - (lo + hi) * 0.5, lower, upper)


class ValidationWeights:
    """Prepare the next epoch from finalized validation values and active task membership."""

    def __init__(self, tasks, settings):
        validate_controller(settings)
        self.tasks = tuple(tasks)
        self.settings = settings.copy()
        self.reset(self.tasks)

    def _value(self, name):
        return self.settings[f"dynamic_weight_{name}"]

    def reset(self, active):
        self.active = tuple(active)
        self.ema = {key: [] for key in self.active}
        self.best = dict.fromkeys(self.active, None)
        self.bad = dict.fromkeys(self.active, 0)
        self.multipliers = dict.fromkeys(self.tasks, 1.0)

    def update(self, epoch, metrics, active):
        if any(not math.isfinite(metrics[t]) or metrics[t] < 0 for t in self.tasks):
            raise ValueError("Dynamic weighting requires nonnegative finite validation metrics.")
        active = tuple(active)
        reasons = {}
        rates = {}
        upper = dict.fromkeys(active, self._value("max"))
        if active != self.active:
            # Validation was measured before task checkpoint restoration.
            self.reset(active)
            reasons = dict.fromkeys(active, "active_set_reset")
        else:
            alpha, lookback = self._value("ema"), self._value("lookback")
            for task in active:
                trace = self.ema[task]
                current = alpha * metrics[task] + (1 - alpha) * trace[-1] if trace else metrics[task]
                prior = self.best[task]
                worsening = prior is not None and current > self._value("degradation") * prior
                self.bad[task] = self.bad[task] + 1 if worsening else 0
                self.best[task] = current if prior is None else min(prior, current)
                trace.append(current)
                self.ema[task] = trace[-(lookback + 1):]
                if len(trace) > lookback:
                    eps = self._value("eps")
                    rates[task] = (math.log(current + eps) - math.log(trace[-lookback - 1] + eps)) / lookback
                if self.bad[task] >= self._value("degradation_epochs"):
                    upper[task] = 1.0
                    reasons[task] = "validation_degradation"
            if "shape" in upper and reasons.get("location") == "validation_degradation":
                upper["shape"] = 1.0
                reasons["shape"] = "+".join(filter(None, (reasons.get("shape"), "location_degradation")))
            if len(active) > 1 and len(rates) == len(active) and epoch >= self._value("warmup"):
                logits = np.asarray([rates[t] for t in active])
                soft = np.exp((logits - np.max(logits)) / self._value("temperature"))
                q = len(active) * soft / soft.sum()
                smooth = self._value("smoothing")
                proposed = (1 - smooth) * np.asarray([self.multipliers[t] for t in active]) + smooth * q
                weights = project_weights(proposed, self._value("min"), [upper[t] for t in active])
                self.multipliers.update({task: float(a) for task, a in zip(active, weights, strict=True)})
        return {task: dict(ema=self.ema[task][-1] if self.ema.get(task) else None, rate=rates.get(task),
                           cap=upper.get(task), safeguard=reasons.get(task, ""),
                           next_multiplier=self.multipliers[task]) for task in self.tasks}

    def state_dict(self):
        return dict(settings=self.settings.copy(), active=list(self.active),
                    ema={key: values.copy() for key, values in self.ema.items()},
                    best=self.best.copy(), bad=self.bad.copy(), multipliers=self.multipliers.copy())

    def load_state_dict(self, state):
        if state["settings"] != self.settings or set(state["multipliers"]) != set(self.tasks):
            raise ValueError("Dynamic weighting checkpoint has different controller settings or tasks.")
        self.active = tuple(state["active"])
        self.ema = {key: values.copy() for key, values in state["ema"].items()}
        self.best = state["best"].copy()
        self.bad = state["bad"].copy()
        self.multipliers = state["multipliers"].copy()
