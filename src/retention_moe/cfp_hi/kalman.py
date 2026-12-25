"""Independent causal level/rate filters. Process noise is white acceleration per hour."""
import math

import numpy as np


def predict(level, rate, p, cross, var_rate, dt, q):
    return (level + dt * rate, p + dt * (2 * cross + dt * var_rate) + q * dt**3 / 3,
            cross + dt * var_rate + q * dt**2 / 2, var_rate + q * dt)


def filter_precursors(x, events, observed, age_h, cfg, *, return_innovations=False):
    q, r = cfg.kf_process_noise, cfg.kf_measurement_noise
    z_limit, n_confirm, boost = cfg.kf_innovation_z, cfg.kf_confirm_count, cfg.kf_change_boost
    if not all(math.isfinite(v) and v > 0 for v in (q, r, z_limit, boost)) or n_confirm < 2 or boost < 1:
        raise ValueError("Invalid KF noise, innovation threshold, confirmation count or covariance boost.")
    events = np.asarray(events).ravel()
    adaptive = cfg.precursor_filter == "cpakf"
    trend, residual, rates = (np.zeros_like(x) for _ in range(3))
    covariance = np.empty((*x.shape, 2, 2), np.float32)
    change = np.zeros(x.shape, dtype=bool)
    innovations = np.full(x.shape, np.nan) if return_innovations else None
    for c in range(x.shape[1]):
        last = None
        level = rate = cross = 0.
        p, var_rate = r, q
        streak = 0
        for i, now in enumerate(events):
            if observed[i, c]:
                stamp = float(now) - float(age_h[i, c])
                if last is None:
                    level = float(x[i, c])
                else:
                    if stamp <= last:
                        raise ValueError("New observations must advance in time.")
                    level, p, cross, var_rate = predict(level, rate, p, cross, var_rate, stamp-last, q)
                    innovation = float(x[i, c]) - level
                    z = innovation / math.sqrt(p + r)
                    if innovations is not None:
                        innovations[i, c] = z
                    noise = r
                    if adaptive and abs(z) > z_limit:
                        sign = 1 if z > 0 else -1
                        streak = streak + sign if streak * sign > 0 else sign
                        if abs(streak) >= n_confirm:
                            # A temporary covariance increase is consumed by subsequent updates.
                            p += boost * r
                            change[i, c] = True
                            streak = 0
                        else:
                            noise *= (abs(z) / z_limit)**2
                    else:
                        streak = 0
                    k, kv = p / (p + noise), cross / (p + noise)
                    level += k * innovation
                    rate += kv * innovation
                    # Joseph form for H=[1,0].
                    var_rate += kv * (kv * (p + noise) - 2 * cross)
                    cross = (1-k) * (cross-kv*p) + k*kv*noise
                    p = (1-k)**2*p + k*k*noise
                last = stamp
            dt = 0. if last is None else max(0., float(now) - last)
            g, pp, pc, pv = predict(level, rate, p, cross, var_rate, dt, q)
            trend[i, c], rates[i, c] = g, rate
            covariance[i, c] = ((pp, pc), (pc, pv))
            if observed[i, c]:
                residual[i, c] = x[i, c] - trend[i, c]
    result = dict(trend=trend, filter_residual=residual, filter_rate=rates,
                filter_covariance=covariance, filter_change=change)
    if innovations is not None:
        result['standardized_innovation'] = innovations
    return result
