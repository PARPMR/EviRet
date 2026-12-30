"""Causal N4-A3 supervision from baseline-ready measurements on the original grid."""
import numpy as np
import pandas as pd


def weak_labels(data, anchors, *, window_h=24., tau_h=24.):
    # Measurements.degradation is normalized by |baseline| × (5%, 20%, 20%, 20%).
    evidence = data.degradation
    evidence[:, 1:3] = np.abs(evidence[:, 1:3])  # VF and Vth can drift in either direction.
    evidence[~data.observed] = np.nan
    frame = pd.DataFrame(evidence.clip(0., 1.), index=pd.to_timedelta(data.time, unit="h"))
    medians = frame.rolling(pd.Timedelta(hours=window_h), min_periods=3, closed="both").median().to_numpy()
    valid = np.isfinite(medians).all(axis=1)
    cfp = np.where(valid, 1. - (1. - medians).prod(axis=1), 0.)

    gain = -np.expm1(-np.diff(data.time) / tau_h)
    hi = np.zeros_like(cfp)
    for i, step in enumerate(gain, 1):
        # An invalid observation has zero evidence and therefore cannot increase HI.
        hi[i] = hi[i - 1] + step * max(cfp[i] - hi[i - 1], 0.)
    return dict(cfp=cfp[anchors], hi=hi[anchors], hi_valid=valid[anchors])
