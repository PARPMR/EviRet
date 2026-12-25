"""Causal local-linear HI extrapolation, in physical hours."""
import numpy as np
import torch
from torch import nn

from retention_moe.cfp_hi.schema import feature_names_for_width


class HIBaseline(nn.Module):
    def __init__(self, args):
        super().__init__()
        if "HI" not in feature_names_for_width(args.enc_in) or args.feature_mask_mode != "full":
            raise ValueError("HI baseline requires an unmasked CFP-HI feature export.")
        self.index = feature_names_for_width(args.enc_in).index("HI")
        self.window = args.hi_rate_window
        self.terminal_mode = args.hi_terminal
        self.register_buffer("terminal_hi", torch.tensor(1.0))
        self.time_norm = args.time_norm_h
        self.prior_hours = args.hi_rate_prior_hours
        self.max_hours = args.hi_base_max_hours
        if (not self.time_norm or self.time_norm <= 0 or min(args.seq_len, self.window) < 2
                or self.prior_hours <= 0 or self.max_hours <= 1):
            raise ValueError("HI extrapolation needs physical timestamps, two samples and positive time settings.")
        self.register_buffer("reference_rates", torch.full((5,), 1 / self.max_hours))

    def statistics(self, hi, hours):
        hi = hi[:, -self.window:]
        hours = hours[:, -self.window:]
        centered = hours - hours.mean(dim=1, keepdim=True)
        slope = (centered * (hi - hi.mean(dim=1, keepdim=True))).sum(1) / centered.square().sum(1).clamp_min(1e-12)
        return hi[:, -1], slope.clamp_min(0), hours[:, -1] - hours[:, 0]

    @torch.no_grad()
    def fit(self, dataset):
        """Give each training device one vote per HI band; empty bands use the pooled median."""
        values = {}
        for d, start in dataset.lifetime_windows():
            values.setdefault(d, []).append(start)
        bands = [[] for _ in range(5)]
        global_rates = []
        for d, starts in values.items():
            device = dataset.devices[d]
            rates, states = [], []
            length = min(dataset.seq_len, self.window)
            for offset in range(0, len(starts), 512):
                rows = np.asarray(starts[offset:offset + 512])[:, None] + dataset.seq_len - length + np.arange(length)
                state, rate, _ = self.statistics(torch.from_numpy(device.features[rows, self.index]),
                                                 torch.from_numpy(device.events[rows]))
                rates.extend(rate.tolist())
                states.extend(state.tolist())
            rates = np.asarray(rates)
            group = np.clip((np.asarray(states) * 5).astype(int), 0, 4)
            global_rates.append(np.median(rates))
            for i in range(5):
                if np.any(group == i):
                    bands[i].append(np.median(rates[group == i]))
        if self.terminal_mode == "train_median":
            terminal = [np.interp(d.failure_time_h, d.events, d.features[:, self.index])
                        for d in dataset.devices if d.event_observed_device and d.failure_time_h is not None
                        and d.events[0] <= d.failure_time_h <= d.events[-1]]
            if not terminal or not 0 < np.median(terminal) <= 1:
                raise ValueError("Need observed training failures with positive predicted HI to estimate the terminal HI.")
            self.terminal_hi.fill_(float(np.median(terminal)))
        prior = [np.median(b or global_rates) for b in bands]
        self.reference_rates.copy_(torch.as_tensor(prior, device=self.terminal_hi.device).clamp_min(self.terminal_hi / self.max_hours))

    def forward(self, features, marks):
        hi, slope, span = self.statistics(features[:, :, self.index], marks[:, :, 0] * self.time_norm)
        group = (hi * 5).long().clamp(0, 4)
        prior = self.reference_rates[group]
        rate = (span * slope + self.prior_hours * prior) / (span + self.prior_hours)
        baseline = ((self.terminal_hi - hi) / rate.clamp_min(1e-12)).clamp(1e-3, self.max_hours)
        return {"rul_base_h": baseline[:, None], "hi_at_anchor": hi[:, None],
                "hi_slope_per_h": slope[:, None], "hi_rate_used_per_h": rate[:, None]}
