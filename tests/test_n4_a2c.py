"""Conditional Gamma corrections, independent score derivatives and device bias."""
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import pandas as pd
import torch
from scipy.special import gammainc

from retention_moe.analysis.n4_a1 import comparison
from retention_moe.analysis.n4_a2c import summarize_seeds
from retention_moe.models.retnet.model import N4A2C
from retention_moe.models.shared.gamma_process import GammaProcess, batch_gamma
from retention_moe.models.shared.rul_cdf import crps_matrix, mixture_weights, summarize_cdf
from retention_moe.statistics.bfre import FEATURES


class GammaProcessTests(unittest.TestCase):
    def setUp(self):
        self.grid = torch.arange(0., 4001., 2., dtype=torch.double)
        self.levels = [.1, .5, .9]
        self.edges = [90, 150, 210, 270, 330]
        # Two folds, each with its own clock. Neither criterion nor effect is degenerate.
        self.params = {
            "rate": [[[.001, .0012], [.002, .0007]], [[.0012, .0007], [.001, .0015]]],
            "gap": [[[.85, .77], [.8, .85]], [[.81, .65], [.76, .72]]],
            "growth": [[.002, .001], [.0025, .0015]],
            "scale": [[.09, .15], [.12, .08]],
            "weights": [[.35, .65], [.35, .65]],
        }
        self.params = {k: self.grid.new_tensor(v) for k, v in self.params.items()}
        self.clock = batch_gamma(self.params)
        self.time = self.grid.new_tensor([299.3, 391.6])
        self.known = torch.tensor([True, False])

    def reference(self, i, a, c):
        """One anchor, direct conditional survival and Simpson integration at the label."""
        p = {k: v[i].numpy() for k, v in self.params.items()}
        scale = p["scale"] * np.exp(c)

        def survival(hours):
            r = np.asarray(hours)[..., None, None]
            mean = np.exp(a) * p["rate"] * np.expm1(p["growth"] * r) / p["growth"]
            return gammainc(mean / scale, p["gap"] / scale).prod(-1) @ p["weights"]

        grid, y = self.grid.numpy(), self.time[i].item()
        cdf = 1 - survival(grid)
        pit = 1 - survival(y)
        h = .01
        density = (survival(y - h) - survival(y + h)) / (2 * h)
        nll = -np.log(density if self.known[i] else survival(y))
        knots = np.sort(np.append(grid, y))
        values = np.interp(knots, grid, cdf)
        left, right = values[:-1], values[1:]
        indicator = (knots[:-1] >= y).astype(float)
        weight = 1. if self.known[i] else 1 - indicator
        def square(x):
            return (x - indicator)**2

        area = (square(left) + 4 * square((left + right) / 2) + square(right)) / 6
        return cdf, np.array([nll, (weight * np.diff(knots) * area).sum(), pit])

    def test_scores_and_both_gradients_against_independent_differences(self):
        a = self.grid.new_tensor([.13, -.15], requires_grad=True)
        c = self.grid.new_tensor([-.21, .23], requires_grad=True)
        dist = GammaProcess(self.grid, self.clock, a, c)
        scores = dist.scores(self.time, self.known)
        keys = ("nll", "crps_h", "pit")
        for i, (x, z) in enumerate(zip(a.tolist(), c.tolist())):
            cdf, expected = self.reference(i, x, z)
            np.testing.assert_allclose(dist.cdf[i].detach(), cdf, atol=1e-14)
            np.testing.assert_allclose([scores[k][i].item() for k in keys], expected, rtol=1e-7)
            step = 3e-4
            for param, dx, dz in ((a, step, 0.), (c, 0., step)):
                plus = self.reference(i, x + dx, z + dz)[1]
                minus = self.reference(i, x - dx, z - dz)[1]
                for key, target in zip(keys, (plus - minus) / (2 * step)):
                    grad, = torch.autograd.grad(scores[key][i], param, retain_graph=True)
                    self.assertGreater(abs(target), 1e-3)
                    self.assertEqual(grad[1 - i], 0.)
                    np.testing.assert_allclose(grad[i], target, rtol=2e-5, atol=2e-6)

    def test_identity_recovers_statistical_outputs_and_scores(self):
        zero = self.grid.new_zeros(2)
        base = torch.from_numpy(self.clock.integration_cdf(self.grid.numpy()))
        weights = mixture_weights(zero, zero)
        expected = summarize_cdf(self.grid, base, weights, self.edges, self.levels)
        dist = GammaProcess(self.grid, self.clock, zero, zero)
        for key, value in dist.summarize(self.edges, self.levels).items():
            torch.testing.assert_close(value, expected[key])
        pit, log_s, log_f = self.clock.score_terms(self.time.numpy())
        scores = dist.scores(self.time, self.known)
        np.testing.assert_allclose(scores["pit"], pit)
        np.testing.assert_allclose(scores["nll"], [-log_f[0], -log_s[1]])
        matrix = crps_matrix(self.grid, base, self.time, self.known)
        torch.testing.assert_close(scores["crps_h"], (weights[:, None] @ matrix @ weights[:, :, None]).ravel())

    def test_rate_ordering_scale_effect_and_tail(self):
        def predict(a, c):
            dist = GammaProcess(self.grid, self.clock, self.grid.new_full((2,), a), self.grid.new_full((2,), c))
            self.assertTrue((dist.cdf.diff() >= 0).all())
            self.assertTrue((dist.cdf[:, 0] == 0).all() and (dist.cdf[:, -1] == 1).all())
            return dist.summarize(self.edges, self.levels)["rul_mu"]

        slow, fast = predict(-.4, .2), predict(.4, .2)
        self.assertTrue((fast < slow).all())
        self.assertTrue((abs(fast - predict(.4, -.3)) > .01).all())
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.clock.corrected(-.4, .2).integration_cdf(self.grid[:100].numpy())

    def test_zero_heads_and_rate_only(self):
        cfg = SimpleNamespace(d_model=16, history_window=3, relative_time_encoding=True, dropout=0.,
                              n_heads=2, d_ff=32, e_layers=1, fhmr_gamma_init=.01, rate_only=True,
                              candidates=["Von", "Rth"], rul_quantiles_tuple=self.levels)
        model = N4A2C(torch.nn.Identity(), cfg, self.grid, self.edges).eval()
        batch = dict(history=torch.ones(2, 2, 8, 2, len(FEATURES)), marks=torch.zeros(2, 2, 8, 2),
                     base=torch.from_numpy(self.clock.integration_cdf(self.grid.numpy())), gamma=self.params)
        with torch.no_grad():
            initial = model(batch)
            baseline = model(batch, statistical_only=True)
            self.assertTrue((initial["a"] == 0).all() and (initial["c"] == 0).all())
            torch.testing.assert_close(initial["rul_mu"], baseline["rul_mu"])
            model.lifetime.gates[0][-1].weight.zero_()
            for head in model.lifetime.readouts:
                head.bias.fill_(.2)
            out = model(batch)
        self.assertFalse(model.lifetime.readouts[1].weight.requires_grad)
        self.assertTrue((out["c"] == 0).all())
        self.assertTrue((out["rul_mu"] < baseline["rul_mu"]).all())


class SummaryTests(unittest.TestCase):
    def test_equal_devices_then_equal_seeds_and_no_smoke(self):
        seeds = (42, 44, 45, 46, 47)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, seed in enumerate(seeds):
                folder = root / f"seed_{seed}"
                folder.mkdir()
                config = dict(seed=seed, variant="A2C", smoke=None, n4=dict(rate_only=False))
                (folder / "config.json").write_text(json.dumps(config))
                for role, offset in (("val", 10), ("test", 20)):
                    (folder / role).mkdir()
                    rows = [dict(seed=seed, device=name, variant=variant, anchors=count, late_anchors=0,
                                 bias_h=bias, abs_bias_h=abs(bias), picp80_calibrated=.8, mpiw80_calibrated_h=50.)
                            for name, count, bias in (("a", 100, offset + i), ("b", 1, -offset - i))
                            for variant in ("A0", "A1-S", "A2C")]
                    comparison(rows, folder / role)
            with redirect_stdout(StringIO()):
                summarize_seeds(root, seeds)
            for role, expected in (("val", 12), ("test", 22)):
                table = pd.read_csv(root / role / "summary.csv")
                np.testing.assert_allclose(table.bias_h_mean, 0.)
                np.testing.assert_allclose(table.abs_bias_h_mean, expected)
                np.testing.assert_allclose(table.abs_bias_h_std, np.sqrt(2.5))
            config["smoke"] = "all"
            (folder / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "formal"):
                summarize_seeds(root, seeds)

    def test_read_only_a2b_pairing_and_mismatched_anchor(self):
        with TemporaryDirectory() as tmp:
            root, old = Path(tmp) / "current", Path(tmp) / "previous"
            info = dict(device_split=dict(val=["v"], test=["x"]), feature_export_id="export")
            sample = dict(anchor_index=[7], anchor_time_h=[20.], known=[True], rul=[10.],
                          forecast_mu=[[1.]], rul_mu=[6.], rul_interval_raw=[[4., 9.]],
                          rul_interval_calibrated=[[2., 11.]])
            for base, variant in ((root, "A2C"), (old, "A2B")):
                folder = base / "seed_42"
                (folder / "A0").mkdir(parents=True)
                config = dict(seed=42, variant=variant, smoke=None, n4=dict(rate_only=False))
                (folder / "config.json").write_text(json.dumps(config))
                (folder / "A0" / "split_info.json").write_text(json.dumps(info))
                for role, device in (("val", "v"), ("test", "x")):
                    (folder / role).mkdir()
                    np.savez(folder / role / f"{device}_{variant}.npz", **sample)
                    rows = [dict(seed=42, device=device, variant=v, anchors=1, late_anchors=0,
                                 abs_bias_h=4., picp80_calibrated=1., mpiw80_calibrated_h=9.)
                            for v in ("A0", "A1-S", variant)]
                    comparison(rows, folder / role)
            saved = {p: p.read_bytes() for p in old.rglob("*") if p.is_file()}
            with redirect_stdout(StringIO()):
                summarize_seeds(root, [42], old)
            self.assertEqual(saved, {p: p.read_bytes() for p in old.rglob("*") if p.is_file()})
            table = pd.read_csv(root / "test" / "per_seed.csv").set_index("variant")
            self.assertEqual(table.loc["A2B", "bias_h"], -4.)
            self.assertEqual(table.loc["A2B", "abs_bias_h"], 4.)
            np.savez(old / "seed_42" / "test" / "x_A2B.npz", **dict(sample, anchor_index=[8]))
            with self.assertRaisesRegex(AssertionError, "unmatched anchor_index"):
                summarize_seeds(root, [42], old)


if __name__ == "__main__":
    unittest.main()
