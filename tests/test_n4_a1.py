"""Fast invariants for the lifetime path, independent of archived checkpoints."""
import csv
import json
import os
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch
from scipy.special import gammainc

from retention_moe.analysis.n4_a1 import comparison, summarize_seeds
from retention_moe.cfp_hi.features import Measurements
from retention_moe.cfp_hi.schema import LifetimeSchema
from retention_moe.data.n4_a1 import Statistics
from retention_moe.models.retnet.task_grouped import GatedLifetime
from retention_moe.models.shared.rul_cdf import (
    corrected_cdf, crps_matrix, distribution_scores, mixture_weights, summarize_cdf,
)
from retention_moe.statistics.bfre import BFRE, FEATURES
from retention_moe.statistics.gamma_clock import GammaClock
from retention_moe.visualization.n4_a1 import _pit_distribution


class CdfTests(unittest.TestCase):
    def test_identity_bounds_and_monotonicity(self):
        grid = torch.linspace(0., 100., 501, dtype=torch.float64)
        base = grid[None].expand(5, -1) / 100
        a = torch.tensor([0., -50., 50., 0., 1.])
        c = torch.tensor([0., 0., 0., -50., 1.])
        weights = mixture_weights(a, c)
        cdf = corrected_cdf(base, weights)
        torch.testing.assert_close(cdf[0], base[0], atol=1e-14, rtol=0.)
        self.assertTrue((weights >= 0.05 / 3).all())
        self.assertTrue(((cdf >= 0) & (cdf <= 1)).all())
        self.assertTrue((cdf.diff() >= -1e-14).all())
        out = summarize_cdf(grid, base, weights, [100, 250, 500], [0.1, 0.5, 0.9])
        self.assertAlmostEqual(out["rul_mu"][0].item(), 50.)
        self.assertAlmostEqual(out["rul_variance"][0].item(), 10000 / 12)
        np.testing.assert_allclose(out["rul_quantiles"][0], [10., 50., 90.])
        torch.testing.assert_close(out["failure_cdf"], cdf[:, [100, 250, 500]])

    def test_full_likelihood_and_crps(self):
        # Uniform[0,100], including an event inside a grid cell and one censoring time.
        grid = torch.arange(0., 101., 10., dtype=torch.float64)
        time = torch.tensor([32., 90.], dtype=torch.float64)
        known = torch.tensor([True, False])
        cache = dict(base_pit=time / 100., known=known, log_density=torch.log(time.new_full((2,), 0.01)),
                     log_survival=torch.log1p(-time / 100.),
                     crps_matrix=crps_matrix(grid, grid[None].expand(2, -1) / 100, time, known))
        a = torch.zeros(2, requires_grad=True)
        c = torch.zeros(2, requires_grad=True)
        scores = distribution_scores(mixture_weights(a, c), cache)
        np.testing.assert_allclose(scores["nll"].detach(), np.log([100., 10.]))
        np.testing.assert_allclose(scores["crps_h"].detach(), [(32**3 + 68**3) / 30000, 90**3 / 30000])
        (scores["nll"] + scores["crps_h"] / 100).sum().backward()
        for param in (a, c):
            self.assertTrue(torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0)


class CausalityTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(300, dtype=float)
        raw = np.stack((t / 800, t / 1000), axis=1)
        mask = np.ones_like(raw, dtype=bool)
        mask[50:80] = False
        mask[:, 1] = False
        self.data = Measurements("test", t, raw, mask, np.zeros(2), np.ones(2), 5.)
        self.bfre = BFRE(np.zeros((4, 2)), np.full((4, 2), 0.1), np.ones(2) * 0.2)
        self.clock = GammaClock(np.log([0.001, 0.002]), np.array([0.001, 0.002]),
                                np.array([0.6, -0.7]), np.array([0.1, 0.1]))

    def test_prefix_ignores_fills_and_future(self):
        d = self.data
        raw = d.raw.copy()
        raw[~d.mask] = 1e8
        raw[:5] = -1e6
        raw[101:] = -500
        mask = d.mask.copy()
        mask[101:] = ~mask[101:]
        changed = replace(d, raw=raw, mask=mask)
        h = self.bfre.filter(d)
        np.testing.assert_equal(h.mean[49:80], h.mean[49])
        np.testing.assert_equal(h.variance[49:80], h.variance[49])
        schema = LifetimeSchema(("Von",), ("Von", "Rth"))
        fit = Statistics(self.bfre, self.clock, ("train",))
        args = (schema, np.array([100]), SimpleNamespace(quadrature_nodes=12), np.arange(0., 20001., 20.))
        features, base, _ = fit.predict(d, *args)
        other, new_base, _ = fit.predict(changed, *args)
        np.testing.assert_array_equal(features[:101], other[:101])
        np.testing.assert_array_equal(base, new_base)
        with self.assertRaises(ValueError):
            fit.predict(replace(d, name="train"), *args)

    def test_joint_survival_includes_missing_criterion(self):
        h = self.bfre.filter(self.data)
        cond = self.clock.condition(self.data.time, h, np.array([100]), [0, 1], 12)
        r = np.array([300.])
        shape = cond.rate * np.expm1(cond.growth * r) / cond.growth / cond.scale
        survival = gammainc(shape, cond.gap / cond.scale)
        expected = 1 - survival.prod(-1) @ cond.weights
        np.testing.assert_allclose(cond.cdf(r)[:, 0], expected)
        self.assertGreater(expected[0], 1 - survival[0, :, 0] @ cond.weights)
        self.assertGreater(abs(expected[0] - (1 - (cond.weights @ survival[0]).prod())), 1e-6)
        pit, log_s, log_f = cond.score_terms(r)
        np.testing.assert_allclose(pit, expected)
        np.testing.assert_allclose(np.exp(log_s), 1 - expected)
        self.assertTrue(np.isfinite(log_f).all())


class GateTests(unittest.TestCase):
    def test_initialization_and_branch_local_fallback(self):
        cfg = SimpleNamespace(d_model=16, history_window=3, relative_time_encoding=True, dropout=0.,
                              n_heads=2, d_ff=32, e_layers=1, fhmr_gamma_init=0.01)
        model = GatedLifetime(cfg, channels=3).eval()
        history = torch.ones(2, 2, 8, 3, len(FEATURES))
        marks = torch.zeros(2, 2, 8, 2)
        out = model(history, marks)
        self.assertTrue((out["a"] == 0).all() and (out["c"] == 0).all())
        with torch.no_grad():
            for i in (0, 1):
                model.gates[i][-1].weight.zero_()
                model.gates[i][-1].bias.fill_(i - 0.5)
                model.readouts[i].bias.fill_(2.)
            history[1, ..., FEATURES.index("available")] = 0.
            out = model(history, marks)
        torch.testing.assert_close(out["a"], torch.zeros(2))
        torch.testing.assert_close(out["c"], torch.tensor([2., 0.]))


class ReportTests(unittest.TestCase):
    def test_pit_plot_matches_device_weighting_and_excludes_censoring(self):
        pred = dict(rul_valid=np.array([True, True, False, True]),
                    sample_id=np.array(["a", "a", "b", "c"]),
                    pit=np.array([0.02, 0.14, 0.99, 0.87]))
        pit, weights = _pit_distribution(pred)
        np.testing.assert_allclose(pit, [0.02, 0.14, 0.87])
        np.testing.assert_allclose(weights, [0.25, 0.25, 0.5])

    def test_equal_device_then_equal_split_and_no_smoke(self):
        seeds = [42, 44, 45, 46, 47]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step, seed in enumerate(seeds):
                folder = root / f"seed_{seed}"
                (folder / "test").mkdir(parents=True)
                config = dict(seed=seed, smoke=None, n4={"epochs": 100})
                (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
                rows = [dict(seed=seed, device=name, variant=variant, anchors=count, late_anchors=0,
                             mae_h=step + error, crps_h=error)
                        for name, count, error in (("a", 100, 1.), ("b", 1, 3.))
                        for variant in ("A0", "A1-S", "A1")]
                comparison(rows, folder / "test")
            with redirect_stdout(StringIO()):
                summarize_seeds(root, seeds)
            with (root / "summary.csv").open(encoding="utf-8") as stream:
                results = list(csv.DictReader(stream))
            self.assertEqual(len(results), 3)
            for row in results:
                self.assertAlmostEqual(float(row["mae_h_mean"]), 4.)
                self.assertAlmostEqual(float(row["mae_h_std"]), np.sqrt(2.5))
            config["smoke"] = "all"
            (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(ValueError):
                summarize_seeds(root, seeds)


if __name__ == "__main__":
    unittest.main()
